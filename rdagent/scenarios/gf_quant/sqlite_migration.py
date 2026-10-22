"""Drop a ``UNIQUE`` column constraint from a SQLite table without losing rows.

The registries identify a row by a hashed id (``factor_id`` / ``strategy_id``)
and write with ``ON CONFLICT(<id>) DO UPDATE``, so an id is the identity and a
name is only a label.  Both tables were first created with
``name TEXT NOT NULL UNIQUE``, left over from before that change.  The
constraint is what keeps the versioning from working: a new expression under an
existing name is refused before ``ON CONFLICT`` is ever consulted, because the
insert violates a *different* unique index.

SQLite has no ``ALTER TABLE ... DROP CONSTRAINT``, so the supported path is the
rebuild: create the replacement, copy every row, drop the old table, rename the
new one.  This module owns that sequence for both registries.  The mechanics are
the same in both and a mistake here loses data, which is not worth implementing
twice.

Two properties the callers rely on:

* **Idempotent.**  With the constraint already gone it returns ``False`` and
  writes nothing, so construction of a registry may call it unconditionally.
* **All or nothing.**  The rebuild commits only after the copied row count and
  the table's own foreign keys check out; anything else rolls back and raises,
  leaving the database as it was rather than repaired in half.
"""

from __future__ import annotations

import sqlite3


class RegistryMigrationError(RuntimeError):
    """A rebuild could not be completed, so it was rolled back."""


def has_unique_on(connection: sqlite3.Connection, table: str, column: str) -> bool:
    """Whether a unique index currently covers exactly ``column``.

    Reads ``PRAGMA index_list`` rather than the stored DDL: a constraint
    declared inline (``origin 'u'``) and an explicit ``CREATE UNIQUE INDEX``
    (``origin 'c'``) both block the insert, and both must be detected.  The
    primary key also appears as a unique index, which is why the column list is
    compared instead of counting unique indexes.
    """

    for row in connection.execute(f"PRAGMA index_list('{table}')").fetchall():
        if not row[2]:  # not unique
            continue
        columns = [info[2] for info in connection.execute(f"PRAGMA index_info('{row[1]}')").fetchall()]
        if columns == [column]:
            return True
    return False


def required_columns_absent(connection: sqlite3.Connection, *, source: str, target: str) -> list[str]:
    """Columns ``target`` requires that ``source`` cannot supply.

    "Required" means NOT NULL with no default: there is no value to copy and no
    value the schema itself would pick, so the rebuild would either fail on the
    constraint or quietly write something the row never held.  Nullable columns
    and columns with a default are deliberately not listed -- silence is a real
    value for them.
    """

    present = {row[1] for row in connection.execute(f'PRAGMA table_info("{source}")').fetchall()}
    missing: list[str] = []
    for row in connection.execute(f'PRAGMA table_info("{target}")').fetchall():
        name, not_null, default = row[1], row[3], row[4]
        if name not in present and not_null and default is None:
            missing.append(name)
    return missing


def rebuild_without_unique(
    connection: sqlite3.Connection,
    *,
    table: str,
    body: str,
    column: str,
) -> bool:
    """Rebuild ``table`` from ``body`` with the UNIQUE constraint on ``column`` gone.

    ``body`` is the column list as it would appear inside ``CREATE TABLE``; the
    caller passes the same text it uses for a fresh database, so a migrated
    table and a newly created one cannot drift apart.  Returns ``True`` when a
    rebuild happened.

    ``connection`` must be opened with ``isolation_level=None``; the rebuild
    drives its own ``BEGIN IMMEDIATE`` / ``COMMIT`` / ``ROLLBACK``.
    """

    if not has_unique_on(connection, table, column):
        return False

    staging = f"{table}__rebuild"
    foreign_keys_were_on = bool(connection.execute("PRAGMA foreign_keys").fetchone()[0])
    # Dropping a table another table references, and renaming one into its
    # place, both rewrite references; doing it with enforcement on would fail or
    # silently repoint rows.  The pragma takes effect only outside a transaction.
    if foreign_keys_were_on:
        connection.execute("PRAGMA foreign_keys = OFF")
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(f'DROP TABLE IF EXISTS "{staging}"')
            connection.execute(f'CREATE TABLE "{staging}" (\n{body}\n)')

            # A column this schema requires but the legacy table never had has no
            # value to copy.  Say which columns, because the alternative is an
            # error about a row count that leaves the reader guessing.
            missing = required_columns_absent(connection, source=table, target=staging)
            if missing:
                raise RegistryMigrationError(
                    f"{table}: the legacy table has no {', '.join(missing)} (NOT NULL, no default); "
                    f"cannot migrate without inventing values"
                )

            # Read the columns from the live table rather than assuming the
            # caller's list matches: a database written by an older release may
            # be missing a column this one has, and the copy must not silently
            # substitute defaults for whatever it does have.
            columns = [row[1] for row in connection.execute(f'PRAGMA table_info("{table}")').fetchall()]
            column_list = ", ".join(f'"{name}"' for name in columns)
            before = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            connection.execute(
                f'INSERT INTO "{staging}" ({column_list}) SELECT {column_list} FROM "{table}"'
            )
            after = connection.execute(f'SELECT COUNT(*) FROM "{staging}"').fetchone()[0]
            if after != before:
                raise RegistryMigrationError(
                    f"{table}: copied {after} of {before} rows, rolled back rather than accept a partial copy"
                )

            connection.execute(f'DROP TABLE "{table}"')
            connection.execute(f'ALTER TABLE "{staging}" RENAME TO "{table}"')

            violations = connection.execute(f"PRAGMA foreign_key_check('{table}')").fetchall()
            if violations:
                raise RegistryMigrationError(
                    f"{table}: {len(violations)} dangling reference(s) after the rebuild, rolled back"
                )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    finally:
        if foreign_keys_were_on:
            connection.execute("PRAGMA foreign_keys = ON")
    return True
