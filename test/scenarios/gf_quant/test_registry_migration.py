"""The registries version by id, so a name is a label and may repeat.

These cover the migration that made that true: a database written before
versioning carries ``name TEXT NOT NULL UNIQUE``, and dropping it must keep
every row, keep every column, and leave nothing half-rebuilt.
"""

from __future__ import annotations

import sqlite3

import pytest

from rdagent.scenarios.gf_quant.registry import FactorRecord, FactorRegistry, factor_id_for
from rdagent.scenarios.gf_quant.sqlite_migration import RegistryMigrationError, has_unique_on
from rdagent.scenarios.gf_quant.strategy.registry import (
    StrategyRecord,
    StrategyRegistry,
    strategy_id_for,
)

# The schema as it shipped before versioning: ``name`` carries the UNIQUE the
# migration exists to remove.  Reproduced verbatim rather than imported, because
# it is a historical artefact -- importing the current body would make this test
# stop describing the thing it migrates.
LEGACY_FACTORS_DDL = """
CREATE TABLE IF NOT EXISTS factors (
    factor_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    family TEXT NOT NULL CHECK (family IN ('price_volume', 'fundamental')),
    expression TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('candidate','accepted','rejected','duplicate','retired')),
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifact_path TEXT,
    artifact_checksum TEXT,
    dedup_of TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (dedup_of) REFERENCES factors(factor_id)
)
"""

LEGACY_STRATEGIES_DDL = """
CREATE TABLE IF NOT EXISTS strategies (
    strategy_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    universe TEXT NOT NULL,
    rule TEXT NOT NULL DEFAULT '',
    spec_json TEXT NOT NULL,
    factor_names_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL CHECK (
        status IN ('candidate','accepted','rejected','duplicate','retired')
    ),
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifact_path TEXT,
    artifact_checksum TEXT,
    dedup_of TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (dedup_of) REFERENCES strategies(strategy_id)
)
"""


def _legacy_factors(path, rows):
    connection = sqlite3.connect(path)
    connection.execute(LEGACY_FACTORS_DDL)
    connection.executemany(
        "INSERT INTO factors (factor_id, name, family, expression, status, metrics_json,"
        " artifact_path, artifact_checksum, dedup_of, metadata_json, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    connection.commit()
    connection.close()


def _legacy_strategies(path, rows):
    connection = sqlite3.connect(path)
    connection.execute(LEGACY_STRATEGIES_DDL)
    connection.executemany(
        "INSERT INTO strategies (strategy_id, name, universe, rule, spec_json, factor_names_json,"
        " status, metrics_json, artifact_path, artifact_checksum, dedup_of, metadata_json,"
        " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    connection.commit()
    connection.close()


def _factor_rows(registry):
    return [
        (r.factor_id, r.name, r.family, r.expression, r.status, r.metrics,
         r.artifact_path, r.artifact_checksum, r.dedup_of, r.metadata)
        for r in registry.list()
    ]


def _strategy_rows(registry):
    return [
        (r.strategy_id, r.name, r.universe, r.rule, r.spec_json, tuple(r.factor_names),
         r.status, r.metrics, r.artifact_path, r.artifact_checksum, r.dedup_of, r.metadata)
        for r in registry.list()
    ]


def _table_ddl(path, table):
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
    finally:
        connection.close()


def _table_body(path, table):
    """The column definitions, whitespace-normalised.

    ``ALTER TABLE ... RENAME`` re-quotes the table name and keeps whatever
    newlines the rebuild used, so the outer statement text differs between a
    migrated and a fresh table even when they are the same table.  The body is
    the part that has to match: columns, defaults, CHECK constraints and the
    foreign key.
    """

    ddl = _table_ddl(path, table)
    body = ddl[ddl.index("(") : ddl.rindex(")") + 1]
    return " ".join(body.split())


FACTOR_SEED = [
    ("gf_first", "value_ep", "fundamental", "ep", "accepted", '{"Rank_IC": 0.05}',
     "G:/artifacts/ep.parquet", "checksum-ep", None, '{"source": "seed"}',
     "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
    ("gf_second", "size_ln", "fundamental", "ln(mv)", "candidate", '{"Rank_IC": 0.02}',
     None, None, "gf_first", '{}',
     "2026-01-01T00:00:00+00:00", "2026-01-03T00:00:00+00:00"),
    ("gf_third", "pv_rev_20", "price_volume", "-pct_change(adjclose, 20)", "rejected",
     '{"Rank_IC": 0.0}', None, None, None, '{"round": 3}',
     "2026-01-02T00:00:00+00:00", "2026-01-04T00:00:00+00:00"),
]

STRATEGY_SEED = [
    ("gf_s_first", "book", "csi300", "equal_weight", '{"top_n": 8}', '["value_ep"]',
     "accepted", '{"sharpe": 0.5}', "G:/artifacts/book.json", "sum-s1", None,
     '{"note": "seed"}', "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
    ("gf_s_second", "book_alt", "csi500", "score_weight", '{"top_n": 12}', '["size_ln"]',
     "candidate", '{}', None, None, "gf_s_first", '{}',
     "2026-01-01T00:00:00+00:00", "2026-01-03T00:00:00+00:00"),
]


def test_legacy_factor_table_migrates_without_losing_rows(tmp_path) -> None:
    """Every row, every column, and the self-reference survive the rebuild."""

    path = tmp_path / "factors.sqlite"
    _legacy_factors(path, FACTOR_SEED)

    connection = sqlite3.connect(path)
    assert has_unique_on(connection, "factors", "name"), "the fixture must start with the constraint"
    connection.close()

    registry = FactorRegistry(path)

    assert len(registry.list()) == len(FACTOR_SEED)
    assert _factor_rows(registry) == [
        ("gf_first", "value_ep", "fundamental", "ep", "accepted", {"Rank_IC": 0.05},
         "G:/artifacts/ep.parquet", "checksum-ep", None, {"source": "seed"}),
        ("gf_second", "size_ln", "fundamental", "ln(mv)", "candidate", {"Rank_IC": 0.02},
         None, None, "gf_first", {}),
        ("gf_third", "pv_rev_20", "price_volume", "-pct_change(adjclose, 20)", "rejected",
         {"Rank_IC": 0.0}, None, None, None, {"round": 3}),
    ]

    connection = sqlite3.connect(path)
    try:
        assert not has_unique_on(connection, "factors", "name")
        # The one row that points at another row must still resolve.
        assert connection.execute("PRAGMA foreign_key_check('factors')").fetchall() == []
    finally:
        connection.close()


def test_legacy_strategy_table_migrates_without_losing_rows(tmp_path) -> None:
    path = tmp_path / "strategies.sqlite"
    _legacy_strategies(path, STRATEGY_SEED)

    connection = sqlite3.connect(path)
    assert has_unique_on(connection, "strategies", "name")
    connection.close()

    registry = StrategyRegistry(path)

    assert len(registry.list()) == len(STRATEGY_SEED)
    assert _strategy_rows(registry) == [
        ("gf_s_first", "book", "csi300", "equal_weight", '{"top_n": 8}', ("value_ep",),
         "accepted", {"sharpe": 0.5}, "G:/artifacts/book.json", "sum-s1", None, {"note": "seed"}),
        ("gf_s_second", "book_alt", "csi500", "score_weight", '{"top_n": 12}', ("size_ln",),
         "candidate", {}, None, None, "gf_s_first", {}),
    ]

    connection = sqlite3.connect(path)
    try:
        assert not has_unique_on(connection, "strategies", "name")
        assert connection.execute("PRAGMA foreign_key_check('strategies')").fetchall() == []
    finally:
        connection.close()


def test_migrated_schema_matches_a_fresh_one(tmp_path) -> None:
    """The rebuilt table must be indistinguishable from a newly created one.

    If the migration and ``_initialize`` ever stop sharing one column list, the
    migrated database drifts and only shows up much later, as a column that
    exists in new runs and not in old ones.
    """

    legacy = tmp_path / "legacy.sqlite"
    _legacy_factors(legacy, FACTOR_SEED)
    FactorRegistry(legacy)

    FactorRegistry(tmp_path / "fresh.sqlite")

    assert _table_body(legacy, "factors") == _table_body(tmp_path / "fresh.sqlite", "factors")


def test_two_versions_of_one_name_coexist(tmp_path) -> None:
    """The plan's requirement: same name, new expression, two rows, two ids."""

    registry = FactorRegistry(tmp_path / "factors.sqlite")
    short = registry.upsert(
        FactorRecord(
            factor_id=factor_id_for("momentum_20", "ts_mean(close, 20) / close"),
            name="momentum_20",
            family="price_volume",
            expression="ts_mean(close, 20) / close",
            status="candidate",
            metrics={"Rank_IC": 0.01},
        )
    )
    long = registry.upsert(
        FactorRecord(
            factor_id=factor_id_for("momentum_20", "ts_mean(close, 60) / close"),
            name="momentum_20",
            family="price_volume",
            expression="ts_mean(close, 60) / close",
            status="candidate",
            metrics={"Rank_IC": 0.02},
        )
    )

    assert short.factor_id != long.factor_id
    assert len(registry.list()) == 2
    assert {r.expression for r in registry.list()} == {
        "ts_mean(close, 20) / close",
        "ts_mean(close, 60) / close",
    }
    # Asking by name is a question about the factor's current state.
    assert registry.get_by_name("momentum_20") == long


def test_two_versions_of_one_strategy_name_coexist(tmp_path) -> None:
    registry = StrategyRegistry(tmp_path / "strategies.sqlite")
    equal = {"top_n": 8, "weighting": "equal"}
    proportional = {"top_n": 8, "weighting": "proportional"}
    first = registry.upsert(
        StrategyRecord(
            strategy_id=strategy_id_for("book", equal),
            name="book",
            universe="csi300",
            rule="equal_weight",
            spec_json=str(equal),
            factor_names=["value_ep"],
            status="candidate",
        )
    )
    second = registry.upsert(
        StrategyRecord(
            strategy_id=strategy_id_for("book", proportional),
            name="book",
            universe="csi300",
            rule="score_weight",
            spec_json=str(proportional),
            factor_names=["value_ep"],
            status="candidate",
        )
    )

    assert first.strategy_id != second.strategy_id
    assert len(registry.list()) == 2
    assert registry.get_by_name("book") == second


@pytest.mark.parametrize("entry", ["fresh", "legacy", "already-migrated"])
def test_every_entry_point_accepts_a_second_version(tmp_path, entry) -> None:
    """Whatever the database looked like before, both tables end up versioned.

    Three ways in: a path that does not exist yet, one holding the pre-versioning
    schema, and one a previous construction already migrated.  All three must
    accept two versions of one name and answer by name with the later one.
    """

    path = tmp_path / f"{entry}.sqlite"
    if entry in {"legacy", "already-migrated"}:
        _legacy_factors(path, FACTOR_SEED)
    if entry == "already-migrated":
        FactorRegistry(path)

    registry = FactorRegistry(path)
    baseline_rows = len(registry.list())

    for expression, rank_ic in (("close / open", 0.01), ("volume / mean(volume)", 0.02)):
        registry.upsert(
            FactorRecord(
                factor_id=factor_id_for("shared_name", expression),
                name="shared_name",
                family="price_volume",
                expression=expression,
                status="candidate",
                metrics={"Rank_IC": rank_ic},
            )
        )

    stored = [record for record in registry.list() if record.name == "shared_name"]
    assert len(stored) == 2, f"{entry}: expected two versions, got {len(stored)}"
    assert len({record.factor_id for record in stored}) == 2
    assert len(registry.list()) == baseline_rows + 2
    assert registry.get_by_name("shared_name").expression == "volume / mean(volume)"


def test_same_name_and_expression_does_not_add_a_row(tmp_path) -> None:
    """A re-write of the same version updates in place instead of failing."""

    registry = FactorRegistry(tmp_path / "factors.sqlite")
    record = FactorRecord(
        factor_id=factor_id_for("momentum_20", "ts_mean(close, 20) / close"),
        name="momentum_20",
        family="price_volume",
        expression="ts_mean(close, 20) / close",
        status="candidate",
        metrics={"Rank_IC": 0.01},
    )
    registry.upsert(record)
    updated = registry.upsert(
        FactorRecord(
            factor_id=record.factor_id,
            name=record.name,
            family=record.family,
            expression=record.expression,
            status="accepted",
            metrics={"Rank_IC": 0.04},
        )
    )

    assert len(registry.list()) == 1
    assert updated.status == "accepted"
    assert updated.metrics == {"Rank_IC": 0.04}


def test_migration_runs_twice_with_the_same_result(tmp_path) -> None:
    """Construction happens per process; a second one must not rewrite anything."""

    path = tmp_path / "factors.sqlite"
    _legacy_factors(path, FACTOR_SEED)

    first = FactorRegistry(path)
    rows_after_first = _factor_rows(first)
    ddl_after_first = _table_ddl(path, "factors")

    second = FactorRegistry(path)

    assert _factor_rows(second) == rows_after_first
    assert _table_ddl(path, "factors") == ddl_after_first
    assert not has_unique_on(sqlite3.connect(path), "factors", "name")


# The same table without ``created_at``: a column the current schema requires,
# NOT NULL and with no default, that the legacy row simply never had.
LEGACY_FACTORS_DDL_MISSING_CREATED_AT = LEGACY_FACTORS_DDL.replace("    created_at TEXT NOT NULL,\n", "")


def test_a_legacy_table_missing_a_required_column_names_it(tmp_path) -> None:
    """A schema gap must be reported as a column, not as a row count.

    Nothing can be copied into ``created_at``: the legacy table has no such
    column and the schema supplies no default.  The rebuild has to stop, and the
    message has to say which column, or the operator is left reading "copied 2 of
    3 rows" and guessing.
    """

    path = tmp_path / "factors.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(LEGACY_FACTORS_DDL_MISSING_CREATED_AT)
    connection.execute(
        "INSERT INTO factors (factor_id, name, family, expression, status, metrics_json, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("gf_legacy", "value_ep", "fundamental", "ep", "accepted", '{"Rank_IC": 0.05}', "2026-01-02T00:00:00+00:00"),
    )
    connection.commit()
    connection.close()

    with pytest.raises(RegistryMigrationError) as caught:
        FactorRegistry(path)

    message = str(caught.value)
    assert "factors: the legacy table has no created_at (NOT NULL, no default)" in message
    assert "cannot migrate without inventing values" in message

    # Rolled back whole: the old table, its constraint and its row are still
    # there, and the half-built staging table is gone.
    connection = sqlite3.connect(path)
    try:
        assert has_unique_on(connection, "factors", "name")
        assert connection.execute("SELECT COUNT(*) FROM factors").fetchone()[0] == 1
        staging = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='factors__rebuild'"
        ).fetchone()[0]
        assert staging == 0
    finally:
        connection.close()


def test_a_refused_rebuild_leaves_the_database_untouched(tmp_path, monkeypatch) -> None:
    """A partial copy must roll back, not repair half the table.

    The guard is the row-count comparison between the copy and the original.  It
    is exercised by making the copy drop a row, which is the failure that
    silently loses data if the rebuild commits either way.
    """

    path = tmp_path / "factors.sqlite"
    _legacy_factors(path, FACTOR_SEED)

    class DroppingConnection(sqlite3.Connection):
        """A connection whose rebuild copy silently leaves one row behind."""

        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and sql.startswith('INSERT INTO "factors__rebuild"'):
                # A leaf row: nothing references it, so the foreign-key check
                # cannot be what notices.  Only the row count can.
                sql = sql + " WHERE factor_id != 'gf_third'"
            return super().execute(sql, *args, **kwargs)

    real_connect = sqlite3.connect

    def connect_dropping(*args, **kwargs):
        kwargs.setdefault("factory", DroppingConnection)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_dropping)

    with pytest.raises(RegistryMigrationError, match="rolled back"):
        FactorRegistry(path)

    monkeypatch.undo()

    # The original table and its constraint are still there, and still full.
    connection = sqlite3.connect(path)
    try:
        assert has_unique_on(connection, "factors", "name")
        assert connection.execute("SELECT COUNT(*) FROM factors").fetchone()[0] == len(FACTOR_SEED)
    finally:
        connection.close()
