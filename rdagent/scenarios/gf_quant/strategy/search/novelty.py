"""Cross-round memory of intuitions, and the strict deduplication over it.

Two things live here and they are deliberately separate.

**The memory table** (``intuitions.sqlite`` under the ignore directory) answers
"what mechanisms has this project already tried, and how did they do".  It is
the only state in the search that outlives a run, so it is the only place where
a schema change costs a migration.  The columns are the plan's 7.2 table, one
for one, and the two enumerated columns are closed sets:

* ``status`` is ``proposed`` / ``selected`` / ``rejected`` -- an intuition that
  was written into the table but not chosen this round is ``proposed``, one that
  became a root is ``selected``, one that stayed a duplicate after its rewrite is
  ``rejected``.  There is no ``variant`` status because there are no variants:
  the plan's whole point (7.3 step 5) is that a rewritten holding period is not
  a new idea, so there is nothing to downgrade *to*.
* ``verdict`` is ``duplicate`` / ``novel`` and nothing else.
* ``reason`` is the gate's own account of a rejection (plan 7.3 step 6 「保留最近邻
  和原因」).  It is empty for a row that was not rejected and empty rather than
  invented when the gate said nothing; it is added to older memory files in
  place, on open, by :func:`_migrate`.

**The novelty decision** is a model call over the batch and its history, guarded
so that a call that cannot be understood fails *closed*.  "Fail closed" here
means "treat as duplicate": the failure contract in plan 4.4 is 「判定失败按重复
处理，重写一次」, and the opposite choice -- assume novel on a parse error --
would let the least trustworthy responses through into the tree with no way to
tell afterwards.

Retrieval is by text vector.  Each row's retrieval text is 「标题 + 论点 + 机制」
embedded by :class:`~.embedding.EmbeddingClient`; the draft is embedded the same
way and the five highest cosines are recalled.  The tag/bigram scorer that used
to live here is gone rather than kept as a fallback: its tag vocabulary was not
self-consistent (92 rows used 72 tags, 60 invented, 48 used once), so falling
back to it would answer a question about wording while looking like an answer
about mechanism.  When the endpoint is unavailable the round fails
(:class:`~.embedding.EmbeddingUnavailable`), and that is the intended outcome --
a dedup that cannot look must not report "novel".

A duplicate gets up to :data:`REWRITE_ATTEMPTS` rewrites, one at a time, each
judged before the next one is asked for.  Per slot the judge and the intuition
agent share one conversation (two parallel histories with the same content and
their own system prompt and temperature), so the second rewrite can see what the
first one tried and why it was refused.  The batch's five drafts are shown to
the rewrite's judgement too, which is what lets ``nearest_id`` point at a sibling
draft instead of being replaced by an unrelated library row.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from rdagent.scenarios.gf_quant.strategy.search.embedding import (
    EmbeddingClient,
    EmbeddingStore,
    cosine,
    draft_text,
    text_hash,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    Intuition,
    IntuitionFormatError,
    RewriteTurn,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import (
    MECHANISM_FAMILIES,
    taxonomy_prompt_block,
)

MEMORY_DIRNAME = "intuition_memory"
MEMORY_FILENAME = "intuitions.sqlite"

# Closed enumerations.  ``STATUS_*`` and ``VERDICT_*`` are the only values any
# writer may store, and :class:`_Column`-level checks refuse anything else at
# the table boundary rather than at the reader's convenience.
STATUS_PROPOSED = "proposed"
STATUS_SELECTED = "selected"
STATUS_REJECTED = "rejected"
STATUSES = (STATUS_PROPOSED, STATUS_SELECTED, STATUS_REJECTED)

VERDICT_DUPLICATE = "duplicate"
VERDICT_NOVEL = "novel"
VERDICTS = (VERDICT_DUPLICATE, VERDICT_NOVEL)

# Retrieval width (plan 7.3 step 2: 库内最近 5 条) and the history width the
# intuition prompt shows (plan 7.5: 最近 20 条).
NEIGHBOUR_COUNT = 5
HISTORY_COUNT = 20

#: Plan step 7: a duplicated draft is rewritten at most this many times, one at
#: a time, each rewrite judged before the next is asked for.  Five attempts and
#: five judgements are the cost of one refused slot -- there is no batch rewrite
#: and no early give-up.
REWRITE_ATTEMPTS = 5

#: 一轮对话在**一侧**的历史里占几条消息：这一侧的提问（末尾接对方那一轮的引述）
#: 与这一侧的回答。底座默认只保留 ``max_past_message_include`` = 10 条，两条一轮
#: 正好装下五次重写、一条不丢；四条一轮只能装两轮，第 3 次起模型就看不见前两次
#: 为什么失败了。对方的引述合在 user 位，不进 assistant 位——那会读成自己的话。
MESSAGES_PER_ROUND = 2

COLUMNS = (
    "intuition_id",
    "run_id",
    "created_at",
    "title",
    "thesis",
    "mechanism",
    "mechanism_tags",
    "signal_source",
    "signal_horizon_days",
    "universe",
    "direction",
    "status",
    "nearest_id",
    "verdict",
    "reason",
    "best_q",
    "gate_passed",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS intuitions (
    intuition_id       TEXT PRIMARY KEY,
    run_id             TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    title              TEXT NOT NULL,
    thesis             TEXT NOT NULL,
    mechanism          TEXT NOT NULL,
    mechanism_tags     TEXT NOT NULL,
    signal_source      TEXT NOT NULL,
    signal_horizon_days INTEGER NOT NULL,
    universe           TEXT NOT NULL,
    direction          TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('proposed', 'selected', 'rejected')),
    nearest_id         TEXT NOT NULL DEFAULT '',
    verdict            TEXT NOT NULL CHECK (verdict IN ('duplicate', 'novel')),
    reason             TEXT NOT NULL DEFAULT '',
    best_q             REAL,
    gate_passed        INTEGER
);
CREATE INDEX IF NOT EXISTS intuitions_run ON intuitions (run_id);
CREATE INDEX IF NOT EXISTS intuitions_status ON intuitions (status);
"""

#: Columns added after the first memory file was written.  ``CREATE TABLE IF NOT
#: EXISTS`` cannot add a column to a table that already exists, so a memory file
#: from before a column was introduced keeps its old shape and every read of the
#: new column raises.  Each pair is applied by ``ALTER TABLE`` on open when
#: ``PRAGMA table_info`` does not list the name; the existing rows survive and
#: SQLite fills in the declared default.  A rebuild was rejected -- ``reason``
#: arrives at the same time as the back-filled outcomes it describes, and a
#: copy-then-drop would be the one operation that can lose the fifteen rows the
#: table exists to keep.
_ADDED_COLUMNS: tuple[tuple[str, str], ...] = (("reason", "reason TEXT NOT NULL DEFAULT ''"),)


def memory_root() -> Path:
    """``<repo>/git_ignore_folder/gf_quant/intuition_memory``.

    Resolved from this file's location the same way
    :func:`data_cache.default_cache_root` is, with the same marker check, so a
    move of this module fails loudly instead of writing the memory table
    somewhere git tracks.
    """

    root = Path(__file__).resolve().parents[5]
    if not (root / "rdagent").is_dir():
        raise RuntimeError(f"cannot locate the repository root from {__file__}: {root} has no rdagent/ directory")
    return root / "git_ignore_folder" / "gf_quant" / MEMORY_DIRNAME


def default_memory_path() -> Path:
    return memory_root() / MEMORY_FILENAME


def _migrate(connection: sqlite3.Connection) -> None:
    """Bring an existing table up to :data:`_ADDED_COLUMNS`, in place.

    Called on every open, so it has to be a no-op once the column is there --
    ``PRAGMA table_info`` is the check rather than a version number, because a
    file that was copied between machines has no trustworthy version to read.

    The vector table rides along: ``CREATE TABLE IF NOT EXISTS`` is a no-op on an
    existing file and creates it on one written before vectors existed, which is
    exactly the migration a brand-new table needs.  ``EmbeddingStore`` owns the
    DDL; this only guarantees it has run by the time anything reads memory.
    """

    present = {row["name"] for row in connection.execute("PRAGMA table_info(intuitions)")}
    for name, ddl in _ADDED_COLUMNS:
        if name not in present:
            connection.execute(f"ALTER TABLE intuitions ADD COLUMN {ddl}")
    EmbeddingStore(connection).migrate()
    connection.commit()


@dataclass(frozen=True)
class Neighbour:
    """One recalled intuition, as the judge and the prompt see it.

    The last four fields are what the row turned out to be, read from the table
    as it stands.  They are on the object because a recalled mechanism without
    its outcome answers "have we tried this" and not "how did it go", and the
    next round's prompt is asked to say the second (plan 7.2).  ``None``
    means the row has no value in that column -- for ``best_q`` and
    ``gate_passed`` that is the state of a round that never got as far as
    writing them back, which is not the same thing as a zero.
    """

    intuition_id: str
    title: str
    thesis: str
    mechanism: str
    mechanism_tags: tuple[str, ...]
    signal_source: str
    signal_horizon_days: int
    universe: str
    direction: str
    status: str
    score: float
    run_id: str = ""
    best_q: float | None = None
    gate_passed: bool | None = None
    reason: str = ""


@dataclass(frozen=True)
class HistoryEntry:
    """What the intuition prompt is shown about the past (plan 7.2, 7.5).

    Title, tags, whether it was adopted, and -- since the round's outcomes are
    written back to the table -- how the branch that carried it ended up:
    ``best_q``, whether it ever cleared the gate, and the reason the gate
    rejected it.  Plan 7.2 is explicit that the next round sees 「这些机制已经
    试过、结果如何」, so withholding the result would leave the agent proposing
    mechanisms whose failure is already on record.

    Every one of those may be ``None``: a ``proposed`` row whose branch never
    ran, or a rejection recorded before the column existed, has no value.  The
    renderer writes 未回写 for that and never a zero (see
    :func:`intuition.history_prompt_block`).
    """

    title: str
    mechanism_tags: tuple[str, ...]
    status: str
    run_id: str = ""
    best_q: float | None = None
    gate_passed: bool | None = None
    reason: str = ""

    @property
    def adopted(self) -> bool:
        return self.status == STATUS_SELECTED

    def as_payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "mechanism_tags": list(self.mechanism_tags),
            "status": self.status,
            "run_id": self.run_id,
            "best_q": self.best_q,
            "gate_passed": self.gate_passed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class NoveltyJudgement:
    """One draft's fate: a placeholder when it never got as far as being judged."""

    verdict: str
    nearest_id: str
    steer: str
    reason: str

    @classmethod
    def novel(cls) -> "NoveltyJudgement":
        return cls(verdict=VERDICT_NOVEL, nearest_id="", steer="", reason="")

    def as_payload(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "nearest_id": self.nearest_id,
            "steer": self.steer,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class NoveltyOutcome:
    """One round's intake: what survived, what was rewritten, what was dropped.

    ``first_pass`` and ``rewrites`` are the intake's account of itself, carried
    so the caller can report each turn as it happened rather than infer it from
    the survivors.  Neither takes part in a decision: ``accepted`` and
    ``rejected`` are what the tree reads, and the two tuples are filled from the
    same objects that produced them.

    * ``first_pass`` is every draft with the first judgement on it, in the order
      the batch arrived -- including the duplicates that were later rewritten,
      because "this idea was called a duplicate and here is the neighbour" is
      the fact that explains the rewrite.
    * ``rewrites`` pairs each original with the draft its rewrite produced,
      regardless of whether the rewrite survived.  The pair is what lets a
      reader see the second verdict next to the first, which a list of accepted
      titles cannot show.

    Both default to empty so a caller that builds an outcome by hand -- a test
    double, a future intake -- keeps working, and so an intake that predates
    them reads as "not recorded" rather than as "nothing happened".

    ``slots_rewritten`` counts *slots* whose first verdict was duplicate, not
    rewrite calls: with up to five attempts per slot the two numbers would
    otherwise be confused, and the first-pass duplicate count the report derives
    from it has to be a count of drafts.

    ``dropped_slots`` is likewise a count of slots.  ``rejected`` carries one
    entry per failed attempt -- every rewrite the judge refused is a fact the
    journal reports -- so the two are no longer the same number.

    ``dialogue_contexts`` records, per rewritten slot, how many conversation
    rounds happened and how many were dropped by the context-length cap.  It is
    the only place that says a truncation occurred; see :class:`_SlotDialogue`.
    """

    accepted: tuple[Intuition, ...]
    rejected: tuple[Intuition, ...]
    rewritten_titles: tuple[str, ...]
    dropped_slots: int
    first_pass: tuple[Intuition, ...] = ()
    rewrites: tuple[tuple[Intuition, Intuition], ...] = ()
    slots_rewritten: int = 0
    dialogue_contexts: tuple[dict[str, Any], ...] = ()

    @property
    def count(self) -> int:
        return len(self.accepted)


class IntuitionMemory:
    """The SQLite table.  One connection per instance, opened lazily."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_memory_path()
        self._connection: sqlite3.Connection | None = None
        self._embedding_store: EmbeddingStore | None = None

    # -- lifecycle ---------------------------------------------------------
    def connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.path))
            connection.row_factory = sqlite3.Row
            connection.executescript(_SCHEMA)
            connection.commit()
            _migrate(connection)
            self._connection = connection
            self._embedding_store = None
        return self._connection

    @property
    def embedding_store(self) -> EmbeddingStore:
        """同一库文件里的向量表。

        Lazily built on the live connection so the two tables always belong to
        the same file: a memory opened on a temporary path in a test has its
        vectors there too, and nothing has to keep two paths in step.
        """

        connection = self.connect()
        if self._embedding_store is None:
            self._embedding_store = EmbeddingStore(connection)
        return self._embedding_store

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            self._embedding_store = None

    def __enter__(self) -> "IntuitionMemory":
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- writes ------------------------------------------------------------
    def record(
        self,
        intuition: Intuition,
        *,
        run_id: str,
        status: str = STATUS_PROPOSED,
        verdict: str = VERDICT_NOVEL,
        nearest_id: str = "",
        reason: str = "",
        created_at: str | None = None,
    ) -> None:
        """Insert or replace one row.

        Replace rather than insert-or-ignore: a rewrite that lands on the same
        title and mechanism as an earlier draft is the same idea and should
        update in place, not collide.

        ``reason`` is the gate's own account of a rejection -- the judge's
        sentence, or the intake's statement of why it could not ask (plan 7.3
        step 6).  Empty for a row that was not rejected, and empty rather than
        invented when nothing was said: the column is read back by the next
        round as evidence, and a sentence this module made up would be
        indistinguishable from one the judge wrote.

        The row's vector is dropped here, not upserted.  A rewrite replaces the
        row under the same id, so whatever vector was stored belongs to text
        that no longer exists; leaving it would let the next retrieval score a
        draft against a sentence nobody wrote.  Recomputing one vector is cheap,
        and :meth:`embedding.EmbeddingStore.fetch` would reject it anyway on the
        text hash -- deleting it just makes the intent explicit.
        """

        if status not in STATUSES:
            raise ValueError(f"status {status!r} is not one of {list(STATUSES)}")
        if verdict not in VERDICTS:
            raise ValueError(f"verdict {verdict!r} is not one of {list(VERDICTS)}")
        connection = self.connect()
        connection.execute(
            """
            INSERT INTO intuitions (
                intuition_id, run_id, created_at, title, thesis, mechanism,
                mechanism_tags, signal_source, signal_horizon_days, universe,
                direction, status, nearest_id, verdict, reason, best_q, gate_passed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            ON CONFLICT(intuition_id) DO UPDATE SET
                run_id=excluded.run_id,
                created_at=excluded.created_at,
                title=excluded.title,
                thesis=excluded.thesis,
                mechanism=excluded.mechanism,
                mechanism_tags=excluded.mechanism_tags,
                signal_source=excluded.signal_source,
                signal_horizon_days=excluded.signal_horizon_days,
                universe=excluded.universe,
                direction=excluded.direction,
                status=excluded.status,
                nearest_id=excluded.nearest_id,
                verdict=excluded.verdict,
                reason=excluded.reason
            """,
            (
                intuition.intuition_id,
                run_id,
                created_at or utc_now(),
                intuition.title,
                intuition.thesis,
                intuition.mechanism,
                json.dumps(list(intuition.mechanism_tags), ensure_ascii=False),
                intuition.signal_source,
                int(intuition.signal_horizon_days),
                intuition.universe,
                intuition.direction,
                status,
                nearest_id,
                verdict,
                reason,
            ),
        )
        self.embedding_store.delete(intuition.intuition_id)
        connection.commit()

    def set_status(self, intuition_id: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"status {status!r} is not one of {list(STATUSES)}")
        connection = self.connect()
        connection.execute("UPDATE intuitions SET status = ? WHERE intuition_id = ?", (status, intuition_id))
        connection.commit()

    def record_outcome(
        self,
        intuition: Intuition,
        *,
        run_id: str,
        status: str,
        reason: str = "",
        created_at: str | None = None,
    ) -> None:
        self.record(
            intuition,
            run_id=run_id,
            status=status,
            verdict=intuition.verdict,
            nearest_id=intuition.nearest_id,
            reason=reason,
            created_at=created_at,
        )

    def write_branch_result(self, intuition_id: str, *, best_q: float | None, gate_passed: bool) -> None:
        """Plan 7.5: at the end of a round, back-fill what the branch achieved."""

        connection = self.connect()
        connection.execute(
            "UPDATE intuitions SET best_q = ?, gate_passed = ? WHERE intuition_id = ?",
            (None if best_q is None else float(best_q), 1 if gate_passed else 0, intuition_id),
        )
        connection.commit()

    # -- reads -------------------------------------------------------------
    def rows(self, *, run_id: str | None = None) -> tuple[sqlite3.Row, ...]:
        connection = self.connect()
        if run_id is None:
            cursor = connection.execute("SELECT * FROM intuitions ORDER BY created_at, intuition_id")
        else:
            cursor = connection.execute(
                "SELECT * FROM intuitions WHERE run_id = ? ORDER BY created_at, intuition_id", (run_id,)
            )
        return tuple(cursor.fetchall())

    def count(self, *, run_id: str | None = None) -> int:
        connection = self.connect()
        if run_id is None:
            row = connection.execute("SELECT COUNT(*) AS n FROM intuitions").fetchone()
        else:
            row = connection.execute("SELECT COUNT(*) AS n FROM intuitions WHERE run_id = ?", (run_id,)).fetchone()
        return int(row["n"])

    def neighbour_pool(
        self,
        *,
        exclude_ids: Iterable[str] = (),
        current_run_id: str | None = None,
    ) -> tuple[Neighbour, ...]:
        """Every row that retrieval may consider.

        Excluded, and only these:

        * this batch's own ids (``exclude_ids``; the batch is judged against its
          own peers and its history, not against itself);
        * the drafts **this round** rejected -- ``status == rejected`` and
          ``run_id == current_run_id``.

        The second exclusion is scoped to the round on purpose.  ``rejected``
        rows are written while the round is still deciding, so a rewrite can be
        judged against the idea it was told to move away from (:meth:`_recall`'s
        ``also`` does the handing over).  Left unscoped, the same exclusion
        reaches every *later* round as well, and a mechanism the project already
        found to be a duplicate becomes unfindable: the next round proposes it
        again, the recall comes back without the one row that names it, and it is
        judged novel.  A rejected row is a finding -- "this mechanism is the same
        as that one" -- and it has to stay searchable after the round that found
        it has ended.

        ``current_run_id=None`` means the caller holds no round: nothing is then
        hidden on account of status.

        That a run and a round coincide today (one ``produce_round`` per
        invocation) is what makes the run id the boundary; if a run ever holds
        several rounds, the boundary has to become the round's own id.
        """

        excluded = set(exclude_ids)
        pool: list[Neighbour] = []
        for row in self.rows():
            if row["intuition_id"] in excluded:
                continue
            if (
                current_run_id is not None
                and row["status"] == STATUS_REJECTED
                and row["run_id"] == current_run_id
            ):
                continue
            pool.append(
                Neighbour(
                    intuition_id=row["intuition_id"],
                    title=row["title"],
                    thesis=row["thesis"],
                    mechanism=row["mechanism"],
                    mechanism_tags=tuple(json.loads(row["mechanism_tags"] or "[]")),
                    signal_source=row["signal_source"],
                    signal_horizon_days=int(row["signal_horizon_days"]),
                    universe=row["universe"],
                    direction=row["direction"],
                    status=row["status"],
                    score=0.0,
                    run_id=row["run_id"],
                    best_q=None if row["best_q"] is None else float(row["best_q"]),
                    gate_passed=_gate_flag(row["gate_passed"]),
                    reason=row["reason"],
                )
            )
        return tuple(pool)

    def recent_history(self, limit: int = HISTORY_COUNT) -> tuple[HistoryEntry, ...]:
        """The last ``limit`` intuitions, newest first, with their outcomes.

        Newest first is the order the prompt wants: the mechanism the agent was
        working on last is the one most likely to be paraphrased again.
        """

        connection = self.connect()
        cursor = connection.execute(
            "SELECT title, mechanism_tags, status, run_id, best_q, gate_passed, reason"
            " FROM intuitions ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        )
        return tuple(
            HistoryEntry(
                title=row["title"],
                mechanism_tags=tuple(json.loads(row["mechanism_tags"] or "[]")),
                status=row["status"],
                run_id=row["run_id"],
                best_q=None if row["best_q"] is None else float(row["best_q"]),
                gate_passed=_gate_flag(row["gate_passed"]),
                reason=row["reason"],
            )
            for row in cursor.fetchall()
        )


def _gate_flag(value: object) -> bool | None:
    """The stored ``gate_passed`` as three states, not two.

    ``NULL`` is "never written back"; ``0`` is "written back, did not clear the
    gate".  Collapsing the first into ``False`` would report a branch that never
    ran as one that failed, which is the difference the next round's prompt is
    supposed to carry.
    """

    if value is None:
        return None
    return bool(int(value))


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --- retrieval --------------------------------------------------------------


def nearest_neighbours_by_cosine(
    query_vector: Sequence[float],
    pool_with_vectors: Sequence[tuple[Neighbour, Sequence[float]]],
    *,
    limit: int = NEIGHBOUR_COUNT,
) -> tuple[Neighbour, ...]:
    """The ``limit`` most similar rows, best first, by cosine over text vectors.

    Ties break on id so that a fixed table always yields a fixed ranking -- the
    rejection rate is a tracked number, and a retrieval order that shuffles
    between runs would make it move for no reason.

    ``Neighbour.score`` carries the cosine.  A vector whose length differs from
    the query's raises through :func:`embedding.cosine` rather than being scored
    at zero: the two came from different models, and a silent zero would read as
    "unrelated".
    """

    scored = [
        _with_score(neighbour, cosine(query_vector, vector))
        for neighbour, vector in pool_with_vectors
    ]
    scored.sort(key=lambda item: (-item.score, item.intuition_id))
    return tuple(scored[:limit])


def _with_score(neighbour: Neighbour, score: float) -> Neighbour:
    """The same row with its similarity attached.

    Every field travels.  ``nearest_neighbours_by_cosine`` used to rebuild the
    object for the score alone and dropped the outcome columns, which the prompt
    then silently lost.
    """

    return Neighbour(
        intuition_id=neighbour.intuition_id,
        title=neighbour.title,
        thesis=neighbour.thesis,
        mechanism=neighbour.mechanism,
        mechanism_tags=neighbour.mechanism_tags,
        signal_source=neighbour.signal_source,
        signal_horizon_days=neighbour.signal_horizon_days,
        universe=neighbour.universe,
        direction=neighbour.direction,
        status=neighbour.status,
        score=score,
        run_id=neighbour.run_id,
        best_q=neighbour.best_q,
        gate_passed=neighbour.gate_passed,
        reason=neighbour.reason,
    )


# --- the judge --------------------------------------------------------------

_JUDGE_SYSTEM = (
    "You are the novelty gate of an A-share quantitative research agent. "
    "You decide whether a new economics intuition is the same mechanism as one the "
    "project already holds.  Judge the causal story, not the wording and not the "
    "implementation: the same mechanism with a different holding period, a different "
    "factor expression or a different sample is still the same mechanism.  Two "
    "intuitions phrased differently but explaining the same inefficiency are "
    "duplicates.  Return strict JSON."
)


#: 机制统计块里必须写明的一句话。一条记录带 2–4 个族标签，所以把占比相加会超过
#: 100%；不写清楚，模型会把这张表当成一个分布来读，进而低估每一族的权重。
SHARE_SUM_NOTE = "一条记录可以带 2 到 4 个族标签，所以各族占比之和大于 100%"


def mechanism_family_shares(
    tags_per_record: Iterable[Sequence[str]],
    families: Sequence[Any] = MECHANISM_FAMILIES,
) -> dict[str, Any]:
    """十二个机制族各自占全库记录的百分比，外加清单之外的族。

    统计对象是**全库累计**：查重智能体要判断的是「这个族已经被挖过多少次」，那是
    一个跨轮次的量，不是本轮的标签分布。一条记录里同一个族只算一次；清单之外的
    标签归到 ``outside`` 单独列出，不去猜它属于哪一族（标签体系里 60 个是自造的）。

    ``share_sum`` 只合计清单内的十二族，就是提示词里那句「大于 100%」的数字。
    """

    records = [tuple(str(tag) for tag in tags if str(tag)) for tags in tags_per_record]
    total = len(records)
    counts = {family.tag: 0 for family in families}
    outside: dict[str, int] = {}
    for tags in records:
        seen = set(tags)
        for family in families:
            if family.tag in seen:
                counts[family.tag] += 1
        for tag in seen:
            if tag not in counts:
                outside[tag] = outside.get(tag, 0) + 1

    def _share(count: int) -> float:
        return (count / total) if total else 0.0

    rows = [
        {"tag": family.tag, "name": family.name, "count": counts[family.tag], "share": _share(counts[family.tag])}
        for family in families
    ]
    outside_rows = [
        {"tag": tag, "count": count, "share": _share(count)}
        for tag, count in sorted(outside.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "total_records": total,
        "families": rows,
        "outside": outside_rows,
        "share_sum": sum(row["share"] for row in rows),
    }


def mechanism_stats_block(shares: Mapping[str, Any] | None) -> str:
    """The family distribution as the judge sees it, cumulative over the library.

    The block is global and printed once, not per draft: it is the same number
    for every draft, and repeating it five times would only make the prompt
    longer.  Its stated purpose -- 「识别已被挖过很多次的族，倾向于提还没被挖透
    的族」 -- is in the block because the number alone does not tell the model
    what to do with it.
    """

    header = "【全库机制族累计占比】"
    footer = (
        f"说明：{SHARE_SUM_NOTE}。\n"
        "用途：识别已被挖过很多次的族，倾向于提还没被挖透的族。"
    )
    if not shares or not int(shares.get("total_records") or 0):
        return f"{header}\n记忆库里还没有记录，任何族都没有占比。\n{footer}"
    total = int(shares["total_records"])
    lines = [
        f"- {row['tag']}（{row['name']}）：{row['share']:.1%}（{row['count']}/{total}）"
        for row in shares.get("families") or ()
    ]
    outside = shares.get("outside") or ()
    outside_line = (
        "、".join(f"{row['tag']} {row['share']:.1%}（{row['count']}/{total}）" for row in outside)
        if outside
        else "无"
    )
    return (
        f"{header}\n"
        + "\n".join(lines)
        + f"\n清单之外的族：{outside_line}"
        + f"\n合计 {float(shares.get('share_sum') or 0.0):.1%}；{footer}"
    )


def judge_prompt(
    drafts: Sequence[Intuition],
    neighbours: Mapping[str, Sequence[Neighbour]],
    shares: Mapping[str, Any] | None = None,
    *,
    peers: Sequence[Any] = (),
) -> str:
    """The batch judgement prompt: every draft, its recall set, the batch, the shares.

    What a draft block carries is deliberate.  Title, thesis and mechanism, and
    nothing else: the mechanism tags are gone because the label system is the
    thing this change replaces, and the signal source and decay period are gone
    because a draft's *implementation* is not what dedup decides on.

    The recalled rows keep their id -- it is what ``nearest_id`` points at -- and
    lose their tags.  They also still carry no outcome: plan 7.2 says the judge
    dedups by mechanism and not by result, and printing ``best_q`` would let a
    mechanism that scored badly come back ``novel`` for being different from a
    failure.

    ``peers`` are the rest of the batch.  They are listed as their own block
    (not folded into each draft's recall) so that the rewrite's one-draft
    judgement can still name a sibling draft; without them the judge can see the
    duplicate and has no id to answer with.
    """

    blocks: list[str] = []
    for index, draft in enumerate(drafts, start=1):
        recalled = neighbours.get(draft.intuition_id, ())
        recall_text = "\n".join(
            f"    [{row.intuition_id}] {row.title}｜{row.thesis}｜{row.mechanism}" for row in recalled
        )
        blocks.append(
            f"草稿 {index}（id={draft.intuition_id}）\n"
            f"  标题：{draft.title}\n"
            f"  论点：{draft.thesis}\n"
            f"  机制：{draft.mechanism}\n"
            f"  库内最近邻：\n{recall_text or '    无'}"
        )
    judging = {draft.intuition_id for draft in drafts}
    peer_lines = [
        f"  - 草稿（id={peer.intuition_id}）{peer.title}｜{peer.thesis}｜{peer.mechanism}"
        for peer in peers
        if peer.intuition_id not in judging
    ]
    sections = [
        "下面是一轮新提出的直觉草稿，以及记忆库里与它们最相似的历史直觉。\n"
        "请逐条判断：这条草稿与某条历史直觉（或本批另一条草稿）是否在讲同一个经济机制。",
        mechanism_stats_block(shares),
        "\n\n".join(blocks),
    ]
    if peer_lines:
        sections.append(
            "本批其它草稿（判定时可以指向它们，它们的 id 同样可以写进 nearest_id）：\n" + "\n".join(peer_lines)
        )
    sections.append(
        "判定口径：\n"
        "- duplicate：同一个经济机制。换实现、换持有期、换股票池、换因子表达式都算同一个机制。\n"
        "- novel：机制不同，或者虽然有共同标签但赚的是另一种钱。\n"
        "每条只返回一个判定。判为 duplicate 时给出 nearest_id（必须来自上面列出的 id）"
        "和 steer（建议转向的机制族，用一句话说清该往哪里想）。\n\n"
        "返回 JSON 数组，每条对应一个草稿：\n"
        '[{"intuition_id": "...", "verdict": "duplicate|novel", '
        '"nearest_id": "..." | "", "reason": "一句话理由", "steer": "..." | ""}]'
    )
    return "\n\n".join(sections)


def parse_judgements(response: str) -> dict[str, Mapping[str, Any]]:
    """Parse the judge's array into ``id -> entry``.

    Raises :class:`IntuitionFormatError` on anything unparseable, which the
    caller turns into "all duplicate" per the plan's fail-closed rule.
    """

    text = (response or "").strip()
    if not text:
        raise IntuitionFormatError("empty novelty response")
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IntuitionFormatError(f"novelty response is not JSON: {exc.msg}") from exc
    if isinstance(payload, Mapping):
        for key in ("judgements", "judgments", "results", "items"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            raise IntuitionFormatError("novelty response is an object, not an array")
    if not isinstance(payload, list):
        raise IntuitionFormatError("novelty response is not an array")
    entries: dict[str, Mapping[str, Any]] = {}
    for item in payload:
        if not isinstance(item, Mapping):
            raise IntuitionFormatError("novelty entry is not an object")
        intuition_id = str(item.get("intuition_id") or "").strip()
        if not intuition_id:
            raise IntuitionFormatError("novelty entry has no intuition_id")
        entries[intuition_id] = item
    return entries


def judgement_from(
    entry: Mapping[str, Any] | None,
    *,
    known_ids: Iterable[str],
    fallback_nearest: str,
) -> NoveltyJudgement:
    """One entry -> a judgement, with fail-closed defaults.

    An entry that is absent or whose verdict is not one of the two closed values
    becomes a duplicate pointed at the draft's top recall.  The steer is kept --
    a judge that answered ``"maybe"`` still wrote something about where to turn,
    and that advice is worth more than the label it failed to pick.
    """

    if entry is None:
        return NoveltyJudgement(
            verdict=VERDICT_DUPLICATE,
            nearest_id=fallback_nearest,
            steer="",
            reason="查重未给出这条的判定，按重复处理",
        )
    raw = str(entry.get("verdict") or "").strip().lower()
    reason = str(entry.get("reason") or "").strip()
    steer = str(entry.get("steer") or "").strip()
    nearest = str(entry.get("nearest_id") or "").strip()
    if nearest not in set(known_ids):
        nearest = fallback_nearest
    if raw not in VERDICTS:
        return NoveltyJudgement(
            verdict=VERDICT_DUPLICATE,
            nearest_id=nearest,
            steer=steer,
            reason=reason or f"判定 {raw or '空'} 不在 duplicate/novel 内，按重复处理",
        )
    if raw == VERDICT_DUPLICATE and not nearest:
        # A duplicate with no named neighbour cannot be acted on; the recall
        # list is the only defensible referent.
        nearest = fallback_nearest
    return NoveltyJudgement(verdict=raw, nearest_id=nearest if raw == VERDICT_DUPLICATE else "", steer=steer, reason=reason)


# --- the round-level intake -------------------------------------------------


def default_context_message_limit() -> int:
    """底座的 ``max_past_message_include``：多轮历史最多保留几条消息。

    读它而不是自己写一个 10：上限改了而这里没改，模型收到的就是被底座从半轮切断
    的历史，而报告还写着「未截断」。截断由 :class:`_SlotDialogue` 显式做，只丢
    整轮，并把丢了几轮记下来。
    """

    from rdagent.oai.llm_conf import LLM_SETTINGS

    return int(LLM_SETTINGS.max_past_message_include)


@dataclass
class _SlotDialogue:
    """一个槽位的改道对话，两个智能体各持一份平行历史。

    每轮在记录里存四段原文（两侧的提问与回答），发出去时每侧压成两条：自己的
    提问，末尾接上对方那一轮的引述；自己的回答。引述一律留在 ``user`` 位——把
    对方的话放进 ``assistant`` 位会让模型以为那是自己说的。

    压成两条一轮是为了装得下：底座默认只保留 10 条历史，两条一轮正好五次重写
    一条不丢；四条一轮只装两轮，第 3 次起就看不见前面的失败原因了。

    ``nearest_id`` 在引述里解析成标题：直觉侧只有「与《某标题》重复」才让模型
    知道自己一直撞的是哪个机制，一个裸 ``int_xxx`` 它读不懂。
    """

    slot: int
    original_id: str
    original_title: str
    rounds: list[dict[str, str]] = field(default_factory=list)
    truncated_rounds: int = 0
    #: 某一轮重写没产出可用草稿时，槽位到此为止：记下是第几次、原始原因。
    #: 没有这两项，「已经改过两次、第三次断掉」的槽位在 journal 里只剩一个
    #: ``dropped=True``，读的人分不清是五次都判重还是中途断了。
    break_error: str = ""
    break_attempt: int = 0

    def record_break(self, turn: RewriteTurn, *, attempt: int) -> None:
        self.break_error = str(getattr(turn, "error", "") or "")
        self.break_attempt = int(attempt)

    def record_intuition(self, turn: RewriteTurn, draft: Intuition) -> None:
        self.rounds.append(
            {
                "intuition_prompt": turn.prompt,
                "intuition_reply": turn.response or json.dumps(draft.as_payload(), ensure_ascii=False),
                "judge_prompt": "",
                "judge_reply": "",
                "judge_quote": "",
                "draft_quote": draft_quote(draft),
            }
        )

    def record_judge(self, transcript: Mapping[str, Any], judged: Intuition, *, titles: Mapping[str, str] | None = None) -> None:
        if not self.rounds:
            return
        record = self.rounds[-1]
        record["judge_prompt"] = str(transcript.get("prompt") or "")
        record["judge_reply"] = str(transcript.get("response") or "")
        record["judge_quote"] = judgement_quote(judged, titles or {})

    def as_payload(self) -> dict[str, Any]:
        """这条对话的全部内容，供 journal / 报告读取。

        ``turns`` 是每一轮的提问与回答原文。验收要求「从 sidecar 里能看到该槽位
        的完整对话轮次，而不是只有最后一条结果」，所以这里不截断、不摘要；轮数由
        ``rounds`` 单独给出，报告的读数用它。
        """

        return {
            "slot": self.slot,
            "intuition_id": self.original_id,
            "title": self.original_title,
            "rounds": len(self.rounds),
            "truncated_rounds": self.truncated_rounds,
            # 空串表示这个槽位是「五次都判重」而不是「中途断了」；两者在报告里
            # 都显示 dropped，只有这两项能把它们分开。
            "break_error": self.break_error,
            "break_attempt": self.break_attempt,
            "turns": [dict(record) for record in self.rounds],
        }

    def messages(self, side: str, *, limit: int) -> list[dict[str, str]]:
        """这一侧要发的历史，最多 ``limit`` 条消息，只丢整轮。

        每轮两条（自己的提问带对方引述、自己的回答）。超过上限时从最早的一轮开始
        整轮丢，并把丢掉的轮数记在 :attr:`truncated_rounds` 上——底座自己会从半轮
        开始截，那样模型读到的最后一轮只剩回答没有提问。

        默认上限 10 条、两条一轮，五次重写正好用满，正常路径不会丢掉任何一轮；
        这段截断逻辑是给改了上限或者加了轮次的将来留的兜底。
        """

        # 只发**已经说完**的轮：查重侧在它自己那一问一答落盘之前就被调用，此刻最后
        # 一轮只有直觉侧的提问与草稿引述，发出去等于把当前这份重写提示词再抄一遍给
        # 它，而且两侧每轮的条数也对不上。判定失败的那一轮同样停在这里，不发半轮。
        complete = [
            record for record in self.rounds if record.get("intuition_reply") and record.get("judge_reply")
        ]
        per_round = MESSAGES_PER_ROUND
        keep = max(1, int(limit) // per_round) if limit >= per_round else 0
        dropped = max(0, len(complete) - keep)
        if dropped:
            self.truncated_rounds = max(self.truncated_rounds, dropped)
        kept = complete[-keep:] if keep else []
        messages: list[dict[str, str]] = []
        for record in kept:
            if side == "intuition":
                messages.extend(_intuition_side_messages(record))
            else:
                messages.extend(_judge_side_messages(record))
        return messages


def _with_quote(own: str, quote: str) -> str:
    """自己这条提问 + 对方那一轮的引述，中间空一行。"""

    if not quote:
        return own
    if not own:
        return quote
    return f"{own}\n\n{quote}"


def _intuition_side_messages(record: Mapping[str, str]) -> list[dict[str, str]]:
    """直觉侧每轮两条：自己的改道提问（尾接查重判定引述）与自己的草稿。

    第一轮重写没有引述可接，那条提问就是原样的改道提示词。
    """

    messages: list[dict[str, str]] = []
    user = _with_quote(record.get("intuition_prompt", ""), record.get("judge_quote", ""))
    if user:
        messages.append({"role": "user", "content": user})
    if record.get("intuition_reply"):
        messages.append({"role": "assistant", "content": record["intuition_reply"]})
    return messages


def _judge_side_messages(record: Mapping[str, str]) -> list[dict[str, str]]:
    """查重侧每轮两条：自己的判定提问（尾接直觉侧提交的草稿引述）与自己的判定。"""

    messages: list[dict[str, str]] = []
    user = _with_quote(record.get("judge_prompt", ""), record.get("draft_quote", ""))
    if user:
        messages.append({"role": "user", "content": user})
    if record.get("judge_reply"):
        messages.append({"role": "assistant", "content": record["judge_reply"]})
    return messages


def draft_quote(draft: Any) -> str:
    """直觉稿子在查重侧历史里的引述写法：标题、论点、机制。"""

    return (
        f"直觉智能体提交了草稿《{getattr(draft, 'title', '')}》："
        f"论点 {getattr(draft, 'thesis', '')}；机制 {getattr(draft, 'mechanism', '')}"
    )


def judgement_quote(judged: Any, titles: Mapping[str, str]) -> str:
    """查重判定在直觉侧历史里的引述写法。

    ``nearest_id`` 必须解析成标题。判定 JSON 里只有 id，直觉侧读不懂「与
    int_ab12cd34ef56 重复」，也就不可能知道该躲开哪个机制。
    """

    if getattr(judged, "verdict", "") == VERDICT_NOVEL:
        return "查重智能体说：这条与库里已有机制都不同，判为新颖。"
    nearest = str(getattr(judged, "nearest_id", "") or "")
    title = titles.get(nearest, "")
    named = f"《{title}》" if title else (nearest or "库里某条记录")
    steer = str(getattr(judged, "steer", "") or "")
    reason = str(getattr(judged, "reason", "") or "")
    text = f"查重智能体说：这条与{named}重复"
    if steer:
        text += f"，建议转向「{steer}」"
    if reason:
        text += f"。理由：{reason}"
    return text


class NoveltyAgent:
    """Judges a batch against memory, and owns the rewrite-or-drop decision.

    The object holds no per-round state: :meth:`ensure_novel` takes the five
    drafts, calls the judge, asks ``regenerate`` for rewrites, and returns what
    survived.  That keeps it usable from a test with a fake client and from the
    runner with a real one, and it keeps the memory writes in one place.

    ``embedder`` is an :class:`~.embedding.EmbeddingClient` or an object with the
    same ``embed`` / ``model`` / ``dimensions`` surface.  ``None`` means "build
    the real one from settings on first retrieval", which is the production
    path; tests inject a double so they never touch the endpoint.
    """

    def __init__(
        self,
        memory: IntuitionMemory,
        *,
        client: Any,
        regenerate: Any,
        run_id: str,
        families: Sequence[Any] = MECHANISM_FAMILIES,
        neighbour_count: int = NEIGHBOUR_COUNT,
        history_count: int = HISTORY_COUNT,
        embedder: Any | None = None,
        rewrite_attempts: int = REWRITE_ATTEMPTS,
        context_message_limit: int | None = None,
    ) -> None:
        if int(rewrite_attempts) < 1:
            raise ValueError("a rewrite ceiling below one would drop every duplicate without asking")
        self.memory = memory
        self.client = client
        self.regenerate = regenerate
        self.run_id = run_id
        self.families = tuple(families)
        self.neighbour_count = neighbour_count
        self.history_count = history_count
        self.embedder = embedder
        self.rewrite_attempts = int(rewrite_attempts)
        self.context_message_limit = (
            int(context_message_limit) if context_message_limit is not None else default_context_message_limit()
        )

    # -- retrieval ---------------------------------------------------------
    def _embedder(self) -> Any:
        if self.embedder is None:
            self.embedder = EmbeddingClient.from_settings()
        return self.embedder

    def _recall(
        self,
        drafts: Sequence[Intuition],
        *,
        also: Sequence[Neighbour] = (),
    ) -> dict[str, tuple[Neighbour, ...]]:
        """The library neighbours for each draft, by cosine over text vectors.

        A draft never retrieves itself: its id is derived from its own text, so
        a row under that id is the same idea and comparing it to itself says
        nothing.

        It does not retrieve this round's *rejected* drafts either.  Those rows
        exist so the report can name what was dropped, and so the next round can
        find them; while this round is still deciding, leaving them in the
        recall would let a rejected idea veto every later attempt at its own
        mechanism within the same round.  The exclusion is scoped to this run
        (see :meth:`IntuitionMemory.neighbour_pool`) -- a rejected row from an
        earlier round stays visible, because "this mechanism is a duplicate of
        that one" is a finding, not a discard.

        ``also`` is how a rewrite sees what it replaced.  Each attempt judges
        one regenerated draft, and the duplicate it exists to differ from has
        already been written down as ``rejected`` -- and is therefore hidden
        from the plain recall by the rule above.  Passing those rows back in
        explicitly is the difference between a rewrite that is checked against
        its original and one that is only checked against older rounds, which is
        exactly the case where a paraphrase used to come back ``novel``.
        """

        pooled: dict[str, Neighbour] = {}
        # The table's own row wins over the passed-in view when an id is in both:
        # the row carries whatever outcome was written back, the view does not.
        for row in self.memory.neighbour_pool(current_run_id=self.run_id):
            pooled.setdefault(row.intuition_id, row)
        for row in also:
            pooled.setdefault(row.intuition_id, row)
        pool = tuple(pooled.values())
        library = self._library_vectors(pool)
        queries = self._query_vectors(drafts)
        return {
            draft.intuition_id: nearest_neighbours_by_cosine(
                queries[draft.intuition_id],
                tuple((row, library[row.intuition_id]) for row in pool if row.intuition_id != draft.intuition_id),
                limit=self.neighbour_count,
            )
            for draft in drafts
        }

    def _library_vectors(self, pool: Sequence[Neighbour]) -> dict[str, np.ndarray]:
        """库里那些行的向量；缺的现算并回填。

        「缺」有两种：新增记录天然没有向量，以及文本被改过导致 ``text_hash`` 对
        不上。两种都现算——这是正常路径，不是错误。真正会报错的是接口不可用，
        :class:`~.embedding.EmbeddingUnavailable` 从 ``embed`` 一路抛出去。
        """

        if not pool:
            return {}
        embedder = self._embedder()
        store = self.memory.embedding_store
        vectors: dict[str, np.ndarray] = {}
        pending: list[tuple[Neighbour, str]] = []
        for row in pool:
            digest = text_hash(row.title, row.thesis, row.mechanism)
            cached = store.fetch(row.intuition_id, digest=digest, model=embedder.model, dimensions=embedder.dimensions)
            if cached is None:
                pending.append((row, digest))
            else:
                vectors[row.intuition_id] = cached
        if pending:
            embedded = embedder.embed([draft_text(row.title, row.thesis, row.mechanism) for row, _ in pending])
            for (row, digest), vector in zip(pending, embedded):
                store.upsert(
                    row.intuition_id,
                    vector,
                    digest=digest,
                    model=embedder.model,
                    dimensions=embedder.dimensions,
                )
                vectors[row.intuition_id] = np.asarray(vector, dtype=np.float32)
        return vectors

    def _query_vectors(self, drafts: Sequence[Intuition]) -> dict[str, np.ndarray]:
        if not drafts:
            return {}
        embedder = self._embedder()
        embedded = embedder.embed([draft_text(draft.title, draft.thesis, draft.mechanism) for draft in drafts])
        return {
            draft.intuition_id: np.asarray(vector, dtype=np.float32)
            for draft, vector in zip(drafts, embedded)
        }

    def _family_shares(self) -> dict[str, Any]:
        tags = [tuple(json.loads(row["mechanism_tags"] or "[]")) for row in self.memory.rows()]
        return mechanism_family_shares(tags, self.families)

    # -- the judge ---------------------------------------------------------
    def judge(
        self,
        drafts: Sequence[Intuition],
        *,
        also: Sequence[Intuition] = (),
        peers: Sequence[Intuition] = (),
        former_messages: Sequence[Mapping[str, str]] | None = None,
        transcript: dict[str, Any] | None = None,
    ) -> dict[str, NoveltyJudgement]:
        """One call over ``drafts``.  Never raises for a bad response.

        ``also`` are drafts to put into every recall set even though the table
        would hide them -- the originals of the rewrites being judged.  See
        :meth:`_recall` for why they are hidden and why they are needed.

        ``peers`` are the rest of the batch, listed in the prompt so the judge
        can point ``nearest_id`` at a sibling draft.  The rewrite's judgement is
        one draft at a time, so without them the judge could see the duplicate
        and have no id to answer with.  The caller leaves the slot's own original
        out of ``peers`` -- the block is「本批其它草稿」, and that original is what
        the rewrite is trying to get away from.

        ``former_messages`` is this slot's side of the conversation.  The batch
        judgement passes none: it is the first turn of the round, there is no
        dialogue before it.

        ``transcript``, when given, receives the prompt, the raw response and
        the id-to-title map the dialogue quotes from.  It is a sink rather than
        return value so the call shape stays "ids in, judgements out".
        """

        recall = self._recall(drafts, also=[_as_neighbour(draft) for draft in also])
        peer_list = tuple(drafts) + tuple(
            peer for peer in peers if peer.intuition_id not in {draft.intuition_id for draft in drafts}
        )
        prompt = judge_prompt(drafts, recall, self._family_shares(), peers=peer_list)
        fallbacks = {
            draft.intuition_id: (recall[draft.intuition_id][0].intuition_id if recall[draft.intuition_id] else "")
            for draft in drafts
        }
        titles = {row.intuition_id: row.title for rows in recall.values() for row in rows}
        titles.update({draft.intuition_id: draft.title for draft in peer_list})
        if transcript is not None:
            transcript["prompt"] = prompt
            transcript["titles"] = dict(titles)
        kwargs: dict[str, Any] = {"user_prompt": prompt, "system_prompt": _JUDGE_SYSTEM}
        if former_messages:
            kwargs["former_messages"] = list(former_messages)
        try:
            response = self.client.create(**kwargs)
            entries = parse_judgements(response)
        except Exception:  # noqa: BLE001 - the failure contract is "treat as duplicate"
            if transcript is not None:
                transcript["response"] = ""
            return {
                draft.intuition_id: NoveltyJudgement(
                    verdict=VERDICT_DUPLICATE,
                    nearest_id=fallbacks[draft.intuition_id],
                    steer="",
                    reason="查重调用失败，按重复处理",
                )
                for draft in drafts
            }
        if transcript is not None:
            transcript["response"] = str(response or "")
        return {
            draft.intuition_id: judgement_from(
                entries.get(draft.intuition_id),
                # Everything the prompt showed is a legal referent, plus the slot's
                # original: it reaches ``recall`` through ``also``, so pointing at
                # it (「又撞回原稿那个机制」) is recorded as written rather than
                # rewritten to some unrelated neighbour.
                known_ids={row.intuition_id for row in recall[draft.intuition_id]}
                | {item.intuition_id for item in peer_list},
                fallback_nearest=fallbacks[draft.intuition_id],
            )
            for draft in drafts
        }

    # -- the round ---------------------------------------------------------
    def ensure_novel(self, drafts: Sequence[Intuition]) -> NoveltyOutcome:
        """The whole intake of plan 5.1 step 2 and 7.3, with the plan's step 7.

        1. Judge the batch once (in-batch peers and memory recall together).
        2. Each duplicate is rewritten up to :data:`REWRITE_ATTEMPTS` times, one
           at a time: rewrite, judge, and only then decide whether to ask again.
           Every attempt's rewrite is written ``rejected`` before the next one is
           asked for, so the next judgement can see what was already refused.
        3. A slot that is still duplicate after the last attempt is dropped: its
           place stays empty.  No substitute is pulled from anywhere, and the
           draft is not reworded into a "variant".
        4. Survivors are written ``proposed``; the caller marks the ones it puts
           under the root ``selected``.

        The turns are kept on the returned outcome (``first_pass``,
        ``rewrites``, ``dialogue_contexts``) so the caller can report each one as
        it happened.  They are a record and not an input: nothing below reads
        them back to make a decision.
        """

        first = self.judge(drafts)
        batch = tuple(drafts)
        survivors: list[Intuition] = []
        rejected: list[Intuition] = []
        rewritten_titles: list[str] = []
        first_pass: list[Intuition] = []
        rewrites: list[tuple[Intuition, Intuition]] = []
        contexts: list[dict[str, Any]] = []
        dropped_slots = 0
        slots_rewritten = 0

        for slot, draft in enumerate(drafts):
            verdict = first[draft.intuition_id]
            judged = draft.with_verdict(
                verdict=verdict.verdict,
                nearest_id=verdict.nearest_id,
                steer=verdict.steer,
                reason=verdict.reason,
                rewritten=False,
            )
            first_pass.append(judged)
            if verdict.verdict == VERDICT_NOVEL:
                survivors.append(judged)
                continue

            slots_rewritten += 1
            # The duplicate is written before its rewrite is judged, so the
            # second pass can see the idea it was told to move away from.  Without
            # this the rewrite is judged against library rows only, and a
            # paraphrase of the same mechanism -- which is exactly what a model
            # produces when asked to "turn" -- comes back novel with nothing in
            # the recall to contradict it.  The row is provisional: the slot ends
            # up ``rejected`` if every attempt fails, and its ``nearest_id`` is
            # the neighbour the first pass named.
            self.memory.record(
                judged,
                run_id=self.run_id,
                status=STATUS_REJECTED,
                verdict=VERDICT_DUPLICATE,
                nearest_id=judged.nearest_id,
                reason=verdict.reason,
            )
            dialogue = _SlotDialogue(slot=slot, original_id=judged.intuition_id, original_title=judged.title)
            survivor = self._rewrite_until_novel(
                judged,
                batch=batch,
                dialogue=dialogue,
                rewritten_titles=rewritten_titles,
                rewrites=rewrites,
                rejected=rejected,
            )
            contexts.append({**dialogue.as_payload(), "accepted": survivor is not None})
            if survivor is not None:
                survivors.append(survivor)
            else:
                dropped_slots += 1

        statuses = self._persist(survivors)
        return NoveltyOutcome(
            accepted=tuple(
                _with_status(draft, statuses.get(draft.intuition_id, STATUS_PROPOSED)) for draft in survivors
            ),
            rejected=tuple(rejected),
            rewritten_titles=tuple(rewritten_titles),
            dropped_slots=dropped_slots,
            first_pass=tuple(first_pass),
            rewrites=tuple(rewrites),
            slots_rewritten=slots_rewritten,
            dialogue_contexts=tuple(contexts),
        )

    def _rewrite_until_novel(
        self,
        judged: Intuition,
        *,
        batch: Sequence[Intuition],
        dialogue: _SlotDialogue,
        rewritten_titles: list[str],
        rewrites: list[tuple[Intuition, Intuition]],
        rejected: list[Intuition],
    ) -> Intuition | None:
        """串行重写直到通过，或用完次数。

        Every attempt is paired with the slot's original draft in ``rewrites``
        so a reader can follow one slot down the journal, and every refused
        attempt lands in ``rejected`` -- ``dropped_slots`` counts slots, this
        list counts turns.
        """

        previous = judged
        also: list[Intuition] = [judged]
        failed: list[Intuition] = []
        seen_ids = {judged.intuition_id}
        for attempt in range(1, self.rewrite_attempts + 1):
            turn = self._rewrite_once(
                previous,
                former_messages=dialogue.messages("intuition", limit=self.context_message_limit),
                seen_ids=seen_ids,
            )
            if not turn.drafts:
                # No usable draft came back: the slot ends here.  Asking again
                # would spend a call on a request the previous one could not
                # answer, and there is nothing to judge.  The reason stays on the
                # dialogue so the journal can say why this slot stopped: without
                # it, a slot that had rewritten twice and then broke looks the
                # same as one that spent all five attempts and lost.
                dialogue.record_break(turn, attempt=attempt)
                break
            rewritten = turn.drafts[0]
            rewritten_titles.append(rewritten.title)
            seen_ids.add(rewritten.intuition_id)
            dialogue.record_intuition(turn, rewritten)
            transcript: dict[str, Any] = {}
            second = self.judge(
                (rewritten,),
                also=tuple(also),
                # 「本批其它草稿」要的是**另外四条**：正在判的这条重写稿由草稿块
                # 自己带着，这个槽位的原稿也不该再列一遍——它就是这条重写要躲开
                # 的东西。原稿仍随 ``also`` 进召回候选，排进近邻前五时照旧可以被
                # 指向（「又撞回原稿那个机制」），只是不再进这个块。
                peers=tuple(peer for peer in batch if peer.intuition_id != judged.intuition_id),
                former_messages=dialogue.messages("judge", limit=self.context_message_limit),
                transcript=transcript,
            )[rewritten.intuition_id]
            again = rewritten.with_verdict(
                verdict=second.verdict,
                nearest_id=second.nearest_id,
                steer=second.steer,
                reason=second.reason,
                rewritten=True,
            )
            rewrites.append((judged, again))
            dialogue.record_judge(transcript, again, titles=transcript.get("titles") or {})
            if second.verdict == VERDICT_NOVEL:
                return again
            # This attempt stays in the table as a rejected row: the next
            # retrieval must be able to see it, or the model can propose the
            # same paraphrase again with nothing in the recall to stop it.
            self.memory.record(
                again,
                run_id=self.run_id,
                status=STATUS_REJECTED,
                verdict=VERDICT_DUPLICATE,
                nearest_id=again.nearest_id,
                reason=second.reason,
            )
            failed.append(again)
            rejected.append(_as_rejected(again, reason=again.reason or "重写后仍与该机制重复"))
            also.append(again)
            previous = again
        if not failed:
            # Not one rewrite produced a draft, so the dropped thing is the
            # original -- the column already carries the first verdict's reason.
            rejected.append(_as_rejected(judged, reason=judged.reason or "重写未产出可用草稿"))
        return None

    # -- internals ---------------------------------------------------------
    def _rewrite_once(
        self,
        previous: Intuition,
        *,
        former_messages: Sequence[Mapping[str, str]] | None = None,
        seen_ids: Iterable[str] = (),
    ) -> RewriteTurn:
        """One rewrite call, normalised to a :class:`RewriteTurn`.

        ``regenerate`` may be :meth:`intuition.IntuitionAgent.rewrite` (which
        returns a :class:`~.intuition.RewriteTurn`), a plain callable returning
        one draft, or a scripted stand-in returning a tuple.  All three are
        accepted so a test can hand back a bare :class:`Intuition`.

        A turn with no drafts **is** the failure case, and it carries the reason:
        the parser's own sentence when the model answered something unusable, and
        a fixed sentence when there was nothing to parse.  Returning a bare
        ``None`` used to lose it, and a slot that broke after two good rewrites
        left nothing in the journal but ``dropped=True``.

        ``seen_ids`` is every id this slot has already produced, the original
        included.  A draft repeating any of them is the same idea coming back,
        and judging it would spend a call to learn nothing.
        """

        try:
            if former_messages:
                candidate = self.regenerate(previous, former_messages=list(former_messages))
            else:
                candidate = self.regenerate(previous)
        except Exception as exc:  # noqa: BLE001 - a failed rewrite costs the slot, not the round
            return RewriteTurn(error=f"the rewrite call raised {type(exc).__name__}: {exc}")
        if candidate is None:
            return RewriteTurn(error="the rewrite returned nothing")
        if isinstance(candidate, RewriteTurn):
            turn = candidate
        elif isinstance(candidate, (list, tuple)):
            turn = RewriteTurn(drafts=tuple(candidate))
        elif isinstance(candidate, Intuition):
            turn = RewriteTurn(drafts=(candidate,))
        else:
            return RewriteTurn(error=f"the rewrite returned a {type(candidate).__name__}, not a draft")
        drafts = tuple(item for item in turn.drafts if isinstance(item, Intuition))
        if not drafts:
            return RewriteTurn(
                prompt=turn.prompt,
                response=turn.response,
                error=turn.error or "the rewrite returned no usable draft",
            )
        draft = drafts[0]
        try:
            # The rewrite must still pass the structural gate; a regeneration
            # that returns a malformed Intuition object is treated as none.
            if not isinstance(draft.title, str) or not draft.mechanism_tags:
                return RewriteTurn(
                    prompt=turn.prompt,
                    response=turn.response,
                    error="the rewrite dropped a required field (title or mechanism_tags)",
                )
        except Exception:  # noqa: BLE001 - defensive: a broken candidate is a dropped slot
            return RewriteTurn(
                prompt=turn.prompt,
                response=turn.response,
                error="the rewrite returned a draft that cannot be read",
            )
        if draft.intuition_id in seen_ids or draft.intuition_id == previous.intuition_id:
            return RewriteTurn(
                prompt=turn.prompt,
                response=turn.response,
                error=(
                    "the rewrite repeated an earlier draft of this slot "
                    f"(intuition_id={draft.intuition_id}); judging it again would learn nothing"
                ),
            )
        return RewriteTurn(drafts=(draft,), prompt=turn.prompt, response=turn.response, error=turn.error)

    def _persist(self, survivors: Sequence[Intuition]) -> dict[str, str]:
        """Write the round's survivors.  Returns id -> status.

        The rejected rows are not written here: they were written as the round
        decided them (the original before its rewrite, each refused attempt
        before the next one), because the retrieval of the following call has to
        see them.  Writing them again at the end would only repeat the same
        rows.
        """

        statuses: dict[str, str] = {}
        for draft in survivors:
            self.memory.record(
                draft,
                run_id=self.run_id,
                status=STATUS_PROPOSED,
                verdict=VERDICT_NOVEL,
                nearest_id=draft.nearest_id,
            )
            statuses[draft.intuition_id] = STATUS_PROPOSED
        return statuses


def _as_neighbour(draft: Intuition) -> Neighbour:
    """A draft in the shape retrieval returns, for the rewrite's recall set.

    The outcome fields stay empty: the draft being handed over is one the
    current round has just rejected, so it has no branch result to show, and its
    ``reason`` reaches the memory table through the row it was written to, not
    through this view.
    """

    return Neighbour(
        intuition_id=draft.intuition_id,
        title=draft.title,
        thesis=draft.thesis,
        mechanism=draft.mechanism,
        mechanism_tags=draft.mechanism_tags,
        signal_source=draft.signal_source,
        signal_horizon_days=draft.signal_horizon_days,
        universe=draft.universe,
        direction=draft.direction,
        status=draft.status,
        score=0.0,
    )


def _with_status(draft: Intuition, status: str) -> Intuition:
    return Intuition(
        intuition_id=draft.intuition_id,
        title=draft.title,
        thesis=draft.thesis,
        mechanism=draft.mechanism,
        mechanism_tags=draft.mechanism_tags,
        signal_source=draft.signal_source,
        signal_horizon_days=draft.signal_horizon_days,
        universe=draft.universe,
        direction=draft.direction,
        failure_mode=draft.failure_mode,
        status=status,
        verdict=draft.verdict,
        nearest_id=draft.nearest_id,
        steer=draft.steer,
        reason=draft.reason,
        rewritten=draft.rewritten,
        extra_tags=draft.extra_tags,
    )


def mark_selected(memory: IntuitionMemory, intuitions: Iterable[Intuition]) -> tuple[Intuition, ...]:
    """Plan 7.3 step 6: the drafts that became roots are ``selected``."""

    marked: list[Intuition] = []
    for draft in intuitions:
        memory.set_status(draft.intuition_id, STATUS_SELECTED)
        marked.append(_with_status(draft, STATUS_SELECTED))
    return tuple(marked)


def _as_rejected(draft: Intuition, *, reason: str) -> Intuition:
    return Intuition(
        intuition_id=draft.intuition_id,
        title=draft.title,
        thesis=draft.thesis,
        mechanism=draft.mechanism,
        mechanism_tags=draft.mechanism_tags,
        signal_source=draft.signal_source,
        signal_horizon_days=draft.signal_horizon_days,
        universe=draft.universe,
        direction=draft.direction,
        failure_mode=draft.failure_mode,
        status=STATUS_REJECTED,
        verdict=VERDICT_DUPLICATE,
        nearest_id=draft.nearest_id,
        steer=draft.steer,
        reason=reason,
        rewritten=draft.rewritten,
        extra_tags=draft.extra_tags,
    )
