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

Retrieval is literal, not vectorised (plan 7.1): tag overlap first, character
bigram similarity over title and thesis second, top 5.  For Chinese, bigrams
over characters are a workable stand-in for a tokeniser, and the plan chose them
so that adding an embedding backend later replaces this function alone while the
judge contract stays put.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    Intuition,
    IntuitionFormatError,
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

# Tags count for this much before bigram similarity is added.  A tag match is a
# mechanism statement; a shared bigram is a shared word.  The plan orders the two
# signals that way ("先按机制标签重合度排序，再用...二元组相似度补足"), and the
# weights below are that ordering, not a tuned parameter.
TAG_WEIGHT = 1.0
BIGRAM_WEIGHT = 0.5

BIGRAM_SIZE = 2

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
    """

    present = {row["name"] for row in connection.execute("PRAGMA table_info(intuitions)")}
    for name, ddl in _ADDED_COLUMNS:
        if name not in present:
            connection.execute(f"ALTER TABLE intuitions ADD COLUMN {ddl}")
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

    @property
    def tag_overlap(self) -> tuple[str, ...]:
        return self.mechanism_tags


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
    """

    accepted: tuple[Intuition, ...]
    rejected: tuple[Intuition, ...]
    rewritten_titles: tuple[str, ...]
    dropped_slots: int
    first_pass: tuple[Intuition, ...] = ()
    rewrites: tuple[tuple[Intuition, Intuition], ...] = ()

    @property
    def count(self) -> int:
        return len(self.accepted)


class IntuitionMemory:
    """The SQLite table.  One connection per instance, opened lazily."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_memory_path()
        self._connection: sqlite3.Connection | None = None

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
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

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


def bigrams(text: str) -> set[str]:
    """Character bigrams of a string, punctuation and spaces dropped.

    Dropping whitespace and ASCII punctuation means ``PE 分位`` and ``PE分位``
    share their bigrams, and Chinese needs nothing more than that.  A one-
    character string yields itself, so a short title still contributes one
    signal instead of vanishing.
    """

    cleaned = re.sub(r"[\s\W_]+", "", text or "", flags=re.UNICODE)
    if len(cleaned) < BIGRAM_SIZE:
        return {cleaned} if cleaned else set()
    return {cleaned[index : index + BIGRAM_SIZE] for index in range(len(cleaned) - BIGRAM_SIZE + 1)}


def bigram_similarity(left: str, right: str) -> float:
    """Dice coefficient over character bigrams: 0 disjoint, 1 identical."""

    first, second = bigrams(left), bigrams(right)
    if not first or not second:
        return 0.0
    return 2.0 * len(first & second) / (len(first) + len(second))


def retrieval_score(
    draft_tags: Sequence[str],
    draft_text: str,
    neighbour: Neighbour,
) -> float:
    """Tag overlap plus bigram similarity, in the plan's ordering.

    Tag overlap is the Jaccard ratio rather than the raw count so that a row
    carrying four tags cannot outrank a row carrying two that agree with the
    draft completely.
    """

    tags = set(draft_tags)
    other = set(neighbour.mechanism_tags)
    overlap = len(tags & other) / len(tags | other) if (tags or other) else 0.0
    text = bigram_similarity(draft_text, f"{neighbour.title}{neighbour.thesis}")
    return TAG_WEIGHT * overlap + BIGRAM_WEIGHT * text


def nearest_neighbours(
    tags: Sequence[str],
    text: str,
    pool: Sequence[Neighbour],
    *,
    limit: int = NEIGHBOUR_COUNT,
) -> tuple[Neighbour, ...]:
    """The ``limit`` most similar rows, best first.

    Ties break on id so that a fixed table always yields a fixed ranking --
    the rejection rate is a tracked number, and a retrieval order that shuffles
    between runs would make it move for no reason.
    """

    scored = []
    for neighbour in pool:
        score = retrieval_score(tags, text, neighbour)
        scored.append(
            Neighbour(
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
        )
    scored.sort(key=lambda item: (-item.score, item.intuition_id))
    return tuple(scored[:limit])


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


def judge_prompt(
    drafts: Sequence[Intuition],
    neighbours: Mapping[str, Sequence[Neighbour]],
    pairs: Mapping[str, set[str]],
) -> str:
    """The batch judgement prompt: every draft, its recall set, its in-batch peers."""

    blocks: list[str] = []
    for index, draft in enumerate(drafts, start=1):
        recalled = neighbours.get(draft.intuition_id, ())
        # Mechanism only, deliberately: plan 7.2 says the judge dedups by
        # mechanism and not by result (「查重智能体只按机制判重，不按结果判重」).
        # The recalled rows carry ``best_q`` / ``gate_passed``, and printing them
        # here would let a mechanism that scored badly come back ``novel`` simply
        # because being different from a failure looks attractive.
        recall_text = "\n".join(
            f"    [{row.intuition_id}] {row.title}｜标签 {'/'.join(row.mechanism_tags)}｜{row.mechanism}"
            for row in recalled
        )
        peers = sorted(pairs.get(draft.intuition_id, set()))
        peer_text = "、".join(peers) if peers else "无"
        blocks.append(
            f"草稿 {index}（id={draft.intuition_id}）\n"
            f"  标题：{draft.title}\n"
            f"  论点：{draft.thesis}\n"
            f"  机制：{draft.mechanism}\n"
            f"  机制标签：{'/'.join(draft.mechanism_tags)}\n"
            f"  信号来源：{draft.signal_source}｜衰减期 {draft.signal_horizon_days} 天\n"
            f"  本轮内部标签相近的草稿：{peer_text}\n"
            f"  库内最近邻：\n{recall_text or '    无'}"
        )
    return (
        "下面是一轮新提出的直觉草稿，以及记忆库里与它们最相似的历史直觉。\n"
        "请逐条判断：这条草稿与某条历史直觉（或本轮另一条草稿）是否在讲同一个经济机制。\n\n"
        f"{'\n\n'.join(blocks)}\n\n"
        "判定口径：\n"
        "- duplicate：同一个经济机制。换实现、换持有期、换股票池、换因子表达式都算同一个机制。\n"
        "- novel：机制不同，或者虽然有共同标签但赚的是另一种钱。\n"
        "每条只返回一个判定。判为 duplicate 时给出 nearest_id（必须来自上面列出的 id）"
        "和 steer（建议转向的机制族，用一句话说清该往哪里想）。\n\n"
        '返回 JSON 数组，每条对应一个草稿：\n'
        '[{"intuition_id": "...", "verdict": "duplicate|novel", '
        '"nearest_id": "..." | "", "reason": "一句话理由", "steer": "..." | ""}]'
    )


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


class NoveltyAgent:
    """Judges a batch against memory, and owns the rewrite-or-drop decision.

    The object holds no per-round state: :meth:`ensure_novel` takes the five
    drafts, calls the judge, asks ``regenerate`` for rewrites, and returns what
    survived.  That keeps it usable from a test with a fake client and from the
    runner with a real one, and it keeps the memory writes in one place.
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
    ) -> None:
        self.memory = memory
        self.client = client
        self.regenerate = regenerate
        self.run_id = run_id
        self.families = tuple(families)
        self.neighbour_count = neighbour_count
        self.history_count = history_count

    def _recall(
        self,
        drafts: Sequence[Intuition],
        *,
        also: Sequence[Neighbour] = (),
    ) -> dict[str, tuple[Neighbour, ...]]:
        """The library neighbours for each draft, one query per draft.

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

        ``also`` is how a rewrite sees what it replaced.  The second pass judges
        one regenerated draft, and the duplicate it exists to differ from has
        already been written down as ``rejected`` -- and is therefore hidden
        from the plain recall by the rule above.  Passing that row back in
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
        return {
            draft.intuition_id: nearest_neighbours(
                draft.mechanism_tags,
                f"{draft.title}{draft.thesis}",
                tuple(row for row in pool if row.intuition_id != draft.intuition_id),
                limit=self.neighbour_count,
            )
            for draft in drafts
        }

    def judge(
        self,
        drafts: Sequence[Intuition],
        *,
        also: Sequence[Intuition] = (),
    ) -> dict[str, NoveltyJudgement]:
        """One batch call.  Never raises for a bad response; reports duplicates.

        ``also`` are drafts to put into every recall set even though the table
        would hide them -- the originals of the rewrites being judged.  See
        :meth:`_recall` for why they are hidden and why they are needed.
        """

        recall = self._recall(drafts, also=[_as_neighbour(draft) for draft in also])
        pairs = _peer_pairs(drafts)
        prompt = judge_prompt(drafts, recall, pairs)
        try:
            response = self.client.create(user_prompt=prompt, system_prompt=_JUDGE_SYSTEM)
            entries = parse_judgements(response)
        except Exception:  # noqa: BLE001 - the failure contract is "treat as duplicate"
            return {
                draft.intuition_id: NoveltyJudgement(
                    verdict=VERDICT_DUPLICATE,
                    nearest_id=recall[draft.intuition_id][0].intuition_id if recall[draft.intuition_id] else "",
                    steer="",
                    reason="查重调用失败，按重复处理",
                )
                for draft in drafts
            }
        return {
            draft.intuition_id: judgement_from(
                entries.get(draft.intuition_id),
                known_ids=[row.intuition_id for row in recall[draft.intuition_id]],
                fallback_nearest=recall[draft.intuition_id][0].intuition_id if recall[draft.intuition_id] else "",
            )
            for draft in drafts
        }

    def ensure_novel(self, drafts: Sequence[Intuition]) -> NoveltyOutcome:
        """The whole intake of plan 5.1 step 2 and 7.3.

        1. Judge the batch (in-batch peers and memory recall together -- one call).
        2. Each duplicate gets one rewrite, told which mechanisms are taken.
        3. A rewrite that the second judgement still calls duplicate is dropped:
           its slot stays empty.  No substitute is pulled from anywhere, and the
           draft is not reworded into a "variant".
        4. Survivors are written ``proposed``; the caller marks the ones it puts
           under the root ``selected``.  Doubles are written ``rejected``.

        The two passes are also kept on the returned outcome (``first_pass``,
        ``rewrites``) so the caller can report each turn as it happened.  That is
        a record and not an input: nothing below reads either tuple, and a caller
        that ignores them gets exactly the intake it got before they existed.
        """

        first = self.judge(drafts)
        survivors: list[Intuition] = []
        rejected: list[Intuition] = []
        rejected_reasons: dict[str, str] = {}
        rewritten_titles: list[str] = []
        # The intake's own record of the two passes.  Collected here, next to
        # the branches that already make the decisions, rather than
        # reconstructed by the caller from the survivors: a rewritten draft that
        # was then dropped appears in neither ``accepted`` nor ``rewritten_titles``
        # in a way a reader can pair up, and its first-pass verdict is gone.
        first_pass: list[Intuition] = []
        rewrites: list[tuple[Intuition, Intuition]] = []

        for draft in drafts:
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

            rewritten = self._rewrite(judged)
            if rewritten is None:
                rejected.append(_as_rejected(judged, reason=judged.reason or "重写未产出可用草稿"))
                # The column gets the judge's sentence, not the sentence above:
                # the latter is this module explaining a dropped slot, and the
                # table is read back as evidence of what the gate decided.
                rejected_reasons[judged.intuition_id] = verdict.reason
                continue
            rewritten_titles.append(rewritten.title)
            # The duplicate is written before its rewrite is judged, so the
            # second pass can see the idea it was told to move away from.  Without
            # this the rewrite is judged against library rows only, and a
            # paraphrase of the same mechanism -- which is exactly what a model
            # produces when asked to "turn" -- comes back novel with nothing in
            # the recall to contradict it.  The row is provisional: the slot ends
            # up ``rejected`` if the rewrite also fails, and its ``nearest_id`` is
            # the neighbour the first pass named.
            self.memory.record(
                judged,
                run_id=self.run_id,
                status=STATUS_REJECTED,
                verdict=VERDICT_DUPLICATE,
                nearest_id=judged.nearest_id,
                reason=verdict.reason,
            )
            second = self.judge((rewritten,), also=(judged,))[rewritten.intuition_id]
            again = rewritten.with_verdict(
                verdict=second.verdict,
                nearest_id=second.nearest_id,
                steer=second.steer,
                reason=second.reason,
                rewritten=True,
            )
            rewrites.append((judged, again))
            if second.verdict == VERDICT_NOVEL:
                survivors.append(again)
            else:
                rejected.append(
                    _as_rejected(
                        again,
                        reason=again.reason or "重写后仍与该机制重复",
                    )
                )
                rejected_reasons[again.intuition_id] = second.reason
                continue

        statuses = self._persist(survivors, rejected, reasons=rejected_reasons)
        return NoveltyOutcome(
            accepted=tuple(
                _with_status(draft, statuses.get(draft.intuition_id, STATUS_PROPOSED)) for draft in survivors
            ),
            rejected=tuple(rejected),
            rewritten_titles=tuple(rewritten_titles),
            dropped_slots=len(rejected),
            first_pass=tuple(first_pass),
            rewrites=tuple(rewrites),
        )

    # -- internals ---------------------------------------------------------
    def _rewrite(self, duplicate: Intuition) -> Intuition | None:
        try:
            candidate = self.regenerate(duplicate)
        except Exception:  # noqa: BLE001 - a failed rewrite costs the slot, not the round
            return None
        if candidate is None:
            return None
        if isinstance(candidate, (list, tuple)):
            candidate = next(iter(candidate), None)
        if not isinstance(candidate, Intuition):
            return None
        try:
            # The rewrite must still pass the structural gate; a regeneration
            # that returns a malformed Intuition object is treated as none.
            if not isinstance(candidate.title, str) or not candidate.mechanism_tags:
                return None
        except Exception:  # noqa: BLE001 - defensive: a broken candidate is a dropped slot
            return None
        if candidate.intuition_id == duplicate.intuition_id:
            # Same idea back again, before even asking the judge: the rewrite
            # loop would otherwise spend a second judgement on an identical row.
            return None
        return candidate

    def _persist(
        self,
        survivors: Sequence[Intuition],
        rejected: Sequence[Intuition],
        *,
        reasons: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Write the round's intake.  Returns id -> status for the survivors.

        ``reasons`` carries the judge's rejection sentence per draft.  It is a
        side channel rather than ``draft.reason`` because the returned
        :class:`Intuition` objects are given a standing explanation of the drop
        ("重写后仍与该机制重复") when the judge wrote none, and that sentence is
        this module's, not the gate's.
        """

        lookup = reasons or {}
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
        for draft in rejected:
            self.memory.record(
                draft,
                run_id=self.run_id,
                status=STATUS_REJECTED,
                verdict=VERDICT_DUPLICATE,
                nearest_id=draft.nearest_id,
                reason=lookup.get(draft.intuition_id, ""),
            )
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


def _peer_pairs(drafts: Sequence[Intuition]) -> dict[str, set[str]]:
    pairs: dict[str, set[str]] = {draft.intuition_id: set() for draft in drafts}
    for left in range(len(drafts)):
        for right in range(left + 1, len(drafts)):
            first, second = drafts[left], drafts[right]
            if set(first.mechanism_tags) & set(second.mechanism_tags):
                pairs[first.intuition_id].add(second.intuition_id)
                pairs[second.intuition_id].add(first.intuition_id)
    return pairs
