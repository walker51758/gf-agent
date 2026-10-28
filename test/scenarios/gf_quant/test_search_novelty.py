"""The memory table and the strict deduplication over it.

Three things are being pinned, and only one of them is about the model.

The first is the *schema*: three statuses, two verdicts, no variants.  A table
that quietly grew a ``variant`` row would let a renamed holding period look like
a new branch, which is exactly the inflation plan 7.3 step 5 refuses.

The second is the *retrieval contract*.  Neighbours are the five highest cosines
over 「标题+论点+机制」 embeddings, ties break on id, and a mechanism phrased in
different words still comes back first -- that last one is the whole point of the
change, so it is tested with a real pair of the library's own drafts rather than
with a toy.

The third is the *fail-closed* contract.  A judge that returns garbage, times out,
or names a neighbour it was never shown cannot make an intuition look novel, and
an embedding endpoint that is down stops the round instead of quietly degrading
to something that looks like dedup.  Every one of those cases is asserted by its
outcome, not by a log line.

No test touches the network: the judge is a scripted callable and the embedder is
a deterministic hash.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3

import numpy as np
import pytest

from rdagent.scenarios.gf_quant.strategy.search.embedding import (
    MAX_BATCH_SIZE,
    EmbeddingUnavailable,
    draft_text,
    text_hash,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    Intuition,
    IntuitionAgent,
    history_prompt_block,
    parse_intuitions,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import (
    NEIGHBOUR_COUNT,
    REWRITE_ATTEMPTS,
    STATUS_PROPOSED,
    STATUS_REJECTED,
    STATUS_SELECTED,
    STATUSES,
    VERDICT_DUPLICATE,
    VERDICT_NOVEL,
    VERDICTS,
    IntuitionMemory,
    Neighbour,
    NoveltyAgent,
    default_memory_path,
    judge_prompt,
    judgement_from,
    mechanism_family_shares,
    nearest_neighbours_by_cosine,
    parse_judgements,
)


# --- fixtures ----------------------------------------------------------------


def _payload(index: int, *, tags: list[str] | None = None, title: str | None = None) -> dict[str, object]:
    return {
        "title": title or f"第{index}号直觉：存货周转与毛利率背离",
        "thesis": f"第{index}号论点：库存上升而毛利率下滑时，分析师下修往往滞后一个季度。",
        "mechanism": f"分析师跟踪存在时滞，库存上升的公司不会立刻被下调预期。序号{index}",
        "mechanism_tags": tags if tags is not None else ["inventory_cycle", "info_diffusion"],
        "signal_source": "财务报表与价格",
        "signal_horizon_days": 60,
        "universe": "全部 A 股",
        "direction": "long_short",
        "failure_mode": "库存上升样本里下修与毛利率下滑同时发生即为反证。",
    }


def _drafts(count: int = 5, *, tags: list[str] | None = None) -> tuple[Intuition, ...]:
    return parse_intuitions(json.dumps([_payload(index, tags=tags) for index in range(count)], ensure_ascii=False))


def _rewrites(count: int = REWRITE_ATTEMPTS) -> tuple[Intuition, ...]:
    """``count`` distinct redirects of draft 0.

    Distinct title *and* mechanism on every one: the id is a hash of the two, so
    a rewrite that reuses either would collide with an earlier attempt and be
    dropped by the "same idea came back" rule instead of by the judge -- which
    would make a five-attempt test silently measure the wrong thing.
    """

    made: list[Intuition] = []
    for index in range(count):
        payload = _payload(0)
        payload["title"] = f"限电窗口下的高耗能行业毛利压缩（第{index}次改道）"
        payload["thesis"] = f"第{index}次改道：限电政策集中落地时，高耗能企业的产量与毛利先于分析师下调出现压缩。"
        payload["mechanism"] = f"第{index}次改道：政策冲击沿用电成本传导，卖方对产能利用率的修订滞后于公告。"
        payload["mechanism_tags"] = ["policy_and_regulation", "seasonality"]
        payload["signal_source"] = "行业用电与财务报表"
        (draft,) = parse_intuitions(json.dumps([payload], ensure_ascii=False))
        made.append(draft)
    return tuple(made)


def _memory(tmp_path) -> IntuitionMemory:
    return IntuitionMemory(tmp_path / "intuitions.sqlite")


class _HashEmbedder:
    """Deterministic unit vectors, no network.

    Each text hashes to a pseudo-random direction, so unrelated texts are
    near-orthogonal -- what a real 1024-dimension embedding does.  ``aliases``
    lets one test declare two differently-worded texts to be the same concept,
    which is the only way to test "meaning, not wording" without an endpoint.
    """

    def __init__(self, *, dimensions: int = 64, aliases: dict[str, str] | None = None) -> None:
        self.model = "fake-embedding"
        self.dimensions = dimensions
        self.batch_size = MAX_BATCH_SIZE
        self.aliases = dict(aliases or {})
        self.texts: list[str] = []
        self.calls = 0

    def vector(self, text: str) -> list[float]:
        key = self.aliases.get(str(text), str(text))
        seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
        raw = np.random.default_rng(seed).normal(size=self.dimensions)
        return (raw / np.linalg.norm(raw)).tolist()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts.extend(texts)
        return [self.vector(text) for text in texts]

    def as_payload(self) -> dict:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
            "calls": self.calls,
            "batches": self.calls,
            "texts_sent": len(self.texts),
            "cache_hits": 0,
            "retries": 0,
            "failures": 0,
            "last_error": "",
            "reason": None,
        }


def _draft_blocks(prompt: str) -> list[str]:
    """Split a judge prompt into one block per draft.

    Each block runs from its ``草稿 N（id=...）`` header to the next one, which
    makes "what did *this* draft retrieve" a question with one answer instead of
    a substring search over the whole prompt.
    """

    markers = list(re.finditer(r"草稿 \d+（id=[^）]+）", prompt))
    assert markers, "the prompt has no draft blocks"
    blocks: list[str] = []
    for index, match in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(prompt)
        blocks.append(prompt[match.start() : end])
    return blocks


def _recalled_ids(block: str) -> list[str]:
    """The ids listed under the block's ``库内最近邻`` heading."""

    section = block.split("库内最近邻", 1)[1]
    return re.findall(r"\[([^\]\s]+)\]", section)


class _Judge:
    """Scripted judge: one response per call, prompts and histories recorded."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.histories: list[list[dict]] = []

    def create(self, *, user_prompt: str, system_prompt: str, former_messages=None, **_: object) -> str:
        self.prompts.append(user_prompt)
        self.histories.append(list(former_messages or ()))
        if not self.responses:
            raise AssertionError("judge called more times than scripted")
        return self.responses.pop(0)


class _MirrorJudge:
    """Answers for exactly the ids the prompt shows, one step per call.

    A rewritten draft is parsed with a salt (``IntuitionAgent.rewrite`` passes
    ``salt="rewrite"``), so its id is not the one the redirect object carries
    before the call.  A judge that read its answer from a precomputed id would
    therefore answer about a draft nobody asked it about -- this double reads the
    ids out of the prompt, which is what the real model does.

    ``plan`` has one entry per call: a verdict string applied to every draft in
    that prompt, or a mapping from id to verdict.
    """

    def __init__(self, plan: list) -> None:
        self.plan = list(plan)
        self.prompts: list[str] = []
        self.histories: list[list[dict]] = []

    def create(self, *, user_prompt: str, system_prompt: str, former_messages=None, **_: object) -> str:
        self.prompts.append(user_prompt)
        self.histories.append(list(former_messages or ()))
        if not self.plan:
            raise AssertionError("judge called more times than scripted")
        step = self.plan.pop(0)
        ids = re.findall(r"草稿 \d+（id=([^）]+)）", user_prompt)
        assert ids, "the prompt shows no draft block"
        entries = []
        for intuition_id in ids:
            verdict = step if isinstance(step, str) else step.get(intuition_id, "novel")
            entries.append(
                {
                    "intuition_id": intuition_id,
                    "verdict": verdict,
                    "nearest_id": "",
                    "reason": "r",
                    "steer": "s" if verdict == "duplicate" else "",
                }
            )
        return json.dumps(entries, ensure_ascii=False)


def _judge_json(verdicts: list[tuple[str, str]], *, nearest: dict[str, str] | None = None) -> str:
    named = nearest or {}
    return json.dumps(
        [
            {
                "intuition_id": iid,
                "verdict": verdict,
                "nearest_id": named.get(iid, "") if verdict == "duplicate" else "",
                "reason": "r",
                "steer": "s" if verdict == "duplicate" else "",
            }
            for iid, verdict in verdicts
        ],
        ensure_ascii=False,
    )


def _agent(
    memory,
    judge: _Judge,
    regenerate=None,
    run_id: str = "run1",
    embedder=None,
    **kwargs: object,
) -> NoveltyAgent:
    return NoveltyAgent(
        memory,
        client=judge,
        regenerate=regenerate or (lambda draft, **_: None),
        run_id=run_id,
        embedder=embedder or _HashEmbedder(),
        **kwargs,
    )


# --- the schema --------------------------------------------------------------


#: The table as it was written before ``reason`` existed.  Frozen here on
#: purpose: the migration is tested against the shape that is actually on disk
#: in the memory file, not against the current ``_SCHEMA`` minus a string.
_LEGACY_SCHEMA = """
CREATE TABLE intuitions (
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
    best_q             REAL,
    gate_passed        INTEGER
);
"""


def test_status_and_verdict_are_closed_enumerations_without_a_variant() -> None:
    assert STATUSES == ("proposed", "selected", "rejected")
    assert "variant" not in STATUSES
    assert VERDICTS == ("duplicate", "novel")


def test_store_round_trips_every_plan_field(tmp_path) -> None:
    memory = _memory(tmp_path)
    (draft,) = _drafts(1)
    memory.record(draft, run_id="run1", status=STATUS_PROPOSED, verdict=VERDICT_NOVEL)
    memory.write_branch_result(draft.intuition_id, best_q=0.031, gate_passed=True)

    rows = memory.rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["intuition_id"] == draft.intuition_id
    assert row["run_id"] == "run1"
    assert row["title"] == draft.title
    assert row["thesis"] == draft.thesis
    assert row["mechanism"] == draft.mechanism
    assert json.loads(row["mechanism_tags"]) == list(draft.mechanism_tags)
    assert row["signal_source"] == draft.signal_source
    assert row["signal_horizon_days"] == 60
    assert row["universe"] == draft.universe
    assert row["direction"] == "long_short"
    assert row["status"] == "proposed"
    assert row["verdict"] == "novel"
    assert row["best_q"] == pytest.approx(0.031)
    assert row["gate_passed"] == 1
    assert row["created_at"]
    memory.close()


def test_store_survives_reopening(tmp_path) -> None:
    path = tmp_path / "intuitions.sqlite"
    (draft,) = _drafts(1)
    with IntuitionMemory(path) as memory:
        memory.record(draft, run_id="run1")
    with IntuitionMemory(path) as memory:
        assert memory.count() == 1
        assert memory.recent_history()[0].title == draft.title


def test_sqlite_refuses_a_status_outside_the_closed_set(tmp_path) -> None:
    memory = _memory(tmp_path)
    memory.connect()
    with pytest.raises(sqlite3.IntegrityError):
        memory._connection.execute(  # noqa: SLF001 - the constraint is the subject
            "INSERT INTO intuitions (intuition_id, run_id, created_at, title, thesis, mechanism, mechanism_tags,"
            " signal_source, signal_horizon_days, universe, direction, status, nearest_id, verdict)"
            " VALUES ('x','r','now','t','a long enough thesis','m','[]','s',1,'u','long_short','variant','','novel')"
        )
    memory.close()


def test_python_writer_refuses_an_unknown_status_or_verdict(tmp_path) -> None:
    memory = _memory(tmp_path)
    (draft,) = _drafts(1)
    with pytest.raises(ValueError):
        memory.record(draft, run_id="run1", status="variant")
    with pytest.raises(ValueError):
        memory.record(draft, run_id="run1", verdict="maybe")
    memory.close()


def test_default_path_is_under_the_ignored_memory_directory() -> None:
    path = default_memory_path()
    assert path.name == "intuitions.sqlite"
    assert path.parent.name == "intuition_memory"
    assert "git_ignore_folder" in path.parts


def test_an_old_memory_file_gains_the_reason_column_without_losing_rows(tmp_path) -> None:
    """The migration, against a file that predates the column.

    Rebuilding the table would be the one operation that can lose the rows the
    table exists to keep, so the check is both that the column arrives and that
    the row -- including its back-filled outcome -- is still there afterwards.
    The vector table is created by the same open, which is why it is asserted
    here too: an old file has no ``intuitions_embeddings`` and must gain it
    without a second migration path.
    """

    path = tmp_path / "intuitions.sqlite"
    legacy = sqlite3.connect(str(path))
    legacy.executescript(_LEGACY_SCHEMA)
    legacy.execute(
        "INSERT INTO intuitions (intuition_id, run_id, created_at, title, thesis, mechanism, mechanism_tags,"
        " signal_source, signal_horizon_days, universe, direction, status, nearest_id, verdict, best_q, gate_passed)"
        " VALUES ('int_legacy','run0','2026-01-01T00:00:00+00:00','库存积压与应计异象',"
        "'库存上升而毛利率下滑时，分析师下修滞后一个季度。','分析师跟踪存在时滞。','[\"inventory_cycle\"]',"
        "'财务报表',60,'全部 A 股','long_short','rejected','int_000','duplicate',0.017,1)"
    )
    legacy.commit()
    legacy.close()

    with IntuitionMemory(path) as memory:
        columns = {row["name"] for row in memory.connect().execute("PRAGMA table_info(intuitions)")}
        assert "reason" in columns
        (row,) = memory.rows()
        assert row["intuition_id"] == "int_legacy"
        # A row written before the column existed has no reason to show; SQLite
        # fills the declared default, so it reads empty rather than NULL.
        assert row["reason"] == ""
        assert row["best_q"] == pytest.approx(0.017)
        assert row["gate_passed"] == 1
        # The vector table arrived with the same open, empty.
        assert memory.embedding_store.count() == 0

    # Opening again is the ordinary path, and the migration must be a no-op
    # there -- a second ALTER TABLE on an existing column raises.
    with IntuitionMemory(path) as memory:
        assert memory.count() == 1
        assert memory.recent_history()[0].reason == ""


# --- retrieval ---------------------------------------------------------------


def _neighbour(index: int, *, title: str = "", thesis: str = "库存与毛利的关系", mechanism: str = "机制说明", tags=("inventory_cycle",)) -> Neighbour:
    return Neighbour(
        intuition_id=f"int_{index:03d}",
        title=title or f"历史直觉{index}",
        thesis=thesis,
        mechanism=mechanism,
        mechanism_tags=tuple(tags),
        signal_source="财务报表",
        signal_horizon_days=60,
        universe="全部 A 股",
        direction="long_short",
        status="proposed",
        score=0.0,
    )


def test_equal_cosines_break_ties_on_the_intuition_id() -> None:
    """A fixed table must give a fixed ranking, or the rejection rate moves."""

    pool = [
        (_neighbour(2), [1.0, 0.0]),
        (_neighbour(0), [1.0, 0.0]),
        (_neighbour(1), [1.0, 0.0]),
    ]
    ranked = nearest_neighbours_by_cosine([1.0, 0.0], pool)
    assert [row.intuition_id for row in ranked] == ["int_000", "int_001", "int_002"]


def test_retrieval_keeps_the_five_row_limit() -> None:
    pool = [(_neighbour(index), [1.0, 0.0]) for index in range(9)]
    ranked = nearest_neighbours_by_cosine([1.0, 0.0], pool)
    assert len(ranked) == NEIGHBOUR_COUNT == 5


def test_the_score_is_the_cosine() -> None:
    pool = [(_neighbour(0), [1.0, 0.0]), (_neighbour(1), [0.0, 1.0])]
    ranked = nearest_neighbours_by_cosine([1.0, 0.0], pool)
    assert ranked[0].score == pytest.approx(1.0)
    assert ranked[1].score == pytest.approx(0.0)
    assert ranked[0].intuition_id == "int_000"


def test_semantic_retrieval_puts_a_differently_worded_same_mechanism_first(tmp_path) -> None:
    """The core acceptance: meaning, not wording, decides the ranking.

    The pair is the library's own -- 「行业龙头先动」 and 「行业内龙头基本面领先」
    are one mechanism said two ways.  They share almost no characters and no
    mechanism tags, so the tag-Jaccard/bigram scorer this change replaces ranked
    the right answer 15th.  Here the two texts are declared to embed to the same
    direction, and the neighbour has the *highest* id, so a ranking that fell
    back to tags or to id order would put it last instead of first.
    """

    follow_payload = {
        "title": "行业内龙头基本面领先",
        "thesis": "龙头公司的盈利与现金流改善之后，同行业其他公司的基本面才逐步跟上。",
        "mechanism": "行业内部的领先滞后关系来自订单与产能的分配顺序，而非分析师覆盖的密度。",
        "mechanism_tags": ["supply_chain", "ownership_and_trading"],
        "signal_source": "财务报表与行业分类",
        "signal_horizon_days": 120,
        "universe": "全部 A 股",
        "direction": "long_short",
        "failure_mode": "若龙头与同行的盈利差在同期同时见顶，则领先关系不成立。",
    }
    (follow,) = parse_intuitions(json.dumps([follow_payload], ensure_ascii=False))

    leader_title = "行业龙头先动，同行随后跟随"
    leader_thesis = "行业内龙头公司的基本面先改善，其余公司在一到两个季度之后才跟上。"
    leader_mechanism = "资金与订单先流向龙头，信息扩散让同行业其它公司滞后再被重新定价。"
    leader = Intuition(
        intuition_id="int_900",
        title=leader_title,
        thesis=leader_thesis,
        mechanism=leader_mechanism,
        mechanism_tags=("info_diffusion",),
        signal_source="财务报表",
        signal_horizon_days=60,
        universe="全部 A 股",
        direction="long_short",
        failure_mode="同一机制换个说法即为反证。",
    )
    # The two texts share no mechanism tag, which is why the old scorer missed.
    assert not set(follow.mechanism_tags) & set(leader.mechanism_tags)

    memory = _memory(tmp_path)
    for index in range(5):
        memory.record(parse_intuitions(json.dumps([_payload(index)], ensure_ascii=False))[0], run_id="run0")
    memory.record(leader, run_id="run0")
    embedded = _HashEmbedder(
        aliases={
            draft_text(leader_title, leader_thesis, leader_mechanism): draft_text(
                follow.title, follow.thesis, follow.mechanism
            )
        }
    )
    # Written after ``record`` because recording a row clears its vector.
    memory.embedding_store.upsert(
        leader.intuition_id,
        embedded.vector(draft_text(leader_title, leader_thesis, leader_mechanism)),
        digest=text_hash(leader_title, leader_thesis, leader_mechanism),
        model=embedded.model,
        dimensions=embedded.dimensions,
    )

    agent = _agent(memory, _Judge([]), embedder=embedded, run_id="run9")
    ranked = agent._recall((follow,))[follow.intuition_id]  # noqa: SLF001 - the retrieval is the subject
    assert ranked[0].intuition_id == leader.intuition_id
    assert ranked[0].score > 0.99
    memory.close()


# --- the judge ---------------------------------------------------------------


def test_judge_prompt_shows_drafts_recall_and_the_batch() -> None:
    drafts = _drafts(2)
    recall = {
        drafts[0].intuition_id: (_neighbour(0, title="存货周转与毛利率背离"),),
        drafts[1].intuition_id: (),
    }
    prompt = judge_prompt(drafts, recall)
    assert drafts[0].title in prompt
    assert "int_000" in prompt
    assert drafts[1].intuition_id in prompt
    assert "duplicate" in prompt and "novel" in prompt


def test_the_draft_block_carries_title_thesis_and_mechanism_and_nothing_else() -> None:
    """Tags, signal source and decay period are gone: dedup is not about them."""

    drafts = _drafts(1)
    prompt = judge_prompt(drafts, {drafts[0].intuition_id: ()})
    assert drafts[0].title in prompt
    assert drafts[0].thesis in prompt
    assert drafts[0].mechanism in prompt
    for gone in ("机制标签", "信号来源", "衰减期"):
        assert gone not in prompt, gone


def test_recall_rows_keep_their_id_and_lose_their_tags() -> None:
    drafts = _drafts(1)
    recall = {drafts[0].intuition_id: (_neighbour(7, title="存货积压与现金流转弱"),)}
    prompt = judge_prompt(drafts, recall)
    assert "[int_007]" in prompt
    assert "存货积压与现金流转弱" in prompt
    assert "标签 " not in prompt


def test_the_prompt_carries_the_family_distribution_and_the_over_100_note() -> None:
    """A record may carry 2-4 tags, so the shares sum past 100%; the prompt must say so."""

    shares = mechanism_family_shares(
        [("inventory_cycle", "info_diffusion"), ("inventory_cycle", "earnings_quality"), ("earnings_quality",)]
    )
    drafts = _drafts(1)
    prompt = judge_prompt(drafts, {drafts[0].intuition_id: ()}, shares)
    assert "全库机制族累计占比" in prompt
    assert "inventory_cycle" in prompt
    assert "66.7%" in prompt or "66.6%" in prompt
    assert "大于 100%" in prompt
    assert "清单之外的族" in prompt
    assert "识别已被挖过很多次的族" in prompt


def test_the_prompt_lists_the_whole_batch_each_with_its_own_id() -> None:
    """Five drafts, no tag-overlap pre-filter: the agent decides who clashes."""

    drafts = _drafts(5, tags=["inventory_cycle", "info_diffusion"])
    prompt = judge_prompt(drafts, {draft.intuition_id: () for draft in drafts}, peers=drafts)
    blocks = _draft_blocks(prompt)
    assert len(blocks) == 5
    for draft in drafts:
        assert draft.intuition_id in prompt


def test_the_prompt_no_longer_lists_in_batch_tag_peers() -> None:
    drafts = _drafts(5)
    prompt = judge_prompt(drafts, {draft.intuition_id: () for draft in drafts}, peers=drafts)
    assert "本轮内部标签相近的草稿" not in prompt


def test_parse_judgements_accepts_a_bare_array_and_a_wrapped_object() -> None:
    array = json.dumps([{"intuition_id": "a", "verdict": "novel"}])
    assert set(parse_judgements(array)) == {"a"}
    wrapped = json.dumps({"judgements": [{"intuition_id": "b", "verdict": "duplicate"}]})
    assert set(parse_judgements(wrapped)) == {"b"}


def test_parse_judgements_rejects_garbage() -> None:
    for response in ("", "nope", json.dumps({"x": 1}), json.dumps([{"verdict": "novel"}])):
        with pytest.raises(Exception):
            parse_judgements(response)


# --- nearest_id and the batch ------------------------------------------------


def test_known_ids_accept_a_sibling_draft() -> None:
    """A judgement naming another draft of the batch must survive.

    It used to be replaced by the draft's first library neighbour, which pointed
    at an unrelated old row and recorded "repeats that one" as the finding.
    """

    entry = {"intuition_id": "a", "verdict": "duplicate", "nearest_id": "b", "reason": "同批互撞", "steer": "换机制"}
    judgement = judgement_from(entry, known_ids=["a", "b", "int_000"], fallback_nearest="int_000")
    assert judgement.nearest_id == "b"


def test_a_duplicate_naming_a_sibling_is_stored_against_it(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    judge = _Judge(
        [
            _judge_json(
                [(drafts[0].intuition_id, "duplicate"), (drafts[1].intuition_id, "novel")],
                nearest={drafts[0].intuition_id: drafts[1].intuition_id},
            )
        ]
    )
    outcome = _agent(memory, judge).ensure_novel(drafts)
    assert outcome.count == 1
    assert outcome.rejected[0].nearest_id == drafts[1].intuition_id
    rows = {row["intuition_id"]: row for row in memory.rows()}
    assert rows[drafts[0].intuition_id]["nearest_id"] == drafts[1].intuition_id
    memory.close()


def test_a_novel_verdict_leaves_nearest_id_empty(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    judge = _Judge(
        [
            json.dumps(
                [
                    {
                        "intuition_id": drafts[0].intuition_id,
                        "verdict": "novel",
                        "nearest_id": drafts[1].intuition_id,
                        "reason": "不同机制",
                        "steer": "",
                    }
                ],
                ensure_ascii=False,
            )
        ]
    )
    outcome = _agent(memory, judge).ensure_novel(drafts[:1])
    assert outcome.accepted[0].nearest_id == ""
    memory.close()


# --- the round intake --------------------------------------------------------


def test_all_novel_drafts_are_accepted_and_stored_as_proposed(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(5)
    judge = _Judge([_judge_json([(draft.intuition_id, "novel") for draft in drafts])])
    outcome = _agent(memory, judge).ensure_novel(drafts)
    assert outcome.count == 5
    assert outcome.dropped_slots == 0
    assert {row["status"] for row in memory.rows()} == {STATUS_PROPOSED}
    assert {row["verdict"] for row in memory.rows()} == {VERDICT_NOVEL}
    memory.close()


def test_a_duplicate_is_rewritten_and_the_rewrite_is_accepted(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(5)
    original, replacement = drafts[0], _rewrites(1)[0]
    judge = _Judge(
        [
            _judge_json(
                [(draft.intuition_id, "duplicate" if draft.intuition_id == original.intuition_id else "novel") for draft in drafts]
            ),
            _judge_json([(replacement.intuition_id, "novel")]),
        ]
    )
    asked: list[Intuition] = []

    def regenerate(draft: Intuition, **_: object) -> Intuition:
        asked.append(draft)
        return replacement

    outcome = _agent(memory, judge, regenerate).ensure_novel(drafts)
    assert outcome.count == 5
    assert [draft.intuition_id for draft in asked] == [original.intuition_id]
    assert outcome.rewritten_titles == (replacement.title,)
    reversed_ids = {draft.intuition_id for draft in outcome.accepted}
    assert original.intuition_id not in reversed_ids
    assert replacement.intuition_id in reversed_ids
    assert any(draft.rewritten for draft in outcome.accepted)
    # The rewrite prompt carried the judge's steer.
    assert "转向" in judge.prompts[1] or "已被占用" in judge.prompts[1]
    memory.close()


def test_a_duplicate_that_stays_duplicate_is_dropped_and_stored_rejected(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(5)
    original, replacement = drafts[0], _rewrites(1)[0]
    judge = _Judge(
        [
            _judge_json(
                [(draft.intuition_id, "duplicate" if draft.intuition_id == original.intuition_id else "novel") for draft in drafts]
            ),
            _judge_json([(replacement.intuition_id, "duplicate")]),
        ]
    )
    outcome = _agent(memory, judge, lambda draft, **_: replacement).ensure_novel(drafts)
    assert outcome.count == 4
    assert outcome.dropped_slots == 1
    # No substitution: four survivors, none of them a made-up fifth.
    assert {draft.intuition_id for draft in outcome.accepted}.isdisjoint({replacement.intuition_id})
    rejected = {row["intuition_id"]: row for row in memory.rows() if row["status"] == STATUS_REJECTED}
    # Both the original and its failed rewrite are recorded: the first so the
    # rewrite could be judged against it, the second as the slot that was
    # dropped.  Neither becomes a root and nothing else is invented in its place.
    assert set(rejected) == {original.intuition_id, replacement.intuition_id}
    assert all(row["verdict"] == VERDICT_DUPLICATE for row in rejected.values())
    # The row keeps either the neighbour the judge named or the draft's own top
    # recall; both are recorded on the Intuition object the caller gets back.
    assert all(draft.nearest_id or draft.reason for draft in outcome.rejected)
    memory.close()


def test_five_refusals_drop_the_slot_and_count_one(tmp_path) -> None:
    """Plan step 7: five attempts, serial, then the slot stays empty."""

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(REWRITE_ATTEMPTS)
    responses = [_judge_json([(drafts[0].intuition_id, "duplicate")])]
    responses += [_judge_json([(draft.intuition_id, "duplicate")]) for draft in redirects]
    judge = _Judge(responses)
    queue = list(redirects)

    def regenerate(draft: Intuition, **_: object) -> Intuition:
        return queue.pop(0)

    outcome = _agent(memory, judge, regenerate).ensure_novel(drafts)
    assert REWRITE_ATTEMPTS == 5
    assert outcome.count == 0
    assert outcome.dropped_slots == 1
    assert len(outcome.rewrites) == REWRITE_ATTEMPTS
    assert outcome.slots_rewritten == 1
    # Every attempt is a rejected row; the original is too.
    rows = {row["intuition_id"]: row["status"] for row in memory.rows()}
    assert rows[drafts[0].intuition_id] == STATUS_REJECTED
    for draft in redirects:
        assert rows[draft.intuition_id] == STATUS_REJECTED
    memory.close()


def test_a_repeated_draft_ends_the_slot_and_says_where(tmp_path) -> None:
    """The first real shape: attempt 3 came back as attempt 1 again.

    Two attempts were judged duplicate; the third repeated the first one's text,
    so its id was already this slot's and there was nothing new to judge.  The
    dialogue has to carry which attempt broke and why -- the journal line and the
    report are both built from it, and a bare ``dropped`` cannot tell this apart
    from a slot that spent all five attempts and lost.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(3)
    judge = _Judge(
        [
            _judge_json([(drafts[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[1].intuition_id, "duplicate")]),
        ]
    )
    queue = [redirects[0], redirects[1], redirects[0]]

    def regenerate(draft: Intuition, **_: object) -> Intuition:
        return queue.pop(0)

    outcome = _agent(memory, judge, regenerate).ensure_novel(drafts)
    assert outcome.dropped_slots == 1
    assert len(outcome.rewrites) == 2, "the third attempt was refused before it was judged"
    (context,) = outcome.dialogue_contexts
    assert context["rounds"] == 2
    assert context["break_attempt"] == 3
    assert "repeated an earlier draft" in context["break_error"]
    assert redirects[0].intuition_id in context["break_error"]
    memory.close()


def test_a_third_attempt_that_passes_is_kept_and_the_earlier_ones_recorded(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(3)
    judge = _Judge(
        [
            _judge_json([(drafts[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[1].intuition_id, "duplicate")]),
            _judge_json([(redirects[2].intuition_id, "novel")]),
        ]
    )
    queue = list(redirects)
    outcome = _agent(memory, judge, lambda draft, **_: queue.pop(0)).ensure_novel(drafts)
    assert outcome.count == 1
    assert outcome.accepted[0].intuition_id == redirects[2].intuition_id
    assert len(outcome.rewrites) == 3
    rows = {row["intuition_id"]: row["status"] for row in memory.rows()}
    assert rows[redirects[0].intuition_id] == STATUS_REJECTED
    assert rows[redirects[1].intuition_id] == STATUS_REJECTED
    assert rows[redirects[2].intuition_id] == STATUS_PROPOSED
    memory.close()


def test_the_prompts_carry_no_separate_failed_proposal_block(tmp_path) -> None:
    """The block the plan cancelled: the dialogue carries the failures instead."""

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(2)
    judge = _Judge(
        [
            _judge_json([(drafts[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[1].intuition_id, "novel")]),
        ]
    )
    queue = list(redirects)
    _agent(memory, judge, lambda draft, **_: queue.pop(0)).ensure_novel(drafts)
    for prompt in judge.prompts:
        assert "失败提案" not in prompt
        assert "本轮失败" not in prompt
    memory.close()


def test_every_previous_attempt_enters_the_next_recall(tmp_path) -> None:
    """``also=``: the refused rewrite has to be visible to the next judgement.

    Without it the next attempt is compared against older rounds only, and a
    paraphrase of the attempt just refused comes back novel.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(2)
    judge = _Judge(
        [
            _judge_json([(drafts[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[0].intuition_id, "duplicate")]),
            _judge_json([(redirects[1].intuition_id, "novel")]),
        ]
    )
    queue = list(redirects)
    _agent(memory, judge, lambda draft, **_: queue.pop(0)).ensure_novel(drafts)
    # Prompts: 0 = batch, 1 = judgement of the first redirect, 2 = the second.
    assert redirects[0].intuition_id in judge.prompts[2]
    assert drafts[0].intuition_id in judge.prompts[2]
    memory.close()


def test_each_duplicate_gets_its_own_rewrite_call(tmp_path) -> None:
    """Two refused drafts produce two independent redirects, not one batch."""

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    redirects = _rewrites(2)
    judge = _Judge(
        [
            _judge_json([(draft.intuition_id, "duplicate") for draft in drafts]),
            _judge_json([(redirects[0].intuition_id, "novel")]),
            _judge_json([(redirects[1].intuition_id, "novel")]),
        ]
    )
    asked: list[str] = []
    queue = list(redirects)

    def regenerate(draft: Intuition, **_: object) -> Intuition:
        asked.append(draft.intuition_id)
        return queue.pop(0)

    outcome = _agent(memory, judge, regenerate).ensure_novel(drafts)
    assert asked == [drafts[0].intuition_id, drafts[1].intuition_id]
    assert outcome.count == 2
    assert outcome.slots_rewritten == 2
    memory.close()


def test_two_redirects_do_not_mention_each_other(tmp_path) -> None:
    """The rewrite prompt of one slot names its own draft, never the sibling's.

    Two duplicates are two unrelated problems; a prompt that mentioned both would
    leave the model guessing which one it is being asked to move.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    redirects = _rewrites(2)

    class _IntuitionBackend:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self.queue = list(redirects)

        def build_messages_and_create_chat_completion(self, *, user_prompt: str, **_: object) -> str:
            self.prompts.append(user_prompt)
            return json.dumps([self.queue.pop(0).as_payload()], ensure_ascii=False)

    backend = _IntuitionBackend()
    intuition_agent = IntuitionAgent(backend=backend)
    judge = _MirrorJudge(
        [
            {draft.intuition_id: "duplicate" for draft in drafts},
            "novel",
            "novel",
        ]
    )
    agent = _agent(
        memory,
        judge,
        lambda draft, *, former_messages=None: intuition_agent.rewrite(
            [(0, draft)], former_messages=former_messages
        ),
    )
    outcome = agent.ensure_novel(drafts)
    assert outcome.count == 2
    assert len(backend.prompts) == 2
    assert drafts[0].title in backend.prompts[0] and drafts[1].title not in backend.prompts[0]
    assert drafts[1].title in backend.prompts[1] and drafts[0].title not in backend.prompts[1]
    memory.close()


def test_a_rejected_row_stores_the_judges_reason(tmp_path) -> None:
    """Plan 7.3 step 6: 「保留最近邻和原因」, and the reason has to be readable."""

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    original, replacement = drafts[0], _rewrites(1)[0]
    first = json.dumps(
        [
            {
                "intuition_id": drafts[0].intuition_id,
                "verdict": "duplicate",
                "nearest_id": "",
                "reason": "与历史上的存货积压条目讲同一套现金流逻辑",
                "steer": "换一个机制族",
            },
            {
                "intuition_id": drafts[1].intuition_id,
                "verdict": "novel",
                "nearest_id": "",
                "reason": "新机制",
                "steer": "",
            },
        ],
        ensure_ascii=False,
    )
    second = json.dumps(
        [
            {
                "intuition_id": replacement.intuition_id,
                "verdict": "duplicate",
                "nearest_id": drafts[0].intuition_id,
                "reason": "换了股票池仍是同一套应计与修正时滞",
                "steer": "换一个机制族",
            }
        ],
        ensure_ascii=False,
    )
    outcome = _agent(memory, _Judge([first, second]), lambda draft, **_: replacement).ensure_novel(drafts)
    assert outcome.dropped_slots == 1
    rows = {row["intuition_id"]: row for row in memory.rows()}
    # The original, written so the rewrite could be judged against it.
    assert rows[original.intuition_id]["status"] == STATUS_REJECTED
    assert rows[original.intuition_id]["reason"] == "与历史上的存货积压条目讲同一套现金流逻辑"
    # The rewrite that stayed a duplicate: the reason it was dropped.
    assert rows[replacement.intuition_id]["status"] == STATUS_REJECTED
    assert rows[replacement.intuition_id]["reason"] == "换了股票池仍是同一套应计与修正时滞"
    memory.close()


def test_a_rejection_with_no_reason_stores_nothing_rather_than_a_sentence(tmp_path) -> None:
    """An empty judge reason is stored as empty, and stays distinguishable."""

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    replacement = _rewrites(1)[0]
    first = json.dumps(
        [
            {"intuition_id": drafts[0].intuition_id, "verdict": "duplicate", "nearest_id": "", "reason": "", "steer": ""},
            {"intuition_id": drafts[1].intuition_id, "verdict": "novel", "nearest_id": "", "reason": "", "steer": ""},
        ],
        ensure_ascii=False,
    )
    second = json.dumps(
        [
            {
                "intuition_id": replacement.intuition_id,
                "verdict": "duplicate",
                "nearest_id": drafts[0].intuition_id,
                "reason": "",
                "steer": "",
            }
        ],
        ensure_ascii=False,
    )
    outcome = _agent(memory, _Judge([first, second]), lambda draft, **_: replacement).ensure_novel(drafts)
    rows = {row["intuition_id"]: row for row in memory.rows()}
    assert rows[drafts[0].intuition_id]["reason"] == ""
    assert rows[replacement.intuition_id]["reason"] == ""
    # The report still gets an explanation for the empty slot.
    assert outcome.rejected[0].reason == "重写后仍与该机制重复"
    memory.close()


def test_record_and_record_outcome_forward_the_reason(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    memory.record(drafts[0], run_id="run1", status=STATUS_REJECTED, reason="与历史条目语义相同")
    memory.record_outcome(drafts[1], run_id="run1", status=STATUS_REJECTED, reason="重写后仍重复")
    rows = {row["intuition_id"]: row["reason"] for row in memory.rows()}
    assert rows[drafts[0].intuition_id] == "与历史条目语义相同"
    assert rows[drafts[1].intuition_id] == "重写后仍重复"
    # Re-recording the same idea replaces the sentence with the later verdict:
    # a stale reason is read back as evidence, so it must not outlive the
    # judgement that replaced it.
    memory.record(drafts[0], run_id="run1", status=STATUS_REJECTED, reason="第二次判定")
    rows = {row["intuition_id"]: row["reason"] for row in memory.rows()}
    assert rows[drafts[0].intuition_id] == "第二次判定"
    memory.close()


def test_the_store_never_contains_a_variant_status_after_a_drop(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    judge = _Judge(
        [
            _judge_json([(draft.intuition_id, "duplicate") for draft in drafts]),
            _judge_json([(draft.intuition_id, "duplicate") for draft in drafts[:1]]),
            _judge_json([(draft.intuition_id, "duplicate") for draft in drafts[1:]]),
        ]
    )
    _agent(memory, judge, lambda draft, **_: draft if draft else None).ensure_novel(drafts)
    statuses = {row["status"] for row in memory.rows()}
    assert statuses <= set(STATUSES)
    assert "variant" not in statuses
    memory.close()


def test_a_failed_rewrite_drops_the_slot(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(3)

    def explode(draft: Intuition, **_: object) -> Intuition:
        raise RuntimeError("rewrite backend down")

    judge = _Judge([_judge_json([(draft.intuition_id, "novel") for draft in drafts[:2]] + [(drafts[2].intuition_id, "duplicate")])])
    outcome = _agent(memory, judge, explode).ensure_novel(drafts)
    assert outcome.count == 2
    assert outcome.dropped_slots == 1
    assert all(draft.status == STATUS_REJECTED for draft in outcome.rejected)
    memory.close()


def test_a_failed_judge_call_treats_everything_as_duplicate(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)

    class _Broken:
        def create(self, **_):
            raise TimeoutError("judge timeout")

    agent = NoveltyAgent(
        memory, client=_Broken(), regenerate=lambda draft, **_: None, run_id="run1", embedder=_HashEmbedder()
    )
    outcome = agent.ensure_novel(drafts)
    assert outcome.count == 0
    assert outcome.dropped_slots == 2
    memory.close()


@pytest.mark.parametrize("bad", ["not json", json.dumps({"judgements": []})])
def test_an_unparseable_judgement_response_fails_closed(tmp_path, bad: str) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    judge = _Judge([bad, bad])
    outcome = _agent(memory, judge).ensure_novel(drafts)
    assert outcome.count == 0
    memory.close()


def test_a_judgement_naming_an_unseen_neighbour_falls_back_to_the_recall(tmp_path) -> None:
    memory = _memory(tmp_path)
    historical = _drafts(1)[0]
    memory.record(historical, run_id="run0", status=STATUS_PROPOSED)
    # A different draft from the stored one: a draft never retrieves itself, so
    # reusing payload 0 here would leave the recall empty by construction.
    drafts = parse_intuitions(json.dumps([_payload(7)], ensure_ascii=False))
    judge = _Judge(
        [
            json.dumps(
                [
                    {
                        "intuition_id": drafts[0].intuition_id,
                        "verdict": "duplicate",
                        "nearest_id": "int_invented",
                        "reason": "same",
                        "steer": "换方向",
                    }
                ],
                ensure_ascii=False,
            )
        ]
    )
    outcome = _agent(memory, judge).ensure_novel(drafts)
    assert outcome.count == 0
    assert outcome.rejected[0].nearest_id == historical.intuition_id
    memory.close()


def test_an_unknown_verdict_string_is_a_duplicate(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(1)
    judge = _Judge([json.dumps([{"intuition_id": drafts[0].intuition_id, "verdict": "maybe"}])])
    outcome = _agent(memory, judge).ensure_novel(drafts)
    assert outcome.count == 0
    memory.close()


def test_a_rewrite_still_sees_the_idea_it_replaced(tmp_path) -> None:
    """The regression this pins: recall must exclude only the draft itself.

    The first version excluded every id in the batch from every draft's recall,
    on the reading that "this batch is not its own history".  That made the
    rewrite pass blind to the draft it was meant to move away from -- the
    original is stored under its own id by the time the rewrite is judged -- so
    a paraphrase came back ``novel`` and the duplicate survived.  The assertion
    is on the second prompt, which must name the original.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    replacement = _rewrites(1)[0]
    judge = _Judge(
        [
            _judge_json([(drafts[0].intuition_id, "novel"), (drafts[1].intuition_id, "duplicate")]),
            _judge_json([(replacement.intuition_id, "novel")]),
        ]
    )
    seen: list[Intuition] = []

    def regenerate(draft: Intuition, **_: object) -> Intuition:
        seen.append(draft)
        return replacement

    outcome = _agent(memory, judge, regenerate).ensure_novel(drafts)
    assert outcome.count == 2
    # The second prompt -- the rewrite's -- must still name the idea it replaced.
    assert drafts[1].intuition_id in judge.prompts[1]
    # And a draft still cannot retrieve itself.
    self_id = drafts[0].intuition_id
    own_block = _draft_blocks(judge.prompts[0])[0]
    assert self_id not in _recalled_ids(own_block)
    assert len(seen) == 1
    memory.close()


def test_second_round_sees_the_first_round_in_its_recall(tmp_path) -> None:
    memory = _memory(tmp_path)
    first = _drafts(1)
    judge_first = _Judge([_judge_json([(first[0].intuition_id, "novel")])])
    _agent(memory, judge_first, run_id="run1").ensure_novel(first)

    second = parse_intuitions(json.dumps([_payload(9)], ensure_ascii=False))
    judge_second = _Judge([_judge_json([(second[0].intuition_id, "novel")])])
    _agent(memory, judge_second, run_id="run2").ensure_novel(second)
    assert first[0].intuition_id in judge_second.prompts[0]
    memory.close()


# --- embedding failure -------------------------------------------------------


def test_an_unavailable_embedding_endpoint_stops_the_round(tmp_path) -> None:
    """Plan 8: the failure travels out of ``ensure_novel``; nothing catches it."""

    memory = _memory(tmp_path)
    drafts = _drafts(1)

    class _BrokenEmbedder:
        model = "fake-embedding"
        dimensions = 64

        def embed(self, texts):
            raise EmbeddingUnavailable("the embedding endpoint is down")

    judge = _Judge([])
    agent = _agent(memory, judge, embedder=_BrokenEmbedder())
    with pytest.raises(EmbeddingUnavailable):
        agent.ensure_novel(drafts)
    # And no judgement was invented in its place.
    assert judge.prompts == []
    memory.close()


def test_the_embedder_is_built_from_settings_only_when_it_is_needed(tmp_path, monkeypatch) -> None:
    """``embedder=None`` means "production": resolve on first retrieval, not now."""

    memory = _memory(tmp_path)
    agent = NoveltyAgent(memory, client=_Judge([]), regenerate=lambda draft, **_: None, run_id="run1")
    assert agent.embedder is None

    from rdagent.scenarios.gf_quant.strategy.search import novelty as module

    sentinel = _HashEmbedder()
    monkeypatch.setattr(module.EmbeddingClient, "from_settings", classmethod(lambda cls: sentinel))
    assert agent._embedder() is sentinel  # noqa: SLF001 - the lazy resolution is the subject
    memory.close()


# --- history -----------------------------------------------------------------


def test_history_for_the_prompt_carries_the_outcome_of_each_mechanism(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    memory.record(drafts[0], run_id="run1", status=STATUS_SELECTED)
    memory.record(drafts[1], run_id="run1", status=STATUS_REJECTED, reason="与历史条目语义相同")
    memory.write_branch_result(drafts[0].intuition_id, best_q=0.42, gate_passed=True)

    history = memory.recent_history(limit=20)
    by_title = {entry.title: entry for entry in history}
    adopted = by_title[drafts[0].title]
    assert adopted.adopted is True
    assert adopted.best_q == pytest.approx(0.42)
    assert adopted.gate_passed is True
    assert adopted.run_id == "run1"
    assert adopted.reason == ""
    dropped = by_title[drafts[1].title]
    # Not written back is None, not False and not 0: the difference is what the
    # prompt is asked to render honestly.
    assert dropped.best_q is None
    assert dropped.gate_passed is None
    assert dropped.reason == "与历史条目语义相同"
    payload = dropped.as_payload()
    assert payload["best_q"] is None and payload["gate_passed"] is None
    assert payload["reason"] == "与历史条目语义相同"
    assert payload["run_id"] == "run1"
    memory.close()


def test_history_is_capped_at_the_prompt_width(tmp_path) -> None:
    memory = _memory(tmp_path)
    for index in range(25):
        memory.record(_drafts(1)[0] if index == 0 else parse_intuitions(json.dumps([_payload(index)], ensure_ascii=False))[0], run_id="run")
    assert len(memory.recent_history()) == 20
    memory.close()


# --- the judge's two prompt-side rules --------------------------------------


def _judge_prompts_for(drafts, neighbours=None, shares=None, peers=()):
    from rdagent.scenarios.gf_quant.strategy.search.novelty import _JUDGE_SYSTEM

    return _JUDGE_SYSTEM + "\n" + judge_prompt(drafts, neighbours or {}, shares, peers=peers)


def test_the_judge_is_told_that_another_implementation_is_the_same_mechanism() -> None:
    """F1: the rule the whole dedup rests on has to be in the prompt."""

    drafts = _drafts(1)
    text = _judge_prompts_for(drafts)
    for phrase in ("换实现", "换持有期", "换股票池", "换因子表达式"):
        assert phrase in text, phrase
    assert "同一个经济机制" in text


def _normalised(text: str) -> str:
    """Whitespace-normalised text, so a re-wrap of the source does not matter."""

    return " ".join(text.split())


def test_the_system_message_carries_the_whole_clause_verbatim() -> None:
    """The system message is where the judge gets its standing instruction."""

    from rdagent.scenarios.gf_quant.strategy.search.novelty import _JUDGE_SYSTEM

    clause = (
        "the same mechanism with a different holding period, a different "
        "factor expression or a different sample is still the same mechanism."
    )
    assert _normalised(clause) in _normalised(_JUDGE_SYSTEM)
    rubric = (
        "Two intuitions phrased differently but explaining the same "
        "inefficiency are duplicates."
    )
    assert _normalised(rubric) in _normalised(_JUDGE_SYSTEM)


# --- what retrieval may and may not see -------------------------------------


def test_only_this_rounds_rejections_are_hidden_from_the_pool(tmp_path) -> None:
    """The scoping of the rejection rule, which is the whole point.

    A rejected row is a finding -- "this mechanism is the same as that one".
    Hiding it while the round is still deciding stops a dropped draft from
    vetoing its own rewrite; hiding it from *later* rounds as well makes the
    finding unreachable, and the next round proposes the same mechanism against
    a recall that has been filtered to remove the row naming it.
    """

    memory = _memory(tmp_path)
    (rejected,) = _drafts(1)
    memory.record(
        rejected,
        run_id="run1",
        status=STATUS_REJECTED,
        verdict=VERDICT_DUPLICATE,
        nearest_id="int_000",
        reason="与已入库的存货条目同一机制",
    )
    (kept_draft,) = parse_intuitions(json.dumps([_payload(7)], ensure_ascii=False))
    memory.record(kept_draft, run_id="run1", status=STATUS_PROPOSED, verdict=VERDICT_NOVEL)

    # Later round: the rejection is evidence and must be retrievable.
    later = {row.intuition_id: row for row in memory.neighbour_pool(current_run_id="run2")}
    assert rejected.intuition_id in later
    assert kept_draft.intuition_id in later
    assert later[rejected.intuition_id].reason == "与已入库的存货条目同一机制"
    assert later[rejected.intuition_id].run_id == "run1"

    # Its own round: dropped, because it is the idea whose rewrite is in flight.
    own_round = {row.intuition_id for row in memory.neighbour_pool(current_run_id="run1")}
    assert rejected.intuition_id not in own_round
    assert kept_draft.intuition_id in own_round

    # Without a round in hand nothing is hidden on account of status.
    assert rejected.intuition_id in {row.intuition_id for row in memory.neighbour_pool()}

    # ``exclude_ids`` still removes whatever the caller names.
    assert rejected.intuition_id not in {
        row.intuition_id for row in memory.neighbour_pool(exclude_ids=[rejected.intuition_id], current_run_id="run2")
    }
    memory.close()


def test_a_mechanism_rejected_in_an_earlier_round_reaches_the_next_rounds_recall(tmp_path) -> None:
    """End to end through the agent: the id has to be in the *prompt*."""

    memory = _memory(tmp_path)
    (dropped,) = _drafts(1)  # payload 0
    memory.record(
        dropped,
        run_id="run1",
        status=STATUS_REJECTED,
        verdict=VERDICT_DUPLICATE,
        nearest_id="int_000",
        reason="与已入库的存货条目同一机制",
    )
    # A different draft -- different id, same mechanism tags, near-identical
    # wording -- which is exactly the "same idea in new clothes" the bug let
    # through.
    (retry,) = parse_intuitions(json.dumps([_payload(11)], ensure_ascii=False))
    judge = _Judge([_judge_json([(retry.intuition_id, "novel")])])
    _agent(memory, judge, run_id="run2").ensure_novel((retry,))
    assert dropped.intuition_id in judge.prompts[0]

    # And the same draft judged inside the round that rejected it does not see
    # it, so the original assertion still holds where it was meant to.
    same_round = _Judge([_judge_json([(retry.intuition_id, "novel")])])
    _agent(memory, same_round, run_id="run1").ensure_novel((retry,))
    assert dropped.intuition_id not in same_round.prompts[0]
    memory.close()


def test_a_recalled_row_carries_the_three_states_of_an_outcome(tmp_path) -> None:
    """``best_q``/``gate_passed`` survive retrieval, and NULL stays NULL.

    ``gate_passed`` is three states: never written back, written back true,
    written back false.  A pool that folds the first into ``False`` reports a
    branch that never ran as one that failed.
    """

    memory = _memory(tmp_path)
    drafts = parse_intuitions(json.dumps([_payload(3), _payload(4)], ensure_ascii=False))
    for draft in drafts:
        memory.record(draft, run_id="run0", status=STATUS_PROPOSED, verdict=VERDICT_NOVEL)
    memory.write_branch_result(drafts[0].intuition_id, best_q=0.0, gate_passed=False)

    pool = {row.intuition_id: row for row in memory.neighbour_pool(current_run_id="run9")}
    ran = pool[drafts[0].intuition_id]
    assert ran.best_q == pytest.approx(0.0)
    assert ran.gate_passed is False
    never = pool[drafts[1].intuition_id]
    assert never.best_q is None
    assert never.gate_passed is None

    # ``nearest_neighbours_by_cosine`` rebuilds each row to attach its score; the
    # outcome fields have to travel with it or the prompt silently loses them.
    embedder = _HashEmbedder()
    ranked = nearest_neighbours_by_cosine(
        embedder.vector("查询"),
        tuple(
            (row, embedder.vector(draft_text(row.title, row.thesis, row.mechanism)))
            for row in pool.values()
        ),
    )
    by_id = {row.intuition_id: row for row in ranked}
    assert by_id[drafts[0].intuition_id].gate_passed is False
    assert by_id[drafts[1].intuition_id].gate_passed is None
    memory.close()


def test_a_draft_never_sees_itself_in_its_own_recall(tmp_path) -> None:
    """F3: the draft sits in the table under its own id by judging time.

    The row is written with the draft's own text, so it is its own closest
    match -- the one configuration where dropping the self-id changes the
    answer rather than merely mentioning it.
    """

    memory = _memory(tmp_path)
    (draft,) = _drafts(1)
    memory.record(draft, run_id="run1", status=STATUS_PROPOSED, verdict=VERDICT_NOVEL)
    assert [row.intuition_id for row in memory.neighbour_pool()] == [draft.intuition_id]

    agent = _agent(memory, _Judge([_judge_json([(draft.intuition_id, "novel")])]))
    recall = agent._recall((draft,))[draft.intuition_id]  # noqa: SLF001 - retrieval is the subject
    assert draft.intuition_id not in [row.intuition_id for row in recall]
    memory.close()


def test_the_judge_prompt_shows_mechanisms_without_their_results(tmp_path) -> None:
    """Plan 7.2: 「查重智能体只按机制判重，不按结果判重」.

    The recalled rows do carry their outcomes -- the generation prompt prints
    them, and that half is asserted below -- so the absence in the judge prompt
    is a decision, not an omission.  Two assertions in opposite directions are
    what tell those apart: without the positive one, deleting the outcome from
    both prompts would pass.
    """

    memory = _memory(tmp_path)
    ran, dropped = _drafts(2)
    memory.record(ran, run_id="run0", status=STATUS_PROPOSED, verdict=VERDICT_NOVEL)
    memory.write_branch_result(ran.intuition_id, best_q=0.37, gate_passed=True)
    memory.record(
        dropped,
        run_id="run0",
        status=STATUS_REJECTED,
        verdict=VERDICT_DUPLICATE,
        nearest_id=ran.intuition_id,
        reason="与已入库的存货积压条目讲同一套现金流逻辑",
    )

    # The generation side does show them.
    block = history_prompt_block(memory.recent_history())
    assert "0.37" in block
    assert "已过" in block
    assert "与已入库的存货积压条目讲同一套现金流逻辑" in block

    # The judge side does not, while still naming both rows.
    (probe,) = parse_intuitions(json.dumps([_payload(5)], ensure_ascii=False))
    judge = _Judge([_judge_json([(probe.intuition_id, "novel")])])
    _agent(memory, judge, run_id="run9").ensure_novel((probe,))
    prompt = judge.prompts[0]
    assert ran.intuition_id in prompt and dropped.intuition_id in prompt, "both rows must be recalled for the absence below to mean anything"
    for marker in ("0.37", "未回写", "已过", "未过", "拒绝原因", "与已入库的存货积压条目讲同一套现金流逻辑"):
        assert marker not in prompt, f"the judge prompt leaked the outcome: {marker!r}"
    memory.close()
