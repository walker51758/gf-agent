"""The memory table and the strict deduplication over it.

Two things are being pinned, and only one of them is about the model.

The first is the *schema*: three statuses, two verdicts, no variants.  A table
that quietly grew a ``variant`` row would let a renamed holding period look like
a new branch, which is exactly the inflation plan 7.3 step 5 refuses.

The second is the *fail-closed* contract.  A judge that returns garbage, times
out, or names a neighbour it was never shown cannot make an intuition look
novel.  Every one of those cases is tested by asserting the draft is treated as
a duplicate and either rewritten or dropped.

No test touches the network: the judge is a scripted callable.
"""

from __future__ import annotations

import json
import re
import sqlite3

import pytest

from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    Intuition,
    history_prompt_block,
    parse_intuitions,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import (
    NEIGHBOUR_COUNT,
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
    bigram_similarity,
    default_memory_path,
    judge_prompt,
    nearest_neighbours,
    parse_judgements,
    retrieval_score,
)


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


def _rewrite_draft() -> Intuition:
    """A rewrite of draft 0 that is genuinely another idea.

    Distinct title and mechanism, so the id cannot collide with any of the five
    drafts -- an id collision would be read by the agent as "the same idea came
    back" and drop the slot for the wrong reason.
    """

    payload = _payload(0)
    payload["title"] = "限电窗口下的高耗能行业毛利压缩"
    payload["thesis"] = "限电政策集中在下半年落地时，高耗能企业的产量与毛利先于分析师下调出现压缩。"
    payload["mechanism"] = "政策冲击沿着用电成本传导，卖方对产能利用率的修订滞后于公告。"
    payload["mechanism_tags"] = ["policy_and_regulation", "seasonality"]
    payload["signal_source"] = "行业用电与财务报表"
    (draft,) = parse_intuitions(json.dumps([payload], ensure_ascii=False))
    return draft


def _memory(tmp_path) -> IntuitionMemory:
    return IntuitionMemory(tmp_path / "intuitions.sqlite")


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
    """Scripted judge: one response per call, prompts recorded."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def create(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        self.prompts.append(user_prompt)
        if not self.responses:
            raise AssertionError("judge called more times than scripted")
        return self.responses.pop(0)


def _judge_json(verdicts: list[tuple[str, str]]) -> str:
    return json.dumps(
        [
            {"intuition_id": iid, "verdict": verdict, "nearest_id": verdict == "duplicate" and "int_000" or "", "reason": "r", "steer": "s"}
            for iid, verdict in verdicts
        ],
        ensure_ascii=False,
    )


# --- the schema -------------------------------------------------------------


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

    # Opening again is the ordinary path, and the migration must be a no-op
    # there -- a second ALTER TABLE on an existing column raises.
    with IntuitionMemory(path) as memory:
        assert memory.count() == 1
        assert memory.recent_history()[0].reason == ""


# --- retrieval --------------------------------------------------------------


def _neighbour(index: int, tags: list[str], *, title: str = "") -> Neighbour:
    return Neighbour(
        intuition_id=f"int_{index:03d}",
        title=title or f"历史直觉{index}",
        thesis="库存与毛利的关系",
        mechanism="机制说明",
        mechanism_tags=tuple(tags),
        signal_source="财务报表",
        signal_horizon_days=60,
        universe="全部 A 股",
        direction="long_short",
        status="proposed",
        score=0.0,
    )


def test_retrieval_ranks_tag_overlap_first() -> None:
    pool = (
        _neighbour(0, ["inventory_cycle", "info_diffusion"]),  # exact tag match
        _neighbour(1, ["seasonality"]),  # no overlap
        _neighbour(2, ["inventory_cycle"]),  # partial overlap
    )
    ranked = nearest_neighbours(["inventory_cycle", "info_diffusion"], "存货周转", pool)
    assert [row.intuition_id for row in ranked][:2] == ["int_000", "int_002"]
    assert ranked[0].score > ranked[1].score


def test_retrieval_fills_the_rest_with_bigram_similarity() -> None:
    pool = (
        _neighbour(0, ["seasonality"], title="存货周转与毛利率背离"),
        _neighbour(1, ["seasonality"], title="换手率与流动性溢价"),
    )
    ranked = nearest_neighbours(["inventory_cycle"], "存货周转与毛利率背离", pool)
    assert ranked[0].intuition_id == "int_000"
    assert ranked[0].score > ranked[1].score


def test_retrieval_honours_the_five_row_limit() -> None:
    pool = tuple(_neighbour(index, ["inventory_cycle"]) for index in range(9))
    ranked = nearest_neighbours(["inventory_cycle"], "存货", pool)
    assert len(ranked) == NEIGHBOUR_COUNT == 5


def test_retrieval_order_is_stable_for_equal_scores() -> None:
    pool = tuple(_neighbour(index, ["inventory_cycle"]) for index in range(4))
    first = [row.intuition_id for row in nearest_neighbours(["inventory_cycle"], "存货", pool)]
    second = [row.intuition_id for row in nearest_neighbours(["inventory_cycle"], "存货", pool)]
    assert first == second == sorted(first)


def test_bigram_similarity_is_symmetric_and_bounded() -> None:
    assert bigram_similarity("存货周转", "存货周转") == pytest.approx(1.0)
    assert bigram_similarity("存货周转", "完全不同的东西") == pytest.approx(0.0)
    assert bigram_similarity("存货周转", "存货") == pytest.approx(bigram_similarity("存货", "存货周转"))


def test_tag_match_outweighs_shared_wording() -> None:
    tags_only = _neighbour(0, ["inventory_cycle"])
    words_only = _neighbour(1, [], title="存货周转  与毛利  ւ")
    assert retrieval_score(["inventory_cycle"], "完全无关", tags_only) > retrieval_score(
        ["inventory_cycle"], "存货周转与毛利", words_only
    )


# --- the judge --------------------------------------------------------------


def test_judge_prompt_shows_drafts_peers_and_recall() -> None:
    drafts = _drafts(2)
    recall = {drafts[0].intuition_id: (_neighbour(0, ["inventory_cycle"]),), drafts[1].intuition_id: ()}
    pairs = {drafts[0].intuition_id: {drafts[1].intuition_id}, drafts[1].intuition_id: {drafts[0].intuition_id}}
    prompt = judge_prompt(drafts, recall, pairs)
    assert drafts[0].title in prompt
    assert "int_000" in prompt
    assert drafts[1].intuition_id in prompt
    assert "duplicate" in prompt and "novel" in prompt


def test_parse_judgements_accepts_a_bare_array_and_a_wrapped_object() -> None:
    array = json.dumps([{"intuition_id": "a", "verdict": "novel"}])
    assert set(parse_judgements(array)) == {"a"}
    wrapped = json.dumps({"judgements": [{"intuition_id": "b", "verdict": "duplicate"}]})
    assert set(parse_judgements(wrapped)) == {"b"}


def test_parse_judgements_rejects_garbage() -> None:
    for response in ("", "nope", json.dumps({"x": 1}), json.dumps([{"verdict": "novel"}])):
        with pytest.raises(Exception):
            parse_judgements(response)


# --- the round intake -------------------------------------------------------


def _agent(memory, judge: _Judge, regenerate=None, run_id: str = "run1") -> NoveltyAgent:
    return NoveltyAgent(memory, client=judge, regenerate=regenerate or (lambda draft: None), run_id=run_id)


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


def test_a_duplicate_is_rewritten_once_and_the_rewrite_is_accepted(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(5)
    original, replacement = drafts[0], _rewrite_draft()
    judge = _Judge(
        [
            # first pass: draft 0 is a duplicate, the rest are novel
            _judge_json([(draft.intuition_id, "duplicate" if draft.intuition_id == original.intuition_id else "novel") for draft in drafts]),
            # second pass on the rewrite only
            _judge_json([(replacement.intuition_id, "novel")]),
        ]
    )
    asked: list[Intuition] = []

    def regenerate(draft: Intuition) -> Intuition:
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
    # The rewrite prompt carried the judge's steer and the taken mechanisms.
    assert "转向" in judge.prompts[1] or "已被占用" in judge.prompts[1]
    memory.close()


def test_a_duplicate_that_stays_duplicate_is_dropped_and_stored_rejected(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(5)
    original, replacement = drafts[0], _rewrite_draft()
    judge = _Judge(
        [
            _judge_json([(draft.intuition_id, "duplicate" if draft.intuition_id == original.intuition_id else "novel") for draft in drafts]),
            _judge_json([(replacement.intuition_id, "duplicate")]),
        ]
    )
    outcome = _agent(memory, judge, lambda draft: replacement).ensure_novel(drafts)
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


def test_a_rejected_row_stores_the_judges_reason(tmp_path) -> None:
    """Plan 7.3 step 6: 「保留最近邻和原因」, and the reason has to be readable.

    Before this the sentence lived only in the report text, so the next round
    could see that a mechanism had been dropped but not what the gate said about
    it.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    original, replacement = drafts[0], _rewrite_draft()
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
    outcome = _agent(memory, _Judge([first, second]), lambda draft: replacement).ensure_novel(drafts)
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
    """An empty judge reason is stored as empty, and stays distinguishable.

    The returned objects carry a standing explanation of the drop so the report
    can say why a slot is empty; that sentence is this module's and must not be
    written into the column, which is read afterwards as evidence of what the
    gate itself said.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(2)
    replacement = _rewrite_draft()
    first = json.dumps(
        [
            {
                "intuition_id": drafts[0].intuition_id,
                "verdict": "duplicate",
                "nearest_id": "",
                "reason": "",
                "steer": "",
            },
            {
                "intuition_id": drafts[1].intuition_id,
                "verdict": "novel",
                "nearest_id": "",
                "reason": "",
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
                "reason": "",
                "steer": "",
            }
        ],
        ensure_ascii=False,
    )
    outcome = _agent(memory, _Judge([first, second]), lambda draft: replacement).ensure_novel(drafts)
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
    _agent(memory, judge, lambda draft: draft if draft else None).ensure_novel(drafts)
    statuses = {row["status"] for row in memory.rows()}
    assert statuses <= set(STATUSES)
    assert "variant" not in statuses
    memory.close()


def test_a_failed_rewrite_drops_the_slot(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(3)

    def explode(draft: Intuition) -> Intuition:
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

    agent = NoveltyAgent(memory, client=_Broken(), regenerate=lambda draft: None, run_id="run1")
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
    replacement = _rewrite_draft()
    judge = _Judge(
        [
            _judge_json([(drafts[0].intuition_id, "novel"), (drafts[1].intuition_id, "duplicate")]),
            # The second pass judges the regenerated draft, under *its* id.
            _judge_json([(replacement.intuition_id, "novel")]),
        ]
    )
    seen: list[Intuition] = []

    def regenerate(draft: Intuition) -> Intuition:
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


def _judge_prompts_for(drafts, neighbours=None, pairs=None):
    from rdagent.scenarios.gf_quant.strategy.search.novelty import _JUDGE_SYSTEM

    return _JUDGE_SYSTEM + "\n" + judge_prompt(drafts, neighbours or {}, pairs or {})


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
    """The system message is where the judge gets its standing instruction.

    Asserting two keywords is not enough -- both survive deleting the clause
    that says a different holding period or factor expression is still the same
    mechanism, which is the whole content of the rule.  The full sentence is
    asserted instead, whitespace-normalised so only a real edit fails.
    """

    from rdagent.scenarios.gf_quant.strategy.search.novelty import _JUDGE_SYSTEM

    clause = (
        "the same mechanism with a different holding period, a different "
        "factor expression or a different sample is still the same mechanism."
    )
    assert _normalised(clause) in _normalised(_JUDGE_SYSTEM)
    # The rubric sentence lives in the same message and is guarded separately,
    # so removing it is a distinct failure.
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
    """End to end through the agent: the id has to be in the *prompt*.

    The pool test above says the row is eligible; this one says the eligibility
    reaches the judge.  Without it the fix could be undone by ``_recall``
    passing no round at all (which would be right) or by a later filter (which
    would not), and the store-level assertion would not notice.
    """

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

    # ``nearest_neighbours`` rebuilds each row to attach its score; the outcome
    # fields have to travel with it or the prompt silently loses them.
    ranked = nearest_neighbours(drafts[1].mechanism_tags, "存货周转", tuple(pool.values()))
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
    recall = agent._recall((draft,))[draft.intuition_id]
    assert draft.intuition_id not in [row.intuition_id for row in recall]
    memory.close()


def test_the_judge_prompt_shows_mechanisms_without_their_results(tmp_path) -> None:
    """Plan 7.2: 「查重智能体只按机制判重，不按结果判重」.

    The recalled rows do carry their outcomes -- the generation prompt prints
    them, and that half is asserted below -- so the absence in the judge prompt
    is a decision, not an omission.  Two assertions in opposite directions are
    what tell those apart: without the positive one, deleting the outcome from
    both prompts would pass.

    The markers are chosen so ordinary text cannot trip them: ``0.37`` is the
    stored Q, ``已过``/``未过``/``未回写``/``拒绝原因`` only exist in the outcome
    renderer.  A blanket "no digits" assertion would fail on the signal horizon
    (``衰减期 60 天``) and on tags that legitimately carry numbers.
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
