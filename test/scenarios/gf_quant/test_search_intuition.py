"""The intuition agent and its structural gate.

Everything here runs against a scripted fake backend.  The point is not that a
model would produce these drafts -- it is that the *contract* holds whatever it
produces: five typed drafts, one rewrite on a malformed batch, and a prompt that
shows the mechanism list, the recent titles with their tags, adoption status and
what each mechanism's branch turned out to be, and the data families the cache
can serve.
"""

from __future__ import annotations

import json

import pytest

from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    DRAFTS_PER_ROUND,
    GENERATED_DIRECTIONS,
    MAX_TITLE_CHARS,
    IntuitionAgent,
    IntuitionFormatError,
    data_families_block,
    history_prompt_block,
    intuition_prompt,
    load_data_families,
    parse_intuitions,
    rewrite_prompt,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import (
    MECHANISM_FAMILIES,
    KNOWN_TAGS,
    MIN_MECHANISM_TAGS,
    MAX_MECHANISM_TAGS,
    canonical_tag,
    taxonomy_prompt_block,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import HistoryEntry


def _draft(index: int, tags: list[str] | None = None, horizon: object = 60) -> dict[str, object]:
    return {
        "title": f"存货周转与毛利率背离的第{index}号直觉",
        "thesis": f"第{index}号：存货周转天数上升时，毛利率的下滑往往先于分析师下修出现。",
        "mechanism": f"分析师跟踪存在时滞，库存上升的公司不会立刻被下调预期。{index}",
        "mechanism_tags": tags if tags is not None else ["inventory_cycle", "info_diffusion"],
        "signal_source": "财务报表与价格",
        "signal_horizon_days": horizon,
        "universe": "全部 A 股",
        "direction": "long_only",
        "failure_mode": "在库存上升的样本里，下修与毛利率下滑同时发生即为反证。",
    }


def _batch(count: int = DRAFTS_PER_ROUND) -> str:
    return json.dumps([_draft(index) for index in range(count)], ensure_ascii=False)


class _Scripted:
    """A backend that returns a scripted response per call and records prompts."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[tuple[str, str]] = []
        self.calls = 0

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        self.prompts.append((user_prompt, system_prompt))
        self.calls += 1
        if not self.responses:
            raise AssertionError("fake backend called more times than scripted")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


# --- the taxonomy -----------------------------------------------------------


def test_taxonomy_has_the_twelve_plan_families_with_tags_names_and_definitions() -> None:
    assert len(MECHANISM_FAMILIES) == 12
    assert len({family.tag for family in MECHANISM_FAMILIES}) == 12
    for family in MECHANISM_FAMILIES:
        assert family.tag and family.name and family.definition
        assert family.tag.isascii() and family.tag.islower()
        assert family.name not in {other.name for other in MECHANISM_FAMILIES if other is not family}


def test_taxonomy_is_a_reference_list_not_a_closed_set() -> None:
    # An unknown family is not an error, and the prompt says so in words rather
    # than leaving the model to infer it from an absence of rules.
    block = taxonomy_prompt_block()
    assert "参考" in block and "不是封闭集合" in block
    assert canonical_tag("我自己的新机制") == "我自己的新机制"
    assert canonical_tag("inventory_cycle") == "inventory_cycle"
    # The Chinese name of a listed family resolves to its tag, so the memory
    # table has one key per family however the model phrased it.
    assert canonical_tag("存货与经营周期") == "inventory_cycle"
    assert "inventory_cycle" in KNOWN_TAGS


def test_taxonomy_block_can_be_removed_for_the_ab() -> None:
    with_list = intuition_prompt(families=MECHANISM_FAMILIES)
    without = intuition_prompt(families=())
    assert "参考清单" in with_list
    assert "参考清单" not in without
    # The rest of the prompt is identical, which is what makes the A/B a
    # comparison of one variable.
    for fragment in ("恰好 5 条", "signal_horizon_days", "failure_mode"):
        assert fragment in with_list and fragment in without


# --- the structure gate -----------------------------------------------------


def test_parse_accepts_five_drafts_and_types_every_field() -> None:
    drafts = parse_intuitions(_batch())
    assert len(drafts) == 5
    first = drafts[0]
    assert first.signal_horizon_days == 60
    assert first.mechanism_tags == ("inventory_cycle", "info_diffusion")
    assert first.direction == "long_only"
    assert first.status == "proposed" and first.verdict == "novel"
    assert len({draft.intuition_id for draft in drafts}) == 5


def test_parse_strips_a_json_fence_instead_of_spending_the_retry() -> None:
    drafts = parse_intuitions("```json\n" + _batch(2) + "\n```")
    assert len(drafts) == 2


@pytest.mark.parametrize(
    "mutate, reason",
    [
        (lambda item: item.pop("failure_mode"), "missing fields"),
        (lambda item: item.update(mechanism_tags=["only_one"]), "mechanism tags"),
        (lambda item: item.update(mechanism_tags=["a", "b", "c", "d", "e"]), "mechanism tags"),
        (lambda item: item.update(direction="sideways"), "direction"),
        (lambda item: item.update(signal_horizon_days="soon"), "must be an integer"),
        (lambda item: item.update(signal_horizon_days=0), "outside"),
        (lambda item: item.update(title=""), "too short"),
        (lambda item: item.update(thesis=5), "must be a string"),
    ],
)
def test_parse_rejects_bad_fields(mutate, reason: str) -> None:
    payload = [_draft(0)]
    mutate(payload[0])
    with pytest.raises(IntuitionFormatError) as caught:
        parse_intuitions(json.dumps(payload, ensure_ascii=False))
    assert reason in str(caught.value)


def test_parse_rejects_non_json_and_non_arrays() -> None:
    for response in ("", "not json at all", json.dumps({"a": 1})):
        with pytest.raises(IntuitionFormatError):
            parse_intuitions(response)


def test_parse_records_unknown_families_instead_of_rejecting_them() -> None:
    payload = [_draft(0, tags=["inventory_cycle", "my_new_family"])]
    (draft,) = parse_intuitions(json.dumps(payload, ensure_ascii=False))
    assert draft.extra_tags == ("my_new_family",)


def test_every_draft_carries_two_to_four_tags() -> None:
    assert MIN_MECHANISM_TAGS == 2
    (draft,) = parse_intuitions(json.dumps([_draft(0, tags=["seasonality", "behavioral_bias", "policy_and_regulation"])], ensure_ascii=False))
    assert len(draft.mechanism_tags) == 3


# --- the agent --------------------------------------------------------------


def test_agent_returns_five_drafts_and_asks_once() -> None:
    backend = _Scripted([_batch()])
    generation = IntuitionAgent(backend=backend).generate()
    assert len(generation.drafts) == DRAFTS_PER_ROUND
    assert generation.attempts == 1
    assert generation.shortfall == 0
    assert backend.calls == 1


def test_agent_retries_once_on_a_structural_failure() -> None:
    backend = _Scripted(["I cannot do JSON today", _batch()])
    generation = IntuitionAgent(backend=backend).generate()
    assert len(generation.drafts) == 5
    assert generation.attempts == 2
    assert backend.calls == 2
    # The retry prompt names the rule that was broken.
    assert "结构校验失败" in backend.prompts[1][0]


def test_agent_gives_up_after_one_retry_and_returns_fewer_roots() -> None:
    backend = _Scripted(["nope", "still not json"])
    generation = IntuitionAgent(backend=backend).generate()
    assert generation.drafts == ()
    assert generation.attempts == 2
    assert generation.shortfall == DRAFTS_PER_ROUND
    assert generation.error
    assert backend.calls == 2


def test_agent_does_not_pad_a_short_batch() -> None:
    backend = _Scripted([_batch(4)])
    generation = IntuitionAgent(backend=backend).generate()
    assert len(generation.drafts) == 4
    assert generation.shortfall == 1


# --- the prompt -------------------------------------------------------------


def test_history_block_shows_what_each_mechanism_tried_and_how_it_went() -> None:
    """Plan 7.2: the next round is shown 「这些机制已经试过、结果如何」."""

    history = [
        HistoryEntry(
            title="存货积压与应计异象",
            mechanism_tags=("inventory_cycle",),
            status="selected",
            run_id="run1",
            best_q=0.42,
            gate_passed=True,
        ),
        HistoryEntry(title="换手率与流动性溢价", mechanism_tags=("limits_to_arbitrage",), status="proposed"),
        HistoryEntry(
            title="限电窗口下的高耗能行业毛利压缩",
            mechanism_tags=("policy_and_regulation",),
            status="rejected",
            run_id="run0",
            reason="与已入库的供给冲击条目讲同一个机制",
        ),
    ]
    block = history_prompt_block(history)
    assert "存货积压与应计异象" in block
    assert "inventory_cycle" in block
    # Status, and which side of the drop it is on.
    assert "selected" in block and "已采用" in block
    assert "proposed" in block and "未采用" in block
    assert "rejected" in block and "已弃用" in block
    # The result of the branch that carried it.
    assert "0.42" in block
    assert "已过" in block
    # And why the gate turned the third one down.
    assert "与已入库的供给冲击条目讲同一个机制" in block

    prompt = intuition_prompt(history=history)
    assert "上一轮及更早的直觉" in prompt
    assert "与已入库的供给冲击条目讲同一个机制" in prompt


def test_history_block_renders_a_missing_result_as_not_written_back() -> None:
    """NULL is 「未回写」, and never 0.

    A branch that never ran and a branch that scored zero are different
    findings; a prompt that prints both as 0 teaches the agent that its own
    untested ideas scored zero.
    """

    entry = HistoryEntry(title="存货积压与应计异象", mechanism_tags=("inventory_cycle",), status="proposed")
    (line,) = [row for row in history_prompt_block([entry]).splitlines() if row.startswith("- ")]
    q_segment = line.split("｜最好 Q ", 1)[1].split("｜", 1)[0]
    gate_segment = line.split("｜门槛 ", 1)[1].split("｜", 1)[0]
    assert q_segment == "未回写"
    assert gate_segment == "未回写"
    assert "0" not in q_segment and "0" not in gate_segment
    # A row with no reason gets no reason segment at all, rather than a blank one.
    assert "拒绝原因" not in line


def test_a_zero_q_and_a_failed_gate_are_printed_as_values() -> None:
    """The other side of the same rule, so 未回写 cannot be implemented as a
    blanket "hide anything falsy"."""

    entry = HistoryEntry(
        title="存货积压与应计异象",
        mechanism_tags=("inventory_cycle",),
        status="selected",
        best_q=0.0,
        gate_passed=False,
    )
    (line,) = [row for row in history_prompt_block([entry]).splitlines() if row.startswith("- ")]
    assert "｜最好 Q 0.0000" in line
    assert "｜门槛 未过" in line
    assert "未回写" not in line


def test_every_closed_status_has_a_word_in_the_history_block() -> None:
    """``intuition`` repeats the status set instead of importing it (``novelty``
    imports ``intuition``), so the two lists are held together here."""

    from rdagent.scenarios.gf_quant.strategy.search.intuition import _STATUS_WORDS
    from rdagent.scenarios.gf_quant.strategy.search.novelty import STATUSES

    assert set(_STATUS_WORDS) == set(STATUSES)


def test_prompt_lists_the_data_families_it_is_given() -> None:
    families = ({"name": "价量", "detail": "11 个字段"}, {"name": "财务报表", "detail": "3 张表"})
    block = data_families_block(families)
    assert "价量" in block and "11 个字段" in block and "财务报表" in block
    assert "价量" in intuition_prompt(data_families=families)


def test_load_data_families_reads_a_cache_directory(tmp_path) -> None:
    for name in ("adjclose", "volume", "mv", "balance", "industry_ci"):
        (tmp_path / f"{name}.parquet").write_bytes(b"")
    names = {family["name"] for family in load_data_families(tmp_path)}
    assert {"价量", "财务报表", "行业分类"} <= names


def test_load_data_families_on_a_cold_machine_still_builds_a_prompt(tmp_path) -> None:
    families = load_data_families(tmp_path)
    assert families
    assert all("没有" in family["detail"] for family in families)
    assert "当前缓存可用的数据族" in data_families_block(families)


def test_rewrite_prompt_names_the_slots_and_the_taken_mechanisms() -> None:
    (draft,) = parse_intuitions(json.dumps([_draft(0)], ensure_ascii=False))
    draft = draft.with_verdict(verdict="duplicate", nearest_id="int_abc", steer="转向政策与监管", reason="同机制", rewritten=False)
    prompt = rewrite_prompt(
        rejected=[(2, draft)],
        families=MECHANISM_FAMILIES,
        history=(),
        data_families=(),
        taken=["inventory_cycle", "info_diffusion"],
    )
    assert "槽位 2" in prompt
    assert "转向政策与监管" in prompt
    assert "inventory_cycle" in prompt
    assert "恰好 1 条" in prompt


def test_rewrite_prompt_restates_the_direction_enum() -> None:
    """The field list alone was not enough: four rewrites named their trade there.

    ``direction`` is checked against a closed set, and the rewrite prompt used to
    name the field without saying what it may hold.  Every answer came back with a
    whole instruction in it ("做空（或低配）…"), the parser refused all four, and
    the slots disappeared.  The generation prompt always spelled the set out;
    this asserts the rewrite prompt does too, value by value.
    """

    (draft,) = parse_intuitions(json.dumps([_draft(0)], ensure_ascii=False))
    prompt = rewrite_prompt(
        rejected=[(0, draft)],
        families=MECHANISM_FAMILIES,
        history=(),
        data_families=(),
        taken=(),
    )
    for direction in ("long_short", "long_only", "short_only", "long_high", "long_low"):
        if direction == "long_only":
            assert direction in prompt, "the rewrite prompt does not name the one book it may ask for"
        else:
            assert direction not in prompt, f"the rewrite prompt still offers {direction}"
    assert "direction 只取 long_only" in prompt


def test_a_generated_draft_may_only_name_the_long_book() -> None:
    """The pipeline builds long books; a direction that names another one is refused.

    Historical rows keep their own values -- this is the gate on new drafts, not a
    migration of what is already stored.
    """

    for value in ("long_only",):
        (parsed,) = parse_intuitions(
            json.dumps([_draft(0) | {"direction": value}], ensure_ascii=False),
            directions=GENERATED_DIRECTIONS,
        )
        assert parsed.direction == value

    for value in ("long_short", "short_only", "long_high", "long_low"):
        with pytest.raises(IntuitionFormatError):
            parse_intuitions(
                json.dumps([_draft(0) | {"direction": value}], ensure_ascii=False),
                directions=GENERATED_DIRECTIONS,
            )


def test_the_default_parser_still_reads_a_stored_five_value_direction() -> None:
    """History is immutable: the loader keeps reading what was written."""

    payload = [_draft(0) | {"direction": "long_short"}]
    (parsed,) = parse_intuitions(json.dumps(payload, ensure_ascii=False))
    assert parsed.direction == "long_short"


def test_the_agent_drops_a_batch_that_names_a_book_it_cannot_build() -> None:
    """The live path is strict even though the stored path is not."""

    payload = json.dumps(
        [_draft(index) | {"direction": "long_short"} for index in range(DRAFTS_PER_ROUND)],
        ensure_ascii=False,
    )
    backend = _Scripted([payload, payload])

    generation = IntuitionAgent(backend=backend).generate()

    assert generation.drafts == ()
    assert generation.attempts == 2
    assert "long_short" in (generation.error or "")


def test_both_prompts_say_how_many_tags_and_how_long_universe() -> None:
    """The two structural rules, in every prompt that asks for a draft.

    A real run lost a slot on its first attempt to five tags: the checker counts
    them and refuses the batch, so the rule has to be in the prompt that asks for
    the rewrite and not only in the prompt that asks for the first draft.  The
    universe ceiling was in neither.  Both numbers now come from the constants the
    checker uses, so a prompt cannot agree with itself about a wrong number; this
    asserts the sentences are actually in both texts, one prompt at a time.
    """

    (draft,) = parse_intuitions(json.dumps([_draft(0)], ensure_ascii=False))
    prompts = {
        "generation": intuition_prompt(families=MECHANISM_FAMILIES),
        "rewrite": rewrite_prompt(
            rejected=[(0, draft)],
            families=MECHANISM_FAMILIES,
            history=(),
            data_families=(),
            taken=(),
        ),
    }
    for name, prompt in prompts.items():
        assert (
            f"{MIN_MECHANISM_TAGS} 到 {MAX_MECHANISM_TAGS} 个标签" in prompt
        ), f"the {name} prompt does not say how many tags a draft may carry"
        assert f"不超过 {MAX_TITLE_CHARS} 个字符" in prompt, f"the {name} prompt does not cap universe"


def test_agent_rewrite_returns_nothing_on_a_bad_response() -> None:
    (draft,) = parse_intuitions(json.dumps([_draft(0)], ensure_ascii=False))
    backend = _Scripted(["not json"])
    agent = IntuitionAgent(backend=backend)
    assert agent.rewrite([(1, draft)]).drafts == ()
    # The empty tuple is the decision and it does not change.  The sentence is
    # kept beside it, because a slot that vanishes without one is a round nobody
    # can diagnose from its own log.
    assert draft.intuition_id in agent.rewrite_errors
    assert "IntuitionFormatError" in agent.rewrite_errors[draft.intuition_id]
    assert "JSON" in agent.rewrite_errors[draft.intuition_id]


def test_a_recovered_rewrite_leaves_no_error_behind() -> None:
    """The record is per call: a slot that worked on the second try is not blamed."""

    (draft,) = parse_intuitions(json.dumps([_draft(0)], ensure_ascii=False))
    agent = IntuitionAgent(backend=_Scripted(["not json"]))
    assert agent.rewrite([(0, draft)]).drafts == ()
    assert draft.intuition_id in agent.rewrite_errors

    agent.client = type("_Ok", (), {"create": staticmethod(lambda **_kwargs: json.dumps([_draft(1)], ensure_ascii=False))})()
    assert agent.rewrite([(0, draft)]).drafts
    assert draft.intuition_id not in agent.rewrite_errors
