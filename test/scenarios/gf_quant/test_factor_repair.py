"""The factor set's single repair pass (plan 5.1 step 4).

「有因子因为字段缺失或表达式不合法而不可用的，带着原因重写该因子；仍不可用的，
从这个因子集里剔除……只要还剩至少 1 个可用因子，就继续做策略」.

Two properties are worth a test each, and neither is visible in the returned set
alone:

* the rewrite happens *once* -- only a call count can say that, so every test
  here pins ``backend.calls`` as well as the outcome;
* a refused factor never voids the whole set -- the root still becomes a root,
  and the factor that did not survive is marked in the log rather than silently
  disappearing.

The material is the root path itself (``_root_program``), not the screening
helper: the helper is what the failure gets fixed through, and a test of the
helper alone would pass even if no production caller ever used it.
"""

from __future__ import annotations

import json
import types

import pytest

from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    FACTOR_REPAIR_ATTEMPTS,
    DataValidationMiddleware,
    FactorAgent,
)
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import FieldCatalog

#: The phrase the repair prompt opens with; the backend below dispatches on it.
_REPAIR_MARKER = "没有通过数据校验"

_INTUITION = {
    "intuition_id": "i_repair",
    "title": "存货周转与毛利率背离",
    "thesis": "库存上升而毛利率未降时，后续下修",
    "mechanism": "分析师跟踪存在时滞",
    "mechanism_tags": ["inventory_cycle"],
    "signal_source": "财报",
    "signal_horizon_days": 60,
    "universe": "全部 A 股",
    "direction": "long_short",
    "failure_mode": "同期下修发生",
}


def _catalog() -> FieldCatalog:
    """The run may serve ``adjclose`` and ``volume``; ``pb`` is not cached."""

    return FieldCatalog(direct=("adjclose", "volume"), financial={}, industry=None, absent={"pb": "no cache"})


def _factor(name: str, expression: str) -> dict:
    return {"name": name, "family": "price_volume", "expression": expression, "hypothesis": "价格与自身均线的偏离"}


class _Service:
    """An acceptance service that accepts whatever reaches it."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def process(self, candidate):
        self.seen.append(candidate.name)
        record = types.SimpleNamespace(metrics={"Rank_IC": 0.01, "coverage": 0.9}, status="accepted", name=candidate.name)
        return types.SimpleNamespace(record=record, gate_failures=())


class _RepairBackend:
    """One answer for the proposal, one per repair call, every call recorded."""

    def __init__(self, first: list[dict], repairs: list[list[dict]] | None = None) -> None:
        self.first = list(first)
        self.repairs = [list(item) for item in (repairs or [])]
        self.calls = 0
        self.prompts: list[str] = []
        self.temperatures: list[float | None] = []

    def build_messages_and_create_chat_completion(
        self, *, user_prompt: str, system_prompt: str, json_mode: bool = True, **kwargs
    ) -> str:
        self.calls += 1
        self.prompts.append(user_prompt)
        self.temperatures.append(kwargs.get("temperature"))
        if _REPAIR_MARKER in user_prompt:
            answer = self.repairs.pop(0) if self.repairs else []
            return json.dumps({"factors": answer}, ensure_ascii=False)
        return json.dumps({"factors": self.first}, ensure_ascii=False)


def _source(backend) -> AgentProposalSource:
    catalog = _catalog()
    agent = FactorAgent(backend=backend, catalog=catalog)
    agent.validation = DataValidationMiddleware(catalog=catalog, service=_Service())
    return AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=agent,
        strategy_engine=None,
        context_factory=None,
        run_frequency="monthly",
        field_catalog=catalog,
    )


# ---- the repair is one call, and a refusal is not fatal ----------------------


def test_a_refused_factor_is_rewritten_once_and_the_set_continues() -> None:
    backend = _RepairBackend(
        [_factor("mom_proxy", "ts_mean(adjclose, 5)"), _factor("value_gap", "pb")],
        [[_factor("value_gap", "adjclose / ts_mean(adjclose, 20)")]],
    )
    source = _source(backend)

    outcome = source._root_program(_INTUITION)

    # One proposal call and one repair call: a second retry would show up here.
    assert backend.calls == 2
    assert FACTOR_REPAIR_ATTEMPTS == 1
    assert source.log.calls["factor_repair"] == 1
    # The set survives with the repaired factor in it.
    assert outcome.factor_names == ("mom_proxy", "value_gap")
    assert outcome.became_a_root is True
    assert outcome.refusal == ""
    assert source.log.factor_repairs == [
        {"anchor": "i_repair", "refused": ["value_gap"], "repaired": ["value_gap"], "dropped": [], "reason": ""}
    ]
    # Nothing was dropped, and the repaired expression is the one on the root.
    by_name = {verdict.draft.name: verdict for verdict in outcome.verdicts}
    assert by_name["value_gap"].available
    assert by_name["value_gap"].draft.expression == "adjclose / ts_mean(adjclose, 20)"
    # Every call carries the plan's factor temperature, repair included.
    assert backend.temperatures == [pytest.approx(1.2), pytest.approx(1.2)]


def test_the_repair_prompt_names_the_failure_and_asks_only_for_the_refused_ones() -> None:
    backend = _RepairBackend(
        [_factor("mom_proxy", "ts_mean(adjclose, 5)"), _factor("value_gap", "pb")],
        [[_factor("value_gap", "adjclose / ts_mean(adjclose, 20)")]],
    )
    _source(backend)._root_program(_INTUITION)

    repair_prompt = backend.prompts[1]
    assert "value_gap" in repair_prompt
    # The reason travels verbatim: the missing field is what has to change.
    assert "pb" in repair_prompt
    assert "字段不在本次缓存里" in repair_prompt
    # The factors that already passed are named as untouchable...
    assert "mom_proxy" in repair_prompt
    # ...and this is a repair, not a second full proposal.
    assert "完整因子集" not in repair_prompt


def test_a_repair_that_still_fails_is_dropped_and_the_set_survives() -> None:
    backend = _RepairBackend(
        [_factor("mom_proxy", "ts_mean(adjclose, 5)"), _factor("value_gap", "pb")],
        [[_factor("value_gap", "pb / volume")]],
    )
    source = _source(backend)

    outcome = source._root_program(_INTUITION)

    assert backend.calls == 2  # one rewrite, not a loop
    assert outcome.factor_names == ("mom_proxy",)
    assert outcome.became_a_root is True
    # The dropped factor is marked, not silently gone.
    assert source.log.factor_repairs[0]["dropped"] == ["value_gap"]
    assert source.log.factor_repairs[0]["repaired"] == []
    # Its refusal is still on the record the report reads.  The root's own
    # ``verdicts`` only carry the factors it kept, so the reason for a dropped
    # one lives in the log beside the repair line.
    failing = [verdict for verdict in source.log.factor_scored if verdict.draft.name == "value_gap"]
    assert failing and not failing[-1].available


def test_a_set_with_no_usable_factor_fails_after_the_single_repair() -> None:
    backend = _RepairBackend([_factor("value_gap", "pb")], [[_factor("value_gap", "pb / volume")]])
    source = _source(backend)

    outcome = source._root_program(_INTUITION)

    assert backend.calls == 2
    assert outcome.became_a_root is False
    assert "no factor passed data validation" in outcome.refusal
    assert source.log.factor_repairs[0]["dropped"] == ["value_gap"]


def test_an_unparseable_answer_is_not_repaired() -> None:
    """A structure failure is the caller's problem, not a validation failure.

    The plan grants one retry for a factor that *computes badly*; a batch that is
    not the ``factors`` shape has no factors to rewrite, and spending a second
    call on it would make the retry budget depend on what the model returned.
    """

    class _Garbage:
        def __init__(self) -> None:
            self.calls = 0

        def build_messages_and_create_chat_completion(self, **kwargs) -> str:
            self.calls += 1
            return "not json at all"

    backend = _Garbage()
    source = _source(backend)

    outcome = source._root_program(_INTUITION)

    assert backend.calls == 1
    assert outcome.became_a_root is False
    assert outcome.refusal == "factor agent returned no draft"
    assert source.log.factor_repairs == []
