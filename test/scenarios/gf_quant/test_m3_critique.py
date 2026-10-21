"""The critique contract, the retry, and the rule fallback (plan 5.3).

Four things are pinned here, and each one is a rule the expansion layer relies
on rather than a detail of this module:

* a critique that fills neither directive box is unusable, because the expansion
  would have nothing to ask the agents for;
* evidence has to cite a number the node actually holds, so a critique describes
  the node it was given rather than a remembered one;
* a filled box has to name something the corresponding layer can act on -- a
  factor name, a cache field or a factor operator for the factor box, an operator
  name or a parameter name for the strategy box;
* when the model cannot produce such a critique, the rule fallback decides from
  three readings and produces something that passes the same contract.  A
  fallback that could not pass it would push the problem one layer down.

The fallback's thresholds are the plan's (line 308): RankIC below 0.01 or ICIR
below 0.2 fills the factor box; annual turnover above 6, a drawdown more than 10
percentage points worse than the benchmark, or an average book under 5 names
fills the strategy box; both trip, both are filled; nothing trips, the factor box
is filled.
"""

from __future__ import annotations

import json

import pytest

from rdagent.scenarios.gf_quant.strategy.search.critique import (
    BOX_FACTOR,
    BOX_STRATEGY,
    CRITIQUE_TEMPERATURE,
    VIOLATION_BOTH_BOXES_EMPTY,
    VIOLATION_FACTOR_OFF_VOCABULARY,
    VIOLATION_NO_INPUT_NUMBER,
    VIOLATION_STRATEGY_OFF_VOCABULARY,
    CritiqueAgent,
    CritiqueInputs,
    check,
    fallback_boxes,
    parse_critique,
    rule_fallback,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import FactorDraft, FactorVerdict
from rdagent.scenarios.gf_quant.strategy.search.node_policy import factor_stats_from

_FACTOR_VOCABULARY = ("amihud_illiq_20d", "turnover_20d", "ts_mean", "close", "volume", "YOY")
_STRATEGY_VOCABULARY = ("TopKSelector", "HoldingBuffer", "SingleNameCap", "top_n", "weight_cap")


def _inputs(**overrides) -> CritiqueInputs:
    base = dict(
        intuition={"title": "低流动性溢价", "mechanism": "流动性差的股票要求更高回报"},
        factor_names=("amihud_illiq_20d", "turnover_20d"),
        factor_stats={
            "amihud_illiq_20d": {"rank_ic": 0.045, "rank_icir": 0.42, "data_available": True},
            "turnover_20d": {"rank_ic": 0.038, "rank_icir": 0.31, "data_available": True},
        },
        metrics={"annual_turnover": 3.1, "avg_holdings": 12.0, "sharpe": 0.44},
        benchmark={"parent": {"own_q": 0.02}, "delta_vs_parent": {"own_q": 0.01}},
        history=(),
        gate={"passed": False, "failures": ["sharpe 0.44 < 0.30"], "skipped": []},
        factor_vocabulary=_FACTOR_VOCABULARY,
        strategy_vocabulary=_STRATEGY_VOCABULARY,
    )
    base.update(overrides)
    return CritiqueInputs(**base)


def _critique(**overrides) -> dict:
    payload = {
        "diagnosis": "换手 3.1 倍不算高，但 Sharpe 0.44 没有越过 0.30 这条线的富余",
        "evidence": ["annual_turnover 3.1 > 1.0"],
        "factor_directive": "把 amihud_illiq_20d 的窗口从 5 日拉长到 20 日",
        "strategy_directive": None,
        "must_keep": ["top_n 12"],
        "success_criterion": "sharpe 提高且换手不超过 4",
        "confidence": 0.6,
    }
    payload.update(overrides)
    return payload


# ---- the four contract rules --------------------------------------------------


def test_a_critique_that_fills_neither_box_is_refused() -> None:
    """Both boxes empty leaves the expansion with nothing to ask for."""

    parsed = parse_critique(json.dumps(_critique(factor_directive=None)))
    assert parsed.wants_factor is False and parsed.wants_strategy is False
    assert VIOLATION_BOTH_BOXES_EMPTY in check(parsed, _inputs())


def test_evidence_must_cite_a_number_the_node_holds() -> None:
    """6.8 with a node reading 3.1 is a critique of a different node."""

    invented = parse_critique(json.dumps(_critique(evidence=["annual_turnover 9.7 > 4.0"])))
    assert VIOLATION_NO_INPUT_NUMBER in check(invented, _inputs())

    real = parse_critique(json.dumps(_critique(evidence=["annual_turnover 3.1 > 2.0"])))
    assert check(real, _inputs()) == ()


def test_evidence_may_quote_a_percentage_for_a_fraction_reading() -> None:
    """The metrics block holds 0.061 and the sentence written from it says 6.1%."""

    inputs = _inputs(metrics={"excess_annualized_return": 0.061, "annual_turnover": 3.1})
    parsed = parse_critique(json.dumps(_critique(evidence=["净超额 6.1% 低于门槛 2.0"])))
    assert check(parsed, inputs) == ()


def test_a_factor_directive_must_name_a_factor_or_a_factor_vocabulary_token() -> None:
    """A directive nothing in the factor layer can act on is not a directive."""

    vague = parse_critique(json.dumps(_critique(factor_directive="换一个更好的想法")))
    assert VIOLATION_FACTOR_OFF_VOCABULARY in check(vague, _inputs())

    by_operator = parse_critique(
        json.dumps(_critique(factor_directive="用 ts_mean 平滑 close，窗口 20 日"))
    )
    assert VIOLATION_FACTOR_OFF_VOCABULARY not in check(by_operator, _inputs())


def test_a_strategy_directive_must_name_an_operator_or_a_parameter() -> None:
    """Same rule on the strategy side, with the strategy vocabulary."""

    inputs = _inputs()
    vague = parse_critique(
        json.dumps(_critique(factor_directive=None, strategy_directive="把组合调得更稳一点"))
    )
    assert VIOLATION_STRATEGY_OFF_VOCABULARY in check(vague, inputs)

    named = parse_critique(
        json.dumps(_critique(factor_directive=None, strategy_directive="把 top_n 从 12 降到 8"))
    )
    assert check(named, inputs) == ()


# ---- the rule fallback -------------------------------------------------------


def test_the_fallback_fills_the_factor_box_when_rank_ic_is_low() -> None:
    """ICIR and the strategy readings are fine, so only RankIC can add the factor box.

    The turnover reading trips on purpose: without a second box this assertion
    would also pass under "nothing trips, so fill the factor box", and would not
    be a guard on the RankIC threshold at all.
    """

    inputs = _inputs(
        factor_stats={
            "amihud_illiq_20d": {"rank_ic": 0.004, "rank_icir": 0.42, "data_available": True},
            "turnover_20d": {"rank_ic": 0.002, "rank_icir": 0.31, "data_available": True},
        },
        metrics={"annual_turnover": 8.0, "avg_holdings": 12.0},
    )
    assert fallback_boxes(inputs) == (BOX_FACTOR, BOX_STRATEGY)


def test_the_fallback_fills_the_factor_box_when_icir_is_low() -> None:
    """RankIC and the strategy readings are fine, so only ICIR can add the factor box."""

    inputs = _inputs(
        factor_stats={
            "amihud_illiq_20d": {"rank_ic": 0.045, "rank_icir": 0.11, "data_available": True},
            "turnover_20d": {"rank_ic": 0.038, "rank_icir": 0.09, "data_available": True},
        },
        metrics={"annual_turnover": 8.0, "avg_holdings": 12.0},
    )
    assert fallback_boxes(inputs) == (BOX_FACTOR, BOX_STRATEGY)


@pytest.mark.parametrize(
    "metrics",
    [
        {"annual_turnover": 7.4},
        {"max_drawdown": -0.34, "benchmark_max_drawdown": -0.18},
        {"avg_holdings": 3.5},
    ],
    ids=["turnover", "drawdown", "holdings"],
)
def test_the_fallback_fills_the_strategy_box_on_any_of_the_three_readings(metrics) -> None:
    """One strategy-side reading is enough; the factor side is clean here."""

    inputs = _inputs(metrics=metrics)
    assert fallback_boxes(inputs) == (BOX_STRATEGY,)


def test_the_fallback_fills_both_boxes_when_both_readings_trip() -> None:
    inputs = _inputs(
        factor_stats={"amihud_illiq_20d": {"rank_ic": 0.003, "rank_icir": 0.05, "data_available": True}},
        metrics={"annual_turnover": 8.0, "avg_holdings": 12.0},
    )
    assert fallback_boxes(inputs) == (BOX_FACTOR, BOX_STRATEGY)


def test_the_fallback_fills_the_factor_box_when_nothing_trips() -> None:
    """No reading is bad, so the signal -- the source of the return -- is the target."""

    inputs = _inputs(
        metrics={
            "annual_turnover": 2.0,
            "avg_holdings": 14.0,
            "max_drawdown": -0.12,
            "benchmark_max_drawdown": -0.14,
        }
    )
    assert fallback_boxes(inputs) == (BOX_FACTOR,)


def test_one_strong_factor_keeps_the_node_out_of_the_factor_box() -> None:
    """The reading is the set's *best* member, and this is the case that proves it.

    One factor reads 0.061 RankIC while the other two are far below the floor.
    Under a per-member rule the factor box would be filled as well; under the
    best-member rule it must not be, and the strategy box is the only one.  The
    turnover reading trips on purpose so the assertion can tell the two rules
    apart instead of riding on the "nothing trips, fill the factor box" default.
    """

    inputs = _inputs(
        factor_stats={
            "amihud_illiq_20d": {"rank_ic": 0.061, "rank_icir": 0.55, "data_available": True},
            "turnover_20d": {"rank_ic": 0.002, "rank_icir": 0.05, "data_available": True},
            "illiquidity_60d": {"rank_ic": 0.001, "rank_icir": 0.03, "data_available": True},
        },
        metrics={"annual_turnover": 8.0, "avg_holdings": 12.0},
    )
    assert fallback_boxes(inputs) == (BOX_STRATEGY,)

    # And the rule that produced the boxes is written down, not left in a comment.
    fallback = rule_fallback(inputs)
    assert "最好成员" in fallback.reading_rule
    assert "rank_ic 0.0610" in fallback.reading_rule
    assert "annual_turnover 8.0000" in fallback.reading_rule


def test_the_fallback_passes_the_contract_it_holds_the_model_to() -> None:
    """A fallback that failed `check` would move the problem one layer down."""

    inputs = _inputs(
        factor_stats={"amihud_illiq_20d": {"rank_ic": 0.003, "rank_icir": 0.05, "data_available": True}},
        metrics={"annual_turnover": 8.0, "avg_holdings": 3.0, "max_drawdown": -0.31,
                 "benchmark_max_drawdown": -0.18},
    )
    fallback = rule_fallback(inputs, issues=(VIOLATION_BOTH_BOXES_EMPTY,))
    assert fallback.source == "rule_fallback"
    assert fallback.issues == (VIOLATION_BOTH_BOXES_EMPTY,)
    assert check(fallback, inputs) == ()
    assert fallback.wants_factor and fallback.wants_strategy
    assert fallback.reading_rule, "the aggregation behind the boxes must reach the report"


def test_a_fallback_with_no_metrics_at_all_still_passes_the_contract() -> None:
    """Nothing was measured, so the citation has to be the absence itself."""

    inputs = _inputs(factor_stats={}, metrics={}, gate={}, benchmark={})
    fallback = rule_fallback(inputs)
    assert fallback.wants_factor
    assert check(fallback, inputs) == ()


# ---- the material the prompt hands over (plan 5.3, groups two and three) -----


def test_the_factor_section_prints_coverage_and_turnover_as_values() -> None:
    """A weak RankIC means one thing on 87% of the universe and another on 8%.

    The assertion is on the formatted value, not on the field name: a prompt that
    printed ``coverage`` beside no number would satisfy "the word appears" and
    still leave the model guessing.
    """

    coverage = 0.8712
    turnover = 0.3314
    inputs = _inputs(
        factor_stats={
            "amihud_illiq_20d": {
                "rank_ic": 0.003,
                "rank_icir": 0.05,
                "coverage": coverage,
                "turnover": turnover,
                "data_available": True,
            },
            "turnover_20d": {"rank_ic": 0.038, "rank_icir": 0.31, "data_available": True},
        }
    )
    text = inputs.render()
    assert f"coverage={coverage:.4f}" in text
    assert f"turnover={turnover:.4f}" in text


def test_a_factor_without_a_coverage_reading_says_so_instead_of_zero() -> None:
    """A reading the node does not hold is absent, not zero."""

    inputs = _inputs(
        factor_stats={
            "amihud_illiq_20d": {"rank_ic": 0.003, "rank_icir": 0.05, "data_available": True},
        }
    )
    text = inputs.render()
    assert "coverage=（未记录）" in text
    assert "turnover=（未记录）" in text
    assert "coverage=0" not in text


def test_the_factor_stats_keep_coverage_and_turnover_from_the_verdict() -> None:
    """The readings have to survive the trip into the node, not only the prompt."""

    draft = FactorDraft(name="amihud_illiq_20d", family="price_volume", expression="ts_mean(amount, 20)")
    verdict = FactorVerdict(
        draft=draft,
        status=FactorVerdict.AVAILABLE,
        metrics={"Rank_IC": 0.01, "Rank_ICIR": 0.2, "coverage": 0.66, "turnover": 0.44},
    )
    stats = factor_stats_from([verdict])["amihud_illiq_20d"]
    assert stats["coverage"] == pytest.approx(0.66)
    assert stats["turnover"] == pytest.approx(0.44)
    assert stats["rank_ic"] == pytest.approx(0.01)


def test_the_strategy_section_states_the_current_values_of_the_knobs() -> None:
    """The strategy contract asks a directive to name a parameter; naming one the
    model cannot see the setting of is guessing."""

    top_n = 8
    weight_cap = 0.15
    quantile = 0.3
    inputs = _inputs(
        strategy={
            "top_n": top_n,
            "weighting": "equal",
            "weight_cap": weight_cap,
            "weight_floor": None,
            "gating_layers": [
                {"factor": "turnover_20d", "direction": "top", "quantile": quantile, "min_pass": 5}
            ],
            "signal": {"winsorize_upper": 0.975},
            "rebalance_frequency": "weekly",
            "rebalance_frequency_source": "strategy",
            "factor_count": 2,
        }
    )
    text = inputs.render()
    assert f"top_n={top_n}" in text
    assert "weighting=equal" in text
    assert f"weight_cap={weight_cap:.4f}" in text
    assert f"turnover_20d top {quantile:.4f}" in text
    assert "调仓频率：weekly" in text
    assert "winsorize_upper=0.9750" in text


def test_a_node_without_a_strategy_record_says_so() -> None:
    """An empty structure must not read as "everything at the default"."""

    assert "（本节点没有策略结构记录）" in _inputs().render()


def test_a_directive_may_cite_a_strategy_value_the_node_holds() -> None:
    """Once the values are in the material, citing one has to pass the check."""

    inputs = _inputs(strategy={"top_n": 8, "weighting": "equal", "rebalance_frequency": "weekly"})
    critique = parse_critique(
        json.dumps(
            {
                "diagnosis": "持仓太窄",
                "evidence": ["top_n 8 与 12 的均值相比偏窄"],
                "factor_directive": None,
                "strategy_directive": "把 top_n 提高到 12",
                "must_keep": [],
                "success_criterion": "超额不变且回撤下降",
                "confidence": 0.5,
            },
            ensure_ascii=False,
        )
    )
    assert check(critique, inputs) == ()


# ---- the agent ---------------------------------------------------------------


class _ScriptedBackend:
    """A backend that answers with a scripted list and records what it was asked."""

    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature=None) -> str:
        self.calls.append({"prompt": user_prompt, "temperature": temperature})
        return self.responses.pop(0) if self.responses else ""


def test_the_agent_returns_the_models_critique_when_it_passes() -> None:
    backend = _ScriptedBackend([json.dumps(_critique())])
    critique = CritiqueAgent(backend=backend).critique(_inputs())
    assert critique.source == "agent"
    assert critique.issues == ()
    assert len(backend.calls) == 1


def test_the_critique_is_generated_at_temperature_zero_point_three() -> None:
    backend = _ScriptedBackend([json.dumps(_critique())])
    CritiqueAgent(backend=backend).critique(_inputs())
    assert backend.calls[0]["temperature"] == CRITIQUE_TEMPERATURE == 0.3


def test_a_failing_critique_is_retried_once_and_then_falls_back() -> None:
    """Two refusals: the retry prompt names the violation, the fallback answers."""

    backend = _ScriptedBackend([json.dumps(_critique(factor_directive=None)), "not json at all"])
    critique = CritiqueAgent(backend=backend).critique(_inputs())
    assert len(backend.calls) == 2
    assert critique.source == "rule_fallback"
    assert VIOLATION_BOTH_BOXES_EMPTY in critique.issues
    assert "两个意见框同时为空" in backend.calls[1]["prompt"]


def test_the_retry_is_offered_when_the_first_answer_breaks_the_number_rule() -> None:
    """The retry carries the violation, and a corrected answer is accepted."""

    backend = _ScriptedBackend(
        [json.dumps(_critique(evidence=["annual_turnover 9.7 > 4.0"])), json.dumps(_critique())]
    )
    critique = CritiqueAgent(backend=backend).critique(_inputs())
    assert critique.source == "agent"
    assert VIOLATION_NO_INPUT_NUMBER in backend.calls[1]["prompt"]
