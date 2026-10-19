"""Operator-usage accounting, on both arms.

The factor side counts one distinct operator set per factor; the strategy side
counts one set per evaluated configuration.  Both are statistics rather than
verdicts, so what needs guarding is that a unit is counted once, that a
non-default configuration is what makes an operator appear, and that the
strategy trigger table stays exactly the operator registry.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant.developer.coder import OPERATORS as FACTOR_OPERATORS
from rdagent.scenarios.gf_quant.operator_usage import (
    factor_operators,
    registry_operator_usage,
    summarise_operator_usage,
)
from rdagent.scenarios.gf_quant.registry import FactorRecord, FactorRegistry
from rdagent.scenarios.gf_quant.service import (
    EvaluationResult,
    FactorAcceptanceService,
    FactorCandidate,
)
from rdagent.scenarios.gf_quant.strategy.candidate import (
    WEIGHTING_SCHEMES,
    BacktestSpec,
    CompositionSpec,
    GateLayer,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.proposal import (
    INJECTED_ONLY_WEIGHTING_SCHEMES,
    PROPOSAL_WEIGHTING_SCHEMES,
)
from rdagent.scenarios.gf_quant.strategy.operator_usage import (
    ALWAYS,
    NEVER,
    TRIGGERS,
    UNREACHABLE_REASONS,
    active_operators,
    pipeline_operators,
    summarise_strategy_operator_usage,
    unreachable_operators,
)
from rdagent.scenarios.gf_quant.strategy.operators import OPERATORS as STRATEGY_OPERATORS
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition, SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.tree import EDGE_SEED, root_node

# --------------------------------------------------------------------------- #
# Factor side.
# --------------------------------------------------------------------------- #


def test_factor_operators_counts_each_operator_once() -> None:
    """The unit is "this factor uses this operator", not "it calls it twice"."""

    expression = "cs_zscore(ts_mean(adjclose, 5) + ts_mean(volume, 5))"
    assert factor_operators(expression) == ("cs_zscore", "ts_mean")


def test_factor_operators_drops_non_catalogue_names_and_unparseable_text() -> None:
    """A usage statistic must not raise on a record the validator never saw."""

    assert factor_operators("ts_mean(adjclose, 5) + mystery(adjclose)") == ("ts_mean",)
    assert factor_operators("ts_mean(") == ()
    assert factor_operators("") == ()


def test_summarise_operator_usage_counts_units_not_occurrences() -> None:
    summary = summarise_operator_usage([["ts_mean", "ts_mean", "cs_rank"], ["ts_mean"]])

    assert summary["operator_counts"] == {"ts_mean": 2, "cs_rank": 1}
    assert summary["units"] == 2
    assert summary["units_with_operators"] == 2
    assert summary["distinct_operators"] == 2
    assert summary["catalogue_size"] == len(FACTOR_OPERATORS)
    assert "ts_sum" in summary["unused_operators"]
    assert summary["per_unit"] == [["cs_rank", "ts_mean"], ["ts_mean"]]


def test_registry_operator_usage_prefers_the_stored_set_and_parses_the_rest() -> None:
    """A record written before the accounting existed still tabulates."""

    stored = FactorRecord(
        factor_id="gf_stored",
        name="stored",
        family="price_volume",
        expression="ts_mean(adjclose, 5)",
        status="accepted",
        metadata={"operators": ["ts_mean"]},
    )
    legacy = FactorRecord(
        factor_id="gf_legacy",
        name="legacy",
        family="price_volume",
        expression="cs_rank(pct_change(adjclose, 5))",
        status="rejected",
        metadata={},
    )

    summary = registry_operator_usage([stored, legacy])

    assert [entry["operators"] for entry in summary["per_factor"]] == [
        ["ts_mean"],
        ["cs_rank", "pct_change"],
    ]
    assert summary["operator_counts"] == {"cs_rank": 1, "pct_change": 1, "ts_mean": 1}
    assert summary["operator_counts_by_status"] == {
        "accepted": {"ts_mean": 1},
        "rejected": {"cs_rank": 1, "pct_change": 1},
    }


def test_the_acceptance_service_stores_the_factor_operator_set(tmp_path: Path) -> None:
    """The metadata is the durable half: a run report reads it back from here."""

    service = FactorAcceptanceService(
        FactorRegistry(tmp_path / "factors.sqlite"),
        lambda _candidate: EvaluationResult(metrics={}),
        calibrations={},  # explicit development fallback, no gate can pass on {}
    )

    result = service.process(
        FactorCandidate("probe", "price_volume", "cs_zscore(ts_mean(adjclose, 5) + ts_mean(volume, 5))")
    )

    assert result.record.status == "rejected"
    assert result.record.metadata["operators"] == ["cs_zscore", "ts_mean"]


# --------------------------------------------------------------------------- #
# Strategy side.
# --------------------------------------------------------------------------- #


def test_strategy_triggers_cover_the_registry_exactly() -> None:
    assert set(TRIGGERS) == set(STRATEGY_OPERATORS)
    assert len(TRIGGERS) == len(STRATEGY_OPERATORS)


def test_every_unreachable_operator_states_why() -> None:
    assert set(UNREACHABLE_REASONS) == set(unreachable_operators())
    assert unreachable_operators(), "an empty gap list would make the column meaningless"
    for reason in UNREACHABLE_REASONS.values():
        assert reason.strip()


def test_trigger_grammar_is_one_of_the_three_documented_forms() -> None:
    for name, trigger in TRIGGERS.items():
        assert trigger in (ALWAYS, NEVER) or trigger.startswith(("signal.", "composition.", "gating.", "backtest.", "universe_rules.")), name


def test_a_default_candidate_enables_exactly_the_pipeline_stages() -> None:
    """Every unconditional stage is on, and the one weighting choice is equal."""

    plain = StrategyCandidate(
        name="plain",
        universe="csi_all",
        composition=CompositionSpec(top_n=20),
        rule="cross-sectional rank blend",
    )

    active = set(active_operators(plain))

    assert set(pipeline_operators()) <= active
    # EqualWeight is reached through the weighting key rather than the
    # unconditional sentinel: it is one of eight choices, and a candidate that
    # chose another one must not be counted as using it.
    assert active - set(pipeline_operators()) == {"EqualWeight"}


def test_active_operators_follow_the_enabling_configuration() -> None:
    """An operator appears because its own key is set, and only then."""

    layered = StrategyCandidate(
        name="layered",
        universe="csi_all",
        composition=CompositionSpec(
            top_n=20,
            weighting="rank",
            weight_cap=0.05,
            cash_residual_max=0.02,
            holding_buffer_entry=0.2,
        ),
        factor_names=("a", "b"),
        signal=SignalSpec(transform="log", standardize="zscore", winsorize_lower=0.02, winsorize_upper=0.98),
        gating=GatingSpec(
            layers=(
                GateLayer(factor="a", direction="top", quantile=0.8, min_pass=1),
                GateLayer(factor="b", direction="top", quantile=0.6, min_pass=1),
            )
        ),
        backtest=BacktestSpec(
            min_holding_days=5,
            vol_target_annual=0.15,
            vol_target_window=20,
            vol_target_min_scale=0.2,
            vol_target_max_scale=2.0,
        ),
        rule="layered",
    )

    active = set(active_operators(layered))

    assert {
        "RankWeight",
        "SingleNameCap",
        "CashResidualPolicy",
        "HoldingBuffer",
        "FactorTransform",
        "CrossSectionalStandardize",
        "Winsorize",
        "QuantileGate",
        "CascadedFactorGating",
        "MinimumHoldingPeriod",
        "PortfolioVolatilityTarget",
    } <= active
    assert "EqualWeight" not in active
    assert "DiversitySelector" not in active


def test_a_single_gate_layer_is_not_a_cascade() -> None:
    def gated(layers: int) -> StrategyCandidate:
        return StrategyCandidate(
            name=f"gated{layers}",
            universe="csi_all",
            composition=CompositionSpec(top_n=20),
            factor_names=("a", "b"),
            gating=GatingSpec(
                layers=tuple(
                    GateLayer(factor=name, direction="top", quantile=0.8, min_pass=1) for name in ("a", "b")[:layers]
                )
            ),
            rule="gated",
        )

    assert "QuantileGate" in active_operators(gated(1))
    assert "CascadedFactorGating" not in active_operators(gated(1))
    assert set(active_operators(gated(2))) >= {"QuantileGate", "CascadedFactorGating"}


def test_strategy_usage_summary_reports_the_unreachable_gap() -> None:
    summary = summarise_strategy_operator_usage([["TopKSelector", "EqualWeight"], ["TopKSelector"]])

    assert summary["operator_counts"] == {"TopKSelector": 2, "EqualWeight": 1}
    assert summary["catalogue_size"] == len(STRATEGY_OPERATORS)
    assert set(summary["unreachable_operators"]) == set(unreachable_operators())


def test_strategy_unused_operators_are_strategy_operators() -> None:
    """The gap list must be measured against the registry this layer owns.

    The shared summary measures its gap against the factor-side catalogue, so
    without the override the list names factor operators and hides the strategy
    operators this run never reached.
    """

    summary = summarise_strategy_operator_usage([["TopKSelector", "EqualWeight"]])

    unused = set(summary["unused_operators"])
    used = set(summary["operator_counts"])
    assert unused == set(STRATEGY_OPERATORS) - used
    assert not unused & used
    assert not unused & set(FACTOR_OPERATORS), sorted(unused & set(FACTOR_OPERATORS))


class _Evaluator:
    def __call__(self, candidate: StrategyCandidate) -> SearchEvaluation:
        return SearchEvaluation(
            own_q=0.1,
            measurement_valid=True,
            gate_passed=True,
            gate_failures=(),
            metrics={"observations": 10},
        )


class _TwoCompositions:
    """Two proposals over the same factors, differing only in composition.

    That pair is the shape the accounting is about: an operator set is a
    property of the *configuration*, so a weight cap must produce its own unit
    even when the factor names are identical.  Under M1 a proposal source is the
    only route into the tree, so the pair is offered as seeds.
    """

    def __init__(self) -> None:
        self._proposals = (
            Proposition(
                kind=EDGE_SEED,
                label="seed:plain",
                factor_names=("a", "b"),
                signal=SignalSpec(),
                gating=GatingSpec(),
                composition=CompositionSpec(top_n=20),
            ),
            Proposition(
                kind=EDGE_SEED,
                label="seed:capped",
                factor_names=("a", "b"),
                signal=SignalSpec(),
                gating=GatingSpec(),
                composition=CompositionSpec(top_n=20, weight_cap=0.04),
            ),
        )

    def seed_roots(self, count: int):
        return list(self._proposals[:count])

    def expand(self, _node, _k):
        return []


def test_the_engine_counts_one_operator_set_per_evaluated_configuration() -> None:
    engine = SearchEngine(evaluate=_Evaluator(), proposals=_TwoCompositions(), total_credits=2)

    result = engine.run(root_node(), max_nodes=200)

    assert result.operator_usage["units"] == 2
    assert result.operator_usage["operator_counts"]["TopKSelector"] == 2
    assert result.operator_usage["operator_counts"]["SingleNameCap"] == 1
    # Order-independent: which of the two configurations the walk reaches first
    # is a property of the selection policy, and the accounting is about the set
    # of configurations evaluated rather than the route that reached them.
    assert {tuple(sorted(row["operators"])) for row in result.trace} == {
        tuple(sorted(unit)) for unit in result.operator_usage["per_unit"]
    }
    assert set(result.operator_usage["unreachable_operators"]) == set(unreachable_operators())


def test_the_proposal_prompt_offers_every_agent_selectable_weighting_scheme() -> None:
    """The prompt's list is the vocabulary; it must not claim a wrong closed set."""

    assert set(PROPOSAL_WEIGHTING_SCHEMES) | set(INJECTED_ONLY_WEIGHTING_SCHEMES) == set(WEIGHTING_SCHEMES)
    assert not set(PROPOSAL_WEIGHTING_SCHEMES) & set(INJECTED_ONLY_WEIGHTING_SCHEMES)
    assert INJECTED_ONLY_WEIGHTING_SCHEMES, "the prompt would then be a wrong closed list again"
    for scheme in (*PROPOSAL_WEIGHTING_SCHEMES, *INJECTED_ONLY_WEIGHTING_SCHEMES):
        assert scheme in WEIGHTING_SCHEMES


def test_an_operator_the_catalogue_lacks_is_never_counted() -> None:
    """Guard against a trigger table that names something the registry does not."""

    for name in TRIGGERS:
        assert name in STRATEGY_OPERATORS
    with pytest.raises(KeyError):
        STRATEGY_OPERATORS["DirectionMap_Misspelled"]
