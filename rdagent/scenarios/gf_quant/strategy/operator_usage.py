"""Which strategy-layer operators one candidate configuration enables.

``operators.py`` answers "which operators exist"; this module answers the
runtime question a run report needs -- for one node's configuration, which of
them are switched on, and which are pipeline stages every evaluated node
carries regardless of its configuration.

The evidence for a trigger is the candidate's own canonical payload.  Every
enabling key is emitted by ``as_payload`` only while its operator is enabled
(the enabled-only convention the identity hash depends on), so a key that is
present means the operator is on and a missing key means it is off; no default
value has to be compared, and a default that changes in the spec cannot
silently flip a usage count.

Trigger grammar, evaluated against the payload:

* ``*``            -- unconditional pipeline stage;
* ``-``            -- not reachable from a candidate configuration (see
                      :data:`UNREACHABLE_REASONS`);
* ``path``         -- the dotted path is present and truthy;
* ``path=<json>``  -- the dotted path equals a JSON literal;
* ``path>=<int>``  -- the dotted path has at least that many elements.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from rdagent.scenarios.gf_quant.operator_usage import summarise_operator_usage
from rdagent.scenarios.gf_quant.strategy.candidate import StrategyCandidate
from rdagent.scenarios.gf_quant.strategy.operators import OPERATORS

ALWAYS = "*"
NEVER = "-"

TRIGGERS: Mapping[str, str] = {
    # ---- signal ------------------------------------------------------------
    "DirectionMap": ALWAYS,
    "CrossSectionalRank": ALWAYS,
    "Winsorize": "signal.winsorize_lower",
    "CrossSectionalStandardize": "signal.standardize",
    "FactorTransform": "signal.transform",
    "MissingValuePolicy": "signal.missing_value",
    "FactorBlend": "signal.blend_weights",
    "FactorGroupBlend": "signal.blend_groups",
    "FactorInteraction": "signal.interaction_pairs",
    "IndustryNeutralize": "signal.industry_neutralize",
    "StyleNeutralize": "signal.style_neutralize",
    "RegimeConditionalSignal": "signal.regime_states",
    # ---- selection ---------------------------------------------------------
    "TopKSelector": ALWAYS,
    "RankTieBreaker": ALWAYS,
    "QuantileGate": "gating.layers>=1",
    "CascadedFactorGating": "gating.layers>=2",
    "HoldingBuffer": "composition.holding_buffer_entry",
    "DiversitySelector": "composition.diversity_max_correlation",
    # ---- portfolio constraints --------------------------------------------
    "SingleNameCap": "composition.weight_cap",
    "SingleNameFloor": "composition.weight_floor",
    "IndustryWeightCap": "composition.industry_weight_cap",
    "CashResidualPolicy": "composition.cash_residual_max",
    "IndustryDeviationConstraint": "composition.industry_deviation_max",
    "StyleExposureConstraint": "composition.style_exposure_bounds",
    "BetaConstraint": "composition.beta_constraint_min",
    "FactorExposureConstraint": "composition.factor_exposure_bounds",
    # The projection runs exactly when some constraint above asked for it --
    # that is the condition its own enabling keys travel under.
    "ConstrainedWeightProjection": "composition.projection_max_iter",
    # ---- weights -----------------------------------------------------------
    "EqualWeight": 'composition.weighting="equal"',
    "RankWeight": 'composition.weighting="rank"',
    "ScoreProportionalWeight": 'composition.weighting="proportional"',
    "ScoreTransformWeight": 'composition.weighting="score_transform"',
    "InverseVolatilityWeight": 'composition.weighting="inverse_volatility"',
    "HierarchicalWeighting": 'composition.weighting="hierarchical"',
    "RiskParityWeight": 'composition.weighting="risk_parity"',
    "FactorRiskBudgetWeight": 'composition.weighting="factor_risk_budget"',
    # ---- rebalance and execution ------------------------------------------
    "RebalanceSchedule": ALWAYS,
    "SignalLag": ALWAYS,
    "DriftBandRebalance": "backtest.drift_band_name",
    "TurnoverShrinkage": "backtest.turnover_shrinkage",
    "MinimumHoldingPeriod": "backtest.min_holding_days",
    "ParticipationCap": "backtest.participation_max_rate",
    "LotRounding": "backtest.lot_rounding",
    "SideAwareTradability": "backtest.side_aware_tradability",
    "StagedExecution": "backtest.staged_max_days",
    "FixedExecutionCost": ALWAYS,
    # ---- risk control ------------------------------------------------------
    "PortfolioVolatilityTarget": "backtest.vol_target_annual",
    "DrawdownStateMachine": "backtest.drawdown_thresholds",
    "FactorDecayMonitor": "signal.decay_window",
    # ---- candidate pool filters -------------------------------------------
    "BaseUniverse": ALWAYS,
    "IndexMembershipFilter": "universe_rules.index_membership",
    "ListingAgeFilter": "universe_rules.listing_age",
    "StatusExclusionFilter": "universe_rules.status_exclusion",
    "PriceLimitTradabilityFilter": "universe_rules.price_limit",
    "LiquidityFilter": "universe_rules.liquidity",
    "PriceRangeFilter": "universe_rules.price_range",
    "DataQualityFilter": "universe_rules.data_quality",
    # ---- acceptance, audit and governance ---------------------------------
    "ReturnProfileDedup": NEVER,
    "StressScenarioCheck": NEVER,
    "ConcentrationMonitor": NEVER,
    "CostSensitivityAudit": NEVER,
    "ParameterPerturbationAudit": NEVER,
    "AblationAudit": NEVER,
    "FeasibilityAudit": NEVER,
    "DataLeakageAudit": NEVER,
    "WalkForwardEvaluation": NEVER,
    "StrategyManifestEmitter": NEVER,
    "ReproducibilityCheck": NEVER,
    "DeploymentGate": NEVER,
}

#: Why the ``NEVER`` entries cannot appear in a node's own operator set.
UNREACHABLE_REASONS: Mapping[str, str] = {
    name: (
        "acceptance / audit / governance operator: it is configured on the strategy "
        "acceptance request, not on the candidate, so a node evaluation never runs it"
    )
    for name in (
        "ReturnProfileDedup",
        "StressScenarioCheck",
        "ConcentrationMonitor",
        "CostSensitivityAudit",
        "ParameterPerturbationAudit",
        "AblationAudit",
        "FeasibilityAudit",
        "DataLeakageAudit",
        "WalkForwardEvaluation",
        "StrategyManifestEmitter",
        "ReproducibilityCheck",
        "DeploymentGate",
    )
}


def _resolve(payload: Mapping[str, Any], path: str) -> Any:
    current: Any = payload
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _trigger_fires(payload: Mapping[str, Any], trigger: str) -> bool:
    if trigger == ALWAYS:
        return True
    if trigger == NEVER:
        return False
    if ">=" in trigger:
        path, _, bound = trigger.partition(">=")
        value = _resolve(payload, path)
        try:
            return len(value) >= int(bound)
        except TypeError:
            return False
    if "=" in trigger:
        path, _, expected = trigger.partition("=")
        return _resolve(payload, path) == json.loads(expected)
    return bool(_resolve(payload, trigger))


def active_operators(candidate: StrategyCandidate) -> tuple[str, ...]:
    """The catalogue operators one candidate configuration enables, sorted."""

    payload = candidate.as_payload()
    return tuple(sorted(name for name, trigger in TRIGGERS.items() if _trigger_fires(payload, trigger)))


def unreachable_operators() -> tuple[str, ...]:
    """Catalogue operators no candidate configuration can enable, sorted."""

    return tuple(sorted(name for name, trigger in TRIGGERS.items() if trigger == NEVER))


def pipeline_operators() -> tuple[str, ...]:
    """Operators every evaluated configuration carries, whatever it configures."""

    return tuple(sorted(name for name, trigger in TRIGGERS.items() if trigger == ALWAYS))


def summarise_strategy_operator_usage(
    units: Iterable[Sequence[str]],
    *,
    include_per_unit: bool = True,
) -> dict[str, Any]:
    """Frequency table over per-node active-operator sets, plus the catalogue gaps."""

    summary = summarise_operator_usage(units, include_per_unit=include_per_unit)
    summary["catalogue_size"] = len(OPERATORS)
    # The shared summary measures its gap against the factor-side catalogue,
    # which is the wrong yardstick here: left alone, the "unused" list would
    # name factor operators the strategy layer never had, and would hide the
    # strategy operators this run did not reach.
    summary["unused_operators"] = sorted(set(OPERATORS) - set(summary["operator_counts"]))
    summary["unreachable_operators"] = {
        name: UNREACHABLE_REASONS[name] for name in unreachable_operators()
    }
    return summary
