"""The field contract an LLM strategy proposal is written against.

A proposal payload is read twice: the prompt tells the model what to emit, and
:class:`~rdagent.scenarios.gf_quant.strategy.candidate.CompositionSpec` (with
``SignalSpec`` and ``BacktestSpec``) tells it what is legal.  Those two readings
drifted apart in production -- proposals were refused for a ``risk_parity``
linkage the prompt never stated, crashed on a null where the decoder assumed a
number, and named book sizes the search's own ladder cannot walk.  The prompt is
prose and the validators are code, so nothing caught the drift.

This module is the seam between them.  Each :class:`CrossFieldRule` carries the
sentence the prompt shows, the validator message the rule mirrors, and a payload
that violates exactly that rule; the prompt renders the sentences and the guard
test replays the payloads through the engine, so a rule that stops being
enforced (or a prompt that stops mentioning one) fails a test instead of a run.
:data:`PROMPT_DEFAULTS` does the same job for the other class of drift -- a field
the prompt promises a default for and the decoder resolves differently.

The rules describe the framework's own contract.  Where a field is merely *read*
by one weighting scheme and ignored by the others, that is stated as a reading
fact in the prompt rather than listed here: an ignored knob is silent, not
illegal, and pretending otherwise would fail closed on every candidate that
carries the field's non-null default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from rdagent.scenarios.gf_quant.strategy.candidate import (
    BOOK_SIZE_RUNGS,
    DEFAULT_STANDARDIZE_MIN_STD,
)


@dataclass(frozen=True)
class CrossFieldRule:
    """One conditional rule, readable from three places at once.

    ``prompt`` is what the model is told, ``failure`` is the substring the
    validator raises when the rule is broken, and ``violation`` is the payload
    override that breaks it.  The guard test asserts all three line up, which is
    what makes the prompt a description of the validators rather than a
    paraphrase of them.
    """

    name: str
    prompt: str
    failure: str
    violation: Mapping[str, Any]


#: Conditional rules in the order they are printed.  Each ``violation`` is
#: applied on top of the compliant base payload the guard test builds.
CROSS_FIELD_RULES: tuple[CrossFieldRule, ...] = (
    CrossFieldRule(
        name="book_size",
        prompt=(
            f"top_n is one of {', '.join(str(rung) for rung in BOOK_SIZE_RUNGS)} -- the book sizes the "
            "search holds, so a proposed book can still be widened or narrowed afterwards"
        ),
        failure="top_n must be one of the book sizes the search holds",
        violation={"top_n": 30},
    ),
    CrossFieldRule(
        name="risk_parity_linkage",
        prompt=(
            "risk_parity_window, risk_parity_shrinkage_kind, risk_parity_shrinkage, "
            "risk_parity_tolerance and risk_parity_budgets are read only when weighting is risk_parity; "
            "with any other weighting leave every risk_parity_* key out, because a risk_parity_* key set "
            "to anything other than its default is refused"
        ),
        failure="risk_parity parameters require the risk_parity weighting",
        violation={"weighting": "equal", "risk_parity_shrinkage": 0.5},
    ),
    CrossFieldRule(
        name="score_transform_kind",
        prompt=(
            "score_transform_kind is required when weighting is score_transform and refused with any "
            "other weighting (score_transform_slope and score_transform_cut are read only by it)"
        ),
        failure="score_transform_kind is required when weighting is score_transform",
        violation={"weighting": "score_transform"},
    ),
    CrossFieldRule(
        name="weight_floor_ceiling",
        prompt="weight_floor must not exceed weight_cap",
        failure="weight_floor must not exceed weight_cap",
        violation={"weight_cap": 0.3, "weight_floor": 0.5},
    ),
    CrossFieldRule(
        name="holding_buffer_enabler",
        prompt=(
            "holding_buffer_entry is the enabler of the buffer: holding_buffer_retain and "
            "holding_buffer_max_extra are refused unless it is set (retain then defaults to entry)"
        ),
        failure="holding_buffer_retain and holding_buffer_max_extra require holding_buffer_entry",
        violation={"holding_buffer_max_extra": 2},
    ),
    CrossFieldRule(
        name="holding_buffer_retain_ceiling",
        prompt="holding_buffer_retain must not exceed holding_buffer_entry",
        failure="holding_buffer_retain must not exceed holding_buffer_entry",
        violation={"holding_buffer_entry": 0.4, "holding_buffer_retain": 0.6},
    ),
    CrossFieldRule(
        name="drift_band_enabler",
        prompt=(
            "drift_band_forced_days requires at least one of drift_band_name and drift_band_portfolio: "
            "a forced cadence with no band to skip on is meaningless"
        ),
        failure="drift_band_forced_days requires drift_band_name or drift_band_portfolio",
        violation={"drift_band_forced_days": 20},
    ),
    CrossFieldRule(
        name="participation_enabler",
        prompt=(
            "participation_max_rate is the enabler of the participation cap: participation_max_days, "
            "participation_amount_window and participation_unfilled are refused without it"
        ),
        failure="requires participation_max_rate",
        violation={"participation_max_days": 3},
    ),
    CrossFieldRule(
        name="participation_exclusive_with_staged",
        prompt=(
            "participation_max_rate and staged_max_days cannot be combined: both spread one rebalance "
            "over several days and the engine runs one allocator"
        ),
        failure="participation_cap and staged_execution are mutually exclusive",
        violation={"participation_max_rate": 0.1, "staged_max_days": 2},
    ),
    CrossFieldRule(
        name="lot_rounding_enabler",
        prompt="lot_min_notional and lot_rounding_mode are refused unless lot_rounding is true",
        failure="requires lot_rounding",
        violation={"lot_min_notional": 1000.0},
    ),
    CrossFieldRule(
        name="staged_enabler",
        prompt="staged_priority requires staged_max_days",
        failure="staged_priority requires staged_max_days",
        violation={"staged_priority": "score"},
    ),
    CrossFieldRule(
        name="vol_target_companions",
        prompt=(
            "vol_target_annual is the enabler of the volatility target: when it is set, "
            "vol_target_window (an integer >= 2), vol_target_min_scale (in (0, 1]) and "
            "vol_target_max_scale (>= 1) are all required, and they must bracket the no-op scale "
            "(min_scale < 1 <= max_scale)"
        ),
        failure="vol_target_window is required when vol_target_annual is provided",
        violation={"vol_target_annual": 0.2},
    ),
    CrossFieldRule(
        name="drawdown_companions",
        prompt=(
            "drawdown_thresholds is the enabler of the drawdown state machine: when it is set, "
            "drawdown_confirm_days, drawdown_recovery and drawdown_scales are all required, and none of "
            "the three is accepted without it"
        ),
        failure="drawdown_confirm_days is required when drawdown_thresholds is provided",
        violation={"drawdown_thresholds": {"warning": 0.1, "reduce": 0.2, "halt": 0.35}},
    ),
    CrossFieldRule(
        name="winsorize_pair",
        prompt=(
            "signal_winsorize_lower and signal_winsorize_upper are refused on their own: set both "
            "(0 <= lower < upper <= 1) or neither"
        ),
        failure="winsorize_lower and winsorize_upper must be provided together",
        violation={"signal_winsorize_lower": 0.05},
    ),
    CrossFieldRule(
        name="missing_ratio_enabler",
        prompt=(
            "signal_missing_max_fill_ratio requires signal_missing_value and is refused with drop_stock, "
            "which never fills"
        ),
        failure="missing_max_fill_ratio requires a missing_value policy",
        violation={"signal_missing_max_fill_ratio": 0.2},
    ),
    CrossFieldRule(
        name="blend_exclusive",
        prompt=(
            "signal_blend_weights and signal_blend_groups cannot be combined; signal_blend_groups must "
            "partition exactly the candidate factors"
        ),
        failure="blend_weights and blend_groups are mutually exclusive",
        violation={"signal_blend_weights": {"a": 1.0}, "signal_blend_groups": {"g": ["a", "b"]}},
    ),
    CrossFieldRule(
        name="interaction_terms_distinct",
        prompt="interaction terms must be distinct and may not repeat a pair",
        failure="interaction terms must be distinct",
        violation={"signal_interaction_pairs": [["a", "b", "product"], ["a", "b", "product"]]},
    ),
    CrossFieldRule(
        name="decay_enabler",
        prompt=(
            "signal_decay_window is the enabler of the factor-decay monitor: signal_decay_fail_periods, "
            "signal_decay_ic_threshold and signal_decay_scale are refused without it"
        ),
        failure="requires decay_window",
        violation={"signal_decay_scale": 0.5},
    ),
    CrossFieldRule(
        name="industry_codes_vocabulary",
        prompt=(
            "universe_industry_codes must name codes copied exactly from the industry list the prompt "
            "shows; a code outside it is refused"
        ),
        failure="universe_industry_codes names an industry code the run does not carry",
        violation={"universe_industry_codes": ["CI999"]},
    ),
)


#: Fields the prompt promises a default for.  The decoder resolves its defaults
#: from this mapping rather than from literals of its own, so a prompt that
#: announces a default and a decoder that applies a different one is not a
#: state the pair can reach.  ``None`` means "no default: the field is optional
#: and stays unset".
PROMPT_DEFAULTS: Mapping[str, Any] = {
    "score_transform_slope": 1.0,
    "score_transform_cut": 0.0,
    "holding_buffer_max_extra": 0,
    "inverse_vol_window": 20,
    "inverse_vol_multiply_score": False,
    "risk_parity_window": 60,
    "risk_parity_shrinkage_kind": "diagonal",
    "risk_parity_shrinkage": 0.1,
    "risk_parity_tolerance": 1e-8,
    "signal_lag": 1,
    "signal_winsorize_min_samples": 1,
    "signal_standardize_min_std": DEFAULT_STANDARDIZE_MIN_STD,
    "lot_rounding": False,
}


def render_rules() -> str:
    """The conditional rules as the prompt shows them."""

    return "\n".join(f"- {rule.prompt};" for rule in CROSS_FIELD_RULES)


def rules_by_name() -> dict[str, CrossFieldRule]:
    return {rule.name: rule for rule in CROSS_FIELD_RULES}
