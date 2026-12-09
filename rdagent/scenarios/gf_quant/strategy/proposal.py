"""LLM strategy proposal engine for one frozen factor working set.

The model produces declarative JSON only. It may choose factors and portfolio
parameters, but it never writes executable backtest code; deterministic local
or remote framework code remains responsible for composition, lag and the
immutable system execution-cost contract.

The prompt is not written twice.  Every vocabulary it offers is rendered from
the constant the validator uses, every default it announces comes from
:data:`proposal_contract.PROMPT_DEFAULTS` (which this module's decoder reads as
well), and the conditional rules it states come from
:data:`proposal_contract.CROSS_FIELD_RULES`.  The decoder's division of labour
is deliberate: *shape* is checked here, because a null or a non-numeric value
must not reach ``int()`` and come back as a TypeError that names no field, while
*which values are legal* stays with the specs, whose messages the prompt quotes.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping, Sequence

from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.gf_quant.strategy.candidate import (
    BOOK_SIZE_RUNGS,
    GATE_DIRECTIONS,
    INTERACTION_KINDS,
    MAX_INTERACTION_TERMS,
    MISSING_VALUE_POLICIES,
    RISK_PARITY_SHRINKAGE_KINDS,
    SCORE_TRANSFORM_KINDS,
    STANDARDIZE_KINDS,
    TRANSFORM_KINDS,
    BacktestSpec,
    CompositionSpec,
    ExecutionDataSpec,
    GateLayer,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
    UniverseSpec,
)
from rdagent.scenarios.gf_quant.strategy.costs import BUY_COST_BPS, SELL_COST_BPS
from rdagent.scenarios.gf_quant.strategy.orchestrator import StrategyProposalContext
from rdagent.scenarios.gf_quant.strategy.search.path_history import (
    render_intuition,
    render_path_history,
)
from rdagent.scenarios.gf_quant.strategy.proposal_contract import (
    PROMPT_DEFAULTS,
    render_rules,
)
from rdagent.scenarios.gf_quant.strategy.search.industry import IndustryCatalog
from rdagent.scenarios.gf_quant.strategy.search.node_policy import (
    REBALANCE_FREQUENCIES,
    normalise_frequency,
)

#: Weighting schemes a proposal may name.  ``hierarchical`` and
#: ``factor_risk_budget`` are implemented by the engine but stay out of the
#: vocabulary: both need panels the framework injects (group membership over
#: held symbols; factor exposures and their covariance), which is the same rule
#: that keeps ``industry_map``, ``risk_parity_budgets`` and ``universe_rules``
#: unprompted.  Naming them anyway would invite a scheme that always fails
#: closed on a real run.
PROPOSAL_WEIGHTING_SCHEMES: tuple[str, ...] = (
    "equal",
    "rank",
    "proportional",
    "score_transform",
    "inverse_volatility",
    "risk_parity",
)
INJECTED_ONLY_WEIGHTING_SCHEMES: tuple[str, ...] = (
    "hierarchical",
    "factor_risk_budget",
)

#: The strategy agent's temperature (plan 4.4, the 策略 row: 0.8).  Passed on
#: every call.  It used to inherit ``llm_conf.chat_temperature`` (0.5) by
#: omission, which is a number the plan never named.
STRATEGY_TEMPERATURE = 0.8

#: Structural retries before the proposal is voided (plan 4.4: 「结构校验失败
#: 重试 1 次，仍失败则该方案作废」).  One, and not a loop, for the same reason
#: the factor agent's is one: a retry budget has to be readable off the plan.
STRUCTURE_RETRIES = 1

#: Appended to the prompt when a candidate was refused.  The validator's own
#: message goes in verbatim: it names the offending field, and a paraphrase would
#: lose the one thing the model needs to correct.
_REFUSAL_FEEDBACK = (
    "\n\nThe previous answer was refused by the structure validator:\n{error}\n"
    "Return one complete corrected JSON object with exactly the keys listed above. "
    "Do not repeat that mistake.\n"
)


def _metric(metrics: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics:
            return metrics[name]
    return None


def _safe_name(value: Any, context: StrategyProposalContext) -> str:
    base = re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "strategy").strip()).strip("_").lower()
    base = base[:48] or "strategy"
    epoch_suffix = re.sub(r"[^A-Za-z0-9]+", "", context.epoch_id)[-8:] or "epoch"
    return f"{base}_{epoch_suffix}_t{context.trial_index:02d}"


# --------------------------------------------------------------------------- #
# Payload decoding.  A JSON null and a missing key are the same instruction --
# the model did not set the field -- so both resolve to the documented default.
# --------------------------------------------------------------------------- #


def _present(payload: Mapping[str, Any], key: str) -> Any:
    value = payload.get(key)
    return None if value is None else value


def _number(value: Any, key: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a number, got {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return number


def _optional_number(payload: Mapping[str, Any], key: str) -> float | None:
    value = _present(payload, key)
    return None if value is None else _number(value, key)


def _defaulted_number(payload: Mapping[str, Any], key: str) -> float:
    value = _present(payload, key)
    return float(PROMPT_DEFAULTS[key]) if value is None else _number(value, key)


def _whole(value: Any, key: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) != int(value)
    ):
        # Truncating here would bypass the specs' whole-number checks; reporting
        # it names the field instead of failing later on a value nobody can see.
        raise ValueError(f"{key} must be a whole number, got {value!r}")
    return int(value)


def _optional_whole(payload: Mapping[str, Any], key: str) -> int | None:
    value = _present(payload, key)
    return None if value is None else _whole(value, key)


def _defaulted_whole(payload: Mapping[str, Any], key: str) -> int | float | bool:
    value = _present(payload, key)
    return PROMPT_DEFAULTS[key] if value is None else _whole(value, key)


def _defaulted_flag(payload: Mapping[str, Any], key: str) -> bool:
    value = _present(payload, key)
    if value is None:
        return bool(PROMPT_DEFAULTS[key])
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    return value


def _optional_text(payload: Mapping[str, Any], key: str) -> str | None:
    value = _present(payload, key)
    return None if value is None else str(value)


def _number_or(payload: Mapping[str, Any], key: str, default: float) -> float:
    """A number field outside the prompt vocabulary: null takes the default."""

    value = _present(payload, key)
    return float(default) if value is None else _number(value, key)


def _default_text(key: str) -> str:
    """How a documented default is printed in the prompt.

    The guard test renders the same value the same way and looks for it beside
    the field name, so a prompt that announces one default while the decoder
    applies another cannot survive the suite.
    """

    value = PROMPT_DEFAULTS[key]
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _text(payload: Mapping[str, Any], key: str, default: str) -> str:
    value = _present(payload, key)
    return default if value is None else str(value)


def _mapping(payload: Mapping[str, Any], key: str) -> dict[str, Any] | None:
    """A JSON object field with string keys, values passed through to the spec."""

    value = _present(payload, key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a JSON object, got {type(value).__name__}")
    return {str(name): item for name, item in value.items()}


def _list_mapping(payload: Mapping[str, Any], key: str) -> dict[str, list[str]] | None:
    """A JSON object whose values are lists of names (``{group: [name, ...]}``)."""

    value = _mapping(payload, key)
    if value is None:
        return None
    for name, members in value.items():
        if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
            raise ValueError(f"{key}[{name!r}] must be a list of names")
    return {name: [str(member) for member in members] for name, members in value.items()}


def _nested_mapping(payload: Mapping[str, Any], key: str) -> dict[str, dict[str, Any]] | None:
    """A JSON object of JSON objects (``{name: {symbol: number}}``)."""

    value = _mapping(payload, key)
    if value is None:
        return None
    nested: dict[str, dict[str, Any]] = {}
    for name, inner in value.items():
        if not isinstance(inner, Mapping):
            raise ValueError(f"{key}[{name!r}] must be a JSON object")
        nested[name] = {str(symbol): number for symbol, number in inner.items()}
    return nested


class LLMStrategyProposalEngine:
    """Convert a real RD-Agent API response into a validated strategy candidate."""

    def __init__(
        self,
        api_backend: Any | None = None,
        *,
        universe: str = "csi_all",
        min_factors: int = 1,
        max_factors: int = 6,
        book_size_rungs: Sequence[int] = BOOK_SIZE_RUNGS,
        rebalance_frequency: str = "monthly",
        temperature: float = STRATEGY_TEMPERATURE,
        retries: int = STRUCTURE_RETRIES,
        industry_catalog: IndustryCatalog | None = None,
    ) -> None:
        if api_backend is None:
            from rdagent.oai.llm_utils import APIBackend

            api_backend = APIBackend()
        if not 1 <= min_factors <= max_factors <= 8:
            raise ValueError("factor bounds must satisfy 1 <= min <= max <= 8")
        # The floor is one (plan 7.4 item 6, "允许单因子策略").  It used to be
        # two, which made every single-factor intuition unreachable: the factor
        # agent was free to return one factor, and the strategy engine then
        # refused to build a strategy on it, so that branch could never produce
        # a leaf.  Raising the ceiling instead would be a different change; this
        # one only removes the contradiction between the two agents.
        rungs = tuple(int(rung) for rung in book_size_rungs)
        if not rungs or any(rung < 1 for rung in rungs) or tuple(sorted(set(rungs))) != rungs:
            raise ValueError("book size rungs must be distinct positive whole numbers in ascending order")
        frequency, note = normalise_frequency(rebalance_frequency, default="monthly")
        if note:
            raise ValueError(f"unsupported rebalance frequency: {rebalance_frequency!r}")
        self.api_backend = api_backend
        self.universe = universe
        self.min_factors = min_factors
        self.max_factors = max_factors
        self.book_size_rungs = rungs
        self.rebalance_frequency = frequency
        self.temperature = float(temperature)
        self.retries = int(retries)
        # The industries a proposal may name.  A run that knows its cache
        # passes the catalog it carries, so the prompt lists codes that
        # exist; without one the vendor's own list is used, and a code the
        # cache does not carry is refused at evaluation rather than
        # quietly selecting nothing.
        self.industry_catalog = industry_catalog or IndustryCatalog.default()

    @property
    def book_size_text(self) -> str:
        return ", ".join(str(rung) for rung in self.book_size_rungs)

    @staticmethod
    def _factor_payload(context: StrategyProposalContext) -> list[dict[str, Any]]:
        factors: list[dict[str, Any]] = []
        for factor in context.working_set.factors:
            metrics = factor.metrics
            factors.append(
                {
                    "name": factor.name,
                    "factor_id": factor.factor_id,
                    "family": factor.family,
                    "eligibility_tier": factor.eligibility_tier,
                    "theme": factor.theme,
                    "intended_role": factor.intended_role,
                    "direction": factor.direction,
                    "expression": factor.expression,
                    "rank_ic": _metric(metrics, "Rank_IC", "rank_ic"),
                    "rank_icir": _metric(metrics, "Rank_ICIR", "rank_icir"),
                    "annualized_return": _metric(metrics, "annualized_return"),
                    "sharpe": _metric(metrics, "sharpe"),
                    "max_drawdown": _metric(metrics, "max_drawdown"),
                    "turnover": _metric(metrics, "turnover"),
                    "coverage": _metric(metrics, "coverage"),
                }
            )
        return factors

    @staticmethod
    def _history_payload(context: StrategyProposalContext) -> list[dict[str, Any]]:
        return [
            {
                "strategy_name": outcome.strategy_name,
                "status": outcome.status,
                "gate_failures": list(outcome.gate_failures),
                "metrics": dict(outcome.metrics),
            }
            for outcome in context.prior_outcomes
        ]

    def _prompt(self, context: StrategyProposalContext) -> str:
        factors = json.dumps(self._factor_payload(context), ensure_ascii=False, indent=2)
        history = json.dumps(self._history_payload(context), ensure_ascii=False, indent=2)
        # Both blocks are empty unless the caller passes a critique, so a root --
        # which has nothing measured to critique and no executed spec yet -- gets
        # exactly the prompt it got before these fields existed.
        directive = str(getattr(context, "critique_directive", "") or "").strip()
        keeps = tuple(
            str(item).strip()
            for item in (getattr(context, "must_keep", ()) or ())
            if str(item).strip()
        )
        base = getattr(context, "base_strategy", None)
        critique_block = ""
        if directive:
            critique_block = (
                "\nThe critique of the last measurement asks for the change below.  It is\n"
                "the requirement of this call, not a list of things to avoid:\n"
                f"{directive}\n"
            )
        # Quoted, not enforced: no step after this prompt compares the proposal
        # against the list, so the wording must not read as a guarantee.  The block
        # is not gated on the directive either: a critique can fill only this box,
        # and the strategy call happens all the same.
        if keeps:
            critique_block += (
                "\nThe same critique also names what must stay.  It is quoted as\n"
                "written; nothing in this pipeline checks it automatically:\n"
                + "".join(f"- {item}\n" for item in keeps)
            )
        # The spec is the structure to start from, not a measurement.  A joint
        # node is designed before anything has run on it, so the heading cannot
        # say the backtest used these values.
        base_block = (
            "\nBase strategy specification for this proposal; preserve the settings\n"
            "the requested change does not touch:\n"
            f"{json.dumps(dict(base), ensure_ascii=False, indent=2, default=str)}\n"
            if base
            else ""
        )
        # The idea behind the branch, and the branch's own measured history.  The
        # history is the same block the factor agent and the critic are given, so
        # the three prompts cannot be read as telling different stories about
        # what has already been tried.
        intuition_block = render_intuition(getattr(context, "intuition", None))
        history_block = render_path_history(getattr(context, "path_history", ()) or ())
        return f"""
Design one auditable China A-share long-only portfolio strategy for inner trial
{context.trial_index} of epoch {context.epoch_id}.  The factor snapshot is
immutable ({context.snapshot_id}, data cutoff {context.data_cutoff}).

{intuition_block}

Available frozen factors:
{factors}

{history_block}
{critique_block}{base_block}
Prior trials in this same epoch (do not repeat a failed specification):
{history}

Return exactly one JSON object with these keys:
- name: short ASCII strategy name;
- hypothesis: why these factors should complement each other economically;
- factor_names: {self.min_factors}-{self.max_factors} distinct names copied exactly from the list;
- rebalance_frequency: one of {", ".join(REBALANCE_FREQUENCIES)} -- how often the
  book is re-selected.  It is a decision about the strategy, not a backtest
  setting: the evaluation window, the cost rates, the benchmark and the base
  universe stay fixed for the run and cannot be proposed.  A faster cadence trades more
  and is charged more; a slower one follows the signal less closely;
- universe_industry_codes: null or a list of CITIC level-1 industry codes copied
  exactly from the list below -- the book's stock pool is then limited to the
  names whose CITIC level-1 industry on each rebalance date is one of them, and
  a name with no classification on that date is not eligible; leave the field
  out to keep the pool of the specification this proposal revises, which is the
  whole universe for a root;{self._industry_example()} available industries: {self.industry_catalog.render()};
- rule: concise declarative score/selection description, never Python code;
- top_n: the number of holdings, which must be one of {self.book_size_text} --
  the book sizes the search holds; a proposed book keeps the ability to be
  widened or narrowed afterwards only while it sits on one of them;
- weighting: one of {", ".join(PROPOSAL_WEIGHTING_SCHEMES)}.  the engine also
  implements {", ".join(INJECTED_ONLY_WEIGHTING_SCHEMES)}, which need group
  membership and factor-exposure panels the framework injects rather than the
  proposal; do not name them;
- weight_cap: null or a number in (0, 1];
- weight_floor: null or a number in (0, 1] raising every held name to at
  least this weight (it must not exceed weight_cap); leave it null unless a
  minimum effective position is part of the hypothesis;
- score_transform_kind: only with weighting score_transform, and then required,
  one of {", ".join(SCORE_TRANSFORM_KINDS)}; score_transform_slope: positive
  number used by linear and sigmoid (default {_default_text("score_transform_slope")}); score_transform_cut: number
  used as the truncation point (truncated) or the sigmoid midpoint (default {_default_text("score_transform_cut")});
- inverse_vol_window: integer >= 2 (default {_default_text("inverse_vol_window")}) read only by the
  inverse_volatility weighting -- the volatility lookback over the realised
  daily returns up to each decision date; inverse_vol_min: null or a positive
  number flooring every volatility estimate; inverse_vol_multiply_score:
  boolean (default {_default_text("inverse_vol_multiply_score")}) -- multiply the inverse-volatility weights by the
  score before normalising; with any other weighting these keys are ignored
  rather than refused, so leave them out unless they are meant;
- risk_parity_window: integer >= 2 (default {_default_text("risk_parity_window")}) used only with weighting
  risk_parity -- the covariance lookback over the realised daily returns up to
  each decision date; risk_parity_shrinkage_kind: one of
  {", ".join(RISK_PARITY_SHRINKAGE_KINDS)} (default {_default_text("risk_parity_shrinkage_kind")}), risk_parity_shrinkage:
  number in [0, 1) (default {_default_text("risk_parity_shrinkage")}) -- the intensity of shrinking the
  covariance towards its diagonal; risk_parity_tolerance: a positive number
  (default {_default_text("risk_parity_tolerance")}) -- the covariance solver's convergence tolerance; all four,
  and risk_parity_budgets, are read
  only by the risk_parity weighting, and any of them left at a value other than
  its default with another weighting refuses the proposal;
- drift_band_name: null or a number in (0, 1] -- on a rebalance date, when no
  single name's target weight deviates from its drifted weight by more than
  this absolute band, the rebalance is skipped and the book keeps its drifted
  positions; drift_band_portfolio: null or a number in (0, 1] -- the same
  skip rule measured portfolio-wide as half the L1 weight change including
  cash (the same convention as the reported turnover); provide at least one
  of the two bands before using the next field;
- drift_band_forced_days: null or an integer >= 1 -- force a rebalance at
  least this many trading days after the previously executed one;
- turnover_shrinkage: null or a number in [0, 1) -- every executed rebalance
  moves only (1 - turnover_shrinkage) of the way from the drifted weights to
  the target weights, reducing turnover at the cost of tracking the signal
  more slowly; turnover_max_step: null or a number in (0, 1] -- hard cap on
  the per-rebalance turnover (half-L1 including cash) after shrinking;
- holding_buffer_entry: null or a number in (0, 1] -- percentile-from-the-top
  threshold a fresh name needs before it may enter the book on a rebalance
  date (the name must rank within the top this share of the valid
  cross-section); holding_buffer_retain: null or a number in (0, 1] no
  greater than holding_buffer_entry -- a held name that dropped out of the
  top_n keeps its seat while its percentile stays at or above this easier
  threshold (it collapses onto holding_buffer_entry when null);
  holding_buffer_max_extra: integer >= 0 (default {_default_text("holding_buffer_max_extra")}) -- how many rescued
  holdings may push the book beyond top_n; entry is the enabler: retain and
  max_extra are refused unless holding_buffer_entry is set;
- diversity_max_correlation: null or a number in [-1, 1] -- candidates are
  admitted in score order and a candidate whose correlation with an
  already-admitted name (measured on the realised daily returns available up
  to the decision date) exceeds this bound is skipped;
- min_holding_days: null or an integer >= 1 -- a name cannot be sold for this
  many completed trading days after the trade that entered it; the remaining
  book rescales proportionally to fund the blocked sale;
- participation_max_rate: null or a number in (0, 1] -- the share of a name's
  average traded amount a single day's order may consume; the remainder is
  worked over the following trading days (needs the injected traded-amount
  panels).  It is the enabler of the group: participation_max_days (integer
  >= 1), participation_amount_window (integer >= 1) and participation_unfilled
  (cancel or carry) are refused without it.  participation_unfilled carry (the
  default) keeps the remainder pending under participation_max_days and needs
  participation_max_days set; cannot be combined with staged_max_days;
- lot_rounding: boolean (default {_default_text("lot_rounding")}) -- round every executed weight down to
  a whole number of tradable lots; it is the enabler of lot_rounding_mode
  (down or nearest; refusing the field without it) and lot_min_notional (a
  positive number; a rounded order below this notional is dropped and stays in
  cash), both of which are refused unless lot_rounding is true;
- side_aware_tradability: null or one of block_buy, block_sell, block_both --
  a suspended name, or a name printing at its price limit, cannot be traded on
  the blocked side; the mask only blocks a trade, a held name keeps its
  position;
- staged_max_days: null or an integer >= 1 -- spread one rebalance over at
  most this many trading days, the remainder stays pending; staged_priority:
  null or one of score, weight -- the service order of the staged orders,
  defaulting to weight because it needs no score panel; it is refused unless
  staged_max_days is set; cannot be combined with participation_max_rate;
- vol_target_annual: null or a positive number -- the annualised volatility the
  realised book is scaled towards.  It is the enabler of the group:
  vol_target_window (integer >= 2), vol_target_min_scale (number in (0, 1])
  and vol_target_max_scale (number >= 1) are all required when it is set, and
  they must bracket the no-op scale (min_scale < 1 <= max_scale);
- drawdown_thresholds: null or an object mapping warning, reduce and halt to
  strictly increasing numbers in (0, 1] -- the drawdown levels that drive the
  state machine.  It is the enabler of the group: drawdown_confirm_days
  (integer >= 1), drawdown_recovery (number in (0, 1]) and drawdown_scales
  (an object mapping the same three state names to numbers in [0, 1], where a
  halt scale of 0.0 freezes the book rather than liquidating it) are all
  required when it is set and refused without it;
- signal_decay_window: null or an integer >= 2 -- the trailing number of
  decision periods the factor-decay monitor reads; it is the enabler of
  signal_decay_fail_periods (integer >= 1), signal_decay_ic_threshold (a
  finite number, the rank-IC level a period must stay strictly below to count
  as weak) and signal_decay_scale (a number in [0, 1], the share of its blend
  contribution a decaying factor keeps; the factor is scaled, never replaced);
- signal_lag: integer at least 1 (default {_default_text("signal_lag")});
- signal_transform: null or one of {", ".join(TRANSFORM_KINDS)} -- one
  optional monotone cross-sectional transform of every raw factor value
  before ranking (signal_transform_scale > 0 and signal_transform_shift are
  numbers used only by linear);
- signal_winsorize_lower and signal_winsorize_upper: null or quantiles with
  0 <= lower < upper <= 1, provided together or not at all;
  signal_winsorize_min_samples: integer >= 1 (default
  {_default_text("signal_winsorize_min_samples")});
- signal_standardize: null or one of {", ".join(STANDARDIZE_KINDS)};
- signal_standardize_min_std: positive number (default {_default_text("signal_standardize_min_std")});
- signal_missing_value: null or one of {", ".join(MISSING_VALUE_POLICIES)} -- how missing factor
  values are handled before ranking: drop_stock removes any symbol with a
  missing value from that factor's panel, cross_section_median fills each
  missing value with that date's cross-sectional median, neutral_rank fills
  missing percentile ranks with the neutral 0.5; signal_missing_max_fill_ratio:
  null or a number in (0, 1] -- fail instead of filling when more than this
  share of a date's cross-section would be filled; it needs a
  signal_missing_value policy and is refused with drop_stock, which never fills;
- signal_interaction_pairs: null or a list of at most {MAX_INTERACTION_TERMS} interaction
  terms, each a JSON list [factor_a, factor_b, kind] with two distinct factor
  names copied exactly from factor_names and kind one of
  {", ".join(INTERACTION_KINDS)}; the terms themselves must be distinct; each
  term builds one extra synthetic blend member from the two factors'
  post-direction percentile ranks and joins the final blend as an additional
  member;
- signal_blend_weights: null or an object mapping every blend member to a
  positive weight; the blend members are the candidate factors plus every
  interaction term named "factor_a*factor_b"; weights are normalized to sum
  to one; cannot be combined with signal_blend_groups;
- signal_blend_groups: null or an object mapping group names to disjoint
  factor-name lists that together partition exactly the candidate factors;
  the blend averages each group first (signal_blend_within_weights: null or
  an object mapping group name to that group's factor weights, default
  equal) and then averages the group scores plus every interaction term as
  singletons (signal_blend_group_weights: null or an object mapping group
  name to a positive weight, default equal); cannot be combined with
  signal_blend_weights;
- gating_layers: null or a non-empty list of quantile gate layers applied in
  order to the score panel, each a JSON object with exactly these keys:
  factor (copied exactly from factor_names), direction (one of
  {", ".join(GATE_DIRECTIONS)}), quantile (a number strictly between 0 and 1),
  min_pass (a whole number >= 1, default 1).  A symbol survives a date only
  when it passes every layer; a symbol that fails any layer receives no weight
  on that date;

Cross-field constraints.  These are the rules the engine enforces on top of the
per-field ranges above, and a proposal that breaks any of them is refused:
{render_rules()}

Use the frozen direction supplied for each factor.  Prefer complementary themes
and explain any conditional factor.  Do not use future data, do not invent a
factor, do not emit executable code, and do not optimize against a final holdout.
Transaction costs are not proposal fields. The system always charges
{BUY_COST_BPS:g} bps on buys and {SELL_COST_BPS:g} bps on sells; do not emit any
cost or fee key.
""".strip()

    def _top_n(self, payload: Mapping[str, Any]) -> int:
        raw = _present(payload, "top_n")
        if raw is None:
            raise ValueError(
                f"the strategy proposal must name top_n; choose one of the book sizes the search holds "
                f"({self.book_size_text})"
            )
        top_n = _whole(raw, "top_n")
        if top_n not in self.book_size_rungs:
            # The proposal arm and the search's structural ladder share one
            # vocabulary: a book size between rungs has no next move, so the
            # node would be frozen on that dimension.
            raise ValueError(
                f"top_n must be one of the book sizes the search holds ({self.book_size_text}), got {top_n}"
            )
        return top_n

    def _gating(self, payload: Mapping[str, Any]) -> GatingSpec:
        layers = _present(payload, "gating_layers")
        if layers is None:
            return GatingSpec()
        if not isinstance(layers, list):
            raise ValueError("gating_layers must be a list of gate layers")
        built: list[GateLayer] = []
        for position, layer in enumerate(layers):
            if not isinstance(layer, Mapping):
                raise ValueError(f"gating layer {position} must be a JSON object")
            for key in ("factor", "direction", "quantile"):
                if key not in layer:
                    raise ValueError(f"gating layer {position} is missing the {key!r} key")
            # Every value travels raw except the defaults: the layer's own checks
            # name the field and the rule, and ``int(None)`` used to report a
            # null min_pass as "each gating layer must be a JSON object".
            built.append(
                GateLayer(
                    factor=str(layer["factor"]),
                    direction=str(layer["direction"]),
                    quantile=layer["quantile"],
                    min_pass=1 if layer.get("min_pass") is None else layer["min_pass"],
                )
            )
        return GatingSpec(layers=tuple(built))

    def _signal(self, payload: Mapping[str, Any]) -> SignalSpec:
        raw_pairs = _present(payload, "signal_interaction_pairs") or ()
        if isinstance(raw_pairs, (str, bytes)) or not isinstance(raw_pairs, Sequence):
            raise ValueError("signal_interaction_pairs must be a list of [first, second, kind] triples")
        for pair in raw_pairs:
            # Same fail-closed rule as SignalSpec and the worker: no silent
            # truncation of an over-long pair.
            if not isinstance(pair, (list, tuple)) or len(pair) != 3:
                raise ValueError("each interaction pair must be a [first, second, kind] triple")
        blend_weights = _present(payload, "signal_blend_weights")
        if blend_weights is not None and not isinstance(blend_weights, Mapping):
            # Same message as SignalSpec/worker for a list-valued payload.
            raise ValueError("blend_weights must not be empty")
        return SignalSpec(
            transform=_optional_text(payload, "signal_transform"),
            transform_scale=_number_or(payload, "signal_transform_scale", 1.0),
            transform_shift=_number_or(payload, "signal_transform_shift", 0.0),
            winsorize_lower=_optional_number(payload, "signal_winsorize_lower"),
            winsorize_upper=_optional_number(payload, "signal_winsorize_upper"),
            winsorize_min_samples=_defaulted_whole(payload, "signal_winsorize_min_samples"),
            standardize=_optional_text(payload, "signal_standardize"),
            standardize_min_std=_defaulted_number(payload, "signal_standardize_min_std"),
            missing_value=_optional_text(payload, "signal_missing_value"),
            missing_max_fill_ratio=_optional_number(payload, "signal_missing_max_fill_ratio"),
            blend_weights=_mapping(payload, "signal_blend_weights"),
            blend_groups=_list_mapping(payload, "signal_blend_groups"),
            blend_group_weights=_mapping(payload, "signal_blend_group_weights"),
            blend_within_weights=_nested_mapping(payload, "signal_blend_within_weights"),
            interaction_pairs=tuple((str(pair[0]), str(pair[1]), str(pair[2])) for pair in raw_pairs),
            # Batch C2 signal operators (roadmap 4.6/4.7/4.12) are
            # data-dependent configuration inputs -- deliberately absent
            # from the prompt vocabulary (the industry map, style/risk
            # exposures and regime states are injections the agent cannot
            # know), but a hallucinated key still passes through and fails
            # closed in spec validation.
            industry_neutralize=_flag(payload, "signal_industry_neutralize", False),
            industry_neutralize_industry_map=_mapping(payload, "signal_industry_neutralize_industry_map"),
            industry_neutralize_method=_text(payload, "signal_industry_neutralize_method", "demean"),
            # Raw passthrough (fact 37 discipline): int() would silently
            # truncate 2.5 and bypass the whole-number fail-closed the
            # canonical payload path raises.
            industry_neutralize_min_group=_int_or(payload, "signal_industry_neutralize_min_group", 3),
            industry_neutralize_version=_optional_text(payload, "signal_industry_neutralize_version"),
            industry_neutralize_exposures=_nested_mapping(payload, "signal_industry_neutralize_exposures"),
            style_neutralize=_flag(payload, "signal_style_neutralize", False),
            style_neutralize_exposures=_nested_mapping(payload, "signal_style_neutralize_exposures"),
            style_neutralize_min_samples=_int_or(payload, "signal_style_neutralize_min_samples", 5),
            regime_states=_mapping(payload, "signal_regime_states"),
            regime_factor_groups=_list_mapping(payload, "signal_regime_factor_groups"),
            regime_lag=_int_or(payload, "signal_regime_lag", 1),
            # Batch 6 FactorDecayMonitor (roadmap 9.5).  Raw passthrough
            # (fact 37 discipline): the four values are whole/range
            # checked in SignalSpec, so int()/float() here would silently
            # truncate 2.5 and bypass the fail-closed path.
            decay_window=_present(payload, "signal_decay_window"),
            decay_fail_periods=_present(payload, "signal_decay_fail_periods"),
            decay_ic_threshold=_present(payload, "signal_decay_ic_threshold"),
            decay_scale=_present(payload, "signal_decay_scale"),
        )

    def _composition(self, payload: Mapping[str, Any]) -> CompositionSpec:
        return CompositionSpec(
            top_n=self._top_n(payload),
            weighting=_text(payload, "weighting", "equal"),
            weight_cap=_optional_number(payload, "weight_cap"),
            weight_floor=_optional_number(payload, "weight_floor"),
            weight_floor_allow_cash=_flag(payload, "weight_floor_allow_cash", True),
            score_transform_kind=_optional_text(payload, "score_transform_kind"),
            score_transform_slope=_defaulted_number(payload, "score_transform_slope"),
            score_transform_cut=_defaulted_number(payload, "score_transform_cut"),
            holding_buffer_entry=_optional_number(payload, "holding_buffer_entry"),
            holding_buffer_retain=_optional_number(payload, "holding_buffer_retain"),
            holding_buffer_max_extra=_defaulted_whole(payload, "holding_buffer_max_extra"),
            diversity_max_correlation=_optional_number(payload, "diversity_max_correlation"),
            industry_weight_cap=_optional_number(payload, "industry_weight_cap"),
            industry_map=_mapping(payload, "industry_map"),
            cash_residual_max=_optional_number(payload, "cash_residual_max"),
            inverse_vol_window=_defaulted_whole(payload, "inverse_vol_window"),
            inverse_vol_min=_optional_number(payload, "inverse_vol_min"),
            inverse_vol_multiply_score=_defaulted_flag(payload, "inverse_vol_multiply_score"),
            hierarchical_groups=_list_mapping(payload, "hierarchical_groups"),
            hierarchical_group_weights=_mapping(payload, "hierarchical_group_weights"),
            risk_parity_window=_defaulted_whole(payload, "risk_parity_window"),
            risk_parity_budgets=_mapping(payload, "risk_parity_budgets"),
            risk_parity_shrinkage_kind=_text(payload, "risk_parity_shrinkage_kind", PROMPT_DEFAULTS["risk_parity_shrinkage_kind"]),
            risk_parity_shrinkage=_defaulted_number(payload, "risk_parity_shrinkage"),
            risk_parity_tolerance=_defaulted_number(payload, "risk_parity_tolerance"),
            frb_budgets=_mapping(payload, "frb_budgets"),
            frb_exposures=_nested_mapping(payload, "frb_exposures"),
            frb_factor_covariance=_nested_mapping(payload, "frb_factor_covariance"),
            frb_idiosyncratic=_mapping(payload, "frb_idiosyncratic"),
            frb_idio_max=_optional_number(payload, "frb_idio_max"),
            frb_ridge=_number_or(payload, "frb_ridge", 0.0),
            # Batch C3 exposure-constraint families (roadmap
            # 6.4/6.5/6.6/6.7/6.9) are data-dependent configuration inputs
            # -- deliberately absent from the prompt vocabulary (the
            # benchmark weights, exposure matrices and betas are
            # injections the agent cannot know), but a hallucinated key
            # still passes through and fails closed in spec validation.
            industry_deviation_max=_present(payload, "industry_deviation_max"),
            industry_deviation_industry_map=_present(payload, "industry_deviation_industry_map"),
            industry_deviation_exempt=_present(payload, "industry_deviation_exempt") or (),
            industry_deviation_benchmark=_present(payload, "industry_deviation_benchmark"),
            style_exposure_bounds=_present(payload, "style_exposure_bounds"),
            style_exposure_matrix=_present(payload, "style_exposure_matrix"),
            style_exposure_benchmark=_present(payload, "style_exposure_benchmark"),
            beta_constraint_min=_present(payload, "beta_constraint_min"),
            beta_constraint_max=_present(payload, "beta_constraint_max"),
            beta_by_symbol=_present(payload, "beta_by_symbol"),
            factor_exposure_bounds=_present(payload, "factor_exposure_bounds"),
            factor_exposure_matrix=_present(payload, "factor_exposure_matrix"),
            projection_max_iter=_int_or(payload, "projection_max_iter", 512),
            projection_tolerance=_number_or(payload, "projection_tolerance", 1e-9),
        )

    def _industry_example(self) -> str:
        """A short example, but only when the catalog offers both codes.

        The example names the two manufacturing groups a reader can check
        against the cache (机械 and 电力设备).  A catalog that does not carry
        them gets no example rather than one it cannot copy.
        """

        codes = [code for code in ("CI26", "CI27") if self.industry_catalog.knows(code)]
        if len(codes) < 2:
            return ""
        names = " and ".join(self.industry_catalog.name_of(code) for code in codes)
        return f' for example ["CI26", "CI27"] limits the book to {names};'

    def _industry_codes(self, payload: Mapping[str, Any], context: StrategyProposalContext) -> tuple[str, ...]:
        """The industries the book may hold, and where that answer comes from.

        A proposal names them, and a code the run does not carry is refused:
        the filter would select nothing and the run would look like a strategy
        that simply did not trade.  A proposal that names none keeps the pool of
        the specification it revises, so a revision cannot quietly widen the
        stock pool it was asked to improve; a root revises nothing and keeps
        the whole universe.
        """

        raw = _present(payload, "universe_industry_codes")
        if raw is not None and (isinstance(raw, str) or not isinstance(raw, (list, tuple))):
            raise ValueError("universe_industry_codes must be a list of industry codes")
        codes = tuple(str(code).strip() for code in (raw or ()))
        if any(not code for code in codes):
            raise ValueError("universe_industry_codes must not contain empty codes")
        if len(codes) != len(set(codes)):
            raise ValueError("universe_industry_codes must not repeat a code")
        if not codes:
            base = getattr(context, "base_strategy", None) or {}
            return tuple(str(code) for code in (base.get("universe_industry_codes") or ()))
        unknown = [code for code in codes if not self.industry_catalog.knows(code)]
        if unknown:
            raise ValueError(
                "universe_industry_codes names an industry code the run does not carry: "
                + ", ".join(unknown[:3])
                + "; the run carries "
                + ", ".join(self.industry_catalog.codes)
            )
        return codes

    def _backtest(self, payload: Mapping[str, Any]) -> BacktestSpec:
        return BacktestSpec(
            signal_lag=_defaulted_whole(payload, "signal_lag"),
            drift_band_name=_optional_number(payload, "drift_band_name"),
            drift_band_portfolio=_optional_number(payload, "drift_band_portfolio"),
            drift_band_forced_days=_optional_whole(payload, "drift_band_forced_days"),
            turnover_shrinkage=_optional_number(payload, "turnover_shrinkage"),
            turnover_max_step=_optional_number(payload, "turnover_max_step"),
            min_holding_days=_optional_whole(payload, "min_holding_days"),
            # Batch 6 order layer and portfolio-risk operators.  Every key
            # travels raw (fact 37 discipline): whole-number and range
            # checks live in BacktestSpec.__post_init__, so a cast here
            # would truncate a non-whole payload before the fail-closed
            # message could fire.
            participation_max_rate=_present(payload, "participation_max_rate"),
            participation_max_days=_present(payload, "participation_max_days"),
            participation_amount_window=_present(payload, "participation_amount_window"),
            participation_unfilled=_present(payload, "participation_unfilled"),
            lot_rounding=_defaulted_flag(payload, "lot_rounding"),
            lot_min_notional=_present(payload, "lot_min_notional"),
            lot_rounding_mode=_present(payload, "lot_rounding_mode"),
            side_aware_tradability=_present(payload, "side_aware_tradability"),
            staged_max_days=_present(payload, "staged_max_days"),
            staged_priority=_present(payload, "staged_priority"),
            vol_target_annual=_present(payload, "vol_target_annual"),
            vol_target_window=_present(payload, "vol_target_window"),
            vol_target_min_scale=_present(payload, "vol_target_min_scale"),
            vol_target_max_scale=_present(payload, "vol_target_max_scale"),
            drawdown_thresholds=_present(payload, "drawdown_thresholds"),
            drawdown_confirm_days=_present(payload, "drawdown_confirm_days"),
            drawdown_recovery=_present(payload, "drawdown_recovery"),
            drawdown_scales=_present(payload, "drawdown_scales"),
        )

    def __call__(self, context: StrategyProposalContext) -> StrategyCandidate:
        """One strategy, with the plan's single structural retry (4.4).

        A refused candidate is not dropped on the first answer: the prompt is
        sent again with the validator's own message appended, which makes the
        second call a correction rather than another sample.  ``retries`` is one
        and the loop is bounded by it -- a model that answers the same way twice
        voids the plan, it does not extend the budget.
        """

        prompt = self._prompt(context)
        attempts = max(1, 1 + self.retries)
        last_error = ""
        for attempt in range(1, attempts + 1):
            user_prompt = prompt if not last_error else prompt + _REFUSAL_FEEDBACK.format(error=last_error)
            try:
                response = self.api_backend.build_messages_and_create_chat_completion(
                    user_prompt=user_prompt,
                    system_prompt=(
                        "You are the portfolio-construction component of a fundamental quant research agent. "
                        "Return strict JSON specifications; deterministic framework code performs every backtest."
                    ),
                    json_mode=True,
                    json_target_type=dict[str, Any],
                    temperature=self.temperature,
                )
                return self._decode(response, context)
            except ValueError as error:
                # ``json.JSONDecodeError`` included: an answer that is not JSON is
                # a structure failure like any other, and the message is what the
                # retry prompt quotes back to the model.
                last_error = str(error)
                # The retry spends a model call the caller's tally does not see,
                # so it says so here: a report that counted calls per strategy
                # would otherwise be off by one without any trace.
                if attempt < attempts:
                    logger.warning(f"strategy proposal refused on attempt {attempt}/{attempts}: {error}; retrying once")
                else:
                    logger.warning(f"strategy proposal voided after {attempt} attempt(s): {error}")
        raise ValueError(last_error)

    def _decode(self, response: str, context: StrategyProposalContext) -> StrategyCandidate:
        """The validated candidate, or ``ValueError`` naming what is wrong."""

        payload = json.loads(response)
        if not isinstance(payload, Mapping):
            raise ValueError("strategy proposal must be a JSON object")

        factor_names = tuple(str(value) for value in (_present(payload, "factor_names") or ()))
        if len(factor_names) != len(set(factor_names)):
            raise ValueError("strategy proposal contains duplicate factor names")
        if not self.min_factors <= len(factor_names) <= self.max_factors:
            raise ValueError(f"strategy proposal must use {self.min_factors}-{self.max_factors} factors")
        available = {factor.name for factor in context.working_set.factors}
        unknown = sorted(set(factor_names).difference(available))
        if unknown:
            raise ValueError(f"strategy proposal invented factors: {unknown[:3]}")

        frequency, frequency_note = normalise_frequency(
            _present(payload, "rebalance_frequency"), default=self.rebalance_frequency
        )

        return StrategyCandidate(
            name=_safe_name(payload.get("name"), context),
            universe=self.universe,
            composition=self._composition(payload),
            signal=self._signal(payload),
            gating=self._gating(payload),
            # Candidate-pool filters (roadmap section 3) are configuration
            # inputs, not agent-selectable parameters: deliberately absent
            # from the prompt vocabulary, but a hallucinated ``universe_rules``
            # key is still passed through and fails closed in spec validation.
            universe_rules=None if _present(payload, "universe_rules") is None else UniverseSpec.from_payload(
                dict(payload["universe_rules"])
            ),
            # The order-layer market panels (roadmap 8.6-8.9) are data
            # injections the agent cannot know: deliberately absent from the
            # prompt vocabulary, passed through in full, and fail-closed in
            # ExecutionDataSpec when malformed.
            execution_data=(
                None
                if _present(payload, "execution_data") is None
                else ExecutionDataSpec.from_payload(dict(payload["execution_data"]))
            ),
            # The industries the book may hold.  A proposal names them; a
            # proposal that names none keeps the pool of the specification
            # it revises.
            universe_industry_codes=self._industry_codes(payload, context),
            factor_names=factor_names,
            rule=str(_present(payload, "rule") or "cross-sectional rank blend").strip(),
            hypothesis=str(_present(payload, "hypothesis") or "").strip(),
            backtest=self._backtest(payload),
            rebalance_frequency=frequency,
            metadata={
                "proposal_backend": "rdagent_llm",
                "epoch_id": context.epoch_id,
                "trial_index": context.trial_index,
                "snapshot_id": context.snapshot_id,
                "working_set_id": context.working_set.working_set_id,
                # Why this node runs at this cadence.  An empty note means the
                # proposal named one of the five; a note means it named none or
                # something unusable and the run's own applied, which a reader
                # needs in order not to attribute the cadence to the strategy.
                "rebalance_frequency_note": frequency_note,
            },
        )


def _flag(payload: Mapping[str, Any], key: str, default: bool) -> bool:
    """A boolean field that is absent from the prompt vocabulary.

    These keys are injections rather than model choices, so a null reads as the
    default and a non-boolean fails closed with the field named.
    """

    value = _present(payload, key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    return value


def _int_or(payload: Mapping[str, Any], key: str, default: int) -> Any:
    """A whole-number field outside the prompt vocabulary, passed through raw.

    ``None`` takes the default; anything else travels untouched so the spec's
    own whole-number check speaks (a cast here would truncate 2.5 silently).
    """

    value = _present(payload, key)
    return default if value is None else value
