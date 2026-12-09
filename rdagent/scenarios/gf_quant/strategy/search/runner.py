"""Run assembly: panels, factors, evaluator, proposal source, loop, sidecar.

This is the only module that knows about *all* the pieces, and it exists so the
demo script and the tests can share one wiring instead of each rebuilding it.
Everything it assembles is an existing component: the proposal engines, the
acceptance services, the local engine, the search loop.

Three construction details are worth naming.

**One window.**  ``evaluation_start``/``evaluation_end`` are run-level.  The
same pair goes to the factor evaluator and to the backtest, so a factor verdict
and a strategy verdict describe one period.  The default is 2020-01-01 ..
2024-12-31.  Before M1 the two halves ran on different periods -- factors on
22-23, the strategy on the cache's own 20-26 -- which is how a run could hold
"the factor works" and "the strategy does not" at the same time.

The pair is a *request*: what a run is actually scored on is its intersection
with the dates the cache can serve, and that effective window is recorded on the
run and in the sidecar.  The production cache currently starts its prices on
2020-09-18, so a run there reports a shorter window rather than pretending to
have covered 2020.

**Panels before the slice.**  Factor panels are computed from the *full* cached
close series and only their rows are cut to the evaluation window.  A 60-day
factor computed after slicing has no value until 60 days into the window; the
warm-up is a property of the operator, not of the period being judged, and
dropping it would make the first quarter of every run look like a dead factor.

**Panels.**  In the first version they are derived from the cached close series
by the small, explicit set below -- momentum, volatility, reversal and
liquidity.  A factor panel in this engine is any date x symbol float frame, so
these are real inputs to the real rank pipeline, not placeholders; what they are
*not* is a substitute for a registry of accepted research factors.

**Directions.** The direction of a declared factor is a property of its
definition here, and stored factors carry theirs from the factor stage.  The
search never re-derives one, because a search free to flip a sign could always
improve its own Q without learning anything.
"""

from __future__ import annotations

import dataclasses
import json
import math
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from rdagent.scenarios.gf_quant.operator_usage import registry_operator_usage
from rdagent.scenarios.gf_quant.strategy.candidate import BacktestSpec
from rdagent.scenarios.gf_quant.strategy.search.actions import DEFAULT_RUN_SEED
from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.budget import DEFAULT_TOTAL_CREDITS
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    SearchDataCache,
    describe_universe,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    DataValidationMiddleware,
    FactorAgent,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    DEFAULT_C_PUCT,
    ProposalSource,
    SearchEngine,
    SearchRunResult,
)
from rdagent.scenarios.gf_quant.strategy.search.control import ControlChannel, control_path
from rdagent.scenarios.gf_quant.strategy.search.evaluator import (
    LOCAL_BACKEND,
    LocalBacktestEvaluator,
    build_evaluator,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_eval import (
    DEFAULT_EVALUATION_WINDOW,
    effective_window,
)
from rdagent.scenarios.gf_quant.strategy.search.industry import IndustryCatalog
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import (
    FieldCatalog,
    field_catalog,
    render_prompt_block,
)
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_RUN_END,
    EVENT_RUN_START,
    EVENT_STATE,
    EventJournal,
    NullJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.llm_guard import (
    CACHE_DIRECTORY_NAME,
    LlmGuard,
)
from rdagent.scenarios.gf_quant.strategy.search.report import build_report, write_report
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    load_state,
    previous_sidecar_path,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.panel_source import FactorPanelSource
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode, root_node
from rdagent.scenarios.gf_quant.strategy.service import (
    StrategyAcceptancePolicy,
    StrategyAcceptanceService,
    StrategyEvaluation,
)

# The declared factor panels and their frozen directions.  Long-only, so a
# factor's direction is the sign of its expected cross-sectional relation to
# forward return; these four are the standard price/volume family and need
# nothing beyond the cached close series.
DECLARED_FACTORS: Mapping[str, int] = {
    "mom_20": 1,
    "mom_60": 1,
    "vol_20": -1,
    "rev_5": 1,
    "illiq_20": 1,
}


def declared_factor_panels(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build the declared factor panels from the cached close series.

    The argument is the *price* panel, which is what ``build_panels`` hands a
    builder: the whole cached history, so a rolling window is already warm when
    the evaluation window opens.  An earlier version read its argument as a
    return panel and rebuilt a price level out of it, which is right only for a
    panel that already was returns -- and it was handed prices, so the
    compounded level ran past the largest finite float after about five months
    and every panel it produced was meaningless.  The panels below are computed
    from prices directly.

    Every panel is computed from values up to and including the decision date
    only: the engine's own signal lag then delays the trade, so no panel may
    embed a forward-looking window.  ``min_periods`` is left at the pandas
    default for the rolling windows, which yields ``NaN`` during warm-up rather
    than a fabricated partial estimate; the rank pipeline already treats a
    missing value as "not selectable today".
    """

    if close.empty:
        raise ValueError("close panel is empty; cannot build factor panels")
    # A day without a price leaves the return on that day undefined rather
    # than zero: a name that did not trade has no return to compound.
    returns = close.pct_change(fill_method=None)
    panels: dict[str, pd.DataFrame] = {
        "mom_20": close.pct_change(20, fill_method=None),
        "mom_60": close.pct_change(60, fill_method=None),
        "vol_20": returns.rolling(20).std() * (252**0.5),
        "rev_5": close.pct_change(5, fill_method=None).mul(-1.0),
        # Illiquidity proxy: a name whose returns move more per unit of turnover
        # is harder to trade, which is the effect the factor is meant to capture.
        "illiq_20": returns.abs().rolling(20).mean(),
    }
    return {name: panel.astype(float) for name, panel in panels.items()}


def declared_directions(names: tuple[str, ...]) -> dict[str, int]:
    missing = [name for name in names if name not in DECLARED_FACTORS]
    if missing:
        raise ValueError(f"unknown declared factor(s): {missing[:3]}")
    return {name: DECLARED_FACTORS[name] for name in names}


@dataclass
class SearchRun:
    """One assembled run, kept as an object so a caller can inspect its parts."""

    result: SearchRunResult
    sidecar: Path
    run_id: str
    cache_summary: Mapping[str, Any]
    evaluator: LocalBacktestEvaluator
    warnings: list[str] = field(default_factory=list)
    # Measured, not estimated: the number of proposal-engine invocations the run
    # made.  A report that states an LLM call count has to be able to point at
    # the counter behind it.
    llm_proposal_rounds: int = 0
    strategy_proposal_rounds: int = 0
    factor_candidates_evaluated: int = 0
    factors_accepted: tuple[str, ...] = ()
    proposal_notes: tuple[str, ...] = ()
    factor_operator_usage: Mapping[str, Any] = field(default_factory=dict)
    journal_path: Path | None = None
    stopped: bool = False
    # The window both halves of the run were scored on, as they were resolved
    # against the cache.  Reported because "which period" is the first question
    # a number without a period raises.
    evaluation_start: str = DEFAULT_EVALUATION_WINDOW[0]
    evaluation_end: str = DEFAULT_EVALUATION_WINDOW[1]
    # The intersection of that request with the dates the cache can serve.  Equal
    # to the request when the cache covers it; earlier/later otherwise, and then
    # every Q in this run is a statement about *these* dates.
    effective_evaluation_start: str = ""
    effective_evaluation_end: str = ""
    window_truncated: bool = False
    exit_reason: str = ""
    credits_unspent: int = 0
    # What the factor prompt was allowed to name, and why every absent field was
    # absent.  Reported rather than logged: "the cache serves 9 of the executor's
    # 20 fields" is a fact a reader of the run's factor results needs.
    field_catalog: FieldCatalog | None = None
    # The four agents' own account of the run: the root round, every factor
    # verdict with its Rank_IC beside its data-availability status, and every
    # refused proposal with its reason.  ``None`` when the run used a source that
    # has no such log (the declared source, or an injected test double).
    agent_chain: Mapping[str, Any] | None = None
    # The run-level cadence.  A node may name its own; this is what applies to
    # the nodes that do not, and it is stated once for the whole run because the
    # costs and the window are also run-level.
    rebalance_frequency: str = "monthly"
    # The two M4 artefacts, written from the sidecar just after it is written.
    # ``None`` only if the sidecar could not be re-read, which would itself be
    # the bug worth reporting.
    report_json: Path | None = None
    report_markdown: Path | None = None


def build_action_generator(
    *,
    factor_names: tuple[str, ...],
    strategy_engine: Any | None = None,
    strategy_context_factory: Any | None = None,
    seed: int = DEFAULT_RUN_SEED,
) -> Any:
    """The legacy action space over the declared factors, kept for old callers.

    This is the only place the new run path and ``actions.ActionGenerator``
    meet, and it exists because a pre-M1 caller constructs it directly.  The new
    loop does not take an action generator: it takes a ``ProposalSource``.  A
    caller that wants the old space can still build one here; the new loop takes
    a :class:`ProposalSource` instead, and :class:`DeclaredProposalSource` is the
    adapter this module actually uses.
    """

    from rdagent.scenarios.gf_quant.strategy.search.actions import ActionGenerator

    return ActionGenerator(
        factor_registry=_DeclaredFactorRegistry(factor_names),
        factor_service=None,
        proposer=None,
        strategy_engine=strategy_engine,
        strategy_context_factory=strategy_context_factory,
        seed=seed,
    )


def build_factor_proposer(factor_registry: Any, factor_service: Any) -> Any | None:
    """Wire the existing DSL proposer, or ``None`` when the LLM is unusable.

    Configuration goes through the repository's own
    :func:`rdagent.app.gf_rd_loop.conf.configure_gf_llm_backend` -- the same
    entry point the two GF loops call at startup -- rather than a new settings
    path.  A missing credential is reported as "no proposer" instead of raised:
    the design's factor actions have two sources, and losing the proposal one
    must leave the registry source working rather than abort the search.
    """

    from rdagent.app.gf_rd_loop.conf import configure_gf_llm_backend

    configure_gf_llm_backend()
    try:
        from rdagent.scenarios.gf_quant.mining import RDAGentDSLProposer

        proposer = RDAGentDSLProposer()
    except Exception as error:
        warnings.warn(f"factor DSL proposer unavailable: {type(error).__name__}: {error}", stacklevel=2)
        return None
    if factor_registry is None or factor_service is None:
        warnings.warn(
            "factor proposer built but no registry/acceptance service was supplied; "
            "proposed factors would never be gated, so the proposer is not wired",
            stacklevel=2,
        )
        return None
    return proposer


def build_strategy_engine() -> Any | None:
    """Wire the existing LLM strategy proposal engine, or ``None`` when unusable.

    Same convention and same degradation rule as the factor proposer.  The
    engine is returned, not called: the search's action space reads it through
    the ``LLMStrategyProposalEngine`` prompt vocabulary that already exists.
    """

    from rdagent.app.gf_rd_loop.conf import configure_gf_llm_backend

    configure_gf_llm_backend()
    try:
        from rdagent.scenarios.gf_quant.strategy.proposal import LLMStrategyProposalEngine

        return LLMStrategyProposalEngine()
    except Exception as error:
        warnings.warn(f"strategy proposal engine unavailable: {type(error).__name__}: {error}", stacklevel=2)
        return None


class _DeclaredFactorRegistry:
    """Minimal read-only stand-in with the two methods the generator uses."""

    class _Record:
        def __init__(self, name: str) -> None:
            self.name = name

    def __init__(self, names: tuple[str, ...]) -> None:
        self._names = tuple(names)

    def list(self, *, status: str | None = None) -> list[Any]:
        if status not in (None, "accepted"):
            return []
        return [self._Record(name) for name in self._names]


def build_local_proposal_chain(
    *,
    cache: SearchDataCache,
    work_dir: str | Path,
    factor_registry: Any | None = None,
    window: tuple[str, str] | None = None,
) -> tuple[Any, Any, Any, list[str], FieldCatalog]:
    """Assemble the local factor-proposal chain: proposer + RankIC gate + registry.

    Returns ``(proposer, factor_service, registry, notes, catalog)``.  Every
    collaborator is the existing one -- ``RDAGentDSLProposer`` for proposals,
    ``FactorAcceptanceService`` for the gate, ``FactorRegistry`` for accepted
    records -- with only the evaluator swapped from remote to local.  A missing
    API credential is reported as a note and yields no proposer rather than an
    exception, because the registry-only action space still runs.

    The fifth return value is the field catalogue: the executor's vocabulary
    intersected with what this cache holds.  It is built here, once, because the
    prompt (the factor agent) and the pre-flight check (the validation
    middleware) have to agree on it -- two constructions of the same intersection
    would drift, and the drift would show up as a proposal that the prompt
    allowed and the screen refused.
    """

    from rdagent.scenarios.gf_quant import gate_policy
    from rdagent.scenarios.gf_quant.registry import FactorRegistry
    from rdagent.scenarios.gf_quant.service import FactorAcceptanceService
    from rdagent.scenarios.gf_quant.strategy.search.factor_eval import (
        LocalRankICFactorEvaluator,
        settings_for_cache,
        verify_cache_layout,
    )
    from rdagent.scenarios.gf_quant.strategy.search.field_catalog import field_catalog

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    layout = verify_cache_layout(cache.root)
    catalog = field_catalog(cache.root)
    if layout["missing_prompted"]:
        notes.append("cache lacks prompted fields: " + ", ".join(layout["missing_prompted"]))
    if catalog.absent:
        notes.append(
            "fields the executor accepts but this cache cannot serve: "
            + ", ".join(sorted(catalog.absent))
        )
    notes.append(
        f"factor prompt vocabulary: {len(catalog.all_fields())} field(s) "
        f"({len(catalog.direct)} direct, {len(catalog.financial_fields)} financial), "
        f"source {catalog.vocabulary_source}"
    )
    settings = settings_for_cache(cache, window=window or DEFAULT_EVALUATION_WINDOW)
    notes.append(f"local RankIC window {settings.start}..{settings.end}")
    evaluator = LocalRankICFactorEvaluator(
        cache=cache,
        settings=settings,
        artifact_dir=work / "factor_artifacts",
    )
    registry = factor_registry or FactorRegistry(work / "factor_registry.sqlite")
    # The gate selection comes from the temporary regime switch; setting that
    # switch back to empty restores the full calibrated gate set without touching
    # this call.  See rdagent/scenarios/gf_quant/gate_policy.py.
    selection = gate_policy.active_gates()
    service = FactorAcceptanceService(registry, evaluator, active_gates=selection)
    if selection is None:
        notes.append("acceptance gates: all calibrated gates enforced")
    else:
        suppressed = sorted(set(gate_policy.GATE_ORDER) - set(selection))
        notes.append(f"acceptance gates enforced: {len(selection)}/10")
        notes.append(f"acceptance gates suppressed: {', '.join(suppressed)}")

    from rdagent.app.gf_rd_loop.conf import configure_gf_llm_backend

    # The repository's own LLM wiring; calling it here rather than reading a
    # settings object keeps one configuration path for both GF loops and the
    # search.
    configure_gf_llm_backend()
    try:
        from rdagent.scenarios.gf_quant.mining import RDAGentDSLProposer

        proposer = RDAGentDSLProposer()
    except Exception as error:
        notes.append(f"factor proposer unavailable: {type(error).__name__}: {error}")
        proposer = None
    return proposer, service, registry, notes, catalog


#: The factor statistics a snapshot item carries into the strategy prompt.  The
#: prompt prints exactly these names (``proposal._factor_payload``), and the two
#: scores are computed from the same mapping by ``snapshot``'s own helpers, so a
#: key missing here would score as zero rather than as "not measured".
SNAPSHOT_METRIC_KEYS = ("rank_ic", "rank_icir", "coverage", "turnover")


def _factor_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    """One factor record's statistics, with the unmeasured keys left out.

    A ``None`` is dropped rather than written as null: ``metrics_json`` is what
    the strategy agent reads, and a null there says "measured as nothing" where
    the truth is "this run never measured it".
    """

    metrics: dict[str, Any] = {}
    for key in SNAPSHOT_METRIC_KEYS:
        value = record.get(key)
        if value is not None:
            metrics[key] = value
    return metrics


def _snapshot_member(
    node: Any,
    name: str,
    record: Mapping[str, Any],
    directions: Mapping[str, int],
) -> Any:
    """One factor of a node, as the strategy engine's context sees it.

    Everything here comes off the node's own record except the direction, which
    is a property of the factor's definition and is passed in from the run.  The
    scores go through ``snapshot._quality_score`` / ``_stability_score`` rather
    than a second formula: a strategy prompt ranked on a different score from the
    one the snapshot builder uses would describe two factors differently
    depending on which path produced them.

    ``family`` and ``expression`` fall back to the old constants only when the
    record has neither -- a node built before the factor agent recorded
    statistics -- because a fundamental factor labelled ``price_volume`` is a
    wrong fact in the prompt, not a missing one.
    """

    from rdagent.scenarios.gf_quant.strategy.snapshot import (
        FactorSnapshotItem,
        _quality_score,
        _stability_score,
    )

    metrics = _factor_metrics(record)
    direction = int(directions.get(name, 1))
    return FactorSnapshotItem(
        factor_id=f"search_{node.config_hash[:12]}_{name}",
        name=str(name),
        family=str(record.get("role") or "price_volume"),
        expression=str(record.get("expression") or name),
        eligibility_tier="core",
        eligibility_reason="held by the search node this context describes",
        artifact_path=f"search://{node.config_hash[:12]}/{name}",
        artifact_checksum=node.config_hash,
        direction=direction,
        theme="search",
        intended_role="member",
        correlation_cluster="",
        quality_score=_quality_score(metrics),
        stability_score=_stability_score(metrics, direction),
        metrics_json=json.dumps(metrics, ensure_ascii=False, sort_keys=True),
        # A search node carries no timestamp for its factor set; the neighbour's
        # answer would be to invent one, so the field stays empty.
        source_updated_at="",
    )


def build_strategy_context_factory(
    *,
    directions: Mapping[str, int],
    evaluation_start: str,
    evaluation_end: str,
) -> Any:
    """Build the strategy engine's context from the node being expanded.

    ``LLMStrategyProposalEngine`` expects a frozen working set and a trial
    index, which belong to the collaboration layer's epoch machinery.  The joint
    search has no epochs -- it has nodes -- so the context is synthesised here
    from the node: the working set holds the factors the node carries, the trial
    index is its depth, and the snapshot checksum is its configuration hash.
    That keeps the engine's prompt vocabulary intact while giving it a truthful
    description of what the search is currently looking at.

    Directions come from the caller because they are a property of a factor's
    definition, not of the node, and the search never re-derives one.  Artifact
    provenance is the one field with no search-side counterpart: the node's
    factors were evaluated by the local evaluator, so the node's own
    configuration hash stands in as the version stamp.

    The statistics are the node's, not a placeholder: a strategy agent shown
    "{}" for every factor proposes against an empty description of what the
    search is holding, which is what this factory used to do.
    """

    from rdagent.scenarios.gf_quant.strategy.orchestrator import StrategyProposalContext
    from rdagent.scenarios.gf_quant.strategy.snapshot import (
        FactorWorkingSet,
        working_set_id_for,
    )

    def factory(node: Any, directive: str = "", revision: bool = False) -> Any:
        # The node's own factor records, one per factor: ``factor_records`` merges
        # the evaluated statistics with the draft the factor agent wrote, so the
        # record here is the same one the sidecar and the report print.  Reading
        # ``factor_stats`` directly would miss the expression and hypothesis of a
        # factor whose statistics were never written.
        records = {str(record["name"]): record for record in node.factor_records()}
        members = tuple(
            _snapshot_member(node, name, records.get(str(name)) or {}, directions)
            for name in node.factor_names
        )
        core_limit = max(len(members), 1)
        factor_ids = [member.factor_id for member in members]
        working_set = FactorWorkingSet(
            working_set_id=working_set_id_for(node.config_hash, factor_ids, core_limit, 0),
            snapshot_id=node.config_hash,
            snapshot_checksum=node.config_hash,
            core_limit=core_limit,
            conditional_limit=0,
            factors=members,
        )
        return StrategyProposalContext(
            epoch_id=f"search_{node.config_hash[:12]}",
            trial_index=int(node.depth),
            data_cutoff=evaluation_end,
            snapshot_id=node.config_hash,
            working_set=working_set,
            prior_outcomes=tuple(_outcome_for(failure) for failure in node.gate_failures[:3]),
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
            # A revision states the spec it revises even when the critique filled
            # only the factor box -- the first expansion fires a strategy call
            # anyway, and that call is replacing a structure it should be able to
            # see.  A root is asked with ``revision=False`` and no directive, so
            # its prompt is the one it had before these fields existed.
            critique_directive=str(directive or ""),
            base_strategy=node.strategy_record() if revision else None,
            # The idea the branch implements.  The node carries it, and a
            # strategy designed without it has the factors but not the reason
            # they belong together.
            intuition=dict(node.intuition or {}),
        )

    return factory


def _outcome_for(failure: str) -> Any:
    from rdagent.scenarios.gf_quant.strategy.orchestrator import TrialOutcomeSummary

    return TrialOutcomeSummary(
        trial_index=0,
        strategy_name=failure,
        status="rejected",
        gate_failures=(failure,),
        metrics={},
    )


class DeclaredProposalSource:
    """The M1 proposal source: seeded factor sets, expanded by appending factors.

    It exists so the new loop can run end to end on the declared panels without
    an LLM, and so an assembled run has *something* to search.  It is not the
    plan's production producer -- that is M2's five agents behind the same
    ``ProposalSource`` protocol -- and it is deliberately not the old
    ``ActionGenerator``: that one is an action space with its own draws, priors
    and placeholder ordering, and re-using it here would put two decision
    mechanisms inside one loop, which is exactly the arrangement the plan
    replaces (plan "不改的东西": no runtime switch back to the old engine).

    Seeds are the first ``seed_count`` declared factors, each on its own; an
    expansion appends one unused declared factor at a time.  The result is a tree
    with real branching, honest accounting and no claim to be a good search.
    """

    def __init__(
        self,
        *,
        factor_names: Sequence[str],
        seed_count: int = 5,
        top_n: int = 8,
    ) -> None:
        from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec

        self.factor_names = tuple(factor_names)
        self.seed_count = int(seed_count)
        self.top_n = int(top_n)
        self._specs = (SignalSpec(), GatingSpec(), CompositionSpec(top_n=self.top_n))

    def seed_roots(self, count: int) -> list[Any]:
        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
        from rdagent.scenarios.gf_quant.strategy.search.tree import EDGE_SEED

        signal, gating, composition = self._specs
        wanted = min(int(count), self.seed_count, len(self.factor_names))
        return [
            Proposition(
                kind=EDGE_SEED,
                label=f"seed:{name}",
                factor_names=(name,),
                signal=signal,
                gating=gating,
                composition=composition,
                detail=f"declared factor {name} on its own",
            )
            for name in self.factor_names[:wanted]
        ]

    def expand(self, node: TreeNode, k: int) -> list[Any]:
        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
        from rdagent.scenarios.gf_quant.strategy.search.tree import EDGE_FACTOR_EDIT, MAX_FACTORS

        if len(node.factor_names) >= MAX_FACTORS:
            return []
        held = set(node.factor_names)
        proposals: list[Any] = []
        for name in self.factor_names:
            if len(proposals) >= int(k):
                break
            if name in held:
                continue
            proposals.append(
                Proposition(
                    kind=EDGE_FACTOR_EDIT,
                    label=f"factor_edit:{node.node_id}:{name}",
                    factor_names=tuple([*node.factor_names, name]),
                    signal=node.signal,
                    gating=node.gating,
                    composition=node.composition,
                    detail=f"append declared factor {name}",
                )
            )
        return proposals


def _resolve_agent_backend(
    *,
    cache_dir: str | Path | None = None,
    round_id: str | None = None,
) -> Any | None:
    """The repository's LLM backend, wrapped in this round's guard, or ``None``.

    Configuration goes through ``configure_gf_llm_backend`` -- the same entry
    point the two GF loops and the factor proposer use -- so there is one
    settings path rather than a fourth.  A missing credential is ``None`` and the
    caller records it: a run with no model has no intuition, and inventing one is
    the failure this returns instead of.

    The backend comes back inside an :class:`LlmGuard`, which is where plan 6.4's
    three model-call guards live.  One instance per invocation, because the
    ceiling is 单轮: the caller builds this once and hands it to every agent in
    the chain, so five agents spend from one count rather than five agents
    spending 200 calls each.  ``round_id`` names the prompt cache file and
    ``cache_dir`` places it, both under this run's own work directory, so a
    continuation that reuses the directory starts with an empty cache.

    A caller that injects its own backend through ``run_search(agent_backend=…)``
    does not come through here and is not wrapped.  That is deliberate on the
    tests' account -- a cache between a scripted backend and its assertions would
    stop the second identical prompt from reaching the script -- and the run says
    in the report that the guard was not installed, rather than reporting zeros.
    """

    from rdagent.app.gf_rd_loop.conf import configure_gf_llm_backend

    configure_gf_llm_backend()
    try:
        from rdagent.oai.llm_utils import APIBackend

        return LlmGuard(APIBackend(), cache_dir=cache_dir, round_id=round_id)
    except Exception as error:  # noqa: BLE001 - reported by the caller as a note
        warnings.warn(f"LLM backend unavailable for the agent chain: {type(error).__name__}: {error}", stacklevel=2)
        return None


def build_agent_proposal_source(
    *,
    factor_agent: Any | None,
    strategy_engine: Any | None,
    context_factory: Any | None,
    run_frequency: str,
    directions: Mapping[str, int],
    backend: Any | None = None,
    memory_path: str | Path | None = None,
    families: Sequence[Any] | None = None,
    data_families: Sequence[Mapping[str, Any]] | None = None,
    count: int = 5,
    run_id: str = "",
    notes: list[str] | None = None,
    field_catalog: Any | None = None,
    embedder: Any | None = None,
) -> tuple[Any, list[str]]:
    """Wire the four agents into one :class:`AgentProposalSource`.

    The intuition agent and the novelty agent are built here, and so is the
    judge client -- **through** :func:`intuition.judge_backend`, which is the
    only construction that carries the 0.2 temperature the plan asks for
    (4.4).  ``NoveltyAgent.judge`` calls ``client.create`` without a temperature
    argument, so a client wrapped any other way would silently run the judge at
    the generation temperature and the duplicate verdict would move between two
    identical pairs.

    ``backend`` is the repository's ``APIBackend``.  ``None`` means the run has
    no model at all, and the source comes back with no agents and a note saying
    so -- it never falls back to a canned intuition or to the declared panels.
    """

    from rdagent.scenarios.gf_quant.strategy.search.intuition import (
        IntuitionAgent,
        judge_backend,
        load_data_families,
    )
    from rdagent.scenarios.gf_quant.strategy.search.novelty import IntuitionMemory, NoveltyAgent
    from rdagent.scenarios.gf_quant.strategy.search.critique import CRITIQUE_TEMPERATURE, CritiqueAgent
    from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import MECHANISM_FAMILIES

    note_list = list(notes or [])
    if backend is None:
        note_list.append("no LLM backend: the intuition, novelty and strategy agents are not wired")
        source = AgentProposalSource(
            intuition_agent=None,
            novelty_agent=None,
            factor_agent=factor_agent,
            strategy_engine=None,
            context_factory=context_factory,
            critique_agent=None,
            run_frequency=run_frequency,
            directions=directions,
            notes=note_list,
            field_catalog=field_catalog,
        )
        return source, note_list

    resolved_families = tuple(MECHANISM_FAMILIES if families is None else families)
    resolved_data = tuple(load_data_families() if data_families is None else data_families)
    intuition_agent = IntuitionAgent(
        backend=backend,
        families=resolved_families,
        data_families=resolved_data,
        count=int(count),
    )
    memory = IntuitionMemory(memory_path)
    novelty_agent = NoveltyAgent(
        memory,
        client=judge_backend(backend),
        regenerate=None,  # replaced below: the rewrite needs the slot's steer
        run_id=run_id,
        families=resolved_families,
        embedder=embedder,
    )
    # The rewrite goes through the same agent and the same temperature, and it is
    # given the rejected slot rather than the whole batch: the plan's word is
    # 改道 for one slot, and a batch rewrite would spend the same call to move
    # every duplicate at once.  ``former_messages`` is the slot's side of the
    # redirect dialogue; the novelty agent owns it and hands it in.
    novelty_agent.regenerate = lambda draft, *, former_messages=None: intuition_agent.rewrite(  # type: ignore[assignment]
        [(0, draft)],
        history=memory.recent_history(),
        taken=sorted({tag for tag in draft.mechanism_tags}),
        former_messages=former_messages,
    )
    source = AgentProposalSource(
        intuition_agent=intuition_agent,
        novelty_agent=novelty_agent,
        factor_agent=factor_agent,
        strategy_engine=strategy_engine,
        context_factory=context_factory,
        critique_agent=CritiqueAgent(backend=backend),
        run_frequency=run_frequency,
        directions=directions,
        notes=note_list,
        field_catalog=field_catalog,
    )
    note_list.append(
        f"agent chain wired: intuition ({count} drafts/round) -> novelty (temp 0.2) -> factor -> strategy"
        f" -> critique (temp {CRITIQUE_TEMPERATURE})"
    )
    if factor_agent is None:
        note_list.append("factor agent is not wired: roots cannot become factor sets")
    if strategy_engine is None or context_factory is None:
        note_list.append("strategy agent is not wired: leaves keep their factor set and gain no strategy")
    return source, note_list


def run_search(
    *,
    cache: SearchDataCache | None = None,
    cache_root: str | Path | None = None,
    sidecar_dir: str | Path,
    total_credits: int = DEFAULT_TOTAL_CREDITS,
    evaluation_start: str | None = None,
    evaluation_end: str | None = None,
    rebalance_frequency: str = "monthly",
    backend: str = LOCAL_BACKEND,
    factor_names: tuple[str, ...] | None = None,
    factor_registry: Any | None = None,
    proposer: Any | None = None,
    factor_service: Any | None = None,
    strategy_engine: Any | None = None,
    policy: StrategyAcceptancePolicy | None = None,
    max_nodes: int = 200,
    continue_existing: bool = True,
    checkpoint_every: int = 1,
    auto_wire_proposals: bool = True,
    work_dir: str | Path | None = None,
    seed: int = DEFAULT_RUN_SEED,
    journal_enabled: bool = True,
    proposals: ProposalSource | None = None,
    root_count: int = 5,
    q_scale: float = 0.05,
    # The exploration strength, taken from the engine's own constant so the
    # number lives in one place rather than in a literal per caller.
    c_puct: float = DEFAULT_C_PUCT,
    agent_chain: bool = True,
    agent_backend: Any | None = None,
    #: The novelty gate's embedding client.  ``None`` means "build it from
    #: settings on first retrieval", which is the production path; a test that
    #: runs the agent chain injects a double so it never touches the endpoint.
    agent_embedder: Any | None = None,
    context_factory: Any | None = None,
    memory_path: str | Path | None = None,
) -> SearchRun:
    """Assemble and run one search, persisting the tree to the sidecar.

    ``evaluation_start``/``evaluation_end`` are run-level and reach both halves:
    the factor evaluation window and the backtest window are the same period
    (default ``DEFAULT_EVALUATION_WINDOW``, 2020-01-01 .. 2024-12-31).  A period
    the cache does not cover is an error rather than a silent substitution --
    judging a candidate outside the period its verdict describes is the mismatch
    the parameter exists to remove.

    ``proposals`` is the new loop's only source of candidates.  When it is
    ``None`` the run assembles the four-agent chain described in
    :mod:`agent_source` -- intuition, then novelty, then factor, then strategy --
    and falls back to :class:`DeclaredProposalSource` only when there is no model
    backend to run it with, saying so in the notes.  ``agent_chain=False`` is the
    M1 behaviour and exists for callers that are testing the search loop itself
    rather than the proposal layer; it is an argument of this function, not a
    runtime switch inside a module.

    ``agent_backend`` is injected for a test and resolved from the repository's
    own configuration in production (:func:`_resolve_agent_backend`).  A
    freshly generated tree never mixes the two paths in one run: the source is
    chosen once, before the engine exists.

    ``continue_existing`` loads an existing sidecar (version 1 or 2) and
    continues it; the tree statistics accumulate while the credit budget
    restarts.  The sidecar is read before a model is asked for anything, and a
    tree that already holds measurements is continued only when it was measured
    on the period this run would score on: mixing two periods in one file
    leaves every Q in it describing an unnamed stretch of time.  A tree with
    no measurements yet is continued whatever the window, because there is
    nothing to mix.

    ``checkpoint_every`` writes the sidecar while the loop runs, so a run that
    is killed mid-flight still leaves a tree to continue from -- without it the
    only write is the one after the loop, which is exactly the write an
    interrupted run never reaches.  The checkpoint is the same file, at the same
    path, written through the same atomic replace, so a reader never sees a
    half-written tree.  The hook fires once after every completed evaluation,
    and the two cadences are not the same thing:

    * 1, the default, writes on each of them.  An evaluation that hit the
      cache spends no credit, so a cadence counted in credits would step over
      it and the file would lose the fact that the run got that far;
    * a number above 1 keeps the older cadence and writes on every Nth
      *booked credit*.  It is a coarser record: an evaluation that cost
      nothing moves the run no further along that stride.

    Zero or negative turns the mechanism off, leaving the single write at the
    end.

    The checkpoint never advances ``runs_completed``: it records the number of
    runs that have *finished*, which only the write after the loop increments.
    ``credits_spent_total`` is written as the previous runs' total plus what
    this run has spent so far, which is the same figure the final write lands
    on.

    Every run writes an event journal beside the sidecar unless
    ``journal_enabled`` is false.  The journal records what the search decided
    rather than what the tree ended up holding -- the proposals each expansion
    offered, the score every sibling earned -- which is the only copy of those
    numbers that survives the loop.
    """

    search_cache = cache if cache is not None else SearchDataCache(cache_root)
    start = evaluation_start or DEFAULT_EVALUATION_WINDOW[0]
    end = evaluation_end or DEFAULT_EVALUATION_WINDOW[1]
    # What the cache can actually serve.  Everything downstream is scored on
    # this pair, and both pairs go into the report and the sidecar: the request
    # is what was asked for, the effective window is what the numbers describe.
    effective_start, effective_end = effective_window(search_cache, (start, end))
    truncated = (effective_start, effective_end) != (start, end)
    work = Path(work_dir) if work_dir is not None else Path(sidecar_dir).parent

    # The exploration strength is checked here as well as in the engine, and
    # the reason for the second check is the order of things: a value that
    # could not be scored on has to be refused before the run assembles its
    # proposals and spends a model call, not after.
    if not math.isfinite(c_puct) or c_puct < 0:
        raise ValueError(
            "the exploration strength must be a finite number of zero or more"
        )

    # The tree that is already on disk is read here, before a model is asked
    # for anything and before a single byte is written.  Two things follow
    # from that order: a run that cannot continue says so before it has spent
    # a model call, and the file it was going to continue is still untouched
    # when it says so.
    target = sidecar_path(sidecar_dir)
    state = load_state(target) if continue_existing else None
    if state is not None:
        _guard_inherited_window(
            state,
            effective_start=effective_start,
            effective_end=effective_end,
            target=target,
        )

    local = LocalBacktestEvaluator(
        cache=search_cache,
        evaluation_start=effective_start,
        evaluation_end=effective_end,
        backtest_spec=BacktestSpec(),
        rebalance_frequency=rebalance_frequency,
        policy=policy,
    )
    # Panels first, slice second.  ``build_panels`` hands the builder the whole
    # cached close series, so a rolling window is warm when the evaluation window
    # opens; ``register_factor`` then cuts the rows to the decision calendar
    # without touching the values.
    panels = local.build_panels(declared_factor_panels)
    resolved_names = tuple(factor_names) if factor_names is not None else tuple(sorted(DECLARED_FACTORS))
    # Every declared panel is registered on the evaluator, not only the selected
    # subset: the decision calendar is the intersection of every registered
    # factor's valid dates, and restricting it to one node's factor set would
    # give different nodes different evaluation windows.
    all_directions = declared_directions(tuple(sorted(DECLARED_FACTORS)))
    for name in sorted(DECLARED_FACTORS):
        local.register_factor(name, panels[name], all_directions[name])

    evaluate = build_evaluator(
        backend,
        cache=search_cache,
        evaluation_start=effective_start,
        evaluation_end=effective_end,
        rebalance_frequency=rebalance_frequency,
        policy=policy,
        factor_evaluator=local,
    )

    notes: list[str] = []
    # The industries a proposal may name: the level-1 codes this cache
    # carries.  A cache without the classification file falls back to the
    # vendor's own list, and a strategy that names a code the cache does
    # not carry is refused at evaluation rather than trading around it.
    try:
        industry_catalog = IndustryCatalog.from_cache(search_cache.root)
    except (OSError, ValueError):
        industry_catalog = IndustryCatalog.default()
        notes.append(
            "industry filter unavailable: the cache carries no usable industry "
            "classification file, so a strategy that limits its pool by industry "
            "cannot be evaluated against it"
        )
    if truncated:
        notes.append(
            f"evaluation window {start}..{end} requested, but the cache covers "
            f"{effective_start}..{effective_end}: every Q in this run describes the "
            f"effective window, not the request"
        )
    else:
        notes.append(f"evaluation window {start}..{end} (fully covered by the cache)")
    catalog: FieldCatalog = field_catalog(search_cache.root)
    if proposer is None or factor_service is None:
        if auto_wire_proposals:
            proposer, factor_service, factor_registry, chain_notes, catalog = build_local_proposal_chain(
                cache=search_cache,
                work_dir=work,
                factor_registry=factor_registry,
                window=(effective_start, effective_end),
            )
            notes.extend(chain_notes)
    local.panel_source = FactorPanelSource(
        artifact_dir=work / "factor_artifacts",
        registry=factor_registry,
        rebalance_index=local.rebalance_dates,
    )
    # Whether this run is the one that built the engine, rather than the caller.
    # An engine built here is rebuilt below over the backend the chain actually
    # uses; one the caller passed is left alone, which is what keeps a test that
    # injects a scripted backend fully scripted.
    strategy_engine_auto = False
    if strategy_engine is None and auto_wire_proposals:
        strategy_engine = build_strategy_engine()
        strategy_engine_auto = True
        if strategy_engine is None:
            notes.append("strategy proposal engine unavailable")
    if context_factory is None:
        # The strategy engine's prompt vocabulary comes from a context object
        # built out of the node.  Constructing it here rather than inside the
        # agent keeps the engine reusable -- it does not know the search exists.
        context_factory = build_strategy_context_factory(
            directions=all_directions,
            evaluation_start=effective_start,
            evaluation_end=effective_end,
        )
    # The run's one identity.  Minted here, before anything that records it,
    # because two things carry it and they have to agree: the rows the agent
    # chain writes into the intuition table, and the sidecar/journal this run
    # leaves behind.  "This round's intuitions" is read back as a filter on
    # ``run_id``, and it used to be unreadable -- the chain was handed the id
    # minted here and the sidecar got a second one minted below, so the table was
    # stamped with an id no file ever named.
    run_id = f"search_{uuid.uuid4().hex[:12]}"
    # Plan 6.4's model-call guards.  Held out here rather than inside the branch
    # below because the report reads their counters after the loop has finished,
    # and it has to read the object the agents actually called through.  Both stay
    # empty when no guard was installed, and ``llm_guard_reason`` then carries the
    # run's own words for why -- the report never prints a zero for "not measured".
    llm_guard: LlmGuard | None = None
    llm_guard_reason = "no agent chain ran in this invocation, so no model call was made to guard"
    if proposals is None:
        if agent_chain:
            if agent_backend is not None:
                backend_object = agent_backend
                llm_guard_reason = (
                    "the caller injected the backend, so the per-round call ceiling, the per-call "
                    "timeout and the prompt cache were not installed on it"
                )
            else:
                backend_object = _resolve_agent_backend(
                    cache_dir=work / CACHE_DIRECTORY_NAME, round_id=run_id
                )
                if isinstance(backend_object, LlmGuard):
                    # One guard for the whole chain: it goes to the strategy engine
                    # and the factor agent below and, through
                    # ``build_agent_proposal_source``, to intuition, novelty and
                    # critique.  Five agents, one count and one cache, which is
                    # what 「单轮最多 200 次」 means -- per agent it would be 1000.
                    llm_guard = backend_object
                elif backend_object is not None:
                    # Only reachable when this function has been replaced: the
                    # real one always returns a guard or ``None``.  Said plainly
                    # rather than reported as "no agent chain ran", which would
                    # be a different -- and false -- explanation.
                    llm_guard_reason = (
                        "the resolved backend came back unguarded, so no call was counted"
                    )
            if backend_object is None:
                llm_guard_reason = "no LLM backend was available, so no model call was made to guard"
                notes.append("no LLM backend: the four-agent root chain cannot produce roots")
                proposals = DeclaredProposalSource(factor_names=resolved_names, seed_count=root_count)
                notes.append("proposal source: declared factor sets (the agent chain found no backend)")
            else:
                if strategy_engine_auto:
                    # One backend for the whole chain.  Building the engine
                    # separately gave it the repository's default backend even
                    # when the caller had injected one, so a run that looked
                    # scripted still reached the live model on every strategy
                    # proposal -- 69 s a call in the measured case, and the only
                    # reason two chain tests cost minutes instead of seconds.
                    from rdagent.scenarios.gf_quant.strategy.proposal import (
                        LLMStrategyProposalEngine,
                    )

                    strategy_engine = LLMStrategyProposalEngine(
                        api_backend=backend_object,
                        industry_catalog=industry_catalog,
                    )
                factor_agent = FactorAgent(backend=backend_object, catalog=catalog)
                if factor_service is not None:
                    factor_agent.validation = DataValidationMiddleware(  # type: ignore[attr-defined]
                        catalog=catalog, service=factor_service
                    )
                proposals, agent_notes = build_agent_proposal_source(
                    factor_agent=factor_agent,
                    strategy_engine=strategy_engine,
                    context_factory=context_factory,
                    run_frequency=rebalance_frequency,
                    directions=all_directions,
                    backend=backend_object,
                    memory_path=memory_path,
                    count=root_count,
                    run_id=run_id,
                    notes=notes,
                    field_catalog=catalog,
                    embedder=agent_embedder,
                )
                notes.extend(agent_notes)
                # The round happens here, once, rather than inside
                # ``seed_roots``: the report has to say what the round produced
                # even when nothing survives it, and a round deferred into the
                # engine would be invisible in a run that never got that far.
                root_round = proposals.produce_round()
                if not root_round.selected:
                    notes.append(
                        "root round produced no usable intuition: "
                        + (root_round.error or "every slot stayed duplicate after its rewrite")
                    )
                else:
                    from rdagent.scenarios.gf_quant.strategy.search.novelty import mark_selected

                    if getattr(proposals, "novelty_agent", None) is not None:
                        marked = mark_selected(proposals.novelty_agent.memory, root_round.selected)
                        root_round.selected = tuple(marked)
        else:
            proposals = DeclaredProposalSource(factor_names=resolved_names, seed_count=root_count)
            notes.append("proposal source: declared factor sets (the agent chain is switched off)")
    if proposer is None or factor_service is None:
        notes.append(
            "factor proposal engines not wired: factor evaluation runs without new "
            "proposals entering the registry"
        )
    else:
        notes.append("factor proposals wired: RDAGentDSLProposer + local RankIC gate")

    # A run that was told to start fresh is about to write over whatever tree is
    # already there, and with checkpoints on that happens mid-run rather than at
    # the end.  Parking the old file first means an interrupted replacement still
    # leaves the previous tree readable, instead of trading a good tree for a
    # partial one.  Done once, here, not on every checkpoint: the handover this
    # protects is the one at the start.
    #
    # Only with checkpoints on.  With them off nothing is written until the loop
    # returns, which is the behaviour a fresh-tree run had before this existed,
    # and moving the file early would be a change nobody asked for.
    if state is None and checkpoint_every > 0 and target.exists():
        parked = previous_sidecar_path(target)
        target.replace(parked)
        notes.append(f"parked the previous sidecar at {parked.name}")
    root = root_node()

    engine = SearchEngine(
        evaluate=evaluate,
        proposals=proposals,
        total_credits=total_credits,
        policy=policy,
        root_count=root_count,
        seed=seed,
        q_scale=q_scale,
        c_puct=c_puct,
        rebalance_frequency=rebalance_frequency,
    )
    journal = (
        EventJournal(journal_path(sidecar_dir), run_id=run_id)
        if journal_enabled
        else NullJournal()
    )
    control = ControlChannel(control_path(sidecar_dir))
    engine.journal = journal
    engine.control = control
    # What the cache actually holds, measured rather than assumed.  The alias
    # the tree and the agents trade under says which book was used; this says
    # how big it was, which is the fact a reader of the run's numbers needs and
    # the one the alias cannot answer -- an older sample run carries the same
    # alias as a full-index one.  It is written on the run's opening so a viewer
    # can show it for a run that is still going: the report that also carries it
    # is only written when the run ends.
    measured_universe = describe_universe(search_cache.root)
    universe_count = int(measured_universe.get("symbol_count") or 0)
    universe_code = str(measured_universe.get("index_code") or "")
    journal.emit(
        EVENT_RUN_START,
        total_credits=total_credits,
        seed=seed,
        universe=engine.universe,
        universe_symbol_count=universe_count or None,
        universe_index_code=universe_code or None,
        evaluation_start=start,
        evaluation_end=end,
        effective_evaluation_start=effective_start,
        effective_evaluation_end=effective_end,
        window_truncated=truncated,
        scored_start=local.window_dates()[0],
        scored_end=local.window_dates()[1],
        root_id=root.node_id,
        continued=state is not None,
        nodes_loaded=0 if state is None else len(state.nodes),
        prev_credits_total=0 if state is None else state.credits_spent_total,
        rebalance_frequency=rebalance_frequency,
        backend=backend,
        q_scale=q_scale,
        c_puct=c_puct,
        sidecar_version_written=2,
        sidecar_version_loaded=None if state is None else state.version,
    )
    if state is not None:
        # Every node comes back, not just the root: the root's children map names
        # ids that selection dereferences through ``engine.nodes``, so restoring
        # the root alone would leave the tree pointing at nodes the engine has
        # never heard of.
        root = _restore_tree(state, root)
        engine.nodes.update(state.nodes)
        engine.seed_root(root, seed_branches=False)
        notes.append(f"continued sidecar v{state.version} with {len(state.nodes)} nodes")

    # Attached after the restore, so a checkpoint taken on the first credit
    # already contains the inherited tree rather than only this run's additions.
    # ``runs_completed`` is the number *before* this run, which is the whole
    # point: only the final write below adds one.
    checkpoint = _MidRunCheckpoint(
        target,
        every=checkpoint_every,
        run_id=run_id,
        root=root,
        runs_completed=0 if state is None else state.runs_completed,
        previous_credits=0 if state is None else state.credits_spent_total,
        credit_budget=total_credits,
        evaluation_start=start,
        evaluation_end=end,
        effective_evaluation_start=effective_start,
        effective_evaluation_end=effective_end,
    )
    engine.checkpoint = checkpoint
    journal.emit(
        EVENT_STATE,
        state="checkpoint",
        every=int(checkpoint_every),
        enabled=int(checkpoint_every) > 0,
    )

    try:
        result = engine.run(root, max_nodes=max_nodes)
        journal.emit(
            EVENT_RUN_END,
            nodes=len(result.nodes),
            evaluations=result.evaluations,
            cache_hits=result.cache_hits,
            best_node=None if result.best is None else result.best.node_id,
            credits=result.ledger.as_payload(),
            stopped=result.stopped,
            exit_reason=result.exit_reason,
            credits_unspent=result.credits_unspent,
            checkpoints_written=checkpoint.writes,
        )
    finally:
        # Closed on the way out of a failed run too.  A journal left open would
        # lose whatever the run recorded before it raised, which is exactly the
        # part worth having when a run fails.
        journal.close()
    accepted_factor_names: Sequence[str] = []
    if factor_registry is not None:
        try:
            accepted_factor_names = tuple(
                record.name for record in factor_registry.list() if getattr(record, "name", None)
            )
        except Exception:  # noqa: BLE001 - a registry read is not a run-ending event
            accepted_factor_names = ()
    factor_operator_usage: Mapping[str, Any] = {}
    if factor_registry is not None:
        records = [record for record in factor_registry.list() if hasattr(record, "expression")]
        if records:
            factor_operator_usage = registry_operator_usage(records)

    previous_runs = 0 if state is None else state.runs_completed
    previous_credits = 0 if state is None else state.credits_spent_total
    write_state(
        target,
        run_id=run_id,
        nodes={node.node_id: node for node in result.nodes},
        root_id=root.node_id,
        runs_completed=previous_runs + 1,
        credits_spent_total=previous_credits + result.ledger.spent,
        # The budget this run was allowed, not what is left: the report derives
        # the balance, and a file that recorded the remainder would have to be
        # re-read as "spent + this = the budget" to answer what the budget was.
        credit_budget=total_credits,
        evaluation_start=start,
        evaluation_end=end,
        effective_evaluation_start=effective_start,
        effective_evaluation_end=effective_end,
    )
    # What is left to go wrong *after* the write.  Every checkpoint is written
    # inside ``engine.run``, which has returned by the time this code runs, so
    # "a checkpoint overwrote the finished count" is not reachable here: the old
    # comment claimed to catch that and could not, because it read the file the
    # final write had just produced and was therefore true by construction in the
    # single-writer path.  Two failures are still reachable, and both leave a
    # readable file that is wrong:
    #
    # * the final write did not land -- a no-op, or a write rejected without
    #   raising -- leaving the pre-run file or nothing at all;
    # * another process wrote the same path between that write and this read, so
    #   the file describes a different run.
    #
    # ``runs_completed`` catches the first only when a previous file existed;
    # ``run_id`` catches both, because it is minted per invocation and nothing
    # but this invocation's final write puts it in the file.
    #
    # A raise rather than an ``assert``: this guards the difference between a
    # tree that is resumable and one that silently restarts its run count, and an
    # interpreter run under ``-O`` strips asserts -- the one build that could
    # reach production without this check is the one optimised for speed.
    final_state = load_state(target)
    found_runs = None if final_state is None else final_state.runs_completed
    found_run_id = None if final_state is None else final_state.run_id
    if found_runs != previous_runs + 1 or found_run_id != run_id:
        raise RuntimeError(
            "the sidecar after a completed run must record this run: "
            f"wanted runs_completed {previous_runs + 1} and run_id {run_id!r}, "
            f"found runs_completed {found_runs} and run_id {found_run_id!r}"
        )
    # Rendered from the state that was just validated, not from the in-memory
    # tree and not from a second read: the report and the guard have to describe
    # the same file, or an overwrite between the two reads would be checked here
    # and rendered there.
    written = final_state
    report_json: Path | None = None
    report_markdown: Path | None = None
    if written is not None:
        report = build_report(
            written,
            run_frequency=rebalance_frequency,
            # The journal is the only place a decision survives: the tree shows
            # where the walk ended, not what it compared on the way.  Read back
            # here rather than handed over live, so the report describes the file
            # rather than an in-memory stream that a crash could have truncated.
            journal_events=read_events(journal_path(sidecar_dir)) if journal_enabled else None,
            cache_root=search_cache.root,
            intuition_round=_round_tally(proposals),
            # The mechanism distribution the judge was shown, computed from the
            # same table it read: one number, one source.  ``None`` when the
            # source kept no memory, which the reading prints as "not measured".
            mechanism_shares=_mechanism_shares(proposals),
            # The guard's own counters, read here and not recomputed: the report
            # says what the object counted, and says why there is no count when
            # no guard was installed.
            llm=None if llm_guard is None else llm_guard.as_payload(),
            llm_reason=llm_guard_reason,
            # Embedding is a separate endpoint and never goes through the guard,
            # so its counts travel on their own.
            embedding=_embedding_payload(proposals),
        )
        # Plan 7.5, before the file is rendered: the intuition table and the
        # report are two statements about one run, and a back-fill done after the
        # write would leave a report whose branches disagree with the table.
        report["intuition_writeback"] = _write_branch_results(report, proposals)
        report_json, report_markdown = write_report(sidecar_dir, report)
    return SearchRun(
        result=result,
        sidecar=target,
        run_id=run_id,
        cache_summary=search_cache.summary(),
        evaluator=local,
        warnings=notes,
        llm_proposal_rounds=getattr(proposer, "rounds", 0) if proposer is not None else 0,
        strategy_proposal_rounds=_agent_calls(proposals, "strategy_propose"),
        factor_candidates_evaluated=len(_agent_log(proposals).factor_scored)
        if _agent_log(proposals) is not None
        else (0 if factor_service is None else int(factor_service.attempts)),
        factors_accepted=tuple(accepted_factor_names),
        proposal_notes=tuple(notes),
        factor_operator_usage=factor_operator_usage,
        journal_path=journal_path(sidecar_dir) if journal_enabled else None,
        stopped=result.stopped,
        evaluation_start=start,
        evaluation_end=end,
        effective_evaluation_start=effective_start,
        effective_evaluation_end=effective_end,
        window_truncated=truncated,
        exit_reason=result.exit_reason,
        credits_unspent=result.credits_unspent,
        field_catalog=catalog,
        agent_chain=_agent_log(proposals).as_payload() if _agent_log(proposals) is not None else None,
        rebalance_frequency=rebalance_frequency,
        report_json=report_json,
        report_markdown=report_markdown,
    )


class _MidRunCheckpoint:
    """Write the sidecar every ``every`` booked credits while the loop runs.

    The final write after ``engine.run`` returns is the authoritative one; this
    exists for the case where the loop never returns.  Three properties make the
    two writes interchangeable rather than merely similar:

    * **Same path, same writer.**  ``sidecar_path`` and ``sidecar.write_state``,
      so the file is replaced atomically and no temporary residue survives an
      interrupt partway through the write itself.
    * **Same credit arithmetic.**  ``credits_spent_total`` is the previous runs'
      total plus the ledger's spend at that moment, which is what the final
      write computes from the finished ledger.
    * **``runs_completed`` is the count of *finished* runs.**  It is captured
      once, before the loop, and never incremented here: a checkpoint taken
      during run N describes a tree on which N runs have not yet completed.  A
      resume then adds one on the final write, so ten interrupts cannot make the
      file claim eleven runs.

    ``every <= 0`` disables it.  ``every == 1`` writes after every completed
    evaluation, the ones that hit the cache included: those spend no credit,
    so a stride counted in credits would step over them.  A number above 1
    writes on every Nth booked credit, and the threshold is measured on the
    run's own spend rather than on the session total, so each run checkpoints
    at its own N, 2N, ... regardless of what earlier runs spent.
    """

    def __init__(
        self,
        target: Path,
        *,
        every: int,
        run_id: str,
        root: TreeNode,
        runs_completed: int,
        previous_credits: int,
        credit_budget: int | None,
        evaluation_start: str,
        evaluation_end: str,
        effective_evaluation_start: str,
        effective_evaluation_end: str,
    ) -> None:
        self.target = target
        self.every = int(every)
        self.run_id = run_id
        self.root = root
        self.runs_completed = int(runs_completed)
        self.previous_credits = int(previous_credits)
        # The same budget the final write records.  A checkpoint that omitted it
        # would make an interrupted run's file answer "balance unknown" while the
        # run that finished would answer with a number -- the same tree, two
        # different reports, decided by whether the process survived.
        self.credit_budget = credit_budget
        self.evaluation_start = evaluation_start
        self.evaluation_end = evaluation_end
        self.effective_evaluation_start = effective_evaluation_start
        self.effective_evaluation_end = effective_evaluation_end
        self.writes = 0
        # What the last checkpoint saw.  Kept so a caller can report "the file on
        # disk describes 7 credits and 12 nodes" without re-reading it.
        self.last_credits: int | None = None
        self.last_nodes: int | None = None

    def __call__(self, engine: Any) -> None:
        if self.every <= 0:
            return
        spent = int(engine.ledger.spent)
        if self.every > 1 and spent // self.every <= (self.last_credits or 0) // self.every:
            # Nothing crossed a multiple of ``every`` since the last write.
            # The engine calls this hook once after each completed evaluation,
            # so at every == 1 there is always something new to write.
            return
        total = self.previous_credits + spent
        write_state(
            self.target,
            run_id=self.run_id,
            nodes=dict(engine.nodes),
            root_id=self.root.node_id,
            runs_completed=self.runs_completed,
            credits_spent_total=total,
            credit_budget=self.credit_budget,
            evaluation_start=self.evaluation_start,
            evaluation_end=self.evaluation_end,
            effective_evaluation_start=self.effective_evaluation_start,
            effective_evaluation_end=self.effective_evaluation_end,
        )
        self.writes += 1
        self.last_credits = spent
        self.last_nodes = len(engine.nodes)


def _holds_measurements(state: Any) -> bool:
    """Does this tree hold numbers a continuation would inherit?

    ``evaluated`` is the flag the engine sets once a node's outcome is on
    record.  The other two readings cover a version-1 file, whose node carries
    a legacy mean and no evaluation flag of its own.
    """

    return any(
        bool(node.evaluated) or bool(node.measurement_valid) or node.own_q is not None
        for node in state.nodes.values()
    )


def _normalized_date(value: Any) -> str | None:
    """One date as ``YYYY-MM-DD``, or ``None`` when the value is not a date.

    Two periods are compared by their dates and not by the strings that carry
    them: ``2020-01-01`` and ``2020-01-01 00:00:00`` are the same day.
    """

    text = str(value or "").strip()
    if not text:
        return None
    try:
        stamp = pd.Timestamp(text)
    except (ValueError, TypeError):
        return None
    if pd.isna(stamp):
        return None
    return stamp.strftime("%Y-%m-%d")


def _guard_inherited_window(
    state: Any,
    *,
    effective_start: str,
    effective_end: str,
    target: Path,
) -> None:
    """Refuse to continue a measured tree under a different period.

    A tree's Q values describe the days they were measured on, so a tree that
    already holds measurements is continued only when the period it was
    measured on is the period this run would score on.  The invariants:

    * a file that names no period is refused -- a version-1 file holds only
      the window that was *requested*, and the request is not what the
      numbers describe;
    * a file that names a different period is refused;
    * a tree with no measurements is continued whatever the window, because
      there is nothing to mix.

    The requested window plays no part: two runs may ask for different windows
    and land on the same effective one, and only the effective one describes
    the numbers.
    """

    if not _holds_measurements(state):
        return
    old_start = _normalized_date(state.effective_evaluation_start)
    old_end = _normalized_date(state.effective_evaluation_end)
    new_start = _normalized_date(effective_start)
    new_end = _normalized_date(effective_end)
    if old_start is None or old_end is None:
        raise ValueError(
            f"the tree at {target} holds measurements but does not say which period "
            f"they were measured on, and this run would score on "
            f"{new_start}..{new_end}: continuing it would mix an unknown period "
            f"with this run's numbers. Start a fresh tree (--fresh-tree) or point "
            f"the run at a different directory."
        )
    if (old_start, old_end) == (new_start, new_end):
        return
    raise ValueError(
        f"the tree at {target} was measured on {old_start}..{old_end}, and this run "
        f"would score on {new_start}..{new_end}: continuing it would put two "
        f"periods in one file. Start a fresh tree (--fresh-tree) or point the run "
        f"at a different directory."
    )


def _agent_log(proposals: Any) -> Any | None:
    """The agent chain's log, when the source has one."""

    return getattr(proposals, "log", None)


def _agent_calls(proposals: Any, name: str) -> int:
    log = _agent_log(proposals)
    if log is None:
        return 0
    return int(log.calls.get(name, 0))


def _round_tally(proposals: Any) -> dict[str, Any] | None:
    """How many intuitions this run generated, and how they fared at the gate.

    ``duplicates`` is the number of *slots* that stay duplicate after their
    rewrites -- the reading's main figure.  ``first_pass_duplicates`` is how many
    the gate rejected before any rewrite existed; the two answer different
    questions (how good the proposals are, and how much the gate had to block),
    so both are reported and neither is derived from the other.

    ``duplicates`` comes from the round's ``dropped_slots``, not from
    ``len(rejected)``: with up to five attempts per slot the rejected list holds
    one entry per refused attempt, so its length is a count of turns.

    ``contexts`` carries each rewritten slot's dialogue length and whether the
    context had to be truncated -- the numbers plan 9 asks the report to show.
    The turns themselves stay in the journal; a report is not the place for five
    rounds of prompt text.

    ``None`` when the source kept no round (the declared panels have no novelty
    gate to report), which the reading prints as "not measured" rather than as a
    rejection rate of zero.
    """

    log = _agent_log(proposals)
    round_result = getattr(log, "root_round", None) if log is not None else None
    if round_result is None:
        return None
    drafts = getattr(round_result, "drafts", None)
    rejected = getattr(round_result, "rejected", None)
    if drafts is None or rejected is None:
        return None
    dropped = getattr(round_result, "dropped_slots", None)
    tally: dict[str, Any] = {
        "generated": len(drafts),
        "duplicates": len(rejected) if dropped is None else int(dropped),
    }
    rewritten = getattr(round_result, "slots_rewritten", None)
    if rewritten is not None:
        tally["slots_rewritten"] = int(rewritten)
    contexts = getattr(round_result, "dialogue_contexts", ()) or ()
    if contexts:
        tally["contexts"] = [
            {
                "slot": int(item.get("slot") or 0),
                "intuition_id": str(item.get("intuition_id") or ""),
                "rounds": int(item.get("rounds") or 0),
                "truncated_rounds": int(item.get("truncated_rounds") or 0),
                "accepted": bool(item.get("accepted")),
            }
            for item in contexts
        ]
    first_pass = _first_pass_duplicates(round_result)
    if first_pass is not None:
        tally["first_pass_duplicates"] = first_pass
    return tally


def _first_pass_duplicates(round_result: Any) -> int | None:
    """How many drafts the gate called duplicate before any rewrite.

    Counted from the round's own record rather than asked of it: every slot the
    first judgement rejected either entered the rewrite loop (``slots_rewritten``
    counts those slots) or was dropped where it stood (``rejected`` entries still
    carrying ``rewritten=False``).  ``rejected`` alone is not this figure: with up
    to five attempts per slot it also holds the refused rewrites, and the number
    that *stay* duplicate is ``dropped_slots``.

    ``None`` when the counts do not reconcile -- a round that claims a rewrite it
    did not record, or a first-pass count above the number of drafts it started
    from -- because a figure that contradicts the round is worse than no figure.
    """

    rewrites = getattr(round_result, "slots_rewritten", None)
    rejected = getattr(round_result, "rejected", None)
    drafts = getattr(round_result, "drafts", None)
    if rewrites is None or rejected is None or drafts is None:
        return None
    dropped_without_rewrite = sum(1 for item in rejected if not getattr(item, "rewritten", False))
    first_pass = int(rewrites) + dropped_without_rewrite
    if not 0 <= first_pass <= len(drafts):
        return None
    return first_pass


def _mechanism_shares(proposals: Any) -> dict[str, Any] | None:
    """The library's family distribution, over every row the memory holds.

    The same function the judge's prompt uses, called on the same table: two
    renderings of one number would eventually disagree, and the report exists to
    say what the agent was actually shown.  ``None`` when this source has no
    memory (the declared panels), which the reading reports as "not measured".
    """

    agent = getattr(proposals, "novelty_agent", None)
    memory = getattr(agent, "memory", None) if agent is not None else None
    if memory is None:
        return None
    from rdagent.scenarios.gf_quant.strategy.search.novelty import mechanism_family_shares

    tags = [tuple(json.loads(row["mechanism_tags"] or "[]")) for row in memory.rows()]
    return mechanism_family_shares(tags)


def _embedding_payload(proposals: Any) -> dict[str, Any] | None:
    """The embedding client's own counters, or ``None`` when there was no client.

    The client is built lazily on the first retrieval, so a run whose agent chain
    never reached the novelty gate has no object to read -- and that is reported
    as "not measured", never as zero calls.
    """

    agent = getattr(proposals, "novelty_agent", None)
    embedder = getattr(agent, "embedder", None) if agent is not None else None
    payload = getattr(embedder, "as_payload", None)
    return payload() if callable(payload) else None


def _write_branch_results(report: Mapping[str, Any], proposals: Any) -> dict[str, Any]:
    """Plan 7.5: back-fill what each surviving branch actually achieved.

    The row's ``best_q`` is the highest ``own_q`` among the branch's leaves whose
    measurement may be read, and ``gate_passed`` is that same leaf's gate verdict
    -- the branch is credited with its best leaf, not with an average of a branch
    that also produced failures.

    A branch with no readable leaf is **not** written.  The table's columns are
    nullable, and writing ``NULL`` over a row would erase whatever an earlier run
    measured: "this run found nothing" and "nothing was ever found" are different
    facts about the same intuition, and only the first one is what happened.

    The memory handle comes from the source's novelty agent, which is the agent
    that wrote the rows in the first place.  No source, no agent or no memory
    means nothing to write to; that case is reported as such rather than passed
    over, and a failed write is recorded on the report instead of ending a run
    whose expensive part has already finished.
    """

    template: dict[str, Any] = {
        "source": "",
        "written": [],
        "skipped": [],
        "errors": [],
    }
    agent = getattr(proposals, "novelty_agent", None)
    memory = getattr(agent, "memory", None) if agent is not None else None
    if memory is None:
        template["source"] = "no novelty memory on this run: nothing was written back"
        return template
    template["source"] = f"{type(memory).__name__}.write_branch_result"
    for branch in report.get("branches") or ():
        root_node = str(branch.get("root_node") or "")
        intuition_id = str((branch.get("intuition") or {}).get("intuition_id") or "")
        if not intuition_id:
            template["skipped"].append(
                {
                    "intuition_id": "",
                    "root_node": root_node,
                    "reason": "the branch root carries no intuition id, so there is no row to update",
                }
            )
            continue
        measurable = [
            leaf
            for leaf in branch.get("leaves") or ()
            if leaf.get("own_q") is not None and leaf.get("measurement_valid")
        ]
        if not measurable:
            template["skipped"].append(
                {
                    "intuition_id": intuition_id,
                    "root_node": root_node,
                    "reason": "no leaf of this branch has a usable measurement",
                }
            )
            continue
        best = max(measurable, key=lambda leaf: float(leaf["own_q"]))
        try:
            memory.write_branch_result(
                intuition_id,
                best_q=float(best["own_q"]),
                gate_passed=bool(best.get("gate_passed")),
            )
        except Exception as error:  # noqa: BLE001 - recorded, not swallowed
            template["errors"].append(
                {"intuition_id": intuition_id, "error": f"{type(error).__name__}: {error}"}
            )
            continue
        template["written"].append(
            {
                "intuition_id": intuition_id,
                "root_node": root_node,
                "node_id": best.get("node_id"),
                "best_q": float(best["own_q"]),
                "gate_passed": bool(best.get("gate_passed")),
            }
        )
    return template


def _restore_tree(state: Any, freshness: TreeNode) -> TreeNode:
    """Rebuild the in-memory tree from a sidecar, keeping the loaded statistics.

    The sidecar's own root object is returned when it has one, because its
    children map is the structure the continuation must extend; ``freshness`` is
    only the fallback for a sidecar written by a version that stored nodes
    without a root entry.
    """

    root = state.nodes.get(state.root_id)
    if root is not None:
        return root
    for node in state.nodes.values():
        if node.parent is None:
            return node
    return freshness


def best_configuration(run: SearchRun, *, policy: StrategyAcceptancePolicy | None = None) -> dict[str, Any]:
    """The convergence output: the best configuration, restated readably.

    Ranking is on ``own_q`` over nodes whose measurement may be read.  The gate
    verdict is re-derived here from the node's own metrics so the report states a
    measurement rather than a stored boolean, and a disagreement between the two
    is surfaced as ``gate_matches_recorded`` rather than silently preferred.
    A node that failed the gate is still reported if it is the best -- the gate
    says whether the strategy may be wanted, not whether it made money -- and the
    ``gate_passed`` field is what a caller filters on.
    """

    best = run.result.best
    if best is None:
        return {
            "status": "no_best_node",
            "reason": "no node carried a usable own_q",
            "credits_spent": run.result.ledger.spent,
            "exit_reason": run.result.exit_reason,
        }
    candidate = run.result.best_candidate
    assert candidate is not None
    metrics = dict(best.metrics or run.result.metrics_by_node.get(best.node_id, {}))
    gate = policy or StrategyAcceptancePolicy()
    if metrics:
        passed, failures = gate.check(metrics, candidate)
    else:
        passed, failures = False, ["strategy_metrics_missing"]
    return {
        "status": "ok",
        "node_id": best.node_id,
        "depth": best.depth,
        "path": list(best.path),
        "factor_names": list(best.factor_names),
        "config_hash": best.config_hash,
        "own_q": best.own_q,
        "q_value": best.q_value,
        "subtree_best": best.best_below(),
        "measurement_valid": best.measurement_valid,
        "visits": best.visits,
        "gate_passed": best.gate_passed,
        "gate_rederived_passed": passed,
        "gate_matches_recorded": bool(best.gate_passed) == bool(passed),
        "gate_failures": list(failures),
        "error": best.error,
        "composition": {
            "top_n": best.composition.top_n,
            "weighting": best.composition.weighting,
            "weight_cap": best.composition.weight_cap,
        },
        "signal": {"standardize": best.signal.standardize},
        "gating_layers": [layer.factor for layer in best.gating.layers],
        "credits_spent": run.result.ledger.spent,
        "credits_unspent": run.result.credits_unspent,
        "exit_reason": run.result.exit_reason,
        "cache_hits": run.result.cache_hits,
        "evaluation_window": {
            "requested_start": run.evaluation_start,
            "requested_end": run.evaluation_end,
            "effective_start": run.effective_evaluation_start,
            "effective_end": run.effective_evaluation_end,
            "truncated": run.window_truncated,
        },
        # Plan 5.1: the report shows the intuition's own words and the factor
        # statistics, and the cadence the strategy chose.  The intuition travels
        # whole -- a summary would lose the mechanism sentence the branch was
        # actually about.
        "intuition": dict(best.intuition or {}),
        "factor_stats": dict(best.factor_stats or {}),
        "rebalance_frequency": best.rebalance_frequency or run.rebalance_frequency,
        "rebalance_frequency_source": (
            "strategy" if (best.provenance or {}).get("layer") == "strategy" else "inherited"
        ),
        # The industries the winning book may hold, when it may not hold all
        # of them.  A reader of the result needs to know which pool produced
        # the numbers.
        "universe_industry_codes": list(best.universe_industry_codes),
    }


def run_report(run: SearchRun, *, policy: StrategyAcceptancePolicy | None = None) -> dict[str, Any]:
    """Every leaf, grouped by the intuition branch it belongs to (plan M4's shape).

    The M2b acceptance items are the reason this exists before M4: a run has to
    be able to say which intuition produced which roots, how many factors each
    root carried, whether those factors were data-available or merely
    computable, and what cadence each strategy chose.  Ranking is deliberately
    absent -- the plan defers final selection, and a report that ranked here
    would answer a question nobody asked while hiding the ones that were asked.

    Three separations are preserved:

    * a factor's ``data_available`` status and its ``rank_ic`` are two columns,
      never one verdict.  A factor with a real cross-section and a near-zero
      RankIC is reported as data-available, and the report says so in words;
    * a node's ``measurement_valid`` and its ``gate_passed`` are two columns,
      because a thin sample and a failed policy are different facts;
    * the effective window is stated beside the requested one, so no number in
      the report is read as covering a period the cache does not hold.
    """

    gate = policy or StrategyAcceptancePolicy()
    leaves: list[dict[str, Any]] = []
    for node in run.result.nodes:
        if node.children:
            continue
        metrics = dict(node.metrics or run.result.metrics_by_node.get(node.node_id, {}))
        passed: bool | None = None
        failures: list[str] = list(node.gate_failures)
        if metrics:
            candidate = _candidate_for_node(run, node)
            passed, derived = gate.check(metrics, candidate)
            failures = list(derived)
        leaves.append(
            {
                "node_id": node.node_id,
                "parent": node.parent,
                "depth": node.depth,
                "kind": node.node_kind,
                "factor_names": list(node.factor_names),
                "factor_count": len(node.factor_names),
                "factor_stats": dict(node.factor_stats or {}),
                "data_available": all(
                    bool(stats.get("data_available"))
                    for stats in (node.factor_stats or {}).values()
                )
                if node.factor_stats
                else None,
                "intuition_id": (node.intuition or {}).get("intuition_id"),
                "intuition_title": (node.intuition or {}).get("title"),
                "own_q": node.own_q,
                "measurement_valid": node.measurement_valid,
                "gate_passed": bool(node.gate_passed),
                "gate_rederived_passed": passed,
                "gate_failures": failures,
                "rebalance_frequency": node.rebalance_frequency or run.rebalance_frequency,
                "evaluated": node.evaluated,
                "error": node.error,
                "terminal": node.terminal,
                # The critique that produced this configuration and the boxes it
                # filled (plan 5.3).  On the leaf rather than the parent because
                # the report reads "this exists because of that reading".
                "critique": dict(node.critique or {}),
                "factor_directive": node.factor_directive,
                "strategy_directive": node.strategy_directive,
            }
        )

    branches: dict[str, dict[str, Any]] = {}
    root = _root_of(run)
    if root is not None:
        for label, child_id in root.children.items():
            child = next((node for node in run.result.nodes if node.node_id == child_id), None)
            intuition = (child.intuition or {}) if child is not None else {}
            key = str(intuition.get("intuition_id") or label)
            branches.setdefault(
                key,
                {
                    "intuition": intuition,
                    "root_label": label,
                    "root_node": child_id,
                    "nodes": [],
                },
            )
    for leaf in leaves:
        key = str(leaf["intuition_id"] or "")
        if key and key in branches:
            branches[key]["nodes"].append(leaf)

    return {
        "run_id": run.run_id,
        "evaluation_window": {
            "requested_start": run.evaluation_start,
            "requested_end": run.evaluation_end,
            "effective_start": run.effective_evaluation_start,
            "effective_end": run.effective_evaluation_end,
            "truncated": run.window_truncated,
            "statement": (
                "every Q, RankIC and gate verdict below describes the effective window; "
                "the requested window is what the run asked for"
            ),
        },
        "rebalance_frequency": run.rebalance_frequency,
        "field_catalog": None if run.field_catalog is None else run.field_catalog.as_payload(),
        "field_prompt_block": None
        if run.field_catalog is None
        else render_prompt_block(run.field_catalog),
        "factor_screening": {
            "rule": "data availability only; Rank_IC and Rank_ICIR are reported and never screened on",
            "scored": [] if run.agent_chain is None else run.agent_chain.get("factor_scored", []),
        },
        "agent_chain": dict(run.agent_chain or {}),
        "branches": branches,
        "leaves": leaves,
        "credits": run.result.ledger.as_payload(),
        "exit_reason": run.result.exit_reason,
        "notes": list(run.warnings),
    }


def _candidate_for_node(run: SearchRun, node: TreeNode) -> Any:
    """The node's configuration as the gate expects to see it.

    The gate re-derivation needs the candidate's own backtest spec and signal;
    rebuilding it here from the node rather than re-reading the tree keeps the
    report read-only.
    """

    from rdagent.scenarios.gf_quant.strategy.candidate import StrategyCandidate

    return StrategyCandidate(
        name=f"report_{node.node_id}",
        universe="csi_all",
        composition=node.composition,
        factor_names=node.factor_names,
        rule="cross-sectional rank blend",
        hypothesis="report",
        backtest=BacktestSpec(),
        signal=node.signal,
        gating=node.gating,
        rebalance_frequency=node.rebalance_frequency,
        # The industries the node's book may hold.  The candidate is what
        # the gate and the registry read, so the pool has to travel with it.
        universe_industry_codes=node.universe_industry_codes,
    )


def _root_of(run: SearchRun) -> TreeNode | None:
    for node in run.result.nodes:
        if node.parent is None:
            return node
    return None


def register_best(
    run: SearchRun,
    *,
    registry: Any,
    policy: StrategyAcceptancePolicy | None = None,
    name: str | None = None,
    require_gate: bool = True,
) -> Any:
    """Hand the winning configuration to :class:`StrategyAcceptanceService`.

    This is the convergence wiring the design asks for: the search does not
    write the registry itself, it produces a candidate and the existing
    acceptance service gates and records it.  The evaluator is supplied as the
    run's own metrics for that node rather than by re-running the backtest.

    ``require_gate`` defaults to True, so a run whose best node missed the gate
    raises here rather than registering it.  That is the one place the gate
    decides anything: after the search, not during it.
    """

    best = run.result.best
    if best is None:
        raise ValueError("no node carried a usable own_q; nothing to register")
    if require_gate and not best.gate_passed:
        raise ValueError(
            f"node {best.node_id} did not pass the strategy gate: {', '.join(best.gate_failures[:3])}"
        )
    candidate = run.result.best_candidate
    assert candidate is not None
    if name is not None:
        candidate = dataclasses.replace(candidate, name=name)
    metrics = dict(best.metrics or run.result.metrics_by_node.get(best.node_id, {}))
    if not metrics:
        raise ValueError(f"node {best.node_id} has no metrics on record; cannot register it")
    evaluation = StrategyEvaluation(
        metrics=metrics,
        returns=None,
    )
    service = StrategyAcceptanceService(
        registry,
        evaluator=lambda _candidate: evaluation,
        policy=policy or StrategyAcceptancePolicy(),
    )
    return service.process(candidate)
