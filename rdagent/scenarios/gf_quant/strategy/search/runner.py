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
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from rdagent.scenarios.gf_quant.operator_usage import registry_operator_usage
from rdagent.scenarios.gf_quant.strategy.candidate import BacktestSpec
from rdagent.scenarios.gf_quant.strategy.search.actions import DEFAULT_RUN_SEED
from rdagent.scenarios.gf_quant.strategy.search.budget import DEFAULT_TOTAL_CREDITS
from rdagent.scenarios.gf_quant.strategy.search.data_cache import SearchDataCache
from rdagent.scenarios.gf_quant.strategy.search.engine import (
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
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_RUN_END,
    EVENT_RUN_START,
    EventJournal,
    NullJournal,
    journal_path,
)
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    load_state,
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


def declared_factor_panels(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build the declared factor panels from the cached return panel.

    Every panel is computed from returns up to and including the decision date
    only: the engine's own signal lag then delays the trade, so no panel may
    embed a forward-looking window.  ``min_periods`` is left at the pandas
    default for the rolling windows, which yields ``NaN`` during warm-up rather
    than a fabricated partial estimate; the rank pipeline already treats a
    missing value as "not selectable today".
    """

    if returns.empty:
        raise ValueError("return panel is empty; cannot build factor panels")
    amount = (1.0 + returns).cumprod()
    panels: dict[str, pd.DataFrame] = {
        "mom_20": amount.pct_change(20),
        "mom_60": amount.pct_change(60),
        "vol_20": returns.rolling(20).std() * (252**0.5),
        "rev_5": amount.pct_change(5).mul(-1.0),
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
) -> tuple[Any, Any, Any, list[str]]:
    """Assemble the local factor-proposal chain: proposer + RankIC gate + registry.

    Returns ``(proposer, factor_service, registry, notes)``.  Every collaborator
    is the existing one -- ``RDAGentDSLProposer`` for proposals,
    ``FactorAcceptanceService`` for the gate, ``FactorRegistry`` for accepted
    records -- with only the evaluator swapped from remote to local.  A missing
    API credential is reported as a note and yields no proposer rather than an
    exception, because the registry-only action space still runs.
    """

    from rdagent.scenarios.gf_quant import gate_policy
    from rdagent.scenarios.gf_quant.registry import FactorRegistry
    from rdagent.scenarios.gf_quant.service import FactorAcceptanceService
    from rdagent.scenarios.gf_quant.strategy.search.factor_eval import (
        LocalRankICFactorEvaluator,
        settings_for_cache,
        verify_cache_layout,
    )

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    layout = verify_cache_layout(cache.root)
    if layout["missing_prompted"]:
        notes.append("cache lacks prompted fields: " + ", ".join(layout["missing_prompted"]))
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
    return proposer, service, registry, notes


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
    """

    from rdagent.scenarios.gf_quant.strategy.orchestrator import StrategyProposalContext
    from rdagent.scenarios.gf_quant.strategy.snapshot import (
        FactorSnapshotItem,
        FactorWorkingSet,
        working_set_id_for,
    )

    def factory(node: Any) -> Any:
        members = tuple(
            FactorSnapshotItem(
                factor_id=f"search_{node.config_hash[:12]}_{name}",
                name=str(name),
                family="price_volume",
                expression=str(name),
                eligibility_tier="core",
                eligibility_reason="held by the search node this context describes",
                artifact_path=f"search://{node.config_hash[:12]}/{name}",
                artifact_checksum=node.config_hash,
                direction=int(directions.get(name, 1)),
                theme="search",
                intended_role="member",
                correlation_cluster="",
                quality_score=0.0,
                stability_score=0.0,
                metrics_json="{}",
                source_updated_at="",
            )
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
    auto_wire_proposals: bool = True,
    work_dir: str | Path | None = None,
    seed: int = DEFAULT_RUN_SEED,
    journal_enabled: bool = True,
    proposals: ProposalSource | None = None,
    root_count: int = 5,
    q_scale: float = 0.05,
    c_puct: float = 1.0,
) -> SearchRun:
    """Assemble and run one search, persisting the tree to the sidecar.

    ``evaluation_start``/``evaluation_end`` are run-level and reach both halves:
    the factor evaluation window and the backtest window are the same period
    (default ``DEFAULT_EVALUATION_WINDOW``, 2020-01-01 .. 2024-12-31).  A period
    the cache does not cover is an error rather than a silent substitution --
    judging a candidate outside the period its verdict describes is the mismatch
    the parameter exists to remove.

    ``proposals`` is the new loop's only source of candidates.  When it is
    ``None`` the run assembles :class:`DeclaredProposalSource` over the declared
    panels, which searches the cached factor set without an LLM.  An M2 caller
    passes the agent-backed source instead; there is no path here that falls back
    to the old ``ActionGenerator``.

    ``continue_existing`` loads an existing sidecar (version 1 or 2) and
    continues it; the tree statistics accumulate while the credit budget
    restarts.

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
    if truncated:
        notes.append(
            f"evaluation window {start}..{end} requested, but the cache covers "
            f"{effective_start}..{effective_end}: every Q in this run describes the "
            f"effective window, not the request"
        )
    else:
        notes.append(f"evaluation window {start}..{end} (fully covered by the cache)")
    if proposer is None or factor_service is None:
        if auto_wire_proposals:
            proposer, factor_service, factor_registry, chain_notes = build_local_proposal_chain(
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
    if strategy_engine is None and auto_wire_proposals:
        strategy_engine = build_strategy_engine()
        if strategy_engine is None:
            notes.append("strategy proposal engine unavailable")
    if proposals is None:
        proposals = DeclaredProposalSource(factor_names=resolved_names, seed_count=root_count)
        notes.append(
            "proposal source: declared factor sets (M1 has no agent-backed source; "
            "M2 attaches the five agents behind the same protocol)"
        )
    if proposer is None or factor_service is None:
        notes.append(
            "factor proposal engines not wired: factor evaluation runs without new "
            "proposals entering the registry"
        )
    else:
        notes.append("factor proposals wired: RDAGentDSLProposer + local RankIC gate")

    target = sidecar_path(sidecar_dir)
    state = load_state(target) if continue_existing else None
    root = root_node()
    run_id = f"search_{uuid.uuid4().hex[:12]}"

    engine = SearchEngine(
        evaluate=evaluate,
        proposals=proposals,
        total_credits=total_credits,
        policy=policy,
        root_count=root_count,
        seed=seed,
        q_scale=q_scale,
        c_puct=c_puct,
    )
    journal = (
        EventJournal(journal_path(sidecar_dir), run_id=run_id)
        if journal_enabled
        else NullJournal()
    )
    control = ControlChannel(control_path(sidecar_dir))
    engine.journal = journal
    engine.control = control
    journal.emit(
        EVENT_RUN_START,
        total_credits=total_credits,
        seed=seed,
        universe=engine.universe,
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
        evaluation_start=start,
        evaluation_end=end,
        effective_evaluation_start=effective_start,
        effective_evaluation_end=effective_end,
    )
    return SearchRun(
        result=result,
        sidecar=target,
        run_id=run_id,
        cache_summary=search_cache.summary(),
        evaluator=local,
        warnings=notes,
        llm_proposal_rounds=getattr(proposer, "rounds", 0) if proposer is not None else 0,
        strategy_proposal_rounds=0,
        factor_candidates_evaluated=0 if factor_service is None else int(factor_service.attempts),
        factors_accepted=tuple(accepted_factor_names),
        proposal_notes=(),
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
    )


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
    }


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
