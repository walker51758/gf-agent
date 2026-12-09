"""Switchable candidate evaluator for the search loop.

Two backends sit behind one protocol:

* **local** runs the real backtest engine against the cached panels and returns
  Q plus the gate verdict.  It is the only path the first version takes, because
  the data machine is unreachable and a search that cannot be evaluated cannot
  be demonstrated.
* **remote** is a stub.  It exists so the switch point is explicit and the call
  site does not have to be rewritten when the data machine returns; it refuses
  with a clear message rather than pretending to evaluate.

The local path reads Q from the engine's own excess-return block
(``backtest._relative_performance`` -> ``excess_annualized_return``) and checks
the existing boolean strategy gate through the unchanged
``StrategyAcceptancePolicy``.  That split is the design's: Q measures *how much
better*, the gate decides *whether it may be wanted at all*.

Q and the gate are reported side by side and never multiplied together.  Every
successful backtest yields an ``own_q``; a failed gate is a label on that number,
not a reason to erase it.  What can withhold a number from selection is
``measurement_valid`` -- too few observations or too thin a book to annualise --
which is a property of the sample, not of the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from rdagent.scenarios.gf_quant.strategy.backtest import run_portfolio_backtest
from rdagent.scenarios.gf_quant.strategy.candidate import BacktestSpec, StrategyCandidate
from rdagent.scenarios.gf_quant.strategy.composition import build_target_weights
from rdagent.scenarios.gf_quant.strategy.gating import build_gated_factor_score
from rdagent.scenarios.gf_quant.strategy.search.data_cache import SearchDataCache
from rdagent.scenarios.gf_quant.strategy.search.industry import (
    IndustryIntervals,
    load_industry_intervals,
)
from rdagent.scenarios.gf_quant.strategy.search.node_policy import (
    REBALANCE_FREQUENCIES,
    frequency_calendar,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import measurement_valid_for
from rdagent.scenarios.gf_quant.strategy.service import (
    StrategyAcceptancePolicy,
    StrategyEvaluation,
)

LOCAL_BACKEND = "local"
REMOTE_BACKEND = "remote"

# The annualised excess return a node is scored on.  Named once because three
# places read it: the evaluator that produces it, the tree that stores it as
# ``own_q`` and the report that explains what a node was ranked by.
OWN_Q_METRIC = "excess_annualized_return"


@dataclass(frozen=True)
class SearchEvaluation:
    """One candidate's outcome: a scalar Q, a gate verdict, and the trace.

    ``own_q`` is the node's own backtest scalar and is ``None`` only when no
    number could be produced at all (the configuration was refused before or
    during the backtest).  ``measurement_valid`` is the *sample sufficiency*
    flag, and it is what selection reads; ``gate_passed`` is a report label.
    ``error`` carries the exception a backtest raised, so a node that failed for
    a reason other than the gate can say so.

    ``q_value`` and ``valid_q`` are the pre-M1 names and stay as compatibility
    properties: every existing reader (the journal, the viewer, the older
    tests) keeps working, and the two spellings can never drift because one is
    defined in terms of the other.
    """

    own_q: float | None
    measurement_valid: bool
    gate_passed: bool
    gate_failures: tuple[str, ...]
    metrics: Mapping[str, Any]
    cached: bool = False
    error: str | None = None
    #: Clauses the gate policy did not judge for this configuration, in the
    #: policy's own names.  Carried on the outcome rather than re-derived by the
    #: engine because it is a property of the policy that gated *this* measurement:
    #: a run that sets the excess-return threshold has judged that clause, and a
    #: node record that still claimed it was skipped would be describing a
    #: different run.
    gate_skipped: tuple[str, ...] = ()
    #: The sign each of this configuration's factors was scored with.  The
    #: evaluation is where directions are frozen (the panel source resolves them
    #: from the factor stage's record), so the outcome is the only place a node can
    #: learn what sign its own RankIC was read against.  Empty for a backend that
    #: registers no panels -- the remote path -- and for a configuration that was
    #: refused before any panel was touched.
    factor_directions: Mapping[str, int] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        """The scalar, or 0.0 where an older reader expects a float."""

        return 0.0 if self.own_q is None else float(self.own_q)

    @property
    def valid_q(self) -> bool:
        """Whether this measurement may enter a ranking (not: whether it gated)."""

        return self.measurement_valid and self.own_q is not None

    def with_cached(self, cached: bool) -> "SearchEvaluation":
        """This outcome, flagged as a cache hit or a fresh run."""

        return SearchEvaluation(
            own_q=self.own_q,
            measurement_valid=self.measurement_valid,
            gate_passed=self.gate_passed,
            gate_failures=self.gate_failures,
            metrics=self.metrics,
            cached=cached,
            error=self.error,
            gate_skipped=self.gate_skipped,
            factor_directions=self.factor_directions,
        )


class LocalBacktestEvaluator:
    """Run the real engine on the cached panels.

    The panels are loaded once per evaluator and held for the run: a search
    evaluates a dozen candidates over the same window, and re-reading the
    parquet on every call would dominate the wall clock while adding nothing.
    """

    def __init__(
        self,
        *,
        cache: SearchDataCache,
        evaluation_start: str,
        evaluation_end: str,
        backtest_spec: BacktestSpec | None = None,
        rebalance_frequency: str = "monthly",
        policy: StrategyAcceptancePolicy | None = None,
        panel_source: Any | None = None,
    ) -> None:
        self.cache = cache
        self.evaluation_start = str(evaluation_start)
        self.evaluation_end = str(evaluation_end)
        # The runtime-level execution assumptions.  They are a constant of the
        # run, never a node field: two nodes must differ in what they select,
        # not in how the same selection is executed, or their Qs are not
        # comparable.
        self.backtest_spec = backtest_spec or BacktestSpec()
        if rebalance_frequency not in REBALANCE_FREQUENCIES:
            raise ValueError(f"unsupported rebalance_frequency: {rebalance_frequency!r}")
        self.rebalance_frequency = rebalance_frequency
        self.policy = policy or StrategyAcceptancePolicy()
        close = self.cache.close_wide()
        # The close series over the *whole* cache, kept so a caller can compute
        # factor panels without losing warm-up.  A rolling 60-day panel
        # evaluated on a two-year window needs prices from before the window;
        # computing it on the sliced returns would leave the first two months
        # empty and make the window look worse than it is.  The panels are
        # therefore built from ``full_close`` and only their *rows* are later
        # restricted to the evaluation window by ``register_factor``.
        self.full_close = close
        window = self._window(close)
        self.returns = close.loc[window].pct_change(fill_method=None).iloc[1:]
        self.benchmark = self.returns.mean(axis=1, skipna=True)
        # One calendar per cadence, built once.  The run-level cadence is the
        # default a node inherits; a strategy that names its own gets that one.
        self._calendars: dict[str, pd.DatetimeIndex] = {}
        self.rebalance_dates = self.calendar_for(rebalance_frequency)
        self.factor_panels: dict[str, pd.DataFrame] = {}
        self.factor_directions: dict[str, int] = {}
        # Where a panel for a factor the search selected comes from.  ``None``
        # keeps the first version's behaviour: only what the caller registered
        # by hand is known, and anything else fails loudly at evaluation.
        self.panel_source = panel_source
        # Per-name load failures, kept so a failed evaluation can report why the
        # panel is absent rather than only that it is.
        self._panel_errors: dict[str, str] = {}
        # The cache's industry intervals, read at the first candidate that
        # asks for an industry filter and kept for the rest of the run.
        self._industry_intervals: IndustryIntervals | None = None

    def industry_intervals(self) -> IndustryIntervals:
        """The cache's industry intervals, read once for the whole run.

        The file is the cache's own, so a run that does not limit its book by
        industry never reads it at all; a run that does reads it once and
        reuses the intervals for every candidate.
        """

        if self._industry_intervals is None:
            self._industry_intervals = load_industry_intervals(self.cache.root)
        return self._industry_intervals

    def _eligible_mask(self, candidate: StrategyCandidate, dates: pd.Index) -> pd.DataFrame | None:
        """The names the candidate's book may hold on each decision date.

        ``None`` when the candidate does not limit its pool: the unfiltered
        path is bit for bit the one that existed before the filter could be
        asked for.  Otherwise the classification in force on each *decision*
        date decides -- the order is executed on the next day, but the pool
        is the one the strategy chose on the day it chose it.
        """

        codes = tuple(getattr(candidate, "universe_industry_codes", ()) or ())
        if not codes:
            return None
        return self.industry_intervals().mask(
            codes,
            index=dates,
            columns=self.returns.columns,
        )

    def _window(self, close: pd.DataFrame) -> pd.DatetimeIndex:
        window = close.loc[pd.Timestamp(self.evaluation_start) : pd.Timestamp(self.evaluation_end)].index
        if window.empty:
            raise ValueError(
                f"search cache does not cover {self.evaluation_start}..{self.evaluation_end}"
            )
        return window

    def calendar_for(self, frequency: str | None = None) -> pd.DatetimeIndex:
        """The decision dates one cadence selects, memoised per cadence.

        The calendar is a property of the cadence and the window, not of the
        candidate: two strategies that both run weekly share one, which is what
        makes their observations comparable.
        """

        resolved = str(frequency or self.rebalance_frequency)
        if resolved not in REBALANCE_FREQUENCIES:
            raise ValueError(f"unsupported rebalance_frequency: {resolved!r}")
        cached = self._calendars.get(resolved)
        if cached is None:
            cached = frequency_calendar(self.returns.index, resolved)
            self._calendars[resolved] = cached
        return cached

    def _rebalance_dates(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """The run-level cadence over an arbitrary index (kept for old callers)."""

        return frequency_calendar(index, self.rebalance_frequency)

    def usable_rebalance_dates(self, frequency: str | None = None) -> pd.DatetimeIndex:
        """Rebalance dates on which every registered factor has a cross-section.

        A rolling factor needs its window before it can rank anything, so the
        first rebalance date of a two-year window has no valid value for a
        20-day factor.  Leaving that date in the calendar does not degrade
        gracefully: a gate layer over an empty cross-section has zero survivors,
        so it fails closed on a warm-up artefact and every gated candidate is
        refused for a reason that has nothing to do with its configuration.

        The fix is to drop such dates from the calendar, never to fabricate a
        factor value for them -- a filled warm-up window would be invented data
        driving a real position.

        ``frequency`` is the candidate's cadence.  The *panels* are always
        computed on the full cached history and only sampled here, on the
        candidate's decision dates: a monthly strategy and a daily one rank the
        same factor values and differ solely in when they act on them.
        """

        calendar = self.calendar_for(frequency)
        if not self.factor_panels:
            return calendar
        keep = pd.Series(True, index=calendar)
        for panel in self.factor_panels.values():
            aligned = panel.reindex(calendar)
            keep &= aligned.notna().any(axis=1)
        usable = calendar[keep.to_numpy()]
        if len(usable) < 2:
            raise ValueError(
                "fewer than two rebalance dates carry a cross-section for every registered factor; "
                "widen the cached window or drop the longest-window factor"
            )
        return usable

    def ensure_registered(self, names: Sequence[str]) -> list[str]:
        """Register panels for ``names`` that are not registered yet.

        This is the join between the factor half and the strategy half.  A node
        carries the factor names the search selected; those names came from the
        factor stage's registry, whose rows point at the artifacts the factor
        stage wrote.  Loading them here means the panel a candidate is ranked on
        is the artifact that was gated, not a second evaluation of the same
        expression.

        Returns the names that are still unregistered, so the caller's failure
        message can name the actual gap instead of listing every missing panel.
        Panels are registered once and kept: a search evaluates many nodes over
        the same window, and re-reading a parquet per evaluation would dominate
        the wall clock.

        Registration failures are not swallowed.  A panel that cannot be loaded
        is either a proposal that never reached the factor stage or a wiring
        fault, and both have to be legible in the tree's ``gate_failures``.
        """

        if self.panel_source is None:
            return [name for name in names if name not in self.factor_panels]
        unresolved: list[str] = []
        for name in names:
            if name in self.factor_panels:
                continue
            try:
                loaded = self.panel_source.load(name)
            except (LookupError, OSError, ValueError, KeyError) as error:
                # Recorded per name rather than raised for the whole batch: one
                # unresolvable factor in a two-factor node must not stop the
                # other from being evaluated on the next node that uses it.  The
                # caught set is the loader's real failure modes -- a miss, an
                # unreadable or absent artifact, a malformed frame, a missing
                # column -- and not ``Exception``, so a bug in the loader still
                # surfaces as a crash rather than as an invalid Q.
                self._panel_errors[name] = f"{type(error).__name__}: {error}"
                unresolved.append(name)
                continue
            self.register_factor(loaded.name, loaded.panel, loaded.direction)
        return unresolved

    def panel_failure(self, name: str) -> str | None:
        """The reason a name could not be resolved, if it was tried and failed."""

        return self._panel_errors.get(name)

    def build_panels(self, builder: Callable[[pd.DataFrame], dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
        """Compute factor panels from the *full* cached history, then hand them back.

        This is the warm-up contract from plan 5.4.  The backtest is scored on
        ``evaluation_start .. evaluation_end``, but a 60-day factor must be
        computed from prices *before* the window opens or its first valid
        cross-section lands a quarter into the evaluation and the node is judged
        on two years minus a warm-up that has nothing to do with it.

        So the caller's builder receives the full close series (``full_close``),
        and the panels it returns are meant to be registered through
        :meth:`register_factor`, which cuts their rows to the decision calendar
        without touching their values.  Doing it the other way round -- slicing
        first -- is the defect this method exists to make impossible.
        """

        return builder(self.full_close)

    def window_dates(self) -> tuple[str, str]:
        """The evaluation window this evaluator scores on, as it reads it."""

        return (
            self.returns.index.min().strftime("%Y-%m-%d"),
            self.returns.index.max().strftime("%Y-%m-%d"),
        )

    def register_factor(self, name: str, panel: pd.DataFrame, direction: int) -> None:
        """Make one factor panel available to the engine.

        Directions are frozen by the factor stage and read here rather than
        re-derived: re-deriving a sign from the same data the score is built
        from would let the search flip a factor to make its own number look
        better.

        The panel is *not* restricted to a calendar here.  It keeps every date
        the factor stage wrote -- including the warm-up before the window opens
        -- and :meth:`usable_rebalance_dates` samples it on whichever cadence the
        candidate runs at.  Reindexing onto one cadence at registration time is
        what would make a monthly strategy unable to read a weekly one's panel.
        """

        if direction not in (1, -1):
            raise ValueError("factor direction must be +1 or -1")
        self.factor_panels[name] = panel.sort_index().astype(float)
        self.factor_directions[name] = int(direction)

    def __call__(self, candidate: StrategyCandidate) -> StrategyEvaluation:
        # Register whatever the candidate names that is not registered yet.  This
        # runs before the missing-panel check rather than inside it: resolving the
        # panel is the evaluator's job now, and a candidate whose factors were all
        # resolved must not be rejected for having asked.
        self.ensure_registered(candidate.factor_names)
        missing = [name for name in candidate.factor_names if name not in self.factor_panels]
        if missing:
            raise ValueError(
                "factors have no registered panel: "
                + "; ".join(
                    f"{name} ({self.panel_failure(name) or 'no panel source was configured for this run'})"
                    for name in missing[:3]
                )
            )
        # The decision calendar is restricted to dates on which *every
        # registered* factor has a cross-section, not just the candidate's own:
        # a shared calendar is what makes two candidates' metrics comparable, and
        # a per-candidate calendar would let one node be scored over more days
        # than another for reasons unrelated to its configuration.  It is shared
        # *within one cadence*: a weekly candidate and a monthly one select on
        # different dates by construction, and comparing them on one date grid
        # would mean neither runs the cadence it asked for.
        dates = self.usable_rebalance_dates(candidate.rebalance_frequency)
        # The industry filter runs before the cross-section is formed: the
        # percentile rank, the gate thresholds and the selection all see the
        # post-filter universe, so an excluded name never enters any of them.
        eligible = self._eligible_mask(candidate, dates)
        score = build_gated_factor_score(
            {name: self.factor_panels[name] for name in candidate.factor_names},
            {name: self.factor_directions[name] for name in candidate.factor_names},
            candidate.signal,
            candidate.gating,
            index=dates,
            columns=self.returns.columns,
            eligible=eligible,
            returns=self.returns,
            lag=int(candidate.backtest.signal_lag),
        )
        targets = build_target_weights(
            candidate.composition,
            score,
            eligible=eligible,
            returns=self.returns,
        )
        composition = candidate.composition
        selection_operators = (
            composition.holding_buffer_entry is not None
            or composition.diversity_max_correlation is not None
        )
        result = run_portfolio_backtest(
            targets,
            self.returns,
            spec=self.backtest_spec,
            benchmark_returns=self.benchmark,
            composition=composition if selection_operators else None,
            score=score if selection_operators else None,
        )
        metrics = {
            **dict(result.metrics),
            "metrics_by_year": dict(result.metrics_by_year),
        }
        # The benchmark's own drawdown, on the same days the candidate was scored.
        # The critique fallback compares the two ("最大回撤比基准差 10 个百分点"),
        # and the portfolio block only reports the candidate's side, so the
        # benchmark's is computed here rather than left to a reader to guess at.
        benchmark_drawdown = _drawdown_of(self.benchmark.reindex(result.daily_returns.index).dropna())
        if benchmark_drawdown is not None:
            metrics["benchmark_max_drawdown"] = benchmark_drawdown
        return StrategyEvaluation.from_result(result, metrics=metrics)


def _drawdown_of(returns: Any) -> float | None:
    """Worst peak-to-trough loss of a return series, or ``None`` when it is empty.

    The initial NAV is part of the wealth path, the same convention the portfolio
    block uses: without it a loss on the first invested day becomes the starting
    high-water mark and the drawdown reads as zero.
    """

    if returns is None or len(returns) == 0:
        return None
    wealth = (1.0 + returns).cumprod().reset_index(drop=True)
    wealth = pd.concat([pd.Series([1.0]), wealth], ignore_index=True)
    return float((wealth / wealth.cummax() - 1.0).min())


def _invalid(reason: str, *, metrics: Mapping[str, Any] | None = None) -> SearchEvaluation:
    return SearchEvaluation(
        own_q=None,
        measurement_valid=False,
        gate_passed=False,
        gate_failures=(reason,),
        metrics=dict(metrics or {}),
        error=reason,
    )


def evaluate_candidate(
    candidate: StrategyCandidate,
    *,
    evaluator: LocalBacktestEvaluator,
    policy: StrategyAcceptancePolicy,
) -> SearchEvaluation:
    """Evaluate one candidate, turning any failure into a recorded outcome.

    Three outcomes, and the difference between them is the point:

    * **a number and a gate verdict** -- the backtest ran.  ``own_q`` is the
      annualised excess return whether or not the gate passed; a failed gate is
      recorded in ``gate_failures`` and does not remove the number.
    * **a number that cannot be trusted** -- the backtest ran but the sample is
      too short or the book too thin.  ``own_q`` is still recorded, and
      ``measurement_valid`` is False so selection ignores it.
    * **no number** -- the engine refused the configuration or raised.  The
      reason goes into ``error`` and into ``gate_failures`` so the node can
      still explain itself, and the loop continues: a backtest that explodes on
      one candidate must not end a run that has credits left.

    The exception handler is deliberately broad.  The old one caught three
    types and let everything else escape, which meant one malformed panel ended
    the whole search; the plan asks for isolation (plan 5.4, "回测异常要隔离"),
    and a raised ``AssertionError`` from deeper in the engine is exactly the
    case that used to lose a run.
    """

    try:
        evaluation = evaluator(candidate)
    except Exception as error:  # noqa: BLE001 - isolation is the contract
        return _invalid(f"{type(error).__name__}: {error}")
    metrics = dict(evaluation.metrics)
    try:
        passed, failures = policy.check(metrics, candidate)
    except Exception as error:  # noqa: BLE001 - a gate bug is not a run-ending event
        return _invalid(f"gate_error:{type(error).__name__}: {error}", metrics=metrics)
    failures = tuple(failures)
    # What this policy did not judge, and what sign each factor was scored with.
    # Both are read once here so every branch below -- the number, the too-thin
    # sample and the refusal -- reports the same thing; a reader that had to ask
    # the policy again could get a different answer if the run changed it.
    reader = getattr(policy, "skipped_checks", None)
    gate_skipped = tuple(reader()) if callable(reader) else ()
    directions = {
        str(name): int(direction)
        for name, direction in (getattr(evaluator, "factor_directions", None) or {}).items()
        if str(name) in set(candidate.factor_names)
    }
    valid = measurement_valid_for(metrics)
    raw = metrics.get(OWN_Q_METRIC)
    try:
        own_q = float(raw)
    except (TypeError, ValueError):
        # A backtest that completed but produced no scalar is not a measurement.
        # It is reported as a missing number rather than as a zero, because a
        # zero is a value the search would then rank on.
        return SearchEvaluation(
            own_q=None,
            measurement_valid=False,
            gate_passed=passed,
            gate_failures=failures + (f"{OWN_Q_METRIC}_missing",),
            metrics=metrics,
            error=f"{OWN_Q_METRIC}_missing",
            gate_skipped=gate_skipped,
            factor_directions=directions,
        )
    if not math.isfinite(own_q):
        return SearchEvaluation(
            own_q=None,
            measurement_valid=False,
            gate_passed=passed,
            gate_failures=failures + (f"{OWN_Q_METRIC}_not_finite",),
            metrics=metrics,
            error=f"{OWN_Q_METRIC}_not_finite",
            gate_skipped=gate_skipped,
            factor_directions=directions,
        )
    return SearchEvaluation(
        own_q=own_q,
        measurement_valid=valid,
        gate_passed=bool(passed),
        gate_failures=failures,
        metrics=metrics,
        gate_skipped=gate_skipped,
        factor_directions=directions,
    )


class RemoteSearchEvaluator:
    """Evaluate a candidate on the data machine through the existing protocol.

    The strategy side reuses ``strategy.remote.RemoteStrategyEvaluator``
    unchanged: it already builds the schema-v1 request, uploads the worker,
    executes it over the pinned SSH connection and verifies the result's request
    checksum.  What this class adds is the mapping from the search's runtime-level
    configuration onto that evaluator's constructor, so a run's evaluation window
    and execution assumptions travel as one constant exactly as they do locally.

    It also refuses to pretend.  Connection details come from
    :class:`RemoteSettings` (environment or ``GF_SCENARIO_SETTINGS``); nothing is
    hard-coded, and an unreachable machine raises a message naming what failed
    rather than degrading to an invented Q.
    """

    def __init__(
        self,
        *,
        snapshot: Any,
        working_set: Any,
        artifact_set: Any,
        evaluation_start: str,
        evaluation_end: str,
        settings: Any = None,
        rebalance_frequency: str = "monthly",
        remote_evaluate: Callable[..., dict[str, Any]] | None = None,
        worker_path: Path | None = None,
    ) -> None:
        from rdagent.scenarios.gf_quant.conf import GF_SCENARIO_SETTINGS
        from rdagent.scenarios.gf_quant.strategy.remote import (
            RemoteStrategyEvaluator,
            evaluate_strategy_remote,
        )

        self._delegate = RemoteStrategyEvaluator(
            snapshot=snapshot,
            working_set=working_set,
            artifact_set=artifact_set,
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
            settings=settings or GF_SCENARIO_SETTINGS,
            rebalance_frequency=rebalance_frequency,
            remote_evaluate=remote_evaluate or evaluate_strategy_remote,
            worker_path=worker_path,
        )

    def request_for(self, candidate: StrategyCandidate, **kwargs: Any) -> dict[str, Any]:
        return self._delegate.request_for(candidate, **kwargs)

    def manifest_facts(self) -> dict[str, Any]:
        return self._delegate.manifest_facts()

    def __call__(self, candidate: StrategyCandidate) -> StrategyEvaluation:
        return self._delegate(candidate)


def remote_evaluator_unavailable(*_args: Any, **_kwargs: Any) -> SearchEvaluation:
    """The remote backend with no data machine to talk to.

    Kept as an explicit, named refusal rather than the previous
    ``remote_evaluator_stub``: the class above is the implementation, and this is
    only what :func:`build_evaluator` returns when the caller asks for the remote
    backend without supplying the snapshot/working-set/artifact triple the remote
    protocol requires.  Refusing here is what keeps "remote selected but
    unconfigured" from silently becoming "local instead".
    """

    raise RuntimeError(
        "the remote search evaluator was selected but no search context "
        "(snapshot / working set / artifact set) was provided.  The data machine path needs "
        "those three from the factor stage; build it with RemoteSearchEvaluator directly, or "
        "run with backend='local' against the cached panels."
    )


def build_evaluator(
    backend: str,
    *,
    cache: SearchDataCache | None = None,
    evaluation_start: str,
    evaluation_end: str,
    backtest_spec: BacktestSpec | None = None,
    rebalance_frequency: str = "monthly",
    policy: StrategyAcceptancePolicy | None = None,
    factor_evaluator: LocalBacktestEvaluator | None = None,
    remote: Callable[[StrategyCandidate], StrategyEvaluation] | None = None,
) -> Callable[[StrategyCandidate], SearchEvaluation]:
    """The one switch point between the two evaluation backends.

    ``factor_evaluator`` lets the caller pass the engine it already built, so one
    run holds exactly one loaded panel set instead of two.  ``remote`` is the
    matching injection for the data-machine path: a caller that has assembled a
    :class:`RemoteSearchEvaluator` passes its ``__call__`` here, and the switch
    becomes a one-line change at the run level rather than a rewrite of the loop.
    """

    if backend == LOCAL_BACKEND:
        if cache is None:
            raise ValueError("the local backend requires a search cache")
        local = factor_evaluator or LocalBacktestEvaluator(
            cache=cache,
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
            backtest_spec=backtest_spec,
            rebalance_frequency=rebalance_frequency,
            policy=policy,
        )

        def evaluate(candidate: StrategyCandidate) -> SearchEvaluation:
            return evaluate_candidate(candidate, evaluator=local, policy=local.policy)

        evaluate.local = local  # type: ignore[attr-defined]
        return evaluate
    if backend == REMOTE_BACKEND:
        return remote or remote_evaluator_unavailable
    raise ValueError(f"unsupported search evaluation backend: {backend!r}")
