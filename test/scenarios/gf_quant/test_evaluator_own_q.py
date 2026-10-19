"""``own_q`` survives a failed gate; a thin measurement does not feed selection.

The defect this file exists to prevent is specific: before M1 a node's Q was
cleared whenever the strategy gate failed, so a run in which every strategy
missed the gate had a tree of zeros and only the exploration term could steer it
(the plan's 24-credit run: 72 evaluated nodes, none through the gate, all Qs
zero).  Three states are now distinguished and each is asserted here:

* **measured, gate failed** -- ``own_q`` is present and may be ranked;
* **measured, too thin** -- ``own_q`` is recorded, ``measurement_valid`` is
  False, and selection ignores it;
* **not measured** -- the backtest raised or produced no scalar; ``error`` says
  why and the run continues.

The measurements are the plan's (6.1): at least 60 observations and an average
of at least 3 holdings.
"""

from __future__ import annotations

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import BacktestSpec, CompositionSpec, StrategyCandidate
from rdagent.scenarios.gf_quant.strategy.search.evaluator import (
    SearchEvaluation,
    evaluate_candidate,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    MIN_MEASUREMENT_HOLDINGS,
    MIN_MEASUREMENT_OBSERVATIONS,
    TreeNode,
    measurement_valid_for,
)
from rdagent.scenarios.gf_quant.strategy.service import StrategyAcceptancePolicy, StrategyEvaluation

CANDIDATE = StrategyCandidate(
    name="probe",
    universe="csi_all",
    composition=CompositionSpec(top_n=8),
    factor_names=("a",),
    backtest=BacktestSpec(),
)


def _metrics(*, own_q: float | None = 0.03, observations: float = 480, holdings: float = 8.0, **extra):
    metrics = {
        "observations": observations,
        "avg_holdings": holdings,
        "annualized_return": 0.15,
        "sharpe": 0.9,
        "max_drawdown": -0.12,
        "annual_turnover": 2.5,
        "metrics_by_year": {
            # The gate's annual check wants two usable years; one year would
            # fail it for a reason unrelated to the Q logic.
            "2020": {"sharpe": 0.9, "annualized_return": 0.15},
            "2021": {"sharpe": 0.7, "annualized_return": 0.09},
        },
    }
    # The real policy refuses any evaluation that cannot prove the system's own
    # cost rates; a metric set without them fails the gate for a reason that has
    # nothing to do with the Q logic under test.
    metrics.update(StrategyAcceptancePolicy.execution_costs())
    if own_q is not None:
        metrics["excess_annualized_return"] = own_q
    metrics.update(extra)
    return metrics


class _Evaluator:
    def __init__(self, metrics=None, *, raises: BaseException | None = None) -> None:
        self.metrics = _metrics() if metrics is None else metrics
        self.raises = raises
        self.calls = 0

    def __call__(self, candidate) -> StrategyEvaluation:
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return StrategyEvaluation(metrics=dict(self.metrics))


class _Policy:
    """A policy that always fails, with a named failure, to isolate the Q logic."""

    def check(self, metrics, candidate, **_kwargs):
        return False, ["strategy_holdings"]


def _evaluate(evaluator, policy=None) -> SearchEvaluation:
    return evaluate_candidate(
        CANDIDATE,
        evaluator=evaluator,
        policy=policy or StrategyAcceptancePolicy(),
    )


# ---- the three states ----------------------------------------------------------


def test_a_gate_failure_keeps_the_own_q() -> None:
    """The number is a measurement of the backtest, not a reward for passing."""

    outcome = _evaluate(_Evaluator(_metrics(own_q=0.041)), policy=_Policy())

    assert outcome.own_q == pytest.approx(0.041)
    assert outcome.gate_passed is False
    assert outcome.gate_failures == ("strategy_holdings",)
    assert outcome.measurement_valid is True
    # And the compatibility aliases agree.
    assert outcome.q_value == pytest.approx(0.041)
    assert outcome.valid_q is True


def test_a_gate_pass_and_a_gate_failure_differ_only_in_the_verdict() -> None:
    passing = _evaluate(_Evaluator(_metrics(own_q=0.041)))
    failing = _evaluate(_Evaluator(_metrics(own_q=0.041)), policy=_Policy())

    assert passing.own_q == failing.own_q
    assert passing.measurement_valid == failing.measurement_valid is True
    assert passing.gate_passed is True and failing.gate_passed is False


def test_a_thin_measurement_keeps_the_number_but_withholds_it() -> None:
    """Forty observations is not a year of data; the number is kept, unread."""

    outcome = _evaluate(_Evaluator(_metrics(own_q=0.09, observations=40, holdings=8.0)))

    assert outcome.own_q == pytest.approx(0.09)
    assert outcome.measurement_valid is False
    assert outcome.valid_q is False
    assert outcome.error is None


def test_a_thin_book_is_not_a_measurement_either() -> None:
    outcome = _evaluate(_Evaluator(_metrics(own_q=0.09, observations=480, holdings=2.0)))
    assert outcome.measurement_valid is False
    assert outcome.own_q == pytest.approx(0.09)


def test_the_measurement_thresholds_are_the_plans_numbers() -> None:
    assert MIN_MEASUREMENT_OBSERVATIONS == 60
    assert MIN_MEASUREMENT_HOLDINGS == 3.0
    assert measurement_valid_for({"observations": 60, "avg_holdings": 3.0}) is True
    assert measurement_valid_for({"observations": 59, "avg_holdings": 3.0}) is False
    assert measurement_valid_for({"observations": 60, "avg_holdings": 2.99}) is False
    # A missing field fails closed: not reported is not evidence of sufficiency.
    assert measurement_valid_for({"observations": 60}) is False
    assert measurement_valid_for({}) is False


def test_a_backtest_that_raises_yields_no_number_and_an_error() -> None:
    outcome = _evaluate(_Evaluator(raises=ZeroDivisionError("empty cross-section")))

    assert outcome.own_q is None
    assert outcome.measurement_valid is False
    assert outcome.error is not None and "ZeroDivisionError" in outcome.error
    assert outcome.gate_failures and outcome.gate_failures[0].startswith("ZeroDivisionError")


def test_any_exception_type_is_isolated_not_only_the_three_old_ones() -> None:
    """The old handler caught ValueError/KeyError/ZeroDivisionError only."""

    for error in (
        AssertionError("engine invariant"),
        IndexError("empty frame"),
        RuntimeError("transport"),
        MemoryError("panel too big"),
    ):
        outcome = _evaluate(_Evaluator(raises=error))
        assert outcome.own_q is None
        assert outcome.error is not None
        assert type(error).__name__ in outcome.error


def test_a_missing_scalar_is_not_read_as_zero() -> None:
    """A zero is rankable; a missing number is not.  They must not be conflated."""

    outcome = _evaluate(_Evaluator(_metrics(own_q=None)))

    assert outcome.own_q is None
    assert outcome.error == "excess_annualized_return_missing"
    assert "excess_annualized_return_missing" in outcome.gate_failures


def test_a_non_finite_scalar_is_refused() -> None:
    for value in (float("nan"), float("inf")):
        outcome = _evaluate(_Evaluator(_metrics(own_q=value)))
        assert outcome.own_q is None
        assert outcome.error == "excess_annualized_return_not_finite"


def test_a_gate_that_raises_is_also_isolated() -> None:
    class _BrokenPolicy:
        def check(self, metrics, candidate, **_kwargs):
            raise KeyError("metrics_by_year")

    outcome = _evaluate(_Evaluator(_metrics(own_q=0.02)), policy=_BrokenPolicy())
    assert outcome.own_q is None
    assert outcome.error is not None and outcome.error.startswith("gate_error:KeyError")


# ---- the node side -------------------------------------------------------------


def test_the_node_ranks_a_gate_failed_but_measured_value() -> None:
    from rdagent.scenarios.gf_quant.strategy.candidate import GatingSpec, SignalSpec

    node = TreeNode(
        node_id="n",
        path=("seed:a",),
        factor_names=("a",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        config_hash="h",
        depth=1,
        own_q=0.02,
        measurement_valid=True,
        gate_passed=False,
        q_sum=0.02,
        q_valid=1,
    )
    assert node.has_valid_q is True

    node.measurement_valid = False
    assert node.has_valid_q is False


def test_a_legacy_node_without_measurement_fields_restores_from_q_valid() -> None:
    """A version-1 payload meant "usable when it had a valid Q"; keep that."""

    from rdagent.scenarios.gf_quant.strategy.search.tree import tree_node_from_payload

    payload = {
        "node_id": "n",
        "path": ["seed:a"],
        "depth": 1,
        "factor_names": ["a"],
        "config_hash": "h",
        # The shapes a real version-1 sidecar wrote: ``SignalSpec.as_payload()``
        # and ``GatingSpec.as_payload()`` (null while every layer is disabled).
        "signal": {},
        "gating": None,
        "composition": {"top_n": 8},
        "visits": 2,
        "q_sum": 0.06,
        "q_sq_sum": 0.0018,
        "q_valid": 1,
        "gate_passed": True,
        "gate_failures": [],
        "evaluated": True,
        "children": {},
        "child_labels": {},
    }
    restored = tree_node_from_payload(payload)
    assert restored.own_q == pytest.approx(0.06)
    assert restored.measurement_valid is True
    assert restored.has_valid_q is True
    assert restored.metrics == {}
    assert restored.gate["passed"] is True
