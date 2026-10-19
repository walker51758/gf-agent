"""The search loop must return even when no leaf can be expanded.

A walk that cannot expand anything is deterministic: it stops at the same node
every time.  Before M1 the loop's "re-enter for another level" branch re-walked
such a node forever -- no credit spent, no node added, so neither the budget test
nor the node rail could end the loop.  M1's loop is at least one credit per
iteration and has an explicit ``no_expandable_leaf`` exit, so the failure mode is
different, but the property being guarded is the same one: a run with nothing to
do returns instead of spinning.

The stalled case is checked in a child process rather than in this one: if the
regression ever returns, an in-process check would leave the spinning thread
behind and hang the suite instead of failing it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    Proposition,
    SearchEngine,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node

REPO_ROOT = Path(__file__).resolve().parents[3]

HANG_DEADLINE_SECONDS = float(os.environ.get("GF_SEARCH_PROGRESS_DEADLINE", "180"))

STALLED_SCRIPT = """
import sys

sys.path.insert(0, r"{repo}")

from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node


class _Evaluator:
    def __call__(self, candidate):
        raise AssertionError("a stalled walk must not evaluate anything")


class _NoProposals:
    def seed_roots(self, count):
        return []

    def expand(self, node, k):
        return []


root = root_node()
# A visited root with a negative own Q: the M0 engine's E_gen heuristic stopped
# here, and the M1 rule must *not* -- a negative value is a measurement, not a
# reason to stop expanding.
root.visits = 5
root.own_q = -0.3
root.measurement_valid = True
root.q_sum = -0.3
root.q_valid = 1
root.gate_passed = True
root.subtree_best = -0.3

engine = SearchEngine(evaluate=_Evaluator(), proposals=_NoProposals(), total_credits=24)
engine.ledger.spend("backtest", 23)
result = engine.run(root, max_nodes=200)

assert result.ledger.spent == 23, result.ledger.spent
assert result.trace == [], result.trace
assert result.best is None
assert result.exit_reason == "no_expandable_leaf", result.exit_reason
assert len(result.nodes) == 1, sorted(node.node_id for node in result.nodes)
print("PROGRESS-GUARD OK")
"""


def test_a_walk_that_cannot_expand_returns_instead_of_spinning() -> None:
    script = STALLED_SCRIPT.format(repo=str(REPO_ROOT))
    try:
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=HANG_DEADLINE_SECONDS,
        )
    except subprocess.TimeoutExpired:  # pragma: no cover - the regression this guards
        raise AssertionError(
            f"the search loop never returned within {HANG_DEADLINE_SECONDS}s: "
            "a non-expanding walk was re-entered forever"
        ) from None

    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "PROGRESS-GUARD OK" in completed.stdout


def test_a_walk_that_still_expands_is_not_treated_as_stalled() -> None:
    """The guard must not stop a run that is still making progress.

    Every leaf accepts the same two proposals, so the tree keeps growing until
    the node rail stops it.  Reaching the rail is the evidence the guard did not
    mistake a fresh expansion for a stall.
    """

    class _Proposals:
        def seed_roots(self, count):
            signal, gating, composition = SignalSpec(), GatingSpec(), CompositionSpec(top_n=8)
            return [
                Proposition(
                    kind="seed",
                    label=f"seed:{index}",
                    factor_names=("a",),
                    signal=signal,
                    gating=gating,
                    composition=composition,
                )
                for index in range(1)
            ]

        def expand(self, node, k):
            signal, gating, composition = SignalSpec(), GatingSpec(), CompositionSpec(top_n=8)
            return [
                Proposition(
                    kind="factor_edit",
                    label=f"edit:{node.node_id}:{index}",
                    factor_names=tuple([*node.factor_names, f"f{index}"])[:6],
                    signal=signal,
                    gating=gating,
                    composition=composition,
                )
                for index in range(max(0, k))
            ]

    class _AlwaysValid:
        def __call__(self, candidate) -> SearchEvaluation:
            return SearchEvaluation(
                own_q=0.1,
                measurement_valid=True,
                gate_passed=True,
                gate_failures=(),
                metrics={"observations": 400, "avg_holdings": 8.0, "excess_annualized_return": 0.1},
            )

    engine = SearchEngine(evaluate=_AlwaysValid(), proposals=_Proposals(), total_credits=64)
    result = engine.run(root_node(), max_nodes=12)

    # The rail is checked between iterations, so the last loop may have
    # materialised a batch of children: up to ``k`` of them beyond the limit.
    assert 12 <= len(result.nodes) <= 12 + 3
    assert result.exit_reason == "node_rail"
    assert result.ledger.spent > 0
