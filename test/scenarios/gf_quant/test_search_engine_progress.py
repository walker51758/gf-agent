"""The search loop must return even when no action can be expanded.

A walk that cannot expand anything is deterministic: it stops at the same node
every time.  If that node still has children, the loop's "re-enter for another
level" branch re-walks it forever -- no credit is spent and no node is added, so
neither the budget test nor the node rail can end the loop.  The run then burns a
core and never writes its sidecar, which is what a live epoch run did.

The stalled case is checked in a child process rather than in this one: the
regression is an infinite loop, and an in-process check would leave the spinning
thread behind and hang the suite instead of failing it.  A child process can be
killed, so the failure stays a failure.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.tree import Action, root_node

REPO_ROOT = Path(__file__).resolve().parents[3]

# How long the guarded run may take before the test calls it a hang.  The fixed
# loop returns after two walks; everything here is start-up cost.  Overridable so
# a mutation run can watch the failure arrive faster than the default.
HANG_DEADLINE_SECONDS = float(os.environ.get("GF_SEARCH_PROGRESS_DEADLINE", "180"))

STALLED_SCRIPT = """
import sys

sys.path.insert(0, r"{repo}")

from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node


class _Evaluator:
    def __call__(self, candidate):
        raise AssertionError("a stalled walk must not evaluate anything")


class _EmptyActions:
    def actions_for(self, _node):
        return []

    def accepted_factor_names(self):
        return []


root = root_node()
# A visited root whose mean valid Q is negative: E_gen = q_value + phi * sigma
# falls below zero, which is the search's consolidation signal.  One credit is
# left unspent so the exit cannot come from the budget.
root.visits = 5
root.q_sum = -0.3
root.q_valid = 1
root.gate_passed = True

engine = SearchEngine(evaluate=_Evaluator(), actions=_EmptyActions(), total_credits=24)
engine.ledger.spend("backtest", 23)
result = engine.run(root, max_nodes=200)

assert result.ledger.spent == 23, result.ledger.spent
assert result.trace == [], result.trace
assert result.best is None
assert len(result.nodes) == 3, sorted(node.node_id for node in result.nodes)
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

    Every node here accepts the same action, so the tree keeps growing until the
    node rail stops it.  Reaching the rail is the evidence the guard did not
    mistake a fresh expansion for a stall.
    """

    class _Actions:
        def actions_for(self, _node):
            return [
                Action(
                    kind="add_factor",
                    label="add_factor:a",
                    factor_names=("a", "b"),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                )
            ]

        def accepted_factor_names(self):
            return []

    class _AlwaysValid:
        def __call__(self, candidate) -> SearchEvaluation:
            return SearchEvaluation(q_value=0.1, valid_q=True, gate_failures=(), metrics={"observations": 1})

    engine = SearchEngine(evaluate=_AlwaysValid(), actions=_Actions(), total_credits=3)
    result = engine.run(root_node(), max_nodes=12)

    # The rail is what stopped it, not the stall guard, and the first node was
    # the only one that cost a credit -- every later configuration is a cache hit
    # of the same one, which is exactly the "still expanding" case.
    assert len(result.nodes) == 12
    assert result.ledger.spent == 1
    assert result.operator_usage["units"] == 1
