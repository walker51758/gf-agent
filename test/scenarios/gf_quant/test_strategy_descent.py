"""The strategy-proposal guard and the walk's descent.

Three behaviours are guarded here.  A node holding no factors cannot carry a
strategy proposal -- a model has nothing to copy from an empty node -- so it is
offered no placeholder and no call is made; a node holding one factor can, and
is refused at materialisation rather than at the offer if the model answers with
too few names.  A node holding at least one factor is offered a placeholder for
free, and the model is asked only when the engine decides to take it.  The
walk itself is guarded twice: its child score is ``tanh(own_q / s)`` plus the
exploration term with no factor-count and no depth term, and a small budget must
be enough to open a leaf rather than only to pay for the seeds -- including when
every measurement in the tree is negative.
"""

from __future__ import annotations

import math

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search.actions import (
    STRATEGY_PROPOSAL_LABEL,
    ActionGenerator,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    DEFAULT_Q_SCALE,
    SearchEngine,
    SyntheticProposalSource,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    TreeNode,
    root_node,
)

# --------------------------------------------------------------------------- #
# The guard.
# --------------------------------------------------------------------------- #


class _RecordingProposalEngine:
    """A strategy proposal engine that counts its calls and answers with two factors."""

    def __init__(self, factor_names: tuple[str, ...] = ("a", "b")) -> None:
        self.calls = 0
        self._factor_names = factor_names

    def __call__(self, _context) -> StrategyCandidate:
        self.calls += 1
        return StrategyCandidate(
            name="probe",
            universe="csi_all",
            composition=CompositionSpec(top_n=8),
            factor_names=self._factor_names,
            rule="cross-sectional rank blend",
        )


def _node(node_id: str, factor_names: tuple[str, ...], *, depth: int = 2) -> TreeNode:
    signal = SignalSpec()
    gating = GatingSpec()
    composition = CompositionSpec(top_n=8)
    return TreeNode(
        node_id=node_id,
        path=(node_id,),
        factor_names=factor_names,
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=f"hash-{node_id}",
        depth=depth,
    )


def _generator(engine) -> ActionGenerator:
    return ActionGenerator(strategy_engine=engine, strategy_context_factory=lambda node: node)


def _proposal_labels(actions) -> list[str]:
    return [action.label for action in actions if action.label.startswith("strategy_proposal:")]


def test_an_empty_node_never_calls_the_proposal_engine() -> None:
    """The guard lives in the proposal source, so it holds on every route in.

    Asking the generator for an empty node's whole action list would already
    hide the call -- such a node is offered no placeholder -- so the assertion
    has to reach the proposal source directly, or the guard itself could be
    deleted without a test noticing.  The empty node is now the *only* node the
    arm refuses: a one-factor node is allowed to ask, and its answer is screened
    at materialisation instead.
    """

    proposal = _RecordingProposalEngine()
    generator = _generator(proposal)

    assert generator._proposed_strategy_actions(root_node()) == []
    assert _proposal_labels(generator.actions_for(root_node())) == []
    assert proposal.calls == 0
    # The slot stays unspent, so ``_strategy_proposed_nodes`` keeps meaning "a
    # proposal was actually asked for on this node".
    assert generator._strategy_proposed_nodes == set()
    assert generator.strategy_proposal_rounds == 0

    # One factor is enough to ask.  A proposal naming two factors is adopted
    # whole, which is the path that used to be closed below two.
    single = _node("n0001", ("a",))
    assert generator._proposed_strategy_actions(single) != []
    assert STRATEGY_PROPOSAL_LABEL in [action.label for action in generator.actions_for(single)]
    assert proposal.calls == 0
    action = generator.materialize_strategy_proposal(single)
    assert action is not None
    assert action.label == "strategy_proposal:probe"
    assert action.factor_names == ("a", "b")
    assert proposal.calls == 1


def test_a_one_factor_node_is_refused_when_the_proposal_names_too_few_factors() -> None:
    """The screen moved from the offer to the answer.

    A model asked about a one-factor node may still answer with one name.  The
    worker registers 1-8 factors, so that is not a rejection by the acceptance
    chain -- it is a proposal that contributes no *new* configuration here, and
    the call is counted as a failure rather than replayed forever.
    """

    proposal = _RecordingProposalEngine(("a",))
    generator = _generator(proposal)
    single = _node("n0003", ("a",))

    assert STRATEGY_PROPOSAL_LABEL in [action.label for action in generator.actions_for(single)]
    assert generator.materialize_strategy_proposal(single) is not None
    assert proposal.calls == 1
    # The slot is spent on an answer, so no second placeholder is offered.
    assert _proposal_labels(generator.actions_for(single)) == []
    assert generator.materialize_strategy_proposal(single) is None
    assert proposal.calls == 1


def test_any_node_holding_a_factor_is_offered_a_placeholder_the_model_pays_for() -> None:
    """The slot is spent on the answer, not on the offer.

    Offering the action list costs nothing, which is what makes the proposal arm
    affordable on every node the walk touches; the model is asked once, when the
    engine takes the placeholder, and after that the node offers no second one.
    One factor is enough -- the arm is no longer reserved for a node that has
    already grown past a floor.
    """

    proposal = _RecordingProposalEngine()
    generator = _generator(proposal)
    node = _node("n0002", ("a",))

    labels = [action.label for action in generator.actions_for(node)]

    assert STRATEGY_PROPOSAL_LABEL in labels
    assert proposal.calls == 0
    assert generator.strategy_proposal_rounds == 0
    assert generator._strategy_proposed_nodes == set()

    action = generator.materialize_strategy_proposal(node)

    assert action is not None
    assert action.label == "strategy_proposal:probe"
    assert proposal.calls == 1
    assert generator.strategy_proposal_rounds == 1
    assert generator._strategy_proposed_nodes == {"n0002"}

    # The slot is spent on the answer, so the placeholder is gone and asking
    # again is refused rather than replayed.
    assert _proposal_labels(generator.actions_for(node)) == []
    assert generator.materialize_strategy_proposal(node) is None
    assert proposal.calls == 1


# --------------------------------------------------------------------------- #
# Descent.
# --------------------------------------------------------------------------- #


class _UnusedEvaluator:
    def __call__(self, _candidate):
        raise AssertionError("selection must not evaluate anything")


class _NoProposals:
    def seed_roots(self, _count):
        return []

    def expand(self, _node, _k):
        return []


def _scored(node: TreeNode, own_q: float, *, valid: bool = True) -> TreeNode:
    node.visits = 1
    node.own_q = own_q
    node.measurement_valid = valid
    return node


def test_selection_ranks_by_q_and_carries_neither_a_factor_count_nor_a_depth_term() -> None:
    """The child score is ``q_norm + bonus`` and nothing else.

    Two terms used to sit in it: a discount charging a child for every factor it
    was short of a floor, and a depth correction.  Both are gone, so the terms
    have to be re-derived here rather than read back.  With the budget spent the
    exploration bonus is silent (``phi = 0``), which leaves ``tanh(own_q / s)``
    alone -- and then a deeper child with the same own Q must score exactly the
    same as a shallow one, and a one-factor child with the better Q must win.

    There is no ``floor_discount`` and no ``depth_correction`` column in the
    scored record: re-emitting a deleted term as a diagnostic would leave a
    reader unable to tell whether it is still being added.
    """

    engine = SearchEngine(evaluate=_UnusedEvaluator(), proposals=_NoProposals(), total_credits=24)
    # φ = 0: the exploration term is silent, so Q alone decides.
    engine.ledger.spend("backtest", 24)

    parent = root_node()
    parent.visits = 3
    short = _scored(_node("n0001", ("a",), depth=1), 0.03)
    two = _scored(_node("n0002", ("a", "b"), depth=1), 0.01)
    deep = _scored(_node("n0003", ("a",), depth=4), 0.03)
    engine.nodes = {parent.node_id: parent, short.node_id: short, two.node_id: two, deep.node_id: deep}
    parent.children = {"factor_edit:a": "n0001", "factor_edit:b": "n0002", "factor_edit:c": "n0003"}

    scored = {entry["child_id"]: entry for entry in engine._score_children(parent)}

    for child_id, entry in scored.items():
        assert set(entry) == {
            "child_id",
            "label",
            "depth",
            "own_q",
            "q_norm",
            "measurement_valid",
            "bonus",
            "score",
            "terminal",
        }, child_id
        assert entry["bonus"] == pytest.approx(0.0, abs=1e-12), child_id
        assert entry["score"] == pytest.approx(entry["q_norm"] + entry["bonus"]), child_id

    assert scored["n0001"]["q_norm"] == pytest.approx(math.tanh(0.03 / DEFAULT_Q_SCALE))
    # Depth is inert: same own Q, depths 1 and 4, the same score.
    assert scored["n0003"]["score"] == pytest.approx(scored["n0001"]["score"])
    # And the ranking is reproduced by the terms alone: the short stop's Q is
    # the only thing separating it from the two-factor child.
    assert scored["n0001"]["score"] > scored["n0002"]["score"]

    chosen, label = engine.select_child(parent)
    assert chosen.node_id == "n0001", label


class _FlatEvaluator:
    def __call__(self, _candidate) -> SearchEvaluation:
        return SearchEvaluation(
            own_q=0.05,
            measurement_valid=True,
            gate_passed=False,
            gate_failures=("return_threshold",),
            metrics={"observations": 120},
        )


def test_a_small_budget_reaches_nodes_beyond_the_seeds() -> None:
    """Eight credits must be enough to open a leaf, not only to pay for seeds.

    Every configuration here evaluates to the same Q and fails the gate, so
    nothing but the walk's own ordering decides which nodes get opened: the
    assertion is that the run leaves depth 1, that the ledger moves, and that no
    node it materialises is factorless -- a proposal without factors has no
    signal to compute and nothing downstream could register it, so the engine
    refuses to build one at all.
    """

    source = SyntheticProposalSource(pool=("a", "b", "c", "d", "e", "f"), factors_per_seed=2, seed=42)
    engine = SearchEngine(evaluate=_FlatEvaluator(), proposals=source, total_credits=8)

    result = engine.run(root_node(), max_nodes=60)

    assert result.ledger.spent > 0
    assert max(node.depth for node in result.nodes) >= 2, [node.depth for node in result.nodes]
    materialised = [node for node in result.nodes if node.parent is not None]
    assert materialised
    assert all(node.factor_names for node in materialised), [node.node_id for node in materialised if not node.factor_names]
    # The gate failed on every one of them and they were still opened: reach is a
    # property of the walk, and the gate only labels a node for the report.
    assert any(not node.gate_passed for node in materialised if node.evaluated)


class _NegativeEvaluator:
    def __call__(self, _candidate) -> SearchEvaluation:
        return SearchEvaluation(
            own_q=-0.02,
            measurement_valid=True,
            gate_passed=False,
            gate_failures=("return_threshold",),
            metrics={"observations": 120},
        )


def test_a_negative_q_branch_does_not_stall_the_walk() -> None:
    """All-negative measurements must not end the run at the seeds.

    The pre-M1 engine carried an expansion-motivation signal that went negative
    as soon as a negative child was propagated, and the walk then stopped at the
    root, leaving the budget unspent.  Selection is now on ``tanh(own_q / s)``
    plus the exploration term, both comparable across siblings whatever their
    sign, so a uniformly negative tree is walked the same way a positive one is:
    the credits are spent and the tree grows past depth 1.
    """

    source = SyntheticProposalSource(pool=("a", "b", "c", "d", "e", "f"), factors_per_seed=2, seed=7)
    engine = SearchEngine(evaluate=_NegativeEvaluator(), proposals=source, total_credits=10)

    result = engine.run(root_node(), max_nodes=80)

    assert result.ledger.spent == 10
    assert result.credits_unspent == 0
    assert max(node.depth for node in result.nodes) >= 2, [node.depth for node in result.nodes]
    evaluated = [node for node in result.nodes if node.evaluated]
    assert evaluated
    assert all(node.own_q is None or node.own_q < 0 for node in evaluated)
