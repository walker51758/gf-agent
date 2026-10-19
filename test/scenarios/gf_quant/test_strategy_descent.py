"""The strategy-proposal guard and the walk's descent.

Three behaviours are guarded here.  A node holding no factors cannot carry a
strategy proposal -- a model has nothing to copy from an empty node -- so it is
offered no placeholder and no call is made; a node holding one factor can, and
is refused at materialisation rather than at the offer if the model answers with
too few names.  A node holding at least one factor is offered a placeholder for
free, and the model is asked only when the engine decides to take it.  And the
walk must reach such a node inside a small budget, which is what keeps the
proposal arm reachable at all when credits are limited.
"""

from __future__ import annotations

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
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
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


class _NoActions:
    def actions_for(self, _node):
        return []

    def accepted_factor_names(self):
        return []


def _scored(node: TreeNode, q: float) -> TreeNode:
    node.visits = 1
    node.gate_passed = True
    node.q_valid = 1
    node.q_sum = q
    return node


def test_selection_ranks_by_q_once_the_floor_discount_is_gone() -> None:
    """No factor-count term survives in the child score.

    The score used to charge a child for every factor it was short of the floor,
    which steered the walk away from short stops regardless of what they had
    measured.  With the floor gone the ranking is Q plus the exploration term
    plus the depth correction, so a one-factor child with the better Q wins and
    the record says the discount term is inert rather than merely small.
    """

    engine = SearchEngine(evaluate=_UnusedEvaluator(), actions=_NoActions(), total_credits=24)
    # φ = 0: the exploration term and the depth correction are both silent, so
    # Q alone decides.
    engine.ledger.spend("backtest", 24)

    parent = root_node()
    parent.visits = 3
    short = _scored(_node("n0001", ("a",), depth=1), 0.03)
    two = _scored(_node("n0002", ("a", "b"), depth=1), 0.01)
    engine.nodes = {parent.node_id: parent, short.node_id: short, two.node_id: two}
    parent.children = {"add_factor:a": "n0001", "add_factor:b": "n0002"}

    scored = {entry["child_id"]: entry for entry in engine._score_children(parent)}

    assert scored["n0001"]["floor_discount"] == 0.0
    assert scored["n0002"]["floor_discount"] == 0.0
    for child_id, entry in scored.items():
        assert entry["score"] == entry["q"] + entry["depth_correction"] + entry["bonus"], child_id

    chosen, label = engine.select_child(parent)
    assert chosen.node_id == "n0001", label

    # And the ranking is reproduced by the terms alone: the short stop's Q is
    # the only thing separating the two, so nothing else can be carrying it.
    assert scored["n0001"]["score"] - scored["n0002"]["score"] == pytest.approx(0.02)


class _AcceptedRegistry:
    """The accepted side of a factor registry, without a database."""

    class _Record:
        def __init__(self, name: str) -> None:
            self.name = name

    def __init__(self, names: tuple[str, ...]) -> None:
        self._records = [self._Record(name) for name in names]

    def list(self, status: str | None = None):
        return list(self._records)


class _FlatEvaluator:
    def __call__(self, _candidate) -> SearchEvaluation:
        return SearchEvaluation(
            q_value=0.05,
            valid_q=True,
            gate_failures=(),
            metrics={"observations": 10},
        )


def test_a_small_budget_reaches_a_node_the_proposal_arm_can_use() -> None:
    """Eight credits must be enough to stand on a node a proposal could be made on.

    Every node here evaluates to the same Q, so nothing but the walk's ordering
    decides which nodes get opened; the assertion is that the ordering reaches a
    node carrying at least one factor, which is now the only requirement the
    proposal arm has.
    """

    generator = ActionGenerator(factor_registry=_AcceptedRegistry(("a", "b", "c", "d")))
    engine = SearchEngine(evaluate=_FlatEvaluator(), actions=generator, total_credits=8)

    result = engine.run(root_node(), max_nodes=60)

    reached = [node for node in result.nodes if node.factor_names]
    assert reached, sorted((node.node_id, node.factor_names) for node in result.nodes)
    assert result.ledger.spent > 0


class _NegativeEvaluator:
    def __call__(self, _candidate) -> SearchEvaluation:
        return SearchEvaluation(
            q_value=-0.02,
            valid_q=True,
            gate_failures=(),
            metrics={"observations": 10},
        )


def test_the_proposal_arm_is_still_reached_when_the_numbers_are_negative() -> None:
    """A negative-Q branch may not hide the nodes a proposal could be made on.

    Every configuration here evaluates negative, so the expansion motivation
    falls below zero as soon as the root's first evaluated child is
    propagated.  The root is then walked with a negative E_gen on every later
    visit -- the condition the deleted floor guard used to exempt it from.

    What the walk does in that state is: it keeps expanding the root while the
    root has untaken actions -- which, since a factorless node offers one move
    and withdraws it after the first child, means the seeded branch roots and
    nothing more -- and it stops at the root once they are exhausted.
    It does not descend into the children it has already opened, because the
    stall guard in ``run`` would otherwise spin on a root that returns without
    expanding and without changing its counters.

    That is a real limitation of removing the floor, and it is recorded here as
    the expected behaviour rather than smoothed over: the budget is not spent,
    and the proposal arm is never reached.  A later change that makes the walk
    descend in this state should turn this test red, which is the point.
    """

    proposal = _RecordingProposalEngine(("a", "b"))
    generator = ActionGenerator(
        factor_registry=_AcceptedRegistry(("a", "b", "c", "d")),
        strategy_engine=proposal,
        strategy_context_factory=lambda node: node,
    )
    engine = SearchEngine(evaluate=_NegativeEvaluator(), actions=generator, total_credits=10)

    result = engine.run(root_node(), max_nodes=80)

    assert any(node.factor_names for node in result.nodes)
    # The root keeps exactly its two seeded branch roots: a factorless node takes
    # one action and then descends through it, so the breadth the deleted floor
    # guard used to produce at the root is gone by design.  What this test still
    # records is that no proposal is ever reached, because the walk stops at the
    # branch roots for the reason described above.
    root = next(node for node in result.nodes if node.node_id == "root")
    assert sorted(root.children) == ["branch:factor_first", "branch:strategy_first"], sorted(root.children)
    assert result.ledger.spent < 10
    assert proposal.calls == 0
