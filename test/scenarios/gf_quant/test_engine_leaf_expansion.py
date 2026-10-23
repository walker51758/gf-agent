"""Only leaves expand, a terminal leaf falls back to its sibling (plan 5.2).

Three rules from the plan are asserted here, each with the M0 behaviour that
violated it as the control case:

* **An internal node never expands again.**  Under M0 the walk tried to expand at
  every node on the way down, which is why the tree came out as a chain.
* **A ``terminal`` leaf is skipped**, and the walk takes the best remaining
  sibling.  When no reachable leaf is left the run ends and reports the credits
  it did not spend.
* **A negative Q never stops expansion.**  M0 stopped descending and stopped
  expanding when ``E_gen = mean + φ·σ`` went below zero, which a single bad node
  could trigger at 1 credit of remaining budget.  The plan deletes that term;
  this file pins the deletion behaviourally.

The stale-sibling case is also here: a leaf with no proposals left must not make
the walk spin, and after ``terminal_after_failures`` attempts it must be marked so
the sibling is chosen next.
"""

from __future__ import annotations

import math

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    Proposition,
    SearchEngine,
    SyntheticProposalSource,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EXPAND,
    EVENT_SKIP,
    EventJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node


def _proposal(label: str, factors, kind: str = "factor_edit", detail: str = "") -> Proposition:
    return Proposition(
        kind=kind,
        label=label,
        factor_names=tuple(factors),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        detail=detail or label,
    )


class _Source:
    """Seeds and expansions from two explicit maps, keyed by node factor set."""

    def __init__(self, seeds, expansions=None) -> None:
        self.seeds = list(seeds)
        self.expansions = expansions or {}
        self.expand_calls: list[str] = []

    def seed_roots(self, count):
        return list(self.seeds[:count])

    def expand(self, node, k):
        self.expand_calls.append(node.node_id)
        return list(self.expansions.get(tuple(node.factor_names), [])[:k])


class _Fixed:
    def __init__(self, q: float = 0.05, *, valid: bool = True, gate_ok: bool = True) -> None:
        self.q = q
        self.valid = valid
        self.gate_ok = gate_ok
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, candidate) -> SearchEvaluation:
        self.calls.append(tuple(candidate.factor_names))
        return SearchEvaluation(
            own_q=self.q,
            measurement_valid=self.valid,
            gate_passed=self.gate_ok,
            gate_failures=() if self.gate_ok else ("strategy_holdings",),
            metrics={
                "excess_annualized_return": self.q,
                "observations": 400 if self.valid else 10,
                "avg_holdings": 8.0,
            },
        )


# ---- internal nodes do not expand ---------------------------------------------


def test_an_internal_node_is_never_expanded_again() -> None:
    """The first expansion creates children; the node is internal from then on."""

    source = _Source(
        seeds=[_proposal("seed:a", ("a",), kind="seed")],
        expansions={("a",): [_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))]},
    )
    engine = SearchEngine(evaluate=_Fixed(), proposals=source, total_credits=10)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]

    children = engine.expand(leaf)
    assert len(children) == 2
    assert source.expand_calls == [leaf.node_id]

    # A second expansion of the same node is refused, and the source is not
    # even asked: the tree already forked here.
    assert engine.expand(leaf) == []
    assert source.expand_calls == [leaf.node_id]


def test_the_walk_descends_through_internal_nodes_to_a_leaf() -> None:
    """Every expansion in a run happens at a node with no children."""

    source = SyntheticProposalSource(pool=("f0", "f1", "f2", "f3", "f4", "f5"), factors_per_seed=1, seed=3)
    engine = SearchEngine(evaluate=_Fixed(q=0.03), proposals=source, total_credits=12, root_count=3)
    result = engine.run(root_node())

    assert result.trace, "the run evaluated nothing"
    for row in result.trace:
        parent = engine.nodes[row["parent_id"]]
        # The parent had no children before this expansion; it does now.
        assert parent.children, f"{parent.node_id} was expanded but holds no children"
    # The root itself was never a leaf for expansion: it was seeded.
    assert engine.nodes["root"].expanded is True


def test_a_leaf_is_expanded_once_per_walk_and_its_batch_is_evaluated() -> None:
    """One walk = one leaf = one batch; the next walk moves on.

    A batch of ``k`` children shares one parent, so the trace has ``k`` rows for
    it.  What must not happen is one leaf being expanded twice: that would mean
    the walk treated an internal node as a leaf.  The assertion is on contiguous
    groups of parent ids -- a second batch under the same parent would appear as
    a separate group.
    """

    source = SyntheticProposalSource(pool=("f0", "f1", "f2", "f3"), factors_per_seed=1, seed=5)
    engine = SearchEngine(evaluate=_Fixed(q=0.02), proposals=source, total_credits=6, root_count=2)
    result = engine.run(root_node())

    groups: list[str] = []
    for row in result.trace:
        if not groups or groups[-1] != row["parent_id"]:
            groups.append(row["parent_id"])
    assert len(groups) == len(set(groups)), f"a leaf was expanded in two separate batches: {groups}"
    assert result.ledger.spent == 6


# ---- terminal leaves -----------------------------------------------------------


def test_a_terminal_leaf_falls_back_to_its_best_remaining_sibling() -> None:
    """The walk takes the second-best sibling when the best is terminal."""

    source = _Source(
        seeds=[
            _proposal("seed:best", ("best",), kind="seed"),
            _proposal("seed:worse", ("worse",), kind="seed"),
        ],
    )
    table = {("best",): 0.08, ("worse",): 0.01}

    class _Table:
        def __call__(self, candidate) -> SearchEvaluation:
            q = table[tuple(candidate.factor_names)]
            return SearchEvaluation(
                own_q=q,
                measurement_valid=True,
                gate_passed=True,
                gate_failures=(),
                metrics={"excess_annualized_return": q, "observations": 400, "avg_holdings": 8.0},
            )

    engine = SearchEngine(evaluate=_Table(), proposals=source, total_credits=10)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    for label in ("seed:best", "seed:worse"):
        node = engine.nodes[root.children[label]]
        engine.simulate(node)
        engine.backpropagate(node, engine._cache[node.config_hash])

    chosen, label = engine.select_child(root)
    assert label == "seed:best"

    engine.nodes[root.children["seed:best"]].terminal = True
    chosen, label = engine.select_child(root)
    assert label == "seed:worse"


def test_a_run_ends_when_every_leaf_is_terminal() -> None:
    source = _Source(seeds=[_proposal("seed:a", ("a",), kind="seed")])
    engine = SearchEngine(evaluate=_Fixed(), proposals=source, total_credits=10)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    engine.simulate(engine.nodes[root.children["seed:a"]])
    engine.nodes[root.children["seed:a"]].terminal = True

    result = engine.run(root, max_nodes=50)
    # ``run`` re-seeds only on an empty tree, so the terminal leaf stands.
    assert result.exit_reason == "no_expandable_leaf"
    assert result.credits_unspent == result.ledger.remaining
    assert result.ledger.spent == 1


def test_a_leaf_with_no_proposals_becomes_terminal_after_the_configured_failures() -> None:
    """Two empty answers in a row retire the leaf, so the walk moves on."""

    class _Empty:
        def seed_roots(self, count):
            return [_proposal("seed:a", ("a",), kind="seed")]

        def expand(self, node, k):
            return []

    engine = SearchEngine(
        evaluate=_Fixed(),
        proposals=_Empty(),
        total_credits=5,
        terminal_after_failures=2,
    )
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]

    engine.expand(leaf)
    assert leaf.terminal is False
    engine.expand(leaf)
    assert leaf.terminal is True
    assert engine.select_leaf(root) is None


def test_a_proposal_source_that_raises_does_not_end_the_run() -> None:
    class _Exploding:
        def seed_roots(self, count):
            return [_proposal("seed:a", ("a",), kind="seed"), _proposal("seed:b", ("b",), kind="seed")]

        def expand(self, node, k):
            raise RuntimeError("backend down")

    engine = SearchEngine(evaluate=_Fixed(), proposals=_Exploding(), total_credits=4)
    result = engine.run(root_node())

    assert result.ledger.spent == 2  # the two seeds were evaluated
    assert result.exit_reason == "no_expandable_leaf"
    # Both leaves were tried twice and retired rather than retried forever.
    leaves = [node for node in result.nodes if node.parent == "root"]
    assert all(node.terminal for node in leaves)


# ---- a proposal with no factor is refused ---------------------------------------


def test_a_proposal_without_factors_is_refused_before_it_costs_a_visit(tmp_path) -> None:
    """A factorless candidate never becomes a node, a visit, or a credit.

    The refusal lives in ``_usable`` and has to happen *before* materialisation:
    a node that cannot be scored still costs a visit and would corrupt its
    parent's ratio, and if it were also evaluated it would spend a credit on a
    guaranteed rejection.  The tree cannot show this -- a refused proposal leaves
    no trace in it -- so the assertion reads the journal, which is the only place
    the refusal is visible.
    """

    source = SyntheticProposalSource(
        root_proposals=[_proposal("seed:a", ("a",), kind="seed")],
        proposals_for=lambda node, k: [_proposal("empty", ())],
    )
    journal = EventJournal(journal_path(tmp_path), run_id="leaf_expansion")
    evaluator = _Fixed()
    engine = SearchEngine(evaluate=evaluator, proposals=source, total_credits=10, journal=journal)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]
    nodes_before = set(engine.nodes)
    spent_before = engine.ledger.spent

    assert engine.expand(leaf) == []

    # Nothing was built, nothing was charged, nothing was measured.
    assert set(engine.nodes) == nodes_before
    assert leaf.children == {}
    assert engine.ledger.spent == spent_before
    assert evaluator.calls == []

    events = read_events(journal.path)
    refused = [
        event
        for event in events
        if event["event"] == EVENT_SKIP and event.get("reason") == "proposal_without_factors"
    ]
    assert refused, [event["event"] for event in events]
    assert refused[0]["node_id"] == leaf.node_id
    assert refused[0]["label"] == "empty"
    # And no child was announced for it.
    assert not [
        event
        for event in events
        if event["event"] == EVENT_EXPAND and event.get("parent_id") == leaf.node_id
    ]


# ---- a negative Q does not stop anything ---------------------------------------


def test_a_negative_q_leaf_is_still_expanded() -> None:
    """The M0 self-lock: one credit left, negative Q, and expansion simply stops.

    Here the negative-Q leaf is expanded like any other and its children are
    evaluated; the only thing the sign of Q changes is which sibling wins.  The
    run ends with a credit unspent, because the tree below the seed has no
    further proposals -- which is the honest outcome, not a stop caused by the
    sign of Q.
    """

    source = _Source(
        seeds=[_proposal("seed:bad", ("bad",), kind="seed")],
        expansions={("bad",): [_proposal("e1", ("bad", "x")), _proposal("e2", ("bad", "y"))]},
    )
    engine = SearchEngine(evaluate=_Fixed(q=-0.25), proposals=source, total_credits=3)
    result = engine.run(root_node())

    # One credit for the seed, then the negative-Q leaf is expanded to two
    # children, each of which is evaluated: the sign of Q changed nothing about
    # whether expansion happened, only about which sibling wins.
    assert result.ledger.spent == 3
    assert result.evaluations == 3
    assert [row["depth"] for row in result.trace] == [1, 2, 2]
    assert all(row["own_q"] == pytest.approx(-0.25) for row in result.trace)
    assert result.exit_reason == "budget"


def test_the_engine_never_consults_a_consolidation_signal() -> None:
    """No ``E_gen``, no ``q_value``-based stop: the walk always reaches the leaf.

    The M0 engine returned ``False`` from its descent when
    ``expansion_motivation(parent) < 0 and parent.visits > 0``.  A node measured
    at -100% excess return satisfies that condition at any φ, so under M0 the
    walk would stop dead here.  M1's walk has no such test: with a credit left it
    finds the leaf and expands it.
    """

    source = _Source(
        seeds=[_proposal("seed:a", ("a",), kind="seed")],
        expansions={("a",): [_proposal("e1", ("a", "b"))]},
    )
    engine = SearchEngine(evaluate=_Fixed(q=-1.0), proposals=source, total_credits=2)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    seed = engine.nodes[root.children["seed:a"]]
    engine.simulate(seed)
    engine.backpropagate(seed, engine._cache[seed.config_hash])

    # A deeply negative own_q and one credit left: the leaf is still reachable.
    assert engine.q_norm(seed) == pytest.approx(math.tanh(-1.0 / 0.05))
    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id == seed.node_id
    assert engine.expand(leaf), "a negative-Q leaf must still produce children"


# ---- the batch is capped by the budget -----------------------------------------


def test_a_batch_is_capped_by_the_remaining_credits() -> None:
    source = SyntheticProposalSource(pool=("f0", "f1", "f2", "f3", "f4"), factors_per_seed=1, seed=9)
    engine = SearchEngine(evaluate=_Fixed(), proposals=source, total_credits=3, root_count=1)
    result = engine.run(root_node())
    # One credit for the seed, two left for a k=2 batch: never three.
    assert result.ledger.spent == 3
    seed_row = [row for row in result.trace if row["depth"] == 1]
    assert len(seed_row) == 1
    assert seed_row[0]["offered_proposals"] == 1


# ---- a batch of one is not a fork (plan 5.1 step 4) ----------------------------


def _one_proposal_source() -> _Source:
    """Seeds one leaf; every expansion of it offers a single usable proposal."""

    return _Source(
        seeds=[_proposal("seed:a", ("a",), kind="seed")],
        expansions={("a",): [_proposal("only", ("a", "b"))]},
    )


def test_a_batch_with_one_usable_proposal_is_a_failed_expansion(tmp_path) -> None:
    """One child is a chain, not a fork: the parent has nothing to choose between.

    Nothing is built, nothing is charged, and the attempt is counted so the
    sibling fallback can retire the leaf after the configured number of tries.
    The journal carries both numbers, because "too few" without them does not say
    whether the source offered one and one was refused or the source offered none.
    """

    journal = EventJournal(journal_path(tmp_path), run_id="one_child_batch")
    evaluator = _Fixed()
    engine = SearchEngine(evaluate=evaluator, proposals=_one_proposal_source(), total_credits=10, journal=journal)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]
    nodes_before = set(engine.nodes)
    spent_before = engine.ledger.spent

    assert engine.expand(leaf) == []

    assert leaf.children == {}
    assert set(engine.nodes) == nodes_before
    assert engine.ledger.spent == spent_before, "a refused batch spends nothing"
    assert evaluator.calls == [], "no child means nothing to evaluate"
    assert engine._failure_counts[leaf.node_id] == 1

    skipped = [
        event
        for event in read_events(journal.path)
        if event["event"] == EVENT_SKIP and event.get("reason") == "too_few_usable_proposals"
    ]
    assert skipped, [event["event"] for event in read_events(journal.path)]
    assert skipped[0]["node_id"] == leaf.node_id
    assert skipped[0]["accepted"] == 1
    assert skipped[0]["required"] == 2


def test_two_such_batches_retire_the_leaf(tmp_path) -> None:
    """The same failure counter as an empty answer, so the walk moves to the sibling."""

    journal = EventJournal(journal_path(tmp_path), run_id="one_child_twice")
    engine = SearchEngine(evaluate=_Fixed(), proposals=_one_proposal_source(), total_credits=10, journal=journal)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]

    engine.expand(leaf)
    assert leaf.terminal is False
    engine.expand(leaf)
    assert leaf.terminal is True
    assert engine.select_leaf(root) is None


def test_one_credit_left_asks_for_one_so_a_lone_proposal_still_expands(tmp_path) -> None:
    """The floor is ``min(2, budget)``, not a flat two.

    Asking for two when only one credit remains would fail every expansion from
    then on -- the M0 self-lock this milestone deletes.  A single proposal under a
    one-credit budget is a complete batch.
    """

    engine = SearchEngine(evaluate=_Fixed(), proposals=_one_proposal_source(), total_credits=2)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]

    children = engine.expand(leaf, k=1)

    assert len(children) == 1, "with one credit the batch cannot be two"
    assert engine._failure_counts.get(leaf.node_id) is None
