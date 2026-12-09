"""The selection score, pinned against the plan's formula (plan 6.2).

Three things are asserted, and each one is a property that a wrong implementation
would satisfy only by accident:

1. **The formula.**  ``score = tanh(own_q/s) + c_puct * phi * sqrt(N_parent) /
   (1 + N_child)``, with ``s = 0.05`` and ``c_puct = 0.25``.  The numbers are
   computed here from the plan's arithmetic, not read back off the engine.
2. **Q decides.**  Two siblings with different ``own_q`` and identical visits are
   selected by the better Q.  Under the pre-M1 score -- raw Q plus a bonus of the
   same order, plus a depth term -- the better Q did not reliably win, which is
   the defect this file exists to prevent from coming back.
3. **There is no prior.**  The exploration term carries no ``1/k``: how many
   proposals a batch happened to return is a fact about the batch, not about the
   child, and a wider expansion must not win because of its shape.

There is also a guard on what must *not* be in the score: no depth term and no
``E_gen`` stop.  Both are checked by absence of the term plus a behavioural
assertion, because a term can be reintroduced under another name.

And the tie-break is pinned down, because it is the part that decides when the
score cannot: a reading that may not be used never decides anything, a usable
reading beats an unusable one at the same score, and the order the proposals
happened to arrive in never decides anything.
"""

from __future__ import annotations

import inspect
import math

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    DEFAULT_C_PUCT,
    DEFAULT_Q_SCALE,
    Proposition,
    SearchEngine,
    proposal_budget,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode, root_node


def _node(node_id: str, *, depth: int = 1, factors=("a",)) -> TreeNode:
    signal, gating, composition = SignalSpec(), GatingSpec(), CompositionSpec(top_n=8)
    return TreeNode(
        node_id=node_id,
        path=(node_id,),
        factor_names=tuple(factors),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=f"hash-{node_id}",
        depth=depth,
    )


class _NeverEvaluates:
    def __call__(self, candidate):  # pragma: no cover - the score tests never evaluate
        raise AssertionError("scoring must not touch the evaluator")


class _NoProposals:
    def seed_roots(self, count):
        return []

    def expand(self, node, k):
        return []


class _StaticProposals:
    """Seeds whatever it was given, in order; no expansions below."""

    def __init__(self, proposals) -> None:
        self._proposals = list(proposals)

    def seed_roots(self, count):
        return list(self._proposals[:count])

    def expand(self, node, k):
        return []


class _TableEvaluator:
    """Returns a fixed ``own_q`` per factor set."""

    def __init__(self, table: dict[tuple[str, ...], float], *, valid: bool = True) -> None:
        self.table = dict(table)
        self.valid = valid

    def __call__(self, candidate) -> SearchEvaluation:
        own_q = self.table[tuple(candidate.factor_names)]
        return SearchEvaluation(
            own_q=own_q,
            measurement_valid=self.valid,
            gate_passed=False,  # deliberately: the gate must not affect the score
            gate_failures=("strategy_holdings",),
            metrics={
                "excess_annualized_return": own_q,
                "observations": 400 if self.valid else 10,
                "avg_holdings": 8.0,
            },
        )


def _engine(*, total: int = 40, proposals=None) -> SearchEngine:
    return SearchEngine(
        evaluate=_NeverEvaluates(),
        proposals=proposals or _NoProposals(),
        total_credits=total,
    )


# ---- the formula --------------------------------------------------------------


def test_constants_are_the_plans_defaults() -> None:
    assert DEFAULT_Q_SCALE == 0.05
    assert DEFAULT_C_PUCT == 0.25
    engine = _engine()
    assert engine.q_scale == 0.05
    assert engine.c_puct == 0.25


def test_q_norm_is_tanh_of_own_q_over_five_points() -> None:
    """5pp -> 0.76, 10pp -> 0.96, and the sign survives."""

    engine = _engine()
    node = _node("n")
    node.measurement_valid = True
    for own_q, expected in (
        (0.05, math.tanh(1.0)),
        (0.10, math.tanh(2.0)),
        (-0.05, -math.tanh(1.0)),
        (0.0, 0.0),
    ):
        node.own_q = own_q
        assert engine.q_norm(node) == pytest.approx(expected, abs=1e-12)
    assert math.tanh(1.0) == pytest.approx(0.7616, abs=1e-4)
    assert math.tanh(2.0) == pytest.approx(0.9640, abs=1e-4)


def test_the_engine_score_is_q_norm_plus_the_bonus_and_nothing_else() -> None:
    """Written out from the plan's formula, with no term unaccounted for."""

    engine = _engine(total=20)
    engine.ledger.spend("backtest", 5)  # phi = 0.75
    parent = _node("parent", depth=1)
    parent.visits = 5
    child = _node("child", depth=2)
    child.visits = 1
    child.own_q = 0.03
    child.measurement_valid = True
    parent.children["c"] = child.node_id
    engine.nodes[parent.node_id] = parent
    engine.nodes[child.node_id] = child

    expected_q = math.tanh(0.03 / 0.05)
    expected_bonus = DEFAULT_C_PUCT * 0.75 * math.sqrt(5) / (1 + 1)
    assert engine.score(parent, child) == pytest.approx(expected_q + expected_bonus)

    scored = engine._score_children(parent)[0]
    assert scored["q_norm"] == pytest.approx(expected_q)
    assert scored["bonus"] == pytest.approx(expected_bonus)
    assert scored["score"] == pytest.approx(expected_q + expected_bonus)
    # The prior is gone from the record as well as from the formula.
    assert "prior" not in scored


def test_the_bonus_uses_sqrt_of_parent_visits_without_a_logarithm() -> None:
    """The plan's substitution: ``sqrt(N_parent)``, not ``sqrt(ln N_parent)``."""

    engine = _engine(total=10)
    parent = _node("p", depth=1)
    parent.visits = 16
    child = _node("c", depth=2)
    bonus = engine.exploration_bonus(parent, child)
    assert bonus == pytest.approx(DEFAULT_C_PUCT * 1.0 * 4.0 / 1.0)
    # ln(16) would give 2.77 / 4.0 -- a different number, so the two cannot be
    # confused by this assertion.
    assert bonus != pytest.approx(DEFAULT_C_PUCT * math.sqrt(math.log(16)))


def test_the_bonus_cools_with_phi_and_is_recomputed_not_cached() -> None:
    engine = _engine(total=4)
    parent = _node("p", depth=1)
    parent.visits = 1
    child = _node("c", depth=2)
    full = engine.exploration_bonus(parent, child)
    engine.ledger.spend("backtest", 2)  # phi = 0.5
    half = engine.exploration_bonus(parent, child)
    engine.ledger.spend("backtest", 2)  # phi = 0.0
    assert half == pytest.approx(full / 2)
    assert engine.exploration_bonus(parent, child) == pytest.approx(0.0)


# ---- no prior ---------------------------------------------------------------


def test_the_bonus_takes_no_prior_argument() -> None:
    """The prior is not an input any more, not a default waiting to come back."""

    assert list(inspect.signature(SearchEngine.exploration_bonus).parameters) == [
        "self",
        "parent",
        "child",
    ]
    assert not hasattr(SearchEngine, "prior_for")


def test_the_bonus_does_not_care_how_many_siblings_a_batch_offered() -> None:
    """The shape of a batch cannot outvote the readings inside it."""

    engine = _engine(total=20)
    narrow = _node("narrow", depth=1)
    narrow.visits = 4
    wide = _node("wide", depth=1)
    wide.visits = 4
    for index in range(4):
        wide.children[f"c{index}"] = f"x{index}"
    child = _node("child", depth=2)

    assert engine.exploration_bonus(narrow, child) == pytest.approx(
        engine.exploration_bonus(wide, child)
    )


def test_a_wider_expansion_is_not_more_attractive_than_a_narrow_one() -> None:
    """Two batches of different sizes offer their children the same bonus."""

    proposals_two = [
        Proposition(
            kind="factor_edit",
            label=f"e{index}",
            factor_names=(f"f{index}",),
            signal=SignalSpec(),
            gating=GatingSpec(),
            composition=CompositionSpec(top_n=8),
        )
        for index in range(2)
    ]
    proposals_four = [
        Proposition(
            kind="factor_edit",
            label=f"e{index}",
            factor_names=(f"f{index}",),
            signal=SignalSpec(),
            gating=GatingSpec(),
            composition=CompositionSpec(top_n=8),
        )
        for index in range(4)
    ]
    engine_two = _engine(total=20, proposals=_StaticProposals(proposals_two))
    engine_four = _engine(total=20, proposals=_StaticProposals(proposals_four))
    root_two, root_four = root_node(), root_node()
    engine_two.seed_root(root_two, seed_branches=True)
    engine_four.seed_root(root_four, seed_branches=True)

    assert len(root_two.children) == 2
    assert len(root_four.children) == 4

    # Same parent visits, same child visits: the only thing that used to differ
    # was the prior, and it is gone.
    for engine, root in ((engine_two, root_two), (engine_four, root_four)):
        root.visits = 3
        for child_id in root.children.values():
            engine.nodes[child_id].visits = 1
    child_two = engine_two.nodes[root_two.children[next(iter(root_two.children))]]
    child_four = engine_four.nodes[root_four.children[next(iter(root_four.children))]]
    assert engine_two.exploration_bonus(root_two, child_two) == pytest.approx(
        engine_four.exploration_bonus(root_four, child_four)
    )


# ---- the strength a caller may set --------------------------------------------


def test_a_zero_strength_is_allowed_and_turns_the_bonus_off() -> None:
    engine = SearchEngine(evaluate=_NeverEvaluates(), proposals=_NoProposals(), c_puct=0.0)
    assert engine.c_puct == 0.0
    parent = _node("p", depth=1)
    parent.visits = 3
    child = _node("c", depth=2)
    assert engine.exploration_bonus(parent, child) == pytest.approx(0.0)


@pytest.mark.parametrize("value", [-0.1, -1.0, float("inf"), float("nan")])
def test_a_negative_or_unusable_strength_is_refused(value: float) -> None:
    """A strength that cannot order candidates would make the score meaningless."""

    with pytest.raises(ValueError):
        SearchEngine(evaluate=_NeverEvaluates(), proposals=_NoProposals(), c_puct=value)


def test_k_follows_the_remaining_credit_rule() -> None:
    assert proposal_budget(0) == 0
    assert proposal_budget(1) == 1
    assert proposal_budget(2) == 2
    assert proposal_budget(10) == 2
    assert proposal_budget(11) == 3
    assert proposal_budget(24) == 3
    assert proposal_budget(25) == 4
    assert proposal_budget(200) == 4


def test_expansion_asks_the_source_for_the_budget_rule_k() -> None:
    """The engine asks for ``proposal_budget(remaining)`` and caps the batch."""

    class _Recording:
        def __init__(self) -> None:
            self.asked: list[tuple[str, int]] = []

        def seed_roots(self, count):
            return [
                Proposition(
                    kind="seed",
                    label="seed:0",
                    factor_names=("a",),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                )
            ]

        def expand(self, node, k):
            self.asked.append((node.node_id, k))
            return []

    source = _Recording()
    engine = SearchEngine(evaluate=_NeverEvaluates(), proposals=source, total_credits=25)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:0"]]
    engine.expand(leaf)
    assert source.asked == [(leaf.node_id, 4)]


# ---- Q decides the selection ---------------------------------------------------


def _two_sibling_tree(q_high: float, q_low: float) -> tuple[SearchEngine, TreeNode]:
    proposals = [
        Proposition(
            kind="seed",
            label="seed:high",
            factor_names=("high",),
            signal=SignalSpec(),
            gating=GatingSpec(),
            composition=CompositionSpec(top_n=8),
        ),
        Proposition(
            kind="seed",
            label="seed:low",
            factor_names=("low",),
            signal=SignalSpec(),
            gating=GatingSpec(),
            composition=CompositionSpec(top_n=8),
        ),
    ]
    engine = SearchEngine(
        evaluate=_TableEvaluator({("high",): q_high, ("low",): q_low}),
        proposals=_StaticProposals(proposals),
        total_credits=40,
    )
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    for label, child_id in root.children.items():
        node = engine.nodes[child_id]
        engine.simulate(node)
        engine.backpropagate(node, engine._cache[node.config_hash])
    return engine, root


def test_a_better_q_is_selected_over_an_equal_visit_sibling() -> None:
    """Same visits, only the Q differs, and the Q wins."""

    engine, root = _two_sibling_tree(0.06, -0.02)
    high = engine.nodes[root.children["seed:high"]]
    low = engine.nodes[root.children["seed:low"]]
    assert high.visits == low.visits == 1

    chosen, label = engine.select_child(root)
    assert label == "seed:high"
    # The margin is the Q difference, because every other term is identical.
    scored = {entry["label"]: entry for entry in engine._score_children(root)}
    assert scored["seed:high"]["score"] - scored["seed:low"]["score"] == pytest.approx(
        math.tanh(0.06 / 0.05) - math.tanh(-0.02 / 0.05)
    )


def test_a_negative_q_does_not_hand_the_choice_to_the_bonus() -> None:
    """Two negative siblings: the less negative one wins on tanh, not on noise."""

    engine, root = _two_sibling_tree(-0.01, -0.09)
    _chosen, label = engine.select_child(root)
    assert label == "seed:high"


def test_a_gate_failed_sibling_still_competes_on_its_q() -> None:
    """The evaluator here fails the gate for every node; the ranking is unaffected."""

    engine, root = _two_sibling_tree(0.05, 0.01)
    for child_id in root.children.values():
        assert engine.nodes[child_id].gate_passed is False
    _chosen, label = engine.select_child(root)
    assert label == "seed:high"


# ---- the tie-break --------------------------------------------------------------


def _two_readings(engine: SearchEngine, parent: TreeNode, **flags) -> tuple[TreeNode, TreeNode]:
    """Two children of ``parent`` with equal visits, configured by keyword."""

    first = _node("first", depth=2)
    second = _node("second", depth=2)
    for node, key in ((first, "first"), (second, "second")):
        node.visits = 1
        node.own_q = flags.get(f"{key}_q", 0.0)
        node.measurement_valid = bool(flags.get(f"{key}_valid", False))
        parent.children[key] = node.node_id
        engine.nodes[node.node_id] = node
    return first, second


def test_the_candidate_rows_say_whether_the_reading_may_be_used() -> None:
    """The raw return stays visible; the flag says whether it may be ranked."""

    engine = _engine(total=20)
    parent = _node("parent", depth=1)
    parent.visits = 3
    _two_readings(engine, parent, first_q=0.09, first_valid=True, second_q=0.5, second_valid=False)

    scored = {entry["label"]: entry for entry in engine._score_children(parent)}
    assert scored["first"]["measurement_valid"] is True
    assert scored["second"]["measurement_valid"] is False
    # The number nobody may read is still on the record, as a diagnostic.
    assert scored["second"]["own_q"] == pytest.approx(0.5)
    assert scored["second"]["q_norm"] == pytest.approx(0.0)


def test_at_the_same_score_the_reading_that_may_be_used_wins() -> None:
    engine = _engine(total=20)
    parent = _node("parent", depth=1)
    parent.visits = 3
    _two_readings(engine, parent, first_q=0.0, first_valid=True, second_q=0.9, second_valid=False)

    scored = {entry["label"]: entry for entry in engine._score_children(parent)}
    assert scored["first"]["score"] == pytest.approx(scored["second"]["score"])

    chosen, label = engine.select_child(parent)
    assert label == "first"


def test_an_unusable_reading_never_breaks_a_tie() -> None:
    """Two readings nobody may use, and unequal visits: the bonus decides.

    The less-visited child carries the worse raw number and the larger
    exploration bonus, and the bonus is part of the score, so it wins.  A number
    that may not be read never decides anything, and the exploration term still
    does what it always did.
    """

    engine = _engine(total=20)
    parent = _node("parent", depth=1)
    parent.visits = 3
    less_visited = _node("less", depth=2)
    less_visited.visits = 1
    less_visited.own_q = 0.01
    less_visited.measurement_valid = False
    more_visited = _node("more", depth=2)
    more_visited.visits = 3
    more_visited.own_q = 0.9
    more_visited.measurement_valid = False
    parent.children["less"] = less_visited.node_id
    parent.children["more"] = more_visited.node_id
    engine.nodes[less_visited.node_id] = less_visited
    engine.nodes[more_visited.node_id] = more_visited

    scored = {entry["label"]: entry for entry in engine._score_children(parent)}
    # The two signals disagree: the raw return favours the more-visited child,
    # the exploration term favours the less-visited one.
    assert scored["less"]["bonus"] > scored["more"]["bonus"]
    assert more_visited.own_q > less_visited.own_q

    chosen, label = engine.select_child(parent)
    assert label == "less"


def test_with_every_reading_unusable_the_shallower_branch_wins_the_tie() -> None:
    engine = _engine(total=20)
    parent = _node("parent", depth=1)
    parent.visits = 3
    deep = _node("deep", depth=5)
    shallow = _node("shallow", depth=2)
    for node in (deep, shallow):
        node.visits = 1
        node.own_q = 0.5
        node.measurement_valid = False
    parent.children["deep"] = deep.node_id
    parent.children["shallow"] = shallow.node_id
    engine.nodes[deep.node_id] = deep
    engine.nodes[shallow.node_id] = shallow

    chosen, label = engine.select_child(parent)
    assert label == "shallow"


def test_at_the_same_depth_the_node_id_breaks_the_tie() -> None:
    engine = _engine(total=20)
    parent = _node("parent", depth=1)
    parent.visits = 3
    for node_id in ("b", "a"):
        node = _node(node_id, depth=2)
        node.visits = 1
        node.own_q = 0.5
        node.measurement_valid = False
        parent.children[node_id] = node.node_id
        engine.nodes[node.node_id] = node

    chosen, label = engine.select_child(parent)
    # The node id is the last word, and it says the same thing every time.
    assert label == "b"
    _again, label_again = engine.select_child(parent)
    assert label_again == label


def test_a_child_whose_reading_may_not_be_read_is_still_expanded() -> None:
    """An unreadable number is a reason to know less about a branch, not to stop."""

    class _Source:
        def seed_roots(self, count):
            return [
                Proposition(
                    kind="seed",
                    label="seed:a",
                    factor_names=("a",),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                )
            ]

        def expand(self, node, k):
            return [
                Proposition(
                    kind="factor_edit",
                    label=f"e{index}",
                    factor_names=("a", "x"),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                )
                for index in range(2)
            ]

    engine = SearchEngine(
        evaluate=_TableEvaluator({("a",): 0.06}, valid=False),
        proposals=_Source(),
        total_credits=6,
    )
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    seed = engine.nodes[root.children["seed:a"]]
    engine.simulate(seed)

    assert seed.measurement_valid is False
    children = engine.expand(seed)
    assert len(children) == 2


# ---- what must not be in the score --------------------------------------------


def test_no_depth_term_no_expansion_motivation_in_the_module() -> None:
    """The two deleted terms must not exist, under any name the plan bans."""

    assert not hasattr(SearchEngine, "depth_correction")
    assert not hasattr(SearchEngine, "expansion_motivation")
    source = inspect.getsource(engine_module)
    assert "EXPLORATION_C" not in source
    for banned in ("def depth_correction", "def expansion_motivation", "E_gen"):
        assert banned not in source, f"{banned!r} is back in the engine"


def test_depth_does_not_change_a_siblings_score() -> None:
    """Same Q, same visits, different depth: identical score."""

    engine = _engine(total=20)
    parent = _node("p", depth=1)
    parent.visits = 3
    shallow = _node("s", depth=2)
    deep = _node("d", depth=5)
    for node in (shallow, deep):
        node.visits = 1
        node.own_q = 0.02
        node.measurement_valid = True
        parent.children[node.node_id] = node.node_id
        engine.nodes[node.node_id] = node

    scored = {entry["child_id"]: entry for entry in engine._score_children(parent)}
    assert scored["s"]["score"] == pytest.approx(scored["d"]["score"])


def test_a_negative_own_q_never_stops_the_walk() -> None:
    """M0's ``E_gen < 0`` consolidation stop must not survive.

    Both seeds measure deeply negative and both are still evaluated: the sign of
    a value informs the choice between branches, never whether a branch may be
    taken at all.
    """

    proposals = [
        Proposition(
            kind="seed",
            label=f"seed:{index}",
            factor_names=(f"f{index}",),
            signal=SignalSpec(),
            gating=GatingSpec(),
            composition=CompositionSpec(top_n=8),
        )
        for index in range(2)
    ]
    table = {("f0",): -0.2, ("f1",): -0.15}
    engine = SearchEngine(
        evaluate=_TableEvaluator(table),
        proposals=_StaticProposals(proposals),
        total_credits=2,
    )
    result = engine.run(root_node())

    assert result.ledger.spent == 2
    assert [row["own_q"] for row in result.trace] == [-0.2, -0.15]
    assert all(row["own_q"] < 0 for row in result.trace)
