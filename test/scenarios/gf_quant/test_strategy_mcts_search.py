"""Tests for the MCTS joint search package (engine level).

Coverage targets the behaviours the design fixes and that a reader cannot verify
by inspection: the three quantities the selection score is built from, the tree
statistics that survive a sidecar round-trip, the per-configuration evaluation
cache, and the "gate failed but still measured" node semantics.  The searches
here run on a synthetic cache so the suite needs no rqdatac licence and no
network.

Since M1 the score is the plan's PUCT (``tanh(own_q/s) + c·φ·P·√N/(1+n)``) and
the action space is gone, replaced by a ``ProposalSource``; the tests that used
to pin the depth term and the expansion-motivation term are replaced by the ones
here, which pin what those terms were replaced *by*.  The dedicated files
``test_puct_scoring``, ``test_engine_leaf_expansion`` and ``test_evaluator_own_q``
go deeper on each.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search.budget import BACKTEST_CREDIT, CreditLedger
from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    DEFAULT_C_PUCT,
    DEFAULT_Q_SCALE,
    Proposition,
    SearchEngine,
    SearchRunResult,
    proposal_budget,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    load_state,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    TreeNode,
    configuration_hash,
    root_node,
    tree_node_from_payload,
)

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("mcts_cache")
    dates = pd.bdate_range("2023-01-02", "2024-12-31")
    return synthetic_cache(root, symbols=SYMBOLS, dates=dates, seed=11)


def _leaf(node_id: str, *, factor_names=("a", "b"), depth: int = 2) -> TreeNode:
    signal = SignalSpec()
    gating = GatingSpec()
    composition = CompositionSpec(top_n=8)
    path = () if not factor_names else (f"seed:{factor_names[0]}",)
    return TreeNode(
        node_id=node_id,
        path=path,
        factor_names=tuple(factor_names),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(
            tuple(factor_names), signal=signal, gating=gating, composition=composition
        ),
        depth=depth,
    )


class _ScriptedEvaluator:
    """Evaluate by configuration, returning whatever Q and gate the script names."""

    def __init__(self, q_by_factors: dict[tuple[str, ...], float], *, gate_ok: bool = True) -> None:
        self.q_by_factors = q_by_factors
        self.gate_ok = gate_ok
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, candidate: StrategyCandidate) -> SearchEvaluation:
        key = tuple(candidate.factor_names)
        self.calls.append(key)
        q = self.q_by_factors.get(key, 0.0)
        return SearchEvaluation(
            own_q=q,
            measurement_valid=True,
            gate_passed=self.gate_ok,
            gate_failures=() if self.gate_ok else ("strategy_holdings",),
            metrics={
                "excess_annualized_return": q,
                "observations": 400,
                "avg_holdings": 8.0,
                "annualized_return": 0.1,
                "sharpe": 0.9,
                "max_drawdown": -0.1,
                "annual_turnover": 2.0,
                "metrics_by_year": {},
            },
        )


class _SeededSource:
    """A proposal source that hands out a fixed list at the root and nothing below."""

    def __init__(self, roots=(), expansions=None) -> None:
        self._roots = list(roots)
        self._expansions = expansions or (lambda node, k: [])

    def seed_roots(self, count: int):
        return list(self._roots[:count])

    def expand(self, node: TreeNode, k: int):
        return list(self._expansions(node, k))


# ---- budget ------------------------------------------------------------------


def test_phi_falls_linearly_to_zero_as_credits_are_spent() -> None:
    """φ is the budget signal the whole search reads, so its shape is the contract."""

    ledger = CreditLedger(total=12)
    assert ledger.phi == pytest.approx(1.0)
    ledger.spend("backtest", 3)
    assert ledger.phi == pytest.approx(1.0 - 3 / 12)
    ledger.spend("backtest", 9)
    assert ledger.phi == pytest.approx(0.0)
    assert ledger.exhausted


def test_ledger_refuses_to_overdraw() -> None:
    """A clamped ledger would let the loop spend while φ reads zero."""

    ledger = CreditLedger(total=2)
    ledger.spend("backtest", 2)
    with pytest.raises(RuntimeError, match="exhausted"):
        ledger.spend("backtest", 1)


def test_ledger_rejects_a_spend_of_zero_credits() -> None:
    with pytest.raises(ValueError, match="at least one credit"):
        CreditLedger(total=2).spend("backtest", 0)


# ---- the score's two terms ---------------------------------------------------


def _engine(evaluator, *, total=12, proposals=None, **kwargs) -> SearchEngine:
    return SearchEngine(
        evaluate=evaluator,
        proposals=proposals or _SeededSource(),
        total_credits=total,
        **kwargs,
    )


def test_exploration_bonus_is_the_plan_puct_term_carrying_phi() -> None:
    """``c·φ·√N_parent/(1+N_child)`` -- no logarithm and no prior."""

    engine = _engine(_ScriptedEvaluator({}))
    parent = _leaf("parent", depth=1)
    parent.visits = 4
    child = _leaf("child", depth=2)

    full = engine.exploration_bonus(parent, child)
    expected = DEFAULT_C_PUCT * 1.0 * math.sqrt(4) / (1 + 0)
    assert full == pytest.approx(expected)

    engine.ledger.spend("backtest", 6)  # φ = 0.5
    assert engine.exploration_bonus(parent, child) == pytest.approx(full / 2)

    engine.ledger.spend("backtest", 6)  # φ = 0.0
    assert engine.exploration_bonus(parent, child) == pytest.approx(0.0)


def test_q_norm_is_tanh_of_own_q_over_five_points() -> None:
    """5pp maps to 0.76 and 10pp to 0.96: the plan's scale, sign preserved."""

    engine = _engine(_ScriptedEvaluator({}))
    node = _leaf("n", depth=1)
    node.measurement_valid = True

    node.own_q = 0.05
    assert engine.q_norm(node) == pytest.approx(math.tanh(1.0))
    node.own_q = 0.10
    assert engine.q_norm(node) == pytest.approx(math.tanh(2.0))
    node.own_q = -0.05
    assert engine.q_norm(node) == pytest.approx(-math.tanh(1.0))
    assert DEFAULT_Q_SCALE == 0.05


def test_a_node_without_a_usable_measurement_contributes_no_exploitation_term() -> None:
    """Unmeasured is not the same as measured at zero, and neither is "gated out"."""

    engine = _engine(_ScriptedEvaluator({}))
    node = _leaf("n", depth=1)
    node.own_q = 0.9
    node.measurement_valid = False
    assert engine.q_norm(node) == pytest.approx(0.0)
    # A failed gate does not remove the number: only the measurement flag does.
    node.measurement_valid = True
    node.gate_passed = False
    assert engine.q_norm(node) == pytest.approx(math.tanh(0.9 / 0.05))


def test_the_depth_term_is_not_in_the_score() -> None:
    """Depth is gone from the ranking and from the record of the ranking."""

    engine = _engine(_ScriptedEvaluator({}))
    parent = _leaf("p", depth=1)
    shallow = _leaf("s", factor_names=("a",), depth=2)
    deep = _leaf("d", factor_names=("b",), depth=6)
    for node in (shallow, deep):
        engine.nodes[node.node_id] = node
        node.measurement_valid = True
        node.own_q = 0.0
        parent.children[node.node_id] = node.node_id

    scored = {entry["child_id"]: entry for entry in engine._score_children(parent)}
    assert scored["s"]["score"] == pytest.approx(scored["d"]["score"])
    # The pre-M1 depth term is not merely multiplied by zero: it is not a field
    # of the score record at all, so nothing downstream can add it back.
    assert "depth_correction" not in scored["s"]
    assert "floor_discount" not in scored["s"]
    assert scored["s"]["score"] == pytest.approx(scored["s"]["q_norm"] + scored["s"]["bonus"])


def test_proposal_budget_follows_the_remaining_credit_rule() -> None:
    """k = 2 / 3 / 4 by remaining credits, never more than the budget can pay."""

    assert proposal_budget(0) == 0
    assert proposal_budget(1) == 1
    assert proposal_budget(10) == 2
    assert proposal_budget(11) == 3
    assert proposal_budget(24) == 3
    assert proposal_budget(25) == 4
    assert proposal_budget(67) == 4


# ---- backpropagation and gate-failed semantics -------------------------------


def test_backpropagation_counts_visits_and_lifts_subtree_best_only() -> None:
    """Ancestors record the best below them; their own Q is never averaged."""

    engine = _engine(_ScriptedEvaluator({}))
    root = root_node()
    engine.seed_root(root)
    mid = _leaf("mid", depth=2)
    mid.parent = root.node_id
    engine.nodes[mid.node_id] = mid
    leaf = _leaf("leaf", depth=3)
    leaf.parent = mid.node_id
    engine.nodes[leaf.node_id] = leaf

    engine.backpropagate(leaf, SearchEvaluation(0.4, True, True, (), {}))

    assert leaf.visits == mid.visits == root.visits == 1
    assert mid.own_q is None and root.own_q is None
    assert mid.subtree_best == pytest.approx(0.4)
    assert root.subtree_best == pytest.approx(0.4)


def test_a_gate_failed_outcome_still_carries_its_own_q() -> None:
    """The gate labels a node; it does not erase the number it made."""

    engine = _engine(_ScriptedEvaluator({}))
    root = root_node()
    engine.seed_root(root)
    node = _leaf("node", depth=1)
    node.parent = root.node_id
    engine.nodes[node.node_id] = node
    root.children["seed:a"] = node.node_id

    engine.backpropagate(node, SearchEvaluation(0.09, True, False, ("strategy_holdings",), {}))
    engine._record_outcome(node, SearchEvaluation(0.09, True, False, ("strategy_holdings",), {}))

    assert node.visits == 1 and root.visits == 1
    assert node.own_q == pytest.approx(0.09)
    assert node.measurement_valid is True
    assert node.gate_passed is False
    assert node.q_value == pytest.approx(0.09)
    assert node.has_valid_q


def test_best_node_ranks_measured_configurations_and_screens_factor_count() -> None:
    """Ranking is by own_q over usable measurements; the factor-count screen stays."""

    engine = _engine(_ScriptedEvaluator({}))
    root = root_node()
    engine.seed_root(root)
    good = _leaf("good", factor_names=("a", "b"), depth=1)
    good.own_q, good.measurement_valid, good.q_valid, good.gate_passed = 0.2, True, 1, True
    failing = _leaf("failing", factor_names=("a", "c"), depth=1)
    failing.own_q, failing.measurement_valid, failing.q_valid, failing.gate_passed = 0.9, True, 1, False
    single = _leaf("single", factor_names=("a",), depth=1)
    single.own_q, single.measurement_valid, single.q_valid, single.gate_passed = 0.8, True, 1, True
    oversized = _leaf("oversized", factor_names=tuple("abcdefg"), depth=1)
    oversized.own_q, oversized.measurement_valid, oversized.q_valid, oversized.gate_passed = 0.95, True, 1, True
    unmeasured = _leaf("unmeasured", factor_names=("a", "d"), depth=1)
    unmeasured.own_q, unmeasured.measurement_valid, unmeasured.q_valid = 0.99, False, 1
    engine.nodes.update({node.node_id: node for node in (good, failing, single, oversized, unmeasured)})

    best = engine.best_node()
    # The gated-out node carries the highest usable Q and wins: the gate is a
    # report label now, and `register_best(require_gate=...)` is where it bites.
    assert best is not None and best.node_id == "failing"

    # A measurement too thin to read never wins, however high its number.
    assert not unmeasured.has_valid_q


# ---- the evaluation cache ----------------------------------------------------


def test_a_configuration_reached_twice_is_evaluated_once(cache) -> None:
    """The cache is keyed by configuration hash, not by path or node id."""

    evaluator = _ScriptedEvaluator({("a", "b"): 0.3})
    engine = _engine(evaluator)
    root = root_node()
    engine.seed_root(root)
    left = _leaf("left", factor_names=("a", "b"))
    left.parent = root.node_id
    right = _leaf("right", factor_names=("a", "b"))
    right.parent = root.node_id
    engine.nodes.update({left.node_id: left, right.node_id: right})
    assert left.config_hash == right.config_hash

    first = engine.simulate(left)
    second = engine.simulate(right)

    assert first.cached is False
    assert second.cached is True
    assert len(evaluator.calls) == 1
    assert second.own_q == pytest.approx(0.3)


def test_configuration_hash_ignores_name_and_factor_order() -> None:
    """Identity is the configuration: a rename and a permutation are the same node."""

    composition = CompositionSpec(top_n=8)
    signal = SignalSpec()
    gating = GatingSpec()
    first = configuration_hash(("a", "b"), signal=signal, gating=gating, composition=composition)
    second = configuration_hash(("a", "b"), signal=SignalSpec(), gating=GatingSpec(), composition=CompositionSpec(top_n=8))
    third = configuration_hash(("b", "a"), signal=signal, gating=gating, composition=composition)

    assert first == second
    assert first == third
    assert len(first) == 64


def test_canonical_payload_sorts_factors_without_reordering_the_candidate() -> None:
    """The identity sorts a copy; the candidate the run executes keeps its order."""

    composition = CompositionSpec(top_n=8)
    forward = StrategyCandidate(
        name="s", universe="csi_all", composition=composition, factor_names=("a", "b"),
        rule="cross-sectional rank blend",
    )
    reversed_order = StrategyCandidate(
        name="s", universe="csi_all", composition=composition, factor_names=("b", "a"),
        rule="cross-sectional rank blend",
    )

    assert forward.canonical_payload() == reversed_order.canonical_payload()
    assert forward.as_payload()["factor_names"] == ["a", "b"]
    assert reversed_order.as_payload()["factor_names"] == ["b", "a"]


def test_a_cache_hit_records_its_verdict_on_the_node(cache) -> None:
    """A hit is a completed evaluation, so the node can be ranked on it."""

    evaluator = _ScriptedEvaluator({("a", "b"): 0.3})
    engine = _engine(evaluator)
    root = root_node()
    engine.seed_root(root)
    first = _leaf("first", factor_names=("a", "b"))
    first.parent = root.node_id
    second = _leaf("second", factor_names=("a", "b"))
    second.parent = root.node_id
    engine.nodes.update({first.node_id: first, second.node_id: second})

    engine.backpropagate(first, engine.simulate(first))
    hit = engine.simulate(second)
    engine.backpropagate(second, hit)

    assert hit.cached is True
    assert second.evaluated is True
    assert second.gate_passed is True
    assert second.gate_failures == ()
    assert second.has_valid_q
    assert second.own_q == pytest.approx(0.3)

    root.children = {"first": first.node_id, "second": second.node_id}
    selected = engine.select_child(root)
    assert selected is not None and selected[0].node_id in {first.node_id, second.node_id}


def test_a_cache_hit_carries_a_failing_verdict_too(cache) -> None:
    """The mark is the cached verdict, not an assumption that a hit passed."""

    evaluator = _ScriptedEvaluator({("a", "b"): 0.0}, gate_ok=False)
    engine = _engine(evaluator)
    root = root_node()
    engine.seed_root(root)
    first = _leaf("first", factor_names=("a", "b"))
    first.parent = root.node_id
    second = _leaf("second", factor_names=("a", "b"))
    second.parent = root.node_id
    engine.nodes.update({first.node_id: first, second.node_id: second})

    engine.backpropagate(first, engine.simulate(first))
    hit = engine.simulate(second)
    engine.backpropagate(second, hit)

    assert hit.cached is True
    assert second.evaluated is True
    assert second.gate_passed is False
    assert second.gate_failures == ("strategy_holdings",)
    # The gate failed, the measurement did not: the node stays rankable.
    assert second.has_valid_q
    assert second.own_q == pytest.approx(0.0)


def test_configuration_hash_changes_when_the_structure_changes() -> None:
    signal = SignalSpec()
    gating = GatingSpec()
    base = configuration_hash(("a", "b"), signal=signal, gating=gating, composition=CompositionSpec(top_n=8))
    wider = configuration_hash(("a", "b"), signal=signal, gating=gating, composition=CompositionSpec(top_n=12))
    standardized = configuration_hash(
        ("a", "b"), signal=SignalSpec(standardize="zscore"), gating=gating, composition=CompositionSpec(top_n=8)
    )

    assert base != wider
    assert base != standardized


# ---- sidecar round-trip ------------------------------------------------------


def test_sidecar_round_trip_preserves_statistics_and_structure(tmp_path: Path) -> None:
    root = root_node()
    child = _leaf("child", factor_names=("a", "b"), depth=1)
    child.parent = root.node_id
    child.visits, child.q_sum, child.q_sq_sum, child.q_valid = 5, 1.5, 0.5, 5
    child.own_q = 0.3
    child.measurement_valid = True
    child.gate_passed = True
    child.gate_failures = ()
    child.subtree_best = 0.3
    child.metrics = {"excess_annualized_return": 0.3, "observations": 400}
    child.gate = {"passed": True, "failures": [], "skipped": []}
    root.children["seed:a"] = child.node_id
    root.child_labels["seed:a"] = "append accepted factor a"
    nodes = {root.node_id: root, child.node_id: child}

    path = sidecar_path(tmp_path)
    write_state(
        path,
        run_id="run1",
        nodes=nodes,
        root_id=root.node_id,
        runs_completed=2,
        credits_spent_total=24,
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-09-18",
        effective_evaluation_end="2023-12-29",
    )
    state = load_state(path)

    assert state is not None
    assert state.version == 2
    assert state.run_id == "run1"
    assert state.runs_completed == 2
    assert state.credits_spent_total == 24
    assert state.evaluation_start == "2020-01-01"
    assert state.effective_evaluation_start == "2020-09-18"
    restored_root = state.nodes[state.root_id]
    restored_child = state.nodes["child"]
    assert restored_root.children == {"seed:a": "child"}
    assert restored_child.own_q == pytest.approx(0.3)
    assert restored_child.measurement_valid is True
    assert restored_child.metrics["observations"] == 400
    assert restored_child.gate["passed"] is True
    assert restored_child.visits == 5
    assert restored_child.q_variance() == pytest.approx(child.q_variance())
    assert restored_child.has_valid_q
    assert restored_child.factor_names == ("a", "b")


def test_loading_an_absent_sidecar_reports_nothing_to_continue(tmp_path: Path) -> None:
    assert load_state(sidecar_path(tmp_path)) is None


def test_sidecar_refuses_an_unknown_version(tmp_path: Path) -> None:
    """A half-read tree would look like a search that mysteriously forgot everything."""

    path = sidecar_path(tmp_path)
    path.write_text('{"version": 999, "nodes": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported search sidecar version"):
        load_state(path)


def test_node_payload_round_trip_is_equality_preserving() -> None:
    node = _leaf("node", factor_names=("a", "b"))
    node.visits, node.q_sum, node.q_sq_sum, node.q_valid = 3, 0.9, 0.3, 3
    node.own_q = 0.3
    node.measurement_valid = True
    node.gate_passed = True

    restored = tree_node_from_payload(node.as_payload())

    assert restored.node_id == node.node_id
    assert restored.path == node.path
    assert restored.factor_names == node.factor_names
    assert restored.config_hash == node.config_hash
    assert restored.own_q == pytest.approx(node.own_q)
    assert restored.q_value == pytest.approx(node.q_value)
    assert restored.q_variance() == pytest.approx(node.q_variance())
    assert restored.signal == node.signal
    assert restored.gating == node.gating
    assert restored.composition == node.composition


# ---- the loop ----------------------------------------------------------------


def _proposals(names, *, factors=("a",)) -> list[Proposition]:
    out = []
    for name in names:
        out.append(
            Proposition(
                kind="seed",
                label=f"seed:{name}",
                factor_names=tuple(factors) + ((name,) if name not in factors else ()),
                signal=SignalSpec(),
                gating=GatingSpec(),
                composition=CompositionSpec(top_n=8),
                detail=f"seed {name}",
            )
        )
    return out


def test_a_run_stops_when_the_budget_is_spent() -> None:
    """With proposals to spare, the loop exits on credits and every credit buys a Q."""

    evaluator = _ScriptedEvaluator({}, gate_ok=False)
    engine = _engine(
        evaluator,
        total=4,
        proposals=_SeededSource(
            roots=_proposals(("a", "c", "d", "e")),
            expansions=lambda node, k: _proposals(
                [f"x{index}" for index in range(2)], factors=node.factor_names
            )[:k],
        ),
    )
    result = engine.run(root_node(), max_nodes=500)

    assert isinstance(result, SearchRunResult)
    assert result.ledger.spent == 4
    assert result.ledger.exhausted
    assert result.exit_reason == "budget"
    assert len(evaluator.calls) == 4


def test_a_run_stops_when_no_leaf_can_expand_even_with_budget_left() -> None:
    """An exhausted tree is a stop condition in its own right."""

    evaluator = _ScriptedEvaluator({}, gate_ok=False)
    engine = _engine(evaluator, total=4, proposals=_SeededSource())
    result = engine.run(root_node(), max_nodes=500)

    assert result.ledger.spent == 0
    assert len(evaluator.calls) == 0
    assert result.exit_reason == "no_expandable_leaf"
    assert result.credits_unspent == 4


def test_a_continued_run_resolves_every_child_of_the_restored_root() -> None:
    """A restored root points at ids the engine must already hold."""

    nodes: dict[str, TreeNode] = {}
    root = root_node()
    for index in range(2):
        branch = _leaf(f"b{index}", factor_names=(f"f{index}",), depth=1)
        branch.parent = root.node_id
        root.children[f"seed:{index}"] = branch.node_id
        nodes[branch.node_id] = branch
    nodes[root.node_id] = root

    engine = _engine(_ScriptedEvaluator({}))
    engine.nodes.update(nodes)
    engine.seed_root(root, seed_branches=False)

    assert len(engine.nodes) == len(nodes)
    for child_id in root.children.values():
        assert child_id in engine.nodes
    assert engine.select_child(root) is not None


def test_a_factorless_proposal_never_becomes_a_node() -> None:
    """Charging for a guaranteed rejection would burn the budget on nothing."""

    evaluator = _ScriptedEvaluator({})
    empty = Proposition(
        kind="seed",
        label="seed:empty",
        factor_names=(),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
    )
    engine = _engine(evaluator, total=3, proposals=_SeededSource(roots=[empty]))
    result = engine.run(root_node())

    assert evaluator.calls == []
    assert result.ledger.spent == 0
    assert all(not node.factor_names for node in result.nodes)


def test_a_factor_bearing_node_is_charged_one_credit() -> None:
    """The complement: a configuration that can be scored costs exactly one credit."""

    evaluator = _ScriptedEvaluator({})
    engine = _engine(evaluator, total=3)
    root = root_node()
    engine.seed_root(root)
    node = _leaf("carrying", factor_names=("mom_20",), depth=1)
    engine.nodes[node.node_id] = node

    engine.simulate(node)

    assert engine.ledger.spent == BACKTEST_CREDIT
    assert engine.ledger.by_kind == {"backtest": BACKTEST_CREDIT}
    assert evaluator.calls == [("mom_20",)]

# ---- a restored tree is finished before it is extended -------------------------


def _restored_tree() -> tuple[SearchEngine, TreeNode, TreeNode, _ScriptedEvaluator]:
    """A tree a checkpoint left half-done: one child measured, one not.

    The shape is the one a mid-batch checkpoint writes: the batch was
    materialised, the first child was measured and paid for, and the second
    one was never reached.
    """

    evaluator = _ScriptedEvaluator({("a",): 0.03, ("a", "b"): 0.04})
    engine = _engine(evaluator, total=6)
    root = root_node()
    seed = _leaf("n0001", factor_names=("a",), depth=1)
    seed.parent = root.node_id
    seed.evaluated = True
    seed.own_q = 0.03
    seed.measurement_valid = True
    seed.visits = 1
    root.children["seed:a"] = seed.node_id
    pending = _leaf("n0002", factor_names=("a", "b"), depth=2)
    pending.parent = seed.node_id
    pending.evaluated = False
    seed.children["edit:b"] = pending.node_id
    engine.nodes.update({root.node_id: root, seed.node_id: seed, pending.node_id: pending})
    engine.seed_root(root, seed_branches=False)
    return engine, root, pending, evaluator


def test_a_restored_tree_measures_its_unfinished_children_first() -> None:
    """The child the checkpoint never reached is measured before the walk moves on."""

    engine, root, pending, evaluator = _restored_tree()
    result = engine.run(root)

    assert pending.evaluated is True
    assert pending.own_q == pytest.approx(0.04)
    assert evaluator.calls == [("a", "b")]


def test_a_recovery_says_what_it_is_in_the_trace() -> None:
    """The row names the parent it hangs under and does not pass for a new child."""

    engine, root, pending, _ = _restored_tree()
    result = engine.run(root)

    first = result.trace[0]
    assert first["node_id"] == pending.node_id
    assert first["recovered"] is True
    assert first["parent_id"] == "n0001"
    assert first["hops"] == []


def test_a_completed_failure_is_not_measured_again() -> None:
    """A node that already carries an error has failed once; that is not pending."""

    engine, root, pending, evaluator = _restored_tree()
    pending.error = "backtest_error:RuntimeError"
    engine.run(root)

    assert pending.evaluated is False
    assert pending.own_q is None
    assert evaluator.calls == []


def test_a_restored_node_that_carries_a_reading_is_not_measured_again() -> None:
    """An early record wrote the number without the flag.

    Re-measuring it would overwrite a reading rather than complete one, so the
    node is not pending: what is on record stays on record.
    """

    engine, root, pending, evaluator = _restored_tree()
    pending.own_q = 0.07
    pending.measurement_valid = True
    pending.evaluated = False
    result = engine.run(root)

    assert pending.own_q == pytest.approx(0.07)
    assert evaluator.calls == []
    assert all(row["node_id"] != pending.node_id for row in result.trace)


def test_a_second_restart_measures_the_same_node_only_once() -> None:
    """Two restarts of the same tree agree: the node is measured once."""

    engine, root, pending, evaluator = _restored_tree()
    engine.run(root)
    engine.run(root)

    assert evaluator.calls.count(("a", "b")) == 1


# ---- a stop ends the run where it happened --------------------------------------


class _StopNow:
    """A control that says stop from the first question."""

    def should_stop(self) -> bool:
        return True

    def should_pause(self) -> bool:
        return False

    def wait_while_paused(self) -> str:
        return "running"


def test_a_stop_during_the_seeds_costs_nothing_more() -> None:
    """A stop before the first credit must not spend one, nor start the walk."""

    evaluator = _ScriptedEvaluator({})
    engine = SearchEngine(
        evaluate=evaluator,
        proposals=_SeededSource(roots=_proposals(("a", "b"))),
        total_credits=6,
        control=_StopNow(),
    )
    result = engine.run(root_node())

    assert result.stopped is True
    assert result.exit_reason == "stopped"
    assert result.ledger.spent == 0
    assert evaluator.calls == []


def test_a_node_the_producer_gave_up_on_is_still_owed_a_measurement() -> None:
    """The producer running out is not a completed backtest.

    A leaf whose producer had nothing more to offer is retired with the
    proposal failure on it, and nobody ever measured it, so it still owes a
    reading and the run measures it like any other unfinished node.  Measuring
    it does not reopen it: the branch stays retired, and the walk does not
    expand it again.
    """

    engine, root, pending, evaluator = _restored_tree()
    pending.terminal = True
    pending.error = "proposal_failure"
    engine.run(root)

    assert pending.evaluated is True
    assert pending.own_q == pytest.approx(0.04)
    assert pending.terminal is True, "measuring it must not reopen the branch"
    assert engine.expand(pending) == [], "a retired branch takes no more batches"
    assert evaluator.calls == [("a", "b")]


def test_a_node_retired_for_another_reason_is_not_measured_again() -> None:
    """A retired node that did not run out of proposals is not work in progress."""

    engine, root, pending, evaluator = _restored_tree()
    pending.terminal = True
    pending.error = "strategy_needs_at_least_one_factor"
    engine.run(root)

    assert pending.evaluated is False
    assert pending.own_q is None
    assert evaluator.calls == []
