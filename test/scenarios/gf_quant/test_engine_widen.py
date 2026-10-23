"""The widen arm: an internal node may buy one more batch (plan 5.2, M6's AB).

The default arm is the plan's rule -- only a leaf expands -- and this file pins
that it stays exactly that: with ``widen_cap=0`` no fork asks for another batch,
the node's ``own_q`` never enters the comparison, and the source is not asked a
second time.  The second arm is opt-in and adds one candidate to the fork:

    score = tanh(own_q / s) + c_puct * phi * P * sqrt(N_node) / (1 + N_widen)

with ``P = 1 / (len(children) + 1)`` and ``N_widen`` the batches already bought
at that node.  What the tests check, in the order the code decides it:

* the candidate exists only when the node's own reading is usable (no zero as a
  stand-in for "unknown");
* it is scored by the same formula as the children, and the number is compared
  against the plan's arithmetic rather than against a helper of the engine's;
* when it wins, the fork -- not one of its children -- takes the next batch, and
  the batch's labels cannot overwrite the first batch's child pointers or priors;
* the count that caps this lives on the node record and survives a sidecar round
  trip, including files written before the count existed;
* a fork whose widening produced nothing is withdrawn, and is *not* marked
  ``terminal``: a terminal fork would take its whole subtree out of reach.
"""

from __future__ import annotations

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition, SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    CANDIDATE_CHILD,
    CANDIDATE_WIDEN,
    EVENT_SELECT,
    EVENT_SKIP,
    EventJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    TreeNode,
    root_node,
    tree_node_from_payload,
)


def _proposal(label: str, factors, kind: str = "factor_edit") -> Proposition:
    return Proposition(
        kind=kind,
        label=label,
        factor_names=tuple(factors),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        detail=label,
    )


class _Source:
    """Seeds and per-node batches from explicit lists.

    Both batches of the same node reuse the labels the first batch used, which is
    what ``agent_source`` does -- it names a proposal after the node it came from
    (``factor_edit:n0003``), not after the batch.  A second batch therefore offers
    the same label again, and the engine has to keep the two apart.
    """

    def __init__(self, seeds, batches=None) -> None:
        self.seeds = list(seeds)
        self.batches = dict(batches or {})
        self.expand_calls: list[str] = []
        self._served: dict[str, int] = {}

    def seed_roots(self, count):
        return list(self.seeds[:count])

    def expand(self, node, k):
        self.expand_calls.append(node.node_id)
        script = self.batches.get(tuple(node.factor_names))
        if not script:
            return []
        served = self._served.get(node.node_id, 0)
        self._served[node.node_id] = served + 1
        if served >= len(script):
            return []
        return list(script[served])[:k]


class _Fixed:
    def __init__(self, q: float = 0.05, *, valid: bool = True) -> None:
        self.q = q
        self.valid = valid
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, candidate) -> SearchEvaluation:
        self.calls.append(tuple(candidate.factor_names))
        return SearchEvaluation(
            own_q=self.q,
            measurement_valid=self.valid,
            gate_passed=True,
            gate_failures=(),
            metrics={"excess_annualized_return": self.q, "observations": 400, "avg_holdings": 8.0},
        )


#: Two batches under the node whose factors are ("a",).  The labels repeat on
#: purpose; the configurations do not.
_TWO_BATCHES = {
    ("a",): [
        [_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))],
        [_proposal("e1", ("a", "d")), _proposal("e2", ("a", "e"))],
    ]
}


def _prepare(
    *,
    widen_cap: int,
    total: int = 20,
    journal=None,
    batches=None,
    evaluator=None,
):
    """One seeded root, its one seed measured, and the node that can widen."""

    source = _Source(
        seeds=[_proposal("seed:a", ("a",), kind="seed")],
        batches=_TWO_BATCHES if batches is None else batches,
    )
    engine = SearchEngine(
        evaluate=evaluator or _Fixed(),
        proposals=source,
        total_credits=total,
        widen_cap=widen_cap,
        journal=journal,
    )
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    seed = engine.nodes[root.children["seed:a"]]
    engine.simulate(seed)
    engine.backpropagate(seed, engine._cache[seed.config_hash])
    return engine, root, seed, source


def _categories(event) -> set[str]:
    return {str(item.get("category")) for item in event.get("candidates") or ()}


# ---- the default arm is untouched ------------------------------------------------


def test_the_default_arm_offers_no_widen_candidate(tmp_path) -> None:
    """``widen_cap=0``: a fork competes only with its children, and never again."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_off")
    engine, root, seed, source = _prepare(widen_cap=0, journal=journal)

    children = engine.expand(seed)
    assert len(children) == 2
    assert source.expand_calls == [seed.node_id]

    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id != seed.node_id

    events = read_events(journal.path)
    selects = [event for event in events if event["event"] == EVENT_SELECT]
    assert selects, "the walk recorded no decision"
    for event in selects:
        assert CANDIDATE_WIDEN not in _categories(event), event
        assert event.get("chosen_category") in (None, CANDIDATE_CHILD)

    # The refusal is structural, not a scoring accident: the second call does not
    # even reach the source.
    assert engine.expand(seed) == []
    assert source.expand_calls == [seed.node_id]
    assert seed.expansions == 1


# ---- the candidate's precondition ------------------------------------------------


def test_a_fork_without_a_reading_gets_no_widen_candidate(tmp_path) -> None:
    """No ``own_q`` means nothing to estimate the batch's value with."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_no_q")
    engine, root, seed, _ = _prepare(widen_cap=1, journal=journal)
    engine.expand(seed)
    seed.own_q = None
    seed.measurement_valid = False

    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id != seed.node_id

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    assert all(CANDIDATE_WIDEN not in _categories(event) for event in selects)


def test_a_fork_whose_measurement_is_not_usable_gets_no_widen_candidate(tmp_path) -> None:
    """``measurement_valid`` is the flag selection reads; the gate is not."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_invalid")
    engine, root, seed, _ = _prepare(widen_cap=1, journal=journal)
    engine.expand(seed)
    seed.own_q = 0.08
    seed.measurement_valid = False

    engine.select_leaf(root)

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    assert all(CANDIDATE_WIDEN not in _categories(event) for event in selects)


def test_a_measured_fork_offers_the_widen_candidate(tmp_path) -> None:
    """The positive direction of the two tests above."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_yes")
    engine, root, seed, _ = _prepare(widen_cap=1, journal=journal)
    engine.expand(seed)
    seed.own_q = 0.05
    seed.measurement_valid = True

    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id == seed.node_id

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    at_seed = [event for event in selects if event.get("parent_id") == seed.node_id]
    assert at_seed and CANDIDATE_WIDEN in _categories(at_seed[-1])


# ---- the score -------------------------------------------------------------------


@pytest.mark.parametrize(
    "expansions,expected",
    [
        # tanh(0.10/0.05) + 1.0 * 0.6 * (1/3) * sqrt(5) / 1
        (1, 1.4112411755757748),
        # the same with one batch already bought: / (1 + 1)
        (2, 1.1876343778257958),
    ],
)
def test_the_widen_score_is_the_plans_formula(tmp_path, expansions: int, expected: float) -> None:
    """Hand arithmetic: tanh(q/s) + c_puct*phi*P*sqrt(N)/(1+N_widen).

    ``P = 1/(2 children + 1)``, ``phi = 1 - 4/10``, the node's visits are 5 and
    its own Q is 10pp.  The expected numbers are the plan's arithmetic written
    out, not a call to anything in the engine.
    """

    journal = EventJournal(journal_path(tmp_path), run_id=f"widen_score_{expansions}")
    engine = SearchEngine(
        evaluate=_Fixed(),
        proposals=_Source(seeds=[_proposal("seed:a", ("a",), kind="seed")], batches=_TWO_BATCHES),
        total_credits=10,
        widen_cap=2,
        journal=journal,
    )
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    seed = engine.nodes[root.children["seed:a"]]
    engine.expand(seed)
    seed.visits = 5
    seed.own_q = 0.10
    seed.measurement_valid = True
    seed.expansions = expansions
    engine.ledger.spend("backtest", 4)

    assert engine.select_leaf(root) is seed

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    event = [item for item in selects if item.get("parent_id") == seed.node_id][-1]
    candidate = next(item for item in event["candidates"] if item["category"] == CANDIDATE_WIDEN)

    assert candidate["prior"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert candidate["own_q"] == pytest.approx(0.10)
    assert candidate["score"] == pytest.approx(expected, abs=1e-12)


def test_a_negative_widen_cap_is_refused() -> None:
    with pytest.raises(ValueError):
        SearchEngine(evaluate=_Fixed(), proposals=_Source(seeds=[]), widen_cap=-1)


# ---- one more batch, exactly once -------------------------------------------------


def test_an_internal_node_can_buy_one_more_batch_and_only_one(tmp_path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="widen_once")
    engine, root, seed, source = _prepare(widen_cap=1, journal=journal)

    first = engine.expand(seed)
    assert len(first) == 2
    assert seed.expansions == 1

    # The fork itself is what the walk selects: its own reading beats the two
    # unmeasured children.
    assert engine.select_leaf(root) is seed

    second = engine.expand(seed)
    assert len(second) == 2
    assert seed.expansions == 2
    assert source.expand_calls == [seed.node_id, seed.node_id]

    # The cap is 1 + widen_cap, counted in batches rather than in children.
    assert engine.expand(seed) == []
    assert source.expand_calls == [seed.node_id, seed.node_id]

    # With the allowance spent the walk descends again instead of stopping here.
    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id != seed.node_id


def test_the_second_batch_does_not_overwrite_the_first(tmp_path) -> None:
    """Both batches share labels; both batches must still be addressable.

    ``parent.children`` and the recorded priors are keyed by label, so the second
    batch's ``e1`` would land on the first batch's ``e1`` without the engine's
    suffix.  The first batch's child id is what proves it did not.
    """

    journal = EventJournal(journal_path(tmp_path), run_id="widen_labels")
    engine, root, seed, _ = _prepare(widen_cap=1, journal=journal)

    first = engine.expand(seed)
    first_ids = {child.node_id for child in first}

    engine.select_leaf(root)
    second = engine.expand(seed)
    second_ids = {child.node_id for child in second}

    assert first_ids.isdisjoint(second_ids)
    assert set(seed.children) == {"e1", "e2", "e1#2", "e2#2"}
    for label, child_id in zip(("e1", "e2"), [child.node_id for child in first]):
        assert seed.children[label] == child_id
    assert set(seed.children.values()) == first_ids | second_ids

    # Both batches' priors survive: 1/k with k = 2 at each expansion.
    priors = {label: engine._priors[(seed.node_id, label)] for label in seed.children}
    assert priors == {"e1": 0.5, "e2": 0.5, "e1#2": 0.5, "e2#2": 0.5}

    # And the paths name the child that actually exists.
    for label, child_id in seed.children.items():
        assert engine.nodes[child_id].path[-1] == label


def test_widening_charges_one_credit_per_child() -> None:
    """The batch is paid for like any other: the ledger follows the children."""

    source = _Source(
        seeds=[_proposal("seed:a", ("a",), kind="seed")],
        batches={
            ("a",): [
                [_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))],
                [_proposal("e1", ("a", "d")), _proposal("e2", ("a", "e"))],
            ],
            ("a", "b"): [],
            ("a", "c"): [],
            ("a", "d"): [],
            ("a", "e"): [],
        },
    )
    engine = SearchEngine(evaluate=_Fixed(q=0.05), proposals=source, total_credits=5, widen_cap=1)
    result = engine.run(root_node())

    assert result.ledger.spent == 5
    seed = next(node for node in result.nodes if node.parent == "root")
    assert seed.expansions == 2
    rows = [row for row in result.trace if row["parent_id"] == seed.node_id]
    assert len(rows) == 4, "both batches should have been evaluated"
    assert source.expand_calls == [seed.node_id, seed.node_id]


# ---- a fork that cannot widen must not poison its subtree --------------------------


def test_a_widen_that_produces_nothing_is_withdrawn_without_terminal_ing_the_fork(tmp_path) -> None:
    """A terminal *fork* would be skipped by ``_pick``, hiding its whole subtree."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_refused")
    engine, root, seed, source = _prepare(
        widen_cap=1,
        journal=journal,
        batches={("a",): [[_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))]]},
    )
    engine.expand(seed)

    for _ in range(2):
        assert engine.select_leaf(root) is seed
        assert engine.expand(seed) == []

    assert seed.terminal is False, "an internal node must stay reachable"
    assert seed.expansions == 1
    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id in set(seed.children.values())
    assert source.expand_calls == [seed.node_id, seed.node_id, seed.node_id]

    refusals = [
        event
        for event in read_events(journal.path)
        if event["event"] == EVENT_SKIP and event.get("reason") == "widen_refused"
    ]
    assert refusals and refusals[0]["node_id"] == seed.node_id


# ---- the count survives the record ------------------------------------------------


def _record_node(**overrides) -> TreeNode:
    base = dict(
        node_id="n0002",
        path=("seed:a",),
        factor_names=("a",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        config_hash="hash-n0002",
        depth=1,
    )
    base.update(overrides)
    return TreeNode(**base)


def test_the_batch_count_round_trips_through_the_node_record() -> None:
    node = _record_node(expanded=True, expansions=2)

    payload = node.as_payload()
    assert payload["expansions"] == 2
    assert payload["expanded"] is True

    restored = tree_node_from_payload(payload, version=2)
    assert restored.expansions == 2
    assert restored.as_payload()["expansions"] == 2


def test_a_record_written_before_the_count_existed_reads_as_one_batch() -> None:
    """Version 2 knew only ``expanded``; under that rule one batch was the maximum."""

    payload = _record_node(expanded=True).as_payload()
    payload.pop("expansions")
    assert tree_node_from_payload(payload, version=2).expansions == 1

    payload["expanded"] = False
    assert tree_node_from_payload(payload, version=2).expansions == 0


def test_a_version_one_record_reads_as_no_batches() -> None:
    payload = _record_node().as_payload()
    payload.pop("expansions")

    assert tree_node_from_payload(payload, version=1).expansions == 0


def test_a_restored_fork_keeps_its_remaining_allowance() -> None:
    """A resumed tree must not hand a node a batch it already spent."""

    engine = SearchEngine(evaluate=_Fixed(), proposals=_Source(seeds=[]), widen_cap=1)
    spent = tree_node_from_payload(_record_node(expanded=True, expansions=2).as_payload(), version=2)
    fresh = tree_node_from_payload(_record_node(expanded=True, expansions=1).as_payload(), version=2)

    spent.children = {"e1": "n0003"}
    fresh.children = {"e1": "n0004"}

    assert engine._widen_available(spent) is False
    assert engine._widen_available(fresh) is True


# ---- the event says which kind of candidate won ------------------------------------


def test_the_select_event_marks_a_widen_choice(tmp_path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="widen_event")
    engine, root, seed, _ = _prepare(widen_cap=1, journal=journal)
    engine.expand(seed)

    engine.select_leaf(root)

    selects = [
        event
        for event in read_events(journal.path)
        if event["event"] == EVENT_SELECT and event.get("parent_id") == seed.node_id
    ]
    event = selects[-1]
    assert event["chosen_category"] == CANDIDATE_WIDEN
    assert event["chosen"]["category"] == CANDIDATE_WIDEN
    assert event["chosen_label"] == f"widen:{seed.node_id}"
    assert CANDIDATE_CHILD in _categories(event)
