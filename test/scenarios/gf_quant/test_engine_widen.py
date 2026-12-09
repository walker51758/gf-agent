"""The widen arm is gone: a fork does not buy a second batch.

The arm used to let an internal node ask for one more batch, scored by the same
formula as its children.  It is removed now, and this file pins what replaced
it rather than what it used to do:

* the engine has no widen argument, no widen helper and no widen candidate;
* a fork is expanded once, the source is asked once, and the walk descends into
  the children;
* a fork whose proposals ran out is **not** marked ``terminal`` -- a terminal
  fork would take its whole subtree out of reach -- and no refusal is written
  to the journal under the widen reason;
* the batch count on the node record still round-trips, because the files
  written before this change carry it and the readers of those files still read
  it.  The record is history; the arm is not.

The tests that used to ask a fork for a second batch are deleted rather than
kept passing against a path nothing calls.  What they covered that still
matters -- that the first claim on a label keeps it -- is kept here as a test
of the label resolver.
"""

from __future__ import annotations

import inspect

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition, SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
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
    """Seeds and per-node batches from explicit lists."""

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


#: One batch under the node whose factors are ("a",).
_ONE_BATCH = {("a",): [[_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))]]}


def _prepare(*, total: int = 20, journal=None, batches=None, evaluator=None):
    """One seeded root, its one seed measured, and the fork under it."""

    source = _Source(
        seeds=[_proposal("seed:a", ("a",), kind="seed")],
        batches=_ONE_BATCH if batches is None else batches,
    )
    engine = SearchEngine(
        evaluate=evaluator or _Fixed(),
        proposals=source,
        total_credits=total,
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


# ---- the arm is gone -----------------------------------------------------------


def test_the_engine_takes_no_widen_argument() -> None:
    """A caller cannot ask for the arm, because there is none to ask for."""

    parameters = inspect.signature(SearchEngine.__init__).parameters
    assert "widen_cap" not in parameters


def test_the_engine_has_no_widen_helpers() -> None:
    for name in ("_widen_available", "_widen_entry", "_widen_refused"):
        assert not hasattr(SearchEngine, name), name


def test_no_select_event_offers_a_widen_candidate(tmp_path) -> None:
    """Every row in a decision is a child configuration."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_gone")
    engine, root, seed, source = _prepare(journal=journal)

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
        assert event.get("chosen_category") in (None, "child")


def test_a_fork_is_expanded_once_and_the_source_is_asked_once(tmp_path) -> None:
    """The refusal is structural, not a scoring accident."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_once")
    engine, root, seed, source = _prepare(journal=journal)

    first = engine.expand(seed)
    assert len(first) == 2
    assert seed.expansions == 1

    # A second expansion of the same node is refused, and the source is not
    # even asked: the tree already forked here.
    assert engine.expand(seed) == []
    assert source.expand_calls == [seed.node_id]
    assert seed.expansions == 1


def test_the_walk_descends_past_the_fork(tmp_path) -> None:
    """With the arm gone, the fork is a fork: the walk goes into a child."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_descend")
    engine, root, seed, _ = _prepare(journal=journal)
    engine.expand(seed)

    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id != seed.node_id


def test_no_widen_refusal_is_written_to_the_journal(tmp_path) -> None:
    """The skip reason the arm used to raise is not raised any more."""

    journal = EventJournal(journal_path(tmp_path), run_id="widen_refused")
    engine, root, seed, source = _prepare(
        journal=journal,
        batches={("a",): [[_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))]]},
    )
    engine.expand(seed)

    for _ in range(2):
        assert engine.select_leaf(root) is not None
        assert engine.expand(seed) == []

    refusals = [
        event
        for event in read_events(journal.path)
        if event["event"] == EVENT_SKIP and event.get("reason") == "widen_refused"
    ]
    assert not refusals


# ---- a fork must not poison its subtree ----------------------------------------


def test_a_fork_whose_proposals_ran_out_is_not_marked_terminal(tmp_path) -> None:
    """A terminal *fork* would be skipped by the walk, hiding its whole subtree."""

    journal = EventJournal(journal_path(tmp_path), run_id="fork_not_terminal")
    engine, root, seed, source = _prepare(
        journal=journal,
        batches={("a",): [[_proposal("e1", ("a", "b")), _proposal("e2", ("a", "c"))]]},
    )
    engine.expand(seed)

    assert seed.terminal is False, "an internal node must stay reachable"
    leaf = engine.select_leaf(root)
    assert leaf is not None and leaf.node_id in set(seed.children.values())


# ---- the label resolver, which the arm used to need -----------------------------


def test_the_first_claim_on_a_label_keeps_it() -> None:
    """A second batch under the same node would offer the same label again."""

    parent = root_node()
    parent.children["e1"] = "n0001"
    resolved = SearchEngine._resolve_labels(parent, ["e1", "e2"])
    assert resolved == ["e1#2", "e2"]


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
