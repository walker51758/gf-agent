"""The select event carries the score decomposition (plan 5.3 / M1).

The journal's ``select`` event is what a reader (and the Q-decision-rate metric)
has instead of the search itself.  It must be possible to answer, from the event
alone, "why did this child win": the values of ``own_q``, ``q_norm``, ``bonus``,
``score`` and ``margin`` for every sibling, which one was taken, whether each
sibling's reading may be read, and whether any of them was terminal.

The event is emitted on every descent hop, including a hop that found nothing
takes -- a parent whose every child is terminal records ``chosen = null`` rather
than the absence of an event, because "no reachable child" and "the walk never
got here" are different facts.

The event no longer carries a ``prior``: the score does not divide by a child's
share of its parent's batch, so there is no number to report.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition, SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_EXPAND,
    EVENT_SELECT,
    EventJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node


class _Source:
    def __init__(self, seeds, expansions=None) -> None:
        self.seeds = list(seeds)
        self.expansions = expansions or {}

    def seed_roots(self, count):
        return list(self.seeds[:count])

    def expand(self, node, k):
        return list(self.expansions.get(tuple(node.factor_names), [])[:k])


def _proposal(label: str, factors, kind: str = "seed") -> Proposition:
    return Proposition(
        kind=kind,
        label=label,
        factor_names=tuple(factors),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
    )


class _Table:
    def __init__(self, table, *, gate_ok=True) -> None:
        self.table = dict(table)
        self.gate_ok = gate_ok

    def __call__(self, candidate) -> SearchEvaluation:
        own_q = self.table[tuple(candidate.factor_names)]
        return SearchEvaluation(
            own_q=own_q,
            measurement_valid=True,
            gate_passed=self.gate_ok,
            gate_failures=() if self.gate_ok else ("strategy_holdings",),
            metrics={
                "excess_annualized_return": own_q,
                "observations": 400,
                "avg_holdings": 8.0,
            },
        )


def _run(tmp_path: Path, *, table, seeds, expansions=None, credits=12, journal=None):
    source = _Source(seeds, expansions)
    engine = SearchEngine(
        evaluate=_Table(table),
        proposals=source,
        total_credits=credits,
        journal=journal,
    )
    result = engine.run(root_node())
    return engine, result


def test_every_select_event_breaks_the_score_into_the_plans_terms(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    table = {("a",): 0.06, ("b",): 0.01, ("a", "x"): 0.08, ("a", "y"): -0.02}
    _run(
        tmp_path,
        table=table,
        seeds=[_proposal("seed:a", ("a",)), _proposal("seed:b", ("b",))],
        expansions={
            ("a",): [_proposal("e1", ("a", "x"), "factor_edit"), _proposal("e2", ("a", "y"), "factor_edit")],
            ("b",): [_proposal("e3", ("b", "z"), "factor_edit")],
        },
        credits=10,
        journal=journal,
    )
    journal.close()

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    assert selects, "the walk never descended"

    for event in selects:
        assert "chosen" in event and "margin" in event
        for entry in event["candidates"]:
            assert set(entry) >= {
                "child_id",
                "label",
                "own_q",
                "q_norm",
                "bonus",
                "score",
                "depth",
                "terminal",
                "measurement_valid",
            }
            assert entry["score"] == pytest.approx(entry["q_norm"] + entry["bonus"])
            if entry["measurement_valid"]:
                assert entry["q_norm"] == pytest.approx(math.tanh(entry["own_q"] / 0.05))
            else:
                assert entry["q_norm"] == pytest.approx(0.0)
        if event["chosen"] is not None:
            # The chosen entry is one of the candidates, matched by id.
            ids = [entry["child_id"] for entry in event["candidates"]]
            assert event["chosen"]["child_id"] in ids


def test_the_candidate_rows_carry_no_prior(tmp_path: Path) -> None:
    """The score does not divide by a child's share of its batch, so there is
    no prior to report."""

    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    _run(
        tmp_path,
        table={("a",): 0.06, ("b",): 0.01},
        seeds=[_proposal("seed:a", ("a",)), _proposal("seed:b", ("b",))],
        credits=4,
        journal=journal,
    )
    journal.close()

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    assert selects
    for event in selects:
        for entry in event["candidates"]:
            assert "prior" not in entry
        if event["chosen"] is not None:
            assert "prior" not in event["chosen"]


def test_the_chosen_entry_is_the_highest_scoring_non_terminal_sibling(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    _run(
        tmp_path,
        table={("a",): 0.06, ("b",): 0.01},
        seeds=[_proposal("seed:a", ("a",)), _proposal("seed:b", ("b",))],
        credits=4,
        journal=journal,
    )
    journal.close()

    selects = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT]
    first = selects[0]
    live = [entry for entry in first["candidates"] if not entry["terminal"]]
    best = max(live, key=lambda entry: entry["score"])
    assert first["chosen"]["child_id"] == best["child_id"]
    assert first["chosen_label"] == best["label"]


def test_the_margin_is_the_gap_to_the_runner_up(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    _run(
        tmp_path,
        table={("a",): 0.06, ("b",): 0.00},
        seeds=[_proposal("seed:a", ("a",)), _proposal("seed:b", ("b",))],
        credits=4,
        journal=journal,
    )
    journal.close()

    first = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT][0]
    scores = sorted((entry["score"] for entry in first["candidates"]), reverse=True)
    assert first["margin"] == pytest.approx(scores[0] - scores[1])


def test_evaluate_events_carry_own_q_validity_gate_and_metrics(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    _run(
        tmp_path,
        table={("a",): 0.04, ("b",): -0.01},
        seeds=[_proposal("seed:a", ("a",)), _proposal("seed:b", ("b",))],
        credits=2,
        journal=journal,
    )
    journal.close()

    evaluates = [event for event in read_events(journal.path) if event["event"] == EVENT_EVALUATE]
    assert len(evaluates) == 2
    for event in evaluates:
        assert set(event) >= {
            "node_id",
            "own_q",
            "measurement_valid",
            "gate_passed",
            "gate",
            "metrics",
            "error",
            "credits_spent",
            "phi",
        }
        assert event["metrics"]["observations"] == 400
        assert event["own_q"] is not None


def test_expand_events_record_the_batch_that_was_offered(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    _run(
        tmp_path,
        table={("a",): 0.06},
        seeds=[_proposal("seed:a", ("a",))],
        expansions={("a",): [_proposal("e1", ("a", "x"), "factor_edit"), _proposal("e2", ("a", "y"), "factor_edit")]},
        credits=3,
        journal=journal,
    )
    journal.close()

    expands = [event for event in read_events(journal.path) if event["event"] == EVENT_EXPAND]
    # One per seeded child plus one per child of the expansion.
    assert len(expands) == 3
    batch = [event for event in expands if event["parent_id"] != "root"]
    assert {event["taken"]["label"] for event in batch} == {"e1", "e2"}
    for event in batch:
        assert len(event["offered"]) == 2
        assert {item["label"] for item in event["offered"]} == {"e1", "e2"}
        # No prior any more: the batch's shape is not an input to the score.
        assert all("prior" not in item for item in event["offered"])
        assert "prior" not in event["taken"]


def test_a_parent_whose_children_are_all_terminal_records_the_refusal(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_sel")
    engine = SearchEngine(
        evaluate=_Table({("a",): 0.06, ("b",): 0.01}),
        proposals=_Source([_proposal("seed:a", ("a",)), _proposal("seed:b", ("b",))]),
        total_credits=4,
        journal=journal,
    )
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    for child_id in root.children.values():
        engine.nodes[child_id].terminal = True
    hops: list = []
    step = engine._select(root, hops)
    journal.close()

    assert step is None
    event = [event for event in read_events(journal.path) if event["event"] == EVENT_SELECT][0]
    assert event["chosen"] is None
    assert event["margin"] is None
    assert all(entry["terminal"] for entry in event["candidates"])
