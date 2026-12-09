"""Tests for the search event journal.

The journal exists to answer a question the tree cannot: what did the search
consider, and why did it go where it went.  Its two properties matter more than
its contents.  It must survive a search that was killed mid-write, and it must
not change the search -- an observer that alters what it observes is worse than
no observer, because the run it recorded is then a run nobody made.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.control import NullControl
from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_BACKPROP,
    EVENT_EVALUATE,
    EVENT_EXPAND,
    EVENT_RUN_END,
    EVENT_RUN_START,
    EVENT_SELECT,
    EVENT_SKIP,
    EventJournal,
    NullJournal,
    journal_path,
    read_events,
    synthesize_from_sidecar,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import run_search
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    load_state,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))
DATES = pd.bdate_range("2023-01-02", "2024-12-31")


class _ScriptedEvaluator:
    def __init__(self, q: float = 0.4, *, gate_ok: bool = True) -> None:
        self.q = q
        self.gate_ok = gate_ok

    def __call__(self, candidate):
        return SearchEvaluation(
            own_q=self.q,
            measurement_valid=True,
            gate_passed=self.gate_ok,
            gate_failures=() if self.gate_ok else ("strategy_holdings",),
            metrics={
                "excess_annualized_return": self.q,
                "observations": 400,
                "avg_holdings": 8.0,
            },
        )


class _OfferProposals:
    """Three factor moves at every leaf, so an expansion always has alternatives."""

    NAMES = ("alpha", "beta", "gamma", "delta")

    def seed_roots(self, count):
        from rdagent.scenarios.gf_quant.strategy.candidate import (
            CompositionSpec,
            GatingSpec,
            SignalSpec,
        )

        signal, gating, composition = SignalSpec(), GatingSpec(), CompositionSpec(top_n=8)
        return [
            Proposition(
                kind="seed",
                label=f"seed:{name}",
                factor_names=(name,),
                signal=signal,
                gating=gating,
                composition=composition,
                detail=f"seed {name}",
            )
            for name in self.NAMES[:1]
        ]

    def expand(self, node, k):
        from rdagent.scenarios.gf_quant.strategy.candidate import (
            CompositionSpec,
            GatingSpec,
            SignalSpec,
        )

        signal, gating, composition = SignalSpec(), GatingSpec(), CompositionSpec(top_n=8)
        proposals = []
        for name in self.NAMES:
            if len(proposals) >= k:
                break
            if name in node.factor_names:
                continue
            proposals.append(
                Proposition(
                    kind="factor_edit",
                    label=f"factor_edit:{node.node_id}:{name}",
                    factor_names=tuple([*node.factor_names, name]),
                    signal=signal,
                    gating=gating,
                    composition=composition,
                    detail=f"append accepted factor {name}",
                )
            )
        return proposals


class _PausingControl(NullControl):
    """Reports a pause on its first two gate visits, then gets out of the way."""

    def __init__(self, pauses: int = 2) -> None:
        self.pauses = pauses
        self.seen = 0

    def should_pause(self) -> bool:
        self.seen += 1
        return self.seen <= self.pauses

    def wait_while_paused(self) -> str:
        return "running"


def _run(tmp_path: Path, *, journal, control=None, credits: int = 8, seed: int = 7):
    engine = SearchEngine(
        evaluate=_ScriptedEvaluator(),
        proposals=_OfferProposals(),
        total_credits=credits,
        seed=seed,
        journal=journal,
        control=control,
        root_count=1,
    )
    return engine.run(root_node())


def _payload_without_run_id(path: Path) -> dict:
    """The sidecar as a dict with the per-run uuid taken out.

    ``run_id`` is a fresh uuid on every run, so it differs between two runs by
    construction; it is bookkeeping about which run this was, not an output of
    the search.  Everything else in the file is, and it is what has to match.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("run_id", None)
    return payload


# ---- writing ---------------------------------------------------------------


def test_events_are_appended_in_order_with_monotonic_sequence(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    journal.emit(EVENT_RUN_START, total_credits=4)
    journal.emit(EVENT_SKIP, node_id="root", reason="no_factors")
    journal.close()

    events = read_events(journal.path)
    assert [event["seq"] for event in events] == [1, 2]
    assert [event["event"] for event in events] == [EVENT_RUN_START, EVENT_SKIP]
    assert {event["run_id"] for event in events} == {"search_a"}


def test_journal_refuses_an_unknown_event_name(tmp_path: Path) -> None:
    """A typo in an emit call must not become a line the page silently ignores."""

    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    with pytest.raises(ValueError, match="unknown search event"):
        journal.emit("not_a_real_event")
    journal.close()


def test_sequence_keeps_climbing_across_a_second_run(tmp_path: Path) -> None:
    first = EventJournal(journal_path(tmp_path), run_id="search_a")
    first.emit(EVENT_RUN_START)
    first.close()
    second = EventJournal(journal_path(tmp_path), run_id="search_b")
    seq = second.emit(EVENT_RUN_START)
    second.close()

    assert seq == 2
    assert len(read_events(journal_path(tmp_path))) == 2


def test_run_brackets_itself_and_reports_the_tree_it_built(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    journal.emit(EVENT_RUN_START, total_credits=8)
    result = _run(tmp_path, journal=journal)
    journal.emit(EVENT_RUN_END, nodes=len(result.nodes), evaluations=result.evaluations)
    journal.close()

    events = read_events(journal.path)
    assert events[0]["event"] == EVENT_RUN_START
    assert events[-1]["event"] == EVENT_RUN_END
    assert events[-1]["nodes"] == len(result.nodes)


def test_every_evaluation_is_followed_by_its_propagation(tmp_path: Path) -> None:
    """The order is load-bearing: replaying it out of order rebuilds a wrong tree."""

    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    _run(tmp_path, journal=journal)
    journal.close()

    events = read_events(journal.path)
    evaluations = [index for index, e in enumerate(events) if e["event"] == EVENT_EVALUATE]
    assert evaluations, "the run evaluated nothing"
    for index in evaluations:
        assert events[index + 1]["event"] == EVENT_BACKPROP
        assert events[index + 1]["node_id"] == events[index]["node_id"]


def test_expansion_records_the_actions_it_walked_over(tmp_path: Path) -> None:
    """The offer list is the only surviving evidence of a rejected move.

    The seed events come first and offer one proposal each (that is what
    ``root_count=1`` asks for), so the assertion is on the first *expansion*
    below the root, which is the batch the walk actually weighed.
    """

    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    _run(tmp_path, journal=journal, credits=4)
    journal.close()

    expands = [e for e in read_events(journal.path) if e["event"] == EVENT_EXPAND]
    assert expands
    for event in expands:
        assert event["taken"]["label"] in {item["label"] for item in event["offered"]}
    batches = [event for event in expands if event["parent_id"] != "root"]
    assert batches, "the run never expanded a leaf"
    first = batches[0]
    assert len(first["offered"]) > 1, "the first leaf expansion had several moves to choose from"


def test_selection_events_carry_the_scores_they_chose_on(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    _run(tmp_path, journal=journal, credits=8)
    journal.close()

    selects = [e for e in read_events(journal.path) if e["event"] == EVENT_SELECT]
    assert selects, "the walk descended at least once"
    candidate = selects[0]["candidates"][0]
    # The plan's decomposition (M1): own_q, q_norm, measurement_valid, bonus
    # and score, plus the chosen entry and the margin over the runner-up so a
    # downstream Q decision rate can be computed from the journal alone.
    # There is no prior in the row: the score does not divide by a child's
    # share of its parent's batch, so there is no number to report.
    assert set(candidate) >= {
        "child_id",
        "label",
        "depth",
        "own_q",
        "q_norm",
        "measurement_valid",
        "bonus",
        "score",
        "terminal",
    }
    assert "chosen" in selects[0] and "margin" in selects[0]
    assert selects[0]["chosen"]["child_id"] == selects[0]["candidates"][0]["child_id"]


# ---- reading ---------------------------------------------------------------


def test_a_torn_trailing_line_is_skipped_not_fatal(tmp_path: Path) -> None:
    """A search killed between the write and the flush leaves half a line."""

    target = journal_path(tmp_path)
    journal = EventJournal(target, run_id="search_a")
    journal.emit(EVENT_RUN_START)
    journal.close()
    with target.open("a", encoding="utf-8") as handle:
        handle.write('{"seq": 2, "event": "eval')

    events = read_events(target)
    assert [event["seq"] for event in events] == [1]


def test_since_returns_only_what_the_caller_has_not_seen(tmp_path: Path) -> None:
    target = journal_path(tmp_path)
    journal = EventJournal(target, run_id="search_a")
    for _ in range(5):
        journal.emit(EVENT_SKIP, reason="stalled")
    journal.close()

    assert len(read_events(target, since=2)) == 3
    assert read_events(target, since=5) == []


def test_reading_a_missing_journal_is_empty_not_an_error(tmp_path: Path) -> None:
    assert read_events(journal_path(tmp_path)) == []


# ---- legacy runs -----------------------------------------------------------


def test_a_sidecar_without_a_journal_still_gets_a_chronology(tmp_path: Path) -> None:
    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    result = _run(tmp_path, journal=journal, credits=6)
    journal.close()
    # The engine owns no persistence -- the runner writes the sidecar -- so the
    # tree is written here from the result rather than borrowed from a run that
    # never happened.
    write_state(
        sidecar_path(tmp_path),
        run_id="search_a",
        nodes={node.node_id: node for node in result.nodes},
        root_id="root",
        runs_completed=1,
        credits_spent_total=result.ledger.spent,
    )

    synthesized = synthesize_from_sidecar(
        json.loads(sidecar_path(tmp_path).read_text(encoding="utf-8"))
    )
    assert synthesized, "a tree with children has a chronology"
    # Reconstructed or not, these must not be mistaken for what the search did.
    assert {event["reconstructed"] for event in synthesized} == {True}
    expands = [e for e in synthesized if e["event"] == EVENT_EXPAND]
    ids = [event["node_id"] for event in expands]
    assert ids == sorted(ids, key=lambda value: int(value.lstrip("n")))
    # Every node but the root has a parent, so every node but the root appears.
    assert len(expands) == len(result.nodes) - 1
    assert all(event["parent_id"] for event in expands)


def test_the_seeded_roots_are_recorded(tmp_path: Path) -> None:
    """The root's seeded children come from seeding, not from an iteration.

    Nothing else records them, so without these events a reader rebuilding the
    tree from the journal alone finds a root with no children -- an isolated
    root that makes a working search look like it did nothing.  M1 seeds one
    proposal here (``root_count=1``), whose kind is ``seed``.
    """

    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    _run(tmp_path, journal=journal, credits=4)
    journal.close()

    from_root = [
        event
        for event in read_events(journal.path)
        if event["event"] == EVENT_EXPAND
        and event["parent_id"] == "root"
        and event["taken"]["kind"] == "seed"
    ]
    assert len(from_root) == 1, "the seeded root must be recorded"
    assert {event["node_id"] for event in from_root} == {"n0001"}


def test_every_node_the_journal_records_is_reachable_from_the_root(tmp_path: Path) -> None:
    """The invariant that makes a journal replayable rather than merely present.

    A node can exist in the event stream and still be unreachable if the edge
    that introduced it was never recorded.  Walking the recorded parent links
    from the root is the check that catches that class of omission, which is why
    it is here rather than a count of nodes.
    """

    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    result = _run(tmp_path, journal=journal, credits=8)
    journal.close()

    parent_of: dict[str, str] = {}
    for event in read_events(journal.path):
        if event["event"] == EVENT_EXPAND:
            parent_of[str(event["node_id"])] = str(event["parent_id"])

    children: dict[str, list[str]] = {}
    for node_id, parent_id in parent_of.items():
        children.setdefault(parent_id, []).append(node_id)

    reachable: set[str] = set()
    stack = ["root"]
    while stack:
        current = stack.pop()
        if current in reachable:
            continue
        reachable.add(current)
        stack.extend(children.get(current, ()))

    orphans = set(parent_of) - reachable
    assert not orphans, f"the journal records nodes no edge connects: {sorted(orphans)}"
    assert reachable == {node.node_id for node in result.nodes}


# ---- the property that matters ---------------------------------------------


def test_journalling_does_not_change_the_search(tmp_path: Path) -> None:
    """Same seed, two runs, one journalled: the tree must come out the same.

    This is the test the whole journal rests on.  If recording perturbed the
    search -- by consuming randomness, or by touching a node on the way past --
    every tree produced with a journal would be a tree nobody ran, and the
    difference would be invisible until a run stopped reproducing.
    """

    with_dir = tmp_path / "with"
    without_dir = tmp_path / "without"
    for directory in (with_dir, without_dir):
        directory.mkdir()

    journal = EventJournal(journal_path(with_dir), run_id="search_a")
    journalled = _run(with_dir, journal=journal)
    journal.close()
    plain = _run(without_dir, journal=NullJournal())

    assert [row["node_id"] for row in journalled.trace] == [row["node_id"] for row in plain.trace]
    assert journalled.ledger.spent == plain.ledger.spent
    assert journalled.best is None and plain.best is None or (
        journalled.best is not None and plain.best is not None
        and journalled.best.node_id == plain.best.node_id
    )
    assert read_events(journal_path(with_dir)), "the journalled run recorded nothing"
    assert not journal_path(without_dir).exists()


def test_pausing_does_not_change_the_search(tmp_path: Path) -> None:
    """Holding a run is a scheduling event, not an input to the search."""

    held_dir = tmp_path / "held"
    plain_dir = tmp_path / "plain"
    for directory in (held_dir, plain_dir):
        directory.mkdir()

    journal = EventJournal(journal_path(held_dir), run_id="search_a")
    held = _run(held_dir, journal=journal, control=_PausingControl(pauses=2))
    journal.close()
    plain = _run(plain_dir, journal=NullJournal())

    assert [row["node_id"] for row in held.trace] == [row["node_id"] for row in plain.trace]
    states = [e for e in read_events(journal.path) if e["event"] == "state"]
    assert [event["state"] for event in states[:2]] == ["paused", "resumed"]


@pytest.mark.slow
def test_two_full_runs_agree_on_their_tree(tmp_path: Path) -> None:
    """The same check through the real assembly, on a synthetic cache.

    Slower than the engine-level test above because it builds the panels and the
    local evaluator, and it is the one that would catch a recorder placed on the
    wrong side of the wiring rather than merely on the wrong side of a line.
    """

    cache_root = tmp_path / "cache"
    cache = synthetic_cache(cache_root, symbols=SYMBOLS, dates=DATES, seed=11)

    sides = {}
    runs = {}
    for label, journalled in (("with", True), ("without", False)):
        directory = tmp_path / f"run_{label}"
        directory.mkdir()
        runs[label] = run_search(
            cache=cache,
            sidecar_dir=directory,
            total_credits=6,
            continue_existing=False,
            auto_wire_proposals=False,
            # The subject here is the journal, not the proposal layer.  Without
            # this the run assembles the four-agent chain with the repository's
            # own backend and blocks in a live model call (measured at 600 s, the
            # stack sitting in ``IntuitionAgent.generate``).  The declared source
            # derives its roots from the cached return panel, so both runs are
            # the same fixed tree and the comparison below is about the recorder.
            agent_chain=False,
            journal_enabled=journalled,
            seed=3,
        )
        sides[label] = _payload_without_run_id(sidecar_path(directory))

    assert runs["with"].agent_chain is None, "this run must not have consulted a model"
    assert sides["with"] == sides["without"]

    with_events = read_events(journal_path(tmp_path / "run_with"))
    assert with_events[0]["event"] == EVENT_RUN_START
    assert with_events[-1]["event"] == EVENT_RUN_END
    assert with_events[-1]["nodes"] == len(load_state(sidecar_path(tmp_path / "run_with")).nodes)
