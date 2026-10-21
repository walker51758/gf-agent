"""Tests for pause / resume / stop over the control file.

The control channel is the one path by which something outside the search can
change when the search ends, which makes it worth testing the ways it can go
wrong: a file that cannot be parsed, a state nobody recognises, a pause that
never lifts, and a stop that leaves half a tree behind.  Each of those has an
answer here, and the answer is always the conservative one -- a control channel
that cannot be understood must never be able to stop or wedge a running search.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant.strategy.search.control import (
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOP,
    ControlChannel,
    NullControl,
    control_path,
    read_control_state,
    write_control_state,
)
from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_STATE,
    EventJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import run_search
from rdagent.scenarios.gf_quant.strategy.search.sidecar import load_state, sidecar_path
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node

import pandas as pd

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))


class _SlowEvaluator:
    """Takes long enough for a control file to be written against it."""

    def __init__(self, delay: float = 0.03) -> None:
        self.delay = delay

    def __call__(self, candidate):
        time.sleep(self.delay)
        return SearchEvaluation(
            own_q=0.2,
            measurement_valid=True,
            gate_passed=True,
            gate_failures=(),
            metrics={"excess_annualized_return": 0.2, "observations": 400, "avg_holdings": 8.0},
        )


class _OfferProposals:
    """Two seeds, and every leaf is offered two more factors."""

    NAMES = ("alpha", "beta", "gamma", "delta")

    @staticmethod
    def _specs():
        from rdagent.scenarios.gf_quant.strategy.candidate import (
            CompositionSpec,
            GatingSpec,
            SignalSpec,
        )

        return SignalSpec(), GatingSpec(), CompositionSpec(top_n=8)

    def seed_roots(self, count):
        signal, gating, composition = self._specs()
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
            for name in self.NAMES[:2]
        ]

    def expand(self, node, k):
        signal, gating, composition = self._specs()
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


# ---- reading the file ------------------------------------------------------


def test_no_control_file_means_running(tmp_path: Path) -> None:
    """The overwhelmingly common case: nobody is asking for anything."""

    assert read_control_state(control_path(tmp_path)) == STATE_RUNNING


def test_unreadable_control_file_means_running(tmp_path: Path) -> None:
    """A file this process cannot understand must never wedge a search."""

    target = control_path(tmp_path)
    target.write_text("this is not json", encoding="utf-8")
    assert read_control_state(target) == STATE_RUNNING

    target.write_text(json.dumps({"state": "detonate"}), encoding="utf-8")
    assert read_control_state(target) == STATE_RUNNING


def test_the_channel_reads_what_the_file_says(tmp_path: Path) -> None:
    target = control_path(tmp_path)
    channel = ControlChannel(target)
    assert not channel.should_pause() and not channel.should_stop()

    write_control_state(target, STATE_PAUSED)
    assert channel.should_pause() and not channel.should_stop()

    write_control_state(target, STATE_STOP)
    assert channel.should_stop() and not channel.should_pause()


def test_writing_a_state_is_validated_and_atomic(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="control state must be one of"):
        write_control_state(control_path(tmp_path), "detonate")

    target = control_path(tmp_path)
    write_control_state(target, STATE_PAUSED)
    # A reader polling in a tight loop must never catch a half-written object,
    # and the temporary must not be left lying beside it.
    assert json.loads(target.read_text(encoding="utf-8"))["state"] == STATE_PAUSED
    assert list(tmp_path.glob("*.tmp")) == []


def test_writing_the_same_state_twice_is_harmless(tmp_path: Path) -> None:
    """Desired state, not a command queue: this is what makes it race-free."""

    target = control_path(tmp_path)
    write_control_state(target, STATE_PAUSED)
    write_control_state(target, STATE_PAUSED)
    assert ControlChannel(target).should_pause()


def test_waiting_lifts_when_the_file_changes(tmp_path: Path) -> None:
    target = control_path(tmp_path)
    write_control_state(target, STATE_PAUSED)

    slept: list[float] = []

    def _release_after_three_polls(_seconds: float) -> None:
        slept.append(1.0)
        if len(slept) == 3:
            write_control_state(target, STATE_RUNNING)

    channel = ControlChannel(target, poll_seconds=0.0, sleeper=_release_after_three_polls)
    assert channel.wait_while_paused() == STATE_RUNNING
    assert len(slept) == 3


def test_a_stop_releases_a_waiting_pause(tmp_path: Path) -> None:
    """Stopping a held run must not require resuming it first."""

    target = control_path(tmp_path)
    write_control_state(target, STATE_PAUSED)

    def _stop_on_first_poll(_seconds: float) -> None:
        write_control_state(target, STATE_STOP)

    channel = ControlChannel(target, poll_seconds=0.0, sleeper=_stop_on_first_poll)
    assert channel.wait_while_paused() == STATE_STOP
    assert channel.should_stop()


def test_the_null_control_never_intercepts() -> None:
    channel = NullControl()
    assert channel.desired_state() == STATE_RUNNING
    assert not channel.should_pause() and not channel.should_stop()
    assert channel.wait_while_paused() == STATE_RUNNING


# ---- the engine's gate -----------------------------------------------------


def test_stop_before_the_first_iteration_ends_the_run_immediately(tmp_path: Path) -> None:
    """Stopping a run that has not started must still be a clean run."""

    write_control_state(control_path(tmp_path), STATE_STOP)
    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    engine = SearchEngine(
        evaluate=_SlowEvaluator(),
        proposals=_OfferProposals(),
        total_credits=12,
        journal=journal,
        control=ControlChannel(control_path(tmp_path)),
    )
    result = engine.run(root_node())
    journal.close()

    assert result.stopped is True
    assert result.ledger.spent == 0
    assert result.evaluations == 0
    states = [e["state"] for e in read_events(journal.path) if e["event"] == EVENT_STATE]
    assert "stopped" in states


def test_pause_holds_the_run_and_resume_lets_it_finish(tmp_path: Path) -> None:
    """The whole control contract, synchronised on the journal rather than sleeps.

    The pause is requested *before* the run starts, so the gate is certain to meet
    it at the first iteration and the test cannot race a fast run to the finish
    line.  Everything after that is waited on by journal event: a bare sleep
    would pass on a fast machine and fail on a slow one, and would pass even if
    the gate were never reached at all.
    """

    target = control_path(tmp_path)
    write_control_state(target, STATE_PAUSED)

    journal = EventJournal(journal_path(tmp_path), run_id="search_a")
    outcome: dict[str, object] = {}

    def _run() -> None:
        engine = SearchEngine(
            evaluate=_SlowEvaluator(delay=0.02),
            proposals=_OfferProposals(),
            total_credits=40,
            journal=journal,
            control=ControlChannel(target, poll_seconds=0.01),
        )
        outcome["result"] = engine.run(root_node())

    worker = threading.Thread(target=_run)
    worker.start()
    try:
        paused_seq = _await_state(journal.path, "paused")

        # Held: the gate is at the top of an iteration, so nothing can be
        # evaluated while it says paused.  Counting twice around a pause proves
        # the run is actually stopped rather than merely slow.
        before = _count_after(journal.path, EVENT_EVALUATE, paused_seq)
        time.sleep(0.3)
        assert _count_after(journal.path, EVENT_EVALUATE, paused_seq) == before, (
            "the run kept spending credits while paused"
        )

        write_control_state(target, STATE_RUNNING)
        resumed_seq = _await_state(journal.path, "resumed")

        # Resumed means working again, and "working" has to be observed as an
        # evaluation rather than inferred from the state line -- a gate that
        # recorded "resumed" and then wedged would sail past an is_alive check.
        _await_count(journal.path, EVENT_EVALUATE, resumed_seq, at_least=1)
        assert worker.is_alive(), "the run finished before the stop request could land"

        write_control_state(target, STATE_STOP)
        worker.join(timeout=30)
        assert not worker.is_alive(), "the run did not stop when asked to"
    finally:
        worker.join(timeout=30)
        journal.close()

    result = outcome["result"]
    assert result.stopped is True
    states = [e["state"] for e in read_events(journal.path) if e["event"] == EVENT_STATE]
    assert states[:2] == ["paused", "resumed"]
    assert "stopped" in states


def _await_state(path: Path, wanted: str, *, timeout: float = 30.0) -> int:
    """Block until the journal records ``state: <wanted>``; return its seq.

    Polled rather than awaited through a pipe because the journal is the
    contract: if a control transition ever stops being recorded, this fails
    instead of hanging.
    """

    deadline = time.time() + timeout
    while time.time() < deadline:
        for event in read_events(path):
            if event.get("event") == EVENT_STATE and event.get("state") == wanted:
                return int(event["seq"])
        time.sleep(0.01)
    raise AssertionError(f"the journal never recorded state={wanted!r}")


def _count_after(path: Path, kind: str, seq: int) -> int:
    return sum(
        1
        for event in read_events(path)
        if event.get("event") == kind and int(event.get("seq", 0)) > seq
    )


def _await_count(path: Path, kind: str, seq: int, *, at_least: int, timeout: float = 30.0) -> int:
    """Block until ``at_least`` events of ``kind`` have landed after ``seq``.

    The counterpart to ``_count_after`` for the cases where the run is supposed to
    make progress: counting twice proves it stopped, waiting for a floor proves it
    started again, and neither depends on how fast the machine is.
    """

    deadline = time.time() + timeout
    while True:
        seen = _count_after(path, kind, seq)
        if seen >= at_least:
            return seen
        if time.time() >= deadline:
            raise AssertionError(
                f"only {seen} {kind!r} event(s) after seq {seq}, wanted {at_least}"
            )
        time.sleep(0.01)


def test_one_runs_control_file_cannot_reach_another(tmp_path: Path) -> None:
    """The file lives in the run's own directory, so runs cannot steer each other."""

    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    write_control_state(control_path(first), STATE_STOP)

    assert ControlChannel(control_path(second)).should_stop() is False
    assert ControlChannel(control_path(first)).should_stop() is True


# ---- end to end ------------------------------------------------------------


def test_a_stopped_run_leaves_a_loadable_tree(tmp_path: Path) -> None:
    """Stopping early is a short run, not a broken one: it must still persist."""

    cache = synthetic_cache(
        tmp_path / "cache", symbols=SYMBOLS, dates=pd.bdate_range("2023-01-02", "2024-12-31"), seed=11
    )
    sidecar_dir = tmp_path / "sidecar"
    sidecar_dir.mkdir()
    write_control_state(control_path(sidecar_dir), STATE_STOP)

    run = run_search(
        cache=cache,
        sidecar_dir=sidecar_dir,
        total_credits=4,
        continue_existing=False,
        auto_wire_proposals=False,
        # This test is about the control file, not about the proposal layer.
        # Without this the run assembles the four-agent chain with the
        # repository's own backend and blocks inside a live model call: measured
        # at 600 s with the stack in ``IntuitionAgent.generate`` before this was
        # pinned down.  The declared source builds its roots from the cached
        # return panel, so the tree is a fixed fixture and the assertions below
        # describe the loop's behaviour rather than a model's output.
        agent_chain=False,
        seed=5,
    )

    assert run.agent_chain is None, "this run must not have consulted a model"
    assert run.stopped is True
    assert run.result.ledger.spent == 0
    state = load_state(sidecar_path(sidecar_dir))
    assert state is not None and state.nodes, "a stopped run still writes its tree"
    end = [e for e in read_events(journal_path(sidecar_dir)) if e["event"] == "run_end"]
    assert end and end[-1]["stopped"] is True
    assert end[-1]["nodes"] == len(state.nodes)
