"""Mid-run checkpoints: the tree an interrupted search leaves behind.

The failure this guards against happened on a 72-credit run that was killed at
58/72: the only ``write_state`` sat after ``engine.run`` returned, so the
interrupt left no sidecar at all and 58 credits of tree were lost.  A sidecar
written *during* the loop fixes that only if the file it leaves is one that
``continue_existing`` can read back, and the property that makes it trustworthy
is the one that is easiest to break: the count of completed runs.

Two things are therefore pinned here, and neither is "a file exists":

* the checkpoint's ``runs_completed`` is the number of runs that have
  *finished*, so an interrupted run does not get counted as one;
* its ``credits_spent_total`` is the previous runs' total plus what this run had
  spent at that moment, and a resume adds to that figure rather than restarting
  from zero.

The third is a consequence rather than a rule: a checkpoint taken inside the
loop must not change where the loop goes, so a checkpointed run and an
uncheckpointed run, from the same seed and the same cache, must leave the same
tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_RUN_END,
    EVENT_STATE,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import run_search
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    load_state,
    previous_sidecar_path,
    sidecar_path,
)

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))

# Long enough to warm every declared factor's rolling window and to clear the
# observation floor the acceptance gate applies, so the runs below fail or pass
# on the search's own accounting rather than on the fixture being too short.
DATES = pd.bdate_range("2020-01-02", "2024-12-30")

# The default evaluation window, stated rather than defaulted: an assertion
# about "the same tree" is only meaningful at a fixed window.
WINDOW = ("2020-01-01", "2024-12-31")

# Where the fake power cut falls.  The declared source seeds five roots and each
# expansion offers three candidates, so the first credits land as 1, 2, 3, 4, 5
# (the seeds) and then 6, 7, 8 (the first expansion).  Tripping on the seventh
# call lands the last checkpoint on 6: above the seed block and mid-batch, which
# is the shape a real interrupt has.
INTERRUPT_AT = 7


@pytest.fixture(scope="module")
def search_cache(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("checkpoint_cache")
    return synthetic_cache(root, symbols=SYMBOLS, dates=DATES, seed=23)


def _run(cache, directory: Path, **kwargs):
    """One ``run_search`` on the shared cache, with the model chain switched off.

    ``agent_chain=False`` selects the declared source, which is a fixed function
    of the cached panels: without it the run assembles the four-agent chain
    against the repository's own backend and blocks in a live model call.
    """

    directory.mkdir(parents=True, exist_ok=True)
    return run_search(
        cache=cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=False,
        **kwargs,
    )


def _payload(directory: Path) -> dict:
    """The sidecar's own JSON, minus the run id, for field-by-field comparison.

    ``run_id`` is minted per invocation (twice per invocation, in fact) and is
    not part of what the tree says, so two runs that should agree are compared
    through this rather than through the file bytes.
    """

    raw = json.loads(sidecar_path(directory).read_text(encoding="utf-8"))
    raw.pop("run_id", None)
    return raw


def test_an_interrupted_run_leaves_a_continuable_tree(
    search_cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The power cut: the run dies mid-flight, and what is on disk is usable."""

    directory = tmp_path / "interrupted"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate
    calls = {"n": 0}

    def tripping(self, node):
        calls["n"] += 1
        if calls["n"] == INTERRUPT_AT:
            raise KeyboardInterrupt("simulated power cut")
        return original(self, node)

    monkeypatch.setattr(engine_module.SearchEngine, "simulate", tripping)

    with pytest.raises(KeyboardInterrupt):
        _run(search_cache, directory, total_credits=12, checkpoint_every=4, seed=7)

    # Six credits were booked before the seventh call died.  The first four are
    # one full stride; the next checkpoint is only due at 8, which the run never
    # reached -- so the file on disk describes exactly the first stride.
    target = sidecar_path(directory)
    assert target.exists(), "an interrupted run with checkpoints must leave a sidecar"
    state = load_state(target)
    assert state is not None

    assert state.credits_spent_total == 4, (
        "the checkpoint records the credits spent as of its own stride boundary; "
        f"got {state.credits_spent_total}"
    )
    # Node count is *not* credits + 1: expansion materialises a whole batch of
    # children before the first of them is paid for, so a checkpoint taken at 4
    # credits already holds the children the 4th credit's batch created.  What
    # has to hold is that the tree is at least root + one node per booked credit.
    assert len(state.nodes) >= state.credits_spent_total + 1, (
        f"{len(state.nodes)} nodes cannot cover {state.credits_spent_total} booked credits"
    )
    assert all(node.evaluated for node in state.nodes.values() if node.credits_charged > 0), (
        "a node that was charged must carry its outcome in the checkpoint"
    )
    # The contract clause: a checkpoint describes a run that has not finished.
    assert state.runs_completed == 0, "an interrupted run must not be counted as completed"

    # The tree has to be self-consistent for a resume to walk it at all: the
    # root names its children by id, and every id must resolve.
    root = state.nodes[state.root_id]
    assert root.children, "the checkpoint's root must carry the nodes it was seeded with"
    for child_id in root.children.values():
        assert child_id in state.nodes, f"root names {child_id}, which the sidecar does not hold"

    # No temporary file survives the atomic replace, on the interrupt path too.
    assert list(directory.glob("*.tmp")) == [], "a checkpoint must not leave temporary residue"


def test_a_checkpointed_resume_continues_and_accumulates(search_cache, tmp_path: Path) -> None:
    """Interrupt, resume, and the second run adds to the first rather than replacing it."""

    directory = tmp_path / "resumed"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate
    calls = {"n": 0}

    def tripping(self, node):
        calls["n"] += 1
        if calls["n"] == INTERRUPT_AT:
            raise KeyboardInterrupt("simulated power cut")
        return original(self, node)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_module.SearchEngine, "simulate", tripping)
        with pytest.raises(KeyboardInterrupt):
            _run(search_cache, directory, total_credits=12, checkpoint_every=2, seed=11)

    before = load_state(sidecar_path(directory))
    assert before is not None
    assert before.runs_completed == 0
    inherited_credits = before.credits_spent_total
    inherited_nodes = len(before.nodes)
    assert inherited_credits == 6, f"checkpoint_every=2 lands on 6 before the cut, got {inherited_credits}"

    # The clause this test exists for, asserted on the checkpoint *itself*: the
    # file an interrupted run leaves carries the credits already spent.  The
    # assertion after the resume cannot cover this, because the resumed run's own
    # spend is added to whatever the checkpoint happened to hold -- so a
    # checkpoint that dropped the figure would still be caught only if it is read
    # here.  (A mutation that makes the checkpoint write only its own run's spend
    # leaves this test green through the resume; this line is what makes it red.)
    assert inherited_credits > 0, (
        "the interrupted checkpoint must carry the credits spent so far, not zero; "
        "a resume from zero silently forgets everything the killed run paid for"
    )

    # The continuation: same directory, an existing sidecar, a fresh budget.
    run = run_search(
        cache=search_cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        total_credits=1,
        continue_existing=True,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=False,
        checkpoint_every=0,
        seed=11,
    )
    assert "continued sidecar" in " ".join(run.warnings), f"the run did not continue: {run.warnings}"

    after = load_state(sidecar_path(directory))
    assert after is not None
    # The tree kept everything the interrupted run had built...
    assert inherited_nodes <= len(after.nodes), "a resume must not discard the nodes it inherited"
    for node_id in before.nodes:
        assert node_id in after.nodes, f"node {node_id} was in the checkpoint and is gone after the resume"
    # ...and grew past it by the new run's own spend.
    assert len(after.nodes) > inherited_nodes, "the resumed run evaluated nothing new"
    # The credit figure accumulates on the inherited value rather than restarting.
    assert after.credits_spent_total == inherited_credits + run.result.ledger.spent, (
        f"resume should add {run.result.ledger.spent} to {inherited_credits}, "
        f"got {after.credits_spent_total}"
    )
    assert after.credits_spent_total > inherited_credits, "the resumed run spent nothing"
    # And this is the write that counts the run.
    assert after.runs_completed == before.runs_completed + 1, (
        f"a finished continuation is run {before.runs_completed + 1}, "
        f"got {after.runs_completed}"
    )


def test_checkpoint_every_one_records_each_evaluation(search_cache, tmp_path: Path) -> None:
    """Step 1: the file on disk counts evaluations, it does not round to a stride.

    At ``checkpoint_every=1`` every booked credit writes, so the last checkpoint
    before a crash describes exactly the evaluations that completed.  That makes
    the credit figure readable as a count rather than as "whatever the last
    multiple of N was", and it is the configuration in which an implementation
    that recorded only its own run's spend would be furthest from the truth: the
    step-2 case happens to land on the boundary either way, this one does not.
    """

    directory = tmp_path / "every_one"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate
    seen: dict[str, int | None] = {"calls": 0, "spent_at_cut": None}

    def tripping(self, node):
        seen["calls"] = int(seen["calls"] or 0) + 1
        if seen["calls"] == INTERRUPT_AT:
            # Read the ledger at the moment of the cut, so the expected figure
            # comes from the run rather than from a number written into the test.
            seen["spent_at_cut"] = self.ledger.spent
            raise KeyboardInterrupt("simulated power cut")
        return original(self, node)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_module.SearchEngine, "simulate", tripping)
        with pytest.raises(KeyboardInterrupt):
            _run(search_cache, directory, total_credits=12, checkpoint_every=1, seed=13)

    evaluated_at_cut = INTERRUPT_AT - 1
    assert seen["spent_at_cut"] == evaluated_at_cut, (
        "each evaluation spends one credit on this fixture, so the cut should "
        f"follow {evaluated_at_cut} booked credits; the ledger said {seen['spent_at_cut']}"
    )

    state = load_state(sidecar_path(directory))
    assert state is not None
    # Read before any resume can repair it.  A resume adds the new run's spend to
    # whatever the checkpoint held, so a checkpoint that lost the figure would
    # still produce a correct-looking total afterwards -- only this moment
    # distinguishes "it recorded 6" from "it recorded 0 and 6 arrived later".
    assert state.credits_spent_total > 0, (
        "the checkpoint must carry the credits already spent, not zero"
    )
    assert state.credits_spent_total == evaluated_at_cut, (
        f"with step 1 the checkpoint should hold the {evaluated_at_cut} evaluations "
        f"the cut followed, holds {state.credits_spent_total}"
    )
    assert state.runs_completed == 0, "an interrupted run is not a completed run"
    inherited_credits = state.credits_spent_total

    run = run_search(
        cache=search_cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        total_credits=1,
        continue_existing=True,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=False,
        checkpoint_every=0,
        seed=13,
    )
    after = load_state(sidecar_path(directory))
    assert after is not None
    assert after.credits_spent_total == inherited_credits + run.result.ledger.spent, (
        f"resume should add {run.result.ledger.spent} to {inherited_credits}, "
        f"got {after.credits_spent_total}"
    )
    assert after.credits_spent_total > inherited_credits
    assert after.runs_completed == 1


def _cut_at(original, limit: int, observed: dict[str, int]):
    """A ``simulate`` that raises on the ``limit``-th call, noting the ledger.

    The ledger is read *at* the cut rather than derived from the call count, so
    the expected credit figure comes from the run instead of from arithmetic the
    test and the engine would have to agree on separately.
    """

    seen = {"calls": 0}

    def patched(self, node):
        seen["calls"] += 1
        if seen["calls"] == limit:
            observed["spent"] = self.ledger.spent
            raise KeyboardInterrupt("simulated power cut")
        return original(self, node)

    return patched


def test_a_checkpoint_from_a_continuing_run_carries_the_inherited_total(
    search_cache, tmp_path: Path
) -> None:
    """The one place the inherited total is observable: a resumed run's checkpoint.

    A first run cannot show it.  Its inherited total is zero, so "previous plus
    spent" and "spent" are the same number, and any implementation that dropped
    the inherited term would look correct.  Cutting the *second* run before its
    own final write is what leaves the difference on disk: the final write
    recomputes the total from the loaded state and would repair the figure, so a
    resume-only assertion cannot see the defect either.

    Two cuts, two resumes, and a third run that finishes: the file after the
    second cut must hold "what the first run left" plus "what the second spent",
    and the finish must add exactly one run.
    """

    directory = tmp_path / "second_cut"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate

    first: dict[str, int] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_module.SearchEngine, "simulate", _cut_at(original, INTERRUPT_AT, first))
        with pytest.raises(KeyboardInterrupt):
            _run(search_cache, directory, total_credits=12, checkpoint_every=1, seed=19)

    inherited_state = load_state(sidecar_path(directory))
    assert inherited_state is not None
    inherited = inherited_state.credits_spent_total
    assert inherited == INTERRUPT_AT - 1, (
        f"the first cut follows {INTERRUPT_AT - 1} booked credits, the file says {inherited}"
    )
    assert inherited_state.runs_completed == 0

    # Resume, and cut the continuing run before it can write its final total.
    second: dict[str, int] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_module.SearchEngine, "simulate", _cut_at(original, 3, second))
        with pytest.raises(KeyboardInterrupt):
            run_search(
                cache=search_cache,
                sidecar_dir=directory,
                evaluation_start=WINDOW[0],
                evaluation_end=WINDOW[1],
                total_credits=12,
                continue_existing=True,
                auto_wire_proposals=False,
                agent_chain=False,
                journal_enabled=False,
                checkpoint_every=1,
                seed=19,
            )

    continued_spent = second["spent"]
    assert continued_spent == 2, f"the second cut follows 2 booked credits, saw {continued_spent}"

    state = load_state(sidecar_path(directory))
    assert state is not None
    assert state.credits_spent_total == inherited + continued_spent, (
        f"the checkpoint should hold {inherited} + {continued_spent} = "
        f"{inherited + continued_spent}, holds {state.credits_spent_total}"
    )
    # The mutation guard.  An implementation that leaves ``previous_credits`` out
    # of the sum writes exactly ``continued_spent`` here; the equality above then
    # fails too, but this states which way it failed.
    assert state.credits_spent_total != continued_spent, (
        f"the checkpoint kept only the continuing run's {continued_spent} credits "
        f"and dropped the {inherited} it inherited"
    )
    assert state.runs_completed == 0, "two interrupted runs are still no completed run"

    # The third run is allowed to finish on a one-credit budget.
    run = run_search(
        cache=search_cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        total_credits=1,
        continue_existing=True,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=False,
        checkpoint_every=0,
        seed=19,
    )
    final = load_state(sidecar_path(directory))
    assert final is not None
    assert final.credits_spent_total == inherited + continued_spent + run.result.ledger.spent, (
        f"the finish should add {run.result.ledger.spent} to "
        f"{inherited + continued_spent}, got {final.credits_spent_total}"
    )
    assert final.runs_completed == 1, (
        f"one run finished after two interruptions, the file says {final.runs_completed}"
    )


def test_checkpoints_do_not_change_the_tree(search_cache, tmp_path: Path) -> None:
    """Same seed, same cache, one run with checkpoints and one without."""
    with_checkpoints = tmp_path / "with"
    without = tmp_path / "without"

    checkpointed = _run(search_cache, with_checkpoints, total_credits=8, checkpoint_every=2, seed=3)
    plain = _run(search_cache, without, total_credits=8, checkpoint_every=0, seed=3)

    # The run itself must be identical: same route, same spend, same winner.
    assert checkpointed.result.ledger.spent == plain.result.ledger.spent
    assert checkpointed.exit_reason == plain.exit_reason
    assert [row["node_id"] for row in checkpointed.result.trace] == [
        row["node_id"] for row in plain.result.trace
    ]
    assert checkpointed.result.best is not None and plain.result.best is not None
    assert checkpointed.result.best.node_id == plain.result.best.node_id

    # ...and so must the file, field by field.
    left, right = _payload(with_checkpoints), _payload(without)
    assert left == right, "a checkpoint changed the final sidecar"

    # One write completed this run, whichever path got there.
    state = load_state(sidecar_path(with_checkpoints))
    assert state is not None
    assert state.runs_completed == 1
    assert state.credits_spent_total == checkpointed.result.ledger.spent


def test_checkpoint_every_zero_writes_nothing_until_the_end(
    search_cache, tmp_path: Path
) -> None:
    """Off means off: the only sidecar is the one after the loop."""

    directory = tmp_path / "off"
    directory.mkdir()
    run = _run(search_cache, directory, total_credits=6, checkpoint_every=0, seed=5)

    assert run.result.ledger.spent > 0
    state = load_state(sidecar_path(directory))
    assert state is not None
    # Nothing was written mid-run, so the only write carries the completed count.
    assert state.runs_completed == 1
    assert state.credits_spent_total == run.result.ledger.spent


def test_a_run_with_checkpoints_off_leaves_no_sidecar_when_interrupted(
    search_cache, tmp_path: Path
) -> None:
    """The other half of "off": a run killed before its final write leaves nothing.

    The test above reads the *final* file, which an implementation that also
    checkpointed mid-run would still produce -- it would simply have written
    more often.  The property only becomes observable when the loop never
    returns: with ``checkpoint_every=0`` the single write sits after
    ``engine.run``, so an interrupt before that point must leave the path empty.
    """

    directory = tmp_path / "off_interrupted"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate
    calls = {"n": 0}

    def tripping(self, node):
        calls["n"] += 1
        if calls["n"] == INTERRUPT_AT:
            raise KeyboardInterrupt("simulated power cut")
        return original(self, node)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_module.SearchEngine, "simulate", tripping)
        with pytest.raises(KeyboardInterrupt):
            _run(search_cache, directory, total_credits=12, checkpoint_every=0, seed=7)

    assert calls["n"] == INTERRUPT_AT, "the run never reached the cut, so nothing was proven"
    assert not sidecar_path(directory).exists(), (
        "checkpoint_every=0 promises no write before the final one; an interrupted "
        "run left a sidecar behind"
    )
    # No parked copy either: parking is part of the checkpoint path, which is off.
    assert not previous_sidecar_path(sidecar_path(directory)).exists()
    assert list(directory.glob("*.tmp")) == [], "an interrupted run left temporary residue"


def test_the_final_write_guard_rejects_a_file_from_another_run(
    search_cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clause the count alone cannot cover: the file belongs to this run.

    A run whose final write lost the race to another process can still show the
    expected ``runs_completed`` -- the other writer increments it the same way --
    so the count clause passes while the tree on disk is somebody else's.  This
    simulates exactly that: the write lands, with a foreign ``run_id`` and the
    correct count.  The count-only guard would have accepted it.
    """

    directory = tmp_path / "foreign_write"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import runner as runner_module

    real_write = runner_module.write_state

    def write_from_another_run(path, **kwargs):
        kwargs["run_id"] = "search_foreign0000"
        return real_write(path, **kwargs)

    monkeypatch.setattr(runner_module, "write_state", write_from_another_run)

    with pytest.raises(RuntimeError, match="run_id"):
        _run(search_cache, directory, total_credits=1, checkpoint_every=0, seed=31)


def test_a_fresh_tree_parks_the_previous_sidecar_before_it_checkpoints(
    search_cache, tmp_path: Path
) -> None:
    """A fresh tree replaces the old one; it must not lose it first.

    Without a checkpoint the old sidecar survived until the end of the new run,
    so an interrupted fresh run left the old tree intact.  With checkpoints the
    replacement happens mid-run, which is why the old file is parked once, before
    the first checkpoint, under one fixed name rather than a timestamped stack.
    """

    directory = tmp_path / "fresh"
    directory.mkdir()

    # A small finished run, so there is a tree worth parking.
    _run(search_cache, directory, total_credits=2, checkpoint_every=0, seed=29)
    before = load_state(sidecar_path(directory))
    assert before is not None and before.runs_completed == 1
    assert before.credits_spent_total > 0

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate
    observed: dict[str, int] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            engine_module.SearchEngine, "simulate", _cut_at(original, INTERRUPT_AT, observed)
        )
        with pytest.raises(KeyboardInterrupt):
            # `_run` is continue_existing=False: this is the --fresh-tree case.
            _run(search_cache, directory, total_credits=12, checkpoint_every=1, seed=29)

    parked_path = previous_sidecar_path(sidecar_path(directory))
    assert parked_path.exists(), "a fresh tree did not park the sidecar it replaced"
    parked = load_state(parked_path)
    assert parked is not None, "the parked file must be readable by continue_existing"
    assert parked.runs_completed == before.runs_completed, (
        f"parked file should hold the old run count {before.runs_completed}, "
        f"holds {parked.runs_completed}"
    )
    assert parked.credits_spent_total == before.credits_spent_total
    assert len(parked.nodes) == len(before.nodes)

    # One file, not a stack: the operator finds the handover where it is expected.
    assert [item.name for item in directory.glob("*.prev")] == [parked_path.name]

    # And the live path now holds the new, unfinished tree.
    live = load_state(sidecar_path(directory))
    assert live is not None
    assert live.runs_completed == 0
    assert live.credits_spent_total == observed["spent"]


def test_the_journal_says_whether_checkpointing_is_on(search_cache, tmp_path: Path) -> None:
    """The cadence reaches the journal, so a reader can tell it from the file alone."""

    directory = tmp_path / "journalled"
    directory.mkdir()
    run_search(
        cache=search_cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        total_credits=3,
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=True,
        checkpoint_every=2,
        seed=2,
    )

    events = read_events(journal_path(directory))
    announced = [event for event in events if event["event"] == EVENT_STATE and event.get("state") == "checkpoint"]
    assert announced, "the run did not record its checkpoint cadence"
    assert announced[0]["every"] == 2 and announced[0]["enabled"] is True
    end = [event for event in events if event["event"] == EVENT_RUN_END]
    assert end and end[-1]["checkpoints_written"] >= 1
