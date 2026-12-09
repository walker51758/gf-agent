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
import os
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search import sidecar as sidecar_module
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_RUN_END,
    EVENT_SELECT,
    EVENT_SKIP,
    EVENT_STATE,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import run_search
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    REPLACE_ATTEMPTS,
    SIDECAR_FILENAME,
    load_state,
    previous_sidecar_path,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import root_node

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))

#: The real replace, captured before any test replaces it with a lock.
_REAL_REPLACE = os.replace


class _LockedSidecar:
    """``os.replace`` with the sidecar's destination locked, deterministically.

    Windows refuses to replace a file that something else holds open, and the
    refusal arrives as PermissionError.  The lock here is that same refusal
    made deterministic: the first ``failures`` attempts at replacing the
    sidecar raise, and after that the real call goes through.  Anything else
    -- the run's parking rename, for one -- is left alone.

    ``only_runs_completed`` narrows the lock to the save that carries a given
    count of finished runs: a mid-run checkpoint writes zero and the write
    that finishes the run writes one, so the lock can be aimed at one of them
    and not the other.
    """

    def __init__(
        self,
        *,
        failures: int = 1,
        always: bool = False,
        only_runs_completed: int | None = None,
    ) -> None:
        self.failures = int(failures)
        self.always = bool(always)
        self.only_runs_completed = only_runs_completed
        self.attempts = 0
        self.refusals = 0
        # The payload of every save that landed, in the order they landed.
        self.saved: list[dict] = []
        # How many attempts in a row have been refused.  It resets when a save
        # gets through, so the next save is locked again.
        self._consecutive = 0

    def __call__(self, source, target) -> None:
        self.attempts += 1
        if Path(target).name != SIDECAR_FILENAME:
            _REAL_REPLACE(source, target)
            return
        with open(source, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        candidate = self.only_runs_completed is None or int(
            payload.get("runs_completed", -1)
        ) == self.only_runs_completed
        if candidate and (self.always or self._consecutive < self.failures):
            self._consecutive += 1
            self.refusals += 1
            raise PermissionError(
                13,
                "The process cannot access the file because it is being used by another process",
            )
        # The retry of the save that was just refused goes through, and the
        # next save is locked again.
        self._consecutive = 0
        _REAL_REPLACE(source, target)
        self.saved.append(payload)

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

    ``run_id`` is minted per invocation and is not part of what the tree says,
    so two runs that should agree are compared through this rather than through
    the file bytes.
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
    # ...and the resumed run measured something.  The tree does not have to
    # grow: the credit can go to finishing the child the interrupted run left
    # waiting, and that child is a node the tree already holds.
    assert run.result.trace, "the resumed run evaluated nothing"
    assert len(after.nodes) >= inherited_nodes, "the resume discarded nodes it inherited"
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


# ---- the period a tree was measured on --------------------------------------


def _continue(cache, directory: Path, **kwargs):
    """A continuation of an existing tree, with the model chain switched off.

    The same settings as :func:`_run` except that this one picks up the tree
    that is already on disk.
    """

    options = dict(
        cache=cache,
        sidecar_dir=directory,
        total_credits=1,
        continue_existing=True,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=False,
        checkpoint_every=1,
        seed=17,
    )
    options.update(kwargs)
    return run_search(**options)


def _legacy_sidecar() -> dict:
    """A version-1 file: the shape that predates the evaluation block.

    It names no period at all, and it holds one measured node, so it is
    exactly the file the window guard has to refuse.
    """

    return {
        "version": 1,
        "run_id": "old_run",
        "root_id": "root",
        "runs_completed": 1,
        "credits_spent_total": 24,
        "nodes": [
            {
                "node_id": "root",
                "parent": None,
                "path": [],
                "depth": 0,
                "factor_names": [],
                "config_hash": "r" * 64,
                "signal": {},
                "gating": None,
                "composition": {"top_n": 8},
                "visits": 2,
                "q_sum": 0.0,
                "q_sq_sum": 0.0,
                "q_valid": 0,
                "gate_passed": False,
                "gate_failures": [],
                "evaluated": False,
                "children": {},
                "child_labels": {},
            },
            {
                "node_id": "n0001",
                "parent": "root",
                "path": ["add_factor:a"],
                "depth": 1,
                "factor_names": ["a"],
                "config_hash": "h" * 64,
                "signal": {},
                "gating": None,
                "composition": {"top_n": 8},
                "visits": 1,
                "q_sum": 0.045,
                "q_sq_sum": 0.002025,
                "q_valid": 1,
                "gate_passed": True,
                "gate_failures": [],
                "evaluated": True,
                "children": {},
                "child_labels": {},
            },
        ],
    }


def test_a_tree_measured_on_another_period_is_refused(
    search_cache, tmp_path: Path
) -> None:
    """Two periods in one file would leave every Q describing an unnamed stretch of time."""

    directory = tmp_path / "window"
    directory.mkdir()
    _run(search_cache, directory, total_credits=3, checkpoint_every=1, seed=41)

    target = sidecar_path(directory)
    before = target.read_bytes()

    with pytest.raises(ValueError) as caught:
        _continue(
            search_cache,
            directory,
            evaluation_start="2021-01-04",
            evaluation_end="2021-12-31",
        )
    message = str(caught.value)
    assert "2020-01-02..2024-12-30" in message, message
    assert "2021-01-04..2021-12-31" in message, message
    assert "--fresh-tree" in message, message

    # Nothing was written: the file the run refused to continue is untouched.
    assert target.read_bytes() == before, "the refused run wrote to the file it was reading"
    assert not previous_sidecar_path(target).exists(), (
        "the refused run parked the file it was going to continue"
    )


def test_the_same_effective_period_is_continued_even_when_the_request_differs(
    search_cache, tmp_path: Path
) -> None:
    """The request is what was asked for; the effective window is what the numbers describe.

    Two runs may ask for different windows and land on the same effective one.
    The tree's numbers are about the effective window, so they are still about
    the same stretch of time and the run goes on.
    """

    directory = tmp_path / "same_window"
    directory.mkdir()
    _run(search_cache, directory, total_credits=2, checkpoint_every=1, seed=43)

    run = _continue(
        search_cache,
        directory,
        evaluation_start="2020-01-02",
        evaluation_end="2024-12-30",
        total_credits=1,
    )
    assert "continued sidecar" in " ".join(run.warnings), run.warnings
    state = load_state(sidecar_path(directory))
    assert state is not None
    assert (state.effective_evaluation_start, state.effective_evaluation_end) == (
        "2020-01-02",
        "2024-12-30",
    )


def test_a_legacy_tree_that_does_not_name_its_period_is_refused(
    search_cache, tmp_path: Path
) -> None:
    """A version-1 file holds the window that was requested, not the one that was measured.

    The requested window cannot stand in for the measured one: the cache may
    have served less than what was asked for.  So the period is unknown, and a
    file that cannot say which period it holds is not continued.
    """

    directory = tmp_path / "legacy"
    directory.mkdir()
    target = sidecar_path(directory)
    target.write_text(json.dumps(_legacy_sidecar()), encoding="utf-8")
    before = target.read_bytes()

    with pytest.raises(ValueError) as caught:
        _continue(
            search_cache,
            directory,
            evaluation_start=WINDOW[0],
            evaluation_end=WINDOW[1],
        )
    message = str(caught.value)
    assert "does not say which period" in message, message
    assert "--fresh-tree" in message, message
    assert target.read_bytes() == before, "the refused run wrote to the file it was reading"


def test_a_tree_without_measurements_is_continued_whatever_the_window(
    search_cache, tmp_path: Path
) -> None:
    """Nothing to mix, so nothing to refuse."""

    directory = tmp_path / "empty"
    directory.mkdir()
    write_state(
        sidecar_path(directory),
        run_id="empty_run",
        nodes={"root": root_node()},
        root_id="root",
        runs_completed=0,
        credits_spent_total=0,
        credit_budget=10,
    )

    run = _continue(
        search_cache,
        directory,
        evaluation_start="2021-01-04",
        evaluation_end="2021-12-31",
    )
    assert "continued sidecar" in " ".join(run.warnings), run.warnings


def test_the_default_cadence_writes_after_every_evaluation(
    search_cache, tmp_path: Path
) -> None:
    """The normal entry: no cadence asked for, one write per evaluation."""

    directory = tmp_path / "default_cadence"
    directory.mkdir()
    run = run_search(
        cache=search_cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        total_credits=6,
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=True,
        seed=29,
    )

    events = read_events(journal_path(directory))
    end = [event for event in events if event["event"] == EVENT_RUN_END]
    assert end, "the run left no end event"
    written = int(end[-1]["checkpoints_written"])
    assert written == run.result.evaluations, (
        f"the default cadence writes once per evaluation: {run.result.evaluations} "
        f"evaluations, {written} writes"
    )
    assert written > 0, "the run wrote no checkpoint at all"


def test_a_resume_from_the_middle_of_a_batch_recovers_the_child_it_left(
    search_cache, tmp_path: Path
) -> None:
    """The cut lands between two children of one batch, and the resume finishes it.

    The declared source seeds five roots and then expands one of them, so the
    seventh evaluation is the second child of that first batch.  Cutting there
    leaves a file in which one child of the batch is measured and its sibling
    is not, and the resume has to pick that sibling up rather than walk past
    it.
    """

    directory = tmp_path / "mid_batch"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module

    original = engine_module.SearchEngine.simulate
    observed: dict[str, int] = {}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            engine_module.SearchEngine, "simulate", _cut_at(original, INTERRUPT_AT, observed)
        )
        with pytest.raises(KeyboardInterrupt):
            _run(search_cache, directory, total_credits=12, checkpoint_every=1, seed=19)

    checkpointed = load_state(sidecar_path(directory))
    assert checkpointed is not None
    inherited = checkpointed.credits_spent_total
    inherited_nodes = set(checkpointed.nodes)
    measured_ids = {node.node_id for node in checkpointed.nodes.values() if node.evaluated}
    waiting = [
        node
        for node in checkpointed.nodes.values()
        if not node.evaluated and node.parent is not None
    ]
    assert measured_ids, "the cut left nothing measured"
    assert len(waiting) == 1, (
        "the cut was supposed to land inside one batch: "
        f"{len(waiting)} children were still waiting"
    )
    waiting_id = waiting[0].node_id

    # The resume: two credits, so the child it inherited is measured and the
    # walk gets one turn of its own.
    run = _continue(
        search_cache,
        directory,
        total_credits=2,
        checkpoint_every=1,
        journal_enabled=True,
        seed=19,
    )

    # The child the cut left is the first thing the resume measures.
    assert run.result.trace, "the resumed run measured nothing"
    first = run.result.trace[0]
    assert first["node_id"] == waiting_id, (
        f"the resume measured {first['node_id']} first; the child it inherited "
        f"was {waiting_id}"
    )
    assert first["recovered"] is True, "the recovered child was not marked as one"

    # What was already measured is not measured again.
    measured_again = measured_ids & {row["node_id"] for row in run.result.trace}
    assert not measured_again, (
        f"the resume re-measured nodes that were already measured: {measured_again}"
    )

    # And the recovery came before the walk: the first evaluation of the
    # resumed run precedes every fresh selection.
    events = read_events(journal_path(directory))
    resumed = [event for event in events if event.get("run_id") == run.run_id]
    evaluations = [event for event in resumed if event["event"] == EVENT_EVALUATE]
    selections = [event for event in resumed if event["event"] == EVENT_SELECT]
    assert evaluations, "the resumed run wrote no evaluation"
    assert evaluations[0]["node_id"] == waiting_id, (
        "the journal says the resumed run measured something else first"
    )
    assert selections, "the resumed run never selected a leaf, so the order says nothing"
    assert evaluations[0]["seq"] < selections[0]["seq"], (
        "the resume selected a leaf before it recovered the child it had inherited"
    )

    # The accounting still holds.
    after = load_state(sidecar_path(directory))
    assert after is not None
    assert inherited_nodes <= set(after.nodes), "the resume dropped nodes it inherited"
    assert after.credits_spent_total == inherited + run.result.ledger.spent, (
        f"the resume should add {run.result.ledger.spent} to {inherited}, "
        f"got {after.credits_spent_total}"
    )
    assert after.runs_completed == 1, "a finished continuation is one run"

    # And a second one: the same command again, still a limited budget.
    run2 = _continue(search_cache, directory, total_credits=1, checkpoint_every=1, seed=19)
    after2 = load_state(sidecar_path(directory))
    assert after2 is not None
    assert after2.credits_spent_total == after.credits_spent_total + run2.result.ledger.spent
    assert after2.runs_completed == 2, "two finished continuations are two runs"
    assert inherited_nodes <= set(after2.nodes), "the second resume dropped nodes"


def test_a_failed_evaluation_survives_the_resume(
    search_cache, tmp_path: Path
) -> None:
    """One backtest that blew up must not take the run with it, and the resume
    must not forget that it failed.

    The failure is kept on the node that ran into it, the evaluations after it
    still happen, and the resume that follows leaves the failure on record: a
    node that failed is not the same as a node that was never tried.
    """

    directory = tmp_path / "failed_eval"
    directory.mkdir()

    from rdagent.scenarios.gf_quant.strategy.search import evaluator as evaluator_module

    original = evaluator_module.LocalBacktestEvaluator.__call__
    calls = {"n": 0}

    def flaky(self, candidate):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated backtest failure")
        return original(self, candidate)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluator_module.LocalBacktestEvaluator, "__call__", flaky)
        run = run_search(
            cache=search_cache,
            sidecar_dir=directory,
            evaluation_start=WINDOW[0],
            evaluation_end=WINDOW[1],
            total_credits=6,
            continue_existing=False,
            auto_wire_proposals=False,
            agent_chain=False,
            journal_enabled=False,
            checkpoint_every=1,
            seed=23,
        )

    state = load_state(sidecar_path(directory))
    assert state is not None
    failed = [node for node in state.nodes.values() if node.error]
    assert len(failed) == 1, f"expected one failure, got {len(failed)}"
    failed_node = failed[0]
    assert "simulated backtest failure" in str(failed_node.error)
    # The run went on past the failure rather than stopping at it.
    assert run.result.ledger.spent >= 4, (
        f"the run stopped at the failure: {run.result.ledger.spent} credits"
    )
    measured = [node for node in state.nodes.values() if node.evaluated]
    assert len(measured) >= 4, (
        f"only {len(measured)} nodes were measured; the run did not go on"
    )

    # The resume: the failure is still on record, and the node that failed is
    # not quietly measured again.
    resumed = _continue(search_cache, directory, total_credits=1, checkpoint_every=1, seed=23)
    after = load_state(sidecar_path(directory))
    assert after is not None
    kept = after.nodes.get(failed_node.node_id)
    assert kept is not None, "the resume dropped the node that failed"
    assert kept.error, "the resume forgot that this node failed"
    assert failed_node.node_id not in {row["node_id"] for row in resumed.result.trace}, (
        "the resume measured the failed node again, which is a different question "
        "from the one this tree was left holding"
    )


# ---- a destination that is locked --------------------------------------------


def test_a_locked_destination_is_retried_and_the_save_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A momentary lock on the destination costs the save nothing.

    Windows refuses to replace a file that something else holds open, and the
    refusal arrives as PermissionError.  The save is retried with the same
    payload, so the file that lands is the one the caller meant to write.
    """

    lock = _LockedSidecar(failures=1)
    monkeypatch.setattr(os, "replace", lock)

    path = sidecar_path(tmp_path)
    write_state(
        path,
        run_id="run_a",
        nodes={"root": root_node()},
        root_id="root",
        runs_completed=1,
        credits_spent_total=7,
    )

    assert lock.refusals == 1, "the lock was never injected"
    assert lock.attempts == 2, "the save was not retried once"
    state = load_state(path)
    assert state is not None
    assert state.credits_spent_total == 7, "the retried save wrote something else"


def test_a_destination_that_stays_locked_reports_the_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock that does not clear is a failure, and the old file stays intact.

    The attempts are bounded and the failure is raised rather than swallowed: a
    save that did not happen must not look like one that did.
    """

    path = sidecar_path(tmp_path)
    write_state(
        path,
        run_id="run_a",
        nodes={"root": root_node()},
        root_id="root",
        runs_completed=1,
        credits_spent_total=7,
    )
    before = path.read_bytes()

    lock = _LockedSidecar(always=True)
    monkeypatch.setattr(os, "replace", lock)

    with pytest.raises(PermissionError):
        write_state(
            path,
            run_id="run_b",
            nodes={"root": root_node()},
            root_id="root",
            runs_completed=2,
            credits_spent_total=9,
        )

    assert lock.attempts == REPLACE_ATTEMPTS, "the save retried past its bound"
    assert path.read_bytes() == before, "a failed save changed the file it could not replace"


def test_a_locked_sidecar_does_not_cost_the_run_its_last_evaluation(
    search_cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last evaluation survives a destination that was locked on the way.

    Every save is locked once and recovers.  What is asserted is the file a
    fresh reader sees afterwards: it holds the last evaluation, not the one
    before it.
    """

    directory = tmp_path / "locked"
    directory.mkdir()
    lock = _LockedSidecar(failures=1)
    monkeypatch.setattr(os, "replace", lock)

    run = run_search(
        cache=search_cache,
        sidecar_dir=directory,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        total_credits=3,
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=True,
        checkpoint_every=1,
        seed=37,
    )

    # Every save was locked once and came back: the mid-run saves and the
    # final one.
    events = read_events(journal_path(directory))
    end = [event for event in events if event["event"] == EVENT_RUN_END]
    assert end, "the run left no end event"
    saves = int(end[-1]["checkpoints_written"]) + 1
    assert lock.refusals == saves, (
        f"every save should have been locked once: {lock.refusals} locks for {saves} saves"
    )
    assert len(lock.saved) == saves, f"{len(lock.saved)} saves landed, expected {saves}"

    # The mid-run checkpoint landed before the final write, and it already
    # held the last evaluation.  A final save that landed would otherwise hide
    # a checkpoint that never did.
    checkpoints = [item for item in lock.saved if int(item["runs_completed"]) == 0]
    assert checkpoints, "no mid-run checkpoint landed"
    last = run.result.trace[-1]
    records = {str(item["node_id"]): item for item in checkpoints[-1]["nodes"]}
    assert last["node_id"] in records, "the mid-run checkpoint does not hold the last evaluation"
    assert records[last["node_id"]]["evaluated"] is True, (
        "the mid-run checkpoint does not show the last evaluation as measured"
    )
    if last["own_q"] is None:
        assert records[last["node_id"]]["own_q"] is None
    else:
        assert records[last["node_id"]]["own_q"] == pytest.approx(last["own_q"])
    # And the final write came after it.
    assert int(lock.saved[-1]["runs_completed"]) == 1, "the final write did not come last"

    # A fresh read of the file shows the last evaluation too.
    state = load_state(sidecar_path(directory))
    assert state is not None
    assert state.credits_spent_total == run.result.ledger.spent
    reloaded = state.nodes[last["node_id"]]
    assert reloaded.evaluated, "the file does not show the last evaluation as measured"


def test_a_sidecar_that_cannot_be_replaced_ends_the_run(
    search_cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A destination that stays locked must fail the run, not be reported as saved.

    The mid-run saves are the engine's business: a checkpoint that cannot be
    written is recorded in the journal and the run goes on.  The save that
    finishes the run is not: a run whose tree never reached the disk has not
    been saved, and saying otherwise would be a lie the next run believes.
    """

    directory = tmp_path / "stuck"
    directory.mkdir()
    monkeypatch.setattr(sidecar_module, "REPLACE_DELAYS", (0.0,))
    lock = _LockedSidecar(always=True)
    monkeypatch.setattr(os, "replace", lock)

    with pytest.raises(PermissionError):
        run_search(
            cache=search_cache,
            sidecar_dir=directory,
            evaluation_start=WINDOW[0],
            evaluation_end=WINDOW[1],
            total_credits=2,
            continue_existing=False,
            auto_wire_proposals=False,
            agent_chain=False,
            journal_enabled=True,
            checkpoint_every=1,
            seed=41,
        )

    # The mid-run saves were recorded as failures rather than ending the run.
    events = read_events(journal_path(directory))
    failed = [
        event
        for event in events
        if event["event"] == EVENT_SKIP and event.get("reason") == "checkpoint_failed"
    ]
    assert failed, "the engine did not record the save it could not make"

    # And nothing landed: no save of this run reached the disk.
    assert not sidecar_path(directory).exists(), "a save that failed left a file behind"


def test_the_mid_run_checkpoint_lands_even_when_the_final_write_fails(
    search_cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose last save failed still left the checkpoint that came before it.

    The two writes are different things: the mid-run checkpoint is the tree as
    it stood after the last evaluation, and the final write is the one that
    counts the run as finished.  When only the second fails, the first is
    still on disk, and it is the first that says how far the run got.
    """

    directory = tmp_path / "final_failed"
    directory.mkdir()
    monkeypatch.setattr(sidecar_module, "REPLACE_DELAYS", (0.0,))
    lock = _LockedSidecar(always=True, only_runs_completed=1)
    monkeypatch.setattr(os, "replace", lock)

    with pytest.raises(PermissionError):
        run_search(
            cache=search_cache,
            sidecar_dir=directory,
            evaluation_start=WINDOW[0],
            evaluation_end=WINDOW[1],
            total_credits=2,
            continue_existing=False,
            auto_wire_proposals=False,
            agent_chain=False,
            journal_enabled=True,
            checkpoint_every=1,
            seed=43,
        )

    # The mid-run checkpoint is on disk, and it is the unfinished run's tree.
    state = load_state(sidecar_path(directory))
    assert state is not None, "the mid-run checkpoint did not land"
    assert state.runs_completed == 0, "an unfinished run was counted as finished"
    assert state.credits_spent_total == 2, (
        f"the checkpoint holds {state.credits_spent_total} credits, expected 2"
    )
    measured = [node for node in state.nodes.values() if node.evaluated]
    assert len(measured) == 2, (
        f"the checkpoint holds {len(measured)} measured nodes, expected 2"
    )
    # The final write is the one that failed, and it is the only one.
    finals = [item for item in lock.saved if int(item["runs_completed"]) == 1]
    assert not finals, "the final write landed"
