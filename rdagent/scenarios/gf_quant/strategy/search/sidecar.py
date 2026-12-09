"""Sidecar persistence for one search tree.

The design keeps tree statistics *outside* the strategy registry: the registry
answers "what was accepted", the sidecar answers "what did the search try and
what did each attempt cost".  A run writes its whole tree after the loop, and
the next run loads it and continues -- statistics accumulate across runs while
the budget restarts.

The file is a single JSON object with a version tag.  A version the loader does
not recognise is refused rather than half-read: a silently mis-parsed tree would
show up as a search that mysteriously re-evaluates everything, which is the
kind of failure that looks like a working run.

**Version 2** adds the per-node readings the report and the viewer need: the
node's own Q, whether that measurement is usable, its subtree best, the full
metric and gate records, factor statistics, provenance, intuition, rebalance
frequency, error and terminal flag.  It also carries the plan's record shape:
the four-value ``kind``, the ``factors`` array, the ``strategy`` object and the
provenance keys ``producer`` / ``critique_id`` / ``change_summary`` / the two
directive boxes.  The loader has one branch per version rather than one set of
field-presence guesses, so a version-1 file is read as what version 1 meant:
:func:`tree_node_from_payload` rebuilds ``own_q`` from the legacy mean and takes
``measurement_valid`` from ``q_valid``.  Writing is always version 2, even to a
directory that holds a version-1 file, because a continuation is a new run and
its record should say what it could measure.

Version 2 also records the run's ``evaluation`` block: the window that was
requested and the window the cache could actually serve.  Every number in the
file describes the effective window, so a sidecar that only named the request
would overstate what its Qs cover.

``credit_budget`` is the run-level total the spend was measured against.  It is
optional and nullable: files written before it existed carry no such key, and a
caller may persist a tree without naming a budget at all.  Both read back as
``None`` rather than as a zero, because "this file does not say" and "this file
was allowed to spend nothing" are different facts and a report that showed 0 for
the first would turn every old tree into an exhausted one.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode, tree_node_from_payload

SIDECAR_VERSION = 2
SIDECAR_READABLE_VERSIONS = (1, 2)

SIDECAR_FILENAME = "mcts_tree.json"

# Where a run parks the tree it is about to replace.  One file, not a
# timestamped stack: the question this answers is "the tree I just abandoned may
# be the last good one", and that is only ever about the most recent handover.
SIDECAR_PREVIOUS_SUFFIX = ".prev"

# How a locked destination is handled.  On Windows, replacing a file that
# something else holds open fails with PermissionError: a virus scanner, a
# search index, or a viewer that opened the sidecar a moment ago all hold it
# without delete-sharing, and the hold lasts a moment rather than forever.
# The save is therefore retried a few times with a growing wait, using the
# same prepared payload, so a momentary hold costs the run nothing.
#
# The number of attempts is bounded on purpose.  A destination that stays
# locked is a real failure and is reported as one; it is not retried until
# something gives.
REPLACE_ATTEMPTS = 5
REPLACE_DELAYS = (0.05, 0.1, 0.2, 0.4)


@dataclass(frozen=True)
class SidecarState:
    """What was loaded: the nodes plus the run-level facts beside them."""

    version: int
    run_id: str
    nodes: dict[str, TreeNode]
    root_id: str
    runs_completed: int
    credits_spent_total: int
    # The run-level budget ``credits_spent_total`` was spent out of.  ``None``
    # for a file that predates the field and for a caller that persisted a tree
    # without one; the report prints the remaining balance only when both are
    # known, so an absent budget never reads as an exhausted one.
    credit_budget: int | None = None
    # The window the run was *asked* for and the window it was actually scored
    # on.  They differ whenever the cache does not cover the request, and the
    # difference is the first thing to know about any number in the file: a Q
    # computed on 2020-09..2023-12 is not a Q for 2020-01..2024-12.  Version 1
    # had neither, so the loader returns empty strings for an old file rather
    # than inventing a period.
    evaluation_start: str = ""
    evaluation_end: str = ""
    effective_evaluation_start: str = ""
    effective_evaluation_end: str = ""

    def as_payload(self) -> dict[str, Any]:
        return {
            "version": SIDECAR_VERSION,
            "run_id": self.run_id,
            "root_id": self.root_id,
            "runs_completed": self.runs_completed,
            "credits_spent_total": self.credits_spent_total,
            "credit_budget": self.credit_budget,
            "evaluation": {
                "start": self.evaluation_start,
                "end": self.evaluation_end,
                "effective_start": self.effective_evaluation_start,
                "effective_end": self.effective_evaluation_end,
                "truncated": bool(
                    self.evaluation_start
                    and self.effective_evaluation_start
                    and (
                        self.evaluation_start != self.effective_evaluation_start
                        or self.evaluation_end != self.effective_evaluation_end
                    )
                ),
            },
            "nodes": [node.as_payload() for node in self.nodes.values()],
        }


def sidecar_path(directory: str | Path) -> Path:
    return Path(directory) / SIDECAR_FILENAME


def previous_sidecar_path(path: str | Path) -> Path:
    """The name a run parks an existing sidecar under before replacing it.

    Appended to the full name rather than swapped in as a suffix, so
    ``mcts_tree.json`` becomes ``mcts_tree.json.prev`` with the extension it
    came from still readable.

    Repeated replacements overwrite this one file, which is deliberate: keeping
    one previous tree is what makes the handover recoverable, and keeping every
    tree forever turns a run directory into a directory nobody can read.
    """

    target = Path(path)
    return target.with_name(target.name + SIDECAR_PREVIOUS_SUFFIX)


def _optional_int(value: Any) -> int | None:
    """An optional integer field: absent and null are both "not recorded".

    A ``bool`` is rejected even though ``int(True)`` is ``1``: a sidecar that
    wrote ``true`` where a budget belongs is a record of the wrong shape, and
    reading it as one credit would hide that.
    """

    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("search sidecar field must be an integer or null, not a boolean")
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"search sidecar field must be an integer or null, got {value!r}") from error


def load_state(path: str | Path) -> SidecarState | None:
    """Read a sidecar, or ``None`` when there is nothing to continue from.

    Both versions load, and each through its own reader: the version tag is read
    once here and handed to :func:`tree_node_from_payload`, which has one branch
    per version.  The tag is therefore a promise about the record's shape rather
    than an admission ticket -- a version-1 node is rebuilt from the statistics
    version 1 carried, and a version-2 node from the readings version 2 carries,
    so neither file is interpreted as whatever its keys happen to look like.

    The version stays in the returned state so a caller can tell a continued old
    tree from a fresh one.
    """

    target = Path(path)
    if not target.exists():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("search sidecar must be a JSON object")
    version = int(payload.get("version", 0))
    if version not in SIDECAR_READABLE_VERSIONS:
        raise ValueError(
            f"unsupported search sidecar version {version}; this build reads version "
            f"{' and '.join(str(item) for item in SIDECAR_READABLE_VERSIONS)}"
        )
    nodes = {
        str(item["node_id"]): tree_node_from_payload(item, version=version)
        for item in payload.get("nodes", ())
    }
    if not nodes:
        raise ValueError("search sidecar carries no nodes")
    evaluation = payload.get("evaluation")
    evaluation = evaluation if isinstance(evaluation, Mapping) else {}
    return SidecarState(
        version=version,
        run_id=str(payload.get("run_id", "")),
        nodes=nodes,
        root_id=str(payload.get("root_id", "root")),
        runs_completed=int(payload.get("runs_completed", 0)),
        credits_spent_total=int(payload.get("credits_spent_total", 0)),
        # ``None`` when the key is absent (a file written before the field
        # existed) and when it is present but null.  A present non-integer is a
        # corrupt record and is refused here rather than carried into the report
        # as a string that would then fail arithmetic far from the cause.
        credit_budget=_optional_int(payload.get("credit_budget")),
        evaluation_start=str(evaluation.get("start", "")),
        evaluation_end=str(evaluation.get("end", "")),
        effective_evaluation_start=str(evaluation.get("effective_start", "")),
        effective_evaluation_end=str(evaluation.get("effective_end", "")),
    )


def write_state(
    path: str | Path,
    *,
    run_id: str,
    nodes: Mapping[str, TreeNode],
    root_id: str,
    runs_completed: int,
    credits_spent_total: int,
    credit_budget: int | None = None,
    evaluation_start: str = "",
    evaluation_end: str = "",
    effective_evaluation_start: str = "",
    effective_evaluation_end: str = "",
) -> Path:
    """Write the whole tree atomically enough for a search to resume from it.

    The file is written to a temporary name and then replaced, so an interrupted
    write leaves the previous sidecar intact instead of a truncated one that
    would fail to parse on the next run.

    The replacement is retried when the destination is locked: on Windows a
    file that something else holds open -- a virus scanner, a search index, a
    viewer -- cannot be replaced, and the hold lasts a moment rather than
    forever.  The same prepared file is moved on every attempt, so a retry
    cannot land a different tree than the one the run meant to write.  A
    destination that stays locked is reported as the failure it is: the error
    leaves this function, so the save that finishes a run ends that run rather
    than reporting a save that did not happen.

    The four window fields are optional so a caller that only wants to persist a
    tree (a test, or an old script) need not invent a period.  When they are
    given, they go into the file: the effective window is not derivable later --
    the cache can be re-pulled, the request can be forgotten -- and every Q in the
    file is a statement about that window.

    ``credit_budget`` is optional for the same reason, and the caller that knows
    it must pass it: a report cannot compute the remaining balance from a spend
    total alone, and a defaulted budget would print a balance against a number
    nobody chose.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = SidecarState(
        version=SIDECAR_VERSION,
        run_id=run_id,
        nodes=dict(nodes),
        root_id=root_id,
        runs_completed=runs_completed,
        credits_spent_total=credits_spent_total,
        credit_budget=credit_budget,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        effective_evaluation_start=effective_evaluation_start,
        effective_evaluation_end=effective_evaluation_end,
    )
    temporary = target.with_suffix(".json.tmp")
    payload = json.dumps(state.as_payload(), ensure_ascii=False, indent=2, sort_keys=True)
    # The temporary file is written once.  What Windows refuses is the rename
    # onto a locked destination, and the bytes that rename would move are
    # already prepared; writing them again on every attempt would widen the
    # retry to the one step that was never the problem.
    temporary.write_text(payload, encoding="utf-8")
    _replace_with_retry(temporary, target)
    return target


def _replace_with_retry(temporary: Path, target: Path) -> None:
    """Move the prepared file over the target, retrying a locked destination.

    On Windows a file that something else holds open -- a virus scanner, a
    search index, a viewer -- cannot be replaced, and the refusal arrives as
    PermissionError.  The hold lasts a moment rather than forever, so the
    rename is tried a few times with a growing wait.  Only PermissionError is
    retried: a full disk, a read-only directory or a missing file is not a
    lock, and retrying those would only delay the report of a real problem.

    The file that is moved is the same one every time, so the tree that lands
    is the tree the caller meant to write.  When every attempt fails, the last
    error is raised: a save that did not happen must not look like one that
    did.
    """

    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, target)
            return
        except PermissionError:
            if attempt + 1 >= REPLACE_ATTEMPTS:
                # Every attempt was refused.  The failure is reported, not
                # swallowed.
                raise
            time.sleep(REPLACE_DELAYS[min(attempt, len(REPLACE_DELAYS) - 1)])
