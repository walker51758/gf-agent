"""Pause / resume / stop for a running search, over a file.

The search is a plain CLI command that runs to budget exhaustion, and the viewer
is a separate process with a browser page open on it.  Something has to let the
page say *stop* and have the loop believe it.  The obvious candidates are a
socket between the two processes or a thread inside the search that the server
owns; both are rejected here for the same reason -- each introduces a way for the
control path to block, and a search that cannot be stopped is worse than one
that cannot be controlled at all.

A file has neither failure.  The page writes a small JSON object; the search reads
it once at the top of an iteration and does what it says.  An iteration costs a
backtest and often a model call, so reading a few dozen bytes between them is
noise, and the loop has no blocking call in it that the control path could wedge.

**The file holds a desired state, not a command queue.**  ``paused`` means
"stay paused until this file says otherwise", not "pause once".  A queue would
need ordering between two writers who do not coordinate, and a lost or
double-applied command is exactly the failure that makes a control channel feel
untrustworthy.  Writing the same state twice costs nothing.

The file lives in the run's own sidecar directory, so two searches under
different roots cannot steer each other, and a search with no file at all -- the
overwhelmingly common case -- simply runs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

CONTROL_FILENAME = "mcts_control.json"

STATE_RUNNING = "running"
STATE_PAUSED = "paused"
STATE_STOP = "stop"
VALID_STATES = (STATE_RUNNING, STATE_PAUSED, STATE_STOP)

# How often a paused loop re-reads the file while it waits.
DEFAULT_POLL_SECONDS = 0.5


def control_path(directory: str | Path) -> Path:
    """Where the control file for a run directory lives."""

    return Path(directory) / CONTROL_FILENAME


def read_control_state(path: str | Path) -> str:
    """The requested state, or ``running`` when there is nothing usable to read.

    A missing file is the normal case and means "no one is asking for anything".
    An unparseable or unrecognised one is treated the same way: a control file
    that cannot be understood must never be able to wedge a search that is
    otherwise running fine.
    """

    target = Path(path)
    if not target.exists():
        return STATE_RUNNING
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return STATE_RUNNING
    if not isinstance(payload, Mapping):
        return STATE_RUNNING
    state = str(payload.get("state", ""))
    return state if state in VALID_STATES else STATE_RUNNING


def write_control_state(path: str | Path, state: str, *, by: str = "viewer") -> Path:
    """Ask a search to ``running``, ``paused`` or ``stop``.

    Written through a temporary name and replaced, so a reader in the search
    process never sees a half-written object.  That matters more here than the
    usual atomic-write argument: the reader is polling in a tight loop, and a
    reader that catches a torn file would fall back to "running" and un-pause a
    search the operator had just paused.
    """

    if state not in VALID_STATES:
        raise ValueError(f"control state must be one of {VALID_STATES}, got {state!r}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state": state, "requested_at": time.time(), "by": str(by)}
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


class ControlChannel:
    """The search's side of the control file."""

    def __init__(
        self,
        path: str | Path,
        *,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
        sleeper: Any = time.sleep,
    ) -> None:
        self.path = Path(path)
        self.poll_seconds = float(poll_seconds)
        # Injectable so a test can drive a pause without spending real seconds
        # in the wait loop.
        self._sleep = sleeper

    def desired_state(self) -> str:
        return read_control_state(self.path)

    def should_pause(self) -> bool:
        return self.desired_state() == STATE_PAUSED

    def should_stop(self) -> bool:
        return self.desired_state() == STATE_STOP

    def wait_while_paused(self) -> str:
        """Block until the file stops saying ``paused``; return the new state.

        A stop requested while paused ends the wait immediately rather than after
        a resume-then-stop round trip -- an operator who clicks stop while the
        run is already held should not have to click it twice.
        """

        while self.should_pause():
            self._sleep(self.poll_seconds)
        return self.desired_state()


class NullControl:
    """The channel a run gets when no control file is wired up.

    Same reasoning as the null journal: one code path in the engine, so the
    control gate is exercised by every test whether or not the test asked for
    control.
    """

    def desired_state(self) -> str:
        return STATE_RUNNING

    def should_pause(self) -> bool:
        return False

    def should_stop(self) -> bool:
        return False

    def wait_while_paused(self) -> str:
        return STATE_RUNNING
