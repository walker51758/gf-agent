"""Local HTTP server for the search tree viewer.

The viewer is a separate process from the search on purpose.  A search is a plain
CLI command that runs to budget exhaustion, possibly for an hour; the page
watching it should be openable before it starts, survive its death, and be able to
be closed without disturbing anything.  Coupling the two into one process would
mean the page and the search share a lifetime, which is exactly the coupling that
makes a tool like this unusable the moment you close the tab.

So the two processes share only files.  This server reads the sidecar and the
journal; it writes exactly one thing, the control file, and only inside a run
directory that lies under the root it was started with.

Nothing here re-derives search state.  Every number the page shows was computed
by the engine and written down; this process decides what to serve and when, and
nothing else.  That is why the status block below is a scan of the event stream
rather than a set of counters the server keeps for itself -- a second opinion
about whether a run is paused, held by a server that knows nothing, would be one
more thing that can disagree with the truth.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

from rdagent.scenarios.gf_quant.strategy.search.control import (
    VALID_STATES,
    control_path,
    read_control_state,
    write_control_state,
)
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    CACHE_MANIFEST,
    describe_universe,
)
from rdagent.scenarios.gf_quant.strategy.search.isolation import (
    production_paths,
    repository_root,
)
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_EXPAND,
    EVENT_RUN_END,
    EVENT_RUN_START,
    EVENT_STATE,
    JOURNAL_FILENAME,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.node_policy import DEFAULT_REBALANCE_FREQUENCY
from rdagent.scenarios.gf_quant.strategy.search.sidecar import SIDECAR_FILENAME
from rdagent.scenarios.gf_quant.strategy.search.viewer.cards import build_cards

#: Written beside the sidecar by a finished run (M4).  The viewer reads the
#: run-level cadence from it, because the sidecar itself does not carry one.
REPORT_FILENAME = "report.json"


def _nodes_from_journal(events: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Every node the journal recorded, in the shape the sidecar would write it.

    A run writes its sidecar after the loop, so during a live run the nodes the
    page is looking at exist only as journal lines.  The engine copies each
    child's payload into its ``expand`` and ``evaluate`` event for exactly this
    reader: the events arrive in order, so a later record of the same node
    replaces the earlier one, and an evaluated node's record is the finished one.
    """

    nodes: dict[str, dict[str, Any]] = {}
    for event in events:
        if not isinstance(event, Mapping):
            continue
        candidate: Mapping[str, Any] | None = None
        taken = event.get("taken")
        if isinstance(taken, Mapping) and isinstance(taken.get("node"), Mapping):
            candidate = taken["node"]
        elif isinstance(event.get("node"), Mapping):
            candidate = event["node"]
        if candidate is None:
            continue
        node_id = candidate.get("node_id")
        if node_id is None:
            continue
        nodes[str(node_id)] = dict(candidate)
    return nodes


def _sidecar_nodes(entry: RunEntry) -> tuple[list[dict[str, Any]], int | None]:
    """The nodes a run's sidecar holds, and its credit total.  Empty when there is none."""

    if entry.sidecar is None or not entry.sidecar.exists():
        return [], None
    try:
        payload = json.loads(entry.sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], None
    if not isinstance(payload, Mapping):
        return [], None
    nodes = [dict(node) for node in payload.get("nodes") or () if isinstance(node, Mapping)]
    total = payload.get("credits_spent_total")
    return nodes, total if isinstance(total, int) else None


def node_cards(entry: RunEntry) -> dict[str, dict[str, Any]]:
    """One card per node the run can describe, from the same builder either way.

    The sidecar is the finished record and wins for every node it holds.  The
    journal fills in the nodes it does not: those are the ones a live run added
    since the last write, and they would otherwise reach the page with no card at
    all -- which is how the newest node of a live run ended up rendered by the
    older, thinner fallback panel.
    """

    entries = journal_events(entry.journal) if entry.has_journal else []
    sidecar_nodes, sidecar_total = _sidecar_nodes(entry)
    merged: dict[str, dict[str, Any]] = {}
    for node in sidecar_nodes:
        node_id = node.get("node_id")
        if node_id is not None:
            merged[str(node_id)] = node
    for node_id, node in _nodes_from_journal(entries).items():
        merged.setdefault(node_id, node)
    spent = sidecar_total
    for event in entries:
        value = event.get("credits_spent") if isinstance(event, Mapping) else None
        if isinstance(value, int) and (spent is None or value > spent):
            spent = value
    return build_cards(
        list(merged.values()),
        run_default=_run_cadence(entry),
        credits_spent_total=spent,
    )


#: Reads of the report and of a cache manifest, cached on the file's own size
#: and mtime.  Both are written once and then stay put, and the page polls every
#: second and a half: without the cache the server would re-read a couple of
#: megabytes of report on every poll.
_REPORT_CACHE: dict[str, tuple[int, float, dict[str, Any]]] = {}
_UNIVERSE_CACHE: dict[str, tuple[int, float, dict[str, Any]]] = {}


def _report_facts(directory: Path) -> dict[str, Any]:
    """The two things the viewer reads out of a run's report.

    The report is a couple of megabytes and the page polls every second and a
    half, so the file is read once per state and only the parts the viewer
    asks about are kept: the run's own cadence, and the cache's description of
    the universe the run scored against.
    """

    path = directory / REPORT_FILENAME
    try:
        stat = path.stat()
    except OSError:
        _REPORT_CACHE.pop(str(path), None)
        return {}
    key = str(path)
    cached = _REPORT_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime:
        return cached[2]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    if not isinstance(payload, Mapping):
        payload = {}
    coverage = payload.get("data_coverage")
    facts: dict[str, Any] = {
        "rebalance_frequency": payload.get("rebalance_frequency"),
        # Which run wrote the report.  The universe the report reprints belongs
        # to that run, and a journal can hold a later run than the one that
        # wrote it.
        "run_id": str(payload.get("run_id") or ""),
        "data_coverage": dict(coverage) if isinstance(coverage, Mapping) else None,
    }
    _REPORT_CACHE[key] = (stat.st_size, stat.st_mtime, facts)
    return facts


def _run_cadence(entry: RunEntry) -> str:
    """The cadence a node inherits when it names none, as the run recorded it.

    The sidecar holds every node's own cadence but not the run's, so the number
    lives in ``report.json``.  A run from before that file existed, or a sidecar
    copied without it, falls back to the module default -- the same value the
    engine would have used, so the card never invents a cadence the search did not
    run at.
    """

    frequency = _report_facts(entry.directory).get("rebalance_frequency")
    if frequency:
        return str(frequency)
    return DEFAULT_REBALANCE_FREQUENCY


def _cache_universe(root: Path) -> dict[str, Any]:
    """What the cache at ``root`` holds, as the cache itself measures it.

    The same helper the report uses, so the number the viewer shows and the
    number the report prints are one measurement rather than two.
    """

    manifest = root / CACHE_MANIFEST
    try:
        stat = manifest.stat()
    except OSError:
        _UNIVERSE_CACHE.pop(str(root), None)
        return {}
    key = str(root)
    cached = _UNIVERSE_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime:
        return cached[2]
    description = describe_universe(root)
    _UNIVERSE_CACHE[key] = (stat.st_size, stat.st_mtime, description)
    return description


def _resolve_cache_root(recorded: str) -> Path | None:
    """The cache directory a report named, or ``None`` when it cannot be found.

    A run started from the repository root names its cache relatively; a run
    given an absolute path names it absolutely.  Both are resolved, the
    relative one against the repository the run belonged to rather than against
    wherever the server happens to be running.
    """

    candidate = Path(recorded)
    if candidate.is_absolute():
        return candidate if candidate.is_dir() else None
    try:
        rooted = repository_root() / candidate
    except RuntimeError:
        return None
    return rooted if rooted.is_dir() else None


def run_universe(
    entry: RunEntry, events: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any] | None:
    """How many names the run scored against, and which index they came from.

    Three places record it, and the first one that answers wins:

    1. the run's own opening event, which a run writes before it spends
       anything and which therefore answers for a run that is still going;
    2. the report the run wrote when it ended, which reprints the cache's own
       description of the universe;
    3. the cache the report names, read through the same helper the report
       uses, which is what an archive written before either of the first two
       existed can still answer.

    The alias the tree and the agents use -- ``csi_all`` -- says which book was
    traded and is never a source for the count.  An older sample run carries
    the same alias as a full-index one, so a count read off the alias would
    report a sample's sixty names as a universe of five thousand.

    ``None`` means the run recorded nothing about the size of its universe,
    which is a different answer from a universe of no names and is drawn as a
    dash on screen.
    """

    for event in reversed(list(events or ())):
        if not isinstance(event, Mapping) or event.get("event") != EVENT_RUN_START:
            continue
        count = event.get("universe_symbol_count")
        code = str(event.get("universe_index_code") or "")
        measured = isinstance(count, int) and count > 0
        if measured or code:
            return {
                "symbol_count": int(count) if measured else None,
                "index_code": code,
                "run_id": str(event.get("run_id") or ""),
                "source": "run_start",
            }
        break

    report = _report_facts(entry.directory)
    # Which run wrote the report, and therefore which run's universe the
    # numbers below belong to.
    report_run = str(report.get("run_id") or "")
    coverage = report.get("data_coverage")
    if not isinstance(coverage, Mapping):
        return None
    universe = coverage.get("universe")
    if isinstance(universe, Mapping):
        count = universe.get("symbol_count")
        code = str(universe.get("index_code") or "")
        measured = isinstance(count, int) and count > 0
        if measured or code:
            return {
                "symbol_count": int(count) if measured else None,
                "index_code": code,
                "universe_rule": str(universe.get("universe_rule") or ""),
                "run_id": report_run,
                "source": "report",
            }
    recorded = str(coverage.get("cache_root") or "")
    if not recorded:
        return None
    root = _resolve_cache_root(recorded)
    if root is None:
        return None
    description = _cache_universe(root)
    count = int(description.get("symbol_count") or 0)
    code = str(description.get("index_code") or "")
    if not count and not code:
        return None
    return {
        "symbol_count": count or None,
        "index_code": code,
        "universe_rule": str(description.get("universe_rule") or ""),
        "run_id": report_run,
        # Read from the cache's manifest now, not measured when the run ran: the
        # cache may have been rebuilt since.  The page says so where it shows
        # the number.
        "source": "cache",
    }


ASSETS = Path(__file__).resolve().parent / "assets"

# The only files this server will hand out.  An allow-list rather than a
# path join, because a join is how a local server grows a path-traversal hole.
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
    "/policy.js": ("policy.js", "application/javascript; charset=utf-8"),
    "/logview.js": ("logview.js", "application/javascript; charset=utf-8"),
    "/viewer.js": ("viewer.js", "application/javascript; charset=utf-8"),
}

# How recently an event must have been written for a live run to read as making
# progress rather than as stalled.  It is deliberately *not* the liveness test:
# a run whose proposal round takes the language model two minutes emits nothing
# for two minutes, and a window that labelled that "idle" would report a healthy
# search as a dead one.  The window is used for what it can honestly answer --
# "the last thing this run wrote is old" -- and liveness comes from the journal.
STALLED_AFTER_SECONDS = 180.0

# Kept as an alias so the name the front end and the older tests know still
# resolves to the same window.
LIVE_WINDOW_SECONDS = STALLED_AFTER_SECONDS

# Both files mark a run directory, and either is enough to make one.  The
# sidecar is written once, after the loop returns; the journal is written from
# the start and flushed per event.  Keying discovery on the sidecar alone would
# hide a run for its entire life and reveal it only at the moment it finished,
# which is the exact inverse of watching a search live.
RUN_MARKER_FILENAMES = (JOURNAL_FILENAME, SIDECAR_FILENAME)

MAX_RUNS = 200


def default_root() -> Path:
    """Where runs live when the caller names no root.

    The production root, which holds the production sidecar, the isolated test
    roots and the archives -- everything the repository has accumulated.
    """

    return production_paths().root


def _posix(path: Path) -> str:
    return str(path).replace("\\", "/")


@dataclass(frozen=True)
class RunEntry:
    """One run directory: a journal, a sidecar, or -- mid-run -- only the journal.

    ``sidecar`` is optional because a run is a run from the moment its first
    event is flushed, which is minutes to hours before the tree is written.  An
    entry built from the journal alone is a complete answer to "is this a run and
    is it still going"; only "what does its tree look like" is still unanswered.
    """

    id: str
    label: str
    sidecar: Path | None
    directory: Path
    journal: Path | None
    has_journal: bool
    nodes: int
    runs_completed: int
    credits_spent_total: int
    run_id: str
    modified: float

    def as_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "sidecar": None if self.sidecar is None else _posix(self.sidecar),
            "journal": None if self.journal is None else _posix(self.journal),
            "has_journal": self.has_journal,
            "nodes": self.nodes,
            "runs_completed": self.runs_completed,
            "credits_spent_total": self.credits_spent_total,
            "run_id": self.run_id,
            "modified": self.modified,
        }


def _read_sidecar_summary(path: Path) -> dict[str, Any]:
    """Header fields from a sidecar, or empty ones when it cannot be read.

    A sidecar being read while a search rewrites it is not a failure mode: the
    write is atomic, so what is on disk is always some complete version of the
    tree.  Returning empty fields keeps one unreadable archive from taking the
    whole picker down.
    """

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    nodes = payload.get("nodes", ()) or ()
    return {
        "nodes": len(nodes),
        "runs_completed": int(payload.get("runs_completed", 0) or 0),
        "credits_spent_total": int(payload.get("credits_spent_total", 0) or 0),
        "run_id": str(payload.get("run_id", "") or ""),
    }


def _file_mtime(path: Path | None) -> float:
    """``st_mtime``, or 0.0 for a file that is not there."""

    if path is None:
        return 0.0
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# The journal is append-only and is never rotated, so a poll that re-parsed it
# from the beginning would do work proportional to the whole history, every time.
# The key is the file's own identity: a growing journal changes size, and a
# rewrite of the same length changes mtime, so a stale hit needs both to hold.
_EVENT_CACHE: dict[str, tuple[int, float, list[dict[str, Any]]]] = {}


def journal_events(path: str | Path) -> list[dict[str, Any]]:
    """The events in a journal, re-parsed only when the file has changed.

    One entry per path rather than an LRU: a viewer watches one run at a time,
    and a handful of entries that are a few milliseconds of parsing each is not
    a memory problem worth a policy for.
    """

    target = Path(path)
    key = str(target)
    try:
        stat = target.stat()
    except OSError:
        _EVENT_CACHE.pop(key, None)
        return []
    cached = _EVENT_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime:
        return cached[2]
    events = read_events(target)
    _EVENT_CACHE[key] = (stat.st_size, stat.st_mtime, events)
    return events


def _journal_run_id(path: Path | None) -> str:
    """The run id of the journal's newest event, or ``""``.

    Read without a full parse: the id lives in every event, so the last complete
    line carries it, and a picker that has no sidecar to read an id from still
    has the journal to answer with.
    """

    if path is None:
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    for line in reversed(tail.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except (ValueError, TypeError):
            # A torn tail line from a killed process; the one above it is whole.
            continue
        if isinstance(record, Mapping):
            return str(record.get("run_id", "") or "")
    return ""


def _entry_for(base: Path, directory: Path, sidecar: Path | None) -> RunEntry:
    """Describe one run directory, reading its sidecar header when there is one."""

    relative = directory.relative_to(base).as_posix()
    journal = journal_path(directory)
    has_journal = journal.exists()
    summary = _read_sidecar_summary(sidecar) if sidecar is not None else {}
    # A journal-only entry has no sidecar to name the run, and the picker shows
    # the id: it comes from the journal's newest event rather than being left
    # blank on every run that is still going.
    run_id = str(summary.get("run_id", "")) or (
        _journal_run_id(journal) if has_journal else ""
    )
    # A journal is being appended to, so its mtime moves while the run is alive;
    # a sidecar is a finished artefact whose mtime stops at the end.  The newest
    # of the two is therefore the better "this run is the recent one" signal,
    # which is what the picker orders by.
    newest = max(_file_mtime(journal if has_journal else None), _file_mtime(sidecar))
    return RunEntry(
        id=relative,
        label=directory.name or relative,
        sidecar=sidecar,
        directory=directory,
        journal=journal if has_journal else None,
        has_journal=has_journal,
        nodes=int(summary.get("nodes", 0)),
        runs_completed=int(summary.get("runs_completed", 0)),
        credits_spent_total=int(summary.get("credits_spent_total", 0)),
        run_id=run_id,
        modified=newest,
    )


def discover_runs(root: str | Path) -> list[RunEntry]:
    """Every run directory under ``root``, newest first.

    A directory is a run when it holds either marker.  Scanning for both and
    merging by directory is what makes a fresh run appear in the picker on its
    first event instead of on its last one.

    Sidecar contents are read only for the runs that survive the cut.  With a few
    dozen archived trees on disk each one is a couple of hundred kilobytes, and
    parsing all of them to fill a picker is work the page does once.
    """

    base = Path(root).resolve()
    if not base.is_dir():
        return []
    # directory -> (newest marker mtime, sidecar path or None)
    found_by_directory: dict[Path, list[Any]] = {}
    for marker in RUN_MARKER_FILENAMES:
        for found in base.rglob(marker):
            try:
                directory = found.parent.resolve()
                directory.relative_to(base)
                stamp = found.stat().st_mtime
            except (OSError, ValueError):
                # Outside the root, or unreadable: not this server's business.
                continue
            state = found_by_directory.setdefault(directory, [0.0, None])
            state[0] = max(state[0], stamp)
            if marker == SIDECAR_FILENAME:
                state[1] = found
    ordered = sorted(found_by_directory.items(), key=lambda item: item[1][0], reverse=True)
    return [
        _entry_for(base, directory, state[1]) for directory, state in ordered[:MAX_RUNS]
    ]


def resolve_run(root: str | Path, run_id: str) -> RunEntry | None:
    """The named run, or ``None`` when it is not a run under ``root``.

    Resolved by path rather than by scanning the index, so a poll costs one
    sidecar read instead of one per archived run.

    The check is containment against the configured root, not
    :func:`~rdagent.scenarios.gf_quant.strategy.search.isolation.assert_isolated`.
    That function answers "may a test write here", and its answer for the
    production sidecar is no -- right for writing, wrong for reading, because the
    production tree is the first thing anyone wants to look at.  What the server
    needs to refuse is a run id escaping the root it was given, so that is what
    this checks.

    Either marker makes the directory a run.  A journal-only directory is the
    normal state of a live run, and refusing it here is what made a search
    invisible until it finished.
    """

    base = Path(root).resolve()
    if not run_id:
        return None
    try:
        directory = (base / run_id).resolve()
        directory.relative_to(base)
    except (OSError, ValueError):
        return None
    if not directory.is_dir():
        return None
    sidecar = directory / SIDECAR_FILENAME
    resolved_sidecar = sidecar if sidecar.is_file() else None
    if resolved_sidecar is None and not journal_path(directory).is_file():
        return None
    return _entry_for(base, directory, resolved_sidecar)


def _events_beyond_sidecar(entry: RunEntry, stream: list[Mapping[str, Any]]) -> bool:
    """True when the journal holds events the sidecar on disk cannot describe.

    A sidecar records the id of the run that wrote it, and it is written more
    than once over a run's life: after the loop returns, and -- when
    checkpointing is on -- every N credits while the run is still going.  So the
    id in the file is the id of the run that last *wrote* it, not necessarily a
    run that has *finished*.  What this function asks is the narrower question:
    has a later run appended to the journal since that write?  When it has, the
    journal's newest ``run_id`` is that later run, the sidecar belongs to an
    earlier one, and the file is a snapshot the newer events have moved past.

    A mid-run checkpoint carries the live run's own id, which is also the
    journal's newest, so this returns ``False`` and the tree route serves a
    snapshot taken during the run rather than reporting that no tree is written.
    That is the intended reading: the snapshot is real and one checkpoint old at
    most, not a leftover from a previous run.

    Nothing here compares timestamps: the run id in the sidecar and the run id on
    the last event are both facts the writers left behind, and neither is affected
    by a clock, a filesystem's mtime granularity, or a resumed process.

    An unreadable or empty journal, and a sidecar with no run id of its own, both
    yield ``False``: in the one case there is nothing that could have moved past
    the sidecar, and in the other the sidecar cannot be attributed to a run at
    all, so it is served on its own terms rather than hidden.
    """

    if entry.sidecar is None:
        return True
    sidecar_run = entry.run_id
    if not sidecar_run or not stream:
        return False
    return str(stream[-1].get("run_id", "")) != sidecar_run


def status_for(
    entry: RunEntry, stream: list[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """What the page shows in its header, derived from the event stream.

    Scoped to the most recent run id in the journal: the file is append-only and
    accumulates across continuation runs, so an unscoped scan would report the
    first run's totals forever.
    """

    base: dict[str, Any] = {
        "state": "idle",
        "control": read_control_state(control_path(entry.directory)),
        "credits": None,
        "nodes": entry.nodes,
        "evaluations": 0,
        "cache_hits": 0,
        "best_node": None,
        "last_event_t": None,
        "events": 0,
        # Which run this reading describes: the newest one in the journal.  The
        # page needs it to know whether the facts it is holding belong to the
        # run it is showing, or to a later run that replaced it.
        "run_id": entry.run_id,
        # How many names the run scored against, when the run recorded it.  A
        # dash rather than a zero when nothing recorded it: the run may have
        # been scored against a universe this viewer cannot measure.
        "universe": None,
    }
    if not entry.has_journal:
        base["universe"] = run_universe(entry)
        return base
    events = journal_events(entry.journal) if stream is None else list(stream)
    if not events:
        base["universe"] = run_universe(entry)
        return base
    latest = str(events[-1].get("run_id", ""))
    scoped = [event for event in events if str(event.get("run_id", "")) == latest]

    total: int | None = None
    spent = 0
    evaluations = 0
    cache_hits = 0
    best_node: Any = None
    created: set[str] = set()

    for event in scoped:
        name = event.get("event")
        if name == EVENT_RUN_START:
            total = int(event.get("total_credits", 0) or 0)
        elif name == EVENT_EXPAND:
            node_id = str(event.get("node_id", ""))
            if node_id:
                created.add(node_id)
        elif name == EVENT_EVALUATE:
            spent = int(event.get("credits_spent", spent) or 0)
            evaluations += 1
            if event.get("cached"):
                cache_hits += 1
        elif name == EVENT_RUN_END:
            credits = event.get("credits")
            if isinstance(credits, Mapping):
                total = int(credits.get("total") or 0) or total
                spent = int(credits.get("spent", spent) or 0)
            evaluations = int(event.get("evaluations", evaluations) or 0)
            cache_hits = int(event.get("cache_hits", cache_hits) or 0)
            best_node = event.get("best_node")

    last = scoped[-1]
    saw_start = any(event.get("event") == EVENT_RUN_START for event in scoped)
    if last.get("event") == EVENT_RUN_END:
        state = "stopped" if last.get("stopped") else "finished"
    elif last.get("event") == EVENT_STATE and last.get("state") == "paused":
        state = "paused"
    elif not saw_start:
        # A journal with no opening bracket is not a run in flight.  A journal
        # truncated by a killed process is exactly this shape, and calling it
        # "running" would leave the page watching a search that no longer exists.
        state = "idle"
    else:
        # Liveness is the bracket, not the clock: a run that announced itself and
        # has not announced its end is running, however long its current iteration
        # takes.  A run whose process was killed never writes ``run_end``, so it
        # reads "running" until the journal goes quiet -- which is what the
        # stalled flag below is for, and why the page is told to doubt it.
        state = "running"

    if state == "running":
        age = max(0.0, time.time() - float(last.get("t", 0.0) or 0.0))
        base["stalled"] = age > STALLED_AFTER_SECONDS
        base["since_last_event"] = age
    else:
        base["stalled"] = False

    base["state"] = state
    base["run_id"] = latest
    base["universe"] = run_universe(entry, scoped)
    base["evaluations"] = evaluations
    base["cache_hits"] = cache_hits
    base["best_node"] = best_node
    base["last_event_t"] = last.get("t")
    base["events"] = len(scoped)
    # The journal replays the tree the search has built so far, so it is the
    # truth whenever there is one; the sidecar is a snapshot that can be a whole
    # run behind it, and reporting its count over a live replay is how a header
    # came to claim five nodes while fifty-two existed.  The sidecar is the
    # fallback for a run that has no journal to replay.
    base["nodes"] = len(created) if created else entry.nodes
    if total:
        base["credits"] = {
            "total": total,
            "spent": spent,
            "remaining": max(total - spent, 0),
            "phi": max(1.0 - spent / total, 0.0),
            "by_kind": {},
        }
    return base


class _ViewerHandler(BaseHTTPRequestHandler):
    """One request in, one JSON document or static asset out."""

    server_version = "gf-search-viewer"
    root: Path = Path(".")

    # BaseHTTPRequestHandler logs every request to stderr, which for a page that
    # polls every 1.5 seconds buries the one line an operator actually wants.
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    # ---- helpers -----------------------------------------------------------

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # The page polls; a cached response would show a run that has moved on.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: Any) -> None:
        self._send(
            code,
            json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _query(self) -> dict[str, str]:
        parsed = urlparse(self.path)
        return {key: values[0] for key, values in parse_qs(parsed.query).items()}

    def _entry_or_404(self, run_id: str | None = None) -> RunEntry | None:
        """Resolve the named run, answering 404 when it is not under the root.

        ``run_id`` is passed explicitly by the control route because that route
        names the run in the request body rather than the query string.
        """

        wanted = run_id if run_id is not None else self._query().get("run", "")
        entry = resolve_run(self.root, wanted)
        if entry is None:
            self._json(404, {"error": "unknown run"})
            return None
        return entry

    # ---- routes ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        route = urlparse(self.path).path

        static = STATIC_FILES.get(route)
        if static is not None:
            name, content_type = static
            target = ASSETS / name
            if not target.exists():
                self._json(500, {"error": f"viewer asset missing: {name}"})
                return
            self._send(200, target.read_bytes(), content_type)
            return

        if route == "/api/runs":
            runs = [entry.as_payload() for entry in discover_runs(self.root)]
            self._json(200, {"root": _posix(self.root), "runs": runs})
            return

        if route == "/api/tree":
            self._tree()
            return

        if route == "/api/cards":
            self._cards()
            return

        if route == "/api/events":
            self._events()
            return

        self._json(404, {"error": f"no route for {route}"})

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/control":
            self._json(404, {"error": "no route for /api/control"})
            return
        self._control()

    # ---- handlers ----------------------------------------------------------

    def _cards(self) -> None:
        """Every node's card, whether or not the run has written a sidecar yet.

        The page asks for this on its own so that a live run's newest nodes get
        the same card as a finished run's, without pulling the tree again.
        """

        entry = self._entry_or_404()
        if entry is None:
            return
        self._json(
            200,
            {
                "run_id": entry.run_id,
                "available": entry.sidecar is not None and entry.sidecar.exists(),
                "cards": node_cards(entry),
            },
        )

    def _tree(self) -> None:
        entry = self._entry_or_404()
        if entry is None:
            return
        # Two ways there is no current tree, sharing one answer.  The page shows
        # "no persisted tree yet, here is the live one" for both, because neither
        # is a failure -- re-running an existing directory is the normal way this
        # search is used, and an error strip on every re-run would teach the
        # operator to ignore the strip.  The reason string keeps the two cases
        # distinguishable for anyone reading the payload.
        withheld = self._tree_unavailable_reason(entry)
        if withheld is not None:
            self._json(
                200,
                {
                    "available": False,
                    "reason": withheld,
                    "run_id": entry.run_id,
                    "journal": None if entry.journal is None else _posix(entry.journal),
                    "sidecar": None if entry.sidecar is None else _posix(entry.sidecar),
                },
            )
            return
        try:
            payload = json.loads(entry.sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            self._json(500, {"error": f"unreadable sidecar: {error}"})
            return
        # The node cards the detail panel renders, assembled here so the page does
        # no arithmetic of its own and so the shape can be tested without a DOM.
        # Carried beside the sidecar's own keys rather than inside them: the file
        # on disk stays the file the search wrote.  The same builder answers
        # /api/cards, which is what the page polls while a run is live.
        if isinstance(payload, dict) and isinstance(payload.get("nodes"), list):
            payload["cards"] = node_cards(entry)
        self._json(200, payload)

    @staticmethod
    def _tree_unavailable_reason(entry: RunEntry) -> str | None:
        """Why this run has no current tree on disk, or ``None`` when it has one.

        The response never carries a ``nodes`` key in the first case, because an
        empty node list on screen is indistinguishable from a real, empty tree --
        which is the reading this whole check exists to prevent.

        Neither branch is an error, so neither uses an error status.  Re-running an
        existing directory is the ordinary way this search is used, and an error
        strip on every such re-run would teach the operator to ignore the strip --
        spending the one signal a diagnostic tool cannot afford to lose.
        """

        if entry.sidecar is None:
            return "the run has not written its tree yet"
        if entry.has_journal and _events_beyond_sidecar(entry, journal_events(entry.journal)):
            # The journal's newest run is not the run the sidecar was written for,
            # so the sidecar holds a tree those later events have moved past.  The
            # live tree is on the events route; serving the stale one here would
            # draw a plausible picture of a run this page is not watching.
            return "the persisted tree predates the run in the journal"
        return None

    def _events(self) -> None:
        entry = self._entry_or_404()
        if entry is None:
            return
        try:
            since = int(self._query().get("since", "-1"))
        except (TypeError, ValueError):
            since = -1
        # One read of the whole stream, then a tail for the response.  The status
        # needs totals, which a tail cannot give, so reading twice would only buy
        # the risk of the two halves describing different moments.  The read is
        # served from a cache keyed on the file's size and mtime, because the page
        # polls every second and a half and a journal is never rotated -- without
        # it, every poll re-parses every event the run has ever emitted.
        stream = journal_events(entry.journal) if entry.has_journal else []
        events = [event for event in stream if int(event.get("seq", -1)) > since]
        self._json(
            200,
            {
                "events": events,
                "seq": max((int(e["seq"]) for e in events), default=since),
                "status": status_for(entry, stream),
            },
        )

    def _control(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        except (TypeError, ValueError):
            self._json(400, {"error": "request body must be a JSON object"})
            return
        if not isinstance(body, Mapping):
            self._json(400, {"error": "request body must be a JSON object"})
            return
        state = str(body.get("state", ""))
        if state not in VALID_STATES:
            self._json(400, {"error": f"state must be one of {', '.join(VALID_STATES)}"})
            return
        entry = self._entry_or_404(str(body.get("run", "")))
        if entry is None:
            return
        written = write_control_state(control_path(entry.directory), state)
        self._json(200, {"ok": True, "state": state, "path": _posix(written)})


def make_server(
    root: str | Path | None = None, host: str = "127.0.0.1", port: int = 8848
) -> ThreadingHTTPServer:
    """A bound, not yet serving, viewer server.

    Split from :func:`serve` so a test can start it on port 0, read the port the
    OS chose, and shut it down -- the only way to exercise these routes for real
    without occupying a fixed port.
    """

    resolved = Path(root).resolve() if root is not None else default_root()
    # A subclass rather than an attribute set on the shared handler: the root is
    # per-server state, and two servers in one process must not share it.
    handler = type("_BoundViewerHandler", (_ViewerHandler,), {"root": resolved})
    server = ThreadingHTTPServer((host, int(port)), handler)
    server.daemon_threads = True
    return server


def serve(root: str | Path | None = None, host: str = "127.0.0.1", port: int = 8848) -> None:
    """Serve until interrupted."""

    server = make_server(root=root, host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    root_path = server.RequestHandlerClass.root  # type: ignore[attr-defined]
    print(f"MCTS viewer on http://{bound_host}:{bound_port}  (root: {root_path})")
    print("Ctrl-C stops the viewer.  It writes nothing but the pause / resume / stop file.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


__all__ = [
    "LIVE_WINDOW_SECONDS",
    "RUN_MARKER_FILENAMES",
    "STALLED_AFTER_SECONDS",
    "RunEntry",
    "default_root",
    "discover_runs",
    "journal_events",
    "make_server",
    "resolve_run",
    "run_universe",
    "serve",
    "status_for",
]
