"""The viewer reads one run at a time, and says how big that run's book was.

Two things were wrong, and both were about scope.

A continued run opens a new budget and a new ledger, and the journal keeps both
runs' records in one file.  The replay header took the numerator from the run
the cursor was in and the denominator from the newest run in the file, so a
position inside the first run of a continuation read as a spend past a budget
that run never had.  The evaluations and the phi were counted across both runs
for the same reason, and the log context paired the newest opening with an
older closing.

The size of the universe a run scored against was nowhere on the page.  The
header showed the alias the tree and the agents trade under, which says which
book was used and not how many names were in it -- and the same alias is
carried by an older sample run, so a count read off it would report sixty
names as a universe of five thousand.

Both are checked here against the delivered files: the reducer and the header
are sliced out of viewer.js and run under node, the log's own reading is run
under node against logview.js, and the server's reading of a run is exercised
through its own functions.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_RUN_END,
    EVENT_RUN_START,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import run_search
from rdagent.scenarios.gf_quant.strategy.search.viewer.server import (
    resolve_run,
    status_for,
)

ASSETS = (
    Path(__file__).resolve().parents[3]
    / "rdagent"
    / "scenarios"
    / "gf_quant"
    / "strategy"
    / "search"
    / "viewer"
    / "assets"
)
VIEWER = ASSETS / "viewer.js"
LOGVIEW = ASSETS / "logview.js"

#: The section of the delivered page that reads the run's header.
HEADER_SECTION = "// ---- run header"
HEADER_END = "\n// ---- tree canvas"


def _node_binary() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the page cannot be exercised")
    return node


def _run(script: str) -> Any:
    """Run one script under node and read its JSON answer."""

    node = _node_binary()
    # A file rather than node -e: Windows caps a command line at 32767
    # characters, which is long enough to truncate the script rather than fail.
    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir) / "viewer.js"
        path.write_text(script, encoding="utf-8")
        completed = subprocess.run(
            [node, str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _slice(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    stop = source.index(end, begin)
    return source[begin:stop]


def _viewer(expression: str, *, preamble: str = "") -> Any:
    """One expression, evaluated against the delivered viewer.js."""

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "// ---- application state", "\n// ---- error strip"),
            _slice(source, "// ---- node shape", "\n// ---- the transcript and the descent"),
            _slice(source, "// ---- the transcript and the descent", "\n// ---- the journal reducer"),
            _slice(source, "// ---- the journal reducer", "\n// ---- the sidecar as a view"),
            _slice(source, HEADER_SECTION, HEADER_END),
            preamble,
            "const out = (" + expression + ");\n",
            "process.stdout.write(JSON.stringify(out === undefined ? null : out));\n",
        ]
    )
    return _run(script)


def _logview(expression: str) -> Any:
    """One expression, evaluated against logview.js."""

    return _run(
        "const log = require(" + json.dumps(LOGVIEW.as_posix()) + ");\n"
        "const out = (" + expression + ");\n"
        "process.stdout.write(JSON.stringify(out === undefined ? null : out));\n"
    )


# ---- one journal, two runs -----------------------------------------------

FIRST = "search_first"
SECOND = "search_second"


def _run_start(seq: int, run_id: str, total: int, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "seq": seq,
        "t": 1_700_000_000.0 + seq,
        "run_id": run_id,
        "event": EVENT_RUN_START,
        "total_credits": total,
        "seed": 42,
        "universe": "csi_all",
        "evaluation_start": "2020-01-01",
        "evaluation_end": "2024-12-31",
        "effective_evaluation_start": "2020-01-02",
        "effective_evaluation_end": "2024-12-31",
        "scored_start": "2020-01-03",
        "scored_end": "2024-12-31",
        "window_truncated": True,
        "backend": "local",
        "q_scale": 0.05,
        "c_puct": 1.0,
        "root_id": "root",
        "continued": False,
        "nodes_loaded": 0,
        "prev_credits_total": 0,
    }
    payload.update(extra)
    return payload


def _evaluate(seq: int, run_id: str, spent: int, phi: float) -> dict[str, Any]:
    return {
        "seq": seq,
        "t": 1_700_000_000.0 + seq,
        "run_id": run_id,
        "event": EVENT_EVALUATE,
        "node_id": "n{:04d}".format(seq),
        "own_q": 0.01,
        "q": 0.01,
        "valid_q": True,
        "measurement_valid": True,
        "gate_passed": True,
        "gate_failures": [],
        "cached": False,
        "credits_spent": spent,
        "phi": phi,
    }


#: A first run with a budget of 72 that spent 3, then a continuation with a
#: budget of 32 that spent 2.  The positions inside the first run are the ones
#: that used to read as a spend past the newer run's budget.
CONTINUED: list[dict[str, Any]] = [
    _run_start(1, FIRST, 72),
    _evaluate(2, FIRST, 1, 1 - 1 / 72),
    _evaluate(3, FIRST, 2, 1 - 2 / 72),
    _evaluate(4, FIRST, 3, 1 - 3 / 72),
    _run_start(5, SECOND, 32, continued=True, nodes_loaded=4, prev_credits_total=3),
    _evaluate(6, SECOND, 1, 1 - 1 / 32),
    _evaluate(7, SECOND, 2, 1 - 2 / 32),
    {
        "seq": 8,
        "t": 1_700_000_008.0,
        "run_id": SECOND,
        "event": EVENT_RUN_END,
        "credits": {"total": 32, "spent": 2, "remaining": 30, "phi": 1 - 2 / 32},
        "evaluations": 2,
        "cache_hits": 0,
        "exit_reason": "budget",
        "stopped": False,
        "best_node": "n0007",
    },
]

def _with_universe(
    events: list[dict[str, Any]], run_id: str, count: int, code: str
) -> list[dict[str, Any]]:
    """One run's events, with the size of its universe on its opening."""

    return [
        dict(
            event,
            universe_symbol_count=count,
            universe_index_code=code,
        )
        if event.get("event") == EVENT_RUN_START and event.get("run_id") == run_id
        else event
        for event in events
    ]


#: The same journal, with each run recording the size of the universe it was
#: scored against -- and the two runs were not scored against the same book.
CONTINUED_MEASURED = _with_universe(
    _with_universe(CONTINUED, FIRST, 60, "000300.XSHG+000905.XSHG"),
    SECOND,
    5192,
    "000985.XSHG",
)

#: The server's own reading of the newest run in the file.
LIVE_STATUS = {
    "state": "finished",
    "credits": {"total": 32, "spent": 2, "remaining": 30, "phi": 1 - 2 / 32},
    "evaluations": 2,
    "cache_hits": 0,
}


def _at(index: int) -> str:
    """The reducer's reading at one position in the journal."""

    return (
        "(function () {"
        " const view = replayEvents(EVENTS, " + str(index) + ", 'root');"
        " return {"
        "  creditsSpent: view.creditsSpent,"
        "  evaluations: view.evaluations,"
        "  lastPhi: view.lastPhi,"
        "  runId: view.runStart ? view.runStart.run_id : null,"
        "  budget: view.runStart ? view.runStart.total_credits : null,"
        "  nodes: view.nodes.size,"
        "  runState: view.runState"
        " };"
        "})()"
    )


def _events_preamble(events: list[dict[str, Any]]) -> str:
    return "const EVENTS = " + json.dumps(events) + ";\n"


# ---- the replay reads one run --------------------------------------------


def test_the_counters_belong_to_the_run_the_cursor_is_in() -> None:
    """A position inside the first run of a continuation reads that run."""

    inside_first = _viewer(_at(3), preamble=_events_preamble(CONTINUED))
    assert inside_first["runId"] == FIRST
    assert inside_first["budget"] == 72
    assert inside_first["creditsSpent"] == 3
    assert inside_first["evaluations"] == 3
    assert inside_first["lastPhi"] == pytest.approx(1 - 3 / 72)
    assert inside_first["runState"] == "running"

    inside_second = _viewer(_at(6), preamble=_events_preamble(CONTINUED))
    assert inside_second["runId"] == SECOND
    assert inside_second["budget"] == 32
    assert inside_second["creditsSpent"] == 2
    assert inside_second["evaluations"] == 2
    assert inside_second["lastPhi"] == pytest.approx(1 - 2 / 32)


def test_the_budget_beside_the_spend_is_the_budget_of_that_run() -> None:
    """The denominator comes from the cursor, not from the newest run."""

    preamble = (
        _events_preamble(CONTINUED)
        + "state.view = 'replay';\n"
        + "state.status = " + json.dumps(LIVE_STATUS) + ";\n"
    )
    ledger = _viewer("ledgerFor(replayEvents(EVENTS, 3, 'root'))", preamble=preamble)
    assert ledger["total"] == 72, "the first run's budget, not the second run's"
    assert ledger["spent"] == 3
    assert ledger["evaluations"] == 3
    assert ledger["phi"] == pytest.approx(1 - 3 / 72)

    at_the_end = _viewer("ledgerFor(replayEvents(EVENTS, 7, 'root'))", preamble=preamble)
    assert at_the_end["total"] == 32
    assert at_the_end["spent"] == 2
    assert at_the_end["evaluations"] == 2


def test_the_end_of_the_replay_agrees_with_the_live_reading() -> None:
    """A finished run reads the same at the end of the log as it does live."""

    preamble = (
        _events_preamble(CONTINUED)
        + "state.view = 'replay';\n"
        + "state.status = " + json.dumps(LIVE_STATUS) + ";\n"
    )
    replayed = _viewer("ledgerFor(replayEvents(EVENTS, 7, 'root'))", preamble=preamble)
    live = _viewer(
        "ledgerFor(replayEvents(EVENTS, 7, 'root'))",
        preamble=preamble.replace("state.view = 'replay';", "state.view = 'live';"),
    )
    assert replayed == live


def test_the_log_context_pairs_the_opening_and_the_closing_of_one_run() -> None:
    """A continuation's context is the newer run's, not the older run's ending."""

    facts = _logview("log.context(" + json.dumps(CONTINUED) + ")")
    fields = dict(facts["fields"])
    assert fields["run id"] == SECOND
    assert fields["budget"] == "32 credits"
    assert fields["credits spent"] == "2 of 32"
    assert facts["start"] is not None
    assert facts["end"] is not None
    assert facts["end"]["run_id"] == SECOND

    lifecycle = _logview("log.lifecycle(" + json.dumps(CONTINUED) + ")")
    assert lifecycle == "finished, exit reason budget"


def test_a_run_with_no_journal_keeps_the_page_readable() -> None:
    """A sidecar-only run has no counters, and the page says so rather than
    inventing them."""

    ledger = _viewer(
        "ledgerFor({source: 'sidecar', runStart: null, runEnd: null,"
        " creditsSpent: 0, evaluations: null, cacheHits: null, lastPhi: null})",
        preamble="state.view = 'live';\nstate.status = null;\n",
    )
    assert ledger["total"] == 0
    assert ledger["spent"] == 0
    assert ledger["evaluations"] is None


# ---- the size of the universe --------------------------------------------


def _write_run(
    root: Path,
    name: str,
    *,
    events: list[dict[str, Any]] | None = None,
    report: dict[str, Any] | None = None,
) -> Path:
    directory = root / name / "sidecar"
    directory.mkdir(parents=True)
    if events is not None:
        (directory / "mcts_events.jsonl").write_text(
            "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
        )
    if report is not None:
        (directory / "report.json").write_text(
            json.dumps(report, ensure_ascii=False), encoding="utf-8"
        )
    return directory


def test_the_status_reports_the_size_of_the_universe_the_run_recorded(
    tmp_path: Path,
) -> None:
    """A run that recorded its own numbers is believed."""

    _write_run(
        tmp_path,
        "recorded",
        events=[
            _run_start(
                1,
                FIRST,
                8,
                universe_symbol_count=5192,
                universe_index_code="000985.XSHG",
            )
        ],
    )
    entry = resolve_run(tmp_path, "recorded/sidecar")
    assert entry is not None
    status = status_for(entry)
    assert status["run_id"] == FIRST, "the reading names the run it describes"
    assert status["universe"]["symbol_count"] == 5192
    assert status["universe"]["index_code"] == "000985.XSHG"
    assert status["universe"]["run_id"] == FIRST


def test_a_finished_run_reads_its_universe_from_the_report(tmp_path: Path) -> None:
    """The report reprints the cache's own description of the universe."""

    _write_run(
        tmp_path,
        "reported",
        events=[_run_start(1, FIRST, 8)],
        report={
            "run_id": FIRST,
            "data_coverage": {
                "cache_root": str(tmp_path / "cache"),
                "universe": {
                    "symbol_count": 5192,
                    "index_code": "000985.XSHG",
                    "universe_rule": "every name that was a member of 000985.XSHG",
                },
            }
        },
    )
    entry = resolve_run(tmp_path, "reported/sidecar")
    assert entry is not None
    status = status_for(entry)
    assert status["universe"]["symbol_count"] == 5192
    assert status["universe"]["index_code"] == "000985.XSHG"
    assert status["universe"]["source"] == "report"
    assert status["universe"]["run_id"] == FIRST, "the numbers belong to the run that wrote the report"


def test_an_older_archive_reads_its_universe_from_the_cache_it_names(
    tmp_path: Path,
) -> None:
    """A report written before the report carried the count still answers.

    The run names the cache it used, and the cache's manifest is where the
    number was measured.
    """

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text(
        json.dumps(
            {
                "index_code": "000300.XSHG+000905.XSHG",
                "symbols": ["00000{}.XSHG".format(index) for index in range(60)],
                "symbol_count": 60,
                "start": "2020-01-02",
                "end": "2024-12-31",
                "field": "adjclose",
                "api_calls": 4,
                "rows": 70439,
            }
        ),
        encoding="utf-8",
    )
    _write_run(
        tmp_path,
        "archived",
        events=[_run_start(1, FIRST, 8)],
        report={"run_id": FIRST, "data_coverage": {"cache_root": str(cache)}},
    )
    entry = resolve_run(tmp_path, "archived/sidecar")
    assert entry is not None
    status = status_for(entry)
    assert status["universe"]["symbol_count"] == 60
    assert status["universe"]["index_code"] == "000300.XSHG+000905.XSHG"
    assert status["universe"]["source"] == "cache", "read now, not measured at run time"
    assert status["universe"]["run_id"] == FIRST


def test_the_alias_is_never_read_as_a_count(tmp_path: Path) -> None:
    """The alias says which book was traded, not how big it was.

    An older sample run carries the same alias as a full-index one, so a count
    taken from the alias would report the sample's sixty names as a universe
    of five thousand.
    """

    _write_run(tmp_path, "alias", events=[_run_start(1, FIRST, 8)])
    entry = resolve_run(tmp_path, "alias/sidecar")
    assert entry is not None
    status = status_for(entry)
    assert status["universe"] is None


def test_a_run_records_the_size_of_the_universe_it_scored_against(
    tmp_path: Path,
) -> None:
    """The run's own opening carries the measured size, and keeps the alias.

    The report carries it too, but the report is only written when the run
    ends, and a viewer watching a run that is still going has nothing else to
    read.
    """

    cache = synthetic_cache(
        tmp_path / "cache",
        symbols=tuple("S{:03d}.XSHE".format(index) for index in range(12)),
        dates=pd.bdate_range("2023-01-02", "2024-12-31"),
        seed=11,
    )
    directory = tmp_path / "run"
    directory.mkdir()
    run_search(
        cache=cache,
        sidecar_dir=directory,
        total_credits=2,
        continue_existing=False,
        auto_wire_proposals=False,
        # The subject here is the run's opening, not the proposal layer: with
        # the chain on this run would block in a live model call.
        agent_chain=False,
        journal_enabled=True,
        seed=3,
    )
    events = read_events(journal_path(directory))
    start = events[0]
    assert start["event"] == EVENT_RUN_START
    assert start["universe"] == "csi_all", "the alias the tree trades under is unchanged"
    assert start["universe_symbol_count"] == 12
    assert start["universe_index_code"] == "synthetic"


def test_the_page_shows_the_measured_names_next_to_the_alias() -> None:
    """The header keeps the alias and adds the size of the book behind it."""

    preamble = (
        "state.status = {run_id: 'search_one', universe: {symbol_count: 5192,"
        " index_code: '000985.XSHG', run_id: 'search_one', source: 'run_start'}};\n"
    )
    shown = _viewer(
        "measuredUniverse({source: 'journal', runStart: {universe: 'csi_all',"
        " run_id: 'search_one'}})",
        preamble=preamble,
    )
    assert shown["text"] == "5192 \u00b7 000985.XSHG"

    unknown = _viewer(
        "measuredUniverse({source: 'journal', runStart: {universe: 'csi_all'}})",
        preamble="state.status = null;\n",
    )
    assert unknown["text"] == "\u2014", "an unmeasured universe is a dash and not a zero"

    # A run that is still going has no report yet, so the number comes from the
    # run's own opening until the server has caught up.
    from_event = _viewer(
        "measuredUniverse({source: 'journal', runStart: {universe: 'csi_all',"
        " universe_symbol_count: 5192, universe_index_code: '000985.XSHG'}})",
        preamble="state.status = null;\n",
    )
    assert from_event["text"] == "5192 \u00b7 000985.XSHG"


def test_the_names_belong_to_the_run_under_the_cursor() -> None:
    """Each run's own size of universe, and not the newest run's.

    The two runs of a continuation are not scored against the same book, so
    the count of the newer one says nothing about the older one.
    """

    status = {
        "run_id": SECOND,
        "universe": {
            "symbol_count": 5192,
            "index_code": "000985.XSHG",
            "run_id": SECOND,
            "source": "run_start",
        },
    }
    preamble = (
        _events_preamble(CONTINUED_MEASURED)
        + "state.view = 'replay';\n"
        + "state.status = " + json.dumps(status) + ";\n"
    )
    first = _viewer(
        "measuredUniverse(replayEvents(EVENTS, 3, 'root'))", preamble=preamble
    )
    assert first["text"] == "60 \u00b7 000300.XSHG+000905.XSHG"

    second = _viewer(
        "measuredUniverse(replayEvents(EVENTS, 6, 'root'))", preamble=preamble
    )
    assert second["text"] == "5192 \u00b7 000985.XSHG"

    live = _viewer(
        "measuredUniverse(replayEvents(EVENTS, 7, 'root'))",
        preamble=preamble.replace("state.view = 'replay';", "state.view = 'live';"),
    )
    assert live["text"] == "5192 \u00b7 000985.XSHG"


def test_a_historical_run_that_recorded_nothing_shows_a_dash() -> None:
    """The newest run's count is not the older run's count."""

    status = {
        "run_id": SECOND,
        "universe": {
            "symbol_count": 5192,
            "index_code": "000985.XSHG",
            "run_id": SECOND,
            "source": "run_start",
        },
    }
    preamble = (
        _events_preamble(CONTINUED)
        + "state.view = 'replay';\n"
        + "state.status = " + json.dumps(status) + ";\n"
    )
    first = _viewer(
        "measuredUniverse(replayEvents(EVENTS, 3, 'root'))", preamble=preamble
    )
    assert first["text"] == "\u2014", "the older run recorded no universe of its own"

    at_the_newest = _viewer(
        "measuredUniverse(replayEvents(EVENTS, 6, 'root'))", preamble=preamble
    )
    assert at_the_newest["text"] == "5192 \u00b7 000985.XSHG"


def test_a_number_read_from_the_cache_now_says_where_it_came_from() -> None:
    """A number read from the manifest now is not one measured at run time."""

    status = {
        "run_id": FIRST,
        "universe": {
            "symbol_count": 60,
            "index_code": "000300.XSHG+000905.XSHG",
            "run_id": FIRST,
            "source": "cache",
        },
    }
    preamble = "state.view = 'live';\nstate.status = " + json.dumps(status) + ";\n"
    shown = _viewer(
        "measuredUniverse({source: 'journal', runStart: {universe: 'csi_all',"
        " run_id: 'search_first'}})",
        preamble=preamble,
    )
    assert shown["text"] == "60 \u00b7 000300.XSHG+000905.XSHG"
    assert "manifest now" in shown["title"]
    assert "not measured when the run ran" in shown["title"]


def test_the_run_id_names_the_run_under_the_cursor() -> None:
    """The sidecar holds the newer run's id, so the cursor's run names itself."""

    preamble = (
        "state.sidecar = {run_id: 'search_second'};\n"
        "state.runId = 'search_second';\n"
        "state.view = 'replay';\n"
    )
    replayed = _viewer(
        "runIdFor({source: 'journal', runStart: {run_id: 'search_first'}})",
        preamble=preamble,
    )
    assert replayed == "search_first"

    live = _viewer(
        "runIdFor({source: 'journal', runStart: {run_id: 'search_first'}})",
        preamble=preamble.replace("state.view = 'replay';", "state.view = 'live';"),
    )
    assert live == "search_second"
