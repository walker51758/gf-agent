"""Tests for the viewer server's HTTP surface.

The server is exercised over a real socket on an OS-assigned port rather than
through its handler functions, because half of what it has to get right is
protocol: the status codes the page branches on, the tail that the poll relies
on, and the one request that writes to disk.  Calling the handlers directly would
pass a server whose routes answer the wrong thing.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from rdagent.scenarios.gf_quant.strategy.search.control import (
    STATE_PAUSED,
    STATE_STOP,
    control_path,
    read_control_state,
)
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_RUN_END,
    EVENT_RUN_START,
    EVENT_STATE,
    journal_path,
)
from rdagent.scenarios.gf_quant.strategy.search.sidecar import SIDECAR_FILENAME
from rdagent.scenarios.gf_quant.strategy.search.viewer.server import (
    STALLED_AFTER_SECONDS,
    discover_runs,
    journal_events,
    make_server,
    resolve_run,
    status_for,
)


def _node(node_id: str, parent: str | None, *, depth: int = 1, children=None) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "parent": parent,
        "path": [f"add_factor:{node_id}"],
        "depth": depth,
        "factor_names": ["alpha", "beta"],
        "config_hash": f"hash-{node_id}",
        "signal": {"standardize": "zscore"},
        "gating": None,
        "composition": {"top_n": 8, "weighting": "equal", "weight_cap": None},
        "visits": 2,
        "q_sum": 0.2,
        "q_sq_sum": 0.02,
        "q_valid": 2,
        "gate_passed": True,
        "gate_failures": [],
        "evaluated": True,
        "children": children or {},
        "child_labels": {key: key for key in (children or {})},
    }


def _write_run(root: Path, name: str, *, with_journal: bool = True) -> Path:
    """A run directory holding a three-node tree and, optionally, its journal."""

    directory = root / name / "sidecar"
    directory.mkdir(parents=True)
    nodes = [
        _node("root", None, depth=0),
        _node("n0001", "root", children={"add_factor:beta": "n0002"}),
        _node("n0002", "n0001", depth=2),
    ]
    (directory / SIDECAR_FILENAME).write_text(
        json.dumps(
            {
                "version": 1,
                "run_id": f"search_{name}",
                "root_id": "root",
                "runs_completed": 1,
                "credits_spent_total": 2,
                "nodes": nodes,
            }
        ),
        encoding="utf-8",
    )
    if with_journal:
        lines = [
            {
                "seq": 1,
                "t": 1_700_000_000.0,
                "run_id": f"search_{name}",
                "event": EVENT_RUN_START,
                "total_credits": 12,
                "seed": 7,
                "universe": "csi_all",
                "evaluation_start": "2023-01-01",
                "evaluation_end": "2023-12-31",
            },
            {
                "seq": 2,
                "t": 1_700_000_001.0,
                "run_id": f"search_{name}",
                "event": "expand",
                "parent_id": "root",
                "node_id": "n0001",
                "depth": 1,
                "taken": {"label": "add_factor:alpha", "kind": "add_factor", "detail": "", "prior": 1.0},
                "offered": [{"label": "add_factor:alpha", "kind": "add_factor", "detail": "", "prior": 1.0}],
            },
            {
                "seq": 3,
                "t": 1_700_000_002.0,
                "run_id": f"search_{name}",
                "event": EVENT_EVALUATE,
                "node_id": "n0001",
                "q": 0.1,
                "valid_q": True,
                "gate_failures": [],
                "cached": False,
                "credits_spent": 1,
                "phi": 0.9,
                "metrics": {},
            },
        ]
        journal_path(directory).write_text(
            "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
        )
    return directory


def _assign_continuation(directory: Path, run_id: str) -> None:
    """Re-label a fixture directory's journal as belonging to a later run.

    That is the state a continuation run leaves behind: the sidecar still holds
    the tree the previous run finished with, while the journal opens on the new
    run.  Relabelling the journal is the whole of the difference, so the sidecar
    ends up recording an earlier run id than the journal's newest event -- which
    is exactly the relationship the server has to notice.
    """

    lines = []
    for raw in journal_path(directory).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        event = json.loads(raw)
        event["run_id"] = run_id
        lines.append(json.dumps(event))
    journal_path(directory).write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def served(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    # ``journalled`` has been re-run, so its sidecar (search_journalled) is stale
    # against its journal (search_later); ``legacy`` is the plain shape, a sidecar
    # with no journal at all.  Between them the fixture covers both of the ways a
    # tree is served, and the one way it is withheld.
    _assign_continuation(_write_run(root, "journalled"), "search_later")
    _write_run(root, "legacy", with_journal=False)

    server = make_server(root=root, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}", root
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _get(base: str, path: str) -> tuple[int, Any]:
    try:
        with urlopen(base + path, timeout=10) as response:
            body = response.read().decode("utf-8")
            return response.status, body
    except HTTPError as error:
        return error.code, error.read().decode("utf-8")


def _post(base: str, path: str, payload: Any) -> tuple[int, Any]:
    request = Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _json(base: str, path: str) -> Any:
    status, body = _get(base, path)
    assert status == 200, body
    return json.loads(body)


# ---- static assets ---------------------------------------------------------


def test_the_page_and_its_assets_are_served(served) -> None:
    base, _root = served
    status, body = _get(base, "/")
    assert status == 200 and "<html" in body.lower()
    for route, marker in (("/viewer.css", ".btn"), ("/viewer.js", "function")):
        status, body = _get(base, route)
        assert status == 200, route
        assert marker in body


def test_an_unknown_route_is_a_json_404(served) -> None:
    base, _root = served
    status, body = _get(base, "/api/nope")
    assert status == 404
    assert json.loads(body)["error"]


# ---- run discovery ---------------------------------------------------------


def test_runs_are_listed_with_the_metadata_the_picker_needs(served) -> None:
    base, _root = served
    payload = _json(base, "/api/runs")
    by_id = {entry["id"]: entry for entry in payload["runs"]}
    assert set(by_id) == {"journalled/sidecar", "legacy/sidecar"}
    assert by_id["journalled/sidecar"]["has_journal"] is True
    assert by_id["legacy/sidecar"]["has_journal"] is False
    assert by_id["journalled/sidecar"]["nodes"] == 3


def test_a_stale_sidecar_is_not_served_as_the_current_tree(served) -> None:
    """A sidecar from an earlier run is withheld, not handed out as current.

    The ``served`` fixture's ``journalled`` directory has been re-run: its sidecar
    records ``search_journalled`` while its journal's newest events carry
    ``search_later``, so the sidecar describes a tree the journal has moved past.
    The assertion is that the three stale nodes never reach the page -- the
    response says there is no current tree, and carries no ``nodes`` key that an
    empty list could be mistaken for.
    """

    base, _root = served
    status, body = _get(base, "/api/tree?run=journalled%2Fsidecar")
    assert status == 200, body
    payload = json.loads(body)
    assert payload["available"] is False
    assert "predates" in payload["reason"]
    assert "nodes" not in payload, "the earlier run's nodes must not be handed out"


def test_a_sidecar_on_its_own_is_served_verbatim(served) -> None:
    """The legacy shape: a finished tree with no journal beside it, no question asked."""

    base, _root = served
    payload = _json(base, "/api/tree?run=legacy%2Fsidecar")
    assert payload["run_id"] == "search_legacy"
    assert [node["node_id"] for node in payload["nodes"]] == ["root", "n0001", "n0002"]


def test_an_unknown_run_is_a_404(served) -> None:
    base, _root = served
    status, _body = _get(base, "/api/tree?run=nope%2Fsidecar")
    assert status == 404


def test_a_run_id_cannot_escape_the_root(served) -> None:
    """The one write this server performs is confined to the root it was given."""

    base, _root = served
    for escape in ("..%2F..%2F..%2Fetc", "%2F..%2F..", "..%2F..%2Ftemp"):
        status, _body = _get(base, f"/api/tree?run={escape}")
        assert status == 404, escape


# ---- the event tail --------------------------------------------------------


def test_the_tail_returns_only_what_the_caller_has_not_seen(served) -> None:
    base, _root = served
    everything = _json(base, "/api/events?run=journalled%2Fsidecar&since=-1")
    assert [event["seq"] for event in everything["events"]] == [1, 2, 3]

    tail = _json(base, "/api/events?run=journalled%2Fsidecar&since=2")
    assert [event["seq"] for event in tail["events"]] == [3]
    assert tail["seq"] == 3


def test_a_legacy_run_still_serves_its_tree_and_an_empty_tail(served) -> None:
    base, _root = served
    payload = _json(base, "/api/events?run=legacy%2Fsidecar&since=-1")
    assert payload["events"] == []
    assert payload["status"]["state"] == "idle"
    assert _json(base, "/api/tree?run=legacy%2Fsidecar")["nodes"]


# ---- status ----------------------------------------------------------------


def test_status_reports_a_finished_run(tmp_path: Path) -> None:
    directory = _write_run(tmp_path, "done")
    target = journal_path(directory)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 4,
                    "t": 1_700_000_003.0,
                    "run_id": "search_done",
                    "event": EVENT_RUN_END,
                    "nodes": 3,
                    "evaluations": 1,
                    "cache_hits": 0,
                    "best_node": "n0001",
                    "credits": {"total": 12, "spent": 1, "remaining": 11, "phi": 0.9167},
                    "stopped": False,
                }
            )
            + "\n"
        )
    entry = discover_runs(tmp_path)[0]
    status = status_for(entry)

    assert status["state"] == "finished"
    assert status["best_node"] == "n0001"
    assert status["credits"]["spent"] == 1
    assert status["credits"]["phi"] == pytest.approx(11 / 12)


def test_status_distinguishes_a_stopped_run(tmp_path: Path) -> None:
    directory = _write_run(tmp_path, "halted")
    with journal_path(directory).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 4,
                    "t": 1_700_000_003.0,
                    "run_id": "search_halted",
                    "event": EVENT_RUN_END,
                    "nodes": 3,
                    "evaluations": 1,
                    "cache_hits": 0,
                    "best_node": None,
                    "credits": {"total": 12, "spent": 1},
                    "stopped": True,
                }
            )
            + "\n"
        )
    assert status_for(discover_runs(tmp_path)[0])["state"] == "stopped"


def test_status_reports_a_paused_run(tmp_path: Path) -> None:
    directory = _write_run(tmp_path, "held")
    with journal_path(directory).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 4,
                    "t": 1_700_000_003.0,
                    "run_id": "search_held",
                    "event": EVENT_STATE,
                    "state": "paused",
                }
            )
            + "\n"
        )
    status = status_for(discover_runs(tmp_path)[0])
    assert status["state"] == "paused"
    assert status["control"] == "running"  # nobody asked for the pause via the file


def test_status_counts_the_credits_of_only_the_latest_run(tmp_path: Path) -> None:
    """The journal accumulates; an unscoped scan would report run one forever."""

    directory = _write_run(tmp_path, "continued")
    first = [
        line
        for line in journal_path(directory).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replayed = []
    for index, line in enumerate(first):
        event = json.loads(line)
        event["run_id"] = "search_earlier"
        replayed.append(event)
    with journal_path(directory).open("w", encoding="utf-8") as handle:
        for event in replayed:
            handle.write(json.dumps(event) + "\n")
        for line in first:
            handle.write(line + "\n")

    status = status_for(discover_runs(tmp_path)[0])
    assert status["evaluations"] == 1
    assert status["credits"]["spent"] == 1


# ---- control ---------------------------------------------------------------


def test_posting_a_control_state_writes_the_file(served) -> None:
    base, root = served
    status, payload = _post(base, "/api/control", {"run": "journalled/sidecar", "state": "paused"})
    assert status == 200, payload
    assert payload["ok"] is True and payload["state"] == STATE_PAUSED
    assert read_control_state(control_path(root / "journalled" / "sidecar")) == STATE_PAUSED


def test_posting_stop_writes_the_stop_state(served) -> None:
    base, root = served
    status, _payload = _post(base, "/api/control", {"run": "journalled/sidecar", "state": STATE_STOP})
    assert status == 200
    assert read_control_state(control_path(root / "journalled" / "sidecar")) == STATE_STOP


def test_an_unknown_control_state_is_refused(served) -> None:
    base, _root = served
    status, payload = _post(base, "/api/control", {"run": "journalled/sidecar", "state": "detonate"})
    assert status == 400
    assert "state must be one of" in payload["error"]


def test_control_for_an_unknown_run_is_refused(served) -> None:
    base, _root = served
    status, _payload = _post(base, "/api/control", {"run": "nope/sidecar", "state": "paused"})
    assert status == 404


def test_control_cannot_be_aimed_outside_the_root(served) -> None:
    base, root = served
    status, _payload = _post(base, "/api/control", {"run": "../../elsewhere", "state": STATE_STOP})
    assert status == 404
    assert not control_path(root.parent).exists()


# ---- a live run that has not written its tree yet ---------------------------
# The sidecar is written once, after the loop returns; the journal is written and
# flushed from the run's first event.  So a run has a journal for its whole life
# and a sidecar for none of it until the moment it ends -- and a viewer that keyed
# on the sidecar would be blind for exactly the period it exists to cover.


def _live_run(root: Path, name: str, run_id: str, *, events: int = 4) -> Path:
    """A directory holding a journal and nothing else: a run still in flight."""

    directory = root / name / "sidecar"
    directory.mkdir(parents=True)
    lines = [
        {
            "seq": 1,
            "t": 1_700_000_000.0,
            "run_id": run_id,
            "event": EVENT_RUN_START,
            "total_credits": 20,
            "seed": 3,
            "universe": "csi_all",
            "evaluation_start": "2023-01-01",
            "evaluation_end": "2023-12-31",
            "root_id": "root",
        }
    ]
    for index in range(2, events + 1):
        lines.append(
            {
                "seq": index,
                "t": 1_700_000_000.0 + index,
                "run_id": run_id,
                "event": "expand",
                "parent_id": "root",
                "node_id": f"n{index - 1:04d}",
                "depth": 1,
                "taken": {"label": f"add_factor:f{index}", "kind": "add_factor", "detail": "", "prior": 1.0},
                "offered": [],
                "offered_truncated": False,
            }
        )
    journal_path(directory).write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    return directory


@pytest.fixture
def served_live(tmp_path: Path):
    """One fresh journalled run and nothing else, served over a real socket."""

    root = tmp_path / "root"
    root.mkdir()
    _live_run(root, "fresh", "search_fresh")
    server = make_server(root=root, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}", root
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_a_journal_with_no_sidecar_is_discovered_and_resolves(tmp_path: Path) -> None:
    """The defect: a directory with a journal and no tree yet is a run."""

    directory = _live_run(tmp_path, "fresh", "search_fresh")
    entries = discover_runs(tmp_path)
    assert [entry.id for entry in entries] == ["fresh/sidecar"]
    assert entries[0].has_journal is True
    assert entries[0].sidecar is None

    resolved = resolve_run(tmp_path, "fresh/sidecar")
    assert resolved is not None
    assert resolved.journal == journal_path(directory)
    assert resolved.sidecar is None
    assert resolved.has_journal is True


def test_a_journal_only_run_names_itself_from_the_journal(tmp_path: Path) -> None:
    """With no sidecar there is no id to read, and the picker still shows one."""

    _live_run(tmp_path, "fresh", "search_fresh")
    entry = discover_runs(tmp_path)[0]
    assert entry.sidecar is None
    assert entry.run_id == "search_fresh"


def test_an_empty_directory_is_still_not_a_run(tmp_path: Path) -> None:
    """The fix must widen the marker set, not drop the requirement."""

    (tmp_path / "not_a_run").mkdir()
    assert discover_runs(tmp_path) == []
    assert resolve_run(tmp_path, "not_a_run") is None


def test_a_live_run_appears_in_the_picker_over_http(served_live) -> None:
    base, _root = served_live
    payload = _json(base, "/api/runs")
    assert [entry["id"] for entry in payload["runs"]] == ["fresh/sidecar"]
    entry = payload["runs"][0]
    assert entry["has_journal"] is True
    assert entry["sidecar"] is None


def test_a_journal_only_run_serves_its_events_rather_than_404(served_live) -> None:
    base, _root = served_live
    payload = _json(base, "/api/events?run=fresh%2Fsidecar&since=-1")
    assert [event["seq"] for event in payload["events"]] == [1, 2, 3, 4]
    assert payload["seq"] == 4
    assert payload["status"]["state"] == "running"
    assert payload["status"]["nodes"] == 3


def test_the_tree_of_a_journal_only_run_is_not_presented_as_current(served_live) -> None:
    """No tree on disk means no tree served -- never an empty-looking success."""

    base, _root = served_live
    status, body = _get(base, "/api/tree?run=fresh%2Fsidecar")
    assert status == 200, body
    payload = json.loads(body)
    assert payload["available"] is False
    assert "not written" in payload["reason"]
    assert "nodes" not in payload, "an empty node list would read on screen as a real, empty tree"


def test_the_two_withheld_tree_reasons_are_distinguishable(tmp_path: Path) -> None:
    """One response shape, two situations, and a reader can still tell them apart.

    "Nothing has been written yet" and "what is on disk belongs to an earlier run"
    need the same answer to the page -- there is no current tree -- but they are
    different facts, and a payload that conflated them would leave whoever is
    debugging a re-run with no way to see what the server actually decided.
    """

    root = tmp_path / "root"
    root.mkdir()
    _live_run(root, "fresh", "search_fresh")
    _assign_continuation(_write_run(root, "stale"), "search_later")

    server = make_server(root=root, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        base = f"http://{host}:{port}"
        fresh = json.loads(_get(base, "/api/tree?run=fresh%2Fsidecar")[1])
        stale = json.loads(_get(base, "/api/tree?run=stale%2Fsidecar")[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)

    # Same shape for both, so the page has one code path ...
    assert fresh["available"] is False and stale["available"] is False
    assert "nodes" not in fresh and "nodes" not in stale
    # ... and different wording, so a reader can tell which situation it is.
    assert fresh["reason"] != stale["reason"]
    assert "not written" in fresh["reason"]
    assert "predates" in stale["reason"]


def test_a_continuation_run_does_not_serve_the_previous_runs_tree(tmp_path: Path) -> None:
    """The verifier's exact finding: 5 nodes reported while 52 were live.

    The directory was used before, so a sidecar from the earlier run sits beside a
    journal whose latest events belong to the new run.  The sidecar describes a
    tree this run has already moved past, so it must not be handed out as current.
    """

    directory = _write_run(tmp_path, "continued")
    sidecar_nodes = len(_json_sidecar(directory))
    assert sidecar_nodes == 3, "the fixture's finished tree is the stale one"

    with journal_path(directory).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 4,
                    "t": 1_700_000_100.0,
                    "run_id": "search_second",
                    "event": EVENT_RUN_START,
                    "total_credits": 20,
                    "seed": 3,
                    "universe": "csi_all",
                    "evaluation_start": "2023-01-01",
                    "evaluation_end": "2023-12-31",
                    "root_id": "root",
                }
            )
            + "\n"
        )
        for index in range(5, 10):
            handle.write(
                json.dumps(
                    {
                        "seq": index,
                        "t": 1_700_000_100.0 + index,
                        "run_id": "search_second",
                        "event": "expand",
                        "parent_id": "n0002",
                        "node_id": f"n{index:04d}",
                        "depth": 3,
                        "taken": {"label": "add_factor:x", "kind": "add_factor", "detail": "", "prior": 1.0},
                        "offered": [],
                        "offered_truncated": False,
                    }
                )
                + "\n"
            )

    entry = resolve_run(tmp_path, "continued/sidecar")
    assert entry is not None
    status = status_for(entry)
    assert status["nodes"] == 5, "the live replay, not the sidecar's 3"
    assert status["state"] == "running", "the newer run has not ended"

    server = make_server(root=tmp_path, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        code, body = _get(f"http://{host}:{port}", "/api/tree?run=continued%2Fsidecar")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)

    assert code == 200, body
    payload = json.loads(body)
    assert payload["available"] is False
    assert "predates" in payload["reason"]
    assert "nodes" not in payload, "the previous run's tree must not be handed out"


def _json_sidecar(directory: Path) -> list[dict[str, Any]]:
    return json.loads((directory / SIDECAR_FILENAME).read_text(encoding="utf-8"))["nodes"]


def test_a_finished_runs_own_sidecar_is_still_served(tmp_path: Path) -> None:
    """The stale-tree rule must not withhold a tree that is exactly current.

    The journal's newest run is the run the sidecar was written for, so the
    sidecar is the tree that run ended with and nothing has moved past it.
    """

    directory = _write_run(tmp_path, "settled")
    with journal_path(directory).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 4,
                    "t": 1_700_000_003.0,
                    "run_id": "search_settled",
                    "event": EVENT_RUN_END,
                    "nodes": 3,
                    "evaluations": 1,
                    "cache_hits": 0,
                    "best_node": "n0001",
                    "credits": {"total": 12, "spent": 1},
                    "stopped": False,
                }
            )
            + "\n"
        )

    entry = resolve_run(tmp_path, "settled/sidecar")
    assert entry is not None
    assert status_for(entry)["state"] == "finished"

    server = make_server(root=tmp_path, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        payload = _json(f"http://{host}:{port}", "/api/tree?run=settled%2Fsidecar")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)

    assert payload["run_id"] == "search_settled"
    assert [node["node_id"] for node in payload["nodes"]] == ["root", "n0001", "n0002"]


# ---- liveness is the run bracket, not the clock -----------------------------


def test_a_slow_run_still_reads_as_running(tmp_path: Path) -> None:
    """A proposal round can outlast the stall window.  The run is still a run."""

    stale = time.time() - STALLED_AFTER_SECONDS * 10
    directory = _live_run(tmp_path, "slow", "search_slow")
    lines = []
    for raw in journal_path(directory).read_text(encoding="utf-8").splitlines():
        event = json.loads(raw)
        event["t"] = stale
        lines.append(json.dumps(event))
    journal_path(directory).write_text("\n".join(lines) + "\n", encoding="utf-8")

    status = status_for(resolve_run(tmp_path, "slow/sidecar"))
    assert status["state"] == "running"
    # ...and the age is still reported, as the thing it honestly measures.
    assert status["stalled"] is True
    assert status["since_last_event"] > STALLED_AFTER_SECONDS


def test_a_run_with_no_start_event_does_not_read_as_running(tmp_path: Path) -> None:
    """A killed process leaves a headless journal; it must not claim to be alive."""

    directory = _live_run(tmp_path, "headless", "search_headless")
    lines = [
        json.loads(raw)
        for raw in journal_path(directory).read_text(encoding="utf-8").splitlines()
    ]
    kept = [line for line in lines if line["event"] != EVENT_RUN_START]
    journal_path(directory).write_text(
        "\n".join(json.dumps(line) for line in kept) + "\n", encoding="utf-8"
    )

    for line in kept:
        line["t"] = time.time()  # freshly written, so the clock alone would say running
    journal_path(directory).write_text(
        "\n".join(json.dumps(line) for line in kept) + "\n", encoding="utf-8"
    )
    status = status_for(resolve_run(tmp_path, "headless/sidecar"))
    assert status["state"] == "idle"


# ---- the journal read is cached on the file's own identity ------------------


def test_journal_events_are_reparsed_only_when_the_file_changes(tmp_path: Path) -> None:
    directory = _live_run(tmp_path, "cached", "search_cached")
    path = journal_path(directory)

    first = journal_events(path)
    assert [event["seq"] for event in first] == [1, 2, 3, 4]
    assert journal_events(path) is first, "an unchanged file must not be re-parsed"

    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 5,
                    "t": 1_700_000_100.0,
                    "run_id": "search_cached",
                    "event": "expand",
                    "parent_id": "root",
                    "node_id": "n0009",
                    "depth": 1,
                    "taken": {"label": "add_factor:z", "kind": "add_factor", "detail": "", "prior": 1.0},
                    "offered": [],
                    "offered_truncated": False,
                }
            )
            + "\n"
        )

    grown = journal_events(path)
    assert [event["seq"] for event in grown] == [1, 2, 3, 4, 5]


def test_a_continuation_append_is_reflected_through_the_cache(tmp_path: Path) -> None:
    """The cache must key on the file, not on a run: a second run appends to the same one."""

    directory = _write_run(tmp_path, "continued", with_journal=False)
    assert journal_events(journal_path(directory)) == []

    journal_path(directory).write_text(
        json.dumps(
            {
                "seq": 1,
                "t": 1_700_000_100.0,
                "run_id": "search_second",
                "event": EVENT_RUN_START,
                "total_credits": 20,
                "root_id": "root",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    events = journal_events(journal_path(directory))
    assert [event["run_id"] for event in events] == ["search_second"]
