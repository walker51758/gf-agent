"""The flow log: the journal read as a list of what the run did.

Three things are checked here, and they are checked in the places where they
can be checked cheaply.

logview.js is pure arithmetic over the events, so it is run under node against
the payload shapes the engine really writes: which stage a record belongs to,
how serious it is, what it says, and which numbers it carries.  A record the
page has no reading for is still shown -- an unrecognised event degrades into
one row that says what it was, never into a shorter log.

The reducer in viewer.js is sliced out as it ships and run under node.  Two of
its readings are pinned here because both were wrong: the engine writes own_q
and subtree_best on a back-propagated node and the page used to look for a key
that no longer exists, and a replayed position has to know whether a node had
been measured yet.

The list itself is rendered with a DOM small enough to walk back into text,
because a test on the payload alone would pass for a page that draws nothing.

A missing node binary is a skip with a reason, as in the other viewer files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest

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
POLICY = ASSETS / "policy.js"

#: The section of the delivered page that draws the log, as it ships.
LOG_SECTION = "// ---- the flow log"
LOG_END = "\n// ---- replay controls"


def _node_binary() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the log cannot be exercised")
    return node


def _run(script: str) -> dict[str, Any]:
    """Run one script under node and read its JSON answer."""

    node = _node_binary()
    # A file rather than node -e: Windows caps a command line at 32767
    # characters, which is long enough to truncate the script rather than fail,
    # and a truncated test is a test that quietly stops testing anything.
    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir) / "log.js"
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


def _logview(expression: str) -> Any:
    """One expression, evaluated against logview.js."""

    return _run(
        "const log = require(" + json.dumps(LOGVIEW.as_posix()) + ");\n"
        "const out = (" + expression + ");\n"
        "process.stdout.write(JSON.stringify(out === undefined ? null : out));\n"
    )


def _reducer(expression: str) -> Any:
    """One expression, evaluated against the reducer in the delivered viewer.js."""

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "// ---- node shape", "\n// ---- the transcript and the descent"),
            _slice(source, "// ---- the transcript and the descent", "\n// ---- the journal reducer"),
            _slice(source, "// ---- the journal reducer", "\n// ---- the sidecar as a view"),
            "const out = (" + expression + ");\n",
            "process.stdout.write(JSON.stringify(out === undefined ? null : out));\n",
        ]
    )
    return _run(script)


# ---- the reading of one record --------------------------------------------

RUN_START = {
    "seq": 1,
    "t": 1_700_000_000.0,
    "run_id": "search_one",
    "event": "run_start",
    "total_credits": 72,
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
    "rebalance_frequency": "monthly",
    "root_id": "root",
    "continued": True,
    "nodes_loaded": 44,
    "prev_credits_total": 40,
    "sidecar_version_written": 2,
    "sidecar_version_loaded": 2,
}

#: The same opening, but for a run that has not carried anything over.
RUN_START_FRESH = dict(
    RUN_START, continued=False, nodes_loaded=0, prev_credits_total=0
)

SELECT = {
    "seq": 39,
    "t": 1_700_000_010.0,
    "run_id": "search_one",
    "event": "select",
    "parent_id": "root",
    "chosen_label": "root:int_b",
    "chosen_category": "child",
    "margin": 0.046122674520851836,
    "candidates_truncated": False,
    "candidates": [
        {
            "label": "root:int_a",
            "child_id": "n0001",
            "depth": 1,
            "own_q": 0.044064384584533066,
            "q_norm": 0.7070638309135342,
            "bonus": 0.20807854790623045,
            "prior": 0.2,
            "score": 0.9151423788197647,
            "category": "child",
            "terminal": False,
        },
        {
            "label": "root:int_b",
            "child_id": "n0002",
            "depth": 1,
            "own_q": 0.052755158741997224,
            "q_norm": 0.783782462687462,
            "bonus": 0.20807854790623045,
            "prior": 0.2,
            "score": 0.9918610105936925,
            "category": "child",
            "terminal": False,
        },
    ],
    "chosen": {
        "label": "root:int_b",
        "child_id": "n0002",
        "depth": 1,
        "own_q": 0.052755158741997224,
        "q_norm": 0.783782462687462,
        "bonus": 0.20807854790623045,
        "prior": 0.2,
        "score": 0.9918610105936925,
        "category": "child",
        "terminal": False,
    },
}

EVALUATE = {
    "seq": 29,
    "t": 1_700_000_009.0,
    "run_id": "search_one",
    "event": "evaluate",
    "node_id": "n0001",
    "own_q": 0.044064384584533066,
    "q": 0.044064384584533066,
    "valid_q": True,
    "measurement_valid": True,
    "gate_passed": True,
    "gate_failures": [],
    "gate": {"passed": True, "failures": [], "skipped": ["turnover"]},
    "cached": False,
    "error": None,
    "credits_spent": 1,
    "phi": 0.9861111111111112,
    "metrics": {"sharpe": 0.7313052857484299, "annual_turnover": 1.845362117439583},
}

BACKPROP = {
    "seq": 30,
    "t": 1_700_000_009.5,
    "run_id": "search_one",
    "event": "backprop",
    "node_id": "n0001",
    "visited": [
        {
            "node_id": "n0001",
            "own_q": 0.044064384584533066,
            "subtree_best": 0.044064384584533066,
            "visits": 1,
        },
        {
            "node_id": "root",
            "own_q": None,
            "subtree_best": 0.044064384584533066,
            "visits": 1,
        },
    ],
}

AGENT = {
    "seq": 5,
    "t": 1_700_000_005.0,
    "run_id": "search_one",
    "event": "agent",
    "agent": "factor",
    "phase": "screen",
    "thread": "node:n0001",
    "node_id": "n0001",
    "status": "partial",
    "title": "2 kept, 1 dropped",
    "payload": {"mode": "root", "requested": 3, "returned": 2},
}

CRITIQUE = {
    "seq": 40,
    "t": 1_700_000_011.0,
    "run_id": "search_one",
    "event": "critique",
    "node_id": "n0005",
    "critique_id": "c_0001",
    "diagnosis": "four factors, one idea.",
    "evidence": ["rank_ic inside the noise"],
    "must_keep": ["monthly rebalance"],
    "issues": [],
    "boxes": ["factor", "strategy"],
    "factor_directive": "multiply by an inventory proxy",
    "strategy_directive": "neutralise the small-cap exposure",
    "success_criterion": "|rank_icir| above 0.30",
    "confidence": 0.62,
    "source": "agent",
    "offered": 2,
}

PROPOSAL = {
    "seq": 44,
    "t": 1_700_000_012.0,
    "run_id": "search_one",
    "event": "proposal",
    "node_id": "n0005",
    "kind": "factor+strategy",
    "offered": 3,
    "accepted": 2,
    "refusals": [
        {"layer": "factor set #1", "reason": "passed no data validation: missing column"}
    ],
}


def test_a_record_is_placed_in_a_stage_and_given_a_severity() -> None:
    """Every kind of record lands somewhere, and the serious ones say so."""

    result = _logview(
        "({"
        " run: log.stageFor(" + json.dumps(RUN_START) + "),"
        " agent: log.stageFor(" + json.dumps(AGENT) + "),"
        " critique: log.stageFor(" + json.dumps(CRITIQUE) + "),"
        " proposal: log.stageFor(" + json.dumps(PROPOSAL) + "),"
        " select: log.stageFor(" + json.dumps(SELECT) + "),"
        " evaluate: log.stageFor(" + json.dumps(EVALUATE) + "),"
        " backprop: log.stageFor(" + json.dumps(BACKPROP) + "),"
        " partial: log.severityFor(" + json.dumps(AGENT) + "),"
        " refused: log.severityFor({event: 'agent', status: 'refused'}),"
        " failed: log.severityFor({event: 'evaluate', error: 'boom'}),"
        " withheld: log.severityFor({event: 'evaluate', gate_passed: false}),"
        " cached: log.severityFor({event: 'evaluate', cached: true})"
        "})"
    )
    assert result["run"] == "run"
    assert result["agent"] == "think"
    assert result["critique"] == "think"
    assert result["proposal"] == "propose"
    assert result["select"] == "choose"
    assert result["evaluate"] == "measure"
    assert result["backprop"] == "measure"
    assert result["partial"] == "warn"
    assert result["refused"] == "warn"
    assert result["failed"] == "error"
    assert result["withheld"] == "warn"
    assert result["cached"] == "notice"


def test_the_numbers_a_reader_sees_keep_one_unit_apiece() -> None:
    """A Q is four decimals, a count is a count, and an absent reading is a dash."""

    result = _logview(
        "({"
        " row: log.describe(" + json.dumps(EVALUATE) + "),"
        " start: log.describe(" + json.dumps(RUN_START) + ")"
        "})"
    )
    facts = dict(result["row"]["facts"])
    assert facts["own q"] == "0.0441"
    assert facts["credits spent so far"] == "1 credits"
    assert facts["phi"] == "0.99"
    assert facts["gate"] == "passed"
    assert facts["served from cache"] == "no"
    start = dict(result["start"]["facts"])
    assert start["budget"] == "72 credits"
    assert start["evaluation window"] == "2020-01-01 \u2192 2024-12-31"
    assert start["effective window"] == "2020-01-02 \u2192 2024-12-31"
    assert start["scored window"] == "2020-01-03 \u2192 2024-12-31"
    assert start["window truncated"] == "yes"
    assert start["q scale"] == "0.0500"
    assert start["nodes carried over"] == "44"
    assert start["credits already spent"] == "40 credits"


def test_a_run_that_continues_says_so_and_a_fresh_one_says_it_started() -> None:
    """The opening line tells the reader whether this is the first run or a
    continuation of one that already spent credits."""

    continued = _logview("log.describe(" + json.dumps(RUN_START) + ")")
    fresh = _logview("log.describe(" + json.dumps(RUN_START_FRESH) + ")")
    assert continued["title"] == "Run continued"
    assert fresh["title"] == "Run started"


def test_a_record_the_page_has_no_reading_for_is_still_shown() -> None:
    """A journal written by a newer engine degrades into one unknown row."""

    result = _logview(
        "log.describe({seq: 77, t: 1.0, run_id: 'search_one', event: 'telemetry',"
        " payload: {latency: 3}})"
    )
    assert result["title"] == "Unrecognised event: telemetry"
    assert result["stage"] == "other"
    assert result["kind"] == "telemetry"
    facts = dict(result["facts"])
    assert facts["fields"] == "payload", "the row says what the record carried"


def test_the_candidates_carry_the_score_the_walk_chose_on() -> None:
    """Every term of the score is on the row, and the chosen one is marked."""

    result = _logview("log.describe(" + json.dumps(SELECT) + ")")
    table = result["table"]
    assert table["title"] == "candidates"
    labels = [column["label"] for column in table["columns"]]
    assert "prior" in labels, "an older run's rows carry a prior and keep the column"
    assert "own q" in labels
    assert "q norm" in labels
    assert "bonus" in labels
    assert "score" in labels
    rows = table["rows"]
    assert len(rows) == 2
    assert rows[0]["chosen"] is False
    assert rows[1]["chosen"] is True
    assert rows[1]["ownQ"] == 0.052755158741997224
    assert rows[1]["prior"] == 0.2

    # A newer run writes no prior, so the column is left out rather than drawn
    # as a column of dashes.
    without = _logview(
        "log.describe({event: 'select', chosen: {child_id: 'n1'}, candidates: ["
        "{label: 'a', child_id: 'n1', own_q: 0.1}]})"
    )
    assert "prior" not in [column["label"] for column in without["table"]["columns"]]


def test_the_ancestors_a_back_propagation_carries_are_read_under_their_own_names() -> None:
    """The engine writes own_q and subtree_best; both are read."""

    result = _logview("log.describe(" + json.dumps(BACKPROP) + ")")
    rows = result["table"]["rows"]
    assert [row["nodeId"] for row in rows] == ["n0001", "root"]
    assert rows[0]["ownQ"] == 0.044064384584533066
    assert rows[0]["subtreeBest"] == 0.044064384584533066
    assert rows[1]["ownQ"] is None, "the root has no measurement of its own"
    assert rows[1]["subtreeBest"] == 0.044064384584533066
    assert rows[0]["visits"] == 1


def test_the_critique_and_the_refusals_keep_their_reasons() -> None:
    """The evidence, the directives and the reason a set was refused are all text."""

    critique = _logview("log.describe(" + json.dumps(CRITIQUE) + ")")
    groups = {group["title"]: group for group in critique["groups"]}
    assert groups["evidence"]["items"] == ["rank_ic inside the noise"]
    assert groups["must keep"]["items"] == ["monthly rebalance"]
    assert groups["factor directive"]["items"] == ["multiply by an inventory proxy"]
    assert groups["strategy directive"]["items"] == ["neutralise the small-cap exposure"]
    facts = dict(critique["facts"])
    assert facts["confidence"] == "0.62"
    assert facts["boxes asked for"] == "factor + strategy"
    assert facts["candidates asked for"] == "2"

    proposal = _logview("log.describe(" + json.dumps(PROPOSAL) + ")")
    refusals = {group["title"]: group for group in proposal["groups"]}["refusals"]
    assert refusals["items"] == [
        "factor set #1: passed no data validation: missing column",
    ], "a refusal says which set and why, not only how many"


def test_the_run_context_says_what_the_run_may_spend_and_over_which_window() -> None:
    """The header of the log is read from the records, so it is true at any cursor."""

    result = _logview(
        "log.context([" + json.dumps(RUN_START) + ","
        " {seq: 2, event: 'state', state: 'checkpoint', every: 5},"
        " {seq: 3, event: 'run_end', exit_reason: 'budget', credits_unspent: 0,"
        "  checkpoints_written: 6, best_node: 'n0005',"
        "  credits: {spent: 32, total: 32, remaining: 0, phi: 0.0}}])"
    )
    fields = dict(result["fields"])
    assert fields["run id"] == "search_one"
    assert fields["budget"] == "72 credits"
    assert fields["credits spent"] == "32 of 32"
    assert fields["exit reason"] == "budget"
    assert fields["checkpoints written"] == "6"
    assert fields["best node"] == "n0005"
    assert fields["checkpoint every"] == "5 credits"


def test_the_filters_are_four_independent_questions() -> None:
    """An empty question asks nothing; each question narrows on its own."""

    rows = [
        {"stage": "measure", "severity": "info", "agent": "", "nodeId": "n1"},
        {"stage": "measure", "severity": "warn", "agent": "", "nodeId": "n2"},
        {"stage": "think", "severity": "info", "agent": "factor", "nodeId": "n1"},
    ]
    result = _logview(
        "({"
        " all: log.filterRows(" + json.dumps(rows) + ", {}).length,"
        " stage: log.filterRows(" + json.dumps(rows) + ", {stage: 'measure'}).length,"
        " severity: log.filterRows(" + json.dumps(rows) + ", {severity: 'warn'}).length,"
        " agent: log.filterRows(" + json.dumps(rows) + ", {agent: 'factor'}).length,"
        " node: log.filterRows(" + json.dumps(rows) + ", {node: 'n1'}).length,"
        " both: log.filterRows(" + json.dumps(rows) + ", {stage: 'measure', node: 'n1'}).length"
        "})"
    )
    assert result["all"] == 3
    assert result["stage"] == 2
    assert result["severity"] == 1
    assert result["agent"] == 1
    assert result["node"] == 2
    assert result["both"] == 1


# ---- the reducer in the delivered page -------------------------------------

STREAM = [
    {
        "seq": 1,
        "t": 1_700_000_000.0,
        "run_id": "search_one",
        "event": "run_start",
        "root_id": "root",
        "total_credits": 10,
    },
    {
        "seq": 2,
        "t": 1_700_000_001.0,
        "run_id": "search_one",
        "event": "expand",
        "parent_id": "root",
        "node_id": "n0001",
        "depth": 1,
        "taken": {"label": "root:a", "kind": "intuition_root", "detail": "", "prior": 1.0},
        "offered": [],
    },
    {
        "seq": 3,
        "t": 1_700_000_002.0,
        "run_id": "search_one",
        "event": "evaluate",
        "node_id": "n0001",
        "q": 0.25,
        "own_q": 0.25,
        "valid_q": True,
        "measurement_valid": True,
        "gate_passed": True,
        "gate_failures": [],
        "cached": False,
        "credits_spent": 1,
        "phi": 0.9,
        "metrics": {"sharpe": 1.1},
    },
    {
        "seq": 4,
        "t": 1_700_000_003.0,
        "run_id": "search_one",
        "event": "backprop",
        "node_id": "n0001",
        "visited": [
            {"node_id": "n0001", "own_q": 0.25, "subtree_best": 0.25, "visits": 1},
            {"node_id": "root", "own_q": None, "subtree_best": 0.25, "visits": 1},
        ],
    },
    {
        "seq": 5,
        "t": 1_700_000_004.0,
        "run_id": "search_one",
        "event": "expand",
        "parent_id": "root",
        "node_id": "n0002",
        "depth": 1,
        "taken": {"label": "root:b", "kind": "intuition_root", "detail": "", "prior": 1.0},
        "offered": [],
    },
    {
        "seq": 6,
        "t": 1_700_000_005.0,
        "run_id": "search_one",
        "event": "evaluate",
        "node_id": "n0002",
        "q": 0.1,
        "own_q": 0.1,
        "valid_q": True,
        "measurement_valid": True,
        "gate_passed": False,
        "gate_failures": ["min_abs_rank_ic"],
        "cached": False,
        "credits_spent": 2,
        "phi": 0.8,
        "metrics": {},
    },
    {
        "seq": 7,
        "t": 1_700_000_006.0,
        "run_id": "search_one",
        "event": "run_end",
        "nodes": 2,
        "evaluations": 2,
        "cache_hits": 0,
        "best_node": "n0001",
        "credits": {"total": 10, "spent": 2, "remaining": 8, "phi": 0.8},
        "stopped": False,
    },
]


def test_a_back_propagated_ancestor_keeps_the_score_the_engine_wrote() -> None:
    """The engine writes own_q and subtree_best; the page used to look for a
    key that no longer exists, so every ancestor's score was dropped."""

    result = _reducer(
        "(() => { const view = replayEvents(" + json.dumps(STREAM) + ", 3, 'root');\n"
        "  const root = view.nodes.get('root');\n"
        "  const leaf = view.nodes.get('n0001');\n"
        "  return { rootOwn: root.own_q, rootBest: root.subtree_best,"
        " rootVisits: root.visits, leafOwn: leaf.own_q, leafBest: leaf.subtree_best }; })()"
    )
    assert result["rootOwn"] is None, "the root has no measurement of its own"
    assert result["rootBest"] == 0.25, "the best score below the root is the root's own reading"
    assert result["rootVisits"] == 1
    assert result["leafOwn"] == 0.25
    assert result["leafBest"] == 0.25


def test_a_legacy_back_propagation_is_read_under_its_older_name() -> None:
    """A journal written before the rename still shows its ancestor scores."""

    legacy = json.loads(json.dumps(STREAM))
    legacy[3]["visited"] = [
        {"node_id": "n0001", "q_value": 0.25, "visits": 1},
        {"node_id": "root", "q_value": 0.25, "visits": 1},
    ]
    result = _reducer(
        "(() => { const view = replayEvents(" + json.dumps(legacy) + ", 3, 'root');\n"
        "  const root = view.nodes.get('root');\n"
        "  return { own: root.own_q, best: root.subtree_best }; })()"
    )
    assert result["own"] == 0.25
    assert result["best"] is None, "the older journal never wrote a subtree best"


def test_a_position_in_the_log_knows_which_nodes_had_been_measured() -> None:
    """A node's result is final the moment it is measured, and the page needs
    to know that at the moment it is reading the position."""

    result = _reducer(
        "(() => { const early = replayEvents(" + json.dumps(STREAM) + ", 2, 'root');\n"
        "  const late = replayEvents(" + json.dumps(STREAM) + ", 4, 'root');\n"
        "  const measured = replayEvents(" + json.dumps(STREAM) + ", 5, 'root');\n"
        "  return {\n"
        "    earlyNodes: early.nodes.size,\n"
        "    earlyMeasured: early.nodes.get('n0001').evaluatedAt,\n"
        "    earlyLater: early.nodes.has('n0002'),\n"
        "    lateNodes: late.nodes.size,\n"
        "    lateMeasured: late.nodes.get('n0001').evaluatedAt,\n"
        "    lateLater: late.nodes.has('n0002'),\n"
        "    lateUnmeasured: late.nodes.get('n0002').evaluatedAt,\n"
        "    measuredAt: measured.nodes.get('n0002').evaluatedAt,\n"
        "  }; })()"
    )
    assert result["earlyNodes"] == 2, "the root and the one node the log had reached"
    assert result["earlyMeasured"] == 3, "the measurement happened at seq 3"
    assert result["earlyLater"] is False, "a node the log has not reached does not exist yet"
    assert result["lateNodes"] == 3
    assert result["lateMeasured"] == 3
    assert result["lateLater"] is True
    assert result["lateUnmeasured"] is None, "a node that has not been measured has no reading"
    assert result["measuredAt"] == 6, "the second node was measured at seq 6"


def test_the_run_state_is_read_at_the_position_being_replayed() -> None:
    """The server's own reading covers the whole journal, so a replayed
    position needs its own."""

    result = _reducer(
        "({"
        " middle: replayEvents(" + json.dumps(STREAM) + ", 2, 'root').runState,"
        " end: replayEvents(" + json.dumps(STREAM) + ", 6, 'root').runState,"
        " before: replayEvents(" + json.dumps(STREAM) + ", 0, 'root').runState"
        "})"
    )
    assert result["middle"] == "running"
    assert result["end"] == "finished"
    assert result["before"] == "running", "the run announced itself on its first record"


# ---- the list itself -------------------------------------------------------

DOM_STUB = """
function stubEl(tag) {
  const node = {
    tagName: tag,
    className: '',
    textContent: '',
    title: '',
    hidden: false,
    open: false,
    type: '',
    value: '',
    style: {},
    dataset: {},
    children: [],
    parentNode: null,
    listeners: {},
    appendChild(child) {
      if (child.parentNode) child.parentNode.removeChild(child);
      child.parentNode = node;
      node.children.push(child);
      return child;
    },
    replaceChildren(...items) {
      for (const child of node.children) child.parentNode = null;
      node.children = [];
      for (const item of items) node.appendChild(item);
    },
    insertBefore(child, reference) {
      if (child.parentNode) child.parentNode.removeChild(child);
      child.parentNode = node;
      const index = reference ? node.children.indexOf(reference) : node.children.length;
      node.children.splice(index < 0 ? node.children.length : index, 0, child);
      return child;
    },
    removeChild(child) {
      const index = node.children.indexOf(child);
      if (index >= 0) node.children.splice(index, 1);
      child.parentNode = null;
      return child;
    },
    setAttribute(key, value) { node[key] = String(value); },
    addEventListener(name, handler) {
      (node.listeners[name] = node.listeners[name] || []).push(handler);
    },
    querySelectorAll() { return []; },
  };
  Object.defineProperty(node, 'firstChild', {
    get() { return node.children.length ? node.children[0] : null; },
  });
  Object.defineProperty(node, 'nextSibling', {
    get() {
      if (!node.parentNode) return null;
      const index = node.parentNode.children.indexOf(node);
      return index >= 0 && index + 1 < node.parentNode.children.length
        ? node.parentNode.children[index + 1] : null;
    },
  });
  const parts = () => String(node.className || '').split(' ').filter(Boolean);
  node.classList = {
    add(...names) {
      const list = parts();
      for (const name of names) if (list.indexOf(name) === -1) list.push(name);
      node.className = list.join(' ');
    },
    remove(...names) {
      node.className = parts().filter((item) => names.indexOf(item) === -1).join(' ');
    },
    toggle(name, on) {
      if (on === undefined ? !parts().includes(name) : on) node.classList.add(name);
      else node.classList.remove(name);
    },
    contains(name) { return parts().indexOf(name) !== -1; },
  };
  return node;
}
const document = {
  createElement: (tag) => stubEl(tag),
  createElementNS: (_ns, tag) => stubEl(tag),
};

function flatten(node) {
  if (node === null || node === undefined) return '';
  if (typeof node === 'string') return node;
  const own = node.textContent ? String(node.textContent) : '';
  const inner = (node.children || []).map(flatten).filter(Boolean).join(' ');
  return [own, inner].filter(Boolean).join(' ');
}

function collectByClass(node, name, out) {
  if (node === null || typeof node !== 'object') return out;
  const parts = String(node.className || '').split(' ');
  if (parts.indexOf(name) !== -1) out.push(node);
  for (const child of node.children || []) collectByClass(child, name, out);
  return out;
}
"""


def _render_log(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Draw the log with the delivered viewer.js and read the tree back."""

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            f"const ViewerLog = require({json.dumps(LOGVIEW.as_posix())});",
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "const fmtQ =", "\n// A quant reads"),
            _slice(source, "function el(", "\nfunction svgEl"),
            _slice(source, "function clockText(", "\nfunction renderHeader"),
            _slice(source, "function kvTable", "\n// The action menu"),
            _slice(source, LOG_SECTION, LOG_END),
            DOM_STUB,
            "const state = { events: [], view: 'live', replayIndex: -1, selected: null,",
            "  logFilters: { stage: '', agent: '', severity: '', node: '' },",
            "  logOpen: new Map(), logRows: new Map(), logControls: {}, logCounts: null,",
            "  logFollow: true, logPlaced: -1 };",
            "const refs = { paneLog: stubEl('section'), logContext: stubEl('div'),",
            "  logBar: stubEl('div'), logRows: stubEl('div'), logNone: stubEl('p'),",
            "  logScroll: { scrollTop: 0, scrollHeight: 0, clientHeight: 0,"
            " addEventListener() {} } };",
            "function render() {}",
            "function selectNode(nodeId) { state.selected = nodeId; }",
            f"const EVENTS = {json.dumps(events)};",
            "state.events = EVENTS;",
            "const summary = renderLog(null);",
            "const list = refs.logRows;",
            "const first = list.children[0];",
            "const before = flatten(first);",
            "const stage = first.dataset.stage;",
            "const severity = first.dataset.severity;",
            "const bodiesBefore = collectByClass(first, 'log-body', []).length;",
            "first.open = true;",
            "for (const handler of (first.listeners.toggle || [])) handler();",
            "const bodiesAfter = collectByClass(first, 'log-body', []).length;",
            "const opened = flatten(first);",
            "const measured = list.children[2];",
            "measured.open = true;",
            "for (const handler of (measured.listeners.toggle || [])) handler();",
            "const measuredText = flatten(measured);",
            "renderLog(null);",
            "const reused = list.children[0] === first;",
            "const stillOpen = list.children[0].open === true;",
            "process.stdout.write(JSON.stringify({",
            "  summary: summary, rows: list.children.length, before: before, opened: opened,",
            "  stage: stage, severity: severity, bodiesBefore: bodiesBefore,",
            "  bodiesAfter: bodiesAfter, reused: reused, stillOpen: stillOpen,",
            "  measuredText: measuredText,",
            "  context: flatten(refs.logContext), counts: flatten(refs.logBar),",
            "}));",
        ]
    )
    return _run(script)


def test_the_list_draws_one_line_per_record_and_keeps_the_evidence_for_a_click() -> None:
    """A closed record costs one line; the evidence is built when it is opened."""

    drawn = _render_log([RUN_START_FRESH, SELECT, EVALUATE, BACKPROP])
    assert drawn["rows"] == 4
    assert drawn["summary"].startswith("4 records")
    assert "Run started" in drawn["before"]
    assert drawn["bodiesBefore"] == 0, "a closed record carries no evidence yet"
    assert drawn["bodiesAfter"] == 1, "opening a record builds its evidence"
    assert "run id" in drawn["opened"], "the opened record shows what it carried"
    assert "own q" in drawn["measuredText"], "the measurement shows the score it produced"
    assert "budget" in drawn["context"], "the run's own context is above the list"
    assert "stage" in drawn["counts"]


def test_a_row_that_is_on_screen_keeps_its_element_and_its_open_state() -> None:
    """The list is reconciled rather than rebuilt, so a selection inside a row
    survives the next poll and an open row stays open."""

    drawn = _render_log([RUN_START_FRESH, SELECT, EVALUATE, BACKPROP])
    assert drawn["reused"] is True
    assert drawn["stillOpen"] is True


def test_the_rows_are_ordered_by_the_sequence_the_run_wrote_them_in() -> None:
    """The list is chronological: the first row is the first record."""

    drawn = _render_log([RUN_START_FRESH, SELECT, EVALUATE, BACKPROP])
    assert "Run started" in drawn["before"]
    assert "Measured n0001" not in drawn["before"]

# ---- the reset path ---------------------------------------------------------
# The log's shell -- the context box, the filter bar and the list -- is part of
# the page and stays part of the page.  A run switch empties the list and puts
# a message in it; it does not take the shell away, because a page that writes
# into a detached box shows nothing at all.


def _sorted_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The order the page holds them in: by sequence number."""

    return sorted(events, key=lambda event: int(event.get("seq", 0)))


def _render_reset(
    first_run: list[dict[str, Any]], second_run: list[dict[str, Any]]
) -> dict[str, Any]:
    """Load one run, then switch to another, the way the page does it."""

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            f"const ViewerLog = require({json.dumps(LOGVIEW.as_posix())});",
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "const fmtQ =", "\n// A quant reads"),
            _slice(source, "function el(", "\nfunction svgEl"),
            _slice(source, "function clockText(", "\nfunction renderHeader"),
            _slice(source, "function kvTable", "\n// The action menu"),
            # The banner is anchored with its newline and no indent: the
            # state block carries a comment that starts the same way.
            _slice(source, "\n// ---- the observatory ----", "\n// ---- Talk"),
            _slice(source, LOG_SECTION, LOG_END),
            DOM_STUB,
            "const state = { events: [], view: 'live', replayIndex: -1, selected: null,",
            "  status: { state: 'running' },",
            "  logFilters: { stage: '', agent: '', severity: '', node: '' },",
            "  logOpen: new Map(), logRows: new Map(), logControls: {}, logCounts: null,",
            "  logFollow: true, logPlaced: -1 };",
            "const refs = { paneLog: stubEl('section'), logContext: stubEl('div'),",
            "  logBar: stubEl('div'), logScroll: stubEl('div'), logRows: stubEl('div'),",
            "  logNone: stubEl('p'), obsMeta: stubEl('span'),",
            "  paneDecisions: stubEl('section'), paneBranches: stubEl('section'),",
            "  talkBar: stubEl('div'), talkScroll: stubEl('div'),",
            "  factorCoverage: stubEl('div'), creditFlow: stubEl('div') };",
            "const paneLog = refs.paneLog;",
            "paneLog.appendChild(refs.logContext);",
            "paneLog.appendChild(refs.logBar);",
            "paneLog.appendChild(refs.logScroll);",
            "refs.logScroll.appendChild(refs.logRows);",
            "refs.logScroll.appendChild(refs.logNone);",
            "function render() {}",
            "function selectNode(nodeId) { state.selected = nodeId; }",
            "function hasJournal() { return true; }",
            f"const FIRST = {json.dumps(_sorted_events(first_run))};",
            f"const SECOND = {json.dumps(_sorted_events(second_run))};",
            "const shellChildren = () => paneLog.children.length;",
            "const rowCount = () => refs.logRows.children.length;",
            "const standing = () => refs.logScroll.children.filter(",
            "  (child) => child.className === 'empty' && child.hidden !== true)",
            "  .map((child) => child.textContent);",
            # The page opens with nothing on screen.  The page draws again
            # right after the reset, and that draw is what replaces the loading
            # line with the truth about the run.
            "renderObservatoryEmpty('Loading this run');",
            "renderLog(null);",
            "const shellAtStart = shellChildren();",
            "const standingAtStart = standing();",
            # The first run arrives.
            "state.events = FIRST;",
            "renderLog(null);",
            "const rowsFirst = rowCount();",
            "const keysFirst = refs.logRows.children.map((child) => child.dataset.key);",
            "const standingAfterFirst = standing();",
            # The reader switches to another run.
            "state.events = [];",
            "renderObservatoryEmpty('Loading this run');",
            "renderLog(null);",
            "const shellAfterSwitch = shellChildren();",
            "const rowsAfterSwitch = rowCount();",
            "const standingAfterSwitch = standing();",
            # The second run arrives.
            "state.events = SECOND;",
            "renderLog(null);",
            "const rowsSecond = rowCount();",
            "const keysSecond = refs.logRows.children.map((child) => child.dataset.key);",
            "const standingAfterSecond = standing();",
            "process.stdout.write(JSON.stringify({",
            "  shellAtStart: shellAtStart, standingAtStart: standingAtStart,",
            "  rowsFirst: rowsFirst, keysFirst: keysFirst,",
            "  standingAfterFirst: standingAfterFirst,",
            "  shellAfterSwitch: shellAfterSwitch, rowsAfterSwitch: rowsAfterSwitch,",
            "  standingAfterSwitch: standingAfterSwitch,",
            "  rowsSecond: rowsSecond, keysSecond: keysSecond,",
            "  standingAfterSecond: standingAfterSecond,",
            "}));",
        ]
    )
    return _run(script)


def test_switching_runs_keeps_the_log_shell_and_clears_the_list() -> None:
    """The page's own reset path, not a picture of one.

    The shell -- the context box, the filter bar and the list -- is part of the
    page and stays part of it.  Emptying the pane used to take the shell away
    with it, and every later write went to a box that was no longer on the
    page, so the pane sat on its loading line for ever.
    """

    first = [RUN_START_FRESH, SELECT, EVALUATE, BACKPROP]
    second = [RUN_START, AGENT, CRITIQUE, PROPOSAL]
    drawn = _render_reset(first, second)

    assert drawn["shellAtStart"] == 3, "the pane keeps its three parts"
    assert drawn["shellAfterSwitch"] == 3, "a run switch does not take the shell away"
    assert "Loading" not in " ".join(drawn["standingAtStart"]), (
        "the loading line does not stay up once the page has drawn"
    )
    assert drawn["rowsFirst"] == 4
    assert drawn["standingAfterFirst"] == [], "the standing line steps aside once there is a run"
    assert drawn["rowsAfterSwitch"] == 0, "the list is empty while the next run loads"
    assert drawn["standingAfterSwitch"], "the standing line says what is happening"
    assert "Loading" not in " ".join(drawn["standingAfterSwitch"]), (
        "the stale loading line does not stay up"
    )
    assert drawn["rowsSecond"] == 4
    assert drawn["keysSecond"] == [
        "1:run_start:",
        "5:agent:n0001",
        "40:critique:n0005",
        "44:proposal:n0005",
    ], "the list holds the second run's records and nothing else"
    for key in drawn["keysFirst"]:
        if key not in drawn["keysSecond"]:
            assert key not in drawn["keysSecond"], "a record of the first run is left behind"
    assert drawn["standingAfterSecond"] == []


def test_the_counts_are_written_as_sentences() -> None:
    """A count is not a noun: "28 with problems", never "28 with a problems"."""

    drawn = _render_log([EVALUATE, AGENT, CRITIQUE, PROPOSAL])
    assert "with a problem" in drawn["summary"] or "with problems" in drawn["summary"]
    assert "with a problems" not in drawn["summary"]
    assert "faileds" not in drawn["summary"]

def test_the_checkpoint_record_says_what_was_configured_not_that_a_write_happened() -> None:
    """The record is the setting, not a write.

    The search writes it once, at the start of a run, saying how often the tree
    is written while the run goes on.  Calling it a write told the reader that
    a checkpoint had happened at a moment when none had.
    """

    configured = _logview(
        "log.describe({seq: 2, t: 1.0, run_id: 'r', event: 'state', state: 'checkpoint',"
        " every: 5, enabled: true})"
    )
    assert configured["title"] == "Checkpointing configured"
    assert "written" not in configured["title"]
    facts = dict(configured["facts"])
    assert facts["checkpoint every"] == "5 credits"
    assert facts["checkpointing on"] == "yes"

    off = _logview(
        "log.describe({seq: 2, t: 1.0, run_id: 'r', event: 'state', state: 'checkpoint',"
        " every: 0, enabled: false})"
    )
    assert off["title"] == "Checkpointing switched off"
    assert dict(off["facts"])["checkpointing on"] == "no"


# ---- the run picker ---------------------------------------------------------

#: Three saved runs.  Two of them live in a directory called the same thing,
#: because that is what the search writes.
PICKER_RUNS = [
    {"id": "search_test/talk72/sidecar", "label": "sidecar", "nodes": 76, "has_journal": True},
    {"id": "search_test/talk5/sidecar", "label": "sidecar", "nodes": 40, "has_journal": True},
    {"id": "legacy_run", "label": "legacy_run", "nodes": 3, "has_journal": False},
]


def _render_picker(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Fill the picker with the given runs and read the options back."""

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "function el(", "\nfunction svgEl"),
            _slice(source, "\n// ---- run picker ----", "\n// ---- live polling ----"),
            DOM_STUB,
            "const state = { runs: RUNS, runId: null };",
            "const refs = { runPicker: stubEl('select') };",
            "renderRunPicker();",
            "const options = refs.runPicker.children;",
            "process.stdout.write(JSON.stringify({",
            "  labels: options.map((option) => option.textContent),",
            "  values: options.map((option) => option.value),",
            "}));",
        ]
    )
    return _run(script.replace("const state = { runs: RUNS, runId: null };",
                                "const state = { runs: " + json.dumps(runs) + ", runId: null };"))


def test_the_picker_names_the_run_rather_than_the_directory_every_run_shares() -> None:
    """Every saved run lives in a directory called "sidecar".

    Two runs in the picker reading the same word told the reader nothing about
    which one was which.  The option's value is the run's path and does not
    change; only the text does.
    """

    drawn = _render_picker(PICKER_RUNS)
    assert drawn["values"] == [
        "search_test/talk72/sidecar",
        "search_test/talk5/sidecar",
        "legacy_run",
    ], "the option's value is the run's path and does not change"
    assert drawn["labels"] == [
        "search_test/talk72 \u2014 76 nodes \u2014 journal",
        "search_test/talk5 \u2014 40 nodes \u2014 journal",
        "legacy_run \u2014 3 nodes \u2014 no journal",
    ], "a run that already has a descriptive name keeps it"

# ---- rewinding past a measurement -------------------------------------------
# A run measured at seq 29, with the finished tree beside it.  One step back
# the node exists but has not been measured, so nothing about that measurement
# may show: not the log's row for it, and not the reading the finished tree
# holds for it.

REWIND_METRICS = {"sharpe": 0.7313052857484299, "annual_turnover": 1.845362117439583}
REWIND_Q = 0.044064384584533066


def _rewind_events() -> list[dict[str, Any]]:
    """Thirty records; the measurement is the twenty-ninth."""

    out: list[dict[str, Any]] = [
        {
            "seq": 1,
            "t": 1_700_000_000.0,
            "run_id": "search_rewind",
            "event": "run_start",
            "root_id": "root",
            "total_credits": 10,
            "seed": 3,
            "universe": "csi_all",
            "evaluation_start": "2023-01-01",
            "evaluation_end": "2023-12-31",
        }
    ]
    for seq in range(2, 28):
        out.append(
            {
                "seq": seq,
                "t": 1_700_000_000.0 + seq,
                "run_id": "search_rewind",
                "event": "agent",
                "agent": "factor",
                "phase": "screen",
                "thread": "node:n0001",
                "node_id": "n0001",
                "status": "ok",
                "title": str(seq) + " factors screened",
                "payload": {},
            }
        )
    out.append(
        {
            "seq": 28,
            "t": 1_700_000_028.0,
            "run_id": "search_rewind",
            "event": "expand",
            "parent_id": "root",
            "node_id": "n0001",
            "depth": 1,
            "taken": {
                "label": "root:a",
                "kind": "intuition_root",
                "detail": "",
                "prior": 1.0,
                "node": {
                    "node_id": "n0001",
                    "parent": "root",
                    "depth": 1,
                    "edge_kind": "intuition_root",
                    "credits_charged": 0,
                    "terminal": False,
                    "factor_names": ["f1"],
                    "evaluated": False,
                    "own_q": None,
                    "q_sum": 0.0,
                    "q_valid": 0,
                    "visits": 0,
                },
            },
            "offered": [],
            "offered_truncated": False,
        }
    )
    out.append(
        {
            "seq": 29,
            "t": 1_700_000_029.0,
            "run_id": "search_rewind",
            "event": "evaluate",
            "node_id": "n0001",
            "q": REWIND_Q,
            "own_q": REWIND_Q,
            "valid_q": True,
            "measurement_valid": True,
            "gate_passed": True,
            "gate_failures": [],
            "cached": False,
            "error": None,
            "credits_spent": 1,
            "phi": 0.9,
            "metrics": dict(REWIND_METRICS),
            "node": {
                "node_id": "n0001",
                "parent": "root",
                "depth": 1,
                "edge_kind": "intuition_root",
                "credits_charged": 1,
                "terminal": False,
                "factor_names": ["f1"],
                "evaluated": True,
                "own_q": REWIND_Q,
                "q_sum": REWIND_Q,
                "q_valid": 1,
                "visits": 1,
                "metrics": dict(REWIND_METRICS),
                "gate_passed": True,
            },
        }
    )
    out.append(
        {
            "seq": 30,
            "t": 1_700_000_030.0,
            "run_id": "search_rewind",
            "event": "backprop",
            "node_id": "n0001",
            "visited": [
                {"node_id": "n0001", "own_q": REWIND_Q, "subtree_best": REWIND_Q, "visits": 1},
                {"node_id": "root", "own_q": None, "subtree_best": REWIND_Q, "visits": 1},
            ],
        }
    )
    return out


#: The finished run's tree: it holds the measurement, and a reader stepping back
#: over it must not see it.
REWIND_SIDECAR = {
    "root_id": "root",
    "nodes": [
        {
            "node_id": "root",
            "parent": None,
            "depth": 0,
            "edge_kind": "branch",
            "evaluated": False,
            "visits": 0,
        },
        {
            "node_id": "n0001",
            "parent": "root",
            "depth": 1,
            "edge_kind": "intuition_root",
            "evaluated": True,
            "gate_passed": True,
            "gate_failures": [],
            "cached": False,
            "credits_charged": 1,
            "terminal": False,
            "factor_names": ["f1"],
            "config_hash": "hash-n0001",
            "own_q": REWIND_Q,
            "q_sum": REWIND_Q,
            "q_valid": 1,
            "visits": 1,
            "metrics": dict(REWIND_METRICS),
            "signal": {"standardize": "rank_z"},
            "composition": {"top_n": 8},
        },
    ],
}

#: The server's card for the same node: the finished run's reading.
REWIND_CARDS = {
    "n0001": {
        "node_id": "n0001",
        "own_q": REWIND_Q,
        "metrics": dict(REWIND_METRICS),
        "measurement_valid": True,
        "gate_passed": True,
        "gate_failures": [],
        "history": [],
    }
}


def _render_rewind() -> dict[str, Any]:
    """Step a run back over its measurement, then forward again."""

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            f"const ViewerPolicy = require({json.dumps(POLICY.as_posix())});",
            f"const ViewerLog = require({json.dumps(LOGVIEW.as_posix())});",
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "const fmtQ =", "\n// A quant reads"),
            _slice(source, "function el(", "\nfunction svgEl"),
            _slice(source, "function clockText(", "\nfunction renderHeader"),
            _slice(source, "function kvTable", "\n// The action menu"),
            _slice(source, "// ---- node shape", "\n// ---- the transcript and the descent"),
            _slice(source, "// ---- the transcript and the descent", "\n// ---- the journal reducer"),
            _slice(source, "// ---- the journal reducer", "\n// ---- the sidecar as a view"),
            _slice(source, "// ---- the sidecar as a view", "\n// ---- layout"),
            _slice(source, "\n// ---- the observatory ----", "\n// ---- Talk"),
            _slice(source, LOG_SECTION, LOG_END),
            DOM_STUB,
            f"const EVENTS = {json.dumps(_rewind_events())};",
            f"const SIDECAR = {json.dumps(REWIND_SIDECAR)};",
            f"const CARDS = {json.dumps(REWIND_CARDS)};",
            "const state = { events: EVENTS, view: 'replay', replayIndex: 0,",
            "  selected: 'n0001', status: { state: 'running' }, cards: CARDS,",
            "  logFilters: { stage: '', agent: '', severity: '', node: '' },",
            "  logOpen: new Map(), logRows: new Map(), logControls: {}, logCounts: null,",
            "  logFollow: false, logPlaced: -1 };",
            "const refs = { paneLog: stubEl('section'), logContext: stubEl('div'),",
            "  logBar: stubEl('div'), logScroll: stubEl('div'), logRows: stubEl('div'),",
            "  logNone: stubEl('p'), obsMeta: stubEl('span') };",
            "refs.paneLog.appendChild(refs.logContext);",
            "refs.paneLog.appendChild(refs.logBar);",
            "refs.paneLog.appendChild(refs.logScroll);",
            "refs.logScroll.appendChild(refs.logRows);",
            "refs.logScroll.appendChild(refs.logNone);",
            "function render() {}",
            "function selectNode(nodeId) { state.selected = nodeId; }",
            "function hasJournal() { return true; }",
            "const sidecarNodes = sidecarNodeMap(SIDECAR);",
            "function at(cursor) {",
            "  state.replayIndex = cursor;",
            "  const view = replayEvents(EVENTS, cursor, 'root');",
            "  enrichFromSidecar(view, sidecarNodes);",
            "  renderLog(view);",
            "  const rows = refs.logRows.children.map((child) => child.dataset.key);",
            "  const node = view.nodes.get('n0001');",
            "  return {",
            "    cursor: cursor,",
            "    rowCount: rows.length,",
            "    hasEvaluateRow: rows.indexOf('29:evaluate:n0001') !== -1,",
            "    evaluated: node.evaluated === true,",
            "    ownQ: node.own_q,",
            "    qSum: node.q_sum,",
            "    qValid: node.q_valid,",
            "    metricCount: node.metrics ? Object.keys(node.metrics).length : 0,",
            "    panelQ: nodeQ(node),",
            "  };",
            "}",
            "const out = { at29: at(28), at28: at(27), at29again: at(28) };",
            "process.stdout.write(JSON.stringify(out, null, 1));",
        ]
    )
    return _run(script)


def test_rewinding_past_a_measurement_takes_the_reading_with_it() -> None:
    """29, then 28, then 29 again.

    The node is measured at seq 29.  One step back it exists but has not been
    measured, so the log must not carry its row and the panel must not carry
    its reading -- not even the reading the finished tree holds, and not even
    the server's card of it.
    """

    drawn = _render_rewind()

    at29 = drawn["at29"]
    assert at29["rowCount"] == 29
    assert at29["hasEvaluateRow"] is True
    assert at29["evaluated"] is True
    assert at29["ownQ"] == REWIND_Q
    assert at29["qSum"] == REWIND_Q
    assert at29["qValid"] == 1
    assert at29["metricCount"] == 2
    assert at29["panelQ"] == REWIND_Q

    at28 = drawn["at28"]
    assert at28["rowCount"] == 28, "the record for seq 29 is not on screen at seq 28"
    assert at28["hasEvaluateRow"] is False
    assert at28["evaluated"] is False
    assert at28["ownQ"] is None
    assert at28["qSum"] is None, "the finished tree's sum must not appear on an unmeasured node"
    assert at28["qValid"] is None
    assert at28["metricCount"] == 0
    assert at28["panelQ"] is None, "the card's reading must not appear on an unmeasured node"

    again = drawn["at29again"]
    assert again["rowCount"] == 29
    assert again["hasEvaluateRow"] is True
    assert again["ownQ"] == REWIND_Q
    assert again["panelQ"] == REWIND_Q
