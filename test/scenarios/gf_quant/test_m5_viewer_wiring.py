"""The live page's card wiring, run against the delivered viewer.js itself.

``policy.js`` decides *when* the card set is stale; ``viewer.js`` is what feeds
that decision and what performs the fetch.  The first M5 fix only had a test on
the decision, so a page that handed it a node count again would keep that test
green -- and the defect the rule was written for would come back quietly.

So this file slices the tolerant accessors, the application state and the live
polling block out of ``viewer.js`` as it ships, runs them under node with a
scripted ``apiGet``, and checks what is actually fetched.  A missing node binary
is a skip with a reason rather than a silent pass.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from rdagent.scenarios.gf_quant.strategy.search.viewer.cards import build_cards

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
POLICY = ASSETS / "policy.js"

DRIVER = """
(async () => {
  state.runId = 'run-under-test';
  state.watching = true;
  const marks = [];
  for (let i = 0; i < SCENARIO.length; i += 1) {
    tick = i;
    await poll();
    marks.push({
      card_seq: state.cardSeq,
      cards_calls: calls.filter((call) => call === 'cards').length,
    });
  }
  const nodes = new Set(state.events.map((event) => String(event && event.node)));
  const result = {
    cards_calls: calls.filter((call) => call === 'cards').length,
    events_calls: calls.filter((call) => call === 'events').length,
    distinct_nodes: nodes.size,
    card_seq: state.cardSeq,
    seen_card_seq: state.seenCardSeq,
    cards: Object.keys(state.cards || {}).length,
    marks: marks,
    errors: errors,
  };
  clearTimeout(state.pollTimer);
  process.stdout.write(JSON.stringify(result));
})().catch((error) => {
  process.stderr.write(String((error && error.stack) || error));
  process.exit(1);
});
"""


def _slice(source: str, start: str, end: str) -> str:
    """The delivered text between two anchors, or fail loudly if an anchor moved."""

    begin = source.index(start)
    stop = source.index(end, begin)
    return source[begin:stop]


def _poll_run(ticks: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the delivered poller once per tick against scripted responses."""

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the page's polling loop cannot be exercised")

    source = VIEWER.read_text(encoding="utf-8")
    poll_ms = re.search(r"^const POLL_MS = \d+;$", source, re.MULTILINE)
    if poll_ms is None:
        pytest.fail("viewer.js no longer declares POLL_MS on its own line")

    script = "\n".join(
        [
            "'use strict';",
            f"const ViewerPolicy = require({json.dumps(POLICY.as_posix())});",
            poll_ms.group(0),
            # The tolerant accessors the poller uses, as delivered.
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            # The application state the poller reads and advances.
            _slice(source, "const state = {", "\nconst refs = {};"),
            f"const SCENARIO = {json.dumps(ticks)};",
            "const calls = [];",
            "const errors = [];",
            "let tick = 0;",
            """
async function apiGet(url) {
  const current = SCENARIO[tick] || {};
  if (url.indexOf('/api/cards') === 0) {
    calls.push('cards');
    if (current.cards_throw) throw new Error('the cards endpoint is down');
    if (current.cards === undefined) return {};
    return { cards: current.cards };
  }
  calls.push('events');
  return { events: current.events || [], status: { state: 'live' }, seq: null };
}
function showError(message) { errors.push(String(message)); }
function clearError() {}
function describeError(what, error) { return what + ': ' + (error && error.message ? error.message : String(error)); }
function render() {}
""",
            # The delivered polling block: CARD_EVENTS, refreshCards, schedulePoll, poll.
            _slice(source, "const CARD_EVENTS", "// ---- node shape"),
            DRIVER,
        ]
    )

    completed = subprocess.run(
        [node, "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_a_measured_node_refetches_its_card_and_the_node_count_stays_one() -> None:
    """One node, expanded at seq 4 and evaluated at seq 5, pulls the cards twice.

    The node count never leaves 1, so anything keyed on "a new node appeared"
    fetches once and leaves the open card showing its expand-time record.  This
    is the defect the sequence mark exists for, asserted through the page's own
    poller rather than through the decision helper alone.
    """

    result = _poll_run(
        [
            {
                "events": [{"seq": 4, "event": "expand", "node": "root/a"}],
                "cards": {"root/a": {"node_id": "root/a"}},
            },
            {
                "events": [{"seq": 5, "event": "evaluate", "node": "root/a"}],
                "cards": {"root/a": {"node_id": "root/a", "own_q": 0.3}},
            },
            {"events": []},
        ]
    )
    assert result["distinct_nodes"] == 1, "the event stream only ever names one node"
    assert result["events_calls"] == 3, "every tick polls the event stream"
    assert result["cards_calls"] == 2, "the evaluation alone must refetch that node's card"
    assert result["card_seq"] == 5
    assert result["cards"] == 1


def test_a_successful_reply_without_cards_still_advances_the_mark() -> None:
    """A 200 that carries no `cards` key is an answer, not a reason to refetch.

    Leaving the mark behind here is the runaway form: the page asks again every
    tick for the rest of the run.  One fetch, then the mark has to sit still.
    """

    result = _poll_run(
        [
            {"events": [{"seq": 4, "event": "expand", "node": "root/a"}]},
            {"events": []},
            {"events": []},
        ]
    )
    assert result["distinct_nodes"] == 1
    assert result["cards_calls"] == 1, "a reply without cards must not be re-requested every tick"
    assert result["card_seq"] == 4, "the answered request still moves the mark"
    assert result["cards"] == 0


def test_a_failed_card_request_keeps_the_mark_and_retries() -> None:
    """A rejected request is the one case that must not move the mark.

    The page has to heal by itself once the endpoint comes back, so the next tick
    tries again without waiting for another event.  Two failing ticks and one
    healthy one: the mark stays at zero through both failures, then moves when a
    reply actually arrives.
    """

    result = _poll_run(
        [
            {"events": [{"seq": 4, "event": "expand", "node": "root/a"}], "cards_throw": True},
            {"events": [], "cards_throw": True},
            {"events": []},
        ]
    )
    assert result["cards_calls"] == 3, "each tick retries until a reply arrives"
    assert [mark["card_seq"] for mark in result["marks"]] == [0, 0, 4], (
        "a rejected request leaves the mark where it was; only an answer moves it"
    )
    assert result["cards"] == 0
    assert len(result["errors"]) >= 2, "the failure is reported rather than swallowed"


# ---- what the panel draws for one card --------------------------------------
# The card is built on the server, so the fields the plan records arrive as keys
# and the page's whole job is to show them.  These run the delivered builders
# with a DOM small enough to read, and assert on the tree they produce -- a test
# on the JSON alone would pass for a page that never draws a field.

DASH = "\u2014"

# Enough DOM for the card builders: they create elements, set ``className`` /
# ``textContent`` / ``title`` / ``style``, and append children.  Nothing here
# renders, which is the point -- the tree a real browser would paint is walked
# back into strings.
DOM_STUB = """
function stubEl(tag) {
  return {
    tagName: tag,
    className: '',
    textContent: '',
    title: '',
    style: {},
    children: [],
    appendChild(child) { this.children.push(child); return child; },
    replaceChildren(...items) { this.children = items; },
    setAttribute(key, value) { this[key] = String(value); },
  };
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

function collectKv(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (node.className === 'kv-row') {
    const cells = node.children || [];
    out.push([cells[0] ? flatten(cells[0]) : '', cells[1] ? flatten(cells[1]) : '']);
  }
  for (const child of node.children || []) collectKv(child, out);
  return out;
}

function collectGrids(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (node.tagName === 'table' && node.className === 'grid') {
    const head = [];
    const rows = [];
    for (const part of node.children || []) {
      for (const row of part.children || []) {
        const cells = (row.children || []).map((cell) => flatten(cell));
        if (part.tagName === 'thead') head.push(cells);
        else rows.push(cells);
      }
    }
    out.push({ head: head, rows: rows });
    return out;
  }
  for (const child of node.children || []) collectGrids(child, out);
  return out;
}

// One entry per step of the change history, with that step's own rows.  The path
// is where a step's summary has to appear; reading the whole card's rows would
// not tell the second step from the first.
function collectSteps(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (node.className === 'card-step') {
    out.push({ text: flatten(node), kv: collectKv(node, []) });
    return out;
  }
  for (const child of node.children || []) collectSteps(child, out);
  return out;
}

// The aside draws one block per factor rather than a nine-column table, so the
// readings are read back by class: the name, the expression, the hypothesis
// sentence, and the chip row as label -> value.
function collectFactorBlocks(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (node.className === 'factor-block') {
    const pick = (cls) => {
      let found = null;
      const walk = (n) => {
        if (found !== null || n === null || typeof n !== 'object') return;
        if (n.className === cls) { found = flatten(n); return; }
        for (const child of n.children || []) walk(child);
      };
      walk(node);
      return found;
    };
    const chips = {};
    const walkChips = (n) => {
      if (n === null || typeof n !== 'object') return;
      if (n.className === 'factor-metric') {
        const cells = n.children || [];
        chips[cells[0] ? flatten(cells[0]) : ''] = cells[1] ? flatten(cells[1]) : '';
        return;
      }
      for (const child of n.children || []) walkChips(child);
    };
    walkChips(node);
    out.push({ text: flatten(node), name: pick('factor-name'),
      expression: pick('factor-expression'), hypothesis: pick('factor-hypothesis'),
      chips: chips });
    return out;
  }
  for (const child of node.children || []) collectFactorBlocks(child, out);
  return out;
}

const markup = renderCard(CARD);
process.stdout.write(JSON.stringify({
  text: flatten(markup),
  kv: collectKv(markup, []),
  grids: collectGrids(markup, []),
  factorBlocks: collectFactorBlocks(markup, []),
  steps: collectSteps(markup, []),
}));
"""


def _render_card(card: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Render one card with the delivered viewer.js, and read the tree back as strings.

    The script goes to a file rather than ``node -e``: the slices below are the
    whole detail panel, and Windows caps a command line at 32767 characters --
    long enough to truncate the script instead of failing, which would be the
    quietest possible way for this test to stop testing anything.
    """

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the page's card renderer cannot be exercised")

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            f"const ViewerPolicy = require({json.dumps(POLICY.as_posix())});",
            # The delimited constants and the tolerant accessors, as delivered.
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "const fmtQ =", "\n// A quant reads"),
            _slice(source, "function fmtNumber", "\n// An object or an array"),
            _slice(source, "function fmtScalar", "\n// Node ids are zero padded"),
            _slice(source, "function truncate", "\nfunction el("),
            _slice(source, "function el(", "\nfunction svgEl"),
            # The panel's builders and every card renderer, as delivered.
            _slice(source, "function kvTable", "\n// The action menu"),
            f"const CARD = {json.dumps(card)};",
            DOM_STUB,
        ]
    )
    path = directory / "render_card.js"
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


#: A card with all six fields filled, shaped the way ``viewer/cards.py`` serves it.
FILLED_CARD = {
    "node_id": "root/a/0",
    "edge": {"kind": "intuition_root", "title": "root of an intuition branch"},
    "edge_label": "0",
    "depth": 1,
    "producer": "factor_agent",
    "change_summary": "替换 1 个，新增 1 个",
    "critique_id": "c_0007",
    "intuition": {"title": "营运资本占用上升预示毛利率下滑", "source": "branch"},
    "critique": None,
    "metrics": {"annual_turnover": 4.2},
    "factors": [
        {"name": "wc_gap_20", "expression": "ts_delta(inventory_to_sales, 20)",
         "hypothesis": "存货积压先于盈利下修", "data_ready": True,
         "rank_ic": 0.0311, "rank_icir": 0.42, "coverage": 0.8712, "turnover": 0.3314,
         "gate_status": "rejected", "gate_failures": ["min_abs_rank_ic"]},
        {"name": "turnover_pressure_20", "expression": "ts_mean(turnover, 20)",
         "hypothesis": "换手抬升先于回撤", "data_ready": False,
         "rank_ic": -0.0042, "rank_icir": -0.08, "coverage": 1.0, "turnover": 0.5123,
         "gate_status": "accepted", "gate_failures": []},
        # No reading at all: not ``false``, and it has to look different from it.
        {"name": "no_reading", "expression": "cs_rank(pb)", "hypothesis": None,
         "data_ready": None},
    ],
    "cadence": {"frequency": "weekly", "source": "strategy", "run_default": "biweekly"},
    "credits": {"node": 1, "run_spent": 3},
    "own_q": 0.09,
    "measurement_valid": True,
    "gate_passed": True,
    "gate_failures": [],
    "history": [
        {"node_id": "root", "depth": 0,
         "edge": {"kind": "branch", "title": "virtual branch root"},
         "edge_label": "", "own_q": None, "own_q_change": None, "critique": None,
         "credits_charged": 0, "producer": "agent_root_round", "change_summary": None},
        # The middle step's wording is deliberately unlike the node's own, so an
        # assertion on it cannot be satisfied by the card's provenance block.
        {"node_id": "root/a", "depth": 1,
         "edge": {"kind": "factor_edit", "title": "factor edit"},
         "edge_label": "0", "own_q": 0.04, "own_q_change": None, "critique": None,
         "credits_charged": 1, "producer": "factor_agent",
         "change_summary": "只替换 1 个"},
        {"node_id": "root/a/0", "depth": 2,
         "edge": {"kind": "intuition_root", "title": "root of an intuition branch"},
         "edge_label": "1", "own_q": 0.09, "own_q_change": 0.05, "critique": None,
         "credits_charged": 1, "producer": "strategy_agent",
         "change_summary": "因子集不变"},
    ],
}

#: The same shape with every one of the six fields absent.
EMPTY_CARD = {
    "node_id": "root",
    "edge": {},
    "edge_label": None,
    "depth": 0,
    "producer": None,
    "change_summary": None,
    "critique_id": None,
    "intuition": {},
    "critique": None,
    "metrics": {},
    "factors": [
        {"name": "f0", "expression": None, "hypothesis": None, "data_ready": None},
    ],
    "cadence": {},
    "credits": {},
    "own_q": None,
    "measurement_valid": False,
    "gate_passed": False,
    "gate_failures": [],
    "history": [
        {"node_id": "root", "depth": 0, "edge": {}, "edge_label": None, "own_q": None,
         "own_q_change": None, "critique": None, "credits_charged": 0,
         "producer": None, "change_summary": None},
        {"node_id": "root/a", "depth": 1, "edge": {}, "edge_label": None, "own_q": None,
         "own_q_change": None, "critique": None, "credits_charged": None,
         "producer": None, "change_summary": None},
    ],
}


def _kv_first(rows: list[list[str]]) -> dict[str, str]:
    """The first row for each label, in document order.

    A card draws ``producer`` and ``change summary`` twice: once in its own
    provenance block and once per step of the history.  A plain ``dict(rows)``
    keeps the last step's values, so an assertion about the card's block would
    silently read the path's final step instead.
    """

    first: dict[str, str] = {}
    for key, value in rows:
        first.setdefault(key, value)
    return first


def test_the_drawn_card_shows_the_edge_title_the_change_the_critique_and_the_producer(
    tmp_path: Path,
) -> None:
    """The six fields reach the page as text, and the edge as its title, not its key."""

    drawn = _render_card(FILLED_CARD, tmp_path)
    rows = _kv_first(drawn["kv"])
    assert rows["edge kind"] == "root of an intuition branch"
    assert rows["producer"] == "factor_agent"
    assert rows["change summary"] == "替换 1 个，新增 1 个"
    assert rows["critique id"] == "c_0007"
    # A key is a field value, not a label.  ``intuition_root`` is the server's
    # name for the edge and the page shows what EDGE_TITLES calls it instead.
    assert "intuition_root" not in drawn["text"]

    blocks = drawn["factorBlocks"]
    assert len(blocks) == 3, "one block per factor, not one wide table"
    by_name = {block["name"]: block for block in blocks}
    assert by_name["wc_gap_20"]["expression"] == "ts_delta(inventory_to_sales, 20)"
    assert by_name["wc_gap_20"]["hypothesis"] == "存货积压先于盈利下修"
    assert by_name["turnover_pressure_20"]["hypothesis"] == "换手抬升先于回撤"
    # Availability is a word, not a boolean and not a tick: the chip says yes or
    # no, and ``false`` says no rather than vanishing.
    assert by_name["wc_gap_20"]["chips"]["data ready"] == "yes"
    assert by_name["turnover_pressure_20"]["chips"]["data ready"] == "no"
    assert by_name["no_reading"]["chips"]["data ready"] == DASH
    # Every reading the table carried is still on the block.
    assert by_name["wc_gap_20"]["chips"]["factor gate"] == "rejected"
    assert by_name["wc_gap_20"]["chips"]["rank ic"] == "0.0311"
    assert "gate failures: min_abs_rank_ic" in by_name["wc_gap_20"]["text"]
    assert "gate failures" not in by_name["turnover_pressure_20"]["text"]

    for value in ("root of an intuition branch", "factor_agent", "替换 1 个，新增 1 个",
                  "c_0007", "存货积压先于盈利下修"):
        assert value in drawn["text"], value

    # The path's own steps.  The middle step's summary differs from the node's, so
    # finding it inside that step's block is the only way it can be found at all.
    steps = drawn["steps"]
    assert len(steps) == 3, "one block per step of the path"
    middle = dict(steps[1]["kv"])
    assert middle["producer"] == "factor_agent"
    assert middle["change summary"] == "只替换 1 个"
    assert "只替换 1 个" in steps[1]["text"], "the summary belongs to that step's own line"
    assert "只替换 1 个" not in steps[0]["text"]
    assert "只替换 1 个" not in steps[2]["text"]
    # The first step is a seed and says so; the step still names who wrote it.
    assert dict(steps[0]["kv"])["change summary"] == DASH
    assert dict(steps[0]["kv"])["producer"] == "agent_root_round"


def test_an_absent_field_is_drawn_as_a_dash_and_never_as_a_blank(tmp_path: Path) -> None:
    """``None`` reads as ``—``.  A blank cell would be the same as a value that failed to load.

    ``data_ready`` is the case that must not collapse: ``false`` is a fact, and the
    assertion above keeps it saying "no".  Here every field is absent, so every one
    of them is a dash -- and no cell anywhere in the card is allowed to be empty.
    """

    drawn = _render_card(EMPTY_CARD, tmp_path)
    rows = _kv_first(drawn["kv"])
    assert rows["edge kind"] == DASH
    assert rows["producer"] == DASH
    assert rows["change summary"] == DASH
    assert rows["critique id"] == DASH

    blocks = drawn["factorBlocks"]
    assert len(blocks) == 1
    block = blocks[0]
    assert block["name"] == "f0"
    assert block["expression"] == DASH, "an absent expression is a dash, not an empty code line"
    assert block["hypothesis"] == DASH
    assert block["chips"]["data ready"] == DASH, "an unrecorded reading is not a no"
    assert all(value != "" for value in block["chips"].values()), block["chips"]
    assert all(block[key] not in ("", None) for key in ("name", "expression", "hypothesis")), block
    assert all(value != "" for _key, value in drawn["kv"]), drawn["kv"]

    # The same rule on every step of the path, where an empty string would be the
    # easiest thing to leave behind: a step with no summary still draws a dash.
    assert len(drawn["steps"]) == 2
    for step in drawn["steps"]:
        step_rows = dict(step["kv"])
        assert step_rows["change summary"] == DASH, step["text"]
        assert step_rows["producer"] == DASH, step["text"]
        assert all(value != "" for _key, value in step["kv"]), step["kv"]


def test_a_card_the_server_builds_keeps_each_steps_own_summary_all_the_way_to_the_page(
    tmp_path: Path,
) -> None:
    """cards.py -> viewer.js, on the path rather than on the leaf.

    The two halves of this page are tested apart above, each against a stand-in for
    the other.  This is the seam: a real card from the real builder, rendered by
    the real renderer, and the middle step's wording asserted inside the middle
    step.  It is also the only assertion here that a change to ``_step`` can break.
    """

    card = build_cards(
        [
            {"node_id": "root", "parent": None, "depth": 0, "edge_kind": "branch",
             "provenance": {"producer": "agent_root_round", "change_summary": ""}},
            {"node_id": "root/a", "parent": "root", "depth": 1, "edge_kind": "factor_edit",
             "provenance": {"producer": "factor_agent", "change_summary": "只替换 1 个"}},
            {"node_id": "root/a/0", "parent": "root/a", "depth": 2, "edge_kind": "strategy_edit",
             "provenance": {"producer": "strategy_agent", "change_summary": "因子集不变"}},
        ]
    )["root/a/0"]
    drawn = _render_card(card, tmp_path)

    steps = drawn["steps"]
    assert len(steps) == 3, "one block per step of the path"
    assert dict(steps[1]["kv"])["change summary"] == "只替换 1 个"
    assert dict(steps[1]["kv"])["producer"] == "factor_agent"
    assert "只替换 1 个" in steps[1]["text"]
    # The seed has none, and the leaf's own wording is its own.
    assert dict(steps[0]["kv"])["change summary"] == DASH
    assert dict(steps[2]["kv"])["change summary"] == "因子集不变"
