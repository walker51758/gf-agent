"""The turn cards, rendered by the delivered viewer.js and read back as strings.

Round two of the verifier's audit found fields the engine writes and the page
never drew: a turn's own status, the rewrite card's other half, a screening row
without its formula, and a draft's own state.  Each of those is a rendering
decision, so each is checked here by building the card with a DOM small enough to
walk back into text -- a test on the payload alone would pass for a page that
still draws nothing.

The slices are delimited by section banners, so moving a helper without moving
its banner fails here instead of passing quietly.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import subprocess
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

TRANSCRIPT = "// ---- the transcript and the descent"
REDUCER = "\n// ---- the journal reducer"
TALK = "// ---- Talk"
DECISIONS = "// ---- Decisions"

#: Enough DOM for the card builders: they create elements, set ``className`` /
#: ``textContent`` / ``title`` / ``dataset``, toggle classes, and append children.
#: ``classList`` writes through to ``className`` because the collectors read the
#: class string, exactly as the page's own selectors do.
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
    style: {},
    dataset: {},
    children: [],
    appendChild(child) { node.children.push(child); return child; },
    replaceChildren(...items) { node.children = items; },
    setAttribute(key, value) { node[key] = String(value); },
    addEventListener() {},
    querySelectorAll() { return []; },
  };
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
const state = { talkOpen: new Map(), talkHidden: new Set(), talkBranchOnly: false, selected: '' };

function flatten(node) {
  if (node === null || node === undefined) return '';
  if (typeof node === 'string') return node;
  const own = node.textContent ? String(node.textContent) : '';
  const inner = (node.children || []).map(flatten).filter(Boolean).join(' ');
  return [own, inner].filter(Boolean).join(' ');
}

function hasClass(node, name) {
  return String((node && node.className) || '').split(' ').indexOf(name) !== -1;
}

// Every element under `node` whose class list contains `name`.
function collectByClass(node, name, out) {
  if (node === null || typeof node !== 'object') return out;
  if (hasClass(node, name)) out.push(node);
  for (const child of node.children || []) collectByClass(child, name, out);
  return out;
}

function collectGrids(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (node.tagName === 'table' && hasClass(node, 'grid')) {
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

// One entry per rewrite box, with its field rows in order.  A row is "changed"
// when its class list says so, which is the same signal the page styles.
function collectBoxes(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (hasClass(node, 'rewrite-box')) {
    const rows = [];
    const walk = (child) => {
      if (child === null || typeof child !== 'object') return;
      if (hasClass(child, 'kv-row')) {
        const cells = child.children || [];
        const chips = (cells[1] ? (cells[1].children || []) : []).map((el) => flatten(el));
        let value = cells[1] ? flatten(cells[1]) : '';
        // The "changed" chip lives inside the value cell -- the row is a
        // two-column grid and a third child would become a third cell -- so it is
        // taken back out of the reading here.
        for (const chip of chips) {
          if (chip && value.slice(-chip.length) === chip) value = value.slice(0, -chip.length).trim();
        }
        rows.push({
          label: flatten(cells[0]),
          value: value,
          changed: hasClass(child, 'is-changed'),
        });
        return;
      }
      for (const grand of child.children || []) walk(grand);
    };
    walk(node);
    const titles = collectByClass(node, 'rewrite-box-title', []).map((el) => flatten(el));
    out.push({ title: titles.length ? titles[0] : '', rows: rows });
    return out;
  }
  for (const child of node.children || []) collectBoxes(child, out);
  return out;
}

function collectKv(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (hasClass(node, 'kv-row')) {
    const cells = node.children || [];
    out.push([cells[0] ? flatten(cells[0]) : '', cells[1] ? flatten(cells[1]) : '']);
  }
  for (const child of node.children || []) collectKv(child, out);
  return out;
}
"""


def _slice(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    stop = source.index(end, begin)
    return source[begin:stop]


def _run(script_body: str) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the turn cards cannot be exercised")

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            # Constants and the tolerant accessors, as delivered.
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "const fmtQ =", "\n// A quant reads"),
            _slice(source, "function truncate", "\nfunction el("),
            _slice(source, "function el(", "\nfunction svgEl"),
            _slice(source, "function clamp(", "\nfunction ledgerFor"),
            _slice(source, "function clockText(", "\nfunction renderHeader"),
            # The transcript helpers, then the whole Talk section: the chips, the
            # tables and the cards the talkTurn / agentBody switch reaches.
            _slice(source, TRANSCRIPT, REDUCER),
            _slice(source, "function kvTable", "\n" + TALK),
            _slice(source, TALK, DECISIONS),
            DOM_STUB,
            script_body,
        ]
    )
    # A file rather than ``node -e``: these slices are the whole Talk section, and
    # Windows caps a command line at 32767 characters -- long enough to truncate
    # the script instead of failing, which would be the quietest way for this test
    # to stop testing anything.
    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir) / "render_turn.js"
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


#: One thread's turns, with the status sequence the demo fixture carries: two
#: `ok` around a `partial`.  The thread chip shows only the last of them.
MIXED_TURNS = [
    {"seq": 5, "agent": "factor", "phase": "propose", "status": "ok", "title": "2 factors in 1 set",
     "t": None, "payload": {"mode": "root", "requested": 2, "returned": 0, "sets": []}},
    {"seq": 6, "agent": "factor", "phase": "propose", "status": "partial", "title": "2 kept, 1 dropped",
     "t": None, "payload": {"mode": "root", "requested": 2, "returned": 0, "sets": []}},
    {"seq": 7, "agent": "factor", "phase": "propose", "status": "ok", "title": "1 factor in 1 set",
     "t": None, "payload": {"mode": "root", "requested": 1, "returned": 0, "sets": []}},
]


def test_a_turn_shows_its_own_status_and_ok_stays_quiet() -> None:
    result = _run(
        "const thread = { key: 'int:int_x', startT: null };\n"
        "const turns = " + json.dumps(MIXED_TURNS) + ";\n"
        "const items = turns.map((turn) => {\n"
        "  const li = talkTurn(thread, turn, false, null);\n"
        "  const line = li.children[0];\n"
        "  const chips = [];\n"
        "  const walk = (node) => {\n"
        "    if (!node || typeof node !== 'object') return;\n"
        "    if (String(node.className).indexOf('mini-chip') === 0) {\n"
        "      chips.push({ text: flatten(node), cls: String(node.className) });\n"
        "      return;\n"
        "    }\n"
        "    for (const child of node.children || []) walk(child);\n"
        "  };\n"
        "  walk(line);\n"
        "  return { seq: turn.seq, chips: chips };\n"
        "});\n"
        "process.stdout.write(JSON.stringify(items));"
    )
    by_seq = {item["seq"]: item["chips"] for item in result}
    assert by_seq[6] == [{"text": "partial", "cls": "mini-chip status-partial"}], (
        "the turn that was incomplete has to say so on its own line"
    )
    assert by_seq[5] == [], "an ok turn draws no chip: every line saying ok is noise"
    assert by_seq[7] == []


#: A rewrite pair with a few fields changed and a few carried over unchanged.
REWRITE_PAYLOAD = {
    "verdict": "novel",
    "dropped": False,
    "original": {
        "intuition_id": "int_old",
        "title": "上游涨价沿产业链传导",
        "thesis": "成本传导有时滞。",
        "mechanism": "议价地位决定转嫁能力。",
        "mechanism_tags": ["supply_chain"],
        "signal_source": "分行业毛利率",
        "signal_horizon_days": 120,
        "direction": "long_short",
        "failure_mode": "弹性当季显著、跨季为零。",
        "universe": "csi_all",
        "extra_tags": ["long_only"],
        "verdict": "duplicate",
        "status": "proposed",
    },
    "rewritten": {
        "intuition_id": "int_new",
        "title": "上游涨价沿产业链传导（改口径）",
        "thesis": "成本传导有时滞，且分析师更新滞后。",
        "mechanism": "议价地位决定转嫁能力。",
        "mechanism_tags": ["supply_chain", "info_diffusion"],
        "signal_source": "分行业毛利率与营业成本",
        "signal_horizon_days": 60,
        "direction": "long_short",
        "failure_mode": "口径调整后弹性消失。",
        "universe": "csi_all",
        "extra_tags": [],
        "verdict": "novel",
        "status": "proposed",
    },
}


def test_the_rewrite_card_carries_the_same_fields_as_the_draft_card() -> None:
    result = _run(
        "const payload = " + json.dumps(REWRITE_PAYLOAD) + ";\n"
        "const wrap = noveltyBody(payload, { phase: 'rewrite' }, null);\n"
        "process.stdout.write(JSON.stringify({ boxes: collectBoxes(wrap, []),\n"
        "  text: flatten(wrap) }));"
    )
    boxes = result["boxes"]
    assert [box["title"] for box in boxes] == ["original", "rewritten"]
    left, right = boxes[0]["rows"], boxes[1]["rows"]
    assert [row["label"] for row in left] == [row["label"] for row in right], (
        "both sides read the same field list, in the same order"
    )
    labels = [row["label"] for row in left]
    for field in ("mechanism", "failure mode", "signal source", "horizon (days)", "direction",
                  "universe", "extra tags", "verdict", "status", "mechanism tags"):
        assert field in labels, f"{field} was recorded and never drawn"
    values = {row["label"]: row["value"] for row in right}
    assert values["mechanism"] == "议价地位决定转嫁能力。"
    assert values["failure mode"] == "口径调整后弹性消失。"
    assert values["signal source"] == "分行业毛利率与营业成本"
    assert values["horizon (days)"] == "60"
    assert values["universe"] == "csi_all"
    assert values["verdict"] == "novel"
    assert values["status"] == "proposed"

    # A field the rewrite changed is marked on both sides; one it left alone is not.
    changed_left = {row["label"] for row in left if row["changed"]}
    changed_right = {row["label"] for row in right if row["changed"]}
    for field in ("thesis", "title", "horizon (days)", "verdict", "failure mode"):
        assert field in changed_left and field in changed_right, f"{field} changed and is unmarked"
    for field in ("mechanism", "direction", "universe", "status"):
        assert field not in changed_left, f"{field} is identical on both sides and must not be marked"
    assert "changed" in result["text"]


#: The real fixture's original record: a title and an id, nothing else.  On that
#: record every compared field has no before-state, and marking all twelve is a
#: wall of chips that hides the edits the card exists to show.
THIN_ORIGINAL_PAYLOAD = {
    "verdict": "novel",
    "dropped": False,
    "original": {"intuition_id": "int_old", "title": "营运资本错配"},
    "rewritten": REWRITE_PAYLOAD["rewritten"],
}


def test_a_thin_original_is_said_once_instead_of_a_chip_per_row() -> None:
    result = _run(
        "const payload = " + json.dumps(THIN_ORIGINAL_PAYLOAD) + ";\n"
        "const wrap = noveltyBody(payload, { phase: 'rewrite' }, null);\n"
        "process.stdout.write(JSON.stringify({ boxes: collectBoxes(wrap, []),\n"
        "  text: flatten(wrap) }));"
    )
    left, right = result["boxes"][0]["rows"], result["boxes"][1]["rows"]
    assert [row["label"] for row in left if row["changed"]] == ["title"], (
        "title is the one field the original carries, so it is the one real comparison"
    )
    assert [row["label"] for row in right if row["changed"]] == ["title"]
    assert result["text"].count("changed") == 2, "one mark per side, not one per row"
    assert "carries only title" in result["text"], "the card must name what the original does carry"
    assert "11 fields have no before-state" in result["text"]


#: The rewrite loses a field the original carried.  That is a real difference,
#: and the one direction two dashes cannot express.
DROPPED_FIELD_PAYLOAD = {
    "verdict": "novel",
    "dropped": False,
    "original": dict(REWRITE_PAYLOAD["original"]),
    "rewritten": {
        key: value for key, value in REWRITE_PAYLOAD["rewritten"].items()
        if key != "failure_mode"
    },
}


def test_a_field_the_rewrite_dropped_says_which_way_it_went() -> None:
    result = _run(
        "const payload = " + json.dumps(DROPPED_FIELD_PAYLOAD) + ";\n"
        "const wrap = noveltyBody(payload, { phase: 'rewrite' }, null);\n"
        "process.stdout.write(JSON.stringify({ boxes: collectBoxes(wrap, []),\n"
        "  text: flatten(wrap) }));"
    )
    left = {row["label"]: row for row in result["boxes"][0]["rows"]}
    right = {row["label"]: row for row in result["boxes"][1]["rows"]}
    assert right["failure mode"]["value"].strip("\u2014") == "", (
        "the rewritten side has no value here, which is why the direction matters"
    )
    assert not left["failure mode"]["changed"] and not right["failure mode"]["changed"], (
        "'changed' is reserved for a field present on both sides and different"
    )
    assert "dropped in rewrite" in result["text"]
    assert "no before-state" not in result["text"], "a full original needs no coverage line"


#: Four screened verdicts.  The gate field is written in a different vocabulary
#: from the screen's own, so one row says the same thing twice (`data_available`
#: / `accepted`), one leaves the gate unset, one has the gate rejecting what the
#: screen admitted, and one is dropped by the screen itself.
SCREEN_PAYLOAD = {
    "sets": [{
        "index": 0,
        "kept": ["root_good", "root_vocab"],
        "dropped": ["root_bad"],
        "rebound": False,
        "refusal": "",
        "verdicts": [
            {"name": "root_good", "status": "data_available", "data_available": True,
             "expression": "ts_mean(adjclose, 20)", "family": "price_volume", "reason": "",
             "gate_status": "data_available", "rank_ic": 0.019, "rank_icir": 0.137,
             "coverage": 1.0, "turnover": 0.021, "gate_failures": []},
            {"name": "root_bad", "status": "evaluation_failed", "data_available": False,
             "expression": "ts_mean(volume, 20)", "family": "price_volume",
             "reason": "evaluation produced no metrics", "gate_status": "",
             "rank_ic": None, "rank_icir": None, "coverage": None, "turnover": None,
             "gate_failures": []},
            {"name": "root_gated", "status": "data_available", "data_available": True,
             "expression": "cs_rank(pb)", "family": "fundamental", "reason": "",
             "gate_status": "rejected", "rank_ic": 0.004, "rank_icir": 0.01,
             "coverage": 0.9, "turnover": 0.03, "gate_failures": []},
            {"name": "root_vocab", "status": "data_available", "data_available": True,
             "expression": "cs_rank(roe)", "family": "fundamental", "reason": "",
             "gate_status": "accepted", "rank_ic": 0.02, "rank_icir": 0.15,
             "coverage": 0.95, "turnover": 0.02, "gate_failures": []},
        ],
    }],
}


def test_a_screened_row_carries_its_formula_and_family() -> None:
    result = _run(
        "const payload = " + json.dumps(SCREEN_PAYLOAD) + ";\n"
        "const wrap = factorScreen(payload);\n"
        "process.stdout.write(JSON.stringify({ grids: collectGrids(wrap, []),\n"
        "  chips: collectByClass(wrap, 'mini-chip', []).map((el) => flatten(el)) }));"
    )
    grid = result["grids"][0]
    assert grid["head"][0] == ["factor", "status", "family", "reason",
                               "rank ic", "rank icir", "coverage", "turnover"]
    rows = {row[0].split(" ")[0]: row for row in grid["rows"]}
    # The formula is in the factor cell, under the name: the row is a verdict about
    # a formula, and a verdict without its formula cannot be read on its own.
    assert "ts_mean(volume, 20)" in rows["root_bad"][0], rows["root_bad"][0]
    assert "ts_mean(adjclose, 20)" in rows["root_good"][0]
    assert rows["root_bad"][2] == "price_volume", "family is its own column"
    # The gate chip appears only where the two fields reach different verdicts.
    assert "gate rejected" in result["chips"]
    # `accepted` and `data_available` are the same answer in two vocabularies;
    # chipping that would put a disagreement chip on every row of a clean run.
    assert "gate accepted" not in result["chips"]
    assert "gate data_available" not in result["chips"]
    assert "gate computes" not in result["chips"]


#: One draft carrying its own state words.
DRAFT_PAYLOAD = {
    "requested": 1,
    "returned": 1,
    "drafts": [{
        "intuition_id": "int_state",
        "title": "营运资本占用上升预示毛利率下滑",
        "thesis": "存货与应收同时抬升。",
        "mechanism": "占用先于盈利下修。",
        "mechanism_tags": ["working_capital"],
        "signal_source": "资产负债表",
        "signal_horizon_days": 60,
        "direction": "short_high",
        "failure_mode": "一次性备货。",
        "universe": "csi_all",
        "status": "proposed",
        "verdict": "novel",
        "rewritten": False,
    }],
}


def test_a_draft_carries_its_own_state() -> None:
    result = _run(
        "const wrap = intuitionBody(" + json.dumps(DRAFT_PAYLOAD) + ", null);\n"
        "process.stdout.write(JSON.stringify({ chips: collectByClass(wrap, 'mini-chip', [])\n"
        "  .map((el) => ({ text: flatten(el), cls: String(el.className) })),\n"
        "  verdicts: collectByClass(wrap, 'verdict-chip', [])\n"
        "    .map((el) => ({ text: flatten(el), cls: String(el.className) })) }));"
    )
    chips = {chip["text"]: chip["cls"] for chip in result["chips"]}
    assert chips.get("proposed") == "mini-chip status-proposed", "the draft's own status"
    assert chips.get("not rewritten") == "mini-chip is-muted", (
        "`rewritten: false` is a fact about the draft, not an absence"
    )
    verdicts = {chip["text"]: chip["cls"] for chip in result["verdicts"]}
    assert verdicts.get("novel") == "verdict-chip verdict-novel"


#: One turn spoken on a node, with the proposal the expansion wrote afterwards.
TURN_ON_NODE = {
    "seq": 12,
    "agent": "factor",
    "phase": "propose",
    "status": "ok",
    "title": "3 factors in 1 set",
    "t": 104.0,
    "node_id": "n0011",
    "thread": "node:n0011",
    "payload": {"mode": "sets", "requested": 3, "returned": 3, "sets": []},
}

#: The view a turn is drawn against: one evaluated node, one expansion, and the
#: proposal line that was written after the agents had already spoken.
VIEW_WITH_PROPOSAL = """
const view = {
  nodes: new Map([['n0011', { node_id: 'n0011', evaluated: true, gate_passed: false,
    skip_reason: '' }]]),
  expandByNode: new Map([['n0011', { node_id: 'n0011' }]]),
  proposalByNode: new Map([['n0011', { node_id: 'n0011', kind: 'factor', offered: 3,
    accepted: 2, refusals: [{ name: 'root_bad', reason: 'no data' }] }]]),
};
"""


def _turn_probe(view_js: str, turn: dict[str, Any]) -> dict[str, Any]:
    """Build one turn line against ``view_js`` and read back what it drew."""

    return _run(
        view_js
        + "const thread = { key: 'node:n0011', startT: 100 };\n"
        + "const li = talkTurn(thread, " + json.dumps(turn) + ", false, null, view);\n"
        + "const chip = collectByClass(li, 'node-chip', [])[0];\n"
        + "process.stdout.write(JSON.stringify({\n"
        + "  chip: chip ? { text: flatten(chip), tag: chip.tagName, cls: String(chip.className) } : null,\n"
        + "  outcome: collectByClass(li, 'turn-outcome', []).map((el) => flatten(el)),\n"
        + "  text: flatten(li) }));"
    )


def test_a_turn_names_its_node_and_the_fate_of_its_proposal() -> None:
    result = _turn_probe(VIEW_WITH_PROPOSAL, TURN_ON_NODE)
    chip = result["chip"]
    assert chip["text"] == "n0011", "the line has to name the node it was spoken on"
    assert chip["tag"] == "button", "a node the log holds is clickable"
    assert result["outcome"], "the outcome belongs on the card, not one click down"
    joined = " ".join(result["outcome"])
    # The proposal line is written after the turn, so the page joins it back on:
    # a turn never carries its own outcome.
    assert "3 offered" in joined and "2 accepted" in joined, joined
    assert "1 refused" in joined, "the refused candidate count is the informative one"
    # And what the tree did with the node.
    assert "gate failed" in joined and "expanded" in joined, joined


#: The same node, before its expansion wrote a proposal line: the agents had
#: already spoken, the proposal event had not landed yet.
VIEW_WITHOUT_PROPOSAL = """
const view = {
  nodes: new Map([['n0011', { node_id: 'n0011', evaluated: true, gate_passed: false,
    skip_reason: '' }]]),
  expandByNode: new Map([['n0011', { node_id: 'n0011' }]]),
  proposalByNode: new Map(),
};
"""


def test_a_turn_whose_proposal_is_not_written_yet_says_only_what_it_knows() -> None:
    result = _turn_probe(VIEW_WITHOUT_PROPOSAL, TURN_ON_NODE)
    joined = " ".join(result["outcome"])
    assert "proposal" not in joined, "no proposal line means no proposal claim"
    assert "gate failed" in joined, "the tree facts are still readable"


def test_a_node_the_log_does_not_hold_is_plain_text() -> None:
    result = _turn_probe("const view = { nodes: new Map(), expandByNode: new Map(),"
                         " proposalByNode: new Map() };\n", TURN_ON_NODE)
    chip = result["chip"]
    assert chip["text"] == "n0011"
    assert chip["tag"] == "span", "a chip that cannot be clicked must not look clickable"
    assert "is-muted" in chip["cls"]
    assert result["outcome"] == [], "nothing is known about this node yet"


def test_a_turn_without_a_node_draws_no_relation_row() -> None:
    turn = dict(TURN_ON_NODE)
    turn.pop("node_id")
    result = _turn_probe(VIEW_WITH_PROPOSAL, turn)
    assert result["chip"] is None, "a round turn has no node to name"
    assert result["outcome"] == []
    assert "proposal" not in result["text"]


#: A screened set that keeps one factor and drops another.  The counts were drawn
#: before the names were; a reader could not tell which factor survived.
SCREEN_NAMED_PAYLOAD = {
    "sets": [{
        "index": 0,
        "kept": ["gross_margin_yoy_expansion_industry_adj"],
        "dropped": ["gross_margin_yoy_expansion"],
        "verdicts": [],
        "rebound": False,
        "refusal": "",
    }],
}


def test_a_screened_set_names_the_factors_it_kept_and_dropped() -> None:
    result = _run(
        "const wrap = factorScreen(" + json.dumps(SCREEN_NAMED_PAYLOAD) + ");\n"
        "process.stdout.write(JSON.stringify({ text: flatten(wrap),\n"
        "  chips: collectByClass(wrap, 'tag-chip', [])\n"
        "    .map((el) => ({ text: flatten(el), cls: String(el.className) })) }));"
    )
    assert "kept (1)" in result["text"] and "dropped (1)" in result["text"]
    chips = {chip["text"]: chip["cls"] for chip in result["chips"]}
    assert chips.get("gross_margin_yoy_expansion_industry_adj") == "tag-chip is-keep"
    assert chips.get("gross_margin_yoy_expansion") == "tag-chip is-dropped"


def test_a_screened_set_from_an_old_log_draws_no_empty_names() -> None:
    payload = {"sets": [{"index": 0, "verdicts": [], "rebound": False, "refusal": ""}]}
    result = _run(
        "const wrap = factorScreen(" + json.dumps(payload) + ");\n"
        "process.stdout.write(JSON.stringify({ text: flatten(wrap),\n"
        "  chips: collectByClass(wrap, 'tag-chip', []).map((el) => flatten(el)) }));"
    )
    assert "0 kept, 0 dropped" in result["text"]
    assert "kept (" not in result["text"] and "dropped (" not in result["text"], (
        "a log that never wrote the lists must not grow empty labels"
    )
    assert result["chips"] == []


#: A critique that asked the expansion for four candidates.  `offered` is the
#: critique's consequence -- it chose the boxes, the boxes set the bill.
CRITIQUE_PAYLOAD = {
    "critique_id": "c_0003",
    "node_id": "n0011",
    "diagnosis": "the set lost its strategy",
    "evidence": [],
    "boxes": [],
    "must_keep": [],
    "confidence": 0.6,
    "source": "model",
    "offered": 4,
}


def test_a_critique_says_how_many_candidates_it_asked_for() -> None:
    result = _run(
        "const wrap = critiqueBody(" + json.dumps(CRITIQUE_PAYLOAD) + ", 'k');\n"
        "process.stdout.write(JSON.stringify({ text: flatten(wrap) }));"
    )
    assert "asked for 4 candidates" in result["text"]
    assert "critique id c_0003" in result["text"]


def test_a_critique_without_offered_adds_no_label() -> None:
    payload = dict(CRITIQUE_PAYLOAD)
    payload.pop("offered")
    result = _run(
        "const wrap = critiqueBody(" + json.dumps(payload) + ", 'k');\n"
        "process.stdout.write(JSON.stringify({ text: flatten(wrap) }));"
    )
    assert "asked for" not in result["text"], "an older critique never wrote a count"
    assert "critique id c_0003" in result["text"], "the rest of the line still reads"
