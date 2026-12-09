"""The candidate tables, run against the delivered viewer.js.

Two things about a candidate row changed and the tables have to follow.  A
measurement the evaluator withheld is still a number -- the diagnostics need it
-- and the table now says so beside it instead of printing it as a reading.  The
prior is one term of the old score and a newer run does not write it, so a table
whose rows carry no prior has no prior column either; an old run keeps its
column.

The helpers are sliced out of ``viewer.js`` as it ships and run under node, so
these assertions are about the page that is delivered and not about a copy of
it.  A missing node binary is a skip with a reason, as in the other M5 files.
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

TRANSCRIPT = "// ---- the transcript and the descent"
REDUCER = "\n// ---- the journal reducer"
CARD = "// ---- the server's card"
OBSERVATORY = "\n// ---- the observatory"
DECISIONS = "// ---- Decisions"
BRANCHES = "\n// ---- Branches"

#: Enough DOM for the two tables: they create elements, set a class, a text and
#: a title, and append children.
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

// One entry per table: its header row and its body rows, cell by cell.
function collectGrids(node, out) {
  if (node === null || typeof node !== 'object') return out;
  if (node.tagName === 'table' && String(node.className || '').split(' ').indexOf('grid') !== -1) {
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
"""


def _slice(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    stop = source.index(end, begin)
    return source[begin:stop]


def _run(script_body: str) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the candidate tables cannot be exercised")

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            # The constants and the tolerant accessors, as delivered.
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            _slice(source, "const fmtQ =", "\n// A quant reads"),
            _slice(source, "function truncate", "\nfunction el("),
            _slice(source, "function el(", "\nfunction svgEl"),
            _slice(source, "function section(", "\nfunction tableScroll("),
            _slice(source, "function tableScroll(", "\nfunction dataTable("),
            _slice(source, "function dataTable(", "\n// The five numbers"),
            _slice(source, "function cellValue(", "\nfunction disclosure("),
            # The hop helpers, the node card and the ledger.
            _slice(source, TRANSCRIPT, REDUCER),
            _slice(source, CARD, OBSERVATORY),
            _slice(source, DECISIONS, BRANCHES),
            DOM_STUB,
            script_body,
        ]
    )
    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir) / "render_candidates.js"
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


def _candidate(child_id: str, own_q: float | None, **extra: object) -> dict[str, Any]:
    """One candidate row, as a select event carries it."""

    row: dict[str, Any] = {
        "child_id": child_id,
        "label": child_id,
        "depth": 2,
        "own_q": own_q,
        "q_norm": 0.0,
        "bonus": 0.0,
        "score": 0.0,
        "terminal": False,
    }
    row.update(extra)
    return row


def _event(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "event": "select",
        "seq": 3,
        "parent_id": "root/a",
        "chosen_label": candidates[0]["label"],
        "chosen": dict(candidates[0]),
        "candidates": candidates,
        "margin": 0.1,
    }


def _tables(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The two candidate tables, drawn from one select event."""

    return _run(
        "const event = "
        + json.dumps(_event(candidates))
        + ";\n"
        "const view = { selectByChild: new Map([['root/a/0', event]]), hasJournal: true };\n"
        "const card = renderSelectionBreakdown(view, { node_id: 'root/a/0' });\n"
        "const hop = hopBlock(event, 0);\n"
        "const grids = collectGrids(card, []).concat(collectGrids(hop, []));\n"
        "process.stdout.write(JSON.stringify({ tables: grids }));"
    )["tables"]


def _offered_table(
    offered: list[dict[str, Any]],
    taken: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """The offered-actions table, drawn from one expand event."""

    event = {
        "event": "expand",
        "seq": 4,
        "node_id": "root/a/0",
        "parent_id": "root/a",
        "offered": offered,
        "taken": taken,
        "offered_truncated": False,
    }
    return _run(
        "const event = "
        + json.dumps(event)
        + ";\n"
        "const view = { expandByNode: new Map([['root/a/0', event]]), rootId: 'root' };\n"
        "const block = renderOfferedActions(view, { node_id: 'root/a/0' });\n"
        "process.stdout.write(JSON.stringify({ tables: collectGrids(block, []) }));"
    )["tables"]


def test_a_withheld_measurement_is_marked_beside_the_number() -> None:
    """The number stays -- the diagnostics need it -- and says it may not be read.

    A row whose measurement the evaluator withheld is printed with the number and
    a marker, in the node card and in the descent ledger alike.
    """

    result = _run(
        "process.stdout.write(JSON.stringify({"
        "withheld: candidateOwnQText({ own_q: 0.3, measurement_valid: false }),"
        "plain: candidateOwnQText({ own_q: 0.3 }) }));"
    )

    assert result["withheld"] == "0.3000 (withheld)"
    assert result["plain"] == "0.3000"

    tables = _tables(
        [
            _candidate("root/a/0", 0.30),
            _candidate("root/a/1", 0.05, measurement_valid=False),
        ]
    )
    assert tables, "neither table was drawn"
    for table in tables:
        rows = [row for row in table["rows"] if "withheld" in " ".join(row)]
        assert rows, "the withheld row is not marked in this table"
        assert "0.0500 (withheld)" in " ".join(rows[0])


def test_the_prior_column_is_left_out_when_no_row_carries_one() -> None:
    """A column of dashes beside real numbers is noise.

    A newer run does not write a prior, so the table has no prior column; an old
    run's rows carry one and keep the column.
    """

    without = _tables([_candidate("root/a/0", 0.30), _candidate("root/a/1", 0.05)])
    assert without, "neither table was drawn"
    for table in without:
        labels = [cell for row in table["head"] for cell in row]
        assert "prior" not in labels

    with_prior = _tables(
        [
            _candidate("root/a/0", 0.30, prior=0.25),
            _candidate("root/a/1", 0.05, prior=0.25),
        ]
    )
    for table in with_prior:
        labels = [cell for row in table["head"] for cell in row]
        assert "prior" in labels


def test_the_offered_actions_table_drops_an_empty_prior_column() -> None:
    """The same rule as the candidate tables.

    A newer run writes no prior on the actions it offered, so the column would
    be a column of dashes beside the labels; an old run's rows carry one and
    keep the column.
    """

    action = {"label": "add_factor", "kind": "add_factor", "detail": ""}
    without = _offered_table([action], dict(action))
    assert without, "no table was drawn"
    for table in without:
        labels = [cell for row in table["head"] for cell in row]
        assert "prior" not in labels

    old_action = dict(action, prior=0.5)
    with_prior = _offered_table([old_action], dict(old_action))
    for table in with_prior:
        labels = [cell for row in table["head"] for cell in row]
        assert "prior" in labels


def test_the_helper_answers_whether_a_list_carries_a_prior() -> None:
    result = _run(
        "process.stdout.write(JSON.stringify({"
        "none: candidatesHavePrior([{ own_q: 0.1 }]),"
        "some: candidatesHavePrior([{ own_q: 0.1 }, { prior: 0.25 }]) }));"
    )

    assert result["none"] is False
    assert result["some"] is True
