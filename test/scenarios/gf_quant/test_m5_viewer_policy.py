"""The page's own decisions, exercised through node rather than through the DOM.

``viewer/assets/policy.js`` holds the four answers the page has to get right and
used to get wrong in two places: which Q to print, when to refetch the card set,
which card covers a node, and how the two directive boxes are drawn.  Keeping
them in a plain script with a CommonJS export means a test can call them without
a browser, and the mutation sweep can break one of them and watch this file go
red.

A missing node binary is a skip with a reason rather than a silent pass: these
assertions are the only cover the page's logic has.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

POLICY = (
    Path(__file__).resolve().parents[3]
    / "rdagent"
    / "scenarios"
    / "gf_quant"
    / "strategy"
    / "search"
    / "viewer"
    / "assets"
    / "policy.js"
)


def _evaluate(expression: str) -> object:
    """Run one expression against policy.js and return its JSON result."""

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the page's decision helpers cannot be exercised")
    script = (
        "const policy = require(" + json.dumps(POLICY.as_posix()) + ");\n"
        "const out = (" + expression + ");\n"
        "process.stdout.write(JSON.stringify(out === undefined ? null : out));\n"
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


def test_the_q_printed_is_the_servers_reading_and_not_a_gated_average() -> None:
    """The tree's Q and the card's own_q are one number.

    The old rule refused to print a Q unless ``gate_passed`` was true and then
    averaged ``q_sum / q_valid``, so a node that failed the gate showed nothing on
    the tree while its card showed the reading.  The gate is a separate verdict.
    """

    result = _evaluate(
        "({"
        " card_wins: policy.qValue({own_q: 0.1}, {own_q: 0.42}),"
        " node_only: policy.qValue({own_q: 0.31, gate_passed: false}, null),"
        " no_reading: policy.qValue({gate_passed: true, q_sum: 3, q_valid: 1}, null)"
        "})"
    )
    assert result["card_wins"] == 0.42
    assert result["node_only"] == 0.31, "a failed gate must not hide the reading"
    assert result["no_reading"] is None, "a Q is never recomputed from q_sum and q_valid"


def test_both_directive_boxes_are_drawn_and_the_empty_one_says_so() -> None:
    """One filled box leaves the other on screen as an empty box.

    The table used to drop a blank directive row, so "the critique asked for a
    factor edit and nothing else" looked like "there was no strategy layer".
    """

    result = _evaluate(
        "policy.boxStates({boxes: {factor: true, strategy: false},"
        " factor_directive: {value: 'extend the window'},"
        " strategy_directive: {value: ''}})"
    )
    assert [box["key"] for box in result] == ["factor", "strategy"]
    assert result[0]["filled"] is True
    assert result[0]["text"] == "extend the window"
    assert result[1]["filled"] is False
    assert result[1]["text"] == ""

    both = _evaluate(
        "policy.boxStates({boxes: {factor: false, strategy: false},"
        " factor_directive: {value: ''}, strategy_directive: {value: ''}})"
    )
    assert len(both) == 2, "a critique that filled neither box still has two boxes"
    assert [box["filled"] for box in both] == [False, False]


def test_the_card_set_is_refetched_only_when_a_node_appears() -> None:
    """Polling reads events every tick; the cards are pulled when a node is new.

    The page has to see a live run's newest node as a card, and it must not pull
    the whole card set on every tick to do it.
    """

    result = _evaluate(
        "({"
        " grew: policy.shouldRefreshCards(3, 4),"
        " same: policy.shouldRefreshCards(4, 4),"
        " shrunk: policy.shouldRefreshCards(4, 3),"
        " first: policy.shouldRefreshCards(0, 1)"
        "})"
    )
    assert result["grew"] is True
    assert result["same"] is False
    assert result["shrunk"] is False
    assert result["first"] is True


def test_a_node_the_server_described_is_rendered_from_its_card() -> None:
    """The detail panel takes the card when there is one, and only then falls back."""

    result = _evaluate(
        "({"
        " hit: policy.cardFor('root/a', {['root/a']: {node_id: 'root/a', own_q: 0.3}}),"
        " miss: policy.cardFor('root/b', {['root/a']: {node_id: 'root/a'}}),"
        " empty: policy.cardFor('root/a', {})"
        "})"
    )
    assert result["hit"]["own_q"] == 0.3
    assert result["miss"] is None
    assert result["empty"] is None
