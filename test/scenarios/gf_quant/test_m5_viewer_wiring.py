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
