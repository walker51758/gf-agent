"""The transcript and the descent ledger, run against the delivered viewer.js.

The five-agent chain writes a stream of `agent` events; the page turns that
stream into threads, blocks of consecutive same-agent turns, and descents.  All
three are arithmetic over the event list, so this file slices the helpers out of
``viewer.js`` as it ships and runs them under node -- no DOM, no browser.

The slice is delimited by two section banners.  Moving the helpers without
moving the banners, or renaming a banner, fails here rather than passing
quietly: ``str.index`` raises when an anchor is gone.

A missing node binary is a skip with a reason, as in the polling test.
"""

from __future__ import annotations

import json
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

START = "// ---- the transcript and the descent"
END = "\n// ---- the journal reducer"


def _slice(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    stop = source.index(end, begin)
    return source[begin:stop]


def _run(script_body: str) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the transcript helpers cannot be exercised")

    source = VIEWER.read_text(encoding="utf-8")
    script = "\n".join(
        [
            "'use strict';",
            # The delimited constants the helpers read values through, and the
            # tolerant accessors, as delivered.
            _slice(source, "const DASH =", "\nconst NS ="),
            _slice(source, "const isObj =", "\nconst fmtQ ="),
            # The transcript helpers themselves.
            _slice(source, START, END),
            script_body,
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


#: Agents in the order the chain speaks.  Deliberately shuffled on input: the
#: journal writes in seq order and the helper must not depend on the caller
#: having sorted anything.
TURN_EVENTS = [
    {"seq": 9, "event": "agent", "agent": "strategy", "phase": "design",
     "thread": "node:n0001", "node_id": "n0001", "status": "ok", "title": "designed s"},
    {"seq": 2, "event": "agent", "agent": "intuition", "phase": "draft",
     "thread": "round", "node_id": None, "status": "partial", "title": "3 drafted"},
    {"seq": 5, "event": "agent", "agent": "factor", "phase": "propose",
     "thread": "node:n0001", "node_id": "n0001", "status": "ok", "title": "2 factors"},
    {"seq": 3, "event": "agent", "agent": "novelty", "phase": "judge",
     "thread": "round", "node_id": None, "status": "ok", "title": "3 judged"},
    {"seq": 6, "event": "agent", "agent": "factor", "phase": "screen",
     "thread": "node:n0001", "node_id": "n0001", "status": "partial", "title": "2 kept"},
    {"seq": 4, "event": "agent", "agent": "novelty", "phase": "rewrite",
     "thread": "round", "node_id": None, "status": "ok", "title": "rewrote one"},
]

CRITIQUE_EVENT = {
    "seq": 7,
    "t": 1_700_000_007.0,
    "event": "critique",
    "node_id": "n0001",
    "critique_id": "c_0001",
    "diagnosis": "四个因子与噪声无法区分。",
    "evidence": ["rank_ic=0.0019", "information_ratio=-0.265"],
    "boxes": ["factor", "strategy"],
    "factor_directive": "换成行业外溢变量",
    "strategy_directive": "",
    "must_keep": ["公告日对齐"],
    "success_criterion": "净超额提高",
    "confidence": 0.62,
    "issues": [],
}


def test_turns_group_into_threads_in_seq_order_and_the_newest_thread_comes_first() -> None:
    result = _run(
        "const turns = " + json.dumps(TURN_EVENTS) + ";\n"
        "const threads = orderThreads(groupAgentTurns(turns));\n"
        "process.stdout.write(JSON.stringify({\n"
        "  threads: threads.map((t) => ({ key: t.key, seqs: t.turns.map(turnSeq),\n"
        "    agents: t.agents, lastSeq: t.lastSeq, status: t.status })),\n"
        "}));"
    )
    threads = result["threads"]
    assert [thread["key"] for thread in threads] == ["node:n0001", "round"], (
        "threads are ordered by the seq of their latest turn, newest first"
    )
    # Within a thread the order is seq order, whatever order the list arrived in.
    assert threads[1]["seqs"] == [2, 3, 4]
    assert threads[1]["agents"] == ["intuition", "novelty"]
    assert threads[1]["status"] == "ok"
    assert threads[1]["lastSeq"] == 4
    assert threads[0]["seqs"] == [5, 6, 9], "the shuffled input must not reach the output"
    assert threads[0]["lastSeq"] == 9


def test_consecutive_turns_by_one_agent_merge_into_one_block_of_sub_steps() -> None:
    result = _run(
        "const turns = " + json.dumps(TURN_EVENTS) + ";\n"
        "const threads = orderThreads(groupAgentTurns(turns));\n"
        "process.stdout.write(JSON.stringify({\n"
        "  round: mergeTurnBlocks(threads[1].turns).map((b) => ({ agent: b.agent, seqs: b.turns.map(turnSeq) })),\n"
        "  node: mergeTurnBlocks(threads[0].turns).map((b) => ({ agent: b.agent, seqs: b.turns.map(turnSeq) })),\n"
        "}));"
    )
    assert result["round"] == [
        {"agent": "intuition", "seqs": [2]},
        {"agent": "novelty", "seqs": [3, 4]},
    ], "two novelty turns in a row are one block with two sub-steps"
    assert result["node"] == [{"agent": "factor", "seqs": [5, 6]}, {"agent": "strategy", "seqs": [9]}]


def test_a_critique_event_folds_into_the_transcript_with_every_field_kept() -> None:
    result = _run(
        "const turn = critiqueTurn(" + json.dumps(CRITIQUE_EVENT) + ");\n"
        "const threads = groupAgentTurns([turn]);\n"
        "process.stdout.write(JSON.stringify({ turn: turn, key: threads[0].key,\n"
        "  payload_keys: Object.keys(turn.payload).sort() }));"
    )
    turn = result["turn"]
    assert turn["agent"] == "critique"
    assert turn["phase"] == "critique"
    assert turn["thread"] == "node:n0001", "the critique speaks in the node's thread"
    assert turn["status"] == "ok"
    assert result["key"] == "node:n0001"
    assert turn["payload"]["evidence"] == CRITIQUE_EVENT["evidence"]
    assert turn["payload"]["factor_directive"] == "换成行业外溢变量"
    assert turn["payload"]["confidence"] == 0.62
    # The envelope is not payload; everything else the event carried is.
    assert "event" not in turn["payload"]
    assert "seq" not in turn["payload"]
    assert "diagnosis" in result["payload_keys"]
    assert turn["title"], "a folded critique still needs a one-line summary"


#: Two descents with an evaluate between them, and a third group that must not
#: start until the expand has been seen.
DESCENT_EVENTS = [
    {"seq": 10, "event": "select", "parent_id": "root",
     "chosen_label": "root:a", "margin": 0.32,
     "candidates": [
         {"label": "root:a", "child_id": "n1", "depth": 1, "q_norm": 0.76, "bonus": 0.33},
         {"label": "root:b", "child_id": "n2", "depth": 1, "q_norm": -0.24, "bonus": 0.33},
     ]},
    {"seq": 11, "event": "select", "parent_id": "n1",
     "chosen_label": "add_factor:x", "margin": 0.16,
     "candidates": [
         {"label": "add_factor:x", "child_id": "n3", "depth": 2, "q_norm": 0.93, "bonus": 0.27},
         {"label": "add_factor:y", "child_id": "n4", "depth": 2, "q_norm": 0.77, "bonus": 0.27},
     ]},
    {"seq": 12, "event": "expand", "node_id": "n3", "parent_id": "n1"},
    {"seq": 13, "event": "select", "parent_id": "n1", "chosen_label": "only",
     "candidates": [{"label": "only", "child_id": "n5", "depth": 2, "q_norm": 0.1, "bonus": 0.2}]},
    {"seq": 14, "event": "evaluate", "node_id": "n5"},
    {"seq": 15, "event": "select", "parent_id": "root", "chosen_label": "root:c",
     "candidates": [{"label": "root:c", "child_id": "n6", "depth": 1, "q_norm": 0.5, "bonus": 0.3}]},
    {"seq": 16, "event": "select", "parent_id": "n6", "chosen_label": "root:c/x",
     "candidates": [{"label": "root:c/x", "child_id": "n7", "depth": 2, "q_norm": 0.6, "bonus": 0.2}]},
]


def test_contiguous_selects_are_one_descent_and_an_expand_or_evaluate_ends_it() -> None:
    result = _run(
        "const events = " + json.dumps(DESCENT_EVENTS) + ";\n"
        "const descents = groupDescents(events, events.length - 1);\n"
        "process.stdout.write(JSON.stringify(descents.map((d) => ({\n"
        "  seqs: d.hops.map((h) => h.seq), final: d.finalChildId, margins: d.hops.map((h) => h.margin),\n"
        "}))));"
    )
    assert [descent["seqs"] for descent in result] == [[10, 11], [13], [15, 16]]
    assert result[0]["final"] == "n3", "the descent arrived at the deepest chosen child"
    assert result[1]["final"] == "n5"
    assert result[2]["final"] == "n7"


def test_the_descent_list_honours_the_replay_prefix() -> None:
    result = _run(
        "const events = " + json.dumps(DESCENT_EVENTS) + ";\n"
        "process.stdout.write(JSON.stringify({\n"
        "  mid: groupDescents(events, 0).map((d) => d.hops.length),\n"
        "  afterFirstStop: groupDescents(events, 2).map((d) => d.hops.length),\n"
        "}));"
    )
    assert result["mid"] == [1], "a prefix ending on the first select shows one hop, not the whole descent"
    assert result["afterFirstStop"] == [2], "the prefix ends after the second select and before the expand"


def test_a_legacy_journal_yields_an_empty_transcript() -> None:
    legacy = [
        {"seq": 1, "event": "run_start", "root_id": "root"},
        {"seq": 2, "event": "expand", "node_id": "n1", "parent_id": "root"},
        {"seq": 3, "event": "evaluate", "node_id": "n1", "own_q": 0.1},
        {"seq": 4, "event": "backprop", "visited": []},
    ]
    result = _run(
        "const events = " + json.dumps(legacy) + ";\n"
        "const turns = events.filter((e) => e.event === 'agent' || e.event === 'critique');\n"
        "process.stdout.write(JSON.stringify({\n"
        "  threads: groupAgentTurns(turns).length,\n"
        "  descents: groupDescents(events, events.length - 1).length,\n"
        "  blocks: mergeTurnBlocks([]).length,\n"
        "}));"
    )
    assert result == {"threads": 0, "descents": 0, "blocks": 0}


#: A depth-first walk coming back up.  The walk takes the root's first child,
#: takes that child's first grandchild, finds nothing it can do there, and comes
#: back to the child to take the next grandchild.  No expand, evaluate or
#: backprop is written between the second and third select, so the only thing
#: separating the two attempts is that the third select stands under `a` while
#: the walk had just descended into `a1`.
BACKTRACK_EVENTS = [
    {"seq": 30, "event": "select", "parent_id": "root", "chosen_label": "root:a",
     "candidates": [
         {"label": "root:a", "child_id": "a", "depth": 1, "q_norm": 0.70, "bonus": 0.30},
         {"label": "root:b", "child_id": "b", "depth": 1, "q_norm": 0.20, "bonus": 0.30},
     ]},
    {"seq": 31, "event": "select", "parent_id": "a", "chosen_label": "add:x",
     "candidates": [
         {"label": "add:x", "child_id": "a1", "depth": 2, "q_norm": 0.80, "bonus": 0.20},
         {"label": "add:y", "child_id": "a2", "depth": 2, "q_norm": 0.40, "bonus": 0.20},
     ]},
    {"seq": 32, "event": "select", "parent_id": "a", "chosen_label": "add:y",
     "candidates": [
         {"label": "add:y", "child_id": "a2", "depth": 2, "q_norm": 0.40, "bonus": 0.20},
     ]},
    {"seq": 33, "event": "expand", "node_id": "a2", "parent_id": "a"},
]


def test_a_walk_that_backtracks_starts_a_new_descent_at_the_fork_it_returns_to() -> None:
    result = _run(
        "const events = " + json.dumps(BACKTRACK_EVENTS) + ";\n"
        "const descents = groupDescents(events, events.length - 1);\n"
        "process.stdout.write(JSON.stringify(descents.map((d) => ({\n"
        "  seqs: d.hops.map((h) => h.seq), final: d.finalChildId, parent: d.parentId,\n"
        "  refusedAt: d.refusedAt,\n"
        "}))));"
    )
    assert [descent["seqs"] for descent in result] == [[30, 31], [32]], (
        "the second try under the same fork is a second attempt, not another hop of the first"
    )
    assert result[0]["final"] == "a1"
    assert result[1]["final"] == "a2"
    assert result[1]["parent"] == "a", "the card can say it was attempted from the fork, not from the root"
    assert result[0]["refusedAt"] == "", "the first attempt did reach a node"


#: A fork the walk looks at and takes nothing from, then the same fork with a
#: choice.  The refusal leaves the walk standing where it was, so the next select
#: under that same parent is a new ballot -- it must not be appended to the one
#: that already failed, or the ledger reads as a two-hop descent that refused and
#: then somehow chose.
REFUSAL_EVENTS = [
    {"seq": 40, "event": "select", "parent_id": "a", "chosen_label": "",
     "candidates": [
         {"label": "add:x", "child_id": "a3", "depth": 2, "q_norm": 0.31, "bonus": 0.20},
         {"label": "add:y", "child_id": "a4", "depth": 2, "q_norm": 0.29, "bonus": 0.20},
     ]},
    {"seq": 41, "event": "select", "parent_id": "a", "chosen_label": "add:y",
     "candidates": [
         {"label": "add:y", "child_id": "a4", "depth": 2, "q_norm": 0.29, "bonus": 0.20},
     ]},
]


def test_a_refusal_is_not_joined_by_the_next_ballot_under_the_same_fork() -> None:
    result = _run(
        "const events = " + json.dumps(REFUSAL_EVENTS) + ";\n"
        "const descents = groupDescents(events, events.length - 1);\n"
        "process.stdout.write(JSON.stringify(descents.map((d) => ({\n"
        "  seqs: d.hops.map((h) => h.seq), final: d.finalChildId, refusedAt: d.refusedAt,\n"
        "}))));"
    )
    assert [descent["seqs"] for descent in result] == [[40], [41]]
    assert result[0]["refusedAt"] == "a", "the attempt died at the fork it could not choose under"
    assert result[0]["final"] == "", "a refusal arrives nowhere, so there is no leaf to point at"
    assert result[1]["final"] == "a4"
    assert result[1]["refusedAt"] == ""


def test_the_transcript_reverses_for_a_branch_that_is_read_as_a_story() -> None:
    result = _run(
        "const turns = " + json.dumps(TURN_EVENTS) + ";\n"
        "const threads = groupAgentTurns(turns);\n"
        "process.stdout.write(JSON.stringify({\n"
        "  newest: orderThreads(threads).map((t) => t.key),\n"
        "  oldest: orderThreads(threads, false).map((t) => t.key),\n"
        "}));"
    )
    assert result["newest"] == ["node:n0001", "round"]
    assert result["oldest"] == ["round", "node:n0001"], (
        "a scoped read is one branch's story and runs in the order it happened"
    )


#: Three drafts, as the round's one intuition turn reports them.
DRAFT_TURN = [
    {"intuition_id": "int_a", "title": "a"},
    {"intuition_id": "int_b", "title": "b"},
    {"intuition_id": "int_c", "title": "c"},
]


def test_a_scoped_round_narrows_to_the_branchs_draft_and_never_to_an_empty_table() -> None:
    result = _run(
        "const drafts = " + json.dumps(DRAFT_TURN) + ";\n"
        "const ids = (scope) => scope.items.map((d) => d.intuition_id);\n"
        "process.stdout.write(JSON.stringify({\n"
        "  unscoped: (() => { const s = narrowToDraft(drafts, '');\n"
        "    return { ids: ids(s), narrowed: s.narrowed, found: s.found, total: s.total }; })(),\n"
        "  one: (() => { const s = narrowToDraft(drafts, 'int_b');\n"
        "    return { ids: ids(s), narrowed: s.narrowed, found: s.found, total: s.total }; })(),\n"
        "  absent: (() => { const s = narrowToDraft(drafts, 'int_zzz');\n"
        "    return { ids: ids(s), narrowed: s.narrowed, found: s.found, total: s.total }; })(),\n"
        "  onlyOne: (() => { const s = narrowToDraft(drafts.slice(1, 2), 'int_b');\n"
        "    return { ids: ids(s), narrowed: s.narrowed, found: s.found, total: s.total }; })(),\n"
        "}));"
    )
    assert result["unscoped"] == {"ids": ["int_a", "int_b", "int_c"], "narrowed": False,
                                  "found": False, "total": 3}
    assert result["one"] == {"ids": ["int_b"], "narrowed": True, "found": True, "total": 3}, (
        "the total stays the turn's own count so the renderer can say how many were hidden"
    )
    assert result["absent"] == {"ids": ["int_a", "int_b", "int_c"], "narrowed": False,
                                "found": False, "total": 3}, (
        "an id this turn never mentions must not empty the table"
    )
    assert result["onlyOne"] == {"ids": ["int_b"], "narrowed": False, "found": True, "total": 1}


#: Three refusals that look alike in the ledger and are three different facts.
REFUSAL_HOPS = {
    "live": {"seq": 1, "event": "select", "parent_id": "n0010", "chosen_label": "",
             "candidates": [{"label": "a", "child_id": "n1", "terminal": False},
                            {"label": "b", "child_id": "n2"}]},
    "allTerminal": {"seq": 2, "event": "select", "parent_id": "n0010", "chosen_label": "",
                    "candidates": [{"label": "a", "child_id": "n1", "terminal": True}]},
    "noCandidates": {"seq": 3, "event": "select", "parent_id": "n0010", "chosen_label": ""},
}


def test_a_refusal_says_which_kind_of_empty_it_was() -> None:
    result = _run(
        "const hops = " + json.dumps(REFUSAL_HOPS) + ";\n"
        "const out = {};\n"
        "for (const key of Object.keys(hops)) out[key] = refusalText(hops[key]);\n"
        "process.stdout.write(JSON.stringify(out));"
    )
    # A scored, non-terminal candidate under a fork that took nothing means every
    # child it could still reach had already been walked -- not that the fork was
    # empty, which is what the table underneath would contradict.
    assert result["live"] == (
        "no untried child left under n0010 \u2014 every candidate below is terminal or already walked"
    )
    assert "nothing on this fork could be expanded" not in result["live"]
    assert result["allTerminal"] == "every candidate under n0010 is terminal"
    assert "recorded no candidates" in result["noCandidates"]


#: Records shaped the way ``FactorVerdict`` writes them on a real run, plus the
#: two strings journals from before the enum carry, plus one code nobody has
#: written yet.  ``data_available`` is the verdict; ``status`` is the reason.
VERDICT_RECORDS = {
    "computes": {"status": "data_available", "data_available": True},
    "failed": {"status": "evaluation_failed", "data_available": False},
    "missingField": {"status": "field_not_in_cache", "data_available": False},
    "unparseable": {"status": "expression_unparseable"},
    "unregistered": {"status": "not_registered", "data_available": False},
    "legacyAccept": {"status": "accepted"},
    "legacyReject": {"status": "rejected"},
    "unknown": {"status": "some_future_code"},
    # The boolean is the verdict even when the code sounds like a failure.
    "booleanWins": {"status": "evaluation_failed", "data_available": True},
}


def test_a_real_verdict_is_named_and_greyed_out() -> None:
    result = _run(
        "const records = " + json.dumps(VERDICT_RECORDS) + ";\n"
        "const out = {};\n"
        "for (const key of Object.keys(records)) out[key] = factorVerdict(records[key]);\n"
        "process.stdout.write(JSON.stringify(out));"
    )
    assert result["computes"] == {"raw": "data_available", "label": "computes", "dropped": False}
    # The two the real fixture carries.  ``evaluation_failed`` is a reason, not a
    # verdict: the drop is the boolean, and the label is a sentence.
    assert result["failed"] == {"raw": "evaluation_failed", "label": "evaluation failed", "dropped": True}
    assert result["missingField"] == {"raw": "field_not_in_cache", "label": "field missing", "dropped": True}
    assert result["unregistered"]["label"] == "not registered"
    assert result["unregistered"]["dropped"] is True, "a failure code with no boolean is still a drop"
    # No boolean, but the code itself says the factor never computed.
    assert result["unparseable"] == {
        "raw": "expression_unparseable", "label": "unparseable", "dropped": True,
    }
    # Older journals put the verdict in the status.
    assert result["legacyAccept"]["dropped"] is False
    assert result["legacyReject"]["dropped"] is True
    # An unknown code is shown as itself rather than tidied into "unknown".
    assert result["unknown"] == {"raw": "some_future_code", "label": "some_future_code", "dropped": False}
    # The boolean answers the question even when the code disagrees.
    assert result["booleanWins"]["dropped"] is False
    assert result["booleanWins"]["label"] == "evaluation failed"


#: A root-mode propose turn as the emitter wrote it (``returned`` counts sets),
#: and the shape the second engineer is moving to (``returned`` counts drafts and
#: ``set_count`` is present).
PROPOSE_PAYLOADS = {
    "realRoot": {"mode": "root", "requested": 6, "returned": 1,
                 "sets": [{"index": 0, "drafts": [{"name": "a"}, {"name": "b"}]}]},
    "newShape": {"mode": "root", "requested": 6, "returned": 5, "set_count": 2,
                 "sets": [{"index": 0, "drafts": [{"name": "a"}, {"name": "b"}, {"name": "c"}]},
                          {"index": 1, "drafts": [{"name": "d"}, {"name": "e"}]}]},
    "oneOfMany": {"mode": "repair", "requested": 4, "returned": 1,
                  "sets": [{"index": 0, "drafts": [{"name": "a"}]}]},
    "nothing": {"mode": "root", "requested": 4, "returned": 0, "sets": []},
    "noRequest": {"mode": "root", "returned": 2, "sets": [{"drafts": [{"name": "a"}, {"name": "b"}]}]},
}


def test_the_propose_header_counts_factor_drafts_not_sets() -> None:
    result = _run(
        "const payloads = " + json.dumps(PROPOSE_PAYLOADS) + ";\n"
        "const out = {};\n"
        "for (const key of Object.keys(payloads)) out[key] = proposeSummary(payloads[key]);\n"
        "process.stdout.write(JSON.stringify(out));"
    )
    # Two factors out of six, not one set out of six.
    assert result["realRoot"] == "root mode \u00b7 2 returned of 6 requested"
    # With `set_count` present the emitter's own count is used, and a multi-set
    # round says so on the same line rather than growing a second one.
    assert result["newShape"] == "root mode \u00b7 5 returned of 6 requested across 2 sets"
    assert result["oneOfMany"] == "repair mode \u00b7 1 returned of 4 requested"
    assert result["nothing"] == "root mode \u00b7 0 returned of 4 requested"
    assert result["noRequest"] == "root mode \u00b7 2 returned of \u2014 requested"


def test_the_observatory_header_has_exactly_one_writer() -> None:
    """The header must describe the tab that is on screen, not the last one drawn."""

    source = VIEWER.read_text(encoding="utf-8")
    assert source.count("refs.obsMeta.textContent") == 1, (
        "a second writer leaves the header describing whichever pane rendered last"
    )
    occurrence = source.index("refs.obsMeta.textContent")
    writer_start = source.index("function writeObsMeta")
    writer_end = source.index("\n}", writer_start)
    assert writer_start < occurrence < writer_end, "the only write happens inside writeObsMeta"

    dispatch_start = source.index("function renderObservatory(")
    dispatch = source[dispatch_start:source.index("function setTab(", dispatch_start)]
    for pane in ("renderTalk", "renderDecisions", "renderBranches", "renderCoverage"):
        assert f"summary = {pane}(view)" in dispatch, f"{pane} must hand its summary back"
    assert "writeObsMeta(summary)" in dispatch, "render() assigns the header from the pane it drew"

    # Every pane returns a line on every path -- the empty states included, which
    # is where three of the four used to write the header themselves.
    for pane in ("renderTalk", "renderDecisions", "renderBranches", "renderCoverage"):
        start = source.index(f"function {pane}(")
        body = source[start:source.index("\nfunction ", start)]
        assert "return summary" in body, f"{pane} must return its summary"
        for number, line in enumerate(body.splitlines()):
            assert line.strip() != "return;", (
                f"{pane} has a bare return at body line {number}; the header would keep the last value"
            )

    # Both verdict rows take their grey-out from the boolean, not from the code.
    assert source.count("cls: read.dropped ? 'is-dropped' : ''") == 2, (
        "the screen and the repair tables both grey out on data_available"
    )


