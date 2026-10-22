"""Mutations for the M5 defects the second acceptance returned (S2-S8).

Each one restores the defect the fix removed, and the test named in the entry has
to go red.  Entry shape is ``(label, path, old, new, test_node)``.
"""

from pathlib import Path

CARDS = Path("rdagent/scenarios/gf_quant/strategy/search/viewer/cards.py")
SERVER = Path("rdagent/scenarios/gf_quant/strategy/search/viewer/server.py")
REPORT = Path("rdagent/scenarios/gf_quant/strategy/search/report.py")
POLICY = Path("rdagent/scenarios/gf_quant/strategy/search/viewer/assets/policy.js")
VIEWER = Path("rdagent/scenarios/gf_quant/strategy/search/viewer/assets/viewer.js")

CARDS_TESTS = "test/scenarios/gf_quant/test_m5_viewer_cards.py"
POLICY_TESTS = "test/scenarios/gf_quant/test_m5_viewer_policy.py"
WIRING_TESTS = "test/scenarios/gf_quant/test_m5_viewer_wiring.py"
REPORT_TESTS = "test/scenarios/gf_quant/test_m4_report.py"

MUTATIONS = [
    (
        "S2 the card goes back to deciding the source on its own",
        CARDS,
        '    chosen, source = intuition_source(node.get("intuition"), (root or {}).get("intuition"))',
        '    _own = _mapping(node.get("intuition"))\n'
        '    chosen, source = (_own, "node") if (_own.get("intuition_id") or _own.get("title")) '
        'else (_mapping((root or {}).get("intuition")), "branch")',
        f"{CARDS_TESTS}::test_the_report_and_the_card_agree_on_where_the_intuition_came_from",
    ),
    (
        "S3 the card route forgets the nodes only the journal has",
        SERVER,
        "    for node_id, node in _nodes_from_journal(entries).items():",
        "    for node_id, node in {}.items():",
        f"{CARDS_TESTS}::test_a_live_runs_node_gets_a_card_before_the_sidecar_exists",
    ),
    (
        "S4 the cards are never refetched while a run is live",
        POLICY,
        "    return next > previous;",
        "    return false;",
        f"{POLICY_TESTS}::test_the_card_set_is_refetched_when_a_node_is_measured_not_only_when_one_arrives",
    ),
    (
        # The decision and the wiring are two layers, and the defect lived in the
        # second one: the rule kept saying "refetch" while the page handed it a
        # node count, so an evaluation under the same id never triggered anything.
        # Breaking the rule catches the first layer; breaking the hand-off is what
        # catches the page.
        "S4 the wiring hands the refetch decision a node count",
        VIEWER,
        "      if (ViewerPolicy.shouldRefreshCards(state.cardSeq, state.seenCardSeq)) {",
        "      if (ViewerPolicy.shouldRefreshCards(state.cards ? Object.keys(state.cards).length : 0,"
        "\n          new Set(state.events.map((e) => str(e && e.node))).size)) {",
        f"{WIRING_TESTS}::test_a_measured_node_refetches_its_card_and_the_node_count_stays_one",
    ),
    (
        "S5 an empty directive box is dropped from the card",
        POLICY,
        "      out.push({ key: key, title: key + ' box', filled: filled, text: filled ? value : '' });",
        "      if (filled) out.push({ key: key, title: key + ' box', filled: filled, text: filled ? value : '' });",
        f"{POLICY_TESTS}::test_both_directive_boxes_are_drawn_and_the_empty_one_says_so",
    ),
    (
        "S8 the tree goes back to a gated average instead of the server's own_q",
        POLICY,
        "    if (node && isNumber(node.own_q)) return node.own_q;",
        "    if (node && node.gate_passed === true && isNumber(node.q_value)) return node.q_value;",
        f"{POLICY_TESTS}::test_the_q_printed_is_the_servers_reading_and_not_a_gated_average",
    ),
    (
        "S7 the markdown keeps its own wording for a thin sample",
        REPORT,
        "        f\"- measurement: {'valid' if leaf['measurement_valid'] else THIN_SAMPLE_REASON}\",",
        "        f\"- measurement: {'valid' if leaf['measurement_valid'] else 'not usable (thin sample)'}\",",
        f"{REPORT_TESTS}::test_a_re_rendered_report_names_a_thin_sample_with_the_one_wording",
    ),
]
