"""M5 mutations: the per-node card, the cadence it reports, and the route that serves it.

Each entry is ``(label, path, old, new, test_node)``.  The question every one of
them asks is the same: if the card stopped carrying this fact, or filled it in
from the code instead of the sidecar, would a test go red?
"""

from pathlib import Path

CARDS = Path("rdagent/scenarios/gf_quant/strategy/search/viewer/cards.py")
SERVER = Path("rdagent/scenarios/gf_quant/strategy/search/viewer/server.py")
TESTS = "test/scenarios/gf_quant/test_m5_viewer_cards.py"

MUTATIONS = [
    (
        "the factor row stops reading the sidecar",
        CARDS,
        "            row[key] = stats.get(key)\n",
        "            row[key] = None\n",
        f"{TESTS}::test_factors_report_availability_and_rank_ic_as_separate_fields",
    ),
    (
        "the card drops the availability column",
        CARDS,
        '    ("data_available", "data available"),\n',
        "",
        f"{TESTS}::test_factors_report_availability_and_rank_ic_as_separate_fields",
    ),
    (
        "the coverage column is filled in by the card",
        CARDS,
        "            row[key] = stats.get(key)\n",
        '            row[key] = 0.5 if key == "coverage" else stats.get(key)\n',
        f"{TESTS}::test_changing_a_sidecar_value_changes_the_card",
    ),
    (
        "the history stops at the node instead of walking up",
        CARDS,
        "        chain.insert(0, dict(parent))",
        "        break",
        f"{TESTS}::test_the_history_runs_from_the_branch_root_to_the_node",
    ),
    (
        "both boxes read the factor directive",
        CARDS,
        '        "strategy": bool(str(strategy_directive or "").strip()),',
        '        "strategy": bool(str(factor_directive or "").strip()),',
        f"{TESTS}::test_the_two_boxes_are_reported_apart_from_the_diagnosis",
    ),
    (
        "the card never falls back to the branch's intuition",
        CARDS,
        '    chosen, source = intuition_source(node.get("intuition"), (root or {}).get("intuition"))',
        '    chosen, source = _mapping(node.get("intuition")), "node"',
        f"{TESTS}::test_the_card_carries_the_intuitions_own_words_and_its_tags",
    ),
    (
        "the own_q change keeps its binary noise",
        CARDS,
        "        delta = round(float(own_q) - float(parent_q), Q_CHANGE_DECIMALS)",
        "        delta = float(own_q) - float(parent_q)",
        f"{TESTS}::test_the_history_runs_from_the_branch_root_to_the_node",
    ),
    (
        "a node's cadence ignores the node",
        CARDS,
        '        "frequency": chosen or run_default,',
        '        "frequency": run_default,',
        f"{TESTS}::test_the_cadence_is_the_nodes_own_then_the_runs",
    ),
    (
        "the tree is served without the cards",
        SERVER,
        '            payload["cards"] = node_cards(entry)',
        '            payload["cards_unused"] = node_cards(entry)',
        f"{TESTS}::test_the_server_serves_the_cards_with_the_tree",
    ),
    (
        "the run cadence stops reading the report",
        SERVER,
        '    if isinstance(payload, Mapping) and payload.get("rebalance_frequency"):\n        return str(payload["rebalance_frequency"])',
        '    if False:\n        return str(payload["rebalance_frequency"])',
        f"{TESTS}::test_the_server_serves_the_cards_with_the_tree",
    ),
]
