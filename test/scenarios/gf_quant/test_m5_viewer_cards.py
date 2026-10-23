"""M5: the per-node card the viewer renders, and the server that serves it.

The card is built on the Python side so that "the page shows what the sidecar
says" is a testable statement rather than a claim about JavaScript.  These tests
therefore assert two things over and over: that every field the plan lists reaches
the card, and that changing the sidecar changes the card.  The second one is the
guard against a card that fills itself in from the code instead of from the file.

The last test goes through the HTTP route, because the wiring -- sidecar on disk,
discoverable run, ``/api/tree`` response -- is where a card would be silently
dropped without any of the unit assertions noticing.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_EVALUATE,
    EVENT_RUN_START,
    EventJournal,
    journal_path,
)
from rdagent.scenarios.gf_quant.strategy.search.report import build_report, write_report
from rdagent.scenarios.gf_quant.strategy.search.sidecar import load_state, sidecar_path, write_state
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode
from rdagent.scenarios.gf_quant.strategy.search.viewer.cards import EDGE_TITLES, build_cards
from rdagent.scenarios.gf_quant.strategy.search.viewer.server import make_server

INTUITION = {
    "intuition_id": "int-m5",
    "title": "营运资本占用上升预示毛利率下滑",
    "thesis": "存货与应收吸收现金时，下一期报表往往下调预期。",
    "mechanism": "营运资本占用上升意味着现金流质量下降，分析师反应迟缓。",
    "mechanism_tags": ["earnings_quality", "inventory_cycle"],
    "signal_source": "财报科目",
    "signal_horizon_days": 60,
    "direction": "short high working-capital names",
    "failure_mode": "若收入同步扩张则占用属于正常经营",
}

FACTOR_STATS = {
    "wc_gap_20": {
        "expression": "ts_delta(inventory_to_sales, 20)",
        "family": "fundamental",
        "status": "data_available",
        "data_available": True,
        "rank_ic": 0.0311,
        "rank_icir": 0.42,
        "coverage": 0.8712,
        "turnover": 0.3314,
        "gate_status": "rejected",
        "gate_failures": ["min_abs_rank_ic"],
    },
    "turnover_pressure_20": {
        "expression": "ts_mean(turnover, 20)",
        "family": "price_volume",
        "status": "data_available",
        "data_available": True,
        "rank_ic": -0.0042,
        "rank_icir": -0.08,
        "coverage": 1.0,
        "turnover": 0.5123,
        "gate_status": "accepted",
        "gate_failures": [],
    },
}

CRITIQUE = {
    "source": "agent",
    "diagnosis": "超额来自一个月内的反转，换手吃掉了成本",
    "evidence": ["annual_turnover 8.4 > 6.0", "rank_ic 0.0311 是当前读数"],
    "must_keep": ["wc_gap_20"],
    "success_criterion": "净超额提高且年化换手低于 6",
    "confidence": 0.62,
    "issues": [],
    "reading_rule": "",
    "factor_directive": "把 wc_gap_20 的窗口从 20 日拉长到 60 日",
    "strategy_directive": "把 top_n 提到 12 并加单票上限",
}


def _node(
    node_id: str,
    *,
    parent: str | None,
    depth: int,
    kind: str,
    factor_names: tuple[str, ...] = (),
    own_q: float | None = None,
    metrics: dict | None = None,
    factor_stats: dict | None = None,
    intuition: dict | None = None,
    critique: dict | None = None,
    factor_directive: str | None = None,
    strategy_directive: str | None = None,
    credits_charged: int = 0,
    rebalance_frequency: str | None = None,
    children: dict | None = None,
    child_labels: dict | None = None,
    gate_passed: bool = False,
    gate_failures: tuple[str, ...] = (),
    error: str | None = None,
    evaluated: bool = True,
) -> TreeNode:
    return TreeNode(
        node_id=node_id,
        path=(node_id,) if parent is None else (parent, node_id),
        factor_names=factor_names,
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        config_hash=f"hash-{node_id}",
        depth=depth,
        parent=parent,
        children=dict(children or {}),
        child_labels=dict(child_labels or {}),
        own_q=own_q,
        measurement_valid=own_q is not None,
        q_valid=1 if own_q is not None else 0,
        q_sum=float(own_q or 0.0),
        metrics=dict(metrics or {}),
        gate_passed=gate_passed,
        gate_failures=gate_failures,
        factor_stats=dict(factor_stats or {}),
        intuition=intuition,
        critique=dict(critique or {}),
        factor_directive=factor_directive,
        strategy_directive=strategy_directive,
        credits_charged=credits_charged,
        rebalance_frequency=rebalance_frequency,
        node_kind=kind,
        error=error,
        evaluated=evaluated,
    )


def _fixture(tmp_path: Path, *, cadence: str = "biweekly") -> tuple[Path, str]:
    """One run directory with a three-node chain and the M4 report beside it."""

    directory = tmp_path / "runs" / "demo"
    directory.mkdir(parents=True)
    nodes = {
        "root": _node(
            "root",
            parent=None,
            depth=0,
            kind="manual",
            evaluated=False,
            children={"0": "root/a"},
            child_labels={"root/a": "0"},
        ),
        "root/a": _node(
            "root/a",
            parent="root",
            depth=1,
            kind="intuition_root",
            factor_names=("wc_gap_20", "turnover_pressure_20"),
            own_q=0.04,
            metrics={"annual_turnover": 9.1, "sharpe": 0.11},
            factor_stats=FACTOR_STATS,
            intuition=INTUITION,
            credits_charged=1,
            children={"0": "root/a/0"},
            child_labels={"root/a/0": "0"},
        ),
        "root/a/0": _node(
            "root/a/0",
            parent="root/a",
            depth=2,
            kind="joint_edit",
            factor_names=("wc_gap_20", "turnover_pressure_20"),
            own_q=0.09,
            metrics={"annual_turnover": 4.2, "sharpe": 0.55, "max_drawdown": -0.08},
            factor_stats=FACTOR_STATS,
            critique=CRITIQUE,
            factor_directive=CRITIQUE["factor_directive"],
            strategy_directive=CRITIQUE["strategy_directive"],
            credits_charged=1,
            rebalance_frequency="weekly",
            gate_passed=True,
        ),
    }
    write_state(
        sidecar_path(directory),
        run_id="run-m5",
        nodes=nodes,
        root_id="root",
        runs_completed=1,
        credits_spent_total=3,
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-01-01",
        effective_evaluation_end="2024-12-31",
    )
    state = load_state(sidecar_path(directory))
    write_report(directory, build_report(state, run_frequency=cadence))
    return tmp_path / "runs", "demo"


def _cards(tmp_path: Path) -> dict:
    root, run = _fixture(tmp_path)
    payload = json.loads((root / run / "mcts_tree.json").read_text(encoding="utf-8"))
    return build_cards(
        payload["nodes"],
        run_default="biweekly",
        credits_spent_total=payload.get("credits_spent_total"),
    )


def _one_box_card(tmp_path: Path) -> dict:
    """The leaf's card with its strategy directive blanked, so only one box is asked for."""

    root, run = _fixture(tmp_path)
    sidecar = root / run / "mcts_tree.json"
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    for node in payload["nodes"]:
        if node["node_id"] == "root/a/0":
            node["strategy_directive"] = ""
            node["critique"]["strategy_directive"] = ""
    return build_cards(
        payload["nodes"],
        run_default="biweekly",
        credits_spent_total=payload.get("credits_spent_total"),
    )["root/a/0"]


def test_the_card_carries_the_intuitions_own_words_and_its_tags(tmp_path: Path) -> None:
    card = _cards(tmp_path)["root/a/0"]
    assert card["intuition"]["title"] == INTUITION["title"]
    assert card["intuition"]["thesis"] == INTUITION["thesis"]
    assert card["intuition"]["mechanism"] == INTUITION["mechanism"]
    assert card["intuition"]["mechanism_tags"] == INTUITION["mechanism_tags"]
    # The child carries no intuition of its own, so the card reads the branch's and
    # says which of the two it read.
    assert card["intuition"]["source"] == "branch"


def test_a_joint_edit_is_named_as_one(tmp_path: Path) -> None:
    card = _cards(tmp_path)["root/a/0"]
    assert card["edge"]["kind"] == "joint_edit"
    assert "joint" in card["edge"]["title"]
    assert card["history"][-1]["edge"]["kind"] == "joint_edit"


def test_the_two_boxes_are_reported_apart_from_the_diagnosis(tmp_path: Path) -> None:
    card = _cards(tmp_path)["root/a/0"]
    critique = card["critique"]
    assert critique["diagnosis"]["value"] == CRITIQUE["diagnosis"]
    assert critique["evidence"]["items"] == CRITIQUE["evidence"]
    assert critique["success_criterion"]["value"] == CRITIQUE["success_criterion"]
    assert critique["confidence"]["value"] == CRITIQUE["confidence"]
    assert critique["factor_directive"]["value"] == CRITIQUE["factor_directive"]
    assert critique["strategy_directive"]["value"] == CRITIQUE["strategy_directive"]
    assert critique["boxes"] == {"factor": True, "strategy": True}

    # One box at a time.  A critique that only asked for a factor edit must leave
    # the strategy box dark; both boxes lit off the same field is the failure this
    # asserts against.
    lone = _one_box_card(tmp_path / "lone")
    assert lone["critique"]["factor_directive"]["value"] == CRITIQUE["factor_directive"]
    assert lone["critique"]["strategy_directive"]["value"] == ""
    assert lone["critique"]["boxes"] == {"factor": True, "strategy": False}


def test_factors_report_availability_and_rank_ic_as_separate_fields(tmp_path: Path) -> None:
    card = _cards(tmp_path)["root/a/0"]
    by_name = {row["name"]: row for row in card["factors"]}
    good = by_name["wc_gap_20"]
    assert good["data_available"] is True
    assert good["rank_ic"] == FACTOR_STATS["wc_gap_20"]["rank_ic"]
    assert good["coverage"] == FACTOR_STATS["wc_gap_20"]["coverage"]
    assert good["turnover"] == FACTOR_STATS["wc_gap_20"]["turnover"]
    assert good["gate_status"] == "rejected"
    assert good["gate_failures"] == ["min_abs_rank_ic"]
    # A near-zero RankIC beside a full-coverage factor is the case the two columns
    # exist for: available, and not predictive.
    weak = by_name["turnover_pressure_20"]
    assert weak["data_available"] is True
    assert weak["rank_ic"] < 0


def test_the_history_runs_from_the_branch_root_to_the_node(tmp_path: Path) -> None:
    card = _cards(tmp_path)["root/a/0"]
    history = card["history"]
    assert [step["node_id"] for step in history] == ["root", "root/a", "root/a/0"]
    root_step, branch_step, leaf_step = history
    assert root_step["critique"] is None, "the run root was never critiqued"
    assert branch_step["critique"] is None
    assert leaf_step["critique"]["boxes"] == {"factor": True, "strategy": True}
    assert leaf_step["own_q_change"] == round(0.09 - 0.04, 10)
    assert branch_step["credits_charged"] == 1
    assert branch_step["own_q_change"] is None, "nothing to compare the first branch root with"
    assert card["credits"] == {"node": 1, "run_spent": 3}


def test_the_cadence_is_the_nodes_own_then_the_runs(tmp_path: Path) -> None:
    cards = _cards(tmp_path)
    assert cards["root/a/0"]["cadence"] == {
        "frequency": "weekly",
        "source": "strategy",
        "run_default": "biweekly",
    }
    # The branch root names none, so it inherits, and the card says so.
    assert cards["root/a"]["cadence"]["frequency"] == "biweekly"
    assert cards["root/a"]["cadence"]["source"] == "run"


def test_changing_a_sidecar_value_changes_the_card(tmp_path: Path) -> None:
    """The guard against a card that fills itself in from the code."""

    before = _cards(tmp_path)["root/a/0"]
    assert before["metrics"]["annual_turnover"] == 4.2

    root, run = _fixture(tmp_path / "changed")
    sidecar = root / run / "mcts_tree.json"
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    for node in payload["nodes"]:
        if node["node_id"] == "root/a/0":
            node["metrics"]["annual_turnover"] = 1.25
            node["own_q"] = 0.33
            node["factor_stats"]["wc_gap_20"]["coverage"] = 0.6123
            node["critique"]["diagnosis"] = "改写后的诊断"
    sidecar.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    after = build_cards(
        json.loads(sidecar.read_text(encoding="utf-8"))["nodes"],
        run_default="biweekly",
        credits_spent_total=payload.get("credits_spent_total"),
    )["root/a/0"]
    assert after["metrics"]["annual_turnover"] == 1.25
    assert after["own_q"] == 0.33
    assert after["factors"][0]["coverage"] == 0.6123
    assert after["critique"]["diagnosis"]["value"] == "改写后的诊断"


def test_the_server_serves_the_cards_with_the_tree(tmp_path: Path) -> None:
    root, run = _fixture(tmp_path)
    server = make_server(root=root, host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/tree?run={run}", timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        cards = payload["cards"]
        assert set(cards) == {"root", "root/a", "root/a/0"}
        assert cards["root/a/0"]["critique"]["diagnosis"]["value"] == CRITIQUE["diagnosis"]
        # The run's cadence comes from report.json rather than from a module default.
        assert cards["root/a"]["cadence"]["run_default"] == "biweekly"
    finally:
        server.shutdown()
        server.server_close()


def test_the_run_cadence_falls_back_when_the_report_is_missing(tmp_path: Path) -> None:
    root, run = _fixture(tmp_path)
    (root / run / "report.json").unlink()
    server = make_server(root=root, host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/tree?run={run}", timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["cards"]["root/a"]["cadence"]["run_default"] == "monthly"
    finally:
        server.shutdown()
        server.server_close()

# ---- S2: the report and the card answer "where did this intuition come from"
# the same way ---------------------------------------------------------------

OWN_INTUITION = {
    "intuition_id": "int-own",
    "title": "客户订单回暖先于收入确认",
    "thesis": "订单先转向，收入确认滞后一个季度。",
    "mechanism": "订单到收入的确认时滞",
    "mechanism_tags": ["lead_lag"],
    "signal_source": "订单数据",
    "signal_horizon_days": 60,
    "direction": "long names with rising order intake",
    "failure_mode": "若订单只是提前开票则无效",
}


def _three_sources(tmp_path: Path) -> tuple[Path, str]:
    """One branch, three leaves: own intuition, a copy of the branch's, and none."""

    directory = tmp_path / "runs" / "sources"
    directory.mkdir(parents=True)
    nodes = {
        "root": _node("root", parent=None, depth=0, kind="manual", evaluated=False,
                      children={"a": "root/a"}, child_labels={"root/a": "a"}),
        "root/a": _node(
            "root/a", parent="root", depth=1, kind="intuition_root",
            factor_names=("wc_gap_20",), own_q=0.02, metrics={"annual_turnover": 8.0},
            factor_stats=FACTOR_STATS, intuition=INTUITION,
            children={"0": "root/a/0", "1": "root/a/1", "2": "root/a/2"},
            child_labels={"root/a/0": "0", "root/a/1": "1", "root/a/2": "2"},
        ),
        "root/a/0": _node("root/a/0", parent="root/a", depth=2, kind="factor_edit",
                          factor_names=("wc_gap_20",), own_q=0.11,
                          factor_stats=FACTOR_STATS, intuition=OWN_INTUITION),
        "root/a/1": _node("root/a/1", parent="root/a", depth=2, kind="strategy_edit",
                          factor_names=("wc_gap_20",), own_q=0.07,
                          factor_stats=FACTOR_STATS, intuition=INTUITION),
        "root/a/2": _node("root/a/2", parent="root/a", depth=2, kind="joint_edit",
                          factor_names=("wc_gap_20",), own_q=0.05,
                          factor_stats=FACTOR_STATS),
    }
    write_state(
        sidecar_path(directory),
        run_id="run-sources",
        nodes=nodes,
        root_id="root",
        runs_completed=1,
        credits_spent_total=3,
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-01-01",
        effective_evaluation_end="2024-12-31",
    )
    return tmp_path / "runs", "sources"


# ---- the edge kind, and who wrote the node ---------------------------------

def test_the_edge_kind_is_read_before_the_kinds_program() -> None:
    """``kind`` names one of four programs; ``edge_kind`` names the edge.

    The two agree for the four programs and disagree for the engine's own
    bookkeeping values, which ``kind`` writes as ``null``.  A card that read
    ``kind`` first therefore labelled every restored seed a hand-built node --
    the one case the field was added for.  The fixture makes them disagree.
    """

    cards = build_cards(
        [
            {"node_id": "n1", "parent": None, "depth": 0, "kind": "manual",
             "edge_kind": "intuition_root"},
            # A record written before ``edge_kind`` existed carries only ``kind``.
            {"node_id": "n2", "parent": "n1", "depth": 1, "kind": "factor_edit"},
            # Neither field: the same fallback the tree applies.
            {"node_id": "n3", "parent": "n2", "depth": 2},
        ]
    )
    assert cards["n1"]["edge"]["kind"] == "intuition_root"
    assert cards["n1"]["edge"]["title"] == EDGE_TITLES["intuition_root"]
    assert cards["n2"]["edge"]["kind"] == "factor_edit"
    assert cards["n3"]["edge"]["kind"] == "manual"

    # The engine's own two bookkeeping values are not in the plan's four, so they
    # reach the page as a title too -- an edge named ``seed`` is a key, not English.
    seeded = build_cards([{"node_id": "s", "edge_kind": "seed"}])["s"]
    assert seeded["edge"]["title"] == EDGE_TITLES["seed"]
    assert seeded["edge"]["title"] != "seed", "a bookkeeping kind must not print as its key"


def test_the_card_says_who_wrote_the_node_what_changed_and_which_critique(tmp_path: Path) -> None:
    """Plan 4.3's three provenance fields, on the card, present even when ``None``."""

    cards = build_cards(
        [
            {"node_id": "root", "parent": None, "depth": 0, "kind": None, "edge_kind": "branch",
             "provenance": {"producer": "agent_root_round", "change_summary": ""}},
            {"node_id": "root/a", "parent": "root", "depth": 1, "edge_kind": "factor_edit",
             "provenance": {"producer": "factor_agent", "change_summary": "替换 1 个，新增 1 个",
                            "critique_id": "c_0007"},
             "critique": {"critique_id": "c_0007", "diagnosis": "换手过高"}},
            # Provenance is the second copy of the critique id, and either may be
            # the only place a record carries it.
            {"node_id": "root/b", "parent": "root", "depth": 1, "edge_kind": "strategy_edit",
             "provenance": {"critique_id": "c_0008"}},
            {"node_id": "root/c", "parent": "root", "depth": 1, "edge_kind": "joint_edit",
             "critique": {"critique_id": "c_0009"}},
        ]
    )

    leaf = cards["root/a"]
    assert leaf["producer"] == "factor_agent"
    assert leaf["change_summary"] == "替换 1 个，新增 1 个"
    assert leaf["critique_id"] == "c_0007"

    # A seed is not an edit of anything: the engine writes an empty summary, and
    # the card says "no summary" rather than passing the empty string on.
    assert cards["root"]["producer"] == "agent_root_round"
    assert cards["root"]["change_summary"] is None
    assert cards["root"]["critique_id"] is None

    assert cards["root/b"]["critique_id"] == "c_0008", "provenance answers when the critique does not"
    assert cards["root/c"]["critique_id"] == "c_0009", "the critique answers when provenance does not"

    # The keys exist on every card.  A missing key and a null value are different
    # facts, and only the second one means "this node has none".
    for node_id, card in cards.items():
        for key in ("producer", "change_summary", "critique_id"):
            assert key in card, f"{node_id} has no {key} key"


def test_a_real_sidecar_reaches_the_card_with_these_fields_empty(tmp_path: Path) -> None:
    """The same three fields on a card built from a written sidecar, nothing invented."""

    cards = _cards(tmp_path)
    for node_id in ("root", "root/a", "root/a/0"):
        card = cards[node_id]
        assert card["critique_id"] is None, node_id
        assert card["producer"] is None, node_id
        assert card["change_summary"] is None, node_id
        # Every step of the path carries the two fields as well, not only the node.
        for step in card["history"]:
            assert step["change_summary"] is None, (node_id, step["node_id"])
            assert step["producer"] is None, (node_id, step["node_id"])
    # ``root/a/0`` carries a critique; it simply names no id, which the card keeps
    # apart from "never critiqued" by having the keys on both cards regardless.
    assert cards["root/a/0"]["critique"] is not None


def test_every_step_on_the_path_says_who_edited_it_and_what_changed() -> None:
    """The summary belongs to each step, not to the selected node alone.

    A card that filled only the leaf would satisfy every assertion about the node
    and still leave the reader unable to answer "what did step two change" -- the
    one question the path exists for.  So the middle step carries its own wording,
    distinct from the node's, and the two are asserted apart.
    """

    cards = build_cards(
        [
            {"node_id": "root", "parent": None, "depth": 0, "edge_kind": "branch",
             "provenance": {"producer": "agent_root_round", "change_summary": ""}},
            {"node_id": "root/a", "parent": "root", "depth": 1, "edge_kind": "factor_edit",
             "provenance": {"producer": "factor_agent", "change_summary": "只替换 1 个"}},
            {"node_id": "root/a/0", "parent": "root/a", "depth": 2, "edge_kind": "strategy_edit",
             "provenance": {"producer": "strategy_agent", "change_summary": "因子集不变"}},
        ]
    )

    card = cards["root/a/0"]
    assert card["change_summary"] == "因子集不变", "the node's own card still carries its own step"
    history = card["history"]
    assert [step["node_id"] for step in history] == ["root", "root/a", "root/a/0"]
    assert history[1]["change_summary"] == "只替换 1 个", "the middle step's wording, not the leaf's"
    assert history[1]["producer"] == "factor_agent"
    assert history[0]["change_summary"] is None, "a seed is not an edit of anything"
    assert history[0]["producer"] == "agent_root_round"
    for step in history:
        assert "change_summary" in step and "producer" in step, step["node_id"]


def test_the_report_and_the_card_agree_on_where_the_intuition_came_from(tmp_path: Path) -> None:
    """Three leaves, three answers, read the same way on both sides.

    ① a leaf with an intuition of its own -> ``node``
    ② a leaf carrying a copy of the branch's own intuition -> ``branch``
    ③ a leaf carrying none -> ``branch``
    """

    root, run = _three_sources(tmp_path)
    sidecar = sidecar_path(root / run)
    state = load_state(sidecar)
    cards = build_cards(
        json.loads(sidecar.read_text(encoding="utf-8"))["nodes"],
        run_default="monthly",
        credits_spent_total=state.credits_spent_total,
    )
    report = build_report(state)
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    leaves = {leaf["node_id"]: leaf for leaf in branch["leaves"] + branch["failed_leaves"]}

    expected = {"root/a/0": "node", "root/a/1": "branch", "root/a/2": "branch"}
    for node_id, source in expected.items():
        leaf = leaves[node_id]
        assert leaf["intuition_source"] == source, node_id
        assert cards[node_id]["intuition"]["source"] == source, node_id
        # The two readers have to agree on the content as well as on the label.
        assert cards[node_id]["intuition"]["intuition_id"] == leaf["intuition_id"]
        assert cards[node_id]["intuition"]["title"] == leaf["intuition_title"]

    # ② really is a copy, and ③ really is empty: without that the two cases above
    # would only be checking the fixture.
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    by_id = {node["node_id"]: node for node in payload["nodes"]}
    assert by_id["root/a/1"]["intuition"] == INTUITION
    assert by_id["root/a/2"]["intuition"] is None


# ---- S3 / S4: a live run's nodes get the same card as a finished run's -----

LIVE_CHILD = {
    "node_id": "root/a",
    "parent": "root",
    "path": ("root", "root/a"),
    "depth": 1,
    "factor_names": ("wc_gap_20",),
    "config_hash": "hash-live-a",
    "signal": SignalSpec(),
    "gating": GatingSpec(),
    "composition": CompositionSpec(top_n=8),
    "intuition": INTUITION,
    "critique": {"diagnosis": "换手过高", "factor_directive": "把窗口拉长到 60 日",
                 "strategy_directive": ""},
    "factor_directive": "把窗口拉长到 60 日",
    "strategy_directive": "",
    "factor_stats": FACTOR_STATS,
    "rebalance_frequency": "weekly",
    "node_kind": "joint_edit",
    "credits_charged": 1,
}


def _live_run(tmp_path: Path) -> tuple[Path, str]:
    """A run that has written a journal and no sidecar -- the mid-run state."""

    runs = tmp_path / "runs"
    directory = runs / "live"
    directory.mkdir(parents=True)
    child = TreeNode(
        node_id="root/a",
        path=("root", "root/a"),
        factor_names=LIVE_CHILD["factor_names"],
        signal=LIVE_CHILD["signal"],
        gating=LIVE_CHILD["gating"],
        composition=LIVE_CHILD["composition"],
        config_hash=LIVE_CHILD["config_hash"],
        depth=1,
        parent="root",
        intuition=INTUITION,
        critique=LIVE_CHILD["critique"],
        factor_directive=LIVE_CHILD["factor_directive"],
        strategy_directive=LIVE_CHILD["strategy_directive"],
        factor_stats=FACTOR_STATS,
        rebalance_frequency="weekly",
        node_kind="joint_edit",
        credits_charged=1,
    )
    journal = EventJournal(journal_path(directory), run_id="run-live")
    journal.emit(EVENT_RUN_START, root_id="root", total_credits=72)
    # The expand event carries the child before it was measured; the evaluate
    # event carries it afterwards.  The card has to be built from the later one.
    journal.emit_expand(
        parent_id="root",
        node_id="root/a",
        depth=1,
        taken={"label": "0", "kind": "joint_edit", "detail": "", "prior": 0.5,
               "node": child.as_payload()},
        offered=[],
    )
    evaluated = child.as_payload()
    evaluated.update({"own_q": 0.31, "measurement_valid": True, "gate_passed": True,
                      "evaluated": True, "metrics": {"annual_turnover": 4.2}})
    journal.emit(
        EVENT_EVALUATE,
        node_id="root/a",
        own_q=0.31,
        q=0.31,
        measurement_valid=True,
        gate_passed=True,
        valid_q=True,
        gate_failures=[],
        cached=False,
        error=None,
        credits_spent=1,
        phi=0.98,
        metrics={"annual_turnover": 4.2},
        gate={"passed": True, "failures": [], "skipped": []},
        node=evaluated,
    )
    journal.close()
    return runs, "live"


def _get(host: str, port: int, path: str) -> dict:
    with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def test_a_live_runs_node_gets_a_card_before_the_sidecar_exists(tmp_path: Path) -> None:
    """The poll that sees a new node also gets its card, with all six blocks.

    A run writes its sidecar after the loop, so mid-run the journal is the only
    record.  The tree route answers "no persisted tree yet" and the card route
    still has to describe every node the journal knows, built by the same
    server-side builder a finished run uses.
    """

    root, run = _live_run(tmp_path)
    server = make_server(root=root, host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        tree = _get(host, port, f"/api/tree?run={run}")
        assert tree["available"] is False, "this fixture is the mid-run state on purpose"
        payload = _get(host, port, f"/api/cards?run={run}")
    finally:
        server.shutdown()
        server.server_close()

    card = payload["cards"]["root/a"]
    # The six blocks the fallback panel used to drop.
    assert card["intuition"]["title"] == INTUITION["title"]
    assert card["intuition"]["mechanism_tags"] == INTUITION["mechanism_tags"]
    assert card["edge"]["kind"] == "joint_edit"
    assert "joint" in card["edge"]["title"]
    assert card["critique"]["boxes"] == {"factor": True, "strategy": False}
    assert card["metrics"]["annual_turnover"] == 4.2
    assert card["factors"][0]["data_available"] is True
    assert card["factors"][0]["rank_ic"] == FACTOR_STATS["wc_gap_20"]["rank_ic"]
    assert card["cadence"]["frequency"] == "weekly"
    # The evaluate event superseded the expand event, so the card is the measured
    # one rather than the node as it looked before its backtest.
    assert card["own_q"] == 0.31
    assert card["measurement_valid"] is True