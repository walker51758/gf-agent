"""Sidecar version 2 round-trips and version 1 still loads.

The sidecar is the only place a run's readings survive the process.  Two
properties matter:

* **A v2 write comes back identically** -- own_q, measurement_valid,
  subtree_best, metrics, gate, factor_stats, provenance, intuition, rebalance
  frequency, error, terminal, expanded, edge kind, and the run's evaluation
  window (requested *and* effective).
* **A v1 file still loads** and means what it meant: ``own_q`` from the legacy
  mean, ``measurement_valid`` from ``q_valid``, empty metric and gate records.

The window block is asserted separately because it is the one field that cannot
be reconstructed later: a Q computed on 2020-09..2023-12 is not a Q for
2020-01..2024-12, and a sidecar that only recorded the request would overstate
what its numbers cover.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    SIDECAR_VERSION,
    load_state,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode, root_node


def _node(**overrides) -> TreeNode:
    base = dict(
        node_id="n0001",
        path=("seed:a",),
        factor_names=("a", "b"),
        signal=SignalSpec(standardize="zscore"),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        config_hash="h" * 64,
        depth=2,
    )
    base.update(overrides)
    return TreeNode(**base)


def _write(tmp_path: Path, nodes: dict[str, TreeNode], **kwargs) -> Path:
    path = sidecar_path(tmp_path)
    write_state(
        path,
        run_id=kwargs.pop("run_id", "run_a"),
        nodes=nodes,
        root_id="root",
        runs_completed=kwargs.pop("runs_completed", 3),
        credits_spent_total=kwargs.pop("credits_spent_total", 41),
        **kwargs,
    )
    return path


def test_version_two_writes_every_node_reading_back_unchanged(tmp_path: Path) -> None:
    node = _node(
        visits=4,
        own_q=0.037,
        measurement_valid=True,
        subtree_best=0.091,
        metrics={"excess_annualized_return": 0.037, "observations": 480, "avg_holdings": 12.5},
        gate={"passed": False, "failures": ["information_ratio 0.48 < 0.50"], "skipped": ["turnover"]},
        factor_stats={"a": {"rank_ic": 0.021, "coverage": 0.86}},
        provenance={"producer": "factor_agent", "critique_id": "c_0007", "change_summary": "one added"},
        intuition={"intuition_id": "i_03", "title": "inventory drift", "mechanism_tags": ["inventory_cycle"]},
        rebalance_frequency="weekly",
        error=None,
        terminal=False,
        expanded=True,
        node_kind="factor_edit",
    )
    node.q_sum, node.q_valid, node._q_sq_sum = 0.037, 1, 0.037**2
    root = root_node()
    root.children["seed:a"] = node.node_id

    path = _write(
        tmp_path,
        {root.node_id: root, node.node_id: node},
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-09-18",
        effective_evaluation_end="2023-12-29",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 2 == SIDECAR_VERSION

    state = load_state(path)
    assert state is not None
    restored = state.nodes["n0001"]

    assert restored.node_id == node.node_id
    assert restored.factor_names == ("a", "b")
    assert restored.signal == node.signal
    assert restored.own_q == pytest.approx(0.037)
    assert restored.measurement_valid is True
    assert restored.subtree_best == pytest.approx(0.091)
    assert restored.best_below() == pytest.approx(0.091)
    assert restored.metrics["avg_holdings"] == pytest.approx(12.5)
    assert restored.gate["failures"] == ["information_ratio 0.48 < 0.50"]
    assert restored.gate["skipped"] == ["turnover"]
    assert restored.factor_stats["a"]["rank_ic"] == pytest.approx(0.021)
    assert restored.provenance["critique_id"] == "c_0007"
    assert restored.intuition["mechanism_tags"] == ["inventory_cycle"]
    assert restored.rebalance_frequency == "weekly"
    assert restored.terminal is False
    assert restored.expanded is True
    assert restored.node_kind == "factor_edit"
    assert restored.has_valid_q


def test_the_run_window_is_recorded_both_as_asked_and_as_served(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {"root": root_node()},
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-09-18",
        effective_evaluation_end="2023-12-29",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    evaluation = payload["evaluation"]
    assert evaluation["start"] == "2020-01-01"
    assert evaluation["end"] == "2024-12-31"
    assert evaluation["effective_start"] == "2020-09-18"
    assert evaluation["effective_end"] == "2023-12-29"
    # Truncation is stated, not inferred by a reader comparing four strings.
    assert evaluation["truncated"] is True

    state = load_state(path)
    assert state is not None
    assert (state.evaluation_start, state.evaluation_end) == ("2020-01-01", "2024-12-31")
    assert (state.effective_evaluation_start, state.effective_evaluation_end) == ("2020-09-18", "2023-12-29")


def test_a_fully_covered_window_is_not_marked_truncated(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {"root": root_node()},
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-01-01",
        effective_evaluation_end="2024-12-31",
    )
    evaluation = json.loads(path.read_text(encoding="utf-8"))["evaluation"]
    assert evaluation["truncated"] is False


def test_version_one_still_loads_with_the_old_numbers_intact(tmp_path: Path) -> None:
    path = sidecar_path(tmp_path)
    legacy = {
        "version": 1,
        "run_id": "old_run",
        "root_id": "root",
        "runs_completed": 1,
        "credits_spent_total": 24,
        "nodes": [
            {
                "node_id": "root",
                "parent": None,
                "path": [],
                "depth": 0,
                "factor_names": [],
                "config_hash": "r" * 64,
                "signal": {},
                "gating": None,
                "composition": {"top_n": 8},
                "visits": 2,
                "q_sum": 0.0,
                "q_sq_sum": 0.0,
                "q_valid": 0,
                "gate_passed": False,
                "gate_failures": [],
                "evaluated": False,
                "children": {"add_factor:a": "n0001"},
                "child_labels": {"add_factor:a": "append accepted factor a"},
            },
            {
                "node_id": "n0001",
                "parent": "root",
                "path": ["add_factor:a"],
                "depth": 1,
                "factor_names": ["a"],
                "config_hash": "h" * 64,
                "signal": {},
                "gating": None,
                "composition": {"top_n": 8},
                "visits": 1,
                "q_sum": 0.045,
                "q_sq_sum": 0.002025,
                "q_valid": 1,
                "gate_passed": True,
                "gate_failures": [],
                "evaluated": True,
                "children": {},
                "child_labels": {},
            },
        ],
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")

    state = load_state(path)
    assert state is not None
    assert state.version == 1
    assert state.runs_completed == 1
    # No window in a v1 file: empty, not invented.
    assert state.evaluation_start == ""
    assert state.effective_evaluation_start == ""

    restored = state.nodes["n0001"]
    assert restored.own_q == pytest.approx(0.045)
    assert restored.measurement_valid is True
    assert restored.has_valid_q is True
    assert restored.gate_passed is True
    assert restored.gate["passed"] is True
    assert restored.metrics == {}
    # No subtree best in a v1 file: nothing has been measured below it.
    assert restored.best_below() is None


def test_a_child_map_survives_the_round_trip(tmp_path: Path) -> None:
    root = root_node()
    child = _node()
    root.children["seed:a"] = child.node_id
    root.child_labels["seed:a"] = "the seed description"

    state = load_state(_write(tmp_path, {"root": root, "n0001": child}))
    assert state is not None
    restored = state.nodes["root"]
    assert restored.children == {"seed:a": "n0001"}
    assert restored.child_labels == {"seed:a": "the seed description"}
