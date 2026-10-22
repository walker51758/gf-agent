"""M4: the report rendered from a sidecar.

The fixture is a sidecar written by the production writer and read back by the
production loader, so these tests exercise the same round trip a finished run
goes through.  Two branches, one of them with a failed leaf, because the two
things the plan asks to keep apart -- a ranked leaf and a leaf that never got a
reading -- only show up as different when both exist in one file.
"""

from __future__ import annotations

import json
from pathlib import Path

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.report import (
    THIN_SAMPLE_REASON,
    build_report,
    render_markdown,
    report_json_path,
    report_markdown_path,
    write_report,
)
from rdagent.scenarios.gf_quant.strategy.search.sidecar import load_state, write_state
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode

INTUITION_A = {
    "intuition_id": "int-a",
    "title": "Inventory pressure predicts reversal",
    "thesis": "Names with rising inventory relative to sales give back their gains.",
    "mechanism": "supply overhang",
    "mechanism_tags": ["fundamental", "reversal"],
}
INTUITION_B = {
    "intuition_id": "int-b",
    "title": "Turnover spike marks distribution",
    "thesis": "A volume spike on a flat price is supply leaving the book.",
    "mechanism": "attention decay",
    "mechanism_tags": ["volume"],
}
# A leaf that carries an intuition of its own rather than inheriting the branch's.
INTUITION_C = {
    "intuition_id": "int-c",
    "title": "Client orders recover before revenue is booked",
    "thesis": "Order intake turns before the revenue line does, and the market waits for the line.",
    "mechanism": "lead-lag between order intake and recognition",
    "mechanism_tags": ["fundamental", "lead_lag"],
}


def _node(
    node_id: str,
    *,
    parent: str | None,
    depth: int,
    factor_names: tuple[str, ...],
    own_q: float | None = None,
    measurement_valid: bool | None = None,
    metrics: dict | None = None,
    gate_passed: bool = False,
    gate_failures: tuple[str, ...] = (),
    factor_stats: dict | None = None,
    intuition: dict | None = None,
    critique: dict | None = None,
    factor_directive: str | None = None,
    strategy_directive: str | None = None,
    error: str | None = None,
    evaluated: bool = True,
    credits_charged: int = 0,
    children: dict | None = None,
    child_labels: dict | None = None,
    rebalance_frequency: str | None = None,
) -> TreeNode:
    return TreeNode(
        node_id=node_id,
        path=(node_id,) if parent is None else (parent, node_id),
        factor_names=factor_names,
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=20),
        config_hash=f"hash-{node_id}",
        depth=depth,
        parent=parent,
        children=dict(children or {}),
        child_labels=dict(child_labels or {}),
        own_q=own_q,
        measurement_valid=(own_q is not None) if measurement_valid is None else bool(measurement_valid),
        q_valid=1 if own_q is not None else 0,
        q_sum=float(own_q or 0.0),
        metrics=dict(metrics or {}),
        gate={"passed": gate_passed, "failures": list(gate_failures), "skipped": []},
        gate_passed=gate_passed,
        gate_failures=gate_failures,
        factor_stats=dict(factor_stats or {}),
        intuition=intuition,
        critique=dict(critique or {}),
        factor_directive=factor_directive,
        strategy_directive=strategy_directive,
        error=error,
        evaluated=evaluated,
        credits_charged=credits_charged,
        rebalance_frequency=rebalance_frequency,
    )


def _sidecar(tmp_path: Path) -> object:
    """A run with two branches, three ranked leaves and one leaf that failed."""

    stats = {
        "inv_mom_20": {
            "expression": "ts_delta(inventory_to_sales, 20)",
            "family": "fundamental",
            "status": "accepted",
            "data_available": True,
            "rank_ic": 0.031,
            "rank_icir": 0.42,
            # The factor gate's verdict: evidence the report prints and the
            # search never reads.
            "gate_status": "rejected",
            "gate_failures": ["min_abs_rank_ic"],
        }
    }
    nodes = {
        "root": _node(
            "root",
            parent=None,
            depth=0,
            factor_names=(),
            evaluated=False,
            children={"a": "root/a", "b": "root/b"},
            child_labels={"root/a": "a", "root/b": "b"},
        ),
        "root/a": _node(
            "root/a",
            parent="root",
            depth=1,
            factor_names=("inv_mom_20",),
            own_q=0.12,
            metrics={"annual_return": 0.08},
            factor_stats=stats,
            intuition=INTUITION_A,
            credits_charged=1,
            children={
                "0": "root/a/0",
                "1": "root/a/1",
                "2": "root/a/2",
                "3": "root/a/3",
                "4": "root/a/4",
            },
            child_labels={
                "root/a/0": "0",
                "root/a/1": "1",
                "root/a/2": "2",
                "root/a/3": "3",
                "root/a/4": "4",
            },
        ),
        "root/b": _node(
            "root/b",
            parent="root",
            depth=1,
            factor_names=("turnover_20",),
            own_q=0.05,
            metrics={"annual_return": 0.03},
            intuition=INTUITION_B,
            credits_charged=1,
            children={"0": "root/b/0"},
            child_labels={"root/b/0": "0"},
        ),
        # A child that carries no intuition of its own: the report has to fall
        # back to the branch it descends from and say that it did.
        "root/b/0": _node(
            "root/b/0",
            parent="root/b",
            depth=2,
            factor_names=("turnover_20",),
            own_q=0.02,
            metrics={"annual_return": 0.01},
            credits_charged=1,
        ),
        "root/a/0": _node(
            "root/a/0",
            parent="root/a",
            depth=2,
            factor_names=("inv_mom_20",),
            own_q=0.31,
            metrics={"annual_return": 0.15, "max_drawdown": -0.09},
            gate_passed=True,
            factor_stats=stats,
            intuition=INTUITION_A,
            critique={
                "source": "agent",
                "diagnosis": "the signal is there but the book is too concentrated",
                "evidence": ["max_drawdown -0.09"],
                "must_keep": ["inv_mom_20"],
                "success_criterion": "drawdown better than -0.08",
                "confidence": 0.6,
                "reading_rule": "",
            },
            factor_directive="add a liquidity floor",
            strategy_directive="widen top_n to 30",
            credits_charged=1,
        ),
        "root/a/1": _node(
            "root/a/1",
            parent="root/a",
            depth=2,
            factor_names=("inv_mom_20",),
            own_q=0.44,
            metrics={"annual_return": 0.11},
            factor_stats=stats,
            intuition=INTUITION_A,
            credits_charged=3,
        ),
        # The leaf that carries an intuition of its own instead of the branch's.
        "root/a/2": _node(
            "root/a/2",
            parent="root/a",
            depth=2,
            factor_names=("inv_mom_20",),
            own_q=0.2,
            metrics={"annual_return": 0.07},
            factor_stats=stats,
            intuition=INTUITION_C,
            credits_charged=7,
        ),
        # A reading the evaluator wrote on a sample too thin to annualise.  It has
        # a Q -- the highest in the branch -- and may not be read.
        "root/a/4": _node(
            "root/a/4",
            parent="root/a",
            depth=2,
            factor_names=("inv_mom_20",),
            own_q=0.5,
            measurement_valid=False,
            metrics={"annual_return": 0.2, "observations": 9},
            factor_stats=stats,
            intuition=INTUITION_A,
            credits_charged=1,
        ),
        "root/a/3": _node(
            "root/a/3",
            parent="root/a",
            depth=2,
            factor_names=(),
            evaluated=False,
            error="ValueError: factor set is empty",
            intuition=INTUITION_A,
            credits_charged=0,
        ),
    }
    target = tmp_path / "mcts_tree.json"
    write_state(
        target,
        run_id="run-m4",
        nodes=nodes,
        root_id="root",
        runs_completed=1,
        # Seven charges: the two branch roots, the four leaves of branch A and the
        # one leaf under branch B each ran one backtest.  The leaf that raised
        # before its backtest never reached the ledger, which is what makes the
        # reconciliation a real check rather than a tautology.  The ranked leaves
        # are charged 1, 3 and 7 on purpose: in their order by Q those credits run
        # 3, 1, 7, which is neither ascending nor descending, so a report that
        # ranked by what a leaf cost would come out in a different order than one
        # that ranks by Q.
        credits_spent_total=15,
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-01-01",
        effective_evaluation_end="2024-12-31",
    )
    return load_state(target)


def test_every_leaf_of_a_branch_is_listed_in_descending_q(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    qs = [leaf["own_q"] for leaf in branch["leaves"]]
    assert qs == sorted(qs, reverse=True)
    # The order itself, not only its monotonicity.  The fixture puts the leaves'
    # ids out of their own order and charges them 1, 3 and 7, so in Q order the
    # credits run 3, 1, 7 -- neither ascending nor descending.  A report that
    # ranked by node id or by what a leaf cost would have to produce a different
    # list than this one; only ``own_q`` produces it.
    assert [leaf["node_id"] for leaf in branch["leaves"]] == ["root/a/1", "root/a/0", "root/a/2"]
    assert [leaf["credits_charged"] for leaf in branch["leaves"]] == [3, 1, 7]
    # Three ranked leaves, listed whole: the plan forbids a top-2 cut.
    assert len(branch["leaves"]) == 3
    assert {leaf["node_id"] for leaf in branch["leaves"]} == {"root/a/0", "root/a/1", "root/a/2"}


def test_a_leaf_without_a_reading_is_listed_apart_and_says_what_is_missing(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    failed_ids = [leaf["node_id"] for leaf in branch["failed_leaves"]]
    assert failed_ids == ["root/a/3", "root/a/4"]
    assert "root/a/3" not in {leaf["node_id"] for leaf in branch["leaves"]}
    failed = branch["failed_leaves"][0]
    assert "ValueError" in failed["error"]
    assert "own_q" in failed["missing"]
    assert "metrics" in failed["missing"]


def test_the_path_carries_each_steps_critique_and_directives(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    leaf = next(item for item in branch["leaves"] if item["node_id"] == "root/a/0")
    path = leaf["path"]
    assert [step["node_id"] for step in path] == ["root", "root/a", "root/a/0"]
    assert path[0]["critique"] == {}
    assert path[-1]["factor_directive"] == "add a liquidity floor"
    assert path[-1]["strategy_directive"] == "widen top_n to 30"
    assert "too concentrated" in path[-1]["critique"]["diagnosis"]


def test_both_branches_and_their_intuitions_reach_the_report(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    assert report["branch_count"] == 2
    titles = {branch["intuition"]["title"] for branch in report["branches"]}
    assert titles == {INTUITION_A["title"], INTUITION_B["title"]}


def test_a_leaf_without_its_own_intuition_reads_the_branch_it_descends_from(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/b")
    child = next(leaf for leaf in branch["leaves"] if leaf["node_id"] == "root/b/0")
    assert child["intuition_source"] == "branch"
    assert child["intuition_id"] == INTUITION_B["intuition_id"]
    assert f"intuition: `{INTUITION_B['intuition_id']}`" in render_markdown(report)


def test_a_leaf_that_carries_its_own_intuition_is_read_from_the_node(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    leaf = next(item for item in branch["leaves"] if item["node_id"] == "root/a/2")
    assert leaf["intuition_source"] == "node"
    assert leaf["intuition_id"] == INTUITION_C["intuition_id"]
    assert leaf["intuition_title"] == INTUITION_C["title"]
    assert branch["intuition"]["intuition_id"] == INTUITION_A["intuition_id"]
    assert f"intuition: `{INTUITION_C['intuition_id']}`" in render_markdown(report)


def test_a_leaf_carrying_a_copy_of_the_branch_intuition_reads_as_the_branches(tmp_path: Path) -> None:
    """The proposer hands the branch's premise down to every child it opens.

    A copy is not an intuition of the leaf's own.  Reporting it as one would put
    ``node`` in that column for every leaf in the run, which tells a reader
    nothing; the column exists to answer "does this leaf argue from something
    other than its branch's premise".
    """

    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    leaf = next(item for item in branch["leaves"] if item["node_id"] == "root/a/1")
    assert leaf["intuition"] == INTUITION_A, "the fixture has to actually carry the copy"
    assert leaf["intuition_source"] == "branch"
    assert leaf["intuition_id"] == INTUITION_A["intuition_id"]
    assert leaf["intuition_title"] == INTUITION_A["title"]


def test_a_leaf_whose_sample_is_too_thin_is_not_ranked(tmp_path: Path) -> None:
    """A Q on too few observations is a reading nobody may read.

    The fixture's ``root/a/4`` carries the highest Q in its branch and is marked
    unusable.  It must not take the top place, and the report has to say why it
    is out rather than drop a number without a word.
    """

    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    assert "root/a/4" not in {leaf["node_id"] for leaf in branch["leaves"]}
    assert branch["leaves"][0]["node_id"] == "root/a/1", "the unusable Q must not take the top place"
    failed = next(item for item in branch["failed_leaves"] if item["node_id"] == "root/a/4")
    # The number is still reported; what it does not have is a place in the order.
    assert failed["own_q"] == 0.5
    assert failed["measurement_valid"] is False
    assert any("thin sample" in item for item in failed["missing"])
    markdown = render_markdown(report)
    # The markdown names the same reason the JSON record carries.
    assert "thin sample" in markdown
    assert "root/a/4" in markdown


def test_the_per_leaf_credits_reconcile_with_the_sidecar_total(tmp_path: Path) -> None:
    state = _sidecar(tmp_path)
    report = build_report(state)
    assert report["credits"]["attributed_to_nodes"] == state.credits_spent_total
    assert report["credits"]["reconciles"] is True


def test_a_mismatched_credit_total_is_reported_rather_than_hidden(tmp_path: Path) -> None:
    state = _sidecar(tmp_path)
    inflated = type(state)(
        version=state.version,
        run_id=state.run_id,
        nodes=state.nodes,
        root_id=state.root_id,
        runs_completed=state.runs_completed,
        credits_spent_total=state.credits_spent_total + 1,
        evaluation_start=state.evaluation_start,
        evaluation_end=state.evaluation_end,
        effective_evaluation_start=state.effective_evaluation_start,
        effective_evaluation_end=state.effective_evaluation_end,
    )
    report = build_report(inflated)
    assert report["credits"]["reconciles"] is False
    assert "do not add up" in render_markdown(report)


def test_the_markdown_shows_every_node_and_number_the_json_holds(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path))
    markdown = render_markdown(report)
    for branch in report["branches"]:
        assert branch["intuition"]["title"] in markdown
    # Each leaf has to own a heading of its own: checking only that the id occurs
    # somewhere in the file passes while the leaf's own block is missing, because
    # the same id also appears on the path lines beneath it.
    headings = [
        line for line in markdown.splitlines() if line.startswith(("### ", "#### "))
    ]
    leaves = [
        leaf
        for branch in report["branches"]
        for leaf in branch["leaves"] + branch["failed_leaves"]
    ]
    for leaf in leaves:
        assert any(leaf["node_id"] in heading for heading in headings), leaf["node_id"]
    ranked = [leaf for branch in report["branches"] for leaf in branch["leaves"]]
    top = max(ranked, key=lambda leaf: leaf["own_q"])
    assert f"{top['own_q']:.4f}".rstrip("0").rstrip(".") in markdown
    assert "ts_delta(inventory_to_sales, 20)" in markdown


def test_the_factor_gate_verdict_is_reported_and_marked_informational(tmp_path: Path) -> None:
    """The report answers "did the factor gate reject this", and says it is not a
    filter: the same leaf is ranked on its own Q, above a factor the gate refused.
    """

    report = build_report(_sidecar(tmp_path))
    leaf = next(
        leaf
        for branch in report["branches"]
        for leaf in branch["leaves"]
        if leaf["node_id"] == "root/a/0"
    )
    factor = next(item for item in leaf["factors"] if item["name"] == "inv_mom_20")
    assert factor["gate_status"] == "rejected"
    assert factor["gate_failures"] == ["min_abs_rank_ic"]
    markdown = render_markdown(report)
    assert "factor gate rejected (min_abs_rank_ic)" in markdown
    assert "informational" in markdown
    assert "never screens on it" in markdown


def test_writing_leaves_two_files_beside_the_sidecar(tmp_path: Path) -> None:
    state = _sidecar(tmp_path)
    report = build_report(state)
    json_path, markdown_path = write_report(tmp_path, report)
    assert json_path == report_json_path(tmp_path)
    assert markdown_path == report_markdown_path(tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["run_id"] == state.run_id
    assert markdown_path.read_text(encoding="utf-8").startswith("# Search run")
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_re_rendered_report_names_a_thin_sample_with_the_one_wording(tmp_path: Path) -> None:
    """The markdown and the record name the same reason for the same refusal.

    ``build_report`` never ranks a leaf whose reading is unusable, so the
    ``_leaf_lines`` branch that reports one is only reachable when an older
    report dictionary is rendered again.  Flipping the flag here reproduces that
    case, and the line has to read as the shared constant rather than as a second
    sentence about the same thing.
    """

    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    leaf = branch["leaves"][0]
    leaf["measurement_valid"] = False

    markdown = render_markdown(report)
    assert f"- measurement: {THIN_SAMPLE_REASON}" in markdown
    assert "not usable (thin sample)" not in markdown