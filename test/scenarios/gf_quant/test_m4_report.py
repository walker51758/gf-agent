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
from types import SimpleNamespace

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.report import (
    NO_CHANGE_SUMMARY,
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
    provenance: dict | None = None,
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
        provenance=dict(provenance or {}),
    )


def _sidecar(tmp_path: Path, *, credit_budget: int | None = None) -> object:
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
            # What the engine's own ``change_summary`` writes for an expansion
            # that added one factor; the fixture keeps the real wording.
            provenance={"producer": "factor_agent", "change_summary": "新增 1 个"},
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
        credit_budget=credit_budget,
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


# ---- the strategy context reads the node's own statistics --------------------
#
# The strategy agent used to be handed ``quality_score=0.0``,
# ``stability_score=0.0`` and ``metrics_json="{}"`` for every factor, so it
# proposed against an empty description of the book the search was holding: it
# could not say "keep the strong one" or "drop the one that never worked"
# because it was told nothing about either.


def _measured_node() -> TreeNode:
    return _node(
        "root/a",
        parent="root",
        depth=1,
        factor_names=("inv_mom_20",),
        factor_stats={
            "inv_mom_20": {
                "expression": "ts_delta(inventory_to_sales, 20)",
                "family": "fundamental",
                "rank_ic": 0.031,
                "rank_icir": 0.42,
                "coverage": 0.97,
                # Never measured: a null in the record, and it must not become a
                # zero in the payload the prompt prints.
                "turnover": None,
            }
        },
    )


def test_the_strategy_context_carries_the_factors_measured_statistics() -> None:
    from rdagent.scenarios.gf_quant.strategy.search.runner import build_strategy_context_factory

    factory = build_strategy_context_factory(
        directions={"inv_mom_20": 1},
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
    )
    factor = factory(_measured_node()).working_set.factors[0]

    assert factor.metrics, "an empty metrics payload is the defect this test exists for"
    assert factor.metrics["rank_ic"] == pytest.approx(0.031)
    assert factor.metrics["rank_icir"] == pytest.approx(0.42)
    assert factor.metrics["coverage"] == pytest.approx(0.97)
    assert "turnover" not in factor.metrics, "a None is left out, not written as null"

    # |RankIC| + 0.25*|ICIR| + 0.01*coverage = 0.031 + 0.105 + 0.0097.
    assert factor.quality_score == pytest.approx(0.1457)
    # No ``metrics_by_year``, so stability falls back to |RankIC|.
    assert factor.stability_score == pytest.approx(0.031)
    print(f"quality_score={factor.quality_score!r} stability_score={factor.stability_score!r}")
    assert factor.quality_score != 0.0
    # The label and the computation are the factor's own, not the price/volume
    # defaults the factory used to hardcode.
    assert factor.family == "fundamental"
    assert factor.expression == "ts_delta(inventory_to_sales, 20)"
    assert factor.source_updated_at == "", "a search node carries no timestamp for its factor set"


# ---- the budget and what is left of it --------------------------------------


def test_a_sidecar_written_without_a_budget_reports_no_balance(tmp_path: Path) -> None:
    """An older file has no ``credit_budget`` key; that must read as unknown.

    A balance computed against a defaulted budget would be a number about a
    limit nobody set, and a 0 budget would report every old tree as exhausted.
    """

    _sidecar(tmp_path)
    target = tmp_path / "mcts_tree.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload.pop("credit_budget")
    target.write_text(json.dumps(payload), encoding="utf-8")

    state = load_state(target)
    assert state.credit_budget is None
    report = build_report(state)
    assert report["credits"]["budget"] is None
    assert report["credits"]["remaining"] is None
    assert "budget: not recorded" in render_markdown(report)


def test_the_balance_is_the_budget_minus_the_spend(tmp_path: Path) -> None:
    state = _sidecar(tmp_path, credit_budget=20)
    assert state.credits_spent_total == 15
    report = build_report(state)
    assert report["credits"]["budget"] == 20
    assert report["credits"]["remaining"] == 5
    assert report["credits"]["remaining"] != 35, "the balance is not the sum"
    markdown = render_markdown(report)
    assert "budget: 20, remaining 5" in markdown


# ---- every step of the path says what changed -------------------------------


def test_each_path_step_shows_the_change_that_produced_it(tmp_path: Path) -> None:
    """Plan 5.5 asks for 每一步的批评意见和改动摘要, and the path is where they live.

    A step with no summary is printed as the shared "not recorded" wording rather
    than as a blank line: the seed really has no earlier configuration to be
    compared with, and a reader has to be able to tell that from a summary that
    went missing.
    """

    report = build_report(_sidecar(tmp_path))
    branch = next(item for item in report["branches"] if item["root_node"] == "root/a")
    leaf = next(item for item in branch["leaves"] if item["node_id"] == "root/a/1")
    steps = {step["node_id"]: step for step in leaf["path"]}
    assert steps["root/a/1"]["change_summary"] == "新增 1 个"
    assert steps["root"]["change_summary"] == ""

    markdown = render_markdown(report)
    assert "- change: 新增 1 个" in markdown
    assert f"- change: {NO_CHANGE_SUMMARY}" in markdown
    assert "- change: \n" not in markdown, "an unrecorded summary is named, not left blank"


# ---- the cache's own coverage verdict ---------------------------------------


def test_the_report_reprints_the_caches_shortfall_verbatim(tmp_path: Path) -> None:
    """The builder measured the fields; the report quotes it and recomputes nothing."""

    cache = tmp_path / "cache"
    cache.mkdir()
    shortfall = ["price:illiq_20 missing=0.120", "financial:inventory_to_sales missing=0.310"]
    (cache / "coverage_report.json").write_text(
        json.dumps({"shortfall": shortfall, "threshold": 0.95, "target_root": str(cache)}),
        encoding="utf-8",
    )

    coverage = build_report(_sidecar(tmp_path), cache_root=cache)["data_coverage"]
    assert coverage["cache_root"] == str(cache)
    assert coverage["shortfall"] == shortfall
    assert coverage["threshold"] == 0.95
    assert coverage["reason"] is None
    markdown = render_markdown(build_report(_sidecar(tmp_path), cache_root=cache))
    assert f"`{shortfall[0]}`" in markdown


def test_an_empty_shortfall_is_the_builders_answer_and_not_a_missing_one(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "coverage_report.json").write_text(
        json.dumps({"shortfall": [], "threshold": 0.95}), encoding="utf-8"
    )

    coverage = build_report(_sidecar(tmp_path), cache_root=cache)["data_coverage"]
    assert coverage["shortfall"] == []
    assert coverage["reason"] is None
    assert "none" in render_markdown(build_report(_sidecar(tmp_path), cache_root=cache))


def test_a_missing_manifest_and_a_missing_cache_root_are_named_differently(tmp_path: Path) -> None:
    absent = build_report(_sidecar(tmp_path), cache_root=tmp_path / "nowhere")["data_coverage"]
    assert absent["shortfall"] is None
    assert "not in the cache root" in absent["reason"]
    assert "not available" in render_markdown(build_report(_sidecar(tmp_path), cache_root=tmp_path / "nowhere"))

    unnamed = build_report(_sidecar(tmp_path))["data_coverage"]
    assert unnamed["shortfall"] is None
    assert unnamed["cache_root"] is None
    assert "named no cache root" in unnamed["reason"]


# ---- plan 7.5: the branch result goes back into the intuition table ---------


def _intuition(payload: dict) -> object:
    from rdagent.scenarios.gf_quant.strategy.search.intuition import Intuition

    return Intuition(
        intuition_id=payload["intuition_id"],
        title=payload["title"],
        thesis=payload["thesis"],
        mechanism=payload["mechanism"],
        mechanism_tags=tuple(payload["mechanism_tags"]),
        signal_source="adjclose",
        signal_horizon_days=20,
        universe="csi_all",
        direction="long_short",
        failure_mode="the effect is arbitraged away once it is widely followed",
    )


def _writeback_sidecar(tmp_path: Path) -> object:
    """One branch with a good leaf and one whose only leaf never got a reading."""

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
            own_q=0.05,
            intuition=INTUITION_A,
            children={"0": "root/a/0", "1": "root/a/1"},
            child_labels={"root/a/0": "0", "root/a/1": "1"},
        ),
        "root/a/0": _node(
            "root/a/0",
            parent="root/a",
            depth=2,
            factor_names=("inv_mom_20",),
            own_q=0.44,
            gate_passed=True,
        ),
        # The highest Q in the branch, on a sample too thin to read: the write-back
        # must skip it and credit the branch with its best *readable* leaf.
        "root/a/1": _node(
            "root/a/1",
            parent="root/a",
            depth=2,
            factor_names=("inv_mom_20",),
            own_q=0.90,
            measurement_valid=False,
        ),
        "root/b": _node(
            "root/b",
            parent="root",
            depth=1,
            factor_names=("turnover_20",),
            own_q=0.02,
            intuition=INTUITION_B,
            children={"0": "root/b/0"},
            child_labels={"root/b/0": "0"},
        ),
        "root/b/0": _node(
            "root/b/0",
            parent="root/b",
            depth=2,
            factor_names=(),
            own_q=None,
            evaluated=False,
            error="ValueError: factor set is empty",
        ),
    }
    target = tmp_path / "mcts_tree.json"
    write_state(
        target,
        run_id="run-writeback",
        nodes=nodes,
        root_id="root",
        runs_completed=1,
        credits_spent_total=3,
    )
    return load_state(target)


def _memory_with_two_rows(tmp_path: Path):
    from rdagent.scenarios.gf_quant.strategy.search.novelty import IntuitionMemory

    memory = IntuitionMemory(tmp_path / "intuitions.sqlite")
    memory.record(_intuition(INTUITION_A), run_id="run-writeback")
    memory.record(_intuition(INTUITION_B), run_id="run-writeback")
    return memory


def _rows(memory: object) -> dict:
    return {row["intuition_id"]: row for row in memory.rows()}


def test_a_branch_is_credited_with_its_best_readable_leaf(tmp_path: Path) -> None:
    """The row gets 0.44, not 0.90: an unusable Q is not a branch's achievement.

    The second branch's only leaf never produced a reading, so its row is left
    exactly as it was -- including a value an earlier run had put there.  Writing
    ``NULL`` would erase that measurement, and "this run found nothing" is not the
    same fact as "nothing was ever found".
    """

    from rdagent.scenarios.gf_quant.strategy.search.runner import _write_branch_results

    memory = _memory_with_two_rows(tmp_path)
    memory.write_branch_result("int-b", best_q=0.77, gate_passed=True)
    source = SimpleNamespace(novelty_agent=SimpleNamespace(memory=memory))

    report = build_report(_writeback_sidecar(tmp_path))
    result = _write_branch_results(report, source)

    rows = _rows(memory)
    assert rows["int-a"]["best_q"] == pytest.approx(0.44)
    assert rows["int-a"]["gate_passed"] == 1
    assert rows["int-b"]["best_q"] == pytest.approx(0.77), "the untouched row keeps its old value"
    assert rows["int-b"]["gate_passed"] == 1

    assert [item["intuition_id"] for item in result["written"]] == ["int-a"]
    assert [item["intuition_id"] for item in result["skipped"]] == ["int-b"]
    assert "no leaf of this branch has a usable measurement" in result["skipped"][0]["reason"]
    assert result["errors"] == []


def test_a_run_with_no_novelty_memory_writes_nothing_and_says_so(tmp_path: Path) -> None:
    from rdagent.scenarios.gf_quant.strategy.search.runner import _write_branch_results

    report = build_report(_writeback_sidecar(tmp_path))
    result = _write_branch_results(report, SimpleNamespace(novelty_agent=None))
    assert result["written"] == []
    assert "no novelty memory" in result["source"]


def test_the_write_back_reaches_the_markdown_beside_the_json(tmp_path: Path) -> None:
    """Both artefacts come from one dictionary, so the write-back cannot be in one only."""

    from rdagent.scenarios.gf_quant.strategy.search.runner import _write_branch_results

    memory = _memory_with_two_rows(tmp_path)
    source = SimpleNamespace(novelty_agent=SimpleNamespace(memory=memory))
    report = build_report(_writeback_sidecar(tmp_path))
    report["intuition_writeback"] = _write_branch_results(report, source)

    json_path, markdown_path = write_report(tmp_path, report)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["intuition_writeback"]["written"][0]["best_q"] == pytest.approx(0.44)
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "## Intuition write-back" in markdown
    assert "written `int-a`: best Q 0.44" in markdown
    assert "skipped `int-b`" in markdown


# ---- one run, one id ---------------------------------------------------------
#
# The run id is the key "this round's intuitions" is read back by: cross-round
# novelty queries the table for rows of the current run.  It used to be minted
# twice -- once before the agent chain was built, once before the loop -- so the
# chain wrote its rows under an id no file ever carried, and that filter found
# nothing.


def test_the_table_and_the_sidecar_name_the_same_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows this run writes carry the id the sidecar records, character for character.

    The source is a stand-in for the four-agent chain, but it is reached through
    the production seam -- ``build_agent_proposal_source``, which the run calls
    with the id it is about to use -- and it writes a real row into a real
    ``IntuitionMemory``.  That is exactly the join the defect broke: whichever id
    the builder is handed has to be the id the sidecar ends up holding.
    """

    from rdagent.scenarios.gf_quant.strategy.search import runner as runner_module
    from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
    from rdagent.scenarios.gf_quant.strategy.search.novelty import IntuitionMemory
    from rdagent.scenarios.gf_quant.strategy.search.sidecar import sidecar_path

    memory = IntuitionMemory(tmp_path / "intuitions.sqlite")
    handed: list[str] = []

    class _Source:
        """Enough of a proposal source to let the loop open and close with no roots."""

        def produce_round(self) -> SimpleNamespace:
            return SimpleNamespace(selected=(), error="")

        def seed_roots(self, count: int) -> list:
            return []

        def expand(self, node: object, k: int) -> list:
            return []

    def _builder(**kwargs: object):
        handed.append(str(kwargs["run_id"]))
        memory.record(_intuition(INTUITION_A), run_id=str(kwargs["run_id"]))
        return _Source(), []

    monkeypatch.setattr(runner_module, "build_agent_proposal_source", _builder)
    cache = synthetic_cache(
        tmp_path / "cache",
        symbols=tuple(f"S{index:03d}.XSHE" for index in range(8)),
        dates=pd.bdate_range("2021-01-04", "2022-12-30"),
        seed=5,
    )
    run = runner_module.run_search(
        cache=cache,
        sidecar_dir=tmp_path / "run",
        evaluation_start="2021-01-04",
        evaluation_end="2022-12-30",
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=True,
        agent_backend=object(),
        journal_enabled=False,
    )

    assert handed, "the patched builder has to be the one the run called"
    rows = memory.rows()
    assert len(rows) == 1
    state = load_state(sidecar_path(tmp_path / "run"))
    assert rows[0]["run_id"] == handed[0]
    assert rows[0]["run_id"] == state.run_id, "the table must be filterable by the sidecar's id"
    assert rows[0]["run_id"] == run.run_id


# ---- plan 6.4: the model-call guards ----------------------------------------


def _llm_payload(**overrides: object) -> dict:
    payload: dict = {
        "calls": 7,
        "limit": 200,
        "hit_limit": False,
        "limit_hits": 0,
        "cache_hits": 2,
        "cache_misses": 7,
        "cache_entries": 7,
        "timeouts": 1,
        "timeout_seconds": 300.0,
        "calls_by_method": {"create": 3, "build_messages_and_create_chat_completion": 4},
        "uncounted_calls": 0,
        "uncounted_cache_hits": 0,
        "uncounted_by_method": {},
        "round_id": "search_abc",
        "cache_path": "C:/runs/one/llm_cache/llm_cache_search_abc.jsonl",
        "reason": None,
    }
    payload.update(overrides)
    return payload


def test_the_guards_counters_are_printed_as_they_were_counted(tmp_path: Path) -> None:
    report = build_report(_sidecar(tmp_path), llm=_llm_payload())
    section = report["llm"]

    assert section["calls"] == 7
    assert section["limit"] == 200
    assert section["timeouts"] == 1
    assert section["timeout_seconds"] == 300.0
    assert section["reason"] is None
    assert section["reconciles"] is True, "7 misses against 7 calls and no refusals"

    markdown = render_markdown(report)
    assert "7 of a 200-call ceiling (below the ceiling)" in markdown
    assert "2 hits, 7 misses, 7 entries" in markdown
    assert "llm_cache_search_abc.jsonl" in markdown
    assert "ceiling 300s per call" in markdown
    assert "create 3" in markdown


def test_a_run_that_installed_no_guard_says_so_instead_of_printing_zeros(tmp_path: Path) -> None:
    """A zero would read as "the guard ran and counted nothing", which is false."""

    report = build_report(
        _sidecar(tmp_path),
        llm_reason="the caller injected the backend, so no guard was installed",
    )
    section = report["llm"]

    assert section["calls"] is None
    assert section["cache_entries"] is None
    assert section["reconciles"] is None
    assert section["reason"] == "the caller injected the backend, so no guard was installed"

    markdown = render_markdown(report)
    assert "## Model calls" in markdown
    assert "not guarded: the caller injected the backend" in markdown
    assert "0 hits" not in markdown


def test_a_guard_payload_that_lost_a_counter_names_the_field_instead_of_zeroing_it(tmp_path: Path) -> None:
    payload = _llm_payload()
    payload.pop("timeouts")

    section = build_report(_sidecar(tmp_path), llm=payload)["llm"]

    assert section["timeouts"] is None
    assert section["calls"] == 7, "the counters that did arrive are still reported"
    assert "timeouts" in section["reason"]


def test_counters_that_do_not_close_are_flagged_beside_the_numbers(tmp_path: Path) -> None:
    """The guard's own check, so a reader is not asked to trust it."""

    report = build_report(_sidecar(tmp_path), llm=_llm_payload(cache_misses=9))
    assert report["llm"]["reconciles"] is False
    assert "do not close" in render_markdown(report)


def test_the_report_reads_every_counter_the_guard_actually_emits(tmp_path: Path) -> None:
    """The field list lives in the report and the counters live in the guard.

    Every other test here feeds a hand-built payload, so a counter renamed on
    one side would print as "the payload does not carry …" on every real run
    while the suite stayed green.  This one takes the guard's own payload.
    """

    from rdagent.scenarios.gf_quant.strategy.search.llm_guard import LlmGuard

    guard = LlmGuard(object())
    section = build_report(_sidecar(tmp_path), llm=guard.as_payload())["llm"]

    assert section["reason"] is None, section["reason"]
    assert section["calls"] == 0
    assert section["limit"] == 200
    assert section["timeout_seconds"] == 300.0
    assert section["cache_path"] is None, "a guard built without a cache directory has no file"
    assert section["reconciles"] is True


# ---- the arm this round ran ---------------------------------------------------


def _arm_journal(tmp_path: Path, *, widen_hops: int = 0, refusals: int = 0) -> list[dict]:
    """This run's journal, with the widening rows the engine writes.

    Written through ``EventJournal`` rather than hand-shaped: a select row gets
    its ``chosen_category`` from the winner's own ``category``, which is the same
    derivation a live run performs, so a fixture that wrote the field itself
    would prove less than it looks.
    """

    from rdagent.scenarios.gf_quant.strategy.search.journal import (
        EVENT_SKIP,
        SKIP_WIDEN_REFUSED,
        EventJournal,
        journal_path,
        read_events,
    )

    journal = EventJournal(journal_path(tmp_path), run_id="run-m4")
    widen = {
        "child_id": "widen:root/a",
        "label": "widen:root/a",
        "depth": 2,
        "own_q": 0.10,
        "q_norm": 0.0,
        "prior": 0.25,
        "bonus": 0.0,
        "score": 0.0,
        "terminal": False,
        "category": "widen",
    }
    for _ in range(widen_hops):
        journal.emit_select(
            parent_id="root/a",
            chosen_label="widen:root/a",
            candidates=[widen],
            chosen=widen,
            margin=0.0,
        )
    for _ in range(refusals):
        journal.emit(EVENT_SKIP, node_id="root/a", reason=SKIP_WIDEN_REFUSED, failures=2)
    journal.close()
    return read_events(journal_path(tmp_path))


def test_the_arm_section_counts_the_widening_this_run_actually_did(tmp_path: Path) -> None:
    events = _arm_journal(tmp_path, widen_hops=2, refusals=1)
    report = build_report(_sidecar(tmp_path), journal_events=events, widen_cap=1)
    arm = report["arm"]

    assert arm["widen_cap"] == 1
    assert arm["widen_decisions"] == 2
    assert arm["widen_refusals"] == 1
    assert arm["reason"] is None

    markdown = render_markdown(report)
    assert "## Arm" in markdown
    assert "widen cap: 1 extra batch(es) per internal node" in markdown
    assert "bought another batch: 2" in markdown
    assert "withdrawn after repeated failure: 1" in markdown
    # Which arm this was has to be readable before any Q or any reading: a reader
    # comparing an AB pair decides from the header, not from the ranking.
    assert markdown.index("## Arm") < markdown.index("## Readings")
    assert markdown.index("## Arm") < markdown.index("## Branch 1")
    assert markdown.index("## Arm") < markdown.index("## Model calls")


def test_an_arm_that_never_widened_reports_zero_and_not_a_gap(tmp_path: Path) -> None:
    """With a journal present, "no widening happened" is a measurement and prints 0."""

    events = _arm_journal(tmp_path)
    arm = build_report(_sidecar(tmp_path), journal_events=events, widen_cap=0)["arm"]

    assert arm["widen_cap"] == 0, "the cap comes from the run-level argument"
    assert arm["widen_decisions"] == 0
    assert arm["widen_decisions"] is not None, "nothing widened; that is not the same as no count"
    assert arm["widen_refusals"] == 0
    assert arm["reason"] is None


def test_an_arm_without_a_journal_names_the_numbers_it_cannot_give(tmp_path: Path) -> None:
    arm = build_report(_sidecar(tmp_path), journal_events=None, widen_cap=1)["arm"]

    assert arm["widen_cap"] == 1
    assert arm["widen_decisions"] is None
    assert arm["widen_refusals"] is None
    assert "journal" in arm["reason"]
    # The round had the widening arm switched on, so the section is there even
    # with nothing in it to count.
    assert arm["active"] is True
    assert "## Arm" in render_markdown(
        build_report(_sidecar(tmp_path), journal_events=None, widen_cap=1)
    )


def test_a_leaf_only_report_has_no_arm_section(tmp_path: Path) -> None:
    """No widening setting reached the report, so there is nothing to report.

    The heading would answer a question this round never asked, and it would
    sit above the readings where a reader looks for the run's own facts.
    """

    report = build_report(_sidecar(tmp_path))
    assert report["arm"]["widen_cap"] is None
    assert report["arm"]["active"] is False

    markdown = render_markdown(report)
    assert "## Arm" not in markdown
    assert "widen cap" not in markdown


def test_an_old_report_still_shows_the_arm_it_was_written_with(tmp_path: Path) -> None:
    """A report written before the flag existed is judged by its own contents.

    Its JSON carries the three numbers and no flag, and it keeps its section.
    """

    report = build_report(_sidecar(tmp_path), journal_events=None, widen_cap=1)
    report["arm"] = {key: value for key, value in report["arm"].items() if key != "active"}

    markdown = render_markdown(report)
    assert "## Arm" in markdown
    assert "widen cap: 1 extra batch(es) per internal node" in markdown


def test_a_run_that_widened_is_reported_even_without_a_cap(tmp_path: Path) -> None:
    """The archives widen, and their counts are not lost by the leaf-only rule.

    A run whose journal shows widening has something to say under the heading
    even when no cap was named: the cap was not recorded, the widening was.
    """

    events = _arm_journal(tmp_path, widen_hops=2)
    report = build_report(_sidecar(tmp_path), journal_events=events)

    assert report["arm"]["widen_cap"] is None
    assert report["arm"]["widen_decisions"] == 2
    assert report["arm"]["active"] is True

    markdown = render_markdown(report)
    assert "## Arm" in markdown
    assert "widen cap: not recorded" in markdown
    assert "bought another batch: 2" in markdown

