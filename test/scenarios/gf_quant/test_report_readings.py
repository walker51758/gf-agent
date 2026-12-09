"""The seven readings plan 6.6 asks every round's report to carry.

The fixture writes its journal with the production writer and its sidecar
through the production round trip, so the numbers below are computed from the
same records a finished run leaves behind rather than from a hand-shaped
dictionary that could drift from them.

The tree is deliberately small and the journal deliberately awkward: one hop
that took the better child, one that took the worse one, one with an unmeasured
sibling, one with a single live sibling, one that was refused, and one whose
candidate list was cut.  Each of those is a different reason for a hop not to be
a decision, and the basis string has to name them rather than quietly shrink the
denominator.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import CompositionSpec, GatingSpec, SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_RUN_END,
    EVENT_SELECT,
    EventJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.report import build_report, render_markdown
from rdagent.scenarios.gf_quant.strategy.search.sidecar import SidecarState, load_state, write_state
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
# The leaf's own intuition: one tag it shares with its branch and one it does not.
INTUITION_C = {
    "intuition_id": "int-c",
    "title": "Order intake turns before revenue",
    "thesis": "Order intake turns before the revenue line, and the market waits for the line.",
    "mechanism": "lead-lag between order intake and recognition",
    "mechanism_tags": ["reversal", "lead_lag"],
}


def _node(
    node_id: str,
    *,
    parent: str | None,
    depth: int,
    own_q: float | None = None,
    measurement_valid: bool | None = None,
    gate_passed: bool = False,
    intuition: dict | None = None,
    children: dict | None = None,
    child_labels: dict | None = None,
) -> TreeNode:
    return TreeNode(
        node_id=node_id,
        path=(node_id,) if parent is None else (parent, node_id),
        factor_names=("f0",),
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
        metrics={"annual_return": 0.05} if own_q is not None else {},
        gate={"passed": gate_passed, "failures": [], "skipped": []},
        gate_passed=gate_passed,
        intuition=intuition,
        evaluated=own_q is not None,
    )


def _sidecar(tmp_path: Path) -> SidecarState:
    """Two branches: one with three leaves, one with a single child."""

    nodes = {
        "root": _node(
            "root",
            parent=None,
            depth=0,
            children={"a": "root/a", "b": "root/b"},
            child_labels={"root/a": "a", "root/b": "b"},
        ),
        "root/a": _node(
            "root/a",
            parent="root",
            depth=1,
            own_q=0.10,
            intuition=INTUITION_A,
            children={"0": "root/a/0", "1": "root/a/1", "2": "root/a/2", "3": "root/a/3"},
            child_labels={
                "root/a/0": "0",
                "root/a/1": "1",
                "root/a/2": "2",
                "root/a/3": "3",
            },
        ),
        "root/a/0": _node(
            "root/a/0",
            parent="root/a",
            depth=2,
            own_q=0.20,
            gate_passed=True,
            intuition=INTUITION_C,
        ),
        "root/a/1": _node("root/a/1", parent="root/a", depth=2, own_q=0.05),
        # Carries a Q the evaluator wrote on a sample too thin to read.
        "root/a/2": _node(
            "root/a/2",
            parent="root/a",
            depth=2,
            own_q=0.30,
            measurement_valid=False,
        ),
        # Equal to ``root/a/0``: a hop between these two is a tie, and the
        # definition counts only a *strictly* better child as a Q decision.
        "root/a/3": _node("root/a/3", parent="root/a", depth=2, own_q=0.20),
        "root/b": _node(
            "root/b",
            parent="root",
            depth=1,
            own_q=0.02,
            intuition=INTUITION_B,
            children={"0": "root/b/0"},
            child_labels={"root/b/0": "0"},
        ),
        "root/b/0": _node("root/b/0", parent="root/b", depth=2, own_q=0.04, gate_passed=True),
    }
    target = tmp_path / "mcts_tree.json"
    write_state(
        target,
        run_id="run-readings",
        nodes=nodes,
        root_id="root",
        runs_completed=1,
        credits_spent_total=8,
        credit_budget=20,
        evaluation_start="2020-01-01",
        evaluation_end="2024-12-31",
        effective_evaluation_start="2020-01-01",
        effective_evaluation_end="2024-12-31",
    )
    return load_state(target)


def _candidate(child_id: str, own_q: float | None, *, terminal: bool = False) -> dict[str, Any]:
    """One sibling as the engine scores it; only the fields the readings read."""

    return {
        "child_id": child_id,
        "label": child_id.rsplit("/", 1)[-1],
        "depth": 2,
        "own_q": own_q,
        "q_norm": 0.0,
        "prior": 0.5,
        "bonus": 0.0,
        "score": 0.0,
        "terminal": terminal,
    }


def _journal(tmp_path: Path) -> Path:
    """Seven hops: one per way a hop can fail to be a decision, plus a tie."""

    journal = EventJournal(journal_path(tmp_path), run_id="run-readings")
    a, b = _candidate("root/a", 0.10), _candidate("root/b", 0.02)
    # 1. a decision, and the better child won.
    journal.emit_select(parent_id="root", chosen_label="a", candidates=[a, b], chosen=a, margin=0.08)
    zero, one = _candidate("root/a/0", 0.20), _candidate("root/a/1", 0.05)
    # 2. a decision, and the worse child was taken.
    journal.emit_select(parent_id="root/a", chosen_label="1", candidates=[zero, one], chosen=one, margin=-0.15)
    # 3. one sibling has no measurement: the hop cannot be scored either way.
    journal.emit_select(
        parent_id="root/a",
        chosen_label="0",
        candidates=[zero, one, _candidate("root/a/2", None)],
        chosen=zero,
        margin=0.15,
    )
    # 4. a tie: two siblings with the same Q.  The taken child is not *strictly*
    #    better than its sibling, so this is a hop on which Q decided nothing.
    twin = _candidate("root/a/3", 0.20)
    journal.emit_select(
        parent_id="root/a",
        chosen_label="3",
        candidates=[zero, twin],
        chosen=twin,
        margin=0.0,
    )
    # 5. a single live sibling: there was nothing to choose between.
    only = _candidate("root/b/0", 0.04)
    journal.emit_select(parent_id="root/b", chosen_label="0", candidates=[only], chosen=only, margin=None)
    # 6. a refused hop: every sibling was terminal or already tried.
    journal.emit_select(parent_id="root/a", chosen_label="", candidates=[zero, one], chosen=None, margin=None)
    # 7. a candidate list the writer had to cut.  Written directly because
    #    ``emit_select`` only cuts past its own cap, and a rate computed on a
    #    slice would call the best of the listed subset "the best sibling".
    journal.emit(
        EVENT_SELECT,
        parent_id="root/a",
        chosen_label="0",
        candidates=[zero, one],
        candidates_truncated=True,
        chosen=zero,
        margin=0.15,
    )
    journal.emit(
        EVENT_RUN_END,
        credits={"total": 20, "spent": 8, "remaining": 12, "phi": 0.6, "by_kind": {"backtest": 8}},
        nodes=7,
        evaluations=8,
        cache_hits=0,
        best_node="root/a/0",
        stopped="exhausted",
        exit_reason="no_leaf",
        credits_unspent=12,
        checkpoints_written=0,
    )
    journal.close()
    return journal_path(tmp_path)


def _report(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    state = _sidecar(tmp_path)
    kwargs: dict[str, Any] = {
        "journal_events": read_events(_journal(tmp_path)),
        "intuition_round": {"generated": 5, "duplicates": 1, "first_pass_duplicates": 3},
    }
    kwargs.update(overrides)
    return build_report(state, **kwargs)


# ---- Q 决策率 and 兄弟 Q 极差 ------------------------------------------------


def test_the_decision_rate_counts_only_hops_that_compared_two_measured_siblings(tmp_path: Path) -> None:
    """Three of the seven hops are decisions; one of those three took the better child.

    The other four are excluded for four different reasons, and each has to be
    named in the basis: a refused hop, a single live sibling, an unmeasured
    sibling and a truncated candidate list.  The tie stays in the denominator and
    out of the numerator: the walk had a choice there and Q did not decide it.
    A rate over all seven would be 1/7, which reads as "the walk ignores Q" when
    the truth is "the walk had three choices".
    """

    readings = _report(tmp_path)["readings"]
    decision = readings["q_decision_rate"]
    assert decision["value"] == pytest.approx(1 / 3)
    assert decision["reason"] is None
    assert decision["basis"].startswith("1/3 decisions")
    for fragment in (
        "7 select events",
        "1 refused hop",
        "1 hop(s) with a single live sibling",
        "1 hop(s) with an unmeasured sibling",
        "1 hop(s) with a truncated candidate list",
    ):
        assert fragment in decision["basis"]


def test_the_sibling_spread_is_the_median_of_the_decisions_that_were_compared(tmp_path: Path) -> None:
    """0.08 from the root's decision, 0.15 from the one below it, 0.00 from the tie.

    The median is over decisions, not over select events, and not over nodes: a
    spread is a fact about one comparison and cannot be averaged with a hop that
    compared nothing.  The tie's zero participates -- it is a real reading of how
    far apart those two siblings were.
    """

    reading = _report(tmp_path)["readings"]["sibling_q_range_median"]
    assert reading["value"] == pytest.approx(0.08)
    assert "median of 3" in reading["basis"]


# ---- the widen arm is not a sibling comparison --------------------------------


def _widen_row(own_q: float) -> dict[str, Any]:
    """The "ask this fork for another batch" candidate, as the engine scores it.

    Its ``own_q`` belongs to the fork, not to a child, so a reader comparing
    siblings must drop it rather than put the parent into the children's list.
    """

    return {
        **_candidate("widen:root/a", own_q),
        "label": "widen:root/a",
        "category": "widen",
    }


def _extra_events(tmp_path: Path, name: str, hops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Write extra hops through the production writer and read the select rows back."""

    extra = tmp_path / name
    extra.mkdir()
    journal = EventJournal(journal_path(extra), run_id="run-readings")
    for hop in hops:
        journal.emit_select(**hop)
    journal.close()
    return [item for item in read_events(journal_path(extra)) if item["event"] == EVENT_SELECT]


def _readings(tmp_path: Path, events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return build_report(
        _sidecar(tmp_path),
        journal_events=events,
        intuition_round={"generated": 5, "duplicates": 1, "first_pass_duplicates": 3},
    )["readings"]


def test_a_hop_that_bought_another_batch_is_outside_the_decision_rate(tmp_path: Path) -> None:
    """The widen winner is the fork itself, so there was no pair of children to score.

    Appending that hop must move neither the rate nor the spread; the only trace
    it may leave is the count the basis prints.
    """

    base_events = read_events(_journal(tmp_path))
    base = _readings(tmp_path, base_events)
    zero, one = _candidate("root/a/0", 0.20), _candidate("root/a/1", 0.05)
    widen = _widen_row(0.10)
    extra = _extra_events(
        tmp_path,
        "widen_hop",
        [
            {
                "parent_id": "root/a",
                "chosen_label": "widen:root/a",
                "candidates": [zero, one, widen],
                "chosen": widen,
                "margin": 0.05,
            }
        ],
    )

    readings = _readings(tmp_path, base_events + extra)

    assert readings["q_decision_rate"]["value"] == base["q_decision_rate"]["value"]
    assert readings["sibling_q_range_median"]["value"] == base["sibling_q_range_median"]["value"]
    assert (
        "1 choice(s) that bought another batch (widen arm), outside the decision rate"
        in readings["q_decision_rate"]["basis"]
    )
    assert "8 select events" in readings["q_decision_rate"]["basis"]


def test_a_widen_row_in_a_childs_candidate_list_is_not_a_sibling(tmp_path: Path) -> None:
    """The row that lost is still in the list, carrying the fork's own Q.

    Left in, an extreme value there would turn the child that won into "not the
    best" and stretch the spread by the parent's distance.  The two reports have
    to agree with each other, and the widen row is the only difference.
    """

    base_events = read_events(_journal(tmp_path))
    zero, one = _candidate("root/a/0", 0.20), _candidate("root/a/1", 0.05)
    hop = {"parent_id": "root/a", "chosen_label": "0", "chosen": zero, "margin": 0.15}
    without = _extra_events(tmp_path, "plain_hop", [{**hop, "candidates": [zero, one]}])
    with_widen = _extra_events(
        tmp_path, "widen_row", [{**hop, "candidates": [zero, one, _widen_row(0.99)]}]
    )

    plain = _readings(tmp_path, base_events + without)
    widened = _readings(tmp_path, base_events + with_widen)

    assert widened["q_decision_rate"]["value"] == plain["q_decision_rate"]["value"]
    assert widened["sibling_q_range_median"]["value"] == plain["sibling_q_range_median"]["value"]
    assert widened["q_decision_rate"]["value"] == pytest.approx(2 / 4)




# ---- a measurement the evaluator withheld ----------------------------------


def _withheld_candidate(child_id: str, own_q: float | None) -> dict[str, Any]:
    """One sibling as a current run writes it: the Q, and whether it may be read."""

    return {**_candidate(child_id, own_q), "measurement_valid": False}


def test_a_sibling_whose_measurement_was_withheld_is_not_compared(tmp_path: Path) -> None:
    """A number nobody may read cannot decide which sibling is better.

    The hop leaves the rate and is named apart from an unmeasured sibling: there
    was a number and it may not be read, which is not the same fact as there
    being no number.
    """

    base_events = read_events(_journal(tmp_path))
    zero, one = _candidate("root/a/0", 0.20), _candidate("root/a/1", 0.05)
    hop = {"parent_id": "root/a", "chosen_label": "0", "chosen": zero, "margin": 0.15}
    plain = _extra_events(tmp_path, "plain_hop", [{**hop, "candidates": [zero, one]}])
    withheld = _extra_events(
        tmp_path,
        "withheld_hop",
        [{**hop, "candidates": [zero, _withheld_candidate("root/a/1", 0.05)]}],
    )

    plain_readings = _readings(tmp_path, base_events + plain)
    withheld_readings = _readings(tmp_path, base_events + withheld)

    assert plain_readings["q_decision_rate"]["value"] == pytest.approx(2 / 4)
    assert withheld_readings["q_decision_rate"]["value"] == pytest.approx(1 / 3)
    assert (
        "1 hop(s) with a sibling whose measurement may not be read"
        in withheld_readings["q_decision_rate"]["basis"]
    )
    assert "may not be read" not in plain_readings["q_decision_rate"]["basis"]


def test_a_row_written_before_the_flag_existed_is_read_the_old_way(tmp_path: Path) -> None:
    """The archives carry no flag, and their hops still count.

    A row that says nothing about its measurement is read the way it was read
    before: a Q that is there is a Q that counts.  The fixture's own rows are of
    that kind, so the rate above already rests on it -- this test says so.
    """

    base_events = read_events(_journal(tmp_path))
    zero, one = _candidate("root/a/0", 0.20), _candidate("root/a/1", 0.05)
    assert "measurement_valid" not in zero
    hop = {"parent_id": "root/a", "chosen_label": "0", "chosen": zero, "margin": 0.15}
    legacy = _extra_events(tmp_path, "legacy_hop", [{**hop, "candidates": [zero, one]}])

    readings = _readings(tmp_path, base_events + legacy)

    assert readings["q_decision_rate"]["value"] == pytest.approx(2 / 4)
    assert "may not be read" not in readings["q_decision_rate"]["basis"]


def test_a_run_with_no_journal_says_so_instead_of_reporting_zero(tmp_path: Path) -> None:
    """Both journal readings are null with a reason, never 0.

    A 0 decision rate would say the walk never took the better child; the truth
    is that nothing was recorded to decide it from.
    """

    readings = _report(tmp_path, journal_events=None)["readings"]
    for name in ("q_decision_rate", "sibling_q_range_median"):
        reading = readings[name]
        assert reading["value"] is None, name
        assert reading["value"] != 0
        assert reading["reason"] and "journal" in reading["reason"]


# ---- 改动收益率 / 门槛通过率 / 机制覆盖 ---------------------------------------


def test_the_improvement_rate_compares_every_measured_edge(tmp_path: Path) -> None:
    """Three of four parent/child pairs gained more than 0.005.

    The two branch roots hang off a root with no Q and are not pairs.  The leaf
    whose Q was measured on too thin a sample is not a pair either: a gain
    measured on a reading nobody may read is not a gain.
    """

    reading = _report(tmp_path)["readings"]["improvement_rate"]
    assert reading["value"] == pytest.approx(0.75)
    assert "3/4 parent/child pairs" in reading["basis"]


def test_the_gate_pass_rate_is_over_the_leaves_the_report_ranks(tmp_path: Path) -> None:
    """Two of the four ranked leaves passed; the unranked one is not counted.

    ``root/a/2`` passed nothing and is outside the population, because the
    ranking above dropped it for having no usable reading.
    """

    report = _report(tmp_path)
    ranked = [leaf for branch in report["branches"] for leaf in branch["leaves"]]
    assert len(ranked) == 4
    reading = report["readings"]["gate_pass_rate"]
    assert reading["value"] == pytest.approx(0.5)
    assert "2/4 ranked leaves" in reading["basis"]
    assert report["readings"]["gate_pass_rate"]["value"] != 1.0


def test_mechanism_coverage_reads_the_librarys_family_distribution(tmp_path: Path) -> None:
    """Three of the twelve families appear, over a library of five records.

    The share table is built by the production function rather than typed out
    here: the prompt and this reading must print the same numbers, and a fixture
    that re-implements the counting could agree with the test while disagreeing
    with the judge.  ``share_sum`` is 0.8 for the same reason it is not 1.0 in
    production -- one record carries two families.
    """

    from rdagent.scenarios.gf_quant.strategy.search.novelty import mechanism_family_shares

    shares = mechanism_family_shares(
        [
            ("inventory_cycle", "info_diffusion"),
            ("inventory_cycle",),
            ("seasonality",),
            ("not_a_known_tag",),
            (),
        ]
    )
    reading = _report(tmp_path, mechanism_shares=shares)["readings"]["mechanism_coverage"]

    assert reading["value"] == 3
    assert reading["reason"] is None
    assert reading["total_records"] == 5
    assert len(reading["families"]) == 12
    assert reading["share_sum"] == pytest.approx(0.8)
    assert "3 of 12 families" in reading["basis"]
    assert "5 memory record(s)" in reading["basis"]
    # A label outside the reference list is listed, not dropped or re-guessed.
    assert [row["tag"] for row in reading["outside"]] == ["not_a_known_tag"]
    assert reading["outside"][0]["count"] == 1


def test_no_memory_reports_no_coverage_rather_than_zero(tmp_path: Path) -> None:
    """A run with no memory has no library to take a distribution over.

    ``0`` would say "this round covered no mechanism", which is a statement about
    a round that ran; the honest answer is that no share table existed at all.
    """

    reading = _report(tmp_path)["readings"]["mechanism_coverage"]
    assert reading["value"] is None
    assert "no mechanism share table" in reading["basis"]
    assert "no library" in reading["reason"]


def test_an_empty_memory_reports_no_coverage_rather_than_zero(tmp_path: Path) -> None:
    from rdagent.scenarios.gf_quant.strategy.search.novelty import mechanism_family_shares

    reading = _report(tmp_path, mechanism_shares=mechanism_family_shares([]))["readings"][
        "mechanism_coverage"
    ]
    assert reading["value"] is None
    assert reading["total_records"] == 0
    assert "memory table is empty" in reading["reason"]


# ---- 查重拒绝率 / 额度效率 ---------------------------------------------------


def test_the_duplicate_rate_carries_both_the_first_pass_and_the_final_count(tmp_path: Path) -> None:
    """The value is the final count; the basis has to name both numbers.

    "3 of 5 refused, 1 still refused after its rewrite" and "1 of 5 refused" are
    different stories about the same five drafts: the first says the gate had a
    lot to block and the rewrite rescued two of them, the second says the round
    was already novel.  The reading prints the one it divides by and the one that
    puts it in context.
    """

    reading = _report(tmp_path)["readings"]["duplicate_rejection_rate"]
    assert reading["value"] == pytest.approx(0.2)
    assert "3/5 judged duplicate on the first pass" in reading["basis"]
    assert "1 still duplicate after the rewrite" in reading["basis"]


def test_a_round_that_reported_no_counts_is_null_not_zero(tmp_path: Path) -> None:
    readings = _report(tmp_path, intuition_round=None)["readings"]
    assert readings["duplicate_rejection_rate"]["value"] is None
    assert "no intuition round" in readings["duplicate_rejection_rate"]["reason"]


def test_a_source_that_does_not_report_the_first_pass_says_so(tmp_path: Path) -> None:
    """The final count alone is still a reading; the missing context is named, not defaulted."""

    reading = _report(tmp_path, intuition_round={"generated": 5, "duplicates": 1})["readings"][
        "duplicate_rejection_rate"
    ]
    assert reading["value"] == pytest.approx(0.2)
    assert "did not report" in reading["basis"]


def test_the_first_pass_count_comes_from_the_rounds_own_record() -> None:
    """Four of five drafts were refused first time: two rewrites came back, two were dropped.

    The round stores rewrites that produced a draft and the slots that finally
    failed, not the first-pass count itself.  A dropped slot still carrying
    ``rewritten=False`` never got a rewrite, so it is a first-pass refusal; one
    carrying ``rewritten=True`` failed the *second* judgement and is already
    counted among the rewrites -- adding it again would report five refusals out
    of five drafts with only four ever refused.
    """

    from rdagent.scenarios.gf_quant.strategy.search.runner import _round_tally

    drafts = tuple(SimpleNamespace(intuition_id=f"d{index}") for index in range(5))
    rejected = (
        SimpleNamespace(intuition_id="r1", rewritten=False),
        SimpleNamespace(intuition_id="r2", rewritten=False),
        SimpleNamespace(intuition_id="r3", rewritten=True),
    )
    round_result = SimpleNamespace(drafts=drafts, rejected=rejected, slots_rewritten=2)

    tally = _round_tally(SimpleNamespace(log=SimpleNamespace(root_round=round_result)))

    assert tally == {
        "generated": 5,
        "duplicates": 3,
        "slots_rewritten": 2,
        "first_pass_duplicates": 4,
    }


def test_a_first_pass_count_that_cannot_be_reconciled_is_left_out() -> None:
    """Seven refusals out of five drafts is not a number; the reading then says it lacks context."""

    from rdagent.scenarios.gf_quant.strategy.search.runner import _round_tally

    drafts = tuple(SimpleNamespace(intuition_id=f"d{index}") for index in range(5))
    rejected = tuple(SimpleNamespace(intuition_id=f"r{index}", rewritten=False) for index in range(3))
    round_result = SimpleNamespace(drafts=drafts, rejected=rejected, slots_rewritten=4)

    tally = _round_tally(SimpleNamespace(log=SimpleNamespace(root_round=round_result)))

    assert tally == {"generated": 5, "duplicates": 3, "slots_rewritten": 4}


def test_credit_efficiency_uses_this_runs_spend_from_the_journal(tmp_path: Path) -> None:
    """Best usable own Q 0.20 over 8 credits: 0.20 / 0.8 = 0.25.

    The spend is the journal's ``run_end`` ledger, not the sidecar's cumulative
    total: on a continued file those two are different numbers, and the
    definition is per round.
    """

    reading = _report(tmp_path)["readings"]["credit_efficiency"]
    assert reading["value"] == pytest.approx(0.25)
    assert "run_end" in reading["basis"]
    assert "8/10" in reading["basis"]


def test_credit_efficiency_falls_back_to_the_sidecar_only_for_a_single_run_file(tmp_path: Path) -> None:
    """With no journal and one finished run, the sidecar total *is* this run's spend.

    With two, it is not, and the reading is null rather than dividing by a number
    that describes several runs.
    """

    state = _sidecar(tmp_path)
    single = build_report(state)["readings"]["credit_efficiency"]
    assert single["value"] == pytest.approx(0.25), "8 credits from the sidecar, one finished run"
    assert "sidecar" in single["basis"]

    multi = build_report(replace(state, runs_completed=3))["readings"]["credit_efficiency"]
    assert multi["value"] is None
    assert "more than one run" in multi["reason"]


# ---- the report holds the same numbers the markdown prints ------------------


def test_every_reading_reaches_the_markdown_with_its_basis(tmp_path: Path) -> None:
    report = _report(tmp_path)
    markdown = render_markdown(report)
    assert "## Readings" in markdown
    for name in (
        "q_decision_rate",
        "sibling_q_range_median",
        "improvement_rate",
        "gate_pass_rate",
        "mechanism_coverage",
        "duplicate_rejection_rate",
        "credit_efficiency",
    ):
        assert f"`{name}`" in markdown, name
    assert "0.3333" in markdown
    assert "1/3 decisions" in markdown


def test_a_null_reading_keeps_its_row_and_says_why(tmp_path: Path) -> None:
    markdown = render_markdown(_report(tmp_path, journal_events=None))
    assert "| `q_decision_rate` | — | not computed |" in markdown
    assert (
        "- `q_decision_rate`: the journal holds no select event for this run -- it was not "
        "supplied, or the run never descended a fork -- so the share of decisions that took "
        "the better child cannot be stated"
    ) in markdown
