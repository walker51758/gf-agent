"""Break one thing at a time and check the guarding test turns red.

Each entry names a file, one exact anchor, the mutation and the single test that
is supposed to notice.  The file is restored from its saved bytes in a finally
block, so a crash mid-run cannot leave a mutated module behind.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# The repository root, derived from this file instead of being spelled out.  A
# root baked in here means the list only works on the checkout it was written on,
# and -- worse -- a runner that resolves these paths against a copy still writes
# to the absolute path, so the mutation lands in the real repository while pytest
# runs somewhere else.  This file lives at <repo>/scripts/mutations/<name>.py.
ROOT = Path(__file__).resolve().parents[2]
PYTHON = r"D:\python_envs\gf_agent\Scripts\python.exe"
TESTS = ROOT / "test" / "scenarios" / "gf_quant"

CRITIQUE = ROOT / "rdagent/scenarios/gf_quant/strategy/search/critique.py"
REBIND = ROOT / "rdagent/scenarios/gf_quant/strategy/search/rebind.py"
SOURCE = ROOT / "rdagent/scenarios/gf_quant/strategy/search/agent_source.py"
ENGINE = ROOT / "rdagent/scenarios/gf_quant/strategy/search/engine.py"
JOURNAL = ROOT / "rdagent/scenarios/gf_quant/strategy/search/journal.py"
FACTOR_AGENT = ROOT / "rdagent/scenarios/gf_quant/strategy/search/factor_agent.py"
NODE_POLICY = ROOT / "rdagent/scenarios/gf_quant/strategy/search/node_policy.py"

MUTATIONS = [
    (
        "both boxes empty is not refused",
        CRITIQUE,
        "    if not critique.wants_factor and not critique.wants_strategy:",
        "    if False:",
        "test_m3_critique.py::test_a_critique_that_fills_neither_box_is_refused",
    ),
    (
        "evidence number rule switched off",
        CRITIQUE,
        "    if available and not any(",
        "    if False and available and not any(",
        "test_m3_critique.py::test_evidence_must_cite_a_number_the_node_holds",
    ),
    (
        "vocabulary check never matches",
        CRITIQUE,
        '    lowered = (text or "").lower()',
        '    return ""\n    lowered = (text or "").lower()',
        "test_m3_critique.py::test_a_factor_directive_must_name_a_factor_or_a_factor_vocabulary_token",
    ),
    (
        "factor-side fallback threshold loosened",
        CRITIQUE,
        "FALLBACK_RANK_IC_FLOOR = 0.01",
        "FALLBACK_RANK_IC_FLOOR = 0.00001",
        "test_m3_critique.py::test_the_fallback_fills_the_factor_box_when_rank_ic_is_low",
    ),
    (
        "turnover threshold loosened to 60",
        CRITIQUE,
        "FALLBACK_ANNUAL_TURNOVER_CEILING = 6.0",
        "FALLBACK_ANNUAL_TURNOVER_CEILING = 60.0",
        "test_m3_critique.py::test_the_fallback_fills_the_strategy_box_on_any_of_the_three_readings[turnover]",
    ),
    (
        "nothing-trips case fills no box at all",
        CRITIQUE,
        "    if not boxes:\n        boxes.append(BOX_FACTOR)",
        "    if not boxes:\n        return ()",
        "test_m3_critique.py::test_the_fallback_fills_the_factor_box_when_nothing_trips",
    ),
    (
        "the factor side reads its worst member",
        CRITIQUE,
        "        max(rank_ics) if rank_ics else None,",
        "        min(rank_ics) if rank_ics else None,",
        "test_m3_critique.py::test_one_strong_factor_keeps_the_node_out_of_the_factor_box",
    ),
    (
        "the reading rule is dropped from the payload",
        CRITIQUE,
        "        reading_rule=reading_rule,",
        '        reading_rule="",',
        "test_m3_critique.py::test_one_strong_factor_keeps_the_node_out_of_the_factor_box",
    ),
    (
        "the critique is not retried",
        CRITIQUE,
        "CRITIQUE_RETRIES = 1",
        "CRITIQUE_RETRIES = 0",
        "test_m2bii_root_chain.py::test_an_unusable_critique_is_retried_once_and_then_replaced_by_the_rules",
    ),
    (
        "an arriving factor gets weight 1.0 instead of the mean",
        REBIND,
        "    for name in (*updated, *members):\n        if name not in rebuilt:\n            rebuilt[name] = mean",
        "    for name in (*updated, *members):\n        if name not in rebuilt:\n            rebuilt[name] = 1.0",
        "test_m3_rebind.py::test_adding_a_factor_gives_it_the_average_weight",
    ),
    (
        "an arriving factor joins the largest group",
        REBIND,
        "        smallest = min(rebuilt, key=lambda group: (len(rebuilt[group]), list(rebuilt).index(group)))",
        "        smallest = max(rebuilt, key=lambda group: (len(rebuilt[group]), list(rebuilt).index(group)))",
        "test_m3_rebind.py::test_adding_a_factor_gives_it_a_group_in_a_grouped_blend",
    ),
    (
        "a removed factor keeps its name in interaction terms",
        REBIND,
        "    if name in mapping:\n        return mapping[name]",
        "    if name in mapping:\n        return mapping[name] or name",
        "test_m3_rebind.py::test_an_interaction_term_with_a_missing_member_is_dropped",
    ),
    (
        "an empty factor set is accepted",
        REBIND,
        "    if not names:\n        return RebindOutcome(signal, gating, composition, refusal=REFUSAL_EMPTY)",
        "    if False:\n        return RebindOutcome(signal, gating, composition, refusal=REFUSAL_EMPTY)",
        "test_m3_rebind.py::test_a_factor_set_with_no_factors_is_refused",
    ),
    (
        "the first-expansion override is skipped",
        SOURCE,
        "        if node.depth == 1:\n            # A root's first expansion is the place the plan overrides the",
        "        if False:\n            # A root's first expansion is the place the plan overrides the",
        "test_m3_expansion.py::test_a_roots_first_expansion_produces_one_factor_plan_and_one_strategy_plan",
    ),
    (
        "the critique agent is never consulted",
        SOURCE,
        "    def _critique_agent_wired(self) -> bool:\n        return self.critique_agent is not None",
        "    def _critique_agent_wired(self) -> bool:\n        return False",
        "test_m2bii_root_chain.py::test_the_chain_run_produces_roots_and_spends_one_credit_each",
    ),
    (
        "a backtest stops charging a credit",
        ENGINE,
        '        self.ledger.spend("backtest", BACKTEST_CREDIT)',
        '        pass  # mutation: no charge',
        "test_m3_expansion.py::test_a_credit_is_spent_only_when_a_backtest_actually_runs",
    ),
    (
        "a leaf retires after three failures",
        ENGINE,
        "DEFAULT_TERMINAL_AFTER_FAILURES = 2",
        "DEFAULT_TERMINAL_AFTER_FAILURES = 3",
        "test_m3_expansion.py::test_a_leaf_that_produces_nothing_twice_becomes_terminal",
    ),
    (
        "the critique event loses its boxes",
        JOURNAL,
        '        "boxes": list(boxes),',
        '        "boxes": [],',
        "test_m3_expansion.py::test_the_critique_and_the_proposal_tally_reach_the_journal",
    ),
    (
        "the factor line loses its coverage",
        CRITIQUE,
        '                f"coverage={_reading_text(stats.get(\'coverage\'))} "',
        '                ""',
        "test_m2bii_root_chain.py::test_the_chain_run_produces_roots_and_spends_one_credit_each",
    ),
    (
        "the verdict stops carrying coverage",
        FACTOR_AGENT,
        '            "coverage": _metric(self.metrics, "coverage", "Coverage"),',
        '            "coverage": None,  # mutation',
        "test_m3_critique.py::test_the_factor_stats_keep_coverage_and_turnover_from_the_verdict",
    ),
    (
        "the node stops keeping coverage",
        NODE_POLICY,
        '            "coverage": payload.get("coverage"),',
        '            "coverage": None,  # mutation',
        "test_m3_critique.py::test_the_factor_stats_keep_coverage_and_turnover_from_the_verdict",
    ),
    (
        "the strategy structure is not handed over",
        SOURCE,
        "            strategy=self._strategy_readings(node),",
        "            strategy={},  # mutation",
        "test_m2bii_root_chain.py::test_the_chain_run_produces_roots_and_spends_one_credit_each",
    ),
    (
        "the screen starts reading the factor gate",
        SOURCE,
        "            if verdict.available:",
        '            if verdict.available and verdict.gate_status != "rejected":  # mutation',
        "test_m2bii_root_chain.py::test_a_gate_rejection_does_not_make_a_factor_unavailable",
    ),
]


def run(node: str) -> int:
    completed = subprocess.run(
        [PYTHON, "-m", "pytest", str(TESTS / node), "-q", "--no-header", "-p", "no:cacheprovider"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.returncode


def main() -> int:
    wanted = sys.argv[1:]
    selected = [
        item for item in MUTATIONS if not wanted or any(word in item[0] for word in wanted)
    ]
    survived: list[str] = []
    for label, path, old, new, node in selected:
        original = path.read_bytes()
        old_bytes = old.encode("utf-8")
        if original.count(old_bytes) != 1:
            print(f"[SKIP] {label}: anchor found {original.count(old_bytes)} times in {path.name}")
            survived.append(label)
            continue
        path.write_bytes(original.replace(old_bytes, new.encode("utf-8"), 1))
        try:
            code = run(node)
        finally:
            path.write_bytes(original)
        verdict = "red (guarded)" if code != 0 else "GREEN -- assertion does not guard this"
        print(f"[{verdict}] {label} -> {node}")
        if code == 0:
            survived.append(label)
    print()
    print(f"mutations run: {len(selected)} of {len(MUTATIONS)}, survived: {len(survived)}")
    for label in survived:
        print(f"  survived: {label}")
    return 0 if not survived else 1


if __name__ == "__main__":
    sys.exit(main())
