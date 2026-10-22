"""M4 mutation sweep: break one thing in the report and watch its guard turn red.

Same shape as the M3 sweep: one exact anchor, one replacement, one test that is
supposed to notice, and the file restored from its saved bytes in a finally
block so an interrupted run cannot leave a mutated module behind.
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

SEARCH = ROOT / "rdagent/scenarios/gf_quant/strategy/search"
REPORT = SEARCH / "report.py"
ENGINE = SEARCH / "engine.py"
RUNNER = SEARCH / "runner.py"

MUTATIONS = [
    (
        "the ranking runs low to high",
        REPORT,
        'key=lambda record: (-float(record["own_q"]), str(record["node_id"])),',
        'key=lambda record: (float(record["own_q"]), str(record["node_id"])),',
        "test_m4_report.py::test_every_leaf_of_a_branch_is_listed_in_descending_q",
    ),
    (
        "the ranking is cut to two",
        REPORT,
        "            (record for record in records if _ranked(record)),",
        "            list(record for record in records if _ranked(record))[:2],",
        "test_m4_report.py::test_every_leaf_of_a_branch_is_listed_in_descending_q",
    ),
    (
        "leaves without a reading are dropped",
        REPORT,
        "        unranked = [record for record in records if not _ranked(record)]",
        "        unranked = []",
        "test_m4_report.py::test_a_leaf_without_a_reading_is_listed_apart_and_says_what_is_missing",
    ),
    (
        "the missing-fields list is left empty",
        REPORT,
        "    missing: list[str] = []\n    if node.own_q is None:",
        "    return []\n    missing: list[str] = []\n    if node.own_q is None:",
        "test_m4_report.py::test_a_leaf_without_a_reading_is_listed_apart_and_says_what_is_missing",
    ),
    (
        "the path forgets the critique",
        REPORT,
        '        "critique": critique,',
        '        "critique": {},',
        "test_m4_report.py::test_the_path_carries_each_steps_critique_and_directives",
    ),
    (
        "the markdown omits the node id",
        REPORT,
        'f"### {index}. `{leaf[\'node_id\']}` — own Q {_number(leaf[\'own_q\'])}",',
        'f"### {index}. own Q {_number(leaf[\'own_q\'])}",',
        "test_m4_report.py::test_the_markdown_shows_every_node_and_number_the_json_holds",
    ),
    (
        "the credit reconciliation always claims success",
        REPORT,
        '"reconciles": attributed == state.credits_spent_total,',
        '"reconciles": True,',
        "test_m4_report.py::test_a_mismatched_credit_total_is_reported_rather_than_hidden",
    ),
    (
        "the json half of the report is never written",
        REPORT,
        "    json_temporary.replace(json_target)",
        "    pass  # mutation: json left behind",
        "test_m4_report.py::test_writing_leaves_two_files_beside_the_sidecar",
    ),
    (
        "the engine stops charging the node",
        ENGINE,
        "        node.credits_charged += BACKTEST_CREDIT",
        "        pass  # mutation: charge not attributed",
        "test_m2bii_root_chain.py::test_the_chain_run_produces_roots_and_spends_one_credit_each",
    ),
    (
        "the runner stops rendering the report",
        RUNNER,
        "    written = load_state(target)",
        "    written = None  # mutation: no report",
        "test_m2bii_root_chain.py::test_the_chain_run_produces_roots_and_spends_one_credit_each",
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
    selected = [item for item in MUTATIONS if not wanted or any(word in item[0] for word in wanted)]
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
        print(f"[{verdict}] {label} -> {node}", flush=True)
        if code == 0:
            survived.append(label)
    print()
    print(f"mutations run: {len(selected)} of {len(MUTATIONS)}, survived: {len(survived)}")
    for label in survived:
        print(f"  survived: {label}")
    return 0 if not survived else 1


if __name__ == "__main__":
    sys.exit(main())
