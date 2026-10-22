"""Mutations for the three M4 defects the acceptance returned (F1, F2, F4).

Each one restores the defect the fix removed, and the test that names it has to
go red.  Entry shape is ``(label, path, old, new, test_node)``.
"""

from pathlib import Path

REPORT = Path("rdagent/scenarios/gf_quant/strategy/search/report.py")
READING = Path("rdagent/scenarios/gf_quant/strategy/search/intuition_reading.py")
TESTS = "test/scenarios/gf_quant/test_m4_report.py"

MUTATIONS = [
    (
        "F1 the branch is ranked by what a leaf cost",
        REPORT,
        '            key=lambda record: (-float(record["own_q"]), str(record["node_id"])),',
        '            key=lambda record: (-float(record["credits_charged"]), str(record["node_id"])),',
        f"{TESTS}::test_every_leaf_of_a_branch_is_listed_in_descending_q",
    ),
    (
        "F2 a leaf's own intuition is never read",
        READING,
        "    if carries_one and not same_as_branch:",
        "    if False:",
        f"{TESTS}::test_a_leaf_that_carries_its_own_intuition_is_read_from_the_node",
    ),
    (
        "F2b a copy of the branch's intuition counts as the leaf's own",
        READING,
        "    if carries_one and not same_as_branch:",
        "    if carries_one:",
        f"{TESTS}::test_a_leaf_carrying_a_copy_of_the_branch_intuition_reads_as_the_branches",
    ),
    (
        "F4 an unusable reading is ranked anyway",
        REPORT,
        '    return leaf.get("own_q") is not None and bool(leaf.get("measurement_valid"))',
        '    return leaf.get("own_q") is not None',
        f"{TESTS}::test_a_leaf_whose_sample_is_too_thin_is_not_ranked",
    ),
]
