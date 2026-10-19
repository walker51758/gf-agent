"""The A/B harness: same prompt, one variable, honest failure.

The harness is only worth its output if it holds the prompt fixed and if it
refuses to invent a result when the model is unavailable.  Both are asserted
here, with fake backends and no network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ab_intuition_taxonomy as ab  # noqa: E402


def _payload(index: int, tags: list[str] | None = None) -> dict[str, object]:
    return {
        "title": f"第{index}号直觉：存货周转与毛利率背离",
        "thesis": f"第{index}号论点：库存上升而毛利率下滑时，分析师下修往往滞后一个季度。",
        "mechanism": f"分析师跟踪存在时滞，库存上升的公司不会立刻被下调预期。序号{index}",
        "mechanism_tags": tags if tags is not None else ["inventory_cycle", "info_diffusion"],
        "signal_source": "财务报表与价格",
        "signal_horizon_days": 60,
        "universe": "全部 A 股",
        "direction": "long_short",
        "failure_mode": "库存上升样本里下修与毛利率下滑同时发生即为反证。",
    }


class _Backend:
    """Serves five drafts, then a review, and records every prompt."""

    def __init__(self, *, review: str | None = None, fail_review: bool = False, families: list[str] | None = None) -> None:
        self.review = review or json.dumps(
            {
                "per_intuition": [
                    {"index": index + 1, "insight": 4, "family": (families or [])[index]}
                    if families
                    else {"index": index + 1, "insight": 4, "family": "inventory_cycle"}
                    for index in range(5)
                ],
                "group_insight": 4.0,
                "comment": "ok",
            },
            ensure_ascii=False,
        )
        self.fail_review = fail_review
        self.prompts: list[str] = []

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        self.prompts.append(user_prompt)
        if "评分口径" in user_prompt:
            if self.fail_review:
                raise RuntimeError("reviewer down")
            return self.review
        return json.dumps([_payload(index) for index in range(5)], ensure_ascii=False)


def test_the_two_arms_differ_only_in_the_taxonomy_block() -> None:
    """The A/B compares one variable, so the prompts must differ in one place.

    Checking that a few fragments appear in both prompts says nothing about the
    rest of them: an edit could change a sentence in one arm only and this test
    would still pass.  Removing the list block from the arm that has it must
    leave a string identical to the arm that never had it.
    """

    from rdagent.scenarios.gf_quant.strategy.search.intuition import intuition_prompt
    from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import taxonomy_prompt_block

    prompt_list = intuition_prompt(families=ab.MECHANISM_FAMILIES, count=5)
    prompt_bare = intuition_prompt(families=(), count=5)
    block = taxonomy_prompt_block()
    assert block, "the taxonomy block is empty"
    assert block in prompt_list
    assert block not in prompt_bare
    # The block owns its surrounding blank line, so removing it leaves a blank
    # line behind; compare line structure, not the raw string.
    stripped = [line for line in prompt_list.replace(block, "").split("\n") if line.strip()]
    assert stripped == [line for line in prompt_bare.split("\n") if line.strip()]


def test_an_arm_runs_three_groups_of_five_and_reviews_each() -> None:
    backend = _Backend()
    results = ab.run_arm("with_taxonomy", backend=backend, groups=3, data_families=(), reviewer=backend)
    assert [row.group for row in results] == [1, 2, 3]
    assert all(len(row.drafts) == 5 for row in results)
    assert all(row.review is not None and not row.error for row in results)
    # Six calls per arm: three generations and three reviews.
    assert len(backend.prompts) == 6


def test_a_reviewer_failure_is_reported_not_filled_in() -> None:
    backend = _Backend(fail_review=True)
    results = ab.run_arm("without_taxonomy", backend=backend, groups=1, data_families=(), reviewer=backend)
    assert results[0].review is None
    assert "reviewer failed" in results[0].error
    summary = ab.summarise(results)
    assert summary["without_taxonomy"]["groups_reviewed"] == 0
    assert summary["comparison"]["verdict"] == "inconclusive"


def test_diversity_counts_canonical_families_per_group() -> None:
    drafts = [
        _payload(0, tags=["inventory_cycle", "info_diffusion"]),
        _payload(1, tags=["存货与经营周期", "info_diffusion"]),
        _payload(2, tags=["seasonality", "my_own_family"]),
    ]
    families = ab._family_counts(drafts)  # noqa: SLF001 - the measure is the subject
    # The Chinese name resolves to the same tag: two spellings, one mechanism.
    assert families.count("inventory_cycle") == 1
    assert len(families) == 4
    assert ab._offlist_tags(drafts) == ["my_own_family"]  # noqa: SLF001


def test_summary_reports_keep_unless_something_falls() -> None:
    class _Gen:
        """Scores one arm at a given insight and assigns a given set of families."""

        def __init__(self, insight: float, families: list[str]) -> None:
            self.insight = insight
            self.families = families

        def __call__(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
            if "评分口径" in user_prompt:
                return json.dumps(
                    {
                        "per_intuition": [
                            {"index": index + 1, "insight": 4, "family": self.families[index]}
                            for index in range(5)
                        ],
                        "group_insight": self.insight,
                        "comment": "",
                    },
                    ensure_ascii=False,
                )
            return json.dumps([_payload(index) for index in range(5)], ensure_ascii=False)

    five_families = ["inventory_cycle", "earnings_quality", "seasonality", "info_diffusion", "policy_and_regulation"]
    one_family = ["inventory_cycle"] * 5

    # Better insight, same diversity: keep.
    keep = _Gen(4.0, five_families)
    with_list = ab.run_arm("with_taxonomy", backend=keep, groups=1, data_families=(), reviewer=keep)
    worse = _Gen(2.0, five_families)
    without = ab.run_arm("without_taxonomy", backend=worse, groups=1, data_families=(), reviewer=worse)
    summary = ab.summarise(with_list + without)
    assert summary["comparison"]["verdict"] == "keep"
    assert summary["comparison"]["insight_delta"] == pytest.approx(2.0)

    # Same insight, fewer mechanisms: remove.
    narrow = _Gen(2.0, one_family)
    with_narrow = ab.run_arm("with_taxonomy", backend=narrow, groups=1, data_families=(), reviewer=narrow)
    summary2 = ab.summarise(with_narrow + without)
    assert summary2["comparison"]["verdict"] == "remove"
    assert summary2["comparison"]["diversity_delta"] == pytest.approx(-4.0)

    # Lower insight alone: remove.
    lower = _Gen(1.5, five_families)
    with_lower = ab.run_arm("with_taxonomy", backend=lower, groups=1, data_families=(), reviewer=lower)
    summary3 = ab.summarise(with_lower + without)
    assert summary3["comparison"]["verdict"] == "remove"


def test_the_report_quotes_the_groups_it_ran() -> None:
    backend = _Backend()
    results = ab.run_arm("with_taxonomy", backend=backend, groups=1, data_families=(), reviewer=backend)
    markdown = ab.render_markdown(ab.summarise(results), results)
    assert "机制清单 A/B" in markdown
    assert "第0号直觉" in markdown
    assert "判定" in markdown


# --- the reviewer's classification ------------------------------------------


def test_reviewer_family_accepts_tag_name_number_and_other() -> None:
    review = {
        "per_intuition": [
            {"index": 1, "family": "inventory_cycle"},
            {"index": 2, "family": "存货与经营周期"},
            {"index": 3, "family": "7"},
            {"index": 4, "family": "other"},
            {"index": 5, "family": "我编的新东西"},
        ]
    }
    assert ab.reviewer_families(review) == [
        "inventory_cycle",
        "inventory_cycle",
        "inventory_cycle",
        "other",
        "other",
    ]


def test_an_unrecognised_family_is_other_not_dropped() -> None:
    # Dropping it would make the group look more diverse than the reviewer said.
    review = {"per_intuition": [{"index": 1, "family": ""}, {"index": 2}]}
    assert ab.reviewer_families(review) == ["other", "other"]


def test_the_reviewer_menu_is_shown_in_both_arms() -> None:
    drafts = [_payload(0)]
    both = [
        ab.reviewer_prompt(label, drafts)
        for label in ("给了机制清单", "未给机制清单")
    ]
    for prompt in both:
        assert "earnings_quality" in prompt
        assert "other（上面 12 族都不合适）" in prompt
        assert "insight" in prompt
    # And the two prompts differ only in the arm label.
    assert both[0].replace("给了机制清单", "X") == both[1].replace("未给机制清单", "X")


def test_a_review_that_omits_the_family_counts_as_other() -> None:
    """A missing family is not a lost review; it is an unresolved classification.

    Folding it into ``other`` keeps the group's count honest -- one idea nobody
    could place -- instead of discarding a review whose insight scores are fine.
    At group level, five unplaced ideas are one family, which is the conservative
    reading.
    """

    backend = _Backend(review=json.dumps({"per_intuition": [{"index": 1, "insight": 4}], "group_insight": 4}))
    results = ab.run_arm("with_taxonomy", backend=backend, groups=1, data_families=(), reviewer=backend)
    assert results[0].review is not None
    assert ab.reviewer_families(results[0].review) == ["other"]
    summary = ab.summarise(results)
    assert summary["with_taxonomy"]["reviewer_distinct_families_per_group"] == [1]


def test_the_tag_count_is_reported_but_does_not_decide() -> None:
    """The regression behind this second run.

    A generator with a wide vocabulary scores high on distinct tags even when it
    puts every idea in one mechanism family.  The decision must follow the
    reviewer's classification, not the tag count.
    """

    class _Gen:
        def __init__(self, tags_factory: list[list[str]], families: list[str]) -> None:
            self.tags_factory = tags_factory
            self.families = families

        def __call__(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
            if "评分口径" in user_prompt:
                return json.dumps(
                    {
                        "per_intuition": [
                            {"index": index + 1, "insight": 4, "family": self.families[index]}
                            for index in range(5)
                        ],
                        "group_insight": 4.0,
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                [_payload(index, tags=self.tags_factory[index]) for index in range(5)], ensure_ascii=False
            )

    # Wide vocabulary, one mechanism.
    wide_tags = [[f"{index}_a", f"{index}_b"] for index in range(5)]
    wide = _Gen(wide_tags, ["earnings_quality"] * 5)
    with_list = ab.run_arm("with_taxonomy", backend=wide, groups=1, data_families=(), reviewer=wide)

    # Narrow vocabulary, five mechanisms.
    narrow_tags = [["inventory_cycle", "info_diffusion"] for _ in range(5)]
    narrow = _Gen(
        narrow_tags,
        ["inventory_cycle", "earnings_quality", "seasonality", "info_diffusion", "policy_and_regulation"],
    )
    without = ab.run_arm("without_taxonomy", backend=narrow, groups=1, data_families=(), reviewer=narrow)

    summary = ab.summarise(with_list + without)
    assert summary["with_taxonomy"]["generator_tag_distinct_mean"] == 10.0
    assert summary["without_taxonomy"]["generator_tag_distinct_mean"] == 2.0
    assert summary["with_taxonomy"]["reviewer_distinct_families_mean"] == 1.0
    assert summary["without_taxonomy"]["reviewer_distinct_families_mean"] == 5.0
    # The tag count would have said "keep", and it is exactly the wrong answer.
    assert summary["comparison"]["verdict"] == "remove"
    assert summary["comparison"]["decided_by"] == "reviewer_distinct_families"


def test_the_report_shows_both_measurements_and_names_the_deciding_one() -> None:
    backend = _Backend(families=["inventory_cycle", "earnings_quality", "seasonality", "info_diffusion", "other"])
    results = ab.run_arm("with_taxonomy", backend=backend, groups=1, data_families=(), reviewer=backend)
    markdown = ab.render_markdown(ab.summarise(results), results)
    assert "不同机制族（评审归类）" in markdown
    assert "不同机制数（生成器标签）" in markdown
    assert "判定依据" in markdown
    assert "归为 inventory_cycle" in markdown
