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

    def __init__(self, *, review: str | None = None, fail_review: bool = False) -> None:
        self.review = review or json.dumps(
            {
                "per_intuition": [{"index": 1, "insight": 4, "novelty_beyond_taxonomy": 3}],
                "group_insight": 4.0,
                "distinct_mechanisms": 3,
                "comment": "ok",
            }
        )
        self.fail_review = fail_review
        self.prompts: list[str] = []

    def __call__(self, *, user_prompt: str, system_prompt: str) -> str:
        self.prompts.append(user_prompt)
        if "评分口径" in user_prompt:
            if self.fail_review:
                raise RuntimeError("reviewer down")
            return self.review
        return json.dumps([_payload(index) for index in range(5)], ensure_ascii=False)


def test_the_two_arms_differ_only_in_the_taxonomy_block() -> None:
    from rdagent.scenarios.gf_quant.strategy.search.intuition import intuition_prompt

    prompt_list = intuition_prompt(families=ab.MECHANISM_FAMILIES, count=5)
    prompt_bare = intuition_prompt(families=(), count=5)
    assert "参考清单" in prompt_list
    assert "参考清单" not in prompt_bare
    # Everything the round depends on survives in both.
    for fragment in ("恰好 5 条", "mechanism_tags", "signal_horizon_days", "failure_mode"):
        assert fragment in prompt_list and fragment in prompt_bare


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
        def __init__(self, insight: float) -> None:
            self.insight = insight

        def __call__(self, *, user_prompt: str, system_prompt: str) -> str:
            if "评分口径" in user_prompt:
                return json.dumps({"per_intuition": [], "group_insight": self.insight, "comment": ""})
            return json.dumps([_payload(index) for index in range(5)], ensure_ascii=False)

    keep = _Gen(4.0)
    with_list = ab.run_arm("with_taxonomy", backend=keep, groups=1, data_families=(), reviewer=keep)
    worse = _Gen(2.0)
    without = ab.run_arm("without_taxonomy", backend=worse, groups=1, data_families=(), reviewer=worse)
    summary = ab.summarise(with_list + without)
    assert summary["comparison"]["verdict"] == "keep"
    assert summary["comparison"]["insight_delta"] == pytest.approx(2.0)

    lower = _Gen(1.5)
    with_lower = ab.run_arm("with_taxonomy", backend=lower, groups=1, data_families=(), reviewer=lower)
    summary2 = ab.summarise(with_lower + without)
    assert summary2["comparison"]["verdict"] == "remove"


def test_the_report_quotes_the_groups_it_ran() -> None:
    backend = _Backend()
    results = ab.run_arm("with_taxonomy", backend=backend, groups=1, data_families=(), reviewer=backend)
    markdown = ab.render_markdown(ab.summarise(results), results)
    assert "机制清单 A/B" in markdown
    assert "第0号直觉" in markdown
    assert "判定" in markdown
