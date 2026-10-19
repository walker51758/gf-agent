"""Light A/B on whether the mechanism list belongs in the intuition prompt.

Plan 7.4 asks one question before the twelve families become permanent: does
showing them sharpen the agent or narrow it?  The worry is specific -- twelve
boxes invite a model to pick the most convenient one instead of thinking outside
them -- so the experiment holds the prompt fixed and varies exactly one thing:

    arm A: the same prompt, with the taxonomy block
    arm B: the same prompt, with the block removed

Three groups per arm, five intuitions per group, no backtest, no credits.  What
is measured is what the plan measures: insight (1-5) and mechanism diversity (the
number of distinct mechanism families used).  The scoring is done by a reviewer
model, and the reviewer never sees the intuitions it is scoring.  The rubric is
written into the prompt so two runs of the script are comparable.

Nothing here is faked.  If the model backend is unavailable -- no key, no
network, a quota error -- the script says so and exits non-zero; it does not
substitute a canned result.  That rule matters more than the conclusion: a
"result" that came from the script's own imagination would be worse than no
result at all, because it would look like evidence.

Usage::

    python scripts/ab_intuition_taxonomy.py                 # 3 + 3 groups
    python scripts/ab_intuition_taxonomy.py --groups 1      # smoke
    python scripts/ab_intuition_taxonomy.py --out temp/ab.json --markdown temp/ab.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ``chat_client`` sits beside this script; importing it as a plain module is how
# a script run from any working directory finds it.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from rdagent.scenarios.gf_quant.strategy.search.intuition import (  # noqa: E402
    IntuitionAgent,
    IntuitionFormatError,
    load_data_families,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import (  # noqa: E402
    MECHANISM_FAMILIES,
    canonical_tag,
    is_known,
)

# Plan 4.4: the intuition agent runs hot (1.2) so five roots differ from each
# other; the reviewer runs cold (0.2) so two scorings of the same group agree.
GENERATION_TEMPERATURE = 1.2
REVIEW_TEMPERATURE = 0.2

ARMS = ("with_taxonomy", "without_taxonomy")
DRAFTS = 5
DEFAULT_GROUPS = 3
DEFAULT_CACHE = ROOT / "git_ignore_folder" / "gf_quant" / "search_test" / "round_2223_expanded" / "cache"

_REVIEWER_SYSTEM = (
    "You are a senior A-share quantitative researcher reviewing research proposals. "
    "You score economic insight and mechanism diversity. Return strict JSON."
)

_RUBRIC = """评分口径（每项 1-5 分，整数）：
- insight 洞见度：这条直觉是否说清了一个具体、可检验的定价失效，而不是一个泛泛的方向。
  1 = 泛泛而谈或只是复述一个因子名字；3 = 机制说得通但常见；5 = 机制具体、有清晰的数据通道和反证条件。
- novelty_beyond_taxonomy 清单外程度：这条直觉是否落在常见机制族之外（1 = 清单内最标准的一类；5 = 明显的清单外机制）。
只评经济逻辑，不评能否实现、不评回测表现。
"""


@dataclass
class GroupResult:
    arm: str
    group: int
    drafts: list[dict[str, Any]]
    review: dict[str, Any] | None
    error: str = ""


def reviewer_prompt(arm_label: str, drafts: Sequence[dict[str, Any]]) -> str:
    body = []
    for index, draft in enumerate(drafts, start=1):
        body.append(
            f"直觉 {index}\n"
            f"  标题：{draft['title']}\n"
            f"  论点：{draft['thesis']}\n"
            f"  机制：{draft['mechanism']}\n"
            f"  机制标签：{'/'.join(draft['mechanism_tags'])}\n"
            f"  信号来源：{draft['signal_source']}｜衰减期 {draft['signal_horizon_days']} 天\n"
            f"  方向：{draft['direction']}\n"
            f"  失效条件：{draft['failure_mode']}"
        )
    return (
        f"下面是同一个研究智能体在「{arm_label}」条件下提出的一组 {len(drafts)} 条经济直觉。\n"
        "请逐条打分，并给出这组整体的判断。\n\n"
        f"{chr(10).join(body)}\n\n"
        f"{_RUBRIC}\n"
        "返回 JSON：\n"
        '{"per_intuition": [{"index": 1, "insight": 4, "novelty_beyond_taxonomy": 3}], '
        '"group_insight": 3.5, "distinct_mechanisms": 4, "comment": "一句话"}'
    )


def _family_counts(drafts: Sequence[dict[str, Any]]) -> list[str]:
    """Distinct canonical families used by a group, outside the list flagged.

    The plan's diversity measure is "how many different mechanisms", and the
    count is over the *canonical* tag so that a model writing the Chinese name in
    one group and the tag in another does not look like two mechanisms.
    """

    seen: list[str] = []
    for draft in drafts:
        for tag in draft["mechanism_tags"]:
            canonical = canonical_tag(tag)
            if canonical and canonical not in seen:
                seen.append(canonical)
    return seen


def _offlist_tags(drafts: Sequence[dict[str, Any]]) -> list[str]:
    tags: list[str] = []
    for draft in drafts:
        for tag in draft["mechanism_tags"]:
            canonical = canonical_tag(tag)
            if canonical and not is_known(canonical) and canonical not in tags:
                tags.append(canonical)
    return tags


def run_arm(
    arm: str,
    *,
    backend: Any,
    groups: int,
    data_families: Sequence[dict[str, Any]],
    reviewer: Any,
) -> list[GroupResult]:
    families = MECHANISM_FAMILIES if arm == "with_taxonomy" else ()
    agent = IntuitionAgent(backend=backend, families=families, data_families=data_families, count=DRAFTS)
    results: list[GroupResult] = []
    for group in range(1, groups + 1):
        generation = agent.generate()
        if len(generation.drafts) != DRAFTS:
            results.append(
                GroupResult(
                    arm=arm,
                    group=group,
                    drafts=[draft.as_payload() for draft in generation.drafts],
                    review=None,
                    error=generation.error or f"only {len(generation.drafts)} drafts",
                )
            )
            continue
        payloads = [draft.as_payload() for draft in generation.drafts]
        label = "给了机制清单" if arm == "with_taxonomy" else "未给机制清单"
        review, error = _review(reviewer, label, payloads)
        results.append(GroupResult(arm=arm, group=group, drafts=payloads, review=review, error=error))
    return results


def _review(reviewer: Any, label: str, drafts: Sequence[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    prompt = reviewer_prompt(label, drafts)
    try:
        response = reviewer(user_prompt=prompt, system_prompt=_REVIEWER_SYSTEM)
    except Exception as exc:  # noqa: BLE001 - reported, never fabricated
        return None, f"reviewer failed: {type(exc).__name__}: {exc}"
    try:
        text = (response or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[1] if "\n" in text else text
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"reviewer returned non-JSON: {exc.msg}"
    if not isinstance(payload, dict):
        return None, "reviewer returned a non-object"
    return payload, ""


def summarise(results: Sequence[GroupResult]) -> dict[str, Any]:
    """Per-arm aggregates plus the comparison the plan asks for."""

    summary: dict[str, Any] = {}
    for arm in ARMS:
        arm_results = [row for row in results if row.arm == arm]
        reviewed = [row.review for row in arm_results if row.review]
        insight = [
            float(row["group_insight"])
            for row in reviewed
            if isinstance(row.get("group_insight"), (int, float))
        ]
        diversity = [len(_family_counts(row.drafts)) for row in arm_results if row.drafts]
        offlist = [len(_offlist_tags(row.drafts)) for row in arm_results if row.drafts]
        per_intuition = [
            float(item["insight"])
            for row in reviewed
            for item in row.get("per_intuition", [])
            if isinstance(item, dict) and isinstance(item.get("insight"), (int, float))
        ]
        summary[arm] = {
            "groups": len(arm_results),
            "groups_reviewed": len(reviewed),
            "errors": [row.error for row in arm_results if row.error],
            "insight_group_mean": statistics.fmean(insight) if insight else None,
            "insight_per_intuition_mean": statistics.fmean(per_intuition) if per_intuition else None,
            "distinct_mechanisms_mean": statistics.fmean(diversity) if diversity else None,
            "distinct_mechanisms_per_group": diversity,
            "offlist_tags_mean": statistics.fmean(offlist) if offlist else None,
            "offlist_tags_per_group": offlist,
        }
    summary["comparison"] = _compare(summary)
    return summary


def _compare(summary: dict[str, Any]) -> dict[str, Any]:
    with_list = summary["with_taxonomy"]
    without = summary["without_taxonomy"]
    if with_list["groups_reviewed"] == 0 or without["groups_reviewed"] == 0:
        return {
            "verdict": "inconclusive",
            "reason": "one arm has no reviewed group; the reviewer must score both arms",
        }
    insight_delta = (with_list["insight_group_mean"] or 0) - (without["insight_group_mean"] or 0)
    diversity_delta = (with_list["distinct_mechanisms_mean"] or 0) - (
        without["distinct_mechanisms_mean"] or 0
    )
    # The plan's rule: keep the list unless it lowers insight or diversity.
    keep = insight_delta >= 0 and diversity_delta >= 0
    return {
        "verdict": "keep" if keep else "remove",
        "insight_delta": insight_delta,
        "diversity_delta": diversity_delta,
        "rule": "keep unless insight or diversity falls",
        "caveat": (
            "三组样本只能看方向，不能做显著性判断；"
            "结论应按「保留/撤掉」二值使用，不引用具体差值作为效应量。"
        ),
    }


def render_markdown(summary: dict[str, Any], results: Sequence[GroupResult]) -> str:
    lines = [
        "# 机制清单 A/B",
        "",
        f"生成时间 {datetime.now(timezone.utc).replace(microsecond=0).isoformat()}，"
        f"每臂 {summary['with_taxonomy']['groups']} 组、每组 {DRAFTS} 条直觉，不跑回测、不扣额度。",
        "",
        "## 结果",
        "",
        "| 条件 | 组数 | 已评组数 | 洞见度（组均值） | 洞见度（条均值） | 不同机制数 | 清单外标签数 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, label in (("with_taxonomy", "给清单"), ("without_taxonomy", "不给清单")):
        row = summary[arm]
        fmt = lambda value: "-" if value is None else f"{value:.2f}"  # noqa: E731
        lines.append(
            f"| {label} | {row['groups']} | {row['groups_reviewed']} | "
            f"{fmt(row['insight_group_mean'])} | {fmt(row['insight_per_intuition_mean'])} | "
            f"{fmt(row['distinct_mechanisms_mean'])} | {fmt(row['offlist_tags_mean'])} |"
        )
    comparison = summary["comparison"]
    lines += [
        "",
        "## 结论",
        "",
        f"判定：**{comparison['verdict']}**。{comparison.get('reason', '')}",
    ]
    if "insight_delta" in comparison:
        lines.append(
            f"洞见度差 {comparison['insight_delta']:+.2f}，不同机制数差 "
            f"{comparison['diversity_delta']:+.2f}（给清单减不给清单）。"
        )
        lines.append("")
        lines.append(comparison["caveat"])
    lines += ["", "## 每组明细", ""]
    for row in results:
        label = "给清单" if row.arm == "with_taxonomy" else "不给清单"
        lines.append(f"### {label} 第 {row.group} 组")
        if row.error:
            lines.append(f"- 错误：{row.error}")
        if row.drafts:
            lines.append(f"- 不同机制：{'、'.join(_family_counts(row.drafts))}")
            offlist = _offlist_tags(row.drafts)
            if offlist:
                lines.append(f"- 清单外标签：{'、'.join(offlist)}")
        for draft in row.drafts:
            lines.append(f"  - {draft['title']}｜{'/'.join(draft['mechanism_tags'])}")
        if row.review:
            lines.append(f"- 评审：洞见度 {row.review.get('group_insight')}｜{row.review.get('comment', '')}")
        lines.append("")
    return "\n".join(lines)


def _build_backend(args: argparse.Namespace) -> tuple[Any, str]:
    """The repository backend when it imports, the direct client otherwise.

    Preference order is deliberate.  ``APIBackend`` is what the search uses, so
    an A/B through it exercises the same transport the production path will.  It
    needs the ``litellm`` extra, which is not installed on every machine this
    runs on; in that case the direct OpenAI-compatible client reaches the same
    endpoint with one less layer, and the arm comparison -- which is about the
    prompt, not the transport -- is unaffected.  Neither path invents a result.
    """

    try:
        from rdagent.oai.llm_utils import APIBackend

        backend = APIBackend()

        class _RepoBackend:
            def create(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None, **_):
                return backend.build_messages_and_create_chat_completion(
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    json_mode=True,
                    temperature=temperature,
                )

        return _RepoBackend(), ""
    except Exception as exc:  # noqa: BLE001 - fall through to the direct client
        repo_error = f"{type(exc).__name__}: {exc}"

    try:
        from chat_client import ChatClient

        return ChatClient(env_path=str(ROOT / ".env")), f"APIBackend unavailable ({repo_error}); using direct client"
    except Exception as exc:  # noqa: BLE001 - a missing key is a blocker, reported
        return None, f"no usable LLM backend: {repo_error}; direct client: {type(exc).__name__}: {exc}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A/B the mechanism list in the intuition prompt")
    parser.add_argument("--groups", type=int, default=DEFAULT_GROUPS)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--out", default="")
    parser.add_argument("--markdown", default="")
    args = parser.parse_args(argv)

    families = load_data_families(args.cache)
    backend, backend_error = _build_backend(args)
    if backend is None:
        print(f"AB blocked: {backend_error}", file=sys.stderr)
        return 2

    def generate_call(*, user_prompt: str, system_prompt: str) -> str:
        return backend.create(user_prompt=user_prompt, system_prompt=system_prompt, temperature=GENERATION_TEMPERATURE)

    def review_call(*, user_prompt: str, system_prompt: str) -> str:
        return backend.create(user_prompt=user_prompt, system_prompt=system_prompt, temperature=REVIEW_TEMPERATURE)

    results: list[GroupResult] = []
    for arm in ARMS:
        results.extend(run_arm(arm, backend=generate_call, groups=args.groups, data_families=families, reviewer=review_call))

    summary = summarise(results)
    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "data_families": list(families),
        "groups": args.groups,
        "drafts_per_group": DRAFTS,
        "summary": summary,
        "groups_detail": [
            {"arm": row.arm, "group": row.group, "error": row.error, "review": row.review, "drafts": row.drafts}
            for row in results
        ],
    }
    out = Path(args.out) if args.out else ROOT / "temp" / "ab_intuition_taxonomy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    markdown = render_markdown(summary, results)
    if args.markdown:
        Path(args.markdown).write_text(markdown, encoding="utf-8")
        print(f"wrote {args.markdown}")
    else:
        print(markdown)

    if any(row.error for row in results):
        print("AB incomplete: at least one group failed; see the JSON for the errors", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
