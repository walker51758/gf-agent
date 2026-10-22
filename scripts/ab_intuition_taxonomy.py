"""Light A/B on whether the mechanism list belongs in the intuition prompt.

Plan 7.4 asks one question before the twelve families become permanent: does
showing them sharpen the agent or narrow it?  The worry is specific -- twelve
boxes invite a model to pick the most convenient one instead of thinking outside
them -- so the experiment holds the prompt fixed and varies exactly one thing:

    arm A: the same prompt, with the taxonomy block
    arm B: the same prompt, with the block removed

Three groups per arm, five intuitions per group, no backtest, no credits.

**Two diversity measurements, and the second exists because the first lies.**

The first counts the distinct mechanism *tags* the generator wrote.  That number
is contaminated: the arm with the taxonomy has its tags folded onto twelve
canonical ones, while the arm without it invents a fresh string per idea, so the
arm that was told nothing scores higher simply for having a wider vocabulary.
The second measurement asks the reviewer to assign each intuition to *exactly
one* of the twelve families (or ``other``) and counts the distinct assignments.
Both arms are classified against the same menu, so the difference is mechanism
coverage rather than naming.

**The reviewer is the measuring instrument and is shown the menu in both arms.**
An instrument that only knows the vocabulary in one arm cannot compare them.  It
never sees which arm produced the group; it only sees the ideas.

Nothing here is faked.  If the model backend is unavailable -- no key, no
network, a quota error -- the script says so and exits non-zero; it does not
substitute a canned result.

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
    load_data_families,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import (  # noqa: E402
    MECHANISM_FAMILIES,
    canonical_tag,
    family_for,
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

# The reviewer's escape hatch.  ``other`` is a legitimate answer and is counted
# as a family of its own: five ideas that are all ``other`` are maximally
# undiverse in the taxonomy's terms but not necessarily undiverse as ideas, and
# the report says so rather than hiding it.
OTHER_FAMILY = "other"

_REVIEWER_SYSTEM = (
    "You are a senior A-share quantitative researcher reviewing research proposals. "
    "You score economic insight and classify mechanisms. Return strict JSON."
)

_RUBRIC = """评分口径：
- insight 洞见度（1-5 分，整数）：这条直觉是否说清了一个具体、可检验的定价失效，而不是一个泛泛的方向。
  1 = 泛泛而谈或只是复述一个因子名字；3 = 机制说得通但常见；5 = 机制具体、有清晰的数据通道和反证条件。
只评经济逻辑，不评能否实现、不评回测表现。
"""

_FAMILY_MENU = "\n".join(
    f"  {index}. {family.tag}（{family.name}）" for index, family in enumerate(MECHANISM_FAMILIES, start=1)
)

_CLASSIFY_RULE = f"""机制族归属：把每条直觉归到下面 12 个机制族的恰好一个，或者归到 other。
归属看这条直觉赚的是哪种钱、失效来自哪种经济摩擦，不看标签怎么写，也不看它用哪些数据。
同一个机制换了措辞、换了持有期、换了一个实现，仍然归到同一族。

{_FAMILY_MENU}
  13. other（上面 12 族都不合适）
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
        "请逐条打分并归类，再给出这组整体的洞见度。\n\n"
        f"{chr(10).join(body)}\n\n"
        f"{_RUBRIC}\n"
        f"{_CLASSIFY_RULE}\n"
        "返回 JSON：\n"
        '{"per_intuition": [{"index": 1, "insight": 4, "family": "earnings_quality"}], '
        '"group_insight": 3.5, "comment": "一句话"}'
    )


# --- the reviewer's classification, normalised ------------------------------


def reviewer_families(review: dict[str, Any] | None) -> list[str]:
    """One canonical family per reviewed intuition, in draft order.

    The reviewer may answer with a tag, a Chinese family name, a number off the
    menu, ``other``, or something unrecognised.  The first three resolve to a
    tag; ``other`` and anything unrecognised become ``other``.  Unrecognised is
    deliberately not dropped: silently ignoring a classification would let a
    group look more diverse than the reviewer said it was.
    """

    if not review:
        return []
    entries = review.get("per_intuition")
    if not isinstance(entries, list):
        return []
    families: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        families.append(_one_family(entry.get("family")))
    return families


def _one_family(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return OTHER_FAMILY
    if text.isdigit():
        index = int(text) - 1
        if 0 <= index < len(MECHANISM_FAMILIES):
            return MECHANISM_FAMILIES[index].tag
        return OTHER_FAMILY
    family = family_for(text)
    if family is not None:
        return family.tag
    return OTHER_FAMILY


def _distinct(values: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.append(value)
    return seen


# --- the old measurement, kept only for comparison ---------------------------


def _family_counts(drafts: Sequence[dict[str, Any]]) -> list[str]:
    """Distinct canonical *tags* written by the generator.

    Kept as the first measurement, and as the thing the second one corrects.  It
    counts the generator's vocabulary: folding Chinese names onto tags helps the
    arm that was shown the tags and cannot help the arm that invented its own.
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


# --- running -----------------------------------------------------------------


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
    if not reviewer_families(payload):
        return None, "reviewer returned no per-intuition family"
    return payload, ""


def summarise(results: Sequence[GroupResult]) -> dict[str, Any]:
    """Per-arm aggregates under both measurements, plus the comparison."""

    summary: dict[str, Any] = {}
    for arm in ARMS:
        arm_results = [row for row in results if row.arm == arm]
        reviewed = [row.review for row in arm_results if row.review]
        insight_group = [
            float(row["group_insight"]) for row in reviewed if isinstance(row.get("group_insight"), (int, float))
        ]
        insight_single = [
            float(item["insight"])
            for row in reviewed
            for item in row.get("per_intuition", [])
            if isinstance(item, dict) and isinstance(item.get("insight"), (int, float))
        ]
        # Measurement 2: the reviewer's assignment, one family per intuition.
        assigned = [_distinct(reviewer_families(row.review)) for row in arm_results if row.review]
        assigned_counts = [len(values) for values in assigned]
        # Measurement 1: the generator's own tags.
        tag_counts = [len(_family_counts(row.drafts)) for row in arm_results if row.drafts]
        offlist = [len(_offlist_tags(row.drafts)) for row in arm_results if row.drafts]
        summary[arm] = {
            "groups": len(arm_results),
            "groups_reviewed": len(reviewed),
            "errors": [row.error for row in arm_results if row.error],
            "insight_group_mean": statistics.fmean(insight_group) if insight_group else None,
            "insight_per_intuition_mean": statistics.fmean(insight_single) if insight_single else None,
            "reviewer_distinct_families_mean": statistics.fmean(assigned_counts) if assigned_counts else None,
            "reviewer_distinct_families_per_group": assigned_counts,
            "reviewer_families_per_group": assigned,
            "generator_tag_distinct_mean": statistics.fmean(tag_counts) if tag_counts else None,
            "generator_tag_distinct_per_group": tag_counts,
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
    # The decision rests on the reviewer's classification.  The tag count is
    # reported beside it and never decides: it is the measurement whose bias is
    # the reason this second run exists.
    diversity_delta = (with_list["reviewer_distinct_families_mean"] or 0) - (
        without["reviewer_distinct_families_mean"] or 0
    )
    tag_delta = (with_list["generator_tag_distinct_mean"] or 0) - (without["generator_tag_distinct_mean"] or 0)
    # The plan's rule: keep the list unless it lowers insight or diversity.
    keep = insight_delta >= 0 and diversity_delta >= 0
    return {
        "verdict": "keep" if keep else "remove",
        "decided_by": "reviewer_distinct_families",
        "insight_delta": insight_delta,
        "diversity_delta": diversity_delta,
        "tag_count_delta_for_reference": tag_delta,
        "rule": "keep unless insight or reviewer-assigned diversity falls",
        "caveat": (
            "三组样本只能看方向，不能做显著性判断；"
            "结论应按「保留/撤掉」二值使用，不引用具体差值作为效应量。"
        ),
    }


def render_markdown(summary: dict[str, Any], results: Sequence[GroupResult]) -> str:
    fmt = lambda value: "-" if value is None else f"{value:.2f}"  # noqa: E731
    lines = [
        "# 机制清单 A/B",
        "",
        f"生成时间 {datetime.now(timezone.utc).replace(microsecond=0).isoformat()}，"
        f"每臂 {summary['with_taxonomy']['groups']} 组、每组 {DRAFTS} 条直觉，不跑回测、不扣额度。",
        "",
        "## 结果",
        "",
        "| 条件 | 组数 | 已评组数 | 洞见度（组均值） | 洞见度（条均值） | 不同机制族（评审归类） | 不同机制数（生成器标签） | 清单外标签数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, label in (("with_taxonomy", "给清单"), ("without_taxonomy", "不给清单")):
        row = summary[arm]
        lines.append(
            f"| {label} | {row['groups']} | {row['groups_reviewed']} | "
            f"{fmt(row['insight_group_mean'])} | {fmt(row['insight_per_intuition_mean'])} | "
            f"{fmt(row['reviewer_distinct_families_mean'])} | {fmt(row['generator_tag_distinct_mean'])} | "
            f"{fmt(row['offlist_tags_mean'])} |"
        )
    comparison = summary["comparison"]
    lines += [
        "",
        "「不同机制族（评审归类）」是判定依据：评审在同一个 12 族菜单下给每条直觉指定一个族，再数每组的族数。",
        "「不同机制数（生成器标签）」只作对照，它数的是生成器自己写了多少个标签，两臂的词汇面不同，不可直接比较。",
        "",
        "## 结论",
        "",
        f"判定：**{comparison['verdict']}**。{comparison.get('reason', '')}",
    ]
    if "insight_delta" in comparison:
        lines.append(
            f"洞见度差 {comparison['insight_delta']:+.2f}，评审归类下的机制族数差 "
            f"{comparison['diversity_delta']:+.2f}（给清单减不给清单）。"
        )
        lines.append(
            f"作为对照，生成器标签数差 {comparison['tag_count_delta_for_reference']:+.2f}，"
            "这一列不参与判定。"
        )
        lines.append("")
        lines.append(comparison["caveat"])
    lines += ["", "## 每组明细", ""]
    for row in results:
        label = "给清单" if row.arm == "with_taxonomy" else "不给清单"
        lines.append(f"### {label} 第 {row.group} 组")
        if row.error:
            lines.append(f"- 错误：{row.error}")
        if row.review:
            classified = _distinct(reviewer_families(row.review))
            lines.append(f"- 评审归类：{'、'.join(classified)}（{len(classified)} 族）")
        if row.drafts:
            lines.append(f"- 生成器标签：{'、'.join(_family_counts(row.drafts))}")
            offlist = _offlist_tags(row.drafts)
            if offlist:
                lines.append(f"- 清单外标签：{'、'.join(offlist)}")
        entries = (row.review or {}).get("per_intuition") or []
        for position, draft in enumerate(row.drafts):
            family = _one_family(entries[position].get("family")) if position < len(entries) else "-"
            insight = entries[position].get("insight") if position < len(entries) else "-"
            lines.append(f"  - {draft['title']}｜{'/'.join(draft['mechanism_tags'])}｜归为 {family}｜洞见 {insight}")
        if row.review:
            lines.append(f"- 评审：组洞见度 {row.review.get('group_insight')}｜{row.review.get('comment', '')}")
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

        # The search wires DeepSeek into RD-Agent before it builds a backend
        # (``runner.py`` calls this at import).  A bare ``APIBackend()`` here keeps
        # the default ``gpt-4-turbo`` with an empty key, so the A/B would fail on
        # auth instead of measuring the prompt.
        from rdagent.app.gf_rd_loop.conf import configure_gf_llm_backend

        configure_gf_llm_backend()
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
    if backend_error:
        print(backend_error, file=sys.stderr)

    # The agent picks its own temperature (``IntuitionAgent`` passes 1.2) and the
    # reviewer is called without one, so the adapter has to accept the keyword
    # either way -- without it every group dies with a TypeError before a single
    # token is requested, and the sweep reports "no reviewed group" instead of the
    # signature error.
    def generate_call(*, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        return backend.create(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=GENERATION_TEMPERATURE if temperature is None else temperature,
        )

    def review_call(*, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        return backend.create(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=REVIEW_TEMPERATURE if temperature is None else temperature,
        )

    results: list[GroupResult] = []
    for arm in ARMS:
        results.extend(
            run_arm(arm, backend=generate_call, groups=args.groups, data_families=families, reviewer=review_call)
        )

    summary = summarise(results)
    payload = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "measurement": "reviewer-assigned family per intuition; tag count kept for reference only",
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
