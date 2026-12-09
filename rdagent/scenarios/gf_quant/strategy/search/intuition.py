"""The economics intuition the root of one search round is about.

The tree used to start from a combination action: a factor set plus a strategy
structure, drawn at random from an action space.  That made the root's *reason*
for existing implicit -- it was whatever the action generator happened to offer
first, and two rounds could not be compared because they were not asking the
same question.  An :class:`Intuition` makes the question explicit and typed, so
the factor agent, the strategy agent, the critique agent and the final report
can all quote the same object.

The nine fields are the plan's (4.3, 5.1) and each carries a contract that the
downstream stages rely on:

* ``mechanism`` is the economics in one or two sentences -- *why* the mispricing
  exists, not what the factor computes.  The novelty agent judges by this and
  the critique agent must not optimize it away.
* ``mechanism_tags`` are the join key to the memory table; two to four, from the
  reference list in :mod:`intuition_taxonomy` or a new family the model invents.
* ``signal_source`` names the data the signal is computed from (financial
  statement lines, price-volume, analyst estimates, holdings ...).  It is what
  lets the report say "this failed because 分析师预测 data is not cached".
* ``signal_horizon_days`` is the *economic* decay period of the signal, not the
  rebalance interval; the strategy agent owns the latter (plan 4.3).  Round
  numbers (5, 20, 60, 120, 250) are expected and not enforced.
* ``universe``, ``direction`` and ``failure_mode`` are prose: which names the
  logic is meant for, which way it should pay, and the observation that would
  show the logic is wrong.  ``failure_mode`` is required on purpose -- an
  intuition that cannot be falsified is not an intuition, it is a theme.
  ``universe`` describes the set the author had in mind; it is **not** what a
  node is scored on, because the universe is a run-level constant (plan 4.5).
  It reaches the factor prompt, the critique and the viewer's card as the
  intended scope and nowhere else.

:func:`parse_intuitions` is the single structural gate.  It is kept strict
about *shape* and loose about *content*: a bad field is a rewrite, a
controversial view of the market is not.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import (
    MAX_MECHANISM_TAGS,
    MIN_MECHANISM_TAGS,
    canonical_tags,
    is_known,
)

# One round asks the intuition agent for this many.  The plan's 5.1 step 1 and
# 5.1 step 5 both turn on it: five roots cost five credits, and a root that
# fails before its backtest costs none.
DRAFTS_PER_ROUND = 5

#: The books a direction can name, and how the five spellings correspond.
#:
#: Two of them describe the *book*, three say which *side of the factor* it holds.
#: The correspondence is what makes the set closed rather than a list of synonyms:
#:
#: * ``long_short`` -- both tails.  The book is long one end and short the other,
#:   so it carries no net factor exposure and the factor's own sign is a separate
#:   decision.
#: * ``long_only`` -- one tail, held long.  Which tail is not stated, so the
#:   factor's own direction (the sign the panel is scored with) decides it.
#: * ``short_only`` -- one tail, held short.
#: * ``long_high`` -- one tail, long, and it is the high end of the factor.  The
#:   same book as ``long_only`` with a factor direction of ``+1``, stated instead
#:   of left to be inferred; this is the spelling the plan's example uses.
#: * ``long_low`` -- the mirror: one tail, long, the low end.  ``long_only`` with a
#:   factor direction of ``-1``.  It is here because ``long_high`` alone would let
#:   a direction say "long the high end" and have no way to say the other half of
#:   the same sentence, and a closed set that cannot express it rejects the batch
#:   the model writes instead of correcting one word.
#:
#: All five are statements about the *intended* book.  Nothing in the execution
#: reads them: the universe, the window and the costs are fixed at run level
#: (plan 4.5), and the direction that reaches the score is the one the factor
#: stage froze on the panel.  Keeping the vocabulary closed is the point -- a
#: value nobody defined names a book nobody can build.
#:
#: The five stay readable because stored rows carry them: history is immutable,
#: and the loader must keep reading what it wrote (``novelty`` and ``tree`` read
#: the columns raw).  What the pipeline *builds* is narrower -- see
#: :data:`GENERATED_DIRECTIONS`.
DIRECTIONS = ("long_short", "long_only", "short_only", "long_high", "long_low")

#: The only direction a newly generated or rewritten draft may name.
#:
#: The pipeline builds one long book.  ``long_short`` and ``short_only`` name
#: books this executor does not run, and ``long_high`` / ``long_low`` are the same
#: long book with the sign stated, so accepting them would leave two ways to say
#: one thing while the second one is never read.  ``long_only`` is the single
#: canonical spelling; the parser refuses the other four on the live path and the
#: prompts no longer offer them.
GENERATED_DIRECTIONS = ("long_only",)

# Bounds on prose.  They exist to catch a model that dumps a paragraph into a
# title or returns an empty string, not to grade the writing.
MIN_TITLE_CHARS = 4
MAX_TITLE_CHARS = 120
MIN_THESIS_CHARS = 20
MAX_THESIS_CHARS = 2000
MIN_MECHANISM_CHARS = 10
MAX_MECHANISM_CHARS = MAX_THESIS_CHARS
MIN_HORIZON_DAYS = 1
MAX_HORIZON_DAYS = 750

_REQUIRED_FIELDS = (
    "title",
    "thesis",
    "mechanism",
    "mechanism_tags",
    "signal_source",
    "signal_horizon_days",
    "universe",
    "direction",
    "failure_mode",
)


class IntuitionFormatError(ValueError):
    """A draft failed the structural gate and has to be rewritten."""


@dataclass(frozen=True)
class Intuition:
    """One economic mechanism, stated so that it can be tested."""

    intuition_id: str
    title: str
    thesis: str
    mechanism: str
    mechanism_tags: tuple[str, ...]
    signal_source: str
    signal_horizon_days: int
    universe: str
    direction: str
    failure_mode: str
    # Filled in by the novelty agent; kept on the object so a draft that is
    # rewritten carries its own history into the memory table.  ``steer`` is
    # the "转向这个机制族" advice given to the rewrite.
    status: str = "proposed"
    verdict: str = "novel"
    nearest_id: str = ""
    steer: str = ""
    reason: str = ""
    # True when the draft came back from a rewrite; the report distinguishes
    # first-pass from second-pass ideas when the rejection rate is read.
    rewritten: bool = False
    # Families outside the reference list, as written.  Recorded rather than
    # corrected: the plan wants them listed separately.
    extra_tags: tuple[str, ...] = field(default_factory=tuple)

    def as_payload(self) -> dict[str, Any]:
        return {
            "intuition_id": self.intuition_id,
            "title": self.title,
            "thesis": self.thesis,
            "mechanism": self.mechanism,
            "mechanism_tags": list(self.mechanism_tags),
            "signal_source": self.signal_source,
            "signal_horizon_days": self.signal_horizon_days,
            "universe": self.universe,
            "direction": self.direction,
            "failure_mode": self.failure_mode,
            "status": self.status,
            "verdict": self.verdict,
            "nearest_id": self.nearest_id,
            "steer": self.steer,
            "reason": self.reason,
            "rewritten": self.rewritten,
            "extra_tags": list(self.extra_tags),
        }

    def with_verdict(
        self,
        *,
        verdict: str,
        nearest_id: str,
        steer: str,
        reason: str,
        rewritten: bool,
    ) -> "Intuition":
        return Intuition(
            intuition_id=self.intuition_id,
            title=self.title,
            thesis=self.thesis,
            mechanism=self.mechanism,
            mechanism_tags=self.mechanism_tags,
            signal_source=self.signal_source,
            signal_horizon_days=self.signal_horizon_days,
            universe=self.universe,
            direction=self.direction,
            failure_mode=self.failure_mode,
            status=self.status,
            verdict=verdict,
            nearest_id=nearest_id,
            steer=steer,
            reason=reason,
            rewritten=rewritten,
            extra_tags=self.extra_tags,
        )


def draft_key(title: str, mechanism: str, *, salt: str = "") -> str:
    """A stable id for one draft.

    Derived from the text rather than from a counter so that two runs of the
    same prompt-seeded model produce the same id, and so a rewritten draft can
    be told apart from the original that spawned it.
    """

    digest = hashlib.sha1(f"{salt}\x1f{title}\x1f{mechanism}".encode("utf-8")).hexdigest()
    return f"int_{digest[:12]}"


def parse_intuitions(
    response: str,
    *,
    salt: str = "",
    directions: Sequence[str] = DIRECTIONS,
) -> tuple[Intuition, ...]:
    """Turn the agent's JSON array into typed drafts, or raise once.

    Raising rather than skipping is deliberate: the caller's contract is "try
    again once, then this round has fewer roots", so a partial parse has to be
    a rejection of the whole batch.  A half-parsed batch would quietly drop a
    slot and the report could not say whether the model produced four or the
    parser ate one.

    ``directions`` is the closed set the ``direction`` field is checked against.
    It defaults to the full stored vocabulary so a record written earlier can
    still be read; the generation path passes :data:`GENERATED_DIRECTIONS`.
    """

    text = (response or "").strip()
    if not text:
        raise IntuitionFormatError("empty response")
    payload = _load_json_array(text)
    if not payload:
        raise IntuitionFormatError("response contains no intuitions")

    drafts: list[Intuition] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            raise IntuitionFormatError(f"intuition #{index} is not a JSON object")
        drafts.append(_one(item, index=index, salt=salt, directions=directions))
    return tuple(drafts)


def _load_json_array(text: str) -> list[Any]:
    """Parse a JSON array, tolerating a fenced block around it.

    Models wrap JSON in ```json fences often enough that failing on it would
    spend the one allowed rewrite on formatting.  Nothing else is repaired: a
    truncated array is a rewrite, not something to guess at.
    """

    candidate = text
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence is not None:
        candidate = fence.group(1).strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise IntuitionFormatError(f"response is not valid JSON: {exc.msg} at {exc.pos}") from exc
    if isinstance(payload, Mapping):
        # A single object where an array was asked for is the one mapping worth
        # accepting: it is unambiguous what the model meant.
        for key in ("intuitions", "drafts", "items"):
            if isinstance(payload.get(key), list):
                return list(payload[key])
        raise IntuitionFormatError("response is a JSON object, not an array of intuitions")
    if not isinstance(payload, list):
        raise IntuitionFormatError("response is not a JSON array")
    return payload


def _one(
    item: Mapping[str, Any],
    *,
    index: int,
    salt: str,
    directions: Sequence[str] = DIRECTIONS,
) -> Intuition:
    missing = [name for name in _REQUIRED_FIELDS if name not in item]
    if missing:
        raise IntuitionFormatError(f"intuition #{index} is missing fields: {missing}")

    title = _text(item["title"], "title", MIN_TITLE_CHARS, MAX_TITLE_CHARS, index)
    thesis = _text(item["thesis"], "thesis", MIN_THESIS_CHARS, MAX_THESIS_CHARS, index)
    mechanism = _text(item["mechanism"], "mechanism", MIN_MECHANISM_CHARS, MAX_MECHANISM_CHARS, index)
    signal_source = _text(item["signal_source"], "signal_source", 2, MAX_THESIS_CHARS, index)
    universe = _text(item["universe"], "universe", 2, MAX_TITLE_CHARS, index)
    failure_mode = _text(item["failure_mode"], "failure_mode", 6, MAX_THESIS_CHARS, index)

    tags = canonical_tags(item["mechanism_tags"])
    if not MIN_MECHANISM_TAGS <= len(tags) <= MAX_MECHANISM_TAGS:
        raise IntuitionFormatError(
            f"intuition #{index} carries {len(tags)} mechanism tags; "
            f"expected {MIN_MECHANISM_TAGS}-{MAX_MECHANISM_TAGS}"
        )

    direction = str(item["direction"] or "").strip().lower().replace("-", "_").replace(" ", "_")
    if direction not in directions:
        raise IntuitionFormatError(
            f"intuition #{index} has direction {item['direction']!r}; expected one of {list(directions)}"
        )

    horizon = _horizon(item["signal_horizon_days"], index)

    known = canonical_tags(tags)
    extra = tuple(tag for tag in known if not is_known(tag))

    return Intuition(
        intuition_id=draft_key(title, mechanism, salt=salt),
        title=title,
        thesis=thesis,
        mechanism=mechanism,
        mechanism_tags=tags,
        signal_source=signal_source,
        signal_horizon_days=horizon,
        universe=universe,
        direction=direction,
        failure_mode=failure_mode,
        extra_tags=extra,
    )


# The mechanism sentence is prose like the thesis; it shares the bound.
def _text(value: object, name: str, minimum: int, maximum: int, index: int) -> str:
    if not isinstance(value, str):
        raise IntuitionFormatError(f"intuition #{index}.{name} must be a string, got {type(value).__name__}")
    text = value.strip()
    if len(text) < minimum:
        raise IntuitionFormatError(f"intuition #{index}.{name} is too short ({len(text)} chars)")
    if len(text) > maximum:
        raise IntuitionFormatError(f"intuition #{index}.{name} is too long ({len(text)} chars)")
    return text


def _horizon(value: object, index: int) -> int:
    if isinstance(value, bool) or value is None:
        raise IntuitionFormatError(f"intuition #{index}.signal_horizon_days must be an integer")
    try:
        days = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise IntuitionFormatError(
            f"intuition #{index}.signal_horizon_days must be an integer, got {value!r}"
        ) from exc
    if not MIN_HORIZON_DAYS <= days <= MAX_HORIZON_DAYS:
        raise IntuitionFormatError(
            f"intuition #{index}.signal_horizon_days {days} outside {MIN_HORIZON_DAYS}-{MAX_HORIZON_DAYS}"
        )
    return days


import json
from typing import Any, Callable, Mapping

from rdagent.scenarios.gf_quant.strategy.search.intuition_taxonomy import (
    MECHANISM_FAMILIES,
    taxonomy_prompt_block,
)

# Failures allowed before the round accepts fewer than five drafts.  Plan 4.4:
# 「结构校验失败重试 1 次，仍失败则本轮少于 5 个」.  Named so a test can pin it.
STRUCTURE_RETRIES = 1

# One round's temperature (plan 4.4).  Higher than the strategy agent's 0.8 on
# purpose: the root has to be varied across rounds, and a low temperature
# produces five variations on last round's idea.
INTUITION_TEMPERATURE = 1.2

_SYSTEM = (
    "You are the economics-intuition layer of an A-share quantitative research agent. "
    "You propose *why* a mispricing exists, in terms a portfolio construction can later "
    "implement; you never write factor expressions and never write code. "
    "Return strict JSON."
)


#: How a stored status is said in the prompt.  The word is not the whole
#: story -- ``proposed`` and ``rejected`` both failed to become a root, and for
#: opposite reasons -- so the raw status is printed beside it.  The three keys
#: mirror ``novelty.STATUSES``; ``novelty`` imports this module, so the values
#: are repeated here rather than imported and a test holds the two together.
_STATUS_WORDS = {"selected": "已采用", "proposed": "未采用", "rejected": "已弃用"}

#: What a missing outcome reads as.  Never ``0``: a round that did not get as
#: far as writing ``best_q`` back and a round that wrote back a Q of zero are
#: different facts, and a prompt that renders both as 0 teaches the agent that
#: its own failures scored zero.
NOT_WRITTEN_BACK = "未回写"


def _format_q(value: Any) -> str:
    if value is None:
        return NOT_WRITTEN_BACK
    return f"{float(value):.4f}"


def _format_gate(value: Any) -> str:
    if value is None:
        return NOT_WRITTEN_BACK
    return "已过" if value else "未过"


def history_prompt_block(history: Sequence[Any]) -> str:
    """Recent intuitions with what happened to them (plan 7.2, 7.5).

    ``history`` is a sequence of :class:`novelty.HistoryEntry`-shaped objects.
    Plan 7.2 says the next round's agent is shown 「这些机制已经试过、结果如何」,
    so each line carries the tags, the status, the branch's best Q, whether it
    ever cleared the gate, and the gate's rejection reason when there is one.

    The one thing that must not be printed is a zero where there is no value.
    A ``proposed`` row whose branch never ran, and a row written before the
    outcome columns existed, both read 未回写 -- an absent result and a result
    of zero are different findings, and the agent is being asked to choose the
    next mechanism on the strength of them.
    """

    if not history:
        return ""
    lines = []
    for entry in history:
        tags = "/".join(getattr(entry, "mechanism_tags", ()) or ())
        status = getattr(entry, "status", "") or ""
        word = _STATUS_WORDS.get(status)
        state = f"{status}（{word}）" if word else status
        line = (
            f"- {getattr(entry, 'title', '')}｜标签 {tags}｜{state}"
            f"｜最好 Q {_format_q(getattr(entry, 'best_q', None))}"
            f"｜门槛 {_format_gate(getattr(entry, 'gate_passed', None))}"
        )
        reason = str(getattr(entry, "reason", "") or "").strip()
        if reason:
            line += f"｜拒绝原因 {reason}"
        lines.append(line)
    return (
        "上一轮及更早的直觉（标题、机制标签、状态、以及试过之后的结果）：\n"
        f"「{NOT_WRITTEN_BACK}」表示那一轮没有把结果写回记忆库，不是零。\n"
        + "\n".join(lines)
        + "\n"
    )


import json
from pathlib import Path
from typing import Any, Mapping

from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    BUILD_MANIFEST,
    _FIELD_ALIASES,
    _PRICE_FIELDS,
    _VALUATION_FIELDS,
)
from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    FINANCIAL_FIELDS,
    FUNDAMENTALS_MANIFEST,
    INDUSTRY_FILE,
)

# The price fields as they land on disk (``close`` becomes ``adjclose`` and so
# on).  Derived from the same table the cache writes, so a field added to the
# pull shows up here without a second list to keep in step.
DISK_PRICE_FIELDS: tuple[str, ...] = tuple(_FIELD_ALIASES[name] for name in _PRICE_FIELDS) + tuple(
    _FIELD_ALIASES[name] for name in _VALUATION_FIELDS
)


def load_data_families(cache_root: str | Path | None = None) -> tuple[dict[str, Any], ...]:
    """Read a cache directory and describe which data families it can serve.

    The plan (4.4) asks the intuition prompt to show 「可用数据族」.  The earlier
    failure this addresses is blunt: financial data was absent from the cache,
    so every fundamental intuition died at the factor stage while the model
    kept proposing them.  Telling the model what is on disk is cheaper than
    rejecting five roots.

    A missing directory is not an error -- a cold machine has no cache and the
    prompt must still be constructible.  In that case the function returns the
    families the code *can* serve, with a detail line saying the cache is not
    present, which is honest about the difference between "not pulled" and
    "not supported".
    """

    root = Path(cache_root) if cache_root is not None else _default_cache_root()
    families: list[dict[str, Any]] = []

    price_files = [name for name in DISK_PRICE_FIELDS if (root / f"{name}.parquet").exists()]
    if price_files:
        families.append(
            {
                "name": "价量",
                "detail": f"{len(price_files)} 个字段（{'、'.join(price_files)}）",
            }
        )
    else:
        families.append({"name": "价量", "detail": "缓存里没有价格文件"})

    tables = [table for table in FINANCIAL_FIELDS if (root / f"{table}.parquet").exists()]
    if tables:
        field_count = sum(len(FINANCIAL_FIELDS[table]) for table in tables)
        families.append(
            {
                "name": "财务报表",
                "detail": f"{len(tables)} 张表、{field_count} 个字段（{'、'.join(tables)}），按公告日对齐",
            }
        )
    else:
        families.append({"name": "财务报表", "detail": "缓存里没有财务表"})

    if (root / INDUSTRY_FILE).exists():
        families.append({"name": "行业分类", "detail": f"{INDUSTRY_FILE}，中信一级"})
    else:
        families.append({"name": "行业分类", "detail": "缓存里没有行业文件"})

    # The coverage period is read from whichever manifest the cache carries.
    # The older cache has a fundamentals manifest of its own; the full-index
    # cache carries the builder's manifest instead, and it names the same
    # period under a different key.  Without either, the line is left out --
    # which says the period is unknown, not that there is none.
    start, end = "", ""
    manifest = _read_json(root / FUNDAMENTALS_MANIFEST)
    if manifest:
        start = str(manifest.get("start_quarter") or "")
        end = str(manifest.get("end_quarter") or "")
    if not (start and end):
        build = _read_json(root / BUILD_MANIFEST)
        dataset = build.get("dataset")
        quarters = dataset.get("financial_quarters") if isinstance(dataset, dict) else None
        if isinstance(quarters, (list, tuple)) and len(quarters) >= 2:
            start = str(quarters[0])
            end = str(quarters[1])
    if start and end:
        families.append({"name": "财务覆盖期", "detail": f"{start} 至 {end}"})
    return tuple(families)


def _default_cache_root() -> Path:
    from rdagent.scenarios.gf_quant.strategy.search.data_cache import default_cache_root

    return default_cache_root()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def families_from_manifest(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """The same description, built from an already-loaded manifest.

    Kept beside :func:`load_data_families` so a caller that has the manifest in
    hand (the A/B script, the runner) does not have to touch the disk twice.
    """

    families: list[dict[str, Any]] = []
    if payload.get("price_fields"):
        families.append({"name": "价量", "detail": "、".join(payload["price_fields"])})
    if payload.get("financial_tables"):
        families.append({"name": "财务报表", "detail": "、".join(payload["financial_tables"])})
    if payload.get("industry"):
        families.append({"name": "行业分类", "detail": str(payload["industry"])})
    if payload.get("start_quarter") and payload.get("end_quarter"):
        families.append(
            {"name": "财务覆盖期", "detail": f"{payload['start_quarter']} 至 {payload['end_quarter']}"}
        )
    return tuple(families)


def data_families_block(families: Sequence[Mapping[str, Any]]) -> str:
    """What the cache can actually compute, so the agent does not write into a hole.

    Shape is deliberately flat: ``{"name": ..., "detail": ...}``.  A nested
    structure would invite the prompt to describe coverage percentages, and the
    only thing the agent needs is the family names it may lean on.
    """

    if not families:
        return "当前缓存可用的数据族：未提供（按你能想到的最稳妥的口径写）。\n"
    lines = []
    for family in families:
        name = str(family.get("name") or "").strip()
        detail = str(family.get("detail") or "").strip()
        if not name:
            continue
        lines.append(f"- {name}：{detail}" if detail else f"- {name}")
    return "当前缓存可用的数据族（只能从这些家族里选信号来源）：\n" + "\n".join(lines) + "\n"


def intuition_prompt(
    *,
    families: Sequence[Any] = MECHANISM_FAMILIES,
    history: Sequence[Any] = (),
    data_families: Sequence[Mapping[str, Any]] = (),
    count: int = 5,
    feedback: str = "",
) -> str:
    """The generation prompt.

    ``families=()`` yields the same prompt with the taxonomy block absent -- the
    A/B in ``scripts/ab_intuition_taxonomy.py`` rests on exactly that, so the
    comparison holds the rest of the text fixed.

    ``feedback`` carries the "these mechanisms are taken" text for a rewrite.
    """

    parts = [
        f"请提出 {count} 条互不相同的 A 股经济直觉。每条直觉描述一个可被检验的定价失效，"
        "说明这个失效为什么存在、靠什么数据能观察到、大约多久会被修正、以及什么情况下它是错的。\n",
        taxonomy_prompt_block(families),
        history_prompt_block(history),
        data_families_block(data_families),
        (
            f"要求：\n"
            f"1. 恰好 {count} 条，机制互不相同。同一机制换个持有期或换个因子不算不同。\n"
            f"2. mechanism_tags 给 {MIN_MECHANISM_TAGS} 到 {MAX_MECHANISM_TAGS} 个标签，"
            "用小写英文短标签（如 earnings_quality）。\n"
            "3. signal_horizon_days 是这个逻辑预期多久被修正，用交易日整数，不是调仓间隔。\n"
            "4. direction 只取 long_only：本流程只构建单边多头组合，由因子自身方向决定多哪一头；"
            "不做双边，也不做空。\n"
            # 这条生成侧一直没写，重写侧也没有。解析器按长度拒收，一次就整条作废，
            # 所以两个产出草稿的提示词都要写，数字取同一份常量。
            f"5. universe 不超过 {MAX_TITLE_CHARS} 个字符（如「全部 A 股」）。\n"
            "6. failure_mode 写一个可观察的反证条件，不要写「市场不好」这类无法检验的话。\n"
            "7. 不要写因子表达式、不要写代码、不要提回测参数。\n"
        ),
    ]
    if feedback:
        parts.append(f"\n上一版有部分草稿与已有机制重复，请重写这些位置，并且必须换一个机制：\n{feedback}\n")
    parts.append(
        "\n返回 JSON 数组：\n"
        '[{"title": "...", "thesis": "...", "mechanism": "...", "mechanism_tags": ["...", "..."], '
        '"signal_source": "...", "signal_horizon_days": 60, "universe": "...", '
        '"direction": "long_only", "failure_mode": "..."}]'
    )
    return "\n".join(part for part in parts if part)


def rewrite_prompt(
    *,
    rejected: Sequence[tuple[int, Any]],
    families: Sequence[Any],
    history: Sequence[Any],
    data_families: Sequence[Mapping[str, Any]],
    taken: Sequence[str],
) -> str:
    """The prompt for the single rewrite attempt on a duplicated draft.

    It asks for *one* draft for *one* slot, and it names both what is taken and
    what the judge suggested instead.  The plan's word is 改道 -- a turn, not a
    paraphrase -- so the prompt says so explicitly.
    """

    lines = []
    for slot, draft in rejected:
        steer = getattr(draft, "steer", "") or "换一个与它不重叠的机制族"
        lines.append(
            f"- 槽位 {slot}：原草稿「{getattr(draft, 'title', '')}」"
            f"（标签 {'/'.join(getattr(draft, 'mechanism_tags', ())) }）判为重复。改道建议：{steer}"
        )
    taken_text = "、".join(taken) if taken else "（无）"
    return "\n".join(
        [
            f"请为下面 {len(rejected)} 个槽位各重写一条直觉，每条换一个机制。\n",
            "\n".join(lines) + "\n",
            f"已被占用的机制标签：{taken_text}。重写时不要再落在这些机制里。\n",
            taxonomy_prompt_block(families),
            history_prompt_block(history),
            data_families_block(data_families),
            (
                "要求：\n"
                f"1. 恰好 {len(rejected)} 条，顺序对应上面的槽位。\n"
                "2. 机制必须与原草稿不同，也要与占用列表不同；换持有期、换因子不算新机制。\n"
                "3. 字段与前一版相同：title / thesis / mechanism / mechanism_tags / signal_source / "
                "signal_horizon_days / universe / direction / failure_mode。\n"
                # 只报字段名不等于说了它能装什么。标签个数这条生成提示词一直写着，
                # 重写提示词漏了：实测有重写稿带 5 个标签被解析器拒收，槽位第一次
                # 尝试就死。universe 的 120 字符上限两边都没写，一并补在这里。
                f"4. mechanism_tags 给 {MIN_MECHANISM_TAGS} 到 {MAX_MECHANISM_TAGS} 个标签，"
                "用小写英文短标签（如 earnings_quality）。\n"
                f"5. universe 不超过 {MAX_TITLE_CHARS} 个字符（如「全部 A 股」）。\n"
                # The enum is restated because the field list above only names
                # ``direction``.  Without this sentence four rewrites came back
                # with a whole trading instruction in the field ("做空（或低配）…"),
                # the parser refused every one, and four slots vanished silently.
                # Wording copied verbatim from :func:`intuition_prompt` so the two
                # prompts cannot drift apart on the one field the parser checks
                # against a closed set.
                "6. direction 只取 long_only：本流程只构建单边多头组合，由因子自身方向决定多哪一头；"
                "不做双边，也不做空。\n"
            ),
            '返回 JSON 数组，每个元素与上面一个槽位对应。',
        ]
    )


@dataclass(frozen=True)
class Generation:
    """What one intuition call produced, including why it produced less than five."""

    drafts: tuple[Any, ...]
    attempts: int
    error: str = ""

    @property
    def shortfall(self) -> int:
        return max(0, _EXPECTED - len(self.drafts))


_EXPECTED = 5


@dataclass(frozen=True)
class RewriteTurn:
    """一次改道调用的产物：交出的草稿，以及模型看到的提问与回答原文。

    ``prompt`` / ``response`` 会被写进该槽位的对话历史，所以它们是这次调用**真的**
    发出去和收回来的那两段文字，而不是事后再拼一份。测试替身回答时没有这两段，
    留空即可——历史少一条比历史里出现一段没人说过的话好。

    ``rewrite`` 曾经只返回一个元组（或一个草稿），调用方拿不到提问原文，也就没法
    把改道做成真多轮；所以返回值改成这个对象，`drafts` 为空仍然等于「这个槽位没
    产出」。
    """

    drafts: tuple[Any, ...] = ()
    prompt: str = ""
    response: str = ""
    error: str = ""


class _ClientAdapter:
    """Turn a callable into the ``create`` shape the agents use.

    The repository's real backend is
    ``APIBackend.build_messages_and_create_chat_completion``; tests inject a
    plain callable.  Accepting both means the production wiring and the test
    double travel through the same code path, which is the only way a test of
    the prompt can say anything about production.

    ``uncounted`` selects the guard's bypass channel when the backend has one
    (``LlmGuard`` does).  The novelty gate and the rewrites it triggers are not
    part of the 200-call search budget, and the bypass is explicit rather than a
    silent non-counting call: the guard still applies its timeout and its prompt
    cache, and counts the calls in its own ``uncounted_calls``.  A backend
    without the channel (a plain callable, a scripted test double) is used as
    usual -- there is no counter to bypass.
    """

    def __init__(self, backend: Any, *, json_mode: bool = True) -> None:
        self.backend = backend
        self.json_mode = json_mode

    def create(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        temperature: float | None = None,
        former_messages: Sequence[Mapping[str, Any]] | None = None,
        uncounted: bool = False,
    ) -> str:
        backend = self.backend
        extra: dict[str, Any] = {} if temperature is None else {"temperature": temperature}
        # Only send the key when there is history: an empty list means the same
        # thing to every backend, and omitting it keeps a caller that does not
        # know about ``former_messages`` working unchanged.
        if former_messages:
            extra["former_messages"] = [dict(message) for message in former_messages]
        if hasattr(backend, "build_messages_and_create_chat_completion"):
            method = backend.build_messages_and_create_chat_completion
            if uncounted and hasattr(backend, "build_messages_and_create_chat_completion_uncounted"):
                method = backend.build_messages_and_create_chat_completion_uncounted
            return method(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                json_mode=self.json_mode,
                **extra,
            )
        if uncounted and hasattr(backend, "create_uncounted"):
            return backend.create_uncounted(user_prompt=user_prompt, system_prompt=system_prompt, **extra)
        return backend(user_prompt=user_prompt, system_prompt=system_prompt, **extra)


class IntuitionAgent:
    """Generates one round's drafts, with one structural retry.

    The retry policy is the plan's 4.4 row: a structurally invalid batch is
    rewritten once; if it is still invalid the round carries fewer than five
    roots (5.1 step 3).  Nothing here pads, substitutes or falls back to a
    canned intuition -- a round with four roots is a legitimate outcome and the
    report is required to say why the fifth is missing.
    """

    def __init__(
        self,
        *,
        backend: Any,
        families: Sequence[Any] = MECHANISM_FAMILIES,
        data_families: Sequence[Mapping[str, Any]] = (),
        count: int = _EXPECTED,
        retries: int = STRUCTURE_RETRIES,
    ) -> None:
        self.client = _ClientAdapter(backend)
        self.families = tuple(families)
        self.data_families = tuple(data_families)
        self.count = count
        self.retries = retries
        #: Why the last rewrite of a slot produced no draft, keyed by the
        #: duplicated draft's id.  Diagnostic only -- the caller's decision is
        #: unchanged and the slot is still dropped -- but a dropped slot that can
        #: say which rule it broke is the difference between a round that
        #: explains itself and four blanks in the log.
        self.rewrite_errors: dict[str, str] = {}

    def generate(self, history: Sequence[Any] = ()) -> Generation:
        """Ask for ``count`` drafts; retry once on a structural failure."""

        prompt = intuition_prompt(
            families=self.families,
            history=history,
            data_families=self.data_families,
            count=self.count,
        )
        last_error = ""
        for attempt in range(1 + self.retries):
            try:
                response = self.client.create(
                    user_prompt=prompt,
                    system_prompt=_SYSTEM,
                    temperature=INTUITION_TEMPERATURE,
                )
                drafts = parse_intuitions(
                    response, salt=f"attempt{attempt}", directions=GENERATED_DIRECTIONS
                )
            except IntuitionFormatError as exc:
                last_error = str(exc)
                # The retry prompt repeats the failure verbatim: a model that
                # returned a string instead of an array needs to be told which
                # rule it broke, and this is the cheapest way to tell it.
                prompt = intuition_prompt(
                    families=self.families,
                    history=history,
                    data_families=self.data_families,
                    count=self.count,
                    feedback=f"结构校验失败：{last_error}。请严格按下面的 JSON 数组格式返回。",
                )
                continue
            except Exception as exc:  # noqa: BLE001 - a transport error is a failed attempt, not a crash
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            return Generation(drafts=tuple(drafts), attempts=attempt + 1)
        return Generation(drafts=(), attempts=1 + self.retries, error=last_error)

    def rewrite(
        self,
        rejected: Sequence[tuple[int, Any]],
        *,
        history: Sequence[Any] = (),
        taken: Sequence[str] = (),
        former_messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> RewriteTurn:
        """One rewrite for the duplicated slots.  Returns fewer on a bad response.

        ``former_messages`` is this slot's side of the redirect dialogue: the
        previous attempts and what the judge said about them.  It is sent as the
        backend's own history so the model reads it as a conversation rather than
        as another paragraph of instructions.

        The call goes through the guard's uncounted channel: a rewrite is part of
        the dedup step, and plan 7a keeps the 200-call ceiling for the search
        itself.  The guard still applies its timeout and prompt cache.
        """

        if not rejected:
            return RewriteTurn()
        prompt = rewrite_prompt(
            rejected=rejected,
            families=self.families,
            history=history,
            data_families=self.data_families,
            taken=taken,
        )
        try:
            response = self.client.create(
                user_prompt=prompt,
                system_prompt=_SYSTEM,
                temperature=INTUITION_TEMPERATURE,
                former_messages=former_messages,
                uncounted=True,
            )
            drafts = parse_intuitions(
                response, salt="rewrite", directions=GENERATED_DIRECTIONS
            )
        except (IntuitionFormatError, Exception) as exc:  # noqa: BLE001 - a failed rewrite drops the slot
            # The return value is unchanged -- an empty tuple has always meant
            # "this slot produced nothing" -- but the sentence is kept, because
            # the caller must be able to write the reason into the journal.
            # Silence here is what let four rewrites disappear without a trace:
            # they came back with a whole trading instruction in ``direction``,
            # every one was refused, and nothing in the run said so.
            for _, draft in rejected:
                key = str(getattr(draft, "intuition_id", "") or "")
                if key:
                    self.rewrite_errors[key] = f"{type(exc).__name__}: {exc}"
            return RewriteTurn(prompt=prompt, response="", error=f"{type(exc).__name__}: {exc}")
        for _, draft in rejected:
            self.rewrite_errors.pop(str(getattr(draft, "intuition_id", "") or ""), None)
        return RewriteTurn(drafts=tuple(drafts), prompt=prompt, response=str(response or ""))


class JudgeClient:
    """The judge's client: callable, and with the ``create`` the agent calls.

    ``NoveltyAgent.judge`` calls ``self.client.create(user_prompt=...,
    system_prompt=..., former_messages=...)`` and passes no temperature.  A bare
    function satisfies the first half of that and not the second, and the failure
    is silent in the worst possible direction: ``AttributeError`` is caught by
    the agent's fail-closed handler and every draft is then recorded as a
    duplicate.  So the object is both -- ``__call__`` for a caller that wants a
    plain function, ``create`` for the agent -- and the temperature travels on
    both paths.

    The judgement goes through the guard's uncounted channel (plan 7a): dedup is
    a per-round prerequisite, not part of the search's 200-call budget.  The
    guard still applies its timeout and its prompt cache, and the call is counted
    separately in ``uncounted_calls``.
    """

    def __init__(self, adapter: "_ClientAdapter", temperature: float) -> None:
        self._adapter = adapter
        self.temperature = float(temperature)

    def create(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        former_messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        return self._adapter.create(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self.temperature,
            former_messages=former_messages,
            uncounted=True,
        )

    def __call__(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        former_messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        return self.create(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            former_messages=former_messages,
        )


def judge_backend(backend: Any, *, temperature: float = 0.2) -> JudgeClient:
    """Wrap a backend so ``NoveltyAgent`` can judge at a fixed temperature.

    The judge runs at 0.2 (plan 4.4): novelty is a classification, and the same
    pair should get the same verdict twice.  This is the only construction that
    carries that number -- ``NoveltyAgent.judge`` itself never passes a
    temperature, so a client built any other way runs the judge at whatever the
    backend's default is and the verdict moves between two identical pairs.
    """

    return JudgeClient(_ClientAdapter(backend), temperature)


def dumps_drafts(drafts: Sequence[Any]) -> str:
    """Drafts as the JSON array the A/B report reads."""

    return json.dumps([draft.as_payload() for draft in drafts], ensure_ascii=False, indent=2)
