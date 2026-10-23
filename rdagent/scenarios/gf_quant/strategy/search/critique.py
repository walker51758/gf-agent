"""The critique layer: six input groups, a contract, and a rule fallback (5.3).

A critique explains *why* the node that was just measured fell short and *which
layer* to move.  It is not a score and not an edit: it produces two directive
boxes, and the expansion layer turns whichever boxes are filled into proposals.

The contract exists because the boxes steer real model calls.  A critique that
fills neither box leaves the expansion with nothing to ask for; one whose
evidence quotes numbers the inputs do not contain is describing a different node
than the one under review.  Both are refused and retried once, and a second
refusal falls through to :func:`rule_fallback`, which reads three metrics and
fills a box from them.  The fallback is deliberately dull: it names one of the
two layers and cites the reading that sent it there, so the run keeps moving
without inventing a diagnosis nobody made.

**Why the validation is about vocabulary, not sentiment.**  "把反转窗口拉长到
20 日" and "把 ts_mean 的窗口拉长到 20 日" say the same thing, and only the second
is checkable without a model in the loop.  The prompt therefore lists the exact
tokens that count -- the node's factor names, the cache's field names, the
factor operators, the strategy operator names and the signal/composition
parameter names -- and the check looks for one of those tokens.  Prompt and
check read the same tuple, so they cannot drift apart.

**Numbers in evidence.**  The plan asks that evidence cite at least one number
from the inputs.  A critique may also quote a threshold it is comparing against
("turnover 6.8 > 4.0"), so requiring *every* number to appear in the inputs
would refuse the plan's own example.  The rule implemented here is the one the
plan states first: at least one cited number must be present.  Matching is exact
after normalising the two notations a report uses for the same quantity -- a
fraction and its percentage -- because a metrics block holds 0.061 and the
sentence written from it says 6.1%.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

#: The critique is a reading of numbers that already exist, so it is generated
#: cold.  Colder than the factor agent: a critique that re-invents the intuition
#: is worse than one that only reports what the backtest said.
CRITIQUE_TEMPERATURE = 0.3

#: One retry, as the contract in 5.3 asks.  A second failure is the fallback's.
CRITIQUE_RETRIES = 1

# ---- the fallback's readings (plan 5.3, the sentence at line 308) -------------

#: A factor set whose *best* member is below these is the layer to fix.  The plan
#: gives the thresholds without saying how a set is aggregated, and the choice
#: decides how often a node is sent back to the factor layer.  "Any member below"
#: would fire on almost every node -- one weak factor out of six is the normal
#: state -- and would keep the search circling the factor layer instead of moving
#: the strategy.  A set in which one factor predicts and five do not is not
#: evidence that the signal source is broken; the blend can still earn from its
#: strongest member, so the factor box is filled only when even that one is below
#: the floor.  The consequence is the opposite side of the same coin: the factor
#: box is filled less often than a per-member rule would fill it, and the
#: aggregation actually used is written into ``Critique.reading_rule`` so a
#: reader of the report sees the rule, not only this comment.
FALLBACK_RANK_IC_FLOOR = 0.01
FALLBACK_RANK_ICIR_FLOOR = 0.2
#: Annual turnover above this many times the book is trading, not investing.
FALLBACK_ANNUAL_TURNOVER_CEILING = 6.0
#: A drawdown this far worse than the benchmark (in return units) is a strategy
#: problem: the factor set cannot be asked to stop drawing down.
FALLBACK_DRAWDOWN_GAP = 0.10
FALLBACK_MIN_HOLDINGS = 5.0

BOX_FACTOR = "factor"
BOX_STRATEGY = "strategy"
BOXES = (BOX_FACTOR, BOX_STRATEGY)

# Contract violations, as codes rather than prose so a test can name one.
VIOLATION_BOTH_BOXES_EMPTY = "both_boxes_empty"
VIOLATION_NO_INPUT_NUMBER = "evidence_cites_no_input_number"
VIOLATION_FACTOR_OFF_VOCABULARY = "factor_directive_names_nothing_actionable"
VIOLATION_STRATEGY_OFF_VOCABULARY = "strategy_directive_names_nothing_actionable"

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


class CritiqueFormatError(ValueError):
    """The response was not a critique at all (bad JSON, missing key, wrong type)."""


@dataclass(frozen=True)
class Critique:
    """One critique, in the shape the expansion layer reads.

    ``source`` is ``"agent"`` or ``"rule_fallback"``; ``issues`` records what the
    contract refused, so the report can say why a run fell back instead of
    leaving it to look like the model simply agreed.  ``reading_rule`` is filled
    only by the fallback and states which aggregation produced the boxes --
    without it, "the factor box was not filled" and "the factor box was filled by
    default" would read the same in the report.

    ``critique_id`` is the record's stable name (``c_0001``, assigned in order by
    the source that produced it).  It exists so a node can point at the critique
    that asked for its edit: ``provenance.critique_id`` and the copy inside
    ``node.critique`` are the same string, and a report that lists the critiques
    of one branch can match a row to the child it produced.  Stable across the
    fallback too -- a critique the model refused and the rules wrote is still a
    critique, and it gets a name like any other.
    """

    diagnosis: str
    evidence: tuple[str, ...]
    factor_directive: str | None
    strategy_directive: str | None
    must_keep: tuple[str, ...]
    success_criterion: str
    confidence: float
    source: str = "agent"
    issues: tuple[str, ...] = ()
    reading_rule: str = ""
    critique_id: str = ""

    def as_payload(self) -> dict[str, Any]:
        return {
            "critique_id": self.critique_id,
            "diagnosis": self.diagnosis,
            "evidence": list(self.evidence),
            "factor_directive": self.factor_directive,
            "strategy_directive": self.strategy_directive,
            "must_keep": list(self.must_keep),
            "success_criterion": self.success_criterion,
            "confidence": self.confidence,
            "source": self.source,
            "issues": list(self.issues),
            "reading_rule": self.reading_rule,
        }

    @property
    def wants_factor(self) -> bool:
        return bool((self.factor_directive or "").strip())

    @property
    def wants_strategy(self) -> bool:
        return bool((self.strategy_directive or "").strip())


def _numbers_below(value: Any, out: list[float]) -> None:
    """Collect every number reachable in a payload, strings included.

    Strings matter as much as values: the gate reports its verdicts as sentences
    that carry the threshold ("sharpe 0.12 < 0.30"), and a critique quoting 0.30
    is quoting the input.
    """

    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            out.append(float(value))
        return
    if isinstance(value, str):
        for token in _NUMBER.findall(value):
            try:
                out.append(float(token))
            except ValueError:  # pragma: no cover - the regex only yields numbers
                continue
        return
    if isinstance(value, Mapping):
        for item in value.values():
            _numbers_below(item, out)
        return
    if isinstance(value, Iterable):
        for item in value:
            _numbers_below(item, out)


def _same_number(left: float, right: float) -> bool:
    """Equal in either of the two notations a report uses for one quantity."""

    for scaled in (left, left / 100.0, left * 100.0):
        if math.isclose(scaled, right, rel_tol=1e-6, abs_tol=1e-9):
            return True
    return False


def _mentions(text: str, tokens: Sequence[str]) -> str:
    """The first token this text names, or ``""``.

    Word boundaries are alphanumeric-aware so ``Self`` does not match inside
    ``self_scale`` and ``top_n`` does not match inside ``top_ns``.
    """

    lowered = (text or "").lower()
    for token in tokens:
        candidate = str(token or "").strip()
        if not candidate:
            continue
        if re.search(rf"(?<![a-z0-9_]){re.escape(candidate.lower())}(?![a-z0-9_])", lowered):
            return candidate
    return ""


def _reading_text(value: Any) -> str:
    """One reading as the prompt prints it: a number to four places, or a word.

    ``None`` is spelled out rather than rendered as ``None`` or a dash: a reading
    the node does not hold is a fact about the material, and the model should not
    be able to read a missing coverage as a zero one.
    """

    if value is None:
        return "（未记录）"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)
    return str(value)


@dataclass(frozen=True)
class CritiqueInputs:
    """The six groups of material one critique is written from (plan 5.3).

    ``benchmark`` holds the parent and sibling readings plus the delta the last
    edit produced.  ``history`` is what this branch already tried, so a critique
    does not spend an expansion re-proposing it.  Both are rendered as data: the
    model reads numbers, and the contract checks the numbers it quotes.
    """

    intuition: Mapping[str, Any] = field(default_factory=dict)
    factor_names: tuple[str, ...] = ()
    factor_stats: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    benchmark: Mapping[str, Any] = field(default_factory=dict)
    history: Sequence[Mapping[str, Any]] = ()
    gate: Mapping[str, Any] = field(default_factory=dict)
    #: The node's *current* structure with its values, not the names of the
    #: knobs: ``top_n=8``, ``weighting=equal``, the gate layers that are on, and
    #: the cadence this node runs at.  A strategy directive has to name an
    #: operator or a parameter, and naming one it cannot see the value of is
    #: guessing.
    strategy: Mapping[str, Any] = field(default_factory=dict)
    #: Tokens a directive may name to count as actionable.  Filled by the caller
    #: from the run's own catalog and the operator registries.
    factor_vocabulary: tuple[str, ...] = ()
    strategy_vocabulary: tuple[str, ...] = ()

    # ---- prompt material ---------------------------------------------------

    def section_intuition(self) -> str:
        intuition = self.intuition or {}
        tags = "/".join(str(tag) for tag in (intuition.get("mechanism_tags") or ()))
        return (
            f"标题：{intuition.get('title', '')}\n"
            f"论点：{intuition.get('thesis', '')}\n"
            f"机制：{intuition.get('mechanism', '')}\n"
            f"机制标签：{tags}\n"
            f"信号来源：{intuition.get('signal_source', '')}\n"
            f"预期修正期：{intuition.get('signal_horizon_days', '')} 个交易日\n"
            f"预期方向：{intuition.get('direction', '')}\n"
            # The intuition's own universe, and the sentence that keeps it from
            # being read as the executed one: every node in a run is scored on the
            # run's universe, so a direction asked for inside a hand-picked set of
            # names is a claim about *those* names.  A critique that suggested
            # editing the universe as if it were a node field would be spending an
            # expansion on something the strategy agent cannot change (plan 4.5).
            f"设想股票池：{intuition.get('universe', '')}"
            "（这条直觉设想的范围；实际执行一律用本轮 run 级股票池，节点不能改）\n"
            f"反证条件：{intuition.get('failure_mode', '')}"
        )

    def section_factors(self) -> str:
        if not self.factor_stats:
            return "（本节点没有因子统计）"
        rows = []
        for name in self.factor_names or tuple(self.factor_stats):
            stats = self.factor_stats.get(name) or {}
            skipped = stats.get("gate_skipped") or ()
            rows.append(
                f"- {name}: rank_ic={_reading_text(stats.get('rank_ic'))} "
                f"rank_icir={_reading_text(stats.get('rank_icir'))} "
                f"coverage={_reading_text(stats.get('coverage'))} "
                f"turnover={_reading_text(stats.get('turnover'))} "
                f"data_available={stats.get('data_available')}"
                # Which of the factor gate's clauses the current regime did not
                # enforce for this factor.  The critique has to see this or it
                # will keep asking for a Rank_IC the gate was told to ignore.
                f" gate_skipped={'、'.join(str(item) for item in skipped) or '（无）'}"
            )
        return "\n".join(rows)

    def section_strategy(self) -> str:
        """The current structure with its values, then the backtest readings.

        Values, not names: the strategy contract accepts a directive that names a
        parameter, and a parameter the model can only see the name of is one it
        has to guess the current setting of.  A node that has none of these on
        record says so, so an empty line is never read as "at the default".
        """

        strategy = self.strategy or {}
        if not strategy:
            return "（本节点没有策略结构记录）"
        layers = strategy.get("gating_layers") or ()
        if layers:
            rendered_layers = "；".join(
                f"{layer.get('factor')} {layer.get('direction')} {_reading_text(layer.get('quantile'))}"
                for layer in layers
            )
        else:
            rendered_layers = "无（不做分位闸门）"
        signal = strategy.get("signal") or {}
        rendered_signal = (
            "、".join(f"{key}={_reading_text(value)}" for key, value in sorted(signal.items()))
            if signal
            else "全部为默认值"
        )
        return (
            f"- top_n={_reading_text(strategy.get('top_n'))} "
            f"weighting={strategy.get('weighting') or '（未记录）'} "
            f"weight_cap={_reading_text(strategy.get('weight_cap'))} "
            f"weight_floor={_reading_text(strategy.get('weight_floor'))}\n"
            f"- 分位闸门层：{rendered_layers}\n"
            f"- 信号变换：{rendered_signal}\n"
            f"- 调仓频率：{strategy.get('rebalance_frequency') or '（未记录）'} "
            f"（来源：{strategy.get('rebalance_frequency_source') or '未记录'}）\n"
            f"- 因子个数：{_reading_text(strategy.get('factor_count'))}"
        )

    def section_metrics(self) -> str:
        if not self.metrics:
            return "（本节点还没有回测指标：回测未跑或失败）"
        return "\n".join(f"- {key}: {value}" for key, value in sorted(self.metrics.items()))

    def section_benchmark(self) -> str:
        if not self.benchmark:
            return "（没有父节点或兄弟节点的同口径读数）"
        return json.dumps(self.benchmark, ensure_ascii=False, sort_keys=True, default=str)

    def section_history(self) -> str:
        if not self.history:
            return "（本分支还没有试过的批评）"
        lines = []
        for item in self.history:
            pressure = str(item.get("diagnosis") or item.get("detail") or item.get("label") or "")
            boxes = []
            if item.get("factor_directive"):
                boxes.append(f"因子框：{item['factor_directive']}")
            if item.get("strategy_directive"):
                boxes.append(f"策略框：{item['strategy_directive']}")
            lines.append("- " + pressure + ("；" + "；".join(boxes) if boxes else ""))
        return "\n".join(lines)

    def section_gate(self) -> str:
        if not self.gate:
            return "（没有门槛结果）"
        failures = self.gate.get("failures") or ()
        skipped = self.gate.get("skipped") or ()
        passed = self.gate.get("passed")
        return (
            f"通过：{passed}\n"
            f"失败项：{'、'.join(str(item) for item in failures) or '（无）'}\n"
            f"当前 regime 跳过的条款：{'、'.join(str(item) for item in skipped) or '（无）'}"
        )

    def numbers(self) -> tuple[float, ...]:
        """Every number the critique may legitimately quote.

        Factor *names* are deliberately not a source: ``amihud_illiq_20d`` would
        contribute 20, and a critique that made up "20" would then satisfy the
        citation rule by accident.  What counts is what the node measured and what
        the gate wrote down.
        """

        collected: list[float] = []
        for part in (
            self.intuition,
            self.factor_stats,
            self.metrics,
            self.benchmark,
            self.gate,
            self.strategy,
            tuple(self.history),
        ):
            _numbers_below(part, collected)
        return tuple(collected)

    def render(self) -> str:
        factor_tokens = "、".join(self.factor_vocabulary[:40]) or "（无）"
        strategy_tokens = "、".join(self.strategy_vocabulary[:40]) or "（无）"
        return "\n".join(
            [
                "你要批评一个已经跑过回测的 A 股多因子策略节点，并决定下一步改哪一层。\n",
                "一、这条直觉原本想赚什么钱：\n" + self.section_intuition(),
                "\n二、当前因子集与每个因子的读数：\n" + self.section_factors(),
                "\n三、当前策略结构与回测指标：\n" + self.section_strategy() + "\n\n" + self.section_metrics(),
                "\n四、父节点与兄弟节点的同口径读数（含本次改动前后的差值）：\n" + self.section_benchmark(),
                "\n五、本分支已经试过的批评与改动：\n" + self.section_history(),
                "\n六、门槛结果（含当前 regime 跳过哪些条款）：\n" + self.section_gate(),
                "\n写因子框时可以点到的词（现有因子名、缓存字段名、因子算子）：\n" + factor_tokens,
                "\n写策略框时可以点到的词（策略算子名、信号与组合参数名）：\n" + strategy_tokens,
                (
                    "\n规则：\n"
                    "1. 两个意见框不能同时为空。只填因子框走因子改动，只填策略框走策略改动，两个都填走联合改动。\n"
                    "2. evidence 至少引用一个上面出现过的数字，写成「读数量 比较 阈值」的形式。\n"
                    "3. 因子框非空时必须点到上面某个现有因子名或某个算子/字段名。\n"
                    "4. 策略框非空时必须点到上面某个策略算子名或参数名。\n"
                    "5. 不要复述第五组里已经试过的建议；如果你认为那条建议仍然对，说明这次要改的是哪个具体读数。\n"
                    "6. 不要改直觉本身：直觉是这一轮最稀缺的输入，换掉它等于换掉比较对象。\n"
                ),
                (
                    "\n返回严格 JSON 对象，键为 diagnosis、evidence（字符串数组）、factor_directive"
                    "（字符串或 null）、strategy_directive（字符串或 null）、must_keep（字符串数组）、"
                    "success_criterion（字符串）、confidence（0 到 1 之间的小数）：\n"
                    '{"diagnosis": "组合换手 6.8 倍，超额主要来自一个月内的反转，交易成本吃掉了一半", '
                    '"evidence": ["turnover 6.8 > 4.0", "annualized_return 0.061 > 0.028"], '
                    '"factor_directive": "把反转窗口从 5 日拉长到 20 日，或加入换手惩罚", '
                    '"strategy_directive": null, "must_keep": ["行业中性"], '
                    '"success_criterion": "净超额提高且换手低于 4", "confidence": 0.72}'
                ),
            ]
        )


_SYSTEM = (
    "You are the critique component of an A-share quantitative research search. "
    "You read one measured node, say what failed, and decide whether the factor set "
    "or the strategy structure should move next. You never re-define the idea, never "
    "invent numbers that are not in the material, and never write code. Return strict JSON."
)


def parse_critique(response: str) -> Critique:
    """Parse one response into a critique, or raise.

    Raising on a malformed batch is deliberate: a partial parse would leave the
    expansion unable to tell "the model filled one box" from "the parser ate the
    other one".
    """

    text = (response or "").strip()
    if not text:
        raise CritiqueFormatError("empty critique response")
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CritiqueFormatError(f"critique response is not JSON: {exc.msg}") from exc
    if not isinstance(payload, Mapping):
        raise CritiqueFormatError("critique response is not a JSON object")
    for key in ("diagnosis", "success_criterion"):
        if not isinstance(payload.get(key), str):
            raise CritiqueFormatError(f"critique is missing the string field {key}")
    evidence = payload.get("evidence")
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        raise CritiqueFormatError("critique evidence must be a list of strings")
    must_keep = payload.get("must_keep")
    if must_keep is None:
        must_keep = []
    if not isinstance(must_keep, list) or not all(isinstance(item, str) for item in must_keep):
        raise CritiqueFormatError("critique must_keep must be a list of strings")
    directives: dict[str, str | None] = {}
    for key in ("factor_directive", "strategy_directive"):
        value = payload.get(key)
        if value is None:
            directives[key] = None
        elif isinstance(value, str):
            directives[key] = value.strip() or None
        else:
            raise CritiqueFormatError(f"critique {key} must be a string or null")
    confidence = payload.get("confidence", 0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise CritiqueFormatError("critique confidence must be a number")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise CritiqueFormatError("critique confidence must lie between 0 and 1")
    return Critique(
        diagnosis=str(payload["diagnosis"]).strip(),
        evidence=tuple(item.strip() for item in evidence),
        factor_directive=directives["factor_directive"],
        strategy_directive=directives["strategy_directive"],
        must_keep=tuple(item.strip() for item in must_keep),
        success_criterion=str(payload["success_criterion"]).strip(),
        confidence=confidence,
    )


def check(critique: Critique, inputs: CritiqueInputs) -> tuple[str, ...]:
    """Which contract rules this critique breaks.  Empty means it is usable."""

    issues: list[str] = []
    if not critique.wants_factor and not critique.wants_strategy:
        issues.append(VIOLATION_BOTH_BOXES_EMPTY)

    cited: list[float] = []
    for line in critique.evidence:
        for token in _NUMBER.findall(line or ""):
            try:
                cited.append(float(token))
            except ValueError:  # pragma: no cover - the regex only yields numbers
                continue
    available = inputs.numbers()
    # A node with no numbers at all -- nothing measured, no factor statistics, no
    # gate verdict -- cannot satisfy "cite a number from the input", so the rule
    # is waived rather than made unsatisfiable.  The other three still apply.
    if available and not any(_same_number(value, known) for value in cited for known in available):
        issues.append(VIOLATION_NO_INPUT_NUMBER)

    if critique.wants_factor and not _mentions(
        critique.factor_directive or "", inputs.factor_vocabulary
    ):
        issues.append(VIOLATION_FACTOR_OFF_VOCABULARY)

    if critique.wants_strategy and not _mentions(
        critique.strategy_directive or "", inputs.strategy_vocabulary
    ):
        issues.append(VIOLATION_STRATEGY_OFF_VOCABULARY)

    return tuple(issues)


# ---- the rule fallback -------------------------------------------------------


def _reading(metrics: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        value = metrics.get(name)
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            return number
    return None


def factor_side_reading(inputs: CritiqueInputs) -> tuple[float | None, float | None]:
    """The set's best RankIC and best ICIR; ``None`` where nothing was measured."""

    rank_ics: list[float] = []
    icirs: list[float] = []
    for stats in (inputs.factor_stats or {}).values():
        if not isinstance(stats, Mapping):
            continue
        for target, key in ((rank_ics, "rank_ic"), (icirs, "rank_icir")):
            value = stats.get(key)
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                target.append(number)
    return (
        max(rank_ics) if rank_ics else None,
        max(icirs) if icirs else None,
    )


def strategy_side_hits(inputs: CritiqueInputs) -> tuple[str, ...]:
    """Which strategy-side readings tripped, each with the value that tripped it.

    One definition, read by :func:`fallback_boxes` and by
    :func:`rule_fallback`'s ``reading_rule``: a second copy would drift, and the
    report would then claim a reason the box did not come from.
    """

    metrics = inputs.metrics or {}
    hits: list[str] = []
    turnover = _reading(metrics, "annual_turnover", "turnover")
    if turnover is not None and turnover > FALLBACK_ANNUAL_TURNOVER_CEILING:
        hits.append(f"annual_turnover {turnover:.4f} > {FALLBACK_ANNUAL_TURNOVER_CEILING}")
    drawdown = _reading(metrics, "max_drawdown")
    benchmark_drawdown = _reading(metrics, "benchmark_max_drawdown")
    if (
        drawdown is not None
        and benchmark_drawdown is not None
        and drawdown < benchmark_drawdown - FALLBACK_DRAWDOWN_GAP
    ):
        hits.append(f"max_drawdown {drawdown:.4f} 差于基准 {benchmark_drawdown:.4f} 超过 {FALLBACK_DRAWDOWN_GAP}")
    holdings = _reading(metrics, "avg_holdings")
    if holdings is not None and holdings < FALLBACK_MIN_HOLDINGS:
        hits.append(f"avg_holdings {holdings:.4f} < {FALLBACK_MIN_HOLDINGS}")
    return tuple(hits)


def fallback_boxes(inputs: CritiqueInputs) -> tuple[str, ...]:
    """Which boxes the three readings fill (plan 5.3, the thresholds at line 308).

    Factor box: the set's best RankIC is below 0.01, or its best ICIR is below
    0.2.  Strategy box: annual turnover above 6, a drawdown more than 10
    percentage points worse than the benchmark, or an average book below 5
    names.  Both trigger, both boxes are filled; neither triggers, the factor
    box is filled, because the signal is where a portfolio's return comes from.
    """

    boxes: list[str] = []
    rank_ic, icir = factor_side_reading(inputs)
    if (rank_ic is not None and rank_ic < FALLBACK_RANK_IC_FLOOR) or (
        icir is not None and icir < FALLBACK_RANK_ICIR_FLOOR
    ):
        boxes.append(BOX_FACTOR)

    if strategy_side_hits(inputs):
        boxes.append(BOX_STRATEGY)

    if not boxes:
        boxes.append(BOX_FACTOR)
    # Declaration order, no duplicates: the joint path is "both", not "strategy
    # twice".
    ordered = [box for box in BOXES if box in set(boxes)]
    return tuple(ordered)


def rule_fallback(inputs: CritiqueInputs, *, issues: Sequence[str] = ()) -> Critique:
    """A critique built only from the readings, for when the model's is unusable.

    The diagnosis names the reading that filled the box and quotes it, so the
    result passes the same contract the model was held to -- a fallback that
    could not satisfy `check` would push the problem one layer down.
    """

    boxes = fallback_boxes(inputs)
    metrics = inputs.metrics or {}
    rank_ic, icir = factor_side_reading(inputs)
    turnover = _reading(metrics, "annual_turnover", "turnover")
    drawdown = _reading(metrics, "max_drawdown")
    benchmark_drawdown = _reading(metrics, "benchmark_max_drawdown")
    holdings = _reading(metrics, "avg_holdings")

    evidence: list[str] = []
    if rank_ic is not None:
        evidence.append(f"rank_ic {rank_ic:.4f} vs 下限 {FALLBACK_RANK_IC_FLOOR}")
    if icir is not None:
        evidence.append(f"rank_icir {icir:.4f} vs 下限 {FALLBACK_RANK_ICIR_FLOOR}")
    if turnover is not None:
        evidence.append(f"annual_turnover {turnover:.4f} vs 上限 {FALLBACK_ANNUAL_TURNOVER_CEILING}")
    if drawdown is not None and benchmark_drawdown is not None:
        evidence.append(f"max_drawdown {drawdown:.4f} vs 基准 {benchmark_drawdown:.4f}")
    if holdings is not None:
        evidence.append(f"avg_holdings {holdings:.4f} vs 下限 {FALLBACK_MIN_HOLDINGS}")
    if not evidence:
        # Nothing was measured.  The citation is the absence itself, and the
        # only number there is the empty-sample count.
        evidence.append("metrics 0 项可读，回测没有产出指标")

    names = "、".join(inputs.factor_names) or "（空因子集）"
    factor_directive: str | None = None
    strategy_directive: str | None = None
    if BOX_FACTOR in boxes:
        factor_directive = (
            f"重写因子集 {names} 的表达式或方向：该组最好的因子读数仍在门槛之下"
        )
    hits = strategy_side_hits(inputs)
    if BOX_STRATEGY in boxes:
        touches: list[str] = []
        if holdings is not None and holdings < FALLBACK_MIN_HOLDINGS:
            touches.append("top_n")
        if turnover is not None and turnover > FALLBACK_ANNUAL_TURNOVER_CEILING:
            touches.append("HoldingBuffer")
        if (
            drawdown is not None
            and benchmark_drawdown is not None
            and drawdown < benchmark_drawdown - FALLBACK_DRAWDOWN_GAP
        ):
            touches.append("SingleNameCap")
        if not touches:
            touches.append("top_n")
        strategy_directive = "调整持仓与调仓结构：" + "、".join(touches) + " 这组参数是读数指出的方向"

    # Which aggregation produced the boxes, in words.  The report reads this
    # field; without it "the factor box was not filled" and "the factor box was
    # filled by default" would look identical after the fact.
    readings: list[str] = []
    if rank_ic is not None:
        readings.append(f"rank_ic {rank_ic:.4f}")
    if icir is not None:
        readings.append(f"rank_icir {icir:.4f}")
    if readings:
        factor_note = (
            "因子侧取组内最好成员（" + "、".join(readings) + f"），门槛 "
            f"{FALLBACK_RANK_IC_FLOOR} / {FALLBACK_RANK_ICIR_FLOOR}；一个因子够强就不把节点推回因子层"
        )
    else:
        factor_note = "因子侧没有可用读数，按默认规则填因子框"
    strategy_note = ("策略侧触发：" + "、".join(hits)) if hits else "策略侧三项读数都没有触发"
    reading_rule = factor_note + "；" + strategy_note

    diagnosis = "规则兜底：" + "；".join(evidence)
    return Critique(
        diagnosis=diagnosis,
        evidence=tuple(evidence),
        factor_directive=factor_directive,
        strategy_directive=strategy_directive,
        must_keep=(),
        success_criterion="下一次回测里上面引用的读数应当越过对应门槛",
        confidence=0.0,
        source="rule_fallback",
        issues=tuple(issues),
        reading_rule=reading_rule,
    )


# ---- the agent ---------------------------------------------------------------


class CritiqueAgent:
    """Ask for a critique, check it, retry once, then fall back to the rules.

    The retry repeats the contract violations verbatim: a model that filled
    neither box or quoted a number the node does not have needs to be told which
    rule it broke, and that is cheaper than a second guess.
    """

    def __init__(
        self,
        *,
        backend: Any,
        temperature: float = CRITIQUE_TEMPERATURE,
        retries: int = CRITIQUE_RETRIES,
    ) -> None:
        from rdagent.scenarios.gf_quant.strategy.search.intuition import _ClientAdapter

        self.client = _ClientAdapter(backend)
        self.temperature = float(temperature)
        self.retries = int(retries)

    def critique(self, inputs: CritiqueInputs) -> Critique:
        prompt = inputs.render()
        issues: tuple[str, ...] = ()
        for attempt in range(1 + self.retries):
            try:
                response = self.client.create(
                    user_prompt=prompt,
                    system_prompt=_SYSTEM,
                    temperature=self.temperature,
                )
                parsed = parse_critique(response)
            except Exception as error:  # noqa: BLE001 - a bad response is a retry, not a crash
                # Accumulated rather than replaced: the report has to be able to
                # say every reason this run fell back, not only the last one.
                issues = (*issues, f"{type(error).__name__}: {error}")
                prompt = self._retry_prompt(inputs, issues)
                continue
            found = check(parsed, inputs)
            if not found:
                return parsed
            issues = (*issues, *found)
            prompt = self._retry_prompt(inputs, found)
        return rule_fallback(inputs, issues=issues)

    @staticmethod
    def _retry_prompt(inputs: CritiqueInputs, issues: Sequence[str]) -> str:
        return "\n".join(
            [
                inputs.render(),
                "\n上一版不合格，问题如下，请逐条修正后重新输出同一个 JSON 对象：",
                "\n".join(f"- {issue}" for issue in issues),
                (
                    "\n不合格的含义：两个意见框同时为空、evidence 里没有一个数字来自上面的材料、"
                    "因子框没有点到现有因子名或算子/字段名、策略框没有点到策略算子名或参数名。"
                ),
            ]
        )
