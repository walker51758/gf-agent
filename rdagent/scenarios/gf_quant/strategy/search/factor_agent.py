"""The factor agent: one intuition in, one complete factor set out.

This is the second link of the root chain (intuition -> novelty -> factor ->
strategy).  It replaces nothing: :class:`~rdagent.scenarios.gf_quant.mining.RDAGentDSLProposer`
still owns the prompt shape and the transport, and the acceptance chain still
gates what comes back.  What is new is *what the agent is asked for* and *what it
is checked against before a credit is spent*.

**The prompt carries the executor's field vocabulary, filtered by the cache.**
:mod:`field_catalog` answers "what may an expression name in this run", and the
prompt is rendered from that answer.  A field the cache cannot serve is not
offered, so a proposal that comes back is at least addressable.

**Data validation only.**  A candidate is screened for three things before it
reaches the acceptance service: the expression parses under the worker's own
``SafeExpression``, every field it names is one this run may use, and the
evaluation actually produced a number.  Nothing here looks at Rank_IC.  RankIC
and ICIR are computed by the evaluator and written onto the node, and they take
no part in the decision -- plan 5.1: 「因子只做数据校验；RankIC/ICIR 计算并写入节点，
不参与筛选」.  A factor with a real cross-section and a RankIC of 0.001 is data
available, and that is the only claim the status makes.

**One to six factors per intuition.**  A root is one intuition, not one factor:
the agent is asked for the whole set that expresses the mechanism, may choose a
single factor when the mechanism is one effect, and is bounded above by the
search's own ``MAX_FACTORS``.  The lower bound is one because a zero-factor
configuration has no signal to compute.

**No padding, no substitution.**  If the agent returns two usable factors for a
root, the root carries two.  If it returns none, the root has no factor set and
the caller records why -- it does not borrow a factor from another root or fall
back to a declared panel.  The declared panels are still what a node is
*evaluated* on when it carries a declared name; that path is
:class:`DeclaredFactorFeeder`, and it is labelled as such in the proposal's
provenance so the report can tell an agent factor from a declared one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.gf_quant.conf import FACTOR_PROPOSAL_LOGGER_TAG
from rdagent.scenarios.gf_quant.developer.coder import describe_operators
from rdagent.scenarios.gf_quant.strategy.search.path_history import render_path_history
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import (
    FieldCatalog,
    render_prompt_block,
)

# A root's factor set is bounded by the search's own ceiling.  Imported rather
# than repeated so the two cannot drift; the circular import is avoided by
# reading it lazily inside :func:`factor_bounds`.
MAX_FACTORS_PER_ROOT = 6
MIN_FACTORS_PER_ROOT = 1

#: An identifier that is not followed by ``(`` -- a field reference rather than
#: an operator call.  The lookahead is evaluated at the position *after* the
#: token, so it has to tolerate the whitespace an expression may carry between a
#: field and something else; ``\s*(?!\()`` consumes the whitespace and then
#: asserts, which is the order that makes ``ts_mean( amount , 20)`` report
#: ``amount`` as a field and ``ts_mean`` as an operator.
_IDENTIFIER = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*(?!\()")

#: Evaluation temperature for factor proposals (plan 4.4, the 因子 row: 1.2).
#: It is passed explicitly on every call.  The logger tag below is still used,
#: because the tag is what maps this caller onto the factor-proposal *model*;
#: the tag's own entry also carries a temperature (``conf.py`` sets 2.0), and an
#: explicit argument is what decides the number the model actually sees.
FACTOR_TEMPERATURE = 1.2

#: Rewrites allowed after data validation refuses a factor (plan 5.1 step 4:
#: 「带着原因重写该因子；仍不可用的，从这个因子集里剔除」).  One, and not a loop:
#: the retry budget has to be a number somebody can read off the plan.
FACTOR_REPAIR_ATTEMPTS = 1


@dataclass(frozen=True)
class FactorDraft:
    """One proposed factor, before the acceptance chain sees it."""

    name: str
    family: str
    expression: str
    hypothesis: str = ""
    intuition_id: str = ""

    def as_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "expression": self.expression,
            "hypothesis": self.hypothesis,
            "intuition_id": self.intuition_id,
        }


@dataclass(frozen=True)
class FactorVerdict:
    """What data validation decided about one draft, and why.

    ``status`` is one of the three below and nothing else.  ``available`` is the
    only passing value, and it means *the factor computes on this cache*; it is
    not a statement about whether the factor predicts returns.
    """

    draft: FactorDraft
    status: str
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict)
    #: The *factor gate's* verdict, carried for the report and for nothing else.
    #: ``status`` above is this middleware's own reading of data availability;
    #: this pair is what the acceptance service said about the factor's returns.
    #: No branch may read it: the search screens on data completeness only, and a
    #: gate that fed selection would turn "the factor computes" into "the factor
    #: passed a return threshold" (plan 5.3 keeps those apart).
    gate_status: str = ""
    gate_failures: tuple[str, ...] = ()
    #: The clauses the factor gate did *not* judge for this draft, in the gate's
    #: own names.  This is the regime's trace: ``gate_policy`` switches eight
    #: calibrated requirements off for the current window, and the acceptance
    #: service moves each suppressed verdict into ``skipped_gates`` instead of
    #: letting it disappear.  Carried for the same reason as the pair above -- the
    #: report and the critique have to be able to say "this was measured and set
    #: aside" -- and read by no branch of the search.
    gate_skipped: tuple[str, ...] = ()

    AVAILABLE = "data_available"
    UNPARSEABLE = "expression_unparseable"
    FIELD_UNAVAILABLE = "field_not_in_cache"
    NOT_REGISTERED = "not_registered"
    NOT_EVALUATED = "evaluation_failed"

    @property
    def available(self) -> bool:
        return self.status == self.AVAILABLE

    def as_payload(self) -> dict[str, Any]:
        return {
            "name": self.draft.name,
            "expression": self.draft.expression,
            "family": self.draft.family,
            "status": self.status,
            "reason": self.reason,
            "data_available": self.available,
            "rank_ic": _metric(self.metrics, "Rank_IC", "rank_ic"),
            "rank_icir": _metric(self.metrics, "Rank_ICIR", "rank_icir"),
            # Both are produced by the factor evaluation (the worker's
            # ``metrics_from_daily``) and both are what a critique needs to tell
            # "this factor does not predict" from "this factor predicts on a
            # fifth of the universe" or "it predicts but rebuilds itself every
            # three days".  They used to stop at this method.
            "coverage": _metric(self.metrics, "coverage", "Coverage"),
            "turnover": _metric(self.metrics, "turnover", "Turnover"),
            # Informational: what the factor gate decided.  Nothing downstream
            # screens on it; see the field comment on the dataclass.
            "gate_status": self.gate_status,
            "gate_failures": list(self.gate_failures),
            "gate_skipped": list(self.gate_skipped),
        }


def _metric(metrics: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        value = metrics.get(name)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if number == number else None  # NaN is not a reading
    return None


def fields_in(expression: str) -> tuple[str, ...]:
    """Every identifier an expression references, sorted and de-duplicated.

    A name immediately followed by ``(`` is an operator, not a field.  This is a
    vocabulary check, not a parse: the parse is the worker's ``SafeExpression``,
    which the evaluation path already runs.  Doing the cheap check first lets a
    draft that names an absent field be rejected with *that* reason rather than
    with the evaluator's missing-file error four layers down.
    """

    names = set()
    for match in _IDENTIFIER.finditer(expression or ""):
        token = match.group(1)
        if token in {"and", "or", "not", "if", "else", "True", "False", "None"}:
            continue
        names.add(token)
    return tuple(sorted(names))


def unavailable_fields(expression: str, catalog: FieldCatalog) -> tuple[str, ...]:
    """The fields this expression names that this run cannot serve."""

    return tuple(name for name in fields_in(expression) if not catalog.allows(name))


def factor_bounds(max_factors: int | None = None) -> tuple[int, int]:
    """``(lower, upper)`` on a root's factor count, upper clamped to the tree's."""

    from rdagent.scenarios.gf_quant.strategy.search.tree import MAX_FACTORS

    ceiling = MAX_FACTORS if max_factors is None else min(int(max_factors), MAX_FACTORS)
    return MIN_FACTORS_PER_ROOT, ceiling


# ---- the prompt -------------------------------------------------------------


_SYSTEM = (
    "You are the factor-expression component of an A-share quantitative research agent. "
    "You turn one economic intuition into the smallest set of testable factor expressions "
    "that expresses it. You never write Python code, never write a backtest, and never "
    "claim a factor works. Return strict JSON."
)


def _read(source: Any, name: str, default: str = "") -> str:
    """One intuition field, from an object or from its ``as_payload()`` mapping.

    The two call sites differ: the root round hands over a ``dict``
    (``_intuition_payload``), an expansion over ``node.intuition``, which is also
    a mapping.  ``getattr`` on a mapping answers the default for every field,
    which is how a prompt can quote an intuition it never received; reading both
    shapes keeps the block the same whichever way the caller arrived.
    """

    value = source.get(name, default) if isinstance(source, Mapping) else getattr(source, name, default)
    if isinstance(value, (list, tuple)):
        return "/".join(str(item) for item in value)
    return "" if value is None else str(value)


def _universe_line(intuition: Any) -> str:
    """The intuition's own universe, labelled as the scope it was written for.

    Every candidate in a run is scored on the run's universe, so this field never
    reaches the execution path.  It is quoted to the factor agent because "this
    effect shows up in large caps" is part of the economics -- it says which names
    the expression is meant to describe -- and the label says so, so the agent
    does not read it as a knob it can move or as a filter it should build in.
    """

    universe = _read(intuition, "universe")
    if not universe:
        return ""
    return f"设想股票池：{universe}（这条直觉设想的范围；实际执行统一用 run 级股票池，不是可调参数）\n"


def _intuition_block(intuition: Any) -> str:
    """The intuition, quoted whole: the mechanism is what the factors express."""

    return (
        f"标题：{_read(intuition, 'title')}\n"
        f"论点：{_read(intuition, 'thesis')}\n"
        f"机制：{_read(intuition, 'mechanism')}\n"
        f"机制标签：{_read(intuition, 'mechanism_tags')}\n"
        f"信号来源：{_read(intuition, 'signal_source')}\n"
        f"预期修正期：{_read(intuition, 'signal_horizon_days')} 个交易日\n"
        f"预期方向：{_read(intuition, 'direction')}\n"
        f"{_universe_line(intuition)}"
        f"反证条件：{_read(intuition, 'failure_mode')}\n"
    )


def _expression_rules(catalog: FieldCatalog) -> tuple[str, str, str]:
    """The three blocks every factor prompt has to carry: fields, operators, grammar."""

    return (
        "本机缓存实际可用的字段（只能引用这些，写别的字段整条会失败）：\n" + render_prompt_block(catalog),
        "安全算子，每行一组：\n" + describe_operators(),
        (
            "表达式语法：只允许上面这些算子、字段名、数值字面量与 + - * / ** 和括号。"
            "窗口与滞后必须是正整数常量，winsorize 的分位必须是 (0, 0.5) 内的常量。"
            "财务字段按公告日对齐，是时点数据；季度口径的算子必须直接接收原始财务字段，"
            "按报告期对齐，不要用交易日滞后去仿造同比环比。\n"
        ),
    )


def factor_prompt(
    *,
    intuition: Any,
    catalog: FieldCatalog,
    count_max: int = MAX_FACTORS_PER_ROOT,
    feedback: str = "",
    existing: Sequence[str] = (),
    path_history: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The prompt for one intuition's factor set.

    The intuition is quoted whole -- mechanism, signal source, horizon, direction
    and failure mode -- because the mechanism is what the factors have to
    express; quoting only the title would let the agent optimize the wording.

    ``path_history`` is the branch's measured history, in the same block the
    strategy agent and the critic are given.
    """

    # ``_read``, not ``getattr``: a root round hands this function a mapping
    # (``_intuition_payload``) and getattr on a mapping answers the default for
    # every field, which is how this prompt was once sent with the whole
    # intuition blank and the model -- correctly -- answered ``{"factors": []}``.
    tags = _read(intuition, "mechanism_tags")
    parts = [
        "把下面这一条 A 股经济直觉实现成因子表达式集合。\n",
        f"标题：{_read(intuition, 'title')}\n"
        f"论点：{_read(intuition, 'thesis')}\n"
        f"机制：{_read(intuition, 'mechanism')}\n"
        f"机制标签：{tags}\n"
        f"信号来源：{_read(intuition, 'signal_source')}\n"
        f"预期修正期：{_read(intuition, 'signal_horizon_days')} 个交易日\n"
        f"预期方向：{_read(intuition, 'direction')}\n"
        # The intended universe travels with the intuition and is labelled: a
        # factor prompt that hid it would lose the sentence that says which names
        # the effect is supposed to describe, and one that printed it unlabelled
        # would let the agent believe it can choose a universe (plan 4.5 keeps it
        # at run level).
        f"{_universe_line(intuition)}"
        f"反证条件：{_read(intuition, 'failure_mode')}\n",
        render_path_history(path_history),
        *_expression_rules(catalog),
        (
            f"要求：\n"
            f"1. 给出 1 到 {count_max} 个因子，覆盖这条直觉的完整表达；"
            "如果这条直觉本身只对应一个效应，就给 1 个，不要为了凑数拆分。\n"
            "2. 每个因子的表达式必须只用到上面列出的字段。\n"
            "3. 方向由前面的符号决定：如果你预期该指标越高未来收益越高，就写正值形式。\n"
            "4. hypothesis 用一句话说明这个表达式捕捉了直觉里的哪一部分。\n"
            "5. 不要写回测参数、不要写持有期、不要写成本。\n"
        ),
    ]
    if existing:
        parts.append("这些表达式已经被占用，不要重复：" + "；".join(existing[:12]) + "\n")
    if feedback:
        parts.append(f"上一版存在以下问题，请修正：\n{feedback}\n")
    parts.append(
        "\n返回 JSON 对象，键为 factors，每个元素包含 name、family（price_volume 或 fundamental）、"
        "expression、hypothesis：\n"
        '{"factors": [{"name": "inventory_turnover_gap", "family": "fundamental", '
        '"expression": "YOY(income__revenue) - YOY(income__cost_of_goods_sold)", '
        '"hypothesis": "营收增速快于成本增速时毛利率扩张"}]}'
    )
    return "\n".join(parts)


def parse_factors(response: str, *, intuition_id: str = "") -> tuple[FactorDraft, ...]:
    """Parse the agent's JSON into drafts, or raise.

    Raising on a malformed batch is deliberate, as in the intuition layer: a
    partial parse would leave the report unable to say whether the model offered
    three factors or the parser ate one.
    """

    from rdagent.scenarios.gf_quant.strategy.search.intuition import IntuitionFormatError

    text = (response or "").strip()
    if not text:
        raise IntuitionFormatError("empty factor response")
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IntuitionFormatError(f"factor response is not JSON: {exc.msg}") from exc
    if isinstance(payload, Mapping):
        entries = None
        for key in ("factors", "candidates", "items"):
            if isinstance(payload.get(key), list):
                entries = payload[key]
                break
        if entries is None:
            raise IntuitionFormatError("factor response is an object without a factors array")
    elif isinstance(payload, list):
        entries = payload
    else:
        raise IntuitionFormatError("factor response is neither an object nor an array")
    return _drafts_from_entries(entries, intuition_id=intuition_id)


def _drafts_from_entries(entries: Any, *, intuition_id: str = "") -> tuple[FactorDraft, ...]:
    """One factor set's worth of drafts, or raise on the first malformed entry."""

    from rdagent.scenarios.gf_quant.strategy.search.intuition import IntuitionFormatError

    if not isinstance(entries, list):
        raise IntuitionFormatError("a factor set must be a JSON array")
    drafts: list[FactorDraft] = []
    for index, item in enumerate(entries):
        if not isinstance(item, Mapping):
            raise IntuitionFormatError(f"factor #{index} is not a JSON object")
        for key in ("name", "expression"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise IntuitionFormatError(f"factor #{index} is missing {key}")
        family = str(item.get("family") or "").strip() or "price_volume"
        if family not in ("price_volume", "fundamental"):
            raise IntuitionFormatError(f"factor #{index} has family {family!r}")
        drafts.append(
            FactorDraft(
                name=str(item["name"]).strip(),
                family=family,
                expression=str(item["expression"]).strip(),
                hypothesis=str(item.get("hypothesis") or "").strip(),
                intuition_id=intuition_id,
            )
        )
    if not drafts:
        raise IntuitionFormatError("factor response contains no factors")
    return tuple(drafts)


class FactorAgent:
    """Asks one intuition for a factor set, plus one repair pass when it is refused.

    The retry budget is the plan's (4.4 and 5.1 step 4), not this module's:

    * a *structure* failure -- the response is not the ``factors`` shape -- is not
      retried.  Nothing in the plan grants a second call for it, and retrying
      would cost a model call without a rule saying how many.
    * a *data-validation* failure is repaired once: :meth:`repair` carries the
      refused factors and their reasons back to the model, and the caller screens
      the replacements again.  Whatever still does not compute is dropped from
      the set (``FACTOR_REPAIR_ATTEMPTS`` is 1 and is not a loop).
    """

    def __init__(
        self,
        *,
        backend: Any,
        catalog: FieldCatalog,
        count_max: int = MAX_FACTORS_PER_ROOT,
        temperature: float = FACTOR_TEMPERATURE,
    ) -> None:
        self.backend = backend
        self.catalog = catalog
        self.count_max = int(count_max)
        self.temperature = float(temperature)

    def _create(self, *, user_prompt: str, system_prompt: str) -> str:
        from rdagent.scenarios.gf_quant.strategy.search.intuition import _ClientAdapter

        adapter = _ClientAdapter(self.backend)
        return adapter.create(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self.temperature,
        )

    def propose(
        self,
        intuition: Any,
        *,
        feedback: str = "",
        existing: Sequence[str] = (),
        path_history: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[FactorDraft, ...]:
        """The factor set for one intuition; empty when the call or parse fails."""

        prompt = factor_prompt(
            intuition=intuition,
            catalog=self.catalog,
            count_max=self.count_max,
            feedback=feedback,
            existing=existing,
            path_history=path_history,
        )
        # Same reader as the prompt block: the caller passes a mapping, and the
        # tag on every draft is how the report pairs a factor with its intuition.
        intuition_id = _read(intuition, "intuition_id")
        try:
            # The tag still selects the factor-proposal *model*; the temperature
            # is passed by ``_create`` so the number is the plan's 1.2 rather than
            # whatever the tag's ``chat_model_map`` entry carries.
            with logger.tag(FACTOR_PROPOSAL_LOGGER_TAG):
                response = self._create(user_prompt=prompt, system_prompt=_SYSTEM)
            return parse_factors(response, intuition_id=intuition_id)
        except Exception:  # noqa: BLE001 - a failed call is a root without factors
            return ()

    def repair(
        self,
        intuition: Any,
        *,
        failures: Sequence[FactorVerdict],
        keep: Sequence[FactorDraft] = (),
        path_history: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[FactorDraft, ...]:
        """One rewrite of the factors data validation refused (plan 5.1 step 4).

        One call and no loop.  The refused names, their expressions and the
        reason each was refused travel into the prompt; the factors that already
        passed are named as untouchable so the model cannot trade a working
        factor for a fresh one.  A failed call or an unparseable answer returns
        ``()``, and the caller's rule is the same in that case as when a
        replacement still does not compute: drop what is left of the refused
        factors and keep the rest of the set.
        """

        if not failures:
            return ()
        prompt = factor_repair_prompt(
            intuition=intuition,
            catalog=self.catalog,
            failures=failures,
            keep=keep,
            path_history=path_history,
        )
        intuition_id = str(_read(intuition, "intuition_id"))
        try:
            with logger.tag(FACTOR_PROPOSAL_LOGGER_TAG):
                response = self._create(user_prompt=prompt, system_prompt=_SYSTEM)
            return parse_factors(response, intuition_id=intuition_id)
        except Exception:  # noqa: BLE001 - a failed repair means the factor is dropped
            return ()


    # ---- several complete sets in one call (plan 5.4) -----------------------

    def propose_sets(
        self,
        intuition: Any,
        *,
        count: int,
        feedback: str = "",
        existing: Sequence[str] = (),
        avoid: Sequence[str] = (),
        factor_directive: str = "",
        earlier_recommendations: Sequence[str] = (),
        must_keep: Sequence[str] = (),
        path_history: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[tuple[FactorDraft, ...], ...]:
        """``count`` alternative *complete* factor sets for one intuition.

        Plan 5.4 asks the factor agent for two to four complete sets per factor
        expansion, not for two to four loose factors: each candidate the search
        materialises has to be a whole factor set it can backtest on its own.
        One call, one JSON object, ``count`` sets inside it -- k separate calls
        would pay the prompt cost k times and would let the model drift between
        them without any record of why.

        ``factor_directive`` is the critique that has just been written, and it
        arrives as a positive requirement: this is what the next set is meant to
        do.  ``earlier_recommendations`` is the history of previous directives,
        offered as context.  A directive being present in that history says
        nothing about whether it was tried or whether it failed, so the prompt
        does not describe it that way.

        ``must_keep`` is the same critique's list of things it says have to stay,
        quoted as written.  It travels beside the directive rather than inside it
        because the directive string is what the event and the history record; a
        constraint list appended to it would be reported as part of the request.
        The prompt presents it as advisory context: nothing in this pipeline reads
        it back or checks that the next set kept it.  A critique that filled only
        this list still sends it, which is why the block is not gated on the
        directive being present.

        Failures are not softened: a call that raises or a response that is not
        the ``sets`` shape returns nothing, and the expansion records the refusal.
        Returning the old single-set shape here would hide that the model ignored
        the instruction.
        """

        if int(count) <= 0:
            return ()
        prompt = factor_sets_prompt(
            intuition=intuition,
            catalog=self.catalog,
            count=int(count),
            count_max=self.count_max,
            feedback=feedback,
            existing=existing,
            avoid=avoid,
            factor_directive=factor_directive,
            earlier_recommendations=earlier_recommendations,
            must_keep=must_keep,
            path_history=path_history,
        )
        intuition_id = _read(intuition, "intuition_id")
        try:
            with logger.tag(FACTOR_PROPOSAL_LOGGER_TAG):
                response = self._create(user_prompt=prompt, system_prompt=_SYSTEM)
            return parse_factor_sets(response, intuition_id=intuition_id)
        except Exception:  # noqa: BLE001 - a failed call is an expansion with no candidates
            return ()


def factor_sets_prompt(
    *,
    intuition: Any,
    catalog: FieldCatalog,
    count: int,
    count_max: int = MAX_FACTORS_PER_ROOT,
    feedback: str = "",
    existing: Sequence[str] = (),
    avoid: Sequence[str] = (),
    factor_directive: str = "",
    earlier_recommendations: Sequence[str] = (),
    must_keep: Sequence[str] = (),
    path_history: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The prompt for ``count`` alternative complete factor sets.

    It keeps the single-set prompt's constraints -- the cache's vocabulary, the
    safe operators, the expression grammar -- and adds the one thing that makes
    the sets comparable: each has to stand on its own as an implementation of the
    intuition, so the search can backtest them against the same window.

    ``factor_directive`` is rendered as the requirement of this round, not as a
    prohibition: a critique states what the next set should do.  ``avoid`` is kept
    for callers that still name it and is read as one more earlier
    recommendation, because a directive written in an earlier round has not
    necessarily been tried, and describing it as tried-and-failed would assert an
    outcome the record does not hold.

    ``must_keep`` is quoted verbatim and labelled as advisory.  It is rendered in
    the same place as the directive and independently of it: a critique that wrote
    only the keep-list still has something this call should know, and a reader of
    the prompt must not mistake the promise of a check that does not exist.
    """

    # Same reader as :func:`factor_prompt`, for the same reason: an expansion
    # hands over a mapping too, and this prompt's block is what the model has to
    # read the mechanism off.
    tags = _read(intuition, "mechanism_tags")
    parts = [
        "把下面这一条 A 股经济直觉实现成若干套**互相独立的完整因子集**。\n",
        f"标题：{_read(intuition, 'title')}\n"
        f"论点：{_read(intuition, 'thesis')}\n"
        f"机制：{_read(intuition, 'mechanism')}\n"
        f"机制标签：{tags}\n"
        f"信号来源：{_read(intuition, 'signal_source')}\n"
        f"预期修正期：{_read(intuition, 'signal_horizon_days')} 个交易日\n"
        f"预期方向：{_read(intuition, 'direction')}\n"
        f"反证条件：{_read(intuition, 'failure_mode')}\n",
        render_path_history(path_history),
        *_expression_rules(catalog),
        (
            f"要求：\n"
            f"1. 给出 {count} 套方案，每套是一个完整因子集，含 1 到 {count_max} 个因子。\n"
            "2. 每套方案都能独立表达这条直觉：不要把它们写成「前三套各拆一半、第四套才完整」。\n"
            f"3. 各套之间必须有实质差别（窗口、口径、字段或构造方式不同），不要只改名字或常量。\n"
            "4. 每个因子的表达式必须只用到上面列出的字段。\n"
            "5. 方向由前面的符号决定：如果你预期该指标越高未来收益越高，就写正值形式。\n"
            "6. hypothesis 用一句话说明这个表达式捕捉了直觉里的哪一部分。\n"
            "7. 不要写回测参数、不要写持有期、不要写成本。\n"
            # Allowed by the reviewer: an explanation inside an existing field,
            # not a new response key.  Without it a requested change the fields
            # cannot express is answered by inventing a field or by silence.
            "8. 如果某个修改方向在现有字段下确实做不到，在 hypothesis 里直接说明做不到的原因，不要编造字段。\n"
        ),
    ]
    if factor_directive:
        parts.append(
            "本轮批评给出的修改方向（这是本轮要实现的要求，照这个方向改）：\n"
            f"{factor_directive}\n"
        )
    # The keep-list is advisory.  Nothing downstream reads a factor expression
    # against it, so the wording must not promise that writing it here is enough;
    # and the block stands on its own because a critique can fill only this box.
    keeps = [str(item).strip() for item in must_keep if str(item).strip()]
    if keeps:
        parts.append(
            "本轮批评点名了必须保住的部分（批评原文照抄，属于参考信息；"
            "这条流程不会自动检查有没有保住，也不会因为它写在这里就算数）：\n"
            + "".join(f"- {item}\n" for item in keeps)
        )
    if existing:
        parts.append("当前节点已有的因子，不要原样重复：" + "；".join(existing[:12]) + "\n")
    # ``earlier_recommendations or avoid``: the two names mean the same thing
    # here.  Neither says the suggestion was measured, so neither is described as
    # a failed attempt -- that claim belongs to a branch-history record this
    # pipeline does not keep yet.
    earlier = [str(item) for item in (earlier_recommendations or avoid) if str(item).strip()]
    if earlier:
        parts.append(
            "更早的修改建议（只是历史记录，不代表已经试过，也不代表失败；"
            "如果它仍然适用于上面的读数，可以继续采用。"
            "如果同一条建议同时出现在这里和上面的本轮修改方向里，以本轮那条为准）："
            + "；".join(earlier[:8])
            + "\n"
        )
    if feedback:
        parts.append(f"上一版存在以下问题，请修正：\n{feedback}\n")
    parts.append(
        "\n返回 JSON 对象，键为 sets，每个元素含 label（一句话说明这套方案走的是哪条路子）"
        "与 factors（数组，元素含 name、family（price_volume 或 fundamental）、expression、hypothesis）：\n"
        '{"sets": [{"label": "20 日存货周转差", "factors": [{"name": "inventory_turnover_gap_20d", '
        '"family": "fundamental", "expression": "YOY(income__revenue) - YOY(income__cost_of_goods_sold)", '
        '"hypothesis": "营收增速快于成本增速时毛利率扩张"}]}]}'
    )
    return "\n".join(parts)


def factor_repair_prompt(
    *,
    intuition: Any,
    catalog: FieldCatalog,
    failures: Sequence[FactorVerdict],
    keep: Sequence[FactorDraft] = (),
    path_history: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The prompt for the one rewrite plan 5.1 step 4 allows.

    It differs from :func:`factor_prompt` in what it asks for: not a fresh
    complete set, but replacements for the named factors, each carrying the
    reason its predecessor was refused.  Asking for a whole set again would let
    the model quietly drop a factor that was fine and hand back a different
    factor set, which is the substitution the plan forbids -- the intuition is
    kept and only the implementation is repaired.
    """

    listed = "\n".join(
        f"- {verdict.draft.name}（{verdict.draft.family}）：{verdict.draft.expression}\n"
        f"  失败原因（{verdict.status}）：{verdict.reason}"
        for verdict in failures
    )
    usable = "、".join(draft.name for draft in keep) or "（无）"
    parts = [
        "下面这些因子没有通过数据校验，请只重写它们，其余因子保持不动。\n",
        _intuition_block(intuition),
        render_path_history(path_history),
        *_expression_rules(catalog),
        "没通过校验的因子：\n" + listed + "\n",
        f"已经通过校验、不要出现在答案里的因子：{usable}\n",
        (
            f"要求：\n"
            f"1. 只返回上面列出的那 {len(failures)} 个因子的替代表达式，不要整套重写。\n"
            f"2. 每个替代因子仍然表达同一条直觉的同一部分；名字可以沿用，也可以换成更准确的名字。\n"
            f"3. 表达式只能引用上面列出的字段；导致上次失败的那个字段或那个算子必须换掉。\n"
            f"4. 一个因子最多给一个替代；不要为了凑数加不相关的因子。\n"
            f"5. 如果这条直觉在现有字段下确实无法实现，返回空的 factors 数组，不要编造字段。\n"
        ),
        "返回 JSON 对象，键为 factors，每个元素包含 name、family（price_volume 或 fundamental）、"
        "expression、hypothesis：\n"
        '{"factors": [{"name": "inventory_turnover_gap", "family": "fundamental", '
        '"expression": "YOY(income__revenue) - YOY(income__cost_of_goods_sold)", '
        '"hypothesis": "营收增速快于成本增速时毛利率扩张"}]}'
    ]
    return "\n".join(parts)


def parse_factor_sets(response: str, *, intuition_id: str = "") -> tuple[tuple[FactorDraft, ...], ...]:
    """Parse ``{"sets": [...]}`` into one tuple of drafts per set, or raise.

    A response in the single-set shape (``{"factors": [...]}``) is read as *one*
    complete set rather than refused.  The alternative -- refusing it -- would make
    a model that ignored the ``sets`` instruction produce nothing on every
    expansion, and "the model answered with one plan where three were asked for"
    is already visible in the proposal tally as ``offered < k``.  What is not
    tolerated is a response that carries neither shape: that is a malformed answer
    and it raises.
    """

    from rdagent.scenarios.gf_quant.strategy.search.intuition import IntuitionFormatError

    text = (response or "").strip()
    if not text:
        raise IntuitionFormatError("empty factor-sets response")
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IntuitionFormatError(f"factor-sets response is not JSON: {exc.msg}") from exc
    if isinstance(payload, Mapping) and isinstance(payload.get("sets"), list):
        entries = payload["sets"]
    elif isinstance(payload, Mapping) and isinstance(payload.get("factors"), list):
        entries = [{"factors": payload["factors"]}]
    elif isinstance(payload, list):
        entries = [{"factors": payload}]
    else:
        raise IntuitionFormatError("factor-sets response must carry a sets array")
    sets: list[tuple[FactorDraft, ...]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise IntuitionFormatError(f"factor set #{index} is not a JSON object")
        sets.append(_drafts_from_entries(entry.get("factors"), intuition_id=intuition_id))
    if not sets:
        raise IntuitionFormatError("factor-sets response contains no sets")
    return tuple(sets)


# ---- data validation, and the RankIC passthrough ----------------------------


class DataValidationMiddleware:
    """Screen drafts for computability, then keep the metrics unread.

    It wraps the acceptance service rather than replacing it: the service still
    gates, still de-duplicates and still writes the registry row.  What this adds
    is a *pre-flight* refusal with a named reason, so a draft naming an absent
    field is reported as ``field_not_in_cache`` instead of as a pyarrow error
    raised from inside the evaluator.

    ``verdicts`` is the record the report reads, and it carries Rank_IC and
    Rank_ICIR beside the status -- as measurements, not as a screen.  No branch in
    this class reads either number to decide anything.
    """

    def __init__(self, *, catalog: FieldCatalog, service: Any) -> None:
        self.catalog = catalog
        self.service = service
        self.verdicts: list[FactorVerdict] = []

    def _parse(self, expression: str) -> str | None:
        """The parser's complaint, or ``None`` when the expression parses."""

        from rdagent.scenarios.gf_quant.strategy.search.factor_eval import load_factor_worker

        try:
            worker = load_factor_worker()
            worker.SafeExpression(expression)
        except Exception as error:  # noqa: BLE001 - the parser's refusal is the answer
            return f"{type(error).__name__}: {error}"
        return None

    def process(self, draft: FactorDraft) -> FactorVerdict:
        """Validate one draft and, if it computes, hand it to the gate."""

        from rdagent.scenarios.gf_quant.service import (
            BENCHMARK_SKIPPED_GATES_KEY,
            FactorCandidate,
        )

        absent = unavailable_fields(draft.expression, self.catalog)
        if absent:
            verdict = FactorVerdict(
                draft=draft,
                status=FactorVerdict.FIELD_UNAVAILABLE,
                reason="字段不在本次缓存里：" + "、".join(absent),
            )
            self.verdicts.append(verdict)
            return verdict
        complaint = self._parse(draft.expression)
        if complaint is not None:
            verdict = FactorVerdict(
                draft=draft,
                status=FactorVerdict.UNPARSEABLE,
                reason=complaint,
            )
            self.verdicts.append(verdict)
            return verdict
        try:
            result = self.service.process(
                FactorCandidate(
                    name=draft.name,
                    family=draft.family,
                    expression=draft.expression,
                    hypothesis=draft.hypothesis,
                    metadata={
                        "intuition_id": draft.intuition_id,
                        # Says which screen produced the record.  A factor that
                        # reached the registry through this path was screened for
                        # data availability; the gate's own verdict is in
                        # ``gate_failures`` and is not folded in here.
                        "screened_by": "data_validation_middleware",
                    },
                )
            )
        except Exception as error:  # noqa: BLE001 - a failed evaluation is a verdict
            verdict = FactorVerdict(
                draft=draft,
                status=FactorVerdict.NOT_EVALUATED,
                reason=f"{type(error).__name__}: {error}",
            )
            self.verdicts.append(verdict)
            return verdict
        metrics = dict(result.record.metrics or {})
        if not metrics:
            verdict = FactorVerdict(
                draft=draft,
                status=FactorVerdict.NOT_EVALUATED,
                reason="evaluation produced no metrics",
                metrics={},
            )
            self.verdicts.append(verdict)
            return verdict
        # ``status`` on the record is the *gate's* verdict and is deliberately
        # not read here: a rejected factor that still computes is data-available,
        # and the plan wants those two facts kept apart.  The verdict itself is
        # carried alongside as evidence (``gate_status``/``gate_failures``) and is
        # read by no branch of the search -- it reaches the report and stops
        # there.  Carrying it is the difference between "the report cannot say
        # whether the factor gate rejected this" and "the report says so, and the
        # search still ignored it".
        gate_status = str(getattr(result.record, "status", "") or "")
        metadata = getattr(result.record, "metadata", None) or {}
        gate_failures = tuple(
            str(item) for item in (getattr(result, "gate_failures", ()) or ())
        )
        if not gate_failures:
            gate_failures = tuple(str(item) for item in (metadata.get("gate_failures") or ()))
        # The regime's own trace: the calibrated gate keeps evaluating the
        # requirements ``gate_policy`` switched off and files their verdicts under
        # ``benchmark_skipped_gates`` instead of failing the candidate.  Dropped
        # until now, which is why no node could ever say which clauses its judge
        # had set aside.
        gate_skipped = tuple(
            str(item) for item in (metadata.get(BENCHMARK_SKIPPED_GATES_KEY) or ())
        )
        verdict = FactorVerdict(
            draft=draft,
            status=FactorVerdict.AVAILABLE,
            reason="",
            metrics=metrics,
            gate_status=gate_status,
            gate_failures=gate_failures,
            gate_skipped=gate_skipped,
        )
        self.verdicts.append(verdict)
        return verdict


def settle_unaccounted(verdicts: Iterable[FactorVerdict], drafts: Sequence[FactorDraft]) -> None:
    """Append a ``not_registered`` verdict for every draft with no verdict yet.

    A slot the loop dropped without recording is the failure mode this guards:
    the report would show fewer factors than the model produced with no reason
    for the difference.
    """

    seen = {verdict.draft.name for verdict in verdicts}
    for draft in drafts:
        if draft.name not in seen:
            verdicts.append(
                FactorVerdict(
                    draft=draft,
                    status=FactorVerdict.NOT_REGISTERED,
                    reason="dropped before the acceptance chain saw it",
                )
            )
