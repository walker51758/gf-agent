"""The three expansion shapes, the first-expansion override, and the accounting.

Plan 5.4 gives an expansion three shapes -- factor box only, strategy box only,
both -- and three rules beside them: a root's first expansion forces one plan per
channel, a plan that fails validation costs nothing, and a leaf that produces
nothing twice becomes terminal.  Each rule is asserted here against the shape a
run would otherwise fall back into:

* without the override, a critique that only ever points at factors leaves the
  strategy channel with no children, which is the "策略提案从未被访问" defect;
* without validation-before-charging, a refused candidate would still cost a
  credit and the ledger would stop describing how much searching happened;
* without the second-failure rule, a leaf whose agents return nothing would be
  selected forever and the walk would never reach another branch.

The agents are scripted doubles: this file is about the wiring between the
critique, the two agents, the rebinder and the ledger, not about what a model
would say.
"""

from __future__ import annotations

import json
import re

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.critique import (
    VIOLATION_FACTOR_OFF_VOCABULARY,
    VIOLATION_STRATEGY_OFF_VOCABULARY,
    CritiqueAgent,
    CritiqueInputs,
    check,
    parse_critique,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import FactorDraft, FactorVerdict
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_CRITIQUE,
    EVENT_PROPOSAL,
    EventJournal,
    journal_path,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    DEFAULT_UNIVERSE,
    EDGE_FACTOR_EDIT,
    EDGE_JOINT_EDIT,
    EDGE_STRATEGY_EDIT,
    TreeNode,
    configuration_hash,
)

_INTUITION = {"intuition_id": "i1", "title": "低流动性溢价", "mechanism": "流动性差的股票要求更高回报"}


# ---- doubles -----------------------------------------------------------------


class _PassMiddleware:
    def process(self, draft):
        return FactorVerdict(draft=draft, status=FactorVerdict.AVAILABLE, metrics={"Rank_IC": 0.05})


class _RejectMiddleware:
    def process(self, draft):
        return FactorVerdict(draft=draft, status=FactorVerdict.NOT_REGISTERED, reason="not on this cache")


class _FactorAgent:
    """Returns scripted complete sets; records what the expansion asked for.

    A set that reproduces ``existing`` is skipped here rather than offered: the
    prompt already tells the agent what the node holds and asks it to move, so a
    double that kept re-proposing the node's own factors would be modelling a
    failure the real agent is instructed to avoid.  It also matters arithmetically
    -- an expansion now needs ``min(2, k)`` usable plans (plan 5.4), and the
    expansion of a factor child asks its own set's parent for two *new* sets.
    """

    def __init__(self, sets, *, middleware=None) -> None:
        self.sets = list(sets)
        self.calls: list[dict] = []
        self.validation = middleware or _PassMiddleware()
        self.catalog = None

    def propose_sets(
        self,
        intuition,
        *,
        count,
        feedback="",
        existing=(),
        avoid=(),
        factor_directive="",
        earlier_recommendations=(),
        must_keep=(),
    ):
        self.calls.append(
            {
                "count": int(count),
                "existing": tuple(existing),
                "factor_directive": factor_directive,
                "earlier_recommendations": tuple(earlier_recommendations),
                "must_keep": tuple(must_keep),
            }
        )
        held = tuple(existing)
        fresh = [item for item in self.sets if tuple(draft.name for draft in item) != held]
        return tuple(fresh[: int(count)])


class _StrategyEngine:
    """One candidate per call, over whatever factor set the context names.

    Each call moves ``top_n`` by one.  A real engine asked twice does not answer
    the same configuration twice; a double that did would be deduplicated to a
    single plan ("strategy #1 repeats an earlier proposal"), which would make the
    shape tests measure the double rather than the wiring.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, context):
        self.calls += 1
        names = tuple(context["factors"])
        return StrategyCandidate(
            name=f"strategy_{self.calls}",
            universe=DEFAULT_UNIVERSE,
            composition=CompositionSpec(top_n=7 + self.calls),
            factor_names=names,
            rule="cross-sectional rank blend",
            signal=SignalSpec(blend_weights={name: 1.0 for name in names}),
            gating=GatingSpec(),
            rebalance_frequency="weekly",
        )


class _Fixed:
    def __call__(self, candidate) -> SearchEvaluation:
        return SearchEvaluation(
            own_q=0.05,
            measurement_valid=True,
            gate_passed=False,
            gate_failures=("sharpe 0.44 < 0.30",),
            metrics={"observations": 400, "avg_holdings": 8.0, "sharpe": 0.44},
        )


def _drafts(*names: str) -> tuple[FactorDraft, ...]:
    return tuple(
        FactorDraft(name=name, family="price_volume", expression=f"close * {index + 1}")
        for index, name in enumerate(names)
    )


def _critique_json(
    *, factor: str | None, strategy: str | None, keeps: tuple[str, ...] = ()
) -> str:
    return json.dumps(
        {
            "diagnosis": "sharpe 0.44 没有越过 0.30 这条线，换手 3.1 倍不算高",
            "evidence": ["sharpe 0.44 < 0.30"],
            "factor_directive": factor,
            "strategy_directive": strategy,
            "must_keep": list(keeps),
            "success_criterion": "sharpe 提高",
            "confidence": 0.5,
        }
    )


class _ScriptedCritiqueBackend:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0
        self.prompts: list[str] = []

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature=None) -> str:
        self.calls += 1
        self.prompts.append(user_prompt)
        return self.response


def _node(
    *factors: str,
    depth: int = 2,
    layer: str = "strategy",
    evaluated: bool = True,
    valid: bool = True,
    error: str | None = None,
    node_id: str | None = None,
) -> TreeNode:
    signal = SignalSpec(blend_weights={name: 1.0 for name in factors})
    gating = GatingSpec()
    composition = CompositionSpec(top_n=8)
    return TreeNode(
        node_id=node_id or f"n{depth}:{'+'.join(factors)}",
        path=(f"n{depth}",),
        factor_names=tuple(factors),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(factors, signal=signal, gating=gating, composition=composition),
        depth=depth,
        intuition=dict(_INTUITION),
        provenance={"layer": layer},
        evaluated=evaluated,
        measurement_valid=valid,
        error=error,
        metrics={"sharpe": 0.44, "annual_turnover": 3.1, "avg_holdings": 12.0},
        gate_failures=("sharpe 0.44 < 0.30",),
    )


def _source(sets, *, critique: str, strategy_engine=None) -> AgentProposalSource:
    return AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent(sets),
        strategy_engine=strategy_engine or _StrategyEngine(),
        context_factory=lambda node: {"factors": tuple(node.factor_names)},
        critique_agent=CritiqueAgent(backend=_ScriptedCritiqueBackend(critique)),
        run_frequency="monthly",
    )


def _engine(source, *, journal=None, credits: int = 10) -> SearchEngine:
    return SearchEngine(
        evaluate=_Fixed(), proposals=source, total_credits=credits, journal=journal
    )


# ---- the first-expansion override --------------------------------------------


def test_a_roots_first_expansion_produces_one_factor_plan_and_one_strategy_plan() -> None:
    """The critique wants factors only; the root still gets both channels."""

    source = _source(
        [_drafts("a", "c")],
        critique=_critique_json(factor="把 a 的窗口拉长到 20 日", strategy=None),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=1)

    children = engine.expand(node)

    kinds = sorted(child.node_kind for child in children)
    assert kinds == [EDGE_FACTOR_EDIT, EDGE_STRATEGY_EDIT]
    # The factor plan is the agent's set; the strategy plan keeps the node's.
    by_kind = {child.node_kind: child for child in children}
    assert by_kind[EDGE_FACTOR_EDIT].factor_names == ("a", "c")
    assert by_kind[EDGE_STRATEGY_EDIT].factor_names == ("a", "b")


def test_the_latest_critique_reaches_the_factor_agent_as_a_positive_directive() -> None:
    """Passing it as one more "avoid" entry lost it and claimed it had failed.

    The just-written critique is excluded from the earlier-recommendation list;
    otherwise the same sentence arrives twice, once as an instruction and once as
    history, and the model cannot tell which one it is being asked to follow.
    """

    source = _source(
        [_drafts("a", "c")],
        critique=_critique_json(factor="把 a 的窗口拉长到 20 日", strategy=None),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=1)

    engine.expand(node)

    call = source.factor_agent.calls[0]
    assert call["factor_directive"] == "把 a 的窗口拉长到 20 日"
    assert "把 a 的窗口拉长到 20 日" not in call["earlier_recommendations"]


def test_the_keep_list_reaches_the_factor_agent_exactly_as_written() -> None:
    """The keep-list is quoted, not applied: it arrives beside the directive and
    the expansion does not read it back.  Merging it into the directive string
    would report the constraint list as part of the request in the event and in
    the branch history."""

    source = _source(
        [_drafts("a", "c")],
        critique=_critique_json(
            factor="把 a 的窗口拉长到 20 日",
            strategy=None,
            keeps=("行业中性", "换手低于 4 倍"),
        ),
    )
    node = _node("a", "b", depth=1)

    _engine(source).expand(node)

    call = source.factor_agent.calls[0]
    assert call["must_keep"] == ("行业中性", "换手低于 4 倍")
    assert call["factor_directive"] == "把 a 的窗口拉长到 20 日"


def test_the_strategy_directive_reaches_a_context_factory_that_accepts_it() -> None:
    """A factory written for one argument keeps working; one that can take the
    directive is given it, so the strategy call is asked for the same edit the
    critique wrote down."""

    seen: list[str] = []

    def factory(node, directive=""):
        seen.append(directive)
        return {"factors": tuple(node.factor_names)}

    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent([]),
        strategy_engine=_StrategyEngine(),
        context_factory=factory,
        critique_agent=CritiqueAgent(
            backend=_ScriptedCritiqueBackend(
                _critique_json(factor=None, strategy="把 top_n 从 8 调整到 12")
            )
        ),
        run_frequency="monthly",
    )
    engine = _engine(source)
    node = _node("a", "b", depth=2)

    engine.expand(node)

    assert seen and seen[0] == "把 top_n 从 8 调整到 12"


def test_a_strategy_only_child_keeps_the_factor_readings_the_critic_needs() -> None:
    """The factor set is unchanged, so its readings must survive the edit.

    An empty statistics block would describe the same factors as unmeasured, and
    the critique of the child would then have nothing to read.
    """

    source = _source([], critique=_critique_json(factor=None, strategy="把 top_n 调整到 12"))
    node = _node("a", "b", depth=2)
    node.factor_stats = {
        "a": {"expression": "ts_mean(amount, 7)", "rank_ic": 0.004, "direction": -1}
    }
    engine = _engine(source)

    children = engine.expand(node)

    assert children
    assert all(child.factor_stats == node.factor_stats for child in children)


def test_the_critique_prompt_quotes_the_expression_the_sign_and_the_executed_composition() -> None:
    """The material the critic is actually sent, through the real call path."""

    backend = _ScriptedCritiqueBackend(
        _critique_json(factor="把 a 的窗口拉长到 20 日", strategy=None)
    )
    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent([_drafts("a", "c")]),
        strategy_engine=_StrategyEngine(),
        context_factory=lambda node: {"factors": tuple(node.factor_names)},
        critique_agent=CritiqueAgent(backend=backend),
        run_frequency="monthly",
    )
    node = _node("a", "b", depth=2)
    node.factor_stats = {
        "a": {"expression": "ts_mean(amount, 7)", "rank_ic": 0.004, "direction": -1}
    }
    node.composition = CompositionSpec(
        top_n=12, holding_buffer_entry=0.05, holding_buffer_max_extra=3
    )
    engine = _engine(source)

    engine.expand(node)

    prompt = backend.prompts[0]
    assert "ts_mean(amount, 7)" in prompt
    assert "direction=-1" in prompt
    assert "holding_buffer_max_extra" in prompt
    # The two glossaries sit beside the readings they define.
    assert "读数口径" in prompt
    assert "指标口径" in prompt
    # The three headings are asked for, and the legacy token dumps are gone: the
    # strategy list used to re-advertise settings section 八 says cannot run.
    assert "观察：" in prompt and "推测：" in prompt and "建议：" in prompt
    assert "可改（这条评估链真的会照着跑）：" in prompt
    assert "写因子框时可以点到的词" not in prompt
    assert "写策略框时可以点到的词" not in prompt
    # The routing rule that sent run-level settings to the suggestion is gone.
    assert "不写进因子框或策略框" not in prompt
    assert "只在「建议」里" not in prompt
    # The headings stay advice rather than a contract, and the old checks stay.
    assert "不要求分行，也不检查格式" in prompt
    assert "策略框非空时必须点到" in prompt
    # The factor side still offers its own operators, industry-relative ones too;
    # the strategy-side neutralisation remains a factual limit of this chain.
    assert "cs_industry_demean" in prompt
    assert "策略信号侧的组合行业中性化" in prompt


def test_a_directive_may_name_the_keys_the_capability_menu_offers() -> None:
    """The menu and the check have to agree on how a setting is spelled.

    The strategy dataclasses call it ``transform``; the producer, the menu and
    therefore the model call it ``signal_transform``.  The check matches whole
    tokens, so ``transform`` does not match inside ``signal_transform``: before
    the producer spellings joined the vocabulary, 21 of the 39 keys the menu
    offered were refused, so a critique that repeated the menu was retried and
    then replaced by the rule fallback.
    """

    source = _source([], critique=_critique_json(factor=None, strategy="把 top_n 调整到 12"))
    inputs = CritiqueInputs(strategy_vocabulary=source.strategy_vocabulary())

    for key in (
        "rebalance_frequency",
        "signal_transform",
        "signal_winsorize_lower",
        "signal_missing_max_fill_ratio",
        "signal_decay_window",
        "gating_layers",
    ):
        parsed = parse_critique(_critique_json(factor=None, strategy=f"把 {key} 改成 weekly"))
        assert VIOLATION_STRATEGY_OFF_VOCABULARY not in check(parsed, inputs), key


def test_the_capability_menu_offers_no_key_the_check_would_refuse() -> None:
    """Read the menu out of the prompt the critic is actually sent.

    Asserted over the text rather than over a copy of the list, so a setting
    added to the menu later fails here instead of failing silently in a run.
    """

    backend = _ScriptedCritiqueBackend(_critique_json(factor=None, strategy="把 top_n 调整到 12"))
    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent([_drafts("a", "c")]),
        strategy_engine=_StrategyEngine(),
        context_factory=lambda node: {"factors": tuple(node.factor_names)},
        critique_agent=CritiqueAgent(backend=backend),
        run_frequency="monthly",
    )
    _engine(source).expand(_node("a", "b", depth=2))

    prompt = backend.prompts[0]
    menu = prompt.split("八、", 1)[1].split("规则：", 1)[0]
    offered = set(re.findall(r"rebalance_frequency|gating_layers|signal_[a-z_]+", menu))
    assert len(offered) >= 20, sorted(offered)

    vocabulary = source.strategy_vocabulary()
    assert sorted(token for token in offered if token not in vocabulary) == []

    # The same check on the factor side: an industry-relative formula is ordinary
    # factor math here, not the strategy-level neutralisation rule 9 rules out.
    factor_inputs = CritiqueInputs(factor_vocabulary=source.factor_vocabulary())
    industry_math = parse_critique(
        _critique_json(factor="用 cs_industry_demean 把 close 按行业去均值", strategy=None)
    )
    assert VIOLATION_FACTOR_OFF_VOCABULARY not in check(industry_math, factor_inputs)


def test_an_old_style_factory_still_carries_the_directive_and_the_executed_spec() -> None:
    """A one-argument factory must not lose the instruction silently."""

    from rdagent.scenarios.gf_quant.strategy.search.runner import build_strategy_context_factory

    real = build_strategy_context_factory(
        directions={}, evaluation_start="2020-01-02", evaluation_end="2024-12-31"
    )
    captured: list[Any] = []

    def engine(context):
        captured.append(context)
        return StrategyCandidate(
            name="s1",
            universe=DEFAULT_UNIVERSE,
            composition=CompositionSpec(top_n=9),
            factor_names=("a", "b"),
            rule="rank blend",
            signal=SignalSpec(),
            gating=GatingSpec(),
            rebalance_frequency="weekly",
        )

    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent([]),
        strategy_engine=engine,
        context_factory=lambda node: real(node),
        critique_agent=CritiqueAgent(
            backend=_ScriptedCritiqueBackend(
                _critique_json(factor=None, strategy="把 top_n 调整到 9")
            )
        ),
        run_frequency="monthly",
    )
    node = _node("a", "b", depth=2)

    _engine(source).expand(node)

    assert captured
    context = captured[0]
    assert context.critique_directive == "把 top_n 调整到 9"
    assert context.base_strategy["top_n"] == 8


def test_the_keep_list_reaches_the_strategy_call_whose_own_box_is_empty() -> None:
    """A critique that filled only the factor box still named what has to stay.

    The strategy call a first expansion fires anyway is the one that most needs
    that shared list, so the block cannot be gated on the strategy directive.
    The value stays a tuple of the critique's own strings: nothing compares a
    proposal against it afterwards.
    """

    from rdagent.scenarios.gf_quant.strategy.search.runner import build_strategy_context_factory

    real = build_strategy_context_factory(
        directions={}, evaluation_start="2020-01-02", evaluation_end="2024-12-31"
    )
    captured: list[Any] = []

    def engine(context):
        captured.append(context)
        return StrategyCandidate(
            name="s1",
            universe=DEFAULT_UNIVERSE,
            composition=CompositionSpec(top_n=9),
            factor_names=("a", "b"),
            rule="rank blend",
            signal=SignalSpec(),
            gating=GatingSpec(),
            rebalance_frequency="weekly",
        )

    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent([]),
        strategy_engine=engine,
        context_factory=lambda node: real(node),
        critique_agent=CritiqueAgent(
            backend=_ScriptedCritiqueBackend(
                _critique_json(
                    factor="把 a 的窗口拉长到 20 日",
                    strategy=None,
                    keeps=("行业中性",),
                )
            )
        ),
        run_frequency="monthly",
    )
    node = _node("a", "b", depth=1)

    _engine(source).expand(node)

    assert captured
    assert captured[0].critique_directive == ""
    assert captured[0].must_keep == ("行业中性",)


def test_root_admission_refuses_a_book_the_pipeline_does_not_build() -> None:
    """A stored row handed straight to the root path never sees the parser."""

    source = _source([], critique=_critique_json(factor=None, strategy=None))

    outcome = source._root_program(
        {"intuition_id": "int_old", "direction": "long_short", "title": "旧记录"}
    )

    assert outcome.refusal and "long_short" in outcome.refusal
    assert outcome.factor_names == ()
    assert not outcome.became_a_root
    assert source.factor_agent.calls == []


def test_a_failed_root_without_a_strategy_gets_factor_plans_only() -> None:
    """No strategy to edit and a failed measurement: fix the factors first."""

    source = _source(
        [_drafts("a", "c"), _drafts("a", "d")],
        critique=_critique_json(factor="把 a 的窗口拉长到 20 日", strategy=None),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=1, layer="factor", valid=False)

    children = engine.expand(node)

    assert [child.node_kind for child in children] == [EDGE_FACTOR_EDIT, EDGE_FACTOR_EDIT]
    assert {child.factor_names for child in children} == {("a", "c"), ("a", "d")}


# ---- the three shapes --------------------------------------------------------


def test_a_factor_only_expansion_rebinds_the_kept_strategy() -> None:
    """Only the factor set moves; the blend weight follows the swap.

    Both plans replace ``b`` with a fresh factor, so both have to inherit its
    weight rather than the mean.  The assertion is per child because the rule
    gives a fork two plans; a single plan would be a failed expansion.
    """

    source = _source(
        [_drafts("a", "c"), _drafts("a", "d")],
        critique=_critique_json(factor="把 a 的窗口拉长到 20 日", strategy=None),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=3)
    node.signal = SignalSpec(blend_weights={"a": 1.0, "b": 2.5})

    children = engine.expand(node)

    assert len(children) == 2
    for child in children:
        assert child.node_kind == EDGE_FACTOR_EDIT
        assert "b" not in child.signal.blend_weights
        incoming = [name for name in child.factor_names if name not in ("a", "b")]
        assert len(incoming) == 1, child.factor_names
        # b left and the incoming factor arrived, so it inherits b's weight
        # rather than the mean.
        assert child.signal.blend_weights[incoming[0]] == 2.5
    assert {child.factor_names for child in children} == {("a", "c"), ("a", "d")}


def test_a_strategy_only_expansion_keeps_the_factor_set() -> None:
    """The strategy box alone: the factors are untouched by construction."""

    source = _source(
        [],
        critique=_critique_json(factor=None, strategy="把 top_n 从 8 调到 12"),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=3)

    children = engine.expand(node)

    # k=2 at this budget, so the expansion asks the strategy channel for two
    # plans; what matters is that every child is a strategy edit over the same
    # factors.  The double moves top_n per call, which is what lets two distinct
    # plans exist at all -- an engine answering the same configuration twice is
    # deduplicated to one, and one plan is not a fork.
    assert children
    assert {child.node_kind for child in children} == {EDGE_STRATEGY_EDIT}
    assert {child.factor_names for child in children} == {("a", "b")}


def test_a_joint_expansion_emits_joint_edit_edges() -> None:
    """Both boxes on a non-root node: one joint child per factor set."""

    source = _source(
        [_drafts("a", "c"), _drafts("b", "d")],
        critique=_critique_json(factor="把 a 的窗口拉长到 20 日", strategy="把 top_n 调到 12"),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=3)

    children = engine.expand(node)

    assert [child.node_kind for child in children] == [EDGE_JOINT_EDIT, EDGE_JOINT_EDIT]
    assert [child.factor_names for child in children] == [("a", "c"), ("b", "d")]
    # Each joint child carries the strategy designed over its own factor set,
    # not the one designed over the node's.
    assert all(child.signal.blend_weights for child in children)


# ---- validation before charging ----------------------------------------------


def test_a_plan_that_fails_data_validation_offers_nothing_and_costs_nothing() -> None:
    """The refused set never becomes a child, and the ledger does not move."""

    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=_FactorAgent([_drafts("a", "c")], middleware=_RejectMiddleware()),
        strategy_engine=_StrategyEngine(),
        context_factory=lambda node: {"factors": tuple(node.factor_names)},
        critique_agent=CritiqueAgent(
            backend=_ScriptedCritiqueBackend(_critique_json(factor="把 a 拉长到 20 日", strategy=None))
        ),
        run_frequency="monthly",
    )
    engine = _engine(source)
    node = _node("a", "b", depth=3)

    assert engine.expand(node) == []
    assert engine.ledger.by_kind.get("backtest", 0) == 0
    # The refusal is recorded rather than silently dropped.
    assert source.log.factor_refusals


def test_the_factor_set_parser_accepts_both_response_shapes() -> None:
    """``sets`` is what the prompt asks for; a single-set answer still counts as one.

    The tolerance is not a fallback to the old contract: a single set is a
    legitimate answer for a model that only produced one, and the expansion's
    proposal tally shows ``offered < k`` so the shortfall is visible.  What must
    not pass is a response with neither shape.
    """

    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
        parse_factor_sets,
    )

    many = parse_factor_sets(
        json.dumps({"sets": [{"label": "a", "factors": [{"name": "f1", "expression": "close"}]},
                             {"label": "b", "factors": [{"name": "f2", "expression": "volume"}]}]})
    )
    assert [tuple(draft.name for draft in item) for item in many] == [("f1",), ("f2",)]

    one = parse_factor_sets(json.dumps({"factors": [{"name": "f1", "expression": "close"}]}))
    assert len(one) == 1
    assert one[0][0].name == "f1"

    with pytest.raises(Exception):
        parse_factor_sets(json.dumps({"nope": []}))


def test_two_branches_each_reach_a_second_layer() -> None:
    """The plan's first acceptance item, at the wiring level.

    Two roots expand once each -- giving one factor plan and one strategy plan
    apiece -- and the factor child of each expands again, this time into joint
    edits.  So a run built this way touches all three edge kinds and two layers
    under two different branches.  What this cannot show is that a *model* would
    produce those plans; that needs the real agents and the data machine.
    """

    source = _source(
        # Three sets, because the second layer runs under the factor child whose
        # own set is ("a", "c"): the double skips that one, and a fork needs two
        # fresh sets under it rather than the single one the old fixture left.
        [_drafts("a", "c"), _drafts("b", "d"), _drafts("b", "e")],
        critique=_critique_json(factor="把 a 拉长到 20 日", strategy="把 top_n 调到 12"),
    )
    engine = _engine(source)
    branches = [_node("a", "b", depth=1, node_id="root1"), _node("a", "b", depth=1, node_id="root2")]

    kinds: set[str] = set()
    for root in branches:
        first = engine.expand(root)
        kinds.update(child.node_kind for child in first)
        assert {child.node_kind for child in first} == {EDGE_FACTOR_EDIT, EDGE_STRATEGY_EDIT}
        factor_child = next(child for child in first if child.node_kind == EDGE_FACTOR_EDIT)
        second = engine.expand(factor_child)
        assert second, "the factor child of a root must be expandable again"
        assert {child.depth for child in second} == {3}
        kinds.update(child.node_kind for child in second)

    assert kinds == {EDGE_FACTOR_EDIT, EDGE_STRATEGY_EDIT, EDGE_JOINT_EDIT}


def test_a_credit_is_spent_only_when_a_backtest_actually_runs() -> None:
    """Expanding costs nothing; the first simulate is what charges."""

    source = _source(
        [_drafts("a", "c"), _drafts("a", "d")],
        critique=_critique_json(factor="把 a 拉长到 20 日", strategy=None),
    )
    engine = _engine(source, credits=10)
    node = _node("a", "b", depth=3)

    children = engine.expand(node)
    assert engine.ledger.by_kind.get("backtest", 0) == 0
    assert engine.ledger.remaining == 10

    engine.simulate(children[0])
    assert engine.ledger.by_kind["backtest"] == 1
    assert engine.ledger.remaining == 9


# ---- retiring a leaf ---------------------------------------------------------


def test_a_leaf_that_produces_nothing_twice_becomes_terminal() -> None:
    """Two empty attempts retire the leaf instead of leaving the walk to spin."""

    source = _source([], critique=_critique_json(factor="把 a 拉长到 20 日", strategy=None))
    engine = _engine(source, credits=10)
    node = _node("a", "b", depth=3)

    assert engine.expand(node) == []
    assert node.terminal is False
    assert engine.expand(node) == []
    assert node.terminal is True


# ---- what reaches the journal and the node -----------------------------------


def test_the_critique_and_the_proposal_tally_reach_the_journal(tmp_path) -> None:
    """The reasoning and the cost are separate lines in the same stream."""

    journal = EventJournal(journal_path(tmp_path), run_id="m3")
    source = _source(
        [_drafts("a", "c")],
        critique=_critique_json(factor="把 a 拉长到 20 日", strategy=None),
    )
    engine = _engine(source, journal=journal)
    node = _node("a", "b", depth=3)

    engine.expand(node)
    journal.close()

    events = read_events(journal_path(tmp_path))
    names = [event["event"] for event in events]
    assert EVENT_CRITIQUE in names
    assert EVENT_PROPOSAL in names
    critique_event = next(event for event in events if event["event"] == EVENT_CRITIQUE)
    assert critique_event["node_id"] == node.node_id
    assert critique_event["boxes"] == ["factor"]
    assert critique_event["factor_directive"] == "把 a 拉长到 20 日"
    proposal_event = next(event for event in events if event["event"] == EVENT_PROPOSAL)
    assert proposal_event["accepted"] == 1


def test_the_critique_lands_on_the_child_it_produced() -> None:
    """The report reads "this configuration exists because of that critique"."""

    source = _source(
        [_drafts("a", "c"), _drafts("a", "d")],
        critique=_critique_json(factor="把 a 拉长到 20 日", strategy=None),
    )
    engine = _engine(source)
    node = _node("a", "b", depth=3)

    child = engine.expand(node)[0]

    assert child.critique["source"] == "agent"
    assert child.critique["diagnosis"].startswith("sharpe 0.44")
    assert child.factor_directive == "把 a 拉长到 20 日"
    assert child.strategy_directive is None
