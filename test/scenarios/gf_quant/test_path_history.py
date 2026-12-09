"""What the three agents read about the branch they are working on.

The factor agent, the strategy agent and the critic are asked three different
questions about the same branch, so they are given the same view of it.  These
tests pin that view:

* the path history block is the same text in all three prompts;
* it is the branch and nothing else -- the ancestors and the selected node, no
  cousin, no virtual root, no depth cap;
* it carries the executed configuration and the annual readings, and no
  year-by-year table;
* a configuration that was never measured is shown as missing rather than
  filled in;
* the critic alone sees the siblings, with their whole stored results and the
  year-by-year table, and each sibling row names the configuration it ran;
* a prior critique written on another branch stays off this branch;
* the yearly table survives the sidecar, so a resumed run still has it.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.proposal import LLMStrategyProposalEngine
from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.critique import CritiqueAgent
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    FactorDraft,
    FactorVerdict,
    factor_sets_prompt,
)
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import FieldCatalog
from rdagent.scenarios.gf_quant.strategy.search.path_history import (
    PATH_HISTORY_BEGIN,
    PATH_HISTORY_END,
    PATH_HISTORY_METRICS,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import build_strategy_context_factory
from rdagent.scenarios.gf_quant.strategy.search.sidecar import load_state, write_state
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    TreeNode,
    configuration_hash,
    root_node,
)

_INTUITION = {
    "intuition_id": "i1",
    "title": "低流动性溢价",
    "thesis": "流动性差的股票要求更高回报",
    "mechanism": "买卖冲击成本高",
    "mechanism_tags": ["liquidity"],
    "signal_source": "成交额",
    "signal_horizon_days": 60,
    "universe": "全部 A 股",
    "direction": "long_only",
    "failure_mode": "流动性溢价消失",
}

#: A year of the stored backtest, as the evaluator writes it.
_YEAR = {
    "observations": 242,
    "annualized_return": 0.2315,
    "sharpe": 0.9233,
    "excess_annualized_return": -0.0629,
}


def _metrics(annualized_return: float = 0.061) -> dict[str, Any]:
    """One node's stored metrics, in the shape the evaluator produces."""

    return {
        "observations": 1211,
        "annualized_return": annualized_return,
        "cagr": 0.055,
        "excess_annualized_return": annualized_return - 0.02,
        "annualized_vol": 0.229,
        "sharpe": 0.44,
        "information_ratio": 0.31,
        "tracking_error": 0.088,
        "max_drawdown": -0.28,
        "benchmark_max_drawdown": -0.26,
        "turnover": 0.0045,
        "annual_turnover": 3.1,
        "avg_holdings": 12.0,
        "win_rate": 0.51,
        "metrics_by_year": {"2020": dict(_YEAR)},
    }


def _node(
    node_id: str,
    *,
    parent: str | None,
    depth: int,
    factors: Sequence[str],
    top_n: int = 8,
    weighting: str = "equal",
    frequency: str = "monthly",
    metrics: Mapping[str, Any] | None = None,
    evaluated: bool = True,
) -> TreeNode:
    signal = SignalSpec(blend_weights={name: 1.0 for name in factors})
    gating = GatingSpec()
    composition = CompositionSpec(top_n=top_n, weighting=weighting)
    node = TreeNode(
        node_id=node_id,
        path=(node_id,),
        factor_names=tuple(factors),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(factors, signal=signal, gating=gating, composition=composition),
        depth=depth,
        parent=parent,
        intuition=dict(_INTUITION),
        provenance={"layer": "strategy", "strategy_name": "strat_" + node_id},
        rebalance_frequency=frequency,
        evaluated=evaluated,
        measurement_valid=evaluated,
        own_q=0.05 if evaluated else None,
        metrics=dict(metrics or {}),
    )
    # The applied sign and the expression the evaluation used: the two things
    # that tell one factor set apart from the same names read the other way.
    node.factor_stats = {
        name: {"expression": "ts_mean(close, %d)" % (index + 1), "direction": -1, "family": "price_volume"}
        for index, name in enumerate(factors)
    }
    return node


def _tree() -> dict[str, TreeNode]:
    """The branch the tests walk.

    ``n7`` holds the same factors as ``n4`` and was run with a different book
    size, so the two can only be told apart by the strategy they ran with.
    """

    root = root_node()
    n1 = _node("n1", parent="root", depth=1, factors=("a", "b"), top_n=8)
    n2 = _node("n2", parent="n1", depth=2, factors=("a", "c"), top_n=10)
    n3 = _node("n3", parent="n1", depth=2, factors=("a", "d"), top_n=12)
    n4 = _node("n4", parent="n2", depth=3, factors=("a", "c", "e"), top_n=14)
    n7 = _node("n7", parent="n2", depth=3, factors=("a", "c", "e"), top_n=16)
    n6 = _node("n6", parent="n3", depth=3, factors=("a", "d", "g"), top_n=18)
    n8 = _node("n8", parent="n4", depth=4, factors=("a", "c", "e", "i"), top_n=20)
    n9 = _node("n9", parent="n8", depth=5, factors=("a", "c", "e", "i", "j"), top_n=22)
    for node in (n1, n2, n3, n4, n7, n6, n8, n9):
        node.metrics = _metrics()
    return {
        "root": root,
        "n1": n1,
        "n2": n2,
        "n3": n3,
        "n4": n4,
        "n6": n6,
        "n7": n7,
        "n8": n8,
        "n9": n9,
    }


class _PassMiddleware:
    def process(self, draft: Any) -> Any:
        return FactorVerdict(draft=draft, status=FactorVerdict.AVAILABLE, metrics={"Rank_IC": 0.05})


class _RecordingFactorAgent:
    """Records what the expansion asked the factor agent for."""

    def __init__(self, sets: Sequence[Sequence[FactorDraft]]) -> None:
        self.sets = list(sets)
        self.calls: list[dict[str, Any]] = []
        self.validation = _PassMiddleware()
        self.catalog = None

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
        self.calls.append(
            {
                "count": int(count),
                "factor_directive": factor_directive,
                "earlier_recommendations": tuple(earlier_recommendations),
                "must_keep": tuple(must_keep),
                "path_history": tuple(dict(entry) for entry in path_history),
            }
        )
        held = tuple(existing)
        fresh = [item for item in self.sets if tuple(draft.name for draft in item) != held]
        return tuple(fresh[: int(count)])

    def propose(
        self,
        intuition: Any,
        *,
        feedback: str = "",
        existing: Sequence[str] = (),
        path_history: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[FactorDraft, ...]:
        self.calls.append(
            {
                "count": 1,
                "factor_directive": "",
                "earlier_recommendations": (),
                "must_keep": (),
                "path_history": tuple(dict(entry) for entry in path_history),
            }
        )
        return self.sets[0] if self.sets else ()


class _RecordingStrategyEngine:
    """Records the context every strategy call was given."""

    def __init__(self) -> None:
        self.contexts: list[Any] = []

    def __call__(self, context: Any) -> StrategyCandidate:
        self.contexts.append(context)
        names = tuple(member.name for member in context.working_set.factors)
        return StrategyCandidate(
            name="s%d" % len(self.contexts),
            universe="csi_all",
            composition=CompositionSpec(top_n=20 + len(self.contexts)),
            factor_names=names,
            rule="cross-sectional rank blend",
            signal=SignalSpec(blend_weights={name: 1.0 for name in names}),
            gating=GatingSpec(),
            rebalance_frequency="weekly",
        )


class _ScriptedCritiqueBackend:
    """One critique, and the prompt it was asked from."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature: Any = None) -> str:
        self.prompts.append(user_prompt)
        return self.response


def _critique_json(*, factor: str | None, strategy: str | None) -> str:
    return json.dumps(
        {
            "diagnosis": "观察：sharpe 0.44 低于门槛。推测：信号偏弱。建议：换一组因子。",
            "evidence": ["sharpe 0.44 < 0.30"],
            "factor_directive": factor,
            "strategy_directive": strategy,
            "must_keep": [],
            "success_criterion": "sharpe 提高",
            "confidence": 0.5,
        },
        ensure_ascii=False,
    )


def _drafts(*names: str) -> tuple[FactorDraft, ...]:
    return tuple(
        FactorDraft(name=name, family="price_volume", expression="close * %d" % (index + 1))
        for index, name in enumerate(names)
    )


def _catalog() -> FieldCatalog:
    return FieldCatalog(direct=("adjclose", "volume"), financial={}, industry=None, absent={})


def _source(
    *,
    factor_agent: Any | None = None,
    strategy_engine: Any | None = None,
    critique: str | None = None,
) -> tuple[AgentProposalSource, _RecordingFactorAgent, _RecordingStrategyEngine, _ScriptedCritiqueBackend]:
    factor = factor_agent or _RecordingFactorAgent([_drafts("a", "z")])
    strategy = strategy_engine or _RecordingStrategyEngine()
    backend = _ScriptedCritiqueBackend(
        critique
        if critique is not None
        else _critique_json(factor="把 a 的窗口拉长到 20 日", strategy="把 top_n 调整到 12")
    )
    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=factor,
        strategy_engine=strategy,
        context_factory=build_strategy_context_factory(
            directions={}, evaluation_start="2020-01-02", evaluation_end="2024-12-31"
        ),
        critique_agent=CritiqueAgent(backend=backend),
        run_frequency="monthly",
        field_catalog=_catalog(),
    )
    return source, factor, strategy, backend


def _engine(source: AgentProposalSource, tree: Mapping[str, TreeNode]) -> SearchEngine:
    engine = SearchEngine(
        evaluate=lambda candidate: SearchEvaluation(
            own_q=0.05, measurement_valid=True, gate_passed=True, gate_failures=(), metrics={}
        ),
        proposals=source,
        total_credits=20,
    )
    engine.nodes.update(tree)
    return engine


def _block(text: str) -> str:
    """The path history block, taken out of a prompt by its markers."""

    assert PATH_HISTORY_BEGIN in text, "the prompt carries no path history block"
    assert PATH_HISTORY_END in text, "the path history block is not closed"
    start = text.index(PATH_HISTORY_BEGIN)
    end = text.index(PATH_HISTORY_END) + len(PATH_HISTORY_END)
    return text[start:end]


def _entries(text: str) -> list[dict[str, Any]]:
    """The entries inside a path history block."""

    body = text.split(PATH_HISTORY_BEGIN, 1)[1].split(PATH_HISTORY_END, 1)[0]
    body = body[body.index("[") : body.rindex("]") + 1]
    return json.loads(body)


def _benchmark_of(prompt: str) -> dict[str, Any]:
    """The benchmark block of a critique prompt, read back as a mapping."""

    section = prompt.split("四、", 1)[1].split("五、", 1)[0]
    return json.loads(section[section.index("{") : section.rindex("}") + 1])


# ---- ① the three prompts read one history -----------------------------------


def test_the_three_prompts_carry_the_same_path_history_block() -> None:
    """One block, three prompts, byte for byte the same text.

    The factor agent, the strategy agent and the critic are asked different
    questions about the same branch.  If each of them were given its own view
    of that branch, they could be answering from different premises without
    anyone noticing.
    """

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    factor_prompt = factor_sets_prompt(
        intuition=dict(_INTUITION),
        catalog=_catalog(),
        count=1,
        path_history=factor.calls[0]["path_history"],
    )
    strategy_prompt = LLMStrategyProposalEngine(api_backend=object())._prompt(strategy.contexts[0])
    critique_prompt = backend.prompts[0]

    blocks = [_block(factor_prompt), _block(strategy_prompt), _block(critique_prompt)]
    assert blocks[0] == blocks[1], "the factor and strategy prompts read different histories"
    assert blocks[1] == blocks[2], "the strategy and critique prompts read different histories"


# ---- ② the branch, and only the branch --------------------------------------


def test_the_path_history_is_the_branch_and_nothing_else() -> None:
    """The ancestors and the selected node; no cousin, no virtual root."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    block = _block(backend.prompts[0])
    entries = _entries(block)
    assert [entry["node_id"] for entry in entries] == ["n1", "n2", "n4"]
    # The cousins (n3 sits under n1, n6 under n3) are not on this path, and
    # the virtual root holds no factor set and was never measured.
    assert "n3" not in block
    assert "n6" not in block


def test_the_path_history_has_no_depth_cap() -> None:
    """A branch five edits deep shows five configurations."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n9"], 1)

    entries = _entries(_block(backend.prompts[0]))
    assert [entry["node_id"] for entry in entries] == ["n1", "n2", "n4", "n8", "n9"]


# ---- ③ what a path entry holds ----------------------------------------------


def test_the_path_history_carries_the_annual_readings_and_no_yearly_figures() -> None:
    """The brief version: annual readings only, and no year-by-year table."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    block = _block(backend.prompts[0])
    assert "metrics_by_year" not in block
    entry = _entries(block)[0]
    assert set(entry["backtest"]) == set(PATH_HISTORY_METRICS)
    # A whole-period drawdown, a daily win rate, a position count and a day
    # count are not annual readings, so they are not in the shared block.
    for reading in ("max_drawdown", "benchmark_max_drawdown", "win_rate", "avg_holdings", "observations"):
        assert reading not in entry["backtest"], reading


def test_the_path_history_names_the_executed_strategy_and_the_applied_sign() -> None:
    """Two configurations that differ in sign or in structure must differ here."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    entries = _entries(_block(backend.prompts[0]))
    first = entries[0]
    assert first["factor_set"] == ["a", "b"]
    assert first["strategy"]["top_n"] == 8
    assert first["strategy"]["weighting"] == "equal"
    assert first["strategy"]["rebalance_frequency"] == "monthly"
    # The sign the score actually applied, not one the factor agent claimed.
    assert first["factors"]["a"]["direction"] == -1
    assert first["factors"]["a"]["expression"]
    # The book size tells two configurations apart.
    assert entries[1]["strategy"]["top_n"] == 10


def test_a_configuration_that_was_never_measured_is_shown_as_missing() -> None:
    """A missing backtest is said, not filled in with a zero."""

    tree = _tree()
    tree["n4"].metrics = {}
    tree["n4"].evaluated = False
    tree["n4"].measurement_valid = False
    tree["n4"].own_q = None
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    entry = _entries(_block(backend.prompts[0]))[-1]
    assert entry["node_id"] == "n4"
    assert entry["backtest"] is None
    assert entry["measured"] is False


# ---- ④ the critic alone sees the siblings ------------------------------------


def test_the_critic_reads_its_siblings_in_full_and_the_cousin_nowhere() -> None:
    """Same parent only, whole results, the year-by-year table included."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    prompt = backend.prompts[0]
    benchmark = _benchmark_of(prompt)

    # n7 shares n4's parent and was evaluated; it was never expanded, and it
    # is still a sibling the critic has to compare against.
    assert [row["node_id"] for row in benchmark["siblings"]] == ["n7"]
    assert "metrics_by_year" in benchmark["siblings"][0]["metrics"]
    # The cousins are not siblings and are nowhere in the material.
    assert "n3" not in prompt
    assert "n6" not in prompt


def test_a_sibling_row_names_the_configuration_it_ran() -> None:
    """Two siblings with the same factors and different structures are told apart."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    benchmark = _benchmark_of(backend.prompts[0])
    sibling = benchmark["siblings"][0]
    # The same factor set as the node under review...
    assert sibling["factor_set"] == ["a", "c", "e"]
    assert sibling["factors"]["a"]["direction"] == -1
    # ...run with a different book size.  Without the strategy in the row the
    # two would be indistinguishable.
    assert sibling["strategy"]["top_n"] == 16
    assert sibling["strategy"]["top_n"] != 14


def test_the_parent_row_is_shaped_like_the_sibling_rows() -> None:
    """The parent and the siblings are read side by side, so they look alike."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    benchmark = _benchmark_of(backend.prompts[0])
    parent = benchmark["parent"]
    sibling = benchmark["siblings"][0]
    assert set(parent) == set(sibling)
    # The parent names the configuration it ran as well.
    assert parent["factor_set"] == ["a", "c"]
    assert parent["strategy"]["top_n"] == 10
    assert parent["factors"]["a"]["direction"] == -1


def test_the_critics_own_readings_are_the_brief_while_the_sibling_rows_are_whole() -> None:
    """The node and the parent are on the path, so they show the brief."""

    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)

    prompt = backend.prompts[0]
    own = prompt.split("三、当前策略结构与回测指标：", 1)[1].split("四、", 1)[0]
    assert "metrics_by_year" not in own
    assert "annualized_return" in own

    benchmark = _benchmark_of(prompt)
    assert "metrics_by_year" not in benchmark["parent"]["metrics"]
    assert set(benchmark["parent"]["metrics"]) <= set(PATH_HISTORY_METRICS)
    # The sibling rows keep everything they were measured with.
    assert "metrics_by_year" in benchmark["siblings"][0]["metrics"]


# ---- ⑤ the strategy agent knows the idea -------------------------------------


def test_the_strategy_agent_is_given_the_intuition_on_every_path() -> None:
    """Root, first expansion, joint edit and strategy-only edit."""

    # the root's own design
    source, factor, strategy, backend = _source()
    source._root_program(dict(_INTUITION))
    root_context = strategy.contexts[0]
    assert root_context.intuition["title"] == _INTUITION["title"]
    assert root_context.intuition["mechanism"] == _INTUITION["mechanism"]

    # a root's first expansion
    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n1"], 1)
    assert strategy.contexts[0].intuition["thesis"] == _INTUITION["thesis"]

    # a joint edit, where the strategy is designed over a rebound factor set
    tree = _tree()
    source, factor, strategy, backend = _source()
    _engine(source, tree).expand(tree["n4"], 1)
    assert strategy.contexts[0].intuition["title"] == _INTUITION["title"]

    # a strategy-only edit
    tree = _tree()
    source, factor, strategy, backend = _source(
        critique=_critique_json(factor=None, strategy="把 top_n 调整到 12")
    )
    _engine(source, tree).expand(tree["n4"], 1)
    assert strategy.contexts[0].intuition["mechanism"] == _INTUITION["mechanism"]


# ---- ⑥ the prior notes belong to this branch ---------------------------------


def test_a_prior_critique_from_another_branch_stays_off_this_branch() -> None:
    """A critique written on a cousin is not this branch's history."""

    tree = _tree()
    source, factor, strategy, backend = _source(
        critique=_critique_json(factor="把 a 的窗口拉长到 20 日", strategy=None)
    )
    engine = _engine(source, tree)
    engine.expand(tree["n3"], 1)   # another branch of the same intuition
    engine.expand(tree["n4"], 1)   # this branch

    call = factor.calls[-1]
    assert call["factor_directive"] == "把 a 的窗口拉长到 20 日"
    assert call["earlier_recommendations"] == ()
    # And the critic is not shown the other branch's critique either.
    assert "本路径还没有试过的批评" in backend.prompts[-1]


# ---- ⑦ the yearly table survives the sidecar ---------------------------------


def test_the_yearly_figures_survive_the_sidecar_round_trip(tmp_path) -> None:
    """The siblings read the stored results, so the stored results must last.

    The evaluator writes the year-by-year table into the node's own metrics,
    the engine keeps them on the node, and the sidecar writes the node's
    metrics as they are.  A resumed run therefore still has the table the
    sibling comparison needs.
    """

    tree = _tree()
    path = write_state(
        tmp_path / "state.json",
        run_id="r1",
        nodes=tree,
        root_id="root",
        runs_completed=1,
        credits_spent_total=1,
    )
    state = load_state(path)
    assert state is not None
    restored = state.nodes["n4"]
    assert "metrics_by_year" in restored.metrics
    assert restored.metrics["metrics_by_year"]["2020"]["sharpe"] == _YEAR["sharpe"]

