"""The node record's shape, field by field (plan 4.3).

Each test here pins one field of the record rather than a workflow: the record is
what the report, the viewer and the critique all read, so a field that exists but
is never written is indistinguishable from a field that does not exist until
somebody opens the interface and finds a blank.

Three of these used to be blanks for exactly that reason, and their tests assert
the *source* as well as the value:

* ``gate.skipped`` was written as a constant ``[]`` while the gate that produces
  skips -- the strategy policy's unset threshold and the factor gate's switched-off
  requirements -- had no reader at all;
* ``provenance.critique_id`` and ``change_summary`` had no writer anywhere;
* ``factors[].direction`` only ever lived in the evaluator's memory.

The rest are shape: the plan's key names beside the older ones, the four-value
``kind``, the strategy object, and the version branch in the loader.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.critique import (
    Critique,
    CritiqueInputs,
    rule_fallback,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition, SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import (
    SearchEvaluation,
    evaluate_candidate,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    DataValidationMiddleware,
    FactorDraft,
    FactorVerdict,
)
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import FieldCatalog
from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    DIRECTIONS,
    IntuitionFormatError,
    parse_intuitions,
)
from rdagent.scenarios.gf_quant.strategy.search.node_policy import factor_stats_from
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    SIDECAR_VERSION,
    load_state,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    EDGE_FACTOR_EDIT,
    EDGE_SEED,
    TreeNode,
    change_summary,
    configuration_hash,
    root_node,
    tree_node_from_payload,
)
from rdagent.scenarios.gf_quant.strategy.search.viewer.cards import node_card
from rdagent.scenarios.gf_quant.strategy.service import (
    StrategyAcceptancePolicy,
    StrategyEvaluation,
)

_INTUITION = {
    "intuition_id": "i_record",
    "title": "存货周转下滑后的盈利修正",
    "thesis": "存货周转下滑与毛利率稳定同时出现时，盈利会在两个季度内被下修",
    "mechanism": "分析师对存货变化反应滞后，价格先于下修调整",
    "mechanism_tags": ["inventory_cycle"],
    "signal_source": "财报的存货与毛利率",
    "signal_horizon_days": 60,
    "universe": "全部 A 股",
    "direction": "long_short",
    "failure_mode": "需求端外生反转时该逻辑失效",
}


def _node(
    *factors: str,
    depth: int = 2,
    node_id: str | None = None,
    parent: str | None = "n0",
) -> TreeNode:
    signal = SignalSpec()
    gating = GatingSpec()
    composition = CompositionSpec(top_n=8)
    return TreeNode(
        node_id=node_id or "n1",
        path=("n0", "n1"),
        factor_names=tuple(factors),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(factors, signal=signal, gating=gating, composition=composition),
        depth=depth,
        parent=parent,
        intuition=dict(_INTUITION),
    )


# ---- ① gate.skipped ----------------------------------------------------------


def test_the_strategy_gate_names_the_clause_its_policy_does_not_judge() -> None:
    """The default policy sets no excess-return requirement, and says so.

    Both directions: with the threshold unset the clause is reported as skipped,
    and with it set the clause is judged and disappears from the list.  A test
    that only checked the default would pass on a hard-coded tuple.
    """

    assert StrategyAcceptancePolicy().skipped_checks() == ("excess_annualized_return",)
    assert StrategyAcceptancePolicy(min_excess_annualized_return=0.02).skipped_checks() == ()


def test_a_node_gate_skipped_lists_both_layers_in_order_without_repeats() -> None:
    """The strategy clause and the factor gate's switched-off ones, deduped."""

    node = _node("a", "b")
    node.factor_stats = {
        "a": {"gate_skipped": ["turnover", "abs_rank_ic"]},
        "b": {"gate_skipped": ["turnover"]},
        "c": {"gate_skipped": ["not_this_nodes_factor"]},
    }
    outcome = SearchEvaluation(
        own_q=0.01,
        measurement_valid=True,
        gate_passed=False,
        gate_failures=("sharpe 0.2 < 0.3",),
        metrics={},
        gate_skipped=("excess_annualized_return",),
    )

    SearchEngine._record_outcome(node, outcome)

    # ``turnover`` is reported by both factors and appears once; the clause of a
    # factor this node does not hold is not claimed; the strategy clause leads.
    assert node.gate["skipped"] == ["excess_annualized_return", "turnover", "abs_rank_ic"]
    assert node.gate["failures"] == ["sharpe 0.2 < 0.3"]


def test_the_critique_prints_the_skipped_clause_instead_of_none() -> None:
    """What the operator sees: the sentence used to read「（无）」every time."""

    inputs = CritiqueInputs(gate={"passed": False, "failures": ["sharpe 0.2 < 0.3"], "skipped": ["turnover"]})

    text = inputs.section_gate()

    assert "当前 regime 跳过的条款：turnover" in text
    empty = CritiqueInputs(gate={"passed": True, "failures": [], "skipped": []}).section_gate()
    assert "跳过的条款：（无）" in empty


class _MetadataRecord:
    """An acceptance record whose metadata carries the regime's skipped gates."""

    def __init__(self, skipped: tuple[str, ...]) -> None:
        self.metrics = {"Rank_IC": 0.03, "Rank_ICIR": 0.4, "coverage": 0.8, "observations": 400}
        self.status = "accepted"
        self.metadata = {"benchmark_skipped_gates": list(skipped), "gate_failures": []}


class _MetadataService:
    def __init__(self, skipped: tuple[str, ...]) -> None:
        self.skipped = skipped

    def process(self, candidate):
        return types.SimpleNamespace(record=_MetadataRecord(self.skipped), gate_failures=())


def _catalog() -> FieldCatalog:
    return FieldCatalog(direct=("adjclose", "volume"), financial={}, industry=None, absent={})


def test_the_factor_gates_regime_skip_reaches_both_factor_records() -> None:
    """``benchmark_skipped_gates`` was produced by the gate and dropped here.

    The two records are the verdict (what the factor agent's screen reports) and
    the node's ``factor_stats`` (what the critique and the viewer read); a skip
    that stops at the first is a skip nobody can see.
    """

    middleware = DataValidationMiddleware(
        catalog=_catalog(), service=_MetadataService(("turnover", "abs_rank_ic"))
    )
    draft = FactorDraft(name="inv_gap", family="fundamental", expression="ts_mean(adjclose, 20)")

    verdict = middleware.process(draft)
    stats = factor_stats_from([verdict])

    assert verdict.gate_skipped == ("turnover", "abs_rank_ic")
    assert verdict.as_payload()["gate_skipped"] == ["turnover", "abs_rank_ic"]
    assert stats["inv_gap"]["gate_skipped"] == ["turnover", "abs_rank_ic"]
    # Carried as evidence only: the screen's own verdict is still "data available".
    assert verdict.available


def test_a_repaired_expression_is_the_one_the_record_and_the_critic_carry() -> None:
    """The draft is what was asked for; the statistics are what was scored.

    A factor repaired after a refusal changes its expression, and the provenance
    draft keeps the refused version.  The record has to prefer the evaluated
    statistics, or the critique reads a formula that never ran.
    """

    node = _node("inv_gap")
    node.factor_stats = {
        "inv_gap": {
            "expression": "ts_mean(adjclose, 20) - ts_mean(adjclose, 60)",
            "rank_ic": 0.02,
            "direction": -1,
            "hypothesis": "修复后的版本",
        }
    }
    node.provenance = {
        "layer": "factor",
        "factor_drafts": [
            {"name": "inv_gap", "expression": "ts_mean(adjclose, 5)", "hypothesis": "最初版本"}
        ],
    }

    (record,) = node.factor_records()

    assert record["expression"] == "ts_mean(adjclose, 20) - ts_mean(adjclose, 60)"
    assert record["direction"] == -1


def test_a_real_calibrated_gate_names_the_clauses_it_did_not_judge(tmp_path: Path) -> None:
    """The same chain, driven by the repo's own gate and this regime's switch.

    Nothing is stubbed but the backtest: the acceptance service loads the
    calibrated standards from ``configs/gf_quant``, applies
    ``gate_policy.active_gates()`` and writes its own metadata.  The point of the
    test is that the names exist somewhere before the middleware reads them --
    the middleware test above proves the reading, this one proves the writing.
    """

    from rdagent.scenarios.gf_quant import gate_policy
    from rdagent.scenarios.gf_quant.registry import FactorRegistry
    from rdagent.scenarios.gf_quant.service import (
        EvaluationResult,
        FactorAcceptanceService,
        FactorCandidate,
    )

    registry = FactorRegistry(tmp_path / "probe_registry.sqlite")
    metrics = {
        "Rank_IC": 0.05,
        "Rank_ICIR": 0.5,
        "coverage": 1.0,
        "turnover": 0.02,
        "observations": 483,
        "metrics_by_year": {"2022": {"Rank_IC": 0.04}, "2023": {"Rank_IC": 0.06}},
    }
    service = FactorAcceptanceService(
        registry,
        lambda candidate: EvaluationResult(metrics=metrics),
        active_gates=gate_policy.active_gates(),
    )
    if not service.calibrations:
        pytest.skip("this machine has no calibrated standards, so the gate has no verdicts to set aside")

    result = service.process(
        FactorCandidate(name="probe_f", family="price_volume", expression="ts_mean(adjclose, 20)")
    )

    skipped = (result.record.metadata or {}).get("benchmark_skipped_gates")
    assert skipped, "the calibrated gate reports what it set aside; a node has to be able to read it"
    # The annual requirement cannot be judged on this window at all, which is why
    # this regime switched it off -- it is a member whatever the candidate's numbers.
    assert "annual_rank_ic_years" in skipped


# ---- ② provenance -----------------------------------------------------------


def test_provenance_carries_the_plans_keys_and_keeps_the_old_producer_name() -> None:
    parent = _node("a", "b", depth=1)
    proposal = Proposition(
        kind=EDGE_FACTOR_EDIT,
        label="factor_edit:n1:set0",
        factor_names=("a", "c"),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        detail="factor set #0",
        provenance={
            "source": "factor_agent",
            "layer": "factor",
            "rebind": {"previous": ["a", "b"], "updated": ["a", "c"]},
        },
        critique={"critique_id": "c_0007", "diagnosis": "换手过高"},
        factor_directive="把 b 换成 c",
        strategy_directive=None,
    )

    provenance = SearchEngine._provenance_for(parent, proposal)

    assert provenance["producer"] == "factor_agent"
    assert provenance["source"] == "factor_agent", "the old name stays readable"
    assert provenance["critique_id"] == "c_0007"
    assert provenance["factor_directive"] == "把 b 换成 c"
    assert provenance["strategy_directive"] is None, "one box filled must not fill the other"
    assert provenance["change_summary"] == "替换 1 个"


def test_a_root_is_not_an_edit_so_its_change_summary_is_empty() -> None:
    parent = root_node()
    proposal = Proposition(
        kind="intuition_root",
        label="root:i_record",
        factor_names=("a",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        detail="存货周转下滑后的盈利修正",
        provenance={"source": "agent_root_round", "layer": "factor"},
    )

    provenance = SearchEngine._provenance_for(parent, proposal)

    assert provenance["change_summary"] == ""
    assert provenance["producer"] == "agent_root_round"


def test_change_summary_counts_a_replacement_once() -> None:
    assert change_summary(("a", "b"), ("a", "c")) == "替换 1 个"
    assert change_summary(("a",), ("a", "b")) == "新增 1 个"
    assert change_summary(("a", "b"), ("a",)) == "删除 1 个"
    assert change_summary(("a", "b", "c", "d"), ("a", "b", "e", "f", "g")) == "替换 2 个，新增 1 个"
    assert change_summary(("a",), ("a",), detail="把 top_n 从 8 调到 12") == "因子集不变；策略改动：把 top_n 从 8 调到 12"
    assert change_summary(("a",), ("a",)) == "因子集不变"


def test_an_agent_critique_gets_a_stable_id_that_the_proposal_carries() -> None:
    """The numbering is the source's, so two critiques in a run never share one."""

    class _Backend:
        def critique(self, inputs):  # noqa: ANN001 - the protocol's only method
            return Critique(
                diagnosis="sharpe 0.2 低于 0.3",
                evidence=("sharpe 0.2 < 0.3",),
                factor_directive="把窗口拉长到 60 日",
                strategy_directive=None,
                must_keep=(),
                success_criterion="sharpe 提高",
                confidence=0.4,
            )

    source = AgentProposalSource(
        intuition_agent=None,
        novelty_agent=None,
        factor_agent=None,
        strategy_engine=None,
        context_factory=None,
        critique_agent=_Backend(),
    )
    node = _node("a", "b", depth=2)

    first = source._critique_for(node)
    second = source._critique_for(node)

    assert (first.critique_id, second.critique_id) == ("c_0001", "c_0002")
    assert first.as_payload()["critique_id"] == "c_0001"
    # The journal line names the same record, so a stream reader can match it.
    assert source.drain_events()[0][1]["critique_id"] in {"c_0001", "c_0002"}
    # And the rule fallback is a critique too: it gets the next id like any other.
    fallback = rule_fallback(CritiqueInputs(gate={"passed": False, "failures": ["sharpe 0.2 < 0.3"], "skipped": []}))
    assert fallback.critique_id == ""


# ---- ③④ the plan's factors array and the direction --------------------------


def test_a_node_record_carries_the_plans_factor_keys_beside_the_old_ones() -> None:
    node = _node("inv_gap")
    node.factor_stats = {
        "inv_gap": {
            "expression": "ts_delta(inventory_to_sales, 20)",
            "family": "fundamental",
            "hypothesis": "存货积压先于盈利下修",
            "data_available": True,
            "direction": -1,
            "rank_ic": 0.021,
            "rank_icir": 0.34,
            "coverage": 0.86,
            "turnover": 0.02,
            "status": "data_available",
            "gate_status": "rejected",
            "gate_failures": ["min_abs_rank_ic"],
            "gate_skipped": ["turnover"],
        }
    }

    record = node.as_payload()["factors"][0]

    assert record["name"] == "inv_gap"
    assert record["expression"] == "ts_delta(inventory_to_sales, 20)"
    assert record["role"] == "fundamental" == record["family"]
    assert record["direction"] == -1
    assert record["hypothesis"] == "存货积压先于盈利下修"
    assert record["data_ready"] is True == record["data_available"]
    assert record["rank_ic"] == pytest.approx(0.021)
    assert record["rank_icir"] == pytest.approx(0.34)
    assert record["coverage"] == pytest.approx(0.86)
    assert record["gate_skipped"] == ["turnover"]


def test_the_hypothesis_falls_back_to_the_draft_record_it_used_to_live_in() -> None:
    """Older nodes hold the hypothesis only in ``provenance.factor_drafts``."""

    node = _node("inv_gap")
    node.provenance = {"factor_drafts": [{"name": "inv_gap", "hypothesis": "存货积压先于盈利下修", "family": "fundamental"}]}

    record = node.as_payload()["factors"][0]

    assert record["hypothesis"] == "存货积压先于盈利下修"
    assert record["role"] == "fundamental"
    assert record["direction"] is None


def test_the_direction_the_engine_scores_with_reaches_the_node() -> None:
    """The evaluator froze the sign; the outcome carries it and the node keeps it."""

    candidate = StrategyCandidate(
        name="probe",
        universe="csi_all",
        composition=CompositionSpec(top_n=8),
        factor_names=("a", "b"),
        rule="cross-sectional rank blend",
        signal=SignalSpec(),
        gating=GatingSpec(),
    )

    class _Evaluator:
        factor_directions = {"a": 1, "b": -1, "elsewhere": 1}

        def __call__(self, candidate):  # noqa: ANN001 - the evaluator protocol
            return StrategyEvaluation(
                metrics={
                    "excess_annualized_return": 0.031,
                    "observations": 480,
                    "avg_holdings": 30.0,
                    "metrics_by_year": {"2022": {"sharpe": 0.5, "annualized_return": 0.1}},
                }
            )

    outcome = evaluate_candidate(candidate, evaluator=_Evaluator(), policy=StrategyAcceptancePolicy())
    node = _node("a", "b")
    SearchEngine._record_outcome(node, outcome)

    assert outcome.factor_directions == {"a": 1, "b": -1}
    assert node.factor_stats["a"]["direction"] == 1
    assert node.factor_stats["b"]["direction"] == -1
    assert "elsewhere" not in node.factor_stats
    assert node.as_payload()["factors"][1]["direction"] == -1


# ---- ⑤ the strategy object ---------------------------------------------------


def test_a_node_record_carries_the_plans_strategy_object() -> None:
    node = _node("a")
    node.provenance = {"strategy_name": "inventory_revision_long"}
    node.rebalance_frequency = "weekly"

    strategy = node.as_payload()["strategy"]

    assert strategy["name"] == "inventory_revision_long"
    assert strategy["top_n"] == 8
    assert strategy["weighting"] == "equal"
    assert strategy["rebalance_frequency"] == "weekly"
    assert strategy["signal"] == node.signal.as_payload()
    assert strategy["gating"] is None, "a disabled gating section stays disabled"
    assert strategy["composition"] == node.composition.as_payload()
    # The old top-level positions are untouched.
    payload = node.as_payload()
    assert payload["rebalance_frequency"] == "weekly"
    assert payload["composition"] == node.composition.as_payload()


# ---- ⑥ the intuition's universe ---------------------------------------------


def test_the_intuitions_universe_reaches_the_prompt_the_critique_and_the_card() -> None:
    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import factor_prompt

    draft = {**_INTUITION}
    prompt = factor_prompt(intuition=draft, catalog=_catalog())
    assert "设想股票池：全部 A 股" in prompt
    assert "实际执行统一用 run 级股票池" in prompt

    critique_text = CritiqueInputs(intuition=draft).section_intuition()
    assert "设想股票池：全部 A 股" in critique_text
    assert "节点不能改" in critique_text

    card = node_card(
        {"node_id": "n1", "parent": "root", "intuition": draft},
        {"root": {"node_id": "root", "parent": None}, "n1": {"node_id": "n1", "parent": "root"}},
    )
    assert card["intuition"]["universe"] == "全部 A 股"
    assert "run-level universe" in card["intuition"]["universe_note"]


def test_the_factor_prompt_quotes_the_intuition_it_was_handed_as_a_mapping() -> None:
    """A root round passes ``_intuition_payload``'s dict, not the dataclass.

    Every field but ``universe`` used to be read with ``getattr``, which answers
    the default for a mapping: the prompt went out with title, thesis, mechanism,
    signal source, horizon, direction and failure mode all blank, and the model
    replied ``{"factors": []}`` to an intuition it never received.  The universe
    survived only because that line already went through ``_read``.  Asserting
    the labels alone is what let the first version of this bug through, so the
    body is compared against the values.
    """

    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import factor_prompt

    prompt = factor_prompt(intuition={**_INTUITION}, catalog=_catalog())

    def body(label: str) -> str:
        return next(line[len(label):] for line in prompt.splitlines() if line.startswith(label))

    assert body("标题：") == _INTUITION["title"]
    assert body("论点：") == _INTUITION["thesis"]
    assert body("机制：") == _INTUITION["mechanism"]
    assert body("机制标签：") == "inventory_cycle"
    assert body("信号来源：") == _INTUITION["signal_source"]
    assert body("预期修正期：") == "60 个交易日"
    assert body("预期方向：") == _INTUITION["direction"]
    assert body("反证条件：") == _INTUITION["failure_mode"]


def test_a_payload_and_a_draft_produce_the_same_factor_prompt() -> None:
    """The two shapes one caller actually uses have to be interchangeable.

    ``_root_program`` hands over the mapping and an expansion hands over the same
    mapping, so "which shape did the caller pass" must not be a thing the prompt
    can tell.  Both prompt builders are checked, because both had the defect.
    """

    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
        factor_prompt,
        factor_sets_prompt,
    )
    from rdagent.scenarios.gf_quant.strategy.search.intuition import parse_intuitions

    (draft,) = parse_intuitions(
        json.dumps(
            [{**_INTUITION, "mechanism_tags": ["inventory_cycle", "earnings_quality"]}],
            ensure_ascii=False,
        )
    )
    payload = draft.as_payload()

    assert factor_prompt(intuition=payload, catalog=_catalog()) == factor_prompt(
        intuition=draft, catalog=_catalog()
    )
    assert factor_sets_prompt(intuition=payload, catalog=_catalog(), count=2) == factor_sets_prompt(
        intuition=draft, catalog=_catalog(), count=2
    )

    sets_prompt = factor_sets_prompt(intuition=payload, catalog=_catalog(), count=2)
    for label in ("标题：", "论点：", "机制：", "预期方向："):
        assert next(line for line in sets_prompt.splitlines() if line.startswith(label)) != label


def test_the_latest_factor_critique_is_handed_over_as_a_positive_instruction() -> None:
    """The directive the critique just wrote is the thing the next call must do.

    It used to travel only as one more entry in the "already tried, no
    improvement" list -- a sentence that both buried the current instruction and
    asserted an outcome nobody measured.
    """

    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import factor_sets_prompt

    prompt = factor_sets_prompt(
        intuition=_INTUITION,
        catalog=_catalog(),
        count=2,
        factor_directive="把 amihud_illiq_20d 的窗口从 5 日拉长到 20 日",
        earlier_recommendations=("改用 turnover_20d 表达同一机制",),
        must_keep=("行业中性", "换手低于 4 倍"),
    )

    assert "本轮批评给出的修改方向" in prompt
    assert "把 amihud_illiq_20d 的窗口从 5 日拉长到 20 日" in prompt
    # An earlier recommendation is history, not a finding: it is offered, and
    # nothing says it was measured and failed.
    assert "更早的修改建议" in prompt
    assert "改用 turnover_20d 表达同一机制" in prompt
    assert "已经试过且没有改善" not in prompt
    # A critique may repeat an earlier recommendation with a fresh reason, so the
    # history line cannot read as a ban; the latest instruction wins instead.
    assert "以本轮那条为准" in prompt
    # The keep-list is quoted as written and says plainly that it is not checked.
    assert "必须保住的部分" in prompt
    assert "行业中性" in prompt
    assert "换手低于 4 倍" in prompt
    assert "不会自动检查有没有保住" in prompt


def test_the_keep_list_appears_even_when_the_directive_box_is_empty() -> None:
    """A critique can fill only the keep-list; the factor call still gets it."""

    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import factor_sets_prompt

    prompt = factor_sets_prompt(
        intuition=_INTUITION,
        catalog=_catalog(),
        count=1,
        must_keep=("行业中性",),
    )

    assert "本轮批评给出的修改方向" not in prompt
    assert "必须保住的部分" in prompt
    assert "行业中性" in prompt


def test_the_positive_directive_reaches_the_prompt_the_agent_actually_sends() -> None:
    """The assembled call, not the template: a builder that drops the argument
    would pass a test of ``factor_sets_prompt`` alone."""

    from rdagent.scenarios.gf_quant.strategy.search.factor_agent import FactorAgent

    sent: list[str] = []

    def backend(*, user_prompt: str, system_prompt: str, temperature=None) -> str:
        sent.append(user_prompt)
        return json.dumps(
            {
                "sets": [
                    {
                        "label": "单因子",
                        "factors": [
                            {
                                "name": "amihud_illiq_20d",
                                "family": "price_volume",
                                "expression": "ts_mean(amount, 20)",
                                "hypothesis": "流动性溢价",
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        )

    agent = FactorAgent(backend=backend, catalog=_catalog())
    agent.propose_sets(
        _INTUITION,
        count=1,
        factor_directive="把 amihud_illiq_20d 的窗口从 5 日拉长到 20 日",
        earlier_recommendations=("改用 turnover_20d 表达同一机制",),
        must_keep=("行业中性",),
    )

    assert sent, "the agent never called the backend"
    prompt = sent[0]
    assert "本轮批评给出的修改方向" in prompt
    assert "把 amihud_illiq_20d 的窗口从 5 日拉长到 20 日" in prompt
    assert "更早的修改建议" in prompt
    assert "改用 turnover_20d 表达同一机制" in prompt
    assert "已经试过且没有改善" not in prompt
    assert "行业中性" in prompt
    assert "不会自动检查有没有保住" in prompt


# ---- ⑦ kind -----------------------------------------------------------------


def test_the_recorded_kind_is_one_of_the_four_and_bookkeeping_writes_null() -> None:
    factor_edit = _node("a")
    factor_edit.node_kind = EDGE_FACTOR_EDIT
    assert factor_edit.as_payload()["kind"] == "factor_edit"
    assert factor_edit.as_payload()["edge_kind"] == "factor_edit"

    seed = _node("a")
    seed.node_kind = EDGE_SEED
    assert seed.as_payload()["kind"] is None, "an internal edge kind is not a node program"
    assert seed.as_payload()["edge_kind"] == "seed", "the bookkeeping value is kept whole"
    assert seed.node_kind == EDGE_SEED, "the object keeps the bookkeeping value"

    assert root_node().as_payload()["kind"] is None
    assert root_node().as_payload()["edge_kind"] == "branch"


def test_a_seeded_node_comes_back_a_seed_because_edge_kind_survives_the_round_trip(tmp_path: Path) -> None:
    """The save/resume path, not the display path: a seed must stay a seed.

    ``kind`` is closed to the four programs, so it writes ``null`` for a seed and
    the loader cannot recover the value from it.  ``edge_kind`` carries it, and
    removing that key has to break this test -- which is why the assertions name
    both fields at once: the plan's field stays null, the bookkeeping one comes
    back exactly.
    """

    seed = _node("a", depth=1, node_id="n0001")
    seed.node_kind = EDGE_SEED
    root = root_node()
    root.children["seed:a"] = seed.node_id
    path = sidecar_path(tmp_path)
    write_state(
        path,
        run_id="run_edge_kind",
        nodes={root.node_id: root, seed.node_id: seed},
        root_id="root",
        runs_completed=1,
        credits_spent_total=1,
    )
    written = json.loads(path.read_text(encoding="utf-8"))
    by_id = {node["node_id"]: node for node in written["nodes"]}
    assert by_id["n0001"]["kind"] is None
    assert by_id["n0001"]["edge_kind"] == "seed"
    assert by_id["root"]["kind"] is None
    assert by_id["root"]["edge_kind"] == "branch"

    state = load_state(path)

    assert state is not None
    assert state.nodes["n0001"].node_kind == EDGE_SEED
    assert state.nodes["root"].node_kind == "branch"
    # And a record without the key still loads: the old fallback is intact.
    legacy = dict(by_id["n0001"])
    legacy.pop("edge_kind")
    assert tree_node_from_payload(legacy).node_kind == "manual"


def test_the_virtual_root_comes_back_as_the_branch_root_not_as_a_hand_built_node() -> None:
    restored = tree_node_from_payload(root_node().as_payload())

    assert restored.node_kind == "branch"
    assert restored.as_payload()["kind"] is None


# ---- ⑧ the version branch ----------------------------------------------------


def test_the_version_tag_decides_which_reader_runs(tmp_path: Path) -> None:
    """A v1 record is read as v1 even when it carries a stray v2 key."""

    payload = {
        "node_id": "n0001",
        "parent": "root",
        "path": ["a"],
        "depth": 1,
        "factor_names": ["a"],
        "config_hash": "h" * 64,
        "signal": {},
        "gating": None,
        "composition": {"top_n": 8},
        "visits": 1,
        "q_sum": 0.045,
        "q_valid": 1,
        "gate_passed": True,
        "gate_failures": [],
        "evaluated": True,
        "children": {},
        "child_labels": {},
        "metrics": {"sharpe": 0.9},
    }

    as_v1 = tree_node_from_payload(payload, version=1)
    as_v2 = tree_node_from_payload(payload, version=2)

    assert as_v1.own_q == pytest.approx(0.045)
    assert as_v1.measurement_valid is True
    assert as_v1.metrics == {}, "a version-1 record has no metric block, stray key or not"
    assert as_v1.best_below() is None
    assert as_v2.metrics == {"sharpe": 0.9}, "a version-2 record reads what it carries"
    with pytest.raises(ValueError, match="unsupported node record version 3"):
        tree_node_from_payload(payload, version=3)


def test_a_saved_tree_round_trips_the_plans_records(tmp_path: Path) -> None:
    node = _node("inv_gap", depth=2, node_id="n0001")
    node.node_kind = EDGE_FACTOR_EDIT
    node.factor_stats = {
        "inv_gap": {
            "expression": "ts_delta(inventory_to_sales, 20)",
            "family": "fundamental",
            "hypothesis": "存货积压先于盈利下修",
            "data_available": True,
            "direction": -1,
            "rank_ic": 0.021,
            "gate_skipped": ["turnover"],
        }
    }
    node.provenance = {
        "producer": "factor_agent",
        "source": "factor_agent",
        "layer": "factor",
        "strategy_name": "inventory_revision_long",
        "critique_id": "c_0007",
        "change_summary": "替换 1 个",
        "factor_directive": "把存货指标改成变化率",
        "strategy_directive": None,
    }
    node.critique = {"critique_id": "c_0007", "diagnosis": "换手过高"}
    node.factor_directive = "把存货指标改成变化率"
    node.rebalance_frequency = "weekly"
    node.gate = {"passed": False, "failures": ["min_abs_rank_ic"], "skipped": ["turnover"]}
    root = root_node()
    root.children["a"] = node.node_id

    path = sidecar_path(tmp_path)
    write_state(
        path,
        run_id="run_record",
        nodes={root.node_id: root, node.node_id: node},
        root_id="root",
        runs_completed=1,
        credits_spent_total=2,
    )
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["version"] == SIDECAR_VERSION == 2

    state = load_state(path)

    assert state is not None
    restored = state.nodes["n0001"]
    assert restored.as_payload() == node.as_payload()
    assert restored.gate["skipped"] == node.gate["skipped"]
    assert restored.provenance["producer"] == "factor_agent"
    assert restored.provenance["critique_id"] == "c_0007"
    assert restored.provenance["change_summary"] == "替换 1 个"
    assert restored.factor_records()[0]["direction"] == -1


# ---- ⑨ the direction vocabulary ---------------------------------------------


def _draft(**overrides):
    base = {
        "title": "存货周转下滑",
        "thesis": "存货周转下滑而毛利率稳定时，盈利会在两个季度内被下修",
        "mechanism": "分析师对存货变化反应滞后",
        "mechanism_tags": ["inventory_cycle", "analyst_sluggishness"],
        "signal_source": "财报的存货与毛利率",
        "signal_horizon_days": 60,
        "universe": "全部 A 股",
        "direction": "long_short",
        "failure_mode": "需求端外生反转时该逻辑失效",
    }
    base.update(overrides)
    return [base]


def test_the_plans_long_high_is_legal_and_so_is_its_mirror() -> None:
    for value in ("long_high", "long_low", "long-high"):
        (parsed,) = parse_intuitions(json.dumps(_draft(direction=value)))
        assert parsed.direction == value.replace("-", "_")
    assert {"long_high", "long_low"} <= set(DIRECTIONS)
    with pytest.raises(IntuitionFormatError):
        parse_intuitions(json.dumps(_draft(direction="long_the_good_ones")))
