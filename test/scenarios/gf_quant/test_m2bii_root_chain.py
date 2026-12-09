"""M2b-ii: the four-agent root chain, the field vocabulary, and the cadences.

Four separable things are under test:

* **the chain** -- intuition -> novelty -> factor -> strategy, producing roots
  that carry a complete program, with a scripted model so the assertions are
  about the wiring rather than about any model's output;
* **the field vocabulary** -- the fields the prompt may name are the fields the
  cache can serve, and a draft naming an unavailable field is refused with that
  reason instead of failing inside the evaluator;
* **the cadences** -- five of them, one per strategy, the decision calendar
  choosing the dates each implies, and the factor panel still computed on the
  full cached history;
* **the absence of a screen** -- Rank_IC and Rank_ICIR are computed and written,
  and no step reads them to accept or reject anything.  That one is written as an
  equality between two runs whose factors differ only in how well they predict,
  because a test that merely checked the numbers were present would pass on an
  implementation that also screened on them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.proposal import LLMStrategyProposalEngine
from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.critique import CritiqueAgent
from rdagent.scenarios.gf_quant.strategy.search.data_cache import SearchDataCache, synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.evaluator import LocalBacktestEvaluator
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    DataValidationMiddleware,
    FactorAgent,
    FactorDraft,
    FactorVerdict,
    factor_bounds,
    fields_in,
    parse_factors,
    unavailable_fields,
)
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import (
    FieldCatalog,
    field_catalog,
    financial_table_fields,
    render_prompt_block,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    IntuitionAgent,
    judge_backend,
    parse_intuitions,
)
from rdagent.scenarios.gf_quant.strategy.search.node_policy import (
    REBALANCE_FREQUENCIES,
    frequency_calendar,
    normalise_frequency,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import IntuitionMemory, NoveltyAgent
from rdagent.scenarios.gf_quant.strategy.search.runner import (
    build_strategy_context_factory,
    run_report,
    run_search,
)
from rdagent.scenarios.gf_quant.strategy.search.sidecar import load_state
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    MAX_FACTORS,
    TreeNode,
    configuration_hash,
)

# Fixture sizes are the smallest that still satisfy every assertion below, since
# this file runs at each milestone.  Four constraints set them:
#
# * the evaluation window must hold at least ``MIN_MEASUREMENT_OBSERVATIONS``
#   (60) daily observations or ``own_q`` is None and a root stops being a
#   reading; 2023-04-03..2023-10-31 holds about 150;
# * the cache must carry a full 20-day factor window before that window opens,
#   which is what the January start buys (about 60 trading days of warm-up);
# * monthly must still exceed quarterly as a decision calendar (7 month-ends
#   against 2 quarter-ends) and the two orders must differ, which one quarter
#   would not show;
# * twelve names keep ``top_n`` = 8 a selection rather than the whole
#   cross-section.
SYMBOLS = [f"S{index:03d}.XSHE" for index in range(12)]
DATES = pd.bdate_range("2023-01-02", "2023-10-31")
WINDOW = ("2023-04-03", "2023-10-31")


# ---- fixtures ---------------------------------------------------------------


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> SearchDataCache:
    root = tmp_path_factory.mktemp("m2bii_cache")
    return synthetic_cache(root, symbols=SYMBOLS, dates=DATES, seed=31)


def _draft(index: int, tags: list[str] | None = None) -> dict[str, Any]:
    return {
        "title": f"第{index}号机制：营运资本错配",
        "thesis": f"第{index}号：营运资本占收入的比重上升时，未来两季度的毛利率往往下滑，市场对这一点反应迟缓。",
        "mechanism": (
            f"营运资本占用上升意味着现金被存货和应收吸收，经营性现金流的质量下降，"
            f"而分析师往往到下一期报表才下调预期。{index}"
        ),
        "mechanism_tags": tags or ["earnings_quality", "inventory_cycle"],
        "signal_source": "财务报表",
        "signal_horizon_days": 120,
        "universe": "全部 A 股",
        "direction": "long_only",
        "failure_mode": "若营运资本上升的样本在随后两季毛利率没有系统性下滑，则此逻辑不成立。",
    }


DRAFTS = tuple(
    parse_intuitions(
        json.dumps([_draft(1), _draft(2, ["liquidity", "limits_to_arbitrage"])], ensure_ascii=False)
    )
)


def _factor(name: str = "mom_proxy_20", expression: str = "ts_mean(adjclose / ts_mean(adjclose, 20), 5)") -> dict[str, Any]:
    return {"name": name, "family": "price_volume", "expression": expression, "hypothesis": "价格相对自身均线"}


_CRITIQUE_TEMPLATE: dict[str, Any] = {
    "diagnosis": "读数与门槛的差距集中在因子侧",
    "evidence": ["材料里没有可引用的读数"],
    "factor_directive": "用 ts_mean 重写表达式",
    "strategy_directive": None,
    "must_keep": [],
    "success_criterion": "下一次回测的同一读数越过门槛",
    "confidence": 0.55,
}

#: A critique that breaks the contract on purpose: 1234.567 is not a reading of
#: any node, so the citation rule refuses it and the layer has to retry and then
#: fall back.  The other rules pass, so the refusal is attributable to exactly
#: one rule.
_INVALID_CRITIQUE: dict[str, Any] = dict(
    _CRITIQUE_TEMPLATE,
    diagnosis="这一版故意不合格",
    evidence=["换手 1234.567 倍过高"],
)


def _critique_answer(prompt: str) -> dict[str, Any]:
    """A critique that passes the contract, built *from the prompt*.

    Everything it quotes has to be something the node actually holds, and the only
    place this double can learn that is the material it was given.  So it reads,
    in order: the first ``- key: value`` metrics line; the first ``rank_ic=``
    reading; a number out of the gate block.  The directive names a token from the
    vocabulary block the prompt itself prints, which is the same tuple the contract
    checks against.  Hard-coding either would make the test pass or fail depending
    on what the synthetic cache happened to produce.
    """

    evidence: list[str] = []
    metrics = re.findall(r"^- ([a-z_]+): (-?\d+(?:\.\d+)?)$", prompt, flags=re.M)
    rank_ics = re.findall(r"rank_ic=(-?\d+(?:\.\d+)?)", prompt)
    # Sections one to six are the material and nothing else: the two glossaries,
    # the capability menu, the rules text and the worked example all carry numbers
    # of their own (252, the book-size rungs, 6.8 ...), and quoting one of those
    # would be exactly the violation the contract is there to catch.
    material = prompt.split("一、这条直觉", 1)[-1]
    for marker in ("读数口径", "七、这一轮可用的因子侧能力"):
        material = material.split(marker, 1)[0]
    material_numbers = re.findall(r"-?\d+(?:\.\d+)?", material)
    if metrics:
        evidence = [f"{metrics[0][0]} {metrics[0][1]} 是当前读数"]
    elif rank_ics:
        evidence = [f"rank_ic {rank_ics[0]} 是当前读数"]
    elif material_numbers:
        evidence = [f"材料里的读数 {material_numbers[0]} 与门槛仍有距离"]
    else:
        evidence = ["材料里没有可引用的读数"]

    tokens: list[str] = []
    fields = re.search(r"可用字段（[^\n]*）：([^\n]+)", prompt)
    if fields is not None:
        tokens = [token.strip() for token in fields.group(1).split("、") if token.strip()]

    answer = dict(_CRITIQUE_TEMPLATE)
    answer["evidence"] = evidence
    answer["factor_directive"] = (
        f"重写 {tokens[0]} 的表达式" if tokens else "重写因子集的表达式"
    )
    return answer


class ScriptedBackend:
    """One answer per prompt shape, with the temperature each call received.

    The shapes are matched on text specific to each agent.  An earlier version
    matched ``"经济直觉"`` for the intuition batch first, and the factor prompt --
    which opens with 「把下面这一条 A 股经济直觉实现成因子表达式集合」 -- contains
    that string too, so a factor call was answered with an intuition batch and
    the factor agent reported "no draft" as if the model had failed.  The match
    below is specific, and an unrecognised prompt raises rather than falling
    through to the strategy answer.
    """

    def __init__(
        self,
        *,
        factors: list[dict[str, Any]] | None = None,
        frequency: str = "weekly",
        bad_critique: bool = False,
    ) -> None:
        self.factors = list(factors) if factors is not None else [_factor(), _factor("turnover_pressure_20", "ts_mean(turnover, 20)")]
        self.frequency = frequency
        self.temperatures: dict[str, Any] = {}
        self.prompts: dict[str, str] = {}
        self.calls = 0
        #: How many times the critique prompt arrived.  The count is what proves
        #: the critique layer is really being exercised: a source that silently
        #: falls back would leave this at zero while every other assertion stayed
        #: green.
        self.critique_calls = 0
        #: When set, the critique answer breaks the contract on purpose so the
        #: retry-then-fallback path can be asserted instead of skipped.
        self.bad_critique = bad_critique

    def build_messages_and_create_chat_completion(
        self, *, user_prompt: str, system_prompt: str, json_mode: bool = True, temperature=None, **_
    ) -> str:
        self.calls += 1
        if "请提出" in user_prompt and "经济直觉" in user_prompt:
            self.temperatures["intuition"] = temperature
            self.prompts["intuition"] = user_prompt
            return json.dumps(
                [_draft(1), _draft(2, ["liquidity", "limits_to_arbitrage"])], ensure_ascii=False
            )
        if "判定口径" in user_prompt and "直觉草稿" in user_prompt:
            # Two markers, not one: the critique prompt describes the acceptance
            # policy and therefore also says 判定口径.  On the single marker this
            # branch answered the critique with an empty verdict list, the critique
            # parser refused it, and every assertion here passed against the rule
            # fallback while the critique layer had never been asked anything.
            self.temperatures["judge"] = temperature
            self.prompts["judge"] = user_prompt
            ids = [
                line.split("id=")[1].split("）")[0]
                for line in user_prompt.splitlines()
                if "草稿 " in line and "id=" in line
            ]
            return json.dumps(
                [
                    {"intuition_id": iid, "verdict": "novel", "nearest_id": "", "reason": "ok", "steer": ""}
                    for iid in ids
                ],
                ensure_ascii=False,
            )
        if "完整因子集" in user_prompt:
            # M3's expansion prompt asks for several complete sets in one call.
            self.temperatures["factor"] = temperature
            self.prompts["factor"] = user_prompt
            return json.dumps(
                {"sets": [{"label": "scripted", "factors": list(self.factors)}]}, ensure_ascii=False
            )
        if "因子表达式集合" in user_prompt:
            self.temperatures["factor"] = temperature
            self.prompts["factor"] = user_prompt
            return json.dumps({"factors": list(self.factors)}, ensure_ascii=False)
        if "你要批评" in user_prompt:
            self.critique_calls += 1
            self.temperatures["critique"] = temperature
            self.prompts["critique"] = user_prompt
            return json.dumps(
                _critique_answer(user_prompt) if not self.bad_critique else _INVALID_CRITIQUE,
                ensure_ascii=False,
            )
        if "Design one" in user_prompt or "portfolio strategy" in user_prompt:
            self.temperatures["strategy"] = temperature
            self.prompts["strategy"] = user_prompt
            # The factor list ends at the first blank line.  A revision prompt
            # carries the critique and the executed spec after it, so parsing up
            # to the "Prior trials" heading would swallow both.
            factors_text = user_prompt.split("Available frozen factors:", 1)[1].strip()
            available = json.loads(factors_text.split("\n\n", 1)[0])
            return json.dumps(
                {
                    "name": "scripted_strategy",
                    "hypothesis": "价格与换手共同描述短期压力",
                    "factor_names": [item["name"] for item in available],
                    "rule": "cross-sectional rank blend",
                    "top_n": 8,
                    "weighting": "equal",
                    "rebalance_frequency": self.frequency,
                },
                ensure_ascii=False,
            )
        raise AssertionError(f"ScriptedBackend saw an unrecognised prompt: {user_prompt[:120]!r}")


class _Service:
    """An acceptance service whose verdicts carry the metrics a test dictates."""

    def __init__(
        self,
        metrics: dict[str, Any],
        *,
        status: str = "accepted",
        gate_failures: tuple[str, ...] = (),
    ) -> None:
        self.metrics = metrics
        self.status = status
        self.gate_failures = tuple(gate_failures)
        self.seen: list[Any] = []

    def process(self, candidate: Any) -> Any:
        self.seen.append(candidate)
        record = type("Record", (), {})()
        record.metrics = dict(self.metrics)
        record.status = self.status
        record.name = candidate.name
        return type("Result", (), {"record": record, "gate_failures": self.gate_failures})()


class _HashEmbedder:
    """Deterministic unit vectors for the novelty gate's retrieval, no network.

    Unrelated texts hash to near-orthogonal directions, which is what a real
    embedding looks like; the fake measures nothing, it only lets the retrieval
    path run without an endpoint.
    """

    def __init__(self, *, dimensions: int = 64) -> None:
        self.model = "fake-embedding"
        self.dimensions = dimensions
        self.batch_size = 8
        self.calls = 0

    def vector(self, text: str) -> list[float]:
        import hashlib

        import numpy as np

        seed = int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16], 16)
        raw = np.random.default_rng(seed).normal(size=self.dimensions)
        return (raw / np.linalg.norm(raw)).tolist()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self.vector(text) for text in texts]

    def as_payload(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
            "calls": self.calls,
            "batches": self.calls,
            "texts_sent": 0,
            "cache_hits": 0,
            "retries": 0,
            "failures": 0,
            "last_error": "",
            "reason": None,
        }


def _agents(
    backend: Any,
    catalog: FieldCatalog,
    *,
    memory_path: Path,
    service: Any = None,
    strategy_engine: Any = None,
    context_factory: Any = None,
) -> AgentProposalSource:
    intuition_agent = IntuitionAgent(backend=backend, count=5)
    memory = IntuitionMemory(memory_path)
    novelty_agent = NoveltyAgent(
        memory,
        client=judge_backend(backend),
        regenerate=lambda draft: None,
        run_id="run_m2bii",
        embedder=_HashEmbedder(),
    )
    factor_agent = FactorAgent(backend=backend, catalog=catalog)
    if service is not None:
        factor_agent.validation = DataValidationMiddleware(  # type: ignore[attr-defined]
            catalog=catalog, service=service
        )
    return AgentProposalSource(
        intuition_agent=intuition_agent,
        novelty_agent=novelty_agent,
        factor_agent=factor_agent,
        strategy_engine=strategy_engine,
        context_factory=context_factory,
        # The critique layer is wired here rather than left ``None``: with no agent
        # the source silently falls back to the rules, and every assertion in this
        # file would pass while the M3 link had never been asked anything.
        critique_agent=CritiqueAgent(backend=backend),
        run_frequency="monthly",
        directions={},
        field_catalog=catalog,
    )


def _node_with(intuition: Any, factor_names: tuple[str, ...], *, provenance: dict[str, Any]) -> TreeNode:
    return TreeNode(
        node_id="n_probe",
        path=("root",),
        factor_names=factor_names,
        signal=intuition.signal,
        gating=intuition.gating,
        composition=intuition.composition,
        config_hash=configuration_hash(
            factor_names,
            signal=intuition.signal,
            gating=intuition.gating,
            composition=intuition.composition,
        ),
        depth=1,
        intuition=dict(intuition.intuition or {}),
        rebalance_frequency=intuition.rebalance_frequency,
        provenance=dict(provenance),
    )


# ---- the field catalogue ----------------------------------------------------


def test_the_catalogue_is_the_executor_vocabulary_filtered_by_the_cache(cache: SearchDataCache) -> None:
    """A field is offered only when the executor parses it and the cache holds it."""

    catalog = field_catalog(cache.root)
    assert "adjclose" in catalog.direct
    assert "volume" in catalog.direct
    assert "industry" not in catalog.direct  # the synthetic cache has no classification file
    assert "close" in catalog.absent  # the executor accepts it; this cache does not hold it
    for name in catalog.direct:
        assert (cache.root / f"{name}.parquet").is_file(), name


def test_the_catalogue_reads_financial_fields_from_the_table_itself(tmp_path: Path) -> None:
    """The pulled vocabulary is wider than any one table; the file is the truth."""

    frame = pd.DataFrame(
        {
            "dt": pd.to_datetime(["2023-04-30", "2023-04-30"]),
            "report": pd.to_datetime(["2023-03-31", "2023-03-31"]),
            "symbol": ["S000.XSHE", "S001.XSHE"],
            "factor": ["revenue", "cost_of_goods_sold"],
            "value": [1.0, 2.0],
        }
    )
    frame.to_parquet(tmp_path / "income.parquet", engine="pyarrow", index=False)
    assert financial_table_fields(tmp_path, "income") == (
        "income__cost_of_goods_sold",
        "income__revenue",
    )


def test_the_prompt_block_names_only_servable_fields(cache: SearchDataCache) -> None:
    block = render_prompt_block(field_catalog(cache.root))
    assert "adjclose" in block
    assert "pb" not in block, "a field the cache cannot serve must not reach the prompt"


def test_an_unavailable_field_is_refused_by_name_not_by_an_evaluator_crash(cache: SearchDataCache) -> None:
    catalog = field_catalog(cache.root)
    draft = FactorDraft(name="pb_rank", family="fundamental", expression="cs_rank(pb)")
    verdict = DataValidationMiddleware(catalog=catalog, service=_Service({})).process(draft)
    assert verdict.status == FactorVerdict.FIELD_UNAVAILABLE
    assert "pb" in verdict.reason


def test_fields_in_separates_operators_from_field_names() -> None:
    expression = "ts_mean( adjclose , 20) - YOY(income__revenue) + cs_rank(pb)"
    assert fields_in(expression) == ("adjclose", "income__revenue", "pb")
    catalog = FieldCatalog(direct=("adjclose",), financial={}, industry=None, absent={})
    assert unavailable_fields(expression, catalog) == ("income__revenue", "pb")


# ---- factor parsing and bounds ---------------------------------------------


def test_factor_bounds_are_one_to_the_tree_ceiling() -> None:
    assert factor_bounds() == (1, MAX_FACTORS)
    assert factor_bounds(99) == (1, MAX_FACTORS)


def test_parse_factors_accepts_one_factor_and_rejects_an_empty_set() -> None:
    one = parse_factors(
        json.dumps({"factors": [{"name": "a", "family": "price_volume", "expression": "ts_mean(volume, 5)"}]})
    )
    assert [draft.name for draft in one] == ["a"]
    with pytest.raises(Exception):
        parse_factors(json.dumps({"factors": []}))


def test_a_single_factor_working_set_still_gets_a_strategy() -> None:
    """One usable factor is enough for the strategy agent (plan 7.4 item 6).

    The strategy engine's lower bound was two before this stage; a root that
    survives the factor screen with a single factor still has to become a whole
    program, so a one-member working set must be proposable.  This is the only
    test that would notice the bound moving back to two -- every other payload
    in the suite carries two factors, so restoring the old bound would leave
    them all green.
    """

    composition = CompositionSpec(top_n=8)
    node = TreeNode(
        node_id="n_single",
        path=("root",),
        factor_names=("mom_proxy_20",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=composition,
        config_hash=configuration_hash(
            ("mom_proxy_20",), signal=SignalSpec(), gating=GatingSpec(), composition=composition
        ),
        depth=1,
    )
    context = build_strategy_context_factory(
        directions={},
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
    )(node)

    candidate = LLMStrategyProposalEngine(ScriptedBackend(factors=[_factor()]))(context)

    assert candidate.factor_names == ("mom_proxy_20",)


# ---- the chain -------------------------------------------------------------


def test_the_round_produces_one_root_per_surviving_intuition(cache: SearchDataCache, tmp_path: Path) -> None:
    backend = ScriptedBackend()
    source = _agents(
        backend, field_catalog(cache.root), memory_path=tmp_path / "i.sqlite", service=_Service({"Rank_IC": 0.01})
    )
    root_round = source.produce_round()

    assert len(root_round.drafts) == 2
    assert len(root_round.selected) == 2
    assert [outcome.became_a_root for outcome in root_round.outcomes] == [True, True]
    for outcome in root_round.outcomes:
        assert 1 <= len(outcome.factor_names) <= MAX_FACTORS
    assert backend.temperatures["judge"] == pytest.approx(0.2), "the judge must be built through judge_backend"
    assert backend.temperatures["intuition"] == pytest.approx(1.2)


def test_a_root_proposition_carries_its_whole_program(cache: SearchDataCache, tmp_path: Path) -> None:
    backend = ScriptedBackend()
    source = _agents(
        backend,
        field_catalog(cache.root),
        memory_path=tmp_path / "i.sqlite",
        service=_Service({"Rank_IC": 0.01}),
        strategy_engine=LLMStrategyProposalEngine(ScriptedBackend()),
        context_factory=build_strategy_context_factory(
            directions={}, evaluation_start=DATES[0].strftime("%Y-%m-%d"), evaluation_end=DATES[-1].strftime("%Y-%m-%d")
        ),
    )
    source.produce_round()
    roots = source.seed_roots(5)
    assert roots, "a round with surviving intuitions must yield roots"
    for root in roots:
        assert root.factor_names, "a root without factors could never be materialised"
        assert root.intuition and root.intuition.get("title")
        assert root.factor_stats, "the report needs the per-factor readings on the root"
        assert root.rebalance_frequency in REBALANCE_FREQUENCIES


def test_a_root_whose_factors_are_all_unavailable_produces_no_root(cache: SearchDataCache, tmp_path: Path) -> None:
    """Fewer than five roots is legitimate; a silently factor-less root is not."""

    backend = ScriptedBackend(
        factors=[{"name": "pb_rank", "family": "fundamental", "expression": "cs_rank(pb)", "hypothesis": "x"}]
    )
    source = _agents(
        backend, field_catalog(cache.root), memory_path=tmp_path / "i.sqlite", service=_Service({"Rank_IC": 0.01})
    )
    root_round = source.produce_round()
    assert len(root_round.selected) == 2
    assert root_round.roots == []
    assert all(outcome.refusal for outcome in root_round.outcomes)
    assert source.seed_roots(5) == []


def test_the_chain_run_produces_roots_and_spends_one_credit_each(cache: SearchDataCache, tmp_path: Path) -> None:
    """Two roots, and the ledger counts *distinct* configurations.

    The scripted factor agent answers every intuition with the same two factors,
    so the two roots carry one configuration and the engine's cache serves the
    second evaluation for free.  That is the engine's contract ("a configuration
    is paid for once"), not a defect of the chain, so the assertion is on the
    ledger against the number of distinct configurations -- and separately on the
    fact that both roots are evaluated.
    """

    backend = ScriptedBackend()
    run = run_search(
        cache=cache,
        sidecar_dir=tmp_path / "sidecar",
        total_credits=4,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        rebalance_frequency="monthly",
        agent_backend=backend,
        agent_embedder=_HashEmbedder(),
        memory_path=tmp_path / "i.sqlite",
        work_dir=tmp_path / "work",
        journal_enabled=False,
        max_nodes=20,
    )
    roots = [node for node in run.result.nodes if node.parent == "root"]
    assert len(roots) == 2
    # The strategy step must be answered by *this* backend.  It is built by the
    # runner when the caller does not supply one, and an engine built over the
    # repository's default backend instead meant every scripted run quietly made
    # a live model call -- two chain tests cost 426 s and 282 s that way.  A
    # registry key is cheap to assert and it is the only thing that would notice
    # the wiring reverting.
    #
    # ``critique`` is the M3 link.  It is asserted by *name* rather than by the
    # engine's outcome because a critique layer that quietly falls back leaves
    # every other assertion in this file green: the tree still grows, the credits
    # still add up, and the agent itself was never run.
    assert set(backend.prompts) == {"intuition", "judge", "factor", "strategy", "critique"}, (
        f"every agent must answer through the injected backend, saw {sorted(backend.prompts)}"
    )
    assert backend.critique_calls >= 1, "the critique layer must be asked through this backend"
    # The critique's material, end to end: group two has to carry the per-factor
    # coverage and turnover as values (a weak RankIC on 87% of the universe is a
    # different problem from the same RankIC on 8%), and group three has to carry
    # the node's structure with the values it holds -- including the cadence this
    # node runs at, which here is the strategy's choice and not the run default.
    critique_prompt = backend.prompts["critique"]
    assert re.search(r"coverage=-?\d+\.\d{4}", critique_prompt), critique_prompt[:600]
    assert re.search(r"turnover=-?\d+\.\d{4}", critique_prompt), critique_prompt[:600]
    assert "top_n=8" in critique_prompt
    assert "调仓频率：weekly" in critique_prompt
    for node in roots:
        assert node.factor_names
        assert node.intuition and node.intuition.get("title")
        assert node.node_kind == "intuition_root"
        assert node.rebalance_frequency in REBALANCE_FREQUENCIES
        assert node.evaluated
    assert all(node.own_q is not None for node in roots)
    assert run.result.ledger.spent == len({node.config_hash for node in roots}) == 1
    assert run.result.cache_hits == 1
    report = run_report(run)
    assert len(report["branches"]) == 2
    assert [leaf["node_id"] for leaf in report["leaves"]] == ["n0001", "n0002"]
    assert report["field_catalog"]["cache_root"] == str(cache.root)
    # M4: the run leaves the two artefacts beside the sidecar, and the report
    # covers exactly the leaves the sidecar holds.  A report that silently
    # dropped a leaf would still look complete from the report's side, so the
    # comparison is against the file the run actually wrote.
    assert run.report_json is not None and run.report_json.exists()
    assert run.report_markdown is not None and run.report_markdown.exists()
    written = json.loads(run.report_json.read_text(encoding="utf-8"))
    stored = load_state(run.sidecar)
    reported = {
        leaf["node_id"]
        for branch in written["branches"]
        for leaf in branch["leaves"] + branch["failed_leaves"]
    }
    assert reported == {node.node_id for node in stored.nodes.values() if not node.children}
    assert written["credits"]["reconciles"], written["credits"]
    # The factor gate's verdict travels as evidence and is read by nothing: these
    # roots are scored (own_q is asserted above) although this fixture's gate
    # rejects every factor on sample size, and the report has to say so per
    # factor.  The comparison is against the node rather than against a literal,
    # because the failure names belong to the gate, not to the report.
    stored_factors = {
        name: stats for node in roots for name, stats in (node.factor_stats or {}).items()
    }
    assert stored_factors, "the roots carry per-factor readings"
    assert any(
        stats.get("gate_status") == "rejected" for stats in stored_factors.values()
    ), "the fixture's gate must reject something for this assertion to mean anything"
    reported_factors = {
        factor["name"]: factor
        for branch in written["branches"]
        for leaf in branch["leaves"] + branch["failed_leaves"]
        for factor in leaf["factors"]
    }
    for name, stats in stored_factors.items():
        assert reported_factors[name]["gate_status"] == stats["gate_status"]
        assert reported_factors[name]["gate_failures"] == list(stats["gate_failures"])


def test_two_different_factor_sets_cost_two_credits(cache: SearchDataCache, tmp_path: Path) -> None:
    """The credit count follows distinct configurations, not root count.

    Four credits and two roots configured differently: both root evaluations are
    charged, giving two credits spent on the phase this test is about.  The run
    may go on to spend the other two on expansions (the scripted factor agent
    answers an edit with a fresh expression each time), so the assertion is on
    the two root nodes rather than on the ledger total.
    """

    class Varying(ScriptedBackend):
        def __init__(self) -> None:
            super().__init__()
            self.served = 0

        def build_messages_and_create_chat_completion(self, *, user_prompt: str, **kwargs: Any) -> str:
            if "因子表达式集合" in user_prompt:
                self.served += 1
                self.factors = [
                    _factor(f"v{self.served}_mom", f"ts_mean(adjclose / ts_mean(adjclose, {10 + self.served}), 5)"),
                ]
            return super().build_messages_and_create_chat_completion(user_prompt=user_prompt, **kwargs)

    run = run_search(
        cache=cache,
        sidecar_dir=tmp_path / "sidecar2",
        total_credits=4,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        rebalance_frequency="monthly",
        agent_backend=Varying(),
        memory_path=tmp_path / "i2.sqlite",
        work_dir=tmp_path / "work2",
        journal_enabled=False,
        max_nodes=20,
    )
    roots = [node for node in run.result.nodes if node.parent == "root"]
    assert len(roots) == 2
    assert len({node.config_hash for node in roots}) == 2
    assert all(node.evaluated for node in roots)
    assert run.result.cache_hits == 0


# ---- Rank_IC is written, never screened ------------------------------------


def test_rank_ic_is_written_onto_the_node_and_never_screens(cache: SearchDataCache, tmp_path: Path) -> None:
    """Two runs whose factors differ only in Rank_IC accept the same ones.

    The screen is data availability.  A factor with a near-zero Rank_IC is still
    data-available, still enters the root, and still has its Rank_IC written --
    that is the difference between "the number is reported" and "the number
    decides", and only a comparison between two runs can show it.
    """

    catalog = field_catalog(cache.root)
    good = _agents(
        ScriptedBackend(),
        catalog,
        memory_path=tmp_path / "good.sqlite",
        service=_Service({"Rank_IC": 0.11, "Rank_ICIR": 0.9}),
    )
    bad = _agents(
        ScriptedBackend(),
        catalog,
        memory_path=tmp_path / "bad.sqlite",
        service=_Service({"Rank_IC": 0.0001, "Rank_ICIR": 0.0}),
    )
    good_round = good.produce_round()
    bad_round = bad.produce_round()
    assert [outcome.factor_names for outcome in good_round.outcomes] == [
        outcome.factor_names for outcome in bad_round.outcomes
    ]
    assert all(outcome.became_a_root for outcome in bad_round.outcomes)
    good_payload = good_round.outcomes[0].as_payload()
    bad_payload = bad_round.outcomes[0].as_payload()
    assert good_payload["factor_verdicts"][0]["rank_ic"] == pytest.approx(0.11)
    assert bad_payload["factor_verdicts"][0]["rank_ic"] == pytest.approx(0.0001)
    assert bad_payload["factor_verdicts"][0]["data_available"] is True


def test_a_gate_rejection_does_not_make_a_factor_unavailable(cache: SearchDataCache, tmp_path: Path) -> None:
    """``status`` on the record is the gate's verdict; availability is the screen's.

    The verdict now travels as evidence -- ``gate_status`` and ``gate_failures``
    reach the node's factor statistics and the report -- so this is also the test
    that says carrying it changed nothing: the factor is still admitted, and the
    gate's word is recorded beside it rather than read.
    """

    source = _agents(
        ScriptedBackend(),
        field_catalog(cache.root),
        memory_path=tmp_path / "i.sqlite",
        service=_Service(
            {"Rank_IC": -0.2}, status="rejected", gate_failures=("min_abs_rank_ic",)
        ),
    )
    root_round = source.produce_round()
    assert all(outcome.became_a_root for outcome in root_round.outcomes)
    assert all(
        verdict.status == FactorVerdict.AVAILABLE
        for outcome in root_round.outcomes
        for verdict in outcome.verdicts
    )
    assert all(outcome.factor_names for outcome in root_round.outcomes)
    assert all(
        verdict.as_payload()["gate_status"] == "rejected"
        for outcome in root_round.outcomes
        for verdict in outcome.verdicts
        if verdict.available
    )
    assert all(
        "min_abs_rank_ic" in verdict.as_payload()["gate_failures"]
        for outcome in root_round.outcomes
        for verdict in outcome.verdicts
        if verdict.available
    )


# ---- cadences ---------------------------------------------------------------


@pytest.mark.parametrize("frequency", REBALANCE_FREQUENCIES)
def test_every_cadence_is_a_legal_frequency(frequency: str) -> None:
    resolved, note = normalise_frequency(frequency, default="monthly")
    assert resolved == frequency
    assert note == ""


def test_an_unusable_frequency_falls_back_and_says_so() -> None:
    resolved, note = normalise_frequency("hourly", default="monthly")
    assert resolved == "monthly"
    assert "hourly" in note


def test_the_five_calendars_are_ordered_by_frequency() -> None:
    index = pd.bdate_range("2023-01-02", "2023-12-29")
    counts = {frequency: len(frequency_calendar(index, frequency)) for frequency in REBALANCE_FREQUENCIES}
    assert counts["daily"] == len(index)
    assert counts["daily"] > counts["weekly"] > counts["biweekly"] > counts["monthly"] > counts["quarterly"]
    for frequency in REBALANCE_FREQUENCIES:
        assert frequency_calendar(index, frequency)[0] == index[0]


def test_the_strategy_cadence_enters_the_configuration_identity() -> None:
    composition = CompositionSpec(top_n=8)
    from rdagent.scenarios.gf_quant.strategy.candidate import GatingSpec, SignalSpec

    weekly = configuration_hash(
        ("a",), signal=SignalSpec(), gating=GatingSpec(), composition=composition, rebalance_frequency="weekly"
    )
    quarterly = configuration_hash(
        ("a",), signal=SignalSpec(), gating=GatingSpec(), composition=composition, rebalance_frequency="quarterly"
    )
    inherited = configuration_hash(("a",), signal=SignalSpec(), gating=GatingSpec(), composition=composition)
    assert weekly != quarterly, "two cadences are two configurations"
    assert weekly != inherited
    payload = json.loads(
        StrategyCandidate(
            name="n",
            universe="csi_all",
            composition=composition,
            factor_names=("a",),
            rebalance_frequency="quarterly",
        ).canonical_payload()
    )
    assert payload["rebalance_frequency"] == "quarterly"


def test_the_strategy_agent_output_carries_the_cadence(cache: SearchDataCache, tmp_path: Path) -> None:
    backend = ScriptedBackend(frequency="quarterly")
    source = _agents(
        backend,
        field_catalog(cache.root),
        memory_path=tmp_path / "i.sqlite",
        service=_Service({"Rank_IC": 0.01}),
        strategy_engine=LLMStrategyProposalEngine(ScriptedBackend(frequency="quarterly")),
        context_factory=build_strategy_context_factory(
            directions={}, evaluation_start=DATES[0].strftime("%Y-%m-%d"), evaluation_end=DATES[-1].strftime("%Y-%m-%d")
        ),
    )
    source.produce_round()
    roots = source.seed_roots(1)
    assert roots[0].rebalance_frequency == "quarterly"


def test_the_evaluator_samples_one_cadence_without_recomputing_the_panel(cache: SearchDataCache) -> None:
    """Panels come from the full cache; only the decision dates differ.

    The five cadences are checked on their own counts, not on containment: a
    monthly calendar takes each month's last trading day and a weekly one takes
    each week's, and the two can disagree -- the last Friday of June 2023 is the
    30th, which is a *Friday* and is in June, while that week's Monday the 26th
    is also in June, so the monthly date is not always a weekly date.  Asserting
    nesting would be asserting something false about the calendars.
    """

    evaluator = LocalBacktestEvaluator(
        cache=cache, evaluation_start=WINDOW[0], evaluation_end=WINDOW[1], rebalance_frequency="monthly"
    )
    panel = pd.DataFrame(1.0, index=pd.DatetimeIndex(cache.trading_dates()), columns=SYMBOLS)
    evaluator.register_factor("broad", panel, 1)
    counts = {
        frequency: len(evaluator.usable_rebalance_dates(frequency)) for frequency in REBALANCE_FREQUENCIES
    }
    assert counts["daily"] > counts["weekly"] > counts["biweekly"] > counts["monthly"] > counts["quarterly"]
    for frequency in REBALANCE_FREQUENCIES:
        dates = evaluator.usable_rebalance_dates(frequency)
        assert dates.equals(frequency_calendar(evaluator.returns.index, frequency))
    assert len(evaluator.factor_panels["broad"]) == len(cache.trading_dates()), (
        "the registered panel keeps every cached date, so a cadence change cannot lose the warm-up"
    )


# ---- expansion --------------------------------------------------------------


def test_a_factor_edit_keeps_the_cadence_the_strategy_chose(cache: SearchDataCache, tmp_path: Path) -> None:
    """A factor edit changes the factor set; it must not re-decide the cadence."""

    backend = ScriptedBackend()
    source = _agents(
        backend,
        field_catalog(cache.root),
        memory_path=tmp_path / "i.sqlite",
        service=_Service({"Rank_IC": 0.01}),
        strategy_engine=LLMStrategyProposalEngine(ScriptedBackend(frequency="weekly")),
        context_factory=build_strategy_context_factory(
            directions={}, evaluation_start=DATES[0].strftime("%Y-%m-%d"), evaluation_end=DATES[-1].strftime("%Y-%m-%d")
        ),
    )
    source.produce_round()
    root = source.seed_roots(1)[0]
    node = _node_with(root, root.factor_names, provenance={"layer": "strategy"})
    backend.factors = [
        _factor("adjclose_vol_10", "ts_std(adjclose, 10)"),
    ]
    proposals = source.expand(node, 3)
    assert proposals, "a leaf holding factors must be offered a factor edit"
    assert proposals[0].kind == "factor_edit"
    assert proposals[0].rebalance_frequency is None, (
        "an edit inherits the node's cadence rather than setting one"
    )
    # The agent's critique is what the child carries, not the rule fallback: this
    # is the difference between "the layer was asked" (asserted in the run test,
    # where no plan survives to carry anything) and "the answer was used".
    assert proposals[0].critique.get("source") == "agent", (
        f"the child must carry the agent's critique, saw {proposals[0].critique.get('source')!r}"
    )
    assert proposals[0].factor_directive, "the directive the critique filled must travel with the child"


def test_an_unusable_critique_is_retried_once_and_then_replaced_by_the_rules(
    cache: SearchDataCache, tmp_path: Path
) -> None:
    """The fallback path stays covered, with the answer supplied by the agent.

    Wiring the critique branch above must not turn the fallback into dead code:
    this case hands the layer a critique that cites a number the node does not
    hold, and asserts the three things that make the fallback trustworthy -- one
    retry (two calls), the refusal recorded, and a fallback that passes the same
    contract the model was held to (its boxes are filled and its reading rule is
    written down).
    """

    backend = ScriptedBackend(bad_critique=True)
    source = _agents(
        backend,
        field_catalog(cache.root),
        memory_path=tmp_path / "i.sqlite",
        service=_Service({"Rank_IC": 0.01}),
        strategy_engine=LLMStrategyProposalEngine(ScriptedBackend(frequency="weekly")),
        context_factory=build_strategy_context_factory(
            directions={}, evaluation_start=DATES[0].strftime("%Y-%m-%d"), evaluation_end=DATES[-1].strftime("%Y-%m-%d")
        ),
    )
    source.produce_round()
    root = source.seed_roots(1)[0]
    node = _node_with(root, root.factor_names, provenance={"layer": "strategy"})
    # A non-root leaf, so the critique -- not the first-expansion override --
    # decides which box is filled.
    node.depth = 2
    node.metrics = {"annual_turnover": 3.1, "avg_holdings": 12.0, "sharpe": 0.44}
    backend.factors = [_factor("adjclose_vol_10", "ts_std(adjclose, 10)")]

    proposals = source.expand(node, 2)

    assert backend.critique_calls == 2, "the contract asks for exactly one retry"
    record = source.log.critiques[-1]
    assert record["source"] == "rule_fallback"
    assert record["issues"], "the refusal reason has to reach the report"
    assert record["reading_rule"], "the report needs the aggregation that produced the boxes"
    assert record["factor_directive"], "no reading trips, so the fallback fills the factor box"
    assert proposals and {proposal.kind for proposal in proposals} == {"factor_edit"}


def test_a_leaf_with_factors_and_no_strategy_is_offered_a_strategy_edit(
    cache: SearchDataCache, tmp_path: Path
) -> None:
    backend = ScriptedBackend()
    source = _agents(
        backend,
        field_catalog(cache.root),
        memory_path=tmp_path / "i.sqlite",
        service=_Service({"Rank_IC": 0.01}),
        strategy_engine=LLMStrategyProposalEngine(ScriptedBackend(frequency="biweekly")),
        context_factory=build_strategy_context_factory(
            directions={}, evaluation_start=DATES[0].strftime("%Y-%m-%d"), evaluation_end=DATES[-1].strftime("%Y-%m-%d")
        ),
    )
    source.produce_round()
    root = source.seed_roots(1)[0]
    node = _node_with(root, root.factor_names, provenance={"layer": "factor"})
    proposals = source.expand(node, 3)
    assert proposals and proposals[0].kind == "strategy_edit"
    assert proposals[0].rebalance_frequency == "biweekly"
