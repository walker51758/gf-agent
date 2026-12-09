"""What the five agents said, as the run's journal records it.

The journal used to carry outcomes: a child appears, a node is scored.  This
file is about the other half -- the critique that asked for an edit, the ideas
the round drafted, the factor set that was screened and the strategy designed
over it -- because a reader explaining a branch needs the sentence, not only the
node.

Three properties are pinned here and each of them can fail on its own:

* **order** -- a round's turns are written before the roots it produced are
  materialised, and an expansion's critique is written before the agents that
  answer it, which is before the children those answers became.  A viewer that
  sorts by ``seq`` and groups by ``thread`` is only correct if that holds.
* **content** -- each turn carries what the payload contract promises, including
  the directive the agents were answering and the reason a candidate was
  refused.  A line with the wrong body is worse than no line: it looks like
  evidence.
* **nothing else moved** -- the same run with no journal still runs, and an
  attached source leaves nothing queued, so no event is written twice.

The agents are doubled at the two seams this file cares about.  The round's own
agents run for real over a scripted backend (the prompts they parse are the
production ones), while the factor agent and the strategy engine are replaced by
small objects whose answers this file dictates: what is under test is the
recording, and a double that answers "here is set #2" makes a refusal or a
repeated set reachable without a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search.agent_source import AgentProposalSource
from rdagent.scenarios.gf_quant.strategy.search.critique import Critique
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import FactorDraft, FactorVerdict
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import FieldCatalog
from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    IntuitionAgent,
    judge_backend,
    parse_intuitions,
)
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    AGENT_FACTOR,
    AGENT_INTUITION,
    AGENT_NOVELTY,
    AGENT_OK,
    AGENT_PARTIAL,
    AGENT_REFUSED,
    AGENT_STRATEGY,
    EVENT_AGENT,
    EVENT_CRITIQUE,
    EVENT_EXPAND,
    EVENT_PROPOSAL,
    EVENT_SKIP,
    PHASE_DESIGN,
    PHASE_DRAFT,
    PHASE_JUDGE,
    PHASE_PROPOSE,
    PHASE_REFUSE,
    PHASE_REPAIR,
    PHASE_REWRITE,
    PHASE_SCREEN,
    SKIP_REWRITE_NO_DRAFT,
    THREAD_ROUND,
    EventJournal,
    NullJournal,
    read_events,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import IntuitionMemory, NoveltyAgent
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    TreeNode,
    configuration_hash,
    root_node,
)

#: The fields the doubles may name.  The screen never reaches a parser here --
#: a scripted verdict answers before any expression is compiled -- so the
#: catalogue only has to be a plausible one.
CATALOG = FieldCatalog(
    direct=("adjclose", "volume", "turnover", "amount"),
    financial={},
    industry=None,
    absent={},
)


# ---- the scripted round ------------------------------------------------------


def _draft(index: int, tags: list[str] | None = None) -> dict[str, Any]:
    """One intuition as the model writes it, differing by index in every field."""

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


def _parse(*payloads: dict[str, Any]) -> tuple[Any, ...]:
    return parse_intuitions(json.dumps(list(payloads), ensure_ascii=False))


class ScriptedBackend:
    """The two prompt-driven answers the round needs, and the prompts it saw.

    Only two shapes reach a model in this file: the intuition batch and the
    judge.  The rewrite is injected as a callable (``NoveltyAgent.regenerate``),
    the critique is a stub agent, and the factor and strategy channels are
    scripted objects -- so an unrecognised prompt is a real mistake and raises
    rather than falling through to a plausible answer.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.prompts: dict[str, str] = {}
        self._drafts = json.dumps([_draft(1), _draft(2, ["liquidity", "limits_to_arbitrage"])], ensure_ascii=False)

    def build_messages_and_create_chat_completion(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        json_mode: bool = True,
        temperature: float | None = None,
        **_kwargs: Any,
    ) -> str:
        if "请提出" in user_prompt and "经济直觉" in user_prompt:
            self.calls.append("intuition")
            self.prompts["intuition"] = user_prompt
            return self._drafts
        if "判定口径" in user_prompt:
            self.calls.append("judge")
            self.prompts["judge"] = user_prompt
            return self._judgement(user_prompt)
        raise AssertionError(f"ScriptedBackend saw an unrecognised prompt: {user_prompt[:120]!r}")

    @staticmethod
    def _judgement(prompt: str) -> str:
        """Every draft novel except the last of a batch, which is a duplicate.

        A one-draft batch is the rewrite being judged on its second pass, and it
        comes back novel: the point of that call is to show the second verdict
        next to the first, not to keep rewriting forever.
        """

        ids = [
            line.split("id=")[1].split("）")[0]
            for line in prompt.splitlines()
            if "草稿 " in line and "id=" in line
        ]
        entries = []
        for position, intuition_id in enumerate(ids):
            duplicate = len(ids) > 1 and position == len(ids) - 1
            entries.append(
                {
                    "intuition_id": intuition_id,
                    "verdict": "duplicate" if duplicate else "novel",
                    "nearest_id": "" if not duplicate else "int_library_01",
                    "reason": "与库内「应计异象与营运资本」同一机制，只是换了周转天数的口径。"
                    if duplicate
                    else "",
                    "steer": "换到 capex 周期或订单披露方向" if duplicate else "",
                }
            )
        return json.dumps(entries, ensure_ascii=False)


class ScriptedScreen:
    """The data-validation middleware, with the names this file refuses.

    A refusal is dictated by name so the repair path is reachable: the screen
    refuses ``root_bad`` and accepts whatever the repair hands back under a new
    name, which is the shape plan 5.1 step 4 describes.
    """

    def __init__(self, refused: Sequence[str] = (), *, reason: str = "evaluation produced no metrics") -> None:
        self.refused = set(refused)
        self.reason = reason
        self.seen: list[str] = []

    def process(self, draft: FactorDraft) -> FactorVerdict:
        self.seen.append(draft.name)
        if draft.name in self.refused:
            return FactorVerdict(draft=draft, status=FactorVerdict.NOT_EVALUATED, reason=self.reason)
        return FactorVerdict(
            draft=draft,
            status=FactorVerdict.AVAILABLE,
            metrics={"Rank_IC": 0.019, "Rank_ICIR": 0.137, "coverage": 1.0, "turnover": 0.021},
        )


class ScriptedFactors:
    """A factor agent whose batches, sets and repairs the test writes out.

    The names are numbered per call, so two roots never receive the same set --
    a repeated set would be a tree of hash-identical configurations, and the
    engine's cache would absorb the second one instead of branching.
    """

    def __init__(
        self,
        *,
        batches: Sequence[Sequence[FactorDraft]] = (),
        sets: Sequence[Sequence[Sequence[FactorDraft]]] = (),
        repair_to: Sequence[Sequence[FactorDraft]] = (),
        refused: Sequence[str] = (),
    ) -> None:
        self.validation = ScriptedScreen(refused)
        self.catalog = CATALOG
        self.calls = 0
        self._batches = [list(batch) for batch in batches]
        self._sets = [[list(group) for group in batch] for batch in sets]
        self._repair_to = [list(group) for group in repair_to]

    def propose(self, intuition: Any, *, feedback: str = "", existing: Sequence[str] = ()) -> tuple[FactorDraft, ...]:
        self.calls += 1
        if self._batches:
            return tuple(self._batches.pop(0))
        return (
            FactorDraft(
                name=f"root_{self.calls}",
                family="price_volume",
                expression=f"ts_mean(adjclose, {10 + self.calls})",
            ),
        )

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
    ) -> tuple[tuple[FactorDraft, ...], ...]:
        self.calls += 1
        if self._sets:
            return tuple(tuple(group) for group in self._sets.pop(0))
        return tuple(
            (
                FactorDraft(
                    name=f"edit_{self.calls}_{index}",
                    family="price_volume",
                    expression=f"ts_mean(adjclose, {20 + index})",
                ),
            )
            for index in range(max(1, int(count)))
        )

    def repair(
        self, intuition: Any, *, failures: Sequence[FactorVerdict], keep: Sequence[FactorDraft] = ()
    ) -> tuple[FactorDraft, ...]:
        return tuple(self._repair_to.pop(0)) if self._repair_to else ()


class ScriptedStrategies:
    """One strategy per call, with a book size that changes every time.

    ``top_n`` has to move: two proposals that differ only in name are one
    configuration, and the source refuses the second one as a repeat.  A moving
    book size keeps the doubles out of that refusal's way.
    """

    def __init__(self, *, first_top_n: int = 6, always_fails: bool = False) -> None:
        self.calls = 0
        self.first_top_n = int(first_top_n)
        self.always_fails = bool(always_fails)

    def __call__(self, context: Any) -> StrategyCandidate:
        self.calls += 1
        if self.always_fails:
            raise RuntimeError("the strategy model timed out")
        return StrategyCandidate(
            name=f"scripted_{self.calls}",
            universe="csi_all",
            composition=CompositionSpec(top_n=self.first_top_n + self.calls),
            factor_names=tuple(getattr(context, "factor_names", ()) or ()),
            rebalance_frequency="weekly" if self.calls % 2 else "monthly",
            hypothesis="价格与换手共同描述短期压力",
            rule="cross-sectional rank blend",
        )


class StubCritique:
    """A critique agent that answers with one fixed, contract-shaped critique.

    The source calls ``critique`` directly; validation lives inside the real
    agent, so this double only has to fill the boxes.  Which boxes it fills is
    what decides the expansion's shape, which is why both directives are
    arguments.
    """

    def __init__(
        self,
        *,
        factor: str | None = "把主因子换成 ts_mean(adjclose, 60) 的长窗口形式",
        strategy: str | None = "把 top_n 从 8 提到 12，并缩短调仓间隔",
    ) -> None:
        self.factor = factor
        self.strategy = strategy
        self.calls = 0

    def critique(self, inputs: Any) -> Critique:
        self.calls += 1
        return Critique(
            diagnosis="读数与门槛的差距集中在因子侧",
            evidence=("材料里 rank_ic 0.019 是当前读数",),
            factor_directive=self.factor,
            strategy_directive=self.strategy,
            must_keep=(),
            success_criterion="下一次回测的同一读数越过门槛",
            confidence=0.55,
        )


class JournalWatcher(ScriptedStrategies):
    """A strategy engine that reads the journal while it is being asked.

    It is the only vantage point that can tell a stream from a batch: by the
    time an expansion returns, the queue has been drained either way, and the
    file looks the same.  Standing inside the call, a streamed recorder has
    already written everything that happened before it.
    """

    def __init__(self, journal_path: Path, *, first_top_n: int = 6) -> None:
        super().__init__(first_top_n=first_top_n)
        self.journal_path = Path(journal_path)
        self.seen: list[list[str]] = []

    def __call__(self, context: Any) -> StrategyCandidate:
        self.seen.append(
            [str(event.get("agent") or event.get("event")) for event in read_events(self.journal_path)]
        )
        return super().__call__(context)


# ---- the source and the engine ----------------------------------------------


class _HashEmbedder:
    """Deterministic unit vectors, no network.

    Each text hashes to a pseudo-random direction, which is what a real
    embedding of an unrelated text looks like in a few hundred dimensions:
    near-orthogonal.  Nothing here measures meaning -- the test needs the
    retrieval path to run, and a stand-in that answered with constants would
    make every cosine a tie.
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

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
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


def _source(
    tmp_path: Path,
    *,
    backend: ScriptedBackend | None = None,
    factors: ScriptedFactors | None = None,
    strategies: ScriptedStrategies | None = None,
    critique: StubCritique | None = None,
    rewrite: Any | None = None,
) -> AgentProposalSource:
    """The production source, with the two channels a test has to steer doubled."""

    backend = backend or ScriptedBackend()
    memory = IntuitionMemory(tmp_path / "intuitions.sqlite")
    novelty = NoveltyAgent(
        memory,
        client=judge_backend(backend),
        # The rewrite is a callable, as in the runner: the plan's word is 改道
        # for one slot, and the slot the judge named is what it has to move.  A
        # caller that passes one that answers ``None`` is exercising the drop.
        regenerate=rewrite
        if rewrite is not None
        else (lambda draft: _parse(_draft(9, ["capex_cycle", "info_diffusion"]))[0]),
        run_id="run_stream",
        embedder=_HashEmbedder(),
    )
    return AgentProposalSource(
        intuition_agent=IntuitionAgent(backend=backend, count=2),
        novelty_agent=novelty,
        factor_agent=factors or ScriptedFactors(),
        strategy_engine=strategies or ScriptedStrategies(),
        context_factory=lambda node: node,
        critique_agent=critique or StubCritique(),
        run_frequency="monthly",
        directions={},
        field_catalog=CATALOG,
    )


def _evaluate(candidate: Any) -> SearchEvaluation:
    """A measurement that never fails, so a run reaches its expansions."""

    return SearchEvaluation(
        own_q=0.02,
        measurement_valid=True,
        gate_passed=False,
        gate_failures=(),
        metrics={"observations": 400, "avg_holdings": 8.0},
    )


def _engine(source: AgentProposalSource, *, journal: Any) -> SearchEngine:
    return SearchEngine(
        evaluate=_evaluate,
        proposals=source,
        total_credits=8,
        root_count=2,
        journal=journal,
        seed=11,
        rebalance_frequency="monthly",
    )


def _probe_node() -> TreeNode:
    """A node one level past the root, carrying a factor set and an intuition."""

    composition = CompositionSpec(top_n=8)
    signal = SignalSpec()
    gating = GatingSpec()
    return TreeNode(
        node_id="n_probe",
        path=("root", "root:int_probe"),
        factor_names=("alpha_a", "alpha_b"),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(
            ("alpha_a", "alpha_b"), signal=signal, gating=gating, composition=composition
        ),
        depth=2,
        parent="n_parent",
        intuition={"intuition_id": "int_probe", "title": "probe"},
        rebalance_frequency="monthly",
        provenance={"layer": "factor", "producer": "factor_agent"},
        evaluated=True,
        measurement_valid=True,
    )


def _turns(events: Sequence[Any], *, thread: str | None = None) -> list[dict[str, Any]]:
    return [
        dict(event)
        for event in events
        if event.get("event") == EVENT_AGENT and (thread is None or event.get("thread") == thread)
    ]


# ---- the round ---------------------------------------------------------------


def test_a_round_is_recorded_as_the_turns_it_took(tmp_path: Path) -> None:
    """Draft, judge, rewrite, then one programme per survivor -- in that order.

    The bodies are asserted as well as the sequence: a turn whose ``payload`` is
    missing the reason it was refused, or the directive it was answering, is a
    card the page cannot render, and the order alone would not notice.
    """

    factors = ScriptedFactors(
        batches=[
            [
                FactorDraft(name="root_good", family="price_volume", expression="ts_mean(adjclose, 20)"),
                FactorDraft(name="root_bad", family="price_volume", expression="ts_mean(volume, 20)"),
            ]
        ],
        repair_to=[[FactorDraft(name="root_fixed", family="price_volume", expression="ts_mean(volume, 60)")]],
        refused=("root_bad",),
    )
    source = _source(tmp_path, factors=factors)
    round_result = source.produce_round()

    assert [outcome.became_a_root for outcome in round_result.outcomes] == [True, True]
    events = [payload for event, payload in source.drain_events() if event == EVENT_AGENT]
    sequence = [(event["agent"], event["phase"]) for event in events]
    assert sequence[:4] == [
        (AGENT_INTUITION, PHASE_DRAFT),
        (AGENT_NOVELTY, PHASE_JUDGE),
        (AGENT_NOVELTY, PHASE_REWRITE),
        (AGENT_FACTOR, PHASE_PROPOSE),
    ]
    # The screen line is the outcome of the whole screening step, so the repair
    # that happened inside it comes first.
    assert sequence[4:7] == [
        (AGENT_FACTOR, PHASE_REPAIR),
        (AGENT_FACTOR, PHASE_SCREEN),
        (AGENT_STRATEGY, PHASE_DESIGN),
    ]

    drafted = events[0]
    assert drafted["thread"] == THREAD_ROUND
    assert drafted["intuition_id"] is None and drafted["node_id"] is None
    assert drafted["status"] == AGENT_OK
    assert drafted["payload"]["requested"] == 2
    assert drafted["payload"]["returned"] == 2
    assert [row["intuition_id"] for row in drafted["payload"]["drafts"]] == [
        draft.intuition_id for draft in round_result.drafts
    ]

    judged = events[1]
    assert judged["payload"]["counts"] == {"novel": 1, "duplicate": 1}
    duplicate = [row for row in judged["payload"]["judged"] if row["verdict"] == "duplicate"]
    assert len(duplicate) == 1 and duplicate[0]["steer"]

    rewritten = events[2]
    assert rewritten["thread"] == f"int:{rewritten['intuition_id']}"
    assert rewritten["payload"]["original"]["intuition_id"] == duplicate[0]["intuition_id"]
    assert rewritten["payload"]["verdict"] == "novel"
    assert rewritten["payload"]["dropped"] is False
    assert rewritten["payload"]["reason"] == duplicate[0]["reason"]

    # The first root's programme: its own thread, named after the intuition.
    first_root_id = round_result.outcomes[0].intuition.intuition_id
    propose, repair, screen, design = events[3:7]
    assert propose["thread"] == f"int:{first_root_id}" == design["thread"]
    assert propose["node_id"] is None and design["node_id"] is None
    assert propose["payload"]["mode"] == "root"
    assert propose["payload"]["directive"] == ""
    assert [row["name"] for row in propose["payload"]["sets"][0]["drafts"]] == ["root_good", "root_bad"]
    # ``returned`` counts drafts, not sets: this root asked for
    # ``factors_per_root`` and got two factors back.  Counting the sets instead
    # printed "asked for 6, returned 1" about a call that returned two factors,
    # so the two numbers in the same sentence were in different units.
    assert propose["payload"]["returned"] == 2
    assert propose["payload"]["set_count"] == 1
    assert propose["payload"]["requested"] >= propose["payload"]["returned"]

    assert repair["payload"]["refused"] == ["root_bad"]
    assert [row["name"] for row in repair["payload"]["rewritten"]] == ["root_fixed"]
    # Bookkeeping is by name, as it is in ``ChainLog.factor_repairs``: the name
    # ``root_bad`` is gone from the set whether the rewrite failed or -- as here
    # -- came back under a new one.  The replacement is what ``rewritten`` says.
    assert repair["payload"]["dropped"] == ["root_bad"]
    assert repair["status"] == AGENT_PARTIAL

    assert screen["payload"]["sets"][0]["kept"] == ["root_good", "root_fixed"]
    assert screen["payload"]["sets"][0]["dropped"] == ["root_bad"]
    assert screen["status"] == AGENT_PARTIAL

    assert design["payload"]["name"] == "scripted_1"
    assert design["payload"]["composition"]["top_n"] == 7
    assert design["payload"]["rebalance_frequency"] == "weekly"
    assert design["payload"]["directive"] == ""
    assert design["payload"]["factor_names"] == ["root_good", "root_fixed"]
    assert design["payload"]["signal"] is not None


# ---- a journalled run --------------------------------------------------------


def test_the_round_reaches_the_journal_before_its_roots_are_expanded(tmp_path: Path) -> None:
    """The runner's order: the round is produced before the engine exists.

    ``run_search`` calls ``produce_round`` to have something to report even when
    no root survives, and the journal is only attached later.  Those turns
    therefore wait in the source's queue and are written by ``seed_root`` -- if
    that drain were dropped, the file would show a tree with no voices above it.
    """

    source = _source(tmp_path)
    round_result = source.produce_round()
    assert round_result.selected, "the round has to produce a root for this test to mean anything"

    path = tmp_path / "events.jsonl"
    with EventJournal(path, run_id="run_stream") as journal:
        engine = _engine(source, journal=journal)
        result = engine.run(root_node(), max_nodes=24)

    assert result.nodes
    events = read_events(path)
    turns = _turns(events)
    expands = [event for event in events if event.get("event") == EVENT_EXPAND]
    assert turns and expands
    upstream = [
        event
        for event in turns
        if event["thread"] == THREAD_ROUND or str(event["thread"]).startswith("int:")
    ]
    # Three turns for the round itself, three per root programme: propose,
    # screen, design.  Fewer means part of the opening never reached the file.
    assert len(upstream) >= 3 + 3 * len(round_result.selected)
    assert max(event["seq"] for event in upstream) < min(event["seq"] for event in expands)
    assert source.drain_events() == []
    assert source._pending == []


def test_an_attached_journal_is_written_as_each_turn_happens(tmp_path: Path) -> None:
    """Attaching turns the queue into a stream; the file is readable mid-call.

    Read inside the ``with`` block on purpose: a recorder that batched would
    have nothing on disk yet, which is exactly the ten-minute silence this is
    here to prevent.
    """

    source = _source(tmp_path)
    node = _probe_node()
    path = tmp_path / "events.jsonl"
    with EventJournal(path, run_id="run_stream") as journal:
        source.attach_journal(journal)
        source.expand(node, 2)
        assert source.drain_events() == []
        assert source._pending == []
        written = read_events(path)

    assert [event["event"] for event in written][:2] == [EVENT_CRITIQUE, EVENT_AGENT]
    assert {event["thread"] for event in written if event.get("event") == EVENT_AGENT} == {
        f"node:{node.node_id}"
    }
    # The proposal tally closes the expansion, after the agents it counts.
    assert written[-1]["event"] == EVENT_PROPOSAL


def test_each_turn_is_on_disk_while_the_next_agent_is_being_asked(tmp_path: Path) -> None:
    """The engine hands its journal over, so the round is visible as it runs.

    A round can take ten minutes; a viewer polling the file during it has to see
    the intuitions and the factor proposal before the strategy agent answers,
    not after the expansion that asked for them returns.
    """

    path = tmp_path / "events.jsonl"
    watcher = JournalWatcher(path)
    source = _source(tmp_path, strategies=watcher)
    with EventJournal(path, run_id="run_stream") as journal:
        engine = _engine(source, journal=journal)
        engine.run(root_node(), max_nodes=24)

    assert watcher.seen, "the strategy channel was never asked"
    opening = watcher.seen[0]
    assert AGENT_INTUITION in opening
    assert AGENT_NOVELTY in opening
    assert AGENT_FACTOR in opening


def test_an_expansion_speaks_after_its_critique_and_before_its_children(tmp_path: Path) -> None:
    """One node thread: the critique, the agents it asked, then the children.

    The directive assertions are the reason this is not just an order test: the
    factor call and the design have to carry the *box* they were answering, or
    the page shows an answer next to the wrong question.
    """

    source = _source(tmp_path)
    path = tmp_path / "events.jsonl"
    with EventJournal(path, run_id="run_stream") as journal:
        engine = _engine(source, journal=journal)
        engine.run(root_node(), max_nodes=24)

    events = read_events(path)
    threads = [
        str(event["thread"])
        for event in events
        if event.get("event") == EVENT_AGENT and str(event.get("thread", "")).startswith("node:")
    ]
    assert threads, "the run never expanded a node"
    for thread in dict.fromkeys(threads):
        node_id = thread.split(":", 1)[1]
        children = [
            event
            for event in events
            if event.get("event") == EVENT_EXPAND and event.get("parent_id") == node_id
        ]
        if children:
            break
    else:  # pragma: no cover - the assertions below say the same thing
        pytest.fail("no expansion produced a child")

    critique = [
        event for event in events if event.get("event") == EVENT_CRITIQUE and event.get("node_id") == node_id
    ]
    assert len(critique) == 1, "an expansion's critique is written once"
    turns = _turns(events, thread=thread)
    assert critique[0]["seq"] < min(event["seq"] for event in turns)
    assert max(event["seq"] for event in turns) < min(event["seq"] for event in children)

    propose = [event for event in turns if event["phase"] == PHASE_PROPOSE]
    screen = [event for event in turns if event["phase"] == PHASE_SCREEN]
    design = [event for event in turns if event["phase"] == PHASE_DESIGN]
    assert propose and screen and design
    assert all(event["node_id"] == node_id for event in turns)
    assert all(event["intuition_id"] for event in turns)
    assert {event["intuition_id"] for event in turns} == {turns[0]["intuition_id"]}
    assert propose[0]["payload"]["directive"] == critique[0]["factor_directive"]
    assert design[0]["payload"]["directive"] == critique[0]["strategy_directive"]
    assert design[0]["payload"]["factor_names"]
    assert screen[0]["payload"]["sets"]


def test_a_joint_expansion_screens_a_set_before_designing_over_it(tmp_path: Path) -> None:
    """The joint path reads propose, then screen and design once per set.

    Written as one screen after the loop, the file reads propose, design,
    design, screen: every line true, the validation arriving after the two
    designs that used it.  Only the order can catch that, which is why the
    sequence itself is asserted here and not just the bodies.

    The joint shape is called directly rather than reached through ``expand``:
    which shape an expansion takes is the critique's decision, and a test that
    first has to steer a selection is testing the steer.
    """

    pairs = [
        (("joint_a0", "adjclose", 40), ("joint_b0", "volume", 40)),
        (("joint_a1", "adjclose", 50), ("joint_b1", "volume", 50)),
    ]
    sets = [
        tuple(
            FactorDraft(name=name, family="price_volume", expression=f"ts_mean({field}, {window})")
            for name, field, window in group
        )
        for group in pairs
    ]
    source = _source(
        tmp_path,
        factors=ScriptedFactors(sets=[sets]),
        # A book size far from the node's own keeps the second design out of the
        # "reproduces the node's configuration" refusal.
        strategies=ScriptedStrategies(first_top_n=20),
    )
    node = _probe_node()

    assert len(source._joint_propositions(node, 2, StubCritique().critique(None))) == 2
    turns = [
        (payload["agent"], payload["phase"], payload["payload"])
        for name, payload in source.drain_events()
        if name == EVENT_AGENT
    ]

    assert [(agent, phase) for agent, phase, _ in turns] == [
        (AGENT_FACTOR, PHASE_PROPOSE),
        (AGENT_FACTOR, PHASE_SCREEN),
        (AGENT_STRATEGY, PHASE_DESIGN),
        (AGENT_FACTOR, PHASE_SCREEN),
        (AGENT_STRATEGY, PHASE_DESIGN),
    ]
    screens = [payload for _agent, phase, payload in turns if phase == PHASE_SCREEN]
    designs = [payload for _agent, phase, payload in turns if phase == PHASE_DESIGN]
    # In this mode the ask is counted in sets and the answer is counted in
    # drafts, so both numbers have to be recoverable from the same line: four
    # drafts arrived, in two sets.
    assert turns[0][2]["returned"] == 4
    assert turns[0][2]["set_count"] == 2
    # One row per screen, numbered by the set -- the same number the design over
    # that set carries, so a reader can pair them without relying on adjacency.
    assert [screen["sets"][0]["index"] for screen in screens] == [0, 1]
    assert [design["index"] for design in designs] == [0, 1]
    assert [screen["sets"][0]["kept"] for screen in screens] == [
        ["joint_a0", "joint_b0"],
        ["joint_a1", "joint_b1"],
    ]
    assert [design["factor_names"] for design in designs] == [
        ["joint_a0", "joint_b0"],
        ["joint_a1", "joint_b1"],
    ]


# ---- refusals ----------------------------------------------------------------


def test_a_set_refused_after_a_clean_screen_is_not_reported_ok(tmp_path: Path) -> None:
    """Nothing was dropped, and the set still did not survive.

    ``dropped == []`` is not the same fact as "this set went through": a set can
    screen cleanly and then be refused for reproducing the node's own factors,
    and that reason lives in the row's ``refusal``.  Reading only the drop list
    stamped the turn ``ok`` next to a populated refusal, so the page drew a
    successful card whose body said the set was turned down.
    """

    node = _probe_node()
    own = tuple(node.factor_names)
    source = _source(
        tmp_path,
        factors=ScriptedFactors(
            sets=[
                [
                    tuple(
                        FactorDraft(
                            name=name, family="price_volume", expression="ts_mean(adjclose, 20)"
                        )
                        for name in own
                    )
                ]
            ]
        ),
        strategies=ScriptedStrategies(first_top_n=20),
    )

    assert source._joint_propositions(node, 1, StubCritique().critique(None)) == []
    turns = [
        (payload["phase"], payload["status"], payload["payload"])
        for name, payload in source.drain_events()
        if name == EVENT_AGENT
    ]
    screened = [turn for turn in turns if turn[0] == PHASE_SCREEN]
    assert len(screened) == 1
    _phase, status, payload = screened[0]
    row = payload["sets"][0]
    assert row["dropped"] == []
    assert row["refusal"], "a set that reproduces the node's factors is refused, not dropped"
    assert status == AGENT_PARTIAL


def test_a_duplicate_whose_rewrite_produced_nothing_is_a_refusal(tmp_path: Path) -> None:
    """The slot ends here, and the line says so with the judge's own sentence.

    Without this turn the thread for that draft would stop at the judge, and a
    reader would have to infer from an absence that the rewrite was tried and
    failed -- which is the inference the journal exists to remove.
    """

    source = _source(tmp_path, rewrite=lambda draft: None)
    round_result = source.produce_round()

    assert len(round_result.selected) == 1, "one draft survived; the duplicate's slot is empty"
    duplicate = round_result.rejected[0]
    drained = list(source.drain_events())
    events = [payload for name, payload in drained if name == EVENT_AGENT]
    refused = [
        event
        for event in events
        if event["agent"] == AGENT_NOVELTY and event["phase"] == PHASE_REFUSE
    ]
    assert len(refused) == 1
    assert refused[0]["status"] == AGENT_REFUSED
    assert refused[0]["thread"] == f"int:{duplicate.intuition_id}"
    assert refused[0]["intuition_id"] == duplicate.intuition_id
    assert refused[0]["payload"]["dropped"] is True
    assert refused[0]["payload"]["reason"] == duplicate.reason
    assert refused[0]["payload"]["original"]["intuition_id"] == duplicate.intuition_id
    # No rewrite turn: there was no second draft to report.
    assert not [event for event in events if event["phase"] == PHASE_REWRITE]

    # The drop also lands in the skip stream, so it is visible to a reader that
    # is not following the novelty thread.  ``error`` names the failure even when
    # the stand-in had no sentence to give: "the rewrite returned nothing" is the
    # intake's own account of a call that produced nothing, and a blank here is
    # what made a broken slot unreadable.
    skips = [payload for name, payload in drained if name == EVENT_SKIP]
    assert len(skips) == 1
    assert skips[0]["reason"] == SKIP_REWRITE_NO_DRAFT
    assert skips[0]["node_id"] == ""
    assert skips[0]["intuition_id"] == duplicate.intuition_id
    assert skips[0]["error"] == "the rewrite returned nothing"
    assert skips[0]["rounds"] == 0
    assert skips[0]["failed_on_attempt"] == 1


class _BadRewriteBackend(ScriptedBackend):
    """The same scripted round, with a rewrite that puts its trade in ``direction``."""

    def build_messages_and_create_chat_completion(self, *, user_prompt: str, **kwargs: Any) -> str:
        if "各重写一条直觉" in user_prompt:
            self.calls.append("rewrite")
            self.prompts["rewrite"] = user_prompt
            return json.dumps(
                [{**_draft(3), "direction": "做空（或低配）产能紧张度高、且毛利率已现走弱的公司"}],
                ensure_ascii=False,
            )
        return super().build_messages_and_create_chat_completion(user_prompt=user_prompt, **kwargs)


def test_a_dropped_slot_names_the_rule_its_rewrite_broke(tmp_path: Path) -> None:
    """The reason has to survive the swallow, or the run cannot explain itself.

    On the first five-credit run four rewrites came back with a trading sentence
    in ``direction``, every one was refused by the parser, and the journal said
    only "the rewrite produced no draft" -- four times, with nothing a reader
    could act on.  This wires the real ``IntuitionAgent.rewrite`` in (the file's
    default is a stand-in callable) and asserts the validation sentence reaches
    the skip line.
    """

    backend = _BadRewriteBackend()
    source = _source(tmp_path, backend=backend)
    source.novelty_agent.regenerate = lambda draft: source.intuition_agent.rewrite([(0, draft)])

    round_result = source.produce_round()

    assert len(round_result.selected) == 1, "the drop is still a drop: the outcome does not change"
    dropped = round_result.rejected[0]
    skips = [payload for name, payload in source.drain_events() if name == EVENT_SKIP]
    assert len(skips) == 1
    line = skips[0]
    assert line["reason"] == SKIP_REWRITE_NO_DRAFT
    assert line["node_id"] == "", "a round-level drop is not a statement about the root"
    assert line["intuition_id"] == dropped.intuition_id
    assert line["slot"] == 1
    assert "direction" in line["error"]
    assert "做空" in line["error"]


class _StubbornJudgeBackend(ScriptedBackend):
    """The batch's last draft is a duplicate, and every later judgement is too."""

    @staticmethod
    def _judgement(prompt: str) -> str:
        ids = [
            line.split("id=")[1].split("）")[0]
            for line in prompt.splitlines()
            if "草稿 " in line and "id=" in line
        ]
        return json.dumps(
            [
                {
                    "intuition_id": intuition_id,
                    "verdict": "duplicate" if len(ids) == 1 or position == len(ids) - 1 else "novel",
                    "nearest_id": "",
                    "reason": "与库内某条同机制",
                    "steer": "换一个机制",
                }
                for position, intuition_id in enumerate(ids)
            ],
            ensure_ascii=False,
        )


class _ScriptedRewrites(_StubbornJudgeBackend):
    """Rewrite answers served in order; repeating a payload repeats its id."""

    def __init__(self, payloads: Sequence[dict[str, Any]]) -> None:
        super().__init__()
        self.payloads = list(payloads)
        self.rewrites = 0

    def build_messages_and_create_chat_completion(self, *, user_prompt: str, **kwargs: Any) -> str:
        if "各重写一条直觉" in user_prompt:
            self.calls.append("rewrite")
            self.prompts["rewrite"] = user_prompt
            payload = self.payloads[min(self.rewrites, len(self.payloads) - 1)]
            self.rewrites += 1
            return json.dumps([payload], ensure_ascii=False)
        return super().build_messages_and_create_chat_completion(user_prompt=user_prompt, **kwargs)


def _wire_real_rewrite(source: Any) -> None:
    """Point the novelty agent at the real intake, history and all."""

    source.novelty_agent.regenerate = lambda draft, *, former_messages=None: source.intuition_agent.rewrite(
        [(0, draft)], former_messages=former_messages
    )


def _only_skip(source: Any) -> dict[str, Any]:
    skips = [payload for name, payload in source.drain_events() if name == EVENT_SKIP]
    assert len(skips) == 1, "one broken slot, one line"
    return skips[0]


def test_a_slot_that_breaks_after_good_rewrites_says_which_attempt(tmp_path: Path) -> None:
    """The first real shape: the last attempt came back as the first draft again.

    Two rewrites were judged duplicate and written down; the third repeated the
    first one verbatim, so its id was already this slot's and there was nothing
    new to judge.  The slot ended there.  Without its own line this reads exactly
    like a slot that spent five attempts and lost.
    """

    first = _draft(11, ["capex_cycle", "info_diffusion"])
    second = _draft(12, ["inventory_cycle", "earnings_quality"])
    backend = _ScriptedRewrites([first, second, first])
    source = _source(tmp_path, backend=backend)
    _wire_real_rewrite(source)

    source.produce_round()
    drained = list(source.drain_events())
    rewrites = [
        payload
        for name, payload in drained
        if name == EVENT_AGENT and payload["phase"] == PHASE_REWRITE
    ]
    assert len(rewrites) == 2, "two rounds got through before the break"
    original_id = rewrites[0]["payload"]["original"]["intuition_id"]

    skips = [payload for name, payload in drained if name == EVENT_SKIP]
    assert len(skips) == 1, "one broken slot, one line"
    line = skips[0]
    assert line["reason"] == SKIP_REWRITE_NO_DRAFT
    assert line["intuition_id"] == original_id
    assert line["rounds"] == 2
    assert line["failed_on_attempt"] == 3
    assert "repeated an earlier draft" in line["error"]
    assert original_id not in line["error"], "the repeated id is the rewritten one, not the slot's"


def test_a_slot_that_breaks_on_a_parser_refusal_names_the_rule(tmp_path: Path) -> None:
    """The second real shape: the third rewrite carried five mechanism tags.

    The rule is two to four.  The parser's own sentence is the only thing that
    says so, and it has to reach the line even though the two earlier attempts
    had already been rewritten successfully.
    """

    first = _draft(11, ["capex_cycle", "info_diffusion"])
    second = _draft(12, ["inventory_cycle", "earnings_quality"])
    too_many = _draft(
        13,
        ["liquidity", "capex_cycle", "inventory_cycle", "earnings_quality", "info_diffusion"],
    )
    backend = _ScriptedRewrites([first, second, too_many])
    source = _source(tmp_path, backend=backend)
    _wire_real_rewrite(source)

    source.produce_round()

    line = _only_skip(source)
    assert line["reason"] == SKIP_REWRITE_NO_DRAFT
    assert line["rounds"] == 2
    assert line["failed_on_attempt"] == 3
    assert "IntuitionFormatError" in line["error"]
    assert "mechanism tags" in line["error"]
    assert "expected 2-4" in line["error"]


def test_a_refused_candidate_is_recorded_with_its_reason(tmp_path: Path) -> None:
    """A strategy the engine could not answer is a turn, not a silence."""

    source = _source(
        tmp_path,
        critique=StubCritique(factor=None, strategy="把 top_n 从 8 提到 12"),
        strategies=ScriptedStrategies(always_fails=True),
    )
    node = _probe_node()

    assert list(source.expand(node, 2)) == []
    events = [payload for event, payload in source.drain_events() if event == EVENT_AGENT]
    refused = [event for event in events if event["phase"] == PHASE_REFUSE]
    assert len(refused) == 2
    assert all(event["status"] == AGENT_REFUSED for event in refused)
    assert all(event["thread"] == f"node:{node.node_id}" for event in refused)
    assert "RuntimeError" in refused[0]["payload"]["reason"]
    assert refused[0]["payload"]["directive"] == "把 top_n 从 8 提到 12"
    assert refused[0]["payload"]["index"] == 0


def test_a_source_without_a_journal_still_runs(tmp_path: Path) -> None:
    """The no-op sink is still a sink: the same run, minus the file.

    This is the path a test takes when it does not care about the stream, and it
    is also the path that proves the recording is read-only -- the run completes
    and its agents are asked exactly as often with no journal as with one.
    """

    backend = ScriptedBackend()
    source = _source(tmp_path, backend=backend)
    engine = _engine(source, journal=NullJournal())
    result = engine.run(root_node(), max_nodes=24)

    assert result.nodes
    # One batch and one second pass over the rewrite: the round ran once.
    assert backend.calls == ["intuition", "judge", "judge"]
    assert source.drain_events() == []
    assert source._pending == []
