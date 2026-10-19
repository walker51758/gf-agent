"""How the search picks what to try next.

Three mechanics live here, all of them about *which* action a node is offered
and which one it takes.

The factor pool is drawn per node from the run's seed.  Taking the alphabetical
head of the registry gave every node the same handful of names -- ``amihud``
appeared in every configuration the tree built, and the names the alphabet puts
late were never proposed anywhere -- so the pool is a draw bounded by
``FACTOR_CANDIDATE_POOL`` and reproducible from the seed and the node id.

The strategy proposal is offered as a placeholder and paid for only when it is
taken.  Building the action eagerly meant every expansion of an eligible node
spent a model call the engine then walked past, because the proposal sat behind a
dozen factor moves in a list the engine read in order.

The expansion draw is seeded too, so the same tree and the same seed take the
same route and a defect stays reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GateLayer,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search import actions as actions_module
from rdagent.scenarios.gf_quant.strategy.search.actions import (
    DEFAULT_RUN_SEED,
    FACTOR_CANDIDATE_POOL,
    STRATEGY_PROPOSAL_LABEL,
    STRATEGY_PROPOSAL_MAX_FAILURES,
    ActionGenerator,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    Action,
    TreeNode,
    root_node,
)

# --------------------------------------------------------------------------- #
# Fixtures shared by the cases below.
# --------------------------------------------------------------------------- #


class _AcceptedRegistry:
    """The accepted side of a factor registry, without a database."""

    class _Record:
        def __init__(self, name: str) -> None:
            self.name = name

    def __init__(self, names: tuple[str, ...]) -> None:
        self._records = [self._Record(name) for name in names]

    def list(self, status: str | None = None):
        return list(self._records)


def _registry(size: int) -> _AcceptedRegistry:
    return _AcceptedRegistry(tuple(f"f{index:02d}" for index in range(size)))


def _node(
    node_id: str,
    factor_names: tuple[str, ...],
    *,
    gating: GatingSpec | None = None,
    signal: SignalSpec | None = None,
) -> TreeNode:
    return TreeNode(
        node_id=node_id,
        path=(node_id,),
        factor_names=factor_names,
        signal=SignalSpec() if signal is None else signal,
        gating=GatingSpec() if gating is None else gating,
        composition=CompositionSpec(top_n=8),
        config_hash=f"hash-{node_id}",
        depth=2,
    )


def _candidate(name: str = "probe", factor_names: tuple[str, ...] = ("a", "b")) -> StrategyCandidate:
    return StrategyCandidate(
        name=name,
        universe="csi_all",
        composition=CompositionSpec(top_n=8),
        factor_names=factor_names,
        rule="cross-sectional rank blend",
    )


class _CountingProposal:
    """A proposal engine that counts its calls and answers from a script.

    ``raise_for`` is how many leading calls raise; the rest return the candidate.
    That is enough to tell a retry that succeeded from a retry that was never
    attempted, and to drive a node past the give-up threshold.
    """

    def __init__(
        self,
        candidate: StrategyCandidate | None,
        *,
        raise_for: int = 0,
        error: BaseException | None = None,
    ) -> None:
        self.calls = 0
        self.candidate = candidate
        self.raise_for = raise_for
        self.error = error if error is not None else RuntimeError(
            "Failed to create chat completion after 10 retries."
        )

    def __call__(self, _context) -> StrategyCandidate:
        self.calls += 1
        if self.calls <= self.raise_for:
            raise self.error
        assert self.candidate is not None
        return self.candidate


class _UnusedEvaluator:
    def __call__(self, _candidate):
        raise AssertionError("expansion must not evaluate anything")


class _NoActionsForGeneration:
    """Stands in for the generator when only the engine's own draw is under test."""

    def actions_for(self, _node):
        return []

    def accepted_factor_names(self):
        return []


def _action(label: str) -> Action:
    return Action(
        kind="add_factor",
        label=label,
        factor_names=("a",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
    )


# --------------------------------------------------------------------------- #
# The factor pool.
# --------------------------------------------------------------------------- #


def test_the_factor_pool_follows_the_seed_and_the_node() -> None:
    """Same seed and same node, same pool; different nodes, different draws."""

    registry = _registry(30)
    first = ActionGenerator(factor_registry=registry)
    second = ActionGenerator(factor_registry=registry)
    node = _node("n0007", ("f00",))

    assert first.candidate_pool(node) == second.candidate_pool(node)
    assert first.candidate_pool(node) == ActionGenerator(factor_registry=registry, seed=DEFAULT_RUN_SEED).candidate_pool(node)

    pools = {tuple(first.candidate_pool(_node(f"n{index:04d}", ("f00",)))) for index in range(12)}
    assert len(pools) > 1, "the draw is per run rather than per node"


def test_the_pool_is_bounded_and_never_offers_a_held_factor() -> None:
    """A bounded draw, drawn without replacement from what the node does not hold."""

    registry = _registry(30)
    generator = ActionGenerator(factor_registry=registry)
    node = _node("n0003", ("f00", "f01", "f02"))

    pool = generator.candidate_pool(node)

    assert len(pool) == FACTOR_CANDIDATE_POOL
    assert not set(pool) & set(node.factor_names)
    assert len(set(pool)) == len(pool)

    offered = {
        action.factor_names[-1]
        for action in generator._factor_actions(node)
        if action.kind == "add_factor"
    }
    assert offered == set(pool)

    # The alphabetical head of what this node may add is no longer what every node
    # is offered, which is what let one factor appear in every strategy the tree
    # built.  The comparison has to be against the head of the *eligible* names:
    # the held factors are filtered out before the draw, so a mutation that keeps
    # the filter and drops the draw would slip past a comparison against the raw
    # registry listing.
    eligible = [name for name in generator.accepted_factor_names() if name not in node.factor_names]
    assert pool != eligible[:FACTOR_CANDIDATE_POOL]


# --------------------------------------------------------------------------- #
# Dropping a factor.
# --------------------------------------------------------------------------- #


def test_remove_factor_stops_at_one_factor_and_takes_its_gate_with_it() -> None:
    """One action per held factor, above a floor of one, gate dropped with it."""

    generator = ActionGenerator()
    layer = GateLayer(factor="b", direction="top", quantile=0.5, min_pass=3)
    gating = GatingSpec(layers=(layer,))

    assert generator._remove_factor_actions(_node("n0005", ("a",), gating=gating)) == []
    assert generator._remove_factor_actions(root_node()) == []

    actions = generator._remove_factor_actions(_node("n0002", ("a", "b", "c"), gating=gating))

    assert [action.label for action in actions] == ["remove_factor:a", "remove_factor:b", "remove_factor:c"]
    assert {action.kind for action in actions} == {"remove_factor"}

    drop_b = next(action for action in actions if action.label == "remove_factor:b")
    assert drop_b.factor_names == ("a", "c")
    assert drop_b.gating.layers == (), "a gate on the dropped factor cannot survive the drop"

    drop_a = next(action for action in actions if action.label == "remove_factor:a")
    assert drop_a.factor_names == ("b", "c")
    assert drop_a.gating.layers == (layer,), "a gate on a kept factor is untouched"

    # The one remaining floor is on the *child*: dropping from a two-factor
    # node is allowed and lands on one factor, which is a configuration the
    # worker registers.  Dropping from a one-factor node would land on zero,
    # which no evaluation can score -- see ``SearchEngine.simulate`` -- so that
    # is the boundary the action space turns on.
    two = generator._remove_factor_actions(_node("n0006", ("a", "b"), gating=gating))
    assert [action.factor_names for action in two] == [("b",), ("a",)]
    assert all(action.factor_names for action in two)


# --------------------------------------------------------------------------- #
# The placeholder and its materialisation.
# --------------------------------------------------------------------------- #


def test_the_placeholder_carries_the_node_and_spends_nothing() -> None:
    """The offer is the node's own configuration, and it costs no model call."""

    proposal = _CountingProposal(_candidate())
    generator = ActionGenerator(strategy_engine=proposal, strategy_context_factory=lambda node: node)
    node = _node("n0004", ("a", "b"))

    placeholders = [a for a in generator.actions_for(node) if a.label == STRATEGY_PROPOSAL_LABEL]

    assert len(placeholders) == 1
    placeholder = placeholders[0]
    assert placeholder.kind == "strategy"
    assert placeholder.factor_names == node.factor_names
    assert placeholder.signal is node.signal
    assert placeholder.gating is node.gating
    assert placeholder.composition is node.composition
    assert placeholder.detail == "pending LLM strategy proposal"
    assert proposal.calls == 0
    assert generator._strategy_proposal_failures == {}


def test_a_transient_failure_is_retried_without_spending_the_slot(monkeypatch) -> None:
    """A dropped connection is replayed; only the answer spends the node's slot."""

    monkeypatch.setattr(actions_module, "STRATEGY_PROPOSAL_BACKOFF_SECONDS", (0.0, 0.0))
    proposal = _CountingProposal(_candidate(), raise_for=1)
    generator = ActionGenerator(strategy_engine=proposal, strategy_context_factory=lambda node: node)
    node = _node("n0005", ("a", "b"))

    action = generator.materialize_strategy_proposal(node)

    assert action is not None
    assert proposal.calls == 2, "the transport failure must be replayed once"
    assert generator.strategy_proposal_rounds == 1
    assert generator._strategy_proposed_nodes == {"n0005"}
    # A retried call that succeeded is not a failure the node should be charged
    # for, or the arm would be withdrawn after three hiccups.
    assert generator._strategy_proposal_failures == {}
    assert not [note for note in generator.notes if "gave_up" in note]


def test_three_failures_withdraw_the_placeholder_and_are_recorded() -> None:
    """An unanswerable node stops offering the arm, and says so."""

    proposal = _CountingProposal(None, raise_for=99, error=ValueError("strategy proposal must use 2-6 factors"))
    generator = ActionGenerator(strategy_engine=proposal, strategy_context_factory=lambda node: node)
    node = _node("n0006", ("a", "b"))

    for attempt in range(1, STRATEGY_PROPOSAL_MAX_FAILURES):
        assert generator.materialize_strategy_proposal(node) is None
        # Below the threshold the arm stays open: one failed proposal is not
        # evidence the node can never answer one.
        assert [a for a in generator._proposed_strategy_actions(node) if a.label == STRATEGY_PROPOSAL_LABEL]
        assert proposal.calls == attempt, "a validator refusal is not worth replaying"

    assert generator.materialize_strategy_proposal(node) is None

    assert proposal.calls == STRATEGY_PROPOSAL_MAX_FAILURES
    assert generator.strategy_proposal_rounds == 0
    assert generator._strategy_proposed_nodes == {"n0006"}
    assert generator._proposed_strategy_actions(node) == []
    assert any(
        note.startswith("strategy_proposal_error:ValueError") for note in generator.notes
    )
    assert "strategy_proposal_gave_up:n0006" in generator.notes


# --------------------------------------------------------------------------- #
# The expansion draw.
# --------------------------------------------------------------------------- #


def test_expand_takes_the_proposal_placeholder_before_the_factor_moves() -> None:
    """The placeholder's position in the list must not decide whether it is taken."""

    proposal = _CountingProposal(_candidate())
    generator = ActionGenerator(
        factor_registry=_registry(30),
        strategy_engine=proposal,
        strategy_context_factory=lambda node: node,
    )
    engine = SearchEngine(evaluate=_UnusedEvaluator(), actions=generator, total_credits=24)
    node = _node("n0007", ("a", "b"))
    engine.nodes[node.node_id] = node

    actions = generator.actions_for(node)
    labels = [action.label for action in actions]
    assert labels.index(STRATEGY_PROPOSAL_LABEL) > 0, labels
    assert len(actions) > 1

    child = engine.expand(node, actions)

    assert child is not None
    assert child.path[-1] == "strategy_proposal:probe"
    assert proposal.calls == 1


def test_the_expansion_draw_is_reproducible_and_not_the_list_order() -> None:
    """The same seed draws the same action, and the draw is a draw."""

    actions = [_action("add_factor:a"), _action("add_factor:b")]

    def drawn(node_id: str) -> str:
        engine = SearchEngine(
            evaluate=_UnusedEvaluator(), actions=_NoActionsForGeneration(), total_credits=24
        )
        node = _node(node_id, ("a",))
        engine.nodes[node.node_id] = node
        child = engine.expand(node, actions)
        assert child is not None
        return child.path[-1]

    node_ids = [f"n{index:04d}" for index in range(12)]
    labels = [drawn(node_id) for node_id in node_ids]

    assert set(labels) == {"add_factor:a", "add_factor:b"}, labels
    assert labels == [drawn(node_id) for node_id in node_ids]


def test_the_draw_uses_the_run_seed_the_engine_was_given() -> None:
    """Two seeds are two routes, so a resumed run can be reproduced on purpose."""

    actions = [_action("add_factor:a"), _action("add_factor:b")]

    def drawn(node_id: str, seed: int) -> str:
        engine = SearchEngine(
            evaluate=_UnusedEvaluator(),
            actions=_NoActionsForGeneration(),
            total_credits=24,
            seed=seed,
        )
        node = _node(node_id, ("a",))
        engine.nodes[node.node_id] = node
        child = engine.expand(node, actions)
        assert child is not None
        return child.path[-1]

    node_ids = [f"n{index:04d}" for index in range(12)]
    shared = [node_id for node_id in node_ids if drawn(node_id, DEFAULT_RUN_SEED) != drawn(node_id, 7)]
    assert shared, "the seed must actually reach the draw"


# --------------------------------------------------------------------------- #
# The seed as a run-level knob.
# --------------------------------------------------------------------------- #
#
# One seed governs both draws, and a caller changes it from the command line.
# The risk this section guards is not "the option is spelled wrong" but "the
# option is accepted and dropped": the run then takes the default route while
# the command line says otherwise, and every later reading of the tree is
# attributed to the wrong seed.


def test_the_command_line_seed_reaches_every_construction_point(monkeypatch, tmp_path: Path) -> None:
    """Drive the real command and read the seed at the places that consume it.

    The command runs through the real ``run_search``, so the two construction
    points inside it are the live ones; spies read the keyword each receives.
    Two things are replaced.  ``--no-proposals`` keeps the LLM wiring out of a
    test that is about a number.  The engine's own loop is stubbed, because one
    evaluation against a synthetic panel is a forty-second backtest that says
    nothing about whether a keyword travelled -- the loop's behaviour has its own
    tests, and this one is about the wiring that feeds it.
    """

    from typer.testing import CliRunner

    from rdagent.app.gf_rd_loop import search as search_cli
    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module
    from rdagent.scenarios.gf_quant.strategy.search import runner as runner_module
    from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
    from rdagent.scenarios.gf_quant.strategy.search.isolation import SearchPaths

    cache_root = tmp_path / "cache"
    synthetic_cache(
        cache_root,
        symbols=tuple(f"S{index:03d}.XSHE" for index in range(12)),
        dates=pd.bdate_range("2022-01-03", "2023-12-29"),
        seed=23,
    )
    # The command resolves an isolated root from --data-root and --run-name; both
    # are replaced so the run lands under tmp_path instead of the ignore folder.
    monkeypatch.setattr(
        search_cli,
        "isolated_paths",
        lambda _name: SearchPaths(
            root=tmp_path,
            cache=cache_root,
            sidecar=tmp_path / "sidecar",
            work=tmp_path / "work",
            log=tmp_path / "log",
        ),
    )

    real_generator = ActionGenerator
    real_engine = SearchEngine
    seen: dict[str, object] = {}

    def generator(**kwargs):
        seen["generator"] = kwargs.get("seed")
        return real_generator(**kwargs)

    def engine(**kwargs):
        seen["engine"] = kwargs.get("seed")
        return real_engine(**kwargs)

    def stub_run(self, root, *, max_nodes=200):
        self.seed_root(root)
        return engine_module.SearchRunResult(
            best=None,
            best_candidate=None,
            nodes=list(self.nodes.values()),
            ledger=self.ledger,
        )

    monkeypatch.setattr(runner_module, "ActionGenerator", generator)
    monkeypatch.setattr(runner_module, "SearchEngine", engine)
    monkeypatch.setattr(engine_module.SearchEngine, "run", stub_run)

    app = typer.Typer()
    app.command()(search_cli.main)
    report = tmp_path / "report.json"
    result = CliRunner().invoke(
        app,
        [
            "--data-root", "test",
            "--run-name", "seed-probe",
            "--credits", "1",
            "--no-proposals",
            "--seed", "7",
            "--report", str(report),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == {"generator": 7, "engine": 7}
    assert json.loads(report.read_text(encoding="utf-8"))["seed"] == 7

    # The declared-panel helper is the third construction point.  It is off the
    # command's route, so it is read directly.
    helper = runner_module.build_action_generator(factor_names=("a", "b"), seed=7)
    assert helper.seed == 7
    assert runner_module.build_action_generator(factor_names=("a", "b")).seed == DEFAULT_RUN_SEED
