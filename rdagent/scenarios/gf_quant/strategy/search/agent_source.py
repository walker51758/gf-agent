"""The four-agent root chain behind one ``ProposalSource``.

M1 shipped :class:`~rdagent.scenarios.gf_quant.strategy.search.runner.DeclaredProposalSource`,
a seeded source over the declared panels that exists to test the accounting.
This is the production source the plan describes (5.1), and it is the only place
the four agents are joined:

    intuition  ->  novelty  ->  factor  ->  strategy

**A root is a complete program.**  One intuition becomes one root, and that root
carries the factor set the factor agent returned for it -- one to six factors --
and the strategy the strategy agent designed over that set.  Nothing in between
is a node: a node is a configuration the engine can evaluate, and the engine
refuses a configuration with no factor (plan 5.1,：「低于两因子下限的节点不会
展开」was the old rule; the new one is that a node always *has* its program).

That is why the factor and strategy steps happen during root production rather
than as later expansions.  A root offered without factors could not be
materialised at all, and an intuition whose factors do not compute would then
look like a proposal source that returned nothing rather than like a root that
failed data validation.  So:

* **the round** generates five drafts, judges them, rewrites duplicates once,
  and keeps the survivors;
* **each survivor** is turned into one root: the factor agent's set, screened
  for computability; then the strategy agent's design over that set, which
  chooses the cadence;
* **a survivor that gets no usable factor set produces no root**, and the reason
  is recorded.  Fewer than five roots is a legitimate round (5.1 step 3).

**Expansion produces one layer at a time.**  ``expand`` looks at the leaf and
asks the agent that can move it: a factor edit when the leaf holds factors, a
strategy edit when the leaf's factor set has no strategy yet.  Both are the
plan's production edges, and neither replaces the other.

**A proposal that cannot be evaluated is not offered.**  Factors are screened by
:class:`~rdagent.scenarios.gf_quant.strategy.search.factor_agent.DataValidationMiddleware`
before they reach a factor set, and the strategy engine's own validation runs
before a strategy becomes a proposition.  A refused candidate is recorded in
:attr:`AgentProposalSource.log` rather than silently dropped.

**Nothing here spends a credit.**  The source only proposes; the engine charges
per candidate it evaluates, which keeps the accounting in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    MAX_FACTORS_PER_ROOT,
    DataValidationMiddleware,
    FactorAgent,
    FactorDraft,
    FactorVerdict,
    factor_bounds,
)
from rdagent.scenarios.gf_quant.strategy.search.node_policy import (
    default_structure,
    factor_stats_from,
    normalise_frequency,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    EDGE_FACTOR_EDIT,
    EDGE_INTUITION_ROOT,
    EDGE_STRATEGY_EDIT,
    EDGE_SEED,
    MAX_FACTORS,
)

#: How many factor drafts one root may draw on.  The factor agent is asked for
#: ``MAX_FACTORS_PER_ROOT``; the search's own ceiling is the hard bound.
ROOT_FACTOR_LIMIT = MAX_FACTORS_PER_ROOT


@dataclass
class RootOutcome:
    """One intuition's journey from draft to root, kept for the report."""

    intuition: Any
    factor_drafts: tuple[FactorDraft, ...] = ()
    verdicts: tuple[FactorVerdict, ...] = ()
    factor_names: tuple[str, ...] = ()
    strategy_name: str = ""
    rebalance_frequency: str = ""
    refusal: str = ""

    @property
    def became_a_root(self) -> bool:
        return bool(self.factor_names) and not self.refusal

    def as_payload(self) -> dict[str, Any]:
        return {
            "intuition_id": getattr(self.intuition, "intuition_id", ""),
            "title": getattr(self.intuition, "title", ""),
            "factor_names": list(self.factor_names),
            "factor_count": len(self.factor_names),
            "factor_verdicts": [verdict.as_payload() for verdict in self.verdicts],
            "strategy_name": self.strategy_name,
            "rebalance_frequency": self.rebalance_frequency,
            "became_a_root": self.became_a_root,
            "refusal": self.refusal,
        }


@dataclass
class RootRound:
    """One round's intake, kept so the report can say what happened to each slot."""

    drafts: tuple[Any, ...] = ()
    selected: tuple[Any, ...] = ()
    rejected: tuple[Any, ...] = ()
    dropped_slots: int = 0
    rewrite_attempts: int = 0
    error: str = ""
    outcomes: list[RootOutcome] = field(default_factory=list)

    @property
    def roots(self) -> list[RootOutcome]:
        return [outcome for outcome in self.outcomes if outcome.became_a_root]

    def as_payload(self) -> dict[str, Any]:
        return {
            "drafts": [draft.as_payload() for draft in self.drafts],
            "selected": [getattr(draft, "intuition_id", "") for draft in self.selected],
            "rejected": [getattr(draft, "intuition_id", "") for draft in self.rejected],
            "dropped_slots": self.dropped_slots,
            "generated": len(self.drafts),
            "accepted": len(self.selected),
            "roots": len(self.roots),
            "error": self.error,
            "outcomes": [outcome.as_payload() for outcome in self.outcomes],
        }


@dataclass
class ChainLog:
    """What the source did, in order, for the run's notes and the report."""

    root_round: RootRound = field(default_factory=RootRound)
    factor_scored: list[FactorVerdict] = field(default_factory=list)
    factor_refusals: list[tuple[str, str]] = field(default_factory=list)
    strategy_refusals: list[tuple[str, str]] = field(default_factory=list)
    frequency_notes: list[str] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)

    def count(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1

    def as_payload(self) -> dict[str, Any]:
        return {
            "root_round": self.root_round.as_payload(),
            "factor_scored": [verdict.as_payload() for verdict in self.factor_scored],
            "factor_refusals": [{"node": a, "reason": b} for a, b in self.factor_refusals],
            "strategy_refusals": [{"node": a, "reason": b} for a, b in self.strategy_refusals],
            "frequency_notes": list(self.frequency_notes),
            "calls": dict(self.calls),
        }


def _intuition_payload(intuition: Any) -> dict[str, Any]:
    if hasattr(intuition, "as_payload"):
        return dict(intuition.as_payload())
    return dict(intuition) if isinstance(intuition, Mapping) else {}


class AgentProposalSource:
    """The plan's root chain, expressed as a :class:`ProposalSource`.

    Every collaborator is injected.  ``None`` for an agent means "this link is
    not wired in this run", and the source then records that rather than
    substituting one -- a run with no strategy agent produces roots carrying
    their factor sets and no strategy, which is a truthful description of what it
    can do.
    """

    def __init__(
        self,
        *,
        intuition_agent: Any | None,
        novelty_agent: Any | None,
        factor_agent: FactorAgent | Any | None,
        strategy_engine: Any | None,
        context_factory: Any | None,
        factors_per_root: int = ROOT_FACTOR_LIMIT,
        min_factors: int = 1,
        max_factors: int = MAX_FACTORS,
        run_frequency: str = "monthly",
        directions: Mapping[str, int] | None = None,
        notes: list[str] | None = None,
        field_catalog: Any | None = None,
    ) -> None:
        self.intuition_agent = intuition_agent
        self.novelty_agent = novelty_agent
        self.factor_agent = factor_agent
        self.strategy_engine = strategy_engine
        self.context_factory = context_factory
        lower, upper = factor_bounds(max_factors)
        self.factors_per_root = max(lower, min(int(factors_per_root), upper))
        self.min_factors = max(lower, int(min_factors))
        self.max_factors = upper
        self.run_frequency = str(run_frequency)
        self.directions = dict(directions or {})
        self.log = ChainLog()
        self.notes: list[str] = list(notes or [])
        #: Whether :meth:`produce_round` has run.  The round is a thing the caller
        #: does *before* the engine exists (the report needs it even when no root
        #: survives), and ``seed_roots`` must not run it a second time: a second
        #: round would spend five more model calls and write five more rows into
        #: the memory table while the tree only ever sees the first answer.
        self.round_produced = False
        #: What the factor prompt was allowed to name, for the run report.
        self.field_catalog = field_catalog
        #: Factor names the data screen accepted, so a later expansion can see
        #: what a leaf could borrow.
        self.available: dict[str, dict[str, Any]] = {}
        #: The strategy the round's strategy agent produced for each root's factor
        #: set, keyed by that set.  Roots are built before any node exists, so the
        #: design has to be held here until ``seed_roots`` attaches it.
        self.strategies: dict[tuple[str, ...], Any] = {}
        self._field_only: DataValidationMiddleware | None = None

    def report_payload(self) -> dict[str, Any]:
        """The account of this source that the run report renders."""

        payload = self.log.as_payload()
        if self.field_catalog is not None:
            payload["field_catalog"] = self.field_catalog.as_payload()
        payload["available_factors"] = dict(self.available)
        return payload

    # ---- the root round -----------------------------------------------------

    def _novelty_round(self) -> RootRound:
        """Generate, judge, rewrite once, and keep the survivors."""

        if self.intuition_agent is None:
            return RootRound(error="intuition agent is not wired")
        history: Sequence[Any] = ()
        if self.novelty_agent is not None:
            history = self.novelty_agent.memory.recent_history()
        self.log.count("intuition_generate")
        generation = self.intuition_agent.generate(history)
        drafts = tuple(getattr(generation, "drafts", ()) or ())
        if not drafts:
            return RootRound(error=getattr(generation, "error", "") or "no drafts")
        if self.novelty_agent is None:
            # With no judge there is no dedup, and the plan's contract is that
            # dedup decides a slot.  Recording it as an unwired round is the
            # honest option; treating every draft as novel would hide the fact
            # that nothing was checked.
            return RootRound(drafts=drafts, error="novelty agent is not wired; no deduplication was performed")
        self.log.count("novelty_judge")
        outcome = self.novelty_agent.ensure_novel(drafts)
        accepted = tuple(getattr(outcome, "accepted", ()) or ())
        return RootRound(
            drafts=drafts,
            selected=accepted,
            rejected=tuple(getattr(outcome, "rejected", ()) or ()),
            dropped_slots=int(getattr(outcome, "dropped_slots", 0)),
            rewrite_attempts=len(getattr(outcome, "rewritten_titles", ()) or ()),
        )

    def produce_round(self) -> RootRound:
        """The whole round: intuitions, then one root program per survivor."""

        if self.round_produced:
            return self.log.root_round
        self.round_produced = True
        round_result = self._novelty_round()
        for intuition in round_result.selected:
            round_result.outcomes.append(self._root_program(intuition))
        self.log.root_round = round_result
        return round_result

    def _root_program(self, intuition: Any) -> RootOutcome:
        """One intuition -> its factor set -> its strategy.  Or a refusal."""

        payload = _intuition_payload(intuition)
        outcome = RootOutcome(intuition=intuition)
        if self.factor_agent is None:
            outcome.refusal = "factor agent is not wired"
            self.log.factor_refusals.append((str(payload.get("intuition_id", "")), outcome.refusal))
            return outcome
        self.log.count("factor_propose")
        drafts = tuple(self.factor_agent.propose(payload, existing=()))
        outcome.factor_drafts = drafts
        if not drafts:
            outcome.refusal = "factor agent returned no draft"
            self.log.factor_refusals.append((str(payload.get("intuition_id", "")), outcome.refusal))
            return outcome
        kept, verdicts = self._screen(drafts)
        outcome.verdicts = tuple(verdicts)
        if not kept:
            outcome.refusal = "no factor passed data validation: " + "; ".join(
                f"{verdict.draft.name}: {verdict.reason}" for verdict in verdicts
            )
            self.log.factor_refusals.append((str(payload.get("intuition_id", "")), outcome.refusal))
            return outcome
        chosen = kept[: self.max_factors]
        outcome.factor_names = tuple(draft.name for draft in chosen)
        chosen_set = set(outcome.factor_names)
        outcome.verdicts = tuple(verdict for verdict in verdicts if verdict.draft.name in chosen_set)
        if self.strategy_engine is not None and self.context_factory is not None:
            self._attach_strategy(outcome, payload)
        else:
            self.log.strategy_refusals.append(
                (str(payload.get("intuition_id", "")), "strategy agent is not wired")
            )
        return outcome

    def _attach_strategy(self, outcome: RootOutcome, intuition_payload: Mapping[str, Any]) -> None:
        """Ask the strategy agent for the design over this root's factor set."""

        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
        from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode

        probe = self._probe_node(outcome, intuition_payload)
        self.log.count("strategy_propose")
        try:
            candidate = self.strategy_engine(self.context_factory(probe))
        except Exception as error:  # noqa: BLE001 - a refused strategy is a root without one
            outcome.refusal = ""
            self.log.strategy_refusals.append(
                (outcome.factor_names[0] if outcome.factor_names else "", f"{type(error).__name__}: {error}")
            )
            return
        names = tuple(str(name) for name in getattr(candidate, "factor_names", ()) or ())
        foreign = sorted(set(names).difference(set(outcome.factor_names)))
        if foreign:
            self.log.strategy_refusals.append(
                (outcome.factor_names[0], f"strategy names factors the root does not hold: {foreign[:3]}")
            )
            return
        outcome.strategy_name = str(getattr(candidate, "name", ""))
        self.strategies[outcome.factor_names] = candidate
        frequency, note = normalise_frequency(
            getattr(candidate, "rebalance_frequency", None), default=self.run_frequency
        )
        outcome.rebalance_frequency = frequency
        if note:
            self.log.frequency_notes.append(f"{outcome.strategy_name}: {note}")

    def _probe_node(self, outcome: RootOutcome, intuition_payload: Mapping[str, Any]) -> Any:
        """A stand-in node for the strategy agent's context.

        The real node does not exist yet at this point: the context is what the
        strategy agent reads to design the program that will *become* the node.
        Every field the context factory reads is supplied from the root's own
        data, so the prompt describes the configuration being proposed rather
        than a placeholder.
        """

        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
        from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode, configuration_hash

        signal, gating, composition = default_structure()
        return TreeNode(
            node_id="root_program",
            path=(f"root:{intuition_payload.get('intuition_id', '')}",),
            factor_names=outcome.factor_names,
            signal=signal,
            gating=gating,
            composition=composition,
            config_hash=configuration_hash(
                outcome.factor_names, signal=signal, gating=gating, composition=composition
            ),
            depth=1,
            intuition=dict(intuition_payload),
            node_kind=EDGE_INTUITION_ROOT,
        )

    # ---- roots --------------------------------------------------------------

    def seed_roots(self, count: int) -> Sequence[Any]:
        """One proposition per root program, each carrying its full configuration.

        The proposition holds the factor set and the strategy's specs, so the
        node the engine materialises is evaluable as it stands.  A root with no
        usable factor set never reaches here -- it was refused during the round
        and is reported there with its reason.
        """

        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition

        if not self.round_produced:
            self.produce_round()
        round_result = self.log.root_round
        roots = round_result.roots[: int(count)]
        if not roots:
            self.notes.append(
                "root round produced no usable root: " + (round_result.error or "no intuition survived")
            )
            return []
        propositions: list[Any] = []
        for outcome in roots:
            payload = _intuition_payload(outcome.intuition)
            candidate = self.strategies.get(outcome.factor_names)
            signal, gating, composition = default_structure()
            frequency = outcome.rebalance_frequency or self.run_frequency
            if candidate is not None:
                signal = candidate.signal
                gating = candidate.gating
                composition = candidate.composition
            propositions.append(
                Proposition(
                    kind=EDGE_INTUITION_ROOT,
                    # The label is the intuition's own id, so a root's path names
                    # the idea rather than its position in a list.
                    label=f"root:{payload.get('intuition_id') or len(propositions) + 1}",
                    factor_names=tuple(outcome.factor_names),
                    signal=signal,
                    gating=gating,
                    composition=composition,
                    detail=str(payload.get("title") or ""),
                    factor_stats=factor_stats_from(outcome.verdicts),
                    intuition=payload,
                    rebalance_frequency=frequency,
                    provenance={
                        "source": "agent_root_round",
                        "layer": "strategy" if candidate is not None else "factor",
                        "strategy_name": outcome.strategy_name,
                    },
                )
            )
        return propositions

    # ---- expansion -----------------------------------------------------------

    def expand(self, node: Any, k: int) -> Sequence[Any]:
        """The next layer under one leaf: factors, or a strategy if none yet."""

        if node.intuition is None:
            self.log.factor_refusals.append((node.node_id, "node carries no intuition to expand"))
            return []
        if not node.factor_names:
            self.log.factor_refusals.append((node.node_id, "node carries no factor set to expand"))
            return []
        if self._needs_strategy(node):
            return self._strategy_proposals(node, k)
        return self._factor_proposals(node, k, feedback=self._feedback_for(node))

    def _needs_strategy(self, node: Any) -> bool:
        """Does this leaf hold factors but no strategy of its own?"""

        return str((node.provenance or {}).get("layer", "")) != "strategy"

    def _feedback_for(self, node: Any) -> str:
        """What the last evaluation said about this node, for the next factor round."""

        failures = list(getattr(node, "gate_failures", ()) or ())
        if failures:
            return "上一次回测的门槛失败项：" + "、".join(str(name) for name in failures[:6])
        if node.metrics:
            return f"上一次回测：own_q={getattr(node, 'own_q', None)}"
        return ""

    def _factor_proposals(self, node: Any, k: int, *, feedback: str = "") -> Sequence[Any]:
        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition

        if self.factor_agent is None:
            self.log.factor_refusals.append((node.node_id, "factor agent is not wired"))
            return []
        intuition = node.intuition or {}
        self.log.count("factor_propose")
        drafts = tuple(
            self.factor_agent.propose(intuition, feedback=feedback, existing=tuple(node.factor_names))
        )
        if not drafts:
            self.log.factor_refusals.append((node.node_id, "factor agent returned no usable draft"))
            return []
        accepted, verdicts = self._screen(drafts, limit=self.max_factors)
        if not accepted:
            reasons = "; ".join(f"{verdict.draft.name}: {verdict.reason}" for verdict in verdicts)
            self.log.factor_refusals.append((node.node_id, f"no factor passed data validation: {reasons}"))
            return []
        names = tuple(draft.name for draft in accepted)
        if names == tuple(node.factor_names):
            # Asking an edit to reproduce the set it already holds would spend a
            # credit to re-measure one configuration.  The engine's cache would
            # absorb it, but the tree would still grow an identical child, so the
            # proposal is refused here instead and the refusal is recorded.
            self.log.factor_refusals.append((node.node_id, "factor agent reproduced the node's own factor set"))
            return []
        stats = factor_stats_from([verdict for verdict in verdicts if verdict.draft.name in set(names)])
        return [
            Proposition(
                kind=EDGE_FACTOR_EDIT,
                label=f"factor_edit:{node.node_id}",
                factor_names=names,
                signal=node.signal,
                gating=node.gating,
                composition=node.composition,
                detail=f"{len(names)} factor(s) revised for intuition {intuition.get('intuition_id', '')}",
                factor_stats=stats,
                intuition=dict(intuition),
                # An edit keeps the cadence the strategy chose: the layer being
                # changed is the factor set, and letting a factor edit quietly
                # re-set the frequency would attribute a decision to the wrong
                # agent.
                rebalance_frequency=None,
                provenance={
                    "source": "factor_agent",
                    "layer": "factor",
                    "strategy_name": str((node.provenance or {}).get("strategy_name", "")),
                    "factor_drafts": [draft.as_payload() for draft in accepted],
                },
            )
        ]

    def _screen(
        self, drafts: Sequence[FactorDraft], *, limit: int | None = None
    ) -> tuple[list[FactorDraft], list[FactorVerdict]]:
        """Data validation for each draft, returning the computable ones.

        The middleware holds the acceptance service; when no service is wired the
        drafts are screened for fields and syntax only, and the verdict says so by
        carrying no metrics.  Rank_IC never takes part: it rides along on the
        verdict for the report and no branch here reads it.
        """

        middleware = getattr(self.factor_agent, "validation", None)
        if middleware is None:
            middleware = self._field_only_middleware()
        verdicts: list[FactorVerdict] = []
        kept: list[FactorDraft] = []
        for draft in drafts:
            verdict = middleware.process(draft)
            verdicts.append(verdict)
            self.log.factor_scored.append(verdict)
            if verdict.available:
                kept.append(draft)
                self.available[draft.name] = verdict.as_payload()
            if limit is not None and len(kept) >= limit:
                # The prefix of computable drafts, in the order the agent offered
                # them.  The remainder is still screened -- its verdicts are what
                # the report shows -- but it does not join the node.
                continue
        if limit is not None:
            kept = kept[:limit]
        return kept, verdicts

    def _field_only_middleware(self) -> DataValidationMiddleware:
        middlewares = getattr(self, "_field_only", None)
        if middlewares is not None:
            return middlewares

        class _NoService:
            def process(self, candidate: Any) -> Any:  # pragma: no cover - never called

                raise RuntimeError("no acceptance service is wired")

        catalog = getattr(self.factor_agent, "catalog", None)
        self._field_only = DataValidationMiddleware(catalog=catalog, service=_NoService())
        return self._field_only

    def _strategy_proposals(self, node: Any, k: int) -> Sequence[Any]:
        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition

        if self.strategy_engine is None or self.context_factory is None:
            self.log.strategy_refusals.append((node.node_id, "strategy engine is not wired"))
            return []
        self.log.count("strategy_propose")
        try:
            context = self.context_factory(node)
            candidate = self.strategy_engine(context)
        except Exception as error:  # noqa: BLE001 - a refused strategy is a skipped expansion
            self.log.strategy_refusals.append((node.node_id, f"{type(error).__name__}: {error}"))
            return []
        names = tuple(str(name) for name in getattr(candidate, "factor_names", ()) or ())
        foreign = [name for name in names if name not in set(node.factor_names)]
        if foreign:
            # A strategy may not import a factor the node does not hold: that
            # would be a factor edit wearing a strategy edit's label, and the
            # report would attribute the change to the wrong layer.
            self.log.strategy_refusals.append(
                (node.node_id, f"strategy names factors the node does not hold: {foreign[:3]}")
            )
            return []
        if not self.min_factors <= len(names):
            self.log.strategy_refusals.append(
                (node.node_id, f"strategy uses {len(names)} factors; the floor is {self.min_factors}")
            )
            return []
        frequency, note = normalise_frequency(
            getattr(candidate, "rebalance_frequency", None), default=self.run_frequency
        )
        if note:
            self.log.frequency_notes.append(f"{node.node_id}: {note}")
        return [
            Proposition(
                kind=EDGE_STRATEGY_EDIT,
                label=f"strategy_edit:{node.node_id}:{getattr(candidate, 'name', 'strategy')}",
                factor_names=names,
                signal=candidate.signal,
                gating=candidate.gating,
                composition=candidate.composition,
                detail=str(getattr(candidate, "hypothesis", "") or getattr(candidate, "rule", "")),
                intuition=dict(node.intuition or {}),
                rebalance_frequency=frequency,
                provenance={
                    "source": "strategy_agent",
                    "layer": "strategy",
                    "frequency_note": note,
                    "strategy_name": str(getattr(candidate, "name", "")),
                },
            )
        ]


