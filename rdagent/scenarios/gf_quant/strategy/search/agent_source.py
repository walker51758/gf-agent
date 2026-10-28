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
before a strategy becomes a proposition.  A factor the screen refuses is rewritten
once, with the refusal as the feedback (plan 5.1 step 4), and dropped if the
rewrite still does not compute: the set survives as long as one factor does, and
a set with nothing left is the only case that fails.  A refused candidate is
recorded in :attr:`AgentProposalSource.log` rather than silently dropped.

**Nothing here spends a credit.**  The source only proposes; the engine charges
per candidate it evaluates, which keeps the accounting in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.search.factor_agent import (
    MAX_FACTORS_PER_ROOT,
    DataValidationMiddleware,
    FactorAgent,
    FactorDraft,
    FactorVerdict,
    factor_bounds,
)
from rdagent.scenarios.gf_quant.strategy.search.critique import (
    BOX_FACTOR,
    BOX_STRATEGY,
    Critique,
    CritiqueAgent,
    CritiqueInputs,
    rule_fallback,
)
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    AGENT_ERROR,
    AGENT_FACTOR,
    AGENT_INTUITION,
    AGENT_NOVELTY,
    AGENT_OK,
    AGENT_PARTIAL,
    AGENT_REFUSED,
    AGENT_STRATEGY,
    EVENT_AGENT,
    EVENT_CRITIQUE,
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
    agent_payload,
    critique_payload,
    intuition_thread,
    node_thread,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import (
    VERDICT_DUPLICATE,
    VERDICT_NOVEL,
)
from rdagent.scenarios.gf_quant.strategy.search.node_policy import (
    default_structure,
    factor_stats_from,
    normalise_frequency,
)
from rdagent.scenarios.gf_quant.strategy.search.rebind import rebind
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    EDGE_FACTOR_EDIT,
    EDGE_INTUITION_ROOT,
    EDGE_JOINT_EDIT,
    EDGE_STRATEGY_EDIT,
    EDGE_SEED,
    MAX_FACTORS,
    configuration_hash,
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
    #: How many slots entered the rewrite loop.  Not the number of rewrite calls:
    #: a single slot can spend up to ``novelty.REWRITE_ATTEMPTS`` of those, and
    #: the first-pass duplicate count the report derives from this has to be a
    #: count of drafts.
    slots_rewritten: int = 0
    error: str = ""
    outcomes: list[RootOutcome] = field(default_factory=list)
    #: Per rewritten slot: how many conversation rounds it took, whether the
    #: context was truncated, and the turns themselves.  Carried here so the
    #: journal can show a slot's whole dialogue and the report can say how many
    #: rounds we to the earlier ones -- see ``novelty._SlotDialogue``.
    dialogue_contexts: tuple[dict[str, Any], ...] = ()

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
    #: One line per repair pass: which factors were refused, which of them came
    #: back usable and which were dropped.  Plan 5.1 step 4 asks the report to
    #: mark a dropped factor; the mark is only readable next to the rewrite that
    #: was tried first, so the two travel together.
    factor_repairs: list[dict[str, Any]] = field(default_factory=list)
    strategy_refusals: list[tuple[str, str]] = field(default_factory=list)
    frequency_notes: list[str] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    #: Every critique this source produced, in the order the branches met them.
    #: It lives on the log rather than only on the nodes because the report needs
    #: the reasoning of an expansion that produced *no* child as well -- a critique
    #: whose plans were all refused is exactly the case a reader has to be able to
    #: explain afterwards.
    critiques: list[dict[str, Any]] = field(default_factory=list)

    def count(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1

    def as_payload(self) -> dict[str, Any]:
        return {
            "root_round": self.root_round.as_payload(),
            "factor_scored": [verdict.as_payload() for verdict in self.factor_scored],
            "factor_refusals": [{"node": a, "reason": b} for a, b in self.factor_refusals],
            "factor_repairs": [dict(item) for item in self.factor_repairs],
            "strategy_refusals": [{"node": a, "reason": b} for a, b in self.strategy_refusals],
            "frequency_notes": list(self.frequency_notes),
            "calls": dict(self.calls),
            "critiques": [dict(item) for item in self.critiques],
        }


def _intuition_payload(intuition: Any) -> dict[str, Any]:
    if hasattr(intuition, "as_payload"):
        return dict(intuition.as_payload())
    return dict(intuition) if isinstance(intuition, Mapping) else {}


@dataclass(frozen=True)
class _Origin:
    """Which talk thread one agent call belongs to.

    ``thread`` is the journal's grouping key; the other two fields are the ways
    back into the tree.  A root's programme is designed before any node exists,
    so it names the intuition and carries no node; an expansion names the node
    and carries the intuition the node came from.

    One value is threaded through the proposal builders rather than each of them
    deriving the thread from whatever node was at hand.  The joint path designs
    a strategy against a *shadow* node -- a throwaway copy carrying the rebound
    factor set -- and its id is not in the tree; deriving the thread there would
    file the design under a node nobody can look up.
    """

    thread: str
    intuition_id: str | None = None
    node_id: str | None = None


def _root_origin(intuition_payload: Mapping[str, Any]) -> _Origin:
    """The thread of one intuition's chain, before its root exists."""

    intuition_id = str(intuition_payload.get("intuition_id") or "")
    return _Origin(thread=intuition_thread(intuition_id), intuition_id=intuition_id or None)


def _node_origin(node: Any) -> _Origin:
    """The thread of one expansion: the node it is under."""

    intuition_id = str((getattr(node, "intuition", None) or {}).get("intuition_id") or "")
    return _Origin(
        thread=node_thread(str(node.node_id)),
        intuition_id=intuition_id or None,
        node_id=str(node.node_id),
    )


def _clip(text: Any, limit: int = 48) -> str:
    """A one-line fragment for a title; the whole text stays in the payload."""

    squeezed = " ".join(str(text or "").split())
    return squeezed if len(squeezed) <= limit else squeezed[: limit - 1] + "…"


def _spec_payload(candidate: Any, name: str) -> Any:
    """One spec's own payload, or ``None`` when the candidate carries none.

    A spec's encoder may itself answer ``None`` -- an empty ``GatingSpec`` does,
    because "no gate layers" is not an empty gate -- and that answer is passed
    through rather than turned into ``{}``.
    """

    spec = getattr(candidate, name, None)
    encode = getattr(spec, "as_payload", None)
    if not callable(encode):
        return None
    value = encode()
    return None if value is None else dict(value)


def _payload_of(critique: Critique) -> dict[str, Any]:
    return critique.as_payload()


def _shadow_node(
    node: Any,
    factor_names: Sequence[str],
    signal: Any,
    gating: Any,
    composition: Any,
) -> Any:
    """A throwaway node carrying a candidate factor set, for context building.

    The strategy engine's context is built from a node, and the joint path has to
    describe the *rebound* configuration to it -- a fresh hash, the new factors --
    before that configuration exists in the tree.  The shadow is never inserted
    into the tree, never evaluated and never written to the sidecar as a node; it
    exists for the length of one context build.

    Its id does leave the building, in one place: the proposition built from this
    call takes its edge label from the node it was asked for, so a joint child is
    labelled ``joint_edit:<parent>#shadow:<set>:<strategy>``.  The engine stores
    that label as the parent's child key and the sidecar serialises it, which is
    why the id has to stay unique per set -- two sets sharing a label would
    collide in ``children``.  The node itself is still never inserted, evaluated
    or persisted.
    """

    from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode, configuration_hash

    names = tuple(str(name) for name in factor_names)
    return TreeNode(
        node_id=f"{node.node_id}#shadow",
        path=tuple([*node.path, "shadow"]),
        factor_names=names,
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(names, signal=signal, gating=gating, composition=composition),
        depth=int(getattr(node, "depth", 0)) + 1,
        parent=node.node_id,
        intuition=None if node.intuition is None else dict(node.intuition),
        gate_failures=tuple(getattr(node, "gate_failures", ()) or ()),
        rebalance_frequency=getattr(node, "rebalance_frequency", None),
        provenance=dict(getattr(node, "provenance", {}) or {}),
        factor_stats=dict(getattr(node, "factor_stats", {}) or {}),
    )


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
        critique_agent: Any | None = None,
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
        #: The critique layer.  ``None`` means the run has no model for it, and the
        #: rule fallback answers instead -- the expansion still has to decide which
        #: box to fill, and "no critique agent" is not a reason to stop expanding.
        self.critique_agent = critique_agent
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
        #: The untouched signal payload, cached because the critique compares each
        #: node's signal against it to show only what the strategy changed.
        self._default_signal_payload: dict[str, Any] | None = None
        #: Node readings seen so far, keyed by node id.  The source is handed one
        #: node per expansion and has no view of the tree, so the comparison
        #: material for plan 5.3's fourth group is what it has already seen.
        self._readings: dict[str, dict[str, Any]] = {}
        #: Every critique this source produced, per intuition branch, so the next
        #: expansion can avoid repeating it (fifth group) and so the report can
        #: show the reasoning that led down a branch.
        self._critique_history: dict[str, list[dict[str, Any]]] = {}
        #: Journal lines waiting for the engine to write them; the source owns the
        #: reasoning, the engine owns the stream.  Only used while no sink is
        #: attached -- see :meth:`attach_journal`.
        self._pending: list[tuple[str, dict[str, Any]]] = []
        #: The engine's journal, once it has one.  ``None`` means "queue and let
        #: the caller drain", which is the path every test without a journal
        #: takes.
        self._journal: Any | None = None
        self._refusals_this_expansion: list[dict[str, Any]] = []
        #: How many critiques this run has produced, so each one has a name
        #: (``c_0001``) that the node it steered can quote in provenance.
        self._critique_seq = 0
        self._factor_vocabulary: tuple[str, ...] | None = None
        self._strategy_vocabulary: tuple[str, ...] | None = None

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
        self._record_draft(generation, drafts)
        if not drafts:
            return RootRound(error=getattr(generation, "error", "") or "no drafts")
        if self.novelty_agent is None:
            # With no judge there is no dedup, and the plan's contract is that
            # dedup decides a slot.  Recording it as an unwired round is the
            # honest option; treating every draft as novel would hide the fact
            # that nothing was checked.
            reason = "novelty agent is not wired; no deduplication was performed"
            self._record_judged(None, drafts, error=reason)
            return RootRound(drafts=drafts, error=reason)
        self.log.count("novelty_judge")
        outcome = self.novelty_agent.ensure_novel(drafts)
        self._record_judged(outcome, drafts)
        accepted = tuple(getattr(outcome, "accepted", ()) or ())
        return RootRound(
            drafts=drafts,
            selected=accepted,
            rejected=tuple(getattr(outcome, "rejected", ()) or ()),
            dropped_slots=int(getattr(outcome, "dropped_slots", 0)),
            # Slots, not rewrite calls: with up to five attempts per slot the two
            # differ, and the first-pass duplicate count the report derives from
            # this number has to be a count of drafts.
            slots_rewritten=int(
                getattr(outcome, "slots_rewritten", 0)
                or len(getattr(outcome, "rewritten_titles", ()) or ())
            ),
            dialogue_contexts=tuple(getattr(outcome, "dialogue_contexts", ()) or ()),
        )

    def _record_draft(self, generation: Any, drafts: Sequence[Any]) -> None:
        """The round's first turn: what the intuition agent came back with."""

        requested = int(getattr(self.intuition_agent, "count", 0) or 0) or len(drafts)
        error = str(getattr(generation, "error", "") or "")
        if not drafts:
            status, title = AGENT_ERROR, f"no intuition drafted ({requested} requested)"
        elif len(drafts) < requested or error:
            status, title = AGENT_PARTIAL, f"{len(drafts)} of {requested} intuitions drafted"
        else:
            status, title = AGENT_OK, f"{len(drafts)} intuitions drafted"
        self._say(
            _Origin(thread=THREAD_ROUND),
            agent=AGENT_INTUITION,
            phase=PHASE_DRAFT,
            title=title,
            payload={
                "requested": requested,
                "returned": len(drafts),
                "drafts": [_intuition_payload(draft) for draft in drafts],
                # The generation's own sentence about why it returned less than
                # it was asked for.  Kept verbatim: it is the only record of a
                # retry that failed, and ``partial`` alone does not say which.
                "error": error,
            },
            status=status,
        )

    def _record_judged(self, outcome: Any, drafts: Sequence[Any], *, error: str = "") -> None:
        """The novelty agent: the batch verdict, then one line per rewrite or drop.

        The verdicts come from ``NoveltyOutcome.first_pass`` -- the judgement as
        it was made, before any rewrite.  An intake that does not carry that
        record (a test double, an older implementation) is read from its
        survivors and rejects instead: both keep their own verdict field, so the
        line still says what the gate decided rather than what this method
        guessed.
        """

        first = tuple(getattr(outcome, "first_pass", ()) or ()) if outcome is not None else ()
        if not first and outcome is not None:
            first = (*tuple(getattr(outcome, "accepted", ()) or ()), *tuple(getattr(outcome, "rejected", ()) or ()))
        judged = [
            {
                "intuition_id": str(getattr(draft, "intuition_id", "")),
                "title": str(getattr(draft, "title", "")),
                "verdict": str(getattr(draft, "verdict", "")),
                "nearest_id": str(getattr(draft, "nearest_id", "")),
                "reason": str(getattr(draft, "reason", "")),
                "steer": str(getattr(draft, "steer", "")),
            }
            for draft in first
        ]
        novel = sum(1 for row in judged if row["verdict"] == VERDICT_NOVEL)
        duplicate = sum(1 for row in judged if row["verdict"] == VERDICT_DUPLICATE)
        if error:
            status, title = AGENT_ERROR, "no deduplication: the novelty agent is not wired"
        elif judged:
            status, title = AGENT_OK, f"{len(judged)} judged: {novel} novel, {duplicate} duplicate"
        else:
            status, title = AGENT_OK, "nothing judged"
        self._say(
            _Origin(thread=THREAD_ROUND),
            agent=AGENT_NOVELTY,
            phase=PHASE_JUDGE,
            title=title,
            payload={
                "judged": judged,
                "counts": {VERDICT_NOVEL: novel, VERDICT_DUPLICATE: duplicate},
                **({"error": error} if error else {}),
            },
            status=status,
        )
        if outcome is None:
            return
        rewrites = tuple(getattr(outcome, "rewrites", ()) or ())
        accepted_ids = {str(getattr(item, "intuition_id", "")) for item in (getattr(outcome, "accepted", ()) or ())}
        rejected_ids = {str(getattr(item, "intuition_id", "")) for item in (getattr(outcome, "rejected", ()) or ())}
        contexts = {
            str(item.get("intuition_id", "")): item
            for item in (getattr(outcome, "dialogue_contexts", ()) or ())
        }
        # Which pair is the slot's last one.  The slot's whole dialogue is
        # attached to that turn only: the same five rounds repeated on five
        # events would multiply the journal for no extra information.
        last_pair: dict[str, int] = {}
        for index, (original, _) in enumerate(rewrites):
            last_pair[str(getattr(original, "intuition_id", ""))] = index
        for index, (original, rewritten) in enumerate(rewrites):
            original_id = str(getattr(original, "intuition_id", ""))
            self._record_rewrite(
                original,
                rewritten,
                rejected_ids=rejected_ids,
                accepted_ids=accepted_ids,
                dialogue=contexts.get(original_id),
                include_turns=last_pair.get(original_id) == index,
            )
        # A slot whose rewrite produced no draft has no second turn to record for
        # that attempt, so its break is a line of its own.  The last rewrite event
        # still says ``dropped``; this line says why, and it is written for every
        # broken slot -- including the ones that had already rewritten
        # successfully.  A slot that stops after two good attempts is otherwise
        # indistinguishable from one that spent all five and lost.
        rewritten_from = {str(getattr(original, "intuition_id", "")) for original, _ in rewrites}
        rewritten_ids = {str(getattr(rewritten, "intuition_id", "")) for _, rewritten in rewrites}
        for slot, row in enumerate(judged):
            if row["verdict"] != VERDICT_DUPLICATE:
                continue
            context = contexts.get(row["intuition_id"]) or {}
            broke = str(context.get("break_error") or "")
            never_rewritten = row["intuition_id"] not in rewritten_from and row["intuition_id"] not in rewritten_ids
            if never_rewritten:
                # The tab still has to show that the slot ended here rather than
                # that the agent said nothing.
                self._say(
                    _Origin(
                        thread=intuition_thread(row["intuition_id"]),
                        intuition_id=row["intuition_id"] or None,
                    ),
                    agent=AGENT_NOVELTY,
                    phase=PHASE_REFUSE,
                    title=f'dropped "{_clip(row["title"])}": the rewrite produced no draft',
                    payload={
                        "original": {"intuition_id": row["intuition_id"], "title": row["title"]},
                        "reason": row["reason"],
                        "dropped": True,
                    },
                    status=AGENT_REFUSED,
                )
            elif not broke:
                # Five attempts, every one judged duplicate: nothing broke, and
                # the slot's last rewrite turn already carries ``dropped``.
                continue
            # The refuse turn says *that* a slot with no rewrite at all died;
            # this line says *why* it died, for that slot and for the one that
            # broke after a few good rounds.  The intake's own sentence about the
            # failed call is the only place the parser's or the check's wording
            # survives, and a round that drops four slots without it cannot be
            # diagnosed from its own journal -- which is exactly what happened on
            # the first five-credit run.
            self._post(
                EVENT_SKIP,
                {
                    # Empty on purpose: these drops happen before any node
                    # exists, and the viewer keys ``skip`` on ``node_id``.  An
                    # empty id keeps this line from being read as a statement
                    # about the root while still landing in the stream.
                    "node_id": "",
                    "reason": SKIP_REWRITE_NO_DRAFT,
                    "slot": slot,
                    "intuition_id": row["intuition_id"],
                    "title": row["title"],
                    "error": broke or self._rewrite_error(row["intuition_id"]),
                    # How many rounds did get through, and which attempt broke:
                    # "two rounds, stopped on the third" is the sentence the
                    # report and the reader were missing.
                    "rounds": int(context.get("rounds") or 0),
                    "failed_on_attempt": int(context.get("break_attempt") or 0),
                },
            )

    def _rewrite_error(self, intuition_id: str) -> str:
        """Why the rewrite of that slot produced nothing, or ``""``.

        The intuition agent keeps it; a source wired to a stand-in agent may not,
        which is why the attribute is read defensively rather than assumed.
        """

        errors = getattr(self.intuition_agent, "rewrite_errors", None)
        if not isinstance(errors, dict):
            return ""
        return str(errors.get(intuition_id, "") or "")

    def _record_rewrite(
        self,
        original: Any,
        rewritten: Any,
        *,
        rejected_ids: set[str],
        accepted_ids: set[str],
        dialogue: Mapping[str, Any] | None = None,
        include_turns: bool = False,
    ) -> None:
        """One rewrite turn: the idea it moved to, whether it held, and the dialogue.

        ``dialogue`` is the slot's conversation record.  ``include_turns`` adds
        the rounds themselves -- every question and every answer -- and is set on
        the slot's last turn only, because a reader follows the thread to its end
        and the earlier turns would otherwise be repeated verbatim.
        """

        new_id = str(getattr(rewritten, "intuition_id", ""))
        dropped = new_id in rejected_ids and new_id not in accepted_ids
        verdict = str(getattr(rewritten, "verdict", "") or "")
        if verdict not in {VERDICT_NOVEL, VERDICT_DUPLICATE}:
            # No second verdict was kept on the object; membership is the same
            # reading.  Saying "novel" or "duplicate" from it is what the payload
            # promises, and inventing a reason would not be.
            verdict = VERDICT_DUPLICATE if dropped else VERDICT_NOVEL
        tags = [str(tag) for tag in (getattr(rewritten, "mechanism_tags", ()) or ())]
        title = f'rewrote "{_clip(getattr(original, "title", ""))}"'
        if tags:
            title += f" as {', '.join(tags[:2])}"
        payload: dict[str, Any] = {
            "original": {
                "intuition_id": str(getattr(original, "intuition_id", "")),
                "title": str(getattr(original, "title", "")),
            },
            "reason": str(getattr(original, "reason", "")),
            "steer": str(getattr(original, "steer", "")),
            "rewritten": _intuition_payload(rewritten),
            "verdict": verdict,
            "dropped": dropped,
        }
        if dialogue:
            payload["dialogue_rounds"] = int(dialogue.get("rounds") or 0)
            payload["context_truncated_rounds"] = int(dialogue.get("truncated_rounds") or 0)
            if include_turns:
                payload["dialogue"] = list(dialogue.get("turns") or ())
        self._say(
            _Origin(thread=intuition_thread(new_id), intuition_id=new_id or None),
            agent=AGENT_NOVELTY,
            phase=PHASE_REWRITE,
            title=title,
            payload=payload,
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
        origin = _root_origin(payload)
        outcome = RootOutcome(intuition=intuition)
        if self.factor_agent is None:
            outcome.refusal = "factor agent is not wired"
            self.log.factor_refusals.append((str(payload.get("intuition_id", "")), outcome.refusal))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", outcome.refusal)
            return outcome
        self.log.count("factor_propose")
        drafts = tuple(self.factor_agent.propose(payload, existing=()))
        outcome.factor_drafts = drafts
        self._record_factor_propose(
            origin,
            mode="root",
            requested=self.factors_per_root,
            sets=(drafts,) if drafts else (),
            directive="",
        )
        if not drafts:
            outcome.refusal = "factor agent returned no draft"
            self.log.factor_refusals.append((str(payload.get("intuition_id", "")), outcome.refusal))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", outcome.refusal)
            return outcome
        kept, verdicts = self._screen_with_repair(
            drafts,
            payload,
            anchor=str(payload.get("intuition_id", "")),
            limit=self.max_factors,
            origin=origin,
        )
        outcome.verdicts = tuple(verdicts)
        self._record_factor_screen(origin, self._screen_row(0, verdicts), mode="root")
        if not kept:
            outcome.refusal = "no factor passed data validation: " + "; ".join(
                f"{verdict.draft.name}: {verdict.reason}" for verdict in verdicts
            )
            self.log.factor_refusals.append((str(payload.get("intuition_id", "")), outcome.refusal))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", outcome.refusal)
            return outcome
        chosen = kept[: self.max_factors]
        outcome.factor_names = tuple(draft.name for draft in chosen)
        chosen_set = set(outcome.factor_names)
        outcome.verdicts = tuple(verdict for verdict in verdicts if verdict.draft.name in chosen_set)
        if self.strategy_engine is not None and self.context_factory is not None:
            self._attach_strategy(outcome, payload)
        else:
            reason = "strategy agent is not wired"
            self.log.strategy_refusals.append((str(payload.get("intuition_id", "")), reason))
            self._refuse_say(origin, AGENT_STRATEGY, "strategy", reason)
        return outcome

    def _attach_strategy(self, outcome: RootOutcome, intuition_payload: Mapping[str, Any]) -> None:
        """Ask the strategy agent for the design over this root's factor set."""

        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition
        from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode

        probe = self._probe_node(outcome, intuition_payload)
        origin = _root_origin(intuition_payload)
        self.log.count("strategy_propose")
        try:
            candidate = self.strategy_engine(self.context_factory(probe))
        except Exception as error:  # noqa: BLE001 - a refused strategy is a root without one
            outcome.refusal = ""
            reason = f"{type(error).__name__}: {error}"
            self.log.strategy_refusals.append(
                (outcome.factor_names[0] if outcome.factor_names else "", reason)
            )
            self._refuse_say(origin, AGENT_STRATEGY, "strategy", reason)
            return
        names = tuple(str(name) for name in getattr(candidate, "factor_names", ()) or ())
        foreign = sorted(set(names).difference(set(outcome.factor_names)))
        if foreign:
            reason = f"strategy names factors the root does not hold: {foreign[:3]}"
            self.log.strategy_refusals.append((outcome.factor_names[0], reason))
            self._refuse_say(origin, AGENT_STRATEGY, "strategy", reason)
            return
        outcome.strategy_name = str(getattr(candidate, "name", ""))
        self.strategies[outcome.factor_names] = candidate
        frequency, note = normalise_frequency(
            getattr(candidate, "rebalance_frequency", None), default=self.run_frequency
        )
        outcome.rebalance_frequency = frequency
        if note:
            self.log.frequency_notes.append(f"{outcome.strategy_name}: {note}")
        self._record_strategy_design(
            origin,
            index=0,
            candidate=candidate,
            names=names,
            frequency=frequency,
            note=note,
            directive="",
        )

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
                        # Both spellings of "who wrote this node": the plan calls
                        # it ``producer`` and every reader that predates the plan
                        # reads ``source``.  One value, two names.
                        "producer": "agent_root_round",
                        "source": "agent_root_round",
                        "layer": "strategy" if candidate is not None else "factor",
                        "strategy_name": outcome.strategy_name,
                    },
                )
            )
        return propositions

    # ---- expansion -----------------------------------------------------------

    def expand(self, node: Any, k: int) -> Sequence[Any]:
        """The next layer under one leaf, decided by the critique (plan 5.4).

        Three shapes, and the critique picks between them:

        * only the factor box -> ``k`` complete factor sets, each screened for
          computability and then *rebound* onto the strategy the node already
          has, so the portfolio structure survives a factor-set change;
        * only the strategy box -> ``k`` complete strategies over the same factor
          set;
        * both -> ``k`` factor sets, each followed by one strategy designed over
          it, which is the plan's joint edit.

        The first expansion of a root overrides the critique and asks for one of
        each.  Without that, a critique that keeps pointing at factors leaves the
        strategy channel empty and the search degenerates into "strategy proposals
        are never visited" again.  A root that has no strategy *and* failed is the
        exception: it gets factor plans only, because there is no strategy to
        rebind onto and the factors are the thing that went wrong.

        Everything said here is recorded on ``node:<id>``, and the critique is
        written first: it is what the two proposal calls are answering, so the
        thread reads as "here is the diagnosis, here is what the agents did about
        it" instead of as two answers to a question that arrives later.
        """

        origin = _node_origin(node)
        if node.intuition is None:
            reason = "node carries no intuition to expand"
            self.log.factor_refusals.append((node.node_id, reason))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", reason)
            return []
        if not node.factor_names:
            reason = "node carries no factor set to expand"
            self.log.factor_refusals.append((node.node_id, reason))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", reason)
            return []
        self._record_reading(node)
        self._refusals_this_expansion = []
        critique = self._critique_for(node)
        boxes = self._boxes_for(node, critique)
        self.log.count("expand_" + "+".join(boxes))
        proposals: list[Any] = []
        if node.depth == 1:
            # A root's first expansion is the place the plan overrides the
            # critique (5.3): one factor plan *and* one strategy plan, so both
            # channels have a child to select.  Routing "both boxes" through the
            # joint path here would produce one joint child instead of two
            # separate ones and leave the strategy channel empty again.
            proposals = self._first_expansion(node, k, critique, origin=origin)
        elif BOX_FACTOR in boxes and BOX_STRATEGY in boxes:
            proposals = self._joint_propositions(node, k, critique, origin=origin)
        elif BOX_FACTOR in boxes:
            proposals = self._factor_set_propositions(node, k, critique, kind=EDGE_FACTOR_EDIT, origin=origin)
        else:
            proposals = self._strategy_propositions(node, k, critique, kind=EDGE_STRATEGY_EDIT, origin=origin)
        self._post(
            EVENT_PROPOSAL,
            {
                "node_id": node.node_id,
                "kind": "+".join(boxes),
                "offered": len(proposals),
                "accepted": len(proposals),
                "refusals": list(self._refusals_this_expansion),
            },
        )
        return proposals

    # ---- the stream ----------------------------------------------------------

    def attach_journal(self, journal: Any) -> None:
        """Write this source's events straight into ``journal``, from now on.

        The journal belongs to the engine, so the source is handed a sink rather
        than opening a file: one stream per run, one writer.  Attaching turns
        every event into a line written at the moment it is produced, which is
        what lets a live page show an agent's turn while that agent is still the
        only thing that has happened -- the round alone can take minutes, and a
        queue that empties after the expansion returns shows nothing of it.

        Without a sink the events queue in ``_pending`` and leave through
        :meth:`drain_events`, which is how a test reads them and how the engine
        collects whatever a round produced before the journal existed.  The two
        paths are exclusive: an attached source never queues, so nothing is
        written twice.
        """

        self._journal = journal

    def _post(self, event: str, payload: Mapping[str, Any]) -> None:
        """Hand one event to the sink, or queue it for :meth:`drain_events`."""

        if self._journal is not None:
            self._journal.emit(event, **dict(payload))
            return
        self._pending.append((event, dict(payload)))

    def _say(
        self,
        origin: _Origin,
        *,
        agent: str,
        phase: str,
        title: str,
        payload: Mapping[str, Any] | None = None,
        status: str = AGENT_OK,
    ) -> None:
        """Record one agent turn on the thread it belongs to."""

        self._post(
            EVENT_AGENT,
            agent_payload(
                agent=agent,
                phase=phase,
                thread=origin.thread,
                title=title,
                payload=payload,
                status=status,
                intuition_id=origin.intuition_id,
                node_id=origin.node_id,
            ),
        )

    def drain_events(self) -> list[tuple[str, dict[str, Any]]]:
        """Events this source produced for the expansion the engine just ran.

        The journal belongs to the engine and the reasoning belongs here, so a
        source with no sink hands its lines over instead of writing them.
        Draining rather than peeking keeps one expansion's events from being
        emitted twice.  A source with a sink attached has already written
        everything and answers with an empty list, which is the same contract:
        the caller writes what it is given.
        """

        pending = list(self._pending)
        self._pending.clear()
        return pending

    # ---- what the agents said ------------------------------------------------

    def _record_factor_propose(
        self,
        origin: _Origin,
        *,
        mode: str,
        requested: int,
        sets: Sequence[Sequence[FactorDraft]],
        directive: str,
    ) -> None:
        """One factor call, as asked and as answered.

        ``mode`` says which question was put: ``root`` is the flat list for one
        intuition, ``sets`` the several complete sets an expansion asks for.
        Both are recorded with their sets, so a reader can see that the agent
        offered three factors where four were asked for without reading the
        prompt.

        ``requested`` and ``returned`` count *drafts*, in both modes: a root asks
        for ``factors_per_root`` factors and gets however many the agent wrote.
        ``returned`` counting sets instead made the two incomparable in the root
        mode, where there is always exactly one set -- the line read "asked for
        6, returned 1" about a call that returned two factors.  The number of
        sets is its own field, ``set_count``, because an expansion's question is
        genuinely counted that way.
        """

        rows = [
            {"index": index, "drafts": [draft.as_payload() for draft in drafts]}
            for index, drafts in enumerate(sets)
        ]
        total = sum(len(drafts) for drafts in sets)
        if not rows:
            title = "no factor drafted" if mode == "root" else "no factor set"
        elif mode == "root":
            title = f"{total} factor{'s' if total != 1 else ''} in 1 set"
        else:
            title = f"{len(rows)} factor set{'s' if len(rows) != 1 else ''}"
        self._say(
            origin,
            agent=AGENT_FACTOR,
            phase=PHASE_PROPOSE,
            title=title,
            payload={
                "mode": mode,
                "requested": int(requested),
                "returned": total,
                "set_count": len(rows),
                "sets": rows,
                # The critique box this call was answering; empty at a root,
                # because a root's factors come from the intuition alone.
                "directive": directive,
            },
            status=AGENT_OK if rows else AGENT_ERROR,
        )

    def _record_factor_screen(self, origin: _Origin, row: Mapping[str, Any], *, mode: str) -> None:
        """What data validation said about one set, written as that set is done.

        One turn per set, and it lands before anything that depended on the
        result.  A joint expansion designs one strategy per set, so a single
        screen event written after the loop would put the validation *after* the
        designs that used it -- the transcript would tell a causally wrong story
        even though every line in it was true.  The payload keeps the contract's
        shape (``sets`` is a list) with this set as its only row.

        ``mode`` only decides the title.  A root asks for one flat list, so its
        turn keeps the bare counts; an expansion numbers its sets, because
        "set 1: 2 kept, 0 dropped" is what pairs that line with the design that
        follows it.  The set number in the title is 1-based while ``index`` in
        the payload stays 0-based: the payload is read by code, the title by a
        person, and a viewer that names sets "set 1" in one card and "set 0" in
        the next makes the reader stop and reconcile two numbering schemes.

        ``partial`` covers both ways a set can fall short: a factor dropped by
        data validation, and a set that screened cleanly but was then refused --
        a failed rebind, a set that reproduced the node's own factors.  The
        second one drops nothing, so reading only ``dropped`` stamped it ``ok``
        next to a populated ``refusal``, which is the one thing this line must
        not do.
        """

        kept = len(row["kept"])
        dropped = len(row["dropped"])
        title = (
            f"{kept} kept, {dropped} dropped"
            if mode == "root"
            else f"set {int(row['index']) + 1}: {kept} kept, {dropped} dropped"
        )
        self._say(
            origin,
            agent=AGENT_FACTOR,
            phase=PHASE_SCREEN,
            title=title,
            payload={"sets": [dict(row)]},
            status=AGENT_OK if not dropped and not row["refusal"] else AGENT_PARTIAL,
        )

    @staticmethod
    def _screen_row(
        index: int,
        verdicts: Sequence[FactorVerdict],
        *,
        rebound: bool = False,
        refusal: str = "",
    ) -> dict[str, Any]:
        """One set's screening result, in the shape the screen event carries.

        ``kept`` and ``dropped`` partition the factor names by their *latest*
        verdict.  A repaired factor appears twice in ``verdicts`` -- refused,
        then accepted after its rewrite -- and taking the first reading would
        list it as both kept and dropped.
        """

        latest: dict[str, bool] = {}
        for verdict in verdicts:
            latest[verdict.draft.name] = verdict.available
        return {
            "index": int(index),
            "verdicts": [verdict.as_payload() for verdict in verdicts],
            "kept": [name for name, available in latest.items() if available],
            "dropped": [name for name, available in latest.items() if not available],
            "rebound": bool(rebound),
            "refusal": refusal,
        }

    def _record_strategy_design(
        self,
        origin: _Origin,
        *,
        index: int,
        candidate: Any,
        names: Sequence[str],
        frequency: str,
        note: str,
        directive: str,
    ) -> None:
        """One strategy the agent designed, with the specification it chose.

        The spec blocks are the agent's own encoders rather than a hand-built
        summary: a field the strategy contract grows later reaches the viewer
        without a second list here to forget to update.
        """

        name = str(getattr(candidate, "name", "") or "strategy")
        top_n = getattr(getattr(candidate, "composition", None), "top_n", None)
        self._say(
            origin,
            agent=AGENT_STRATEGY,
            phase=PHASE_DESIGN,
            title=f"designed {name} · top_n={top_n if top_n is not None else '—'} {frequency}",
            payload={
                "index": int(index),
                "name": name,
                "hypothesis": str(getattr(candidate, "hypothesis", "") or ""),
                "rule": str(getattr(candidate, "rule", "") or ""),
                "factor_names": [str(factor) for factor in names],
                "composition": _spec_payload(candidate, "composition"),
                "signal": _spec_payload(candidate, "signal"),
                "gating": _spec_payload(candidate, "gating"),
                "rebalance_frequency": frequency,
                "frequency_note": note,
                "directive": directive,
            },
        )

    def _record_factor_repair(
        self,
        origin: _Origin,
        *,
        refused: Sequence[str],
        repaired: Sequence[str],
        dropped: Sequence[str],
        verdicts: Sequence[FactorVerdict] = (),
        note: str = "",
    ) -> None:
        """One repair turn: what was refused, what came back, what was lost."""

        payload: dict[str, Any] = {
            # One pass, and the constant that says so is in ``factor_agent``; the
            # number is repeated here because the event is read without it.
            "attempt": 1,
            "refused": list(refused),
            "rewritten": [
                {"name": verdict.draft.name, "status": verdict.status, "reason": verdict.reason}
                for verdict in verdicts
            ],
            "dropped": list(dropped),
        }
        if note:
            payload["note"] = note
        self._say(
            origin,
            agent=AGENT_FACTOR,
            phase=PHASE_REPAIR,
            title=(
                "repaired "
                f"{len(repaired)} of {len(refused)} refused factor{'s' if len(refused) != 1 else ''}"
                if repaired
                else "the repair produced no usable factor"
            ),
            payload=payload,
            status=AGENT_OK if repaired and not dropped else AGENT_PARTIAL,
        )

    def _refuse_say(
        self,
        origin: _Origin,
        agent: str,
        layer: str,
        reason: str,
        *,
        index: int | None = None,
        directive: str = "",
    ) -> None:
        """One candidate turned down, with the sentence that turned it down.

        A refusal is a turn like any other: the candidate was proposed and did
        not become a child, and a thread that showed only the survivors would
        make the search look like it never tried.
        """

        payload: dict[str, Any] = {"layer": layer, "reason": reason, "directive": directive}
        if index is not None:
            payload["index"] = int(index)
        self._say(
            origin,
            agent=agent,
            phase=PHASE_REFUSE,
            title=f"refused a {layer} candidate",
            payload=payload,
            status=AGENT_REFUSED,
        )

    # ---- the critique --------------------------------------------------------

    def _record_reading(self, node: Any) -> None:
        """Remember what this node measured, so its children can be compared.

        The source never sees the tree; it sees nodes, one expansion at a time.
        The books kept here are therefore "what has been expanded so far", which
        is exactly the material groups four and five of plan 5.3 ask for.
        """

        self._readings[node.node_id] = {
            "node_id": node.node_id,
            "parent": node.parent,
            "depth": node.depth,
            "factor_names": list(node.factor_names),
            "own_q": node.own_q,
            "measurement_valid": bool(node.measurement_valid),
            "gate_passed": bool(node.gate_passed),
            "gate_failures": list(node.gate_failures or ()),
            "metrics": dict(node.metrics or {}),
        }

    def _benchmark_for(self, node: Any) -> dict[str, Any]:
        """Parent and sibling readings, with this node's delta against the parent."""

        parent_id = node.parent
        parent = self._readings.get(parent_id) if parent_id else None
        siblings = [
            reading
            for reading in self._readings.values()
            if reading.get("parent") == parent_id and reading["node_id"] != node.node_id
        ]
        delta: dict[str, Any] = {}
        if parent is not None:
            for key in ("own_q",):
                mine, theirs = node.own_q, parent.get(key)
                if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
                    delta[key] = float(mine) - float(theirs)
            for key, value in (node.metrics or {}).items():
                before = (parent.get("metrics") or {}).get(key)
                if isinstance(value, (int, float)) and isinstance(before, (int, float)):
                    delta[key] = float(value) - float(before)
        return {
            "parent": parent,
            "siblings": siblings[:4],
            "delta_vs_parent": delta,
        }

    def _history_for(self, node: Any) -> tuple[dict[str, Any], ...]:
        key = str((node.intuition or {}).get("intuition_id") or "")
        return tuple(self._critique_history.get(key, ()))

    def _critique_for(self, node: Any) -> Critique:
        """This expansion's critique, from the agent or from the rule fallback.

        The record gets its id here rather than inside either producer: this is
        the one place a critique is minted, so the numbering is per run, in the
        order the branches met their critiques, and it covers the fallback as well
        as the model.  Without it a node could carry a critique but nothing could
        name *which* critique it was.
        """

        inputs = self._critique_inputs(node)
        offered = self._critique_agent_wired()
        if not offered:
            critique = rule_fallback(inputs)
            self.log.factor_refusals.append((node.node_id, "critique agent is not wired; rule fallback used"))
        else:
            self.log.count("critique")
            critique = self.critique_agent.critique(inputs)
        self._critique_seq += 1
        critique = replace(critique, critique_id=f"c_{self._critique_seq:04d}")
        payload = critique.as_payload()
        key = str((node.intuition or {}).get("intuition_id") or "")
        self._critique_history.setdefault(key, []).append(payload)
        self.log.critiques.append(dict(payload, node=node.node_id, branch=key))
        self._post(
            EVENT_CRITIQUE,
            critique_payload(
                node_id=node.node_id,
                critique=payload,
                boxes=self._boxes_for(node, critique),
            ),
        )
        return critique

    def _critique_agent_wired(self) -> bool:
        return self.critique_agent is not None

    def _critique_inputs(self, node: Any) -> CritiqueInputs:
        return CritiqueInputs(
            intuition=dict(node.intuition or {}),
            factor_names=tuple(node.factor_names),
            factor_stats=dict(node.factor_stats or {}),
            metrics=dict(node.metrics or {}),
            benchmark=self._benchmark_for(node),
            history=self._history_for(node),
            gate=dict(node.gate or {}),
            strategy=self._strategy_readings(node),
            # The static vocabulary is the cache's fields and the factor
            # operators; the node's own factor names are added per node, because
            # "点到现有因子" means the factors this node actually holds.
            factor_vocabulary=(*tuple(node.factor_names), *self.factor_vocabulary()),
            strategy_vocabulary=self.strategy_vocabulary(),
        )

    def _strategy_readings(self, node: Any) -> dict[str, Any]:
        """This node's structure with the values it currently holds.

        Plan 5.3's third group asks for the strategy *structure*, and the
        strategy contract asks a directive to name an operator or a parameter.
        Printing the parameter names alone left the model naming a knob whose
        setting it could not see, so the values travel here: the book size, the
        weighting scheme, the caps, the gate layers that are on, the signal
        transforms that differ from the default, and the cadence the node runs at.
        """

        gating = node.gating.as_payload()
        layers: list[dict[str, Any]] = []
        if isinstance(gating, Mapping):
            for layer in gating.get("layers") or ():
                layers.append(dict(layer) if isinstance(layer, Mapping) else {"factor": str(layer)})
        signal_payload = node.signal.as_payload()
        defaults = self._signal_defaults()
        signal = {
            key: value
            for key, value in (signal_payload or {}).items()
            if value != defaults.get(key)
        }
        chosen = node.rebalance_frequency
        return {
            "top_n": node.composition.top_n,
            "weighting": node.composition.weighting,
            "weight_cap": node.composition.weight_cap,
            "weight_floor": node.composition.weight_floor,
            "gating_layers": layers,
            "signal": signal,
            "rebalance_frequency": chosen or self.run_frequency,
            "rebalance_frequency_source": "strategy" if chosen else "run",
            "factor_count": len(node.factor_names),
        }

    def _signal_defaults(self) -> dict[str, Any]:
        if self._default_signal_payload is None:
            from rdagent.scenarios.gf_quant.strategy.candidate import SignalSpec

            self._default_signal_payload = dict(SignalSpec().as_payload() or {})
        return self._default_signal_payload

    def factor_vocabulary(self) -> tuple[str, ...]:
        """Tokens a factor directive may name to count as actionable.

        The cache's own field names plus the factor operators: those are the two
        things a factor edit can actually change, and both are already rendered
        into the factor prompt, so a critique that names one is speaking the
        vocabulary the next agent call will parse.
        """

        if self._factor_vocabulary is not None:
            return self._factor_vocabulary
        fields: tuple[str, ...] = ()
        catalog = getattr(self.factor_agent, "catalog", None) or self.field_catalog
        if catalog is not None and hasattr(catalog, "all_fields"):
            fields = tuple(str(name) for name in catalog.all_fields())
        operators: tuple[str, ...] = ()
        try:
            from rdagent.scenarios.gf_quant.developer.coder import OPERATORS as FACTOR_OPERATORS

            operators = tuple(str(name) for name in FACTOR_OPERATORS)
        except Exception:  # noqa: BLE001 - the operator table is optional material
            operators = ()
        self._factor_vocabulary = tuple([*fields, *operators])
        return self._factor_vocabulary

    def strategy_vocabulary(self) -> tuple[str, ...]:
        """Tokens a strategy directive may name: operator names and parameter names."""

        if self._strategy_vocabulary is not None:
            return self._strategy_vocabulary
        tokens: list[str] = []
        try:
            from rdagent.scenarios.gf_quant.strategy.operators import implemented_operators

            tokens.extend(implemented_operators())
        except Exception:  # noqa: BLE001 - same as above: material, not a dependency
            pass
        import dataclasses as _dc

        from rdagent.scenarios.gf_quant.strategy.candidate import (
            CompositionSpec,
            GateLayer,
            GatingSpec,
            SignalSpec,
        )

        for spec in (SignalSpec, CompositionSpec, GatingSpec, GateLayer):
            tokens.extend(field.name for field in _dc.fields(spec))
        self._strategy_vocabulary = tuple(dict.fromkeys(tokens))
        return self._strategy_vocabulary

    def _boxes_for(self, node: Any, critique: Critique) -> tuple[str, ...]:
        """Which boxes this expansion fills, after the first-expansion rules."""

        if node.depth == 1:
            if self._needs_strategy(node) and self._failed(node):
                return (BOX_FACTOR,)
            return (BOX_FACTOR, BOX_STRATEGY)
        boxes: list[str] = []
        if critique.wants_factor or not critique.wants_strategy:
            boxes.append(BOX_FACTOR)
        if critique.wants_strategy:
            boxes.append(BOX_STRATEGY)
        return tuple(boxes)

    @staticmethod
    def _failed(node: Any) -> bool:
        """Did this node's own measurement fail, rather than come back weak?"""

        return bool(getattr(node, "error", None)) or (
            bool(getattr(node, "evaluated", False)) and not bool(getattr(node, "measurement_valid", False))
        )

    # ---- the three shapes ----------------------------------------------------

    def _factor_set_propositions(
        self,
        node: Any,
        count: int,
        critique: Critique,
        *,
        kind: str,
        strategy_from: Any | None = None,
        origin: _Origin | None = None,
    ) -> list[Any]:
        """``count`` factor sets, each screened, rebound, and offered as a child.

        A set is dropped without a refusal only when it survives: an unavailable
        expression, an empty set and a failed rebind are all recorded, because a
        node that terminal-ed itself has to be explainable afterwards.

        Each set's screen event is written as soon as that set is settled, before
        the design that reads the result.  Written once at the end of the loop
        instead, a joint expansion would read propose, design, design, screen --
        the validation arriving after the decisions it caused.  The payload keeps
        one row, so a screen pairs with its design through the ``index`` they
        both carry, and the order is the order the calls happened in.

        A set that screens cleanly and then gets no strategy leaves its screen
        row without a ``refusal``: the joint refusal is an event of its own, and
        writing it back into the screen would report the same thing twice.
        """

        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition

        origin = origin or _node_origin(node)
        directive = str(critique.factor_directive or "")
        if self.factor_agent is None:
            reason = "factor agent is not wired"
            self.log.factor_refusals.append((node.node_id, reason))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", reason, directive=directive)
            return []
        intuition = node.intuition or {}
        self.log.count("factor_propose")
        sets = tuple(
            self.factor_agent.propose_sets(
                intuition,
                count=int(count),
                feedback=self._feedback_for(node),
                existing=tuple(node.factor_names),
                avoid=self._tried_constructions(node),
            )
        )
        self._record_factor_propose(
            origin, mode="sets", requested=int(count), sets=sets, directive=directive
        )
        if not sets:
            reason = "factor agent returned no complete factor set"
            self.log.factor_refusals.append((node.node_id, reason))
            self._refuse_say(origin, AGENT_FACTOR, "factor_set", reason, directive=directive)
            return []

        proposals: list[Any] = []
        for index, drafts in enumerate(sets):
            accepted, verdicts = self._screen_with_repair(
                drafts,
                intuition,
                anchor=f"{node.node_id}:set{index}",
                limit=self.max_factors,
                origin=origin,
            )
            if not accepted:
                reason = "; ".join(f"{verdict.draft.name}: {verdict.reason}" for verdict in verdicts)
                reason = f"set #{index} passed no data validation: {reason}"
                # The screen is written first: it carries the verdicts that the
                # refusal is the conclusion of.
                self._record_factor_screen(
                    origin, self._screen_row(index, verdicts, refusal=reason), mode="sets"
                )
                self._refuse(node, "factor_set", reason, origin=origin, index=index, directive=directive)
                continue
            names = tuple(draft.name for draft in accepted)
            if names == tuple(node.factor_names):
                reason = f"set #{index} reproduced the node's own factor set"
                self._record_factor_screen(
                    origin, self._screen_row(index, verdicts, refusal=reason), mode="sets"
                )
                self._refuse(node, "factor_set", reason, origin=origin, index=index, directive=directive)
                continue
            outcome = rebind(
                previous=tuple(node.factor_names),
                updated=names,
                signal=node.signal,
                gating=node.gating,
                composition=node.composition,
            )
            if not outcome.ok:
                reason = f"set #{index} could not be rebound: {outcome.refusal} {outcome.detail}".strip()
                self._record_factor_screen(
                    origin, self._screen_row(index, verdicts, refusal=reason), mode="sets"
                )
                self._refuse(node, "factor_set", reason, origin=origin, index=index, directive=directive)
                continue
            self._record_factor_screen(
                origin, self._screen_row(index, verdicts, rebound=True), mode="sets"
            )
            stats = factor_stats_from([verdict for verdict in verdicts if verdict.draft.name in set(names)])
            provenance = {
                "producer": "factor_agent",
                "source": "factor_agent",
                "layer": "factor",
                "strategy_name": str((node.provenance or {}).get("strategy_name", "")),
                "factor_drafts": [draft.as_payload() for draft in accepted],
                "rebind": {"previous": list(node.factor_names), "updated": list(names)},
            }
            cost = _payload_of(critique)
            proposals.append(
                Proposition(
                    kind=kind,
                    label=f"{kind}:{node.node_id}:set{index}",
                    factor_names=names,
                    signal=outcome.signal,
                    gating=outcome.gating,
                    composition=outcome.composition,
                    detail=f"factor set #{index} over intuition {intuition.get('intuition_id', '')}",
                    factor_stats=stats,
                    intuition=dict(intuition),
                    rebalance_frequency=None,
                    provenance=provenance,
                    critique=cost,
                    factor_directive=critique.factor_directive,
                    strategy_directive=critique.strategy_directive,
                )
            )
            if strategy_from is not None:
                # The joint path: this factor set gets its own strategy, designed
                # against the rebound configuration rather than the old one.  The
                # design is filed under *this* node, not the shadow's id, so the
                # thread stays the one the reader clicked.
                shadow = _shadow_node(node, names, outcome.signal, outcome.gating, outcome.composition)
                designed = self._strategy_propositions(
                    shadow,
                    1,
                    critique,
                    kind=EDGE_JOINT_EDIT,
                    template=proposals[-1],
                    origin=origin,
                    set_index=index,
                )
                if designed:
                    proposals[-1] = designed[0]
                else:
                    reason = f"set #{index} got no strategy"
                    self._refuse(node, "joint", reason, origin=origin, index=index, directive=directive)
        return proposals

    def _strategy_propositions(
        self,
        node: Any,
        count: int,
        critique: Critique,
        *,
        kind: str,
        template: Any | None = None,
        origin: _Origin | None = None,
        set_index: int | None = None,
    ) -> list[Any]:
        """Up to ``count`` complete strategies over the node's factor set.

        One call per strategy: the engine answers with one candidate, and the plan
        treats that as one plan.  A call that raises or returns a candidate naming
        factors the node does not hold is refused and does not become a child.

        A design event is written only for a candidate that became a proposition,
        so "the screen said design" always means a child was offered for it.

        ``set_index`` is the factor set this call designs for, passed by the joint
        path, where one call serves one set and the events therefore number by
        set.  The proposition's ``label`` keeps numbering by position: the engine
        keys the proposals it has seen on ``(factor_names, label)``, so reusing a
        set number there would change which proposals it accepts.
        """

        from rdagent.scenarios.gf_quant.strategy.search.engine import Proposition

        origin = origin or _node_origin(node)
        directive = str(critique.strategy_directive or "")
        if self.strategy_engine is None or self.context_factory is None:
            reason = "strategy engine is not wired"
            self.log.strategy_refusals.append((node.node_id, reason))
            self._refuse_say(origin, AGENT_STRATEGY, "strategy", reason, directive=directive)
            return []
        offered_hashes: set[str] = set()
        proposals: list[Any] = []
        for index in range(max(1, int(count))):
            # What the events number: the set, when this call serves one set;
            # otherwise the position among the strategies asked for.
            event_index = index if set_index is None else int(set_index)
            self.log.count("strategy_propose")
            try:
                context = self.context_factory(node)
                candidate = self.strategy_engine(context)
            except Exception as error:  # noqa: BLE001 - a refused strategy is a skipped candidate
                self._refuse(
                    node,
                    "strategy",
                    f"{type(error).__name__}: {error}",
                    origin=origin,
                    index=event_index,
                    directive=directive,
                )
                continue
            names = tuple(str(name) for name in getattr(candidate, "factor_names", ()) or ())
            foreign = [name for name in names if name not in set(node.factor_names)]
            if foreign:
                self._refuse(
                    node,
                    "strategy",
                    f"strategy names factors the node does not hold: {foreign[:3]}",
                    origin=origin,
                    index=event_index,
                    directive=directive,
                )
                continue
            if len(names) < self.min_factors:
                self._refuse(
                    node,
                    "strategy",
                    f"strategy uses {len(names)} factors; the floor is {self.min_factors}",
                    origin=origin,
                    index=event_index,
                    directive=directive,
                )
                continue
            frequency, note = normalise_frequency(
                getattr(candidate, "rebalance_frequency", None), default=self.run_frequency
            )
            if note:
                self.log.frequency_notes.append(f"{node.node_id}: {note}")
            # A strategy that reproduces the configuration the node already holds is
            # not a plan: it would become a child that costs a node and buys nothing.
            # The cost is not theoretical -- the engine treats a repeated
            # configuration as a free cache hit, so a source that kept offering one
            # would run the tree up to ``max_nodes`` without spending a credit, and
            # the run would end on the node rail instead of on the budget.
            # The configuration hash is the right comparison because it is built with
            # a fixed candidate name, so two proposals that differ only in their label
            # are the same configuration.
            shot = configuration_hash(
                names,
                signal=candidate.signal,
                gating=candidate.gating,
                composition=candidate.composition,
                rebalance_frequency=frequency,
            )
            if shot == node.config_hash:
                self._refuse(
                    node,
                    "strategy",
                    f"strategy #{index} reproduces the node's own configuration",
                    origin=origin,
                    index=event_index,
                    directive=directive,
                )
                continue
            if shot in offered_hashes:
                self._refuse(
                    node,
                    "strategy",
                    f"strategy #{index} repeats an earlier proposal",
                    origin=origin,
                    index=event_index,
                    directive=directive,
                )
                continue
            offered_hashes.add(shot)
            base = template
            self._record_strategy_design(
                origin,
                index=event_index,
                candidate=candidate,
                names=names,
                frequency=frequency,
                note=note,
                directive=directive,
            )
            proposals.append(
                Proposition(
                    kind=kind,
                    label=f"{kind}:{node.node_id}:{index}:{getattr(candidate, 'name', 'strategy')}",
                    factor_names=names,
                    signal=candidate.signal,
                    gating=candidate.gating,
                    composition=candidate.composition,
                    detail=str(getattr(candidate, "hypothesis", "") or getattr(candidate, "rule", "")),
                    intuition=dict(node.intuition or {}),
                    rebalance_frequency=frequency,
                    provenance={
                        "producer": "strategy_agent",
                        "source": "strategy_agent",
                        "layer": "strategy",
                        "frequency_note": note,
                        "strategy_name": str(getattr(candidate, "name", "")),
                        "rebind": None if base is None else dict((base.provenance or {}).get("rebind") or {}),
                        "factor_drafts": [] if base is None else list((base.provenance or {}).get("factor_drafts") or []),
                    },
                    factor_stats={} if base is None else dict(base.factor_stats),
                    critique=_payload_of(critique),
                    factor_directive=critique.factor_directive,
                    strategy_directive=critique.strategy_directive,
                )
            )
        return proposals

    def _joint_propositions(
        self, node: Any, count: int, critique: Critique, *, origin: _Origin | None = None
    ) -> list[Any]:
        """Both boxes: factor sets first, then one strategy per set (5.4)."""

        return self._factor_set_propositions(
            node, count, critique, kind=EDGE_JOINT_EDIT, strategy_from=node, origin=origin
        )

    def _first_expansion(
        self, node: Any, count: int, critique: Critique, *, origin: _Origin | None = None
    ) -> list[Any]:
        """A root's first expansion: one factor plan and one strategy plan.

        The critique is not consulted about the shape here -- only about what the
        plans say.  The reason is in the plan's own words: a critique that keeps
        pointing at the factor layer would leave the strategy channel without a
        single child, and the search would go back to "strategy proposals are
        never visited".  The extra credit buys a comparable pair.

        A root that has no strategy *and* failed is the exception: there is no
        strategy to edit, and the factors are what went wrong, so it gets factor
        plans only and the strategy agent is asked again once the factor set is
        sound.
        """

        if self._needs_strategy(node) and self._failed(node):
            return self._factor_set_propositions(
                node, count, critique, kind=EDGE_FACTOR_EDIT, origin=origin
            )
        proposals = self._factor_set_propositions(
            node, 1, critique, kind=EDGE_FACTOR_EDIT, origin=origin
        )
        proposals.extend(
            self._strategy_propositions(node, 1, critique, kind=EDGE_STRATEGY_EDIT, origin=origin)
        )
        return proposals

    def _refuse(
        self,
        node: Any,
        layer: str,
        reason: str,
        *,
        origin: _Origin | None = None,
        index: int | None = None,
        directive: str = "",
    ) -> None:
        if layer.startswith("strategy") or layer == "joint":
            self.log.strategy_refusals.append((node.node_id, reason))
            agent = AGENT_STRATEGY
        else:
            self.log.factor_refusals.append((node.node_id, reason))
            agent = AGENT_FACTOR
        self._refusals_this_expansion.append({"layer": layer, "reason": reason})
        self._refuse_say(
            origin or _node_origin(node),
            agent,
            layer,
            reason,
            index=index,
            directive=directive,
        )

    def _tried_constructions(self, node: Any) -> tuple[str, ...]:
        """What this branch already tried, so the factor agent does not repeat it."""

        key = str((node.intuition or {}).get("intuition_id") or "")
        seen: list[str] = []
        for item in self._critique_history.get(key, ()):
            directive = item.get("factor_directive")
            if directive:
                seen.append(str(directive))
        return tuple(seen)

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
        accepted, verdicts = self._screen_with_repair(
            drafts, intuition, anchor=node.node_id, limit=self.max_factors, origin=_node_origin(node)
        )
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
                    "producer": "factor_agent",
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

    def _screen_with_repair(
        self,
        drafts: Sequence[FactorDraft],
        intuition: Any,
        *,
        anchor: str,
        limit: int | None = None,
        origin: _Origin,
    ) -> tuple[list[FactorDraft], list[FactorVerdict]]:
        """Screen the drafts, rewrite the refused ones once, screen the rewrite.

        Plan 5.1 step 4: 「有因子因为字段缺失或表达式不合法而不可用的，带着原因
        重写该因子；仍不可用的，从这个因子集里剔除……只要还剩至少 1 个可用因子，
        就继续做策略」.  The set is never voided because one factor failed: what
        survives the second screen is what the node carries, and only a set with
        nothing left fails.

        The rewrite is one call (``FACTOR_REPAIR_ATTEMPTS``) and it is skipped
        when there is nowhere to put the replacement -- a set already at the
        factor ceiling would pay a model call for a draft that ``limit`` drops
        again.

        A repair is recorded only when it was tried.  Two early returns above
        spend no model call, and a "repair" line for them would claim a turn that
        never happened -- which is exactly the inference the journal exists to
        prevent.
        """

        accepted, verdicts = self._screen(drafts, limit=limit)
        failures = [verdict for verdict in verdicts if not verdict.available]
        repair = getattr(self.factor_agent, "repair", None)
        if not failures or repair is None:
            return accepted, verdicts
        if limit is not None and len(accepted) >= limit:
            return accepted, verdicts

        refused = [verdict.draft.name for verdict in failures]
        self.log.count("factor_repair")
        # Only names the node does not already hold: re-screening a factor that
        # already passed would evaluate a duplicate row and let a repaired
        # expression shadow a working one under the same name.
        held = {draft.name for draft in accepted}
        replacements = tuple(
            draft for draft in repair(intuition, failures=failures, keep=tuple(accepted)) if draft.name not in held
        )
        if not replacements:
            self.log.factor_repairs.append(
                {
                    "anchor": anchor,
                    "refused": refused,
                    "repaired": [],
                    "dropped": refused,
                    "reason": "the repair call returned no usable replacement",
                }
            )
            self._record_factor_repair(
                origin,
                refused=refused,
                repaired=(),
                dropped=refused,
                note="the repair call returned no usable replacement",
            )
            return accepted, verdicts

        repaired, repaired_verdicts = self._screen(replacements)
        # ``verdicts`` keeps the first screen's record as well: the reason a
        # factor was refused is what the report shows beside its replacement.
        merged = [*accepted, *repaired]
        if limit is not None:
            merged = merged[:limit]
        survived = {draft.name for draft in merged}
        held_names = {draft.name for draft in accepted}
        came_back = [draft.name for draft in merged if draft.name not in held_names]
        lost = [name for name in refused if name not in survived]
        self.log.factor_repairs.append(
            {
                "anchor": anchor,
                "refused": refused,
                "repaired": came_back,
                # A name that is in neither back means the factor is gone: either
                # the rewrite failed the second screen or the ceiling cut it.
                "dropped": lost,
                "reason": "",
            }
        )
        self._record_factor_repair(
            origin,
            refused=refused,
            repaired=came_back,
            dropped=lost,
            verdicts=repaired_verdicts,
        )
        return merged, [*verdicts, *repaired_verdicts]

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
                    "producer": "strategy_agent",
                    "source": "strategy_agent",
                    "layer": "strategy",
                    "frequency_note": note,
                    "strategy_name": str(getattr(candidate, "name", "")),
                },
            )
        ]


