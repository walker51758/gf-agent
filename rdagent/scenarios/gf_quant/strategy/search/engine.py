"""Selection / expansion / simulation / backpropagation, on the plan's PUCT.

Three properties define this loop, and each replaces something the first version
did differently.

**The score is the plan's PUCT, with a normalised reward** (plan 6.2)::

    q_norm = tanh(own_q / s)
    score  = q_norm + c_puct * phi * P(child) * sqrt(N_parent) / (1 + N_child)

``s = 0.05`` is five percentage points of annualised excess return, so 5pp maps
to 0.76 and 10pp to 0.96: the reward keeps its sign and its magnitude through a
bounded squash, and the exploration term is of the same order (about 0.63 at
``N_parent = 5``, ``N_child = 1``).  The previous version added three terms of
three different units -- raw Q in [-0.11, 0.11], a bonus up to 1.05 and a depth
term up to 0.33 -- which is why the Q differences never decided anything.  The
depth term is gone (depth is not value) and so is the expansion-motivation
term that stopped the search when a branch's mean Q went negative.

**The prior is ``1 / k``** (plan 6.3): an expansion that offered ``k`` proposals
gives each child ``1/k``.  A constant prior would make a wider expansion
systematically more attractive than a narrow one, which is an artefact of how
many proposals the producer happened to return.

**Only a leaf expands** (plan 5.2).  The walk descends by score until it reaches
a node with no children, and that node is expanded.  An internal node is never
expanded again: it is a fork that has already been taken.  The old rule tried to
expand at every node on the way down, which is why the tree came out as a chain
with branch counts that meant nothing.  A ``terminal`` leaf is skipped in favour
of its best-scoring sibling; when no leaf can take an expansion the run ends and
reports the credits it did not spend.

**The widen arm is off by default** (``widen_cap=0``).  Plan 5.2 schedules an AB
against exactly this rule: allowing an internal node to buy one more batch, same
budget and same seed.  With ``widen_cap=1`` the fork's own reading becomes a
candidate in the same comparison the children take part in -- scored by the same
formula, with the node's ``own_q`` standing in for the batch's value and
``1 + widen_used`` in the place of ``1 + N_child``.  It is a candidate only when
that reading is usable; a node that was never measured cannot ask for more work
on the strength of a zero.  ``widen_cap=0`` offers no such candidate at all, so
the default arm's routes are unchanged.

Candidates come from a :class:`ProposalSource`, not from an action space.  M1
ships only :class:`SyntheticProposalSource`, which exists to test the
accounting; M2 attaches the five agents behind the same two methods.

Failures are values, not exceptions.  A candidate whose backtest raises gets an
``error`` on its node and still costs the credit it spent; a proposal source
that returns nothing gets an attempt recorded on the leaf and no charge.  When a
leaf has failed to produce proposals ``terminal_after_failures`` times in a row
it is marked ``terminal`` and the walk moves to a sibling.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from rdagent.scenarios.gf_quant.strategy.candidate import (
    BacktestSpec,
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.operator_usage import (
    active_operators,
    summarise_strategy_operator_usage,
)
from rdagent.scenarios.gf_quant.strategy.search.budget import (
    BACKTEST_CREDIT,
    DEFAULT_TOTAL_CREDITS,
    CreditLedger,
)
from rdagent.scenarios.gf_quant.strategy.search.control import NullControl
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    CANDIDATE_CHILD,
    CANDIDATE_WIDEN,
    EVENT_BACKPROP,
    EVENT_EVALUATE,
    EVENT_SKIP,
    EVENT_STATE,
    NullJournal,
    SKIP_NO_EXPANSION,
    SKIP_TERMINAL,
    SKIP_WIDEN_REFUSED,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    EDGE_FACTOR_EDIT,
    EDGE_SEED,
    EDGE_STRATEGY_EDIT,
    MAX_FACTORS,
    TreeNode,
    change_summary,
    configuration_hash,
)

# ---- PUCT constants (plan 6.2 / 6.5) ------------------------------------------

# Exploration strength.  The plan's default, and the value its arithmetic is
# worked out with: at N_parent = 5, N_child = 1 the bonus is about 0.63, the
# same order as a 5pp excess return through tanh.
DEFAULT_C_PUCT = 1.0

# The tanh scale, in annualised excess return.  5pp.
DEFAULT_Q_SCALE = 0.05

# ---- expansion arithmetic (plan 6.4) ------------------------------------------

K_MIN = 2
K_MAX = 4

# Two proposal failures in a row turn a leaf terminal (plan 5.4).
DEFAULT_TERMINAL_AFTER_FAILURES = 2

# One seed for the whole run: the proposal source's draw and the walk's
# tie-breaking share it, so a run of one sidecar takes the same route twice.
DEFAULT_RUN_SEED = 42


def proposal_budget(remaining: int) -> int:
    """How many proposals one expansion asks for (plan 6.4).

    ``k = 2`` while ten or fewer credits are left, ``3`` up to 24, ``4`` above
    that, never more than the budget can actually pay for.  Zero remaining means
    no expansion at all, which the caller checks before spending.
    """

    if remaining <= 0:
        return 0
    if remaining <= 10:
        k = K_MIN
    elif remaining <= 24:
        k = 3
    else:
        k = K_MAX
    return max(0, min(k, remaining))


def q_scale_from(own_q: float | None, scale: float) -> float:
    """``tanh(own_q / s)``, or 0.0 where there is nothing to normalise.

    A node with no measurement contributes no exploitation term.  It is not the
    same as a node measured at zero: this one is unknown, and its only claim on
    the search is the exploration term.
    """

    if own_q is None or scale <= 0:
        return 0.0
    return math.tanh(float(own_q) / float(scale))


# ---- the proposal seam ---------------------------------------------------------


@dataclass(frozen=True)
class Proposition:
    """One complete candidate a proposal source offers.

    A proposal is a *whole program*: the factor set, the signal, the gating and
    the composition, plus whatever metric or provenance the producer already
    knows.  That is deliberately more than an edit -- the plan's agents return
    complete factor sets and complete strategies, and a proposal that only says
    "add this factor" leaves the engine to invent the rest.

    ``kind`` is the edge this candidate would create (plan 4.2).  ``metrics`` and
    ``factor_stats`` ride along into the node so the report can show what the
    producer claimed without re-deriving it.
    """

    kind: str
    label: str
    factor_names: tuple[str, ...]
    signal: SignalSpec
    gating: GatingSpec
    composition: CompositionSpec
    detail: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict)
    factor_stats: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    intuition: Mapping[str, Any] | None = None
    rebalance_frequency: str | None = None
    #: The critique this candidate answers, and the boxes it filled (plan 5.3).
    #: Carried on the proposal rather than looked up later: the critique is what
    #: justifies the edit, and it belongs to the child it produced.
    critique: Mapping[str, Any] = field(default_factory=dict)
    factor_directive: str | None = None
    strategy_directive: str | None = None

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("a proposal requires a label")
        if len(self.factor_names) > MAX_FACTORS:
            raise ValueError(f"a proposal may carry at most {MAX_FACTORS} factors: {len(self.factor_names)}")


@runtime_checkable
class ProposalSource(Protocol):
    """Where candidates come from.

    Two methods, both synchronous, both allowed to fail quietly:

    * ``seed_roots(count)`` -- the opening set of programs.  The plan's five
      intuitions become five children of the virtual root.  A source that can
      only deliver three returns three; the run continues with what it has.
    * ``expand(node, k)`` -- the proposals for one leaf, at most ``k`` of them.
      The engine charges a credit per candidate it evaluates, so the source does
      not need to know what a credit is.

    Nothing in this protocol touches the tree or the budget.  That is what keeps
    the accounting in one place.
    """

    def seed_roots(self, count: int) -> Sequence[Proposition]:
        ...

    def expand(self, node: TreeNode, k: int) -> Sequence[Proposition]:
        ...


class SyntheticProposalSource:
    """A proposal source with no model behind it, for tests and smoke runs.

    Two modes, because the two things worth testing here are opposite:

    * **scripted** -- ``root_proposals`` seeds the tree, and ``proposals_for``
      maps a leaf's factor set to the proposals beneath it.  A test can then say
      "this node's children score these numbers" and read the selection that
      followed.
    * **counter** -- with neither supplied, each seed gets ``n`` distinct factors
      from a name pool and each expansion appends one more.  That produces a
      tree with real branching and no external input, which is what a smoke run
      and the 20-credit acceptance test need.

    ``truth`` is an optional per-factor valuation the counter mode uses to make
    one branch better than another, so a test can check that a Q difference --
    rather than the exploration term -- is what the walk followed.  It is not a
    model of anything: it exists to give the evaluator something to differ on.
    """

    def __init__(
        self,
        *,
        root_proposals: Sequence[Proposition] | None = None,
        proposals_for: Callable[[TreeNode, int], Sequence[Proposition]] | None = None,
        pool: Sequence[str] = ("f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07"),
        factors_per_seed: int = 2,
        seed: int = DEFAULT_RUN_SEED,
        top_n: int = 8,
    ) -> None:
        self.root_proposals = None if root_proposals is None else tuple(root_proposals)
        self.proposals_for = proposals_for
        self.pool = tuple(pool)
        self.factors_per_seed = max(1, int(factors_per_seed))
        self.seed = int(seed)
        self.top_n = int(top_n)
        # Recorded so a test can assert what the engine asked for, not only what
        # it got: "k was 4 here" is a fact about the expansion rule.
        self.calls: list[tuple[str, int]] = []

    def seed_roots(self, count: int) -> Sequence[Proposition]:
        self.calls.append(("<seed>", int(count)))
        if self.root_proposals is not None:
            return list(self.root_proposals[:count])
        rng = random.Random(f"synthetic:{self.seed}:seed")
        names = list(self.pool)
        rng.shuffle(names)
        chosen: list[tuple[str, ...]] = []
        cursor = 0
        while len(chosen) < count and cursor + self.factors_per_seed <= len(names):
            chosen.append(tuple(names[cursor : cursor + self.factors_per_seed]))
            cursor += self.factors_per_seed
        if not chosen:
            chosen = [tuple(names[: self.factors_per_seed])]
        return [
            Proposition(
                kind=EDGE_SEED,
                label=f"seed:{index}",
                factor_names=factors,
                signal=SignalSpec(),
                gating=GatingSpec(),
                composition=CompositionSpec(top_n=self.top_n),
                detail="synthetic seed " + "+".join(factors),
            )
            for index, factors in enumerate(chosen)
        ]

    def expand(self, node: TreeNode, k: int) -> Sequence[Proposition]:
        self.calls.append((node.node_id, int(k)))
        if self.proposals_for is not None:
            return list(self.proposals_for(node, k))
        held = set(node.factor_names)
        spare = [name for name in self.pool if name not in held]
        proposals: list[Proposition] = []
        for index, name in enumerate(spare[: max(0, int(k))]):
            factors = tuple([*node.factor_names, name])
            if len(factors) > MAX_FACTORS:
                break
            proposals.append(
                Proposition(
                    kind=EDGE_FACTOR_EDIT,
                    label=f"factor_edit:{node.node_id}:{name}",
                    factor_names=factors,
                    signal=node.signal,
                    gating=node.gating,
                    composition=node.composition,
                    detail=f"synthetic edit adding {name}",
                )
            )
        return proposals


def proposition_from_candidate(
    candidate: StrategyCandidate,
    *,
    kind: str = EDGE_STRATEGY_EDIT,
    label: str | None = None,
    detail: str = "",
    metrics: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Proposition:
    """Adapt an existing ``StrategyCandidate`` into a proposal.

    The strategy proposal engine already speaks in candidates; this is the one
    conversion, kept here rather than in the engine so M2's wiring has a single
    place to call.
    """

    return Proposition(
        kind=kind,
        label=label or candidate.name,
        factor_names=tuple(candidate.factor_names),
        signal=candidate.signal,
        gating=candidate.gating,
        composition=candidate.composition,
        detail=detail,
        metrics=dict(metrics or {}),
        provenance=dict(provenance or {}),
    )


# ---- the run result ------------------------------------------------------------


@dataclass
class SearchRunResult:
    """Everything one run produced, in the order the report reads it."""

    best: TreeNode | None
    best_candidate: StrategyCandidate | None
    nodes: list[TreeNode]
    ledger: CreditLedger
    trace: list[Mapping[str, Any]] = field(default_factory=list)
    evaluations: int = 0
    cache_hits: int = 0
    metrics_by_node: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    operator_usage: Mapping[str, Any] = field(default_factory=dict)
    stopped: bool = False
    # Why the loop left, and how much of the budget it left behind.  Both are
    # reported because a run that ended on an exhausted tree and a run that
    # ended on an exhausted budget mean different things about the tree.
    exit_reason: str = ""
    credits_unspent: int = 0


EXIT_BUDGET = "budget"
EXIT_NO_EXPANDABLE_LEAF = "no_expandable_leaf"
EXIT_STOPPED = "stopped"
EXIT_NODE_RAIL = "node_rail"


def _eligible_score(node: TreeNode) -> bool:
    """Does this node carry a factor set the strategy gate could accept?

    The screen is the worker's own whitelist: at least one factor, at most
    ``MAX_FACTORS``.  One factor is enough -- the worker registers 1-8, so a
    one-factor configuration with the highest Q is the right answer and
    withholding it would turn Q into a tiebreaker among whatever cleared a
    higher floor.

    Zero factors is not: there is no signal to compute from an empty set, so
    such a configuration cannot be registered by anything downstream.  That
    floor of one is not a rule about when the search may branch -- an empty
    node branches freely -- it is a rule about what may be *returned*.
    """

    return 1 <= len(node.factor_names) <= MAX_FACTORS


# ---- the engine ----------------------------------------------------------------


class SearchEngine:
    """One search run over a tree, against a fixed budget.

    The engine owns no data and no model: it reads panels through the evaluator,
    asks the proposal source for candidates and writes the tree it built.  That
    split is what lets the same loop run offline against a synthetic cache and
    against the data machine later, without a code path difference.
    """

    def __init__(
        self,
        *,
        evaluate: Callable[[StrategyCandidate], SearchEvaluation],
        proposals: ProposalSource,
        total_credits: int = DEFAULT_TOTAL_CREDITS,
        universe: str = "csi_all",
        policy: Any | None = None,
        root_count: int = 5,
        seed: int = DEFAULT_RUN_SEED,
        journal: Any | None = None,
        control: Any | None = None,
        c_puct: float = DEFAULT_C_PUCT,
        q_scale: float = DEFAULT_Q_SCALE,
        terminal_after_failures: int = DEFAULT_TERMINAL_AFTER_FAILURES,
        widen_cap: int = 0,
        rebalance_frequency: str = "monthly",
        checkpoint: Callable[["SearchEngine"], None] | None = None,
    ) -> None:
        self.evaluate = evaluate
        self.proposals = proposals
        # Called after every credit has been spent and booked.  The engine does
        # not know what a checkpoint *is* -- a caller uses it to persist the tree
        # mid-run so an interrupted search leaves something to continue from.
        # The hook is read at call time rather than captured, so a caller may
        # attach it after construction (``run_search`` does, because it needs
        # the tree it is about to restore).
        self.checkpoint = checkpoint
        self.ledger = CreditLedger(total=total_credits)
        self.universe = universe
        self.policy = policy
        self.root_count = int(root_count)
        self.seed = int(seed)
        self.c_puct = float(c_puct)
        self.q_scale = float(q_scale)
        # The run-level cadence.  A node may name its own; this is what applies
        # when neither the proposal nor the parent does, and it is recorded on
        # every node it reaches so a reader never has to walk the tree upwards
        # to learn how often a node traded.
        self.rebalance_frequency = str(rebalance_frequency)
        if self.q_scale <= 0:
            raise ValueError("q_scale must be positive; tanh(own_q / s) needs a finite s")
        self.terminal_after_failures = max(1, int(terminal_after_failures))
        # How many extra batches an internal node may be asked for, per node.
        # Zero is the plan's default rule (only a leaf expands); one is the AB arm
        # §5.2 schedules.  Negative is refused rather than clamped: "minus one
        # batch" has no meaning and a clamped value would hide the mistake.
        self.widen_cap = int(widen_cap)
        if self.widen_cap < 0:
            raise ValueError("widen_cap must be zero or positive; it counts re-expansions per node")
        # The prior each child was created with, keyed by (parent id, label).
        # ``1/k`` is written here at creation time and read by every later
        # selection hop, so a node's prior is a fact of how it was offered
        # rather than something the score recomputes from the current tree.
        self._priors: dict[tuple[str, str], float] = {}
        self._failure_counts: dict[str, int] = {}
        # Nodes whose widening attempt produced nothing.  Kept beside the failure
        # counter rather than on the tree: withdrawing a candidate is a fact about
        # this walk, and writing it onto the node would outlive the run that
        # learned it -- a resumed run should be free to ask again.
        self._widen_refused: set[str] = set()
        self._cache: dict[str, SearchEvaluation] = {}
        self.nodes: dict[str, TreeNode] = {}
        self.journal = journal if journal is not None else NullJournal()
        self.control = control if control is not None else NullControl()

    # ---- tree plumbing -----------------------------------------------------

    def _candidate(self, node: TreeNode, *, name: str) -> StrategyCandidate:
        return StrategyCandidate(
            name=name,
            universe=self.universe,
            composition=node.composition,
            factor_names=node.factor_names,
            rule="cross-sectional rank blend",
            hypothesis=f"MCTS node {node.node_id} at depth {node.depth}",
            backtest=BacktestSpec(),
            signal=node.signal,
            gating=node.gating,
            # The node's own cadence, or ``None`` for "the runtime's own".  It
            # reaches the evaluator through the candidate because that is where
            # the decision calendar is built; a node measured at one cadence must
            # never be re-measured at another and keep the first number.
            rebalance_frequency=node.rebalance_frequency,
        )

    def _node_operators(self, node: TreeNode) -> tuple[str, ...]:
        """The strategy operators this node's configuration enables."""

        return active_operators(self._candidate(node, name=f"mcts_{node.node_id}"))

    def _new_node_id(self) -> str:
        return f"n{len(self.nodes):04d}"

    def seed_root(self, root: TreeNode, *, seed_branches: bool = False) -> list[TreeNode]:
        """Register the virtual root and, on a fresh tree, its seeded programs.

        ``seed_branches=False`` is the continuation path: a restored tree already
        carries its children, and re-creating them would both duplicate the
        structure and overwrite the statistics they accumulated.

        Returns the children this call created -- empty on a continuation --
        because the caller has to *evaluate* them.  A seeded program is a
        proposal like any other and the plan charges it like any other: "5 个根
        全部成功时固定消耗 5 额度" (5.1).  Materialising the five without scoring
        them would leave the opening of every run as five unmeasured leaves,
        and the first expansion would happen against an empty value column.

        The seeds are not evaluated *here* because this method owns structure,
        not accounting: the credit is spent by :meth:`simulate` at the caller,
        so a run stopped between two seeds leaves the ledger and the tree in
        agreement.
        """

        self.nodes[root.node_id] = root
        if not seed_branches:
            return []
        if root.children:
            return []
        proposed = list(self.proposals.seed_roots(self.root_count))
        # The round's own lines are written before the roots it produced are
        # materialised.  A source that streams has already written them -- the
        # journal is attached before this call -- and answers here with nothing;
        # a source that queues (or a round produced before the engine existed,
        # which is what ``run_search`` does) has them waiting, and this is the
        # first moment the journal is known to be the right one.
        self._drain_source_events()
        offered = [proposal for proposal in proposed if self._usable(proposal, root)]
        if not offered:
            self.journal.emit(EVENT_SKIP, node_id=root.node_id, reason="no_seed_proposals")
            return []
        prior = 1.0 / len(offered)
        labels = self._resolve_labels(root, [proposal.label for proposal in offered])
        described = [
            {"label": label, "kind": proposal.kind, "detail": proposal.detail, "prior": prior}
            for proposal, label in zip(offered, labels)
        ]
        children: list[TreeNode] = []
        for proposal, label in zip(offered, labels):
            child = self._child(root, proposal, prior=prior, label=label)
            child.node_kind = proposal.kind
            self.journal.emit_expand(
                parent_id=root.node_id,
                node_id=child.node_id,
                depth=child.depth,
                taken={
                    "label": label,
                    "kind": proposal.kind,
                    "detail": proposal.detail,
                    "prior": prior,
                    # Same reason as the expansion path below: a seeded root is a
                    # node the page has to describe from the journal alone until
                    # the run writes its sidecar.
                    "node": child.as_payload(),
                },
                offered=described,
            )
            children.append(child)
        root.expanded = True
        return children

    def _usable(self, proposal: Proposition, parent: TreeNode) -> bool:
        """May this proposal become a node at all?

        Two refusals, both about the candidate rather than about the search: a
        configuration with no factor has no signal to compute and nothing
        downstream could register it, and one above the worker's ceiling could
        never be evaluated.  Neither may be materialised, because a node that
        cannot be scored still costs a visit and would corrupt the parent's
        ratio -- and if it were also evaluated it would spend a credit on a
        guaranteed rejection.

        Recorded as a skip on the parent, so "the producer offered something the
        engine refused" is visible rather than silently dropped.
        """

        if not proposal.factor_names:
            self.journal.emit(
                EVENT_SKIP,
                node_id=parent.node_id,
                reason="proposal_without_factors",
                label=proposal.label,
            )
            return False
        if len(proposal.factor_names) > MAX_FACTORS:
            self.journal.emit(
                EVENT_SKIP,
                node_id=parent.node_id,
                reason="proposal_too_many_factors",
                label=proposal.label,
            )
            return False
        return True

    @staticmethod
    def _resolve_labels(parent: TreeNode, labels: Sequence[str]) -> list[str]:
        """The label each proposal will be materialised under, made unique here.

        A label is the key of two mappings -- ``parent.children`` and the recorded
        prior -- so a second batch that offered the label ``factor_edit:n0003``
        again would overwrite the first batch's child pointer and prior instead of
        adding to them.  Producers name a batch after the node it came from, which
        is exactly the collision the widen arm creates, so uniqueness is enforced
        at the two mappings that require it rather than trusting every source to
        number its own batches.

        The first claim keeps the label as offered, so a run that never widens
        writes the same keys it always did.  Later claims take the first free
        ``#n`` suffix, which is deterministic for a given order of offers, and the
        whole batch is resolved in one pass so two same-labelled proposals inside
        one batch cannot both resolve to the same key.
        """

        used = set(parent.children)
        resolved: list[str] = []
        for label in labels:
            candidate = str(label)
            if candidate in used:
                suffix = 2
                while f"{candidate}#{suffix}" in used:
                    suffix += 1
                candidate = f"{candidate}#{suffix}"
            used.add(candidate)
            resolved.append(candidate)
        return resolved

    def _child(self, parent: TreeNode, proposal: Proposition, *, prior: float, label: str) -> TreeNode:
        node_id = self._new_node_id()
        frequency = proposal.rebalance_frequency or parent.rebalance_frequency or self.rebalance_frequency
        node = TreeNode(
            node_id=node_id,
            path=tuple([*parent.path, label]),
            factor_names=tuple(proposal.factor_names),
            signal=proposal.signal,
            gating=proposal.gating,
            composition=proposal.composition,
            config_hash=configuration_hash(
                proposal.factor_names,
                signal=proposal.signal,
                gating=proposal.gating,
                composition=proposal.composition,
                universe=self.universe,
                rebalance_frequency=proposal.rebalance_frequency,
            ),
            depth=parent.depth + 1,
            parent=parent.node_id,
            factor_stats=dict(proposal.factor_stats),
            provenance=self._provenance_for(parent, proposal),
            intuition=None if proposal.intuition is None else dict(proposal.intuition),
            # A proposal that names a cadence owns it; otherwise the parent's
            # cadence carries, and the run's own is the last resort.  The
            # resolved value is written on the node so the report never has to
            # re-derive it from the tree above.
            rebalance_frequency=frequency,
            node_kind=proposal.kind,
            critique=dict(proposal.critique),
            factor_directive=proposal.factor_directive,
            strategy_directive=proposal.strategy_directive,
        )
        self.nodes[node_id] = node
        parent.children[label] = node_id
        parent.child_labels[label] = proposal.detail or proposal.label
        self._priors[(parent.node_id, label)] = float(prior)
        return node

    @staticmethod
    def _provenance_for(parent: TreeNode, proposal: Proposition) -> dict[str, Any]:
        """The child's provenance, with plan 4.3's keys filled in.

        Four things are added to whatever the producer wrote, and none of them
        replaces a field the plan also keeps elsewhere:

        * ``producer`` -- the plan's name for "who wrote this node".  The producers
          in this build call it ``source``; that spelling stays and the plan's is
          written beside it, so a reader of either finds the answer.
        * the two directive boxes -- the plan puts them under provenance while the
          node's own attributes keep them for older readers.  They are written one
          by one and never merged: a critique that filled only the factor box has
          to leave the strategy box empty.
        * ``critique_id`` -- the identity of the critique that asked for this edit,
          copied from the critique record the proposal carries so the node and its
          ``critique`` block name the same record.
        * ``change_summary`` -- what the edit did, counted from the producer's own
          ``rebind`` (the previous and updated factor sets).  A node hanging off
          the virtual root is not an edit and gets an empty summary, because there
          is no earlier configuration to compare it with.
        """

        provenance = dict(proposal.provenance or {})
        if "producer" not in provenance and provenance.get("source"):
            provenance["producer"] = provenance["source"]
        provenance.setdefault("factor_directive", proposal.factor_directive)
        provenance.setdefault("strategy_directive", proposal.strategy_directive)
        critique_id = (proposal.critique or {}).get("critique_id")
        if critique_id:
            provenance["critique_id"] = str(critique_id)
        if parent.depth >= 1:
            rebind = provenance.get("rebind")
            rebind = rebind if isinstance(rebind, Mapping) else {}
            previous = rebind.get("previous")
            updated = rebind.get("updated")
            provenance["change_summary"] = change_summary(
                parent.factor_names if previous is None else tuple(str(name) for name in previous),
                proposal.factor_names if updated is None else tuple(str(name) for name in updated),
                detail=proposal.detail,
            )
        provenance.setdefault("change_summary", "")
        return provenance

    # ---- the score ---------------------------------------------------------

    def prior_for(self, parent: TreeNode, label: str) -> float:
        """The prior the child was offered with; ``1/k`` at creation time.

        A child created by this run has its prior recorded on the way in.  A
        child restored from a sidecar written before priors were recorded has
        none -- and the fallback is **not** 1.0.  A constant prior is the exact
        defect the plan removes (6.3: "继续用常数 1 会让方案多的扩展天然占优"),
        so the fallback is the same rule applied to what the restored tree
        knows: ``1 / (number of siblings)``.  For a node with one child that is
        1.0, which is correct rather than a default; for any fork it is 1/k.
        """

        recorded = self._priors.get((parent.node_id, label))
        if recorded is not None:
            return float(recorded)
        return 1.0 / max(len(parent.children), 1)

    def q_norm(self, node: TreeNode) -> float:
        """``tanh(own_q / s)``, read only when the measurement is usable."""

        return q_scale_from(node.own_q if node.measurement_valid else None, self.q_scale)

    def exploration_bonus(self, parent: TreeNode, child: TreeNode, prior: float) -> float:
        """``c_puct * phi * P(child) * sqrt(N_parent) / (1 + N_child)``.

        The plan's substitution against the classic ``sqrt(ln N / (1 + N))``:
        the numerator is the un-logged parent visit count, which is what the
        plan's arithmetic in 6.2 is worked through with.
        """

        parent_visits = max(int(parent.visits), 1)
        return (
            self.c_puct
            * self.ledger.phi
            * float(prior)
            * math.sqrt(parent_visits)
            / (1.0 + int(child.visits))
        )

    def score(self, parent: TreeNode, child: TreeNode, prior: float | None = None) -> float:
        """The whole selection score for one child, ``q_norm + bonus``."""

        resolved = self.prior_for(parent, self._label_of(parent, child)) if prior is None else float(prior)
        return self.q_norm(child) + self.exploration_bonus(parent, child, resolved)

    def _label_of(self, parent: TreeNode, child: TreeNode) -> str:
        for label, child_id in parent.children.items():
            if child_id == child.node_id:
                return label
        return ""

    def _score_children(self, parent: TreeNode) -> list[dict[str, Any]]:
        """Every child of ``parent`` with the terms of its score spelled out.

        The five fields are the whole score and nothing else: ``q_norm`` is the
        exploitation half, ``bonus`` the exploration half, and ``score`` their
        sum.  ``own_q`` and ``prior`` are the inputs to those two, carried so a
        reader can recompute the sum rather than trust it.

        There is deliberately no depth column.  The pre-M1 engine added a depth
        term to the score and the plan deletes it; re-emitting the deleted term
        as a "diagnostic" would leave a reader unable to tell whether it is still
        being added, and a future maintainer one edit away from putting it back.

        Strictly read-only: it mutates no node and draws no randomness, so
        recording a decision cannot change it.
        """

        scored: list[dict[str, Any]] = []
        for label, child_id in parent.children.items():
            child = self.nodes[child_id]
            prior = self.prior_for(parent, label)
            bonus = self.exploration_bonus(parent, child, prior)
            q_norm = self.q_norm(child)
            scored.append(
                {
                    "child_id": child_id,
                    "label": label,
                    "depth": child.depth,
                    "own_q": child.own_q,
                    "q_norm": q_norm,
                    "prior": prior,
                    "bonus": bonus,
                    "score": q_norm + bonus,
                    "terminal": bool(child.terminal),
                }
            )
        return scored

    def _batch_count(self, node: TreeNode) -> int:
        """How many batches this node has produced, repaired against the structure.

        The recorded counter is the truth for a tree this build wrote.  A node that
        holds children but records zero produced at least one batch -- a version-1
        sidecar restores every node that way, and a hand-built tree can set neither
        flag -- so the structure wins over the missing record rather than handing
        that node two extra batches it cannot account for.
        """

        recorded = max(0, int(node.expansions))
        if not recorded and node.children:
            return 1
        return recorded

    def _widen_available(self, node: TreeNode) -> bool:
        """May this node be asked for another batch at all?

        Three conditions, all about what has already happened at this fork: the
        arm has to be on, the node has to be internal (a leaf is asked by the
        ordinary expansion path), and its batches have to be under
        ``1 + widen_cap``.  A node whose widening produced nothing is withdrawn by
        ``_register_failure``; asking again would return the same empty answer.
        """

        return (
            self.widen_cap > 0
            and bool(node.children)
            and self._batch_count(node) < 1 + self.widen_cap
            and node.node_id not in self._widen_refused
        )

    def _widen_entry(self, node: TreeNode) -> dict[str, Any] | None:
        """The "ask this node for one more batch" candidate, or ``None``.

        It is scored by the same formula the children are, with three
        substitutions that plan 5.2's AB requires:

        * the value is the node's **own** ``own_q`` -- a batch produced from this
          configuration is expected to be worth what the configuration is worth;
        * the prior is ``1 / (len(children) + 1)``, the same order as a child of
          this fork receives, so the widen arm does not win by arithmetic;
        * the visit divisor is ``1 + N_widen``, the number of batches already
          bought here, because this candidate is not a node with a visit count of
          its own.

        No measurement means no candidate.  ``own_q`` is written whether or not
        the gate passed, but ``measurement_valid`` says whether the sample can
        carry a ranking; substituting 0 for "unknown" would put a fabricated
        reading into the comparison, and the exploration term alone would then be
        what buys the batch.
        """

        if not self._widen_available(node):
            return None
        if node.own_q is None or not node.measurement_valid:
            return None
        widen_used = max(0, self._batch_count(node) - 1)
        prior = 1.0 / (len(node.children) + 1)
        q_norm = self.q_norm(node)
        bonus = (
            self.c_puct
            * self.ledger.phi
            * prior
            * math.sqrt(max(int(node.visits), 1))
            / (1.0 + widen_used)
        )
        return {
            # Not a node id: the candidate stands for a batch under ``node``, and
            # ``_pick`` needs a key that can never collide with a child's.
            "child_id": f"{CANDIDATE_WIDEN}:{node.node_id}",
            "label": f"{CANDIDATE_WIDEN}:{node.node_id}",
            "category": CANDIDATE_WIDEN,
            # Where the batch's children will sit, so the tie-break on depth
            # compares like with like.
            "depth": node.depth + 1,
            "own_q": node.own_q,
            "q_norm": q_norm,
            "prior": prior,
            "bonus": bonus,
            "score": q_norm + bonus,
            "widen_used": widen_used,
            "terminal": False,
        }

    @staticmethod
    def _pick(
        scored: Sequence[Mapping[str, Any]],
        *,
        exclude: frozenset[str] = frozenset(),
    ) -> Mapping[str, Any] | None:
        """The highest-scoring entry that may still be taken.

        Skipped entries are ``terminal`` children -- their subtree cannot take an
        expansion -- and children in ``exclude``, which is how a backtrack tells
        this parent "that branch was tried and led nowhere".  Both are properties
        of the walk, not of the score, so they are filters here rather than terms
        in the formula.  A "one more batch" row is neither: it is never terminal,
        it is never excluded, and ``_widen_entry`` has already decided whether it
        may be offered at all.

        Ties break by ``own_q`` (higher), then by shallower depth, then by node
        id -- plan 6.2's order.  The score alone cannot separate two children
        that have both been visited zero times with the same prior, and leaving
        that to insertion order would make the route a property of the proposal
        list's order rather than of the measurements.
        """

        candidates = [
            entry
            for entry in scored
            if not entry.get("terminal") and str(entry["child_id"]) not in exclude
        ]
        if not candidates:
            return None
        best: Mapping[str, Any] | None = None
        best_key: tuple[float, float, int, str] | None = None
        for entry in candidates:
            own_q = entry.get("own_q")
            key = (
                float(entry["score"]),
                float(own_q) if own_q is not None else -math.inf,
                -int(entry.get("depth", 0)),
                str(entry["child_id"]),
            )
            if best_key is None or key > best_key:
                best_key = key
                best = entry
        return best

    def _margin(
        self,
        scored: Sequence[Mapping[str, Any]],
        best: Mapping[str, Any] | None,
        *,
        exclude: frozenset[str] = frozenset(),
    ) -> float | None:
        """The winning score minus the best sibling that could have been taken."""

        if best is None:
            return None
        others = [
            float(entry["score"])
            for entry in scored
            if entry is not best
            and not entry.get("terminal")
            and str(entry["child_id"]) not in exclude
        ]
        return float(best["score"]) - max(others) if others else None

    def _select(
        self,
        parent: TreeNode,
        hops: list[Mapping[str, Any]] | None,
        *,
        exclude: frozenset[str] = frozenset(),
    ) -> tuple[TreeNode, str] | None:
        """Select a child, optionally recording the hop that got there."""

        scored = self._score_children(parent)
        if not scored:
            return None
        best = self._pick(scored, exclude=exclude)
        if best is None:
            # Every sibling is terminal or already tried: record the hop that
            # was refused, so the journal can tell "no children" from "no
            # reachable child".
            if hops is not None:
                self.journal.emit_select(
                    parent_id=parent.node_id,
                    chosen_label="",
                    candidates=scored,
                    chosen=None,
                    margin=None,
                )
            return None
        if hops is not None:
            self.journal.emit_select(
                parent_id=parent.node_id,
                chosen_label=str(best["label"]),
                candidates=scored,
                chosen=dict(best),
                margin=self._margin(scored, best, exclude=exclude),
            )
            hops.append(
                {
                    "parent_id": parent.node_id,
                    "chosen_label": str(best["label"]),
                    "score": best["score"],
                }
            )
        return self.nodes[str(best["child_id"])], str(best["label"])

    def select_child(self, parent: TreeNode) -> tuple[TreeNode, str] | None:
        """Pick the child the parent's own statistics point at, recording nothing."""

        return self._select(parent, None)

    # ---- selection from the root -------------------------------------------

    def select_leaf(
        self, root: TreeNode, *, hops: list[Mapping[str, Any]] | None = None
    ) -> TreeNode | None:
        """Descend from ``root`` to the node that should take the next batch.

        The rule is the plan's (5.2): a node with children takes its
        best-scoring child, and a node without children *is* the leaf.  A child
        that is ``terminal`` is never taken.  When the branch the walk commits to
        turns out to hold no expandable leaf, the walk comes back to the fork and
        takes the next-best sibling -- "如果整条路径都不可扩展，换下一条路径".  A
        greedy descent without that backtrack would end the run on one dead
        branch while a live branch sat unvisited at the same depth.

        With ``widen_cap > 0`` an internal node's own "one more batch" request is
        one of the candidates at that fork.  When it wins, the walk returns the
        fork itself: the batch belongs to a node that is already internal, so
        "descend to a leaf" is no longer the whole contract of this method.

        ``hops`` receives one entry per decision actually taken *into* a
        subtree; a hop that led nowhere is removed from the trail, so the record
        shows the route the run used rather than every route it probed.  The
        journal still carries each probe as its own select event, which is the
        difference between "considered" and "went".  A widen decision is not a
        hop and adds none.

        ``None`` means no reachable node can take a batch, which ends the run.
        """

        trail = [] if hops is None else hops
        return self._descend(root, trail, set())

    def _descend(
        self,
        node: TreeNode,
        trail: list[Mapping[str, Any]],
        seen: set[str],
    ) -> TreeNode | None:
        """Depth-first walk to the node that should take the next batch.

        Every row of the candidate list carries a ``category`` saying whether it is
        a child configuration or a request for another batch under this fork; the
        widen row is scored by the same formula and compared in the same list.
        """

        if node.node_id in seen:
            raise RuntimeError(f"selection revisits node {node.node_id}; the tree has a cycle")
        seen.add(node.node_id)
        if not node.children:
            return None if node.terminal else node
        excluded: set[str] = set()
        while True:
            # The category is added here rather than in ``_score_children``: that
            # method's rows are the score decomposition and nothing else, and a
            # consumer that ranks on them should not have to carry a label about
            # which kind of candidate it is holding.  What needs the distinction is
            # the decision record, and that is this method's list.
            scored = [
                {**entry, "category": CANDIDATE_CHILD}
                for entry in self._score_children(node)
            ]
            widen = self._widen_entry(node)
            if widen is not None:
                # The batch request competes on the same formula as the children,
                # in one list: two separate comparisons would need a second rule
                # for which of the two winners to take, and that rule would be a
                # second scoring scheme in disguise.
                scored = [*scored, widen]
            best = self._pick(scored, exclude=frozenset(excluded))
            if best is None:
                # This fork is spent: record the refusal, then let the caller
                # try the next-best child of *its* parent.
                self.journal.emit_select(
                    parent_id=node.node_id,
                    chosen_label="",
                    candidates=scored,
                    chosen=None,
                    margin=None,
                )
                return None
            self.journal.emit_select(
                parent_id=node.node_id,
                chosen_label=str(best["label"]),
                candidates=scored,
                chosen=dict(best),
                margin=self._margin(scored, best, exclude=frozenset(excluded)),
            )
            if best.get("category") == CANDIDATE_WIDEN:
                # The fork itself won: go back and ask it for another batch
                # instead of descending.  No hop is recorded for this -- a hop is
                # a decision taken *into* a subtree, and this one stays here.
                return node
            trail.append(
                {
                    "parent_id": node.node_id,
                    "chosen_label": str(best["label"]),
                    "score": best["score"],
                }
            )
            leaf = self._descend(self.nodes[str(best["child_id"])], trail, seen)
            if leaf is not None:
                return leaf
            trail.pop()
            excluded.add(str(best["child_id"]))

    def expandable_leaves(self) -> list[TreeNode]:
        """Every leaf that is not terminal, for the report and for diagnostics."""

        return [node for node in self.nodes.values() if not node.children and not node.terminal]

    # ---- expansion ---------------------------------------------------------

    def expand(self, node: TreeNode, k: int | None = None) -> list[TreeNode]:
        """Ask the proposal source for up to ``k`` candidates and materialise them.

        A leaf may be expanded once.  After that the node has children and is
        internal by definition (plan 5.2); a caller that tries again gets an empty
        list back rather than a silent second batch, which is what makes
        "expanded" a fact about the tree instead of a convention.

        The exception is the widen arm: with ``widen_cap > 0`` an internal node may
        be asked for ``widen_cap`` more batches, and the check is against the
        batches it has already produced rather than against the boolean.  A node
        whose widening produced nothing is withdrawn for the rest of the run, so a
        source that answers "no" cannot be asked the same question forever.

        The proposals are materialised but *not* evaluated here.  The credit is
        spent by :meth:`simulate`, one per candidate, so the ledger and the tree
        move together and a run stopped between two candidates leaves a
        consistent state.
        """

        if node.children and not self._widen_available(node):
            return []
        if node.terminal:
            return []
        # Read before any child is added: once the batch exists the node holds
        # children, and a count derived then would include the batch being made.
        batches_before = self._batch_count(node)
        budget = proposal_budget(self.ledger.remaining) if k is None else min(int(k), self.ledger.remaining)
        if budget <= 0:
            return []
        try:
            offered = list(self.proposals.expand(node, budget))
        except Exception as error:  # noqa: BLE001 - a producer bug is not a run-ending event
            self.journal.emit(
                EVENT_SKIP,
                node_id=node.node_id,
                reason="proposal_error",
                error=f"{type(error).__name__}: {error}",
            )
            self._register_failure(node)
            return []
        self._drain_source_events()
        accepted: list[Proposition] = []
        seen: set[tuple[str, ...]] = set()
        for proposal in offered:
            if len(accepted) >= budget:
                break
            if not self._usable(proposal, node):
                continue
            referenced = (proposal.factor_names, proposal.label)
            if referenced in seen:
                continue
            seen.add(referenced)
            accepted.append(proposal)
        required = min(K_MIN, budget)
        if len(accepted) < required:
            # Plan 5.1 step 4: a batch that yields fewer than two usable proposals
            # is not a fork.  One child leaves the parent with nothing to choose
            # between, and the tree the plan asks for is a fork whose children
            # compete -- a run of single-child batches is a chain that reports
            # every step as a decision.
            #
            # ``min(K_MIN, budget)`` rather than a flat two: with one credit left
            # the batch cannot be two however many are asked for, and demanding
            # two there would fail every remaining expansion.  That self-lock is
            # the M0 behaviour this milestone deletes.
            self.journal.emit(
                EVENT_SKIP,
                node_id=node.node_id,
                reason="too_few_usable_proposals",
                offered=len(offered),
                accepted=len(accepted),
                required=required,
            )
            self._register_failure(node)
            return []
        prior = 1.0 / len(accepted)
        labels = self._resolve_labels(node, [proposal.label for proposal in accepted])
        described = [
            {"label": label, "kind": proposal.kind, "detail": proposal.detail, "prior": prior}
            for proposal, label in zip(accepted, labels)
        ]
        children: list[TreeNode] = []
        for proposal, label in zip(accepted, labels):
            child = self._child(node, proposal, prior=prior, label=label)
            self.journal.emit_expand(
                parent_id=node.node_id,
                node_id=child.node_id,
                depth=child.depth,
                taken={
                    "label": label,
                    "kind": proposal.kind,
                    "detail": proposal.detail,
                    "prior": prior,
                    # The child as the sidecar would write it.  The sidecar is
                    # written after the loop, so during a live run this event is
                    # the only record of the node that exists anywhere; the viewer
                    # builds the same card for it from here as for a finished run.
                    "node": child.as_payload(),
                },
                offered=described,
            )
            children.append(child)
        node.expanded = True
        node.expansions = batches_before + 1
        self._failure_counts.pop(node.node_id, None)
        return children

    def _drain_source_events(self) -> None:
        """Write the events a proposal source produced while it was asked.

        The critique and the proposal tally are the source's reasoning, but the
        journal is the engine's.  A source opts in by exposing ``drain_events``;
        one that does not (the synthetic source, a test double) writes nothing,
        which is why this is a lookup rather than a protocol method every source
        would have to implement.
        """

        drain = getattr(self.proposals, "drain_events", None)
        if drain is None:
            return
        for event, payload in drain():
            self.journal.emit(event, **payload)

    def _register_failure(self, node: TreeNode) -> None:
        """Count one failed proposal attempt and retire what cannot be asked again.

        A leaf that has failed ``terminal_after_failures`` times becomes
        ``terminal``, which is what moves the walk to its sibling.  An **internal**
        node must never be marked that way: ``_pick`` skips a terminal sibling, so
        a fork marked terminal would take its whole subtree out of reach.  What
        retires instead is the node's widening -- recorded on the engine, which
        withdraws the candidate while leaving the children exactly as they were.
        """

        attempts = self._failure_counts.get(node.node_id, 0) + 1
        self._failure_counts[node.node_id] = attempts
        if attempts >= self.terminal_after_failures:
            if node.children:
                self._widen_refused.add(node.node_id)
                self.journal.emit(
                    EVENT_SKIP,
                    node_id=node.node_id,
                    reason=SKIP_WIDEN_REFUSED,
                    failures=attempts,
                )
                return
            node.terminal = True
            node.error = node.error or "proposal_failure"
            self.journal.emit(
                EVENT_SKIP,
                node_id=node.node_id,
                reason=SKIP_TERMINAL,
                failures=attempts,
            )

    # ---- simulation --------------------------------------------------------

    def simulate(self, node: TreeNode) -> SearchEvaluation:
        """Spend one credit on the node's configuration and return its outcome.

        A cache hit returns the previous outcome for free: the configuration was
        already paid for on another path, and charging twice for one answer
        would make the budget depend on how many routes reach a configuration.
        """

        cached = self._cache.get(node.config_hash)
        if cached is not None:
            self._record_outcome(node, cached)
            return cached.with_cached(True)
        if not self.ledger.can_afford(BACKTEST_CREDIT):
            raise RuntimeError("search budget exhausted before a simulation could run")
        if not node.factor_names:
            # Nothing to score.  No credit is spent and nothing is cached: this
            # is a bookkeeping refusal, not a backtest that ran.  ``expand`` and
            # ``seed_root`` already refuse to materialise such a node, so this
            # only catches a hand-built one.
            outcome = SearchEvaluation(
                own_q=None,
                measurement_valid=False,
                gate_passed=False,
                gate_failures=("strategy_needs_at_least_one_factor",),
                metrics={},
                error="strategy_needs_at_least_one_factor",
            )
            self._record_outcome(node, outcome)
            return outcome
        candidate = self._candidate(node, name=f"mcts_{node.node_id}")
        # The credit is charged before the call and not refunded: the backtest
        # did run, and a ledger that refunded failures would let a run retry a
        # broken configuration for free.
        self.ledger.spend("backtest", BACKTEST_CREDIT)
        # Charged to the node in the same breath as the ledger, so the report's
        # per-leaf cost comes from the spend itself instead of a later recount
        # that could disagree with it.  Only this path charges: a cache hit above
        # returns before here and a factor-less refusal never reaches the ledger.
        node.credits_charged += BACKTEST_CREDIT
        try:
            outcome = self.evaluate(candidate)
        except Exception as error:  # noqa: BLE001 - isolation is the contract
            # The evaluator built by ``build_evaluator`` already isolates; this
            # guards the seam itself, so a caller that passes a bare function
            # (a test, or a future remote path) cannot end the run either.
            outcome = SearchEvaluation(
                own_q=None,
                measurement_valid=False,
                gate_passed=False,
                gate_failures=(f"backtest_error:{type(error).__name__}",),
                metrics={},
                error=f"{type(error).__name__}: {error}",
            )
        self._cache[node.config_hash] = outcome
        self._record_outcome(node, outcome)
        return outcome

    @staticmethod
    def _record_outcome(node: TreeNode, outcome: SearchEvaluation) -> None:
        """Write an outcome's verdict onto the node, hit or miss alike.

        The outcome is a property of the configuration rather than of the path
        that reached it, so every route to a configuration reports the same
        numbers; the visit counter is what stays per path.

        Three things are written and one is deliberately not: ``own_q`` is the
        node's scalar *whether or not the gate passed*, ``measurement_valid`` is
        the sample-sufficiency flag selection reads, and ``gate`` is the
        acceptance verdict for the report.  ``q_sum``/``q_valid`` are kept in
        step with ``own_q`` so the legacy readers (``best_node``, the journal's
        sidecar replay, the viewer) cannot disagree with it.

        ``gate.skipped`` is filled from two real sources, and the field is the
        union because the plan gives a node one gate block: the clauses this
        run's strategy policy holds no threshold for (``outcome.gate_skipped``),
        and the clauses the factor gate did not enforce for this node's own
        factors (``factor_stats[...].gate_skipped``, which is where the current
        regime's switch puts the eight calibrated requirements it sets aside).
        Neither is invented: both are read off a gate that ran.  A clause that no
        factor in the node reports is not claimed, and the list is deduped in
        order because a producer lists them in a fixed order.

        **The union is only accurate while the regime switch is global.**  Today
        ``gate_policy`` names gates, not ``(family, gate)`` pairs, so a suppressed
        clause was set aside for every factor of every node and the union is what
        actually applied.  The day that switch gains a family dimension, one node
        could have a clause enforced for one factor and set aside for another, and
        this list would then say "skipped for this node" about something that was
        partly judged -- at that point it must be split into two fields (the
        policy's own and the factor gate's) instead of merged here.

        The factor directions the evaluation scored with are written into
        ``factor_stats`` here rather than at node creation: they do not exist until
        a panel is registered, and a re-evaluation is the only thing that can
        change them.
        """

        node.evaluated = True
        node.own_q = outcome.own_q
        node.measurement_valid = bool(outcome.measurement_valid) and outcome.own_q is not None
        node.gate_passed = bool(outcome.gate_passed)
        node.gate_failures = tuple(outcome.gate_failures)
        skipped: list[str] = [str(name) for name in outcome.gate_skipped]
        for name in node.factor_names:
            entry = node.factor_stats.get(name)
            if isinstance(entry, Mapping):
                skipped.extend(str(item) for item in (entry.get("gate_skipped") or ()))
        node.gate = {
            "passed": bool(outcome.gate_passed),
            "failures": list(outcome.gate_failures),
            "skipped": list(dict.fromkeys(skipped)),
        }
        for name, direction in (outcome.factor_directions or {}).items():
            entry = node.factor_stats.get(name)
            current = dict(entry) if isinstance(entry, Mapping) else {}
            # A fresh mapping rather than a nested write: ``factor_stats`` entries
            # are shared with the proposal that carried them, and a mutation here
            # would edit the producer's record too.
            current["direction"] = int(direction)
            node.factor_stats[name] = current
        node.error = outcome.error
        if outcome.metrics:
            node.metrics = dict(outcome.metrics)
        if outcome.own_q is not None:
            node.q_sum = float(outcome.own_q)
            node._q_sq_sum = float(outcome.own_q) * float(outcome.own_q)
            node.q_valid = 1
        else:
            node.q_sum = 0.0
            node._q_sq_sum = 0.0
            node.q_valid = 0
        if outcome.own_q is not None:
            node.subtree_best = max(node.subtree_best, float(outcome.own_q))

    # ---- backpropagation ---------------------------------------------------

    def backpropagate(self, node: TreeNode, outcome: SearchEvaluation) -> None:
        """Push the visit up the path and lift every ancestor's ``subtree_best``.

        A node's own Q is written by :meth:`_record_outcome` and is *not* touched
        here: an ancestor's value used to be the mean of everything below it,
        which mixed a deep winner with all of its mediocre siblings and made a
        root's Q unreadable (plan 6.1).  The ancestor carries only
        ``subtree_best`` now -- the best own Q anywhere below it -- which is a
        reporting number.

        Visits go up for every outcome, including the ones with no number: the
        visit count is "how often this fork was taken", not "how often it paid".
        """

        current: TreeNode | None = node
        while current is not None:
            current.visits += 1
            if outcome.own_q is not None:
                current.subtree_best = max(current.subtree_best, float(outcome.own_q))
            current = self.nodes.get(current.parent) if current.parent else None

    # ---- the loop ----------------------------------------------------------

    def _ancestor_snapshot(self, node: TreeNode) -> list[dict[str, Any]]:
        """The node and every ancestor above it, with their statistics now."""

        visited: list[dict[str, Any]] = []
        current: TreeNode | None = node
        while current is not None:
            visited.append(
                {
                    "node_id": current.node_id,
                    "visits": current.visits,
                    "own_q": current.own_q,
                    "subtree_best": current.best_below(),
                }
            )
            current = self.nodes.get(current.parent) if current.parent else None
        return visited

    def _control_gate(self) -> bool:
        """Honour a pause or a stop; ``False`` means the run must end now."""

        if self.control.should_stop():
            self.journal.emit(EVENT_STATE, state="stopped")
            return False
        if self.control.should_pause():
            self.journal.emit(EVENT_STATE, state="paused")
            self.control.wait_while_paused()
            self.journal.emit(EVENT_STATE, state="resumed")
            if self.control.should_stop():
                self.journal.emit(EVENT_STATE, state="stopped")
                return False
        return True

    def _evaluate_and_record(
        self,
        child: TreeNode,
        *,
        parent: TreeNode,
        hops: Sequence[Mapping[str, Any]],
        offered: int,
        trace: list[Mapping[str, Any]],
        metrics_by_node: dict[str, Mapping[str, Any]],
        operator_units: dict[str, tuple[str, ...]],
    ) -> SearchEvaluation:
        """Spend the child's credit, propagate it, and write the trace row.

        One helper rather than one loop, because a seeded root and an expanded
        leaf are the same event as far as the accounting is concerned: both cost
        a credit, both produce an ``own_q`` or an error, and both lift their
        ancestors' visit counts.  Keeping them on one path is what makes the
        five roots visible in the trace as ordinary evaluations instead of a
        special case the report would have to know about.
        """

        outcome = self.simulate(child)
        self.journal.emit(
            EVENT_EVALUATE,
            node_id=child.node_id,
            q=outcome.q_value,
            own_q=outcome.own_q,
            measurement_valid=outcome.measurement_valid,
            gate_passed=outcome.gate_passed,
            valid_q=outcome.valid_q,
            gate_failures=list(outcome.gate_failures),
            cached=outcome.cached,
            error=outcome.error,
            credits_spent=self.ledger.spent,
            phi=self.ledger.phi,
            metrics=dict(outcome.metrics) if outcome.metrics else {},
            gate=dict(child.gate),
            # The node as the sidecar would write it, after the outcome was
            # recorded.  A live viewer reads node cards from the journal, and a
            # card is only worth showing if it carries what the sidecar would.
            node=child.as_payload(),
        )
        self.backpropagate(child, outcome)
        self.journal.emit(EVENT_BACKPROP, node_id=child.node_id, visited=self._ancestor_snapshot(child))
        if outcome.metrics:
            metrics_by_node[child.node_id] = dict(outcome.metrics)
        operators = self._node_operators(child)
        operator_units.setdefault(child.config_hash, operators)
        trace.append(
            {
                "node_id": child.node_id,
                "parent_id": parent.node_id,
                "depth": child.depth,
                "kind": child.node_kind,
                "factors": list(child.factor_names),
                "top_n": child.composition.top_n,
                "weighting": child.composition.weighting,
                "gate_layers": len(child.gating.layers),
                "operators": list(operators),
                "own_q": outcome.own_q,
                "measurement_valid": outcome.measurement_valid,
                "gate_passed": outcome.gate_passed,
                "q": outcome.q_value,
                "valid_q": outcome.valid_q,
                "cached": outcome.cached,
                "error": outcome.error,
                "gate_failures": list(outcome.gate_failures),
                "credits_spent": self.ledger.spent,
                "phi": self.ledger.phi,
                "offered_proposals": offered,
                "prior": self.prior_for(parent, self._label_of(parent, child)),
                "hops": list(hops),
            }
        )
        return outcome

    def _checkpoint(self) -> None:
        """Offer the caller the tree as it stands, once per booked credit.

        Called after ``_evaluate_and_record`` rather than before it, so whatever
        the caller writes describes a state where the credit is spent, the node
        carries its outcome and the ancestors' visits have gone up: the three
        facts must agree, and the only moment they do is after backpropagation.

        The hook is not allowed to end the run.  A checkpoint is a safety net
        for a crash; a full disk must not become the crash.  It is recorded as a
        skip instead, which puts the failure in the journal where an operator
        will see it rather than in a stderr line nobody reads.
        """

        hook = self.checkpoint
        if hook is None:
            return
        try:
            hook(self)
        except Exception as error:  # noqa: BLE001 - a failed save is not a run-ending event
            self.journal.emit(
                EVENT_SKIP,
                node_id="",
                reason="checkpoint_failed",
                error=f"{type(error).__name__}: {error}",
            )

    def run(self, root: TreeNode, *, max_nodes: int = 200) -> SearchRunResult:
        """Run until the budget is spent or no expandable leaf is left.

        The opening is the seeds: each of the plan's five intuitions is a
        proposal that costs one credit (5.1).  After them, each iteration is one
        leaf, one batch of proposals and one credit per candidate.  The three
        exits are the budget, an exhausted tree, and the control gate;
        ``exit_reason`` names which one, because "the run ended" and "the run ran
        out" are different facts about the tree.

        ``checkpoint``, when set, is called after every credit is booked; see
        :meth:`_checkpoint`.  It changes nothing about which credits are spent.
        """

        # Hand the stream to the source before anything is asked of it, so an
        # agent's turn reaches the file as it is spoken.  The runner sets
        # ``journal`` after building the source, which is why this happens here
        # rather than at construction; a source without the hook (the synthetic
        # one, a test double) keeps queueing and stays silent on its own.
        attach = getattr(self.proposals, "attach_journal", None)
        if attach is not None:
            attach(self.journal)
        seeds = self.seed_root(root, seed_branches=True)
        trace: list[Mapping[str, Any]] = []
        metrics_by_node: dict[str, Mapping[str, Any]] = {}
        operator_units: dict[str, tuple[str, ...]] = {}
        stopped = False
        exit_reason = EXIT_BUDGET
        for seed in seeds:
            # The control gate is read before every credit, including the seed
            # credits: a stop requested before the run starts must cost nothing.
            if not self._control_gate():
                stopped = True
                exit_reason = EXIT_STOPPED
                break
            if self.ledger.exhausted:
                break
            self._evaluate_and_record(
                seed,
                parent=root,
                hops=(),
                offered=len(seeds),
                trace=trace,
                metrics_by_node=metrics_by_node,
                operator_units=operator_units,
            )
            self._checkpoint()
        while not self.ledger.exhausted:
            if not self._control_gate():
                stopped = True
                exit_reason = EXIT_STOPPED
                break
            if len(self.nodes) >= max_nodes:
                exit_reason = EXIT_NODE_RAIL
                break
            hops: list[Mapping[str, Any]] = []
            leaf = self.select_leaf(root, hops=hops)
            if leaf is None:
                exit_reason = EXIT_NO_EXPANDABLE_LEAF
                self.journal.emit(
                    EVENT_SKIP,
                    node_id=root.node_id,
                    reason=SKIP_NO_EXPANSION,
                    hops=list(hops),
                )
                break
            failures_before = self._failure_counts.get(leaf.node_id, 0)
            children = self.expand(leaf)
            if not children:
                # The leaf refused to produce anything.  Whatever the reason,
                # this iteration must leave the tree closer to terminating:
                # either ``expand`` already counted a failure (and marked the
                # leaf terminal on the second one), or nothing counted it and
                # the same leaf would come back forever.  Counting here when
                # the count did not move keeps one iteration = at most one
                # failure, and guarantees the leaf retires.
                if self._failure_counts.get(leaf.node_id, 0) == failures_before:
                    self._register_failure(leaf)
                self.journal.emit(EVENT_SKIP, node_id=leaf.node_id, reason=SKIP_NO_EXPANSION)
                continue
            for child in children:
                if self.ledger.exhausted:
                    break
                self._evaluate_and_record(
                    child,
                    parent=leaf,
                    hops=hops,
                    offered=len(children),
                    trace=trace,
                    metrics_by_node=metrics_by_node,
                    operator_units=operator_units,
                )
                self._checkpoint()
        if exit_reason == EXIT_BUDGET and not self.ledger.exhausted and not stopped:
            exit_reason = EXIT_NODE_RAIL
        best = self.best_node()
        return SearchRunResult(
            best=best,
            best_candidate=None if best is None else self._candidate(best, name="mcts_best"),
            nodes=sorted(self.nodes.values(), key=lambda item: item.node_id),
            ledger=self.ledger,
            trace=trace,
            evaluations=self.ledger.by_kind.get("backtest", 0),
            cache_hits=sum(1 for row in trace if row["cached"]),
            metrics_by_node=metrics_by_node,
            operator_usage=summarise_strategy_operator_usage(operator_units.values()),
            stopped=stopped,
            exit_reason=exit_reason,
            credits_unspent=self.ledger.remaining,
        )

    def best_node(self) -> TreeNode | None:
        """Highest own Q among nodes whose measurement may be read.

        Ranking is on ``own_q``, not on the gate: the gate now only labels a node
        for the report, and a run whose every strategy missed the gate still has
        a best configuration -- the one that made the most money.  The caller
        that wants a gate-passing answer filters on ``gate_passed`` itself.

        ``_eligible_score`` adds the second screen -- the factor count the
        acceptance chain requires -- so the reported winner is always something
        the convergence step could hand to ``StrategyAcceptanceService``.
        """

        candidates = [
            node
            for node in self.nodes.values()
            if node.has_valid_q and node.own_q is not None and _eligible_score(node)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: (float(item.own_q), -item.depth, item.node_id))

