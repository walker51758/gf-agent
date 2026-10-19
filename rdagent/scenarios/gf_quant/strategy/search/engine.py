"""The selection / expansion / simulation / backpropagation loop.

The three budget-dependent quantities are all here, and all three are read off
φ rather than off a phase counter, so there is no step in the run where a
threshold flips the search from exploring to exploiting:

* **selection bonus** -- ``Q(s,a) + φ · c · P(s,a) · √(ln N(s) / (1 + N(s,a)))``.
  φ multiplies only the exploration half, so the bonus cools linearly to zero
  as the budget drains while the exploitation half is untouched.
* **depth correction** -- ``φ(1 - φ) · d / d*`` added to a node's Q before the
  parent's choice.  It peaks at half budget, which is the point the design
  wants deeper branches to look attractive, and vanishes at both ends.
* **expansion motivation** -- ``E_gen = μ(p) + φ · √σ²(p)``.  A parent whose
  children have been producing good numbers is worth expanding further while
  budget remains, and stops being worth it when φ goes to zero.

Failures are values, not exceptions.  A candidate the engine refuses, a gate the
configuration misses, and a proposal that never arrives each produce a node with
an invalid Q that stays counted and stays expandable -- one more action can
replace whatever caused the failure, which is the whole reason the design keeps
such nodes alive.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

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
from rdagent.scenarios.gf_quant.strategy.search.actions import (
    DEFAULT_RUN_SEED,
    STRATEGY_PROPOSAL_LABEL,
    ActionGenerator,
)
from rdagent.scenarios.gf_quant.strategy.search.budget import (
    BACKTEST_CREDIT,
    DEFAULT_TOTAL_CREDITS,
    CreditLedger,
)
from rdagent.scenarios.gf_quant.strategy.search.control import NullControl
from rdagent.scenarios.gf_quant.strategy.search.evaluator import SearchEvaluation
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_BACKPROP,
    EVENT_EVALUATE,
    EVENT_SKIP,
    EVENT_STATE,
    NullJournal,
    SKIP_NO_EXPANSION,
    SKIP_NO_FACTORS,
    SKIP_STALLED,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    MAX_FACTORS,
    Action,
    TreeNode,
    configuration_hash,
)

# PUCT constants.  ``EXPLORATION_C`` is the exploration coefficient the design's
# formula scales by φ; the design leaves its value open, and 1.4 is the usual
# starting point for a bounded reward.
EXPLORATION_C = 1.4

# Reference depth d*.  The design leaves it open; 3 is the depth a two-factor
# configuration with one structural change reaches, which is the shape a
# sixteen-credit run can actually explore.
REFERENCE_DEPTH = 3

# A branch is a name for the first action taken from the root.  Two branches are
# opened so the search evaluates a factor-first and a structure-first
# configuration before committing either way.
BRANCH_FACTOR = "branch:factor_first"
BRANCH_STRATEGY = "branch:strategy_first"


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
    # Full metric dictionaries per node, keyed by node id.  Kept beside the tree
    # rather than on the node because the node is the *configuration* record and
    # a metric set is a measurement of it; a caller that wants to re-run the hard
    # screen on the winning node needs the numbers, not a stored verdict.
    metrics_by_node: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    # Which strategy operators this run actually exercised, counted over the
    # evaluated nodes.  One entry per node's enabled and pipeline operators, so
    # an operator that every node carries is distinguishable from one a single
    # branch switched on.
    operator_usage: Mapping[str, Any] = field(default_factory=dict)
    # True when the loop left through the control gate rather than through the
    # budget or the node rail.  A stopped run's tree is complete and continuable;
    # this only records which of the three exits produced it, so a report never
    # implies a run went to budget when it did not.
    stopped: bool = False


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


class SearchEngine:
    """One search run over a tree, against a fixed budget.

    The engine owns no data and no model: it reads panels through the evaluator,
    asks the action generator for candidates and writes the tree it built.  That
    split is what lets the same loop run offline against a synthetic cache and
    against the data machine later, without a code path difference.
    """

    def __init__(
        self,
        *,
        evaluate: Callable[[StrategyCandidate], SearchEvaluation],
        actions: ActionGenerator,
        total_credits: int = DEFAULT_TOTAL_CREDITS,
        universe: str = "csi_all",
        policy: Any | None = None,
        branch_labels: Sequence[str] = (BRANCH_FACTOR, BRANCH_STRATEGY),
        seed: int = DEFAULT_RUN_SEED,
        journal: Any | None = None,
        control: Any | None = None,
    ) -> None:
        self.evaluate = evaluate
        self.actions = actions
        self.ledger = CreditLedger(total=total_credits)
        self.universe = universe
        self.policy = policy
        self.branch_labels = tuple(branch_labels)
        # One seed for the whole run, read by the expansion draw keyed by node id.
        # The action generator carries the same seed for its factor pool, so two
        # runs of one sidecar take the same route and a defect stays reproducible.
        self.seed = int(seed)
        # Evaluation cache keyed by the *configuration* hash: the design keeps
        # node statistics per path while an evaluation result is a property of
        # the configuration alone, so two paths reaching one configuration share
        # the cached Q without sharing each other's visit counts.
        self._cache: dict[str, SearchEvaluation] = {}
        # PUCT priors, keyed by (parent node id, action label).  In the first
        # version every action carries the same prior, because the two proposal
        # engines return candidates without a calibrated score; the seam is
        # here so a proposer that does emit probabilities can feed them in
        # without touching the selection formula.
        self._priors: dict[tuple[str, str], float] = {}
        self.nodes: dict[str, TreeNode] = {}
        # Two sinks that record rather than decide.  Both default to the null
        # implementation rather than to ``None`` checks at every call site, so a
        # run without a journal and a run with one execute the same statements --
        # which is what lets "journalling does not change the search" be tested
        # by comparing two runs instead of argued.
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
        )

    def _node_operators(self, node: TreeNode) -> tuple[str, ...]:
        """The strategy operators this node's configuration enables."""

        return active_operators(self._candidate(node, name=f"mcts_{node.node_id}"))

    def _child(self, parent: TreeNode, action: Action) -> TreeNode:
        path = tuple([*parent.path, action.label])
        node_id = f"n{len(self.nodes):04d}"
        node = TreeNode(
            node_id=node_id,
            path=path,
            factor_names=action.factor_names,
            signal=action.signal,
            gating=action.gating,
            composition=action.composition,
            config_hash=configuration_hash(
                action.factor_names,
                signal=action.signal,
                gating=action.gating,
                composition=action.composition,
                universe=self.universe,
            ),
            depth=parent.depth + 1,
            parent=parent.node_id,
        )
        self.nodes[node_id] = node
        parent.children[action.label] = node_id
        parent.child_labels[action.label] = action.detail or action.label
        return node

    def seed_root(self, root: TreeNode, *, seed_branches: bool = True) -> None:
        """Register the root, and the branch roots on a fresh tree.

        ``seed_branches=False`` is the continuation path: a restored tree already
        carries its branch roots as children, and re-creating them would both
        duplicate the structure and overwrite the statistics they accumulated in
        the earlier run.
        """

        self.nodes[root.node_id] = root
        if not seed_branches:
            return
        # The root's entire offer at seed time is the branch set, and every one of
        # them is opened -- there is no move here that was weighed and declined.
        # Recording it as such keeps the event shape identical to a loop expansion,
        # so a reader replaying the journal does not have to special-case the seed.
        offered = [
            {
                "label": label,
                "kind": "branch",
                "detail": "branch root, opened at run start",
                "prior": 1.0,
            }
            for label in self.branch_labels
        ]
        for label in self.branch_labels:
            branch = TreeNode(
                node_id=f"n{len(self.nodes):04d}",
                path=(label,),
                factor_names=(),
                signal=SignalSpec(),
                gating=GatingSpec(),
                composition=CompositionSpec(top_n=root.composition.top_n),
                config_hash="",
                depth=1,
                parent=root.node_id,
            )
            branch.config_hash = configuration_hash(
                (), signal=branch.signal, gating=branch.gating, composition=branch.composition,
                universe=self.universe,
            )
            self.nodes[branch.node_id] = branch
            root.children[label] = branch.node_id
            root.child_labels[label] = label
            # Recorded even though no iteration produced it.  These two edges
            # exist before the loop starts, and a journal that began at the
            # first expansion would describe a tree whose root had no children
            # at all -- so a reader rebuilding the tree from events alone would
            # draw an isolated root and wonder why the search did nothing.
            self.journal.emit_expand(
                parent_id=root.node_id,
                node_id=branch.node_id,
                depth=branch.depth,
                taken={
                    "label": label,
                    "kind": "branch",
                    "detail": "branch root, opened at run start",
                    "prior": 1.0,
                },
                offered=offered,
            )

    # ---- the budget-aware quantities --------------------------------------

    def exploration_bonus(self, parent: TreeNode, child: TreeNode, action_prior: float) -> float:
        """``φ · c · P(s,a) · √(ln N(s) / (1 + N(s,a)))``.

        The design's one substitution against standard PUCT: the exploration
        term carries φ, so the search stops paying for the unknown as the budget
        runs out.  The first visit of a child gets the largest bonus, which is
        what makes an unvisited branch reachable at all.
        """

        visits = max(parent.visits, 1)
        return (
            self.ledger.phi
            * EXPLORATION_C
            * float(action_prior)
            * math.sqrt(math.log(visits) / (1 + child.visits))
        )

    def depth_correction(self, node: TreeNode) -> float:
        """``φ(1 - φ) · d / d*``, added to a node's Q during selection.

        Zero at both ends of the budget and maximal in the middle: early on
        every branch is equally worth opening, and late on the search should
        consolidate what it has rather than start deep new sub-branches.
        """

        phi = self.ledger.phi
        return phi * (1.0 - phi) * (node.depth / float(REFERENCE_DEPTH))

    def expansion_motivation(self, parent: TreeNode) -> float:
        """``μ(p) + φ · √σ²(p)``; the term that decides whether to expand at all.

        ``μ(p)`` is the parent's mean valid Q and stays constant as φ falls, so
        a parent that has produced good numbers remains worth expanding until
        the budget itself forces the second term away.
        """

        spread = math.sqrt(max(parent.q_variance(), 0.0))
        return parent.q_value + self.ledger.phi * spread

    # ---- selection ---------------------------------------------------------

    def _score_children(self, parent: TreeNode) -> list[dict[str, Any]]:
        """Every child of ``parent`` with the terms of its score spelled out.

        Split out of :meth:`select_child` so the recorder can read the same
        numbers the choice was made from.  The components are returned and not
        only the total because "an exploration bonus carried an otherwise
        unremarkable branch" and "its Q did" are different findings, and a single
        score cannot tell them apart.

        Strictly read-only: it mutates no node and draws no randomness, so
        calling it to record a decision cannot change the decision.
        """

        scored: list[dict[str, Any]] = []
        for label, child_id in parent.children.items():
            child = self.nodes[child_id]
            q = child.q_value if child.has_valid_q else 0.0
            bonus = self.exploration_bonus(parent, child, self._prior_for(parent, label))
            depth_term = self.depth_correction(child)
            scored.append(
                {
                    "child_id": child_id,
                    "label": label,
                    "q": q,
                    "bonus": bonus,
                    "depth_correction": depth_term,
                    # Kept in the record at 0.0 rather than dropped: the journal
                    # schema and the viewer's column read this key, and a reader
                    # comparing an old run with a new one needs to see that the
                    # term that used to move the ranking is now inert.
                    "floor_discount": 0.0,
                    "score": q + depth_term + bonus,
                }
            )
        return scored

    @staticmethod
    def _pick(scored: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
        """The highest-scoring entry, the earliest one winning a tie.

        Strict ``>`` over the list in order, which is what the inline comparison
        this replaced did.  Tie-breaking on insertion order is not an
        implementation detail: it is what keeps a fixed seed walking a fixed
        route, so the rule is preserved rather than tidied.
        """

        best: Mapping[str, Any] | None = None
        best_score = -math.inf
        for entry in scored:
            if float(entry["score"]) > best_score:
                best_score = float(entry["score"])
                best = entry
        return best

    def _select(
        self, parent: TreeNode, hops: list[Mapping[str, Any]] | None
    ) -> tuple[TreeNode, str] | None:
        """Select a child, optionally recording the hop that got there."""

        scored = self._score_children(parent)
        if not scored:
            return None
        best = self._pick(scored)
        assert best is not None
        if hops is not None:
            self.journal.emit_select(
                parent_id=parent.node_id,
                chosen_label=str(best["label"]),
                candidates=scored,
            )
            hops.append({"parent_id": parent.node_id, "chosen_label": str(best["label"])})
        return self.nodes[str(best["child_id"])], str(best["label"])

    def select_child(self, parent: TreeNode) -> tuple[TreeNode, str] | None:
        """Pick the child the parent's own statistics point at.

        Returns ``None`` when the parent has no children yet, which is the
        expansion signal for the caller.  Selection reads ``has_valid_q``: a
        gated child's Q never enters the ranking, so a branch that failed its
        gate can only be reached through the exploration term -- which is the
        intended behaviour, not an accident.
        """

        return self._select(parent, None)

    def _prior_for(self, parent: TreeNode, label: str) -> float:
        return float(self._priors.get((parent.node_id, label), 1.0))

    # ---- expansion ---------------------------------------------------------

    def expand(
        self,
        node: TreeNode,
        actions: Sequence[Action],
        *,
        record: list[Mapping[str, Any]] | None = None,
    ) -> TreeNode | None:
        """Materialise one of the node's untaken actions.

        Two rules, in this order:

        * the strategy proposal placeholder, when it is among the untaken
          actions, is taken first and materialised on the spot.  It is the one
          action whose payload the search cannot know before asking the model, so
          it is the one action whose position in the list must not be decided by
          the list's order -- a node offering a dozen factor moves would otherwise
          never reach it.
        * every other action is drawn by prior weight from the untaken set, with
          the run's seed keyed by the node id.  Drawing rather than walking in
          list order keeps the alphabetical head of the factor registry from
          deciding every node's factor set, and keeps the choice reproducible.

        ``record`` collects the actions this expansion walked over.  It is
        keyword-only and optional so that a direct caller -- the action-mechanism
        tests call this directly -- is unaffected, and so the recorder sits on the
        one path that already knows what was offered.

        Returning ``None`` means this node has nothing expandable right now,
        which the caller reads as "descend further" rather than "give up".
        """

        untaken = [action for action in actions if action.label not in node.children]
        if not untaken:
            return None
        if any(action.label == STRATEGY_PROPOSAL_LABEL for action in untaken):
            materialise = getattr(self.actions, "materialize_strategy_proposal", None)
            if materialise is None:
                return None
            proposal = materialise(node)
            if proposal is None:
                # No answer this time.  Returning ``None`` leaves the node's
                # other actions reachable on the next descent; the generator has
                # already counted the failure and withdraws the placeholder after
                # enough of them, so this cannot repeat forever.
                return None
            return self._expanded(node, proposal, untaken, record)
        chosen = self._draw(node, untaken)
        return self._expanded(node, chosen, untaken, record)

    def _expanded(
        self,
        node: TreeNode,
        action: Action,
        offered: Sequence[Action],
        record: list[Mapping[str, Any]] | None,
    ) -> TreeNode:
        """Create the child, then record what it was chosen over.

        The offer list is the only surviving evidence of the moves this expansion
        declined.  The tree keeps the one taken, so a placeholder offered twenty
        times and never reached leaves no trace at all -- which is exactly the
        defect a reader of this journal is looking for.
        """

        child = self._materialise(node, action)
        described = [
            {
                "label": item.label,
                "kind": item.kind,
                "detail": item.detail,
                "prior": float(item.prior),
            }
            for item in offered
        ]
        self.journal.emit_expand(
            parent_id=node.node_id,
            node_id=child.node_id,
            depth=child.depth,
            taken={
                "label": action.label,
                "kind": action.kind,
                "detail": action.detail,
                "prior": float(action.prior),
            },
            offered=described,
        )
        if record is not None:
            record.append({"node_id": child.node_id, "offered": described})
        return child

    def _materialise(self, node: TreeNode, action: Action) -> TreeNode:
        child = self._child(node, action)
        self._priors[(node.node_id, action.label)] = float(action.prior)
        return child

    def _draw(self, node: TreeNode, untaken: Sequence[Action]) -> Action:
        """One action from the untaken set, by prior weight and the run's seed."""

        if len(untaken) == 1:
            return untaken[0]
        rng = random.Random(f"{self.seed}:{node.node_id}")
        return rng.choices(list(untaken), weights=[max(float(a.prior), 0.0) for a in untaken], k=1)[0]

    # ---- simulation --------------------------------------------------------

    def simulate(self, node: TreeNode) -> SearchEvaluation:
        """Spend one credit on the node's configuration and return its outcome.

        A cache hit returns the previous outcome for free: the configuration was
        already paid for on another path, and charging twice for one answer
        would make the budget depend on how many routes reach a configuration
        rather than on how much was actually learned.
        """

        cached = self._cache.get(node.config_hash)
        if cached is not None:
            # A hit is still a completed evaluation of this configuration, so the
            # node carries the same verdict a fresh evaluation would leave.  Not
            # writing it left the node's Q visible to ``backpropagate`` and
            # invisible to ``select_child`` and ``best_node``, both of which read
            # ``has_valid_q``: a configuration re-reached through a second path
            # accumulated a mean it could never be ranked on.
            self._record_outcome(node, cached)
            # The outcome keeps its original ``cached=False``; the hit is
            # reported on the returned copy so a caller can count hits without
            # the cached evaluation object mutating under other readers.
            return SearchEvaluation(
                q_value=cached.q_value,
                valid_q=cached.valid_q,
                gate_failures=cached.gate_failures,
                metrics=cached.metrics,
                cached=True,
            )
        if not self.ledger.can_afford(BACKTEST_CREDIT):
            raise RuntimeError("search budget exhausted before a simulation could run")
        # A node with no factors cannot be evaluated at all; charging a credit
        # for it would burn budget on a guaranteed rejection.
        if not node.factor_names:
            outcome = SearchEvaluation(
                q_value=0.0,
                valid_q=False,
                gate_failures=("strategy_needs_at_least_one_factor",),
                metrics={},
            )
        else:
            candidate = self._candidate(node, name=f"mcts_{node.node_id}")
            outcome = self.evaluate(candidate)
            self.ledger.spend("backtest", BACKTEST_CREDIT)
        self._cache[node.config_hash] = outcome
        self._record_outcome(node, outcome)
        return outcome

    @staticmethod
    def _record_outcome(node: TreeNode, outcome: SearchEvaluation) -> None:
        """Write an outcome's verdict onto the node, hit or miss alike.

        The outcome is a property of the configuration rather than of the path
        that reached it, so every route to a configuration reports the same
        gate verdict; the visit counter is what stays per path.
        """

        node.evaluated = True
        node.gate_passed = outcome.valid_q
        node.gate_failures = tuple(outcome.gate_failures)

    # ---- backpropagation ---------------------------------------------------

    def backpropagate(self, node: TreeNode, outcome: SearchEvaluation) -> None:
        """Push the outcome up the path, updating every ancestor's Q.

        A valid Q updates every ancestor's mean.  An invalid one still counts a
        visit everywhere, because the design keeps such nodes counted and
        expandable -- but it never enters a mean, so it cannot lift a branch's
        ranking by failing.
        """

        current: TreeNode | None = node
        while current is not None:
            current.visits += 1
            if outcome.valid_q:
                current.q_sum += outcome.q_value
                current._q_sq_sum += outcome.q_value * outcome.q_value
                current.q_valid += 1
            current = self.nodes.get(current.parent) if current.parent else None

    # ---- the loop ----------------------------------------------------------

    def _ancestor_snapshot(self, node: TreeNode) -> list[dict[str, Any]]:
        """The node and every ancestor above it, with their statistics now.

        Read after :meth:`backpropagate` so the values are post-update.  Emitted
        as a snapshot rather than as a delta because a delta would have to be
        replayed in exactly the right order to arrive at the same numbers, and a
        post-state is simply true no matter when it is read.
        """

        visited: list[dict[str, Any]] = []
        current: TreeNode | None = node
        while current is not None:
            visited.append(
                {
                    "node_id": current.node_id,
                    "visits": current.visits,
                    "q_value": current.q_value,
                }
            )
            current = self.nodes.get(current.parent) if current.parent else None
        return visited

    def _control_gate(self) -> bool:
        """Honour a pause or a stop; ``False`` means the run must end now.

        The gate sits at the top of an iteration rather than inside one because
        the iteration is the unit of work and the unit of accounting: a pause
        requested during a backtest takes effect when that backtest returns, which
        is the only point where stopping costs nothing and loses nothing.

        A stop requested while paused ends the wait immediately.  An operator who
        clicks stop on a held run should not have to resume it first.
        """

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

    def run(self, root: TreeNode, *, max_nodes: int = 200) -> SearchRunResult:
        """Run until the budget is exhausted; node growth is a safety rail.

        ``max_nodes`` bounds pathological growth (a node whose every action is
        already present still costs a traversal) without ever replacing the
        budget test: the loop exits on credits, and the rail only exists so a
        bug cannot spin forever.  A third exit exists alongside them -- the
        control gate, which is the only way a caller can stop a run early.
        """

        self.seed_root(root)
        trace: list[Mapping[str, Any]] = []
        metrics_by_node: dict[str, Mapping[str, Any]] = {}
        # One operator set per distinct evaluated configuration.  Keyed by the
        # configuration hash because a hit and a miss measure the same
        # configuration: counting the two paths that reached it would rank an
        # operator by how many routes the search took rather than by how many
        # configurations used it.
        operator_units: dict[str, tuple[str, ...]] = {}
        # The node the last non-expanding walk stopped at.  The walk is a
        # deterministic function of the tree and its counters, so a node it
        # declines to expand comes back on the very next iteration: the loop
        # would then neither spend a credit nor add a node, and neither budget
        # test could stop it -- the run would burn a core instead of returning.
        # E_gen falling below zero on a node that still has children is the
        # search's consolidation signal (see ``_descend_and_expand``), so seeing
        # it twice with nothing changed means the search is done.
        stalled: str | None = None
        stopped = False
        while not self.ledger.exhausted and len(self.nodes) < max_nodes:
            if not self._control_gate():
                stopped = True
                break
            node, freshly_expanded, _hops, expansion = self._descend_and_expand(root)
            # Only a node created in this iteration is simulated.  Re-entering an
            # existing node just to expand it one more level is a tree-building
            # step, and charging a credit for it would spend the budget on
            # bookkeeping instead of on evaluations -- with a twelve-credit
            # budget that difference is the difference between reaching a
            # two-factor configuration and never leaving the one-factor floor.
            if not freshly_expanded:
                reason = SKIP_STALLED if node.children and node.node_id == stalled else SKIP_NO_EXPANSION
                self.journal.emit(EVENT_SKIP, node_id=node.node_id, reason=reason)
                if not node.children or node.node_id == stalled:
                    break
                stalled = node.node_id
                continue
            stalled = None
            if not node.factor_names:
                # No credit is spent and no outcome is recorded on the node
                # itself, so nothing here reaches the node's own verdict -- the
                # event log mirrors that by carrying the propagation and the skip
                # without an evaluation.
                self.backpropagate(node, SearchEvaluation(0.0, False, ("no_factor_yet",), {}))
                self.journal.emit(EVENT_BACKPROP, node_id=node.node_id, visited=self._ancestor_snapshot(node))
                self.journal.emit(EVENT_SKIP, node_id=node.node_id, reason=SKIP_NO_FACTORS)
                continue
            outcome = self.simulate(node)
            # Emitted before the propagation so a reader applying events in order
            # sees the node reach its own verdict before its ancestors move.
            self.journal.emit(
                EVENT_EVALUATE,
                node_id=node.node_id,
                q=outcome.q_value,
                valid_q=outcome.valid_q,
                gate_failures=list(outcome.gate_failures),
                cached=outcome.cached,
                credits_spent=self.ledger.spent,
                phi=self.ledger.phi,
                metrics=dict(outcome.metrics) if outcome.metrics else {},
            )
            self.backpropagate(node, outcome)
            self.journal.emit(EVENT_BACKPROP, node_id=node.node_id, visited=self._ancestor_snapshot(node))
            if outcome.metrics:
                metrics_by_node[node.node_id] = dict(outcome.metrics)
            operators = self._node_operators(node)
            operator_units.setdefault(node.config_hash, operators)
            trace.append(
                {
                    "node_id": node.node_id,
                    "depth": node.depth,
                    "factors": list(node.factor_names),
                    "top_n": node.composition.top_n,
                    "weighting": node.composition.weighting,
                    "gate_layers": len(node.gating.layers),
                    "operators": list(operators),
                    "q": outcome.q_value,
                    "valid_q": outcome.valid_q,
                    "cached": outcome.cached,
                    "gate_failures": list(outcome.gate_failures),
                    "credits_spent": self.ledger.spent,
                    "phi": self.ledger.phi,
                    # How many moves this expansion had on the table.  Cheap to
                    # keep and the first number worth reading when a node looks
                    # like it had no choice: a one offered and one taken is a
                    # search with nothing to decide.
                    "offered_actions": len(expansion[0]["offered"]) if expansion else 0,
                }
            )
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
        )

    def _descend_and_expand(
        self, root: TreeNode
    ) -> tuple[TreeNode, bool, list[Mapping[str, Any]], list[Mapping[str, Any]] | None]:
        """Walk down by PUCT and materialise one new child.

        Returns ``(node, is_freshly_expanded, hops, offer)``.  A freshly expanded
        node is one this iteration created; a node returned with ``False`` was
        already in the tree and is being re-entered for its own expansion next
        iteration.  The distinction matters because only the freshly created node
        is worth a credit -- see :meth:`run`.

        ``hops`` is the chain of selection steps the walk took to get here, and
        ``offer`` is what the expansion walked over.  Both are recorded because
        both are unrecoverable once this method returns: the leaf is the only
        thing a caller gets, and a walk's route and a rejected offer are the two
        things a reader most wants to see.

        The expansion-motivation term gates the walk: a node whose ``E_gen`` has
        fallen below zero -- possible only once φ is small and the parent's mean
        Q is negative -- stops being expanded, so the search consolidates
        instead of opening new sub-branches with the last credits.
        """

        hops: list[Mapping[str, Any]] = []
        node = root
        while True:
            actions = self.actions.actions_for(node)
            offer: list[Mapping[str, Any]] | None = [] if actions else None
            child = self.expand(node, actions, record=offer) if actions else None
            if child is not None:
                return child, True, hops, offer
            if not node.children:
                return node, False, hops, None
            # The consolidation signal stops the walk from opening new
            # sub-branches under a parent whose numbers have gone negative.
            if self.expansion_motivation(node) < 0 and node.visits > 0:
                return node, False, hops, None
            step = self._select(node, hops)
            if step is None:
                return node, False, hops, None
            node, _label = step

    def best_node(self) -> TreeNode | None:
        """Highest-Q node among those with a valid gate and a registrable factor set.

        Counting only valid-Q nodes is the design's "convergence ranks by Q and
        the hard screen still applies": a node that failed the boolean gate is
        not a candidate no matter how it scored.  ``_eligible_score`` adds the
        second screen -- the factor count the acceptance chain itself requires --
        so the reported winner is always something the convergence step could
        actually hand to ``StrategyAcceptanceService``.
        """

        candidates = [node for node in self.nodes.values() if node.has_valid_q and _eligible_score(node)]
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item.q_value, -item.depth, item.node_id))
