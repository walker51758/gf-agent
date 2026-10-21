"""Joint factor/strategy action tree for the MCTS search loop.

A node is a complete *configuration* -- a factor set plus the strategy
combination structure -- and never a backtest parameter: the evaluation window,
the cost rates and the execution assumptions are one runtime-level constant so
every node is comparable by construction (design doc, "回测参数的全局统一").

Two identities travel together and mean different things:

* **node identity** is ``(parent path, action)`` -- where the configuration sits
  in the tree.  The same configuration reached two ways keeps two separate sets
  of statistics, which is what the design asks for.
* **configuration hash** is the canonical payload hash of the configuration
  itself, reusing the existing ``strategy_id`` mechanism.  It keys the
  evaluation cache, so re-reaching a configuration costs no budget.

Two numbers about value live on a node and must not be confused (plan 6.1):

* ``own_q`` is this node's *own* backtest scalar -- the annualised excess return
  of its one configuration.  Selection reads it, through ``tanh(own_q / s)``.
* ``subtree_best`` is the best ``own_q`` anywhere below this node.  It feeds
  reports only; a root's subtree best is not the root's value, and ranking a
  branch by it would mix a deep winner with every mediocre sibling above it.

Whether a measurement may be read at all is a separate question from whether the
strategy cleared its acceptance gate.  ``measurement_valid`` answers "are there
enough observations and holdings for this number to mean anything"; ``gate``
records the gate verdict for the report.  Coupling the two is what used to zero
every Q in a run whose strategies all missed the gate, which left the search
with nothing but its exploration term to steer by.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.candidate import (
    BacktestSpec,
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)

# Actions that add a factor are bounded so a search cannot walk past the
# worker's own 8-factor ceiling; the bound is a property of the action space,
# not of any one candidate.  There is deliberately no floor: a node holding one
# factor, or none at all, is still offered the whole ladder, because a tree that
# can only fan out once it has grown past a floor is one straight line until it
# gets there.
MAX_FACTORS = 6

# Strategy actions carried in the root configuration's summary so the demo can
# show what was searched without re-reading every node.
DEFAULT_UNIVERSE = "csi_all"

# ---- measurement validity (plan 6.1) -------------------------------------------

# A number computed from fewer than this many daily observations, or from a book
# holding fewer than this many names on average, is not a measurement of a
# strategy: one is too short a sample to annualise, the other is too few names
# to be a cross-section.  Such a node keeps its ``own_q`` on record but never
# feeds it into selection.
MIN_MEASUREMENT_OBSERVATIONS = 60
MIN_MEASUREMENT_HOLDINGS = 3.0

# ---- edge kinds (plan 4.2) -----------------------------------------------------

# What an edge means.  The first four are the plan's production edges; ``branch``
# and ``seed`` are the two shapes the M1 engine still creates itself (a seeded
# root and the first expansion of a fresh leaf), and ``manual`` covers a node
# assembled by hand in a test or a migrated sidecar.  ``joint_edit`` is reserved
# now and produced in M3, when the critique layer can fill both directive boxes.
EDGE_INTUITION_ROOT = "intuition_root"
EDGE_FACTOR_EDIT = "factor_edit"
EDGE_STRATEGY_EDIT = "strategy_edit"
EDGE_JOINT_EDIT = "joint_edit"
EDGE_BRANCH = "branch"
EDGE_SEED = "seed"
EDGE_MANUAL = "manual"

EDGE_KINDS = (
    EDGE_INTUITION_ROOT,
    EDGE_FACTOR_EDIT,
    EDGE_STRATEGY_EDIT,
    EDGE_JOINT_EDIT,
    EDGE_BRANCH,
    EDGE_SEED,
    EDGE_MANUAL,
)

# Node programs the production layer can emit (plan 4.3's ``kind``).  Nothing in
# M1 produces one of these -- the field is carried so a sidecar written by M2+
# loads into this build, and so the report can say what a node *is* rather than
# only what it holds.
NODE_KINDS = (EDGE_INTUITION_ROOT, EDGE_FACTOR_EDIT, EDGE_STRATEGY_EDIT, EDGE_JOINT_EDIT)


def configuration_hash(
    factor_names: Sequence[str],
    *,
    signal: SignalSpec,
    gating: GatingSpec,
    composition: CompositionSpec,
    universe: str = DEFAULT_UNIVERSE,
    rebalance_frequency: str | None = None,
) -> str:
    """Canonical hash of a node configuration.

    Built through :meth:`StrategyCandidate.as_payload` rather than from the raw
    specs so it inherits the established convention: a field that is disabled
    stays out of the payload and cannot move the hash.  This is what lets a
    configuration reached before and after a new operator was added keep one
    cached evaluation.

    ``rebalance_frequency`` is the one configuration field that came later than
    the rest.  ``None`` means "the runtime's own cadence" and hashes exactly as
    before, so every existing node and every pre-M2 cache key is unchanged; a
    named cadence enters the payload, which is what makes two otherwise
    identical configurations that trade on different dates two evaluations
    rather than one cache hit.
    """

    # The backtest section is part of the payload but is a runtime constant for
    # every node in one search, so it contributes the same bytes everywhere and
    # cannot discriminate; it is still included because the payload builder
    # owns the shape and hand-stripping it would fork the format.
    candidate = StrategyCandidate(
        name="search_node",
        universe=universe,
        composition=composition,
        factor_names=tuple(factor_names),
        rule="cross-sectional rank blend",
        backtest=BacktestSpec(),
        signal=signal,
        gating=gating,
        rebalance_frequency=rebalance_frequency,
    )
    return hashlib.sha256(candidate.canonical_payload().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Action:
    """One edge of the tree: a single factor or strategy edit."""

    kind: str  # "add_factor" | "remove_factor" | "replace_factor" | "strategy"
    label: str
    factor_names: tuple[str, ...]
    signal: SignalSpec
    gating: GatingSpec
    composition: CompositionSpec
    prior: float = 1.0
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("add_factor", "remove_factor", "replace_factor", "strategy"):
            raise ValueError(f"unsupported action kind: {self.kind!r}")
        if not self.label:
            raise ValueError("action requires a label")
        if not (self.prior > 0):
            raise ValueError("action prior must be positive")


@dataclass
class TreeNode:
    """One configuration plus its accumulated statistics.

    ``own_q`` is the scalar this node's own backtest produced; ``None`` means the
    node has not been measured, or was measured and the engine refused the
    configuration.  ``measurement_valid`` says whether that scalar may be read by
    selection, and ``gate`` holds the acceptance verdict for the report.

    The legacy trio (``q_sum`` / ``q_sq_sum`` / ``q_valid``, read through
    ``q_value``) is kept because three existing consumers still rank on it: the
    engine's ``best_node``, the journal's sidecar reconstruction and the viewer.
    It is written in the same step as ``own_q`` so the two can never disagree,
    and ``has_valid_q`` now means "this node has a reading worth ranking", which
    is ``measurement_valid`` -- not "this node cleared the gate".
    """

    node_id: str
    path: tuple[str, ...]
    factor_names: tuple[str, ...]
    signal: SignalSpec
    gating: GatingSpec
    composition: CompositionSpec
    config_hash: str
    depth: int = 0
    visits: int = 0
    q_sum: float = 0.0
    # Second moment of the valid Qs, carried alongside the sum so the spread the
    # expansion-motivation term reads survives a sidecar round-trip.  Only valid
    # Qs contribute, exactly like ``q_sum``.
    _q_sq_sum: float = 0.0
    q_valid: int = 0
    gate_passed: bool = False
    gate_failures: tuple[str, ...] = ()
    evaluated: bool = False
    parent: str | None = None
    children: dict[str, str] = field(default_factory=dict)
    child_labels: dict[str, str] = field(default_factory=dict)

    # ---- value (plan 4.3 / 6.1) ------------------------------------------------
    own_q: float | None = None
    measurement_valid: bool = False
    # Best ``own_q`` in this node's subtree, this node included.  A node that has
    # never been measured initialises it to ``-inf`` so ``max`` over it is
    # meaningful; the payload writes ``null`` for "nothing measured below here".
    subtree_best: float = field(default_factory=lambda: -math.inf)
    metrics: dict[str, Any] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)
    factor_stats: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    intuition: dict[str, Any] | None = None
    # ``None`` means "as the run configured it"; a proposer that chooses a
    # frequency per strategy (M2) fills it in.
    rebalance_frequency: str | None = None
    # The reason a backtest raised, or the reason a proposal was refused.  A
    # node with an error stays in the tree and stays readable.
    error: str | None = None
    terminal: bool = False
    # Credits this node's own backtest took from the run's ledger.  Charged on
    # the node rather than kept only at run level because the report asks what
    # each leaf cost, and a run-level total cannot answer that once a search has
    # more than one branch.  A configuration served from the evaluation cache
    # costs nothing and stays at zero; a refusal (no factors) never reaches the
    # ledger at all.
    credits_charged: int = 0
    # The critique that produced this node's edit, and the two directive boxes it
    # filled.  Both live on the *child*: the question the report asks is "why does
    # this configuration exist", and the answer belongs with the configuration.
    # ``critique`` is the whole record (
    # diagnosis/evidence/must_keep/success_criterion/confidence/source) because a
    # later reader has to be able to tell an agent's reading from the rule
    # fallback's.
    critique: dict[str, Any] = field(default_factory=dict)
    factor_directive: str | None = None
    strategy_directive: str | None = None
    # ``True`` once the node has been expanded by the engine.  An internal node
    # never expands again (plan 5.2): every later visit selects through it.
    expanded: bool = False
    node_kind: str = EDGE_MANUAL

    @property
    def q_value(self) -> float:
        """Mean valid Q, or 0.0 when the node has no valid Q yet.

        The zero is a *selection* fallback only: `has_valid_q` gates every place
        that ranks nodes, so an unexpanded or gated node can never win a
        ranking on this default.
        """

        return self.q_sum / self.q_valid if self.q_valid else 0.0

    @property
    def has_valid_q(self) -> bool:
        """Whether a ranking step may read this node's value.

        This used to require ``gate_passed``, which made a run in which every
        strategy missed the gate a tree of zeros.  The gate now only labels the
        node for the report; the reading is withheld when the *measurement* is
        too thin to trust (``measurement_valid``), which is a property of the
        backtest rather than of the acceptance policy.
        """

        return self.q_valid > 0 and self.measurement_valid

    def best_below(self) -> float | None:
        """``subtree_best`` as a payload-safe number (``None`` for nothing measured)."""

        return None if self.subtree_best == -math.inf else float(self.subtree_best)

    def q_variance(self) -> float:
        """Spread of this node's own Q across the paths that measured it.

        A reporting number only.  The pre-M1 engine fed it to an
        expansion-motivation term that decided whether to branch at all; that
        term is gone (plan 6.2), and nothing in the score or the walk reads this.
        It stays because the sidecar already carries the second moment
        (``q_sq_sum``) and because "the two paths that reached this
        configuration disagree" is a fact worth being able to read.

        The tree stores the sum and the count rather than every draw, so the
        spread is estimated from the second moment.  With fewer than two draws
        it is unknown and reported as zero.
        """

        if self.q_valid < 2:
            return 0.0
        mean = self.q_sum / self.q_valid
        # Clamped at zero because the second moment is accumulated incrementally
        # and can drift a hair below the squared mean through rounding; a tiny
        # negative variance would become a NaN under the square root the caller
        # takes.
        return max(self._q_sq_sum / self.q_valid - mean * mean, 0.0)

    def as_payload(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent": self.parent,
            "path": list(self.path),
            "depth": self.depth,
            "factor_names": list(self.factor_names),
            "config_hash": self.config_hash,
            "signal": self.signal.as_payload(),
            "gating": self.gating.as_payload(),
            "composition": self.composition.as_payload(),
            "visits": self.visits,
            "q_sum": self.q_sum,
            "q_sq_sum": self._q_sq_sum,
            "q_valid": self.q_valid,
            "gate_passed": self.gate_passed,
            "gate_failures": list(self.gate_failures),
            "evaluated": self.evaluated,
            "children": dict(self.children),
            "child_labels": dict(self.child_labels),
            # ---- version 2 fields ---------------------------------------------
            "own_q": self.own_q,
            "measurement_valid": self.measurement_valid,
            "subtree_best": self.best_below(),
            "metrics": dict(self.metrics),
            "gate": dict(self.gate),
            "factor_stats": dict(self.factor_stats),
            "provenance": dict(self.provenance),
            "intuition": None if self.intuition is None else dict(self.intuition),
            "rebalance_frequency": self.rebalance_frequency,
            "error": self.error,
            "terminal": self.terminal,
            "credits_charged": self.credits_charged,
            "expanded": self.expanded,
            "kind": self.node_kind,
            "critique": dict(self.critique),
            "factor_directive": self.factor_directive,
            "strategy_directive": self.strategy_directive,
        }


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def tree_node_from_payload(payload: Mapping[str, Any]) -> TreeNode:
    """Rebuild a node from its sidecar record.

    Disabled sections restore to their default objects through the specs' own
    ``from_payload`` contract, so a sidecar written before a new operator
    existed still loads.  Every version-2 field is read with a default: a
    version-1 sidecar has no ``own_q`` and no ``measurement_valid``, and the
    legacy statistics it does carry are enough to rebuild ``own_q`` and the
    validity flag -- dropping them would make every restored node unrankable and
    the continuation would restart the search from nothing.
    """

    payload_own_q = payload.get("own_q")
    q_valid = int(payload.get("q_valid", 0))
    own_q = None if payload_own_q is None else float(payload_own_q)
    if own_q is None and q_valid > 0:
        # Version 1 carried only the mean; with one measurement per node that
        # mean *is* the node's own Q.
        own_q = float(payload.get("q_sum", 0.0)) / q_valid
    if "measurement_valid" in payload:
        measurement_valid = bool(payload["measurement_valid"])
    else:
        measurement_valid = q_valid > 0
    subtree_best = payload.get("subtree_best")
    gate_passed = bool(payload.get("gate_passed", False))
    gate = _mapping(payload.get("gate"))
    node = TreeNode(
        node_id=str(payload["node_id"]),
        path=tuple(str(value) for value in payload["path"]),
        factor_names=tuple(str(value) for value in payload["factor_names"]),
        signal=SignalSpec.from_payload(dict(payload["signal"])),
        gating=GatingSpec.from_payload(payload.get("gating")),
        composition=CompositionSpec.from_payload(dict(payload["composition"])),
        config_hash=str(payload["config_hash"]),
        depth=int(payload.get("depth", 0)),
        visits=int(payload.get("visits", 0)),
        q_sum=float(payload.get("q_sum", 0.0)),
        q_valid=q_valid,
        gate_passed=gate_passed,
        gate_failures=tuple(str(value) for value in payload.get("gate_failures", ())),
        evaluated=bool(payload.get("evaluated", False)),
        parent=None if payload.get("parent") is None else str(payload["parent"]),
        children={str(key): str(value) for key, value in (payload.get("children") or {}).items()},
        child_labels={str(key): str(value) for key, value in (payload.get("child_labels") or {}).items()},
        own_q=own_q,
        measurement_valid=measurement_valid,
        subtree_best=-math.inf if subtree_best is None else float(subtree_best),
        metrics=_mapping(payload.get("metrics")),
        gate=gate or ({"passed": gate_passed, "failures": list(payload.get("gate_failures", ())), "skipped": []}),
        factor_stats=_mapping(payload.get("factor_stats")),
        provenance=_mapping(payload.get("provenance")),
        intuition=None if payload.get("intuition") is None else _mapping(payload["intuition"]),
        rebalance_frequency=payload.get("rebalance_frequency"),
        error=None if payload.get("error") is None else str(payload["error"]),
        terminal=bool(payload.get("terminal", False)),
        credits_charged=int(payload.get("credits_charged", 0)),
        expanded=bool(payload.get("expanded", False)),
        node_kind=str(payload.get("kind", EDGE_MANUAL)),
        critique=_mapping(payload.get("critique")),
        factor_directive=None if payload.get("factor_directive") is None else str(payload["factor_directive"]),
        strategy_directive=None
        if payload.get("strategy_directive") is None
        else str(payload["strategy_directive"]),
    )
    node._q_sq_sum = float(payload.get("q_sq_sum", 0.0))
    return node


def measurement_valid_for(metrics: Mapping[str, Any]) -> bool:
    """Whether a metric set is a measurement or only a number (plan 6.1).

    Two conditions, both about the sample rather than about performance: an
    annualised figure computed from a shorter history than
    ``MIN_MEASUREMENT_OBSERVATIONS`` days, or from a book thinner than
    ``MIN_MEASUREMENT_HOLDINGS`` names, is not a reading of a strategy.  A
    missing field fails closed -- "not reported" is not evidence of sufficiency.
    """

    try:
        observations = float(metrics["observations"])
        holdings = float(metrics["avg_holdings"])
    except (KeyError, TypeError, ValueError):
        return False
    return observations >= MIN_MEASUREMENT_OBSERVATIONS and holdings >= MIN_MEASUREMENT_HOLDINGS


# The root's selection size.  The design says "empty factor set + default
# strategy structure", and this is that structure with one value chosen rather
# than inherited: the composition default of 5 holds fewer names than the
# acceptance policy's `min_avg_holdings`, so a search starting there would spend
# its first credits proving a book size is too small -- a fact about the gate,
# not about any factor.  Starting at a size the policy can accept means every
# credit buys information about the factor set, which is what the tree searches.
ROOT_TOP_N = 8


def root_node() -> TreeNode:
    """The empty-factor root the design starts every run from."""

    signal = SignalSpec()
    gating = GatingSpec()
    composition = CompositionSpec(top_n=ROOT_TOP_N)
    return TreeNode(
        node_id="root",
        path=(),
        factor_names=(),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash((), signal=signal, gating=gating, composition=composition),
        depth=0,
        node_kind=EDGE_BRANCH,
    )


def branch_root_node(node_id: str) -> TreeNode:
    """The empty-factor root of a branch, at depth 1.

    The search explores two branches from the single empty-factor root: one that
    grows the strategy structure first and one that grows the factor set first.
    Both are "the root" in the sense of holding no factors yet, but only the
    branch root at depth 1 is a real candidate the engine can evaluate -- the
    depth-0 root has no factor and the engine requires at least one.  Keeping
    them as separate nodes is what lets the search spend its first credits on a
    comparable pair instead of a guaranteed rejection.
    """

    signal = SignalSpec()
    gating = GatingSpec()
    composition = CompositionSpec(top_n=ROOT_TOP_N)
    return TreeNode(
        node_id=node_id,
        path=(node_id,),
        factor_names=(),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash((), signal=signal, gating=gating, composition=composition),
        depth=1,
        node_kind=EDGE_BRANCH,
    )
