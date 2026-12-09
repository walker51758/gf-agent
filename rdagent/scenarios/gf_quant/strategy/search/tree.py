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
# assembled by hand in a test or a migrated sidecar.  ``joint_edit`` is produced
# by the proposal source when a critique fills both directive boxes.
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


def payload_kind(node_kind: str) -> str | None:
    """The node program an edge kind is, or ``None`` when it is engine bookkeeping.

    ``kind`` in a node record is the plan's closed set of four.  The engine still
    needs ``branch`` (the empty-factor roots), ``seed`` (the synthetic source's
    openings) and ``manual`` (a node assembled by hand or migrated) on the object
    -- they name *how* a node came to exist, and the walk and the tests read them
    -- but none of those is a program the plan names.  They are kept on
    ``node_kind`` and written as ``null``, which is also what the virtual root
    writes: it holds no factor and no strategy, so it is not a proposal of any
    of the four kinds.
    """

    return node_kind if node_kind in NODE_KINDS else None


def node_kind_from_payload(value: Any) -> str:
    """The edge kind to keep on the object, read back from a record's ``kind``.

    ``None`` (the virtual root's own record) restores the dataclass default,
    ``manual``, because a record that names no program names no edge either.  A
    string is kept as written -- which is how a sidecar written by an older build,
    where ``kind`` already held ``branch`` or ``seed``, still loads with its
    bookkeeping value intact.
    """

    text = "" if value is None else str(value).strip()
    return text or EDGE_MANUAL


def _edge_kind_from_payload(payload: Mapping[str, Any]) -> str:
    """What edge produced this node, preferring the field that records it whole.

    Three sources, in order:

    1. ``edge_kind`` -- written by this build beside the plan's ``kind`` precisely
       so the bookkeeping value survives a save and a continuation.  A synthetic
       seed comes back a seed, not a hand-built node.
    2. ``kind`` -- the plan's field.  It holds one of the four programs, and a
       record written by an older build may also hold ``branch``/``seed``/
       ``manual`` here, so its string is taken as written.
    3. the shape of the record -- only for a record whose ``kind`` is ``null`` and
       which has no parent at depth 0: that is the run's own root, whose edge is the
       virtual branch.  Without this the root would come back as ``manual`` and the
       report would label the virtual root as a node somebody assembled by hand.
    """

    edge_kind = payload.get("edge_kind")
    if edge_kind is not None:
        return node_kind_from_payload(edge_kind)
    kind = payload.get("kind")
    if kind is None and payload.get("parent") is None and int(payload.get("depth", 0)) == 0:
        return EDGE_BRANCH
    return node_kind_from_payload(kind)


def change_summary(
    previous: Sequence[str],
    updated: Sequence[str],
    *,
    detail: str = "",
) -> str:
    """What one edit did to the factor set, in the plan's wording (4.3).

    Counted from the two sets rather than described, because "替换 1 个，新增 1
    个，删除 1 个" is a statement a reader can check against the two lists.  A
    pair of one removal and one addition is a *replacement*, so it is counted
    once: ``previous = [a, b]`` and ``updated = [a, c]`` is one replacement, not
    one addition plus one deletion.  Whatever remains after pairing is added or
    deleted, and a term of zero is left out instead of printed.

    An edit that leaves the set alone gets ``因子集不变``; a strategy edit then
    says what it did to the strategy in the producer's own words.  That prose is
    the *only* part of this field that is not arithmetic, and it is quoted rather
    than paraphrased so the report cannot attribute a reason to an agent that did
    not give one.
    """

    before = [str(name) for name in previous]
    after = [str(name) for name in updated]
    added = [name for name in after if name not in set(before)]
    removed = [name for name in before if name not in set(after)]
    replaced = min(len(added), len(removed))
    parts: list[str] = []
    if replaced:
        parts.append(f"替换 {replaced} 个")
    if len(added) > replaced:
        parts.append(f"新增 {len(added) - replaced} 个")
    if len(removed) > replaced:
        parts.append(f"删除 {len(removed) - replaced} 个")
    if parts:
        return "，".join(parts)
    if before or after:
        return f"因子集不变；策略改动：{detail}" if detail else "因子集不变"
    return detail


def configuration_hash(
    factor_names: Sequence[str],
    *,
    signal: SignalSpec,
    gating: GatingSpec,
    composition: CompositionSpec,
    universe: str = DEFAULT_UNIVERSE,
    rebalance_frequency: str | None = None,
    universe_industry_codes: Sequence[str] | None = None,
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

    ``universe_industry_codes`` follows the same convention: an empty list
    means "the whole universe" and stays out of the payload, so every
    unrestricted configuration keeps the hash it had; a non-empty list enters
    it, because a book limited to a few industries is a different book.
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
        universe_industry_codes=tuple(universe_industry_codes or ()),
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
    #: The CITIC level-1 industries the book may hold, as the vendor's own
    #: codes ("CI26" for 机械).  Empty means the whole universe.  The list
    #: travels with the node because a child that lost it would trade a pool
    #: the strategy never asked for.
    universe_industry_codes: tuple[str, ...] = ()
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
    # fallback's.  The two boxes are also copied into ``provenance`` where plan 4.3
    # puts them, and they stay two independent fields: a critique that filled one
    # must not appear to have filled the other.
    critique: dict[str, Any] = field(default_factory=dict)
    factor_directive: str | None = None
    strategy_directive: str | None = None
    # ``True`` once the node has been expanded by the engine.  Under the default
    # rule (plan 5.2) an internal node never expands again: every later visit
    # selects through it.  The optional widen arm is the one exception, and it is
    # what ``expansions`` counts.
    expanded: bool = False
    # How many proposal batches this node has produced.  ``expanded`` can only
    # say "never asked" against "asked"; a node the widen arm is allowed to ask
    # again needs the number, because "one more batch" is a cap relative to what
    # already happened.  A record written before this field existed restores as
    # ``1 if expanded else 0``: under that rule a node was never asked twice.
    expansions: int = 0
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

    def factor_records(self) -> list[dict[str, Any]]:
        """One record per factor in this node's set (plan 4.3's ``factors``).

        ``role`` and ``data_ready`` are the plan's names for what the factor stage
        calls ``family`` and ``data_available``; both spellings are written into
        the record so a reader of the plan and a reader of an older report find
        the same fact under the name they know, and neither can drift because the
        two are filled from one source in one pass.

        ``direction`` is the sign the evaluation *applied* -- the number that
        reached the score -- and not a claim the factor agent made.  The search
        used to keep it in the evaluator's memory only, which meant a leaf could
        be reported with a RankIC that the reader had no way to re-read against
        its sign.  It is ``None`` when the node was never evaluated or the
        evaluator could not name a direction (the remote backend registers none),
        because a missing sign is a fact and a ``+1`` default would be an
        invented one.

        ``hypothesis`` is the sentence the factor agent wrote for this factor:
        which part of the intuition the expression is meant to capture.  It is
        read from the node's own factor statistics and falls back to the draft
        record in ``provenance``, which is where it used to live alone.
        """

        stats_all = self.factor_stats if isinstance(self.factor_stats, Mapping) else {}
        drafts: dict[str, dict[str, Any]] = {}
        for item in (self.provenance or {}).get("factor_drafts") or ():
            if isinstance(item, Mapping) and item.get("name"):
                drafts[str(item["name"])] = dict(item)
        records: list[dict[str, Any]] = []
        for name in self.factor_names:
            entry = stats_all.get(name)
            stats = dict(entry) if isinstance(entry, Mapping) else {}
            draft = drafts.get(str(name)) or {}
            role = stats.get("family") or draft.get("family")
            available = stats.get("data_available")
            direction = stats.get("direction")
            records.append(
                {
                    "name": str(name),
                    "expression": stats.get("expression") or draft.get("expression"),
                    "role": role,
                    "direction": None if direction is None else int(direction),
                    "hypothesis": str(stats.get("hypothesis") or draft.get("hypothesis") or ""),
                    "data_ready": available,
                    "rank_ic": stats.get("rank_ic"),
                    "rank_icir": stats.get("rank_icir"),
                    "coverage": stats.get("coverage"),
                    # ---- the older spellings, same values ----------------------
                    "family": role,
                    "data_available": available,
                    "status": stats.get("status"),
                    "turnover": stats.get("turnover"),
                    "gate_status": stats.get("gate_status"),
                    "gate_failures": list(stats.get("gate_failures") or ()),
                    "gate_skipped": list(stats.get("gate_skipped") or ()),
                }
            )
        return records

    def strategy_record(self) -> dict[str, Any]:
        """This node's strategy as one object (plan 4.3's ``strategy``).

        The same four specs also sit at the top of the record, where every older
        reader looks for them; this object is the plan's grouping, and ``name`` is
        the one field that was only ever in ``provenance.strategy_name``.  An empty
        name means no agent named this configuration -- the declared seeds hold a
        structure but no strategy agent ever wrote one for it.
        """

        record = {
            "name": str((self.provenance or {}).get("strategy_name") or ""),
            "top_n": self.composition.top_n,
            "weighting": self.composition.weighting,
            "rebalance_frequency": self.rebalance_frequency,
            "signal": self.signal.as_payload(),
            "gating": self.gating.as_payload(),
            "composition": self.composition.as_payload(),
        }
        # The industries the book may hold, when it may not hold all of them.
        # The record is what a revision is shown as its base specification, so
        # a revision sees the pool it is revising.
        if self.universe_industry_codes:
            record["universe_industry_codes"] = list(self.universe_industry_codes)
        return record

    def provenance_record(self) -> dict[str, Any]:
        """``provenance`` with the plan's keys present (4.3).

        Three of them are written by whoever produced the node and are already in
        the mapping (``producer``, ``critique_id``, ``change_summary``); the two
        directive boxes are node attributes for older readers and are copied here
        rather than moved, so a file written before this change still reads and a
        file written after it carries them where the plan puts them.  The boxes
        stay two independent fields -- a critique that filled one must not appear
        to have filled the other.

        ``producer`` falls back to the old ``source`` key: the producers that write
        a node today call it ``source``, and a record that named no producer at all
        would make "who wrote this" unanswerable in exactly the runs that predate
        the rename.
        """

        record = dict(self.provenance or {})
        record.setdefault("producer", record.get("source"))
        record.setdefault("factor_directive", self.factor_directive)
        record.setdefault("strategy_directive", self.strategy_directive)
        critique_id = (self.critique or {}).get("critique_id")
        if critique_id:
            record.setdefault("critique_id", str(critique_id))
        record.setdefault("change_summary", "")
        return record

    def as_payload(self) -> dict[str, Any]:
        payload = {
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
            "provenance": self.provenance_record(),
            "intuition": None if self.intuition is None else dict(self.intuition),
            "rebalance_frequency": self.rebalance_frequency,
            "error": self.error,
            "terminal": self.terminal,
            "credits_charged": self.credits_charged,
            "expanded": self.expanded,
            # Batches produced, not a flag: the widen arm caps "one more batch"
            # against this number, and a resumed run has to know how much of its
            # allowance a node already used.
            "expansions": self.expansions,
            # The plan's closed set of four, or ``null`` for the engine's own
            # bookkeeping values; see ``payload_kind``.
            "kind": payload_kind(self.node_kind),
            # The bookkeeping value itself, kept whole.  ``kind`` cannot hold it --
            # the plan closes that field to the four programs -- and dropping it
            # would make a continued run's seeds come back as hand-built nodes,
            # which is a fidelity loss in the save/resume path rather than a
            # display detail.  Read in preference to ``kind``; see
            # ``_edge_kind_from_payload``.
            "edge_kind": self.node_kind,
            "critique": dict(self.critique),
            "factor_directive": self.factor_directive,
            "strategy_directive": self.strategy_directive,
            # ---- plan 4.3 records --------------------------------------------
            "factors": self.factor_records(),
            "strategy": self.strategy_record(),
        }
        # Absent while the book may hold anything: a record written before the
        # field existed keeps the layout it had, and a record written after it
        # says which industries the node's book was limited to.
        if self.universe_industry_codes:
            payload["universe_industry_codes"] = list(self.universe_industry_codes)
        return payload


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


#: The sidecar version whose record shape this module writes.  Kept here rather
#: than imported from :mod:`sidecar` so the tree can be loaded without the writer.
CURRENT_SIDECAR_VERSION = 2


def _directive(payload: Mapping[str, Any], name: str, provenance: Mapping[str, Any]) -> str | None:
    """One directive box, read from the node or from its provenance (plan 4.3).

    The plan puts both boxes under ``provenance``; the top-level pair is the older
    position and stays readable.  Either one may be the only place a given file
    carries it -- a record written before the move has the top-level field only,
    and a record written by a producer that fills ``provenance`` directly has the
    other -- so the read looks in both, top level first.
    """

    value = payload.get(name)
    if value is None:
        value = dict(provenance or {}).get(name)
    return None if value is None else str(value)


def _version_one_values(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The readings a version-1 record implies, and nothing it cannot.

    Version 1 held the legacy statistics and no per-node readings: a node's Q was
    the mean in ``q_sum``/``q_valid`` (one measurement per node, so the mean *is*
    that node's own Q), whether it may be ranked was ``q_valid > 0``, and the
    acceptance verdict was the ``gate_passed`` boolean plus its failure list.
    Everything version 2 added is absent, and is restored to what "absent" means
    rather than to a plausible-looking zero: no subtree best, no metric block, no
    factor statistics, no provenance, no cadence of its own.

    Reading a version-1 file this way is the whole point of the branch.  Inferring
    per field instead would let a version-1 file that happened to carry a stray
    ``metrics`` key be read as a version-2 record, which is how a file that says
    one thing gets interpreted as another.
    """

    q_valid = int(payload.get("q_valid", 0))
    gate_passed = bool(payload.get("gate_passed", False))
    failures = tuple(str(value) for value in payload.get("gate_failures", ()))
    return {
        "q_valid": q_valid,
        "own_q": (float(payload.get("q_sum", 0.0)) / q_valid) if q_valid else None,
        "measurement_valid": q_valid > 0,
        "subtree_best": -math.inf,
        "metrics": {},
        "gate": {"passed": gate_passed, "failures": list(failures), "skipped": []},
        "factor_stats": {},
        "provenance": {},
        "intuition": None,
        "rebalance_frequency": None,
        "universe_industry_codes": (),
        "error": None,
        "terminal": False,
        "credits_charged": 0,
        "expanded": False,
        # Version 1 had one expansion per node and no way to ask again, so the
        # count this build adds is zero on every record it could have written.
        # Reading it off ``expanded`` would be the wrong inference: this branch
        # restores ``expanded`` as ``False`` by design (version 1 carried no such
        # reading through this reader), so the two would disagree.
        "expansions": 0,
        "critique": {},
    }


def _version_two_values(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The readings a version-2 record carries, with its own defaults.

    Every field here is written by :meth:`TreeNode.as_payload`, so the defaults
    only fire for a record this build did not write -- a v2 file from an earlier
    build that predates one of the fields.  ``own_q`` keeps the version-1
    derivation for exactly that case: a v2 record without ``own_q`` still has the
    legacy mean, and dropping it would make the node unrankable and restart the
    search from nothing.
    """

    q_valid = int(payload.get("q_valid", 0))
    payload_own_q = payload.get("own_q")
    own_q = None if payload_own_q is None else float(payload_own_q)
    if own_q is None and q_valid > 0:
        own_q = float(payload.get("q_sum", 0.0)) / q_valid
    if "measurement_valid" in payload:
        measurement_valid = bool(payload["measurement_valid"])
    else:
        measurement_valid = q_valid > 0
    subtree_best = payload.get("subtree_best")
    gate_passed = bool(payload.get("gate_passed", False))
    gate = _mapping(payload.get("gate"))
    expanded = bool(payload.get("expanded", False))
    # A version-2 record from a build that predates ``expansions`` said only
    # whether the node had been expanded.  Under that rule one expansion was the
    # maximum, so the boolean *is* the count for those files -- the fallback reads
    # it rather than assuming zero, which would hand a restored node a fresh
    # batch it had already spent.
    expansions = max(0, int(payload.get("expansions", 1 if expanded else 0)))
    return {
        "q_valid": q_valid,
        "own_q": own_q,
        "measurement_valid": measurement_valid,
        "subtree_best": -math.inf if subtree_best is None else float(subtree_best),
        "metrics": _mapping(payload.get("metrics")),
        "gate": gate
        or (
            {
                "passed": gate_passed,
                "failures": list(payload.get("gate_failures", ())),
                "skipped": [],
            }
        ),
        "factor_stats": _mapping(payload.get("factor_stats")),
        "provenance": _mapping(payload.get("provenance")),
        "intuition": None if payload.get("intuition") is None else _mapping(payload["intuition"]),
        "rebalance_frequency": payload.get("rebalance_frequency"),
        # Absent means the whole universe, which is what every node carried
        # before the field existed.
        "universe_industry_codes": tuple(
            str(code) for code in (payload.get("universe_industry_codes") or ())
        ),
        "error": None if payload.get("error") is None else str(payload["error"]),
        "terminal": bool(payload.get("terminal", False)),
        "credits_charged": int(payload.get("credits_charged", 0)),
        "expanded": expanded,
        "expansions": expansions,
        "critique": _mapping(payload.get("critique")),
    }


def tree_node_from_payload(payload: Mapping[str, Any], *, version: int = CURRENT_SIDECAR_VERSION) -> TreeNode:
    """Rebuild a node from its sidecar record, along the branch for its version.

    Two versions, two readers.  The caller names the version because the file
    does -- :func:`sidecar.load_state` reads the tag once and dispatches -- so the
    record is interpreted as what it says it is instead of as whatever its keys
    look like.  A version this module does not know is refused here as well as at
    the file level, so no caller can load a node record whose shape nobody defined.

    Disabled sections restore to their default objects through the specs' own
    ``from_payload`` contract, so a sidecar written before a new operator existed
    still loads.

    The ``factors`` and ``strategy`` records a version-2 payload carries are
    **not** read back: both are built from the node's own state by
    :meth:`TreeNode.factor_records` and :meth:`TreeNode.strategy_record`, and
    reading them would give one fact two sources that a later edit could let
    disagree.  The state they are derived from -- factor names, factor statistics,
    the specs and the provenance -- is restored below.

    The edge kind is read from ``edge_kind`` first and only then from ``kind``.
    ``edge_kind`` is the bookkeeping value (``branch``/``seed``/``manual`` or one
    of the four programs), written so a continuation does not lose how a node came
    to exist; ``kind`` is the plan's closed set and is ``null`` for the engine's
    own values, so a record that carries only ``kind`` cannot distinguish a
    synthetic seed from a hand-built node.  A file written before ``edge_kind``
    existed therefore falls back to ``kind``, and one written after it never needs
    the fallback.
    """

    if version == 1:
        readings = _version_one_values(payload)
    elif version == 2:
        readings = _version_two_values(payload)
    else:
        raise ValueError(f"unsupported node record version {version}; this build reads versions 1 and 2")
    provenance = readings["provenance"]
    node_kind = _edge_kind_from_payload(payload)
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
        q_valid=readings["q_valid"],
        gate_passed=bool(payload.get("gate_passed", False)),
        gate_failures=tuple(str(value) for value in payload.get("gate_failures", ())),
        evaluated=bool(payload.get("evaluated", False)),
        parent=None if payload.get("parent") is None else str(payload["parent"]),
        children={str(key): str(value) for key, value in (payload.get("children") or {}).items()},
        child_labels={str(key): str(value) for key, value in (payload.get("child_labels") or {}).items()},
        own_q=readings["own_q"],
        measurement_valid=readings["measurement_valid"],
        subtree_best=readings["subtree_best"],
        metrics=readings["metrics"],
        gate=readings["gate"],
        factor_stats=readings["factor_stats"],
        provenance=provenance,
        intuition=readings["intuition"],
        rebalance_frequency=readings["rebalance_frequency"],
        universe_industry_codes=readings["universe_industry_codes"],
        error=readings["error"],
        terminal=readings["terminal"],
        credits_charged=readings["credits_charged"],
        expanded=readings["expanded"],
        expansions=readings["expansions"],
        node_kind=node_kind,
        critique=readings["critique"],
        factor_directive=_directive(payload, "factor_directive", provenance),
        strategy_directive=_directive(payload, "strategy_directive", provenance),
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
