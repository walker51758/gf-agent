"""What one root node holds, and the rules that keep two nodes comparable.

A node in this tree carries several things that were previously scattered: the
factor set, the strategy structure, the intuition that produced it, and the
rebalance frequency the strategy agent chose.  This module is where they are
combined, and it is the single place that answers three questions:

**Which frequency does a node run at?**  The *run* fixes one, and the strategy
agent may narrow it to a faster or a slower cadence per strategy.  Five values
are legal -- ``daily`` / ``weekly`` / ``biweekly`` / ``monthly`` / ``quarterly``
-- and nothing else.  A missing or unrecognised answer falls back to the run's
own frequency rather than being guessed at, and the fallback is recorded so the
report can show that the strategy did not actually choose one.  The frequency is
part of the node's *decision calendar*, not of its identity: two nodes with the
same configuration but different frequencies hold two evaluations, which is what
makes the choice mean anything.

**Which edge is this?**  The four production edges are the plan's (4.2):
``intuition_root`` (a root: one intuition becomes a factor set), ``factor_edit``
(the factor agent is asked for a different set), ``strategy_edit`` (the strategy
agent re-designs a node that already has factors) and ``joint_edit`` (a critique
that fills both directive boxes: each factor set gets its own strategy, and the
child carries this edge).  All four are emitted by the proposal source -- the
joint one from ``agent_source._joint_propositions`` whenever an expansion asks
for both boxes.

**Is the factor set admissible?**  One to ``MAX_FACTORS`` names, all distinct.
The floor of one is not a rule about branching -- an empty node branches freely
elsewhere -- it is a rule about what may become a node at all: a configuration
with no factor has no signal to compute and no downstream stage could register
it.

Nothing here evaluates anything.  It assembles the descriptors the engine turns
into nodes, and it refuses the ones that cannot be evaluated, so a credit is
never spent on a guaranteed rejection (plan 7.4: 「表达式不合法、字段没有数据、
策略结构不合法，这些方案不该消耗回测」).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    EDGE_FACTOR_EDIT,
    EDGE_INTUITION_ROOT,
    EDGE_JOINT_EDIT,
    EDGE_STRATEGY_EDIT,
    MAX_FACTORS,
    ROOT_TOP_N,
)

#: The five cadences a strategy may choose (plan 5.1 step 4).
REBALANCE_FREQUENCIES: tuple[str, ...] = ("daily", "weekly", "biweekly", "monthly", "quarterly")

#: What a node runs at when the run did not name one and the strategy did not
#: choose one.  The pre-M2 default, kept so an old caller's tree is unchanged.
DEFAULT_REBALANCE_FREQUENCY = "monthly"

#: Edge kinds the policy admits.  ``joint_edit`` is kept in a second tuple
#: because it was held back while the critique layer did not exist; the source
#: emits it now too, and the check below accepts both tuples, so the split is
#: bookkeeping for callers that ask each tuple separately rather than a
#: restriction on what may become a node.
PRODUCIBLE_EDGES: tuple[str, ...] = (EDGE_INTUITION_ROOT, EDGE_FACTOR_EDIT, EDGE_STRATEGY_EDIT)
RESERVED_EDGES: tuple[str, ...] = (EDGE_JOINT_EDIT,)


def normalise_frequency(value: object, *, default: str = DEFAULT_REBALANCE_FREQUENCY) -> tuple[str, str]:
    """``(frequency, note)`` -- the cadence to run at, and why that one.

    An answer outside the five is not silently mapped onto a neighbour: it falls
    back to the run's frequency and the note says so, because "the strategy chose
    a cadence" and "the strategy's cadence was unusable" lead a reader to
    different conclusions about the run.
    """

    text = str(value or "").strip().lower()
    if not text:
        return default, "strategy named no rebalance frequency; the run's own applies"
    if text in REBALANCE_FREQUENCIES:
        return text, ""
    return default, f"rebalance frequency {text!r} is outside {list(REBALANCE_FREQUENCIES)}; the run's own applies"


def admissible_factor_names(names: Sequence[str], *, edge: str = EDGE_FACTOR_EDIT) -> tuple[tuple[str, ...], str]:
    """``(names, refusal)`` -- the factor set a node may carry, or why it may not."""

    cleaned = tuple(str(name).strip() for name in names if str(name).strip())
    if len(set(cleaned)) != len(cleaned):
        return (), "factor set repeats a name"
    if len(cleaned) < 1:
        return (), f"{edge} needs at least one factor"
    if len(cleaned) > MAX_FACTORS:
        return (), f"{edge} carries {len(cleaned)} factors; the ceiling is {MAX_FACTORS}"
    return cleaned, ""


@dataclass(frozen=True)
class NodeSpec:
    """Everything one node's evaluation needs, fixed at creation time.

    The frequency travels here rather than being read from the run at evaluation
    time: a later strategy edit could otherwise change how an already-measured
    node was executed, and its ``own_q`` would stop describing what was measured.
    """

    factor_names: tuple[str, ...]
    signal: SignalSpec
    gating: GatingSpec
    composition: CompositionSpec
    rebalance_frequency: str = DEFAULT_REBALANCE_FREQUENCY
    intuition: Mapping[str, Any] | None = None
    factor_stats: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "factor_names": list(self.factor_names),
            "rebalance_frequency": self.rebalance_frequency,
            "top_n": self.composition.top_n,
            "weighting": self.composition.weighting,
            "gating_layers": [layer.factor for layer in self.gating.layers],
            "intuition_id": None if not self.intuition else self.intuition.get("intuition_id"),
            "factor_stats": dict(self.factor_stats),
        }


def default_structure(top_n: int = ROOT_TOP_N) -> tuple[SignalSpec, GatingSpec, CompositionSpec]:
    """The structure a root starts with: no transform, no gate layer, rank blend.

    Chosen deliberately plain.  A root's first job is to measure whether the
    intuition's factor set produces a spread at all; stacking signal transforms
    or gate layers onto it would confound that reading with a construction the
    strategy agent has not yet proposed.
    """

    return SignalSpec(), GatingSpec(), CompositionSpec(top_n=int(top_n))


def node_spec(
    *,
    factor_names: Sequence[str],
    signal: SignalSpec | None = None,
    gating: GatingSpec | None = None,
    composition: CompositionSpec | None = None,
    rebalance_frequency: str = DEFAULT_REBALANCE_FREQUENCY,
    intuition: Mapping[str, Any] | None = None,
    factor_stats: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    edge: str = EDGE_FACTOR_EDIT,
) -> tuple[NodeSpec | None, str]:
    """Assemble one node's specification, or ``(None, reason)`` if inadmissible."""

    if edge not in PRODUCIBLE_EDGES and edge not in RESERVED_EDGES:
        return None, f"unsupported edge kind {edge!r}"
    names, refusal = admissible_factor_names(factor_names, edge=edge)
    if refusal:
        return None, refusal
    frequency, _note = normalise_frequency(rebalance_frequency)
    return (
        NodeSpec(
            factor_names=names,
            signal=signal or SignalSpec(),
            gating=gating or GatingSpec(),
            composition=composition or CompositionSpec(top_n=ROOT_TOP_N),
            rebalance_frequency=frequency,
            intuition=dict(intuition) if intuition is not None else None,
            factor_stats=dict(factor_stats or {}),
            provenance=dict(provenance or {}),
        ),
        "",
    )


def factor_stats_from(verdicts: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Per-factor readings for the node, from the factor agent's verdicts.

    The two screening-vs-measurement numbers are kept apart on purpose:
    ``data_available`` is the screening outcome, and ``rank_ic`` / ``rank_icir``
    are measurements reported beside it.  A reader who sees
    ``data_available: true, rank_ic: 0.004`` is looking at a factor that computes
    and does not predict, which is a legitimate state and one the plan explicitly
    allows into the tree.

    ``coverage`` and ``turnover`` ride along for the critique (plan 5.3, second
    group): coverage is the average share of the universe carrying a value, and
    turnover is how much of the factor's own long-short book turns over per day.
    Without them a critique sees a weak Rank_IC and cannot say whether the factor
    is silent everywhere or only on the names that trade.
    """

    stats: dict[str, dict[str, Any]] = {}
    for verdict in verdicts:
        draft = getattr(verdict, "draft", None)
        if draft is None:
            continue
        payload = verdict.as_payload() if hasattr(verdict, "as_payload") else {}
        stats[str(draft.name)] = {
            "expression": str(draft.expression),
            "family": str(draft.family),
            # What this factor is meant to capture, in the factor agent's own
            # words.  It used to travel only inside ``provenance.factor_drafts``,
            # which meant a per-factor record could not say why the factor exists;
            # plan 4.3 puts it on the factor, so it is written here and read from
            # here by ``TreeNode.factor_records``.
            "hypothesis": str(getattr(draft, "hypothesis", "") or ""),
            "status": payload.get("status", ""),
            "data_available": bool(payload.get("data_available")),
            "rank_ic": payload.get("rank_ic"),
            "rank_icir": payload.get("rank_icir"),
            # The two readings that say *how much of the universe* the factor
            # speaks for and *how fast it re-shuffles the book*.  They travel
            # with the factor into the node so the critique can see them; a
            # critique that only knows Rank_IC cannot tell a factor that predicts
            # on 12% of names from one that predicts everywhere.
            "coverage": payload.get("coverage"),
            "turnover": payload.get("turnover"),
            # What the factor gate decided, kept as evidence only.  Nothing in
            # this module, in the engine, or in the selection score reads these
            # three keys: the search screens on data completeness, and a gate
            # verdict that fed selection would silently become a return screen.
            "gate_status": payload.get("gate_status", ""),
            "gate_failures": list(payload.get("gate_failures") or ()),
            # The clauses the current regime's switch set aside for this factor.
            # Read by the node's ``gate.skipped`` (as one input among two) and by
            # the critique, never by selection.
            "gate_skipped": list(payload.get("gate_skipped") or ()),
            "reason": payload.get("reason", ""),
        }
    return stats


def frequency_calendar(index: Any, frequency: str) -> Any:
    """The decision dates one cadence selects from a trading calendar.

    ``daily`` takes every date.  ``weekly`` and ``biweekly`` take the last
    trading day of each Monday-anchored week and of each two-week block;
    ``monthly`` and ``quarterly`` take the last of each calendar month and
    quarter.  The first date is always included so a book opens on time rather
    than waiting for the first period end.

    This is a separate function from the evaluator's own calendar builder on
    purpose: the evaluator is where the *panel* is sliced, and a test has to be
    able to ask "which dates did this cadence choose" without running a backtest.
    The evaluator calls this one, so there is one definition.
    """

    import pandas as pd

    dates = pd.DatetimeIndex(index)
    if len(dates) == 0:
        return dates
    if frequency == "daily":
        return dates
    if frequency in ("weekly", "biweekly"):
        # ``W-MON`` labels each week by the Monday it starts on, so the last
        # trading day of a week shares its label with that week's Monday; the
        # two-week block is the integer half of the week counter, which is what
        # makes the blocks contiguous rather than alternating.
        weeks = dates.to_period("W-MON")
        keys = [period.ordinal if frequency == "weekly" else period.ordinal // 2 for period in weeks]
    elif frequency in ("monthly", "quarterly"):
        keys = [period.ordinal for period in dates.to_period({"monthly": "M", "quarterly": "Q"}[frequency])]
    else:
        raise ValueError(f"unsupported rebalance frequency: {frequency!r}")
    last_of_block: dict[int, pd.Timestamp] = {}
    for date, key in zip(dates, keys):
        last_of_block[key] = date
    selected = sorted(set(last_of_block.values()))
    return pd.DatetimeIndex(sorted({dates[0], *selected}))
