"""Rebind a kept strategy onto a changed factor set (plan 5.4).

When the critique fills only the factor box, the strategy is *kept*: the agent
is not asked to redesign the portfolio, so every structural decision it made --
the top-K, the weighting scheme, the gating layers, the group blend, the
interaction terms -- has to survive a factor set that changed underneath it.

The awkward part is that a factor-keyed structure has three ways to meet a name
it no longer knows:

* **substitution** -- one factor left and one arrived in the same edit.  The
  incoming factor takes over the outgoing one's place: its weight, its group, its
  within-group weight, its interaction partners, its gating layer.
* **removal** -- a factor left and nothing arrived to replace it.  Every section
  named after it loses that name, and a section left empty collapses to its
  disabled default rather than surviving as an empty container (the spec refuses
  a blend covering no member, and an empty group is not a group).
* **arrival** -- a factor arrived with no departure.  It needs a place: the
  average weight in a flat blend, the smallest group in a grouped blend, the
  average budget in a risk-budget composition.  There is no information about
  which family it belongs to -- the factor agent already answered that when it
  wrote the expression -- so the rule deliberately picks the least distorting
  slot instead of inventing a family.

A rebind that cannot produce a legal strategy is refused rather than repaired.
The last step builds a real :class:`StrategyCandidate` from the rebuilt specs and
lets its own `__post_init__` be the judge: duplicating those rules here would
mean two places to update every time a spec gains a cross-field constraint.

Fewer than one factor is a refusal, not an empty strategy: a candidate with no
factor has nothing to rank, and the plan's floor of one exists because such a
configuration cannot be evaluated at all.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import DEFAULT_UNIVERSE, MAX_FACTORS

#: Why a rebind was refused.  Codes rather than prose so a test can name one and
#: so the report can group refusals without parsing sentences.
REFUSAL_EMPTY = "rebind_needs_at_least_one_factor"
REFUSAL_TOO_MANY = "rebind_exceeds_the_factor_ceiling"
REFUSAL_DUPLICATE = "rebind_repeats_a_factor_name"
REFUSAL_ILLEGAL_STRATEGY = "rebind_strategy_would_be_illegal"


@dataclass(frozen=True)
class RebindOutcome:
    """The rebuilt specs, or the reason there are none."""

    signal: SignalSpec
    gating: GatingSpec
    composition: CompositionSpec
    refusal: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return not self.refusal


def _mean(values: Sequence[float], *, default: float) -> float:
    finite = [float(value) for value in values if isinstance(value, (int, float))]
    return sum(finite) / len(finite) if finite else default


def _substitutions(previous: Sequence[str], updated: Sequence[str]) -> dict[str, str | None]:
    """Outgoing name -> the name that took its place, or ``None`` when it just left.

    One-to-one and positional: a factor edit that drops two names and adds two is
    read as two substitutions rather than as two removals and two arrivals, which
    keeps the strategy's weights attached to the slots it had.
    """

    gone = [name for name in previous if name not in set(updated)]
    fresh = [name for name in updated if name not in set(previous)]
    mapping: dict[str, str | None] = {}
    for index, name in enumerate(gone):
        mapping[name] = fresh[index] if index < len(fresh) else None
    return mapping


def _swap(name: str, mapping: Mapping[str, str | None]) -> str | None:
    """Follow one substitution; ``None`` means the name does not survive."""

    if name in mapping:
        return mapping[name]
    return name


def _arrivals(previous: Sequence[str], updated: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in updated if name not in set(previous))


def _rebind_interactions(
    pairs: Sequence[tuple[str, str, str]], mapping: Mapping[str, str | None]
) -> tuple[tuple[str, str, str], ...]:
    """Substitute members; drop a term that lost one; drop duplicates.

    A pair whose member vanished has no meaning left: the product of a rank panel
    that no longer exists is not a weaker term, it is a different term with a
    missing input.  A substitution that makes two pairs identical leaves one.
    """

    rebuilt: list[tuple[str, str, str]] = []
    for first, second, kind in pairs:
        left = _swap(first, mapping)
        right = _swap(second, mapping)
        if left is None or right is None or left == right:
            continue
        triple = (left, right, kind)
        if triple not in rebuilt:
            rebuilt.append(triple)
    return tuple(rebuilt)


def _rebind_weights(
    weights: Mapping[str, float] | None,
    *,
    mapping: Mapping[str, str | None],
    updated: Sequence[str],
    members: Sequence[str],
) -> dict[str, float] | None:
    """Flat blend weights over the factors plus interaction members.

    The spec requires the key set to equal exactly those members, so this returns
    ``None`` only when there was nothing to keep.  An arriving member takes the
    mean of the surviving weights -- the average slot is the one that does not
    quietly promote a factor the strategy never saw.
    """

    if weights is None:
        return None
    rebuilt: dict[str, float] = {}
    for name, weight in weights.items():
        target = _swap(name, mapping)
        if target is not None:
            rebuilt[target] = float(weight)
    mean = _mean(list(rebuilt.values()), default=1.0)
    # Both kinds of member need a slot: the factors themselves and the
    # interaction terms built from their rank panels.
    for name in (*updated, *members):
        if name not in rebuilt:
            rebuilt[name] = mean
    expected = set(updated) | set(members)
    # Only members can stay: anything else is a name the strategy used to know
    # and no longer does, and carrying it would make the payload illegal.
    return {name: rebuilt[name] for name in rebuilt if name in expected}


def _rebind_groups(
    groups: Mapping[str, Sequence[str]] | None,
    *,
    mapping: Mapping[str, str | None],
    updated: Sequence[str],
    group_weights: Mapping[str, float] | None,
    within_weights: Mapping[str, Mapping[str, float]] | None,
) -> tuple[
    dict[str, list[str]] | None,
    dict[str, float] | None,
    dict[str, dict[str, float]] | None,
]:
    """Group membership survives a swap, loses a removal, absorbs an arrival.

    An arriving factor has no family the strategy knows about, so it joins the
    smallest group: adding it to the largest would distort the group the strategy
    weighted most, and creating a group of its own would hand one factor a whole
    group's weight.
    """

    if groups is None:
        return None, group_weights, within_weights
    rebuilt: dict[str, list[str]] = {}
    for group, members in groups.items():
        kept: list[str] = []
        for name in members:
            target = _swap(name, mapping)
            if target is not None and target not in kept:
                kept.append(target)
        if kept:
            rebuilt[str(group)] = kept
    for name in _arrivals(tuple(name for members in groups.values() for name in members), updated):
        if any(name in members for members in rebuilt.values()):
            continue
        if not rebuilt:
            rebuilt[name] = [name]
            continue
        smallest = min(rebuilt, key=lambda group: (len(rebuilt[group]), list(rebuilt).index(group)))
        rebuilt[smallest].append(name)
    if not rebuilt:
        return None, None, None

    surviving = set(rebuilt)
    weights = (
        None
        if group_weights is None
        else {str(g): float(w) for g, w in group_weights.items() if str(g) in surviving}
    )
    within: dict[str, dict[str, float]] | None = None
    if within_weights is not None:
        within = {}
        for group, members in rebuilt.items():
            old = within_weights.get(group) or {}
            mean = _mean(list(old.values()), default=1.0)
            within[group] = {name: float(old.get(name, mean)) for name in members}
    return rebuilt, weights, within


def _rebind_regime(
    groups: Mapping[str, Sequence[str]] | None, mapping: Mapping[str, str | None]
) -> dict[str, list[str]] | None:
    if groups is None:
        return None
    rebuilt: dict[str, list[str]] = {}
    for label, members in groups.items():
        kept: list[str] = []
        for name in members:
            target = _swap(name, mapping)
            if target is not None and target not in kept:
                kept.append(target)
        if kept:
            rebuilt[str(label)] = kept
    return rebuilt or None


def _rebind_factor_keyed(
    budgets: Mapping[str, float] | None,
    *,
    mapping: Mapping[str, str | None],
    updated: Sequence[str],
) -> dict[str, float] | None:
    """A per-factor budget vector (risk-parity or factor-risk-budget)."""

    if budgets is None:
        return None
    rebuilt: dict[str, float] = {}
    for name, value in budgets.items():
        target = _swap(name, mapping)
        if target is not None:
            rebuilt[target] = float(value)
    mean = _mean(list(rebuilt.values()), default=1.0)
    for name in updated:
        if name not in rebuilt:
            rebuilt[name] = mean
    return {name: rebuilt[name] for name in rebuilt if name in set(updated)}


def _rebind_gating(layers: Sequence[Any], mapping: Mapping[str, str | None]) -> tuple[Any, ...]:
    rebuilt = []
    for layer in layers:
        target = _swap(str(getattr(layer, "factor", "")), mapping)
        if target is None:
            continue
        rebuilt.append(dataclasses.replace(layer, factor=target))
    return tuple(rebuilt)


def rebind(
    *,
    previous: Sequence[str],
    updated: Sequence[str],
    signal: SignalSpec,
    gating: GatingSpec,
    composition: CompositionSpec,
) -> RebindOutcome:
    """Carry ``signal``/``gating``/``composition`` from one factor set to another."""

    names = tuple(str(name) for name in updated)
    if not names:
        return RebindOutcome(signal, gating, composition, refusal=REFUSAL_EMPTY)
    if len(set(names)) != len(names):
        return RebindOutcome(signal, gating, composition, refusal=REFUSAL_DUPLICATE)
    if len(names) > MAX_FACTORS:
        return RebindOutcome(signal, gating, composition, refusal=REFUSAL_TOO_MANY)

    mapping = _substitutions(tuple(str(name) for name in previous), names)

    pairs = _rebind_interactions(signal.interaction_pairs, mapping)
    members = tuple(f"{first}*{second}" for first, second, _ in pairs)
    weights = _rebind_weights(signal.blend_weights, mapping=mapping, updated=names, members=members)
    groups, group_weights, within = _rebind_groups(
        signal.blend_groups,
        mapping=mapping,
        updated=names,
        group_weights=signal.blend_group_weights,
        within_weights=signal.blend_within_weights,
    )
    regime = _rebind_regime(signal.regime_factor_groups, mapping)

    rebuilt_signal = dataclasses.replace(
        signal,
        blend_weights=weights,
        blend_groups=groups,
        blend_group_weights=group_weights,
        blend_within_weights=within,
        interaction_pairs=pairs,
        regime_factor_groups=regime,
    )
    rebuilt_gating = GatingSpec(layers=_rebind_gating(gating.layers, mapping))
    rebuilt_composition = dataclasses.replace(
        composition,
        frb_budgets=_rebind_factor_keyed(
            composition.frb_budgets, mapping=mapping, updated=names
        ),
        risk_parity_budgets=_rebind_factor_keyed(
            composition.risk_parity_budgets, mapping=mapping, updated=names
        ),
    )

    # The specs' own cross-field rules are the judge.  Building a throwaway
    # candidate runs every one of them at once, including the ones that relate a
    # factor name to a section this function never touched.
    try:
        StrategyCandidate(
            name="rebind_probe",
            universe=DEFAULT_UNIVERSE,
            composition=rebuilt_composition,
            factor_names=names,
            rule="cross-sectional rank blend",
            signal=rebuilt_signal,
            gating=rebuilt_gating,
        )
    except ValueError as error:
        return RebindOutcome(
            signal,
            gating,
            composition,
            refusal=REFUSAL_ILLEGAL_STRATEGY,
            detail=str(error),
        )
    return RebindOutcome(
        signal=rebuilt_signal,
        gating=rebuilt_gating,
        composition=rebuilt_composition,
    )
