"""Strategy rebinding onto a changed factor set (plan 5.4, M3's acceptance list).

The plan asks for six cases by name -- 增、删、替换、分组权重、交互对、少于 1
个因子 -- and this file covers each of them, plus the two refusals a rebind has to
make on its own (too many factors, a repeated name).

The rule the whole file is built around: the strategy is *kept*.  Whatever the
edit did to the factor set, the portfolio structure the strategy agent chose --
top-K, weighting scheme, gating layers, group blend, interaction terms -- is the
thing being carried across, and it may only lose the parts that have no meaning
left.  A rebind that quietly re-invented a structure would turn a factor edit
into a strategy edit wearing the wrong label.
"""

from __future__ import annotations

import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    CompositionSpec,
    GateLayer,
    GatingSpec,
    SignalSpec,
)
from rdagent.scenarios.gf_quant.strategy.search.rebind import (
    REFUSAL_DUPLICATE,
    REFUSAL_EMPTY,
    REFUSAL_TOO_MANY,
    rebind,
)

_COMPOSITION = CompositionSpec(top_n=8)


def _flat() -> SignalSpec:
    """A flat blend with one interaction term between a and b."""

    return SignalSpec(
        blend_weights={"a": 1.0, "b": 2.0, "a*b": 0.5},
        interaction_pairs=(("a", "b", "product"),),
    )


def _grouped() -> SignalSpec:
    """Two groups with their own weights and within-group weights."""

    return SignalSpec(
        blend_groups={"value": ["a"], "liquidity": ["b"]},
        blend_group_weights={"value": 0.5, "liquidity": 0.5},
        blend_within_weights={"value": {"a": 1.0}, "liquidity": {"b": 1.0}},
    )


def _gating(*factors: str) -> GatingSpec:
    return GatingSpec(
        layers=tuple(
            GateLayer(factor=factor, direction="top", quantile=0.3) for factor in factors
        )
    )


# ---- 增 ----------------------------------------------------------------------


def test_adding_a_factor_gives_it_the_average_weight() -> None:
    """A factor the strategy never saw must not arrive with a top weight."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "b", "c"),
        signal=_flat(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    weights = outcome.signal.blend_weights
    assert set(weights) == {"a", "b", "a*b", "c"}
    # Mean of the surviving weights (1.0, 2.0, 0.5); not the maximum, not 1.0.
    assert weights["c"] == pytest.approx((1.0 + 2.0 + 0.5) / 3.0)
    assert weights["a"] == 1.0 and weights["b"] == 2.0


def test_adding_a_factor_gives_it_a_group_in_a_grouped_blend() -> None:
    """An arriving factor has no family, so it joins the smallest group."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "b", "c"),
        signal=_grouped(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    groups = outcome.signal.blend_groups
    assert groups["value"] == ["a", "c"]
    assert groups["liquidity"] == ["b"]
    # The partition still covers exactly the factor set, which is what the
    # candidate's own constructor requires.
    assert {name for members in groups.values() for name in members} == {"a", "b", "c"}
    assert outcome.signal.blend_within_weights["value"]["c"] == pytest.approx(1.0)


# ---- 删 ----------------------------------------------------------------------


def test_removing_a_factor_takes_it_out_of_every_section() -> None:
    """Weights, groups, within weights, interaction terms and gating all follow."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("a",),
        signal=_flat(),
        gating=_gating("a", "b"),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    # The interaction term named the removed factor, so the term goes with it.
    assert outcome.signal.interaction_pairs == ()
    assert set(outcome.signal.blend_weights) == {"a"}
    assert [layer.factor for layer in outcome.gating.layers] == ["a"]


def test_a_group_that_loses_its_only_member_is_dropped_with_its_weight() -> None:
    outcome = rebind(
        previous=("a", "b"),
        updated=("b",),
        signal=_grouped(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    assert outcome.signal.blend_groups == {"liquidity": ["b"]}
    assert outcome.signal.blend_group_weights == {"liquidity": 0.5}
    assert set(outcome.signal.blend_within_weights) == {"liquidity"}


# ---- 替换 --------------------------------------------------------------------


def test_a_replacement_takes_over_the_slot_it_replaced() -> None:
    """One out, one in: the weight, the group and the interaction partner follow."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "c"),
        signal=_flat(),
        gating=_gating("a", "b"),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    weights = outcome.signal.blend_weights
    assert weights["c"] == 2.0, "the incoming factor inherits b's weight"
    assert "b" not in weights
    assert outcome.signal.interaction_pairs == (("a", "c", "product"),)
    assert [layer.factor for layer in outcome.gating.layers] == ["a", "c"]


def test_a_replacement_inherits_the_group_and_the_within_weight() -> None:
    signal = SignalSpec(
        blend_groups={"value": ["a"], "liquidity": ["b"]},
        blend_group_weights={"value": 0.5, "liquidity": 0.5},
        blend_within_weights={"value": {"a": 1.0}, "liquidity": {"b": 2.5}},
    )
    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "c"),
        signal=signal,
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    assert outcome.signal.blend_groups["liquidity"] == ["c"]
    assert outcome.signal.blend_within_weights["liquidity"]["c"] == pytest.approx(2.5)


# ---- 分组权重 ----------------------------------------------------------------


def test_group_weights_survive_a_swap_unchanged() -> None:
    """Rebinding moves members, not the weights the strategy assigned to groups."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "c"),
        signal=_grouped(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    assert outcome.signal.blend_group_weights == {"value": 0.5, "liquidity": 0.5}


def test_dropping_a_factor_leaves_the_other_groups_weights_alone() -> None:
    """No renormalisation: the weights are relative, and rescaling is a decision."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("b",),
        signal=_grouped(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    assert outcome.signal.blend_group_weights == {"liquidity": 0.5}


# ---- 交互对 ------------------------------------------------------------------


def test_an_interaction_term_with_a_missing_member_is_dropped() -> None:
    """The product of a panel that no longer exists is not a weaker term."""

    outcome = rebind(
        previous=("a", "b"),
        updated=("a",),
        signal=_flat(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    assert outcome.signal.interaction_pairs == ()
    assert "a*b" not in outcome.signal.blend_weights


def test_a_repeated_factor_name_is_refused_before_anything_is_rebound() -> None:
    """Two factors with one name is not a factor set the engine can hold."""

    signal = SignalSpec(
        blend_weights={"a": 1.0, "b": 1.0, "a*b": 0.5},
        interaction_pairs=(("a", "b", "product"),),
    )
    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "b", "b"),
        signal=signal,
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.refusal == REFUSAL_DUPLICATE


# ---- 少于 1 个因子 ------------------------------------------------------------


def test_a_factor_set_with_no_factors_is_refused() -> None:
    """A candidate with nothing to rank cannot be evaluated, so it is not built."""

    signal = _flat()
    outcome = rebind(
        previous=("a", "b"),
        updated=(),
        signal=signal,
        gating=_gating("a"),
        composition=_COMPOSITION,
    )
    assert not outcome.ok
    assert outcome.refusal == REFUSAL_EMPTY
    # The refusal hands back the specs it was given, so a caller that ignores the
    # flag cannot accidentally register a half-rewritten strategy.
    assert outcome.signal is signal
    assert outcome.signal.interaction_pairs == (("a", "b", "product"),)


def test_too_many_factors_is_refused() -> None:
    outcome = rebind(
        previous=("a",),
        updated=("a", "b", "c", "d", "e", "f", "g"),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert outcome.refusal == REFUSAL_TOO_MANY


# ---- properties --------------------------------------------------------------


def test_rebinding_does_not_mutate_the_signal_it_was_given() -> None:
    """The kept strategy is an input; a rebind produces a new one."""

    signal = _flat()
    before = dict(signal.blend_weights)
    rebind(
        previous=("a", "b"),
        updated=("a",),
        signal=signal,
        gating=GatingSpec(),
        composition=_COMPOSITION,
    )
    assert dict(signal.blend_weights) == before
    assert signal.interaction_pairs == (("a", "b", "product"),)


def test_a_rebound_configuration_passes_the_candidates_own_validation() -> None:
    """The specs go through StrategyCandidate, so the tree never holds an illegal one."""

    from rdagent.scenarios.gf_quant.strategy.candidate import StrategyCandidate
    from rdagent.scenarios.gf_quant.strategy.search.tree import DEFAULT_UNIVERSE

    outcome = rebind(
        previous=("a", "b"),
        updated=("a", "c", "d"),
        signal=_grouped(),
        gating=_gating("a"),
        composition=_COMPOSITION,
    )
    assert outcome.ok
    candidate = StrategyCandidate(
        name="rebound",
        universe=DEFAULT_UNIVERSE,
        composition=outcome.composition,
        factor_names=("a", "c", "d"),
        rule="cross-sectional rank blend",
        signal=outcome.signal,
        gating=outcome.gating,
    )
    assert candidate.factor_names == ("a", "c", "d")
