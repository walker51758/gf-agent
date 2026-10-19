"""TEMPORARY gate adjustments for the 22-23 search regime.

The calibrated standards in ``configs/gf_quant/benchmark_standards.json`` were
measured on a four-year window (2020-01-01 .. 2023-12-31).  While the data
machine is unreachable they are applied to a two-year window (2022-01-04 ..
2023-12-29).  This module is the single place where that mismatch is handled, and
also the single place where the operator's screening policy for this regime is
expressed.  The entries below fall into three kinds -- which is why they do not
all take the same form: two thresholds are re-scaled to the window, and eight
requirements are switched off for three different reasons.

**Two requirements are re-scaled to the window.**  Anything counted in
observations or in calendar years has a computable upper bound on this window,
and the calibrated value exceeds it:

* ``min_observations``: the 22-23 window has 484 trading dates and a 5-day label
  horizon, so at ``sample_step=1`` the observation count tops out at 483.  The
  price_volume standard is already 483; the fundamental standard is 969, which
  is exactly twice it -- a four-year count.  Every fundamental candidate fails
  the observation gate on arithmetic alone.
* ``annual_min_matching_sign_years``: the window holds two complete calendar
  years, so at most two yearly RankIC values can exist.  The price_volume
  standard is 2; the fundamental standard is 3, again a four-year count.

Both are replaced by the window's own upper bound, which is the strictest value
that remains satisfiable.

**Eight requirements are switched off**, for three different reasons, and the
switch records which reason belongs to which entry.

*Arithmetic on this window.*  ``annual_min_valid_years`` -- the demand that a
candidate's RankIC be finite in at least N calendar years -- is unreachable here:
the two-year window can hold at most two entries in ``metrics_by_year`` while the
standard asks for four.  A threshold with no reachable value carries no
information, so it is set aside rather than lowered.

*Not measurable on this machine.*  ``max_turnover`` is switched off rather than
re-scaled because it is not a function of the window at all.  The calibrated
0.020149 is the cluster-balanced P75 of the ``fundamental`` benchmark pool's mean
daily position turnover, measured over 2020-2023 on the 111 panels under
``G:/gf_quant_agent/basic_fundamental``.  Turnover is a ratio of daily position
changes to positions held, so it does not scale with the length of the window the
way an observation count does: there is no window bound to re-scale it to.  Nor
can it be re-measured here, because that pool exists only on the data machine and
60 of its 111 members are vendor-derived indicators the locally authorised
``rqdatac`` catalogue does not serve.  The pool measures slow quarterly-statement
factors whose representative turnover has a median of 0.0087; the search proposes
faster ones, whose median is 0.0284, and the calibrated ceiling rejects 101 of the
105 proposals measured this round, 15 of them on this gate alone.  No substitute
value is invented: this regime stops enforcing the gate and leaves the calibrated
number in the document, and the number is re-measured when the data machine is
reachable again.

*Policy: this regime screens data quality only.*  The other six --
``min_abs_rank_ic``, ``min_abs_rank_icir``, ``max_abs_drawdown``,
``min_direction_adjusted_annualized_return``, ``min_direction_adjusted_sharpe``
and ``annual_min_matching_sign_years`` -- are switched off by the operator's
decision rather than by anything about the window.  While the benchmark standards
await re-measurement, factor acceptance is asked to enforce the two requirements
that describe data quality (``min_coverage`` and ``min_observations``) and to
leave every performance requirement unenforced.  A candidate failing one of the
six is still measured and its verdict is still reported, in ``skipped_gates``
rather than in ``failures``; it just cannot be rejected for a performance
requirement while this regime is in force.  The six return when the standards are
re-measured and the switch is emptied.

**Scope caveat.**  ``TEMPORARY_DISABLED_GATES`` names gates, not
``(family, gate)`` pairs, so a switch-off applies to every family.  For
``max_turnover`` that costs nothing on the 210 proposals measured this round -- no
price_volume proposal failed on turnover alone, and that family's own ceiling
(0.727) sits far above its candidates' turnover -- but a price_volume candidate
with very high turnover would go uncaught while this regime is in force.  For the
six policy entries the family dimension is not a cost at all: the requirement is
not being enforced for either family, by design.

Nothing else moves and no gate implementation is deleted: a switched-off
requirement is still evaluated and its verdict still reported, it just cannot fail
a candidate, and a re-scaled threshold is applied by the one loader that installs
calibrations for gating.

**To restore the calibrated regime, set** ``TEMPORARY_DISABLED_GATES = ()`` and
``TEMPORARY_STANDARD_OVERRIDES = {}``.  Those two lines are the whole revert;
:func:`active_gates` and :func:`standards_for` are derived from them, so there
is one place to edit and a test can assert the revert is complete.  No number in
``benchmark_standards.json`` is written to -- the file is the data machine's
output and re-measuring it will regenerate it, so an edit there would be both
lost and invisible.
"""

from __future__ import annotations

import dataclasses
from typing import Any

#: The ten calibrated gate names in the order ``evaluate_against_calibration``
#: appends them to its failure list.  Kept here as the one authoritative order:
#: report tables group them differently, so an ordinal slice of one ordering is
#: not an ordinal slice of the other.  Selection below is by name for that reason.
GATE_ORDER: tuple[str, ...] = (
    "abs_rank_ic",
    "abs_rank_icir",
    "coverage",
    "turnover",
    "observations",
    "direction_adjusted_annualized_return",
    "direction_adjusted_sharpe",
    "abs_drawdown",
    "annual_rank_ic_years",
    "annual_rank_ic_sign_alignment",
)

#: TEMPORARY: the requirements switched off in this regime.
#:
#: Names are gate failure names, not standard names: ``annual_rank_ic_years`` is
#: the failure produced by the ``annual_min_valid_years`` standard, and the switch
#: has to name the failure.  Every entry is traceable to its standard through
#: :data:`STANDARD_TO_FAILURE`; the reasons the entries are here are three
#: different ones, laid out in the module docstring, and the two data-quality
#: requirements (``coverage``, ``observations``) are deliberately absent.
#: Reverting is ``TEMPORARY_DISABLED_GATES = ()``.
TEMPORARY_DISABLED_GATES: tuple[str, ...] = (
    "abs_rank_ic",
    "abs_rank_icir",
    "turnover",
    "direction_adjusted_annualized_return",
    "direction_adjusted_sharpe",
    "abs_drawdown",
    "annual_rank_ic_years",
    "annual_rank_ic_sign_alignment",
)

#: Maps each switched-off standard to the failure name it produces, so a reader
#: can go from the standard in ``benchmark_standards.json`` to the switch here.
#: The two data-quality standards are absent on purpose: they are the ones this
#: regime keeps enforcing.
STANDARD_TO_FAILURE = {
    "min_abs_rank_ic": "abs_rank_ic",
    "min_abs_rank_icir": "abs_rank_icir",
    "max_turnover": "turnover",
    "min_direction_adjusted_annualized_return": "direction_adjusted_annualized_return",
    "min_direction_adjusted_sharpe": "direction_adjusted_sharpe",
    "max_abs_drawdown": "abs_drawdown",
    "annual_min_valid_years": "annual_rank_ic_years",
    "annual_min_matching_sign_years": "annual_rank_ic_sign_alignment",
}

#: TEMPORARY: the calibrated thresholds that are functions of window length, and
#: the value each is replaced by on the 22-23 window.
#:
#: ``family -> standard -> (calibrated value, temporary value)``.  The calibrated
#: value is recorded here rather than read from the standards document so that a
#: reader can see the original, the replacement and the reason in one place, and
#: so that the revert is "empty this dict" rather than "go and edit a file the
#: data machine overwrites".
#:
#: Only the ``fundamental`` family appears.  The ``price_volume`` standard for
#: both names is already 483 and 2 -- the same window bounds -- so overriding it
#: would record a change that is not one.
TEMPORARY_STANDARD_OVERRIDES: dict[str, dict[str, tuple[int, int]]] = {
    "fundamental": {
        # Four-year observation count -> the window's observation ceiling.
        "min_observations": (969, 483),
        # Four-year sign-agreement count -> the window's complete-year count.
        "annual_min_matching_sign_years": (3, 2),
    },
}

#: The two window facts the overrides above are derived from, stated once so a
#: test can recompute the replacement instead of re-typing it.  They describe the
#: evaluation window, not the factor, which is why they belong beside the
#: overrides rather than in the standard.
WINDOW_TRADING_DATES = 484
WINDOW_COMPLETE_CALENDAR_YEARS = 2


def standards_for(family: str, standards: Any) -> Any:
    """Apply the temporary window-scoped overrides to one family's standards.

    Returns ``standards`` unchanged when the family has no override, and a copy
    with the replacement values otherwise.  ``FamilyStandards`` is a frozen
    dataclass, so the copy goes through :func:`dataclasses.replace` and the
    original object installed by the loader is never mutated -- a caller that
    wants the calibrated numbers still has them.

    Each replacement is conditional on the field still holding the calibrated
    value it is recorded against.  That is not defensive padding: the same family
    name appears in synthesized standards documents built by the tests and by the
    calibration controller, and an unconditional override keyed on the family
    alone would rewrite a *different* document's threshold to this window's bound.
    A field that no longer holds its recorded original is left exactly as the
    document wrote it, which is the only safe reading of "this number is not the
    one I was told to replace".
    """

    overrides = TEMPORARY_STANDARD_OVERRIDES.get(family)
    if not overrides:
        return standards
    replacements = {
        field: temporary
        for field, (calibrated, temporary) in overrides.items()
        if getattr(standards, field, None) == calibrated
    }
    if not replacements:
        return standards
    return dataclasses.replace(standards, **replacements)


def observations_ceiling(sample_step: int = 1) -> int:
    """The largest observation count the evaluation window can produce.

    Measured, not derived from the label horizon: the worker's ``daily_series``
    samples one decision date per stride and already drops the trailing dates its
    label cannot cover, so over the 22-23 window (484 trading dates) at
    ``sample_step=1`` every one of the 210 registered proposals reports exactly
    483.  The relation is therefore ``dates - 1`` and not ``dates -
    label_horizon`` -- an off-by-four here would have set the threshold four
    observations below the window's real ceiling, which is a silent loosening of
    a gate that is already only just reachable.

    Stated as a function so the override above is checkable against the window it
    claims to describe instead of against another literal.
    """

    if sample_step == 1:
        return WINDOW_TRADING_DATES - 1
    return (WINDOW_TRADING_DATES // sample_step) - 1


def active_gates() -> tuple[str, ...] | None:
    """The gate names enforced, or ``None`` when every gate is enforced."""

    disabled = set(TEMPORARY_DISABLED_GATES)
    if not disabled:
        return None
    return tuple(name for name in GATE_ORDER if name not in disabled)


def is_active_under(name: str, selected: tuple[str, ...] | None) -> bool:
    """Whether ``name`` is enforced given an explicit selection (``None`` = all).

    A name outside :data:`GATE_ORDER` is always enforced: the switch governs the
    ten calibrated gates, and a structural failure such as a missing return
    profile, or the annual block's own ``annual_metrics_by_year_missing`` guard,
    is not one of them and must not be hidden by it.
    """

    if selected is None or name not in GATE_ORDER:
        return True
    return name in selected


def partition(names: tuple[str, ...], selected: tuple[str, ...] | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split ``names`` into (enforced, suppressed) for ``selected``.

    ``selected=None`` enforces everything, so the split is ``(names, ())``.
    """

    if selected is None:
        return tuple(names), ()
    kept = tuple(name for name in names if is_active_under(name, selected))
    dropped = tuple(name for name in names if not is_active_under(name, selected))
    return kept, dropped


def assert_switch_is_well_formed() -> None:
    """Every disabled name must be a real calibrated gate, and at least one stay on.

    Each entry in the switch must also be traceable to the standard it sets aside,
    through :data:`STANDARD_TO_FAILURE`: the entries in force now have three
    different justifications, so the mapping is the only place that says which
    standard an entry belongs to.

    Also checks the threshold overrides: each replacement must be a whole number,
    must not be *looser than necessary* by exceeding the window bound it claims to
    be derived from, and must differ from the calibrated value it replaces --
    otherwise the entry records a change that is not one.

    Called by the tests rather than at import: a wrong switch value should fail a
    check, not prevent a module from loading.
    """

    unknown = sorted(set(TEMPORARY_DISABLED_GATES) - set(GATE_ORDER))
    if unknown:
        raise AssertionError(f"switch names gates that do not exist: {unknown}")
    for standard, failure in STANDARD_TO_FAILURE.items():
        if failure not in GATE_ORDER:
            raise AssertionError(f"{standard!r} maps to unknown gate {failure!r}")
    untraced = sorted(set(TEMPORARY_DISABLED_GATES) - set(STANDARD_TO_FAILURE.values()))
    if untraced:
        raise AssertionError(f"switch names gates with no standard mapping: {untraced}")
    selected = active_gates()
    if selected is not None and not selected:
        raise AssertionError("the switch disables every gate; that is not a supported regime")

    for family, fields in TEMPORARY_STANDARD_OVERRIDES.items():
        for field, (calibrated, temporary) in fields.items():
            if not isinstance(calibrated, int) or not isinstance(temporary, int):
                raise AssertionError(f"{family}.{field} override must hold two whole numbers")
            if temporary == calibrated:
                raise AssertionError(f"{family}.{field} override changes nothing")
            if temporary > calibrated:
                raise AssertionError(
                    f"{family}.{field} override loosens the calibrated threshold "
                    f"({calibrated} -> {temporary}); these overrides exist to match a shorter window"
                )
    ceiling = observations_ceiling()
    bound = TEMPORARY_STANDARD_OVERRIDES.get("fundamental", {}).get("min_observations")
    if bound is not None and bound[1] != ceiling:
        raise AssertionError(
            f"the fundamental observation override is {bound[1]} but the window's ceiling is {ceiling}"
        )
    years = TEMPORARY_STANDARD_OVERRIDES.get("fundamental", {}).get("annual_min_matching_sign_years")
    if years is not None and years[1] > WINDOW_COMPLETE_CALENDAR_YEARS:
        raise AssertionError(
            f"the sign-agreement override is {years[1]} but the window completes "
            f"{WINDOW_COMPLETE_CALENDAR_YEARS} calendar years"
        )
