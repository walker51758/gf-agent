"""TEMPORARY gate adjustments for the 22-23 window: what they are and what they cost.

Two things are asserted, and they are different in kind.

**The arithmetic.** ``min_observations`` and ``annual_min_matching_sign_years``
count the evaluation window's contents, so a four-year standard cannot be met on
a two-year window no matter how good the factor is.  The replacement values are
derived from the window *here*, from the window's own description, rather than
restated as literals -- a test that only repeated ``483`` would pass just as
happily against a window that had changed.

**The scope.** The adjustment must reach the gate through the loader that
installs calibrations, must not touch any other family or any other threshold,
and must leave the calibrated numbers on disk readable.  ``annual_min_valid_years``
stays switched off rather than lowered, and a test pins that too, because
"lower it to 2" is the plausible-looking alternative and it is not what the
regime does.

``max_turnover`` is the third entry in the switch and comes with its own pair of
assertions.  It is switched off because the benchmark pool behind the calibrated
number exists only on the data machine, so it is *not* a threshold to re-scale --
and the tests below hold both halves of that: the number in the document does not
move, and the gate stops being able to fail a candidate.  The switch names gates
rather than (family, gate) pairs, so the price_volume family loses the gate too;
one test pins that consequence so it stays visible instead of being rediscovered.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant import gate_policy
from rdagent.scenarios.gf_quant.benchmark import load_family_calibrations
from rdagent.scenarios.gf_quant.conf import GF_SCENARIO_SETTINGS
from rdagent.scenarios.gf_quant.service import FactorAcceptanceService

STANDARDS = Path(__file__).resolve().parents[3] / "configs" / "gf_quant" / "benchmark_standards.json"


def _as_the_gate_sees_them() -> dict[str, object]:
    """Load the calibrations exactly as ``FactorAcceptanceService`` does."""

    service = FactorAcceptanceService.__new__(FactorAcceptanceService)
    service.settings = GF_SCENARIO_SETTINGS
    return FactorAcceptanceService._load_calibrations(service, STANDARDS)


def test_the_switch_and_the_overrides_are_the_shape_the_checks_expect() -> None:
    """A wrong switch must fail a check, not stop a module from importing."""

    gate_policy.assert_switch_is_well_formed()


def test_the_fundamental_observation_threshold_is_the_windows_ceiling() -> None:
    """969 is a four-year count; the replacement must be the window's own bound.

    Derived from ``WINDOW_TRADING_DATES`` rather than written as ``483`` so that
    moving the window without moving the threshold fails here.
    """

    ceiling = gate_policy.observations_ceiling()
    assert ceiling == gate_policy.WINDOW_TRADING_DATES - 1
    calibrated, temporary = gate_policy.TEMPORARY_STANDARD_OVERRIDES["fundamental"]["min_observations"]
    assert calibrated == 969, "the recorded original must be the calibrated value"
    assert temporary == ceiling, "the replacement must be the window's own ceiling, not a round number"


def test_the_sign_agreement_threshold_is_the_windows_complete_year_count() -> None:
    calibrated, temporary = gate_policy.TEMPORARY_STANDARD_OVERRIDES["fundamental"][
        "annual_min_matching_sign_years"
    ]
    assert calibrated == 3
    assert temporary == gate_policy.WINDOW_COMPLETE_CALENDAR_YEARS
    assert temporary < calibrated, "the adjustment must be a tightening of reachability, not a loosening"


def test_the_thresholds_reach_the_gate_and_nothing_else_moves() -> None:
    """The loader that gates is the one that must apply them."""

    on_disk = load_family_calibrations(STANDARDS)
    applied = _as_the_gate_sees_them()

    fields = (
        "min_abs_rank_ic",
        "min_abs_rank_icir",
        "min_coverage",
        "max_turnover",
        "max_abs_drawdown",
        "min_observations",
        "annual_min_valid_years",
        "annual_min_matching_sign_years",
        "min_direction_adjusted_annualized_return",
        "min_direction_adjusted_sharpe",
    )
    for family in ("price_volume", "fundamental"):
        for field in fields:
            before = getattr(on_disk[family].standards, field)
            after = getattr(applied[family].standards, field)
            overridden = gate_policy.TEMPORARY_STANDARD_OVERRIDES.get(family, {}).get(field)
            expected = overridden[1] if overridden else before
            assert after == expected, f"{family}.{field} moved from {before} to {after}"

    assert applied["fundamental"].standards.min_observations == 483
    assert applied["fundamental"].standards.annual_min_matching_sign_years == 2
    # price_volume already sits on the window bounds; an override there would be
    # an entry recording a change that is not one.
    assert "price_volume" not in gate_policy.TEMPORARY_STANDARD_OVERRIDES


def test_the_calibrated_numbers_survive_the_override() -> None:
    """The standards document is the data machine's output; gating must not rewrite it.

    A loader that mutated the frozen standards would make the calibrated values
    unrecoverable within one process, which is exactly what the revert path needs
    them for.
    """

    before = json.loads(STANDARDS.read_text(encoding="utf-8"))
    on_disk = load_family_calibrations(STANDARDS)
    _as_the_gate_sees_them()
    after = json.loads(STANDARDS.read_text(encoding="utf-8"))

    assert after == before
    assert on_disk["fundamental"].standards.min_observations == 969
    assert on_disk["fundamental"].standards.annual_min_matching_sign_years == 3


def test_the_annual_valid_years_requirement_is_switched_off_not_lowered() -> None:
    """The distinction matters: a lowered unreachable gate still reports failures.

    ``annual_min_valid_years`` is 4 in both families and stays 4 in the standards
    document and in the loaded calibration; it is ``TEMPORARY_DISABLED_GATES``
    that keeps it from failing a candidate, and a suppressed gate stays visible
    in ``skipped_gates`` rather than disappearing.
    """

    applied = _as_the_gate_sees_them()
    assert applied["fundamental"].standards.annual_min_valid_years == 4
    assert applied["price_volume"].standards.annual_min_valid_years == 4
    assert "annual_rank_ic_years" in gate_policy.TEMPORARY_DISABLED_GATES
    assert "annual_rank_ic_years" not in (gate_policy.active_gates() or ())

    kept, suppressed = gate_policy.partition(
        ("observations", "annual_rank_ic_years", "annual_metrics_by_year_missing"),
        gate_policy.active_gates(),
    )
    assert kept == ("observations", "annual_metrics_by_year_missing")
    # A structural guard is not one of the ten calibrated gates; it stays on.  A
    # switched-off calibrated gate moves to the suppressed side rather than
    # vanishing, so a report can still show what was measured and set aside.
    assert suppressed == ("annual_rank_ic_years",)
    assert "annual_metrics_by_year_missing" not in suppressed


def test_a_two_year_candidate_now_clears_both_rescaled_gates() -> None:
    """The regime's purpose, expressed as a verdict rather than as a threshold.

    A candidate whose numbers are the ones the 22-23 window actually produces --
    483 observations and two same-sign years -- must pass the two re-scaled gates.
    ``annual_gate_failures`` still reports ``annual_rank_ic_years``, because it
    evaluates every requirement and the switch is applied downstream: the point of
    measuring ``failures`` before ``partition`` is that a suppressed gate keeps its
    verdict.  What must be empty is the set of failures that survives
    ``partition``.
    """

    from rdagent.scenarios.gf_quant.benchmark import annual_gate_failures

    applied = _as_the_gate_sees_them()["fundamental"].standards
    metrics = {
        "Rank_IC": 0.05,
        "metrics_by_year": {"2022": {"Rank_IC": 0.04}, "2023": {"Rank_IC": 0.06}},
        "observations": 483,
        "coverage": 1.0,
        "turnover": 0.01,
        "Rank_ICIR": 0.5,
    }
    assert 483 >= applied.min_observations
    measured = annual_gate_failures(
        metrics,
        min_valid_years=applied.annual_min_valid_years,
        min_matching_sign_years=applied.annual_min_matching_sign_years,
    )
    # The two gates this change is about no longer fire.
    assert "annual_rank_ic_sign_alignment" not in measured
    # The one year requirement still fires -- 4 years cannot be met by 2 -- and is
    # suppressed by the switch rather than by a lowered threshold.
    assert measured == ["annual_rank_ic_years"]
    kept, suppressed = gate_policy.partition(tuple(measured), gate_policy.active_gates())
    assert kept == ()
    assert suppressed == ("annual_rank_ic_years",)

    # The negative direction: the calibrated three-year sign requirement still
    # describes a window this candidate is not being measured on, so the same
    # candidate cannot satisfy it.  That is the arithmetic the override exists for.
    on_disk = load_family_calibrations(STANDARDS)["fundamental"].standards
    assert 483 < on_disk.min_observations
    assert "annual_rank_ic_sign_alignment" in annual_gate_failures(
        metrics,
        min_valid_years=on_disk.annual_min_valid_years,
        min_matching_sign_years=on_disk.annual_min_matching_sign_years,
    )


def test_an_override_that_loosens_the_threshold_fails_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard has to reject its own inverse, or it is decoration.

    A mutant where the replacement is looser than the calibrated value must raise,
    which is the direction a careless edit would take.
    """

    monkeypatch.setattr(
        gate_policy,
        "TEMPORARY_STANDARD_OVERRIDES",
        {"fundamental": {"min_observations": (969, 2000)}},
    )
    with pytest.raises(AssertionError, match="loosens"):
        gate_policy.assert_switch_is_well_formed()

    monkeypatch.setattr(
        gate_policy,
        "TEMPORARY_STANDARD_OVERRIDES",
        {"fundamental": {"min_observations": (483, 483)}},
    )
    with pytest.raises(AssertionError, match="changes nothing"):
        gate_policy.assert_switch_is_well_formed()

    monkeypatch.setattr(
        gate_policy,
        "TEMPORARY_STANDARD_OVERRIDES",
        {"fundamental": {"min_observations": (969, 400)}},
    )
    with pytest.raises(AssertionError, match="ceiling"):
        gate_policy.assert_switch_is_well_formed()


def test_the_override_is_inert_against_a_document_it_was_not_written_for() -> None:
    """The family name alone is not an identity; the original value is.

    Evidence this matters: the calibration controller and the integration test both
    build ``fundamental`` standards of their own, with their own
    ``min_observations``.  A family-keyed override applied blind rewrote the
    integration test's synthetic threshold from its own value to 483 and rejected a
    candidate that document was built to accept.  The replacement is therefore
    conditional on the field still holding the value it is recorded against.
    """

    from rdagent.scenarios.gf_quant.benchmark import FamilyStandards

    other = FamilyStandards(
        family="fundamental",
        min_abs_rank_ic=0.001,
        min_coverage=0.5,
        max_turnover=0.5,
        max_abs_drawdown=0.5,
        min_observations=315,
        annual_min_valid_years=1,
        annual_min_matching_sign_years=1,
    )
    returned = gate_policy.standards_for("fundamental", other)

    assert returned is other, "a document carrying neither recorded original must come back untouched"

    # One field on its original, one not: the first is replaced, the second is not.
    mixed = FamilyStandards(
        family="fundamental",
        min_abs_rank_ic=0.001,
        min_coverage=0.5,
        max_turnover=0.5,
        max_abs_drawdown=0.5,
        min_observations=969,
        annual_min_valid_years=1,
        annual_min_matching_sign_years=1,
    )
    applied = gate_policy.standards_for("fundamental", mixed)
    assert applied.min_observations == 483
    assert applied.annual_min_matching_sign_years == 1, "a field not on its recorded original must not move"
    assert mixed.min_observations == 969, "the input object must not be mutated"

    # And through the real loader, on the real document, both fields do move --
    # the "inert" above must not be how the real file is treated.
    real = _as_the_gate_sees_them()["fundamental"].standards
    assert real.min_observations == 483
    assert real.annual_min_matching_sign_years == 2


def test_the_turnover_ceiling_is_switched_off_without_being_lowered() -> None:
    """The number in the document stays where the data machine put it.

    The plausible-looking alternative here is to replace 0.020149 with a value
    copied from somewhere else -- the candidate pool's own quantile, or the
    price_volume ceiling.  Neither is what the regime does: the calibrated value is
    left alone and the gate is set aside, because the pool it was measured on is
    not reachable from this machine and no local statistic stands in for it.
    """

    applied = _as_the_gate_sees_them()
    on_disk = load_family_calibrations(STANDARDS)

    assert "turnover" in gate_policy.TEMPORARY_DISABLED_GATES
    assert "turnover" not in (gate_policy.active_gates() or ())
    assert gate_policy.STANDARD_TO_FAILURE["max_turnover"] == "turnover"

    calibrated = {"fundamental": 0.020149263371020586, "price_volume": 0.7272665214228944}
    for family, value in calibrated.items():
        assert on_disk[family].standards.max_turnover == value, "the recorded original moved"
        assert applied[family].standards.max_turnover == value, "the switch must not rewrite the threshold"


def test_a_candidate_over_the_turnover_ceiling_is_set_aside_not_rejected() -> None:
    """The verdict half of the switch, driven through the service's own suppression.

    The candidate's numbers clear every other enforced gate and sit just above the
    turnover ceiling, so the only difference between the two verdicts below is
    which gates may fail it.
    """

    from rdagent.scenarios.gf_quant.benchmark import evaluate_against_calibration

    applied = _as_the_gate_sees_them()
    ceiling = applied["fundamental"].standards.max_turnover
    metrics = {
        "Rank_IC": 0.05,
        "Rank_ICIR": 0.5,
        "coverage": 1.0,
        "turnover": ceiling + 0.01,
        "observations": 483,
        "metrics_by_year": {"2022": {"Rank_IC": 0.04}, "2023": {"Rank_IC": 0.06}},
    }
    report = evaluate_against_calibration(metrics, applied["fundamental"])
    # Both of these fire on the calibrated numbers; only the annual one is
    # arithmetic the window cannot satisfy, and only the turnover one is what this
    # entry of the switch is about.
    assert set(report.failures) == {"turnover", "annual_rank_ic_years"}
    assert not report.passed

    service = FactorAcceptanceService.__new__(FactorAcceptanceService)
    service.active_gates = gate_policy.active_gates()
    narrowed = FactorAcceptanceService._apply_gate_selection(service, report)
    assert narrowed.failures == ()
    assert narrowed.passed
    assert {"turnover", "annual_rank_ic_years"} <= set(narrowed.skipped_gates)
    assert narrowed.standards.max_turnover == ceiling, "the suppressed gate keeps its threshold"

    # Without the switch the same measurements are a rejection: what changed is the
    # gate set, not the threshold.
    service.active_gates = None
    assert "turnover" in FactorAcceptanceService._apply_gate_selection(service, report).failures


def test_the_turnover_switch_has_no_family_dimension() -> None:
    """Pins the scope of the switch, which is not the scope the reason implies.

    ``max_turnover`` is switched off because the ``fundamental`` pool cannot be
    re-measured here, so the price_volume family is collateral: it loses a gate
    whose own ceiling (0.727) sits far above its candidates and which, on the 210
    proposals measured in this round, no price_volume proposal failed on alone.
    Pinning it keeps that from being rediscovered as a surprise.
    """

    from rdagent.scenarios.gf_quant.benchmark import evaluate_against_calibration

    applied = _as_the_gate_sees_them()
    metrics = {
        "Rank_IC": 0.05,
        "Rank_ICIR": 0.5,
        "coverage": 1.0,
        "turnover": applied["price_volume"].standards.max_turnover + 0.01,
        "observations": 483,
        "metrics_by_year": {"2022": {"Rank_IC": 0.04}, "2023": {"Rank_IC": 0.06}},
    }
    report = evaluate_against_calibration(metrics, applied["price_volume"])
    assert "turnover" in report.failures

    service = FactorAcceptanceService.__new__(FactorAcceptanceService)
    service.active_gates = gate_policy.active_gates()
    narrowed = FactorAcceptanceService._apply_gate_selection(service, report)
    assert "turnover" in narrowed.skipped_gates
    assert "turnover" not in narrowed.failures


def test_the_switch_must_name_a_gate_that_a_standard_maps_to(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mapping from standard to failure name is what makes an entry traceable.

    The regime now switches off gates for two unrelated reasons, so an entry with
    no standard behind it would leave a reader unable to tell which number it sets
    aside.
    """

    monkeypatch.setattr(
        gate_policy,
        "TEMPORARY_DISABLED_GATES",
        ("annual_rank_ic_years", "coverage"),
    )
    with pytest.raises(AssertionError, match="no standard mapping"):
        gate_policy.assert_switch_is_well_formed()


def test_only_the_two_data_quality_gates_are_enforced() -> None:
    """The policy entry of the switch, stated as the set it leaves behind.

    Six performance requirements were switched off by the operator's decision, and
    the two data-quality ones are the whole of what this regime enforces.  Pinning
    the set rather than each entry means a later edit that re-enables one
    requirement has to change this assertion too.
    """

    enforced = gate_policy.active_gates()
    assert enforced == ("coverage", "observations")
    assert set(gate_policy.GATE_ORDER) - set(gate_policy.TEMPORARY_DISABLED_GATES) == set(enforced)

    for standard in (
        "min_abs_rank_ic",
        "min_abs_rank_icir",
        "max_abs_drawdown",
        "min_direction_adjusted_annualized_return",
        "min_direction_adjusted_sharpe",
        "annual_min_matching_sign_years",
    ):
        assert standard in gate_policy.STANDARD_TO_FAILURE, f"{standard} must stay traceable to a gate name"
        assert gate_policy.STANDARD_TO_FAILURE[standard] in gate_policy.TEMPORARY_DISABLED_GATES

    # The two data-quality standards are not in the mapping at all: they are what
    # the regime keeps, so listing them as switched-off would be a contradiction.
    assert "min_coverage" not in gate_policy.STANDARD_TO_FAILURE
    assert "min_observations" not in gate_policy.STANDARD_TO_FAILURE


def test_a_performance_failure_is_set_aside_while_data_quality_still_bites() -> None:
    """Both halves of the policy, driven through the service's own suppression.

    A candidate that fails every switched-off requirement is accepted with those
    verdicts moved to ``skipped_gates``; the same candidate failing on coverage is
    rejected, because that requirement is still enforced.  Without the second half
    the test would also pass against a regime that had stopped screening at all.
    """

    from rdagent.scenarios.gf_quant.benchmark import evaluate_against_calibration

    applied = _as_the_gate_sees_them()
    metrics = {
        "Rank_IC": 0.0001,  # far below every calibrated abs_rank_ic
        "Rank_ICIR": 0.0001,
        "coverage": 1.0,
        "turnover": 1.0,  # far above both calibrated ceilings
        "observations": 483,
        "metrics_by_year": {"2022": {"Rank_IC": 0.001}, "2023": {"Rank_IC": 0.001}},
    }
    report = evaluate_against_calibration(metrics, applied["price_volume"])
    assert {"abs_rank_ic", "abs_rank_icir", "turnover", "annual_rank_ic_years"} <= set(report.failures)
    assert not {"coverage", "observations"} & set(report.failures), "the quality gates are cleared by these numbers"
    assert not report.passed

    service = FactorAcceptanceService.__new__(FactorAcceptanceService)
    service.active_gates = gate_policy.active_gates()
    narrowed = FactorAcceptanceService._apply_gate_selection(service, report)
    assert narrowed.failures == ()
    assert narrowed.passed
    assert {"abs_rank_ic", "abs_rank_icir", "turnover", "annual_rank_ic_years"} <= set(narrowed.skipped_gates)

    # The data-quality half: the same measurement with coverage below the floor is
    # a rejection, and the performance verdicts stay suppressed alongside it.
    thin = evaluate_against_calibration({**metrics, "coverage": 0.1}, applied["price_volume"])
    assert "coverage" in thin.failures
    kept = FactorAcceptanceService._apply_gate_selection(service, thin)
    assert kept.failures == ("coverage",)
    assert not kept.passed
    assert "abs_rank_ic" in kept.skipped_gates

    # And the observation floor, which the fundamental family only clears through
    # the window override.
    short = evaluate_against_calibration({**metrics, "observations": 100}, applied["fundamental"])
    assert "observations" in short.failures
    assert FactorAcceptanceService._apply_gate_selection(service, short).failures == ("observations",)
