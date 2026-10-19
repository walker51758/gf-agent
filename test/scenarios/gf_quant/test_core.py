from __future__ import annotations

import hashlib
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.dedup import FactorDeduplicator, FactorSignature
from rdagent.scenarios.gf_quant.data.loader import build_daily_pv_from_base, build_fundamental_from_base
from rdagent.scenarios.gf_quant.metrics import format_factor_feedback
from rdagent.scenarios.gf_quant.registry import FactorRecord, FactorRegistry
from rdagent.scenarios.gf_quant.service import (
    AcceptancePolicy,
    EvaluationResult,
    FactorAcceptanceService,
    FactorCandidate,
)
from rdagent.scenarios.gf_quant.split import DateSplit, Period, build_ratio_split, build_rolling_splits


def _dates(count: int) -> list[date]:
    start = date(2020, 1, 1)
    return [start + timedelta(days=offset) for offset in range(count)]


def test_split_validation_and_data_driven_boundaries() -> None:
    split = build_ratio_split(_dates(100), train_ratio=0.6, valid_ratio=0.2)
    assert split.train.end < split.valid.start < split.test.start
    assert split.train.start == date(2020, 1, 1)
    assert split.test.end == _dates(100)[-1]
    with pytest.raises(ValueError, match="overlap"):
        DateSplit(Period.parse("2024-01-01", "2024-06-01"), Period.parse("2024-06-01", "2024-07-01"), Period.parse("2024-08-01", "2024-09-01"))


def test_rolling_splits_are_chronological() -> None:
    splits = build_rolling_splits(_dates(120), train_size=50, valid_size=20, test_size=10, step_size=10)
    assert len(splits) == 5
    assert all(split.train.end < split.valid.start < split.test.start for split in splits)
    assert splits[1].train.start == splits[0].train.start  # expanding window
    assert splits[1].test.start > splits[0].test.start


def test_metric_feedback_is_complete_and_handles_missing_values() -> None:
    text = format_factor_feedback(
        {
            "IC": 0.03,
            "ICIR": 0.2,
            "Rank_IC": 0.04,
            "Rank_ICIR": 0.3,
            "annualized_return": 0.1,
            "sharpe": 0.7,
            "max_drawdown": -0.2,
            "turnover": 0.3,
            "coverage": 0.9,
            "long_short_spread_daily": 0.001,
            "win_rate": 0.52,
            "metrics_by_year": {
                "2021": {"Rank_IC": 0.05, "observations": 240, "ic_observations": 48},
                "2020": {"Rank_IC": 0.03, "observations": 242, "ic_observations": 49},
            },
            "stability_by_year": {"2025": {"annualized_return": 0.12, "days": 240}},
        }
    )
    for label in ("ICIR", "RankICIR", "Annualized return", "Turnover", "Coverage", "Win rate", "2025"):
        assert label in text
    assert "N/A" in text  # absent standard deviations are rendered, not crashed
    assert "Metrics by year:" in text
    assert text.index("- 2020: ") < text.index("- 2021: ")  # years render deterministically
    assert "Rank_IC=0.030000" in text and "Rank_IC=0.050000" in text
    assert "observations=242" in text and "ic_observations=49" in text


def test_metric_feedback_renders_years_without_annual_metrics() -> None:
    text = format_factor_feedback({"Rank_IC": 0.04})
    assert "- Metrics by year:" in text
    assert "  - N/A" in text


def test_dedup_exact_and_statistical_reasons() -> None:
    dedup = FactorDeduplicator(threshold=0.88, min_overlap=5)
    exact = dedup.compare(FactorSignature("new", "a + b"), [FactorSignature("old", "a+b")])
    assert exact.is_duplicate and exact.reason == "normalized_expression_match"

    values = pd.Series(range(10), dtype=float)
    correlated = dedup.compare(
        FactorSignature("new", "x", values=values),
        [FactorSignature("old", "y", values=-values)],
    )
    assert correlated.is_duplicate and correlated.reason == "absolute_pearson"
    assert correlated.pearson == pytest.approx(-1.0)

    return_duplicate = dedup.compare(
        FactorSignature("new", "x", return_profile=values),
        [FactorSignature("old", "y", return_profile=values * 2.0)],
    )
    assert return_duplicate.is_duplicate and return_duplicate.reason == "return_profile_correlation"

    distinct = dedup.compare(
        FactorSignature("new", "x", values=pd.Series([0, 1, 0, 1, 0, 1], dtype=float)),
        [FactorSignature("old", "y", values=pd.Series([0, 0, 1, 1, 1, 0], dtype=float))],
    )
    assert not distinct.is_duplicate


def _panel(scale: float, *, dates: int = 40, symbols: int = 6) -> pd.DataFrame:
    """A deterministic wide factor panel in the layout the evaluator writes."""

    index = pd.bdate_range("2023-01-02", periods=dates)
    columns = [f"S{position:03d}.XSHE" for position in range(symbols)]
    base = pd.DataFrame(
        [[float((row * 7 + column * 3) % 11) for column in range(symbols)] for row in range(dates)],
        index=index,
        columns=columns,
    )
    return base * scale


def _write_artifact(directory, name: str, panel: pd.DataFrame) -> tuple[str, str]:
    path = directory / f"{name}.parquet"
    panel.to_parquet(path, engine="pyarrow")
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def test_process_screens_against_reference_values_read_from_artifacts(tmp_path) -> None:
    """The production path de-duplicates on values, not on expressions alone.

    The evaluators in this repo hand back an artifact path rather than the panel
    itself, and ``process`` assembles its own reference list when the caller
    supplies none.  Both halves have to be fed from the artifacts for the
    correlation criteria to run at all -- with them empty, two factors scoring
    1.00 on the same panel were both registered as accepted.
    """

    registry = FactorRegistry(tmp_path / "factors.sqlite")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    yearly = {"2020": 0.04, "2021": 0.05, "2022": -0.06, "2023": 0.04}
    metrics = _annual_metrics(0.05, yearly)
    panels = {}

    def evaluator(candidate: FactorCandidate) -> EvaluationResult:
        panel = panels[candidate.name]
        path, checksum = _write_artifact(artifacts, candidate.name, panel)
        return EvaluationResult(metrics=metrics, artifact_path=path, artifact_checksum=checksum)

    service = FactorAcceptanceService(registry, evaluator, calibrations={})  # explicit development fallback

    panels["first"] = _panel(1.0)
    first = service.process(FactorCandidate("first", "price_volume", "-pct_change(adjclose, 20)"))
    assert first.record.status == "accepted"

    # Same series up to sign and scale, and an expression that normalises
    # differently, so only a value comparison can see the duplication.
    panels["second"] = _panel(-2.0)
    second = service.process(FactorCandidate("second", "price_volume", "-1 * pct_change(adjclose, 20)"))

    assert second.record.status == "duplicate"
    assert second.dedup is not None
    assert second.dedup.reason == "absolute_pearson"
    assert second.dedup.duplicate_of == first.record.factor_id
    assert second.dedup.pearson == pytest.approx(-1.0)
    assert second.record.metadata["dedup_candidate_values"] is True
    assert service.reference_values_loaded == 1
    assert service.reference_values_missing == 0


def test_process_degrades_to_the_expression_check_when_an_artifact_is_unreadable(tmp_path) -> None:
    """An unreadable reference is a missing comparison, not a failed registration.

    The reference contributes no values, so the value criteria stay quiet for it
    and the candidate is judged on its expression; the census counts the
    reference as value-less instead of letting a clean verdict imply a screen
    that never ran.
    """

    registry = FactorRegistry(tmp_path / "factors.sqlite")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    yearly = {"2020": 0.04, "2021": 0.05, "2022": -0.06, "2023": 0.04}
    metrics = _annual_metrics(0.05, yearly)
    panels = {}

    def evaluator(candidate: FactorCandidate) -> EvaluationResult:
        if candidate.name == "gone":
            # Registered, but its panel is not on disk: the state a reference
            # whose artifact was moved or never written is in.
            return EvaluationResult(
                metrics=metrics,
                artifact_path=str(artifacts / "never_written.parquet"),
                artifact_checksum="never_written",
            )
        panel = panels[candidate.name]
        path, checksum = _write_artifact(artifacts, candidate.name, panel)
        return EvaluationResult(metrics=metrics, artifact_path=path, artifact_checksum=checksum)

    service = FactorAcceptanceService(registry, evaluator, calibrations={})  # explicit development fallback

    panels["gone"] = _panel(1.0)
    accepted = service.process(FactorCandidate("gone", "price_volume", "-pct_change(adjclose, 20)"))
    assert accepted.record.status == "accepted"

    # Same values as the unreadable record carries, different expression.
    panels["copy"] = _panel(1.0)
    candidate = service.process(FactorCandidate("copy", "price_volume", "-1 * pct_change(adjclose, 20)"))

    assert candidate.record.status == "accepted"
    assert candidate.dedup is not None and not candidate.dedup.is_duplicate
    assert candidate.record.metadata["dedup_candidate_values"] is True
    assert service.reference_values_missing == 1
    assert service.reference_values_loaded == 0


def test_registry_roundtrip_and_filters(tmp_path) -> None:
    registry = FactorRegistry(tmp_path / "factors.sqlite")
    original = FactorRecord(
        factor_id="gf_one",
        name="one",
        family="price_volume",
        expression="-pct_change(adjclose, 20)",
        status="accepted",
        metrics={"Rank_IC": 0.05},
        artifact_path="G:/artifacts/one.parquet",
        artifact_checksum="abc",
    )
    stored = registry.upsert(original)
    assert stored.metrics == {"Rank_IC": 0.05}
    assert registry.get_by_name("one") == stored
    assert registry.list(family="price_volume", status="accepted") == [stored]


def _annual_metrics(rank_ic: float, yearly_rank_ic: dict[str, float]) -> dict:
    """Aggregate metrics that pass every aggregate gate, plus a yearly breakdown."""

    return {
        "Rank_IC": rank_ic,
        "annualized_return": 0.08,
        "sharpe": 0.55,
        "max_drawdown": -0.16,
        "turnover": 0.2,
        "coverage": 0.99,
        "metrics_by_year": {
            year: {"Rank_IC": value, "coverage": 0.99, "observations": 240}
            for year, value in yearly_rank_ic.items()
        },
    }


def test_acceptance_service_supports_both_families_and_rejection(tmp_path) -> None:
    registry = FactorRegistry(tmp_path / "factors.sqlite")
    good_yearly = {"2020": 0.04, "2021": 0.05, "2022": -0.06, "2023": 0.04}

    def evaluator(candidate: FactorCandidate) -> EvaluationResult:
        good = candidate.name != "weak"
        metrics = (
            _annual_metrics(0.05, good_yearly)
            if good
            else {
                "Rank_IC": 0.001,
                "annualized_return": -0.10,
                "sharpe": -0.5,
                "max_drawdown": -0.16,
                "turnover": 0.2,
                "coverage": 0.99,
                "metrics_by_year": {year: {"Rank_IC": 0.001} for year in good_yearly},
            }
        )
        return EvaluationResult(
            metrics=metrics,
            artifact_path=f"G:/artifacts/{candidate.name}.parquet",
            artifact_checksum="checksum",
        )

    service = FactorAcceptanceService(registry, evaluator, calibrations={})  # explicit development fallback
    pv = service.process(FactorCandidate("pv", "price_volume", "-pct_change(adjclose, 20)"))
    fundamental = service.process(FactorCandidate("fund", "fundamental", "cs_rank(balance__parent_equity / mv)"))
    weak = service.process(FactorCandidate("weak", "fundamental", "cs_rank(income__net_profit / mv)"))
    assert pv.record.status == fundamental.record.status == "accepted"
    assert weak.record.status == "rejected"
    assert "rank_ic" in weak.gate_failures


def test_temporary_annual_gate_requires_enough_finite_years() -> None:
    policy = AcceptancePolicy(annual_min_years_with_rank_ic=3, annual_min_matching_sign_years=2)

    three_years = _annual_metrics(0.05, {"2020": 0.04, "2021": 0.05, "2022": 0.03})
    passed, failures = policy.check(three_years)
    assert passed and failures == []

    two_years = _annual_metrics(0.05, {"2020": 0.04, "2021": 0.05})
    passed, failures = policy.check(two_years)
    assert not passed and failures == ["annual_rank_ic_years"]

    # NaN years count as absent, not as a sign match.
    nan_year = _annual_metrics(0.05, {"2020": 0.04, "2021": 0.05, "2022": float("nan")})
    passed, failures = policy.check(nan_year)
    assert not passed and failures == ["annual_rank_ic_years"]


def test_temporary_annual_gate_requires_matching_aggregate_sign(tmp_path) -> None:
    policy = AcceptancePolicy(annual_min_years_with_rank_ic=3, annual_min_matching_sign_years=2)

    aligned = _annual_metrics(-0.05, {"2020": -0.04, "2021": -0.05, "2022": 0.03, "2023": -0.02})
    passed, failures = policy.check(aligned)
    assert passed and failures == []

    misaligned = _annual_metrics(0.05, {"2020": -0.04, "2021": -0.05, "2022": 0.03, "2023": -0.02})
    passed, failures = policy.check(misaligned)
    assert not passed and failures == ["annual_rank_ic_sign_alignment"]

    zero_aggregate = _annual_metrics(0.0, {"2020": 0.04, "2021": 0.05, "2022": 0.03})
    passed, failures = policy.check(zero_aggregate)
    # the aggregate Rank_IC gate also fails, but no year can match a zero sign
    assert not passed and "annual_rank_ic_sign_alignment" in failures


def test_temporary_annual_gate_fails_closed_without_yearly_metrics(tmp_path) -> None:
    policy = AcceptancePolicy()

    legacy = {
        "Rank_IC": 0.05,
        "annualized_return": 0.08,
        "sharpe": 0.55,
        "max_drawdown": -0.16,
        "turnover": 0.2,
        "coverage": 0.99,
    }
    passed, failures = policy.check(legacy)
    assert not passed and failures == ["annual_metrics_by_year_missing"]


def test_base_adapter_uses_adjusted_prices_and_announcement_dates(tmp_path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    for field, values in {
        "adjopen": [10.0, 10.5],
        "adjclose": [10.4, 10.7],
        "adjhigh": [10.6, 10.9],
        "adjlow": [9.9, 10.3],
        "volume": [1000.0, 1200.0],
    }.items():
        pd.DataFrame(
            {"dt": dates, "symbol": ["000001.SZ", "000001.SZ"], "update_time": dates, "value": values}
        ).to_parquet(base / f"{field}.parquet")
    pd.DataFrame(
        {
            "dt": pd.to_datetime(["2025-01-03"]),
            "factor": ["net_profit"],
            "report": pd.to_datetime(["2024-12-31"]),
            "symbol": ["000001.SZ"],
            "update_time": pd.to_datetime(["2025-01-03"]),
            "value": [123.0],
        }
    ).to_parquet(base / "income.parquet")
    settings = SimpleNamespace(
        data_base_path=str(base),
        data_direct_field_files={},
        data_end_date="2025-01",
        data_financial_pattern="",
    )
    daily = build_daily_pv_from_base(settings)
    assert daily.loc[(pd.Timestamp("2025-01-02"), "000001.SZ"), "$close"] == 10.4
    assert (daily["$factor"] == 1.0).all()
    fundamental = build_fundamental_from_base(settings, daily.index.get_level_values("datetime").unique())
    assert fundamental is not None
    assert pd.isna(fundamental.loc[(pd.Timestamp("2025-01-02"), "000001.SZ"), "net_profit"])
    assert fundamental.loc[(pd.Timestamp("2025-01-03"), "000001.SZ"), "net_profit"] == 123.0
