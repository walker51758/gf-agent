"""Tests for the CSI All Share cache builder and the cache it writes.

Two kinds of check live here:

* the builder's field tables are pinned against the reader's own tables, so a
  rename in one place cannot silently produce a cache the other cannot read;
* the delivered cache, when it is present, is read back through the same
  readers the search uses -- ``PanelLoader`` for the panels, ``SearchDataCache``
  for the wide close, ``field_catalog`` for the offered vocabulary.

The tests that need the delivered cache skip themselves when it is absent, so
the file is useful on a machine that has never pulled from the vendor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    _FIELD_ALIASES as READER_FIELD_ALIASES,
    _PRICE_FIELDS as READER_PRICE_FIELDS,
    _VALUATION_FIELDS as READER_VALUATION_FIELDS,
    SearchDataCache,
)
from rdagent.scenarios.gf_quant.strategy.search.field_catalog import field_catalog
from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    FINANCIAL_FIELDS as READER_FINANCIAL_FIELDS,
    FINANCIAL_TABLES as READER_FINANCIAL_TABLES,
)
from scripts import build_csi_all_share_cache as builder

REPO_ROOT = Path(__file__).resolve().parents[3]
DELIVERED_CACHE = (
    REPO_ROOT / "git_ignore_folder" / "gf_quant" / "search_cache_csi_all_share_2020_2024"
)


def _delivered() -> Path:
    if not (DELIVERED_CACHE / "manifest.json").exists():
        pytest.skip("the CSI All Share cache has not been delivered on this machine")
    return DELIVERED_CACHE


# --- the builder and the readers must agree on the field vocabulary ----------


def test_price_field_table_matches_the_reader() -> None:
    assert builder.PRICE_FIELDS == READER_PRICE_FIELDS
    assert builder.VALUATION_FIELDS == READER_VALUATION_FIELDS
    assert builder.FIELD_ALIASES == READER_FIELD_ALIASES
    assert set(builder.FIELD_ALIASES.values()) == set(builder.DISK_PRICE_FIELDS)
    assert len(builder.DISK_PRICE_FIELDS) == 11


def test_financial_field_table_matches_the_reader() -> None:
    assert builder.FINANCIAL_TABLES == READER_FINANCIAL_TABLES
    assert builder.FINANCIAL_FIELDS == READER_FINANCIAL_FIELDS
    assert sum(len(fields) for fields in builder.FINANCIAL_FIELDS.values()) == 55


def test_indices_are_not_part_of_the_equity_panel() -> None:
    assert set(builder.BENCHMARK_INDICES).isdisjoint(set(builder.DISK_PRICE_FIELDS))
    assert len(builder.BENCHMARK_INDICES) == 9


# --- the pure helpers -------------------------------------------------------


def _membership() -> pd.DataFrame:
    rows = []
    for day in pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]):
        rows.append({"dt": day, "symbol": "000001.XSHE"})
        rows.append({"dt": day, "symbol": "000002.XSHE"})
    # a name that joins later and one that leaves
    for day in pd.to_datetime(["2020-01-06", "2020-01-07"]):
        rows.append({"dt": day, "symbol": "600000.XSHG"})
    for day in pd.to_datetime(["2020-01-02", "2020-01-03"]):
        rows.append({"dt": day, "symbol": "000003.XSHE"})
    return pd.DataFrame(rows).sort_values(["dt", "symbol"]).reset_index(drop=True)


def test_membership_facts_counts_from_one_frame() -> None:
    facts = builder.membership_facts(_membership())
    assert facts["union_size"] == 4
    assert facts["trading_days"] == 4
    assert facts["opening_size"] == 3
    assert facts["terminal_size"] == 3
    # 000003 left, 600000 joined: both differences are one name
    assert facts["departed_during_window"] == 1
    assert facts["joined_after_first_day"] == 1
    assert facts["terminal_minus_union"] == 0
    assert facts["non_shanghai_shenzhen_members"] == 0
    assert facts["exchange_suffix_counts"] == {"XSHE": 3, "XSHG": 1}


def test_membership_intervals_follow_the_daily_rows() -> None:
    # The calendar decides what counts as a break: a weekend or a long holiday
    # is not a break, a name that left the index is.
    calendar = pd.DatetimeIndex(
        pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    )
    intervals = builder.membership_intervals(_membership(), calendar)
    per_symbol = {row.symbol: (row.beg_date, row.end_date) for row in intervals.itertuples()}
    assert per_symbol["000001.XSHE"] == (
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-07"),
    )
    assert per_symbol["600000.XSHG"][0] == pd.Timestamp("2020-01-06")
    assert per_symbol["000003.XSHE"][1] == pd.Timestamp("2020-01-03")


def test_membership_intervals_split_on_a_trading_day_gap() -> None:
    # A name that skips a trading day in the middle of its membership is two
    # stretches, not one.
    membership = pd.DataFrame(
        [
            {"dt": pd.Timestamp("2020-01-02"), "symbol": "000001.XSHE"},
            {"dt": pd.Timestamp("2020-01-03"), "symbol": "000001.XSHE"},
            {"dt": pd.Timestamp("2020-01-07"), "symbol": "000001.XSHE"},
        ]
    )
    calendar = pd.DatetimeIndex(
        pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    )
    intervals = builder.membership_intervals(membership, calendar)
    assert len(intervals) == 2
    assert intervals.iloc[0]["end_date"] == pd.Timestamp("2020-01-03")
    assert intervals.iloc[1]["beg_date"] == pd.Timestamp("2020-01-07")


def test_overlapping_industry_intervals_are_found_and_trimmed() -> None:
    panel = pd.DataFrame(
        [
            {
                "symbol": "000001.XSHE",
                "beg_date": pd.Timestamp("2019-01-01"),
                "end_date": pd.Timestamp("2021-12-31"),
                "indus_code": "CI40",
                "level": builder.INDUSTRY_LEVEL,
            },
            {
                "symbol": "000001.XSHE",
                "beg_date": pd.Timestamp("2021-06-01"),
                "end_date": pd.Timestamp("2022-12-31"),
                "indus_code": "CI42",
                "level": builder.INDUSTRY_LEVEL,
            },
        ]
    )
    clashes = builder.find_overlaps(panel)
    assert len(clashes) == 1
    trimmed = builder._trim_overlaps(panel)
    assert builder.find_overlaps(trimmed) == []
    first = trimmed.sort_values("beg_date").iloc[0]
    assert first["end_date"] == pd.Timestamp("2021-05-31")


def test_parts_round_trip_into_one_worker_layout_field(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "dt": pd.to_datetime(["2020-01-02", "2020-01-03", "2021-01-04"]),
            "symbol": ["000001.XSHE", "000002.XSHE", "000001.XSHE"],
            "adjclose": [1.0, 2.0, 3.0],
        }
    )
    parts_dir = tmp_path / "parts"
    builder.write_parts(parts_dir, 0, frame)
    out = tmp_path / "adjclose.parquet"
    rows = builder.assemble_field([parts_dir / "part_0000.parquet"], out, value_column="adjclose")
    assert rows == 3
    written = pq.read_table(out)
    assert written.schema.names == ["dt", "symbol", "value"]
    assert str(written.schema.field("dt").type) == "timestamp[us]"
    frame_out = written.to_pandas()
    assert sorted(frame_out["value"].tolist()) == [1.0, 2.0, 3.0]


class _FakeFinancialVendor:
    """A vendor that answers the one call the financial pull makes.

    It behaves the way the vendor's own endpoint does: asked for "latest" it
    answers with the newest version of each report period, asked for "all" it
    answers with every version it holds.
    """

    def __init__(self, rows: pd.DataFrame) -> None:
        self.rows = rows
        self.calls: list[dict[str, object]] = []

    def get_pit_financials_ex(
        self,
        order_book_ids,
        fields,
        start_quarter,
        end_quarter,
        statements="latest",
        **kwargs,
    ) -> pd.DataFrame:
        self.calls.append({"fields": list(fields), "statements": statements})
        frame = self.rows.loc[self.rows["order_book_id"].isin(list(order_book_ids))]
        if statements == "latest":
            newest = frame.groupby(["order_book_id", "quarter"])["info_date"].transform("max")
            frame = frame.loc[frame["info_date"] == newest]
        return frame.set_index(["order_book_id", "quarter"])


def _financial_rows() -> pd.DataFrame:
    """Two symbols, two report periods, a first release and a revision each."""

    fields = sorted(set(builder.FINANCIAL_FIELDS["income"].values()))
    records: list[dict[str, object]] = []
    for symbol in ("000001.XSHE", "600000.XSHG"):
        for quarter, dates in (
            ("2019q3", ["2019-10-22", "2020-10-29"]),
            ("2019q4", ["2020-03-27", "2022-03-30"]),
        ):
            for index, date in enumerate(dates):
                record: dict[str, object] = {
                    "order_book_id": symbol,
                    "quarter": quarter,
                    "info_date": pd.Timestamp(date),
                }
                for name in fields:
                    record[name] = float(index + 1)
                records.append(record)
    return pd.DataFrame.from_records(records)


def test_the_pull_asks_the_vendor_for_the_version_it_was_told_to_keep() -> None:
    vendor = _FakeFinancialVendor(_financial_rows())
    builder.pull_financial_block(
        vendor,
        ["000001.XSHE"],
        "income",
        log=builder.BuildLog(None),
        version=builder.FINANCIAL_VERSION_FIRST,
    )
    assert vendor.calls[0]["statements"] == "all"

    vendor = _FakeFinancialVendor(_financial_rows())
    builder.pull_financial_block(
        vendor,
        ["000001.XSHE"],
        "income",
        log=builder.BuildLog(None),
        version=builder.FINANCIAL_VERSION_LATEST,
    )
    assert vendor.calls[0]["statements"] == "latest"


def _income_dates(version: str) -> pd.Series:
    vendor = _FakeFinancialVendor(_financial_rows())
    block = builder.pull_financial_block(
        vendor,
        ["000001.XSHE"],
        "income",
        log=builder.BuildLog(None),
        version=version,
    )
    cells = block.drop_duplicates(subset=["factor", "symbol", "report"])
    return cells.groupby(["symbol", "report"])["dt"].first()


def test_the_first_release_pull_keeps_the_earliest_date() -> None:
    dates = _income_dates(builder.FINANCIAL_VERSION_FIRST)
    assert dates[("000001.XSHE", pd.Timestamp("2019-09-30"))] == pd.Timestamp("2019-10-22")
    assert dates[("000001.XSHE", pd.Timestamp("2019-12-31"))] == pd.Timestamp("2020-03-27")


def test_the_default_pull_keeps_the_revision_date() -> None:
    dates = _income_dates(builder.FINANCIAL_VERSION_LATEST)
    assert dates[("000001.XSHE", pd.Timestamp("2019-09-30"))] == pd.Timestamp("2020-10-29")
    assert dates[("000001.XSHE", pd.Timestamp("2019-12-31"))] == pd.Timestamp("2022-03-30")


def test_either_version_keeps_one_row_per_period_and_factor() -> None:
    # The key structure the readers rely on is the same either way: only the
    # date on the row moves.
    for version in builder.FINANCIAL_VERSIONS:
        vendor = _FakeFinancialVendor(_financial_rows())
        block = builder.pull_financial_block(
            vendor,
            ["000001.XSHE"],
            "income",
            log=builder.BuildLog(None),
            version=version,
        )
        per_cell = block.groupby(["factor", "symbol", "report"]).size()
        assert int(per_cell.max()) == 1, version


def test_a_staged_financial_block_is_not_reused_across_versions(tmp_path: Path) -> None:
    # A block pulled for one version is not a block for the other, so the two
    # cannot share a place in the staging area: reusing it would hand back a
    # cache that claims one thing and holds the other.
    latest = builder.financial_part_path(
        tmp_path, "income", builder.FINANCIAL_VERSION_LATEST, 0
    )
    first = builder.financial_part_path(
        tmp_path, "income", builder.FINANCIAL_VERSION_FIRST, 0
    )
    assert latest != first
    assert latest.parent != first.parent

    builder.write_parts(
        latest.parent,
        0,
        pd.DataFrame(
            {
                "dt": pd.to_datetime(["2020-04-20"]),
                "symbol": ["000001.XSHE"],
                "revenue": [1.0],
            }
        ),
    )
    assert latest.exists()
    assert not first.exists()


def test_the_disclosure_facts_count_the_versions_a_cache_holds(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "dt": pd.to_datetime(["2020-04-20", "2021-04-20", "2021-04-20"]),
            "report": pd.to_datetime(["2019-12-31", "2019-12-31", "2020-12-31"]),
            "symbol": ["000001.XSHE", "000001.XSHE", "000001.XSHE"],
        }
    )
    for table in builder.FINANCIAL_TABLES:
        frame.to_parquet(tmp_path / f"{table}.parquet", index=False)

    facts = builder.financial_disclosure_facts(tmp_path)
    for table in builder.FINANCIAL_TABLES:
        entry = facts["tables"][table]
        assert entry["cells_symbol_report"] == 2, table
        assert entry["cells_with_more_than_one_announcement_date"] == 1, table
        # 2019-12-31 to 2020-04-20 is 111 days, and 2020 was a leap year.
        assert entry["lag_days_median"] == 111.0, table
    assert "first release" in facts["first_release_retained"]


# --- the delivered cache ----------------------------------------------------


def test_delivered_cache_has_every_expected_file() -> None:
    root = _delivered()
    for name in builder.DISK_PRICE_FIELDS:
        assert (root / f"{name}.parquet").exists(), name
    assert (root / f"{builder.RAW_CLOSE_FIELD}.parquet").exists()
    for table in builder.FINANCIAL_TABLES:
        assert (root / f"{table}.parquet").exists(), table
    for name in (
        builder.CALENDAR_FILE,
        builder.INDUSTRY_FILE,
        builder.MEMBERSHIP_DAILY_FILE,
        builder.MEMBERSHIP_INTERVALS_FILE,
        builder.INDICES_DAILY_FILE,
        builder.INDEX_CLOSE_FILE,
        builder.READER_MANIFEST,
        builder.BUILD_MANIFEST,
    ):
        assert (root / name).exists(), name


def test_delivered_cache_fits_the_size_budget() -> None:
    root = _delivered()
    total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    assert total < 1_000_000_000


def test_delivered_cache_is_read_by_the_search_cache_reader() -> None:
    root = _delivered()
    cache = SearchDataCache(root)
    close = cache.close_wide()
    assert not close.empty
    assert close.index.min() == pd.Timestamp("2020-01-02")
    assert close.index.max() == pd.Timestamp("2024-12-31")
    assert close.shape[1] == len(cache.symbols)
    assert not cache.returns().empty


def test_delivered_cache_offers_the_expected_field_vocabulary() -> None:
    root = _delivered()
    catalog = field_catalog(root)
    payload = catalog.as_payload()
    for name in builder.DISK_PRICE_FIELDS:
        assert name in payload["direct_fields"], name
    assert payload["industry_field"] == "industry"
    for table, count in (("balance", 25), ("income", 19), ("cashflow", 11)):
        assert len(payload["financial_by_table"][table]) == count


def test_delivered_cache_panels_load_through_the_worker_loader() -> None:
    root = _delivered()
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import gf_quant_remote_worker as worker

    loader = worker.PanelLoader(root, "2021-01-01", "2021-12-31")
    for name in ("adjclose", "close", "volume", "amount", "mv"):
        panel = loader.load(name)
        assert not panel.empty, name
    industry = loader.load("industry")
    assert not industry.empty
    financials = loader.load("balance__total_assets")
    assert not financials.empty


def test_delivered_membership_is_daily_and_matches_the_manifest() -> None:
    root = _delivered()
    manifest = json.loads((root / builder.BUILD_MANIFEST).read_text(encoding="utf-8"))
    membership = pd.read_parquet(root / builder.MEMBERSHIP_DAILY_FILE)
    facts = manifest["membership"]
    assert membership["dt"].nunique() == facts["trading_days"]
    assert membership["symbol"].nunique() == facts["union_size"]
    assert len(membership) == facts["rows"]
    # the terminal set is a subset of the union, never a separate snapshot
    terminal = set(membership.loc[membership["dt"] == membership["dt"].max(), "symbol"])
    assert len(terminal) == facts["terminal_size"]
    assert terminal <= set(membership["symbol"])


def test_delivered_equity_panels_contain_no_index() -> None:
    root = _delivered()
    for name in builder.DISK_PRICE_FIELDS:
        table = pq.read_table(root / f"{name}.parquet", columns=["symbol"])
        symbols = set(table.column("symbol").to_pylist())
        assert symbols.isdisjoint(set(builder.BENCHMARK_INDICES)), name


def test_delivered_cache_carries_the_coverage_report_the_reader_reads() -> None:
    root = _delivered()
    path = root / builder.COVERAGE_REPORT_FILE
    assert path.exists(), "the run report cannot read a cache without it"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    # The reader reprints this list; anything else is a measurement it ignores.
    assert isinstance(payload.get("shortfall"), list)
    assert payload.get("threshold") == builder.COVERAGE_THRESHOLD


def test_the_shortfall_list_is_exactly_the_fields_below_the_threshold() -> None:
    root = _delivered()
    payload = json.loads((root / builder.COVERAGE_REPORT_FILE).read_text(encoding="utf-8"))
    threshold = payload["threshold"]
    listed = set(payload["shortfall"])

    measured: dict[str, float] = {}
    for name, entry in payload["price_fields"].items():
        measured[f"price:{name}"] = float(entry["missing_rate"])
    for table, fields in payload["financial_fields"].items():
        for name, entry in fields.items():
            measured[f"{table}:{name}"] = float(entry["missing_rate"])

    expected = {
        key
        for key, rate in measured.items()
        if rate > 1.0 - threshold
    }
    assert expected, "a cache this size must have some sparse field"
    # Every field that falls short is named, and nothing else is.
    assert expected <= {item.split(" missing=")[0] for item in listed}
    assert {item.split(" missing=")[0] for item in listed} <= set(measured)


def test_the_coverage_report_states_its_denominators() -> None:
    root = _delivered()
    payload = json.loads((root / builder.COVERAGE_REPORT_FILE).read_text(encoding="utf-8"))
    denominators = payload["denominators"]
    assert denominators["trading_days"] > 0
    assert denominators["report_periods"] > 0
    assert denominators["symbols"] > 0
    # Every field carries the denominator it was measured against.
    for entry in payload["price_fields"].values():
        assert entry["denominator"]
        assert entry["expected_rows"] > 0
        assert 0.0 <= entry["universe_grid_coverage"] <= 1.0
    for fields in payload["financial_fields"].values():
        for entry in fields.values():
            assert entry["denominator"]
            assert entry["expected_rows"] > 0
            assert 0.0 <= entry["universe_grid_coverage"] <= 1.0


def test_the_run_report_reads_the_shortfall_without_a_reason() -> None:
    root = _delivered()
    from rdagent.scenarios.gf_quant.strategy.search.report import _data_coverage

    section = _data_coverage(root)
    assert section["reason"] is None
    assert section["threshold"] == builder.COVERAGE_THRESHOLD
    assert isinstance(section["shortfall"], list) and section["shortfall"]


def _finished_cache_fingerprint(root: Path) -> dict[str, tuple[int, int]]:
    """Every file's size and write time, so "nothing was touched" is checkable."""

    return {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.iterdir())
        if path.is_file()
    }


def test_a_build_refuses_a_finished_cache_and_leaves_it_alone() -> None:
    root = _delivered()
    before = _finished_cache_fingerprint(root)

    state = builder.completed_output_state(root)
    assert state["complete"] is True, "the delivered cache must read as finished"

    with pytest.raises(RuntimeError) as error:
        builder.refuse_to_overwrite(root)
    assert "refusing to write" in str(error.value)

    # The refusal is the whole of what happened: no file moved, no file was
    # rewritten, and the manifests are the ones that were there.
    assert _finished_cache_fingerprint(root) == before


def test_the_refusal_comes_before_the_vendor_is_touched(tmp_path: Path) -> None:
    # This environment has no rqdatac, so a build that reached the vendor
    # would fail on the import instead of on the refusal.  The refusal is
    # therefore what stops it, and it costs no vendor request.
    root = _delivered()
    before = _finished_cache_fingerprint(root)
    args = argparse.Namespace(
        out=root,
        stage=tmp_path / "stage",
        block_size=300,
        limit_symbols=0,
        verify_only=False,
        coverage_only=False,
        coverage_report=False,
        relocate=False,
        api_calls=0,
        started_at="",
        financial_version=builder.FINANCIAL_VERSION_LATEST,
    )
    with pytest.raises(RuntimeError) as error:
        builder.build(args)
    assert "refusing to write" in str(error.value)
    assert _finished_cache_fingerprint(root) == before


def test_a_new_or_unfinished_destination_is_allowed(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh"
    assert builder.completed_output_state(fresh)["complete"] is False
    builder.refuse_to_overwrite(fresh)  # does not raise

    # A directory holding the remains of an interrupted write is not a
    # finished cache, so a rebuild is allowed to repair it.
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    (interrupted / "manifest.json").write_text("{}", encoding="utf-8")
    assert builder.completed_output_state(interrupted)["complete"] is False
    builder.refuse_to_overwrite(interrupted)  # does not raise

    # The case an interrupted rebuild leaves behind: the manifests of the
    # earlier run are still there, but a field file was cut short, so the
    # byte census no longer matches.  That is not a finished cache, and the
    # way forward is a fresh destination beside the staged parts.
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    (damaged / "manifest.json").write_text("{}", encoding="utf-8")
    (damaged / "adjclose.parquet").write_bytes(b"truncated")
    builder.write_build_manifest(
        damaged,
        {"dataset": {"symbol_count": 2, "total_bytes": 0, "file_count": 0}, "files": {}, "coverage": {}, "provenance": {}},
    )
    assert builder.completed_output_state(damaged)["complete"] is True
    (damaged / "adjclose.parquet").write_bytes(b"truncated again")
    state = builder.completed_output_state(damaged)
    assert state["complete"] is False
    assert "census" in (state["reason"] or "")
    builder.refuse_to_overwrite(damaged)  # does not raise


def test_the_maintenance_modes_stay_usable_on_a_finished_cache() -> None:
    root = _delivered()
    args = argparse.Namespace(
        out=root,
        stage=root.parent / "no-such-stage",
        block_size=300,
        limit_symbols=0,
        verify_only=True,
        coverage_only=False,
        coverage_report=False,
        relocate=False,
        api_calls=0,
        started_at="",
        financial_version=builder.FINANCIAL_VERSION_LATEST,
    )
    before = _finished_cache_fingerprint(root)
    assert builder.verify(args) == 0
    assert _finished_cache_fingerprint(root) == before


def test_the_manifest_names_the_denominator_of_the_missing_rate() -> None:
    root = _delivered()
    manifest = json.loads((root / builder.BUILD_MANIFEST).read_text(encoding="utf-8"))
    for name, entry in manifest["coverage"]["price_fields"].items():
        assert entry["missing_rate_denominator"] == "rows", name
        assert entry["missing_rate_definition"], name
        assert entry["missing_rows"] >= 0, name
        assert entry["expected_rows"] != entry["rows"], name
        assert "not the denominator of missing_rate" in entry["expected_rows_meaning"], name


def test_the_manifest_carries_the_financial_disclosure_measurement() -> None:
    root = _delivered()
    manifest = json.loads((root / builder.BUILD_MANIFEST).read_text(encoding="utf-8"))
    disclosure = manifest["financial_disclosure"]
    for table in builder.FINANCIAL_TABLES:
        entry = disclosure["tables"][table]
        assert entry["cells_symbol_report"] > 0, table
        # One version per report period, so the first release is not in the
        # cache: what is there is the version the vendor had last.
        assert entry["cells_with_more_than_one_announcement_date"] == 0, table
        # The gap between the report period and the date on the row is the
        # look-ahead a reader has to know about.
        assert entry["lag_days_median"] > 0, table
        assert entry["lag_days_max"] >= entry["lag_days_median"], table
    assert "latest" in disclosure["version_pulled"]

    definition = manifest["definitions"]["financial dt/report"]
    assert "revision" in definition
    assert "first release" in definition


def test_the_membership_key_says_what_it_counts() -> None:
    root = _delivered()
    manifest = json.loads((root / builder.BUILD_MANIFEST).read_text(encoding="utf-8"))
    membership = manifest["membership"]
    # The old label claimed the names were members only on the first day,
    # which is not what the count holds.
    assert "present_on_first_day_only" not in membership
    assert "in_opening_absent_from_terminal" in membership
    assert membership["definitions"]["in_opening_absent_from_terminal"]


def test_the_two_manifests_agree_on_the_vendor_requests() -> None:
    root = _delivered()
    reader = json.loads((root / builder.READER_MANIFEST).read_text(encoding="utf-8"))
    manifest = json.loads((root / builder.BUILD_MANIFEST).read_text(encoding="utf-8"))
    assert reader["api_calls"] == manifest["dataset"]["api_calls"]
    assert manifest["provenance"]["api_calls_basis"]


def test_delivered_manifest_census_matches_the_files_on_disk() -> None:
    root = _delivered()
    manifest = json.loads((root / builder.BUILD_MANIFEST).read_text(encoding="utf-8"))
    on_disk = {
        str(path.relative_to(root)): path.stat().st_size
        for path in root.rglob("*")
        if path.is_file()
    }
    assert manifest["files"] == on_disk
    assert manifest["dataset"]["total_bytes"] == sum(on_disk.values())
