"""Tests for the financial and industry half of the search cache.

The pull is exercised against a stub ``rqdatac`` module: the vendor connection is
not available in CI, and what is being pinned here is the *layout* the worker's
``PanelLoader`` reads -- file names, column names, the DSL's field vocabulary and
the interval convention -- rather than the vendor's numbers.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.factor_eval import verify_cache_layout
from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    FINANCIAL_FIELDS,
    FINANCIAL_TABLES,
    INDUSTRY_FILE,
    INDUSTRY_LEVEL,
    update_fundamentals,
)

SYMBOLS = ("000001.XSHE", "600000.XSHG")
QUARTERS = ("2022q1", "2022q2")
INDUSTRY_START, INDUSTRY_END = "2020-01-01", "2024-12-31"


class _StubRqdatac:
    """The three endpoints the fundamental pull uses, with fixed content."""

    def __init__(self) -> None:
        self.init_calls = 0
        self.change_calls: list[str] = []

    def init(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        self.init_calls += 1

    def get_pit_financials_ex(
        self,
        order_book_ids,  # noqa: ANN001
        fields,  # noqa: ANN001
        start_quarter,  # noqa: ANN001
        end_quarter,  # noqa: ANN001
        **kwargs,  # noqa: ANN003
    ) -> pd.DataFrame:
        rows = []
        for symbol in order_book_ids:
            for quarter in QUARTERS:
                row = {"order_book_id": symbol, "quarter": quarter, "info_date": "2022-08-31"}
                for field in fields:
                    row[field] = float(len(field)) + 1.0
                rows.append(row)
        return pd.DataFrame(rows).set_index(["order_book_id", "quarter"])

    def get_industry_mapping(self, source: str = "citics_2019", **kwargs) -> pd.DataFrame:  # noqa: ANN003
        return pd.DataFrame(
            {
                "first_industry_code": ["40", "40", "60"],
                "first_industry_name": ["银行", "银行", "房地产"],
                "second_industry_code": ["4010", "4020", "6010"],
                "second_industry_name": ["国有银行", "股份制银行", "房地产开发"],
                "third_industry_code": ["401010", "402010", "601010"],
                "third_industry_name": ["国有银行", "股份制银行", "房地产开发"],
            }
        )

    def get_industry_change(self, industry: str, source: str = "citics_2019", level: int = 1, **kwargs) -> pd.DataFrame:  # noqa: ANN003
        self.change_calls.append(str(industry))
        if str(industry) == "40":
            # The second interval starts on the first one's cancel date: the
            # vendor's convention is [start_date, cancel_date).
            return pd.DataFrame(
                {
                    "start_date": pd.to_datetime(["2019-12-02", "2024-04-01"]),
                    "cancel_date": pd.to_datetime(["2024-04-01", "2200-12-31"]),
                },
                index=pd.Index(["000001.XSHE", "000001.XSHE"], name="order_book_id"),
            )
        return pd.DataFrame(
            {"start_date": pd.to_datetime(["2019-12-02"]), "cancel_date": pd.to_datetime(["2200-12-31"])},
            index=pd.Index(["600000.XSHG"], name="order_book_id"),
        )


@pytest.fixture()
def stub_rqdatac(monkeypatch: pytest.MonkeyPatch) -> _StubRqdatac:
    stub = _StubRqdatac()
    monkeypatch.setitem(
        sys.modules,
        "rqdatac",
        types.SimpleNamespace(
            init=stub.init,
            get_pit_financials_ex=stub.get_pit_financials_ex,
            get_industry_mapping=stub.get_industry_mapping,
            get_industry_change=stub.get_industry_change,
        ),
    )
    return stub


def _pull(tmp_path: Path) -> None:
    update_fundamentals(
        tmp_path,
        symbols=SYMBOLS,
        start_quarter="2022q1",
        end_quarter="2022q2",
        industry_start=INDUSTRY_START,
        industry_end=INDUSTRY_END,
    )


def test_the_dsl_financial_names_all_map_to_a_rqdatac_field() -> None:
    """Every ``table__name`` the prompt uses must be in the mapping table."""

    from rdagent.scenarios.gf_quant.mining import FUNDAMENTAL_FIELDS

    mapped = {f"{table}__{name}" for table, names in FINANCIAL_FIELDS.items() for name in names}
    prompted = {name for name in FUNDAMENTAL_FIELDS if "__" in name}
    assert prompted, "the fundamental prompt no longer names any financial field"
    assert prompted <= mapped, f"prompt fields with no source: {sorted(prompted - mapped)}"
    assert set(FINANCIAL_FIELDS) == set(FINANCIAL_TABLES)


def test_update_fundamentals_writes_the_layout_the_worker_loads(
    tmp_path: Path, stub_rqdatac: _StubRqdatac
) -> None:
    manifest = update_fundamentals(
        tmp_path,
        symbols=SYMBOLS,
        start_quarter="2022q1",
        end_quarter="2022q2",
        industry_start=INDUSTRY_START,
        industry_end=INDUSTRY_END,
    )

    for table in FINANCIAL_TABLES:
        frame = pd.read_parquet(tmp_path / f"{table}.parquet")
        assert {"dt", "report", "symbol", "factor", "value"} <= set(frame.columns)
        assert set(frame["factor"]) == set(FINANCIAL_FIELDS[table])
        assert set(frame["symbol"]) == set(SYMBOLS)
        # The announcement date is stored as ``dt`` and the accounting period as
        # ``report``; the quarterly operators align on the latter.
        assert (pd.to_datetime(frame["dt"]) >= pd.to_datetime(frame["report"])).all()
        assert set(pd.to_datetime(frame["report"]).dt.strftime("%Y-%m")) == {"2022-03", "2022-06"}

    industry = pd.read_parquet(tmp_path / INDUSTRY_FILE)
    assert list(industry.columns) == ["symbol", "beg_date", "end_date", "indus_code", "level"]
    assert set(industry["level"]) == {INDUSTRY_LEVEL}
    assert industry["indus_code"].str.startswith("CI").all()

    payload = manifest.as_payload()
    assert payload["symbol_count"] == len(SYMBOLS)
    assert payload["industry_group_count"] == 2
    assert payload["api_calls"] == len(FINANCIAL_TABLES) + len(stub_rqdatac.change_calls)


def test_the_industry_interval_ends_the_day_before_its_cancel_date(
    tmp_path: Path, stub_rqdatac: _StubRqdatac
) -> None:
    """``cancel_date`` is exclusive; the loader's ``end_date`` is inclusive.

    Reading the vendor's cancel date as inclusive puts the boundary day in two
    level-1 groups, which is exactly what ``PanelLoader._load_industry`` rejects.
    """

    _pull(tmp_path)
    industry = pd.read_parquet(tmp_path / INDUSTRY_FILE)
    bank = industry[industry["symbol"] == "000001.XSHE"].sort_values("beg_date").reset_index(drop=True)
    assert len(bank) == 2
    assert bank.loc[0, "beg_date"] == pd.Timestamp("2019-12-02")
    assert bank.loc[0, "end_date"] == pd.Timestamp("2024-03-31")
    assert bank.loc[1, "beg_date"] == pd.Timestamp("2024-04-01")

    for symbol, group in industry.sort_values(["symbol", "beg_date"]).groupby("symbol"):
        group = group.reset_index(drop=True)
        for index in range(1, len(group)):
            assert group.loc[index, "beg_date"] > group.loc[index - 1, "end_date"], symbol


def test_synthetic_cache_carries_every_price_field_the_dsl_is_prompted_with(tmp_path: Path) -> None:
    """A prompted field the cache cannot serve becomes a missing-file error."""

    from rdagent.scenarios.gf_quant.mining import PRICE_VOLUME_FIELDS

    cache = synthetic_cache(tmp_path, symbols=SYMBOLS, dates=pd.bdate_range("2022-01-03", "2023-12-29"), seed=5)
    for name in ("calendar", *PRICE_VOLUME_FIELDS):
        assert (cache.root / f"{name}.parquet").exists(), f"cache dump is missing {name}.parquet"
    panel = pd.read_parquet(cache.root / "adjhigh.parquet")
    assert set(panel.columns) == {"dt", "symbol", "value"}


def test_verify_cache_layout_reports_prompted_fields_it_cannot_serve(tmp_path: Path) -> None:
    """Missing prompt vocabulary is reported rather than raised: the run is still valid."""

    pd.DataFrame({"trade_dt": pd.to_datetime(["2023-01-03"])}).to_parquet(tmp_path / "calendar.parquet")
    pd.DataFrame({"dt": pd.to_datetime(["2023-01-03"]), "symbol": ["S000.XSHE"], "value": [1.0]}).to_parquet(
        tmp_path / "adjclose.parquet"
    )
    layout = verify_cache_layout(tmp_path)
    assert layout["present"] == {"calendar.parquet": True, "adjclose.parquet": True}
    assert layout["prompted_fields"] > 0
    assert "balance__total_assets" in layout["missing_prompted"]
    assert "mv" in layout["missing_prompted"]

    (tmp_path / "mv.parquet").write_bytes(b"")
    layout = verify_cache_layout(tmp_path)
    assert "mv" not in layout["missing_prompted"]


def test_verify_cache_layout_still_refuses_a_cache_without_a_calendar(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="re-pull"):
        verify_cache_layout(tmp_path)
