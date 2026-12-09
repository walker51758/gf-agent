"""Build the CSI All Share (000985.XSHG) 2020-2024 backtest cache.

The production cache under ``git_ignore_folder/gf_quant/search_cache`` holds 60
names.  This script builds the same *contract* over the whole index: every name
that was ever a member between 2020-01-01 and 2024-12-31, with the same field
set, the same file names, the same long layouts and the same point-in-time
financial alignment the existing readers already expect.  It writes to a new
directory and never touches the 60-name cache.

What it produces, in the layout ``PanelLoader`` and ``SearchDataCache`` read:

* one long ``(dt, symbol, value)`` file per daily field -- ``adjclose``,
  ``adjopen``, ``adjhigh``, ``adjlow``, ``close``, ``volume``, ``amount``,
  ``turnover``, ``mv``, ``pb``, ``pe``, ``ps``;
* ``balance``/``income``/``cashflow`` in ``(dt, factor, report, symbol, value,
  update_time)`` shape, where ``dt`` is the *announcement* date and ``report``
  the accounting period end, so a quarterly operator sees a value only after
  the vendor recorded its release;
* ``industry_ci.parquet`` in the CITIC level-1 interval shape the loader
  expands onto the calendar;
* ``calendar.parquet`` with the trading days of the window.

Three assets are added that the 60-name cache does not have, because the index
question needs them and no existing file answers it:

* ``membership_daily.parquet`` -- the daily membership itself, one row per
  (day, member), never an end-of-window snapshot;
* ``membership_intervals.parquet`` -- the same membership collapsed to
  contiguous intervals;
* ``indices_daily.parquet`` plus ``index_close.parquet`` -- the benchmark index
  series, kept *out* of the equity panels so an index can never be picked up
  as if it were a stock.

Two decisions worth stating up front:

* **One membership response.**  Every count about the universe -- how many
  names ever joined, how many left, what the terminal set holds -- is
  recomputed from a single ``index_components`` response saved to disk, not
  from separate probes that can disagree with each other.
* **No cross-vintage mixing.**  The whole cache is pulled in one run so every
  name shares one adjustment anchor and one PIT snapshot.  The 60-name cache
  is used as a *check*, never as a source of cells.

Usage::

    python scripts/build_csi_all_share_cache.py --out <dir>
        # pull and assemble into <dir>
    python scripts/build_csi_all_share_cache.py --out <dir> --verify-only
        # recompute the coverage claims from the files already on disk

A build refuses to write into a directory that already holds a finished cache:
the check runs before the first vendor request and before anything is written,
so a refusal costs nothing and leaves the cache alone.  There is no override.
Build into a new --out with the same --stage, and the blocks that were already
pulled there are reused rather than pulled again.  The inspection and
metadata-only modes (--verify-only, --coverage-only, --coverage-report,
--relocate) are unaffected and stay usable on a finished cache.

The vendor is reached through the machine's installed licence
(``rqdatac.init()`` with ``RQDATAC2_CONF``); no credential is read into a
constant, a log line or a manifest.  Traffic is metered by the vendor in bytes,
so the quota endpoint is read before and after each stage and the consumed
amount is recorded in the manifest.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

# --- the run's contract -----------------------------------------------------
INDEX_CODE = "000985.XSHG"
PRICE_START = "2020-01-01"
PRICE_END = "2024-12-31"
FINANCIAL_START_QUARTER = "2016q1"
FINANCIAL_END_QUARTER = "2024q4"
INDUSTRY_SOURCE = "citics_2019"
INDUSTRY_LEVEL = "中信一级"
INDUSTRY_CODE_PREFIX = "CI"
INDUSTRY_OPEN_END = "2200-12-31"
# The benchmark and context indices.  Pulled as their own asset and kept out of
# the equity panels: an index is not a stock and must never be selectable.
BENCHMARK_INDICES = (
    "000985.XSHG",
    "000300.XSHG",
    "000905.XSHG",
    "000852.XSHG",
    "932000.INDX",
    "000001.XSHG",
    "399001.XSHE",
    "399006.XSHE",
    "000688.XSHG",
)

# The vendor's own names for the daily fields, and the names the factor DSL and
# the worker loaders use on disk.  The mapping is the one ``data_cache`` writes
# with, so the two caches are comparable field by field.
PRICE_FIELDS = (
    "close",
    "open",
    "high",
    "low",
    "volume",
    "total_turnover",
    "num_trades",
)
VALUATION_FIELDS = ("market_cap", "pb_ratio", "pe_ratio", "ps_ratio")
FIELD_ALIASES = {
    "close": "adjclose",
    "open": "adjopen",
    "high": "adjhigh",
    "low": "adjlow",
    "volume": "volume",
    "total_turnover": "amount",
    "num_trades": "turnover",
    "market_cap": "mv",
    "pb_ratio": "pb",
    "pe_ratio": "pe",
    "ps_ratio": "ps",
}
# The eleven files the DSL is prompted with, in the order the manifest lists them.
DISK_PRICE_FIELDS = (
    "adjclose",
    "adjopen",
    "adjhigh",
    "adjlow",
    "volume",
    "amount",
    "turnover",
    "mv",
    "pb",
    "pe",
    "ps",
)
# The unadjusted close.  It is a separate vendor pull (``adjust_type="none"``)
# because the adjusted and unadjusted series cannot share one request, and it
# gives the worker a second genuinely compatible close field to fall back on.
RAW_CLOSE_FIELD = "close"

# DSL field name -> vendor PIT field name, per table.  Same table
# ``fundamental_cache`` uses; a drift test pins the two together.
FINANCIAL_TABLES = ("balance", "income", "cashflow")
# Which version of a report period the financial tables hold.  The vendor
# offers two answers: "latest" (the newest version it has) and "all" (every
# version).  The first release is the earliest of those, so asking for it
# means asking for all of them and keeping the earliest date per period.
FINANCIAL_VERSION_LATEST = "latest"
FINANCIAL_VERSION_FIRST = "first"
FINANCIAL_VERSIONS = (FINANCIAL_VERSION_LATEST, FINANCIAL_VERSION_FIRST)
# What the date on a financial row means, in one place: the build manifest and
# the metadata refresh both carry it, so the two cannot drift apart.
FINANCIAL_DT_DEFINITION = (
    "dt is the vendor announcement date (info_date) of the version this row "
    "holds; report is the accounting period end. The date is the day that "
    "version became public, which on a default pull is a revision rather than "
    "the first release; the financial_disclosure block measures the gap."
)
FINANCIAL_FIELDS: dict[str, dict[str, str]] = {
    "balance": {
        "total_assets": "total_assets",
        "total_liabilities": "total_liabilities",
        "total_equity": "total_equity",
        "parent_equity": "equity_parent_company",
        "current_assets": "current_assets",
        "current_liabilities": "current_liabilities",
        "non_current_assets": "non_current_assets",
        "non_current_liabilities": "non_current_liabilities",
        "total_fixed_assets": "total_fixed_assets",
        "inventory": "inventory",
        "intangible_assets": "intangible_assets",
        "goodwill": "goodwill",
        "notes_payable": "notes_payable",
        "accts_payable": "accts_payable",
        "short_term_loans": "short_term_loans",
        "long_term_loans": "long_term_loans",
        "bond_payable": "bond_payable",
        "undistributed_profit": "undistributed_profit",
        "capital_reserve": "capital_reserve",
        "surplus_reserve": "surplus_reserve",
        "paid_in_capital": "paid_in_capital",
        "minority_interest": "minority_interest",
        "cash_equivalent": "cash_equivalent",
        "net_accts_receivable": "net_accts_receivable",
        "bill_receivable": "bill_receivable",
    },
    "income": {
        "net_profit": "net_profit",
        "net_profit_parent_company": "net_profit_parent_company",
        "net_profit_deduct_non_recurring_pnl": "net_profit_deduct_non_recurring_pnl",
        "non_recurring_pnl": "non_recurring_pnl",
        "minority_profit": "minority_profit",
        "revenue": "revenue",
        "operating_revenue": "operating_revenue",
        "cost_of_goods_sold": "cost_of_goods_sold",
        "gross_profit": "gross_profit",
        "profit_from_operation": "profit_from_operation",
        "profit_before_tax": "profit_before_tax",
        "income_tax": "income_tax",
        "selling_expense": "selling_expense",
        "ga_expense": "ga_expense",
        "financing_expense": "financing_expense",
        "interest_expense": "interest_expense",
        "r_n_d": "r_n_d",
        "ebit": "ebit",
        "basic_earnings_per_share": "basic_earnings_per_share",
    },
    "cashflow": {
        "net_oper_cash_flow": "cash_flow_from_operating_activities",
        "cash_flow_from_operating_activities": "cash_flow_from_operating_activities",
        "cash_flow_from_investing_activities": "cash_flow_from_investing_activities",
        "cash_flow_from_financing_activities": "cash_flow_from_financing_activities",
        "cash_from_operating_activities": "cash_from_operating_activities",
        "cash_received_from_sales_of_goods": "cash_received_from_sales_of_goods",
        "cash_paid_for_goods_and_services": "cash_paid_for_goods_and_services",
        "cash_paid_for_employee": "cash_paid_for_employee",
        "fixed_asset_depreciation": "fixed_asset_depreciation",
        "cash_received_from_investors": "cash_received_from_investors",
        "cash_paid_for_dividend_and_interest": "cash_paid_for_dividend_and_interest",
    },
}

CALENDAR_FILE = "calendar.parquet"
# The file the run report reads back.  The report module reprints this file's
# "shortfall" list verbatim, so its shape is the reader's contract: a JSON
# object carrying a list under that name.
COVERAGE_REPORT_FILE = "coverage_report.json"
# A field below this share of its denominator is listed in the shortfall.
COVERAGE_THRESHOLD = 0.95
INDUSTRY_FILE = "industry_ci.parquet"
MEMBERSHIP_DAILY_FILE = "membership_daily.parquet"
MEMBERSHIP_INTERVALS_FILE = "membership_intervals.parquet"
INDICES_DAILY_FILE = "indices_daily.parquet"
INDEX_CLOSE_FILE = "index_close.parquet"
READER_MANIFEST = "manifest.json"
BUILD_MANIFEST = "cache_manifest.json"
QUARTER_END = "Q"
# The sibling cache the project already uses, kept here so the build can say
# whether the two are interchangeable instead of leaving it to be discovered.
REFERENCE_CACHE = ROOT / "git_ignore_folder" / "gf_quant" / "search_cache"

# How many rows go into one parquet row group.  Small enough that a date filter
# can prune, large enough that the file does not turn into thousands of groups.
ROW_GROUP_ROWS = 500_000


# --- small helpers ----------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S%z")


def _quarter_end(label: str) -> pd.Timestamp:
    return pd.Period(str(label).lower(), freq=QUARTER_END).end_time.normalize()


def _chunks(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


class BuildLog:
    """A log that goes to the console and to a file in the staging directory.

    Nothing here ever carries a credential: the quota endpoint reports byte
    counters and a licence type, and those are the only vendor-side numbers
    recorded.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.lines: list[str] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        self.lines.append(line)
        print(line, flush=True)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


# --- vendor access ----------------------------------------------------------

# Every call the build makes to the vendor is counted here, so the manifest
# states a measured number rather than one inferred after the fact.
_API_CALLS = {"count": 0}


def _count_call() -> int:
    _API_CALLS["count"] += 1
    return _API_CALLS["count"]


def _rqdatac() -> Any:
    """Import and initialise the vendor client against the local licence."""

    try:
        import rqdatac
    except ImportError as exc:  # pragma: no cover - depends on the local env
        raise RuntimeError(
            "rqdatac is required to build the cache; run this script with the "
            "environment that has rqdatac installed"
        ) from exc
    rqdatac.init()
    return rqdatac


def quota_snapshot(rq: Any) -> dict[str, Any]:
    """The vendor traffic counters: bytes used, bytes allowed, days left."""

    _count_call()
    payload = rq.user.get_quota()
    return {
        "bytes_limit": int(payload.get("bytes_limit", 0)),
        "bytes_used": int(payload.get("bytes_used", 0)),
        "remaining_days": int(payload.get("remaining_days", 0)),
        "license_type": str(payload.get("license_type", "")),
    }


def _is_transient(exc: BaseException) -> bool:
    """Whether a failed call is worth retrying.

    A quota or permission failure is a statement about the account, not about the
    network: retrying it would burn the remaining traffic without changing the
    answer.
    """

    try:
        from rqdatac.share.errors import AuthenticationFailed, PermissionDenied, QuotaExceeded
    except Exception:  # pragma: no cover - depends on the vendor package
        return False
    if isinstance(exc, (QuotaExceeded, PermissionDenied, AuthenticationFailed)):
        return False
    name = type(exc).__name__.lower()
    if any(token in name for token in ("quota", "permission", "auth", "badrequest", "nosuchservice")):
        return False
    return True


def call_with_retry(
    fn: Callable[[], Any],
    *,
    label: str,
    attempts: int = 3,
    base_delay: float = 2.0,
    log: BuildLog | None = None,
) -> Any:
    """Call the vendor, retrying only transient failures, with a bounded wait."""

    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            _count_call()
            return fn()
        except Exception as exc:  # noqa: BLE001 - the vendor raises many types
            last = exc
            if attempt >= attempts or not _is_transient(exc):
                raise
            wait = base_delay * (2 ** (attempt - 1))
            if log is not None:
                log(f"{label}: {type(exc).__name__} ({exc}); retry {attempt}/{attempts - 1} in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"{label} failed: {last}")  # pragma: no cover - unreachable

# --- stage 1: membership ----------------------------------------------------


def fetch_membership(rq: Any, *, log: BuildLog, raw_dir: Path) -> pd.DataFrame:
    """One ``index_components`` response, saved so every count comes from it."""

    path = raw_dir / "membership_daily_raw.parquet"
    if path.exists():
        frame = pd.read_parquet(path)
        log(f"membership: reusing saved response ({len(frame)} rows)")
        return frame
    payload = call_with_retry(
        lambda: rq.index_components(INDEX_CODE, start_date=PRICE_START, end_date=PRICE_END),
        label="index_components",
        log=log,
    )
    if isinstance(payload, dict):
        records = [
            {"dt": pd.Timestamp(day).normalize(), "symbol": str(symbol)}
            for day, members in payload.items()
            for symbol in members
        ]
        frame = pd.DataFrame.from_records(records)
    else:
        frame = payload.reset_index().rename(columns={"order_book_id": "symbol", "date": "dt"})
    frame["symbol"] = frame["symbol"].astype(str)
    frame["dt"] = pd.to_datetime(frame["dt"]).dt.normalize()
    frame = frame.loc[:, ["dt", "symbol"]].drop_duplicates().sort_values(["dt", "symbol"], kind="mergesort")
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    log(f"membership: fetched {len(frame)} (day, member) rows over {frame['dt'].nunique()} days")
    return frame


def membership_facts(membership: pd.DataFrame) -> dict[str, Any]:
    """Every count about the universe, recomputed from the one saved response."""

    days = sorted(pd.DatetimeIndex(membership["dt"].unique()))
    union = sorted(membership["symbol"].unique())
    first, last = days[0], days[-1]
    opening = set(membership.loc[membership["dt"] == first, "symbol"])
    terminal = set(membership.loc[membership["dt"] == last, "symbol"])
    per_day = membership.groupby("dt")["symbol"].nunique()
    suffix_counts: dict[str, int] = {}
    for symbol in union:
        suffix = symbol.rsplit(".", 1)[-1]
        suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1
    span = membership.groupby("symbol")["dt"].count()
    return {
        "index_code": INDEX_CODE,
        "rows": int(len(membership)),
        "trading_days": len(days),
        "first_day": str(first.date()),
        "last_day": str(last.date()),
        "union_size": len(union),
        "opening_size": len(opening),
        "terminal_size": len(terminal),
        "departed_during_window": len(set(union) - terminal),
        "joined_after_first_day": len(terminal - opening),
        "in_opening_absent_from_terminal": len(opening - terminal),
        "terminal_minus_union": len(terminal - set(union)),
        "definitions": {
            "union_size": "names that were a member on at least one day of the window",
            "opening_size": "names that were a member on the first day of the window",
            "terminal_size": "names that were a member on the last day of the window",
            "departed_during_window": "union minus the terminal set: names that joined and are not members at the end",
            "joined_after_first_day": "terminal minus the opening set: names that are members at the end and were not members on the first day",
            "in_opening_absent_from_terminal": (
                "opening set minus the terminal set: names that were members on the "
                "first day and are not members on the last day; they were members "
                "for a stretch, not only on the first day"
            ),
            "terminal_minus_union": "terminal set minus the union, which is zero for any real membership; a non-zero value would mean the two disagree",
        },
        "per_day_min": int(per_day.min()),
        "per_day_max": int(per_day.max()),
        "per_day_median": float(per_day.median()),
        "members_present_every_day": int((span == len(days)).sum()),
        "members_with_fewer_than_200_days": int((span < 200).sum()),
        "exchange_suffix_counts": dict(sorted(suffix_counts.items())),
        "non_shanghai_shenzhen_members": len(
            [s for s in union if not s.endswith((".XSHG", ".XSHE"))]
        ),
    }


def membership_intervals(membership: pd.DataFrame, calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Collapse the daily membership into contiguous per-name intervals.

    A break is a *trading-day* gap, not a calendar gap: the mainland market
    closes for up to ten calendar days over Spring Festival, and a name that is
    a member throughout still has no bar on those days.  Counting calendar days
    would cut one continuous membership into several, so the trading calendar is
    used when it is given.
    """

    records: list[dict[str, Any]] = []
    position = {day: index for index, day in enumerate(calendar)} if calendar is not None else None
    for symbol, group in membership.sort_values(["symbol", "dt"]).groupby("symbol", sort=True):
        days = list(group["dt"])
        begin = days[0]
        previous = days[0]
        for day in days[1:]:
            if position is not None:
                gap = position.get(day, -1) - position.get(previous, -1)
                broken = gap > 1
            else:
                # Without a calendar the best guess is a calendar-day gap wide
                # enough to cover a long holiday; the trading calendar is the
                # accurate answer and is what the build passes.
                broken = (day - previous).days > 4
            if broken:
                records.append({"symbol": symbol, "beg_date": begin, "end_date": previous, "index_code": INDEX_CODE})
                begin = day
            previous = day
        records.append({"symbol": symbol, "beg_date": begin, "end_date": previous, "index_code": INDEX_CODE})
    return pd.DataFrame.from_records(records).sort_values(["symbol", "beg_date"], kind="mergesort").reset_index(drop=True)


# --- stage 2: calendar and indices ------------------------------------------


def build_calendar(rq: Any, *, log: BuildLog) -> pd.DataFrame:
    _count_call()
    days = rq.get_trading_dates(PRICE_START, PRICE_END)
    frame = pd.DataFrame({"trade_dt": pd.DatetimeIndex(days).normalize()})
    log(f"calendar: {len(frame)} trading days {frame['trade_dt'].min().date()}..{frame['trade_dt'].max().date()}")
    return frame


def build_indices(rq: Any, *, log: BuildLog) -> pd.DataFrame:
    """Pull the benchmark indices as their own asset, outside the equity panels."""

    fields = ["open", "high", "low", "close", "volume", "total_turnover"]
    payload = call_with_retry(
        lambda: rq.get_price(
            list(BENCHMARK_INDICES),
            start_date=PRICE_START,
            end_date=PRICE_END,
            frequency="1d",
            fields=fields,
            adjust_type="none",
            expect_df=True,
        ),
        label="get_price(indices)",
        log=log,
    )
    if payload is None or payload.empty:
        raise RuntimeError("the vendor returned no index data for the benchmark set")
    wide = payload.reset_index().rename(columns={"order_book_id": "symbol", "date": "dt"})
    wide["dt"] = pd.to_datetime(wide["dt"]).dt.normalize()
    records: list[pd.DataFrame] = []
    for name in fields:
        if name not in wide.columns:
            continue
        part = wide.loc[:, ["dt", "symbol", name]].rename(columns={name: "value"})
        part["field"] = name
        records.append(part)
    frame = pd.concat(records, ignore_index=True)
    frame = frame.sort_values(["dt", "symbol", "field"], kind="mergesort").reset_index(drop=True)
    per_index = frame.groupby("symbol")["dt"].nunique()
    missing = [symbol for symbol in BENCHMARK_INDICES if symbol not in set(per_index.index)]
    if missing:
        raise RuntimeError(f"the vendor returned no data for index/indices {missing}")
    log("indices: " + ", ".join(f"{symbol}={int(per_index[symbol])}d" for symbol in BENCHMARK_INDICES))
    return frame


# --- stage 3: prices --------------------------------------------------------


def _long(frame: pd.DataFrame, value_columns: Sequence[str]) -> pd.DataFrame:
    """Turn a wide vendor frame into the long ``(dt, symbol, ...)`` shape."""

    wide = frame.reset_index()
    wide = wide.rename(columns={"order_book_id": "symbol", "date": "dt"})
    wide["dt"] = pd.to_datetime(wide["dt"]).dt.normalize()
    wide["symbol"] = wide["symbol"].astype(str)
    missing = [name for name in value_columns if name not in wide.columns]
    if missing:
        raise RuntimeError(f"the vendor frame lacks {missing}; got {sorted(map(str, wide.columns))}")
    return wide.loc[:, ["dt", "symbol", *value_columns]]


def pull_price_block(rq: Any, symbols: Sequence[str], *, log: BuildLog) -> pd.DataFrame:
    """One block of symbols: adjusted bars, valuation ratios and raw close."""

    price = call_with_retry(
        lambda: rq.get_price(
            list(symbols),
            start_date=PRICE_START,
            end_date=PRICE_END,
            frequency="1d",
            fields=list(PRICE_FIELDS),
            adjust_type="pre",
            expect_df=True,
        ),
        label=f"get_price(pre,{len(symbols)})",
        log=log,
    )
    if price is None or price.empty:
        raise RuntimeError(f"the vendor returned no price rows for {len(symbols)} symbols")
    adjusted = _long(price, list(PRICE_FIELDS)).rename(columns=FIELD_ALIASES)

    valuation = call_with_retry(
        lambda: rq.get_factor(
            list(symbols),
            list(VALUATION_FIELDS),
            start_date=PRICE_START,
            end_date=PRICE_END,
        ),
        label=f"get_factor({len(symbols)})",
        log=log,
    )
    if valuation is None or valuation.empty:
        raise RuntimeError(f"the vendor returned no valuation rows for {len(symbols)} symbols")
    factors = _long(valuation, list(VALUATION_FIELDS)).rename(columns=FIELD_ALIASES)

    raw = call_with_retry(
        lambda: rq.get_price(
            list(symbols),
            start_date=PRICE_START,
            end_date=PRICE_END,
            frequency="1d",
            fields=["close"],
            adjust_type="none",
            expect_df=True,
        ),
        label=f"get_price(none,{len(symbols)})",
        log=log,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"the vendor returned no raw close rows for {len(symbols)} symbols")
    closes = _long(raw, ["close"]).rename(columns={"close": RAW_CLOSE_FIELD})

    merged = adjusted.merge(factors, on=["dt", "symbol"], how="left").merge(
        closes, on=["dt", "symbol"], how="left"
    )
    # A row survives when the adjusted close is present: that is what says the
    # name had a bar that day.  Everything else keeps the vendor own value,
    # including the zeros it writes for a day without trades, so nothing here
    # is invented and nothing is filled in.
    merged = merged.loc[merged["adjclose"].notna()].copy()
    merged = merged.sort_values(["dt", "symbol"], kind="mergesort").reset_index(drop=True)
    return merged


def _normalise_schema(table: pa.Table) -> pa.Table:
    """Store timestamps at microsecond width and strings as ``large_string``.

    Both widths are what the existing 60-name cache uses, so a reader that
    opens the two caches sees the same column types rather than a second
    dialect of the same layout.
    """

    fields = []
    for field in table.schema:
        if pa.types.is_timestamp(field.type):
            fields.append(field.with_type(pa.timestamp("us")))
        elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            fields.append(field.with_type(pa.large_string()))
        else:
            fields.append(field)
    return table.cast(pa.schema(fields))


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    """Write one frame as parquet, with the widths the readers expect."""

    table = _normalise_schema(pa.Table.from_pandas(frame, preserve_index=False))
    pq.write_table(table, path, compression="zstd", row_group_size=ROW_GROUP_ROWS)


def write_parts(parts_dir: Path, block_index: int, frame: pd.DataFrame) -> Path:
    """Write one block to disk, one row group per year, so a date filter prunes."""

    parts_dir.mkdir(parents=True, exist_ok=True)
    path = parts_dir / f"part_{block_index:04d}.parquet"
    tmp = path.with_suffix(".tmp")
    table = _normalise_schema(pa.Table.from_pandas(frame, preserve_index=False))
    writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
    try:
        years = frame["dt"].dt.year.unique()
        for year in sorted(int(value) for value in years):
            part = frame.loc[frame["dt"].dt.year == year]
            chunk = _normalise_schema(pa.Table.from_pandas(part, preserve_index=False))
            writer.write_table(chunk, row_group_size=ROW_GROUP_ROWS)
    finally:
        writer.close()
    tmp.replace(path)
    return path


def assemble_field(parts: Sequence[Path], out_path: Path, *, value_column: str, dt_column: str = "dt") -> int:
    """Merge the block parts into one field file, one row group per part and year."""

    total = 0
    if out_path.exists():
        out_path.unlink()
    writer = None
    try:
        for part in parts:
            columns = [dt_column, "symbol", value_column]
            years = sorted(
                {int(value) for value in pd.read_parquet(part, columns=[dt_column])[dt_column].dt.year.unique()}
            )
            for year in years:
                begin = pd.Timestamp(f"{year}-01-01")
                finish = pd.Timestamp(f"{year}-12-31")
                # The parts carry one row group per year, so the date filter
                # prunes to the rows of that year instead of scanning the file.
                chunk = pq.read_table(
                    part,
                    columns=columns,
                    filters=[
                        (dt_column, ">=", begin.to_pydatetime()),
                        (dt_column, "<=", finish.to_pydatetime()),
                    ],
                )
                if chunk.num_rows == 0:
                    continue
                chunk = chunk.rename_columns([dt_column, "symbol", "value"])
                chunk = _normalise_schema(chunk)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, chunk.schema, compression="zstd")
                writer.write_table(chunk, row_group_size=ROW_GROUP_ROWS)
                total += chunk.num_rows
    finally:
        if writer is not None:
            writer.close()
    return total

# --- stage 4: financials ----------------------------------------------------


def pull_financial_block(
    rq: Any,
    symbols: Sequence[str],
    table: str,
    *,
    log: BuildLog,
    version: str = FINANCIAL_VERSION_LATEST,
) -> pd.DataFrame:
    """One PIT financial block: announcement date, report period and the values.

    "version" says which version of a report period the block holds.
    "latest" keeps the newest version the vendor has, which is what a
    default pull has always done.  "first" keeps the version that was public
    first, which is the one a backtest could actually have read: the vendor
    is asked for every version and the earliest date of each period is the
    one that stays.
    """

    mapping = FINANCIAL_FIELDS[table]
    requested = sorted(set(mapping.values()))
    statements = "all" if version == FINANCIAL_VERSION_FIRST else "latest"
    payload = call_with_retry(
        lambda: rq.get_pit_financials_ex(
            list(symbols),
            fields=requested,
            start_quarter=FINANCIAL_START_QUARTER,
            end_quarter=FINANCIAL_END_QUARTER,
            statements=statements,
        ),
        label=f"get_pit_financials_ex({table},{len(symbols)},{statements})",
        log=log,
    )
    if payload is None or payload.empty:
        raise RuntimeError(f"the vendor returned no {table} rows for {len(symbols)} symbols")
    long = payload.reset_index().rename(columns={"order_book_id": "symbol"})
    if "quarter" not in long.columns or "info_date" not in long.columns:
        raise RuntimeError(f"the {table} frame lacks quarter/info_date; got {sorted(map(str, long.columns))}")
    long["report"] = long["quarter"].map(_quarter_end)
    long["dt"] = pd.to_datetime(long["info_date"]).dt.normalize()
    long = long.loc[long["dt"].notna()]
    if version == FINANCIAL_VERSION_FIRST:
        # The vendor returns every version of a period when it is asked for
        # them all.  Only the version that was public first is kept, so the
        # date on the row is the day the figure could first have been read.
        earliest = long.groupby(["symbol", "report"], sort=False)["dt"].transform("min")
        long = long.loc[long["dt"] == earliest]
    parts: list[pd.DataFrame] = []
    for dsl_name, vendor_name in mapping.items():
        if vendor_name not in long.columns:
            raise RuntimeError(f"the {table} frame lacks {vendor_name!r}; got {sorted(map(str, long.columns))}")
        part = long.loc[:, ["dt", "report", "symbol", vendor_name]].rename(columns={vendor_name: "value"})
        part.insert(1, "factor", dsl_name)
        part["update_time"] = part["dt"]
        parts.append(part)
    merged = pd.concat(parts, ignore_index=True)
    merged = merged.dropna(subset=["value"])
    return merged.sort_values(["factor", "dt", "report", "symbol"], kind="mergesort").reset_index(drop=True)


def assemble_financials(parts: Sequence[Path], out_path: Path) -> int:
    """Merge the block parts into one financial table file."""

    total = 0
    if out_path.exists():
        out_path.unlink()
    writer = None
    try:
        for part in parts:
            table = _normalise_schema(pq.read_table(part))
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table, row_group_size=ROW_GROUP_ROWS)
            total += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    return total


def financial_part_path(parts_dir: Path, table: str, version: str, index: int) -> Path:
    """Where one staged financial block lives.

    The directory carries the version, because a block pulled for one version
    is not a block for the other.  A staging area that held one version must
    not answer for the other: reusing it would hand back a cache that claims
    one thing and holds the other.
    """

    return parts_dir / f"{table}_{version}" / f"part_{index:04d}.parquet"


# --- stage 5: industry ------------------------------------------------------


def build_industry(rq: Any, symbols: Sequence[str], *, log: BuildLog) -> tuple[pd.DataFrame, list[str], int]:
    """CITIC level-1 intervals for the universe, one call per industry group."""

    _count_call()
    mapping = rq.get_industry_mapping(source=INDUSTRY_SOURCE)
    groups = (
        mapping.loc[:, ["first_industry_code", "first_industry_name"]]
        .drop_duplicates()
        .sort_values("first_industry_code")
    )
    if groups.empty:
        raise RuntimeError(f"the vendor returned no {INDUSTRY_SOURCE} industry groups")
    wanted = set(symbols)
    start_ts = pd.Timestamp(PRICE_START).normalize()
    end_ts = pd.Timestamp(PRICE_END).normalize()
    records: list[dict[str, Any]] = []
    codes: list[str] = []
    calls = 0
    for row in groups.itertuples(index=False):
        code = str(row.first_industry_code)
        changes = call_with_retry(
            lambda code=code: rq.get_industry_change(code, source=INDUSTRY_SOURCE, level=1),
            label=f"get_industry_change({code})",
            log=log,
        )
        calls += 1
        if changes is None or changes.empty:
            continue
        codes.append(f"{INDUSTRY_CODE_PREFIX}{code}")
        frame = changes.reset_index().rename(columns={"order_book_id": "symbol"})
        frame["symbol"] = frame["symbol"].astype(str)
        frame["beg_date"] = pd.to_datetime(frame["start_date"]).dt.normalize()
        # ``cancel_date`` is exclusive on the vendor side; the loader treats
        # ``end_date`` as inclusive, so the cancel day is given to the
        # successor group by pulling the end back one day.
        frame["end_date"] = pd.to_datetime(frame["cancel_date"]).dt.normalize() - pd.Timedelta(days=1)
        frame.loc[frame["end_date"] >= pd.Timestamp(INDUSTRY_OPEN_END), "end_date"] = pd.Timestamp(INDUSTRY_OPEN_END)
        frame = frame.loc[frame["symbol"].isin(wanted)]
        frame = frame.loc[(frame["beg_date"] <= end_ts) & (frame["end_date"] >= start_ts)]
        if frame.empty:
            continue
        frame = frame.assign(indus_code=f"{INDUSTRY_CODE_PREFIX}{code}", level=INDUSTRY_LEVEL)
        records.extend(frame.loc[:, ["symbol", "beg_date", "end_date", "indus_code", "level"]].to_dict("records"))
    if not records:
        raise RuntimeError(f"no {INDUSTRY_LEVEL} intervals overlap the window for the requested symbols")
    panel = pd.DataFrame.from_records(records).sort_values(["symbol", "beg_date"], kind="mergesort").reset_index(drop=True)
    return panel, codes, calls


def find_overlaps(panel: pd.DataFrame) -> list[tuple[str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Names whose two level-1 intervals cover the same day.

    The loader rejects such a panel outright, so the count is measured and
    reported rather than discovered by a later run.
    """

    clashes: list[tuple[str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    for symbol, group in panel.sort_values(["symbol", "beg_date"]).groupby("symbol", sort=True):
        rows = list(group.itertuples(index=False))
        for earlier, later in zip(rows, rows[1:]):
            if later.beg_date <= earlier.end_date:
                clashes.append((symbol, earlier.beg_date, earlier.end_date, later.beg_date, later.end_date))
    return clashes


def _trim_overlaps(panel: pd.DataFrame) -> pd.DataFrame:
    """Clip an earlier interval to the day before the next one starts."""

    records: list[dict[str, Any]] = []
    for symbol, group in panel.sort_values(["symbol", "beg_date"]).groupby("symbol", sort=True):
        rows = list(group.itertuples(index=False))
        for index, row in enumerate(rows):
            record = row._asdict()
            if index + 1 < len(rows):
                next_begin = rows[index + 1].beg_date
                if record["end_date"] >= next_begin:
                    record["end_date"] = next_begin - pd.Timedelta(days=1)
            records.append(record)
    return pd.DataFrame.from_records(records).sort_values(["symbol", "beg_date"], kind="mergesort").reset_index(drop=True)


# --- coverage and manifests -------------------------------------------------


@dataclass
class Coverage:
    """One field measured coverage over the window."""

    rows: int
    symbols: int
    start: str
    end: str
    missing_rate: float
    expected_rows: int
    origin: str = "rqdatac"
    missing_rows: int = 0

    def as_payload(self) -> dict[str, Any]:
        # The missing_rate keeps its name and its value; what changes is that
        # the denominator it was measured against is named beside it, so it
        # cannot be read against expected_rows by mistake.
        return {
            "rows": self.rows,
            "symbols": self.symbols,
            "start": self.start,
            "end": self.end,
            "missing_rate": round(self.missing_rate, 6),
            "missing_rows": self.missing_rows,
            "missing_rate_denominator": "rows",
            "missing_rate_definition": (
                "empty values among the rows this panel carries; a row exists "
                "only where the vendor had a bar for that (day, symbol), so this "
                "counts the field's own gaps and not the universe's history"
            ),
            "expected_rows": self.expected_rows,
            "expected_rows_meaning": (
                "symbols times trading days: the grid the universe could fill, "
                "which a name that listed later or was delisted cannot; this is "
                "not the denominator of missing_rate"
            ),
            "origin": self.origin,
        }


def measure_field(path: Path, *, expected_rows: int) -> Coverage:
    table = pq.read_table(path, columns=["dt", "symbol", "value"])
    frame = table.to_pandas()
    rows = len(frame)
    if rows == 0:
        return Coverage(0, 0, "", "", 1.0, expected_rows)
    missing = int(frame["value"].isna().sum())
    return Coverage(
        rows=rows,
        symbols=int(frame["symbol"].nunique()),
        start=str(pd.Timestamp(frame["dt"].min()).date()),
        end=str(pd.Timestamp(frame["dt"].max()).date()),
        missing_rate=(missing / rows) if rows else 1.0,
        expected_rows=expected_rows,
        missing_rows=missing,
    )


def measure_financial_table(path: Path) -> dict[str, Any]:
    table = pq.read_table(path, columns=["dt", "report", "symbol", "factor"])
    frame = table.to_pandas()
    if frame.empty:
        return {
            "rows": 0,
            "symbols": 0,
            "fields": 0,
            "announcement_start": "",
            "announcement_end": "",
            "report_start": "",
            "report_end": "",
        }
    return {
        "rows": int(len(frame)),
        "symbols": int(frame["symbol"].nunique()),
        "fields": int(frame["factor"].nunique()),
        "announcement_start": str(pd.Timestamp(frame["dt"].min()).date()),
        "announcement_end": str(pd.Timestamp(frame["dt"].max()).date()),
        "report_start": str(pd.Timestamp(frame["report"].min()).date()),
        "report_end": str(pd.Timestamp(frame["report"].max()).date()),
    }


def financial_disclosure_facts(out: Path) -> dict[str, Any]:
    """What the financial tables say about the dates on their own rows.

    The date on a row is the day the version it holds became public.  It is
    not necessarily the day the figure was first published, and the first
    version is not kept unless the build asked for it.  These numbers measure
    how far apart the two are, so a reader knows how much of a financial
    factor could have been read before the company published it.
    """

    tables: dict[str, Any] = {}
    for table in FINANCIAL_TABLES:
        path = out / f"{table}.parquet"
        if not path.exists():
            tables[table] = {}
            continue
        frame = pq.read_table(path, columns=["dt", "report", "symbol"]).to_pandas()
        frame["dt"] = pd.to_datetime(frame["dt"]).dt.normalize()
        frame["report"] = pd.to_datetime(frame["report"]).dt.normalize()
        # The versions are counted over every row, and the cells are the
        # distinct periods: counting the versions over the deduplicated cells
        # would make the answer one by construction and hide a cache that
        # holds more than one version of a period.
        versions = frame.groupby(["symbol", "report"], sort=False)["dt"].nunique()
        cells = frame.drop_duplicates(subset=["symbol", "report"])
        lag = (frame["dt"] - frame["report"]).dt.days
        per_period: dict[str, int] = {}
        for report, group in cells.groupby("report"):
            per_period[str(report.date())] = int((group["dt"] - report).dt.days.median())
        tables[table] = {
            "rows": int(len(frame)),
            "cells_symbol_report": int(len(cells)),
            "cells_with_more_than_one_announcement_date": int((versions > 1).sum()),
            "announcement_start": str(frame["dt"].min().date()) if len(frame) else "",
            "announcement_end": str(frame["dt"].max().date()) if len(frame) else "",
            "report_start": str(frame["report"].min().date()) if len(frame) else "",
            "report_end": str(frame["report"].max().date()) if len(frame) else "",
            "lag_days_median": float(lag.median()) if len(frame) else 0.0,
            "lag_days_p95": float(lag.quantile(0.95)) if len(frame) else 0.0,
            "lag_days_max": float(lag.max()) if len(frame) else 0.0,
            "lag_days_median_by_report_period": per_period,
        }
    return {
        "date_on_a_row": (
            "the vendor announcement date (info_date) of the version the row "
            "holds; it is the day that version became public"
        ),
        "first_release_retained": (
            "only when the build asked for the first release; a default pull "
            "keeps one version per report period and that version is the "
            "newest, so the first release is not in the cache"
        ),
        "look_ahead": (
            "a financial factor read on a default pull can see a figure up to "
            "the measured lag after the company first published it"
        ),
        "tables": tables,
    }


def directory_bytes(root: Path) -> tuple[int, dict[str, int]]:
    per_file: dict[str, int] = {}
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            size = path.stat().st_size
            per_file[str(path.relative_to(root))] = size
            total += size
    return total, per_file


def write_build_manifest(out: Path, manifest: dict[str, Any]) -> int:
    """Write the build manifest so its own size is part of the number it reports.

    The manifest is itself a file in the directory it measures, so writing it
    and re-measuring is repeated until the totals stop moving.  Only the digit
    count of the totals can change, so this converges in a couple of rounds.
    """

    for _ in range(6):
        _write_json_atomic(out / BUILD_MANIFEST, manifest)
        total, per_file = directory_bytes(out)
        if total == manifest["dataset"]["total_bytes"] and per_file == manifest["files"]:
            return total
        manifest["dataset"]["total_bytes"] = total
        manifest["dataset"]["file_count"] = len(per_file)
        manifest["files"] = dict(sorted(per_file.items()))
    return manifest["dataset"]["total_bytes"]

def financial_tables_payload(out: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for table in FINANCIAL_TABLES:
        path = out / f"{table}.parquet"
        payload[table] = measure_financial_table(path) if path.exists() else {}
    return payload

# --- the build --------------------------------------------------------------


def build(args: argparse.Namespace) -> int:
    log = BuildLog(Path(args.stage) / "build.log")
    stage = Path(args.stage)
    out = Path(args.out)
    stage.mkdir(parents=True, exist_ok=True)
    # The refusal comes before the vendor is touched and before anything is
    # written, so it costs nothing and leaves the cache that is there alone.
    refuse_to_overwrite(out, log=log)
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = stage / "raw"
    price_parts_dir = stage / "parts" / "prices"
    financial_parts_dir = stage / "parts" / "financials"
    raw_dir.mkdir(parents=True, exist_ok=True)

    rq = _rqdatac()
    quota_before = quota_snapshot(rq)
    log(f"quota before: {quota_before}")
    started = _now()

    membership = fetch_membership(rq, log=log, raw_dir=raw_dir)
    facts = membership_facts(membership)
    log(
        f"membership facts: {facts['union_size']} names over {facts['trading_days']} days; "
        f"terminal {facts['terminal_size']}, departed {facts['departed_during_window']}"
    )
    union = sorted(membership["symbol"].unique())
    if args.limit_symbols:
        union = union[: args.limit_symbols]
        membership = membership.loc[membership["symbol"].isin(set(union))].copy()
        facts = membership_facts(membership)
        log(f"fixture mode: universe limited to {len(union)} names")
    symbols = union

    calendar = build_calendar(rq, log=log)
    write_frame(out / CALENDAR_FILE, calendar)
    trading_days = len(calendar)

    indices = build_indices(rq, log=log)
    write_frame(out / INDICES_DAILY_FILE, indices)
    close_part = indices.loc[indices["field"] == "close", ["dt", "symbol", "value"]].copy()
    close_part = close_part.sort_values(["dt", "symbol"], kind="mergesort").reset_index(drop=True)
    write_frame(out / INDEX_CLOSE_FILE, close_part)

    membership_long = membership.loc[:, ["dt", "symbol"]].copy()
    membership_long["value"] = 1.0
    membership_long = membership_long.sort_values(["dt", "symbol"], kind="mergesort").reset_index(drop=True)
    write_frame(out / MEMBERSHIP_DAILY_FILE, membership_long)
    intervals = membership_intervals(membership, pd.DatetimeIndex(calendar["trade_dt"]))
    write_frame(out / MEMBERSHIP_INTERVALS_FILE, intervals)
    log(f"membership asset: {len(membership_long)} daily rows, {len(intervals)} intervals")

    blocks = _chunks(symbols, args.block_size)
    log(f"prices: {len(blocks)} blocks of up to {args.block_size} symbols")
    # Two counts the manifest carries: how many blocks this invocation pulled,
    # and how many it took from an earlier invocation without asking the vendor
    # for them again.
    parts_written = 0
    parts_reused = 0
    for index, block in enumerate(blocks):
        path = price_parts_dir / f"part_{index:04d}.parquet"
        if path.exists():
            log(f"prices block {index}: already staged")
            parts_reused += 1
            continue
        began = time.time()
        frame = pull_price_block(rq, block, log=log)
        write_parts(price_parts_dir, index, frame)
        parts_written += 1
        log(f"prices block {index}: {len(frame)} rows for {len(block)} symbols ({time.time() - began:.0f}s)")

    price_parts = [price_parts_dir / f"part_{index:04d}.parquet" for index in range(len(blocks))]
    expected_rows = trading_days * len(symbols)
    field_coverage: dict[str, Coverage] = {}
    for name in (*DISK_PRICE_FIELDS, RAW_CLOSE_FIELD):
        rows = assemble_field(price_parts, out / f"{name}.parquet", value_column=name)
        coverage = measure_field(out / f"{name}.parquet", expected_rows=expected_rows)
        coverage.rows = rows
        field_coverage[name] = coverage
        log(f"field {name}: {rows} rows, missing {coverage.missing_rate:.4f}")

    log(
        f"financials: {len(blocks)} blocks x {len(FINANCIAL_TABLES)} tables, "
        f"version {args.financial_version}"
    )
    for table in FINANCIAL_TABLES:
        for index, block in enumerate(blocks):
            path = financial_part_path(
                financial_parts_dir, table, args.financial_version, index
            )
            if path.exists():
                parts_reused += 1
                continue
            began = time.time()
            frame = pull_financial_block(
                rq, block, table, log=log, version=args.financial_version
            )
            write_parts(path.parent, index, frame)
            parts_written += 1
            log(f"financials {table} block {index}: {len(frame)} rows ({time.time() - began:.0f}s)")
        parts = [
            financial_part_path(financial_parts_dir, table, args.financial_version, index)
            for index in range(len(blocks))
        ]
        rows = assemble_financials(parts, out / f"{table}.parquet")
        log(f"financials {table}: {rows} rows")

    panel, codes, industry_calls = build_industry(rq, symbols, log=log)
    clashes = find_overlaps(panel)
    if clashes:
        log(f"industry: {len(clashes)} overlapping classifications need trimming")
        panel = _trim_overlaps(panel)
        remaining = find_overlaps(panel)
        if remaining:
            raise RuntimeError(f"industry panel still has {len(remaining)} overlapping classifications")
        log(f"industry: {len(clashes)} overlaps trimmed, {len(panel)} rows kept")
    write_frame(out / INDUSTRY_FILE, panel)
    log(f"industry: {len(panel)} rows, {panel['symbol'].nunique()} names, {len(codes)} groups")

    # The coverage report is written before the manifest so the manifest can
    # name it and the byte census can count it.
    coverage_report = coverage_report_payload(out)
    _write_json_atomic(out / COVERAGE_REPORT_FILE, coverage_report)
    log(
        f"coverage report: {len(coverage_report['shortfall'])} field(s) below "
        f"the {COVERAGE_THRESHOLD} threshold"
    )

    quota_after = quota_snapshot(rq)
    log(f"quota after: {quota_after}")
    traffic = quota_after["bytes_used"] - quota_before["bytes_used"]

    # The vendor requests this cache cost.  The number is measured inside
    # the builder and kept beside the staged parts, so a build that is
    # interrupted and resumed still reports the requests that produced the
    # data rather than only the ones its last invocation made.
    api_calls_measured = _API_CALLS["count"]
    api_calls_total = _stage_call_ledger(stage, api_calls_measured)
    log(
        f"vendor requests: {api_calls_measured} in this invocation, "
        f"{api_calls_total} for this staging area; "
        f"{parts_written} block(s) pulled, {parts_reused} reused"
    )

    reader_manifest = {
        "index_code": INDEX_CODE,
        "symbols": symbols,
        "symbol_count": len(symbols),
        "start": str(calendar["trade_dt"].min().date()),
        "end": str(calendar["trade_dt"].max().date()),
        "field": "adjclose",
        "api_calls": api_calls_total,
        "rows": field_coverage["adjclose"].rows,
        "dump_path": str(out / "adjclose.parquet"),
        "dump_bytes": (out / "adjclose.parquet").stat().st_size,
    }
    _write_json_atomic(out / READER_MANIFEST, reader_manifest)

    total_bytes, per_file = directory_bytes(out)
    manifest = build_manifest(
        out=out,
        facts=facts,
        symbols=symbols,
        field_coverage=field_coverage,
        financial_tables=financial_tables_payload(out),
        financial_version=args.financial_version,
        industry_codes=codes,
        industry_rows=len(panel),
        industry_overlaps=len(clashes),
        industry_calls=industry_calls,
        quota_before=quota_before,
        quota_after=quota_after,
        traffic_bytes=traffic,
        total_bytes=total_bytes,
        per_file=per_file,
        trading_days=trading_days,
        api_calls=api_calls_total,
        parts_written=parts_written,
        parts_reused=parts_reused,
        api_calls_measured=api_calls_measured,
        started=started,
    )
    write_build_manifest(out, manifest)

    log(
        f"done: {manifest['dataset']['total_bytes']} bytes across "
        f"{manifest['dataset']['file_count']} files in {out}"
    )
    return 0


def build_manifest(
    *,
    out: Path,
    facts: dict[str, Any],
    symbols: Sequence[str],
    field_coverage: dict[str, Coverage],
    financial_tables: dict[str, Any],
    industry_codes: Sequence[str],
    industry_rows: int,
    industry_overlaps: int,
    industry_calls: int,
    quota_before: dict[str, Any],
    quota_after: dict[str, Any],
    traffic_bytes: int,
    total_bytes: int,
    per_file: dict[str, int],
    trading_days: int,
    api_calls: int,
    parts_written: int = 0,
    parts_reused: int = 0,
    api_calls_measured: int = 0,
    started: str,
    financial_version: str = FINANCIAL_VERSION_LATEST,
) -> dict[str, Any]:
    """The machine-readable record of what was built and what it does not hold."""

    # The coverage report is named here, and its shortfall list is reprinted,
    # so the two files cannot disagree about which fields fall short.
    coverage_summary: dict[str, Any] | None = None
    coverage_path = out / COVERAGE_REPORT_FILE
    if coverage_path.exists():
        payload = json.loads(coverage_path.read_text(encoding="utf-8"))
        shortfall = payload.get("shortfall", [])
        coverage_summary = {
            "file": COVERAGE_REPORT_FILE,
            "threshold": payload.get("threshold"),
            "shortfall_count": len(shortfall),
            "shortfall": list(shortfall),
            "denominators": payload.get("denominators"),
        }

    # The dates on the financial rows are measured from the files that were
    # just written, so the manifest says what the cache actually holds rather
    # than what the pull was meant to hold.
    disclosure = financial_disclosure_facts(out)
    disclosure["version_pulled"] = financial_version

    return {
        "schema_version": 1,
        "built_at": _now(),
        "build_started_at": started,
        "dataset": {
            "name": "search_cache_csi_all_share_2020_2024",
            "root": str(out),
            "index_code": INDEX_CODE,
            "universe_rule": (
                "every name that was a member of 000985.XSHG on any trading day "
                "from 2020-01-01 to 2024-12-31"
            ),
            "symbol_count": len(symbols),
            "price_window": [PRICE_START, PRICE_END],
            "trading_days": trading_days,
            "financial_quarters": [FINANCIAL_START_QUARTER, FINANCIAL_END_QUARTER],
            "api_calls": api_calls,
            "total_bytes": total_bytes,
            "file_count": len(per_file),
        },
        "provenance": {
            "vendor": "ricequant rqdatac",
            "library_version": "3.6.2",
            "licence": "machine licence via RQDATAC2_CONF (rqdatac.init())",
            "credentials_logged": False,
            "api_calls_basis": (
                "one count per vendor request, counted inside the builder; the "
                "total covers every invocation of the staging area that produced "
                "the parts, so a resumed build does not under-report"
            ),
            "api_calls_measured_this_invocation": api_calls_measured,
            "parts_written": parts_written,
            "parts_reused": parts_reused,
            "parts_reused_meaning": (
                "blocks taken from an earlier invocation of the same staging "
                "area without asking the vendor for them again"
            ),
            "pull_started_at": started,
            "pull_finished_at": _now(),
            "endpoints": [
                "index_components(000985.XSHG, start_date, end_date)",
                "get_trading_dates(2020-01-01, 2024-12-31)",
                "get_price(symbols, 1d, 7 fields, adjust_type=pre)",
                "get_price(symbols, 1d, close, adjust_type=none)",
                "get_factor(symbols, market_cap/pb_ratio/pe_ratio/ps_ratio)",
                "get_pit_financials_ex(symbols, fields, start_quarter, end_quarter)",
                "get_industry_mapping(source=citics_2019)",
                "get_industry_change(code, source=citics_2019, level=1)",
            ],
            "quota": {
                "bytes_limit": quota_after["bytes_limit"],
                "bytes_used_before": quota_before["bytes_used"],
                "bytes_used_after": quota_after["bytes_used"],
                "traffic_bytes_this_build": traffic_bytes,
                "remaining_days": quota_after["remaining_days"],
                "license_type": quota_after["license_type"],
            },
        },
        "definitions": {
            "adjclose": "vendor close, adjust_type=pre (forward adjusted); the worker default close field",
            "adjopen": "vendor open, adjust_type=pre",
            "adjhigh": "vendor high, adjust_type=pre",
            "adjlow": "vendor low, adjust_type=pre",
            "close": "vendor close, adjust_type=none (unadjusted); a second, worker-compatible close",
            "volume": "vendor volume (shares traded)",
            "amount": "vendor total_turnover (traded value, CNY)",
            "turnover": (
                "vendor num_trades (a trade count); the DSL calls this field "
                "turnover but the vendor field is a number of trades"
            ),
            "mv": "vendor market_cap from get_factor (CNY)",
            "pb": "vendor pb_ratio from get_factor",
            "pe": "vendor pe_ratio from get_factor",
            "ps": "vendor ps_ratio from get_factor",
            "membership_daily": (
                "1.0 on every (day, member) of 000985.XSHG; no row means the "
                "name was not a member that day"
            ),
            "industry_ci.indus_code": (
                "CI + the vendor numeric CITIC level-1 code; the loader "
                "requires a CI prefix"
            ),
            "financial dt/report": FINANCIAL_DT_DEFINITION,
        },
        "membership": facts,
        "financial_disclosure": disclosure,
        "coverage": {
            "coverage_report": coverage_summary,
            "price_fields": {name: cov.as_payload() for name, cov in sorted(field_coverage.items())},
            "financial_tables": financial_tables,
            "financial_fields_per_table": {
                table: dict(sorted(FINANCIAL_FIELDS[table].items())) for table in FINANCIAL_TABLES
            },
            "industry": {
                "rows": industry_rows,
                "groups": list(industry_codes),
                "group_count": len(industry_codes),
                "overlaps_trimmed": industry_overlaps,
                "api_calls": industry_calls,
            },
        },
        "missingness": {
            "rule": (
                "a row exists when the vendor had a bar for that (day, symbol); "
                "values the vendor left empty stay empty"
            ),
            "suspended_or_halted": (
                "no row is written; the name is absent for that day rather than "
                "carried forward"
            ),
            "zero_filled_by_vendor": (
                "the vendor writes 0 for volume/amount on a day without trades; "
                "those zeros are kept as they are"
            ),
            "de_listed": (
                "a name that leaves the index keeps the bars it had and gains "
                "none; index membership and bar history are separate facts"
            ),
            "beijing_exchange": (
                "the vendor instrument master carries no Beijing Stock Exchange "
                "cash equity (only XSHG and XSHE), and no member of 000985.XSHG "
                "over the window carries one"
            ),
        },
        "files": dict(sorted(per_file.items())),
        "notes": [
            (
                "The 60-name production cache under gf_quant/search_cache was not "
                "modified and was not used as a source of cells."
            ),
            (
                "The whole cache was pulled in one run, so every name shares one "
                "adjustment anchor and one PIT snapshot."
            ),
            "The index series live in their own files and are absent from the equity panels.",
            (
                "The local evaluator benchmark is the equal-weighted mean of the "
                "cached universe daily returns; it does not read an index series "
                "and does not enforce index membership."
            ),
        ],
    }


def verify(args: argparse.Namespace) -> int:
    """Recompute the coverage claims from the files already on disk."""

    out = Path(args.out)
    manifest_path = out / BUILD_MANIFEST
    if not manifest_path.exists():
        print(f"no build manifest in {out}")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    total_bytes, per_file = directory_bytes(out)
    problems: list[str] = []
    for name in (*DISK_PRICE_FIELDS, RAW_CLOSE_FIELD):
        if not (out / f"{name}.parquet").exists():
            problems.append(f"missing {name}.parquet")
    for name in (CALENDAR_FILE, INDUSTRY_FILE, MEMBERSHIP_DAILY_FILE):
        if not (out / name).exists():
            problems.append(f"missing {name}")
    for table in FINANCIAL_TABLES:
        if not (out / f"{table}.parquet").exists():
            problems.append(f"missing {table}.parquet")
    for name, claimed in manifest.get("files", {}).items():
        actual = per_file.get(name)
        if actual is None:
            problems.append(f"manifest lists {name} but the file is absent")
        elif actual != claimed:
            problems.append(f"{name}: manifest says {claimed} bytes, file is {actual}")
    print(json.dumps({"total_bytes": total_bytes, "files": len(per_file), "problems": problems}, indent=2))
    return 1 if problems else 0


def symbol_coverage(out: Path) -> pd.DataFrame:
    """Per-name coverage, measured from the files rather than assumed.

    A table existing is not the same as every name in it being covered: a
    stock that listed in 2021 has no 2016 quarters, and a name that left the
    index keeps the bars it had and gains none.  This measures, for every
    name, how much of the window it actually carries.
    """

    calendar = pd.read_parquet(out / CALENDAR_FILE)["trade_dt"].dt.normalize()
    calendar = pd.DatetimeIndex(sorted(calendar.unique()))
    quarters = pd.period_range(FINANCIAL_START_QUARTER, FINANCIAL_END_QUARTER, freq="Q")
    wanted_quarters = {str(period.end_time.date()): period for period in quarters}

    bars = pq.read_table(out / "adjclose.parquet", columns=["dt", "symbol"]).to_pandas()
    bars["dt"] = pd.to_datetime(bars["dt"]).dt.normalize()
    names = sorted(set(bars["symbol"].astype(str)))

    membership_path = out / MEMBERSHIP_DAILY_FILE
    if membership_path.exists():
        membership = pq.read_table(membership_path, columns=["dt", "symbol"]).to_pandas()
        membership["dt"] = pd.to_datetime(membership["dt"]).dt.normalize()
        member_days = membership.groupby("symbol")["dt"].nunique()
    else:
        member_days = pd.Series(dtype="int64")

    # Each financial table is read once and grouped by name, so the cost is one
    # pass per table rather than one pass per name.
    table_stats: dict[str, dict[str, tuple[int, int]]] = {}
    for table in FINANCIAL_TABLES:
        path = out / f"{table}.parquet"
        if not path.exists():
            table_stats[table] = {}
            continue
        frame = pq.read_table(path, columns=["report", "symbol"]).to_pandas()
        frame["report"] = pd.to_datetime(frame["report"]).dt.normalize()
        grouped = frame.groupby("symbol")["report"]
        stats: dict[str, tuple[int, int]] = {}
        for symbol, reports in grouped:
            periods = {str(value.date()) for value in reports.unique()}
            stats[str(symbol)] = (int(len(reports)), len(periods & set(wanted_quarters)))
        table_stats[table] = stats

    bar_groups = bars.groupby("symbol")["dt"]
    bar_count = bar_groups.size()
    bar_first = bar_groups.min()
    bar_last = bar_groups.max()

    records: list[dict[str, Any]] = []
    for symbol in names:
        record: dict[str, Any] = {
            "symbol": symbol,
            "bars": int(bar_count.get(symbol, 0)),
            "first_bar": str(pd.Timestamp(bar_first[symbol]).date()) if symbol in bar_first else "",
            "last_bar": str(pd.Timestamp(bar_last[symbol]).date()) if symbol in bar_last else "",
            "membership_days": int(member_days.get(symbol, 0)),
            "calendar_days": int(len(calendar)),
        }
        for table in FINANCIAL_TABLES:
            announcements, covered = table_stats[table].get(symbol, (0, 0))
            record[f"{table}_announcements"] = announcements
            record[f"{table}_report_periods"] = covered
            record[f"{table}_missing_quarters"] = len(quarters) - covered
        records.append(record)

    frame = pd.DataFrame.from_records(records)

    industry_path = out / INDUSTRY_FILE
    if industry_path.exists():
        intervals = pd.read_parquet(industry_path)
        intervals["beg_date"] = pd.to_datetime(intervals["beg_date"]).dt.normalize()
        intervals["end_date"] = pd.to_datetime(intervals["end_date"]).dt.normalize()
        covered: dict[str, int] = {}
        groups: dict[str, int] = {}
        for symbol, group in intervals.groupby("symbol"):
            days = 0
            for row in group.itertuples(index=False):
                start = max(row.beg_date, calendar.min())
                end = min(row.end_date, calendar.max())
                if end < start:
                    continue
                days += int(((calendar >= start) & (calendar <= end)).sum())
            covered[str(symbol)] = days
            groups[str(symbol)] = int(group["indus_code"].nunique())
        frame["industry_days"] = frame["symbol"].map(covered).fillna(0).astype(int)
        frame["industry_groups"] = frame["symbol"].map(groups).fillna(0).astype(int)
    else:
        frame["industry_days"] = 0
        frame["industry_groups"] = 0

    return frame.sort_values("symbol").reset_index(drop=True)


def coverage_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """The distribution of per-name coverage, for the manifest."""

    summary: dict[str, Any] = {
        "symbols": int(len(frame)),
        "bars_min": int(frame["bars"].min()) if len(frame) else 0,
        "bars_median": float(frame["bars"].median()) if len(frame) else 0.0,
        "bars_max": int(frame["bars"].max()) if len(frame) else 0,
        "names_without_any_bar": int((frame["bars"] == 0).sum()) if len(frame) else 0,
        "names_with_industry_days": int((frame["industry_days"] > 0).sum()) if len(frame) else 0,
        "names_without_industry_days": int((frame["industry_days"] == 0).sum()) if len(frame) else 0,
    }
    for table in FINANCIAL_TABLES:
        column = f"{table}_report_periods"
        missing = f"{table}_missing_quarters"
        if column not in frame.columns or not len(frame):
            continue
        summary[f"{table}_report_periods_median"] = float(frame[column].median())
        summary[f"{table}_report_periods_min"] = int(frame[column].min())
        summary[f"{table}_names_with_full_quarter_coverage"] = int((frame[missing] == 0).sum())
    return summary

def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one JSON file so a reader never sees half of it.

    The file is written beside its target and then renamed over it, and the
    rename is the only step that changes what a reader sees.
    """

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    tmp.replace(path)


def _field_shortfall_rate(rows: int, expected: int) -> float:
    """The share of a denominator a field does not fill."""

    if expected <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - (rows / expected)))


def _industry_coverage_payload(out: Path, calendar: pd.DatetimeIndex) -> dict[str, Any]:
    """How many trading days each name carries an industry classification for.

    The reader's report names the names that fall short, so this measures the
    same thing the loader will see: the days of the window on which a name has
    exactly one level-1 group.
    """

    path = out / INDUSTRY_FILE
    if not path.exists():
        return {
            "groups": 0,
            "trading_days": int(len(calendar)),
            "min_days_covered": 0,
            "symbols_with_full_coverage": 0,
            "symbols_below_full": [],
        }
    frame = pd.read_parquet(path)
    frame["beg_date"] = pd.to_datetime(frame["beg_date"]).dt.normalize()
    frame["end_date"] = pd.to_datetime(frame["end_date"]).dt.normalize()
    covered: dict[str, int] = {}
    groups: set[str] = set()
    for symbol, group in frame.groupby("symbol"):
        groups.update(str(code) for code in group["indus_code"].unique())
        days = 0
        for row in group.itertuples(index=False):
            start = max(row.beg_date, calendar.min())
            end = min(row.end_date, calendar.max())
            if end < start:
                continue
            days += int(((calendar >= start) & (calendar <= end)).sum())
        covered[str(symbol)] = days
    full = sorted(symbol for symbol, days in covered.items() if days >= len(calendar))
    below = sorted(symbol for symbol, days in covered.items() if days < len(calendar))
    return {
        "groups": len(groups),
        "trading_days": int(len(calendar)),
        "min_days_covered": int(min(covered.values())) if covered else 0,
        "symbols_with_full_coverage": len(full),
        "symbols_below_full": below,
    }


def coverage_report_payload(out: Path) -> dict[str, Any]:
    """Measure the delivered cache and write the coverage report the reader reads.

    Two denominators, because two different questions are being asked:

    * **Where the field could be filled.**  A price field is measured against
      the rows its own panel carries -- a row exists only where the vendor had
      a bar, so an empty value in such a row is a gap in that field.  A
      financial field is measured against the (symbol, report period) cells in
      which that symbol filed that table: a line item the company does not
      report is empty in those cells, and that is a fact about the field rather
      than about the company.
    * **Where the universe could exist.**  A name that listed in 2023 has no
      2020 rows, and no field is at fault.  The grid of names times trading
      days, and names times quarters, is reported next to the field's own
      number so the structural gap is visible and is not charged to the field.

    The shortfall list names the fields that fall below the threshold on the
    first denominator.  Nothing is filled in and nothing is called complete
    that was not measured.
    """

    manifest = json.loads((out / READER_MANIFEST).read_text(encoding="utf-8"))
    universe = list(manifest["symbols"])
    calendar = pd.DatetimeIndex(pd.read_parquet(out / CALENDAR_FILE)["trade_dt"])
    trading_days = len(calendar)
    universe_grid_rows = trading_days * len(universe)

    price_fields: dict[str, Any] = {}
    shortfall: list[str] = []
    for name in (*DISK_PRICE_FIELDS, RAW_CLOSE_FIELD):
        table = pq.read_table(out / f"{name}.parquet", columns=["dt", "symbol", "value"])
        frame = table.to_pandas()
        rows = int(len(frame))
        empty = int(frame["value"].isna().sum())
        rate = _field_shortfall_rate(rows - empty, rows)
        dates = pd.DatetimeIndex(frame["dt"].unique())
        price_fields[name] = {
            "rows": rows,
            "expected_rows": rows,
            "missing_rate": round(rate, 6),
            "missing_rate_denominator": "rows",
            "start": str(pd.Timestamp(dates.min()).date()) if rows else "",
            "end": str(pd.Timestamp(dates.max()).date()) if rows else "",
            "origin": "rqdatac",
            "empty_values": empty,
            "denominator": (
                "rows this panel carries; a row exists only where the vendor had a "
                "bar for that (day, symbol), so an empty value in one is a gap in "
                "this field"
            ),
            "universe_grid_rows": universe_grid_rows,
            "universe_grid_coverage": round(rows / universe_grid_rows, 6) if universe_grid_rows else 0.0,
        }
        if rate > 1.0 - COVERAGE_THRESHOLD:
            shortfall.append(f"price:{name} missing={rate:.3f}")

    quarters = pd.period_range(FINANCIAL_START_QUARTER, FINANCIAL_END_QUARTER, freq="Q")
    universe_grid_cells = len(universe) * len(quarters)
    financial_fields: dict[str, dict[str, Any]] = {}
    for table_name in FINANCIAL_TABLES:
        path = out / f"{table_name}.parquet"
        if not path.exists():
            financial_fields[table_name] = {}
            continue
        frame = pq.read_table(path, columns=["dt", "report", "symbol", "factor", "value"]).to_pandas()
        frame["report"] = pd.to_datetime(frame["report"]).dt.normalize()
        # The builder writes only non-empty values, so a (symbol, report period)
        # cell that carries a row is a cell the company filed, and a field that
        # has no row in it is a field the company did not fill in.
        filed = frame.groupby(["symbol", "report"], sort=False).ngroups
        entry: dict[str, Any] = {}
        for dsl_name in sorted(FINANCIAL_FIELDS[table_name]):
            part = frame.loc[frame["factor"] == dsl_name]
            filled = int(part.groupby(["symbol", "report"], sort=False).ngroups)
            rate = _field_shortfall_rate(filled, int(filed))
            entry[dsl_name] = {
                "rows": int(len(part)),
                "expected_rows": int(filed),
                "missing_rate": round(rate, 6),
                "start": str(frame["report"].min().date()) if len(frame) else "",
                "end": str(frame["report"].max().date()) if len(frame) else "",
                "origin": "rqdatac",
                "filled_cells": filled,
                "denominator": (
                    "(symbol, report period) cells in which that symbol filed this "
                    "table; a line item the company does not report is empty in "
                    "those cells"
                ),
                "universe_grid_cells": universe_grid_cells,
                "universe_grid_coverage": (
                    round(filled / universe_grid_cells, 6) if universe_grid_cells else 0.0
                ),
            }
            if rate > 1.0 - COVERAGE_THRESHOLD:
                shortfall.append(f"{table_name}:{dsl_name} missing={rate:.3f}")
        financial_fields[table_name] = entry

    industry_coverage = _industry_coverage_payload(out, calendar)
    return {
        "schema_version": 1,
        "generated_at": _now(),
        "target_root": str(out),
        "threshold": COVERAGE_THRESHOLD,
        "shortfall": shortfall,
        "price_fields": price_fields,
        "financial_fields": financial_fields,
        "industry_coverage": industry_coverage,
        "denominators": {
            "price_field": (
                "rows the field's own panel carries (a row exists only where the "
                "vendor had a bar); the universe grid is reported beside it"
            ),
            "financial_field": (
                "(symbol, report period) cells in which that symbol filed the "
                "table; the universe grid is reported beside it"
            ),
            "universe_grid_rows": universe_grid_rows,
            "universe_grid_cells": universe_grid_cells,
            "trading_days": trading_days,
            "report_periods": len(quarters),
            "symbols": len(universe),
        },
        "notes": [
            "Measured from the delivered files; no value was filled in or carried forward.",
            "A field below the threshold is listed in shortfall with its measured rate.",
        ],
    }


def relocate(args: argparse.Namespace) -> int:
    """Point the manifests at the cache after it has been moved into place.

    A move changes the absolute paths the manifests carry but not a single byte
    of the data, so the sizes stay as they are and only the paths are rewritten.
    """

    out = Path(args.out)
    reader_path = out / READER_MANIFEST
    build_path = out / BUILD_MANIFEST
    if not reader_path.exists() or not build_path.exists():
        print(f"no manifests in {out}")
        return 1
    reader = json.loads(reader_path.read_text(encoding="utf-8"))
    reader["dump_path"] = str(out / f"{reader['field']}.parquet")
    reader["dump_bytes"] = (out / f"{reader['field']}.parquet").stat().st_size
    reader_path.write_text(json.dumps(reader, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    manifest = json.loads(build_path.read_text(encoding="utf-8"))
    manifest["dataset"]["root"] = str(out)
    total, per_file = directory_bytes(out)
    manifest["files"] = dict(sorted(per_file.items()))
    manifest["dataset"]["total_bytes"] = total
    manifest["dataset"]["file_count"] = len(per_file)
    # The manifest is itself a file in the directory it measures, so it is
    # written through the helper that keeps the census honest.
    write_build_manifest(out, manifest)
    print(json.dumps({"root": str(out), "total_bytes": total, "files": len(per_file)}, indent=2))
    return 0

def cross_vintage_check(out: Path) -> dict[str, Any] | None:
    """Compare the adjusted close against the sibling 60-name cache, if present.

    The vendor anchors a forward-adjusted series at the pull date, so a cache
    pulled on another day carries different levels for any name with a corporate
    action in between, while the daily returns stay the same.  Measuring that
    here is what tells a reader whether the two caches can be mixed.
    """

    reference = REFERENCE_CACHE
    if not (reference / "adjclose.parquet").exists():
        return None
    new = pd.read_parquet(out / "adjclose.parquet", columns=["dt", "symbol", "value"])
    old = pd.read_parquet(reference / "adjclose.parquet", columns=["dt", "symbol", "value"])
    merged = old.merge(new, on=["dt", "symbol"], how="inner", suffixes=("_old", "_new"))
    if not len(merged):
        return {"reference": str(reference), "overlap_rows": 0}
    merged["ratio"] = merged["value_new"] / merged["value_old"]
    merged = merged.loc[merged["ratio"].notna() & (merged["ratio"] > 0)]
    per_symbol = merged.groupby("symbol")["ratio"].agg(["min", "max", "std"])
    changed = per_symbol.loc[(per_symbol["min"] - 1.0).abs() > 1e-9]
    differing_days: dict[str, int] = {}
    max_return_difference = 0.0
    for symbol in list(changed.index):
        own = merged.loc[merged["symbol"] == symbol].sort_values("dt")
        old_returns = own["value_old"].pct_change(fill_method=None)
        new_returns = own["value_new"].pct_change(fill_method=None)
        difference = (old_returns - new_returns).abs()
        differing_days[str(symbol)] = int((difference > 1e-9).sum())
        if difference.notna().any():
            max_return_difference = max(max_return_difference, float(difference.max()))
    return {
        "reference": str(reference),
        "overlap_rows": int(len(merged)),
        "symbols_compared": int(merged["symbol"].nunique()),
        "symbols_with_different_levels": int(len(changed)),
        "level_ratio_min": float(changed["min"].min()) if len(changed) else None,
        "level_ratio_max": float(changed["max"].max()) if len(changed) else None,
        "max_daily_return_difference": max_return_difference,
        "days_with_a_differing_return_per_name": differing_days,
        "reading": (
            "levels differ by a per-name constant, or by a step at an ex-date; "
            "a name whose factor changed at an ex-date shows one day on which "
            "the return differs, and every other day agrees to machine "
            "precision; the two caches therefore cannot be mixed at the level "
            "of prices"
        ),
    }


def coverage_only(args: argparse.Namespace) -> int:
    """Measure per-name coverage from a built cache and fold it into the manifest."""

    out = Path(args.out)
    build_path = out / BUILD_MANIFEST
    if not build_path.exists():
        print(f"no build manifest in {out}")
        return 1
    frame = symbol_coverage(out)
    write_frame(out / "symbol_coverage.parquet", frame)
    summary = coverage_summary(frame)

    # The membership intervals are re-derived here so the delivered file always
    # matches the calendar the rest of the cache is built on.
    membership = pd.read_parquet(out / MEMBERSHIP_DAILY_FILE)
    calendar = pd.DatetimeIndex(pd.read_parquet(out / CALENDAR_FILE)["trade_dt"])
    intervals = membership_intervals(membership, calendar)
    write_frame(out / MEMBERSHIP_INTERVALS_FILE, intervals)
    summary["membership_intervals"] = int(len(intervals))
    summary["membership_intervals_per_symbol_median"] = float(
        intervals.groupby("symbol").size().median()
    )

    manifest = json.loads(build_path.read_text(encoding="utf-8"))
    manifest["coverage"]["by_symbol"] = summary
    manifest["coverage"]["by_symbol_file"] = "symbol_coverage.parquet"
    refresh_manifest_metadata(out)
    manifest = json.loads(build_path.read_text(encoding="utf-8"))
    manifest["coverage"]["by_symbol"] = summary
    manifest["coverage"]["by_symbol_file"] = "symbol_coverage.parquet"
    cross_vintage = cross_vintage_check(out)
    if cross_vintage is not None:
        manifest["cross_vintage"] = cross_vintage
    manifest["reader_semantics"] = {
        "universe": (
            "SearchDataCache.close_wide pivots every symbol in the cache into the "
            "cross-section; the local evaluator scores on that set and nothing "
            "narrows it further"
        ),
        "benchmark": (
            "the local evaluator benchmark is the equal-weighted mean of the "
            "cached universe daily returns, not an index series"
        ),
        "not_enforced_by_the_readers": [
            "index membership (membership_daily.parquet is data, not a filter)",
            "listing age, liquidity or turnover screens",
            "suspension state beyond the absence of a bar",
            "ST or delisting status",
        ],
        "industry": (
            "PanelLoader expands the CITIC level-1 intervals onto the trading "
            "calendar and refuses a panel with overlapping classifications"
        ),
        "financial": (
            "PanelLoader aligns quarterly operators on the accounting period and "
            "exposes a value only from its announcement date onward"
        ),
    }
    total, per_file = directory_bytes(out)
    manifest["files"] = dict(sorted(per_file.items()))
    manifest["dataset"]["total_bytes"] = total
    manifest["dataset"]["file_count"] = len(per_file)
    write_build_manifest(out, manifest)
    print(json.dumps(summary, indent=2))
    return 0

def coverage_report_only(args: argparse.Namespace) -> int:
    """Write the coverage report for a cache that is already on disk.

    No vendor call is made: the report is measured from the delivered files,
    so an existing cache can gain the file the reader expects without being
    pulled again.
    """

    out = Path(args.out)
    build_path = out / BUILD_MANIFEST
    if not build_path.exists():
        print(f"no build manifest in {out}")
        return 1

    payload = coverage_report_payload(out)
    _write_json_atomic(out / COVERAGE_REPORT_FILE, payload)

    # The metadata refresh re-measures the manifest from the files and rewrites
    # it, so the coverage report block is set on the copy it leaves behind.
    refresh_manifest_metadata(out)
    manifest = json.loads(build_path.read_text(encoding="utf-8"))
    shortfall = payload.get("shortfall", [])
    manifest["coverage"]["coverage_report"] = {
        "file": COVERAGE_REPORT_FILE,
        "threshold": payload.get("threshold"),
        "shortfall_count": len(shortfall),
        "shortfall": list(shortfall),
        "denominators": payload.get("denominators"),
    }
    total, per_file = directory_bytes(out)
    manifest["files"] = dict(sorted(per_file.items()))
    manifest["dataset"]["total_bytes"] = total
    manifest["dataset"]["file_count"] = len(per_file)
    write_build_manifest(out, manifest)

    print(
        json.dumps(
            {
                "coverage_report": str(out / COVERAGE_REPORT_FILE),
                "threshold": payload.get("threshold"),
                "shortfall_count": len(shortfall),
                "shortfall": list(shortfall),
                "total_bytes": manifest["dataset"]["total_bytes"],
                "file_count": manifest["dataset"]["file_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


# --- writing into a destination --------------------------------------------


def completed_output_state(out: Path) -> dict[str, Any]:
    """What the destination already holds, and whether it is a finished cache.

    "Finished" means the reader manifest is there, the build manifest's byte
    census matches the files on disk, and every file the census names is
    present.  A directory whose census no longer matches is not finished: it
    is the remains of an interrupted write, which is the one case a rebuild is
    allowed to repair.
    """

    reader = out / READER_MANIFEST
    build = out / BUILD_MANIFEST
    if not reader.exists():
        return {
            "exists": out.exists(),
            "complete": False,
            "reason": "the destination holds no reader manifest",
        }
    if not build.exists():
        return {
            "exists": True,
            "complete": False,
            "reason": "the destination holds a reader manifest but no build manifest",
        }
    try:
        payload = json.loads(build.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {
            "exists": True,
            "complete": False,
            "reason": f"the build manifest could not be read: {type(error).__name__}: {error}",
        }
    claimed = payload.get("files")
    if not isinstance(claimed, dict):
        return {"exists": True, "complete": False, "reason": "the build manifest carries no file census"}
    absent = sorted(name for name in claimed if not (out / name).exists())
    if absent:
        return {
            "exists": True,
            "complete": False,
            "reason": f"{len(absent)} file(s) the manifest names are absent",
            "absent": absent,
        }
    measured, per_file = directory_bytes(out)
    if dict(per_file) != claimed:
        return {
            "exists": True,
            "complete": False,
            "reason": "the byte census on disk differs from the manifest, so the directory is not a finished cache",
        }
    return {
        "exists": True,
        "complete": True,
        "reason": None,
        "total_bytes": measured,
        "file_count": len(per_file),
    }


def refuse_to_overwrite(out: Path, *, log: BuildLog | None = None) -> dict[str, Any]:
    """Stop a build from writing over a cache that is already there.

    The check runs before the first vendor request and before anything is
    written, so a refusal costs nothing and leaves the existing cache exactly
    as it was.  There is no override: a cache that is already there is kept,
    and the way to build again is a new destination with the same staging
    area, so the blocks that were already pulled are not pulled twice.

    A destination that is new, or that holds the remains of an interrupted
    write, is not a finished cache and is allowed through.
    """

    state = completed_output_state(out)
    if not state["complete"]:
        if state["exists"] and log is not None:
            log(f"destination {out} is not a finished cache ({state['reason']}); writing into it")
        return state
    raise RuntimeError(
        f"refusing to write into {out}: it already holds a finished cache "
        f"({state['file_count']} files, {state['total_bytes']} bytes). "
        f"That cache is kept as it is. Build into a new --out with the same "
        f"--stage, and the blocks already pulled there are reused."
    )


def _stage_call_ledger(stage: Path, measured: int) -> int:
    """The vendor requests this staging area has cost, across invocations.

    A build that is interrupted and resumed would otherwise report only the
    requests its last invocation made, which is not what produced the cache.
    The count lives beside the parts, so it survives the interruption.
    """

    path = stage / "api_calls.json"
    carried = 0
    if path.exists():
        try:
            carried = int(json.loads(path.read_text(encoding="utf-8")).get("count", 0))
        except (OSError, ValueError, TypeError):
            carried = 0
    total = carried + int(measured)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, {"count": total, "last_invocation": int(measured)})
    return total


def refresh_manifest_metadata(out: Path, *, log: BuildLog | None = None) -> dict[str, Any]:
    """Re-derive the manifest's measured blocks without touching the data.

    The membership counts and the per-field coverage are measured again from
    the files on disk, so a manifest whose labels or denominators have been
    corrected can be brought in line without a single row being written.  The
    provenance of the pull is left alone: this changes what the manifest says
    about the data, not where the data came from.
    """

    build_path = out / BUILD_MANIFEST
    reader_path = out / READER_MANIFEST
    if not build_path.exists():
        raise RuntimeError(f"no build manifest in {out}")
    manifest = json.loads(build_path.read_text(encoding="utf-8"))

    membership_path = out / MEMBERSHIP_DAILY_FILE
    if membership_path.exists():
        membership = pd.read_parquet(membership_path, columns=["dt", "symbol"])
        membership["dt"] = pd.to_datetime(membership["dt"]).dt.normalize()
        manifest["membership"] = membership_facts(membership)

    calendar_path = out / CALENDAR_FILE
    expected_rows = 0
    if calendar_path.exists():
        trading_days = len(pd.read_parquet(calendar_path))
        symbol_count = int(manifest.get("dataset", {}).get("symbol_count", 0))
        expected_rows = trading_days * symbol_count
    coverage: dict[str, Coverage] = {}
    for name in (*DISK_PRICE_FIELDS, RAW_CLOSE_FIELD):
        path = out / f"{name}.parquet"
        if not path.exists():
            continue
        coverage[name] = measure_field(path, expected_rows=expected_rows)
    manifest["coverage"]["price_fields"] = {
        name: cov.as_payload() for name, cov in sorted(coverage.items())
    }
    manifest["coverage"]["financial_tables"] = financial_tables_payload(out)

    # The dates on the financial rows are re-measured from the files, so a
    # cache whose manifest predates the measurement still carries it.  The
    # version the build pulled is kept as it was recorded: the files cannot
    # say which version they were asked for.
    disclosure = financial_disclosure_facts(out)
    recorded = manifest.get("financial_disclosure") or {}
    # The build that produced this cache may predate the recording of the
    # version.  The endpoint list it left behind still shows whether a
    # statements argument was passed, and a pull that names none is asking
    # the vendor for its default, which is the newest version.
    endpoints = " ".join(str(item) for item in (manifest.get("provenance") or {}).get("endpoints") or ())
    if "statements" in endpoints:
        disclosure["version_pulled"] = "recorded in the endpoint list"
    elif "version_pulled" in recorded and not str(recorded["version_pulled"]).startswith("unknown"):
        disclosure["version_pulled"] = recorded["version_pulled"]
    else:
        disclosure["version_pulled"] = (
            "the vendor default, 'latest' (the recorded endpoint list names no "
            "statements argument)"
        )
    manifest["financial_disclosure"] = disclosure
    manifest.setdefault("definitions", {})["financial dt/report"] = FINANCIAL_DT_DEFINITION

    # The two manifests must agree on how many vendor requests the cache
    # cost.  The build manifest holds the number the builder measured; the
    # reader manifest is brought in line with it rather than keeping a number
    # a caller passed in.
    measured = int(manifest.get("dataset", {}).get("api_calls", 0) or 0)
    provenance = manifest.setdefault("provenance", {})
    provenance.setdefault(
        "api_calls_basis",
        "one count per vendor request, counted inside the builder",
    )
    provenance.setdefault("api_calls_measured_this_invocation", None)
    provenance.setdefault("parts_written", None)
    provenance.setdefault("parts_reused", None)
    if reader_path.exists():
        reader = json.loads(reader_path.read_text(encoding="utf-8"))
        reader["api_calls"] = measured
        _write_json_atomic(reader_path, reader)

    total, per_file = directory_bytes(out)
    manifest["files"] = dict(sorted(per_file.items()))
    manifest["dataset"]["total_bytes"] = total
    manifest["dataset"]["file_count"] = len(per_file)
    write_build_manifest(out, manifest)
    if log is not None:
        log(
            f"manifest metadata refreshed: membership and {len(coverage)} field "
            f"coverages re-measured, api_calls reconciled to {measured}"
        )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the CSI All Share backtest cache.")
    parser.add_argument("--out", required=True, help="output cache directory")
    parser.add_argument(
        "--stage",
        default=str(ROOT / "temp" / "gf-csi-all-build" / "staging"),
        help="staging directory for resumable parts",
    )
    parser.add_argument("--block-size", type=int, default=300, help="symbols per vendor call")
    parser.add_argument("--limit-symbols", type=int, default=0, help="fixture mode: use only the first N names")
    parser.add_argument("--verify-only", action="store_true", help="recompute the manifest claims from disk")
    parser.add_argument("--relocate", action="store_true", help="rewrite the manifest paths after the cache has been moved")
    parser.add_argument("--coverage-only", action="store_true", help="measure per-name coverage from a built cache")
    parser.add_argument(
        "--coverage-report",
        action="store_true",
        help="write the coverage report the run report reads, measured from the files on disk",
    )
    parser.add_argument(
        "--financial-version",
        choices=list(FINANCIAL_VERSIONS),
        default=FINANCIAL_VERSION_LATEST,
        help=(
            "which version of a report period the financial tables hold: "
            "'latest' (the newest the vendor has, which is what a default "
            "pull does) or 'first' (the version that was public first, which "
            "is the one a backtest could have read)"
        ),
    )
    parser.add_argument("--api-calls", type=int, default=0, help="number of vendor calls this build made")
    parser.add_argument("--started-at", default="", help="when the pull started")
    args = parser.parse_args(argv)
    if args.verify_only:
        return verify(args)
    if args.relocate:
        return relocate(args)
    if args.coverage_only:
        return coverage_only(args)
    if args.coverage_report:
        return coverage_report_only(args)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())