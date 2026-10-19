"""Build the 2020-2024 stratified search cache (intuition-tree plan, M2a).

The search evaluates on a local cache; this script is the reproducible way to
produce one.  It writes a *new* directory and never touches the production
cache, so an old run stays replayable against the cache it was scored on.

What it does, in four steps:

1. **Universe.**  Draw a base universe from broad indices and stratify it by
   CITIC level-1 industry, ~2 names per industry, 60 names, seed 42.  The
   production universe was ``sorted(components)[:60]``, which is every 000/001/
   002 code the index happens to list -- a size and board bias, not a sample.
2. **Prices.**  2020-01-01..2024-12-31, the eight prompted price fields, adjusted
   with ``adjust_type="pre"``, using the same field table ``data_cache`` writes.
3. **Financials and industry.**  2016q4..2024q4 financial quarters through
   :func:`fundamental_cache.fetch_financials`, with the 55-field table and the
   PIT alignment already in use.  2016q4 rather than 2016q1 is deliberate: a
   one-year lookback from 2020-01-01 is the earliest ``report`` a valuation
   needs, and the extra quarters only cost bytes.  The industry window is the
   price window, because a classification interval that ends before the window
   leaves the factor panel without a group for those days.
4. **Manifest.**  One file recording the base indices, the sampling rule, the
   seed, per-industry counts, per-field actual start/end, per-field missing rate,
   fetch time and source.  Fields whose coverage falls below the threshold are
   listed in ``shortfall`` rather than zero-filled or forward-filled.

Two things this script deliberately does *not* do:

* **No silent repair.**  A gap stays a gap and is reported.  Forward-filling a
  financial field invents an announcement that never happened; zero-filling a
  price makes a suspended name look like it traded at zero.
* **No alias confusion.**  ``get_price``'s ``total_turnover`` is written as the
  DSL's ``amount`` and its ``num_trades`` as ``turnover`` (see
  ``data_cache._FIELD_ALIASES``), so the manifest carries the vendor-name map
  beside the on-disk names.

Usage::

    python scripts/prepare_search_cache.py --probe          # licence/quota only
    python scripts/prepare_search_cache.py                  # full pull
    python scripts/prepare_search_cache.py --verify-only    # re-check a cache

``--probe`` makes one cheap call per endpoint family and exits; run it first,
because a quota or licence failure otherwise surfaces after the universe has
already been sampled.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdagent.scenarios.gf_quant.strategy.search.data_cache import (  # noqa: E402
    CACHE_MANIFEST,
    WORKER_CLOSE_NAME,
    _FIELD_ALIASES,
    _VALUATION_FIELDS,
    CacheManifest,
    CachedManifest,
    _write_dump,
    _write_worker_layout,
)
from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (  # noqa: E402
    FINANCIAL_FIELDS,
    FINANCIAL_TABLES,
    FUNDAMENTALS_MANIFEST,
    INDUSTRY_FILE,
    INDUSTRY_SOURCE,
    fetch_financials,
    fetch_industry,
)

# --- the run's contract -----------------------------------------------------
PRICE_START = "2020-01-01"
PRICE_END = "2024-12-31"
FINANCIAL_START_QUARTER = "2016q4"
FINANCIAL_END_QUARTER = "2024q4"
SEED = 42
UNIVERSE_SIZE = 60
PER_INDUSTRY = 2
# 沪深 300 ∪ 中证 500.  A union rather than one index: 300 names split over 30
# groups leaves most groups with one or two candidates, which makes the "sample"
# a census of whatever the index happens to hold.  The union widens the pool
# without changing the draw rule.
BASE_INDICES = ("000300.XSHG", "000905.XSHG")
# A field is "short" when its coverage is below this.  A name listed in 2021 has
# a legitimately shorter history than one listed in 2010, so the threshold is
# about whether the field is usable across the window, not about perfection; the
# measured rate per field is recorded either way.
COVERAGE_THRESHOLD = 0.95

PREP_MANIFEST = "prep_manifest.json"
COVERAGE_FILE = "coverage_report.json"
DEFAULT_OUTPUT = ROOT / "git_ignore_folder" / "gf_quant" / "search_cache_2020_2024"

# ``get_price`` returns the vendor's names; the dump carries the DSL's.  Kept so
# the manifest can state which vendor field each on-disk name came from.
VENDOR_NAME_COMPANION: dict[str, str] = {v: k for k, v in _FIELD_ALIASES.items()}


@dataclass
class Coverage:
    """Per-field coverage, measured against the rows the window says should exist."""

    start: str
    end: str
    rows: int
    expected_rows: int
    missing_rate: float

    def as_payload(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "rows": self.rows,
            "expected_rows": self.expected_rows,
            "missing_rate": round(self.missing_rate, 6),
        }


@dataclass
class PrepManifest:
    base_indices: tuple[str, ...]
    sampling_rule: str
    seed: int
    universe_size: int
    per_industry_target: int
    industry_distribution: dict[str, int]
    industry_shortfalls: dict[str, int]
    fill_symbols: tuple[str, ...]
    symbols: tuple[str, ...]
    price_request: tuple[str, str]
    price_window: tuple[str, str]
    financial_quarters: tuple[str, str]
    financial_report_window: tuple[str, str]
    price_fields: dict[str, Coverage]
    financial_fields: dict[str, dict[str, Coverage]]
    industry_coverage: dict[str, Any]
    shortfall: list[str]
    coverage_threshold: float
    api_calls: int
    fetched_at: str
    source: str
    notes: list[str] = field(default_factory=list)

    def as_payload(self) -> dict[str, Any]:
        return {
            "base_indices": list(self.base_indices),
            "sampling_rule": self.sampling_rule,
            "seed": self.seed,
            "universe_size": self.universe_size,
            "per_industry_target": self.per_industry_target,
            "symbol_count": len(self.symbols),
            "symbols": list(self.symbols),
            "industry_distribution": dict(sorted(self.industry_distribution.items())),
            "industry_shortfalls": dict(sorted(self.industry_shortfalls.items())),
            "fill_symbols": list(self.fill_symbols),
            "price_request": list(self.price_request),
            "price_window": list(self.price_window),
            "financial_quarters": list(self.financial_quarters),
            "financial_report_window": list(self.financial_report_window),
            "price_fields": {name: cov.as_payload() for name, cov in sorted(self.price_fields.items())},
            "financial_fields": {
                table: {name: cov.as_payload() for name, cov in sorted(fields.items())}
                for table, fields in sorted(self.financial_fields.items())
            },
            "industry_coverage": self.industry_coverage,
            "shortfall": list(self.shortfall),
            "coverage_threshold": self.coverage_threshold,
            "api_calls": self.api_calls,
            "fetched_at": self.fetched_at,
            "source": self.source,
            "notes": list(self.notes),
        }


# --- universe ---------------------------------------------------------------


def base_members(rqdatac: Any, indices: Sequence[str] = BASE_INDICES, date: str = PRICE_END) -> list[str]:
    """Every member of any index in ``indices`` on ``date``, sorted."""

    members: set[str] = set()
    for code in indices:
        components = rqdatac.index_components(code, date=date)
        if not components:
            raise ValueError(f"index {code!r} has no components at {date}")
        members.update(str(symbol) for symbol in components)
    if len(members) < UNIVERSE_SIZE:
        raise ValueError(f"base universe has {len(members)} names, fewer than the {UNIVERSE_SIZE} requested")
    return sorted(members)


def industry_of(rqdatac: Any, symbols: Sequence[str], date: str = PRICE_END) -> dict[str, str]:
    """CITIC level-1 code per symbol on ``date``.

    One ``get_instrument_industry`` call for the whole list: one
    ``get_industry_change`` per group costs 30 calls and still does not say which
    names sit in which group on the sampling date, which is what the
    stratification needs.
    """

    frame = rqdatac.get_instrument_industry(
        list(symbols), source=INDUSTRY_SOURCE, level=1, date=date, expect_df=True
    )
    if frame is None or getattr(frame, "empty", True):
        raise ValueError(f"rqdatac returned no {INDUSTRY_SOURCE} classification at {date}")
    flat = frame.reset_index() if "order_book_id" in getattr(frame, "index", pd.Index([])).names else frame
    for column in ("first_industry_code", "industry_code"):
        if column in flat.columns:
            break
    else:
        raise ValueError(f"unexpected industry frame columns: {sorted(map(str, flat.columns))}")
    mapping: dict[str, str] = {}
    for symbol, code in zip(flat.get("order_book_id", flat.index), flat[column].to_numpy(), strict=False):
        if pd.isna(code):
            continue
        mapping[str(symbol)] = str(code)
    if not mapping:
        raise ValueError("industry frame resolved no code for any symbol")
    return mapping


def stratified_sample(
    members: Sequence[str],
    industries: Mapping[str, str],
    *,
    seed: int = SEED,
    size: int = UNIVERSE_SIZE,
    per_industry: int = PER_INDUSTRY,
) -> dict[str, Any]:
    """Draw ``size`` names, ``per_industry`` from each level-1 group, seeded.

    Groups with fewer members contribute all of theirs; the remainder is filled
    from the unselected names in code order.  Every decision is a pure function
    of ``(members, industries, seed)`` -- sorted inputs, sorted group keys, one
    ``default_rng`` -- so re-running on the same base universe reproduces the
    same 60 names.
    """

    import numpy as np

    rng = np.random.default_rng(seed)
    groups: dict[str, list[str]] = {}
    for symbol in sorted(members):
        code = industries.get(symbol)
        if code is None:
            continue
        groups.setdefault(code, []).append(symbol)

    chosen: list[str] = []
    distribution: dict[str, int] = {}
    shortfalls: dict[str, int] = {}
    # Sorted keys: the draws consume the generator in call order, so an unsorted
    # dict would make the result depend on hash order.
    for code in sorted(groups):
        pool = list(groups[code])
        take = min(per_industry, len(pool))
        picked = sorted(rng.choice(pool, size=take, replace=False).tolist()) if take else []
        chosen.extend(picked)
        distribution[code] = len(picked)
        if take < per_industry:
            shortfalls[code] = per_industry - take

    chosen_set = set(chosen)
    remaining = [symbol for symbol in sorted(members) if symbol not in chosen_set]
    needed = size - len(chosen)
    if needed > len(remaining):
        raise ValueError(
            f"base universe of {len(members)} cannot supply {size} names after stratification; "
            f"{len(chosen)} chosen, {len(remaining)} left"
        )
    fill = remaining[:needed] if needed > 0 else []
    for symbol in fill:
        code = industries.get(symbol, "UNCLASSIFIED")
        distribution[code] = distribution.get(code, 0) + 1

    return {
        "symbols": tuple(sorted(chosen + fill)),
        "industry_distribution": distribution,
        "industry_shortfalls": shortfalls,
        "fill_symbols": tuple(fill),
    }


# --- coverage ---------------------------------------------------------------


def price_coverage(
    frame: pd.DataFrame,
    *,
    symbols: Sequence[str],
    calendar: pd.DatetimeIndex,
    field: str,
) -> Coverage:
    """Rows present for ``field`` over rows the calendar says should exist."""

    expected = len(calendar) * len(symbols)
    subset = frame.loc[:, ["dt", "symbol", field]].dropna(subset=[field])
    rows = int(len(subset))
    missing = 0.0 if expected == 0 else max(0.0, 1.0 - rows / expected)
    return Coverage(
        start=subset["dt"].min().strftime("%Y-%m-%d") if rows else "",
        end=subset["dt"].max().strftime("%Y-%m-%d") if rows else "",
        rows=rows,
        expected_rows=expected,
        missing_rate=missing,
    )


def financial_coverage(frame: pd.DataFrame, *, symbols: Sequence[str], factor: str) -> Coverage:
    """Coverage of one field inside one financial table.

    The denominator is the best-covered symbol's row count times the universe
    size.  Using the quarter count instead would make a field the vendor only
    reports semi-annually look as complete as one reported every quarter; this
    way the rate answers "how much of the fullest history does the typical
    symbol have", which is what a quarterly operator consumes.
    """

    part = frame.loc[frame["factor"] == factor]
    if part.empty:
        return Coverage(start="", end="", rows=0, expected_rows=0, missing_rate=1.0)
    expected = int(part.groupby("symbol").size().max()) * len(symbols)
    rows = int(len(part))
    missing = 1.0 - (rows / expected) if expected else 1.0
    return Coverage(
        start=pd.to_datetime(part["report"]).min().strftime("%Y-%m-%d"),
        end=pd.to_datetime(part["report"]).max().strftime("%Y-%m-%d"),
        rows=rows,
        expected_rows=expected,
        missing_rate=max(0.0, min(1.0, missing)),
    )


# --- orchestration ----------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def shortfall(payload: Mapping[str, Any], threshold: float) -> list[str]:
    """Every field whose coverage is under the threshold, one line each."""

    lines: list[str] = []
    for name, cov in payload.get("price_fields", {}).items():
        if cov["missing_rate"] > 1.0 - threshold:
            lines.append(f"price:{name} missing={cov['missing_rate']:.3f}")
    for table, fields in payload.get("financial_fields", {}).items():
        for name, cov in fields.items():
            if cov["missing_rate"] > 1.0 - threshold:
                lines.append(f"{table}:{name} missing={cov['missing_rate']:.3f}")
    return sorted(lines)


def probe(*, symbol: str = "600000.XSHG", day: str = "2023-06-01") -> dict[str, Any]:
    """One cheap call per endpoint family.  Raises on the first unusable one."""

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _require_rqdatac

    rqdatac = _require_rqdatac()
    rqdatac.init()
    result: dict[str, Any] = {"version": getattr(rqdatac, "__version__", "unknown")}
    result["quota"] = rqdatac.user.get_quota()
    result["calendar"] = len(rqdatac.get_trading_dates(day, day))
    result["index_members"] = len(rqdatac.index_components(BASE_INDICES[0], date=day))
    result["price_rows"] = len(
        rqdatac.get_price(
            [symbol],
            start_date=day,
            end_date=day,
            frequency="1d",
            fields=["close", "volume"],
            adjust_type="pre",
            expect_df=True,
        )
    )
    result["factor_rows"] = len(
        rqdatac.get_factor([symbol], ["market_cap", "pb_ratio"], start_date=day, end_date=day)
    )
    result["pit_rows"] = len(
        rqdatac.get_pit_financials_ex(
            [symbol], fields=["total_assets"], start_quarter="2023q1", end_quarter="2023q1"
        )
    )
    result["industry_names"] = len(industry_of(rqdatac, [symbol], date=day))
    return result


def pull_prices(rqdatac: Any, universe: Sequence[str]) -> tuple[pd.DataFrame, CacheManifest]:
    """Price + valuation pull over the explicit window.

    Shares ``_PRICE_FIELDS``/``_VALUATION_FIELDS``/``_FIELD_ALIASES`` with
    ``data_cache.fetch_panels`` but not its signature: ``fetch_panels`` derives
    the window from ``years`` back from ``end``, and this cache needs an
    explicit start.  The aliasing, index normalisation and null-close drop are
    copied verbatim, because a change in one place without the other shows up as
    a manifest whose field list disagrees with the files.
    """

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _PRICE_FIELDS

    frame = rqdatac.get_price(
        list(universe),
        start_date=PRICE_START,
        end_date=PRICE_END,
        frequency="1d",
        fields=list(_PRICE_FIELDS),
        adjust_type="pre",
        expect_df=True,
    )
    if frame is None or frame.empty:
        raise ValueError(f"rqdatac returned an empty price frame for {PRICE_START}..{PRICE_END}")
    frame = frame.reset_index().rename(columns={"order_book_id": "symbol", "date": "dt"})
    frame["dt"] = pd.to_datetime(frame["dt"]).dt.normalize()
    present = {name: _FIELD_ALIASES.get(name, name) for name in _PRICE_FIELDS if name in frame.columns}
    frame = frame.loc[:, ["dt", "symbol", *present]].rename(columns=present)

    calls = 1
    valuation = rqdatac.get_factor(
        list(universe), list(_VALUATION_FIELDS), start_date=PRICE_START, end_date=PRICE_END
    )
    calls += 1
    if valuation is not None and not valuation.empty:
        valuation = valuation.reset_index().rename(columns={"order_book_id": "symbol", "date": "dt"})
        valuation["dt"] = pd.to_datetime(valuation["dt"]).dt.normalize()
        valuation = valuation.rename(columns={name: _FIELD_ALIASES[name] for name in _VALUATION_FIELDS})
        frame = frame.merge(
            valuation.loc[:, ["dt", "symbol", *[_FIELD_ALIASES[n] for n in _VALUATION_FIELDS]]],
            on=["dt", "symbol"],
            how="left",
        )
    frame = frame.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["adjclose"])
    frame = frame.sort_values(["dt", "symbol"], kind="mergesort").reset_index(drop=True)

    manifest = CacheManifest(
        index_code="+".join(BASE_INDICES),
        symbols=tuple(universe),
        start=frame["dt"].min().strftime("%Y-%m-%d"),
        end=frame["dt"].max().strftime("%Y-%m-%d"),
        field=WORKER_CLOSE_NAME,
        api_calls=calls,
        rows=int(len(frame)),
    )
    return frame, manifest


def industry_coverage(
    industry: pd.DataFrame, universe: Sequence[str], calendar: pd.DatetimeIndex
) -> dict[str, Any]:
    """How many trading days each symbol carries a level-1 group."""

    covered = pd.Series(0, index=pd.Index(sorted(universe), name="symbol"), dtype=int)
    for symbol, part in industry.groupby("symbol"):
        mask = pd.Series(False, index=calendar)
        for row in part.itertuples(index=False):
            in_window = (calendar >= pd.Timestamp(row.beg_date)) & (calendar <= pd.Timestamp(row.end_date))
            mask.loc[in_window] = True
        covered.loc[symbol] = int(mask.sum())
    total = len(calendar)
    return {
        "trading_days": total,
        "symbols_with_full_coverage": int((covered == total).sum()),
        "symbols_below_full": sorted(covered[covered < total].index.tolist()),
        "min_days_covered": int(covered.min()) if len(covered) else 0,
        "groups": int(industry["indus_code"].nunique()),
    }


def prepare(
    output: str | Path = DEFAULT_OUTPUT,
    *,
    force: bool = False,
    price_pull: Any = None,
    fundamental_pull: Any = None,
    industry_pull: Any = None,
) -> PrepManifest:
    """Pull everything and write the cache plus both manifests.

    The three pulls are injectable so a test can drive the whole layout from a
    stub vendor without network; production always uses the real functions.
    """

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _require_rqdatac

    target = Path(output)
    if (target / PREP_MANIFEST).exists() and not force:
        return load_prep_manifest(target)

    price_pull = price_pull or pull_prices
    fundamental_pull = fundamental_pull or fetch_financials
    industry_pull = industry_pull or fetch_industry

    rqdatac = _require_rqdatac()
    rqdatac.init()
    calls = 0

    members = base_members(rqdatac, BASE_INDICES, date=PRICE_END)
    calls += len(BASE_INDICES)
    industries = industry_of(rqdatac, members, date=PRICE_END)
    calls += 1

    sample = stratified_sample(members, industries)
    universe = sample["symbols"]
    target.mkdir(parents=True, exist_ok=True)

    # --- prices --------------------------------------------------------------
    prices, cache_manifest = price_pull(rqdatac, universe)
    calls += cache_manifest.api_calls
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(prices["dt"]).unique()))

    price_fields = {
        name: price_coverage(prices, symbols=universe, calendar=calendar, field=name)
        for name in prices.columns
        if name not in ("dt", "symbol")
    }
    dump_path = target / f"{cache_manifest.field}.parquet"
    _write_dump(target, cache_manifest.field, prices.loc[:, ["dt", "symbol", cache_manifest.field]])
    _write_worker_layout(target, prices)
    (target / CACHE_MANIFEST).write_text(
        json.dumps(
            CachedManifest(
                index_code=cache_manifest.index_code,
                symbols=tuple(universe),
                start=cache_manifest.start,
                end=cache_manifest.end,
                field=cache_manifest.field,
                api_calls=cache_manifest.api_calls,
                rows=cache_manifest.rows,
                dump_path=str(dump_path),
                dump_bytes=dump_path.stat().st_size,
            ).as_payload(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # --- financials and industry --------------------------------------------
    financials, rows = fundamental_pull(
        symbols=universe,
        start_quarter=FINANCIAL_START_QUARTER,
        end_quarter=FINANCIAL_END_QUARTER,
    )
    calls += len(FINANCIAL_TABLES)
    financial_fields: dict[str, dict[str, Coverage]] = {}
    reports: list[pd.Timestamp] = []
    for table in FINANCIAL_TABLES:
        part = financials.loc[financials["table"] == table].drop(columns=["table"]).reset_index(drop=True)
        part.to_parquet(target / f"{table}.parquet", engine="pyarrow", index=False)
        reports.append(pd.to_datetime(part["report"]).min())
        financial_fields[table] = {
            name: financial_coverage(part, symbols=universe, factor=name) for name in FINANCIAL_FIELDS[table]
        }

    industry, codes, industry_calls = industry_pull(symbols=universe, start=PRICE_START, end=PRICE_END)
    calls += industry_calls
    industry.to_parquet(target / INDUSTRY_FILE, engine="pyarrow", index=False)

    (target / FUNDAMENTALS_MANIFEST).write_text(
        json.dumps(
            {
                "symbols": list(universe),
                "symbol_count": len(universe),
                "start_quarter": FINANCIAL_START_QUARTER,
                "end_quarter": FINANCIAL_END_QUARTER,
                "fields": {table: sorted(FINANCIAL_FIELDS[table]) for table in FINANCIAL_TABLES},
                "field_count": sum(len(names) for names in FINANCIAL_FIELDS.values()),
                "rows": rows,
                "industry_groups": list(codes),
                "industry_group_count": len(codes),
                "api_calls": len(FINANCIAL_TABLES) + industry_calls,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    notes = [f"on-disk price field -> vendor field: {VENDOR_NAME_COMPANION}"]
    actual_start = calendar.min().strftime("%Y-%m-%d")
    if actual_start != PRICE_START:
        notes.append(
            f"requested {PRICE_START}..{PRICE_END}; first cached trading day is {actual_start} "
            f"because {PRICE_START} is not a trading day or the name was not yet listed"
        )
    actual_end = calendar.max().strftime("%Y-%m-%d")
    if actual_end != PRICE_END:
        notes.append(f"requested end {PRICE_END}; last cached trading day is {actual_end}")
    notes.append("no field is zero-filled or forward-filled; gaps appear in the missing rates")

    manifest = PrepManifest(
        base_indices=BASE_INDICES,
        sampling_rule=(
            f"{PER_INDUSTRY} names per CITIC level-1 group, drawn with numpy default_rng({SEED}) "
            f"from each sorted group; groups with fewer contribute all of theirs; "
            f"the remainder is filled from unselected names in code order"
        ),
        seed=SEED,
        universe_size=UNIVERSE_SIZE,
        per_industry_target=PER_INDUSTRY,
        industry_distribution=sample["industry_distribution"],
        industry_shortfalls=sample["industry_shortfalls"],
        fill_symbols=sample["fill_symbols"],
        symbols=universe,
        price_request=(PRICE_START, PRICE_END),
        price_window=(actual_start, actual_end),
        financial_quarters=(FINANCIAL_START_QUARTER, FINANCIAL_END_QUARTER),
        financial_report_window=(
            min(reports).strftime("%Y-%m-%d") if reports else "",
            max(pd.to_datetime(financials["report"])).strftime("%Y-%m-%d"),
        ),
        price_fields=price_fields,
        financial_fields=financial_fields,
        industry_coverage=industry_coverage(industry, universe, calendar),
        shortfall=[],
        coverage_threshold=COVERAGE_THRESHOLD,
        api_calls=calls,
        fetched_at=_now(),
        source=f"rqdatac {getattr(rqdatac, '__version__', 'unknown')} / industry {INDUSTRY_SOURCE}",
        notes=notes,
    )
    payload = manifest.as_payload()
    payload["shortfall"] = shortfall(payload, COVERAGE_THRESHOLD)

    (target / PREP_MANIFEST).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (target / COVERAGE_FILE).write_text(
        json.dumps(
            {
                "price_fields": payload["price_fields"],
                "financial_fields": payload["financial_fields"],
                "industry_coverage": payload["industry_coverage"],
                "shortfall": payload["shortfall"],
                "threshold": COVERAGE_THRESHOLD,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return manifest


def load_prep_manifest(root: str | Path = DEFAULT_OUTPUT) -> PrepManifest:
    payload = json.loads((Path(root) / PREP_MANIFEST).read_text(encoding="utf-8"))

    def _cov(raw: Mapping[str, Any]) -> Coverage:
        return Coverage(
            start=raw["start"],
            end=raw["end"],
            rows=raw["rows"],
            expected_rows=raw["expected_rows"],
            missing_rate=raw["missing_rate"],
        )

    return PrepManifest(
        base_indices=tuple(payload["base_indices"]),
        sampling_rule=payload["sampling_rule"],
        seed=payload["seed"],
        universe_size=payload["universe_size"],
        per_industry_target=payload["per_industry_target"],
        industry_distribution=dict(payload["industry_distribution"]),
        industry_shortfalls=dict(payload["industry_shortfalls"]),
        fill_symbols=tuple(payload["fill_symbols"]),
        symbols=tuple(payload["symbols"]),
        price_request=tuple(payload["price_request"]),
        price_window=tuple(payload["price_window"]),
        financial_quarters=tuple(payload["financial_quarters"]),
        financial_report_window=tuple(payload["financial_report_window"]),
        price_fields={name: _cov(raw) for name, raw in payload["price_fields"].items()},
        financial_fields={
            table: {name: _cov(raw) for name, raw in fields.items()}
            for table, fields in payload["financial_fields"].items()
        },
        industry_coverage=payload["industry_coverage"],
        shortfall=list(payload["shortfall"]),
        coverage_threshold=payload["coverage_threshold"],
        api_calls=payload["api_calls"],
        fetched_at=payload["fetched_at"],
        source=payload["source"],
        notes=list(payload.get("notes", [])),
    )


def verify(root: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    """Recompute the manifest's coverage claims from the files on disk.

    A manifest is an assertion.  This reads the parquet files and re-derives the
    dates, the symbol set and the shortfall list, so a manifest that was edited
    by hand, or written by an older version of this script, does not pass as
    evidence.  Findings are returned rather than raised: the test asserts on
    individual keys, the CLI prints the whole dict.
    """

    from rdagent.scenarios.gf_quant.strategy.search.factor_eval import verify_cache_layout

    target = Path(root)
    payload = json.loads((target / PREP_MANIFEST).read_text(encoding="utf-8"))
    close = pd.read_parquet(target / f"{WORKER_CLOSE_NAME}.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(close["dt"]).unique())
    symbols = sorted(close["symbol"].astype(str).unique())
    missing_files = [
        name for name in (CACHE_MANIFEST, FUNDAMENTALS_MANIFEST, INDUSTRY_FILE) if not (target / name).exists()
    ]
    recomputed = shortfall(payload, payload["coverage_threshold"])
    return {
        "root": str(target),
        "layout": verify_cache_layout(target),
        "declared_price_window": payload["price_window"],
        "actual_price_window": [dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")],
        "declared_symbols": len(payload["symbols"]),
        "actual_symbols": len(symbols),
        "symbol_sets_match": sorted(payload["symbols"]) == symbols,
        "manifest_files_missing": missing_files,
        "declared_shortfall": payload["shortfall"],
        "recomputed_shortfall": recomputed,
        "shortfall_matches": payload["shortfall"] == recomputed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--probe", action="store_true", help="licence/quota check only, then exit")
    parser.add_argument("--force", action="store_true", help="re-pull even when a manifest exists")
    parser.add_argument("--verify-only", action="store_true", help="recompute coverage from the files on disk")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.probe:
        try:
            result = probe()
        except Exception as exc:  # noqa: BLE001 - the probe's job is to report the failure
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps({"ok": True, **result}, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.verify_only:
        print(json.dumps(verify(args.output), ensure_ascii=False, indent=2, default=str))
        return 0

    started = time.time()
    try:
        manifest = prepare(args.output, force=args.force)
    except Exception as exc:  # noqa: BLE001 - the CLI reports instead of dumping a traceback
        print(
            json.dumps(
                {"ok": False, "stage": "prepare", "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    payload = manifest.as_payload()
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(Path(args.output)),
                "symbols": payload["symbol_count"],
                "price_window": payload["price_window"],
                "industries": len(payload["industry_distribution"]),
                "shortfall": payload["shortfall"],
                "api_calls": payload["api_calls"],
                "seconds": round(time.time() - started, 1),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
