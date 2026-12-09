"""Build the 2020-2024 search cache (intuition-tree plan, M2a).

The search evaluates on a local cache; this script is the reproducible way to
produce one.  It writes the cache it is pointed at, and every write goes
through :func:`replace_target`, which is preceded by a same-tree backup and a
staged-copy check; ``--out`` redirects the whole run to another directory.

**The sixty-name sample this script used to draw is retired.**  The cache a run
reads is the full-index one, built by ``scripts/build_csi_all_share_cache.py``:
a sample of sixty names is a slice of the market, and a run scored on a slice
cannot be compared with a run scored on the whole of it.  The command therefore
draws no universe of its own -- it refuses to build unless it is handed one
explicitly -- and the cache it once wrote into production is left on disk and
still readable, but is no longer written.

What it does, in four steps:

1. **Universe.**  The helper draws a base universe from broad indices and
   stratifies it by CITIC level-1 industry, ~2 names per industry, 60 names,
   seed 42.  The command does not use that draw: a caller that names its own
   universe gets exactly those names, with no sample and no rule applied.
2. **Prices.**  2020-01-01..2024-12-31, the eight prompted price fields, adjusted
   with ``adjust_type="pre"``, using the same field table ``data_cache`` writes.
3. **Financials and industry.**  The local cache supplies 2016q1..2023q4; the
   vendor is asked only for the quarters the local file does not have (2024q1..
   2024q4 at the time of writing).  The field table and the PIT alignment are the
   ones :mod:`fundamental_cache` already uses.  The industry window is the price
   window, because a classification interval that ends before the window leaves
   the factor panel without a group for those days.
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

    python scripts/prepare_search_cache.py --probe
        # licence/quota check only; exits 1 when the vendor refuses
    python scripts/prepare_search_cache.py --verify-only
        # recompute the coverage claims from the files already on disk
    python scripts/prepare_search_cache.py --universe-from <manifest> --out <dir>
        # build a cache for an explicit list of names

A build needs an explicit universe and an explicit target.  Without
``--universe-from`` the command refuses and says why: the sixty-name draw is
retired.  Without ``--out`` it refuses too, because the historical cache is read
and never written.  The modes that draw nothing -- ``--probe`` and
``--verify-only`` -- are unaffected.

The vendor account is read from the environment, never from a file:

    RQDATAC_USER / RQDATAC_PASSWORD / RQDATAC_ADDR

Set all three and they are passed to ``rqdatac.init()``; leave any of them unset
and the script makes the bare ``init()`` call that uses the machine's installed
licence.  Partial credentials fall back to the local licence rather than mixing
a half account with it.  The values are never written to a manifest, a log line
or an error message; the manifest records only ``sources.rqdatac.account``,
which is ``"env"`` or ``"local"``.

``--probe`` makes one cheap call per endpoint family and exits; run it first,
because a quota or licence failure otherwise surfaces after the universe has
already been sampled.  Exit codes: ``0`` for a completed run (including the
reuse path, which reports ``"reused": true``), ``1`` for any failure.

Two kinds of missingness, two different answers -- do not read one as the other:

* **A field that exists but is empty or all-NaN** is a coverage fact.  It is
  written out as it stands, its ``missing_rate`` is reported, and it appears in
  ``shortfall``.  Nothing is filled in, and the cache is still produced.
* **A contracted price field whose file would not exist at all** -- never
  written by any source, or (because of that) refused by the staged check --
  aborts the run with the target untouched.  A cache whose own manifest says
  ``turnover`` belongs in it, while no ``turnover.parquet`` exists, fails every
  later read of that cache.  Refusing to produce it is the accepted trade-off.

So: absent *values* are reported and delivered; an absent *file* refuses the
cache.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
# Environment variables that carry the teaching account.  Named here so the
# ``Usage::`` block and the code cannot drift apart, and so a reader can grep for
# them.  The values themselves are never read into a constant, a manifest, or a
# log line: see ``connect``.
RQDATAC_USER_ENV = "RQDATAC_USER"
RQDATAC_PASSWORD_ENV = "RQDATAC_PASSWORD"
RQDATAC_ADDR_ENV = "RQDATAC_ADDR"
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
# Files that may already sit in the target but are not produced by this builder.
# ``close.parquet`` is the unadjusted close the production cache carries; the
# builder writes adjusted fields only, so leaving it out of this set means the
# first real run deletes a column another consumer reads.
PRESERVED_FILES = ("close.parquet",)
# Written after the replace, not by it.  Kept separate from the replaced set so
# the manifest can say which files arrived in the replace and which were written
# afterwards against the new state.
POST_REPLACE_FILES = (PREP_MANIFEST, COVERAGE_FILE)
# The plan (line 577) says the financial and industry files of
# ``round_2223_expanded/cache`` are to be *merged into the formal cache* and the
# price cache extended to 2020-01-01 -- so the default target is the production
# cache.  An earlier version wrote to a sibling directory instead; that was
# reading "do not overwrite the production cache" as "write elsewhere", when the
# requirement was to overwrite it *with a way back*.  The sibling path is still
# available through ``--out`` for a dry run, but it is no longer the default.
DEFAULT_OUTPUT = ROOT / "git_ignore_folder" / "gf_quant" / "search_cache"
# The opt-in dry-run target.  Named so a run can build a full cache beside the
# production one without touching it.
EXTRA_OUTPUT = ROOT / "git_ignore_folder" / "gf_quant" / "search_cache_2020_2024"
# The cache the plan names as the merge source: prices from 2020-09-18 and
# financials/industry from 2016q1..2023q4 for the 60 names the production cache
# carries.  Read, never written.
LOCAL_SOURCE_CACHE = ROOT / "git_ignore_folder" / "gf_quant" / "search_test" / "round_2223_expanded" / "cache"

# ``get_price`` returns the vendor's names; the dump carries the DSL's.  Kept so
# the manifest can state which vendor field each on-disk name came from.
VENDOR_NAME_COMPANION: dict[str, str] = {v: k for k, v in _FIELD_ALIASES.items()}


@dataclass
class Coverage:
    """Per-field coverage, measured against the rows the window says should exist.

    ``origin`` is where the rows came from (``local_cache``, ``rqdatac``,
    ``both`` or ``not_fetched``); ``start``/``end`` are the observed dates of
    that field, which for a merged cache can be narrower than the union of the
    sources if one side had gaps.
    """

    start: str
    end: str
    rows: int
    expected_rows: int
    missing_rate: float
    origin: str = ""

    def as_payload(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "rows": self.rows,
            "expected_rows": self.expected_rows,
            "missing_rate": round(self.missing_rate, 6),
            "origin": self.origin,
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
    # ``financial_quarters`` is the range the *merge* is contracted to cover;
    # ``financial_pull_quarters`` is the range this run actually asked the vendor
    # for, which is ``None`` when the local cache already had everything.
    # ``financial_report_window`` is what the merged files actually hold.  Three
    # different things, three keys: the old pair read like two spellings of one
    # value and were not.
    financial_quarters: tuple[str, str]
    financial_pull_quarters: tuple[str, str] | None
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
    # Where each family came from and which dates that source covered.  Separate
    # from ``price_fields``/``financial_fields`` because provenance is per
    # family and per pull, not per field.
    sources: dict[str, Any] = field(default_factory=dict)
    # The directory the files were written into, plus the backup taken before the
    # replace and the names actually written.  ``sources.backup`` carries the
    # same backup block so a reader who only looks at provenance still finds it.
    target_root: str = ""
    backup: dict[str, Any] = field(default_factory=dict)
    # Three disjoint lists, because "what is in this directory" has three answers:
    # what the replace moved in, what the run wrote afterwards against the new
    # state (the two manifests), what it deleted, and what it deliberately left
    # alone because another consumer owns it.
    replaced_files: list[str] = field(default_factory=list)
    post_replace_files: list[str] = field(default_factory=list)
    removed_files: list[str] = field(default_factory=list)
    preserved_files: list[str] = field(default_factory=list)
    staging_dir: str = ""
    staging_check: str = ""
    # Universe bookkeeping: which names the local caches already serve, which
    # had to be pulled, and which local names were dropped.
    universe_plan: dict[str, Any] = field(default_factory=dict)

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
            "financial_pull_quarters": list(self.financial_pull_quarters)
            if self.financial_pull_quarters
            else None,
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
            "sources": self.sources,
            "target_root": self.target_root,
            "backup": self.backup,
            "replaced_files": list(self.replaced_files),
            "post_replace_files": list(self.post_replace_files),
            "removed_files": list(self.removed_files),
            "preserved_files": list(self.preserved_files),
            "staging_dir": self.staging_dir,
            "staging_check": self.staging_check,
            "written_files": sorted([*self.replaced_files, *self.post_replace_files]),
            "universe_plan": self.universe_plan,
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

    # rqdatac 3.6.2 is
    # ``get_instrument_industry(order_book_ids, source='citics_2019', level=1,
    # date=None, market='cn')``: no ``expect_df`` and no ``**kwargs``, so passing
    # one raises TypeError before any network call.  Only the four declared
    # keywords are passed and ``test_the_stub_matches_the_vendor_signature``
    # keeps the stub honest about the same signature.
    frame = rqdatac.get_instrument_industry(list(symbols), source=INDUSTRY_SOURCE, level=1, date=date)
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
    """Rows present for ``field`` over rows the calendar says should exist.

    A field that is not in ``frame`` at all is *absent*, not complete: it reports
    ``rows=0`` and ``missing_rate=1.0`` so the shortfall list names it.  Dropping
    it from the report instead is the silent path -- the manifest then looks
    fully covered while a prompted name has no file behind it.
    """

    expected = len(calendar) * len(symbols)
    if field not in frame.columns:
        return Coverage(start="", end="", rows=0, expected_rows=expected, missing_rate=1.0)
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


def price_field_names(frame: pd.DataFrame) -> list[str]:
    """Every price field the run is contracted to report, present or not.

    The union of what was pulled and what the DSL is prompted with.  Both halves
    matter: a delivered field the prompt cannot name is dead weight, and a
    prompted field the vendor did not deliver must be reported rather than
    dropped.
    """

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _PRICE_FIELDS

    # Both halves are translated to the on-disk name: the valuation fields are
    # pulled under their vendor names and written under the DSL's, so asking for
    # ``market_cap`` would report a field that never exists on disk while
    # ``mv`` goes unreported.
    contracted = {_FIELD_ALIASES.get(name, name) for name in (*_PRICE_FIELDS, *_VALUATION_FIELDS)}
    delivered = {name for name in frame.columns if name not in ("dt", "symbol")}
    return sorted(contracted | delivered)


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
    # A row can exist without a usable report period (an all-``NaT`` pull kept
    # shape-valid by the merge).  The window is then empty, not ``NaT``: calling
    # ``strftime`` on it raises a pandas message that says nothing about the
    # data, so the field reports an empty window and a full missing rate.
    reports = pd.to_datetime(part["report"]).dropna()
    if reports.empty:
        return Coverage(
            start="",
            end="",
            rows=rows,
            expected_rows=expected,
            missing_rate=max(0.0, min(1.0, missing)),
        )
    return Coverage(
        start=reports.min().strftime("%Y-%m-%d"),
        end=reports.max().strftime("%Y-%m-%d"),
        rows=rows,
        expected_rows=expected,
        missing_rate=max(0.0, min(1.0, missing)),
    )


# --- incremental merge over an existing cache --------------------------------
#
# The plan asks for the 22-23 cache to be *merged* into the formal one, not
# re-pulled: a re-pull of 2016q1..2024q4 is 36 quarters of PIT data, which the
# monthly quota cannot carry, and the quarters that already exist on disk are
# the same vendor fields anyway.  So the builder reads each family from disk
# first, computes the gap against the requested window, and only asks the vendor
# for the gap.  Every family is recorded with its own provenance and dates.

NOT_FETCHED = "not_fetched"


def _q_end(label: str) -> pd.Timestamp:
    return pd.Period(str(label).lower(), freq="Q").end_time.normalize()


def quarter_range(start_quarter: str, end_quarter: str) -> list[pd.Timestamp]:
    """Every quarter end in ``start..end`` inclusive."""

    periods = pd.period_range(pd.Period(start_quarter.lower(), freq="Q"), pd.Period(end_quarter.lower(), freq="Q"), freq="Q")
    return [period.end_time.normalize() for period in periods]


def _pull_carries_quarters(frame: pd.DataFrame | None) -> bool:
    """Whether a vendor financial frame carries at least one readable quarter.

    ``report`` is the column every quarterly operator aligns on.  A frame whose
    rows all carry ``NaT`` there is a pull that returned no period -- an outage
    shaped like a success -- and it must not be recorded as a filled gap.
    """

    if frame is None or frame.empty or "report" not in frame.columns:
        return False
    return not pd.to_datetime(frame["report"]).dropna().empty


def load_local_financials(source_root: str | Path | None) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Read the three financial tables from an existing cache, or report why not.

    Returns the concatenated long frame (with a ``table`` column) and a
    provenance dict.  A missing directory is a recorded fact, not an exception:
    with no local source the whole financial range becomes the gap.
    """

    provenance: dict[str, Any] = {"root": str(source_root) if source_root else None, "tables": {}}
    if source_root is None:
        provenance["status"] = "absent"
        return None, provenance
    root = Path(source_root)
    frames: list[pd.DataFrame] = []
    for table in FINANCIAL_TABLES:
        path = root / f"{table}.parquet"
        if not path.exists():
            provenance["tables"][table] = {"status": "missing", "rows": 0}
            continue
        part = pd.read_parquet(path, engine="pyarrow")
        part = part.loc[:, ["dt", "factor", "report", "symbol", "value", "update_time"]].copy()
        part["report"] = pd.to_datetime(part["report"]).dt.normalize()
        part["dt"] = pd.to_datetime(part["dt"]).dt.normalize()
        # A file that exists but carries no rows has no report range to name.
        # ``.min()`` on an empty column is ``NaT`` and ``NaT.strftime`` raises a
        # pandas message that says nothing about which file is empty, so the
        # window is reported as ``None`` here and the emptiness is carried on the
        # provenance for the caller to act on.
        reports = part["report"].dropna()
        provenance["tables"][table] = {
            "status": "read" if not part.empty else "empty",
            "rows": int(len(part)),
            "report_start": reports.min().strftime("%Y-%m-%d") if not reports.empty else None,
            "report_end": reports.max().strftime("%Y-%m-%d") if not reports.empty else None,
        }
        if not part.empty:
            frames.append(part.assign(table=table))
    if not frames:
        provenance["status"] = "empty"
        return None, provenance
    provenance["status"] = "read"
    return pd.concat(frames, ignore_index=True), provenance


def load_local_industry(source_root: str | Path | None) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Read ``industry_ci.parquet`` from an existing cache."""

    if source_root is None:
        return None, {"root": None, "status": "absent"}
    path = Path(source_root) / INDUSTRY_FILE
    if not path.exists():
        return None, {"root": str(source_root), "status": "missing"}
    frame = pd.read_parquet(path, engine="pyarrow")
    frame["beg_date"] = pd.to_datetime(frame["beg_date"]).dt.normalize()
    frame["end_date"] = pd.to_datetime(frame["end_date"]).dt.normalize()
    return frame, {
        "root": str(source_root),
        "status": "read",
        "rows": int(len(frame)),
        "symbols": int(frame["symbol"].nunique()),
        "beg_min": frame["beg_date"].min().strftime("%Y-%m-%d"),
        "end_max": frame["end_date"].max().strftime("%Y-%m-%d"),
    }


def local_price_window(source_root: str | Path | None) -> tuple[str, str] | None:
    """The close window an existing cache can serve, or ``None`` if it has none."""

    if source_root is None:
        return None
    path = Path(source_root) / f"{WORKER_CLOSE_NAME}.parquet"
    if not path.exists():
        return None
    panel = pd.read_parquet(path, engine="pyarrow", columns=["dt"])
    dates = pd.DatetimeIndex(pd.to_datetime(panel["dt"]).unique())
    if dates.empty:
        return None
    return dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")


def _last_trading_day(prices: pd.DataFrame) -> str:
    """The last date actually present in the merged price panel."""

    if prices.empty:
        return PRICE_END
    return pd.to_datetime(prices["dt"]).max().strftime("%Y-%m-%d")


def _instrument_field(record: Any, *names: str) -> Any:
    """Read a field from an Instrument object or from a mapping."""

    for name in names:
        if isinstance(record, Mapping) and name in record:
            return record[name]
        value = getattr(record, name, None)
        if value is not None:
            return value
    return None


def _as_date(value: Any) -> pd.Timestamp | None:
    """A date from the vendor, or ``None`` when it is not a usable date.

    rqdatac reports a live instrument's delisting as ``0000-00-00``, which
    pandas turns into a year-0 timestamp.  Treating that as a real date would
    make every live name look delisted in antiquity.
    """

    if value is None:
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(stamp) or getattr(stamp, "year", 0) <= 1900:
        return None
    return stamp.normalize()


def diagnose_symbols(
    rqdatac: Any,
    symbols: Sequence[str],
    *,
    start: str = PRICE_START,
    end: str = PRICE_END,
) -> dict[str, dict[str, Any]]:
    """Classify each symbol by whether it can serve the requested window.

    One ``instruments`` call for the whole list.  Statuses:

    * ``serves_window`` -- listed at or before the start and not delisted inside.
    * ``late_listing`` -- lists inside the window.  **Usable**: its rows begin at
      the listing date and that date is recorded; nothing is filled backwards.
    * ``not_found`` -- the vendor has no record for the code.  Not usable.
    * ``delisted_before_window`` / ``listed_after_window`` -- not usable.

    A diagnosis that cannot run -- the call raises, or it returns no record for
    *any* symbol, which means the endpoint answered with nothing useful rather
    than that every code is invalid -- is reported as ``undiagnosed`` and marked
    usable, so an endpoint problem never silently rewrites the universe.
    """

    wanted = [str(symbol) for symbol in symbols]
    if not wanted:
        return {}
    try:
        payload = rqdatac.instruments(wanted)
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        return {
            symbol: {
                "status": "undiagnosed",
                "usable": True,
                "reason": f"instruments() raised {type(exc).__name__}",
            }
            for symbol in wanted
        }

    table: dict[str, Any] = {}
    if payload is None:
        table = {}
    elif isinstance(payload, pd.DataFrame):
        for index, row in payload.iterrows():
            table[str(_instrument_field(row.to_dict(), "order_book_id", "symbol") or index)] = row.to_dict()
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            key = _instrument_field(item, "order_book_id", "symbol")
            if key is not None:
                table[str(key)] = item
    else:
        key = _instrument_field(payload, "order_book_id", "symbol")
        if key is not None:
            table[str(key)] = payload

    contract_start, contract_end = pd.Timestamp(start), pd.Timestamp(end)
    records: dict[str, dict[str, Any]] = {}
    for symbol in wanted:
        record = table.get(symbol)
        if record is None:
            records[symbol] = {
                "status": "not_found",
                "usable": False,
                "reason": "the vendor has no instrument record for this code",
            }
            continue
        listed = _as_date(_instrument_field(record, "listed_date"))
        delisted = _as_date(_instrument_field(record, "de_listed_date", "delisted_date"))
        base = {
            "listed_date": listed.strftime("%Y-%m-%d") if listed is not None else None,
            "de_listed_date": delisted.strftime("%Y-%m-%d") if delisted is not None else None,
        }
        if delisted is not None and delisted < contract_start:
            records[symbol] = {
                **base,
                "status": "delisted_before_window",
                "usable": False,
                "reason": f"delisted {base['de_listed_date']}, before the window starts",
            }
        elif listed is not None and listed > contract_end:
            records[symbol] = {
                **base,
                "status": "listed_after_window",
                "usable": False,
                "reason": f"lists {base['listed_date']}, after the window ends",
            }
        elif listed is not None and listed > contract_start:
            records[symbol] = {
                **base,
                "status": "late_listing",
                "usable": True,
                "actual_start": base["listed_date"],
                "reason": f"lists {base['listed_date']}; rows begin there and nothing is filled back",
            }
        else:
            records[symbol] = {**base, "status": "serves_window", "usable": True, "reason": ""}

    if all(record["status"] == "not_found" for record in records.values()):
        return {
            symbol: {
                "status": "undiagnosed",
                "usable": True,
                "reason": "instruments() answered with no record for any symbol; the diagnosis is not trusted",
            }
            for symbol in wanted
        }
    return records


def backfill_unusable_symbols(
    universe: Sequence[str],
    diagnosis: dict[str, dict[str, Any]],
    *,
    members: Sequence[str],
    industries: Mapping[str, str],
    diagnose: Any,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Replace names that cannot serve the window with same-industry names.

    Candidates come from the pool the draw was made from, are restricted to the
    failed symbol's own level-1 group, are taken in code order, and must
    themselves be usable -- otherwise a bad name would just trade places with
    another bad name.  Symbols already in the universe are never chosen twice.

    A failure with no usable candidate is recorded in ``unfilled`` rather than
    dropped: the run still has to say that a slot is empty.
    """

    result = [str(symbol) for symbol in universe]
    taken = set(result)
    failed = [symbol for symbol in result if not diagnosis.get(symbol, {}).get("usable", True)]
    if not failed:
        return tuple(result), {"replaced": [], "unfilled": []}

    # Gather every candidate window in one diagnosis call rather than one per
    # candidate: the pool can be large and the question is identical.
    candidates: dict[str, list[str]] = {}
    pool: list[str] = []
    for symbol in failed:
        industry = industries.get(symbol)
        picks = sorted(
            str(candidate)
            for candidate in members
            if industries.get(str(candidate)) == industry and str(candidate) not in taken
        )
        candidates[symbol] = picks
        pool.extend(name for name in picks if name not in pool)
    if pool:
        diagnosis.update(diagnose(pool))

    replaced: list[dict[str, Any]] = []
    unfilled: list[dict[str, Any]] = []
    for index, symbol in enumerate(result):
        record = diagnosis.get(symbol, {})
        if record.get("usable", True):
            continue
        chosen = next(
            (name for name in candidates.get(symbol, []) if diagnosis.get(name, {}).get("usable", False)),
            None,
        )
        if chosen is None:
            unfilled.append(
                {
                    "symbol": symbol,
                    "industry": industries.get(symbol),
                    "reason": record.get("reason", ""),
                    "candidates_tried": len(candidates.get(symbol, [])),
                }
            )
            continue
        result[index] = chosen
        taken.discard(symbol)
        taken.add(chosen)
        replaced.append(
            {
                "removed": symbol,
                "reason": record.get("reason", ""),
                "industry": industries.get(symbol),
                "substitute": chosen,
                "substitute_status": diagnosis.get(chosen, {}).get("status"),
            }
        )
    return tuple(result), {"replaced": replaced, "unfilled": unfilled}


def price_pull_plan(
    universe: Sequence[str],
    local: pd.DataFrame | None,
    *,
    start: str = PRICE_START,
    end: str = PRICE_END,
) -> dict[str, dict[str, Any]]:
    """Which window each symbol needs from the vendor, grouped so one call serves many.

    Returns ``{group: {"window": (start, end), "symbols": [...]}}`` with up to
    three groups:

    * ``full`` -- the local cache has no row for this symbol at all.  A cache
      that does not hold a name cannot be said to cover any of its dates, so the
      whole contract span is requested.
    * ``before`` -- the local cache holds the symbol but starts later than the
      contract, so only the head gap is requested.
    * ``after`` -- the local cache holds it but stops before the contract ends.

    Symbols the local cache covers edge to edge appear in no group: there is
    nothing to ask for.  Grouping by identical window keeps the request count at
    the number of *distinct* windows rather than the number of symbols.
    """

    contract_start, contract_end = pd.Timestamp(start), pd.Timestamp(end)
    held: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    if local is not None and not local.empty:
        dates = pd.to_datetime(local["dt"])
        for symbol, part in dates.groupby(local["symbol"].astype(str)):
            held[str(symbol)] = (part.min(), part.max())

    groups: dict[str, dict[str, Any]] = {}

    def add(name: str, window: tuple[pd.Timestamp, pd.Timestamp], symbol: str) -> None:
        key = (window[0].strftime("%Y-%m-%d"), window[1].strftime("%Y-%m-%d"))
        bucket = groups.setdefault(name, {"window": key, "symbols": []})
        bucket["symbols"].append(symbol)

    for symbol in (str(s) for s in universe):
        span = held.get(symbol)
        if span is None:
            add("full", (contract_start, contract_end), symbol)
            continue
        local_start, local_end = span
        if local_start > contract_start:
            add("before", (contract_start, local_start - pd.Timedelta(days=1)), symbol)
        if local_end < contract_end:
            add("after", (local_end + pd.Timedelta(days=1), contract_end), symbol)
    return groups


def financial_pull_plan(
    universe: Sequence[str],
    local: pd.DataFrame | None,
    *,
    start_quarter: str = FINANCIAL_START_QUARTER,
    end_quarter: str = FINANCIAL_END_QUARTER,
) -> tuple[tuple[str, str] | None, dict[str, Any]]:
    """The quarter range the vendor must supply, judged per symbol.

    ``gap_quarters`` asked "does the local frame hold this quarter anywhere", so
    one symbol with 2016q4 made the quarter look covered for all of them.  Here
    the question is asked per symbol: a name the local financials never mention
    contributes the whole contracted range, and a name that is present
    contributes only the quarters it lacks.  The union is then expressed as one
    contiguous range, because the endpoint takes a range rather than a list.

    Returns ``(range, provenance)``; the range is ``None`` when every symbol
    already holds every contracted quarter.
    """

    requested = quarter_range(start_quarter, end_quarter)
    symbols = [str(s) for s in universe]
    have: dict[str, set[pd.Timestamp]] = {symbol: set() for symbol in symbols}
    if local is not None and not local.empty:
        stamps = pd.to_datetime(local["report"]).dt.normalize()
        for symbol, part in stamps.groupby(local["symbol"].astype(str)):
            if symbol in have:
                have[symbol] = set(part.unique())

    complete = [symbol for symbol in symbols if all(q in have[symbol] for q in requested)]
    absent = [symbol for symbol in symbols if not have[symbol]]
    partial = [symbol for symbol in symbols if have[symbol] and symbol not in complete]

    missing: list[pd.Timestamp] = []
    for symbol in symbols:
        missing.extend(q for q in requested if q not in have[symbol])
    provenance = {
        "symbols": len(symbols),
        "symbols_complete": len(complete),
        "symbols_absent_from_local": len(absent),
        "symbols_partial": len(partial),
        "absent": absent[:20],
        "partial": partial[:20],
    }
    if not missing:
        return None, provenance
    earliest = min(missing)
    latest = max(missing)
    def label(stamp: pd.Timestamp) -> str:
        period = pd.Period(stamp, freq="Q")
        return f"{period.year}q{period.quarter}"

    return (label(earliest), label(latest)), provenance


def price_request_windows(local: tuple[str, str] | None) -> dict[str, tuple[str, str] | None]:
    """What to pull from the vendor given what the local cache already holds.

    Returns ``{"before": (start, end), "after": (start, end)}``; either side is
    ``None`` when the local cache already reaches that edge.  The requested span
    is ``PRICE_START..PRICE_END`` and the local cache is authoritative inside
    its own window, so only the head and the tail can be gaps.

    Both edges are clipped to the contract: a local cache that runs past
    ``PRICE_END`` (the 22-23 cache reaches 2026) produces no tail request at
    all, and asking the vendor for 2025-2026 data would fetch days the cache is
    not allowed to contain.
    """

    contract_start, contract_end = pd.Timestamp(PRICE_START), pd.Timestamp(PRICE_END)
    if local is None:
        return {"before": (PRICE_START, PRICE_END), "after": None}
    local_start, local_end = pd.Timestamp(local[0]), pd.Timestamp(local[1])
    before = None
    if local_start > contract_start:
        before = (contract_start.strftime("%Y-%m-%d"), (local_start - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    after = None
    if local_end < contract_end:
        after = ((local_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), contract_end.strftime("%Y-%m-%d"))
    return {"before": before, "after": after}


def merge_price_frames(local: pd.DataFrame | None, pulled: pd.DataFrame | None) -> pd.DataFrame:
    """Union of the local and vendor price frames, vendor winning on overlap.

    Overlap is expected at the seams (the local cache's own first and last day
    are re-requested only if the gap arithmetic is wrong), and where it happens
    the vendor row is the fresher one.  A NaN inside a row is *not* filled from
    the other source: the value columns are taken whole from whichever frame
    supplied the row, so a NaN stays a NaN and shows up in its field's missing
    rate.
    """

    frames = [frame for frame in (local, pulled) if frame is not None and not frame.empty]
    if not frames:
        raise ValueError("no price rows from either the local cache or the vendor")
    if len(frames) == 1:
        merged = frames[0].copy()
    else:
        # ``pulled`` is second, so ``keep="last"`` lets it win on an overlapping
        # (dt, symbol).
        merged = pd.concat(frames, ignore_index=True)
        merged = merged.drop_duplicates(subset=["dt", "symbol"], keep="last")
    merged["dt"] = pd.to_datetime(merged["dt"]).dt.normalize()
    return merged.sort_values(["dt", "symbol"], kind="mergesort").reset_index(drop=True)


def merge_financials(
    local: pd.DataFrame | None, pulled: pd.DataFrame | None
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Union of local and pulled financials, plus a per-(table, quarter) origin map.

    The origin map is the thing that makes "which dates came from where" answerable:
    for each table and report quarter it says ``local``, ``rqdatac`` or
    ``both``.  Filling in the map after the fact from date ranges would be a
    guess whenever the two sources overlap.
    """

    origin: dict[str, dict[str, str]] = {}
    frames = []
    for label, frame in (("local", local), ("rqdatac", pulled)):
        if frame is None or frame.empty:
            continue
        frame = frame.loc[:, ["table", "dt", "factor", "report", "symbol", "value", "update_time"]].copy()
        frame["report"] = pd.to_datetime(frame["report"]).dt.normalize()
        frame["dt"] = pd.to_datetime(frame["dt"]).dt.normalize()
        for table, part in frame.groupby("table"):
            for quarter, stamp in part.groupby("report"):
                key = pd.Timestamp(quarter).strftime("%Y-%m-%d")
                bucket = origin.setdefault(str(table), {})
                bucket[key] = label if key not in bucket else "both"
        frames.append(frame)
    if not frames:
        raise ValueError("no financial rows from either the local cache or the vendor")
    combined = pd.concat(frames, ignore_index=True)
    # A local and a vendor row for the same (table, factor, report, symbol) are
    # the same accounting fact; the vendor copy is kept so a corrected restatement
    # wins, but only one row per key survives.
    combined = combined.drop_duplicates(subset=["table", "factor", "report", "symbol"], keep="last")
    combined = combined.sort_values(["dt", "report", "factor", "symbol"], kind="mergesort").reset_index(drop=True)
    return combined, origin


def merge_industry(
    local: pd.DataFrame | None, pulled: pd.DataFrame | None, *, universe: Sequence[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Union of industry intervals, local first, then the vendor's.

    Intervals are kept rather than re-derived: a symbol that changed group inside
    the window needs both intervals, and collapsing to one would silently
    reassign the earlier days to the later group.  Exact duplicates (same symbol,
    same window, same code) are dropped once.
    """

    frames = []
    provenance: dict[str, Any] = {"local_rows": 0, "rqdatac_rows": 0}
    for label, frame in (("local", local), ("rqdatac", pulled)):
        if frame is None or frame.empty:
            continue
        part = frame.loc[:, ["symbol", "beg_date", "end_date", "indus_code", "level"]].copy()
        part["beg_date"] = pd.to_datetime(part["beg_date"]).dt.normalize()
        part["end_date"] = pd.to_datetime(part["end_date"]).dt.normalize()
        provenance[f"{label}_rows"] = int(len(part))
        frames.append(part)
    if not frames:
        raise ValueError("no industry intervals from either the local cache or the vendor")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.loc[combined["symbol"].astype(str).isin({str(s) for s in universe})]
    combined = combined.drop_duplicates(subset=["symbol", "beg_date", "end_date", "indus_code", "level"])
    combined = combined.sort_values(["symbol", "beg_date"], kind="mergesort").reset_index(drop=True)
    provenance["rows"] = int(len(combined))
    provenance["symbols"] = int(combined["symbol"].nunique())
    return combined, provenance


def gap_quarters(local: pd.DataFrame | None, *, start_quarter: str, end_quarter: str) -> tuple[str, str] | None:
    """The quarter range the vendor still has to supply, or ``None`` if none is missing.

    A gap is any requested quarter whose ``report`` is absent from the local
    frame.  It is expressed as one contiguous range from the first missing
    quarter to the last, because the vendor's endpoint takes a range rather than
    a list; an interior hole is therefore re-pulled along with the rest, which is
    the conservative choice -- re-pulling a quarter that already exists costs
    bytes, while skipping a hole costs data.
    """

    requested = quarter_range(start_quarter, end_quarter)
    if local is None or local.empty:
        return start_quarter, end_quarter
    have = set(pd.to_datetime(local["report"]).dt.normalize().unique())
    missing = [quarter for quarter in requested if quarter not in have]
    if not missing:
        return None

    def label(stamp: pd.Timestamp) -> str:
        period = pd.Period(stamp, freq="Q")
        return f"{period.year}q{period.quarter}"

    return label(missing[0]), label(missing[-1])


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


def _freeze_init(rqdatac: Any) -> None:
    """Make every later ``init()`` a no-op for this process.

    Two helpers this build depends on -- ``fundamental_cache.fetch_financials``
    and ``fetch_industry`` -- call ``rqdatac.init()`` with no arguments.  That
    call does not raise; it re-configures the client onto the machine's own
    licence, so a run that had just connected with a supplied account silently
    switches back to the one with no quota left, and the next pull dies with
    ``QuotaExceeded`` far from the cause.

    Rebinding the module's ``init`` here keeps the account that was chosen,
    without touching those shared modules.  It is done after the real call, so
    the account path itself still runs.
    """

    rqdatac.init = lambda *args, **kwargs: None  # noqa: ARG005 - deliberate no-op


def connect(rqdatac: Any) -> str:
    """Boot rqdatac, preferring an account supplied through the environment.

    Three variables, named in ``Usage::``: ``RQDATAC_USER``, ``RQDATAC_PASSWORD``
    and ``RQDATAC_ADDR``.  When **all three** are present they are passed to
    ``init`` as ``username``/``password``/``addr``; otherwise the call is the
    bare ``init()`` the script has always made, which uses whatever licence is
    installed on the machine.

    Partial credentials are not merged with the local licence: half an account
    would silently connect as somebody else's quota.  A variable that is set but
    blank counts as absent.

    Returns which route was taken -- ``"env"`` or ``"local"`` -- for the caller
    to record.  The credentials themselves are never returned, logged, or put in
    an exception: if ``init`` raises, the error text is the vendor's and may echo
    its arguments, so it is re-raised with only the variable names mentioned.
    """

    user = os.environ.get(RQDATAC_USER_ENV, "").strip()
    password = os.environ.get(RQDATAC_PASSWORD_ENV, "").strip()
    addr = os.environ.get(RQDATAC_ADDR_ENV, "").strip()
    if not (user and password and addr):
        # The real call first, then the freeze: freezing before it would swallow
        # the one init() the local route is supposed to make.
        rqdatac.init()
        _freeze_init(rqdatac)
        return "local"
    try:
        rqdatac.init(username=user, password=password, addr=addr)
    except Exception as exc:  # noqa: BLE001 - re-raised without the arguments
        raise RuntimeError(
            "rqdatac refused the account from "
            f"{RQDATAC_USER_ENV}/{RQDATAC_PASSWORD_ENV}/{RQDATAC_ADDR_ENV}: {type(exc).__name__}. "
            "The vendor's message is suppressed because it can echo the password; "
            "check the three variables and the address whitelist."
        ) from None
    _freeze_init(rqdatac)
    return "env"


def probe(*, symbol: str = "600000.XSHG", day: str = "2023-06-01") -> dict[str, Any]:
    """One cheap call per endpoint family.  Raises on the first unusable one."""

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _require_rqdatac

    rqdatac = _require_rqdatac()
    account = connect(rqdatac)
    result: dict[str, Any] = {
        "version": getattr(rqdatac, "__version__", "unknown"),
        "account": account,
    }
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


def pull_prices(
    rqdatac: Any, universe: Sequence[str], window: tuple[str, str] | None = None
) -> tuple[pd.DataFrame, CacheManifest]:
    """Price + valuation pull over ``window`` (default: the whole contract span).

    Shares ``_PRICE_FIELDS``/``_VALUATION_FIELDS``/``_FIELD_ALIASES`` with
    ``data_cache`` but not its shape: the cache writer takes its window from
    ``years`` back from ``end``, and this cache needs an explicit start plus an
    injectable window for the gap pulls.  The aliasing, index normalisation and
    null-close drop are copied verbatim, because a change in one place without
    the other shows up as a manifest whose field list disagrees with the files.
    """

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _PRICE_FIELDS

    start, end = window or (PRICE_START, PRICE_END)
    frame = rqdatac.get_price(
        list(universe),
        start_date=start,
        end_date=end,
        frequency="1d",
        fields=list(_PRICE_FIELDS),
        adjust_type="pre",
        expect_df=True,
    )
    if frame is None or frame.empty:
        raise ValueError(f"rqdatac returned an empty price frame for {start}..{end}")
    frame = frame.reset_index().rename(columns={"order_book_id": "symbol", "date": "dt"})
    frame["dt"] = pd.to_datetime(frame["dt"]).dt.normalize()
    present = {name: _FIELD_ALIASES.get(name, name) for name in _PRICE_FIELDS if name in frame.columns}
    frame = frame.loc[:, ["dt", "symbol", *present]].rename(columns=present)

    calls = 1
    valuation = rqdatac.get_factor(
        list(universe), list(_VALUATION_FIELDS), start_date=start, end_date=end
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
    # Only the close is required to keep a row: a row whose close is missing
    # cannot produce a return, and dropping it is what makes the close file
    # sparse rather than a run of fabricated flat days.  Every other field keeps
    # its NaN and is reported through its own missing rate.
    #
    # The drop happens on the *vendor* frame, before any merge: doing it after
    # would only be correct while the local cache has no gaps, and a
    # forward-fill slipped in anywhere upstream would then survive into the
    # merged panel.  Dropping first means a filled close can only come from
    # ``ffill`` inside this function, which is the thing the test forbids.
    frame = frame.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["adjclose"])
    if frame.empty:
        raise ValueError(f"every vendor price row for {start}..{end} has an empty close")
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
    """How many trading days each symbol carries a level-1 group.

    Vectorised on both sides: one ``searchsorted`` over the calendar per
    interval rather than a boolean mask per (symbol, interval, day).  The
    per-row version spent six seconds on a 60-symbol panel, which is measured
    rather than assumed -- the inner mask allocated a ``len(calendar)`` Series
    for every interval.
    """

    if len(calendar) == 0:
        return {
            "trading_days": 0,
            "symbols_with_full_coverage": 0,
            "symbols_below_full": sorted(str(symbol) for symbol in universe),
            "min_days_covered": 0,
            "groups": 0,
        }
    days = calendar.to_numpy(dtype="datetime64[ns]")
    total = len(days)
    covered: dict[str, int] = {str(symbol): 0 for symbol in universe}
    for row in industry.itertuples(index=False):
        symbol = str(row.symbol)
        if symbol not in covered:
            continue
        lo = int(days.searchsorted(pd.Timestamp(row.beg_date).to_datetime64(), side="left"))
        hi = int(days.searchsorted(pd.Timestamp(row.end_date).to_datetime64(), side="right"))
        covered[symbol] += max(0, hi - lo)
    below = sorted(symbol for symbol, count in covered.items() if count < total)
    return {
        "trading_days": total,
        "symbols_with_full_coverage": sum(1 for count in covered.values() if count >= total),
        "symbols_below_full": below,
        "min_days_covered": min(covered.values()) if covered else 0,
        "groups": int(industry["indus_code"].nunique()),
    }


# --- writing the target without a half-written cache ------------------------
#
# Writing straight into the production cache has three failure modes the first
# version did not handle: a crash halfway through leaves a cache whose manifest
# describes files that were never written, an unwanted overwrite has no way
# back, and a staged copy can be *complete but wrong* -- every file present,
# one of them unreadable or holding no rows.  The sequence is therefore:
#
# 1. build every file into a sibling ``.<name>.staging-<pid>`` directory;
# 2. ``verify_staged`` -- read each parquet, require a non-empty frame, and
#    require the file set on disk to match the list of names the write path
#    recorded while producing it, plus the contracted field vocabulary.  The
#    expected list comes from the writers, not from the directory: a directory
#    scanned against itself can never disagree with itself;
# 3. ``backup_target`` -- copy the current target aside, before anything in the
#    target is touched;
# 4. ``replace_target`` -- move the staged files in one by one.
#
# The staging directory is not the target, so "nothing written before the
# backup" still holds: steps 1 and 2 touch only the sibling directory, and any
# failure up to and including step 3 leaves the target byte-identical.  A
# failure in step 4 is the only case that can leave a partial replace, and that
# is why step 3 exists.
#
# ``search_cache`` has no subdirectories (one parquet per field plus the JSON
# manifests), so a flat file-by-file replace is exact rather than an
# approximation.


def _quarter_label(day: str) -> str:
    """``YYYY-MM-DD`` -> ``YYYYqN``, the spelling the manifest's keys use."""

    period = pd.Period(pd.Timestamp(day), freq="Q")
    return f"{period.year}q{period.quarter}"


def worker_layout_names(frame: pd.DataFrame) -> list[str]:
    """The file names :func:`_write_worker_layout` will produce for ``frame``.

    The helper writes one parquet per contracted field present in the frame, plus
    the calendar.  Its names are derived here from the same two inputs the helper
    reads, so the staged check knows what to expect without looking at the
    directory first -- which is the whole point of having a record.
    """

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
        WORKER_CALENDAR_NAME,
        _FIELD_ALIASES,
    )

    names = [
        f"{name}.parquet"
        for name in sorted(set(_FIELD_ALIASES.values()))
        if name in frame.columns
    ]
    names.append(f"{WORKER_CALENDAR_NAME}.parquet")
    return names


def verify_staged(
    staged: str | Path,
    *,
    expected_files: Sequence[str],
    price_fields: Sequence[str],
) -> list[str]:
    """Check the staged copy before anything is moved into the target.

    Three checks, each aimed at a way a staged cache can be wrong while looking
    complete:

    * **file set** -- exactly ``expected_files`` are present, where that list is
      the record the write path kept of what it wrote.  A missing parquet is a
      file a writer claimed but did not leave behind; an extra one is a file no
      writer accounts for.  Both indicate the staging step and its record have
      diverged, which is why the two sides are compared rather than re-derived.
    * **readable and non-empty** -- every ``.parquet`` opens and has at least one
      row.  A zero-row field is the shape a silently failed pull leaves behind.
    * **contracted vocabulary** -- every field named in ``price_fields`` has its
      own ``<field>.parquet`` on disk.  The worker layout is one long file per
      field (``dt``/``symbol``/``value``), so the field name lives in the *file*
      name, not in a column: checking ``adjclose.parquet`` for a column called
      ``adjclose`` fails on a perfectly good cache.

    Returns the sorted file list on success and raises ``RuntimeError`` on the
    first failure, naming what is wrong.  Raising rather than returning a verdict
    keeps the caller honest: there is no path where a failed check is ignored and
    the replace proceeds.
    """

    root = Path(staged)
    if not root.is_dir():
        raise RuntimeError(f"staged cache {root} is not a directory")
    present = sorted(path.name for path in root.iterdir() if path.is_file())
    missing = sorted(set(expected_files) - set(present))
    unexpected = sorted(set(present) - set(expected_files))
    if missing or unexpected:
        raise RuntimeError(
            f"staged cache {root} does not match the manifest: missing {missing}, unexpected {unexpected}"
        )

    for name in present:
        if not name.endswith(".parquet"):
            continue
        path = root / name
        try:
            frame = pd.read_parquet(path, engine="pyarrow")
        except Exception as exc:  # noqa: BLE001 - re-raised with the file named
            raise RuntimeError(f"staged file {path} is not a readable parquet: {exc}") from exc
        if len(frame) == 0:
            raise RuntimeError(f"staged file {path} has no rows")

    absent_fields = sorted(
        field for field in price_fields if not (root / f"{field}.parquet").exists()
    )
    if absent_fields:
        raise RuntimeError(f"staged price panel lacks files for the contracted fields {absent_fields}")
    return present


def backup_target(target: str | Path, *, stamp: str | None = None) -> Path | None:
    """Copy every file in ``target`` into a sibling ``<name>_backup_<stamp>``.

    Returns the backup directory, or ``None`` when the target is absent or empty
    (nothing to lose).  Raises when the copy fails: the caller has not written
    anything yet, so a failed backup must abort the run rather than proceed
    against an unprotected target.
    """

    root = Path(target)
    if not root.exists():
        return None
    files = sorted(path for path in root.iterdir() if path.is_file())
    if not files:
        return None
    stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = root.parent / f"{root.name}_backup_{stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    for path in files:
        shutil.copy2(path, destination / path.name)
    # A backup that cannot be read back is not a backup.
    missing = [path.name for path in files if not (destination / path.name).exists()]
    if missing:
        raise RuntimeError(f"backup at {destination} is incomplete; missing {missing}")
    return destination


def replace_target(
    staged: str | Path,
    target: str | Path,
    *,
    preserve: Sequence[str] = PRESERVED_FILES,
) -> tuple[list[str], list[str], list[str]]:
    """Move every staged file into ``target``, and report what happened to the rest.

    Returns ``(written, removed, preserved)``:

    * ``written`` -- the staged files, now in the target;
    * ``removed`` -- files that were in the target, are not produced by this
      pipeline, and are not in ``preserve``.  A field the new contract no longer
      carries must not linger as a stale column a loader would read;
    * ``preserved`` -- files in ``preserve`` that were left untouched because
      this pipeline does not produce them.

    ``preserve`` exists for ``close.parquet``: the production cache carries an
    unadjusted close that this builder never writes, and deleting a file that
    another consumer reads is not the builder's call to make.  Both lists go into
    the manifest so a deletion and a preservation are each on the record.
    """

    source, destination = Path(staged), Path(target)
    staged_files = {path.name: path for path in source.iterdir() if path.is_file()}
    if not staged_files:
        raise RuntimeError(f"staged cache at {source} is empty; refusing to replace {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for name in sorted(staged_files):
        os.replace(staged_files[name], destination / name)
        written.append(name)

    keep = set(preserve)
    removed: list[str] = []
    preserved: list[str] = []
    # Only the files that were there *before* this call are candidates.  The
    # staged names are excluded up front because they are now in the target too,
    # and a name that collided would otherwise be reported as removed as well as
    # written.
    written_set = set(written)
    for path in sorted(destination.iterdir()):
        if not path.is_file() or path.name in written_set:
            continue
        if path.name in keep:
            preserved.append(path.name)
            continue
        path.unlink()
        removed.append(path.name)
    return written, removed, preserved


def prepare(
    output: str | Path = DEFAULT_OUTPUT,
    *,
    force: bool = False,
    price_pull: Any = None,
    fundamental_pull: Any = None,
    industry_pull: Any = None,
    local_root: str | Path | None = LOCAL_SOURCE_CACHE,
    universe: Sequence[str] | None = None,
) -> PrepManifest:
    """Merge the local caches with the vendor gaps and write the cache plus manifests.

    Order of operations, which is what makes the quota reachable:

    1. Read the local sources (``local_root``) for prices, financials and
       industry, and compute each family's gap against the requested window.
    2. Ask the vendor for the gap only.  The pulls are injectable so a test can
       drive the whole layout from a stub, and so a caller without a licence can
       pass ``None`` for the vendor side.

    ``universe`` overrides the stratified draw.  It exists for the case this task
    is in: shrinking the sample needs the industry classification, and the
    classification comes from the vendor, whose quota is gone.  Passing the
    existing 60 names makes the merge runnable offline; the manifest records that
    the stratified rule was *not* applied and which names were carried over.
    """

    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _require_rqdatac

    target = Path(output)
    if (target / PREP_MANIFEST).exists() and not force:
        return load_prep_manifest(target)
    output_root = target

    price_pull = price_pull or pull_prices
    fundamental_pull = fundamental_pull or fetch_financials
    industry_pull = industry_pull or fetch_industry

    rqdatac = _require_rqdatac()
    account = connect(rqdatac)
    calls = 0

    # --- who is in the sample ------------------------------------------------
    local_prices, local_price_provenance = load_local_prices(local_root)
    local_symbols = (
        sorted(str(symbol) for symbol in local_prices["symbol"].unique()) if local_prices is not None else []
    )
    if universe is not None:
        universe_source = "explicit"
        sample = {
            "symbols": tuple(sorted(str(symbol) for symbol in universe)),
            "industry_distribution": {},
            "industry_shortfalls": {},
            "fill_symbols": (),
        }
        carried = sorted(set(sample["symbols"]) & set(local_symbols))
        new = sorted(set(sample["symbols"]) - set(local_symbols))
        universe_plan = {
            "mode": "explicit",
            "rule_applied": False,
            "reason": "the stratified draw needs the vendor's industry map, which the caller supplied a universe for",
            "carried_from_local": carried,
            "pulled_from_vendor": new,
            "local_but_dropped": sorted(set(local_symbols) - set(sample["symbols"])),
        }
    else:
        universe_source = "stratified"
        members = base_members(rqdatac, BASE_INDICES, date=PRICE_END)
        calls += len(BASE_INDICES)
        industries = industry_of(rqdatac, members, date=PRICE_END)
        calls += 1
        sample = stratified_sample(members, industries)
        # A drawn name that cannot serve the window is not a name this cache can
        # hold.  Diagnose the whole draw in one call, then fill each hole from
        # the same industry so the stratification survives the substitution.
        diagnosis = diagnose_symbols(rqdatac, sample["symbols"])
        calls += 1
        sample["symbols"], backfill = backfill_unusable_symbols(
            sample["symbols"],
            diagnosis,
            members=members,
            industries=industries,
            diagnose=lambda names: diagnose_symbols(rqdatac, names),
        )
        carried = sorted(set(sample["symbols"]) & set(local_symbols))
        new = sorted(set(sample["symbols"]) - set(local_symbols))
        universe_plan = {
            "mode": "stratified",
            "rule_applied": True,
            "reason": "",
            "carried_from_local": carried,
            "pulled_from_vendor": new,
            "local_but_dropped": sorted(set(local_symbols) - set(sample["symbols"])),
            # What the draw produced is not always what can be served.  Both
            # lists are on the record so a reader can see a name was replaced and
            # why, and which names kept a late start instead of being replaced.
            "diagnosis": diagnosis,
            "replaced": backfill["replaced"],
            "unfilled": backfill["unfilled"],
            "kept_with_late_listing": sorted(
                symbol
                for symbol, record in diagnosis.items()
                if record.get("status") == "late_listing" and symbol in sample["symbols"]
            ),
        }
    resolved_universe = sample["symbols"]
    # Everything is written into ``staged`` first and moved into place only after
    # the whole cache exists, so a failure at any point before the commit leaves
    # the target exactly as it was.
    target.mkdir(parents=True, exist_ok=True)
    staged = target.parent / f".{target.name}.staging-{os.getpid()}"
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    target = staged

    # --- prices: per symbol, because a cache only covers what it holds -------
    # The old arithmetic compared the local cache's *date edges* with the
    # contract and concluded that everything inside those edges was covered.
    # That is true for the names the cache holds and false for every other name:
    # the drawn universe overlaps the local cache by a handful of symbols, so
    # most of it got a few days from the vendor and nothing else.  The plan is
    # now built per symbol and grouped by identical window, so the request count
    # stays at the number of distinct windows rather than the symbol count.
    price_plan = price_pull_plan(resolved_universe, local_prices)
    pulled_frames: list[pd.DataFrame] = []
    pulled_calls = 0
    pulled_dates: list[str] = []
    pull_report: list[dict[str, Any]] = []
    for group in ("full", "before", "after"):
        entry = price_plan.get(group)
        if entry is None:
            continue
        window = entry["window"]
        symbols = sorted(entry["symbols"])
        frame, manifest_part = price_pull(rqdatac, symbols, window)
        pulled_frames.append(frame)
        pulled_calls += manifest_part.api_calls
        pulled_dates.append(f"{window[0]}..{window[1]}")
        pull_report.append(
            {"group": group, "window": list(window), "symbols": len(symbols), "api_calls": manifest_part.api_calls}
        )
    calls += pulled_calls
    windows = {
        "full": price_plan.get("full", {}).get("window"),
        "before": price_plan.get("before", {}).get("window"),
        "after": price_plan.get("after", {}).get("window"),
    }
    if pulled_frames:
        vendor_prices = pd.concat(pulled_frames, ignore_index=True)
    else:
        vendor_prices = None

    # A symbol the local cache cannot serve is recorded, not silently dropped:
    # the later report says which names still have no rows after the pull.
    local_held = set()
    if local_prices is not None and not local_prices.empty:
        local_held = {str(s) for s in local_prices["symbol"].unique()}
    symbols_not_in_local = sorted(set(resolved_universe) - local_held)

    prices = merge_price_frames(_subset(local_prices, resolved_universe), vendor_prices)
    # The contract is a closed window.  The 22-23 source cache runs to 2026, and
    # merging it whole would put 2025-2026 rows in a cache declared as
    # 2020-01-01..2024-12-31 -- a manifest that disagrees with its own files.
    prices = prices.loc[
        (pd.to_datetime(prices["dt"]) >= pd.Timestamp(PRICE_START))
        & (pd.to_datetime(prices["dt"]) <= pd.Timestamp(PRICE_END))
    ].reset_index(drop=True)
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(prices["dt"]).unique()))
    # Per-symbol actual span, so the report can say whether any name falls short
    # of the window instead of only reporting a pooled missing rate.
    spans: dict[str, dict[str, Any]] = {}
    if not prices.empty:
        by_symbol = prices.assign(dt=pd.to_datetime(prices["dt"])).groupby(prices["symbol"].astype(str))
        for symbol, part in by_symbol:
            spans[str(symbol)] = {
                "start": part["dt"].min().strftime("%Y-%m-%d"),
                "end": part["dt"].max().strftime("%Y-%m-%d"),
                "rows": int(len(part)),
            }
    empty_symbols = sorted(set(resolved_universe) - set(spans))

    price_fields = {
        name: price_coverage(prices, symbols=resolved_universe, calendar=calendar, field=name)
        for name in price_field_names(prices)
    }
    for name, cov in price_fields.items():
        cov.origin = _price_origin(
            name=name,
            local=local_prices,
            vendor=vendor_prices,
            windows=windows,
            local_dates=local_price_provenance.get("window"),
        )
    dump_path = target / f"{WORKER_CLOSE_NAME}.parquet"
    # Every name the write path produces is recorded here as it is produced.
    # ``verify_staged`` compares this record against the directory, so the two
    # sides can disagree -- a scan of the staging directory compared with itself
    # could not.  The helpers below write several files each, so their names are
    # derived from the same inputs they are given rather than re-scanned.
    written_names: list[str] = []
    _write_dump(target, WORKER_CLOSE_NAME, prices.loc[:, ["dt", "symbol", WORKER_CLOSE_NAME]])
    written_names.append(f"{WORKER_CLOSE_NAME}.parquet")
    worker_names = worker_layout_names(prices)
    _write_worker_layout(target, prices)
    written_names.extend(worker_names)
    cache_manifest = CacheManifest(
        index_code="+".join(BASE_INDICES),
        symbols=tuple(resolved_universe),
        start=calendar.min().strftime("%Y-%m-%d"),
        end=calendar.max().strftime("%Y-%m-%d"),
        field=WORKER_CLOSE_NAME,
        api_calls=pulled_calls,
        rows=int(len(prices)),
    )
    written_names.append(CACHE_MANIFEST)
    (target / CACHE_MANIFEST).write_text(
        json.dumps(
            CachedManifest(
                index_code=cache_manifest.index_code,
                symbols=tuple(resolved_universe),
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

    # --- financials: local quarters kept, the gap pulled ----------------------
    pending_notes: list[str] = []
    pulled_quarters: tuple[str, str] | None = None
    local_financials, local_financial_provenance = load_local_financials(local_root)
    local_financials = _subset(local_financials, resolved_universe)
    # Per symbol for the same reason as prices: a quarter that one symbol holds
    # is not evidence that another symbol holds it.
    gap, financial_plan = financial_pull_plan(resolved_universe, local_financials)
    vendor_financials = None
    vendor_financial_calls = 0
    vendor_rows: dict[str, int] = {}
    if gap is not None:
        vendor_financials, vendor_rows = fundamental_pull(
            symbols=resolved_universe, start_quarter=gap[0], end_quarter=gap[1]
        )
        vendor_financial_calls = len(FINANCIAL_TABLES)
        calls += vendor_financial_calls
        # The vendor answers a gap with whatever it has.  A frame whose quarters
        # are all unreadable is not a filled gap, and letting it through would
        # report ``financial_pull_quarters`` as covered when nothing usable came
        # back.  Recording ``None`` is the honest answer: the pull happened (the
        # call count says so) but no quarter was gained.
        if _pull_carries_quarters(vendor_financials):
            pulled_quarters = tuple(gap)
        else:
            pulled_quarters = None
            notes_gap_unfilled = (
                f"the vendor pull for {gap[0]}..{gap[1]} returned no usable report quarter; "
                "the cache is built from the local quarters alone"
            )
            pending_notes.append(notes_gap_unfilled)

    financials, origin_map = merge_financials(local_financials, vendor_financials)
    financial_fields: dict[str, dict[str, Coverage]] = {}
    # Only tables that actually carry rows contribute to the report window.  A
    # table with no rows yields ``NaT`` from ``.min()``, and ``NaT.strftime``
    # raises ``ValueError`` -- an internal pandas message standing in for the
    # real fact, which is that this table is empty.
    report_bounds: list[pd.Timestamp] = []
    empty_tables: list[str] = []
    for table in FINANCIAL_TABLES:
        part = financials.loc[financials["table"] == table].drop(columns=["table"]).reset_index(drop=True)
        part.to_parquet(target / f"{table}.parquet", engine="pyarrow", index=False)
        written_names.append(f"{table}.parquet")
        if part.empty:
            empty_tables.append(table)
        else:
            reports = pd.to_datetime(part["report"]).dropna()
            if not reports.empty:
                report_bounds.extend([reports.min(), reports.max()])
        table_origin = origin_map.get(table, {})
        financial_fields[table] = {}
        for name in FINANCIAL_FIELDS[table]:
            cov = financial_coverage(part, symbols=resolved_universe, factor=name)
            cov.origin = _origin_union(table_origin.values())
            financial_fields[table][name] = cov

    if not report_bounds:
        raise ValueError(
            "no financial rows for any of "
            f"{list(FINANCIAL_TABLES)} after merging {local_root} with the vendor pull; "
            "refusing to write a cache whose financial tables are all empty"
        )
    financial_report_window = (
        min(report_bounds).strftime("%Y-%m-%d"),
        max(report_bounds).strftime("%Y-%m-%d"),
    )

    # --- industry: local intervals kept, vendor asked only if it has to ------
    local_industry, local_industry_provenance = load_local_industry(local_root)
    vendor_industry = None
    vendor_industry_calls = 0
    industry_codes: tuple[str, ...] = ()
    industry_gap = _industry_gap(local_industry, resolved_universe, calendar)
    if industry_gap is not None:
        vendor_industry, industry_codes, vendor_industry_calls = industry_pull(
            symbols=resolved_universe, start=industry_gap[0], end=industry_gap[1]
        )
        calls += vendor_industry_calls
    industry, industry_provenance = merge_industry(local_industry, vendor_industry, universe=resolved_universe)
    industry.to_parquet(target / INDUSTRY_FILE, engine="pyarrow", index=False)
    written_names.append(INDUSTRY_FILE)
    if not industry_codes:
        industry_codes = tuple(sorted(industry["indus_code"].astype(str).unique()))

    written_names.append(FUNDAMENTALS_MANIFEST)
    (target / FUNDAMENTALS_MANIFEST).write_text(
        json.dumps(
            {
                "symbols": list(resolved_universe),
                "symbol_count": len(resolved_universe),
                # The quarters the *files* cover, not the range the merge is
                # contracted to span.  Those differ whenever the local cache
                # starts later than 2016q4, and a manifest that disagrees with
                # the parquet beside it is the same defect as a mislabelled key.
                "start_quarter": _quarter_label(financial_report_window[0]),
                "end_quarter": _quarter_label(financial_report_window[1]),
                "fields": {table: sorted(FINANCIAL_FIELDS[table]) for table in FINANCIAL_TABLES},
                "field_count": sum(len(names) for names in FINANCIAL_FIELDS.values()),
                "rows": {table: int(len(financials.loc[financials["table"] == table])) for table in FINANCIAL_TABLES},
                "vendor_rows": vendor_rows,
                "industry_groups": list(industry_codes),
                "industry_group_count": len(industry_codes),
                "api_calls": vendor_financial_calls + vendor_industry_calls,
                "origin": origin_map,
                "industry_origin": industry_provenance,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # --- provenance and notes ------------------------------------------------
    sources = {
        "local": {
            "root": str(local_root) if local_root is not None else None,
            "price": local_price_provenance,
            "financials": local_financial_provenance,
            "industry": local_industry_provenance,
        },
        "rqdatac": {
            "version": getattr(rqdatac, "__version__", "unknown"),
            # ``env`` or ``local``: which licence this run used.  Says nothing
            # about the credentials, only that an account was supplied.
            "account": account,
            "price_windows": pulled_dates,
            "price_pull_groups": pull_report,
            "financial_quarters": list(gap) if gap else [],
            "financial_pull_quarters": list(pulled_quarters) if pulled_quarters else [],
            "financial_plan": financial_plan,
            "industry_window": list(industry_gap) if industry_gap else [],
            "api_calls": calls,
        },
        "merged_windows": {
            "price": [calendar.min().strftime("%Y-%m-%d"), calendar.max().strftime("%Y-%m-%d")],
            "financial_reports": list(financial_report_window),
            "financial_tables_empty": empty_tables,
        },
        "price_coverage": {
            # A pooled missing rate hides the shape; these say which names have
            # no rows at all and which fall short of the window.
            "symbols": len(spans),
            "symbols_with_no_rows": empty_symbols,
            "symbols_not_in_local_cache": symbols_not_in_local,
            "earliest_start": min((s["start"] for s in spans.values()), default=None),
            "latest_end": max((s["end"] for s in spans.values()), default=None),
            "short_of_window": sorted(
                {
                    symbol
                    for symbol, span in spans.items()
                    if span["start"] > PRICE_START or span["end"] < _last_trading_day(prices)
                }
            ),
            "spans": {symbol: spans[symbol] for symbol in sorted(spans)},
        },
        "financial_report_ranges": {
            table: (
                {
                    "report_start": pd.to_datetime(
                        financials.loc[financials["table"] == table, "report"]
                    ).min().strftime("%Y-%m-%d"),
                    "report_end": pd.to_datetime(
                        financials.loc[financials["table"] == table, "report"]
                    ).max().strftime("%Y-%m-%d"),
                    "rows": int((financials["table"] == table).sum()),
                }
                if not financials.loc[financials["table"] == table].empty
                else {"report_start": None, "report_end": None, "rows": 0}
            )
            for table in FINANCIAL_TABLES
        },
    }

    notes = [f"on-disk price field -> vendor field: {VENDOR_NAME_COMPANION}", *pending_notes]
    actual_start = calendar.min().strftime("%Y-%m-%d")
    if actual_start != PRICE_START:
        notes.append(
            f"requested {PRICE_START}..{PRICE_END}; first cached trading day is {actual_start} "
            f"(not a trading day, or the name was not yet listed)"
        )
    actual_end = calendar.max().strftime("%Y-%m-%d")
    if actual_end != PRICE_END:
        notes.append(f"requested end {PRICE_END}; last cached trading day is {actual_end}")
    if pulled_dates:
        notes.append("price rows merged from the local cache with vendor pulls at " + ", ".join(pulled_dates))
    else:
        notes.append("price rows served entirely by the local cache; no vendor price pull was needed")
    if gap:
        notes.append(f"financial quarters {gap[0]}..{gap[1]} pulled from the vendor; earlier quarters come from the local cache")
    else:
        notes.append("no financial quarter needed a vendor pull")
    if not universe_plan["rule_applied"]:
        notes.append(
            "the stratified draw was not applied; the symbol set was supplied by the caller and "
            "is recorded under universe_plan"
        )
    notes.append("no field is zero-filled or forward-filled; absent fields are reported at missing_rate=1.0")

    manifest = PrepManifest(
        base_indices=BASE_INDICES,
        sampling_rule=(
            f"{PER_INDUSTRY} names per CITIC level-1 group, drawn with numpy default_rng({SEED}) "
            f"from each sorted group; groups with fewer contribute all of theirs; "
            f"the remainder is filled from unselected names in code order"
            if universe_plan["rule_applied"]
            else "not applied for this cache; see universe_plan"
        ),
        seed=SEED,
        universe_size=UNIVERSE_SIZE,
        per_industry_target=PER_INDUSTRY,
        industry_distribution=sample["industry_distribution"],
        industry_shortfalls=sample["industry_shortfalls"],
        fill_symbols=sample["fill_symbols"],
        symbols=resolved_universe,
        price_request=(PRICE_START, PRICE_END),
        price_window=(actual_start, actual_end),
        financial_quarters=(FINANCIAL_START_QUARTER, FINANCIAL_END_QUARTER),
        financial_report_window=financial_report_window,
        financial_pull_quarters=pulled_quarters,
        price_fields=price_fields,
        financial_fields=financial_fields,
        industry_coverage=industry_coverage(industry, resolved_universe, calendar),
        shortfall=[],
        coverage_threshold=COVERAGE_THRESHOLD,
        api_calls=calls,
        fetched_at=_now(),
        source=(
            f"local cache {local_root} + rqdatac {getattr(rqdatac, '__version__', 'unknown')} "
            f"/ industry {INDUSTRY_SOURCE}"
            if local_root is not None
            else f"rqdatac {getattr(rqdatac, '__version__', 'unknown')} / industry {INDUSTRY_SOURCE}"
        ),
        notes=notes,
        sources=sources,
        universe_plan=universe_plan,
    )
    payload = manifest.as_payload()
    payload["shortfall"] = shortfall(payload, COVERAGE_THRESHOLD)
    manifest.shortfall = payload["shortfall"]

    # --- commit: verify the staged copy, back up, then replace file by file ---
    # ``expected_files`` is what the write path *says* it produced, not what the
    # directory happens to contain.  Deriving it from the directory made the
    # comparison compare a set with itself: ``missing`` and ``unexpected`` were
    # empty by construction, so the check could not fail.  ``prep_manifest.json``
    # and ``coverage_report.json`` are written after the replace and so are
    # deliberately absent from this list.
    # ``set`` because the close dump and the worker layout both write
    # ``adjclose.parquet``; two writers producing one name is fine, one name
    # counted twice against the directory is not.
    expected_files = sorted(set(written_names))
    verify_staged(
        staged,
        expected_files=expected_files,
        price_fields=sorted(price_fields),
    )
    backup = backup_target(output_root)
    written, removed, preserved = replace_target(staged, output_root)
    # The staging directory is empty once every file has been moved.  Leave it
    # in place: this tree is under the user's cloud sync, and a removal that
    # fails on a synced directory would turn a completed write into an
    # exception after the target already holds the new cache.
    staged_cleanup = "left in place; empty after the move" if staged.exists() else "removed"
    written = sorted(written)
    payload["backup"] = {
        "path": str(backup) if backup is not None else None,
        "files": sorted(path.name for path in backup.iterdir()) if backup is not None else [],
        "created": backup is not None,
    }
    payload["target_root"] = str(output_root)
    payload["replaced_files"] = written
    payload["post_replace_files"] = sorted(POST_REPLACE_FILES)
    payload["removed_files"] = sorted(removed)
    payload["preserved_files"] = sorted(preserved)
    payload["written_files"] = sorted([*written, *POST_REPLACE_FILES])
    payload["staging_dir"] = str(staged)
    payload["staging_check"] = (
        f"verified {len(expected_files)} staged files against the write path's own record"
    )
    payload["staging_cleanup"] = staged_cleanup
    payload["sources"]["backup"] = payload["backup"]
    sources = payload["sources"]

    (output_root / PREP_MANIFEST).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_root / COVERAGE_FILE).write_text(
        json.dumps(
            {
                "price_fields": payload["price_fields"],
                "financial_fields": payload["financial_fields"],
                "industry_coverage": payload["industry_coverage"],
                "shortfall": payload["shortfall"],
                "threshold": COVERAGE_THRESHOLD,
                "target_root": payload["target_root"],
                "backup": payload["backup"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return load_prep_manifest(output_root)


def load_local_prices(source_root: str | Path | None) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Rebuild the wide price frame from an existing cache's per-field files.

    The local cache keeps one long file per field (``adjclose.parquet`` and
    friends), so the merge needs a join on ``(dt, symbol)``.  Only fields that
    exist are read: a field the local cache never had is simply absent, and its
    absence is what the shortfall list reports.
    """

    if source_root is None:
        return None, {"root": None, "status": "absent"}
    root = Path(source_root)
    from rdagent.scenarios.gf_quant.strategy.search.data_cache import _PRICE_FIELDS

    wanted = []
    for name in (*_PRICE_FIELDS, *_VALUATION_FIELDS):
        # Both sides are translated: the price pulls use vendor names and the
        # valuation pull uses vendor names too, but every file on disk is
        # written under the DSL name (``market_cap`` -> ``mv``), so looking for
        # the vendor spelling silently misses the whole valuation family.
        on_disk = _FIELD_ALIASES.get(name, name)
        if on_disk not in wanted:
            wanted.append(on_disk)
    merged: pd.DataFrame | None = None
    present: list[str] = []
    for name in wanted:
        path = root / f"{name}.parquet"
        if not path.exists():
            continue
        panel = pd.read_parquet(path, engine="pyarrow")
        panel = panel.rename(columns={"value": name})
        if "dt" not in panel.columns or "symbol" not in panel.columns:
            continue
        panel["dt"] = pd.to_datetime(panel["dt"]).dt.normalize()
        present.append(name)
        merged = panel.loc[:, ["dt", "symbol", name]] if merged is None else merged.merge(
            panel.loc[:, ["dt", "symbol", name]], on=["dt", "symbol"], how="outer"
        )
    if merged is None:
        return None, {"root": str(root), "status": "empty"}
    dates = pd.DatetimeIndex(sorted(merged["dt"].unique()))
    return merged, {
        "root": str(root),
        "status": "read",
        "fields": present,
        "window": [dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")],
        "rows": int(len(merged)),
    }


def _subset(frame: pd.DataFrame | None, universe: Sequence[str]) -> pd.DataFrame | None:
    """Restrict a frame to ``universe``; ``None`` stays ``None``."""

    if frame is None:
        return None
    return frame.loc[frame["symbol"].astype(str).isin({str(symbol) for symbol in universe})].reset_index(drop=True)


def _origin_union(origins: Any) -> str:
    distinct = set(origins)
    if not distinct:
        return NOT_FETCHED
    if distinct == {"local"}:
        return "local_cache"
    if distinct == {"rqdatac"}:
        return "rqdatac"
    return "both"


def _price_origin(
    *,
    name: str,
    local: pd.DataFrame | None,
    vendor: pd.DataFrame | None,
    windows: Mapping[str, Any],
    local_dates: Sequence[str] | None,
) -> str:
    """Where one price field's rows came from.

    A field present in both sources is ``both`` only if the vendor pull actually
    contributed rows for it; a field the vendor omitted but the local cache has
    is ``local_cache``, and one neither source delivered is ``not_fetched``.
    """

    in_local = local is not None and name in local.columns
    has_vendor_gap = any(windows.get(side) for side in ("before", "after"))
    in_vendor = vendor is not None and name in vendor.columns
    if in_local and in_vendor:
        return "both"
    if in_vendor:
        return "rqdatac"
    if in_local:
        return "local_cache"
    return "not_fetched" if has_vendor_gap or local is not None else NOT_FETCHED


def _industry_gap(
    local: pd.DataFrame | None, universe: Sequence[str], calendar: pd.DatetimeIndex
) -> tuple[str, str] | None:
    """The window the vendor still has to supply for industry intervals.

    ``None`` when every symbol in the sample has an interval covering the first
    and last cached trading day.  Otherwise the whole requested window is asked
    for, because an interval that starts after the first trading day cannot be
    repaired by asking for its tail alone.
    """

    if local is None or local.empty or len(calendar) == 0:
        return PRICE_START, PRICE_END
    first, last = calendar.min(), calendar.max()
    covered: set[str] = set()
    for row in local.itertuples(index=False):
        if pd.Timestamp(row.beg_date) <= first and pd.Timestamp(row.end_date) >= last:
            covered.add(str(row.symbol))
    if {str(symbol) for symbol in universe} <= covered:
        return None
    return PRICE_START, PRICE_END


def load_prep_manifest(root: str | Path = DEFAULT_OUTPUT) -> PrepManifest:
    payload = json.loads((Path(root) / PREP_MANIFEST).read_text(encoding="utf-8"))

    def _cov(raw: Mapping[str, Any]) -> Coverage:
        return Coverage(
            start=raw["start"],
            end=raw["end"],
            rows=raw["rows"],
            expected_rows=raw["expected_rows"],
            missing_rate=raw["missing_rate"],
            origin=raw.get("origin", ""),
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
        financial_pull_quarters=(
            tuple(payload["financial_pull_quarters"]) if payload.get("financial_pull_quarters") else None
        ),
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
        sources=dict(payload.get("sources", {})),
        target_root=str(payload.get("target_root", "")),
        backup=dict(payload.get("backup", {})),
        replaced_files=list(payload.get("replaced_files", [])),
        post_replace_files=list(payload.get("post_replace_files", [])),
        removed_files=list(payload.get("removed_files", [])),
        preserved_files=list(payload.get("preserved_files", [])),
        staging_dir=str(payload.get("staging_dir", "")),
        staging_check=str(payload.get("staging_check", "")),
        universe_plan=dict(payload.get("universe_plan", {})),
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


def read_universe(path: str | Path) -> tuple[str, ...]:
    """The symbol list from an existing cache manifest.

    Accepts either the search cache's ``manifest.json`` or this script's
    ``prep_manifest.json``; both carry a ``symbols`` list.  Used when the
    stratified draw cannot run because the vendor's industry map is unavailable.
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    symbols = payload.get("symbols")
    if not symbols:
        raise ValueError(f"{path} has no symbols list")
    return tuple(sorted(str(symbol) for symbol in symbols))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "target cache directory.  A build needs one: the historical cache is "
            "read, never written.  Without it, --verify-only reads the historical cache."
        ),
    )
    parser.add_argument("--probe", action="store_true", help="licence/quota check only, then exit")
    parser.add_argument("--force", action="store_true", help="re-pull even when a manifest exists")
    parser.add_argument("--verify-only", action="store_true", help="recompute coverage from the files on disk")
    parser.add_argument(
        "--local-root",
        default=str(LOCAL_SOURCE_CACHE),
        help="cache to merge from; the vendor is only asked for the gaps it does not cover",
    )
    parser.add_argument(
        "--universe-from",
        default=None,
        help="read the symbol list from an existing manifest instead of drawing the stratified sample; "
        "needed when the vendor's industry map is unavailable",
    )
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
        print(
            json.dumps(
                verify(args.out or DEFAULT_OUTPUT), ensure_ascii=False, indent=2, default=str
            )
        )
        return 0

    started = time.time()
    if args.out is None:
        # The cache this script once wrote into production is read, never
        # written: a build has to say where it goes, so that nothing here can
        # replace the historical data by accident.
        print(
            json.dumps(
                {
                    "ok": False,
                    "stage": "prepare",
                    "error": (
                        "a build needs an explicit --out; the historical cache at "
                        f"{DEFAULT_OUTPUT} is read, never written"
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    if args.universe_from is None:
        # The sixty-name sample this command used to draw is retired: the cache a
        # run reads is the full-index one, and a sample of the market cannot be
        # compared with the whole of it.  A caller that names its own universe
        # still gets exactly that universe, with no sample and no rule applied.
        print(
            json.dumps(
                {
                    "ok": False,
                    "stage": "prepare",
                    "error": (
                        "this command no longer draws the sixty-name sample; build the "
                        "full-index cache with scripts/build_csi_all_share_cache.py, or "
                        "pass --universe-from <manifest> to build a cache for an explicit "
                        "list of names"
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    # A refine/reuse run must be distinguishable from a fresh pull: without
    # ``--force`` the existing manifest is returned as-is, so ``api_calls`` and
    # ``price_window`` describe the *original* run.  Reporting them under a bare
    # ``ok: true`` makes the output look like a completed pull.
    target = Path(args.out)
    reuse_candidate = (target / PREP_MANIFEST).exists() and not args.force
    try:
        universe = read_universe(args.universe_from) if args.universe_from else None
        manifest = prepare(args.out, force=args.force, local_root=args.local_root, universe=universe)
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
    reused = reuse_candidate and (target / PREP_MANIFEST).exists()
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(target),
                "reused": reused,
                "data_source": (
                    f"existing manifest at {target / PREP_MANIFEST}; nothing was pulled or written"
                    if reused
                    else "this run"
                ),
                "fetched_at": payload.get("fetched_at"),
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
