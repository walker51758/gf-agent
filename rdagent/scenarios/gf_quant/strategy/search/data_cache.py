"""Local rqdatac cache for the MCTS search loop.

The search evaluates candidates against a *local* backtest engine, so it needs
one local copy of the market panels the engine reads: a long-format close table
(``dt`` / ``symbol`` / ``value``, identical to the GF dump layout) and one wide
return panel per symbol.  Both are produced from a single rqdatac batch pull and
written under ``git_ignore_folder/`` -- the repository's existing ignore root --
so a cache never reaches version control.

The directory a run reads is named by the caller, and the default is the cache
that holds the whole universe rather than a sample of it: every name that was
an index member on at least one day of the window.  The older, 60-name cache
is still on disk and still readable when a caller points at it by path; it is
no longer what a run falls back to, and nothing in this module pulls a smaller
one on its own.

The layout deliberately mirrors what the two readers already expect:

* :meth:`SearchDataCache.close_wide` returns ``index=dt`` / ``columns=symbol``,
  the shape ``backtest.run_portfolio_backtest`` consumes as ``returns``;
* :meth:`SearchDataCache.write_dump` writes ``adjclose.parquet`` in the same
  long format ``scripts/gf_quant_strategy_worker.py:_load_close`` reads, so the
  same cache can serve a future worker run without conversion.

Every panel is written with the adjusted close field, because the backtest
labels returns from it: a raw close would silently mix in dividend and split
jumps and make every candidate's Q incomparable to a future data-machine run.

One caveat about re-pulling, measured rather than assumed: the vendor anchors
its pre-adjustment at the *pull date*, not at the requested ``end``, so pulling
the same span a week apart returns levels scaled by a per-symbol constant (60 of
60 symbols had a constant ratio between two such pulls, the widest within-symbol
spread being 6.7e-16).  Daily returns are therefore reproducible while the
levels are not, and comparing two vintages level by level reports a difference
that no return-based number sees.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from rdagent.scenarios.gf_quant.strategy.search.isolation import PRODUCTION_CACHE_NAME

# The older cache, 60 names.  Kept on disk and kept readable by path; a run
# gets it only when it asks for it.
LEGACY_CACHE_NAME = "search_cache"

# The pull's own defaults are no longer part of the runtime's face: a regular
# run reads the cache directory it is pointed at, and building a cache is the
# job of the scripts under ``scripts/`` rather than of this module.  The smaller
# pull that used to live here is what the full-index cache replaced.
# The close field under its DSL name, matching ``WORKER_CLOSE_NAME`` and the
# worker's ``evaluation_close_field`` default.  Storing and referring to it by
# the same name is what lets one cache serve the search, the factor evaluator and
# a future worker run without a rename step in between.
DEFAULT_FIELD = "adjclose"

# rqdatac's stock price API returns one row per symbol/date with the fields
# below.  The cache stores them so the factor DSL has the vocabulary it is
# prompted with: the four adjusted prices for bar-shape expressions, ``volume``
# for liquidity, and the two that the proposer actually emits -- ``amount``
# (traded value) and ``turnover`` (share turnover).  rqdatac names those two
# ``total_turnover`` and ``num_trades`` respectively, so the pull asks for its
# names and the dump renames them to the DSL's.  Without this mapping a proposed
# expression such as ``ts_mean(amount, 20)`` would fail on a missing file rather
# than on its merit.
#
# ``open``/``high``/``low`` are pulled under ``adjust_type="pre"`` exactly like
# ``close``, so the dump's ``adjopen``/``adjhigh``/``adjlow`` are the adjusted
# bars the DSL's ``adj*`` names promise.  Leaving them out is what made every
# expression that named them die on a missing file.
_PRICE_FIELDS = (
    "close",
    "open",
    "high",
    "low",
    "volume",
    "total_turnover",
    "num_trades",
)

# Market value and the three valuation ratios come from a different endpoint
# (``get_factor``): they are derived valuation series rather than price bars.
# They are pulled anyway because the DSL is prompted with ``mv``/``pb``/``pe``/
# ``ps`` and every fundamental candidate normalises by one of them.
_VALUATION_FIELDS = ("market_cap", "pb_ratio", "pe_ratio", "ps_ratio")

# rqdatac field -> the name the factor DSL and the worker loaders use.
_FIELD_ALIASES = {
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

# The dump additionally exposes two worker-compatible names so the same cache
# directory can serve as a ``base_path`` for the existing GF worker loaders
# without a conversion step:
#
# * ``adjclose.parquet`` -- the close column under the worker's canonical field
#   name (``evaluation_close_field`` defaults to ``adjclose``);
# * ``volume.parquet``    -- the volume column, same long layout;
# * ``calendar.parquet``  -- the trading calendar ``PanelLoader.calendar`` reads,
#   needing only a ``trade_dt`` column.
#
# All three use the GF dump's long layout (``dt``/``symbol``/``value``, with
# ``calendar`` the documented exception), which is what makes the directory
# drop-in compatible rather than merely similar.
WORKER_CLOSE_NAME = "adjclose"
WORKER_VOLUME_NAME = "volume"
WORKER_CALENDAR_NAME = "calendar"

CACHE_MANIFEST = "manifest.json"
#: The builder's own manifest, when the cache was written by a builder that
#: keeps one.  It names the universe rule the cache was built under.
BUILD_MANIFEST = "cache_manifest.json"
#: The daily membership of the index, one row per (day, member).  It is a fact
#: about the index, not a filter the engine applies to the cross-section.
MEMBERSHIP_DAILY_FILE = "membership_daily.parquet"
#: The same membership collapsed into contiguous intervals, one per stretch.
MEMBERSHIP_INTERVALS_FILE = "membership_intervals.parquet"


@dataclass(frozen=True)
class CacheManifest:
    """What was pulled, when, and with how many rqdatac calls.

    ``api_calls`` is recorded rather than inferred: the acceptance criterion for
    the demo is a stated call count, and guessing it after the fact would be a
    number with no evidence behind it.
    """

    index_code: str
    symbols: tuple[str, ...]
    start: str
    end: str
    field: str
    api_calls: int
    rows: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "index_code": self.index_code,
            "symbols": list(self.symbols),
            "symbol_count": len(self.symbols),
            "start": self.start,
            "end": self.end,
            "field": self.field,
            "api_calls": self.api_calls,
            "rows": self.rows,
        }


def default_cache_root() -> Path:
    """The cache a run reads when the caller names none.

    This is the full-index cache: every name that was a member of the index on
    at least one day of the window, not a fixed sample of them.  The older,
    60-name cache is still on disk and still readable by path -- see
    :func:`legacy_cache_root` -- but it is no longer the default, so a run that
    says nothing about its cache gets the whole universe rather than a slice.

    This module sits at ``<repo>/rdagent/scenarios/gf_quant/strategy/search/``,
    so the repository root is five levels up, not four -- the four-level jump
    used elsewhere in the strategy package lands on ``rdagent/`` itself.  The
    resolved path is checked against a marker before it is used, so a future
    move of this file fails loudly here instead of quietly writing a cache into
    a directory that is not ignored.
    """

    return _ignore_root() / PRODUCTION_CACHE_NAME


def legacy_cache_root() -> Path:
    """The older, 60-name cache, by path.

    It is kept on disk and kept readable: a run that names it explicitly still
    reads it, and the trees it produced still replay.  It is simply not what a
    run gets when it does not say.
    """

    return _ignore_root() / LEGACY_CACHE_NAME


def _ignore_root() -> Path:
    """The repository's ignore root, resolved from this file's location."""

    root = Path(__file__).resolve().parents[5]
    if not (root / "rdagent").is_dir():
        raise RuntimeError(
            f"cannot locate the repository root from {__file__}: {root} has no rdagent/ directory"
        )
    return root / "git_ignore_folder" / "gf_quant"


def _require_rqdatac() -> Any:
    try:
        import rqdatac
    except ImportError as exc:  # pragma: no cover - depends on the local licence
        raise RuntimeError(
            "rqdatac is required to pull the search cache; install and licence it, "
            "or point the search at an existing cache directory"
        ) from exc
    return rqdatac


@dataclass(frozen=True)
class CachedManifest(CacheManifest):
    """A manifest that also reports where and how large its dump is.

    The size is measured from the file rather than estimated from the row count:
    the report states the on-disk size, and an estimate would be a different
    number wearing the same label.
    """

    dump_path: str = ""
    dump_bytes: int = 0

    def as_payload(self) -> dict[str, Any]:
        return {**super().as_payload(), "dump_path": self.dump_path, "dump_bytes": self.dump_bytes}


def _write_dump(root: Path, field: str, frame: pd.DataFrame) -> None:
    path = root / f"{field}.parquet"
    frame.to_parquet(path, engine="pyarrow", index=False)


def _write_worker_layout(root: Path, frame: pd.DataFrame) -> None:
    """Write the worker-compatible dump beside the search's own copy.

    The long frame carries ``dt``/``symbol`` plus one column per pulled field.
    Each field is emitted as its own ``(dt, symbol, value)`` file under the
    worker's field name, which is the layout ``PanelLoader._load_direct`` reads.
    The calendar is derived from the dates actually present rather than from a
    separate fetch: rqdatac's own trading calendar is exactly the set of dates
    the batch returned for these symbols.
    """

    columns = ["dt", "symbol"]
    for name in sorted(set(_FIELD_ALIASES.values())):
        if name not in frame.columns:
            continue
        long = frame.loc[:, [*columns, name]].rename(columns={name: "value"})
        long.to_parquet(root / f"{name}.parquet", engine="pyarrow", index=False)
    calendar = pd.DataFrame({"trade_dt": pd.DatetimeIndex(sorted(frame["dt"].unique()))})
    calendar.to_parquet(root / f"{WORKER_CALENDAR_NAME}.parquet", engine="pyarrow", index=False)


def load_manifest(root: str | Path | None = None) -> CacheManifest:
    target = Path(root) if root is not None else default_cache_root()
    payload = json.loads((target / CACHE_MANIFEST).read_text(encoding="utf-8"))
    return CacheManifest(
        index_code=str(payload["index_code"]),
        symbols=tuple(str(value) for value in payload["symbols"]),
        start=str(payload["start"]),
        end=str(payload["end"]),
        field=str(payload["field"]),
        api_calls=int(payload["api_calls"]),
        rows=int(payload["rows"]),
    )


def describe_universe(root: str | Path | None = None) -> dict[str, Any]:
    """What the cache's universe is, and where the daily membership lives.

    The two are different facts, and the difference matters to anyone reading a
    number a run produced.  The *universe* is the set of names the cache holds:
    for the full-index cache, every name that was an index member on at least
    one day of the window, so a name that joined late or left early is in it
    too.  The *daily membership* is the finer fact -- which names were members
    on which day -- and it sits beside the price panels as its own file.

    The engine ranks the union.  It does not narrow the cross-section to the
    members of any particular day, and nothing here changes that.  The
    membership files are reported so that an operator can narrow the universe
    deliberately, and so that a reader of a run's numbers knows the finer fact
    is on disk and available.
    """

    target = Path(root) if root is not None else default_cache_root()
    description: dict[str, Any] = {
        "cache_root": str(target),
        "symbol_count": 0,
        "start": "",
        "end": "",
        "index_code": "",
        "universe_rule": "",
        "membership": {
            "daily_file": MEMBERSHIP_DAILY_FILE,
            "daily_present": False,
            "daily_rows": None,
            "intervals_file": MEMBERSHIP_INTERVALS_FILE,
            "intervals_present": False,
            "intervals_rows": None,
            "applied_as_filter": False,
        },
    }
    manifest = _read_json(target / CACHE_MANIFEST)
    if manifest:
        description["symbol_count"] = int(
            manifest.get("symbol_count") or len(manifest.get("symbols") or ())
        )
        description["start"] = str(manifest.get("start") or "")
        description["end"] = str(manifest.get("end") or "")
        description["index_code"] = str(manifest.get("index_code") or "")
    build = _read_json(target / BUILD_MANIFEST)
    dataset = build.get("dataset")
    if isinstance(dataset, dict) and dataset.get("universe_rule"):
        description["universe_rule"] = str(dataset["universe_rule"])
    if not description["universe_rule"]:
        description["universe_rule"] = (
            "every name the cache holds; the index membership of each day is "
            "not applied as a filter"
        )
    membership = description["membership"]
    membership["daily_present"] = (target / MEMBERSHIP_DAILY_FILE).exists()
    membership["intervals_present"] = (target / MEMBERSHIP_INTERVALS_FILE).exists()
    if membership["daily_present"]:
        membership["daily_rows"] = _parquet_rows(target / MEMBERSHIP_DAILY_FILE)
    if membership["intervals_present"]:
        membership["intervals_rows"] = _parquet_rows(target / MEMBERSHIP_INTERVALS_FILE)
    return description


def _read_json(path: Path) -> dict[str, Any]:
    """One JSON object, or an empty mapping when the file is absent or unreadable."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(payload) if isinstance(payload, dict) else {}


def _parquet_rows(path: Path) -> int | None:
    """The number of rows a parquet file holds, read from its metadata.

    The metadata is read rather than the file: the daily membership is five
    million rows and the number of them is all that is being reported.
    """

    try:
        import pyarrow.parquet as pq
    except ImportError:  # pragma: no cover - pyarrow is a hard dependency
        return None
    try:
        return int(pq.ParquetFile(path).metadata.num_rows)
    except (OSError, ValueError):
        return None


class SearchDataCache:
    """Read side of the cache: the panels a backtest run needs.

    Constructed from a directory rather than pulling anything, so a run is
    reproducible from the cache alone and cannot silently hit the network.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_cache_root()
        self.manifest = load_manifest(self.root)

    @property
    def symbols(self) -> tuple[str, ...]:
        return self.manifest.symbols

    @property
    def field(self) -> str:
        return self.manifest.field

    def _dump(self) -> pd.DataFrame:
        """The close dump, keyed under the manifest's field name.

        The stored column is expected to be named after the field; the worker
        layout file of the same name is the same data in ``value`` form, so this
        reader accepts either rather than depending on which writer ran last.
        """

        path = self.root / f"{self.manifest.field}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"search cache dump is missing: {path}; re-pull with --refresh-data"
            )
        frame = pd.read_parquet(path, engine="pyarrow")
        if self.manifest.field not in frame.columns:
            if "value" in frame.columns:
                frame = frame.rename(columns={"value": self.manifest.field})
            else:
                raise ValueError(
                    f"cache dump {path} has no {self.manifest.field!r} column; "
                    f"got {sorted(map(str, frame.columns))}"
                )
        frame["dt"] = pd.to_datetime(frame["dt"]).dt.normalize()
        return frame

    def close_wide(self) -> pd.DataFrame:
        """``index=dt`` / ``columns=symbol`` close prices, wide and float.

        The long dump holds one row per (day, name), so the wide panel is a
        reshape rather than an aggregation.  ``pivot_table`` would group and
        aggregate five million rows to answer a question the data does not
        contain, which is why each row is written straight into its cell
        instead.  The two answers agree cell for cell; the duplicate count
        below is what makes that a statement rather than a hope.

        A dump that carries the same (day, name) twice falls back to the
        aggregating pivot, whose "last value wins" rule is the one a
        duplicated refresh row needs.
        """

        frame = self._dump()
        values = frame[self.manifest.field].to_numpy(dtype=float)
        dates = pd.DatetimeIndex(frame["dt"].unique()).sort_values()
        codes, symbols = pd.factorize(frame["symbol"], sort=True)
        date_codes = dates.get_indexer(frame["dt"])
        n_dates, n_symbols = len(dates), len(symbols)
        cells = np.full((n_dates, n_symbols), np.nan, dtype=float)
        cells[date_codes, codes] = values
        # A duplicate (day, name) would make the write above fill one cell
        # twice and lose a row on the floor.  The count says whether that
        # happened; when it did, the aggregating pivot answers it instead.
        written = np.bincount(date_codes.astype(np.int64) * n_symbols + codes)
        if written.size and int(written.max()) > 1:
            wide = frame.pivot_table(
                index="dt", columns="symbol", values=self.manifest.field, aggfunc="last"
            )
            return wide.sort_index().astype(float)
        wide = pd.DataFrame(cells, index=dates, columns=symbols)
        # ``pivot_table`` leaves out a name whose every value is missing; the
        # reshape keeps the column.  Dropping it here keeps the two answers
        # identical, and a name with no price at all is not a candidate.
        without_prices = np.isnan(cells).all(axis=0)
        if without_prices.any():
            wide = wide.loc[:, ~without_prices]
        return wide.sort_index().astype(float)

    def returns(self) -> pd.DataFrame:
        """Daily simple returns from the adjusted close panel.

        ``fill_method=None`` is deliberate: forward-filling a suspended name
        before differencing would turn a real gap into a fabricated flat day,
        which is exactly the kind of invented data the engine refuses to make
        up elsewhere.
        """

        return self.close_wide().pct_change(fill_method=None).iloc[1:]

    def trading_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.close_wide().index)

    def trading_window(self) -> tuple[str, str]:
        """The span of trading days the cache holds.

        This is the window a run asks for when it names none.  Asking for the
        cache's own span is what keeps a default run from being reported as
        truncated: the request is then fully covered, so the numbers describe
        the period they claim to.  A window wider than the cache is not a data
        problem, but it is reported as one, and the reader of a run cannot tell
        the two apart.

        The span is taken from the manifest, which is the cache's own record of
        the days it holds.
        """

        return self.manifest.start, self.manifest.end

    def summary(self) -> dict[str, Any]:
        return {
            **self.manifest.as_payload(),
            "root": str(self.root),
        }


def synthetic_cache(
    root: str | Path,
    *,
    symbols: Sequence[str],
    dates: pd.DatetimeIndex,
    seed: int = 7,
    drift: float = 0.0004,
    vol: float = 0.015,
) -> SearchDataCache:
    """Write a deterministic pseudo-market cache without rqdatac.

    Used by the tests and by ``--offline`` demos: a fixed seed makes the panel
    byte-reproducible, so a search run can be replayed without a licence or a
    network.  It is *not* a substitute for real data in a research conclusion --
    all it proves is that the loop closes.
    """

    import numpy as np

    target = Path(root)
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_dates, n_symbols = len(dates), len(symbols)
    shocks = rng.normal(loc=drift, scale=vol, size=(n_dates, n_symbols))
    # One common market factor so the cross-section is not pure noise; without
    # it every candidate ranks names the same way and the search has nothing to
    # discriminate on.
    market = rng.normal(loc=0.0, scale=vol * 0.8, size=(n_dates, 1))
    returns = shocks + market
    prices = 10.0 * (1.0 + pd.DataFrame(returns, index=dates, columns=list(symbols))).cumprod()
    # Volume is synthetic but plausibly scaled and, crucially, correlated with
    # the absolute return: a pure-noise volume would make every volume-based
    # expression score exactly zero and tell a test nothing about the chain.
    base_volume = 1.0e6 * (1.0 + np.abs(returns) * 10.0) * rng.lognormal(0.0, 0.3, size=(n_dates, n_symbols))
    volume = pd.DataFrame(base_volume, index=dates, columns=list(symbols))
    amount = volume * prices
    turnover = volume / volume.rolling(20, min_periods=1).mean()
    # The open/high/low bars are derived from the same path so the synthetic
    # cache carries the bar vocabulary the price/volume proposer is prompted
    # with, not just the fields the first version of the loop happened to need:
    # a synthetic cache missing ``adjhigh`` would let an expression naming it
    # pass the offline tests and fail only against the real one.  The valuation
    # ratios ``pb``/``pe``/``ps`` are deliberately not synthesised; ``mv`` is,
    # because it is the denominator the fundamental prompt builds ratios from.
    adjopen = prices.shift(1).fillna(prices.iloc[0])
    adjhigh = pd.DataFrame(np.maximum(prices.to_numpy(), adjopen.to_numpy()), index=dates, columns=list(symbols))
    adjlow = pd.DataFrame(np.minimum(prices.to_numpy(), adjopen.to_numpy()), index=dates, columns=list(symbols))
    index_frame = pd.DataFrame({
        "dt": prices.index.repeat(n_symbols),
        "symbol": list(symbols) * n_dates,
    })
    frame = index_frame.assign(
        adjclose=prices.to_numpy().reshape(-1),
        adjopen=adjopen.to_numpy().reshape(-1),
        adjhigh=adjhigh.to_numpy().reshape(-1),
        adjlow=adjlow.to_numpy().reshape(-1),
        volume=volume.to_numpy().reshape(-1),
        amount=amount.to_numpy().reshape(-1),
        turnover=turnover.to_numpy().reshape(-1),
        mv=(prices * 1.0e8).to_numpy().reshape(-1),
    ).sort_values(["dt", "symbol"], kind="mergesort").reset_index(drop=True)

    _write_dump(target, DEFAULT_FIELD, frame.loc[:, ["dt", "symbol", DEFAULT_FIELD]])
    # The worker layout is written too: the local RankIC evaluator reads
    # ``calendar.parquet`` and ``adjclose.parquet``, so a synthetic cache without
    # them could not exercise the factor chain at all.
    _write_worker_layout(target, frame)
    manifest = CacheManifest(
        index_code="synthetic",
        symbols=tuple(symbols),
        start=dates.min().strftime("%Y-%m-%d"),
        end=dates.max().strftime("%Y-%m-%d"),
        field=DEFAULT_FIELD,
        api_calls=0,
        rows=int(len(frame)),
    )
    (target / CACHE_MANIFEST).write_text(
        json.dumps(manifest.as_payload(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return SearchDataCache(target)
