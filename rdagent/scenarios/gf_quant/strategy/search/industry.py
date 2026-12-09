"""CITIC level-1 classification intervals, and the stock pool they can limit.

The search cache carries one classification file, ``industry_ci.parquet``: one
row per ``(symbol, beg_date, end_date)`` interval, with the CITIC level-1 code
that was in force between the two dates.  The dates are *effective* dates, not
observation dates -- a name that was re-classified carries two intervals, and
the second one starts on the day the new group took over.

Two readers exist for that file.  The remote worker's ``PanelLoader`` expands
the intervals onto the trading calendar and hands the result to the
industry-aware factor operators; the interval rule there is
``beg_date <= dt <= end_date`` with both ends inclusive, the mainland
``CI...`` rows only, and a classification that overlaps itself with a
different code is an error rather than a coin flip.  The strategy layer had no
use for any of it: a proposal could not say which industries its book may
hold, so "a strategy limited to a few manufacturing industries" could not be
expressed at all.

This module is the strategy side of the same file.  It reads the intervals
once per run, resolves them on the *decision* date of a rebalance -- not on the
day the order is executed -- and produces one boolean ``eligible[date, symbol]``
panel, the shape the rank pipeline and the weight builder already accept.  A
name whose classification does not cover the decision date is not eligible: it
has no label to justify holding it, and a book that quietly traded it would be
trading something the strategy never asked for.

The codes are the vendor's own (``CI`` plus a number, e.g. ``CI26``), not
the CITIC index codes, so they are stable only inside one cache.
:data:`CITIC_LEVEL1_NAMES` gives the Chinese name of each code.  The cache
carries codes only, so every name in that table was *inferred* from several
of the constituents the code holds in this cache -- its largest names by
market value -- and not read from a vendor name table: ``CI26`` holds
中国中车 / 中国船舶 / 三一重工 (机械) and ``CI27`` holds 宁德时代 / 隆基绿能 /
汇川技术 (电力设备), the two manufacturing groups a strategy of this kind
usually names.  A code the table does not cover is reported with the code
alone rather than with a guess.

The file is read once per process and shared: :func:`load_industry_intervals`
memoises the narrowed table under the file's own identity, so the catalog,
the evaluator and every other strategy-side reader in one run do not each
read and re-check the same intervals.  The factor stage keeps its own read:
it goes through the worker's ``PanelLoader``, which is a standalone module
that mirrors the data machine and expands the intervals into a daily panel
the strategy side does not want.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    INDUSTRY_FILE,
    INDUSTRY_LEVEL,
)

#: The Hong Kong mirror rows the remote loader drops.  The GF universe is
#: A-share, so a mirror row is not a classification of anything we hold.
INDUSTRY_HK_PREFIX = "CIHK"

#: The Chinese name of each CITIC level-1 code the vendor issues.  The cache
#: carries codes and no names, so each name here was inferred from several of
#: the constituents its code holds in this cache:  CI26 holds 中国中车 /
#: 中国船舶 / 三一重工 (机械) and CI27 holds 宁德时代 / 隆基绿能 / 汇川技术
#: (电力设备).  The codes are the vendor's, not the CITIC index codes, so this
#: table is the only place the two vocabularies meet -- and a code that is
#: not in it is shown with the code alone.
CITIC_LEVEL1_NAMES: Mapping[str, str] = {
    "CI10": "石油石化",
    "CI11": "煤炭",
    "CI12": "有色金属",
    "CI20": "电力及公用事业",
    "CI21": "钢铁",
    "CI22": "基础化工",
    "CI23": "建筑",
    "CI24": "建筑材料",
    "CI25": "轻工制造",
    "CI26": "机械",
    "CI27": "电力设备",
    "CI28": "国防军工",
    "CI30": "汽车",
    "CI31": "商贸零售",
    "CI32": "社会服务",
    "CI33": "家电",
    "CI34": "纺织服饰",
    "CI35": "医药",
    "CI36": "食品饮料",
    "CI37": "农林牧渔",
    "CI40": "银行",
    "CI41": "非银金融",
    "CI42": "房地产",
    "CI43": "综合金融",
    "CI50": "交通运输",
    "CI60": "电子",
    "CI61": "通信",
    "CI62": "计算机",
    "CI63": "传媒",
    "CI70": "综合",
}


@dataclass(frozen=True)
class IndustryCatalog:
    """The industry codes one run may name, with the name and size of each.

    The catalog is what the strategy prompt offers: a code the model has never
    heard of is a code it cannot copy, and a code the cache does not carry is a
    code whose filter would select nothing.  Both are refused, so the list the
    prompt shows is the list the run can execute.
    """

    codes: tuple[str, ...]
    names: Mapping[str, str]
    counts: Mapping[str, int] = field(default_factory=dict)

    def knows(self, code: str) -> bool:
        """Whether this run may name ``code``."""

        return str(code) in self.codes

    def name_of(self, code: str) -> str:
        """The industry's Chinese name, or the code itself when it has none."""

        return str(self.names.get(str(code), str(code)))

    def render(self) -> str:
        """The catalog as the prompt shows it: ``CI26 机械``, one per code."""

        return ", ".join(f"{code} {self.name_of(code)}" for code in self.codes)

    @classmethod
    def default(cls) -> "IndustryCatalog":
        """Every level-1 code the vendor issues, without a cache behind it.

        The fallback for a run that has no cache to read: the vocabulary is
        still the real one, and the evaluation refuses a code the cache does
        not carry rather than trading around it.
        """

        return cls(codes=tuple(sorted(CITIC_LEVEL1_NAMES)), names=dict(CITIC_LEVEL1_NAMES))

    @classmethod
    def from_cache(cls, root: str | Path) -> "IndustryCatalog":
        """The codes the cache actually carries, with how many names each has."""

        intervals = load_industry_intervals(root)
        return cls(
            codes=intervals.codes,
            names={code: CITIC_LEVEL1_NAMES.get(code, code) for code in intervals.codes},
            counts=dict(intervals.counts),
        )


class IndustryIntervals:
    """The cache's date-effective CITIC level-1 intervals, read once.

    The frame is the cache's own ``industry_ci.parquet`` with the same
    narrowing the remote loader applies: the level-1 rows only, the Hong Kong
    mirror rows dropped, and every remaining code checked to be a CITIC code.
    A classification that overlaps another with a different code is refused
    here for the same reason it is refused there -- two answers to "which
    industry is this name in" cannot both be true.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        rows = frame.loc[:, ["symbol", "beg_date", "end_date", "indus_code"]].copy()
        rows["symbol"] = rows["symbol"].astype(str)
        rows["beg_date"] = pd.to_datetime(rows["beg_date"]).dt.normalize()
        rows["end_date"] = pd.to_datetime(rows["end_date"]).dt.normalize()
        rows["indus_code"] = rows["indus_code"].astype(str)
        self._frame = rows.sort_values(["symbol", "beg_date", "end_date"], kind="mergesort").reset_index(drop=True)
        self._check_overlaps()
        self._codes = tuple(sorted(self._frame["indus_code"].unique().tolist()))
        self._counts = {
            str(code): int(count)
            for code, count in self._frame.groupby("indus_code")["symbol"].nunique().items()
        }

    def _check_overlaps(self) -> None:
        """Two different codes covering one day is a data error, not a choice."""

        for symbol, group in self._frame.groupby("symbol", sort=True):
            previous = None
            for row in group.itertuples(index=False):
                if previous is not None and row.beg_date <= previous.end_date and row.indus_code != previous.indus_code:
                    raise ValueError(f"Overlapping {INDUSTRY_LEVEL} classifications for {symbol}")
                if previous is None or row.end_date > previous.end_date:
                    previous = row

    @property
    def frame(self) -> pd.DataFrame:
        """The narrowed interval table this object reads."""

        return self._frame

    @property
    def codes(self) -> tuple[str, ...]:
        """The level-1 codes the cache carries."""

        return self._codes

    @property
    def counts(self) -> Mapping[str, int]:
        """How many names carry each code at some point in the cache."""

        return dict(self._counts)

    @classmethod
    def from_cache(cls, root: str | Path) -> "IndustryIntervals":
        """Read the cache's classification file, or say why it is not there."""

        path = Path(root) / INDUSTRY_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"the industry filter needs {INDUSTRY_FILE} and the cache at {Path(root)} does not have it; "
                "a strategy that limits its stock pool by industry cannot be evaluated against this cache"
            )
        frame = pd.read_parquet(path, engine="pyarrow")
        missing = {"symbol", "beg_date", "end_date", "indus_code"} - set(frame.columns)
        if missing:
            raise ValueError(f"{INDUSTRY_FILE} lacks the columns {sorted(missing)}")
        if "level" in frame.columns:
            frame = frame.loc[frame["level"].astype(str) == INDUSTRY_LEVEL]
        codes = frame["indus_code"].astype(str)
        frame = frame.loc[~codes.str.startswith(INDUSTRY_HK_PREFIX, na=False)]
        if frame.empty:
            raise ValueError(f"no mainland {INDUSTRY_LEVEL} rows in {path}")
        if not frame["indus_code"].astype(str).str.startswith("CI", na=False).all():
            raise ValueError(f"unexpected non-CITIC industry code in {path}")
        return cls(frame)

    def mask(
        self,
        codes: Iterable[str],
        *,
        index: pd.Index,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """The names whose industry on each decision date is one of ``codes``.

        The panel's dates are the *decision* dates: the classification in force
        on the day the book is chosen decides who may be chosen, and the order
        that follows trades on the next day.  A name with no interval covering
        a date is not eligible on that date -- it has no label, and a label is
        what the filter is.
        """

        allowed = tuple(str(code) for code in codes)
        unknown = [code for code in allowed if code not in self._codes]
        if unknown:
            raise ValueError(
                "universe_industry_codes names an industry code the run does not carry: "
                + ", ".join(unknown[:3])
                + "; the cache carries "
                + ", ".join(self._codes)
            )
        idx = pd.DatetimeIndex(index)
        if len(idx) and not idx.is_monotonic_increasing:
            raise ValueError("the industry filter needs the decision dates in increasing order")
        cols = [str(column) for column in columns]
        allowed_set = set(allowed)
        result = np.zeros((len(idx), len(cols)), dtype=bool)
        position = {symbol: number for number, symbol in enumerate(cols)}
        for row in self._frame.itertuples(index=False):
            if row.indus_code not in allowed_set:
                continue
            column = position.get(row.symbol)
            if column is None:
                continue
            start = int(idx.searchsorted(row.beg_date, side="left"))
            stop = int(idx.searchsorted(row.end_date, side="right"))
            if stop > start:
                result[start:stop, column] = True
        return pd.DataFrame(result, index=idx, columns=cols)


#: The intervals already read in this process, keyed by the file's own
#: identity.  The factor stage reads the same file through the worker's
#: ``PanelLoader``, which expands it into a daily panel and keeps no
#: intervals; the strategy side needs the intervals themselves, and two
#: readers of one file is two chances to disagree about what it says.
_INTERVALS: dict[tuple[str, int, int], "IndustryIntervals"] = {}


def load_industry_intervals(root: str | Path) -> "IndustryIntervals":
    """The cache's intervals, read once per file.

    The memo is keyed by the file's identity -- path, size and modification
    time -- so a cache that is rebuilt under the same path is read again
    rather than served stale.
    """

    path = (Path(root) / INDUSTRY_FILE).resolve()
    try:
        stat = path.stat()
    except OSError:
        # The reader knows what the file is for, so the refusal is its own.
        return IndustryIntervals.from_cache(root)
    key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    intervals = _INTERVALS.get(key)
    if intervals is None:
        intervals = IndustryIntervals.from_cache(root)
        _INTERVALS[key] = intervals
    return intervals


def catalog_for_cache(root: str | Path) -> IndustryCatalog:
    """The catalog the cache carries, for the strategy prompt."""

    return IndustryCatalog.from_cache(root)


def describe_industries(codes: Iterable[str]) -> str:
    """The names of the named codes, for a report line."""

    names = CITIC_LEVEL1_NAMES
    return ", ".join(f"{code} {names.get(str(code), str(code))}" for code in codes)
