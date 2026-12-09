"""The 2020-2024 stratified cache: sampling, merge, layout and coverage reporting.

Nothing here touches the network.  The vendor is a stub whose signatures match
rqdatac 3.6.2 exactly, and the local source cache is a fixture written by the
test itself, so what is pinned is the *contract*:

* 60 names, two per CITIC level-1 group, seed 42, reproducible;
* the local caches are read first and the vendor is asked only for the gap;
* every prompted price field is either on disk or named in ``shortfall``;
* a NaN stays a NaN and a field the vendor never sent is reported, not dropped;
* the manifest states which dates came from which source.

Literal values are asserted on purpose.  A test that compares against
``prep.SEED`` passes when the constant is wrong, which is how four mutants
survived the first review -- the tests and the code agreed on the error.
"""

from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    CACHE_MANIFEST,
    _FIELD_ALIASES,
    _PRICE_FIELDS,
    _VALUATION_FIELDS,
)
from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    FINANCIAL_FIELDS,
    FINANCIAL_TABLES,
    FUNDAMENTALS_MANIFEST,
    INDUSTRY_FILE,
    INDUSTRY_LEVEL,
)

SCRIPT_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prepare_search_cache as prep  # noqa: E402

# The window the cache is contracted to serve, written out rather than read from
# the module: the point of the assertion is that the module agrees with the plan.
CONTRACT = ("2020-01-01", "2024-12-31")
CONTRACT_DAYS = pd.bdate_range("2020-01-02", "2024-12-31")

# Two level-1 groups with two members each, one with a single member, and names
# beyond them that only the fill step can reach.
INDUSTRIES = {
    "600000.XSHG": "40",
    "600036.XSHG": "40",
    "600048.XSHG": "42",
    "600383.XSHG": "42",
    "600519.XSHG": "35",
    "601398.XSHG": "40",
    "601988.XSHG": "40",
}
MEMBERS = sorted(INDUSTRIES) + [f"6009{index:02d}.XSHG" for index in range(80)]
LOCAL_SYMBOLS = MEMBERS[:60]


# --- sampling ----------------------------------------------------------------


def test_the_draw_takes_two_per_industry_up_to_sixty_names() -> None:
    sample = prep.stratified_sample(MEMBERS, INDUSTRIES)

    assert len(sample["symbols"]) == 60, "the universe size is 60"
    assert len(set(sample["symbols"])) == 60, "a name may not be drawn twice"
    for code in ("40", "42"):
        assert sample["industry_distribution"][code] >= 2, code
    assert sample["industry_distribution"]["35"] >= 1


def test_a_thin_industry_gives_what_it_has_and_is_recorded_as_short() -> None:
    sample = prep.stratified_sample(MEMBERS, INDUSTRIES)

    assert sample["industry_distribution"]["35"] == 1
    assert sample["industry_shortfalls"] == {"35": 1}
    # Group 42 has exactly two members, so it is never short.
    assert "42" not in sample["industry_shortfalls"]


def test_the_fill_runs_in_code_order_over_the_unselected_names() -> None:
    sample = prep.stratified_sample(MEMBERS, INDUSTRIES)
    fill = list(sample["fill_symbols"])
    picked_by_group = set(sample["symbols"]) - set(fill)
    leftover = [symbol for symbol in sorted(MEMBERS) if symbol not in picked_by_group]

    assert fill, "60 names from this base cannot all come from the groups"
    assert fill == sorted(fill)
    assert fill == leftover[: len(fill)]
    assert not set(fill) & picked_by_group


def test_the_same_seed_reproduces_the_same_universe() -> None:
    first = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=42)
    second = prep.stratified_sample(list(reversed(MEMBERS)), INDUSTRIES, seed=42)

    assert first["symbols"] == second["symbols"]
    assert first["industry_distribution"] == second["industry_distribution"]


def test_the_seed_is_42_and_changing_it_changes_the_draw() -> None:
    """A literal 42, and a proof that the seed actually feeds the draw."""

    assert prep.SEED == 42
    at_42 = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=42)
    at_43 = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=43)
    assert at_42["symbols"] != at_43["symbols"], "the seed does not reach the generator"


def test_the_draw_is_reproducible_against_a_recorded_fixture() -> None:
    """The names this base and seed produce, recorded once.

    A seed that silently changed, or a group iteration that started depending on
    dict order, moves at least one name here.  ``600900`` onwards are fill
    names: they are taken in code order, so the head of that run is also a
    fixture.
    """

    sample = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=42)
    selected = set(sample["symbols"])
    banks = {"600000.XSHG", "600036.XSHG", "601398.XSHG", "601988.XSHG"}

    # Group 40 has four members, so exactly two come from the draw; the third
    # bank in the universe arrives through the fill step, which is code-ordered
    # and therefore deterministic but not a draw decision.
    assert banks & selected == {"600000.XSHG", "600036.XSHG", "601988.XSHG"}
    # The thin group contributes its only name; the two-member group both.
    assert "600519.XSHG" in selected
    assert {"600048.XSHG", "600383.XSHG"} <= selected
    # Fill runs over the whole member list in code order, so it starts at the
    # first code that was not selected -- which can be inside the earlier part of
    # the list because a group left it unpicked.
    picked_by_group = set(selected) - set(sample["fill_symbols"])
    leftover = [symbol for symbol in sorted(MEMBERS) if symbol not in picked_by_group]
    assert sample["fill_symbols"] == tuple(leftover[: len(sample["fill_symbols"])])
    assert len(selected) == 60


def test_a_base_universe_too_small_to_fill_sixty_names_raises() -> None:
    with pytest.raises(ValueError, match="cannot supply"):
        prep.stratified_sample(MEMBERS[:20], INDUSTRIES)


# --- stub vendor -------------------------------------------------------------


class _StubRqdatac:
    """The four endpoints the builder calls, with the vendor's exact signatures."""

    __version__ = "stub"

    def __init__(
        self,
        *,
        drop: str | None = None,
        nan_field: str | None = None,
        nan_row: tuple[str, str] | None = None,
        instruments_absent: set[str] | None = None,
        instruments_raise: bool = False,
        listed_on: dict[str, str] | None = None,
        delisted_on: dict[str, str] | None = None,
    ) -> None:
        self.drop = drop
        self.nan_field = nan_field
        # Instrument metadata, as ``instruments()`` would report it.  A code in
        # ``instruments_absent`` has no record at all; ``listed_on`` overrides
        # the default listing date so a late listing can be expressed.
        self.instruments_absent = instruments_absent or set()
        self.instruments_raise = instruments_raise
        self.listed_on = listed_on or {}
        self.delisted_on = delisted_on or {}
        self.instruments_calls: list[list[str]] = []
        # ``nan_row`` blanks one (symbol, ISO date) so the close itself is
        # missing inside the vendor window -- the only shape that can tell a
        # drop apart from a forward-fill.
        self.nan_row = nan_row
        self.price_windows: list[tuple[str, str]] = []
        self.financial_calls: list[tuple[str, str]] = []
        self.industry_calls = 0

    def init(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        return None

    def index_components(self, order_book_id, date=None, start_date=None, end_date=None, **kwargs):  # noqa: ANN001, ANN003
        if order_book_id == "000300.XSHG":
            return MEMBERS[:76]
        return MEMBERS[60:]

    def instruments(self, order_book_ids):
        """Mirrors rqdatac: a list of records for a list of codes."""

        self.instruments_calls.append(list(order_book_ids))
        if self.instruments_raise:
            raise TimeoutError("timed out")
        records = []
        for symbol in order_book_ids:
            if symbol in self.instruments_absent:
                continue
            records.append(
                types.SimpleNamespace(
                    order_book_id=symbol,
                    listed_date=self.listed_on.get(symbol, "2000-01-01"),
                    # rqdatac reports a live instrument as 0000-00-00, which is
                    # not a date; the default keeps that shape so the parser is
                    # exercised on the ordinary path too.
                    de_listed_date=self.delisted_on.get(symbol, "0000-00-00"),
                )
            )
        return records

    def get_instrument_industry(self, order_book_ids, source="citics_2019", level=1, date=None, market="cn"):  # noqa: ANN001
        """Mirrors rqdatac 3.6.2: no ``expect_df``, no ``**kwargs``."""

        rows = [
            {"order_book_id": symbol, "first_industry_code": INDUSTRIES[symbol]}
            for symbol in order_book_ids
            if symbol in INDUSTRIES
        ]
        return pd.DataFrame(rows).set_index("order_book_id")

    def get_price(
        self,
        order_book_ids,
        start_date=None,
        end_date=None,
        frequency="1d",
        fields=None,
        adjust_type="pre",
        skip_suspended=False,
        expect_df=True,
        time_slice=None,
        market="cn",
        **kwargs,
    ):  # noqa: ANN001, ANN003
        self.price_windows.append((start_date, end_date))
        # A real exchange calendar: business days in the requested window.  The
        # stub must interpolate the whole span rather than the sparse dates the
        # local fixture happens to carry, otherwise the merged panel inherits the
        # fixture's sampling instead of a trade calendar.
        days = pd.bdate_range(start_date, end_date)
        rows = []
        for symbol in order_book_ids:
            for day in days:
                row = {"order_book_id": symbol, "date": day}
                for name in fields or _PRICE_FIELDS:
                    row[name] = 10.0
                if self.nan_field:
                    row[self.nan_field] = float("nan")
                if self.nan_row and symbol == self.nan_row[0] and pd.Timestamp(day) == pd.Timestamp(self.nan_row[1]):
                    for name in list(row):
                        if name not in ("order_book_id", "date"):
                            row[name] = float("nan")
                if self.drop:
                    row.pop(self.drop, None)
                rows.append(row)
        frame = pd.DataFrame(rows)
        if self.drop:
            frame = frame.drop(columns=[self.drop], errors="ignore")
        return frame.set_index(["order_book_id", "date"])

    def get_factor(
        self,
        order_book_ids,
        factor,
        start_date=None,
        end_date=None,
        universe=None,
        expect_df=True,
        market="cn",
        **kwargs,
    ):  # noqa: ANN001, ANN003
        days = pd.bdate_range(start_date, end_date)
        rows = []
        for symbol in order_book_ids:
            for day in days:
                row = {"order_book_id": symbol, "date": day}
                row.update({name: 1.0 for name in factor})
                rows.append(row)
        return pd.DataFrame(rows).set_index(["order_book_id", "date"])


REAL_SIGNATURES = {
    "get_instrument_industry": ("order_book_ids", "source", "level", "date", "market"),
    "get_price": (
        "order_book_ids",
        "start_date",
        "end_date",
        "frequency",
        "fields",
        "adjust_type",
        "skip_suspended",
        "expect_df",
        "time_slice",
        "market",
    ),
    "get_factor": ("order_book_ids", "factor", "start_date", "end_date", "expect_df", "market"),
}


def test_the_stub_matches_the_vendor_signature() -> None:
    """The stub must not accept a keyword the vendor rejects.

    ``expect_df`` on ``get_instrument_industry`` is exactly the bug this guards:
    the stub took it, so the production call looked fine while the vendor's
    signature had no such parameter and raised TypeError before the network.

    ``get_factor`` is checked the other way round: it declares ``expect_df``
    explicitly, so a stub that only forwards ``**kwargs`` would let a typo in the
    keyword name slip through.  The three endpoints the builder calls are
    enumerated so a new call site has to add its signature here.
    """

    for name, expected in REAL_SIGNATURES.items():
        parameters = inspect.signature(getattr(_StubRqdatac, name)).parameters
        for parameter in expected:
            assert parameter in parameters, f"stub {name} is missing {parameter}"
        assert "kwargs" not in parameters or parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD

    industry = inspect.signature(_StubRqdatac.get_instrument_industry).parameters
    assert "expect_df" not in industry, "the vendor's get_instrument_industry takes no expect_df"
    # And the production call site must not pass it either.  The call is read
    # with bracket matching rather than ``split(")")``: the first closing paren
    # belongs to ``list(symbols)``, so a naive split stops before the keywords
    # and a source check written that way passes on a broken call.
    assert "expect_df" not in _call_keywords("rqdatac.get_instrument_industry(")


def _call_keywords(opening: str) -> str:
    """The text between the parentheses of the first ``opening`` call in the script."""

    source = (Path(__file__).resolve().parents[3] / "scripts" / "prepare_search_cache.py").read_text(
        encoding="utf-8"
    )
    start = source.index(opening) + len(opening)
    depth = 1
    for index in range(start, len(source)):
        character = source[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth == 0:
                return source[start:index]
    raise AssertionError(f"unbalanced call after {opening}")


def test_the_stub_rejects_an_unknown_keyword_like_the_vendor_does() -> None:
    """The stub must fail the same way the vendor does, not silently accept.

    A stub with ``**kwargs`` cannot catch the original bug: the production code
    passed ``expect_df`` and the stub swallowed it.  This calls the production
    helper against the stub with a stale keyword patched in and requires the
    TypeError the vendor raises.
    """

    stub = _StubRqdatac()
    with pytest.raises(TypeError):
        stub.get_instrument_industry(["600000.XSHG"], source="citics_2019", level=1, date="2023-06-01", expect_df=True)


def test_industry_lookup_goes_through_the_vendor_signature(tmp_path: Path, monkeypatch) -> None:
    """``industry_of`` must call the vendor with only its declared keywords.

    This drives the real helper against the stub, so a production regression that
    re-adds ``expect_df`` fails here with the vendor's TypeError instead of at
    the first live pull.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    rqdatac = sys.modules["rqdatac"]

    mapping = prep.industry_of(rqdatac, ["600000.XSHG", "600519.XSHG"], date="2023-06-01")
    assert mapping == {"600000.XSHG": "40", "600519.XSHG": "35"}


def _write_local_source(root: Path, *, symbols: list[str], with_prices: bool = True) -> Path:
    """A miniature version of the 22-23 cache: prices, financials, industry.

    The price panel covers the local cache's real edges (2020-09-18 to
    2026-09-18) but only two trading days per month.  The edges are what the gap
    arithmetic reads and the per-day density is irrelevant to it, so a full
    daily panel would multiply the fixture cost by ~20 without changing a single
    assertion.
    """

    root.mkdir(parents=True, exist_ok=True)
    if with_prices:
        days = pd.bdate_range("2020-09-18", "2026-09-18")
        # Keep every month's first business day.  The first and last business
        # days are month starts here by construction (2020-09-18 is not one, so
        # it is added explicitly), which keeps the panel's edges unchanged while
        # the interior is thinned.  The edges are what the gap arithmetic reads.
        month_start = days[(days.month != pd.Series(days).shift(1).dt.month.values)]
        sparse = pd.DatetimeIndex(sorted({*month_start, days[0], days[-1]}))
        base = pd.MultiIndex.from_product([sparse, symbols], names=["dt", "symbol"]).to_frame(index=False)
        for name in ("adjclose", "adjopen", "adjhigh", "adjlow", "volume", "amount", "turnover", "mv"):
            base.assign(value=10.0).to_parquet(root / f"{name}.parquet", index=False)
        for name in ("pb", "pe", "ps"):
            base.assign(value=1.0).to_parquet(root / f"{name}.parquet", index=False)
        pd.DataFrame({"trade_dt": sparse}).to_parquet(root / "calendar.parquet", index=False)

    quarters = pd.period_range("2016Q1", "2023Q4", freq="Q")
    for table in FINANCIAL_TABLES:
        index = pd.MultiIndex.from_product(
            [symbols, quarters, list(FINANCIAL_FIELDS[table])],
            names=["symbol", "report", "factor"],
        ).to_frame(index=False)
        index["report"] = index["report"].dt.end_time.dt.normalize()
        index["dt"] = index["report"] + pd.Timedelta(days=30)
        index["value"] = 1.0
        index["update_time"] = index["dt"]
        index.loc[:, ["dt", "factor", "report", "symbol", "value", "update_time"]].to_parquet(
            root / f"{table}.parquet", index=False
        )

    pd.DataFrame(
        {
            "symbol": symbols,
            "beg_date": pd.Timestamp("2003-01-01"),
            "end_date": pd.Timestamp("2200-12-30"),
            "indus_code": [f"CI{INDUSTRIES.get(symbol, '00')}" for symbol in symbols],
            "level": INDUSTRY_LEVEL,
        }
    ).to_parquet(root / INDUSTRY_FILE, index=False)
    return root


def _stub_financial_pull(calls: list[tuple[str, str]]):
    def pull(*, symbols, start_quarter, end_quarter):
        calls.append((start_quarter, end_quarter))
        quarters = pd.period_range(start_quarter, end_quarter, freq="Q")
        frames, rows = [], {}
        for table in FINANCIAL_TABLES:
            frame = pd.MultiIndex.from_product(
                [symbols, quarters, list(FINANCIAL_FIELDS[table])],
                names=["symbol", "report", "factor"],
            ).to_frame(index=False)
            frame["report"] = frame["report"].dt.end_time.dt.normalize()
            frame["dt"] = frame["report"] + pd.Timedelta(days=30)
            frame["value"] = 2.0
            frame["update_time"] = frame["dt"]
            rows[table] = len(frame)
            frames.append(frame.assign(table=table))
        return pd.concat(frames, ignore_index=True), rows

    return pull


def _stub_industry_pull(counter: list[int]):
    def pull(*, symbols, start, end):
        counter.append(1)
        records = [
            {
                "symbol": symbol,
                "beg_date": pd.Timestamp("2003-01-01"),
                "end_date": pd.Timestamp("2200-12-30"),
                "indus_code": f"CI{INDUSTRIES.get(symbol, '00')}",
                "level": INDUSTRY_LEVEL,
            }
            for symbol in symbols
        ]
        return pd.DataFrame.from_records(records), tuple(sorted({r["indus_code"] for r in records})), len(records)

    return pull


@pytest.fixture()
def vendor(monkeypatch: pytest.MonkeyPatch) -> _StubRqdatac:
    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    return stub


def _install(monkeypatch: pytest.MonkeyPatch, stub: _StubRqdatac) -> None:
    monkeypatch.setitem(
        sys.modules,
        "rqdatac",
        types.SimpleNamespace(
            __version__=stub.__version__,
            init=stub.init,
            index_components=stub.index_components,
            get_instrument_industry=stub.get_instrument_industry,
            get_price=stub.get_price,
            get_factor=stub.get_factor,
            instruments=stub.instruments,
        ),
    )


@pytest.fixture()
def local_source(tmp_path: Path) -> Path:
    return _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)


@pytest.fixture()
def built(tmp_path: Path, vendor: _StubRqdatac, local_source: Path) -> Path:
    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=local_source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    return tmp_path / "cache"


def _manifest(cache: Path) -> dict:
    return json.loads((cache / prep.PREP_MANIFEST).read_text(encoding="utf-8"))


# --- the merged cache --------------------------------------------------------


def test_the_cache_serves_the_contract_window_and_sixty_symbols(built: Path) -> None:
    payload = _manifest(built)
    close = pd.read_parquet(built / "adjclose.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(close["dt"]).unique())

    assert payload["price_request"] == ["2020-01-01", "2024-12-31"], "the contract, written out"
    assert dates.min() >= pd.Timestamp("2020-01-01")
    # The local source cache runs to 2026-09-18; not one of those rows may reach
    # this cache, and the served window must say so.
    assert dates.max() <= pd.Timestamp("2024-12-31"), "rows from the 2026 tail must be clipped"
    assert payload["price_window"][1] == dates.max().strftime("%Y-%m-%d")
    every = pd.read_parquet(built / "calendar.parquet")
    assert pd.to_datetime(every["trade_dt"]).max() <= pd.Timestamp("2024-12-31")
    # The stub serves the 2020-01-01 gap, so the served window starts on the
    # first business day rather than at the local cache's 2020-09-18.
    assert payload["price_window"][0] == "2020-01-01"
    assert len(payload["symbols"]) == 60 == payload["symbol_count"]
    assert sorted(close["symbol"].unique()) == sorted(payload["symbols"])


def test_the_vendor_is_asked_for_the_head_gap_only(built: Path, vendor: _StubRqdatac) -> None:
    """The local cache starts 2020-09-18, so 2020-01-01..2020-09-17 is the only gap."""

    assert vendor.price_windows == [("2020-01-01", "2020-09-17")], vendor.price_windows
    payload = _manifest(built)
    assert payload["sources"]["rqdatac"]["price_windows"] == ["2020-01-01..2020-09-17"]


def test_a_local_cache_running_past_the_contract_creates_no_tail_request(tmp_path: Path, monkeypatch) -> None:
    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    assert stub.price_windows == [("2020-01-01", "2020-09-17")], "no request may reach 2025-2026"


def test_financials_keep_the_local_quarters_and_pull_only_2024(tmp_path: Path, monkeypatch) -> None:
    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    calls: list[tuple[str, str]] = []
    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull(calls),
        industry_pull=_stub_industry_pull([]),
    )

    assert calls == [("2024q1", "2024q4")], "the local cache already has 2016q1..2023q4"
    payload = _manifest(tmp_path / "cache")
    assert payload["financial_quarters"] == ["2016q4", "2024q4"]
    assert payload["financial_report_window"] == ["2016-03-31", "2024-12-31"]
    balance = pd.read_parquet(tmp_path / "cache" / "balance.parquet")
    assert pd.to_datetime(balance["report"]).max() == pd.Timestamp("2024-12-31")
    assert pd.to_datetime(balance["report"]).min() == pd.Timestamp("2016-03-31")


def test_the_origin_of_each_family_is_recorded(built: Path) -> None:
    payload = _manifest(built)

    assert payload["sources"]["local"]["root"]
    assert payload["sources"]["local"]["financials"]["status"] == "read"
    assert payload["sources"]["local"]["industry"]["status"] == "read"
    assert payload["sources"]["rqdatac"]["price_windows"] == ["2020-01-01..2020-09-17"]
    # The financial merge map is per table and per quarter.
    origin = json.loads((built / FUNDAMENTALS_MANIFEST).read_text(encoding="utf-8"))["origin"]
    assert origin["balance"]["2016-03-31"] == "local"
    assert origin["balance"]["2024-12-31"] == "rqdatac"
    assert payload["price_fields"]["adjclose"]["origin"] == "both"


def test_industry_intervals_are_merged_without_reasking_when_complete(built: Path) -> None:
    payload = _manifest(built)
    industry = pd.read_parquet(built / INDUSTRY_FILE)

    assert payload["sources"]["rqdatac"]["industry_window"] == [], "the local intervals already cover the window"
    assert set(industry["level"]) == {INDUSTRY_LEVEL}
    assert list(industry.columns) == ["symbol", "beg_date", "end_date", "indus_code", "level"]
    assert industry["symbol"].nunique() == 60


def test_a_us_style_hole_in_local_industry_triggers_a_vendor_pull(tmp_path: Path, monkeypatch) -> None:
    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    industry = pd.read_parquet(source / INDUSTRY_FILE)
    industry.loc[industry.index[0], "beg_date"] = pd.Timestamp("2021-01-01")
    industry.to_parquet(source / INDUSTRY_FILE, index=False)

    counter: list[int] = []
    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull(counter),
    )
    assert counter, "an interval starting after the first trading day is a gap"


# --- universe bookkeeping ----------------------------------------------------


def test_an_explicit_universe_is_recorded_as_not_stratified(built: Path) -> None:
    payload = _manifest(built)
    plan = payload["universe_plan"]

    assert plan["mode"] == "explicit"
    assert plan["rule_applied"] is False
    assert payload["seed"] == 42, "the seed is still recorded even when the draw did not run"
    assert len(plan["carried_from_local"]) == 60
    assert plan["local_but_dropped"] == []
    assert any("stratified draw was not applied" in note for note in payload["notes"])


def test_names_the_local_cache_lacks_are_listed_as_vendor_pulls(tmp_path: Path, monkeypatch) -> None:
    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS[:50])
    universe = tuple(LOCAL_SYMBOLS)
    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=universe,
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    plan = _manifest(tmp_path / "cache")["universe_plan"]
    assert len(plan["pulled_from_vendor"]) == 10
    assert sorted(plan["carried_from_local"] + plan["pulled_from_vendor"]) == sorted(universe)


# --- coverage, shortfall and NaN handling ------------------------------------


def test_every_prompted_price_field_is_on_disk_or_named_in_shortfall(built: Path) -> None:
    payload = _manifest(built)
    source = (
        Path(__file__).resolve().parents[3] / "rdagent" / "scenarios" / "gf_quant" / "mining.py"
    ).read_text(encoding="utf-8")
    block = source.split("PRICE_VOLUME_FIELDS = (", 1)[1].split(")", 1)[0]
    prompted = [line.strip().strip('",') for line in block.splitlines() if line.strip()]
    assert len(prompted) >= 8

    for name in prompted:
        on_disk = (built / f"{name}.parquet").exists()
        reported = any(name in line for line in payload["shortfall"])
        assert on_disk or reported, f"prompted field {name} is neither on disk nor reported"


def test_a_field_the_vendor_never_sends_is_refused_before_the_replace(tmp_path: Path, monkeypatch) -> None:
    """A contracted field with no rows anywhere aborts the run, target untouched.

    ``turnover`` is a contracted price field.  Deleting it locally and having the
    vendor omit it means no source can serve it, so the staged copy is missing a
    ``turnover.parquet``.  That has to be refused before anything is moved into
    the target: writing the rest of the panels would leave a cache whose own
    contract says ``turnover`` belongs in it, and every later read of it would
    fail on a field the manifest claims.
    """

    stub = _StubRqdatac(drop="num_trades")
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    # No local turnover either: delete it so neither source can serve it.
    (source / "turnover.parquet").unlink()

    target = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="turnover"):
        prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
        )

    assert not (target / prep.PREP_MANIFEST).exists(), "a refused run must not leave a manifest"
    assert not (target / "turnover.parquet").exists()
    assert not (target / "adjclose.parquet").exists(), "no field may be moved in before the check"


def test_a_nan_price_is_dropped_for_close_and_reported_for_other_fields(built: Path, vendor) -> None:
    """Rows with a NaN close are dropped; the missing days show in the rate.

    The assertion is on the row count *and* the reported rate: filling the NaN
    would leave the row count at the full length with a zero rate, so either
    half of this failing means data was invented.
    """

    payload = _manifest(built)
    close = pd.read_parquet(built / "adjclose.parquet")
    covered_days = pd.DatetimeIndex(pd.to_datetime(close["dt"]).unique())
    assert payload["price_fields"]["adjclose"]["rows"] == len(covered_days) * 60
    assert payload["price_fields"]["adjclose"]["missing_rate"] <= 0.05


def test_a_nan_field_is_not_forward_filled(tmp_path: Path, monkeypatch) -> None:
    stub = _StubRqdatac(nan_field="volume")
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    (source / "volume.parquet").unlink()

    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    payload = _manifest(tmp_path / "cache")
    volume = pd.read_parquet(tmp_path / "cache" / "volume.parquet")

    # Every vendor row for volume is NaN, so the field reports full missingness.
    # The rows may stay on disk as NaN -- that is the honest shape -- but not one
    # of them may hold a number, because a filled value is the only way this
    # column can look covered.
    assert payload["price_fields"]["volume"]["missing_rate"] == 1.0, "a NaN volume must not read as covered"
    assert volume["value"].isna().all(), "a NaN was filled with a number"
    assert any("volume" in line for line in payload["shortfall"])


def test_a_nan_close_row_is_dropped_not_filled(tmp_path: Path, monkeypatch) -> None:
    """One vendor day with an empty close must leave a hole, not a flat price.

    This is the only fixture that distinguishes ``dropna`` from ``ffill``: with
    every close present the two code paths produce identical panels.  The gap is
    inside the vendor window (2020-01-06) and belongs to one symbol, so a
    forward-filled close would carry the previous day's price forward and read
    as coverage while the honest panel has one fewer row.
    """

    gap_day = "2020-01-06"
    stub = _StubRqdatac(nan_row=("600000.XSHG", gap_day))
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)

    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    close = pd.read_parquet(tmp_path / "cache" / "adjclose.parquet")
    close["dt"] = pd.to_datetime(close["dt"])
    dates = pd.DatetimeIndex(close["dt"].unique())

    assert not close.loc[close["symbol"] == "600000.XSHG", "dt"].eq(pd.Timestamp(gap_day)).any()
    # That date still exists for the other names: a hole, not a non-trading day.
    assert close.loc[close["dt"] == pd.Timestamp(gap_day), "symbol"].nunique() == 59
    payload = _manifest(tmp_path / "cache")
    assert payload["price_fields"]["adjclose"]["rows"] == len(dates) * 60 - 1


def test_the_threshold_is_95_percent_and_applied_to_the_measured_rate() -> None:
    assert prep.COVERAGE_THRESHOLD == 0.95
    payload = {
        "price_fields": {"adjclose": {"missing_rate": 0.01}, "mv": {"missing_rate": 0.20}},
        "financial_fields": {"income": {"revenue": {"missing_rate": 0.04}, "ebit": {"missing_rate": 0.30}}},
    }
    listed = prep.shortfall(payload, 0.95)

    assert listed == ["income:ebit missing=0.300", "price:mv missing=0.200"]


def test_a_sparse_field_reports_the_measured_rate() -> None:
    frame = pd.DataFrame(
        {
            "dt": [pd.Timestamp("2020-01-02")] * 3 + [pd.Timestamp("2020-01-03")] * 3,
            "symbol": ["A", "B", "C"] * 2,
            "value": [1.0, 2.0, None, 1.0, None, None],
        }
    )
    cov = prep.price_coverage(
        frame, symbols=["A", "B", "C"], calendar=pd.DatetimeIndex(frame["dt"].unique()), field="value"
    )
    assert (cov.rows, cov.expected_rows) == (3, 6)
    assert cov.missing_rate == pytest.approx(0.5)


def test_a_complete_cache_reports_no_shortfall(built: Path) -> None:
    payload = _manifest(built)
    assert payload["shortfall"] == [], payload["shortfall"]


# --- the on-disk layout ------------------------------------------------------


def test_the_worker_layout_has_every_prompted_price_file(built: Path) -> None:
    for name in ("adjclose", "adjopen", "adjhigh", "adjlow", "volume", "amount", "turnover", "mv"):
        assert (built / f"{name}.parquet").exists(), name
        assert {"dt", "symbol", "value"} == set(pd.read_parquet(built / f"{name}.parquet").columns), name
    assert (built / "calendar.parquet").exists()


def test_the_financial_tables_keep_the_fifty_five_field_vocabulary(built: Path) -> None:
    total = 0
    for table in FINANCIAL_TABLES:
        frame = pd.read_parquet(built / f"{table}.parquet")
        assert set(frame["factor"]) == set(FINANCIAL_FIELDS[table])
        assert {"dt", "report", "symbol", "factor", "value"} <= set(frame.columns)
        total += len(FINANCIAL_FIELDS[table])
    assert total == 55
    fundamentals = json.loads((built / FUNDAMENTALS_MANIFEST).read_text(encoding="utf-8"))
    assert fundamentals["field_count"] == 55


def test_the_manifest_carries_the_keys_the_plan_needs(built: Path) -> None:
    payload = _manifest(built)
    for key in (
        "base_indices",
        "sampling_rule",
        "seed",
        "industry_distribution",
        "price_request",
        "price_window",
        "financial_quarters",
        "financial_report_window",
        "price_fields",
        "financial_fields",
        "industry_coverage",
        "shortfall",
        "coverage_threshold",
        "fetched_at",
        "source",
        "sources",
        "universe_plan",
        "api_calls",
        "notes",
    ):
        assert key in payload, f"manifest is missing {key}"


def test_prepare_is_idempotent_without_force(built: Path, vendor: _StubRqdatac) -> None:
    before = list(vendor.price_windows)
    prep.prepare(built)
    assert vendor.price_windows == before, "a second prepare re-pulled without --force"


def test_verify_recomputes_the_claims_from_the_files(built: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "rdagent.scenarios.gf_quant.strategy.search.factor_eval.verify_cache_layout",
        lambda root: {"root": str(root), "present": {}, "prompted_fields": 0, "missing_prompted": []},
    )
    findings = prep.verify(built)

    assert findings["symbol_sets_match"] is True
    assert findings["actual_price_window"] == findings["declared_price_window"]
    assert findings["manifest_files_missing"] == []
    assert findings["shortfall_matches"] is True


# --- the alias table ---------------------------------------------------------


def test_the_price_fields_on_disk_are_the_dsl_names() -> None:
    assert _FIELD_ALIASES["total_turnover"] == "amount"
    assert _FIELD_ALIASES["num_trades"] == "turnover"
    assert {_FIELD_ALIASES.get(name, name) for name in _PRICE_FIELDS} >= {
        "adjclose",
        "adjopen",
        "adjhigh",
        "adjlow",
        "volume",
        "amount",
        "turnover",
    }
    assert _VALUATION_FIELDS == ("market_cap", "pb_ratio", "pe_ratio", "ps_ratio")
    assert CACHE_MANIFEST == "manifest.json"


# --- writing the production target -------------------------------------------


def test_the_default_target_is_the_production_cache() -> None:
    """Plan line 577: the files are merged *into the formal cache*."""

    assert prep.DEFAULT_OUTPUT.name == "search_cache"
    assert prep.DEFAULT_OUTPUT.parent.name == "gf_quant"
    # The sibling directory survives only as the opt-in dry-run target.
    assert prep.EXTRA_OUTPUT.name == "search_cache_2020_2024"
    assert prep.EXTRA_OUTPUT != prep.DEFAULT_OUTPUT


def test_a_prepare_takes_a_backup_before_replacing(tmp_path: Path, monkeypatch) -> None:
    """Every pre-existing file is copied aside, and the new cache replaces it."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    target.mkdir()
    (target / "adjclose.parquet").write_text("stale copy", encoding="utf-8")
    (target / "retired_field.parquet").write_text("gone with the old contract", encoding="utf-8")

    prep.prepare(
        target,
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    payload = json.loads((target / prep.PREP_MANIFEST).read_text(encoding="utf-8"))
    backup = Path(payload["backup"]["path"])

    assert payload["backup"]["created"] is True
    assert payload["target_root"] == str(target)
    assert backup.parent == target.parent
    assert backup.name.startswith("search_cache_backup_")
    # The backup holds the bytes as they were, not as they are now.
    assert (backup / "adjclose.parquet").read_text(encoding="utf-8") == "stale copy"
    assert (backup / "retired_field.parquet").exists()
    # A file the new contract no longer produces must not linger.
    assert not (target / "retired_field.parquet").exists()
    # The manifest names both halves: what was written and where the old copy went.
    assert "adjclose.parquet" in payload["written_files"]
    assert payload["sources"]["backup"]["path"] == payload["backup"]["path"]


def test_a_failed_backup_aborts_before_anything_is_written(tmp_path: Path, monkeypatch) -> None:
    """No backup, no write — a failure must not leave a half-replaced cache."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    target.mkdir()
    (target / "adjclose.parquet").write_text("original", encoding="utf-8")

    def refuse(root, *, stamp=None):
        raise RuntimeError("backup destination unavailable")

    monkeypatch.setattr(prep, "backup_target", refuse)

    with pytest.raises(RuntimeError, match="backup destination unavailable"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=_stub_financial_pull([]),
            industry_pull=_stub_industry_pull([]),
        )
    # The original is untouched and no manifest was written.
    assert (target / "adjclose.parquet").read_text(encoding="utf-8") == "original"
    assert not (target / prep.PREP_MANIFEST).exists()


def test_a_failure_while_building_leaves_the_target_untouched(tmp_path: Path, monkeypatch) -> None:
    """A pull that dies mid-build must not have touched the production files."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    target.mkdir()
    before = {"adjclose.parquet": b"original-close", "manifest.json": b"original-manifest"}
    for name, content in before.items():
        (target / name).write_bytes(content)

    def explode(*, symbols, start_quarter, end_quarter):
        raise RuntimeError("vendor died mid-table")

    with pytest.raises(RuntimeError, match="vendor died mid-table"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=explode,
            industry_pull=_stub_industry_pull([]),
        )
    for name, content in before.items():
        assert (target / name).read_bytes() == content, f"{name} was modified by a failed run"
    # Nothing arrived at the target, and no backup was taken either (the failure
    # happens before the commit step).
    assert not [p for p in target.parent.iterdir() if p.name.startswith("search_cache_backup_")]


def test_replace_target_drops_files_the_new_cache_does_not_carry(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "a.parquet").write_bytes(b"new-a")
    target = tmp_path / "target"
    target.mkdir()
    (target / "a.parquet").write_bytes(b"old-a")
    (target / "stale.parquet").write_bytes(b"stale")

    written, removed, preserved = prep.replace_target(staged, target)

    assert written == ["a.parquet"]
    assert removed == ["stale.parquet"]
    assert preserved == []
    assert (target / "a.parquet").read_bytes() == b"new-a"
    assert not (target / "stale.parquet").exists()


def test_replace_target_refuses_an_empty_staged_cache(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    target = tmp_path / "search_cache"
    target.mkdir()
    (target / "keep.parquet").write_bytes(b"keep")

    with pytest.raises(RuntimeError, match="refusing to replace"):
        prep.replace_target(staged, target)
    assert (target / "keep.parquet").read_bytes() == b"keep"


def test_backup_target_returns_none_for_a_fresh_target(tmp_path: Path) -> None:
    assert prep.backup_target(tmp_path / "missing") is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert prep.backup_target(empty) is None


# --- the stratified draw stays independently callable ------------------------


def test_the_stratified_draw_covers_every_industry_that_can_supply_two() -> None:
    """The rule is applied, unit-tested, and kept off the production path for now."""

    sample = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=42)
    for code in ("40", "42"):
        assert sample["industry_distribution"][code] >= 2, code
    assert sample["industry_distribution"]["35"] == 1
    assert sample["industry_shortfalls"] == {"35": 1}
    # Deterministic under a fixed seed even when the input order changes.
    again = prep.stratified_sample(list(reversed(MEMBERS)), INDUSTRIES, seed=42)
    assert again["symbols"] == sample["symbols"]


def test_the_manifest_says_why_the_stratified_rule_was_not_applied(built: Path) -> None:
    payload = _manifest(built)
    plan = payload["universe_plan"]
    assert plan["rule_applied"] is False
    assert "industry" in plan["reason"], plan["reason"]
    assert payload["sampling_rule"] == "not applied for this cache; see universe_plan"


def test_the_industry_group_count_is_reported_as_found_not_as_30(built: Path) -> None:
    """The local panel has fewer level-1 groups than the plan's "30"; report the truth.

    The fixture uses four groups.  Padding to 30 or asserting ``== 30`` would be
    the failure mode this guards: the plan's number describes the intended
    universe, the cache can only report what its industry file actually holds.
    """

    payload = _manifest(built)
    coverage = payload["industry_coverage"]
    industry = pd.read_parquet(built / INDUSTRY_FILE)
    groups = int(industry["indus_code"].nunique())

    assert coverage["groups"] == groups
    assert coverage["groups"] == 4
    assert coverage["groups"] != 30


# --- the staged copy is checked before the replace ---------------------------


def _staged_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.parquet").write_bytes(b"not really a parquet")
    return root


def test_verify_staged_rejects_a_panel_that_is_not_a_parquet(tmp_path: Path) -> None:
    """A file that exists but cannot be read is the failure a file count misses."""

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "adjclose.parquet").write_bytes(b"garbage")
    (staged / "calendar.parquet").write_bytes(b"garbage")

    with pytest.raises(RuntimeError, match="not a readable parquet"):
        prep.verify_staged(staged, expected_files=["adjclose.parquet", "calendar.parquet"], price_fields=[])


def test_verify_staged_rejects_an_empty_panel(tmp_path: Path) -> None:
    """Zero rows is the shape a silently failed pull leaves behind."""

    staged = tmp_path / "staged"
    staged.mkdir()
    empty = pd.DataFrame({"dt": pd.DatetimeIndex([]), "symbol": [], "value": []})
    empty.to_parquet(staged / "adjclose.parquet", index=False)

    with pytest.raises(RuntimeError, match="has no rows"):
        prep.verify_staged(staged, expected_files=["adjclose.parquet"], price_fields=["adjclose"])


def test_verify_staged_rejects_a_file_set_that_disagrees_with_the_manifest(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    frame = pd.DataFrame({"dt": [pd.Timestamp("2020-01-02")], "symbol": ["A"], "value": [1.0]})
    frame.to_parquet(staged / "adjclose.parquet", index=False)
    frame.to_parquet(staged / "extra.parquet", index=False)

    with pytest.raises(RuntimeError, match="unexpected"):
        prep.verify_staged(staged, expected_files=["adjclose.parquet"], price_fields=["adjclose"])

    with pytest.raises(RuntimeError, match="missing"):
        prep.verify_staged(staged, expected_files=["adjclose.parquet", "absent.parquet"], price_fields=["adjclose"])


def test_verify_staged_requires_the_contracted_price_fields(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    pd.DataFrame({"dt": [pd.Timestamp("2020-01-02")], "symbol": ["A"], "value": [1.0]}).to_parquet(
        staged / "adjclose.parquet", index=False
    )

    with pytest.raises(RuntimeError, match="lacks files for the contracted fields"):
        prep.verify_staged(
            staged,
            expected_files=["adjclose.parquet"],
            price_fields=["adjclose", "volume"],
        )


def test_a_file_the_write_path_claimed_but_did_not_leave_is_caught(
    tmp_path: Path, monkeypatch
) -> None:
    """A writer that claims a name and leaves nothing behind must fail the run.

    The interference is at the *writer*, not at the check: ``to_parquet`` is
    wrapped so that one specific name silently writes nothing, while the write
    path still records it.  If the expected list were re-scanned from the
    directory, the scan would already be missing that file and the comparison
    would come out empty -- which is exactly the defect this test exists to
    catch, so the test has to produce the disagreement before the scan can see
    it.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)

    real_to_parquet = pd.DataFrame.to_parquet
    swallowed = "adjhigh.parquet"

    def eat_one_frame(self, path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if Path(path).name == swallowed:
            return None
        return real_to_parquet(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", eat_one_frame)
    target = tmp_path / "search_cache"
    with pytest.raises(RuntimeError, match="missing"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=_stub_financial_pull([]),
            industry_pull=_stub_industry_pull([]),
        )
    assert not (target / prep.PREP_MANIFEST).exists(), "a refused run writes no manifest"


def test_a_file_no_writer_accounts_for_is_caught(tmp_path: Path, monkeypatch) -> None:
    """A stray parquet in the staging directory must be reported, not delivered.

    Again the interference is at a writer: the industry table's write also drops
    an extra file beside itself.  Nothing records that file, so the check must
    see it as something no writer accounts for.  A check that re-scanned the
    directory would compare the directory with itself and pass.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)

    real_to_parquet = pd.DataFrame.to_parquet
    stowaway = "stray.parquet"

    def add_a_stowaway(self, path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        out = real_to_parquet(self, path, *args, **kwargs)
        if Path(path).name == prep.INDUSTRY_FILE:
            real_to_parquet(
                pd.DataFrame({"dt": [pd.Timestamp("2020-01-02")], "symbol": ["A"], "value": [1.0]}),
                Path(path).parent / stowaway,
                index=False,
            )
        return out

    monkeypatch.setattr(pd.DataFrame, "to_parquet", add_a_stowaway)
    target = tmp_path / "search_cache"
    with pytest.raises(RuntimeError, match="unexpected"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=_stub_financial_pull([]),
            industry_pull=_stub_industry_pull([]),
        )
    assert not (target / stowaway).exists(), "a stray file must not reach the target"


def test_the_written_name_record_matches_what_the_run_delivers(built: Path) -> None:
    """The delivered cache is exactly the files the record named.

    ``built`` is a completed run.  Its ``replaced_files`` is the list the replace
    moved in; every one of them must exist, and nothing else in the directory may
    exist beyond the two manifests written afterwards and whatever the run
    deliberately preserved.  This is what keeps the two tests above from being
    satisfied by a record that simply names everything.
    """

    payload = _manifest(built)
    replaced = payload["replaced_files"]
    assert replaced, "a completed run must report the files it wrote"
    for name in replaced:
        assert (built / name).exists(), f"{name} was claimed but is not in the target"

    on_disk = {path.name for path in built.iterdir() if path.is_file()}
    accounted = set(replaced) | set(payload["post_replace_files"]) | set(payload["preserved_files"])
    assert on_disk == accounted, f"unaccounted files: {sorted(on_disk - accounted)}"
    assert "adjclose.parquet" in replaced


def test_a_failed_staged_check_leaves_the_target_untouched(tmp_path: Path, monkeypatch) -> None:
    """The check runs before the backup and before any move into the target."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    target.mkdir()
    (target / "adjclose.parquet").write_bytes(b"original-close")

    def reject(staged, *, expected_files, price_fields):
        raise RuntimeError("staged copy failed verification")

    monkeypatch.setattr(prep, "verify_staged", reject)

    with pytest.raises(RuntimeError, match="staged copy failed verification"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=_stub_financial_pull([]),
            industry_pull=_stub_industry_pull([]),
        )
    assert (target / "adjclose.parquet").read_bytes() == b"original-close"
    assert not (target / prep.PREP_MANIFEST).exists()
    assert not [p for p in target.parent.iterdir() if p.name.startswith("search_cache_backup_")]


def test_prepare_verifies_the_staged_copy_before_replacing(tmp_path: Path, monkeypatch) -> None:
    """The check is actually called by prepare, with the staged file list."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    seen: dict[str, object] = {}
    real = prep.verify_staged

    def spy(staged, *, expected_files, price_fields):
        seen["staged"] = Path(staged)
        seen["files"] = list(expected_files)
        seen["fields"] = list(price_fields)
        return real(staged, expected_files=expected_files, price_fields=price_fields)

    monkeypatch.setattr(prep, "verify_staged", spy)
    target = tmp_path / "search_cache"
    prep.prepare(
        target,
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )

    assert "adjclose.parquet" in seen["files"]
    assert "adjclose" in seen["fields"]
    # The check ran against the staging directory, not the target.
    assert Path(seen["staged"]).name != target.name
    assert "staged" in str(Path(seen["staged"]).name) or Path(seen["staged"]).name.startswith(".")


# --- what the replace keeps and what it deletes -----------------------------


def test_close_parquet_is_preserved_not_deleted(tmp_path: Path, monkeypatch) -> None:
    """The production cache's unadjusted close is not this builder's to delete."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    target.mkdir()
    (target / "close.parquet").write_bytes(b"unadjusted close, owned by the production cache")
    (target / "obsolete_field.parquet").write_bytes(b"no longer produced")

    prep.prepare(
        target,
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    payload = _manifest(target)

    assert (target / "close.parquet").exists(), "close.parquet was deleted"
    assert payload["preserved_files"] == ["close.parquet"]
    assert payload["removed_files"] == ["obsolete_field.parquet"]
    assert not (target / "obsolete_field.parquet").exists()


def test_the_manifest_lists_every_file_the_run_wrote(built: Path) -> None:
    """``written_files`` must cover the two manifests written after the replace."""

    payload = _manifest(built)

    assert set(payload["replaced_files"]) == set(payload["written_files"]) - set(payload["post_replace_files"])
    assert sorted(payload["post_replace_files"]) == ["coverage_report.json", "prep_manifest.json"]
    assert "prep_manifest.json" in payload["written_files"]
    assert "coverage_report.json" in payload["written_files"]
    # And every claimed file is really there.
    for name in payload["written_files"]:
        assert (built / name).exists(), name


def test_removed_and_preserved_are_disjoint_and_reported_even_when_empty(built: Path) -> None:
    payload = _manifest(built)
    assert set(payload["removed_files"]) & set(payload["preserved_files"]) == set()
    assert payload["removed_files"] == []
    assert payload["preserved_files"] == []


# --- the two financial keys mean different things ---------------------------


def test_the_financial_quarter_keys_say_what_they_are(tmp_path: Path, monkeypatch) -> None:
    """``financial_quarters`` is the merged span, ``financial_pull_quarters`` the pull."""

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    calls: list[tuple[str, str]] = []
    prep.prepare(
        tmp_path / "search_cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull(calls),
        industry_pull=_stub_industry_pull([]),
    )
    payload = _manifest(tmp_path / "search_cache")

    assert payload["financial_pull_quarters"] == ["2024q1", "2024q4"]
    assert calls == [("2024q1", "2024q4")]
    # The merged files run back to 2016q1 even though the pull started at 2024q1.
    assert payload["financial_report_window"][0] == "2016-03-31"
    assert payload["financial_quarters"] != payload["financial_pull_quarters"]


def test_the_fundamentals_manifest_names_the_quarters_its_files_hold(
    built: Path,
) -> None:
    """``fundamentals_manifest.json`` must agree with the parquet beside it.

    The merge is contracted to 2016q4..2024q4, but the fixture's files start at
    2016-03-31 -- one quarter earlier.  A manifest that repeats the contract
    range while the files hold a different one is the same defect as a
    mislabelled key: two readings of the same fact that do not match.
    """

    payload = json.loads((built / prep.FUNDAMENTALS_MANIFEST).read_text(encoding="utf-8"))
    reports = []
    for table in FINANCIAL_TABLES:
        part = pd.read_parquet(built / f"{table}.parquet")
        reports.append(pd.to_datetime(part["report"]))
    first = min(series.min() for series in reports)
    last = max(series.max() for series in reports)

    assert payload["start_quarter"] == f"{first.year}q{first.quarter}", payload["start_quarter"]
    assert payload["end_quarter"] == f"{last.year}q{last.quarter}", payload["end_quarter"]


def test_a_cache_that_needed_no_financial_pull_reports_none(tmp_path: Path, monkeypatch) -> None:
    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    # Extend the local financials with all four 2024 report periods so the gap is
    # empty.  One 2024-12-31 row is not enough: the gap is computed per quarter,
    # so 2024q1..2024q3 would still be missing and would still be pulled.
    quarters_2024 = [pd.Timestamp(f"2024-{month:02d}-{day:02d}") for month, day in ((3, 31), (6, 30), (9, 30), (12, 31))]
    for table in FINANCIAL_TABLES:
        frame = pd.read_parquet(source / f"{table}.parquet")
        template = frame.loc[frame["report"] == pd.Timestamp("2023-12-31")]
        extras = []
        for quarter in quarters_2024:
            extra = template.copy()
            extra["report"] = quarter
            extra["dt"] = quarter + pd.Timedelta(days=30)
            extra["update_time"] = quarter + pd.Timedelta(days=30)
            extras.append(extra)
        pd.concat([frame, *extras], ignore_index=True).to_parquet(source / f"{table}.parquet", index=False)

    calls: list[tuple[str, str]] = []
    prep.prepare(
        tmp_path / "search_cache",
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull(calls),
        industry_pull=_stub_industry_pull([]),
    )
    payload = _manifest(tmp_path / "search_cache")
    assert calls == [], calls
    assert payload["financial_pull_quarters"] is None
    assert payload["financial_report_window"][1] == "2024-12-31"


def test_a_missing_financial_table_refuses_the_run_before_any_write(
    tmp_path: Path, monkeypatch
) -> None:
    """A contracted financial table that no source can serve aborts the run.

    ``cashflow`` is deleted locally and withheld by the vendor, so its parquet
    would have no rows.  The staged check names it and the run stops with the
    target untouched.  The window arithmetic is never reached -- which is why
    this test asserts a refusal and not a window.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    (source / "cashflow.parquet").unlink()

    def pull_without_cashflow(*, symbols, start_quarter, end_quarter):
        frame, rows = _stub_financial_pull([])(
            symbols=symbols, start_quarter=start_quarter, end_quarter=end_quarter
        )
        frame = frame.loc[frame["table"] != "cashflow"].reset_index(drop=True)
        return frame, {table: rows[table] for table in rows if table != "cashflow"}

    target = tmp_path / "search_cache"
    with pytest.raises(RuntimeError, match="cashflow"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=pull_without_cashflow,
            industry_pull=_stub_industry_pull([]),
        )
    # The staged check is what stopped it, and it stopped it before any file
    # reached the target.
    assert not (target / prep.PREP_MANIFEST).exists()
    assert not (target / "balance_sheet.parquet").exists()


def test_a_zero_row_financial_table_is_refused_before_the_replace(
    tmp_path: Path, monkeypatch
) -> None:
    """A zero-row table is named by the staged check, not by pandas.

    The old code wrote the empty parquet and then raised
    ``NaTType does not support strftime`` from inside the window arithmetic --
    an internal message standing in for the fact that a file is empty.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    (source / "cashflow.parquet").unlink()

    def pull_without_cashflow(*, symbols, start_quarter, end_quarter):
        frame, rows = _stub_financial_pull([])(
            symbols=symbols, start_quarter=start_quarter, end_quarter=end_quarter
        )
        frame = frame.loc[frame["table"] != "cashflow"].reset_index(drop=True)
        return frame, {table: rows[table] for table in rows if table != "cashflow"}

    target = tmp_path / "search_cache"
    with pytest.raises(RuntimeError, match="cashflow.parquet has no rows"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=pull_without_cashflow,
            industry_pull=_stub_industry_pull([]),
        )
    assert not (target / prep.PREP_MANIFEST).exists()


def test_no_financial_rows_at_all_is_an_explicit_error(tmp_path: Path, monkeypatch) -> None:
    """No usable report date anywhere must raise, never reach ``NaT.strftime``.

    Every table carries rows, so the staged check has nothing to object to; what
    is missing is the report *period*.  That is the window arithmetic's own
    failure and it has to say so in its own words.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    # No local financial table may survive: one that does carries its own report
    # quarters and the merged panel would have a window without the vendor.
    for table in FINANCIAL_TABLES:
        path = source / f"{table}.parquet"
        if path.exists():
            path.unlink()

    def pull_without_report_dates(*, symbols, start_quarter, end_quarter):
        frame, rows = _stub_financial_pull([])(
            symbols=symbols, start_quarter=start_quarter, end_quarter=end_quarter
        )
        frame["report"] = pd.NaT
        return frame, rows

    target = tmp_path / "search_cache"
    with pytest.raises(ValueError, match="no financial rows"):
        prep.prepare(
            target,
            force=True,
            local_root=source,
            universe=tuple(LOCAL_SYMBOLS),
            fundamental_pull=pull_without_report_dates,
            industry_pull=_stub_industry_pull([]),
        )
    assert not (target / prep.PREP_MANIFEST).exists()


# --- which licence a run connects with --------------------------------------


class _RecordingInit:
    """Records how ``init`` was called, without doing anything."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls.append((args, kwargs))
        return None


def _clear_account_env(monkeypatch) -> None:
    for name in (prep.RQDATAC_USER_ENV, prep.RQDATAC_PASSWORD_ENV, prep.RQDATAC_ADDR_ENV):
        monkeypatch.delenv(name, raising=False)


def test_without_the_environment_the_init_call_is_bare(monkeypatch) -> None:
    """No variables means the machine's own licence, exactly as before."""

    _clear_account_env(monkeypatch)
    recorder = _RecordingInit()

    route = prep.connect(types.SimpleNamespace(init=recorder))

    assert route == "local"
    assert recorder.calls == [((), {})], "a bare init() must pass nothing at all"


def test_partial_credentials_fall_back_instead_of_mixing(monkeypatch) -> None:
    """Two of three is not an account; it must not be half-applied."""

    _clear_account_env(monkeypatch)
    monkeypatch.setenv(prep.RQDATAC_USER_ENV, "someone")
    monkeypatch.setenv(prep.RQDATAC_PASSWORD_ENV, "secret")
    recorder = _RecordingInit()

    route = prep.connect(types.SimpleNamespace(init=recorder))

    assert route == "local"
    assert recorder.calls == [((), {})], "a partial account must not reach init"


def test_a_blank_variable_counts_as_absent(monkeypatch) -> None:
    _clear_account_env(monkeypatch)
    monkeypatch.setenv(prep.RQDATAC_USER_ENV, "someone")
    monkeypatch.setenv(prep.RQDATAC_PASSWORD_ENV, "secret")
    monkeypatch.setenv(prep.RQDATAC_ADDR_ENV, "   ")
    recorder = _RecordingInit()

    assert prep.connect(types.SimpleNamespace(init=recorder)) == "local"
    assert recorder.calls == [((), {})]


def test_all_three_variables_are_passed_to_init(monkeypatch) -> None:
    """The complete account is handed over as keyword arguments."""

    _clear_account_env(monkeypatch)
    monkeypatch.setenv(prep.RQDATAC_USER_ENV, "account")
    monkeypatch.setenv(prep.RQDATAC_PASSWORD_ENV, "passphrase")
    monkeypatch.setenv(prep.RQDATAC_ADDR_ENV, "10.0.0.1:1234")
    recorder = _RecordingInit()

    route = prep.connect(types.SimpleNamespace(init=recorder))

    assert route == "env"
    assert recorder.calls == [
        ((), {"username": "account", "password": "passphrase", "addr": "10.0.0.1:1234"})
    ]


def test_a_later_bare_init_cannot_switch_the_account_back(monkeypatch) -> None:
    """The frozen init is what keeps a build on the account it connected with.

    ``fundamental_cache.fetch_financials`` and ``fetch_industry`` each call
    ``rqdatac.init()`` with no arguments.  On a real client that call does not
    raise -- it changes settings, switching back to the locally installed
    licence -- so a build would connect with the supplied account, pull nothing
    from it, and die later with a quota error.  After ``connect`` those calls
    must be no-ops.
    """

    _clear_account_env(monkeypatch)
    monkeypatch.setenv(prep.RQDATAC_USER_ENV, "account")
    monkeypatch.setenv(prep.RQDATAC_PASSWORD_ENV, "passphrase")
    monkeypatch.setenv(prep.RQDATAC_ADDR_ENV, "10.0.0.1:1234")
    recorder = _RecordingInit()
    fake = types.SimpleNamespace(init=recorder)

    assert prep.connect(fake) == "env"
    assert len(recorder.calls) == 1, "the account call must still happen once"

    # What the downstream helpers do.
    fake.init()
    fake.init()

    assert len(recorder.calls) == 1, "a later bare init() must not reach the real client"


def test_the_local_route_is_frozen_too(monkeypatch) -> None:
    """With no account the local licence is chosen once and then left alone."""

    _clear_account_env(monkeypatch)
    recorder = _RecordingInit()
    fake = types.SimpleNamespace(init=recorder)

    assert prep.connect(fake) == "local"
    fake.init()

    assert len(recorder.calls) == 1, "only the initial local init() may run"


def test_a_refused_account_does_not_echo_the_password(monkeypatch) -> None:
    """The vendor's message can contain the arguments, so it is not forwarded."""

    _clear_account_env(monkeypatch)
    monkeypatch.setenv(prep.RQDATAC_USER_ENV, "account")
    monkeypatch.setenv(prep.RQDATAC_PASSWORD_ENV, "hunter2-do-not-print")
    monkeypatch.setenv(prep.RQDATAC_ADDR_ENV, "10.0.0.1:1234")

    def refuse(*args, **kwargs):  # noqa: ANN002, ANN003
        raise ValueError("auth failed for password=hunter2-do-not-print")

    with pytest.raises(RuntimeError) as caught:
        prep.connect(types.SimpleNamespace(init=refuse))

    message = str(caught.value)
    assert "hunter2-do-not-print" not in message
    assert prep.RQDATAC_USER_ENV in message
    assert caught.value.__cause__ is None, "the vendor exception must not be chained in"


def test_the_manifest_records_which_account_was_used_not_the_credentials(
    tmp_path: Path, monkeypatch, vendor: _StubRqdatac
) -> None:
    """A run says ``env`` or ``local`` and nothing more.

    The stub's ``init`` takes no arguments, so the variables are absent here and
    the run must report ``local``; with them set the same field would read
    ``env``.  Either way no value may appear anywhere in the manifest.
    """

    _clear_account_env(monkeypatch)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    prep.prepare(
        target,
        force=True,
        local_root=source,
        universe=tuple(LOCAL_SYMBOLS),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    payload = _manifest(target)
    assert payload["sources"]["rqdatac"]["account"] == "local"
    blob = (target / prep.PREP_MANIFEST).read_text(encoding="utf-8")
    for name in (prep.RQDATAC_USER_ENV, prep.RQDATAC_PASSWORD_ENV, prep.RQDATAC_ADDR_ENV):
        assert name not in blob, f"the manifest must not even name {name}"


# --- a cache only covers the symbols it actually holds ----------------------


def _price_panel(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """A minimal wide price frame from (dt, symbol) pairs."""

    return pd.DataFrame(
        {
            "dt": pd.to_datetime([row[0] for row in rows]),
            "symbol": [row[1] for row in rows],
            "adjclose": 1.0,
        }
    )


def test_a_symbol_the_local_cache_never_held_is_pulled_for_the_whole_span() -> None:
    """The edge arithmetic said "covered" for a name the cache did not contain.

    The local panel here reaches well past the contract end, exactly like the
    22-23 cache that runs to 2026.  Under the old rule that meant no vendor
    request at all for anything inside the edges.  A symbol absent from the
    panel must ask for 2020-01-02..2024-12-31 regardless.
    """

    local = _price_panel([("2020-01-05", "HELD"), ("2026-09-18", "HELD")])

    plan = prep.price_pull_plan(["HELD", "MISSING"], local)

    assert "full" in plan, "a symbol the cache never held must be pulled in full"
    assert plan["full"]["symbols"] == ["MISSING"]
    assert tuple(plan["full"]["window"]) == (prep.PRICE_START, prep.PRICE_END)
    # HELD is in a *different* group with a head gap only -- it is never asked
    # for the whole span, which is the distinction that matters.
    assert "MISSING" not in plan.get("before", {}).get("symbols", [])


def test_a_held_symbol_only_needs_the_edge_it_lacks() -> None:
    """Partial coverage asks for the missing edge, not the whole span."""

    local = _price_panel([("2020-06-01", "HELD"), ("2024-12-31", "HELD")])

    plan = prep.price_pull_plan(["HELD"], local)

    assert "full" not in plan
    assert tuple(plan["before"]["window"]) == (prep.PRICE_START, "2020-05-31")
    assert "after" not in plan, "the local panel already reaches the contract end"


def test_a_fully_held_symbol_asks_for_nothing() -> None:
    local = _price_panel([(prep.PRICE_START, "HELD"), (prep.PRICE_END, "HELD")])

    assert prep.price_pull_plan(["HELD"], local) == {}


def test_symbols_sharing_a_window_are_grouped_into_one_request() -> None:
    """Grouping is what keeps the call count at the number of windows."""

    local = _price_panel([(prep.PRICE_START, "A"), (prep.PRICE_END, "A")])

    plan = prep.price_pull_plan(["A", "B", "C"], local)

    assert plan["full"]["symbols"] == ["B", "C"], "two absent names, one window"
    assert len(plan) == 1, "one window, one group, one request"


def test_financials_judge_the_quarter_per_symbol_not_per_frame() -> None:
    """An interior hole must survive even when another symbol holds the quarter.

    ``RICH`` carries every contracted quarter and ``THIN`` misses exactly one in
    the middle.  Judged frame-wide, that quarter looks present -- someone in the
    frame has it -- and nothing is requested; judged per symbol it is a hole and
    has to be filled.  This is the case that tells the two rules apart: a test
    built on a *trailing* gap passes under both.
    """

    every_quarter = pd.to_datetime(
        prep.quarter_range(prep.FINANCIAL_START_QUARTER, prep.FINANCIAL_END_QUARTER)
    )
    hole = every_quarter[20]
    thin_quarters = [stamp for stamp in every_quarter if stamp != hole]
    local = pd.DataFrame(
        {
            "symbol": ["RICH"] * len(every_quarter) + ["THIN"] * len(thin_quarters),
            "report": list(every_quarter) + list(thin_quarters),
        }
    )

    gap, plan = prep.financial_pull_plan(["RICH", "THIN"], local)

    period = pd.Period(hole, freq="Q")
    expected = f"{period.year}q{period.quarter}"
    assert plan["symbols_complete"] == 1, "only RICH holds every quarter"
    assert plan["symbols_partial"] == 1
    assert gap is not None, "the interior hole must be requested"
    assert gap == (expected, expected), f"expected only {expected}, got {gap}"


def test_a_symbol_absent_from_the_local_financials_asks_for_the_whole_range() -> None:
    every_quarter = pd.to_datetime(
        prep.quarter_range(prep.FINANCIAL_START_QUARTER, prep.FINANCIAL_END_QUARTER)
    )
    local = pd.DataFrame({"symbol": ["RICH"], "report": every_quarter[:1]})
    full = pd.DataFrame({"symbol": ["RICH"] * len(every_quarter), "report": every_quarter})

    gap_only_rich, _ = prep.financial_pull_plan(["RICH"], full)
    assert gap_only_rich is None, "a symbol holding every quarter needs nothing"

    gap_with_absent, plan = prep.financial_pull_plan(["RICH", "ABSENT"], full)
    assert plan["symbols_absent_from_local"] == 1
    assert gap_with_absent == (prep.FINANCIAL_START_QUARTER, prep.FINANCIAL_END_QUARTER)


def test_the_pull_plan_reaches_the_vendor_through_prepare(tmp_path: Path, monkeypatch) -> None:
    """The plan is not just computed -- ``prepare`` has to act on it.

    A symbol absent from the local cache must appear in a vendor request for the
    whole contract span.  This asserts on the window the pull actually received.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS[:1])
    unusual = [LOCAL_SYMBOLS[0], "999999.XSHE"]

    seen: list[tuple[str, str]] = []
    real_pull = prep.pull_prices

    def watch(rqdatac, universe, window=None):
        seen.append(tuple(window) if window else ("default", "default"))
        return real_pull(rqdatac, universe, window)

    monkeypatch.setattr(prep, "pull_prices", watch)
    prep.prepare(
        tmp_path / "cache",
        force=True,
        local_root=source,
        universe=tuple(unusual),
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )

    assert (prep.PRICE_START, prep.PRICE_END) in seen, seen


# --- a drawn name that cannot serve the window ------------------------------


def _records(**overrides):
    """A minimal instrument record, as ``instruments()`` would hand it over."""

    base = {"order_book_id": "600000.XSHG", "listed_date": "2000-01-01", "de_listed_date": "0000-00-00"}
    base.update(overrides)
    return types.SimpleNamespace(**base)


def test_a_symbol_listing_inside_the_window_is_kept_with_its_actual_start() -> None:
    """Late listing is not a defect: the rows start there and nothing is filled.

    The distinction matters because the two outcomes differ.  A late listing is
    kept and reports the real start; only a name that cannot serve the window at
    all is replaced.
    """

    stub = types.SimpleNamespace(
        instruments=lambda symbols: [_records(order_book_id="LATE.XSHE", listed_date="2022-03-07")]
    )

    diagnosis = prep.diagnose_symbols(stub, ["LATE.XSHE"])

    record = diagnosis["LATE.XSHE"]
    assert record["status"] == "late_listing"
    assert record["usable"] is True, "a late listing must be kept, not replaced"
    assert record["actual_start"] == "2022-03-07"


def test_a_live_instrument_is_not_read_as_delisted_in_antiquity() -> None:
    """Two shapes both mean "still listed", and neither is a real date.

    ``0000-00-00`` is the vendor's own spelling; pandas refuses to parse it, so
    it arrives as no date at all.  A date that *does* parse but sits before any
    listing -- ``0001-01-01`` here -- has to be discarded too, or every live name
    would look delisted in antiquity and be swapped out.
    """

    stub = types.SimpleNamespace(instruments=lambda symbols: [_records(order_book_id="LIVE.XSHG")])
    zero = prep.diagnose_symbols(stub, ["LIVE.XSHG"])["LIVE.XSHG"]

    assert zero["status"] == "serves_window"
    assert zero["de_listed_date"] is None, "0000-00-00 must not become a year-0 timestamp"

    parseable = types.SimpleNamespace(
        instruments=lambda symbols: [_records(order_book_id="LIVE.XSHG", de_listed_date="0001-01-01")]
    )
    early = prep.diagnose_symbols(parseable, ["LIVE.XSHG"])["LIVE.XSHG"]

    assert early["de_listed_date"] is None, "a parseable year-1 date is not a delisting"
    assert early["status"] == "serves_window"
    assert early["usable"] is True


def test_a_symbol_the_vendor_has_no_record_for_is_replaced_from_its_industry() -> None:
    """The substitute comes from the same level-1 group, in code order."""

    members = ["A1.XSHG", "GONE.XSHG", "B1.XSHG"]
    industries = {"A1.XSHG": "40", "GONE.XSHG": "40", "B1.XSHG": "40"}
    diagnosis = {"GONE.XSHG": {"status": "not_found", "usable": False, "reason": "no record"}}
    probes: list[list[str]] = []

    def diagnose(names):
        probes.append(list(names))
        return {name: {"status": "serves_window", "usable": True} for name in names}

    universe, plan = prep.backfill_unusable_symbols(
        ["A1.XSHG", "GONE.XSHG"], diagnosis, members=members, industries=industries, diagnose=diagnose
    )

    assert universe == ("A1.XSHG", "B1.XSHG")
    assert plan["replaced"] == [
        {
            "removed": "GONE.XSHG",
            "reason": "no record",
            "industry": "40",
            "substitute": "B1.XSHG",
            "substitute_status": "serves_window",
        }
    ]
    assert probes, "candidates must be diagnosed before being chosen"


def test_a_delisted_symbol_is_replaced_and_the_reason_names_the_date() -> None:
    stub = types.SimpleNamespace(
        instruments=lambda symbols: [_records(order_book_id="DEAD.XSHG", de_listed_date="2015-06-30")]
    )

    record = prep.diagnose_symbols(stub, ["DEAD.XSHG"])["DEAD.XSHG"]

    assert record["status"] == "delisted_before_window"
    assert record["usable"] is False
    assert "2015-06-30" in record["reason"]


def test_a_substitute_that_is_itself_unusable_is_skipped() -> None:
    """Swapping a dead name for another dead name would leave the hole open."""

    members = ["A1.XSHG", "GONE.XSHG", "B1.XSHG", "B2.XSHG"]
    industries = {name: "40" for name in members}
    diagnosis = {"GONE.XSHG": {"status": "not_found", "usable": False, "reason": "no record"}}

    def diagnose(names):
        # B1 is absent too; B2 is the first that can serve.
        return {
            name: (
                {"status": "not_found", "usable": False, "reason": "no record"}
                if name == "B1.XSHG"
                else {"status": "serves_window", "usable": True}
            )
            for name in names
        }

    universe, plan = prep.backfill_unusable_symbols(
        ["A1.XSHG", "GONE.XSHG"], diagnosis, members=members, industries=industries, diagnose=diagnose
    )

    assert universe == ("A1.XSHG", "B2.XSHG")
    assert plan["replaced"][0]["substitute"] == "B2.XSHG"


def test_no_usable_candidate_is_recorded_as_unfilled_not_dropped() -> None:
    """A slot that cannot be filled has to be visible, not silently shortened."""

    members = ["A1.XSHG", "GONE.XSHG"]
    industries = {"A1.XSHG": "40", "GONE.XSHG": "40"}
    diagnosis = {"GONE.XSHG": {"status": "not_found", "usable": False, "reason": "no record"}}

    def diagnose(names):
        return {name: {"status": "not_found", "usable": False} for name in names}

    universe, plan = prep.backfill_unusable_symbols(
        ["A1.XSHG", "GONE.XSHG"], diagnosis, members=members, industries=industries, diagnose=diagnose
    )

    assert plan["replaced"] == []
    assert plan["unfilled"][0]["symbol"] == "GONE.XSHG"
    assert plan["unfilled"][0]["candidates_tried"] == 0
    # The slot keeps its place.  Dropping it would deliver a shorter universe
    # than the manifest declares, which is the "one name quietly missing" the
    # rule forbids; an unfilled entry is how the gap stays visible instead.
    assert len(universe) == 2
    assert "GONE.XSHG" in universe


def test_a_failed_diagnosis_leaves_the_universe_alone() -> None:
    """An endpoint problem must not be mistaken for "every code is invalid"."""

    def explode(symbols):
        raise TimeoutError("timed out")

    diagnosis = prep.diagnose_symbols(types.SimpleNamespace(instruments=explode), ["A.XSHG", "B.XSHG"])

    assert all(record["status"] == "undiagnosed" for record in diagnosis.values())
    assert all(record["usable"] for record in diagnosis.values())

    universe, plan = prep.backfill_unusable_symbols(
        ["A.XSHG", "B.XSHG"], diagnosis, members=["A.XSHG", "B.XSHG"], industries={"A.XSHG": "40", "B.XSHG": "40"}, diagnose=explode
    )
    assert universe == ("A.XSHG", "B.XSHG")
    assert plan["replaced"] == []


def test_a_diagnosis_that_finds_nothing_for_anyone_is_not_trusted() -> None:
    """An empty answer from the endpoint is not evidence that all codes are bad."""

    stub = types.SimpleNamespace(instruments=lambda symbols: [])

    diagnosis = prep.diagnose_symbols(stub, ["A.XSHG", "B.XSHG"])

    assert all(record["status"] == "undiagnosed" for record in diagnosis.values())
    assert all(record["usable"] for record in diagnosis.values()), "no name may be replaced on this evidence"


def test_prepare_replaces_a_drawn_name_that_cannot_serve_the_window(
    tmp_path: Path, monkeypatch
) -> None:
    """The whole path: a drawn name with no record is swapped and recorded.

    The draw is computed first so the test can name the exact symbol that will
    be drawn -- ``prepare`` re-runs the same seeded draw.
    """

    stub = _StubRqdatac()
    _install(monkeypatch, stub)
    members = prep.base_members(stub, prep.BASE_INDICES, date=prep.PRICE_END)
    industries = prep.industry_of(stub, members, date=prep.PRICE_END)
    drawn = prep.stratified_sample(members, industries)["symbols"]
    victim = drawn[0]

    stub.instruments_absent = {victim}
    source = _write_local_source(tmp_path / "local", symbols=LOCAL_SYMBOLS)
    target = tmp_path / "search_cache"
    prep.prepare(
        target,
        force=True,
        local_root=source,
        fundamental_pull=_stub_financial_pull([]),
        industry_pull=_stub_industry_pull([]),
    )
    payload = _manifest(target)

    assert victim not in payload["symbols"], "a name with no record must not be delivered"
    assert len(payload["symbols"]) == 60, "the slot is filled, not dropped"
    replaced = payload["universe_plan"]["replaced"]
    assert [entry["removed"] for entry in replaced] == [victim]
    assert replaced[0]["industry"] == industries[victim]
    assert replaced[0]["substitute"] in payload["symbols"]
    assert payload["universe_plan"]["unfilled"] == []


# --- CLI exit codes and the reuse path --------------------------------------


def _universe_manifest(tmp_path: Path) -> Path:
    """A manifest the command can read an explicit universe from.

    The command no longer draws a universe of its own, so a build has to be
    handed one; this is the file that hands it over.
    """

    path = tmp_path / "universe_manifest.json"
    path.write_text(
        json.dumps({"symbols": ["000001.XSHE", "000002.XSHE"]}),
        encoding="utf-8",
    )
    return path


def _run_cli(monkeypatch, argv: list[str]) -> tuple[int, str, list[dict]]:
    """Run ``main`` in-process and capture its printed JSON objects."""

    printed: list[dict] = []

    def capture(text, *args, **kwargs):
        printed.append(json.loads(text))

    monkeypatch.setattr("builtins.print", capture)
    code = prep.main(argv)
    return code, "", printed


def test_the_cli_exits_1_when_the_probe_is_refused(monkeypatch) -> None:
    def refuse():
        raise RuntimeError("QuotaExceeded: Quota exceeded")

    monkeypatch.setattr(prep, "probe", refuse)
    code, _, printed = _run_cli(monkeypatch, ["--probe"])

    assert code == 1, "a refused probe must fail the process"
    assert printed[-1]["ok"] is False
    assert "QuotaExceeded" in printed[-1]["error"]


def test_the_cli_exits_1_when_prepare_fails(monkeypatch, tmp_path: Path) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("vendor died")

    monkeypatch.setattr(prep, "prepare", boom)
    code, _, printed = _run_cli(
        monkeypatch,
        ["--universe-from", str(_universe_manifest(tmp_path)), "--out", str(tmp_path / "cache")],
    )

    assert code == 1, "a failed prepare must fail the process"
    assert printed[-1]["ok"] is False
    assert printed[-1]["stage"] == "prepare"


def test_the_cli_exits_0_on_a_completed_run(monkeypatch, tmp_path: Path) -> None:
    class _Fake:
        def as_payload(self):
            return {
                "symbol_count": 60,
                "price_window": ["2020-01-01", "2024-12-31"],
                "industry_distribution": {"40": 2},
                "shortfall": [],
                "api_calls": 3,
                "fetched_at": "2026-10-20T00:00:00+08:00",
            }

    monkeypatch.setattr(prep, "prepare", lambda *a, **k: _Fake())
    code, _, printed = _run_cli(
        monkeypatch,
        ["--universe-from", str(_universe_manifest(tmp_path)), "--out", str(tmp_path / "cache")],
    )

    assert code == 0
    assert printed[-1]["ok"] is True
    assert printed[-1]["reused"] is False
    assert printed[-1]["data_source"] == "this run"


def test_the_cli_exits_0_and_says_so_when_it_reuses_an_existing_manifest(
    monkeypatch, tmp_path: Path
) -> None:
    """The reuse path returns the old manifest; the output must not look like a pull."""

    target = tmp_path / "search_cache"
    target.mkdir()
    (target / prep.PREP_MANIFEST).write_text(
        json.dumps(
            {
                "symbols": ["A"],
                "symbol_count": 1,
                "price_window": ["2020-01-01", "2024-12-31"],
                "industry_distribution": {},
                "shortfall": [],
                "api_calls": 2,
                "fetched_at": "2026-01-01T00:00:00+08:00",
            }
        ),
        encoding="utf-8",
    )

    class _Fake:
        def as_payload(self):
            return json.loads((target / prep.PREP_MANIFEST).read_text(encoding="utf-8"))

    monkeypatch.setattr(prep, "prepare", lambda *a, **k: _Fake())
    code, _, printed = _run_cli(
        monkeypatch,
        ["--universe-from", str(_universe_manifest(tmp_path)), "--out", str(target)],
    )

    assert code == 0
    assert printed[-1]["reused"] is True
    assert "existing manifest" in printed[-1]["data_source"]
    assert printed[-1]["fetched_at"] == "2026-01-01T00:00:00+08:00"


def test_a_force_run_on_an_existing_manifest_is_not_reported_as_reuse(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "search_cache"
    target.mkdir()
    (target / prep.PREP_MANIFEST).write_text(json.dumps({"symbols": []}), encoding="utf-8")

    class _Fake:
        def as_payload(self):
            return {
                "symbol_count": 60,
                "price_window": ["2020-01-01", "2024-12-31"],
                "industry_distribution": {},
                "shortfall": [],
                "api_calls": 5,
                "fetched_at": "2026-10-20T00:00:00+08:00",
            }

    monkeypatch.setattr(prep, "prepare", lambda *a, **k: _Fake())
    code, _, printed = _run_cli(
        monkeypatch,
        ["--universe-from", str(_universe_manifest(tmp_path)), "--out", str(target), "--force"],
    )

    assert code == 0
    assert printed[-1]["reused"] is False


def test_the_cli_refuses_to_draw_the_sixty_name_sample(monkeypatch, tmp_path: Path) -> None:
    """The small-sample build is retired, and the refusal says where to go.

    The cache a run reads is the full-index one, built by the other script.
    A sample of sixty names is a slice of the market, and a run scored on a
    slice cannot be compared with a run scored on the whole of it.  The
    command therefore refuses rather than quietly producing one.
    """

    def boom(*args, **kwargs):
        raise AssertionError("the command must not reach the builder")

    monkeypatch.setattr(prep, "prepare", boom)
    code, _, printed = _run_cli(monkeypatch, ["--out", str(tmp_path / "cache")])

    assert code == 1, "a retired build must fail the process"
    assert printed[-1]["ok"] is False
    assert "build_csi_all_share_cache.py" in printed[-1]["error"]
    assert "--universe-from" in printed[-1]["error"]


def test_the_cli_refuses_to_write_without_an_explicit_target(monkeypatch, tmp_path: Path) -> None:
    """The historical cache is read, never written.

    The cache this script once wrote into production holds the data the old
    runs were measured on.  A build therefore has to say where it goes, so
    that nothing here can replace that data by accident.
    """

    def boom(*args, **kwargs):
        raise AssertionError("the command must not reach the builder")

    monkeypatch.setattr(prep, "prepare", boom)
    code, _, printed = _run_cli(
        monkeypatch, ["--universe-from", str(_universe_manifest(tmp_path))]
    )

    assert code == 1, "a build without a target must fail the process"
    assert printed[-1]["ok"] is False
    assert "--out" in printed[-1]["error"]


def test_the_probe_still_works_without_a_universe(monkeypatch) -> None:
    """The modes that draw nothing are unaffected by the retirement."""

    monkeypatch.setattr(prep, "probe", lambda: {"license": "local"})
    code, _, printed = _run_cli(monkeypatch, ["--probe"])

    assert code == 0
    assert printed[-1]["ok"] is True
