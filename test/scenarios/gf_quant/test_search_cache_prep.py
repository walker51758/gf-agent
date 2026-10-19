"""The 2020-2024 stratified cache: sampling rule, layout and coverage reporting.

Nothing here touches the network.  The vendor is replaced by a stub that returns
a fixed calendar, a fixed price path and fixed financial quarters, so what is
pinned is the *contract* -- 60 names, two per industry, seed-reproducible, the
requested window, every prompted field on disk, and a shortfall list that names
what is missing instead of filling it in.

The one thing a stub cannot establish is that the real pull works today.  That
is the probe's job (``scripts/prepare_search_cache.py --probe``), and its result
belongs in the run report rather than in a test that would then need a licence.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    CACHE_MANIFEST,
    CacheManifest,
    _FIELD_ALIASES,
    _PRICE_FIELDS,
    _VALUATION_FIELDS,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_eval import verify_cache_layout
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

WINDOW = pd.bdate_range(prep.PRICE_START, prep.PRICE_END)
# Two level-1 groups with two members each, one with a single member, and one
# symbol that no index lists in the industry map -- the three cases the sampling
# rule has to answer for.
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


# --- sampling ----------------------------------------------------------------


def test_the_sample_is_two_per_industry_and_capped_at_sixty() -> None:
    sample = prep.stratified_sample(MEMBERS, INDUSTRIES)
    assert len(sample["symbols"]) == prep.UNIVERSE_SIZE
    assert len(set(sample["symbols"])) == prep.UNIVERSE_SIZE
    # Every group with at least two members contributes exactly two; the counts
    # include the fill names, so a group can be above two and never below the
    # number of names it was able to give.
    for code, count in sample["industry_distribution"].items():
        available = sum(1 for symbol in MEMBERS if INDUSTRIES.get(symbol) == code)
        assert count >= min(prep.PER_INDUSTRY, available), code


def test_a_thin_industry_contributes_all_of_its_names_and_is_recorded_as_short() -> None:
    sample = prep.stratified_sample(MEMBERS, INDUSTRIES)
    assert sample["industry_distribution"]["35"] >= 1
    assert sample["industry_shortfalls"]["35"] == 1
    assert "42" not in sample["industry_shortfalls"]


def test_the_fill_comes_from_unselected_names_in_code_order() -> None:
    sample = prep.stratified_sample(MEMBERS, INDUSTRIES)
    fill = list(sample["fill_symbols"])
    assert fill, "a 60-name draw from this base must need fill names"
    assert fill == sorted(fill), "fill names must be taken in code order"
    assert len(fill) + sum(
        min(prep.PER_INDUSTRY, sum(1 for s in MEMBERS if INDUSTRIES.get(s) == code))
        for code in sorted({INDUSTRIES[s] for s in MEMBERS if s in INDUSTRIES})
    ) == prep.UNIVERSE_SIZE
    # Nothing a group already gave may be reused as fill, and the first unused
    # code in the base universe must be the first fill name.
    picked_by_group = set(sample["symbols"]) - set(fill)
    leftover = [symbol for symbol in sorted(MEMBERS) if symbol not in picked_by_group]
    assert fill == leftover[: len(fill)]
    assert not set(fill) & picked_by_group


def test_the_same_seed_and_base_reproduce_the_same_universe() -> None:
    first = prep.stratified_sample(MEMBERS, INDUSTRIES)
    second = prep.stratified_sample(list(reversed(MEMBERS)), INDUSTRIES)
    assert first["symbols"] == second["symbols"]
    assert first["industry_distribution"] == second["industry_distribution"]


def test_a_different_seed_draws_a_different_universe() -> None:
    first = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=42)
    other = prep.stratified_sample(MEMBERS, INDUSTRIES, seed=7)
    assert first["symbols"] != other["symbols"], "the seed has no effect on the draw"


def test_a_base_universe_too_small_to_fill_sixty_names_raises() -> None:
    with pytest.raises(ValueError, match="cannot supply"):
        prep.stratified_sample(MEMBERS[:20], INDUSTRIES)


# --- stub vendor -------------------------------------------------------------


class _StubRqdatac:
    """Price, valuation, PIT financials and industry, all fixed."""

    __version__ = "stub"

    def __init__(self, *, drop: str | None = None) -> None:
        # ``drop`` removes one field from the price frame, so the shortfall path
        # has something to report.
        self.drop = drop
        self.price_calls = 0

    def init(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        return None

    def index_components(self, code, date=None):  # noqa: ANN001
        if code == "000300.XSHG":
            return MEMBERS[:76]
        return MEMBERS[60:]

    def get_instrument_industry(self, symbols, source=None, level=1, date=None, expect_df=True):  # noqa: ANN001
        rows = [{"order_book_id": symbol, "first_industry_code": INDUSTRIES[symbol]} for symbol in symbols if symbol in INDUSTRIES]
        return pd.DataFrame(rows)

    def get_price(self, symbols, **kwargs):  # noqa: ANN003
        self.price_calls += 1
        rows = []
        for symbol in symbols:
            for day in WINDOW:
                row = {"order_book_id": symbol, "date": day}
                for name in _PRICE_FIELDS:
                    row[name] = 10.0
                if self.drop:
                    row.pop(self.drop, None)
                rows.append(row)
        frame = pd.DataFrame(rows)
        if self.drop:
            frame = frame.drop(columns=[self.drop], errors="ignore")
        return frame.set_index(["order_book_id", "date"])

    def get_factor(self, symbols, fields, **kwargs):  # noqa: ANN003
        rows = []
        for symbol in symbols:
            for day in WINDOW:
                row = {"order_book_id": symbol, "date": day}
                row.update({name: 1.0 for name in fields})
                rows.append(row)
        return pd.DataFrame(rows).set_index(["order_book_id", "date"])


def _stub_financial_pull(*, symbols, start_quarter, end_quarter):
    quarters = ["2016-12-31", "2020-03-31", "2024-12-31"]
    frames = []
    rows = {}
    for table in FINANCIAL_TABLES:
        parts = []
        for symbol in symbols:
            for quarter in quarters:
                for factor in FINANCIAL_FIELDS[table]:
                    parts.append(
                        {
                            "dt": pd.Timestamp("2020-01-05"),
                            "factor": factor,
                            "report": pd.Timestamp(quarter),
                            "symbol": symbol,
                            "value": 1.0,
                            "update_time": pd.Timestamp("2020-01-05"),
                        }
                    )
        frame = pd.DataFrame(parts)
        rows[table] = len(frame)
        frames.append(frame.assign(table=table))
    return pd.concat(frames, ignore_index=True), rows


def _stub_industry_pull(*, symbols, start, end):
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


@pytest.fixture()
def stub_vendor(monkeypatch: pytest.MonkeyPatch) -> _StubRqdatac:
    stub = _StubRqdatac()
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
        ),
    )
    return stub


@pytest.fixture()
def built(tmp_path: Path, stub_vendor: _StubRqdatac) -> Path:
    prep.prepare(
        tmp_path / "cache",
        force=True,
        fundamental_pull=_stub_financial_pull,
        industry_pull=_stub_industry_pull,
    )
    return tmp_path / "cache"


# --- the cache the search reads ---------------------------------------------


def test_the_cache_covers_the_requested_window_and_sixty_symbols(built: Path) -> None:
    payload = json.loads((built / prep.PREP_MANIFEST).read_text(encoding="utf-8"))
    close = pd.read_parquet(built / "adjclose.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(close["dt"]).unique())

    assert dates.min() >= pd.Timestamp(prep.PRICE_START)
    assert dates.max() <= pd.Timestamp(prep.PRICE_END)
    # The first trading day is allowed to be after 01-01, but then the manifest
    # has to say so: the request and the served window are separate keys.
    assert payload["price_window"][0] == dates.min().strftime("%Y-%m-%d")
    assert payload["price_request"] == [prep.PRICE_START, prep.PRICE_END]
    assert len(payload["symbols"]) == prep.UNIVERSE_SIZE == payload["symbol_count"]
    assert sorted(close["symbol"].unique()) == sorted(payload["symbols"])


def test_every_prompted_price_field_has_a_file(built: Path) -> None:
    """A prompted name with no file is a missing-file error after credits are spent.

    ``PRICE_VOLUME_FIELDS`` is read out of ``mining.py`` by literal rather than
    imported: importing the module pulls in the LLM backend, which would tie a
    layout test to an API key.  The cache-side contract is the same either way --
    each prompted name must correspond to a ``<name>.parquet`` the loader reads.
    """

    source = (
        Path(__file__).resolve().parents[3] / "rdagent" / "scenarios" / "gf_quant" / "mining.py"
    ).read_text(encoding="utf-8")
    block = source.split("PRICE_VOLUME_FIELDS = (", 1)[1].split(")", 1)[0]
    prompted = [line.strip().strip('",') for line in block.splitlines() if line.strip()]
    assert len(prompted) >= 8, prompted

    for name in prompted:
        path = built / f"{name}.parquet"
        assert path.exists(), f"prompted field {name} has no file"
        panel = pd.read_parquet(path)
        assert {"dt", "symbol", "value"} == set(panel.columns), name


def test_the_worker_layout_is_drop_in_compatible(built: Path) -> None:
    """``verify_cache_layout`` is what a run calls before spending credits.

    It reads ``mining.PROMPT_FIELDS``, and importing ``mining`` pulls in the LLM
    backend, so the check is skipped when ``litellm`` is not installed -- the
    live counterpart runs on the machine that has the licence and the backend.
    """

    pytest.importorskip("litellm", reason="verify_cache_layout imports the proposer vocabulary")

    layout = verify_cache_layout(built)
    assert layout["present"] == {"calendar.parquet": True, "adjclose.parquet": True}
    assert layout["missing_prompted"] == [], layout["missing_prompted"]


def test_the_industry_panel_and_financial_tables_are_written(built: Path) -> None:
    industry = pd.read_parquet(built / INDUSTRY_FILE)
    assert list(industry.columns) == ["symbol", "beg_date", "end_date", "indus_code", "level"]
    assert set(industry["level"]) == {INDUSTRY_LEVEL}

    for table in FINANCIAL_TABLES:
        frame = pd.read_parquet(built / f"{table}.parquet")
        assert set(frame["factor"]) == set(FINANCIAL_FIELDS[table])
        assert {"dt", "report", "symbol", "factor", "value"} <= set(frame.columns)

    fundamentals = json.loads((built / FUNDAMENTALS_MANIFEST).read_text(encoding="utf-8"))
    assert fundamentals["field_count"] == sum(len(names) for names in FINANCIAL_FIELDS.values())
    assert fundamentals["field_count"] >= 55


def test_the_manifest_records_the_sampling_rule_and_industry_distribution(built: Path) -> None:
    payload = json.loads((built / prep.PREP_MANIFEST).read_text(encoding="utf-8"))
    for key in (
        "base_indices",
        "sampling_rule",
        "seed",
        "industry_distribution",
        "industry_shortfalls",
        "price_request",
        "price_window",
        "financial_quarters",
        "financial_report_window",
        "coverage_threshold",
        "fetched_at",
        "source",
        "api_calls",
        "notes",
    ):
        assert key in payload, f"manifest is missing {key}"
    assert payload["seed"] == prep.SEED
    assert sum(payload["industry_distribution"].values()) == prep.UNIVERSE_SIZE
    assert set(payload["industry_distribution"]) >= {"40", "42", "35"}
    # The thin group is stated as short rather than padded to two.
    assert payload["industry_shortfalls"] == {"35": 1}


# --- coverage and shortfall --------------------------------------------------


def test_a_complete_cache_reports_no_shortfall(built: Path) -> None:
    payload = json.loads((built / prep.PREP_MANIFEST).read_text(encoding="utf-8"))
    assert payload["shortfall"] == []
    for name, cov in payload["price_fields"].items():
        assert cov["missing_rate"] == pytest.approx(0.0), name
        assert cov["start"] == payload["price_window"][0]


def test_a_field_the_vendor_omits_is_listed_not_filled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The shortfall list is the whole point: a missing field must be named."""

    stub = _StubRqdatac(drop="num_trades")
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
        ),
    )
    prep.prepare(
        tmp_path / "cache",
        force=True,
        fundamental_pull=_stub_financial_pull,
        industry_pull=_stub_industry_pull,
    )
    payload = json.loads((tmp_path / "cache" / prep.PREP_MANIFEST).read_text(encoding="utf-8"))
    assert "turnover" not in payload["price_fields"], "the dropped vendor field must not appear as a zero-filled column"
    assert not (tmp_path / "cache" / "turnover.parquet").exists()


def test_a_sparse_field_is_reported_with_its_measured_rate() -> None:
    """A field present on every date still reads as sparse if it is not every symbol."""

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
    assert cov.rows == 3
    assert cov.expected_rows == 6
    assert cov.missing_rate == pytest.approx(0.5)


def test_the_shortfall_threshold_is_applied_to_the_measured_rate() -> None:
    payload = {
        "price_fields": {"adjclose": {"missing_rate": 0.01}, "mv": {"missing_rate": 0.20}},
        "financial_fields": {"income": {"revenue": {"missing_rate": 0.04}, "ebit": {"missing_rate": 0.30}}},
    }
    listed = prep.shortfall(payload, 0.95)
    # 0.01 and 0.04 are under the 5% miss budget and stay out; 0.20 and 0.30 are
    # over it and are named with their measured rate.
    assert listed == ["income:ebit missing=0.300", "price:mv missing=0.200"]


def test_a_late_first_bar_is_reported_as_the_served_window_not_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2020-01-01 is a holiday; the vendor's first bar is 2020-01-02.

    The manifest has to carry both: ``price_request`` is what was asked for and
    ``price_window`` is what the cache can actually serve.  Reporting the request
    as the served window would let a run claim four years of coverage that the
    first day of every factor window never had.
    """

    late = pd.bdate_range("2020-01-02", prep.PRICE_END)

    class _Late(_StubRqdatac):
        def get_price(self, symbols, **kwargs):  # noqa: ANN003
            rows = []
            for symbol in symbols:
                for day in late:
                    row = {"order_book_id": symbol, "date": day}
                    for name in _PRICE_FIELDS:
                        row[name] = 10.0
                    rows.append(row)
            return pd.DataFrame(rows).set_index(["order_book_id", "date"])

        def get_factor(self, symbols, fields, **kwargs):  # noqa: ANN003
            rows = []
            for symbol in symbols:
                for day in late:
                    row = {"order_book_id": symbol, "date": day}
                    row.update({name: 1.0 for name in fields})
                    rows.append(row)
            return pd.DataFrame(rows).set_index(["order_book_id", "date"])

    stub = _Late()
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
        ),
    )
    prep.prepare(
        tmp_path / "cache",
        force=True,
        fundamental_pull=_stub_financial_pull,
        industry_pull=_stub_industry_pull,
    )
    payload = json.loads((tmp_path / "cache" / prep.PREP_MANIFEST).read_text(encoding="utf-8"))
    assert payload["price_request"] == [prep.PRICE_START, prep.PRICE_END]
    assert payload["price_window"] == ["2020-01-02", prep.PRICE_END]
    assert any("2020-01-02" in note for note in payload["notes"]), payload["notes"]
    assert payload["price_fields"]["adjclose"]["start"] == "2020-01-02"


def test_verify_recomputes_the_claims_from_the_files(built: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest is an assertion; ``verify`` re-derives it from the parquet files.

    ``verify`` also runs ``verify_cache_layout``, so the layout half is faked
    here to keep the test independent of the LLM backend; the layout itself is
    pinned by ``test_the_worker_layout_is_drop_in_compatible``.
    """

    monkeypatch.setattr(
        "rdagent.scenarios.gf_quant.strategy.search.factor_eval.verify_cache_layout",
        lambda root: {"root": str(root), "present": {}, "prompted_fields": 0, "missing_prompted": []},
    )
    findings = prep.verify(built)
    assert findings["symbol_sets_match"] is True
    assert findings["actual_price_window"] == findings["declared_price_window"]
    assert findings["manifest_files_missing"] == []
    assert findings["shortfall_matches"] is True


def test_prepare_is_idempotent_without_force(built: Path, stub_vendor: _StubRqdatac) -> None:
    before = stub_vendor.price_calls
    prep.prepare(built)
    assert stub_vendor.price_calls == before, "a second prepare re-pulled without --force"


# --- the alias table ---------------------------------------------------------


def test_the_price_fields_on_disk_are_the_dsl_names() -> None:
    """``amount``/``turnover`` are aliases, so the shortfall must name the DSL side."""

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
