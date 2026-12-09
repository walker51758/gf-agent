"""The full-index cache is what a run reads, and the small one is history.

Four things are pinned here, because each of them is a property that used to
be false and could quietly become false again:

* the default cache is the full-index one, and the older 60-name cache is
  still on disk and still reachable by path;
* the command no longer offers the options that used to pull or select a
  smaller cache, so a run cannot fall back to a slice of the universe;
* the production root is a root a run may write to, which is what the
  isolation guard used to refuse;
* the declared factor panels are built from prices, which is what the
  builder contract says, so they no longer overflow into infinity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rdagent.app.gf_rd_loop.search import main as search_main
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    MEMBERSHIP_DAILY_FILE,
    MEMBERSHIP_INTERVALS_FILE,
    SearchDataCache,
    default_cache_root,
    describe_universe,
    legacy_cache_root,
    synthetic_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.isolation import (
    assert_isolated,
    production_paths,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import declared_factor_panels

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(6))
DATES = pd.bdate_range("2021-01-04", "2022-12-30")


def _option_names() -> set[str]:
    """Every option name the command answers to."""

    import typer

    app = typer.Typer()
    app.command()(search_main)
    command = typer.main.get_command(app)
    return {opt for param in command.params for opt in getattr(param, "opts", ())}


# ---- which cache a run reads -----------------------------------------------


def test_the_default_cache_is_the_full_index_one() -> None:
    """A run that says nothing about its cache gets the whole universe."""

    assert default_cache_root().name == "search_cache_csi_all_share_2020_2024"
    assert default_cache_root().parent.name == "gf_quant"


def test_the_older_cache_is_still_reachable_by_path() -> None:
    """The 60-name cache stays on disk and stays readable; it is just not default."""

    assert legacy_cache_root().name == "search_cache"
    assert legacy_cache_root().parent == default_cache_root().parent


def test_the_command_reads_the_default_cache_when_none_is_named() -> None:
    """The command takes the default rather than a cache of its own."""

    import inspect

    from rdagent.app.gf_rd_loop import search as cli

    assert "default_cache_root()" in inspect.getsource(cli)


def test_the_command_no_longer_offers_the_small_cache_options() -> None:
    """The options that pulled or selected a smaller cache are gone, not ignored."""

    names = _option_names()
    for retired in ("--symbols", "--years", "--refresh-data", "--no-pull"):
        assert retired not in names, names


# ---- the isolation guard --------------------------------------------------


def test_the_production_root_is_a_root_a_run_may_write_to() -> None:
    """A production run writes to the production root, so the guard lets it."""

    assert_isolated(production_paths().root)


def test_a_root_above_the_production_one_is_still_refused() -> None:
    """Above production would swallow it, so that direction stays closed."""

    with pytest.raises(RuntimeError, match="production"):
        assert_isolated(production_paths().root.parent)


def test_the_production_cache_itself_is_still_refused_as_a_root() -> None:
    with pytest.raises(RuntimeError, match="production"):
        assert_isolated(production_paths().cache)


# ---- the declared factor panels -------------------------------------------


def _prices() -> pd.DataFrame:
    """A price panel at the levels a real one has, over two years."""

    rng = np.random.default_rng(3)
    steps = rng.normal(loc=0.0002, scale=0.02, size=(len(DATES), len(SYMBOLS)))
    prices = 30.0 * np.cumprod(1.0 + steps, axis=0)
    return pd.DataFrame(prices, index=DATES, columns=list(SYMBOLS))


def test_the_declared_panels_are_built_from_prices_not_from_returns() -> None:
    """The builder contract is the close series, and the panels honour it."""

    close = _prices()
    panels = declared_factor_panels(close)

    assert set(panels) == {"mom_20", "mom_60", "vol_20", "rev_5", "illiq_20"}
    assert np.allclose(
        panels["mom_20"].to_numpy(dtype=float),
        close.pct_change(20, fill_method=None).to_numpy(dtype=float),
        equal_nan=True,
    )
    assert np.allclose(
        panels["vol_20"].to_numpy(dtype=float),
        (close.pct_change(fill_method=None).rolling(20).std() * (252**0.5)).to_numpy(dtype=float),
        equal_nan=True,
    )


def test_the_declared_panels_do_not_run_past_the_largest_float() -> None:
    """A compounded price level overflows after a few months; prices do not."""

    panels = declared_factor_panels(_prices())
    for name, panel in panels.items():
        values = panel.to_numpy(dtype=float)
        assert not np.isinf(values).any(), name
        assert np.nanmax(np.abs(values)) < 100.0, name


def test_the_panels_keep_the_warm_up_before_the_window() -> None:
    """A 60-day factor has no value before its window has filled."""

    panels = declared_factor_panels(_prices())
    assert panels["mom_60"].iloc[:60].isna().all().all()
    assert panels["mom_60"].iloc[60].notna().any()


# ---- the wide panel -------------------------------------------------------


def test_the_wide_panel_is_the_same_as_the_aggregating_pivot(tmp_path: Path) -> None:
    """The reshape and the pivot agree cell for cell on a real-shaped cache."""

    cache = synthetic_cache(tmp_path / "cache", symbols=SYMBOLS, dates=DATES, seed=5)
    wide = cache.close_wide()
    frame = cache._dump()
    pivot = frame.pivot_table(
        index="dt", columns="symbol", values=cache.manifest.field, aggfunc="last"
    ).sort_index().astype(float)

    assert list(wide.columns) == list(pivot.columns)
    assert wide.index.equals(pivot.index)
    assert np.array_equal(wide.to_numpy(dtype=float), pivot.to_numpy(dtype=float))


# ---- the universe and the daily membership --------------------------------


def test_the_universe_and_the_daily_membership_are_reported_apart(tmp_path: Path) -> None:
    """The union is what is ranked; the membership files are named, not applied."""

    root = tmp_path / "cache"
    synthetic_cache(root, symbols=SYMBOLS, dates=DATES, seed=5)
    membership = pd.DataFrame(
        {
            "dt": [DATES[0]] * len(SYMBOLS),
            "symbol": list(SYMBOLS),
            "value": [1.0] * len(SYMBOLS),
        }
    )
    membership.to_parquet(root / MEMBERSHIP_DAILY_FILE, index=False)
    intervals = pd.DataFrame(
        {
            "symbol": list(SYMBOLS),
            "beg_date": [DATES[0]] * len(SYMBOLS),
            "end_date": [DATES[-1]] * len(SYMBOLS),
            "index_code": ["000985.XSHG"] * len(SYMBOLS),
        }
    )
    intervals.to_parquet(root / MEMBERSHIP_INTERVALS_FILE, index=False)

    described = describe_universe(root)

    assert described["symbol_count"] == len(SYMBOLS)
    assert described["membership"]["daily_present"] is True
    assert described["membership"]["daily_rows"] == len(SYMBOLS)
    assert described["membership"]["intervals_present"] is True
    assert described["membership"]["applied_as_filter"] is False
    assert described["universe_rule"]


def test_a_cache_without_membership_files_says_so(tmp_path: Path) -> None:
    """An absent membership file is reported as absent, not as an empty one."""

    root = tmp_path / "cache"
    synthetic_cache(root, symbols=SYMBOLS, dates=DATES, seed=5)

    described = describe_universe(root)

    assert described["membership"]["daily_present"] is False
    assert described["membership"]["daily_rows"] is None
    assert described["membership"]["applied_as_filter"] is False


def test_the_cache_reader_reads_the_cache_it_is_pointed_at(tmp_path: Path) -> None:
    """The reader takes a directory, so an explicit historical cache still works."""

    root = tmp_path / "legacy_cache"
    synthetic_cache(root, symbols=SYMBOLS, dates=DATES, seed=5)
    cache = SearchDataCache(root)

    assert cache.symbols == SYMBOLS
    assert cache.close_wide().shape == (len(DATES), len(SYMBOLS))
