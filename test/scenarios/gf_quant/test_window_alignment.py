"""One window for both halves, and warm-up before the slice (M1, 窗口对齐).

Two facts are asserted, and they are the two that were wrong before M1:

* **The factor evaluation and the backtest describe one period.**  ``run_search``
  resolves the run's window against the cache once and hands the same pair to
  both; a node's ``own_q`` and the factor verdict behind it are statements about
  the same dates.
* **Warm-up happens before the slice.**  A 60-day factor is computed from the
  *full* cached close series and only its rows are cut to the window.  Slicing
  first would leave the factor empty for its warm-up and make the start of every
  window look like a dead period.

The default window is 2020-01-01 .. 2024-12-31, and a cache that cannot serve
all of it yields the intersection -- recorded as the *effective* window, in the
sidecar and on the run, rather than silently replaced by the request.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.evaluator import LocalBacktestEvaluator
from rdagent.scenarios.gf_quant.strategy.search.factor_eval import (
    DEFAULT_EVALUATION_WINDOW,
    EVALUATION_WINDOW_END,
    EVALUATION_WINDOW_START,
    effective_window,
    settings_for_cache,
    window_for_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import declared_factor_panels, run_search

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))
# A cache spanning the whole M1 window, so the default is served in full.
FULL_DATES = pd.bdate_range("2019-06-03", "2025-06-30")


@pytest.fixture(scope="module")
def full_cache(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("window_cache")
    return synthetic_cache(root, symbols=SYMBOLS, dates=FULL_DATES, seed=17)


def test_the_default_window_is_the_plans_period() -> None:
    assert EVALUATION_WINDOW_START == "2020-01-01"
    assert EVALUATION_WINDOW_END == "2024-12-31"
    assert DEFAULT_EVALUATION_WINDOW == ("2020-01-01", "2024-12-31")


def test_a_covered_window_is_served_in_full(full_cache) -> None:
    assert effective_window(full_cache, DEFAULT_EVALUATION_WINDOW) == ("2020-01-01", "2024-12-31")


def test_both_halves_receive_the_same_window(full_cache) -> None:
    """The factor settings and the backtest evaluator agree to the day."""

    start, end = DEFAULT_EVALUATION_WINDOW
    settings = settings_for_cache(full_cache, window=(start, end))
    evaluator = LocalBacktestEvaluator(cache=full_cache, evaluation_start=start, evaluation_end=end)

    assert settings.start == "2020-01-01"
    assert settings.end == "2024-12-31"
    scored_start, scored_end = evaluator.window_dates()
    # The backtest drops the first return of the window (there is none for the
    # first date), so it starts on the second cached trading day.  What matters
    # is that the two describe the same period rather than two periods.
    assert scored_start >= settings.start
    assert scored_end <= settings.end
    assert scored_end >= "2024-12-20"


def test_warm_up_is_computed_before_the_slice(full_cache) -> None:
    """A 60-day factor has a value on the window's first decision dates."""

    evaluator = LocalBacktestEvaluator(
        cache=full_cache, evaluation_start="2020-01-01", evaluation_end="2024-12-31"
    )
    # The builder is handed the full close series, not the sliced returns.
    assert len(evaluator.full_close) > len(evaluator.returns) + 100

    panels = evaluator.build_panels(declared_factor_panels)
    mom_60 = panels["mom_60"]
    first_decision = evaluator.rebalance_dates[0]
    # The first decision date of the window already carries a value: the window
    # it needed lives before the slice.
    assert mom_60.loc[first_decision].notna().any(), "the 60-day factor is empty on day one"
    # And the warm-up itself was real: the window's first day is not the panel's
    # first valid day.
    valid_days = mom_60.dropna(how="all").index
    assert valid_days[0] < pd.Timestamp("2020-01-01")


def test_slicing_first_would_lose_the_warm_up(full_cache) -> None:
    """The control case: computing on sliced returns leaves the head empty.

    This is the defect the order exists to prevent, asserted directly so that a
    future refactor which slices first fails here rather than in a run whose
    first quarter mysteriously underperforms.
    """

    slicer = LocalBacktestEvaluator(
        cache=full_cache, evaluation_start="2020-01-01", evaluation_end="2024-12-31"
    )
    sliced_returns = slicer.returns
    amount = (1.0 + sliced_returns).cumprod()
    sliced_mom_60 = amount.pct_change(60)
    first_decision = slicer.rebalance_dates[0]
    assert sliced_mom_60.loc[first_decision].isna().all()

    correct = slicer.build_panels(declared_factor_panels)["mom_60"]
    assert correct.loc[first_decision].notna().any()


def test_a_short_cache_reports_the_intersection_not_the_request(tmp_path: Path) -> None:
    """``run_search`` scores what it can and says so in the notes, the sidecar and the run."""

    cache = synthetic_cache(
        tmp_path / "short_cache",
        symbols=SYMBOLS,
        dates=pd.bdate_range("2021-03-01", "2023-06-30"),
        seed=5,
    )
    directory = tmp_path / "run"
    directory.mkdir()
    run = run_search(
        cache=cache,
        sidecar_dir=directory,
        total_credits=3,
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=False,
        journal_enabled=False,
    )

    assert (run.evaluation_start, run.evaluation_end) == ("2020-01-01", "2024-12-31")
    assert run.effective_evaluation_start == "2021-03-01"
    assert run.effective_evaluation_end == "2023-06-30"
    assert run.window_truncated is True
    # The note names the request *and* the window the numbers describe, so a
    # reader of the run log cannot mistake one for the other.
    assert any(
        "2020-01-01" in note and "2021-03-01" in note and "2023-06-30" in note for note in run.warnings
    )

    payload = json.loads((directory / "mcts_tree.json").read_text(encoding="utf-8"))
    evaluation = payload["evaluation"]
    assert evaluation["start"] == "2020-01-01"
    assert evaluation["effective_start"] == "2021-03-01"
    assert evaluation["effective_end"] == "2023-06-30"
    assert evaluation["truncated"] is True


def test_no_overlap_with_the_cache_is_an_error_not_an_empty_run(tmp_path: Path) -> None:
    cache = synthetic_cache(
        tmp_path / "old_cache",
        symbols=SYMBOLS,
        dates=pd.bdate_range("2010-01-04", "2011-12-30"),
        seed=5,
    )
    directory = tmp_path / "run"
    directory.mkdir()
    with pytest.raises(ValueError, match="no overlap"):
        run_search(
            cache=cache,
            sidecar_dir=directory,
            total_credits=3,
            continue_existing=False,
            auto_wire_proposals=False,
            agent_chain=False,
            journal_enabled=False,
        )


def test_window_for_cache_still_names_the_cached_dates_it_can_serve(full_cache) -> None:
    dates = window_for_cache(full_cache, *DEFAULT_EVALUATION_WINDOW)
    assert dates[0] >= pd.Timestamp("2020-01-01")
    assert dates[-1] <= pd.Timestamp("2024-12-31")
