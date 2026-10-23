"""The widen arm is reachable from ``run_search``, and its default is off.

Plan 5.2 schedules an AB: the default rule (only a leaf expands) against one
extra batch at an internal node, same budget and same seed.  The engine has had
``widen_cap`` since the widen milestone; what is pinned here is the assembly,
because a knob the command line accepts and the runner drops would report an AB
result for a run that never used the second arm.

The engine is captured rather than inferred: the run itself cannot show the
default arm from the widening arm with three credits, and a test that asserted
"a second batch happened" would be asserting the engine's arithmetic a second
time instead of the one line this file exists to guard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.search import runner as runner_module
from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.report import report_json_path

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(8))
DATES = pd.bdate_range("2021-01-04", "2022-12-30")
WINDOW = ("2021-01-04", "2022-12-30")


def _engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Run one search; return every engine it built and the report it wrote."""

    created: list[Any] = []
    real = runner_module.SearchEngine

    def _factory(**kwargs: Any) -> Any:
        engine = real(**kwargs)
        created.append(engine)
        return engine

    monkeypatch.setattr(runner_module, "SearchEngine", _factory)
    cache = synthetic_cache(tmp_path / "cache", symbols=SYMBOLS, dates=DATES, seed=11)
    runner_module.run_search(
        cache=cache,
        sidecar_dir=tmp_path / "run",
        total_credits=3,
        evaluation_start=WINDOW[0],
        evaluation_end=WINDOW[1],
        continue_existing=False,
        auto_wire_proposals=False,
        agent_chain=False,
        **overrides,
    )
    report = json.loads(report_json_path(tmp_path / "run").read_text(encoding="utf-8"))
    return created, report


def test_the_default_run_builds_the_engine_with_the_second_arm_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, report = _engines(tmp_path, monkeypatch)

    assert len(engines) == 1, "one run assembles one engine"
    assert engines[0].widen_cap == 0, "the default arm is the plan's leaf-only rule"
    assert report["arm"]["widen_cap"] == 0, "the report names the arm the engine actually ran"


def test_a_requested_widen_cap_reaches_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, report = _engines(tmp_path, monkeypatch, widen_cap=1)

    assert engines[0].widen_cap == 1
    assert report["arm"]["widen_cap"] == 1
    # The counts come from this run's journal, which the default settings write.
    assert report["arm"]["widen_decisions"] is not None
    assert report["arm"]["widen_refusals"] is not None
