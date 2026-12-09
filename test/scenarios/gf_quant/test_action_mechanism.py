"""The run-level seed, and the retirement of the action mechanism.

This file used to test the pre-M1 action space: the factor-pool draw, the
remove-factor and strategy-placeholder actions, and the seeded ``random.choices``
draw that chose which untaken action an expansion took.  M1 replaces that whole
mechanism with a :class:`~rdagent.scenarios.gf_quant.strategy.search.engine.ProposalSource`
whose expansions are exhaustive and whose priors are ``1/k`` by construction, so
those tests exercised code the new loop cannot reach (plan 二.2: "动作选择不是
PUCT ... 先验恒为 1" is the defect being removed).  They are deleted rather than
kept passing against a path nothing calls.

What remains is the wiring contract they also covered: the ``--seed`` option
reaches every construction point that consumes it, and the command line's default
budget and evaluation window reach the run.

The pre-M1 factor-pool and placeholder behaviour is still covered where it still
lives -- ``ActionGenerator`` is kept in ``actions.py`` for old callers, and
``test_strategy_mcts_chain.py`` still asserts that a proposal must pass the RankIC
chain before it becomes anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from rdagent.scenarios.gf_quant.strategy.search.actions import DEFAULT_RUN_SEED
from rdagent.scenarios.gf_quant.strategy.search.budget import DEFAULT_TOTAL_CREDITS
from rdagent.scenarios.gf_quant.strategy.search.engine import SearchEngine


# --------------------------------------------------------------------------- #
# The seed as a run-level knob.
# --------------------------------------------------------------------------- #
#
# One seed governs the run, and a caller changes it from the command line.  The
# risk this section guards is not "the option is spelled wrong" but "the option
# is accepted and dropped": the run then takes the default route while the
# command line says otherwise, and every later reading of the tree is attributed
# to the wrong seed.


def test_the_command_line_seed_reaches_every_construction_point(monkeypatch, tmp_path: Path) -> None:
    """Drive the real command and read the seed at the places that consume it.

    The command runs through the real ``run_search``, so the two construction
    points inside it are the live ones; spies read the keyword each receives.
    Three things are named on the command line.  ``--cache-root`` points the
    run at the synthetic cache: left alone, the command reads the default
    cache, which is the whole universe rather than this fixture.
    ``--no-agent-chain`` keeps the model out of a test that is about a number,
    and ``--no-proposals`` drops the factor wiring on top of that.  The
    evaluation window is given explicitly as well, because a command that
    names none asks for the cache's own span, and the run would then report no
    truncation at all -- the request this test checks is the wider one.
    The engine's own loop is stubbed, because one evaluation against a
    synthetic panel is a forty-second backtest that says nothing about
    whether a keyword travelled -- the loop's behaviour has its own tests, and
    this one is about the wiring that feeds it.
    """

    from typer.testing import CliRunner

    from rdagent.app.gf_rd_loop import search as search_cli
    from rdagent.scenarios.gf_quant.strategy.search import engine as engine_module
    from rdagent.scenarios.gf_quant.strategy.search import runner as runner_module
    from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
    from rdagent.scenarios.gf_quant.strategy.search.isolation import SearchPaths

    cache_root = tmp_path / "cache"
    synthetic_cache(
        cache_root,
        symbols=tuple(f"S{index:03d}.XSHE" for index in range(12)),
        dates=pd.bdate_range("2022-01-03", "2023-12-29"),
        seed=23,
    )
    # The command resolves an isolated root from --data-root and --run-name; both
    # are replaced so the run lands under tmp_path instead of the ignore folder.
    # The cache is named on the command line too: a command that is not told
    # which cache to read reads the default one, and that is the whole
    # universe rather than the fixture this test builds.
    monkeypatch.setattr(
        search_cli,
        "isolated_paths",
        lambda _name: SearchPaths(
            root=tmp_path,
            cache=cache_root,
            sidecar=tmp_path / "sidecar",
            work=tmp_path / "work",
            log=tmp_path / "log",
        ),
    )

    real_engine = SearchEngine
    seen: dict[str, object] = {}

    def engine(**kwargs):
        seen["engine"] = kwargs.get("seed")
        seen["credits"] = kwargs.get("total_credits")
        return real_engine(**kwargs)

    def stub_run(self, root, *, max_nodes=200):
        self.seed_root(root)
        return engine_module.SearchRunResult(
            best=None,
            best_candidate=None,
            nodes=list(self.nodes.values()),
            ledger=self.ledger,
        )

    monkeypatch.setattr(runner_module, "SearchEngine", engine)
    monkeypatch.setattr(engine_module.SearchEngine, "run", stub_run)

    app = typer.Typer()
    app.command()(search_cli.main)
    report = tmp_path / "report.json"
    result = CliRunner().invoke(
        app,
        [
            "--data-root", "test",
            "--run-name", "seed-probe",
            "--credits", "1",
            "--cache-root", str(cache_root),
            "--eval-start", "2020-01-01",
            "--eval-end", "2024-12-31",
            "--no-proposals",
            "--no-agent-chain",
            "--seed", "7",
            "--report", str(report),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["engine"] == 7
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["seed"] == 7
    # The default budget and the run's window reach the report, so a reading of
    # the run can be attributed to the period it was scored on.
    assert payload["credits"]["total"] == 1
    window = payload["evaluation_window"]
    assert window["requested_start"] == "2020-01-01"
    assert window["requested_end"] == "2024-12-31"
    # The synthetic cache here only reaches 2023-12, so the effective window is
    # shorter than the request and is reported -- not silently replaced by it.
    assert window["effective_start"] == "2022-01-03"
    assert window["effective_end"] == "2023-12-29"
    assert window["truncated"] is True
    assert DEFAULT_TOTAL_CREDITS == 72
    assert DEFAULT_RUN_SEED == 42
