"""The command line's own knobs: the exploration strength, and what is gone.

The widening arm is retired, and its option goes with it.  A flag the runner
ignores would report an AB result for a run that never used the second arm,
which is the failure the arm's own test existed to catch.

What is left is the exploration strength: the one number that says how far the
walk looks beyond the branch it already likes.  It travels the short way --
the command hands it to the runner, the runner hands it to the engine -- and
its default is the engine's own constant rather than a number written down
twice.

What is pinned here:

* the option is offered under both of its names, and the retired one is not
  offered at all;
* the value reaches the engine unchanged, and a value that could not be scored
  on is refused before a run starts.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from rdagent.scenarios.gf_quant.strategy.search import runner as runner_module
from rdagent.scenarios.gf_quant.strategy.search.data_cache import synthetic_cache
from rdagent.scenarios.gf_quant.strategy.search.engine import DEFAULT_C_PUCT

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(8))
DATES = pd.bdate_range("2021-01-04", "2022-12-30")
WINDOW = ("2021-01-04", "2022-12-30")


class _Stop(Exception):
    """Raised by the recorder so the command stops where the search would start."""


def _app() -> typer.Typer:
    """The command as a typer application, the way the module runs it."""

    from rdagent.app.gf_rd_loop.search import main

    app = typer.Typer()
    app.command()(main)
    return app


def _option_names() -> set[str]:
    """Every option name the command answers to.

    Read off the command itself rather than off its help text: the help is
    rendered in a fixed width and a long name comes back with an ellipsis in
    it, which is a fact about the terminal and not about the option.
    """

    command = typer.main.get_command(_app())
    return {opt for param in command.params for opt in getattr(param, "opts", ())}


def _printed(result: Any) -> str:
    """Everything the command printed, wherever it printed it."""

    parts = [result.output or ""]
    try:
        parts.append(result.stderr or "")
    except (ValueError, AttributeError):
        pass
    return "".join(parts)


def _invoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> tuple[Any, dict[str, Any]]:
    """Run the command with the search stubbed out; return what it was asked for."""

    from rdagent.app.gf_rd_loop import search as cli

    captured: dict[str, Any] = {}

    def recorder(**kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _Stop()

    monkeypatch.setattr(cli, "run_search", recorder)
    class _Cache:
        """The little of the cache the command reads before the search starts."""

        def trading_window(self) -> tuple[str, str]:
            return ("2021-01-04", "2022-12-30")

    monkeypatch.setattr(cli, "SearchDataCache", lambda root: _Cache())
    monkeypatch.setattr(
        cli,
        "isolated_paths",
        lambda name: cli.SearchPaths(
            root=tmp_path,
            cache=tmp_path / "cache",
            sidecar=tmp_path / "sidecar",
            work=tmp_path / "work",
            log=tmp_path / "log",
        ),
    )
    result = CliRunner().invoke(_app(), argv)
    return result, captured


def _engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: Any,
) -> list[Any]:
    """Run one search; return every engine it built."""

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
    return created


# ---- what the command offers ------------------------------------------------


def test_the_command_offers_the_exploration_strength_under_both_names() -> None:
    """Two names for one option: the readable one and the engine's own."""

    names = _option_names()
    assert "--exploration-strength" in names, names
    assert "--c-puct" in names, names


def test_the_command_no_longer_offers_the_widening_arm() -> None:
    """The retired arm's option is refused, not ignored."""

    assert "--widen-cap" not in _option_names()
    result = CliRunner().invoke(_app(), ["--widen-cap", "1"])
    assert result.exit_code != 0, "the retired option was accepted"
    assert "No such option" in _printed(result), _printed(result)


def test_the_runner_no_longer_takes_a_widening_cap() -> None:
    """The runner's own surface: the arm's argument is gone with the arm."""

    assert "widen_cap" not in inspect.signature(runner_module.run_search).parameters


# ---- where the number ends up ------------------------------------------------


def test_the_default_exploration_strength_is_the_engine_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One number in the codebase, not one here and one in the engine."""

    engines = _engines(tmp_path, monkeypatch)
    assert len(engines) == 1, "one run assembles one engine"
    assert engines[0].c_puct == DEFAULT_C_PUCT


def test_a_requested_exploration_strength_reaches_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner forwards the strength as it was given."""

    engines = _engines(tmp_path, monkeypatch, c_puct=0.37)
    assert engines[0].c_puct == 0.37


def test_the_command_hands_the_exploration_strength_to_the_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The command's own name for it reaches the runner."""

    result, captured = _invoke(
        monkeypatch, tmp_path, ["--data-root", "test", "--exploration-strength", "0.37"]
    )
    assert isinstance(result.exception, _Stop), _printed(result)
    assert captured["c_puct"] == 0.37


def test_the_short_alias_reaches_the_runner_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Both names are the same option, so both reach the same place."""

    result, captured = _invoke(
        monkeypatch, tmp_path, ["--data-root", "test", "--c-puct", "0.41"]
    )
    assert isinstance(result.exception, _Stop), _printed(result)
    assert captured["c_puct"] == 0.41


def test_the_command_writes_the_tree_after_every_evaluation_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default cadence reaches the runner as one, not as a stride."""

    result, captured = _invoke(monkeypatch, tmp_path, ["--data-root", "test"])
    assert isinstance(result.exception, _Stop), _printed(result)
    assert captured["checkpoint_every"] == 1


# ---- the window the command asks for -----------------------------------------


def _invoke_with_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> dict[str, Any]:
    """Run the command against a real cache and capture what it asked for."""

    from rdagent.app.gf_rd_loop import search as cli

    captured: dict[str, Any] = {}

    def recorder(**kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _Stop()

    cache_root = tmp_path / "cache"
    synthetic_cache(cache_root, symbols=SYMBOLS, dates=DATES, seed=3)
    monkeypatch.setattr(cli, "run_search", recorder)
    monkeypatch.setattr(
        cli,
        "isolated_paths",
        lambda name: cli.SearchPaths(
            root=tmp_path,
            cache=cache_root,
            sidecar=tmp_path / "sidecar",
            work=tmp_path / "work",
            log=tmp_path / "log",
        ),
    )
    result = CliRunner().invoke(_app(), ["--data-root", "test", "--cache-root", str(cache_root), *argv])
    assert isinstance(result.exception, _Stop), _printed(result)
    return captured


def test_the_command_asks_for_the_cache_own_window_when_none_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default window is the cache's own span.

    A window wider than the cache makes every run report a truncated effective
    window, which reads as a data problem when it is only the request that was
    wide.  Asking for the cache's own trading days is what keeps a default run
    from saying that.
    """

    captured = _invoke_with_cache(monkeypatch, tmp_path, [])
    assert captured["evaluation_start"] == "2021-01-04"
    assert captured["evaluation_end"] == "2022-12-30"


def test_a_requested_window_is_passed_through_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A window the caller named is the window the run scores on."""

    captured = _invoke_with_cache(
        monkeypatch, tmp_path, ["--eval-start", "2021-06-01", "--eval-end", "2022-06-30"]
    )
    assert captured["evaluation_start"] == "2021-06-01"
    assert captured["evaluation_end"] == "2022-06-30"


# ---- values that could not be scored on --------------------------------------


def test_a_negative_exploration_strength_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The command says no before it asks for a run."""

    result, captured = _invoke(
        monkeypatch, tmp_path, ["--data-root", "test", "--exploration-strength=-1"]
    )
    assert result.exit_code != 0, "a negative strength was accepted"
    assert "finite" in _printed(result), _printed(result)
    assert captured == {}, "the command asked for a run it had already refused"


def test_the_runner_refuses_an_exploration_strength_it_cannot_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine has no check of its own, so the runner makes one."""

    with pytest.raises(ValueError, match="finite"):
        _engines(tmp_path, monkeypatch, c_puct=-1.0)
