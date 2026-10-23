"""Search-mode entry point: the MCTS joint search as a selectable main path.

The existing strategy loop (``rdagent.app.gf_rd_loop.strategy``) runs the
double-timescale epoch collaboration.  This module runs the single joint action
tree instead, and it is deliberately a sibling command rather than a flag on the
existing one: the two loops share no state, so folding them into one entry point
would mean a dispatcher whose branches have nothing in common.

One command, end to end::

    python -m rdagent.app.gf_rd_loop.search --credits 72 --refresh-data

The default budget is 72 (the plan's default and formal-run setting); a smoke
run passes ``--credits 20`` explicitly.  ``--eval-start``/``--eval-end`` set the
one window both the factor evaluation and the backtest are scored on.

The old collaboration layer is untouched and remains available as the control
path; nothing here imports or modifies it.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import typer

from rdagent.scenarios.gf_quant.strategy.search.actions import DEFAULT_RUN_SEED
from rdagent.scenarios.gf_quant.strategy.search.budget import DEFAULT_TOTAL_CREDITS
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    DEFAULT_SYMBOL_COUNT,
    DEFAULT_YEARS,
    SearchDataCache,
    update_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_eval import (
    EVALUATION_WINDOW_END,
    EVALUATION_WINDOW_START,
)
from rdagent.scenarios.gf_quant.strategy.search.isolation import (
    SearchPaths,
    isolated_paths,
    production_paths,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import best_configuration, run_search


def _emit(title: str, payload: Any) -> None:
    typer.echo(f"\n=== {title} ===")
    if isinstance(payload, str):
        typer.echo(payload)
        return
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _runner_accepts_widen_cap() -> bool:
    """Does this build's ``run_search`` take a ``widen_cap`` argument?

    The engine's widen arm is one argument away from the command line, but the
    assembly function that constructs the engine lives in :mod:`runner`, and this
    command can only pass what that signature accepts.  Reading the signature is
    how the flag can be offered honestly: at its default (0) nothing is forwarded
    and the command behaves exactly as it did before, and a non-zero request that
    cannot reach the engine is refused rather than quietly running the default arm
    under the AB arm's name.
    """

    return "widen_cap" in inspect.signature(run_search).parameters


def main(
    credits: int = typer.Option(
        DEFAULT_TOTAL_CREDITS, min=1, help="Total search budget in credits for this run."
    ),
    data_root: str = typer.Option(
        "production",
        help="Where the run writes: 'production' or 'test'.  Test roots are isolated "
        "under git_ignore_folder/gf_quant/search_test and never touch production paths.",
    ),
    run_name: str = typer.Option("run", help="Subdirectory name under the chosen root."),
    cache_root: Path | None = typer.Option(None, help="Override the cache directory."),
    refresh_data: bool = typer.Option(False, help="Pull fresh panels from rqdatac (2 API calls)."),
    no_pull: bool = typer.Option(
        False, help="Refuse to pull when the cache is absent instead of pulling it."
    ),
    symbols: int = typer.Option(DEFAULT_SYMBOL_COUNT, min=10, help="Index members to cache."),
    years: int = typer.Option(DEFAULT_YEARS, min=1, help="Years of daily history to cache."),
    rebalance_frequency: str = typer.Option(
        "monthly", help="Rebalance schedule: daily, weekly, monthly or quarterly."
    ),
    fresh_tree: bool = typer.Option(False, help="Ignore an existing sidecar and start a new tree."),
    widen_cap: int = typer.Option(
        0,
        min=0,
        help=(
            "Extra proposal batches an internal node may be asked for, per node.  0 keeps "
            "the plan's default rule (only a leaf expands, plan 5.2); 1 is the M6 "
            "comparison arm -- pure leaf expansion against one more batch at the same "
            "budget and seed."
        ),
    ),
    checkpoint_every: int = typer.Option(
        5,
        help=(
            "Write the tree to the sidecar every N credits, so an interrupted run can "
            "be continued with the same command.  The checkpoint never advances "
            "'runs completed'; only a finished run does.  0 or a negative number "
            "turns it off, leaving the single write at the end."
        ),
    ),
    no_proposals: bool = typer.Option(False, help="Registry-only action space, no LLM proposal rounds."),
    agent_chain: bool = typer.Option(
        True,
        "--agent-chain/--no-agent-chain",
        help=(
            "Build and call the four-agent root chain (intuition, novelty, factor, "
            "critique).  --no-agent-chain falls back to declared factor sets, so a "
            "mechanical run spends no model calls.  Plan 6.6: a run without an LLM may "
            "check the accounting and the scoring, and is not evidence about a proposal."
        ),
    ),
    seed: int = typer.Option(
        DEFAULT_RUN_SEED,
        help="Seed for the factor pool draw and the expansion draw.  One seed governs "
        "both, so a run continued from the same sidecar with the same seed takes the "
        "same route and a defect stays reproducible.",
    ),
    report: Path | None = typer.Option(None, help="Write a JSON run report to this path."),
    eval_start: str = typer.Option(
        EVALUATION_WINDOW_START,
        help=(
            "First day of the one window both halves are scored on.  The factor "
            "evaluation and the strategy backtest use the same period, so a factor "
            "verdict and a strategy verdict describe one stretch of time."
        ),
    ),
    eval_end: str = typer.Option(
        EVALUATION_WINDOW_END,
        help="Last day of the evaluation window (inclusive).",
    ),
    no_journal: bool = typer.Option(
        False,
        help=(
            "Do not write the event journal beside the tree.  The tree itself is "
            "unaffected; what is lost is the record of which actions each node was "
            "offered and how each branch scored, so the viewer shows the tree but "
            "cannot replay the run."
        ),
    ),
    viewer_port: int = typer.Option(
        8848,
        min=0,
        help="Port named in the viewer hint printed at startup.  0 prints no hint.",
    ),
) -> None:
    """Run one MCTS joint search to budget exhaustion."""

    if data_root not in ("production", "test"):
        raise typer.BadParameter("data_root must be 'production' or 'test'")
    if widen_cap and not _runner_accepts_widen_cap():
        raise typer.BadParameter(
            "this build's run_search does not accept widen_cap yet, so --widen-cap "
            "cannot reach the engine; running the default arm instead would report "
            "an AB result for a run that never used the second arm"
        )
    paths: SearchPaths = (
        production_paths() if data_root == "production" else isolated_paths(run_name)
    )
    paths = SearchPaths(
        root=paths.root,
        cache=cache_root or paths.cache,
        sidecar=paths.sidecar,
        work=paths.work,
        log=paths.log,
    ).create()

    if refresh_data:
        manifest = update_cache(
            paths.cache, symbol_count=symbols, years=years, force=True
        )
        _emit("cache (pulled)", manifest.as_payload())
    elif not (paths.cache / "manifest.json").exists():
        # An isolated root starts empty, and the acceptance gate's observation and
        # annual-year requirements are properties of the window rather than of the
        # factor, so a run without a cache in place would fail every proposal for a
        # reason the caller cannot see.  Pulling here keeps the command
        # self-contained; ``--no-pull`` is the explicit refusal.
        if no_pull:
            raise typer.BadParameter(
                f"no cache at {paths.cache} and --no-pull was given; "
                f"run with --refresh-data or point --cache-root at an existing cache"
            )
        manifest = update_cache(paths.cache, symbol_count=symbols, years=years, force=False)
        _emit("cache (pulled, none found)", manifest.as_payload())
    cache = SearchDataCache(paths.cache)

    if viewer_port:
        # Printed before the run starts, because the point is to have the page
        # already open when the first node appears.  It names the port only:
        # which run is shown is chosen in the page's picker, because the id the
        # viewer uses is relative to the root it was started on and the two
        # commands need not have been started on the same root.
        typer.echo(
            f"\nwatch it live:  python -m rdagent.app.gf_rd_loop.viewer --port {viewer_port}"
            f"\nthen open      http://127.0.0.1:{viewer_port}/  and pick this run"
        )

    run = run_search(
        cache=cache,
        sidecar_dir=paths.sidecar,
        total_credits=credits,
        evaluation_start=eval_start,
        evaluation_end=eval_end,
        rebalance_frequency=rebalance_frequency,
        continue_existing=not fresh_tree,
        checkpoint_every=checkpoint_every,
        auto_wire_proposals=not no_proposals,
        # The one switch that keeps a mechanical run off the model.  ``--no-proposals``
        # only drops the factor-proposal wiring; ``agent_chain`` is separate and
        # defaults on, so without this flag a "mechanical" run still resolves a
        # backend and calls four agents.
        agent_chain=agent_chain,
        work_dir=paths.work,
        seed=seed,
        journal_enabled=not no_journal,
        # Forwarded only when asked for: the default arm's call is byte-for-byte
        # the one this command made before the flag existed, which is what keeps
        # the AB's control side comparable to the runs already on disk.
        **({} if widen_cap == 0 else {"widen_cap": widen_cap}),
    )
    best = best_configuration(run)
    summary = {
        "run_id": run.run_id,
        "seed": seed,
        "paths": paths.as_payload(),
        "credits": run.result.ledger.as_payload(),
        "nodes": len(run.result.nodes),
        "sidecar_bytes": run.sidecar.stat().st_size if run.sidecar.exists() else 0,
        "journal": str(run.journal_path) if run.journal_path is not None else None,
        "stopped": run.stopped,
        "exit_reason": run.exit_reason,
        "credits_unspent": run.credits_unspent,
        "evaluation_window": {
            "requested_start": run.evaluation_start,
            "requested_end": run.evaluation_end,
            "effective_start": run.effective_evaluation_start,
            "effective_end": run.effective_evaluation_end,
            "truncated": run.window_truncated,
        },
        "llm_proposal_rounds": run.llm_proposal_rounds,
        "strategy_proposal_rounds": run.strategy_proposal_rounds,
        "factors_accepted": list(run.factors_accepted),
        "factors_evaluated": run.factor_candidates_evaluated,
        "cache_hits": run.result.cache_hits,
        "best": best,
        "notes": list(run.warnings),
        "proposal_notes": list(run.proposal_notes),
        "strategy_operator_usage": dict(run.result.operator_usage),
        "factor_operator_usage": dict(run.factor_operator_usage),
    }
    _emit("budget", summary["credits"])
    _emit("proposal activity", {
        "llm_proposal_rounds": summary["llm_proposal_rounds"],
        "strategy_proposal_rounds": summary["strategy_proposal_rounds"],
        "factors_accepted": summary["factors_accepted"],
        "factors_evaluated": summary["factors_evaluated"],
        "proposal_notes": summary["proposal_notes"],
    })
    _emit("best configuration", best)
    _emit("operator usage", {
        "strategy": summary["strategy_operator_usage"],
        "factor": summary["factor_operator_usage"],
    })
    _emit("run summary", {
        key: summary[key]
        for key in (
            "run_id",
            "paths",
            "nodes",
            "sidecar_bytes",
            "cache_hits",
            "stopped",
            "exit_reason",
            "credits_unspent",
            "evaluation_window",
            "journal",
            "notes",
        )
    })
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        _emit("report", str(report))


if __name__ == "__main__":
    typer.run(main)
