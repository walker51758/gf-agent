"""Search-mode entry point: the MCTS joint search as a selectable main path.

The existing strategy loop (``rdagent.app.gf_rd_loop.strategy``) runs the
double-timescale epoch collaboration.  This module runs the single joint action
tree instead, and it is deliberately a sibling command rather than a flag on the
existing one: the two loops share no state, so folding them into one entry point
would mean a dispatcher whose branches have nothing in common.

One command, end to end::

    python -m rdagent.app.gf_rd_loop.search --credits 72

The default budget is 72 (the plan's default and formal-run setting); a smoke
run passes ``--credits 20`` explicitly.  ``--eval-start``/``--eval-end`` set the
one window both the factor evaluation and the backtest are scored on.
``--exploration-strength`` (also spelled ``--c-puct``) sets how far the walk
looks beyond the branch that already looks best.

The old collaboration layer is untouched and remains available as the control
path; nothing here imports or modifies it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import typer

from rdagent.scenarios.gf_quant.strategy.search.actions import DEFAULT_RUN_SEED
from rdagent.scenarios.gf_quant.strategy.search.budget import DEFAULT_TOTAL_CREDITS
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    SearchDataCache,
    default_cache_root,
    describe_universe,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import DEFAULT_C_PUCT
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
    cache_root: Path | None = typer.Option(
        None,
        help=(
            "Cache directory to read.  The default is the full-index cache under "
            "git_ignore_folder/gf_quant, which holds every name that was an index "
            "member on at least one day of the window.  Point it at the older "
            "60-name cache to re-read a historical run."
        ),
    ),
    rebalance_frequency: str = typer.Option(
        "monthly", help="Rebalance schedule: daily, weekly, monthly or quarterly."
    ),
    fresh_tree: bool = typer.Option(False, help="Ignore an existing sidecar and start a new tree."),
    exploration_strength: float = typer.Option(
        DEFAULT_C_PUCT,
        "--exploration-strength",
        "--c-puct",
        help=(
            "Exploration strength: how much the walk prefers an untried branch over "
            "the one that already looks best.  A larger value sends it further "
            "afield, a smaller one digs into what it has.  0 is pure exploitation."
        ),
    ),
    checkpoint_every: int = typer.Option(
        1,
        help=(
            "Write the tree to the sidecar while the run goes, so an interrupted run "
            "can be continued with the same command.  1 (the default) writes after "
            "every completed evaluation, including the ones that hit the cache and "
            "spent no credit.  A number above 1 writes on every Nth booked credit "
            "instead, which is a coarser record: an evaluation that cost nothing "
            "moves the run no further along that stride.  The checkpoint never "
            "advances 'runs completed'; only a finished run does.  0 or a negative "
            "number turns it off, leaving the single write at the end."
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
    eval_start: str | None = typer.Option(
        None,
        help=(
            "First day of the one window both halves are scored on.  Left alone, "
            "the window is the cache's own first trading day, so the run is not "
            "reported as truncated.  The factor evaluation and the strategy "
            "backtest use the same period, so a factor verdict and a strategy "
            "verdict describe one stretch of time."
        ),
    ),
    eval_end: str | None = typer.Option(
        None,
        help="Last day of the evaluation window (inclusive).  Left alone, it is the cache's own last trading day.",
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
    if not math.isfinite(exploration_strength) or exploration_strength < 0:
        raise typer.BadParameter(
            "the exploration strength must be a finite number of zero or more"
        )
    paths: SearchPaths = (
        production_paths() if data_root == "production" else isolated_paths(run_name)
    )
    paths = SearchPaths(
        root=paths.root,
        cache=cache_root or default_cache_root(),
        sidecar=paths.sidecar,
        work=paths.work,
        log=paths.log,
    ).create()

    # The cache is read, never built.  A run that cannot find one says so and
    # stops, instead of pulling a small cache of its own and quietly scoring the
    # whole search against a slice of the universe.
    if not (paths.cache / "manifest.json").exists():
        raise typer.BadParameter(
            f"no search cache at {paths.cache}.  The default is the full-index cache "
            f"under git_ignore_folder/gf_quant; build it with "
            f"scripts/build_csi_all_share_cache.py, or point --cache-root at a cache "
            f"that is already on disk."
        )
    cache = SearchDataCache(paths.cache)
    universe = describe_universe(paths.cache)
    # The window a run asks for when it names none is the cache's own span.
    # Asking for a wider period than the cache holds makes every run report a
    # truncated effective window, which reads as a data problem when it is only
    # the request that was wide.
    cached_start, cached_end = cache.trading_window()
    requested_start = eval_start or cached_start
    requested_end = eval_end or cached_end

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
        evaluation_start=requested_start,
        evaluation_end=requested_end,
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
        # The exploration strength the engine is built with, handed straight
        # through: the runner passes it to the engine unchanged.
        c_puct=exploration_strength,
    )
    best = best_configuration(run)
    summary = {
        "run_id": run.run_id,
        "seed": seed,
        "exploration_strength": exploration_strength,
        "paths": paths.as_payload(),
        "universe": universe,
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
    _emit("universe", universe)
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
            "universe",
            "exploration_strength",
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
