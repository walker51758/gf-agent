"""One-command demo of the MCTS joint search.

Runs the whole first-stage loop end to end: read the cached market panels,
assemble the tree and the action space, spend the credit budget through
selection / expansion / simulation / backpropagation, write the sidecar and
print the winning configuration ordered by Q.

    python -m rdagent.scenarios.gf_quant.strategy.search.demo
    python -m rdagent.scenarios.gf_quant.strategy.search.demo --offline

The demo reads a cache and never pulls one, so it needs no licence and no
network.  ``--offline`` writes a deterministic synthetic cache instead, which
is how the demo stays reproducible on a machine that holds no market data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rdagent.scenarios.gf_quant.strategy.search.actions import DEFAULT_RUN_SEED
from rdagent.scenarios.gf_quant.strategy.search.budget import DEFAULT_TOTAL_CREDITS
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    SearchDataCache,
    default_cache_root,
    synthetic_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import best_configuration, run_search
from rdagent.scenarios.gf_quant.strategy.search.sidecar import SIDECAR_FILENAME

#: How many names the offline demo's synthetic market carries.
OFFLINE_SYMBOL_COUNT = 12


def _unavailable_factor_evaluator(candidate: object) -> object:
    """Refuse to evaluate a freshly proposed factor, with the reason stated.

    The RankIC acceptance chain needs remote factor evaluation, which the data
    machine provides and which is unreachable here.  Returning a fabricated
    EvaluationResult would let an ungated factor into the tree, so this refuses
    instead: with it wired, a proposal is recorded as rejected and contributes
    no action, which is the truthful outcome while the data machine is down.
    """

    raise RuntimeError(
        "new-factor acceptance needs the remote factor evaluator, which is unreachable "
        "while the data machine is down; proposed factors cannot be gated in this run"
    )


def _print(title: str, payload: object) -> None:
    print(f"\n=== {title} ===")
    if isinstance(payload, str):
        print(payload)
        return
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=None, help="cache directory (default: the repo ignore root)")
    parser.add_argument("--sidecar-dir", type=Path, default=None, help="where the tree sidecar is written")
    parser.add_argument("--credits", type=int, default=DEFAULT_TOTAL_CREDITS, help="total search budget in credits")
    parser.add_argument("--evaluation-start", default=None)
    parser.add_argument("--evaluation-end", default=None)
    parser.add_argument("--rebalance-frequency", default="monthly", choices=("daily", "weekly", "monthly", "quarterly"))
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RUN_SEED,
        help="seed for the factor pool draw and the expansion draw",
    )
    parser.add_argument("--offline", action="store_true", help="use a deterministic synthetic cache instead")
    parser.add_argument(
        "--with-proposers",
        action="store_true",
        help="accepted for compatibility; proposals are wired by default",
    )
    parser.add_argument(
        "--no-proposals",
        action="store_true",
        help="registry-only action space, no LLM proposal rounds",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="where proposal artifacts and the factor registry are written (default: beside the sidecar)",
    )
    parser.add_argument("--fresh-tree", action="store_true", help="ignore an existing sidecar and start a new tree")
    parser.add_argument("--no-continue", action="store_true", help="alias of --fresh-tree")
    args = parser.parse_args(argv)

    cache_root = args.cache_root or default_cache_root()
    sidecar_dir = args.sidecar_dir or (cache_root.parent / "sidecar")

    if args.offline:
        # The synthetic cache goes to a scratch directory of its own.  Written
        # where a real cache lives, it would replace that cache's price panels
        # with synthetic ones, and the default cache is the full-index one.
        target = args.cache_root or (
            default_cache_root().parent / "search_test" / "demo_offline" / "cache"
        )
        existing = target / "manifest.json"
        if existing.exists():
            try:
                held = json.loads(existing.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                held = {}
            if int(held.get("symbol_count") or 0) > OFFLINE_SYMBOL_COUNT:
                raise SystemExit(
                    f"refusing to overwrite the cache at {target} with a synthetic one; "
                    f"point --cache-root at a scratch directory"
                )
        dates = pd.bdate_range("2023-01-02", "2024-12-31")
        symbols = [f"S{index:03d}.XSHE" for index in range(OFFLINE_SYMBOL_COUNT)]
        cache = synthetic_cache(target, symbols=symbols, dates=dates, seed=11)
        _print("cache (synthetic)", cache.summary())
    else:
        # The demo reads a cache and never pulls one: a pull would need a
        # licence and would quietly score the run against a slice of the
        # universe rather than against the whole of it.
        if not (cache_root / "manifest.json").exists():
            raise SystemExit(
                f"no search cache at {cache_root}; point --cache-root at a cache that is "
                f"on disk, or run with --offline for a synthetic one"
            )
        cache = SearchDataCache(cache_root)
        _print("cache", cache.summary())

    # The window a run asks for when it names none is the cache's own span, so
    # the run is not reported as truncated against the cache it just read.
    cached_start, cached_end = cache.trading_window()
    evaluation_start = args.evaluation_start or cached_start
    evaluation_end = args.evaluation_end or cached_end

    # The proposal chain is wired by ``run_search`` itself when no proposer is
    # passed, so the demo has one code path rather than a second assembly of the
    # same collaborators.  ``--no-proposals`` is the registry-only action space.
    run = run_search(
        cache=cache,
        sidecar_dir=sidecar_dir,
        total_credits=args.credits,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        rebalance_frequency=args.rebalance_frequency,
        continue_existing=not (args.fresh_tree or args.no_continue),
        auto_wire_proposals=not args.no_proposals,
        work_dir=args.work_dir or sidecar_dir.parent,
        seed=args.seed,
    )

    _print("budget", run.result.ledger.as_payload())
    _print(
        "proposal activity",
        {
            "llm_proposal_rounds": run.llm_proposal_rounds,
            "factors_accepted": list(run.factors_accepted),
            "proposal_notes": list(run.proposal_notes),
        },
    )
    _print("node trace", list(run.result.trace))
    _print("operator usage", {"strategy": dict(run.result.operator_usage), "factor": dict(run.factor_operator_usage)})
    _print("best configuration", best_configuration(run))
    _print(
        "sidecar",
        {
            "path": str(run.sidecar),
            "filename": SIDECAR_FILENAME,
            "bytes": run.sidecar.stat().st_size if run.sidecar.exists() else 0,
            "nodes": len(run.result.nodes),
            "run_id": run.run_id,
        },
    )
    if run.warnings:
        _print("warnings", list(run.warnings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
