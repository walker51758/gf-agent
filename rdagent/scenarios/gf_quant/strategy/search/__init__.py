"""MCTS joint search over factor sets and strategy structures.

The package is additive: it drives the existing factor and strategy capability
layers (the proposal engines, the acceptance services, the local backtest
engine) without changing any of them, and it keeps its own state in a sidecar
file rather than in the strategy registry.

Entry points:

* :mod:`data_cache` -- the local rqdatac cache the local engine reads;
* :mod:`fundamental_cache` -- the financial and industry panels of that cache;
* :mod:`tree` -- node configuration, identity and the action edge;
* :mod:`actions` -- the two proposers wired into one action space;
* :mod:`evaluator` -- the local/remote evaluation switch;
* :mod:`panel_source` -- factor artifacts loaded as strategy-side panels;
* :mod:`budget` -- the unified credit counter and φ;
* :mod:`engine` -- the selection / expansion / simulation / backpropagation loop;
* :mod:`sidecar` -- tree persistence and continuation;
* :mod:`journal` -- the append-only record of what the search decided;
* :mod:`control` -- pause / resume / stop, over a file the search polls.

Two of these exist so that a search can be watched rather than only waited for.
The journal is what makes a run inspectable while it runs, and the control file
is what lets a browser page hold or stop it.  Neither changes which node the
search picks: they are sinks the loop writes through and reads from, and a run
with neither wired executes the same statements.
"""

from pathlib import Path
from typing import Any

from rdagent.scenarios.gf_quant.strategy.search.actions import ActionGenerator
from rdagent.scenarios.gf_quant.strategy.search.budget import (
    BACKTEST_CREDIT,
    DEFAULT_TOTAL_CREDITS,
    CreditLedger,
)
from rdagent.scenarios.gf_quant.strategy.search.control import (
    CONTROL_FILENAME,
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOP,
    ControlChannel,
    NullControl,
    control_path,
    read_control_state,
    write_control_state,
)
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    CacheManifest,
    SearchDataCache,
    default_cache_root,
    update_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    EXPLORATION_C,
    REFERENCE_DEPTH,
    SearchEngine,
    SearchRunResult,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import (
    LOCAL_BACKEND,
    REMOTE_BACKEND,
    LocalBacktestEvaluator,
    RemoteSearchEvaluator,
    SearchEvaluation,
    build_evaluator,
)
from rdagent.scenarios.gf_quant.strategy.search.factor_eval import (
    EVALUATION_WINDOW_END,
    EVALUATION_WINDOW_START,
    LocalFactorEvaluationSettings,
    LocalRankICFactorEvaluator,
    load_factor_worker,
    settings_for_cache,
    verify_cache_layout,
    window_for_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    FINANCIAL_FIELDS,
    FINANCIAL_TABLES,
    FundamentalsManifest,
    update_fundamentals,
)
from rdagent.scenarios.gf_quant.strategy.search.isolation import (
    SearchPaths,
    assert_isolated,
    isolated_paths,
    production_paths,
)
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    EVENT_NAMES,
    JOURNAL_FILENAME,
    EventJournal,
    NullJournal,
    journal_path,
    latest_seq,
    read_events,
    synthesize_from_sidecar,
)
from rdagent.scenarios.gf_quant.strategy.search.panel_source import (
    FactorPanelSource,
    MissingPanelError,
    artifact_name_for,
)
from rdagent.scenarios.gf_quant.strategy.search.sidecar import (
    SIDECAR_VERSION,
    SidecarState,
    load_state,
    sidecar_path,
    write_state,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    MAX_FACTORS,
    Action,
    TreeNode,
    configuration_hash,
    root_node,
    tree_node_from_payload,
)

__all__ = [
    "Action",
    "ActionGenerator",
    "BACKTEST_CREDIT",
    "CONTROL_FILENAME",
    "CacheManifest",
    "ControlChannel",
    "CreditLedger",
    "DEFAULT_TOTAL_CREDITS",
    "EVENT_NAMES",
    "EXPLORATION_C",
    "EventJournal",
    "FINANCIAL_FIELDS",
    "FINANCIAL_TABLES",
    "FactorPanelSource",
    "FundamentalsManifest",
    "JOURNAL_FILENAME",
    "LOCAL_BACKEND",
    "LocalBacktestEvaluator",
    "MAX_FACTORS",
    "MissingPanelError",
    "NullControl",
    "NullJournal",
    "REFERENCE_DEPTH",
    "REMOTE_BACKEND",
    "SIDECAR_VERSION",
    "STATE_PAUSED",
    "STATE_RUNNING",
    "STATE_STOP",
    "SearchDataCache",
    "SearchEngine",
    "SearchEvaluation",
    "SearchRunResult",
    "SidecarState",
    "TreeNode",
    "artifact_name_for",
    "build_evaluator",
    "configuration_hash",
    "control_path",
    "default_cache_root",
    "journal_path",
    "latest_seq",
    "load_state",
    "read_control_state",
    "read_events",
    "root_node",
    "sidecar_path",
    "synthesize_from_sidecar",
    "tree_node_from_payload",
    "update_cache",
    "update_fundamentals",
    "viewer_server",
    "write_control_state",
    "write_state",
]


def viewer_server(root: str | Path | None = None, **options: Any) -> None:
    """Serve the tree viewer over HTTP until interrupted.

    Imported lazily on purpose.  The search never serves anything, and nearly
    every import of this package is the search, so pulling ``http.server`` in at
    module load would tax all of them for the benefit of one command.  The
    indirection exists for that reason and no other.
    """

    from rdagent.scenarios.gf_quant.strategy.search.viewer.server import serve

    serve(root=root, **options)
