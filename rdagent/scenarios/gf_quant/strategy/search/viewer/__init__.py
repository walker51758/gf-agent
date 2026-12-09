"""Browser viewer for a search tree.

Kept apart from the search package proper because the two have opposite habits.
The search is imported by everything that runs a search and must stay cheap to
import; the viewer is imported by one command and is allowed to pull in
``http.server``.  The module-level names here are therefore re-exports, and the
server itself is reached through :func:`rdagent...search.viewer_server` so that
importing this package does not start a listener either.

The page it serves is a handful of static files under ``assets/``.  There is
no build step and no CDN: the machine this runs on has no route to one, and a
tool for inspecting a search that quietly needed the network would be worse than
none.
"""

from rdagent.scenarios.gf_quant.strategy.search.viewer.server import (
    LIVE_WINDOW_SECONDS,
    RUN_MARKER_FILENAMES,
    STALLED_AFTER_SECONDS,
    RunEntry,
    default_root,
    discover_runs,
    journal_events,
    make_server,
    resolve_run,
    serve,
    status_for,
)

__all__ = [
    "LIVE_WINDOW_SECONDS",
    "RUN_MARKER_FILENAMES",
    "STALLED_AFTER_SECONDS",
    "RunEntry",
    "default_root",
    "discover_runs",
    "journal_events",
    "make_server",
    "resolve_run",
    "serve",
    "status_for",
]
