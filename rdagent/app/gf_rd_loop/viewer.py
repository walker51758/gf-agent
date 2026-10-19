"""Open the search tree in a browser.

A sibling command to :mod:`rdagent.app.gf_rd_loop.search`, for the same reason
that one is a sibling to the strategy loop: the viewer and the search share no
state except files, and folding them into one entry point would mean a dispatcher
whose branches have nothing in common.

One command, then open the printed URL::

    python -m rdagent.app.gf_rd_loop.viewer

The page finds every run under the root, shows the newest, follows a running
search live, and can pause, resume or stop it.  Closing the page does not touch
the search; stopping the search leaves a complete tree on disk.
"""

from __future__ import annotations

import typer

from rdagent.scenarios.gf_quant.strategy.search.viewer.server import default_root, serve


def main(
    root: str | None = typer.Option(
        None,
        help=(
            "Directory to search for runs.  Defaults to the production root, "
            "which holds the production sidecar, the isolated test roots and the "
            "archives."
        ),
    ),
    host: str = typer.Option(
        "127.0.0.1",
        help="Interface to bind.  The default refuses connections from other machines, "
        "which is the right default for a tool that can stop a running search.",
    ),
    port: int = typer.Option(8848, min=0, help="Port to serve on.  0 lets the OS choose."),
) -> None:
    """Serve the MCTS tree viewer until interrupted."""

    serve(root=root or default_root(), host=host, port=port)


if __name__ == "__main__":
    typer.run(main)
