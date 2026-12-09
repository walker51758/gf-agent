"""The material the factor agent, the strategy agent and the critic share.

One branch of the search is a chain of configurations: a root's factor set and
strategy, then one edit, then the next.  Three agents have to answer questions
about that chain -- the factor agent writes the next factor set, the strategy
agent designs the next structure, the critic says which layer should move -- so
all three read the same view of it.  This module builds that view once and
serialises it once, so the three prompts carry the same block and cannot drift
apart.

**One entry per configuration already on the path.**  An entry holds the factor
set that ran, the strategy that ran over it, and the numbers its own backtest
produced.  The virtual root is not one of them: it holds no factor set and was
never measured, so it is left off the path rather than shown as an empty row.

**The backtest is the brief version.**  Only the aggregated readings, and no
year-by-year figures: the path is read at a glance.  The per-year table stays
where a year-by-year read is the point -- the critic's own sibling section --
and is not repeated here.

The readings kept are the ones the backtest actually produces, under the names it
actually uses.  This is the whole list:

    annualized_return
        the portfolio's own arithmetic annualised return (mean daily net return
        times the run's trading days per year).
    cagr
        the same period's geometric annualised return.
    excess_annualized_return
        the arithmetic annualised return against the benchmark.  This is the
        number the tree scores a node on, so it is the one the three agents most
        need.
    sharpe
        daily mean over daily standard deviation, times the square root of the
        trading days per year: the annualised Sharpe.
    information_ratio
        the same ratio computed on the excess series.
    annualized_vol
        the annualised standard deviation of the daily net returns.
    tracking_error
        the annualised standard deviation of the excess series: the benchmark
        reading the information ratio is measured against.
    annual_turnover
        the mean daily half-L1 weight change times the trading days per year: how
        many times the book turns over in a year.

A whole-period drawdown, a daily win rate, a position count and a day count are
not annual readings, so they are not in the shared block.  They are in the
critic's sibling readings, where the whole stored result is shown.

**A missing backtest is said, not filled in.**  An entry whose configuration was
never measured carries a null backtest.  No number is invented for it, and an
empty path says so rather than looking like a path that produced nothing.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

#: The markers the block is wrapped in.  The three prompts carry the block
#: between them, and a reader (or a test) takes the block out by these two
#: lines: everything between them has to be the same text in all three.
PATH_HISTORY_BEGIN = "=== PATH HISTORY ==="
PATH_HISTORY_END = "=== END PATH HISTORY ==="

#: The annualized performance readings one path entry carries, in the order they
#: are shown.  See the module docstring for what each one means.
#:
#: These are the readings that are annual in the first place.  A whole-period
#: drawdown, a daily win rate, a position count and a day count are not, so they
#: are not here: they belong to the critic's own sibling readings, where the
#: whole result is shown.
PATH_HISTORY_METRICS: tuple[str, ...] = (
    "annualized_return",
    "cagr",
    "excess_annualized_return",
    "sharpe",
    "information_ratio",
    "annualized_vol",
    "tracking_error",
    "annual_turnover",
)

#: The intuition fields the strategy agent is shown.  The rest of an intuition's
#: payload is bookkeeping (its id, the novelty verdict, the steer a rewrite was
#: given), and the strategy agent has no use for any of it.
INTUITION_FIELDS: tuple[str, ...] = (
    "title",
    "thesis",
    "mechanism",
    "mechanism_tags",
    "signal_source",
    "signal_horizon_days",
    "universe",
    "direction",
    "failure_mode",
)


def summarise_backtest(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    """The brief version of one backtest: the aggregated readings, nothing else.

    The year-by-year table lives under "metrics_by_year" and is not read
    here.  A reading the backtest did not produce is left out rather than
    filled with a zero: a zero would read as a measured value.
    """

    source = dict(metrics or {})
    return {name: source[name] for name in PATH_HISTORY_METRICS if name in source}


def _factor_details(node: Any) -> dict[str, dict[str, Any]]:
    """What each factor on this node actually was, as the execution saw it.

    Two things per factor: the expression that ran, and the sign the score
    applied.  The sign is the one the evaluation multiplied by, not one the
    factor agent claimed -- a factor set read without it cannot be told apart
    from the same set used the other way round.

    Read off the node's own factor records, which merge the evaluated statistics
    with the draft the factor agent wrote.  A factor with nothing recorded is
    left with an empty expression and no sign: the name is still there, and an
    invented expression or sign would be worse than none.
    """

    records = getattr(node, "factor_records", None)
    if not callable(records):
        return {}
    details: dict[str, dict[str, Any]] = {}
    try:
        rows = records()
    except Exception:  # noqa: BLE001 - a node that cannot describe itself is shown without expressions
        return {}
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or "")
        if not name:
            continue
        direction = row.get("direction")
        details[name] = {
            "expression": str(row.get("expression") or ""),
            "direction": None if direction is None else int(direction),
        }
    return details


def combination_of(node: Any) -> dict[str, Any]:
    """The configuration a node ran: its factor set, its factors, its strategy.

    One representation, used wherever a configuration has to be named: the path
    entries and the sibling rows both carry it, so two configurations that hold
    the same factors but were run with different structures are told apart.

    The strategy part is the executed specification, whole.  The name, the book
    size and the cadence are not enough to tell two configurations apart: the
    ranking, the sign, the filter and the weighting settings are part of what
    was tried, and a description that showed only three of them would hide the
    very difference a later edit was meant to make.
    """

    names = [str(name) for name in (getattr(node, "factor_names", ()) or ())]
    record = getattr(node, "strategy_record", None)
    strategy: dict[str, Any] = {}
    if callable(record):
        try:
            strategy = dict(record() or {})
        except Exception:  # noqa: BLE001 - a node that cannot describe itself is shown without a strategy
            strategy = {}
    return {
        "factor_set": names,
        "factors": _factor_details(node),
        "strategy": strategy,
    }


def path_entry(node: Any) -> dict[str, Any]:
    """One configuration on the path, as the block carries it.

    The configuration itself is :func:`combination_of`; what this adds is the
    backtest that configuration produced, in the brief version.
    """

    metrics = summarise_backtest(getattr(node, "metrics", None))
    return {
        "node_id": str(getattr(node, "node_id", "") or ""),
        **combination_of(node),
        "backtest": metrics or None,
        "measured": bool(metrics),
    }


def path_chain(node: Any, index: Mapping[str, Any] | None = None) -> list[Any]:
    """The nodes from the top of the branch down to the given node, oldest first.

    The chain is walked through the parent links, so it is the path the search
    actually took rather than a list of nodes that happened to share an
    intuition.  There is no depth cap: a branch five edits deep shows five
    configurations.

    The index maps a node id to the node itself.  A node that cannot be found
    ends the walk, which is what happens for the node the caller started from
    when no tree was handed over; the source keeps its own book of the nodes it
    has seen for exactly that reason.
    """

    nodes = dict(index or {})
    chain: list[Any] = []
    current: Any = node
    seen: set[str] = set()
    while current is not None:
        node_id = str(getattr(current, "node_id", "") or "")
        if node_id and node_id in seen:
            break
        if node_id:
            seen.add(node_id)
        chain.append(current)
        parent_id = getattr(current, "parent", None)
        if not parent_id:
            break
        parent = nodes.get(str(parent_id))
        if parent is None:
            break
        current = parent
    chain.reverse()
    return chain


def build_path_entries(node: Any, index: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """The configurations already measured on the given node's path.

    One entry per configuration on the path, oldest first.  See
    :func:`path_chain` for how the chain is found.
    """

    entries = [path_entry(item) for item in path_chain(node, index)]
    # The virtual root holds no factor set and was never measured: it is the
    # scaffold the tree hangs from, not a configuration on the path.
    return [entry for entry in entries if entry["factor_set"]]


def sibling_readings(node: Any, index: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """The nodes that share this node's parent, with their full stored results.

    Same parent, and nothing else: a cousin -- a node further up the tree --
    is not a sibling, and a node whose parent differs in any way is left out.
    The node itself is left out too.

    The readings are the node's own stored metrics in full, the year-by-year
    table included.  A sibling that was evaluated but never expanded is here as
    well, because the tree holds it whether or not the search ever asked it for
    children, and a comparison that skipped it would compare against a
    half-empty set.

    Each row carries the same configuration representation the path entries use
    -- the factor set, the factors with the sign that was applied, and the
    executed strategy -- so two siblings that hold the same factors but were run
    with different structures can be told apart, and so a sibling can be lined
    up against the entries on the path.
    """

    nodes = dict(index or {})
    parent_id = getattr(node, "parent", None)
    node_id = str(getattr(node, "node_id", "") or "")
    readings: list[dict[str, Any]] = []
    for candidate in nodes.values():
        candidate_id = str(getattr(candidate, "node_id", "") or "")
        if candidate_id == node_id:
            continue
        if getattr(candidate, "parent", None) != parent_id:
            continue
        metrics = dict(getattr(candidate, "metrics", None) or {})
        readings.append(
            {
                "node_id": candidate_id,
                "parent": getattr(candidate, "parent", None),
                "depth": getattr(candidate, "depth", None),
                **combination_of(candidate),
                "own_q": getattr(candidate, "own_q", None),
                "measurement_valid": bool(getattr(candidate, "measurement_valid", False)),
                "evaluated": bool(getattr(candidate, "evaluated", False)),
                "gate_passed": bool(getattr(candidate, "gate_passed", False)),
                "gate_failures": list(getattr(candidate, "gate_failures", ()) or ()),
                "metrics": metrics,
            }
        )
    return readings


def render_path_history(entries: Sequence[Mapping[str, Any]] | None = ()) -> str:
    """The shared block, as one string every prompt embeds unchanged.

    The text is the same wherever it lands, so a reader who compares the three
    prompts sees the same history in all of them.  An empty history says so
    instead of printing nothing: a prompt with no block at all reads as a
    prompt whose history was forgotten.
    """

    payload = [dict(entry) for entry in (entries or ())]
    body = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    return (
        f"{PATH_HISTORY_BEGIN}\n"
        "The factor-set x strategy combinations already measured on this branch's path,"
        " oldest first, each with the backtest it produced.  Only the aggregated"
        " annual readings are shown -- the year-by-year figures are not in this"
        " block.  An entry whose backtest is null was never measured.\n"
        f"{body}\n"
        f"{PATH_HISTORY_END}"
    )


def render_intuition(intuition: Mapping[str, Any] | None) -> str:
    """The idea behind the branch, as the strategy agent reads it.

    Only the fields that carry the economics; the rest of an intuition's
    payload is bookkeeping.  An intuition that is not there renders as an
    explicit absence, so the strategy agent is not left designing for a blank.
    """

    source = dict(intuition or {})
    if not source:
        return "(no intuition on record for this branch)"
    payload = {
        name: source[name]
        for name in INTUITION_FIELDS
        if name in source and source[name] not in (None, "", (), [])
    }
    if not payload:
        return "(no intuition on record for this branch)"
    body = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    return (
        "The economic idea this branch is implementing (it is the comparison"
        " object, not something this call may change):\n" + body
    )
