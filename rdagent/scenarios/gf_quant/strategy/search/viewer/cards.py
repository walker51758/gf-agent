"""Per-node cards for the viewer, assembled from the sidecar.

The viewer used to compose these in the browser from whatever fields the node
happened to carry.  Two problems came with that: the page recomputed things the
search had already written down, and none of it could be tested without a DOM.
Both are answered by building the card here, from the sidecar and nothing else.

What a card holds is the plan's list (M5): the intuition in its own words with
its mechanism tags, the edge that produced the node named by its title, who
produced it and what its edit changed, the critique that prompted the edit with
both directive boxes, the node's metrics, its per-factor readings (availability
and Rank IC as separate fields, never one verdict), the cadence it runs at, and
the credits it cost.  On top of that sits the history the acceptance asks for:
the chain from the branch root to this node, each step carrying who edited it and
what the edit changed, what the parent read, what the critique said, what was
asked for, and what the result was.

Two rules are load-bearing:

* **Nothing is recomputed.**  Every number here was read from the sidecar.  The
  one arithmetic result -- the change in ``own_q`` between a step and its parent
  -- is computed here rather than in the browser, and is labelled as a difference
  rather than given a name of its own.
* **A missing field stays missing.**  ``None`` means the sidecar had no such
  reading; the card says so instead of substituting a zero, because a zero reads
  as a measurement.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.search.intuition_reading import intuition_source

EDGE_TITLES = {
    "intuition_root": "root of an intuition branch",
    "factor_edit": "factor edit",
    "strategy_edit": "strategy edit",
    "joint_edit": "joint edit (factor and strategy together)",
    "manual": "seed",
    # The two bookkeeping edges.  Both are written to ``edge_kind`` and neither is
    # one of the plan's four programs, so a card that fell back to the raw key
    # would print ``branch`` / ``seed`` at a reader who has no key to look it up in.
    "branch": "virtual branch root (no factors yet, the walk starts here)",
    "seed": "synthetic seed (an opening drawn from the seed source)",
}

CRITIQUE_FIELDS: tuple[tuple[str, str], ...] = (
    ("critique_id", "critique id"),
    ("source", "source"),
    ("diagnosis", "diagnosis"),
    ("evidence", "evidence"),
    ("must_keep", "must keep"),
    ("success_criterion", "success criterion"),
    ("confidence", "confidence"),
    ("issues", "refused first"),
    ("reading_rule", "reading rule"),
)

#: Decimals kept when reporting the step-over-step change in ``own_q``.  The
#: subtraction of two floats leaves binary noise (0.09 - 0.04 is not 0.05), and
#: a difference is a reading about two readings, so it is rounded to a precision
#: far finer than any reading it is built from.
Q_CHANGE_DECIMALS = 10

FACTOR_FIELDS: tuple[tuple[str, str], ...] = (
    ("data_available", "data available"),
    ("rank_ic", "rank ic"),
    ("rank_icir", "rank icir"),
    ("coverage", "coverage"),
    ("turnover", "turnover"),
    ("gate_status", "factor gate"),
    ("gate_skipped", "factor gate skipped"),
)


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _by_id(nodes: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if isinstance(node, Mapping) and node.get("node_id") is not None:
            indexed[str(node["node_id"])] = dict(node)
    return indexed


def _chain(node: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The node's line of descent, branch root first.

    A node that is the run's root returns itself alone; the walk stops at the
    first id the sidecar does not hold, so a truncated file still renders the part
    it has.
    """

    chain: list[dict[str, Any]] = [dict(node)]
    guard = len(by_id) + 1
    while guard:
        guard -= 1
        parent_id = chain[0].get("parent")
        if parent_id is None:
            break
        parent = by_id.get(str(parent_id))
        if parent is None:
            break
        chain.insert(0, dict(parent))
    return chain


def _edge(node: Mapping[str, Any]) -> dict[str, Any]:
    """The edge that produced this node, read from the field that holds it whole.

    ``edge_kind`` first: it is the bookkeeping value (the plan's four programs plus
    the engine's own ``branch`` / ``seed`` / ``manual``), written beside ``kind``
    so a continued run's seed comes back a seed.  ``kind`` is the plan's closed
    set of four and is ``null`` for the other three, so reading it first is how a
    seed card came out labelled ``manual``.  A record written before ``edge_kind``
    existed has only ``kind`` and keeps working through that fallback.  A record
    that names neither field is the one case the final ``manual`` covers.
    """

    kind = node.get("edge_kind")
    if not kind:
        kind = node.get("kind")
    kind = str(kind or "manual")
    return {"kind": kind, "title": EDGE_TITLES.get(kind, kind)}


def _provenance(node: Mapping[str, Any]) -> dict[str, Any]:
    return _mapping(node.get("provenance"))


def _provenance_text(node: Mapping[str, Any], key: str) -> str | None:
    """One provenance field, with absence kept as ``None``.

    The engine writes ``provenance.change_summary`` as an empty string for a node
    that is not an edit of anything (a seed has no earlier configuration to be
    compared with), and the report reads that empty string as "no summary" too.
    The card says the same thing the same way, so there is one absence in the
    payload rather than two spellings of it.
    """

    value = _provenance(node).get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _critique_id(node: Mapping[str, Any]) -> str | None:
    """The critique this node's edit was asked for, or ``None`` when none was.

    The critique record is the primary copy and provenance the copy the engine
    makes for readers that only look there; both are written from the same id, so
    either answers when the other is absent.  The key is present on every card
    even when the value is ``None``: a page cannot tell "this node was never
    critiqued" from "the card forgot to fetch it" if the key is simply missing.
    """

    value = _mapping(node.get("critique")).get("critique_id")
    if value is None or not str(value).strip():
        value = _provenance(node).get("critique_id")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _label(node: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> str:
    parent = by_id.get(str(node.get("parent"))) if node.get("parent") is not None else None
    if not parent:
        return ""
    labels = parent.get("child_labels") or {}
    return str(labels.get(str(node.get("node_id")), "")) if isinstance(labels, Mapping) else ""


def _intuition(node: Mapping[str, Any], root: Mapping[str, Any] | None) -> dict[str, Any]:
    """The intuition this node is read under, by the rule the report uses.

    The choice of source is not decided here: :func:`intuition_source` holds it,
    and the report calls the same function, so a leaf cannot come out as ``node``
    in the card and ``branch`` in ``report.json``.

    ``universe`` is the scope the intuition was written for, and it is shown as
    such: every node in a run is scored on the run's universe, so a card that put
    this string next to the holdings without saying so would read as the executed
    set.  ``universe_note`` is that sentence, carried beside the value rather than
    left to the page.
    """

    chosen, source = intuition_source(node.get("intuition"), (root or {}).get("intuition"))
    return {
        "intuition_id": chosen.get("intuition_id"),
        "title": chosen.get("title"),
        "thesis": chosen.get("thesis"),
        "mechanism": chosen.get("mechanism"),
        "mechanism_tags": list(chosen.get("mechanism_tags") or ()),
        "signal_source": chosen.get("signal_source"),
        "signal_horizon_days": chosen.get("signal_horizon_days"),
        "direction": chosen.get("direction"),
        "universe": chosen.get("universe"),
        "universe_note": "the universe this intuition was written for; execution uses the run-level universe",
        "failure_mode": chosen.get("failure_mode"),
        "source": source,
    }


def _critique(node: Mapping[str, Any]) -> dict[str, Any] | None:
    """The critique that produced this node, or ``None`` when there was none.

    ``None`` and "an empty critique" are different facts: the root of an intuition
    branch was never critiqued, and saying so is more useful than a row of blanks.
    """

    payload = _mapping(node.get("critique"))
    factor_directive = node.get("factor_directive") or payload.get("factor_directive")
    strategy_directive = node.get("strategy_directive") or payload.get("strategy_directive")
    if not payload and not factor_directive and not strategy_directive:
        return None
    card: dict[str, Any] = {}
    for key, title in CRITIQUE_FIELDS:
        value = payload.get(key)
        if key == "evidence" or key == "must_keep" or key == "issues":
            card[key] = {"title": title, "items": [str(item) for item in (value or ())]}
        else:
            card[key] = {"title": title, "value": value}
    card["factor_directive"] = {"title": "factor directive", "value": factor_directive}
    card["strategy_directive"] = {"title": "strategy directive", "value": strategy_directive}
    card["boxes"] = {
        "factor": bool(str(factor_directive or "").strip()),
        "strategy": bool(str(strategy_directive or "").strip()),
    }
    return card


def _factors(node: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per factor, built from the node's own factor statistics.

    ``factor_stats`` is the source rather than the payload's derived ``factors``
    array: the array is built from these same statistics at write time, and the
    card has to render a run whose sidecar predates that array as well as one
    written after it.  ``role`` / ``data_ready`` are the plan's names for
    ``family`` / ``data_available`` and are filled from them, so the two spellings
    in one row can never disagree.
    """

    stats_all = node.get("factor_stats") or {}
    stats_all = stats_all if isinstance(stats_all, Mapping) else {}
    rows: list[dict[str, Any]] = []
    for name in node.get("factor_names") or ():
        stats = stats_all.get(str(name))
        stats = stats if isinstance(stats, Mapping) else {}
        row = {
            "name": str(name),
            "expression": stats.get("expression"),
            "family": stats.get("family"),
            "role": stats.get("family"),
            "data_ready": stats.get("data_available"),
            "direction": stats.get("direction"),
            "hypothesis": stats.get("hypothesis"),
        }
        for key, _title in FACTOR_FIELDS:
            row[key] = stats.get(key)
        row["gate_failures"] = list(stats.get("gate_failures") or ())
        row["status"] = stats.get("status")
        rows.append(row)
    return rows


def _cadence(node: Mapping[str, Any], run_default: str) -> dict[str, Any]:
    chosen = node.get("rebalance_frequency")
    return {
        "frequency": chosen or run_default,
        "source": "strategy" if chosen else "run",
        "run_default": run_default,
    }


def _step(node: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], parent_q: float | None) -> dict[str, Any]:
    """One link in the node's path: what was read, who edited it, what changed.

    ``producer`` and ``change_summary`` are read here for the same reason the node
    card reads them: the acceptance asks a reader to see, for *every* step of the
    path, why the edit was asked for, what it did and how it turned out.  A step
    already carries the critique and the Q that answer the first and the third, so
    the summary is the one fact a step was missing -- and it was missing on every
    step above the selected node, which is exactly the part a reader cannot
    reconstruct from the leaf's own card.  Same source and same reading as the
    node card: ``provenance``, an empty string arriving as ``None``.
    """

    own_q = node.get("own_q")
    delta = None
    if isinstance(own_q, (int, float)) and isinstance(parent_q, (int, float)):
        delta = round(float(own_q) - float(parent_q), Q_CHANGE_DECIMALS)
    return {
        "node_id": str(node.get("node_id")),
        "depth": node.get("depth"),
        "edge": _edge(node),
        "edge_label": _label(node, by_id),
        "producer": _provenance_text(node, "producer"),
        "change_summary": _provenance_text(node, "change_summary"),
        "own_q": own_q,
        "measurement_valid": bool(node.get("measurement_valid")),
        "gate_passed": bool(node.get("gate_passed")),
        "gate_failures": [str(item) for item in (node.get("gate_failures") or ())],
        "own_q_change": delta,
        "credits_charged": node.get("credits_charged"),
        "critique": _critique(node),
        "error": node.get("error"),
        "evaluated": bool(node.get("evaluated")),
    }


def _history(node: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    chain = _chain(node, by_id)
    history: list[dict[str, Any]] = []
    parent_q: float | None = None
    for step in chain:
        history.append(_step(step, by_id, parent_q))
        value = step.get("own_q")
        parent_q = float(value) if isinstance(value, (int, float)) else None
    return history


def node_card(node: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], run_default: str = "monthly") -> dict[str, Any]:
    """One node's card, with the history that explains how it came to exist.

    ``producer``, ``change_summary`` and ``critique_id`` are the plan's 4.3
    record of *how* this node came to exist: who wrote it, what its edit changed
    against the parent, and which critique asked for the edit.  All three are on
    every card, ``None`` when the record holds none, so the page can tell an
    absent fact from a field it never received.
    """

    chain = _chain(node, by_id)
    branch_root = chain[1] if len(chain) > 1 else chain[0]
    return {
        "node_id": str(node.get("node_id")),
        "edge": _edge(node),
        "edge_label": _label(node, by_id),
        "depth": node.get("depth"),
        "producer": _provenance_text(node, "producer"),
        "change_summary": _provenance_text(node, "change_summary"),
        "critique_id": _critique_id(node),
        "intuition": _intuition(node, branch_root),
        "critique": _critique(node),
        "metrics": _mapping(node.get("metrics")),
        "factors": _factors(node),
        "cadence": _cadence(node, run_default),
        "credits": {"node": node.get("credits_charged")},
        "own_q": node.get("own_q"),
        "measurement_valid": bool(node.get("measurement_valid")),
        "gate_passed": bool(node.get("gate_passed")),
        "gate_failures": [str(item) for item in (node.get("gate_failures") or ())],
        "error": node.get("error"),
        "terminal": bool(node.get("terminal")),
        "factor_names": [str(name) for name in (node.get("factor_names") or ())],
        "history": _history(node, by_id),
    }


def build_cards(
    nodes: Sequence[Mapping[str, Any]],
    *,
    run_default: str = "monthly",
    credits_spent_total: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Every node's card, keyed by node id, plus the run's credit total on each.

    The run total is repeated into every card rather than served once beside them:
    the page shows one node at a time, and a card that said "1 credit" with no run
    total beside it would read as "one credit spent in the whole run".
    """

    indexed = _by_id(nodes)
    cards: dict[str, dict[str, Any]] = {}
    for node_id, node in indexed.items():
        card = node_card(node, indexed, run_default)
        card["credits"]["run_spent"] = credits_spent_total
        cards[node_id] = card
    return cards


__all__ = ["EDGE_TITLES", "build_cards", "node_card"]
