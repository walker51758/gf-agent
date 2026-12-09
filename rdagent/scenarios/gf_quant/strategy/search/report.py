"""M4's report: every leaf, under the intuition branch that produced it.

Every node, metric and credit in the report is read from the sidecar and from
nothing else.  That restriction is the point of the acceptance item:
``report.json``, ``run_report.md`` and the sidecar have to agree on node ids,
metrics and credits, and two views built from one file cannot disagree the way
two independently assembled views can.  A finished run can also be re-rendered
later, when its objects are gone and only the file is left.

Two things are deliberately outside that rule, because the sidecar does not hold
them and no amount of re-reading it would produce them:

* the seven readings (plan 6.6) count *decisions*, which only exist in the
  event journal's ``select`` lines -- the tree shows where the walk ended, not
  what it compared on the way -- plus the root round's duplicate tally, which
  only the proposal source knows;
* ``data_coverage`` reprints the cache builder's own shortfall list.  The report
  never recomputes it; the builder measured the fields, and a second measurement
  here would be a different number about the same cache.

Both are passed in as optional arguments.  When either is absent the section is
still present, every value in it is ``null``, and a ``reason`` says what was
missing -- an absent source never becomes a row of zeros.

Two artefacts come out of one structure: :func:`build_report` returns the
dictionary that becomes ``report.json``, and :func:`render_markdown` turns that
dictionary into ``run_report.md``.  The markdown is a rendering and never a
second source -- every number in it was in the dictionary first, and a number
that is missing from the dictionary is printed as absent rather than filled in.

Ranking is per branch and is never truncated (plan M4).  ``own_q`` orders a
branch's leaves from high to low, and only a reading that may be read buys a
place in that order: a leaf with no Q, or with a Q the evaluator marked
``measurement_valid=False`` because the sample was too thin to annualise, goes
after the ranked ones with its error and the fields it could not fill, because a
missing or unusable Q sorted as a zero would read as a bad strategy rather than
an unfinished one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.candidate import SignalSpec
from rdagent.scenarios.gf_quant.strategy.search.data_cache import describe_universe
from rdagent.scenarios.gf_quant.strategy.search.intuition_reading import intuition_source
from rdagent.scenarios.gf_quant.strategy.search.journal import (
    CANDIDATE_WIDEN,
    EVENT_SELECT,
    EVENT_SKIP,
    SKIP_WIDEN_REFUSED,
)
from rdagent.scenarios.gf_quant.strategy.search.readings import build_readings, chosen_category
from rdagent.scenarios.gf_quant.strategy.search.sidecar import SidecarState
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode

REPORT_JSON_FILENAME = "report.json"
REPORT_MARKDOWN_FILENAME = "run_report.md"

# The signal payload of an untouched spec.  A signal line that repeated every
# default would say "no transform" in twenty ways; the report names only what the
# node's strategy actually changed.
_SIGNAL_DEFAULTS = SignalSpec().as_payload()

# What the report says about a Q the evaluator wrote on a sample too thin to
# annualise.  Named once because the JSON record and the markdown both carry it,
# and two wordings for one reason is how a reader ends up with two stories.
THIN_SAMPLE_REASON = "own_q thin sample (measured, but not a usable reading)"

# What the path prints for a step whose producer recorded no change summary: a
# seed, which is not an edit of anything, and a node written before the engine
# filled the key.  Named once so the absence has one wording rather than a blank
# that each reader interprets differently.
NO_CHANGE_SUMMARY = "（未记录改动摘要）"

#: The cache-prep manifest that carries the data-coverage shortfall the report
#: reprints.  The report never recomputes it: the script that built the cache
#: measured the fields, and a second measurement here would be a different number
#: about the same cache.
COVERAGE_REPORT_FILENAME = "coverage_report.json"

#: The counters plan 6.4's model-call guard reports, in the order the markdown
#: prints them.  Named once so the JSON and the markdown cannot drift apart, and
#: so a payload that lost a field is reported as missing instead of defaulted to
#: zero -- "the guard counted nothing" and "nobody counted" are different facts.
LLM_COUNTER_FIELDS = (
    "calls",
    "limit",
    "hit_limit",
    "limit_hits",
    "cache_hits",
    "cache_misses",
    "cache_entries",
    "timeouts",
    "timeout_seconds",
    "calls_by_method",
    "uncounted_calls",
    "uncounted_cache_hits",
    "uncounted_by_method",
    "round_id",
    "cache_path",
)


CRITIQUE_FIELDS = (
    "source",
    "diagnosis",
    "evidence",
    "must_keep",
    "success_criterion",
    "confidence",
    "issues",
    "reading_rule",
)


def report_json_path(directory: str | Path) -> Path:
    return Path(directory) / REPORT_JSON_FILENAME


def report_markdown_path(directory: str | Path) -> Path:
    return Path(directory) / REPORT_MARKDOWN_FILENAME


# ---- assembling ------------------------------------------------------------


@dataclass(frozen=True)
class _Chain:
    """One node's line of descent, root first."""

    nodes: tuple[TreeNode, ...]

    @property
    def branch_root(self) -> TreeNode:
        """The child of the run's root that this node hangs from.

        A node that *is* the root returns itself; that is the only case in which
        a branch has no intuition behind it.
        """

        return self.nodes[1] if len(self.nodes) > 1 else self.nodes[0]

    def as_payload(self) -> list[dict[str, Any]]:
        return [_step(node, previous) for previous, node in zip((None, *self.nodes), self.nodes)]


def _chain_of(node: TreeNode, nodes: Mapping[str, TreeNode]) -> _Chain:
    """Walk up the ``parent`` links; stop when the chain leaves the sidecar."""

    chain: list[TreeNode] = [node]
    guard = len(nodes) + 1
    while guard:
        guard -= 1
        parent_id = chain[-1].parent
        if parent_id is None:
            break
        parent = nodes.get(parent_id)
        if parent is None:
            break
        chain.append(parent)
    return _Chain(nodes=tuple(reversed(chain)))


def _step(node: TreeNode, parent: TreeNode | None) -> dict[str, Any]:
    critique = dict(node.critique or {})
    provenance = node.provenance if isinstance(node.provenance, Mapping) else {}
    return {
        "node_id": node.node_id,
        "depth": node.depth,
        "kind": node.node_kind,
        "label": "" if parent is None else str(parent.child_labels.get(node.node_id, "")),
        "own_q": node.own_q,
        "measurement_valid": node.measurement_valid,
        "evaluated": node.evaluated,
        "error": node.error,
        "critique": critique,
        "reading_rule": str(critique.get("reading_rule") or ""),
        # What the edit that produced this node actually did, counted by the
        # producer from the previous and updated factor sets (plan 5.5 asks for
        # "每一步的改动摘要").  Read from the node's provenance, which is where
        # the engine writes it; empty for a seed, which is not an edit of
        # anything and has no earlier configuration to be compared with.
        "change_summary": str(provenance.get("change_summary") or ""),
        "factor_directive": node.factor_directive or critique.get("factor_directive"),
        "strategy_directive": node.strategy_directive or critique.get("strategy_directive"),
    }


def _factors(node: TreeNode) -> list[dict[str, Any]]:
    """One record per factor, read from the node's own factor statistics.

    Built through :meth:`TreeNode.factor_records` so this report, the sidecar and
    the viewer cannot disagree about a factor's role, its direction or the
    hypothesis behind it -- this function used to assemble its own record and knew
    none of the three.  ``factor_stats`` is empty on a node that inherited its
    factor set from a strategy-only edit further up, and on any node built before
    the factor agent recorded statistics; the expression is then absent rather
    than inferred from the name, because the name is a label the model chose and
    not the computation.
    """

    return node.factor_records()


def _strategy(node: TreeNode, run_frequency: str) -> dict[str, Any]:
    """The plan's strategy object, plus the keys this report's table prints.

    ``TreeNode.strategy_record`` is the plan's grouping (name, top_n, weighting,
    the cadence and the four specs).  The three additions are report annotations:
    the cap and floor the markdown line shows, the gate layers as a flat list, and
    whether the cadence was the strategy's own choice or the run's -- none of them
    is a second copy of a reading, and the cadence source in particular cannot be
    recovered from a value that is the same either way.
    """

    record = node.strategy_record()
    gating = record.get("gating")
    layers: Sequence[Any] = ()
    if isinstance(gating, Mapping):
        layers = gating.get("layers") or ()
    record.update(
        {
            "weight_cap": node.composition.weight_cap,
            "weight_floor": node.composition.weight_floor,
            "gating_layers": [dict(layer) if isinstance(layer, Mapping) else layer for layer in layers],
            "rebalance_frequency": record.get("rebalance_frequency") or run_frequency,
            "rebalance_frequency_source": "strategy" if node.rebalance_frequency else "run",
            "factor_count": len(node.factor_names),
        }
    )
    return record


def _missing(node: TreeNode) -> list[str]:
    """What stopped this leaf from being ranked.

    Named field by field so the reader does not have to conclude "it failed"
    from a blank in the table.
    """

    missing: list[str] = []
    if node.own_q is None:
        missing.append("own_q")
    elif not node.measurement_valid:
        # The evaluator writes a Q for a short sample and marks the sample too
        # thin to read.  That leaf is not ranked, and the reader has to be told
        # which of the two it is: a number that is absent, or a number that is
        # there and may not be read.  Without this the Q simply goes missing from
        # the order with no line saying why.
        missing.append(THIN_SAMPLE_REASON)
    if not node.metrics:
        missing.append("metrics")
    if not node.evaluated:
        missing.append("backtest (never ran)")
    if not node.gate and not node.gate_failures:
        missing.append("gate verdict")
    if not node.factor_names:
        missing.append("factor_names")
    return missing


def _leaf(node: TreeNode, chain: _Chain, run_frequency: str) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "depth": node.depth,
        "own_q": node.own_q,
        "measurement_valid": node.measurement_valid,
        "gate_passed": bool(node.gate_passed),
        "gate_failures": list(node.gate_failures),
        "gate": dict(node.gate or {}),
        "metrics": dict(node.metrics or {}),
        "factor_names": list(node.factor_names),
        # The leaf's own intuition, when the proposer gave it one.  It is carried
        # verbatim rather than resolved here: which intuition the leaf is read
        # under is a question ``build_report`` answers once for the whole record,
        # and it can only answer it if the record still holds what the node said.
        "intuition": dict(node.intuition or {}),
        "factors": _factors(node),
        "strategy": _strategy(node, run_frequency),
        "provenance": dict(node.provenance or {}),
        "credits_charged": node.credits_charged,
        "error": node.error,
        "terminal": node.terminal,
        "path": chain.as_payload(),
    }


def _ranked(leaf: Mapping[str, Any]) -> bool:
    """Whether this leaf takes a place in its branch's order.

    A number is not enough.  The evaluator also writes ``own_q`` for a sample too
    thin to annualise and marks it ``measurement_valid=False``; ranking that leaf
    on the number would put an unfinished measurement among the finished ones,
    where it reads as a worse strategy.
    """

    return leaf.get("own_q") is not None and bool(leaf.get("measurement_valid"))


def _data_coverage(cache_root: str | Path | None) -> dict[str, Any]:
    """The cache's own coverage verdict, reprinted rather than recomputed.

    ``coverage_report.json`` sits beside the data it measured and carries the
    builder's ``shortfall`` list: every field whose missing rate is above the
    builder's threshold.  The report copies that list verbatim.  It deliberately
    does not re-derive it -- the builder's denominator is the rows the requested
    window says should exist, which the report does not have, and a second
    measurement against a different denominator would be a different number
    about the same cache.

    "No cache root", "no manifest" and "a manifest this code cannot read" are
    three different situations and each carries its own reason.  None of them
    becomes an empty list, which would read as "every field is complete".
    """

    if cache_root is None:
        return {
            "cache_root": None,
            "coverage_report": None,
            "shortfall": None,
            "threshold": None,
            "universe": None,
            "reason": "the run named no cache root, so there is no coverage manifest to read",
        }
    root = Path(cache_root)
    path = root / COVERAGE_REPORT_FILENAME
    blank = {
        "cache_root": str(root),
        "coverage_report": str(path),
        "shortfall": None,
        "threshold": None,
        # What the run's cross-section was, and where the finer daily membership
        # sits.  The universe and the membership are different facts, and the
        # report says which is which rather than leaving the reader to guess
        # how many names were in the book.
        "universe": describe_universe(root),
    }
    if not path.exists():
        return {
            **blank,
            "reason": (
                f"{COVERAGE_REPORT_FILENAME} is not in the cache root: the cache predates that "
                "file, or was built by a path that does not write it"
            ),
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {
            **blank,
            "reason": f"{COVERAGE_REPORT_FILENAME} could not be read: {type(error).__name__}: {error}",
        }
    if not isinstance(payload, Mapping):
        return {**blank, "reason": f"{COVERAGE_REPORT_FILENAME} is not a JSON object"}
    shortfall = payload.get("shortfall")
    if not isinstance(shortfall, list):
        return {
            **blank,
            "reason": f"{COVERAGE_REPORT_FILENAME} carries no shortfall list to reprint",
        }
    return {
        **blank,
        # A list the builder wrote, in its own words.  An empty list here is the
        # builder's answer that no field fell below its threshold, which is a
        # measurement and not a placeholder.
        "shortfall": [str(item) for item in shortfall],
        "threshold": payload.get("threshold"),
        "reason": None,
    }


def _llm_section(
    payload: Mapping[str, Any] | None,
    reason: str = "",
    embedding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Plan 6.4's three guards plus the dedup step's own two counters.

    Every number comes from the guard object and none is recomputed here: a
    total derived in the report would be a second version of the guard's count,
    and the two would disagree the day one of them changed.  What the report does
    compute is the one check a reader can make without the guard -- whether the
    counters close -- and it prints the verdict beside them.

    ``calls`` is the search's own count, the one the 200-call ceiling applies to.
    ``uncounted_calls`` is the novelty gate and the rewrites it triggered: plan
    7a takes them out of the ceiling, and keeping the two columns apart is what
    lets a reader see both without either borrowing the other's meaning.

    ``embedding`` is the embedding client's payload.  It never goes through this
    guard -- different endpoint, no prompt -- so it is a section of its own; it
    is ``None`` when no client was ever built.

    ``payload is None`` means no guard was installed, and every field is null
    with the run's reason.  A zero would read as "the guard ran and counted
    nothing", which is the opposite claim.
    """

    blank: dict[str, Any] = dict.fromkeys(LLM_COUNTER_FIELDS)
    blank["reconciles"] = None
    blank["embedding"] = dict(embedding) if embedding is not None else None
    if payload is None:
        return {
            **blank,
            "reason": reason or "no guard was installed, so no call was counted",
        }
    section = dict(blank)
    missing: list[str] = []
    for name in LLM_COUNTER_FIELDS:
        if name not in payload:
            missing.append(name)
            continue
        section[name] = payload[name]
    section["reason"] = (
        None if not missing else "the guard payload does not carry " + ", ".join(missing)
    )
    # A cache miss is every prompt that was not served from the cache: the counted
    # calls actually made, the uncounted ones, plus the calls refused at the
    # ceiling.  Printing the check lets a reader confirm the guard's arithmetic
    # instead of trusting it.
    counters = [
        section["calls"],
        section["cache_misses"],
        section["limit_hits"],
        section["uncounted_calls"],
    ]
    if all(isinstance(value, int) and not isinstance(value, bool) for value in counters):
        calls, misses, refusals, uncounted = counters
        section["reconciles"] = misses == calls + refusals + uncounted
    return section


def _arm_section(
    journal_events: Sequence[Mapping[str, Any]] | None,
    widen_cap: int | None,
    run_id: str = "",
) -> dict[str, Any]:
    """Which arm this round ran, and what the widening actually did.

    ``widen_cap`` is the value the engine was built with -- the run-level
    argument, not a constant and not something re-derived from the tree.  The two
    counts come off this run's journal, the only record a widening attempt
    leaves: a batch request that won writes a ``select`` event whose winner is
    categorised ``widen``, and one withdrawn after repeated failure writes a
    ``skip`` event whose reason is ``widen_refused``.

    This sits beside the readings, not inside them.  The seven readings are
    stated in the plan's terms and none of them changes when the second arm is
    switched on, so folding the arm into them would move numbers that are meant
    to compare across rounds.

    A missing source gives ``null`` and a reason, never a zero: "this round never
    bought a batch" and "nobody counted" are different findings, and only the
    first is a zero.

    ``widen_cap`` is ``None`` when the round had no widening setting at all,
    which is what a leaf-only round looks like; the section then stays out of
    the rendered report.
    """

    reasons: list[str] = []
    cap: int | None = None
    if widen_cap is None:
        reasons.append("widen_cap was not given: no run-level value reached the report")
    else:
        cap = int(widen_cap)

    decisions: int | None = None
    refusals: int | None = None
    if journal_events is None:
        reasons.append(
            "no journal was supplied: the widening a run did is recorded nowhere else, so "
            "neither count can be made"
        )
    else:
        events = [
            event
            for event in journal_events
            if not run_id or str(event.get("run_id", "")) == run_id
        ]
        decisions = sum(
            1
            for event in events
            if str(event.get("event", "")) == EVENT_SELECT and chosen_category(event) == CANDIDATE_WIDEN
        )
        refusals = sum(
            1
            for event in events
            if str(event.get("event", "")) == EVENT_SKIP
            and str(event.get("reason") or "") == SKIP_WIDEN_REFUSED
        )
    return {
        "widen_cap": cap,
        "widen_decisions": decisions,
        "widen_refusals": refusals,
        # Whether this round had a widening setting at all.  A round that never
        # had one has nothing to report under this heading.
        "active": bool(cap is not None or decisions or refusals),
        "reason": "; ".join(reasons) or None,
    }


def build_report(
    state: SidecarState,
    *,
    run_frequency: str = "monthly",
    journal_events: Sequence[Mapping[str, Any]] | None = None,
    cache_root: str | Path | None = None,
    intuition_round: Mapping[str, Any] | None = None,
    llm: Mapping[str, Any] | None = None,
    llm_reason: str = "",
    widen_cap: int | None = None,
    mechanism_shares: Mapping[str, Any] | None = None,
    embedding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Group every leaf under its branch, rank the readable ones, keep the rest.

    ``run_frequency`` is only the fallback label for a node that never named its
    own cadence; a node that chose one reports what it chose.

    ``journal_events``, ``cache_root``, ``intuition_round``, ``llm``,
    ``widen_cap``, ``mechanism_shares`` and ``embedding`` feed the sections the
    sidecar cannot answer (the readings, the data coverage, the model calls, the
    arm and the mechanism distribution).  Each is optional, and each says in its
    own section what it would have needed when it is absent.

    ``widen_cap`` is the widening setting the round was built with.  Leaving it
    out says the round had none, and the arm section then stays out of the
    rendered report.  A round that widened still has its counts printed.
    """

    nodes = state.nodes
    chains = {node_id: _chain_of(node, nodes) for node_id, node in nodes.items()}
    grouped: dict[str, list[TreeNode]] = {}
    detached: list[TreeNode] = []
    for node in nodes.values():
        if node.children:
            continue
        chain = chains[node.node_id]
        if len(chain.nodes) == 1:
            # The root itself with no children: an empty run, not a branch.
            detached.append(node)
            continue
        grouped.setdefault(chain.branch_root.node_id, []).append(node)

    branches: list[dict[str, Any]] = []
    for branch_id, leaves in grouped.items():
        branch_root = nodes[branch_id]
        branch_intuition = dict(branch_root.intuition or {})
        records = [_leaf(node, chains[node.node_id], run_frequency) for node in leaves]
        for record in records:
            # Which intuition this leaf is read under is decided in one place, so
            # the report and the viewer's card cannot answer it differently.
            chosen, source = intuition_source(record.get("intuition"), branch_intuition)
            record["intuition_id"] = chosen.get("intuition_id")
            record["intuition_title"] = chosen.get("title")
            record["intuition_source"] = source
        ranked = sorted(
            (record for record in records if _ranked(record)),
            key=lambda record: (-float(record["own_q"]), str(record["node_id"])),
        )
        unranked = [record for record in records if not _ranked(record)]
        unranked.sort(key=lambda record: str(record["node_id"]))
        for record in unranked:
            record["missing"] = _missing(nodes[str(record["node_id"])])
        branches.append(
            {
                "root_node": branch_id,
                "intuition": branch_intuition,
                "root_own_q": branch_root.own_q,
                "leaves": ranked,
                "failed_leaves": unranked,
            }
        )
    branches.sort(key=lambda branch: str(branch["root_node"]))

    attributed = sum(node.credits_charged for node in nodes.values())
    readings = build_readings(
        state,
        branches=branches,
        journal_events=journal_events,
        intuition_round=intuition_round,
        mechanism_shares=mechanism_shares,
    )
    return {
        "run_id": state.run_id,
        "sidecar_version": state.version,
        "root_id": state.root_id,
        "runs_completed": state.runs_completed,
        # The cadence a node inherits when it names none.  It is a run-level fact
        # and the sidecar does not carry it, so the viewer reads it from here
        # rather than guessing the module default.
        "rebalance_frequency": run_frequency,
        "evaluation": {
            "requested_start": state.evaluation_start,
            "requested_end": state.evaluation_end,
            "effective_start": state.effective_evaluation_start,
            "effective_end": state.effective_evaluation_end,
        },
        "credits": {
            "spent_total": state.credits_spent_total,
            # The budget the spend was measured against, and what is left of it.
            # Both are null when the sidecar does not name a budget: an old file
            # would otherwise print a balance against a total nobody chose.
            "budget": state.credit_budget,
            "remaining": (
                None
                if state.credit_budget is None or state.credits_spent_total is None
                else int(state.credit_budget) - int(state.credits_spent_total)
            ),
            "attributed_to_nodes": attributed,
            "reconciles": attributed == state.credits_spent_total,
            "rule": (
                "a node is charged when its own backtest ran; a configuration served from "
                "the evaluation cache costs nothing, and a refusal never reaches the ledger"
            ),
            "remaining_rule": (
                "budget minus spent_total, straight from the sidecar; spent_total accumulates "
                "across a continuation while the budget restarts, so a continued file can "
                "report a negative balance"
            ),
        },
        "readings": readings,
        "data_coverage": _data_coverage(cache_root),
        "llm": _llm_section(llm, llm_reason, embedding),
        # The round's own tally, including each rewritten slot's dialogue length
        # and any context truncation.  Kept here so the report can print it and
        # so a reader can check the rejection rate against the round it came from.
        "root_round": dict(intuition_round) if intuition_round is not None else None,
        "arm": _arm_section(journal_events, widen_cap, state.run_id),
        # Filled in by the run after the report is assembled, because it needs the
        # novelty memory handle and the writing happens against a live table.  The
        # key is present as ``None`` when nobody attempted it, so a reader can
        # tell "the run wrote nothing back" from "this report predates the field".
        "intuition_writeback": None,
        "node_count": len(nodes),
        "leaf_count": sum(len(branch["leaves"]) + len(branch["failed_leaves"]) for branch in branches),
        "branch_count": len(branches),
        "branches": branches,
        "detached_leaves": [
            _leaf(node, chains[node.node_id], run_frequency) for node in detached
        ],
        "statements": [
            "every Q, RankIC and gate verdict below describes the effective window",
            "ranking is per branch and truncated nowhere; the plan defers final selection",
            "a factor reported as data-available is not a factor that passed a return threshold",
            (
                "the per-factor gate column is the *factor* gate's verdict and is informational: "
                "the search admits factors on data completeness and never screens on it; the "
                "gate on a leaf's own line is the *strategy* gate of that node"
            ),
        ],
    }


# ---- rendering -------------------------------------------------------------


def _number(value: Any, places: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{float(value):.{places}f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
    return str(value)


def _metric_lines(metrics: Mapping[str, Any]) -> list[str]:
    """A flat table for the scalars and a second table for anything nested.

    ``metrics_by_year`` is a mapping of mappings, and printing it into one cell
    produced a 400-character line nobody reads.  The nested numbers are the ones
    a reader compares across years, so they get their own rows.
    """

    if not metrics:
        return ["- metrics: none on record (no backtest produced them)"]
    scalars = {key: value for key, value in metrics.items() if not isinstance(value, Mapping)}
    nested = {key: value for key, value in metrics.items() if isinstance(value, Mapping)}
    lines = ["| metric | value |", "| --- | --- |"]
    for key in sorted(scalars):
        lines.append(f"| `{key}` | {_number(scalars[key])} |")
    for key in sorted(nested):
        lines.append(f"| `{key}` | {len(nested[key])} group(s), listed below |")
    for key in sorted(nested):
        lines.append("")
        lines.append(f"`{key}`:")
        lines.append("")
        lines.append("| group | metric | value |")
        lines.append("| --- | --- | --- |")
        groups = nested[key]
        for group in sorted(groups):
            inner = groups[group]
            if isinstance(inner, Mapping):
                for name in sorted(inner):
                    lines.append(f"| {group} | `{name}` | {_number(inner[name])} |")
            else:
                lines.append(f"| {group} | value | {_number(inner)} |")
    return lines


def _critique_lines(step: Mapping[str, Any]) -> list[str]:
    critique = step.get("critique") or {}
    if not critique:
        return []
    source = str(critique.get("source") or "")
    heading = f"critique ({source})" if source else "critique"
    lines = [f"     - {heading}:"]
    if critique.get("diagnosis"):
        lines.append(f"       - diagnosis: {critique['diagnosis']}")
    evidence = critique.get("evidence") or []
    if evidence:
        lines.append(f"       - evidence: {'; '.join(str(item) for item in evidence)}")
    keeps = critique.get("must_keep") or []
    if keeps:
        lines.append(f"       - must keep: {'; '.join(str(item) for item in keeps)}")
    if critique.get("success_criterion"):
        lines.append(f"       - success criterion: {critique['success_criterion']}")
    if critique.get("confidence") is not None:
        lines.append(f"       - confidence: {_number(critique['confidence'])}")
    issues = critique.get("issues") or []
    if issues:
        lines.append(f"       - refused first ({len(issues)}): {'; '.join(str(item) for item in issues)}")
    if step.get("reading_rule"):
        lines.append(f"       - reading rule: {step['reading_rule']}")
    if step.get("factor_directive"):
        lines.append(f"     - factor directive: {step['factor_directive']}")
    if step.get("strategy_directive"):
        lines.append(f"     - strategy directive: {step['strategy_directive']}")
    return lines


def _path_lines(path: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["- path from the root:"]
    for index, step in enumerate(path, start=1):
        label = f" — {step['label']}" if step.get("label") else ""
        lines.append(
            f"  {index}. `{step['node_id']}` {step.get('kind', '')}{label}, "
            f"own Q {_number(step.get('own_q'))}"
            + ("" if step.get("measurement_valid") else " (not a usable reading)")
        )
        # Printed for every step, including the seeds that have nothing to
        # summarise: a missing line would be indistinguishable from a step whose
        # summary was dropped, and the plan asks for the path's edits by name.
        lines.append(f"     - change: {step.get('change_summary') or NO_CHANGE_SUMMARY}")
        lines.extend(_critique_lines(step))
    return lines


def _leaf_lines(index: int, leaf: Mapping[str, Any]) -> list[str]:
    lines = [
        f"### {index}. `{leaf['node_id']}` — own Q {_number(leaf['own_q'])}",
        "",
        # Only readable leaves reach this function, so the second branch is the
        # one a re-rendered older report can still hit.  It reads the same
        # constant the record's ``missing`` entry uses, so one reason never gets
        # two wordings.
        f"- measurement: {'valid' if leaf['measurement_valid'] else THIN_SAMPLE_REASON}",
        f"- gate: {'passed' if leaf['gate_passed'] else 'failed'}"
        + (f" ({', '.join(str(item) for item in leaf['gate_failures'])})" if leaf["gate_failures"] else ""),
        f"- depth: {leaf['depth']}, credits charged: {leaf['credits_charged']}",
        f"- cadence: {leaf['strategy']['rebalance_frequency']} (from {leaf['strategy']['rebalance_frequency_source']})",
        f"- intuition: `{leaf.get('intuition_id') or 'not on record'}` {leaf.get('intuition_title') or ''} "
        f"(from the {leaf.get('intuition_source', 'branch')})",
        "",
        "Factors (the gate column is the factor gate's verdict; the search does not screen on it):",
    ]
    if not leaf["factors"]:
        lines.append("- none on record")
    for factor in leaf["factors"]:
        expression = factor["expression"]
        shown = f"`{expression}`" if expression else "expression not on record"
        extras = [shown]
        if factor.get("role"):
            extras.append(f"role {factor['role']}")
        if factor["data_available"] is not None:
            extras.append(f"data_available {_number(factor['data_available'])}")
        # The sign the evaluation scored with.  Printed because a RankIC without
        # its sign is a number a reader cannot re-read: +0.02 on a factor the
        # engine multiplied by -1 is a different claim about the same data.
        if factor.get("direction") is not None:
            extras.append(f"direction {int(factor['direction']):+d}")
        if factor["rank_ic"] is not None:
            extras.append(f"rank_ic {_number(factor['rank_ic'])}")
        if factor["rank_icir"] is not None:
            extras.append(f"rank_icir {_number(factor['rank_icir'])}")
        gate_status = factor.get("gate_status")
        failures = factor.get("gate_failures") or ()
        if gate_status:
            extras.append(
                f"factor gate {gate_status}"
                + (f" ({', '.join(str(item) for item in failures)})" if failures else "")
            )
        else:
            extras.append("factor gate not on record")
        skipped = factor.get("gate_skipped") or ()
        if skipped:
            extras.append(f"gate skipped {', '.join(str(item) for item in skipped)}")
        line = f"- `{factor['name']}`: {', '.join(extras)}"
        if factor.get("hypothesis"):
            line += f" -- {factor['hypothesis']}"
        lines.append(line)
    strategy = leaf["strategy"]
    lines.append("")
    # The name is only printed when an agent gave one, so the line for a declared
    # seed -- a structure with no strategy agent behind it -- keeps its old shape.
    named = f"Strategy: {strategy['name']}, " if strategy.get("name") else "Strategy: "
    lines.append(
        f"{named}top_n {strategy['top_n']}, weighting {strategy['weighting']}, "
        f"weight_cap {_number(strategy['weight_cap'])}, "
        f"gate layers {len(strategy['gating_layers'])}, factors {strategy['factor_count']}"
    )
    signal = {
        key: value
        for key, value in (strategy.get("signal") or {}).items()
        if value != _SIGNAL_DEFAULTS.get(key)
    }
    if signal:
        rendered = ", ".join(f"{key}={_number(value)}" for key, value in sorted(signal.items()))
        lines.append(f"- signal: {rendered}")
    else:
        lines.append("- signal: every transform at its default")
    lines.append("")
    lines.extend(_metric_lines(leaf.get("metrics") or {}))
    lines.append("")
    lines.extend(_path_lines(leaf.get("path") or ()))
    lines.append("")
    return lines


def _failed_lines(index: int, leaf: Mapping[str, Any]) -> list[str]:
    lines = [
        f"#### {index}. `{leaf['node_id']}` — no ranking",
        "",
        f"- error: {leaf.get('error') or 'none recorded'}",
        f"- missing: {', '.join(leaf.get('missing') or []) or 'nothing named'}",
        f"- depth: {leaf['depth']}, credits charged: {leaf['credits_charged']}",
        f"- factors: {', '.join(leaf['factor_names']) or 'none'}",
        "",
    ]
    lines.extend(_path_lines(leaf.get("path") or ()))
    lines.append("")
    return lines


def _reading_lines(readings: Mapping[str, Any]) -> list[str]:
    """The plan's seven readings, one table, then a line per null.

    A reading that could not be computed keeps its row -- with an em dash for the
    value -- and gets a bullet underneath saying what was missing.  Dropping the
    row would let a reader count six readings and never notice one had no
    source, which is the failure mode the table exists to prevent.
    """

    if not readings:
        return []
    lines = ["## Readings", "", "| reading | value | basis |", "| --- | --- | --- |"]
    missing: list[str] = []
    mechanism: Mapping[str, Any] | None = None
    # In the order plan 6.6 lists them, not alphabetically: a reader comparing two
    # rounds reads down the same column position, and the caller built the
    # mapping in that order.
    for name in readings:
        reading = readings[name] or {}
        value = reading.get("value")
        basis = str(reading.get("basis") or "")
        if name == "mechanism_coverage" and reading.get("families") is not None:
            mechanism = reading
        if value is None:
            lines.append(f"| `{name}` | — | not computed |")
            missing.append(f"- `{name}`: {reading.get('reason') or 'no reason recorded'}")
            continue
        # Counts are printed as counts; ratios keep four places.  An int that was
        # rounded to "1.0000" would read as a ratio.
        shown = str(int(value)) if isinstance(value, int) and not isinstance(value, bool) else f"{float(value):.4f}"
        lines.append(f"| `{name}` | {shown} | {basis} |")
    lines.append("")
    if missing:
        lines.extend(missing)
        lines.append("")
    if mechanism is not None:
        lines.extend(_mechanism_lines(mechanism))
    return lines


def _mechanism_lines(reading: Mapping[str, Any]) -> list[str]:
    """The twelve families' shares, then the ones outside the reference list.

    The table row only carries the count of families seen; the distribution is
    what a reader needs to know which mechanism has been mined to death.  The
    outside list is separate on purpose (plan 7.4「报告里单列」): a label nobody
    defined is evidence about the proposal layer, and folding it into a named
    family would report a coverage that does not exist.
    """

    total = int(reading.get("total_records") or 0)
    families = reading.get("families") or ()
    outside = reading.get("outside") or ()
    if not total or not families:
        return []
    lines = ["### Mechanism families", ""]
    lines.append(
        f"Cumulative over all {total} memory record(s); the shares sum to "
        f"{float(reading.get('share_sum') or 0.0):.1%} because a record may carry 2-4 tags."
    )
    lines.append("")
    lines.append("| family | share | records |")
    lines.append("| --- | --- | --- |")
    for row in families:
        lines.append(
            f"| `{row.get('tag')}` ({row.get('name')}) | {float(row.get('share') or 0.0):.1%} | "
            f"{int(row.get('count') or 0)} |"
        )
    lines.append("")
    if outside:
        rendered = "、".join(
            f"`{row.get('tag')}` {float(row.get('share') or 0.0):.1%}（{int(row.get('count') or 0)}）"
            for row in outside
        )
        lines.append(f"- families outside the reference list: {rendered}")
    else:
        lines.append("- families outside the reference list: none")
    lines.append("")
    return lines


def _coverage_lines(coverage: Mapping[str, Any]) -> list[str]:
    lines = ["## Data coverage", ""]
    cache_root = coverage.get("cache_root")
    lines.append(f"- cache root: {cache_root if cache_root else 'not named by the run'}")
    universe = coverage.get("universe")
    if isinstance(universe, Mapping):
        count = universe.get("symbol_count")
        window = f"{universe.get('start') or '?'} to {universe.get('end') or '?'}"
        index_code = universe.get("index_code")
        suffix = f" ({index_code})" if index_code else ""
        lines.append(f"- universe: {count} names{suffix}, {window}")
        rule = universe.get("universe_rule")
        if rule:
            lines.append(f"- universe rule: {rule}")
        membership = universe.get("membership")
        if isinstance(membership, Mapping):
            daily = membership.get("daily_file")
            intervals = membership.get("intervals_file")
            daily_rows = membership.get("daily_rows")
            interval_rows = membership.get("intervals_rows")
            lines.append(
                f"- daily index membership: `{daily}` ({daily_rows if daily_rows is not None else 'not present'})"
                f" and `{intervals}` ({interval_rows if interval_rows is not None else 'not present'})"
                " -- reported as a fact about the index, not applied as a filter"
            )
    manifest = coverage.get("coverage_report")
    if manifest:
        lines.append(f"- coverage report: `{manifest}`")
    shortfall = coverage.get("shortfall")
    if shortfall is None:
        lines.append(f"- fields below the builder's threshold: not available — {coverage.get('reason') or 'no reason recorded'}")
        lines.append("")
        return lines
    threshold = coverage.get("threshold")
    suffix = f" (builder's threshold {threshold})" if threshold is not None else ""
    if not shortfall:
        lines.append(f"- fields below the builder's threshold: none{suffix}")
        lines.append("")
        return lines
    lines.append(f"- fields below the builder's threshold ({len(shortfall)}){suffix}:")
    for item in shortfall:
        lines.append(f"  - `{item}`")
    lines.append("")
    return lines


def _llm_lines(llm: Mapping[str, Any]) -> list[str]:
    """The model-call guards, the dedup bypass and the embedding endpoint.

    Printed even when nothing was counted, because "no guard was installed" is
    the answer to the question this section asks; a missing section would look
    like a report from before the field existed.

    The counted and uncounted columns are printed as two lines rather than one
    total: the ceiling applies to the first only (plan 7a), and a summed number
    would hide which one it was applied to.
    """

    if not llm:
        return []
    lines = ["## Model calls", ""]
    calls = llm.get("calls")
    if calls is None:
        lines.append(f"- not guarded: {llm.get('reason') or 'no reason recorded'}")
        lines.append("")
        return lines
    ceiling = "ceiling reached" if llm.get("hit_limit") else "below the ceiling"
    lines.append(f"- search calls: {calls} of a {llm.get('limit')}-call ceiling ({ceiling})")
    lines.append(f"- refused at the ceiling: {llm.get('limit_hits')}")
    lines.append(
        f"- novelty calls (not counted against the ceiling): {llm.get('uncounted_calls')} "
        f"({llm.get('uncounted_cache_hits')} served from the cache)"
    )
    cache_path = llm.get("cache_path")
    where = f"file `{cache_path}`" if cache_path else "kept in memory only (the run named no cache directory)"
    lines.append(
        f"- prompt cache: {llm.get('cache_hits')} hits, {llm.get('cache_misses')} misses, "
        f"{llm.get('cache_entries')} entries, {where}"
    )
    lines.append(
        f"- timeouts: {llm.get('timeouts')} "
        f"(ceiling {_number(llm.get('timeout_seconds'), places=1)}s per call)"
    )
    by_method = llm.get("calls_by_method") or {}
    if by_method:
        rendered = ", ".join(f"{name} {count}" for name, count in sorted(by_method.items()))
        lines.append(f"- by call shape (search): {rendered}")
    uncounted_by_method = llm.get("uncounted_by_method") or {}
    if uncounted_by_method:
        rendered = ", ".join(f"{name} {count}" for name, count in sorted(uncounted_by_method.items()))
        lines.append(f"- by call shape (novelty): {rendered}")
    embedding = llm.get("embedding")
    if embedding is None:
        lines.append("- embedding: not measured (no embedding client was built in this run)")
    else:
        lines.append(
            f"- embedding: {embedding.get('calls')} request(s), {embedding.get('batches')} batch(es), "
            f"{embedding.get('texts_sent')} text(s), {embedding.get('cache_hits')} cache hit(s), "
            f"{embedding.get('retries')} retr(ies), {embedding.get('failures')} failure(s) "
            f"(model {embedding.get('model')}, {embedding.get('batch_size')} per batch max)"
        )
    if llm.get("reason"):
        lines.append(f"- note: {llm['reason']}")
    if llm.get("reconciles") is False:
        lines.append(
            f"> The guard's counters do not close: {llm.get('cache_misses')} cache misses against "
            f"{calls} search calls plus {llm.get('limit_hits')} refusals plus "
            f"{llm.get('uncounted_calls')} novelty calls. The search call count is the number the "
            "ceiling was applied to; read the other two with that in mind."
        )
    lines.append("")
    return lines


def _round_lines(intuition_round: Mapping[str, Any] | None) -> list[str]:
    """The redirect dialogues: how many rounds each slot used, and truncation.

    Plan 9 asks the report to say how many conversation rounds a slot took and
    whether the context was cut.  Both numbers come from the round's own record;
    the turns themselves live in the journal, where a reader chasing a specific
    slot can find them.

    A truncation is printed as the number of rounds that were dropped, not as a
    warning: "context truncated" without a count leaves a reader unable to tell
    whether one round or all of them went missing.
    """

    if not intuition_round:
        return []
    contexts = intuition_round.get("contexts") or ()
    if not contexts:
        return []
    lines = ["## Rewrite dialogue", ""]
    for context in contexts:
        outcome = "accepted" if context.get("accepted") else "dropped"
        line = (
            f"- slot {int(context.get('slot') or 0)}: {int(context.get('rounds') or 0)} round(s), "
            f"{outcome}"
        )
        truncated = int(context.get("truncated_rounds") or 0)
        if truncated:
            line += f"; 上下文已截断，丢弃了最早 {truncated} 轮"
        lines.append(line)
    lines.append("")
    return lines


def _arm_is_active(arm: Mapping[str, Any]) -> bool:
    """Whether the arm section has anything to report.

    A report written by this build carries ``active``: it says whether the round
    had a widening setting or widened anything.  A report written before that
    field existed carries no flag and keeps the section it was written with.
    """

    if "active" in arm:
        return bool(arm["active"])
    return True


def _arm_lines(arm: Mapping[str, Any]) -> list[str]:
    """The arm and its two counts, printed even when nothing was counted."""

    if not arm:
        return []
    if not _arm_is_active(arm):
        # A leaf-only round has no widening to report, and the heading would
        # answer a question this round never asked.
        return []
    lines = ["## Arm", ""]
    cap = arm.get("widen_cap")
    lines.append(
        "- widen cap: not recorded"
        if cap is None
        else f"- widen cap: {cap} extra batch(es) per internal node (0 is the plan's leaf-only rule)"
    )
    decisions = arm.get("widen_decisions")
    lines.append(
        "- hops that bought another batch: not counted"
        if decisions is None
        else f"- hops that bought another batch: {decisions}"
    )
    refusals = arm.get("widen_refusals")
    lines.append(
        "- widening withdrawn after repeated failure: not counted"
        if refusals is None
        else f"- widening withdrawn after repeated failure: {refusals}"
    )
    if arm.get("reason"):
        lines.append(f"- note: {arm['reason']}")
    lines.append("")
    return lines


def _writeback_lines(writeback: Mapping[str, Any]) -> list[str]:
    """What the run wrote back into the intuition table, and what it did not.

    The section is printed whenever a write-back was attempted, even if nothing
    was written: "no novelty memory on this run" is the answer to the question
    the section asks, and a missing section would look like a report from before
    the field existed.
    """

    if not writeback:
        return []
    written = writeback.get("written") or []
    skipped = writeback.get("skipped") or []
    errors = writeback.get("errors") or []
    lines = ["## Intuition write-back", ""]
    lines.append(f"- source: {writeback.get('source') or 'not recorded'}")
    for item in written:
        lines.append(
            f"- written `{item['intuition_id']}`: best Q {_number(item.get('best_q'))} from "
            f"`{item.get('node_id')}`, gate {'passed' if item.get('gate_passed') else 'failed'}"
        )
    for item in skipped:
        named = item.get("intuition_id") or item.get("root_node") or "?"
        lines.append(f"- skipped `{named}`: {item.get('reason')}")
    for item in errors:
        lines.append(f"- failed `{item.get('intuition_id')}`: {item.get('error')}")
    lines.append("")
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the dictionary as the human-readable report."""

    evaluation = report.get("evaluation") or {}
    credits = report.get("credits") or {}
    lines = [
        f"# Search run `{report.get('run_id', '')}`",
        "",
        f"- sidecar version {report.get('sidecar_version')}, runs completed {report.get('runs_completed')}, "
        f"root `{report.get('root_id')}`",
        f"- window: requested {evaluation.get('requested_start') or '?'} to {evaluation.get('requested_end') or '?'}, "
        f"effective {evaluation.get('effective_start') or '?'} to {evaluation.get('effective_end') or '?'}",
        f"- nodes {report.get('node_count')}, branches {report.get('branch_count')}, leaves {report.get('leaf_count')}",
        f"- credits: {credits.get('spent_total')} spent in total, "
        f"{credits.get('attributed_to_nodes')} attributed to nodes "
        f"({'reconciled' if credits.get('reconciles') else 'NOT reconciled — see the note below'})",
        f"- budget: {credits.get('budget') if credits.get('budget') is not None else 'not recorded'}, "
        f"remaining {credits.get('remaining') if credits.get('remaining') is not None else 'unknown'}",
        "",
    ]
    if not credits.get("reconciles"):
        lines.append(
            "> The per-node credits do not add up to the run total. Either the sidecar predates the "
            "per-node record, or a spend happened outside a node's backtest. The run total is the "
            "number to trust; the per-leaf figures are the ones to read with care."
        )
        lines.append("")
    # Before the readings and before any branch: which side of the AB a round sat
    # on is a fact of the same kind as its window and its budget, and a reader
    # comparing two reports should not have to reach the ranking -- or the end of
    # the file -- to find out whether this one had the second arm switched on.
    lines.extend(_arm_lines(report.get("arm") or {}))
    for statement in report.get("statements") or ():
        lines.append(f"> {statement}")
    lines.append("")
    lines.extend(_reading_lines(report.get("readings") or {}))
    lines.extend(_coverage_lines(report.get("data_coverage") or {}))
    lines.extend(_llm_lines(report.get("llm") or {}))
    lines.extend(_round_lines(report.get("root_round")))
    lines.extend(_writeback_lines(report.get("intuition_writeback") or {}))

    for branch_index, branch in enumerate(report.get("branches") or (), start=1):
        intuition = branch.get("intuition") or {}
        title = str(intuition.get("title") or branch.get("root_node"))
        lines.append(f"## Branch {branch_index} — {title}")
        lines.append("")
        if intuition.get("intuition_id"):
            lines.append(f"- intuition id: `{intuition['intuition_id']}`")
        if intuition.get("thesis"):
            lines.append(f"- thesis: {intuition['thesis']}")
        if intuition.get("mechanism"):
            lines.append(f"- mechanism: {intuition['mechanism']}")
        tags = intuition.get("mechanism_tags") or []
        if tags:
            lines.append(f"- mechanism tags: {', '.join(str(tag) for tag in tags)}")
        lines.append(
            f"- branch root: `{branch.get('root_node')}`, own Q {_number(branch.get('root_own_q'))}"
        )
        ranked = branch.get("leaves") or []
        failed = branch.get("failed_leaves") or []
        lines.append(f"- leaves: {len(ranked)} ranked, {len(failed)} without a ranking")
        lines.append("")
        if not ranked and not failed:
            lines.append("No leaf hangs from this branch.")
            lines.append("")
        for index, leaf in enumerate(ranked, start=1):
            lines.extend(_leaf_lines(index, leaf))
        if failed:
            lines.append(f"### Failed leaves ({len(failed)})")
            lines.append("")
            lines.append("Listed after the ranked leaves and outside the ranking: a leaf with no reading has no place in an order.")
            lines.append("")
            for index, leaf in enumerate(failed, start=1):
                lines.extend(_failed_lines(index, leaf))

    detached = report.get("detached_leaves") or []
    if detached:
        lines.append("## Leaves outside any branch")
        lines.append("")
        for index, leaf in enumerate(detached, start=1):
            lines.extend(_failed_lines(index, {**leaf, "missing": _missing_from_record(leaf)}))
    return "\n".join(lines).rstrip() + "\n"


def _missing_from_record(leaf: Mapping[str, Any]) -> list[str]:
    """What stopped this leaf from being ranked, read off the record itself.

    Used for the leaves that hang from no branch: they are built by the same
    ``_leaf`` helper and so carry the same fields, but they never pass through
    the ranking loop that stamps ``missing`` onto a record.
    """

    missing: list[str] = []
    if leaf.get("own_q") is None:
        missing.append("own_q")
    elif not leaf.get("measurement_valid"):
        missing.append(THIN_SAMPLE_REASON)
    if not leaf.get("metrics"):
        missing.append("metrics")
    if not leaf.get("evaluated"):
        missing.append("backtest (never ran)")
    return missing


# ---- writing ---------------------------------------------------------------


def write_report(directory: str | Path, report: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write ``report.json`` and ``run_report.md`` beside the sidecar.

    Each file is written under a temporary name and then replaced, so an
    interrupted write leaves the previous report readable rather than half a
    file that parses as neither JSON nor Markdown.
    """

    json_target = report_json_path(directory)
    markdown_target = report_markdown_path(directory)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_temporary = json_target.with_suffix(".json.tmp")
    json_temporary.write_text(
        json.dumps(dict(report), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    json_temporary.replace(json_target)
    markdown_temporary = markdown_target.with_suffix(".md.tmp")
    markdown_temporary.write_text(render_markdown(report), encoding="utf-8")
    markdown_temporary.replace(markdown_target)
    return json_target, markdown_target
