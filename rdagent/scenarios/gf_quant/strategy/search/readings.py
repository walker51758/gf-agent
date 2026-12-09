"""The seven readings plan 6.6 asks every round's report to carry.

They exist because the search is otherwise a black box: a tree that found nothing
and a tree that was never able to look produce the same empty ranking.  Each of
these numbers separates those two cases, and each one is computed from what this
run actually recorded -- the sidecar's nodes, the journal's selection events and
the root round's duplicate verdicts -- never from a constant.

Every reading is a dictionary of three keys:

* ``value`` -- the number, or ``None`` when this run cannot support it;
* ``basis`` -- how it was computed, in the definition's own terms: how many
  decisions, which nodes, which arithmetic.  A ratio always names its numerator
  and denominator, so a 100% built on one sample cannot be read as a stable one;
* ``reason`` -- present only when ``value`` is ``None``: what was missing.

Nothing is defaulted and nothing is clamped.  A denominator of zero produces
``None`` and a reason rather than a 0, because a 0 reads as "measured, and the
answer was none" -- which for the decision rate would mean "the walk never took
the better child", the opposite of "the walk never had a choice".

Two of the readings have a definition with a sharp edge, and the edge is decided
here once:

* a *decision* is a hop where a child was actually taken.  The journal also emits
  ``select`` events for hops that were refused (every sibling terminal or already
  tried); those are not choices between siblings and cannot be counted either
  way;
* the siblings that *participate* in a comparison are the ones that could be
  taken, i.e. the non-terminal children.  A terminal child is not compared with
  -- the engine skips it and its ``margin`` does too -- so a decision whose only
  unmeasured sibling is terminal is still a decision.

A third edge belongs to the same family.  A number the evaluator wrote and then
withheld is not a reading: it takes no part in a comparison, and a hop that had
one is excluded under its own name.
"""

from __future__ import annotations

import statistics
from typing import Any, Mapping, Sequence

from rdagent.scenarios.gf_quant.strategy.search.journal import (
    CANDIDATE_WIDEN,
    EVENT_RUN_END,
    EVENT_SELECT,
)
from rdagent.scenarios.gf_quant.strategy.search.sidecar import SidecarState
from rdagent.scenarios.gf_quant.strategy.search.tree import TreeNode

#: Plan 6.6: an expansion "bought" something when the child's own Q beats the
#: parent's by more than this.  The margin is the plan's number, not a choice
#: made here -- a strict inequality, so a child that merely matched its parent
#: does not count as an improvement.
IMPROVEMENT_MARGIN = 0.005


def build_readings(
    state: SidecarState,
    *,
    branches: Sequence[Mapping[str, Any]],
    journal_events: Sequence[Mapping[str, Any]] | None = None,
    intuition_round: Mapping[str, Any] | None = None,
    mechanism_shares: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """All seven, in the order plan 6.6 lists them.

    ``branches`` is the report's own branch structure, so the gate-pass rate is
    computed over exactly the leaves the ranking above prints -- a leaf that was
    excluded from the ranking for having no usable reading is not in that
    population, and this function does not re-derive the rule.

    ``journal_events`` may hold several runs (the journal is appended to across a
    continuation); only events carrying this state's ``run_id`` are read.
    ``intuition_round`` is the root round's own tally, ``{"generated": n,
    "duplicates": m}``; ``None`` when the run had no agent round to report.

    ``mechanism_shares`` is the library's family distribution -- the same table
    the judge's prompt renders.  ``None`` when the run had no memory to read.
    """

    events = tuple(journal_events or ())
    decisions, select_total, skipped = _decisions(events, state.run_id)
    return {
        "q_decision_rate": _decision_rate(decisions, select_total, skipped),
        "sibling_q_range_median": _sibling_range(decisions, select_total, skipped),
        "improvement_rate": _improvement_rate(state.nodes),
        "gate_pass_rate": _gate_pass_rate(branches),
        "mechanism_coverage": _mechanism_coverage(mechanism_shares),
        "duplicate_rejection_rate": _duplicate_rate(intuition_round),
        "credit_efficiency": _credit_efficiency(state, events),
    }


# ---- the selection journal --------------------------------------------------


def chosen_category(event: Mapping[str, Any]) -> str:
    """Which kind of candidate the hop took, as the event records it.

    ``chosen_category`` is the event's own answer; the winner's entry is the
    fallback for a journal written before that field existed.  Two readers count
    the widen hops -- the decision rate, which leaves them out, and the report's
    arm section, which reports how many there were -- and they have to count the
    same events, so the rule lives here once.
    """

    chosen = event.get("chosen")
    return str(
        event.get("chosen_category")
        or (chosen.get("category") if isinstance(chosen, Mapping) else "")
        or ""
    )


def _row_usable(row: Mapping[str, Any]) -> bool:
    """Whether this row's own Q may be read.

    A row written by a current run says so itself: ``measurement_valid`` is
    False when the evaluator measured a number the sample cannot carry, and such
    a number is not a reading, so it cannot take part in a comparison.

    A row written before that field existed does not carry it, and it is read
    the way it was read before: a Q that is there is a Q that counts.
    """

    return row.get("measurement_valid") is not False


def _decisions(
    events: Sequence[Mapping[str, Any]],
    run_id: str,
) -> tuple[list[tuple[float, list[float]]], int, dict[str, int]]:
    """Every hop this run took, as (chosen own Q, every participant's own Q).

    The third return value counts what was excluded and why, so the basis string
    can say "17 of 24 select events" instead of implying the journal held 17.

    A hop that took the widen arm is not a decision between siblings: it bought
    the fork another batch, and the row that won it carries the *fork's* own Q
    rather than a child's.  Those events are counted under ``widen`` and left out
    of both the rate and the spread -- there was no pair of competing readings to
    put on either side of the comparison.  The same exclusion is applied to the
    candidate list before the siblings are read, because a widen row that lost
    still sat in the list with its parent's Q and would otherwise widen the
    "every sibling's Q" the decision is scored against.

    A sibling whose measurement the evaluator withheld is excluded as well, and
    under its own name.
    """

    decisions: list[tuple[float, list[float]]] = []
    total = 0
    skipped = {
        "refused": 0,
        "single_sibling": 0,
        "missing_q": 0,
        "unusable_q": 0,
        "truncated": 0,
        "widen": 0,
    }
    for event in events:
        if str(event.get("event", "")) != EVENT_SELECT:
            continue
        if run_id and str(event.get("run_id", "")) != run_id:
            continue
        total += 1
        chosen = event.get("chosen")
        if not isinstance(chosen, Mapping):
            # A hop that was refused: the journal records it so a reader can tell
            # "no children" from "no reachable child", but no child was chosen.
            skipped["refused"] += 1
            continue
        if chosen_category(event) == CANDIDATE_WIDEN:
            skipped["widen"] += 1
            continue
        if event.get("candidates_truncated"):
            # The event carries a slice of the siblings.  A rate computed on a
            # slice would call the best of a listed subset "the best sibling".
            skipped["truncated"] += 1
            continue
        candidates = [
            item
            for item in event.get("candidates") or ()
            if isinstance(item, Mapping) and str(item.get("category") or "") != CANDIDATE_WIDEN
        ]
        participating = [item for item in candidates if not item.get("terminal")]
        if len(participating) < 2:
            skipped["single_sibling"] += 1
            continue
        own_qs = [item.get("own_q") for item in participating]
        if any(value is None for value in own_qs):
            skipped["missing_q"] += 1
            continue
        if any(not _row_usable(item) for item in participating):
            # The number is there and the evaluator said the sample cannot carry
            # it.  Comparing it would score a hop on a reading nobody may read.
            skipped["unusable_q"] += 1
            continue
        values = [float(value) for value in own_qs]
        chosen_q = chosen.get("own_q")
        if chosen_q is None or float(chosen_q) not in values:
            # The taken child carries no reading, or is not one of the siblings
            # that were compared (a terminal child, or a journal that disagrees
            # with the tree).  Either way there is no comparison to score, and
            # counting it as a loss would invent one.
            skipped["missing_q"] += 1
            continue
        if not _row_usable(chosen):
            skipped["unusable_q"] += 1
            continue
        decisions.append((float(chosen_q), values))
    return decisions, total, skipped


def _exclusion_note(skipped: Mapping[str, int]) -> str:
    labels = (
        ("refused", "refused hop(s) with no live child"),
        ("single_sibling", "hop(s) with a single live sibling"),
        ("missing_q", "hop(s) with an unmeasured sibling"),
        # A number the evaluator wrote and then withheld.  It is named apart from
        # an unmeasured sibling: one is a reading nobody may read, the other is
        # no reading at all.
        ("unusable_q", "hop(s) with a sibling whose measurement may not be read"),
        ("truncated", "hop(s) with a truncated candidate list"),
        # Named in the reader's terms: what the hop bought, and the fact that it
        # is outside the rate.  A count listed without that says "dropped", which
        # is the opposite of the truth -- the widen arm is deliberately not a
        # sibling comparison, not a comparison that failed.
        ("widen", "choice(s) that bought another batch (widen arm), outside the decision rate"),
    )
    parts = [f"{skipped[key]} {label}" for key, label in labels if skipped.get(key)]
    return "; excluded: " + ", ".join(parts) if parts else ""


def _no_decisions(
    total: int,
    skipped: Mapping[str, int],
    consequence: str,
) -> tuple[str, str]:
    """The basis and the reason for "this run made no decision to read".

    Two different situations produce it and they are not interchangeable: a
    journal with no select event at all (not supplied, or a run that never
    descended a fork), and a journal whose every hop failed to compare two
    measured siblings.  The basis says which.
    """

    if total == 0:
        return (
            "0 select events in this run",
            "the journal holds no select event for this run -- it was not supplied, or the "
            "run never descended a fork -- so " + consequence,
        )
    return (
        f"0 of {total} select events in this run were decisions" + _exclusion_note(skipped),
        "no hop in this run compared two or more measured siblings, so " + consequence,
    )


def _decision_rate(
    decisions: Sequence[tuple[float, list[float]]],
    total: int,
    skipped: Mapping[str, int],
) -> dict[str, Any]:
    if not decisions:
        basis, reason = _no_decisions(
            total, skipped, "the share of decisions that took the better child cannot be stated"
        )
        return {"value": None, "basis": basis, "reason": reason}
    wins = 0
    for chosen_q, sibling_qs in decisions:
        # One copy of the winner's own value comes out, not every copy: a sibling
        # that happens to hold the same Q is a tie with the winner and has to
        # make the comparison fail.
        others = list(sibling_qs)
        others.remove(chosen_q)
        if all(chosen_q > other for other in others):
            wins += 1
    return {
        "value": wins / len(decisions),
        "basis": (
            f"{wins}/{len(decisions)} decisions where the taken child's own Q was strictly "
            f"above every sibling's ({len(decisions)} of {total} select events in this run)"
            + _exclusion_note(skipped)
        ),
        "reason": None,
    }


def _sibling_range(
    decisions: Sequence[tuple[float, list[float]]],
    total: int,
    skipped: Mapping[str, int],
) -> dict[str, Any]:
    if not decisions:
        basis, reason = _no_decisions(
            total, skipped, "the spread of a set that was never compared is not a measurement"
        )
        return {"value": None, "basis": basis, "reason": reason}
    ranges = [max(sibling_qs) - min(sibling_qs) for _chosen_q, sibling_qs in decisions]
    return {
        "value": float(statistics.median(ranges)),
        "basis": (
            f"median of {len(ranges)} sibling spread(s) (max own Q minus min own Q per "
            f"decision, across {total} select events)"
            + _exclusion_note(skipped)
        ),
        "reason": None,
    }


# ---- the tree ---------------------------------------------------------------


def _improvement_rate(nodes: Mapping[str, TreeNode]) -> dict[str, Any]:
    """How often an expansion gained something over the node it came from.

    An edge counts only when both of its ends carry a reading worth ranking.
    A gain measured on a reading the evaluator withheld is not a gain: it is a
    difference between two numbers nobody may quote.
    """

    pairs = 0
    improved = 0
    for node in nodes.values():
        parent = nodes.get(node.parent) if node.parent is not None else None
        if parent is None:
            continue
        if node.own_q is None or parent.own_q is None:
            continue
        if not node.has_valid_q or not parent.has_valid_q:
            continue
        pairs += 1
        if float(node.own_q) - float(parent.own_q) > IMPROVEMENT_MARGIN:
            improved += 1
    if not pairs:
        return {
            "value": None,
            "basis": "0 parent/child pairs carry a usable own Q on both ends",
            "reason": (
                "no edge in the tree has a reading that may be read at both ends, so no "
                "expansion can be said to have gained or lost anything"
            ),
        }
    return {
        "value": improved / pairs,
        "basis": (
            f"{improved}/{pairs} parent/child pairs where the child's own Q beat the "
            f"parent's by more than {IMPROVEMENT_MARGIN}"
        ),
        "reason": None,
    }


def _gate_pass_rate(branches: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ranked = [leaf for branch in branches for leaf in branch.get("leaves") or ()]
    if not ranked:
        return {
            "value": None,
            "basis": "0 leaves took a place in any branch's ranking",
            "reason": (
                "no leaf had a usable reading, so there is no ranked population to pass "
                "the strategy gate over"
            ),
        }
    passed = sum(1 for leaf in ranked if leaf.get("gate_passed"))
    return {
        "value": passed / len(ranked),
        "basis": (
            f"{passed}/{len(ranked)} ranked leaves passed the strategy gate "
            f"(across {len(branches)} branch(es); unranked leaves are not in this population)"
        ),
        "reason": None,
    }


def _mechanism_coverage(shares: Mapping[str, Any] | None) -> dict[str, Any]:
    """Which mechanism families the project has actually mined, and how heavily.

    This used to count distinct tags across the run's own nodes, which answered
    "how many labels did this tree use" -- a number that says nothing about
    where the library is crowded and cannot be compared between runs that
    invented different labels.  What it reports now is the twelve-family
    distribution over the whole memory table: the same percentages the judge is
    shown, so a reader can check the agent against its own inputs.

    ``value`` is how many of the twelve families appear at all.  The shares are
    in ``families`` / ``outside`` / ``share_sum`` as well as the basis text: the
    table cell keeps the count, the block under it prints the distribution, and
    families outside the reference list are listed separately rather than dropped
    or folded into a neighbour (they are 60 of the 72 labels in the current
    library, so dropping them would misreport most of it).
    """

    if not shares:
        return {
            "value": None,
            "basis": "no mechanism share table was supplied",
            "reason": (
                "the run reported no intuition memory, so there is no library to take "
                "the family distribution over"
            ),
        }
    total = int(shares.get("total_records") or 0)
    families = [dict(row) for row in (shares.get("families") or ())]
    outside = [dict(row) for row in (shares.get("outside") or ())]
    if total <= 0:
        return {
            "value": None,
            "basis": "0 records in the intuition memory",
            "reason": "the memory table is empty, so no family has a share",
            "families": families,
            "outside": outside,
            "share_sum": 0.0,
            "total_records": 0,
        }
    covered = [row for row in families if int(row.get("count") or 0) > 0]
    share_sum = float(shares.get("share_sum") or 0.0)
    return {
        "value": len(covered),
        "basis": (
            f"{len(covered)} of {len(families)} families appear across {total} memory record(s); "
            f"the twelve shares sum to {share_sum:.1%} because a record may carry 2-4 tags"
        ),
        "reason": None,
        "families": families,
        "outside": outside,
        "share_sum": share_sum,
        "total_records": total,
    }


# ---- the round and the budget ----------------------------------------------


def _duplicate_rate(intuition_round: Mapping[str, Any] | None) -> dict[str, Any]:
    """The share of this round's drafts the novelty gate refused.

    The value is the share that *stay* duplicate after their rewrites -- the
    figure the round paid for: a slot the gate turned into a different mechanism
    is not a loss, however many attempts it took.  The basis also carries how
    many the gate called duplicate on the first pass, when the source reported
    it, because the two numbers answer different questions -- the first says how
    good the proposals are, the second says how much there was to block -- and a
    reader comparing rounds needs both to tell "better ideas" from "looser gate".
    """

    if intuition_round is None:
        return {
            "value": None,
            "basis": "no root round reported for this run",
            "reason": (
                "the proposal source ran no intuition round (no model backend, or the "
                "declared panels), so there was nothing to judge as a duplicate"
            ),
        }
    generated = intuition_round.get("generated")
    duplicates = intuition_round.get("duplicates")
    if generated is None or duplicates is None:
        return {
            "value": None,
            "basis": f"round tally incomplete: generated={generated!r}, duplicates={duplicates!r}",
            "reason": "the round did not report both counts, so the ratio has no denominator",
        }
    generated = int(generated)
    duplicates = int(duplicates)
    if generated <= 0:
        return {
            "value": None,
            "basis": f"{duplicates} duplicate(s) of {generated} generated",
            "reason": "the round generated no intuition, so the rejection rate is undefined",
        }
    first_pass = intuition_round.get("first_pass_duplicates")
    if first_pass is None:
        detail = (
            f"{duplicates}/{generated} drafts stayed duplicate after their rewrite; the source "
            "did not report how many were judged duplicate on the first pass"
        )
    else:
        detail = (
            f"{int(first_pass)}/{generated} judged duplicate on the first pass, "
            f"{duplicates} still duplicate after the rewrite"
        )
    return {
        "value": duplicates / generated,
        "basis": f"{detail} (this run's root round)",
        "reason": None,
    }


def _run_spend(
    state: SidecarState,
    events: Sequence[Mapping[str, Any]],
) -> tuple[int | None, str]:
    """What this run spent, and where the number came from.

    The sidecar's ``credits_spent_total`` is cumulative across a continuation
    (runs accumulate, the budget restarts), so it is only this run's spend when
    the file holds a single finished run.  The journal's ``run_end`` event carries
    the ledger of the run that wrote it, which is the number the definition wants;
    the sidecar is the fallback and says so in the basis.
    """

    for event in events:
        if str(event.get("event", "")) != EVENT_RUN_END:
            continue
        if state.run_id and str(event.get("run_id", "")) != state.run_id:
            continue
        credits = event.get("credits")
        if isinstance(credits, Mapping) and credits.get("spent") is not None:
            return int(credits["spent"]), "this run's ledger, from the journal's run_end event"
    if int(state.runs_completed) == 1:
        return (
            int(state.credits_spent_total),
            "the sidecar's spend total, which is this run's because the file holds one run",
        )
    return None, ""


def _credit_efficiency(
    state: SidecarState,
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    best: float | None = None
    measured = 0
    for node in state.nodes.values():
        if node.own_q is None or not node.measurement_valid:
            continue
        measured += 1
        value = float(node.own_q)
        if best is None or value > best:
            best = value
    if best is None:
        return {
            "value": None,
            "basis": "0 nodes carry a usable own Q",
            "reason": (
                "the run never produced a reading that may be read, so there is no best "
                "own Q to divide by its spend"
            ),
        }
    spent, source = _run_spend(state, events)
    if spent is None:
        return {
            "value": None,
            "basis": f"best own Q {best} over {measured} measured node(s); spend unknown",
            "reason": (
                "this run's own spend is not on record (no run_end event for it in the "
                "journal, and the sidecar holds more than one run), so the ratio has no "
                "denominator"
            ),
        }
    if spent <= 0:
        return {
            "value": None,
            "basis": f"best own Q {best} over {measured} measured node(s); 0 credits spent",
            "reason": "a spend of zero gives the ratio no denominator",
        }
    return {
        "value": best / (spent / 10.0),
        "basis": (
            f"best own Q {best} over {measured} measured node(s), divided by {spent}/10 "
            f"credits; spend from {source}"
        ),
        "reason": None,
    }
