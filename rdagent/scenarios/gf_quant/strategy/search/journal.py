"""Append-only event journal for one search tree.

The sidecar answers "what does the tree look like"; it cannot answer "how did the
search get here".  It is written once, after the loop returns, and it carries no
trace of the decisions that produced the tree: the candidate actions a node was
offered and rejected, the score each sibling earned at selection time, the path
the walk took down to a leaf.  Those numbers only exist inside the loop at the
instant they are computed -- an offer list depends on the live factor registry,
and a selection score depends on the budget-sufficiency signal φ as of that
moment -- so nothing recomputes them afterwards.

This module is where the loop's decisions are copied out, one JSON object per
line, flushed as they happen.  Two properties are load-bearing.

**It is append-only.**  A search that is killed mid-run leaves a complete prefix
plus at most one torn line, which :func:`read_events` skips.  There is no window
in which a reader can see a half-written *event*, only a half-written *file
tail*.

**It must not perturb the search.**  The engine's expansion draw is seeded per
node, so a recorder that consumed randomness anywhere in the selection or
expansion path would silently break the reproducibility a fixed seed is supposed
to buy.  Recording therefore reads values that were already computed and copies
them; it never draws, never mutates a node, and never calls anything with a side
effect.  ``test_search_journal.py`` pins this down by running the same seed twice
and comparing the sidecar byte for byte.

Volume is bounded by the budget rather than by the action space: one ``expand``
per new node and one ``evaluate`` per credit spent.  A full-size run emits a few
hundred events.  The long lists inside an event -- the offered actions, the
scored candidates -- are capped, and a cap that bites is marked rather than
silently applied.

The one stream that is bounded by the agents rather than by the credits is
``agent``: one line per turn spoken, from five drafts at the top of a round to
one refusal at the bottom of an expansion.  It exists because the other events
carry outcomes and not reasons -- a child arrives with a configuration, and the
sentence that asked for it is nowhere else in the file.  Those lines are written
as they are produced rather than at the end of the step, so a round that takes
ten minutes shows its progress instead of a silence.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

JOURNAL_FILENAME = "mcts_events.jsonl"

# Event names.  They are constants rather than bare strings because the front end
# switches on them and because a typo in an emit call would otherwise produce a
# line the viewer silently ignores.
EVENT_RUN_START = "run_start"
EVENT_SELECT = "select"
EVENT_EXPAND = "expand"
EVENT_EVALUATE = "evaluate"
EVENT_BACKPROP = "backprop"
EVENT_SKIP = "skip"
EVENT_STATE = "state"
EVENT_RUN_END = "run_end"
# M3: what the critique layer decided, and which proposals one expansion offered.
# The critique is its own event because it explains a whole expansion rather than
# one edge, and a reader tracing a branch wants the reasoning next to the edits
# it produced rather than folded into the first ``expand`` line.
EVENT_CRITIQUE = "critique"
EVENT_PROPOSAL = "proposal"
# One agent's turn.  Every other event says what the loop *did*; this one says
# what was said before it did it.  A reader explaining a child needs both, and
# the ordering carries the argument: the critique that asked for an edit is
# written before the agent that answered it, and both before the ``expand`` line
# that materialised the answer.
EVENT_AGENT = "agent"

EVENT_NAMES = (
    EVENT_RUN_START,
    EVENT_SELECT,
    EVENT_EXPAND,
    EVENT_EVALUATE,
    EVENT_BACKPROP,
    EVENT_SKIP,
    EVENT_STATE,
    EVENT_RUN_END,
    EVENT_CRITIQUE,
    EVENT_PROPOSAL,
    EVENT_AGENT,
)

# Who is speaking.  Closed set: the viewer colours a card by it and a typo would
# render as an unknown voice rather than fail, so the names live here and the
# source imports them instead of spelling them at each call site.
AGENT_INTUITION = "intuition"
AGENT_NOVELTY = "novelty"
AGENT_FACTOR = "factor"
AGENT_STRATEGY = "strategy"

# What the turn is doing.  ``draft``/``judge``/``rewrite`` belong to the round,
# ``propose``/``screen``/``repair`` to the factor channel, ``design`` to the
# strategy channel, and ``refuse`` marks a candidate that did not survive -- the
# one phase that is about a proposal being turned down rather than made.
PHASE_DRAFT = "draft"
PHASE_JUDGE = "judge"
PHASE_REWRITE = "rewrite"
PHASE_PROPOSE = "propose"
PHASE_SCREEN = "screen"
PHASE_REPAIR = "repair"
PHASE_DESIGN = "design"
PHASE_REFUSE = "refuse"

# How the turn went.  ``partial`` is the one that earns its place: a batch that
# came back short, or a set that lost a member, is neither a success nor a
# failure, and folding it into either would hide the shortfall.
AGENT_OK = "ok"
AGENT_PARTIAL = "partial"
AGENT_REFUSED = "refused"
AGENT_ERROR = "error"

# The thread a whole round speaks on.  Per-intuition and per-node threads are
# built by the two helpers below rather than formatted at each call site, so
# "which thread does this line belong to" has one answer per origin.
THREAD_ROUND = "round"

# How many offered actions / scored candidates one event may carry.  A node
# offering a hundred actions is not a shape this search produces today (the
# ladder plus the factor moves runs to the low tens), but the cap keeps a future
# wider action space from turning one line into a megabyte.
MAX_OFFERED = 64
MAX_CANDIDATES = 64

# Why an iteration produced no new node and spent no credit.
SKIP_NO_FACTORS = "no_factors"
SKIP_NO_EXPANSION = "no_expansion"
SKIP_STALLED = "stalled"
# A leaf that has exhausted its proposals, or been marked terminal after
# ``terminal_after_failures`` failed attempts.
SKIP_TERMINAL = "terminal"
# An internal node that was asked for one more batch (the widen arm) and had
# nothing to give.  The node itself stays in the tree and its children stay
# reachable; what is withdrawn is the batch request.  The name stays for the
# archives that were written while the arm was live.
SKIP_WIDEN_REFUSED = "widen_refused"
# A duplicated intuition whose rewrite came back unusable.  The slot is dropped
# either way; the line exists so the drop names its cause instead of leaving four
# blanks in the transcript.  ``error`` carries the validation sentence verbatim.
SKIP_REWRITE_NO_DRAFT = "rewrite_no_draft"

# What one row of a ``select`` event's ``candidates`` list is.  A *child* is a
# configuration competing to be descended into; a *widen* row is the same node
# asking to be given one more batch.  The distinction is recorded because the
# sibling comparison that the Q-decision rate is defined on only makes sense among
# children: a widen row reuses the parent's own reading, so counting it as a
# sibling would compare a node with itself.
#
# The widen row is history now -- a run that never widens offers no such row --
# and the name stays because the archives that were written while it was live
# are still read, and a reader of those archives has to be able to name the row
# they are excluding.
CANDIDATE_CHILD = "child"
CANDIDATE_WIDEN = "widen"


def journal_path(directory: str | Path) -> Path:
    """Where the journal for a run directory lives."""

    return Path(directory) / JOURNAL_FILENAME


def critique_payload(
    *,
    node_id: str,
    critique: Mapping[str, Any],
    boxes: Sequence[str],
    offered: int = 0,
) -> dict[str, Any]:
    """The fields one ``critique`` event carries.

    Defined once and used by both writers -- :meth:`EventJournal.emit_critique`
    and a proposal source that hands its events to the engine -- so the two can
    never disagree about the shape a reader sees.
    """

    return {
        "node_id": node_id,
        "boxes": list(boxes),
        # The critique's stable name, so an event and the node it produced can be
        # matched by id rather than by position in the stream.
        "critique_id": critique.get("critique_id"),
        "diagnosis": critique.get("diagnosis"),
        "evidence": list(critique.get("evidence") or ()),
        "factor_directive": critique.get("factor_directive"),
        "strategy_directive": critique.get("strategy_directive"),
        "must_keep": list(critique.get("must_keep") or ()),
        "success_criterion": critique.get("success_criterion"),
        "confidence": critique.get("confidence"),
        "source": critique.get("source"),
        "issues": list(critique.get("issues") or ()),
        "reading_rule": critique.get("reading_rule"),
        "offered": int(offered),
    }


def intuition_thread(intuition_id: str) -> str:
    """The thread key of one intuition's chain: draft, rewrite, root programme.

    The chain outlives the round -- it starts at the generated draft and ends at
    the node the draft became -- so the thread is named after the idea rather
    than after the step that is speaking.
    """

    return f"int:{intuition_id}"


def node_thread(node_id: str) -> str:
    """The thread key of one expansion: the critique and the agents it asked."""

    return f"node:{node_id}"


def agent_payload(
    *,
    agent: str,
    phase: str,
    thread: str,
    title: str,
    payload: Mapping[str, Any] | None = None,
    status: str = AGENT_OK,
    intuition_id: str | None = None,
    node_id: str | None = None,
) -> dict[str, Any]:
    """The fields one ``agent`` event carries.

    Defined once and used by both writers -- :meth:`EventJournal.emit_agent` and
    the proposal source that streams its own turns -- so the two can never
    disagree about the shape a reader sees.  ``payload`` is copied rather than
    referenced: a queue that outlives the call must not see the producer mutate
    what it handed over.

    ``intuition_id`` and ``node_id`` travel on the event, not only inside
    ``payload``, because they are the two ways back into the tree and a viewer
    follows them without opening the body.  At least one is always set; the
    round's own turns are the exception, and they are grouped by ``thread``
    instead.
    """

    return {
        "agent": agent,
        "phase": phase,
        "thread": thread,
        "intuition_id": intuition_id,
        "node_id": node_id,
        "title": title,
        "status": status,
        "payload": dict(payload or {}),
    }


class EventJournal:
    """One run's append-only event stream.

    The file handle is opened once and flushed after every event, so a reader in
    another process sees an event as soon as the loop has computed it.  ``seq``
    continues from whatever the file already held, which keeps it monotonic
    across a continuation run appending to the same directory.
    """

    def __init__(self, path: str | Path, *, run_id: str) -> None:
        self.path = Path(path)
        self.run_id = str(run_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Opening in append mode means a second search writing to the same
        # directory would interleave rather than truncate.  That is a mistake the
        # isolation rules are meant to prevent, not something to defend against
        # here -- but truncating the previous run's history would be the worse
        # failure, so append is the deliberate choice.
        self._handle = self.path.open("a", encoding="utf-8", newline="\n")
        self._seq = _count_lines(self.path)
        self.closed = False

    def emit(self, event: str, **payload: Any) -> int:
        """Append one event and return its sequence number."""

        if self.closed:
            raise RuntimeError("event journal is closed")
        if event not in EVENT_NAMES:
            raise ValueError(f"unknown search event: {event!r}")
        self._seq += 1
        record: dict[str, Any] = {
            "seq": self._seq,
            "t": time.time(),
            "run_id": self.run_id,
            "event": event,
        }
        record.update(payload)
        self._handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        self._handle.flush()
        return self._seq

    def emit_select(
        self,
        *,
        parent_id: str,
        chosen_label: str,
        candidates: Sequence[Mapping[str, Any]],
        chosen: Mapping[str, Any] | None = None,
        margin: float | None = None,
    ) -> int:
        """One descent hop, with every sibling's score broken out.

        ``candidates`` is what the engine scored, in the order it scored them.
        Each entry carries the decomposition the plan asks for (5.3, M1):
        ``own_q``, ``q_norm``, ``bonus`` and ``score``, plus ``terminal``
        and ``category``.  Keeping the components rather than only the total is
        what lets a reader see which term made one branch win -- an exploration
        bonus carrying an otherwise mediocre branch is a different finding from
        a Q value doing it -- and it is also what the Q-decision-rate metric is
        computed from downstream.

        A row carries ``measurement_valid`` as well: the evaluator's own answer to
        "may this number be read", with the raw ``own_q`` beside it.  A reading
        the evaluator withheld stays in the row -- it is what the diagnostics
        need -- and a reader that compares siblings has to leave it out.

        ``prior`` is one term of the old score, and a newer run does not write
        it.  A row that carries one is read exactly as it always was, so the
        archives and the runs beside them can still be compared.

        ``category`` says what kind of candidate the row is
        (:data:`CANDIDATE_CHILD` or :data:`CANDIDATE_WIDEN`), and the event also
        carries the winner's category on its own as ``chosen_category`` so "this
        run gave a node another batch" is answerable without opening the candidate
        list and inferring it from a label prefix.  A reader that compares siblings
        must drop the widen rows first: that row's ``own_q`` belongs to the fork
        itself, not to a competitor.

        ``margin`` is the winning score minus the best non-terminal sibling's,
        and ``chosen`` is the winning entry itself.  Both are ``None`` when no
        sibling could be taken, which is a fact the event has to be able to say.
        """

        clipped = list(candidates)[:MAX_CANDIDATES]
        return self.emit(
            EVENT_SELECT,
            parent_id=parent_id,
            chosen_label=chosen_label,
            candidates=clipped,
            candidates_truncated=len(candidates) > len(clipped),
            chosen=None if chosen is None else dict(chosen),
            chosen_category=None
            if chosen is None
            else str(chosen.get("category", CANDIDATE_CHILD)),
            margin=margin,
        )

    def emit_expand(
        self,
        *,
        parent_id: str,
        node_id: str,
        depth: int,
        taken: Mapping[str, Any],
        offered: Sequence[Mapping[str, Any]],
    ) -> int:
        """One materialised child, with the actions it was chosen over.

        ``offered`` is the untaken set, and it is the reason this event exists:
        an action offered repeatedly and never taken is invisible in the tree and
        obvious here.
        """

        clipped = list(offered)[:MAX_OFFERED]
        return self.emit(
            EVENT_EXPAND,
            parent_id=parent_id,
            node_id=node_id,
            depth=depth,
            taken=dict(taken),
            offered=clipped,
            offered_truncated=len(offered) > len(clipped),
        )

    def emit_critique(
        self,
        *,
        node_id: str,
        critique: Mapping[str, Any],
        boxes: Sequence[str],
        offered: int = 0,
    ) -> int:
        """One expansion's critique, with the boxes it filled.

        ``offered`` is how many candidates the expansion then asked the agents
        for, so the line relates a decision to its cost without the reader having
        to open the next event.
        """

        return self.emit(
            EVENT_CRITIQUE,
            **critique_payload(node_id=node_id, critique=critique, boxes=boxes, offered=offered),
        )

    def emit_proposal(
        self,
        *,
        node_id: str,
        kind: str,
        offered: int,
        accepted: int,
        refusals: Sequence[Mapping[str, Any]] = (),
    ) -> int:
        """What one expansion offered and what survived validation.

        A refused candidate is recorded with its reason because "the factor agent
        returned four sets and one rebound" is the fact that tells a reader where
        an expansion's cost went.
        """

        clipped = list(refusals)[:MAX_OFFERED]
        return self.emit(
            EVENT_PROPOSAL,
            node_id=node_id,
            kind=kind,
            offered=int(offered),
            accepted=int(accepted),
            refusals=clipped,
            refusals_truncated=len(refusals) > len(clipped),
        )

    def emit_agent(
        self,
        *,
        agent: str,
        phase: str,
        thread: str,
        title: str,
        payload: Mapping[str, Any] | None = None,
        status: str = AGENT_OK,
        intuition_id: str | None = None,
        node_id: str | None = None,
    ) -> int:
        """One agent's turn, as it was spoken.

        ``title`` is the one-line summary the timeline shows; the untruncated
        content is in ``payload``.  Nothing here is capped -- unlike the offered
        action list, an agent's answer is short by construction (one batch of
        drafts, one screen, one design), and a cap that silently clipped a
        factor's expression would be worse than a long line.
        """

        return self.emit(
            EVENT_AGENT,
            **agent_payload(
                agent=agent,
                phase=phase,
                thread=thread,
                title=title,
                payload=payload,
                status=status,
                intuition_id=intuition_id,
                node_id=node_id,
            ),
        )

    def close(self) -> None:
        if not self.closed:
            self._handle.close()
            self.closed = True

    def __enter__(self) -> "EventJournal":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class NullJournal:
    """The no-op sink the engine uses when a run is not journalled.

    It is an object rather than ``None`` checks at every call site so the engine
    has exactly one code path: the recorder code that runs during a normal search
    is the same code that runs in a test with journalling switched off, which is
    what makes "journalling does not change the search" a testable claim rather
    than an assumption.
    """

    def emit(self, event: str, **payload: Any) -> int:
        return -1

    def emit_select(self, **_kwargs: Any) -> int:
        return -1

    def emit_expand(self, **_kwargs: Any) -> int:
        return -1

    def emit_critique(self, **_kwargs: Any) -> int:
        return -1

    def emit_proposal(self, **_kwargs: Any) -> int:
        return -1

    def emit_agent(self, **_kwargs: Any) -> int:
        return -1

    def close(self) -> None:
        return None


def _count_lines(path: Path) -> int:
    """How many events the file already holds, so ``seq`` keeps climbing."""

    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def read_events(path: str | Path, since: int = -1) -> list[dict[str, Any]]:
    """Every well-formed event with ``seq > since``, in file order.

    A line that does not parse is skipped rather than raised on.  The only way to
    produce one is a process killed between the write and the flush of its last
    line, and a viewer that dies because a search was interrupted has swapped a
    cosmetic problem for a real one.
    """

    target = Path(path)
    if not target.exists():
        return []
    events: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except (ValueError, TypeError):
                continue
            if not isinstance(record, Mapping):
                continue
            try:
                seq = int(record["seq"])
            except (KeyError, TypeError, ValueError):
                continue
            if seq <= since:
                continue
            events.append(dict(record))
    return events


def latest_seq(path: str | Path) -> int:
    """The highest sequence number in the file, or -1 when it is empty."""

    events = read_events(path)
    return max((int(event["seq"]) for event in events), default=-1)


def synthesize_from_sidecar(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A coarse chronology for a run that predates the journal.

    Node ids are assigned in creation order, so sorting on the numeric suffix
    recovers when each node appeared; the parent link and the ``children`` map
    recover the edge it appeared on.  What is *not* recoverable is any of it that
    the journal was invented to capture -- which actions were offered and
    rejected, what the siblings scored -- so this produces expansion and
    evaluation events only, every one marked ``reconstructed``.

    The marker is not decoration.  A reader that cannot tell a reconstructed
    chronology from a recorded one would read a guess as a fact, which is the
    specific failure the journal exists to prevent.
    """

    nodes = list(payload.get("nodes", ()))
    if not nodes:
        return []
    by_id = {str(node["node_id"]): node for node in nodes}
    run_id = str(payload.get("run_id", ""))

    def _order(node_id: str) -> tuple[int, str]:
        digits = "".join(character for character in node_id if character.isdigit())
        return (int(digits) if digits else 0, node_id)

    events: list[dict[str, Any]] = []
    now = time.time()
    for index, node_id in enumerate(sorted(by_id, key=_order)):
        node = by_id[node_id]
        parent_id = node.get("parent")
        label = ""
        if parent_id is not None and str(parent_id) in by_id:
            children = by_id[str(parent_id)].get("children") or {}
            label = next((key for key, value in children.items() if str(value) == node_id), "")
        if parent_id is None:
            continue
        base = {
            "seq": index,
            "t": now,
            "run_id": run_id,
            "reconstructed": True,
        }
        events.append(
            {
                **base,
                "event": EVENT_EXPAND,
                "parent_id": str(parent_id),
                "node_id": node_id,
                "depth": int(node.get("depth", 0)),
                "taken": {"label": label, "kind": "", "detail": "", "prior": 0.0},
                "offered": [],
                "offered_truncated": False,
            }
        )
        if not node.get("evaluated"):
            continue
        q_valid = int(node.get("q_valid", 0))
        own_q = node.get("own_q")
        if own_q is None and q_valid:
            own_q = float(node.get("q_sum", 0.0)) / q_valid
        events.append(
            {
                **base,
                "event": EVENT_EVALUATE,
                "node_id": node_id,
                "q": 0.0 if own_q is None else float(own_q),
                "own_q": None if own_q is None else float(own_q),
                # A version-1 record has no ``measurement_valid``; its only
                # reading of "usable" was the gate, which is what is restored.
                "measurement_valid": bool(node.get("measurement_valid", node.get("gate_passed", False))),
                "gate_passed": bool(node.get("gate_passed", False)),
                "valid_q": bool(node.get("measurement_valid", node.get("gate_passed", False))) and q_valid > 0,
                "gate": node.get("gate") or {"passed": bool(node.get("gate_passed", False)), "failures": []},
                "gate_failures": list(node.get("gate_failures", ())),
                "error": node.get("error"),
                "cached": False,
                "credits_spent": -1,
                "phi": -1.0,
                "metrics": dict(node.get("metrics") or {}),
            }
        )
    return events


def run_ids_in(events: Iterable[Mapping[str, Any]]) -> list[str]:
    """Distinct run ids in the order the events first mention them."""

    seen: list[str] = []
    for event in events:
        run_id = str(event.get("run_id", ""))
        if run_id and run_id not in seen:
            seen.append(run_id)
    return seen


def fsync_dir(path: str | Path) -> None:
    """Flush a directory entry, where the platform supports it.

    Used by the control writer rather than the journal: the journal is
    append-only, so a lost tail only costs the last event, while a control write
    that never reached the disk would leave a search paused with nothing on disk
    to explain why.
    """

    if not hasattr(os, "O_DIRECTORY"):  # pragma: no cover - Windows
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
