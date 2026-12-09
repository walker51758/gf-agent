/*
MCTS search viewer.

An MCTS run is two records of the same thing: a tree of configurations, and the
sequence of decisions that produced it.  The tree alone cannot explain why it
looks the way it does.  A node carrying three visits and a poor Q is either
unlucky or was never really in contention, and only the second reading is a
defect the search can fix -- so the viewer replays the journal rather than
summarising it.  The tree at event *i* is rebuilt from ``events[0..i]`` by the
same reducer that feeds the live view, which means the scrubber shows the search
thinking, and the last position necessarily reproduces the sidecar node for node,
because that sidecar is what the reducer was writing all along.  No keyframes are
cached: four hundred events over a hundred and forty nodes is work measured in
fractions of a millisecond, and a cached intermediate tree is a second thing to
keep true.

Scale is deliberately not a concern here -- 140 nodes, depth five, at most twenty
children at the widest.  Shape is.  Every field read off a sidecar or an event
goes through a tolerant getter, because a viewer that throws on a half-written
journal is worse than one that draws the half of the run it does have.
*/

'use strict';

const POLL_MS = 1500;
const NODE_R = 11;
// A node draws its id and its Q on the two lines under the circle, so a row has
// to be tall enough that those lines never run into the next node down.
const ROW_H = 42;
const COL_W = 200;
const LABEL_MAX = 20;
// A node is clicked, and what the eye reads as the node is the whole cell: the
// circle, the verdict glyph and the two lines under it.  At the scale a full
// run is fitted to, the circle alone is about twenty pixels across, which is a
// poor target for the one interaction the whole tool rests on -- so each node
// carries a transparent rectangle over its cell, under its own marks.  One row
// tall is what keeps two nodes in the same column from fighting over a pixel,
// and half a column is wider than the longest id or Q ever draws while staying
// well clear of the next column.
const NODE_HIT_W = 112;
const NODE_HIT_TOP = -(NODE_R + 1);
const NODE_HIT_H = ROW_H;
const COVERAGE_ROWS = 22;
// How long a newly arrived node keeps its arrival highlight.  It has to outlast
// the CSS pulse, which is a shade under 1.2s.
const FLASH_MS = 1400;

const DASH = '\u2014';
const TICK = '\u2713';
const CROSS = '\u2715';
const ARROW = '\u2192';
const NS = 'http://www.w3.org/2000/svg';

// ---- tolerant accessors -------------------------------------------------
// Everything arriving from the API goes through these.  A missing field must
// degrade into a dash on screen, never into an exception on the floor.

const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const arr = (v) => (Array.isArray(v) ? v : []);
const str = (v, fallback) => {
  if (v === null || v === undefined) return fallback === undefined ? '' : fallback;
  return typeof v === 'string' ? v : String(v);
};
const num = (v, fallback) => {
  const n = typeof v === 'number' ? v : parseFloat(v);
  return Number.isFinite(n) ? n : (fallback === undefined ? 0 : fallback);
};
const has = (v, fallback) => (v === null || v === undefined ? fallback : v);

const fmtQ = (v) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : DASH);
const fmt2 = (v) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(2) : DASH);

// A candidate row's own Q, as the tables print it.  A measurement the evaluator
// withheld is still a number -- the diagnostics need it -- and the table says
// so beside it rather than printing it as a reading.
const candidateOwnQText = (candidate) => {
  const shown = fmtQ(candidate.own_q);
  return candidate.measurement_valid === false ? `${shown} (withheld)` : shown;
};

// Whether these candidates carry a prior at all.  A run that does not write one
// would otherwise print a column of dashes beside real numbers.
const candidatesHavePrior = (candidates) => arr(candidates).some(
  (candidate) => typeof candidate.prior === 'number' && Number.isFinite(candidate.prior),
);

const plural = (count, noun) => `${count} ${noun}${count === 1 ? '' : 's'}`;

// A quant reads a Sharpe, a turnover and a drawdown, not a float64.  Six
// significant digits is as many as any of these figures carry, and printing the
// rest wrapped the number across two lines mid-digits in a column one hundred and
// fifty pixels wide.  Counts stay exact because a count is not an approximation,
// and a very small or very large magnitude goes to exponent form, where a fixed
// decimal point would be all leading or all trailing zeros.
function fmtNumber(value) {
  if (!Number.isFinite(value)) return String(value);
  const magnitude = Math.abs(value);
  // Past the safe-integer boundary a value has no fractional part because it cannot
  // hold one, not because it is a tally -- expanding it would print digits that are
  // not in the number.  Up to there, a big integer is a real count and gets grouped.
  if (magnitude >= 1e9) {
    return Number.isInteger(value) && value <= Number.MAX_SAFE_INTEGER
      ? value.toLocaleString('en-US')
      : value.toExponential(4);
  }
  if (Number.isInteger(value)) return String(value);
  if (magnitude < 1e-3) return value.toExponential(4);
  return String(parseFloat(value.toPrecision(6)));
}

// An object or an array of objects is never printed here.  It is counted, and the
// readable list below the key carries the values -- a JSON blob beside its own
// sub-list is the same data twice, once unreadable.
function fmtScalar(value) {
  if (value === null) return 'null';
  if (value === undefined) return DASH;
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') return fmtNumber(value);
  if (Array.isArray(value)) {
    const scalars = value.every((item) => item === null || typeof item !== 'object');
    if (scalars) return value.length ? value.map((item) => fmtScalar(item)).join(', ') : '(empty)';
    return plural(value.length, 'row');
  }
  if (typeof value === 'object') return plural(Object.keys(value).length, 'field');
  return String(value);
}

// Node ids are zero padded so a plain string compare would do, but a run that
// writes them unpadded should still lay out in numeric order.
function cmpNodeId(a, b) {
  const ax = String(a).match(/^(\D*)(\d*)(.*)$/);
  const bx = String(b).match(/^(\D*)(\d*)(.*)$/);
  if (!ax || !bx) return String(a) < String(b) ? -1 : String(a) > String(b) ? 1 : 0;
  if (ax[1] !== bx[1]) return ax[1] < bx[1] ? -1 : 1;
  const an = ax[2] === '' ? -1 : parseInt(ax[2], 10);
  const bn = bx[2] === '' ? -1 : parseInt(bx[2], 10);
  if (an !== bn) return an - bn;
  return ax[3] < bx[3] ? -1 : ax[3] > bx[3] ? 1 : 0;
}

function truncate(text, max) {
  const value = String(text);
  return value.length > max ? `${value.slice(0, Math.max(1, max - 1))}\u2026` : value;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function svgEl(tag, attrs) {
  const node = document.createElementNS(NS, tag);
  if (attrs) {
    for (const key in attrs) {
      if (attrs[key] !== undefined && attrs[key] !== null) node.setAttribute(key, String(attrs[key]));
    }
  }
  return node;
}

// ---- application state --------------------------------------------------

const state = {
  runs: [],
  runId: null,
  runMeta: null,
  sidecar: null,          // parsed /api/tree payload
  sidecarNodes: null,     // node_id -> sidecar node
  cards: {},              // node_id -> the server's card for it (no local maths)
  cardSeq: 0,             // the last card-changing event the cards were built from
  seenCardSeq: 0,         // the last card-changing event the stream has shown
  events: [],             // every event ever seen for the current run
  lastSeq: -1,
  status: null,
  view: 'live',           // 'live' | 'replay'
  replayIndex: -1,
  playing: false,
  playTimer: null,
  pollTimer: null,
  watching: false,
  connected: false,         // has any endpoint answered yet
  retryTimer: null,        // first-contact retry, so a late server heals the page
  selected: null,
  transform: { x: 0, y: 0, k: 1 },
  fitSignature: null,     // content box the frame in force was computed for
  userAdjusted: false,    // the operator has panned or zoomed; the frame is theirs
  firstSeen: new Map(),    // node_id -> first ms on screen, so growth stays visible
  // ---- the observatory -------------------------------------------------
  // The active tab is page state rather than DOM state, because every poll
  // rebuilds the pane below it and a class on a button would be the only thing
  // left holding the operator's choice.
  tab: 'log',
  // The log's own reading position: which records are on screen, which of them
  // are open, and whether the list follows the newest one.  Kept here rather
  // than in the document so a poll cannot lose it.
  logFilters: { stage: '', agent: '', severity: '', node: '' },
  logOpen: new Map(),      // record key -> whether its body is expanded
  logRows: new Map(),      // record key -> the row already on screen
  logControls: {},         // the filter controls, so their values can be reset
  logCounts: null,         // the line that counts what is on screen
  logFollow: true,         // stick to the newest record as it arrives
  logPlaced: -1,           // where the page last put the list
  talkHidden: new Set(),   // roles the operator has switched off
  talkBranchOnly: false,   // restrict the transcript to the selected node's branch
  talkOpen: new Map(),     // turn key -> whether its body is expanded
  talkSeenSeq: -1,         // highest turn seq already flashed as new
  talkFocus: null,         // node the tree asked Talk to show
  talkFocusApplied: null,  // the node whose focus scroll has already happened
};

const refs = {};

function bindRefs() {
  const ids = [
    'run-picker', 'status-badge', 'run-id', 'stat-credits', 'stat-phi', 'stat-phi-fill',
    'stat-nodes', 'stat-evals', 'stat-cache', 'stat-window', 'stat-universe', 'stat-names',
    'stat-seed',
    'stat-last-event', 'error-strip', 'mode-live', 'mode-replay', 'play-btn', 'speed-select',
    'scrubber', 'scrub-readout', 'replay-reason', 'fit-btn', 'tree-svg', 'canvas-wrap',
    'node-tip', 'detail-panel', 'factor-coverage', 'credit-flow',
    'ctl-pause', 'ctl-resume', 'ctl-stop',
    'stat-agent-turns', 'observatory', 'obs-meta', 'pane-log', 'pane-talk',
    'pane-decisions', 'pane-branches', 'pane-coverage', 'talk-bar', 'talk-scroll',
    'log-context', 'log-bar', 'log-scroll', 'log-rows', 'log-none', 'log-message',
  ];
  for (const id of ids) {
    refs[camel(id)] = document.getElementById(id);
  }
}

function camel(id) {
  return id.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
}

// ---- error strip --------------------------------------------------------
// A failed request must never cost the operator the picture they already have,
// so the strip reports and the last good view stays on screen.

function showError(message) {
  refs.errorStrip.textContent = message;
  refs.errorStrip.hidden = false;
}

function clearError() {
  refs.errorStrip.hidden = true;
}

// The one failure an operator can act on is "the API never answered", and it
// arrives as the browser's bare "Failed to fetch" -- indistinguishable from a
// typo unless the page says what it was trying to reach and why it could not.
function transportMessage(what) {
  if (location.protocol === 'file:') {
    return `${what}: this page was opened from the filesystem, so there is no server behind it. `
      + 'Start the search server and open the address it prints, not the .html file.';
  }
  return `${what}: no answer from ${location.origin} — the search server is not running, or not on that port.`;
}

function describeError(what, error) {
  if (error && error.transport) return transportMessage(what);
  const detail = error && error.message ? error.message : String(error);
  return `${what}: ${detail}`;
}

// ---- HTTP ---------------------------------------------------------------

async function apiGet(path) {
  let response;
  try {
    response = await fetch(path, { headers: { Accept: 'application/json' } });
  } catch (error) {
    const wrapped = new Error('no response');
    wrapped.transport = true;
    throw wrapped;
  }
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  state.connected = true;
  return await response.json();
}

// ---- run picker ---------------------------------------------------------

async function loadRuns() {
  const payload = await apiGet('/api/runs');
  const runs = arr(payload && payload.runs).filter(isObj);
  state.runs = runs;
  renderRunPicker();
  return runs;
}

// The name a run carries in the picker.  A saved run lives in a directory whose
// name is the same for every run -- "sidecar" is what the search writes -- so
// the label names the run's own path instead, which is what tells two of them
// apart.  The option's value is the run's path and does not change.
function runPickerLabel(run) {
  const id = str(run && run.id);
  const parts = id.split('/').filter(Boolean);
  if (parts.length > 1 && parts[parts.length - 1] === 'sidecar') {
    return parts.slice(0, parts.length - 1).join('/');
  }
  return str(run && run.label, id) || id;
}

function renderRunPicker() {
  const picker = refs.runPicker;
  const previous = state.runId;
  picker.replaceChildren();
  if (!state.runs.length) {
    picker.appendChild(el('option', null, 'no runs found'));
    return;
  }
  for (const run of state.runs) {
    const option = el('option');
    option.value = str(run.id);
    const nodes = num(run.nodes, 0);
    option.textContent = `${runPickerLabel(run)} \u2014 ${nodes} nodes \u2014 ${run.has_journal === true ? 'journal' : 'no journal'}`;
    picker.appendChild(option);
  }
  if (previous) picker.value = previous;
}

async function selectRun(runId) {
  // The previous run's poll timer is disarmed before anything is awaited.  It
  // would otherwise fire while this run's first fetch was still in the air,
  // ask for the whole journal a second time, and leave every event on the page
  // twice -- which is what doubled the replay's counters.
  clearTimeout(state.pollTimer);
  state.runId = runId;
  state.runMeta = state.runs.find((run) => str(run.id) === runId) || null;
  state.sidecar = null;
  state.sidecarNodes = null;
  state.cards = {};
  state.cardSeq = 0;
  state.seenCardSeq = 0;
  state.events = [];
  state.lastSeq = -1;
  state.status = null;
  state.selected = null;
  state.fitSignature = null;
  state.userAdjusted = false;
  state.firstSeen = new Map();
  state.transform = { x: 0, y: 0, k: 1 };
  // A different run is a different conversation: the old run's thread keys name
  // nodes that do not exist here, and its "already flashed" mark would suppress
  // the first flash of the new run's first turn.
  state.talkSeenSeq = -1;
  state.talkOpen = new Map();
  state.talkFocus = null;
  state.talkFocusApplied = null;
  state.talkBranchOnly = false;
  state.talkHidden = new Set();
  // A node filter names a node of the run that was on screen a moment ago, so
  // it does not carry to the next run.  The stage, the voice and the severity
  // are questions about the reader rather than about the run, and they do.
  state.logFilters.node = '';
  state.logOpen = new Map();
  state.logRows = new Map();
  state.logFollow = true;
  state.logPlaced = -1;
  if (state.logControls && state.logControls.node) state.logControls.node.value = '';
  // A new run is a new reading position, and the panel's record of what it shows
  // names a node of the old run.  Clearing it is what lets the first panel of the
  // new run be built rather than suppressed as a match.
  delete refs.detailPanel.dataset.panelSignature;
  delete refs.detailPanel.dataset.panelNode;
  renderObservatoryEmpty('Loading this run\u2019s record\u2026');
  stopPlayback();
  // A run with a journal is a run that can still be growing, so the event list
  // is fetched from seq -1 and the watcher starts immediately.  A legacy run has
  // no journal to read at all -- polling it would only earn error strips -- so
  // it stays on its static sidecar until the operator picks another run.
  const hasJournal = !!(state.runMeta && state.runMeta.has_journal === true);
  state.view = 'live';
  syncReplayAvailability(hasJournal);
  render();
  await refresh();
  if (hasJournal) {
    state.watching = true;
    schedulePoll();
  }
}

async function refresh() {
  let ok = false;
  try {
    const payload = await apiGet(`/api/tree?run=${encodeURIComponent(state.runId)}`);
    if (isObj(payload)) {
      state.sidecar = payload;
      state.sidecarNodes = sidecarNodeMap(payload);
      state.cards = isObj(payload.cards) ? payload.cards : {};
      ok = true;
    }
  } catch (error) {
    showError(describeError('tree', error));
  }
  try {
    await poll();
    ok = true;
  } catch (error) {
    showError(describeError('events', error));
  }
  if (ok) {
    clearError();
    render();
  }
}

// ---- live polling -------------------------------------------------------
// Polling is the spine of the live view and it does not stop on `finished` or
// `idle`: a continuation run may be resumed onto the same sidecar at any moment,
// and the only state that ends a watch is `stopped`.  Clicking the badge re-arms
// a watch that `stopped` ended, which is cheaper than a second control button.
//
// The event stream is polled every tick; the card set only when a tick brought an
// event that can change a card -- a node's arrival *or its measurement*.  A run
// writes its sidecar after the loop, so during a live run the cards for
// everything the page is looking at come from /api/cards, which builds them from
// the journal with the same server-side builder a finished run uses.
//
// The trigger is the sequence number of the last such event rather than a count
// of nodes.  Counting nodes missed the case that matters most: a node is expanded
// and evaluated under the same id, so its card stayed on the expand-time record
// and showed no own_q at all until some other node happened to appear.

const CARD_EVENTS = new Set(['expand', 'evaluate']);

async function refreshCards() {
  try {
    const payload = await apiGet(`/api/cards?run=${encodeURIComponent(state.runId)}`);
    // A reply that carries cards replaces them; a reply without a `cards` key is
    // the server saying there is nothing to add.  Either way the request was
    // answered, so the mark moves on: advancing only when cards came back left a
    // 200 with no `cards` key refetching on every tick for the rest of the run.
    // A thrown or rejected request keeps the mark where it was, so that one still
    // retries on the next tick instead of leaving the page cardless.
    if (!isObj(payload)) return;
    if (isObj(payload.cards)) state.cards = payload.cards;
    state.cardSeq = state.seenCardSeq;
  } catch (error) {
    showError(describeError('cards', error));
  }
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (!state.watching || !state.runId) return;
  state.pollTimer = setTimeout(poll, POLL_MS);
}

async function poll() {
  // The run this poll is about, named before the request goes out.  A response
  // that lands after the reader has picked another run belongs to the run they
  // left, and putting its events into this run's list mixes two runs'
  // records together.
  const runId = state.runId;
  try {
    const payload = await apiGet(`/api/events?run=${encodeURIComponent(runId)}&since=${state.lastSeq}`);
    if (runId !== state.runId) return;
    if (isObj(payload)) {
      const incoming = arr(payload.events).filter(isObj);
      for (const event of incoming) {
        const seq = num(event.seq, -1);
        // An event the page already holds is not appended again.  A repeated
        // fetch -- the same journal asked for twice -- would otherwise leave
        // every record on the page twice and count each evaluation twice.
        if (seq <= state.lastSeq) continue;
        state.events.push(event);
        state.lastSeq = Math.max(state.lastSeq, num(event.seq, state.lastSeq));
        if (CARD_EVENTS.has(str(event.event))) {
          state.seenCardSeq = Math.max(state.seenCardSeq, num(event.seq, 0));
        }
      }
      state.events.sort((a, b) => num(a.seq, 0) - num(b.seq, 0));
      if (isObj(payload.status)) state.status = payload.status;
      if (typeof payload.seq === 'number' && Number.isFinite(payload.seq)) {
        state.lastSeq = Math.max(state.lastSeq, payload.seq);
      }
      const liveState = str(state.status && state.status.state, 'idle');
      if (liveState === 'stopped') state.watching = false;
      if (ViewerPolicy.shouldRefreshCards(state.cardSeq, state.seenCardSeq)) {
        await refreshCards();
      }
    }
    clearError();
    render();
  } catch (error) {
    showError(describeError('events', error));
  } finally {
    schedulePoll();
  }
}

function rearmWatch() {
  if (state.watching) return;
  state.watching = true;
  schedulePoll();
}

// ---- node shape ---------------------------------------------------------

function blankNode(id, depth) {
  return {
    node_id: str(id),
    parent: null,
    edge_label: null,
    detail: '',
    depth: num(depth, 0),
    children: {},
    child_labels: {},
    offered: null,
    taken: null,
    offered_truncated: false,
    evaluated: false,
    // The sequence number of the measurement that produced this node's result.
    // A node's result is final the moment it is measured, so this is what
    // tells the page whether the reading was already available at the point
    // being replayed.
    evaluatedAt: null,
    gate_passed: false,
    gate_failures: [],
    q_value: null,
    visits: 0,
    cached: false,
    credits_spent: 0,
    phi: null,
    metrics: null,
    skip_reason: null,
    factor_names: null,
    config_hash: null,
    path: null,
    signal: null,
    gating: null,
    composition: null,
    q_sum: null,
    q_valid: null,
    // The engine's own reading, carried by the sidecar and by the evaluate
    // event.  The tree shows this, not an average recomputed from q_sum/q_valid.
    own_q: null,
    // The best Q found anywhere below this node, as the engine's back
    // propagation recorded it.
    subtree_best: null,
    // Which of the four proposal programs built this node.  Written by the
    // engine on the expand record and again on the evaluate record, and by the
    // sidecar per node; the tree colours an edge by it and never guesses.
    edge_kind: '',
    // What the engine charged for this node's evaluation, as reported.  Null
    // when no record carried it -- a branch total built from a missing charge
    // would read as a branch that cost nothing.
    credits_charged: null,
    // Whether the engine considers this node impossible to expand further.
    // Null means the record does not say, which is not the same as no.
    terminal: null,
  };
}

function ensureNode(nodes, id, depth) {
  const key = str(id);
  if (!key) return null;
  let node = nodes.get(key);
  if (!node) {
    node = blankNode(key, depth);
    nodes.set(key, node);
  }
  return node;
}

// The Q a reader sees for a node, decided in policy.js so the tree and the card
// cannot disagree.  Both numbers come from the engine's own reading; the gate is
// shown beside it as its own marker.
function nodeQ(node) {
  if (!node) return null;
  // A node the log has not measured yet has no reading at all.  The card is the
  // server's copy of the finished measurement, so taking its number for such a
  // node would show a result from the future -- and the finished tree holds
  // that number even when the reader is looking at a moment before it.
  const measured = node.evaluated === true
    || (typeof node.own_q === 'number' && Number.isFinite(node.own_q));
  if (!measured) return null;
  const card = ViewerPolicy.cardFor(node.node_id, state.cards);
  return ViewerPolicy.qValue(node, card);
}

function nodeQText(node) {
  const q = nodeQ(node);
  return q === null ? DASH : q.toFixed(4);
}

function verdictOf(node) {
  if (!node) return 'pending';
  if (node.evaluated === true || node.gate_passed === true) {
    return node.gate_passed === true ? 'passed' : 'failed';
  }
  return 'pending';
}

// ---- the transcript and the descent, as pure functions -------------------
// The five-agent chain writes one `agent` event per utterance.  Turning that
// list into what the page draws -- threads, blocks of consecutive same-agent
// turns, and descents -- is arithmetic over the event list and nothing else:
// no DOM, no module state.  It lives here, above the reducer, because the
// reducer is what decides how much of the stream is in view and the answer has
// to be a function of exactly that prefix.
//
// A thread is the journal's own grouping key.  The reducer does not invent a
// second one: `round` is the whole round's opening, `int:<id>` is one
// intuition's chain from draft to root node, `node:<id>` is one expansion of a
// node that already exists.

function turnSeq(turn) {
  return num(turn && turn.seq, -1);
}

function threadOf(turn) {
  const key = str(turn && turn.thread);
  if (key) return key;
  if (str(turn && turn.node_id)) return `node:${turn.node_id}`;
  if (str(turn && turn.intuition_id)) return `int:${turn.intuition_id}`;
  return 'round';
}

// The critique event predates the chain and is flat: its fields sit on the
// event itself rather than under `payload`.  Folding it here rather than in the
// renderer is what lets the page have one transcript with one ordering, and it
// keeps every field the event carried -- the payload is the event minus the
// envelope, so nothing is dropped and nothing is renamed.
function critiqueTurn(event) {
  if (!isObj(event)) return null;
  const payload = {};
  for (const key of Object.keys(event)) {
    if (key === 'event' || key === 'seq' || key === 't' || key === 'run_id') continue;
    payload[key] = event[key];
  }
  const nodeId = str(event.node_id);
  return {
    seq: event.seq,
    t: event.t,
    run_id: event.run_id,
    agent: 'critique',
    phase: 'critique',
    thread: nodeId ? `node:${nodeId}` : 'round',
    intuition_id: null,
    node_id: nodeId || null,
    status: 'ok',
    title: critiqueTitle(payload),
    payload,
  };
}

function critiqueTitle(critique) {
  const evidence = arr(critique && critique.evidence).length;
  const confidence = num(critique && critique.confidence, null);
  const parts = [];
  if (evidence) parts.push(`${evidence} evidence point${evidence === 1 ? '' : 's'}`);
  if (confidence !== null) parts.push(`confidence ${confidence.toFixed(2)}`);
  // No verb here: the turn line already prints the phase as its verb, and
  // "diagnosed   diagnosed: ..." is the page stuttering at itself.
  return parts.length ? parts.join(', ') : 'no evidence recorded';
}

// Threads keyed by `thread`, each carrying its turns in seq order.  The map is
// returned as a list in first-seen order so the result does not depend on the
// insertion order of a Map a caller happens to build.
function groupAgentTurns(turns) {
  const order = [];
  const byThread = new Map();
  const sorted = arr(turns).filter(isObj).slice().sort((a, b) => turnSeq(a) - turnSeq(b));
  for (const turn of sorted) {
    const key = threadOf(turn);
    let thread = byThread.get(key);
    if (!thread) {
      thread = {
        key,
        turns: [],
        firstSeq: turnSeq(turn),
        lastSeq: turnSeq(turn),
        agents: [],
        node_id: null,
        intuition_id: null,
        status: '',
      };
      byThread.set(key, thread);
      order.push(thread);
    }
    thread.turns.push(turn);
    thread.firstSeq = Math.min(thread.firstSeq, turnSeq(turn));
    thread.lastSeq = Math.max(thread.lastSeq, turnSeq(turn));
    const agent = str(turn.agent, 'agent');
    if (thread.agents.indexOf(agent) === -1) thread.agents.push(agent);
    if (str(turn.node_id)) thread.node_id = str(turn.node_id);
    if (str(turn.intuition_id)) thread.intuition_id = str(turn.intuition_id);
    if (str(turn.status)) thread.status = str(turn.status);
  }
  return order;
}

// Newest first by the seq of a thread's latest turn -- the order a live feed
// wants, because the thread being written is the one to read.  `newestFirst`
// false reverses it, which is how a scoped transcript becomes one branch's
// story told from its founding intuition forward.
function orderThreads(threads, newestFirst) {
  const direction = newestFirst === false ? -1 : 1;
  return arr(threads).slice().sort((a, b) => {
    const byLast = (num(b && b.lastSeq, -1) - num(a && a.lastSeq, -1)) * direction;
    if (byLast) return byLast;
    return (num(b && b.firstSeq, -1) - num(a && a.firstSeq, -1)) * direction;
  });
}

// Consecutive turns by the same speaker inside one thread are one block with
// sub-steps, not five headers on five cards.  `agent` is the speaker; a change
// of speaker starts a new block.
function mergeTurnBlocks(turns) {
  const blocks = [];
  for (const turn of arr(turns).filter(isObj)) {
    const agent = str(turn.agent, 'agent');
    const last = blocks.length ? blocks[blocks.length - 1] : null;
    if (last && last.agent === agent) last.turns.push(turn);
    else blocks.push({ agent, turns: [turn] });
  }
  return blocks;
}

// Scoped to one branch, a turn that reports on the whole round ("here are the
// four drafts, three were novel") is mostly other branches' business.  The one
// draft this branch grew out of is the one to read, and it is already in the
// turn: narrowing the rows is enough, and copying it into the branch's own
// thread would put one utterance in two places with two seqs.
//
// The picker is separate from the drawing so the rule can be checked without a
// DOM.  Three outcomes matter, and the renderer says which one it got: nothing
// asked for, an id this turn does not mention (the whole list comes back, since
// dropping every row would read as "the round drafted nothing"), and a real
// narrowing.
function narrowToDraft(items, wanted) {
  const list = arr(items).filter(isObj);
  const id = str(wanted);
  if (!id) return { items: list, narrowed: false, found: false, total: list.length };
  const picked = list.filter((item) => str(item.intuition_id) === id);
  if (!picked.length) return { items: list, narrowed: false, found: false, total: list.length };
  return { items: picked, narrowed: picked.length < list.length, found: true, total: list.length };
}

// What a screened factor's record says, in words a reader can use.  The five
// codes below come from `FactorVerdict.status`, and none of them is a sentence:
// `field_not_in_cache` is an internal name.
//
// The pass/fail answer is not among them either.  It travels separately as the
// boolean `data_available`, which is why keying the chip (and the grey-out) on
// the status string left every real run unstyled: the emitter never writes
// `accepted` or `rejected`, those two exist only in journals from before the
// enum.  Both are kept so an older fixture still renders.
const FACTOR_STATUS_LABELS = {
  data_available: 'computes',
  expression_unparseable: 'unparseable',
  field_not_in_cache: 'field missing',
  not_registered: 'not registered',
  evaluation_failed: 'evaluation failed',
  accepted: 'accepted',
  rejected: 'rejected',
};

// The codes that mean the factor did not survive.  Used only when the record
// carries no `data_available` boolean to answer the question itself.
const FACTOR_STATUS_FAILURES = [
  'expression_unparseable', 'field_not_in_cache', 'not_registered', 'evaluation_failed', 'rejected',
];

function factorVerdict(record) {
  const raw = str(record.status);
  // An unknown code is shown as itself.  Tidying it into "unknown" would hide
  // the one word that says what the emitter actually wrote.
  const label = Object.prototype.hasOwnProperty.call(FACTOR_STATUS_LABELS, raw)
    ? FACTOR_STATUS_LABELS[raw]
    : raw;
  let dropped;
  if (record.data_available === false) dropped = true;
  else if (record.data_available === true) dropped = false;
  else dropped = FACTOR_STATUS_FAILURES.indexOf(raw) !== -1;
  return { raw, label, dropped };
}

// How many factor drafts came back, against how many were asked for.  In root
// mode the emitter's `returned` counts *sets* while `requested` counts factors,
// so a root that produced two of six factors used to read "1 returned of 6
// requested".  A payload that carries `set_count` has already switched its
// `returned` to a draft count; one that does not is summed from the sets, which
// is authoritative and true under either shape.
function proposeCount(payload) {
  const sets = arr(payload.sets).filter(isObj);
  const drafts = sets.reduce((total, set) => total + arr(set.drafts).filter(isObj).length, 0);
  const setCount = num(payload.set_count, null);
  return {
    returned: setCount === null ? drafts : num(payload.returned, drafts),
    requested: num(payload.requested, null),
    sets: setCount === null ? sets.length : setCount,
  };
}

function proposeSummary(payload) {
  const count = proposeCount(payload);
  const across = count.sets > 1 ? ` across ${count.sets} sets` : '';
  return `${str(payload.mode, 'root')} mode \u00b7 ${count.returned} returned of `
    + `${count.requested === null ? DASH : count.requested} requested${across}`;
}

// The engine's chosen candidate for one select event, whether it wrote the
// whole record under `chosen` or only the label.  Null means the walk looked at
// a fork and took nothing -- a refusal, which is a fact the ledger has to show
// rather than a hole to skip over.
function chosenOf(hop) {
  if (!isObj(hop)) return null;
  if (isObj(hop.chosen)) return hop.chosen;
  const label = str(hop.chosen_label);
  if (!label) return null;
  const candidates = arr(hop.candidates).filter(isObj);
  for (const candidate of candidates) {
    if (str(candidate.label) === label) return candidate;
  }
  return null;
}

function chosenChildId(hop) {
  const chosen = chosenOf(hop);
  return chosen ? str(chosen.child_id) : '';
}

// A descent is one attempt of the depth-first walk: from wherever it stood,
// down through the forks it chose, until it either reached a node it could
// expand or found nothing left to try.  Two boundaries cut it.
//
// The first is any event that acts on what the walk found: an expand, an
// evaluate or a backtrack ends the attempt, and a select after one of those
// starts the next.
//
// The second is a break in the chain.  Contiguity alone is not enough, because
// the walk backtracks: when a subtree yields no expandable leaf it emits a
// select for the fork, recurses into the next-best child, and the parent of
// that next select is an ancestor rather than the child just chosen.  So a
// select starts a new attempt when the previous hop's chosen child is not the
// parent this hop selects under -- or when the previous hop chose nothing at
// all, because a refusal leaves the walk where it stood and whatever it tries
// next belongs to a new attempt, not to the ballot that already failed.
function groupDescents(events, upto) {
  const list = arr(events);
  const descents = [];
  const limit = Math.min(num(upto, list.length - 1), list.length - 1);
  let current = null;
  const start = (event, index) => {
    current = { hops: [], firstSeq: num(event.seq, index), lastSeq: num(event.seq, index) };
    descents.push(current);
  };
  for (let index = 0; index <= limit; index += 1) {
    const event = list[index];
    if (!isObj(event)) continue;
    const name = str(event.event);
    if (name === 'select') {
      if (current) {
        const previous = current.hops[current.hops.length - 1];
        const arrivedAt = chosenChildId(previous);
        if (!arrivedAt || arrivedAt !== str(event.parent_id)) current = null;
      }
      if (!current) start(event, index);
      current.hops.push(event);
      current.lastSeq = num(event.seq, index);
      continue;
    }
    if (name === 'expand' || name === 'evaluate' || name === 'backprop') current = null;
  }
  for (const descent of descents) {
    descent.finalChildId = descentLeaves(descent.hops);
    descent.parentId = descent.hops.length ? str(descent.hops[0].parent_id) : '';
    // The attempt's last hop with no chosen child is where it died; the card
    // says so instead of pretending the attempt ended on an arrival.
    const last = descent.hops.length ? descent.hops[descent.hops.length - 1] : null;
    descent.refusedAt = last && !chosenOf(last) ? str(last.parent_id) : '';
  }
  return descents;
}

// The node a descent arrived at: the chosen candidate of its deepest hop.  A
// proper descent lists the root's choice first and the leaf's last, so this is
// normally the last hop; taking the maximum depth instead of the last item is
// what keeps a journal written in another order readable.
function descentLeaves(hops) {
  let best = '';
  let bestDepth = -1;
  for (const hop of arr(hops)) {
    const chosen = chosenOf(hop);
    if (!chosen) continue;
    const childId = str(chosen.child_id);
    if (!childId) continue;
    const depth = num(chosen.depth, 0);
    if (depth >= bestDepth) {
      bestDepth = depth;
      best = childId;
    }
  }
  return best;
}

// Why a select that chose nothing came back empty, read off the candidates it did
// record.  A live candidate under a fork the walk refused means the walk had
// already been into every child it could still reach, so the engine excluded
// them; a fork whose candidates are all terminal is a different fact, and a
// select with no candidates at all is a third.  Saying "nothing could be
// expanded" while printing two scored, non-terminal candidates is the one
// reading that contradicts the table underneath it.
function refusalText(hop) {
  const parent = str(hop.parent_id, DASH);
  const candidates = arr(hop.candidates).filter(isObj);
  if (!candidates.length) return `nothing left to expand under ${parent}: the select recorded no candidates`;
  const live = candidates.filter((candidate) => candidate.terminal !== true);
  if (live.length) {
    return `no untried child left under ${parent} \u2014 every candidate below is terminal or already walked`;
  }
  return `every candidate under ${parent} is terminal`;
}

// ---- the journal reducer -----------------------------------------------
// One pass over events[0..upto] produces the whole view model: the node map, the
// per-node expand record, the last select each child appeared in, and the credit
// series.  The live view calls it with the full event list and the replay
// scrubber calls it with a prefix, which is the entire mechanism behind the
// scrubber -- there is no second code path that could disagree with the first.

function replayEvents(events, upto, rootHint) {
  const nodes = new Map();
  const expandByNode = new Map();
  const selectByChild = new Map();
  // What each expansion offered and how many of those candidates survived
  // validation.  It is keyed by the node being expanded, because that is the only
  // id both writers share: the agents speak before the proposal line is written,
  // so a turn can never carry its own outcome and the page joins them instead.
  const proposalByNode = new Map();
  const creditSeries = [];
  const evaluationSeries = [];
  const agentTurns = [];

  let rootId = str(rootHint, 'root');
  let creditsSpent = 0;
  let evaluations = 0;
  let cacheHits = 0;
  let lastPhi = null;
  let lastExpandedId = null;
  let lastSeq = null;
  let runStart = null;
  let runEnd = null;
  let stopReason = null;
  // What the run looked like at this point in the log, and whether it had
  // announced itself yet.  The header's badge reads these while the page
  // replays: the server's own reading covers the whole journal, so it would
  // say "running" for a run that had already ended by the time the reader is
  // looking.
  let runState = 'idle';
  let sawStart = false;
  let lastT = null;

  ensureNode(nodes, rootId, 0);

  const limit = Math.min(upto, events.length - 1);
  for (let index = 0; index <= limit; index += 1) {
    const event = events[index];
    if (!isObj(event)) continue;
    const seq = num(event.seq, index);
    lastSeq = seq;
    lastT = num(event.t, lastT);

    switch (str(event.event)) {
      case 'run_start': {
        runStart = event;
        sawStart = true;
        if (str(event.root_id)) rootId = str(event.root_id);
        ensureNode(nodes, rootId, 0);
        // A continuation opens a new budget and a new ledger, so the counters
        // restart with it.  Carrying the earlier run's spend forward put that
        // run's credits beside the newer run's budget, and the header then read
        // as a spend no run had ever made.  The tree is not reset: the nodes
        // the new run inherited are still the nodes that exist.
        creditsSpent = 0;
        evaluations = 0;
        cacheHits = 0;
        lastPhi = null;
        runState = 'running';
        runEnd = null;
        stopReason = null;
        break;
      }
      case 'select': {
        for (const candidate of arr(event.candidates).filter(isObj)) {
          const childId = str(candidate.child_id);
          if (childId) selectByChild.set(childId, event);
        }
        break;
      }
      case 'expand': {
        const depth = num(event.depth, 1);
        const parent = ensureNode(nodes, str(event.parent_id), depth - 1);
        const node = ensureNode(nodes, str(event.node_id), depth);
        if (!node) break;
        const taken = isObj(event.taken) ? event.taken : {};
        const label = str(taken.label, str(event.chosen_label, ''));
        node.parent = str(event.parent_id);
        node.depth = depth;
        node.edge_label = label;
        node.detail = str(taken.detail, '');
        node.offered_truncated = event.offered_truncated === true;
        node.offered = arr(event.offered).filter(isObj).map((action) => ({
          label: str(action.label),
          kind: str(action.kind),
          detail: str(action.detail),
          prior: num(action.prior, 1),
        }));
        node.taken = {
          label,
          kind: str(taken.kind),
          detail: str(taken.detail),
          prior: num(taken.prior, 1),
        };
        if (parent) {
          parent.children[label] = node.node_id;
          parent.child_labels[label] = node.detail;
        }
        // The engine writes the child's own record on the expand event under
        // `taken.node`: which program built it, what it cost, and whether it can
        // be expanded again.  Those three are read here and never derived -- the
        // page has no second opinion about a charge or a terminal flag.
        const built = isObj(taken.node) ? taken.node : null;
        if (built) {
          if (str(built.edge_kind)) node.edge_kind = str(built.edge_kind);
          if (typeof built.credits_charged === 'number' && Number.isFinite(built.credits_charged)) {
            node.credits_charged = built.credits_charged;
          }
          if (built.terminal === true || built.terminal === false) node.terminal = built.terminal;
          // The engine writes the child's factor set on the record it builds
          // for the child, so a journal-only run -- no sidecar to merge -- still
          // knows what a node carries and the coverage card is not blank.
          if (Array.isArray(built.factor_names) && built.factor_names.length) {
            node.factor_names = built.factor_names.map((value) => str(value));
          }
        }
        expandByNode.set(node.node_id, event);
        lastExpandedId = node.node_id;
        break;
      }
      case 'evaluate': {
        const node = ensureNode(nodes, str(event.node_id), 0);
        if (!node) break;
        const valid = event.valid_q === undefined ? true : event.valid_q === true;
        node.evaluated = true;
        // The sequence number of the measurement.  A node's result is final the
        // moment it is measured, so this is what tells the page whether the
        // reading was already available at the position being replayed.
        node.evaluatedAt = seq;
        node.gate_passed = event.gate_passed === undefined ? valid : event.gate_passed === true;
        node.gate_failures = arr(event.gate_failures).map((value) => str(value));
        const q = typeof event.q === 'number' && Number.isFinite(event.q) ? event.q : null;
        node.q_value = valid ? q : null;
        if (typeof event.own_q === 'number' && Number.isFinite(event.own_q)) node.own_q = event.own_q;
        // The measurement's usability is a separate fact from the gate: an
        // evaluation can produce a number that the gate rejects, and it can
        // produce no number at all.  The chart draws those two differently, so
        // the event's own reading is kept rather than folded into the verdict.
        const usable = event.valid_q === false ? false
          : event.measurement_valid === false ? false : true;
        node.cached = event.cached === true;
        node.credits_spent = num(event.credits_spent, 0);
        if (typeof event.phi === 'number' && Number.isFinite(event.phi)) {
          node.phi = event.phi;
          lastPhi = event.phi;
        }
        if (isObj(event.metrics)) node.metrics = event.metrics;
        // ``credits_spent`` on an evaluate event is the ledger's running total at
        // that moment, not the cost of this one evaluation -- so it is read, not
        // added.  Summing it produces a total that grows quadratically and a
        // credit chart that disagrees with the header beside it.
        creditsSpent = num(event.credits_spent, creditsSpent);
        evaluations += 1;
        if (node.cached) cacheHits += 1;
        creditSeries.push({ seq, node_id: node.node_id, credits: creditsSpent, phi: node.phi });
        // One point per evaluation, in the order the search made them.  This is
        // the chart's x axis, so it is order of occurrence and not node id.
        const evaluated = isObj(event.node) ? event.node : null;
        if (!node.edge_kind && evaluated && str(evaluated.edge_kind)) {
          node.edge_kind = str(evaluated.edge_kind);
        }
        // The record the engine wrote for the measured node carries the sums the
        // tree keeps: how much Q the node has collected and how many of those
        // readings were valid.  They are the log's to say, and a reader
        // scrubbing back must not see the finished run's numbers on a node the
        // log has not measured yet.
        if (evaluated && typeof evaluated.q_sum === 'number' && Number.isFinite(evaluated.q_sum)) {
          node.q_sum = evaluated.q_sum;
        }
        if (evaluated && typeof evaluated.q_valid === 'number' && Number.isFinite(evaluated.q_valid)) {
          node.q_valid = evaluated.q_valid;
        }
        // The charge belongs to the measurement: the expansion record carries
        // the node's charge before it was measured, which is zero.
        if (evaluated && typeof evaluated.credits_charged === 'number'
            && Number.isFinite(evaluated.credits_charged)) {
          node.credits_charged = evaluated.credits_charged;
        }
        if (node.terminal === null && evaluated && (evaluated.terminal === true || evaluated.terminal === false)) {
          node.terminal = evaluated.terminal;
        }
        if ((!Array.isArray(node.factor_names) || !node.factor_names.length) && evaluated
            && Array.isArray(evaluated.factor_names) && evaluated.factor_names.length) {
          node.factor_names = evaluated.factor_names.map((value) => str(value));
        }
        evaluationSeries.push({
          seq,
          node_id: node.node_id,
          own_q: typeof event.own_q === 'number' && Number.isFinite(event.own_q) ? event.own_q : null,
          gate_passed: node.gate_passed === true,
          usable,
          credits: creditsSpent,
          depth: num(node.depth, 0),
        });
        break;
      }
      case 'backprop': {
        // Post-state snapshots.  They are assigned, never re-derived: the engine
        // folds every valid Q along the path, and re-deriving that here would
        // only reproduce an approximation of a number we were handed exactly.
        // The engine writes two numbers per visited node: the node's own Q and
        // the best Q found anywhere below it.  Older journals wrote a single
        // `q_value` under the node's own name, so both spellings are read --
        // otherwise every ancestor's score is silently dropped for every run
        // written by the current engine.
        for (const entry of arr(event.visited).filter(isObj)) {
          const node = ensureNode(nodes, str(entry.node_id), 0);
          if (!node) continue;
          node.visits = num(entry.visits, node.visits);
          const own = typeof entry.own_q === 'number' && Number.isFinite(entry.own_q)
            ? entry.own_q
            : typeof entry.q_value === 'number' && Number.isFinite(entry.q_value)
              ? entry.q_value : null;
          if (own !== null) {
            node.own_q = own;
            node.q_value = own;
          }
          if (typeof entry.subtree_best === 'number' && Number.isFinite(entry.subtree_best)) {
            node.subtree_best = entry.subtree_best;
          }
        }
        break;
      }
      case 'skip': {
        const node = nodes.get(str(event.node_id));
        if (node) node.skip_reason = str(event.reason);
        break;
      }
      // The proposal chain's utterances.  Copied whole, because the transcript
      // is a record of what was said and a renderer that needed a field the
      // reducer dropped would be a renderer reading an edited minute.
      case 'agent': {
        agentTurns.push(Object.assign({}, event));
        break;
      }
      // What the expansion offered and what survived.  Kept under the node so the
      // turns on that node can be read against it; the last line for a node wins,
      // because a re-expansion is the record's final word on that node.
      case 'proposal': {
        const proposedFor = str(event.node_id);
        if (proposedFor) proposalByNode.set(proposedFor, Object.assign({}, event));
        break;
      }
      // The critique is the fifth speaker and predates the `agent` event, so it
      // is folded into the same list rather than given a second stream.
      case 'critique': {
        const turn = critiqueTurn(event);
        if (turn) agentTurns.push(turn);
        break;
      }
      case 'state': {
        const kind = str(event.state);
        if (kind === 'stopped') stopReason = 'stopped by the operator';
        else if (kind === 'paused') runState = 'paused';
        else if (kind === 'resumed') runState = 'running';
        break;
      }
      case 'run_end': {
        runEnd = event;
        runState = event.stopped === true ? 'stopped' : 'finished';
        break;
      }
      default:
        break;
    }
  }

  if (runState === 'idle' && sawStart) runState = 'running';

  return {
    source: 'journal',
    nodes,
    rootId,
    expandByNode,
    selectByChild,
    proposalByNode,
    creditSeries,
    creditsSpent,
    evaluations,
    cacheHits,
    lastPhi,
    lastExpandedId,
    lastSeq,
    lastT,
    runState,
    runStart,
    runEnd,
    stopReason,
    hasJournal: true,
    // Everything below is the prefix's own record: the utterances made so far,
    // the evaluations made so far, and the descents completed so far.  A
    // scrubber that stops mid-descent shows the hops it has seen, which is the
    // honest answer to "what had the walk chosen at this point".
    agentTurns,
    evaluationSeries,
    descents: groupDescents(events, limit),
  };
}

// ---- the sidecar as a view ---------------------------------------------

function sidecarNodeMap(payload) {
  const map = new Map();
  for (const raw of arr(payload && payload.nodes)) {
    if (!isObj(raw)) continue;
    const id = str(raw.node_id);
    if (!id) continue;
    const node = blankNode(id, num(raw.depth, 0));
    node.parent = raw.parent === null || raw.parent === undefined ? null : str(raw.parent);
    node.gate_passed = raw.gate_passed === true;
    node.evaluated = raw.evaluated === true;
    node.gate_failures = arr(raw.gate_failures).map((value) => str(value));
    node.visits = num(raw.visits, 0);
    node.q_sum = num(raw.q_sum, 0);
    node.q_valid = num(raw.q_valid, 0);
    node.own_q = typeof raw.own_q === 'number' && Number.isFinite(raw.own_q) ? raw.own_q : null;
    node.factor_names = arr(raw.factor_names).map((value) => str(value));
    node.config_hash = str(raw.config_hash);
    node.path = arr(raw.path).map((value) => str(value));
    node.signal = isObj(raw.signal) ? raw.signal : null;
    node.gating = isObj(raw.gating) ? raw.gating : null;
    node.composition = isObj(raw.composition) ? raw.composition : null;
    node.metrics = isObj(raw.metrics) ? raw.metrics : null;
    node.edge_kind = str(raw.edge_kind, str(raw.kind, ''));
    node.credits_charged = typeof raw.credits_charged === 'number' && Number.isFinite(raw.credits_charged)
      ? raw.credits_charged : null;
    node.terminal = raw.terminal === true ? true : raw.terminal === false ? false : null;
    node.child_labels = isObj(raw.child_labels) ? Object.assign({}, raw.child_labels) : {};
    node.children = {};
    const children = isObj(raw.children) ? raw.children : {};
    for (const key in children) {
      const childId = str(children[key]);
      node.children[str(key)] = childId;
      const child = map.get(childId);
      if (child) child.edge_label = str(key);
    }
    map.set(id, node);
  }
  // A second sweep for the children whose own record has not been read yet, so
  // a flush order that wrote the parent map first still links up.
  for (const node of map.values()) {
    for (const key in node.children) {
      const child = map.get(node.children[key]);
      if (child && !child.edge_label) child.edge_label = str(key);
    }
  }
  return map;
}

function sidecarView(payload, nodes) {
  const rootId = str(payload && payload.root_id, nodes.has('root') ? 'root' : firstRoot(nodes));
  ensureNode(nodes, rootId, 0);
  return {
    source: 'sidecar',
    nodes,
    rootId,
    expandByNode: new Map(),
    selectByChild: new Map(),
    creditSeries: [],
    creditsSpent: num(payload && payload.credits_spent_total, 0),
    evaluations: null,
    cacheHits: null,
    lastPhi: null,
    lastExpandedId: null,
    lastSeq: null,
    runStart: null,
    runEnd: null,
    stopReason: null,
    hasJournal: false,
    // A sidecar records configurations, not conversations.  The empty lists
    // are the answer to "why is Talk empty", not a hole in the payload.
    agentTurns: [],
    evaluationSeries: [],
    descents: [],
  };
}

function firstRoot(nodes) {
  for (const [id, node] of nodes) {
    if (node.parent === null) return id;
  }
  return nodes.keys().next().value || 'root';
}

// The journal carries actions and scores; the sidecar carries configurations.
// Neither is a superset of the other, so the two are merged field by field --
// each side only fills what the other left empty.  A node's factor set and its
// specs are fixed at creation, so filling them from the flushed sidecar cannot
// leak future state into a replayed prefix.
// The fields a node is born with.  They are fixed the moment the node is
// created, so a copy of them from the sidecar cannot show a reader a result
// that had not happened yet at the position being read.
const CREATION_FIELDS = ['signal', 'gating', 'composition', 'config_hash'];
// The fields a measurement produces.  These are the log's to say: the sidecar
// holds the finished run's numbers, and a reader scrubbing back must not see
// them on a node the log has not measured yet.  A journal that never wrote one
// of them leaves it absent rather than borrowing the sidecar's value.
const MEASUREMENT_FIELDS = ['metrics', 'skip_reason', 'q_sum', 'q_valid',
  'credits_charged', 'terminal'];

function enrichFromSidecar(view, sidecarNodes) {
  if (!sidecarNodes || !sidecarNodes.size) return;
  // A run with no journal is read from the sidecar alone, so every field comes
  // from it.  A run with a journal is read from the journal, and the sidecar
  // only supplies what the journal could not have known.
  const journalled = view.source === 'journal';
  const fields = journalled
    ? CREATION_FIELDS
    : CREATION_FIELDS.concat(MEASUREMENT_FIELDS);
  for (const [id, node] of view.nodes) {
    const ref = sidecarNodes.get(id);
    if (!ref) continue;
    for (const key of fields) {
      if (node[key] === null || node[key] === undefined) node[key] = ref[key];
    }
    if ((!Array.isArray(node.factor_names) || !node.factor_names.length)
        && Array.isArray(ref.factor_names) && ref.factor_names.length) {
      node.factor_names = ref.factor_names.slice();
    }
    if ((!Array.isArray(node.path) || !node.path.length)
        && Array.isArray(ref.path) && ref.path.length && view.source === 'sidecar') {
      node.path = ref.path.slice();
    }
    if (node.edge_label === null || node.edge_label === undefined) node.edge_label = ref.edge_label;
    if (!node.detail) node.detail = ref.detail;
    // The sidecar names every node's program, so a run read without its journal
    // still colours its edges.  The four program names and the engine's own
    // bookkeeping kinds both travel in `edge_kind`; the tree colours the four
    // and leaves the rest neutral.
    if (!node.edge_kind && str(ref.edge_kind)) node.edge_kind = str(ref.edge_kind);
    // The measurement's own facts, which start out holding a value rather than
    // nothing and so cannot go through the list above.  A run read from its
    // journal takes them from the journal.
    if (!journalled) {
      if (!node.cached && ref.cached) node.cached = true;
      if (!node.gate_failures.length && ref.gate_failures.length) {
        node.gate_failures = ref.gate_failures.slice();
      }
    }
  }
}

// The path is the chain of edge labels from the root, derived rather than stored
// so that a node which exists only in the journal still reads its own history.
function pathOf(view, node) {
  const chain = [];
  let current = node;
  let guard = 0;
  while (current && current.parent && guard < 64) {
    chain.push(str(current.edge_label, DASH));
    current = view.nodes.get(str(current.parent));
    guard += 1;
  }
  chain.reverse();
  return chain;
}

// Events carry action labels rather than factor lists, so a replayed node's
// factor set is rebuilt from the labels on its own edges: `add_factor:x`
// appends, `remove_factor:x` drops, `replace_factor:a->b` swaps.  The edges are
// collected by walking up to the root and then replayed root-downward, because
// the order the mutations must be applied in is the order the actions were
// taken -- applying them while walking up would undo the search.  The sidecar's
// factor_names wins whenever it exists, since it is the same answer written down
// by the engine itself.
function factorsOf(view, node) {
  if (Array.isArray(node.factor_names) && node.factor_names.length) return node.factor_names;
  if (Array.isArray(node.path) && node.path.length) return node.path.slice();
  const edges = [];
  let current = node;
  let guard = 0;
  while (current && current.parent && guard < 64) {
    edges.push(str(current.edge_label, ''));
    current = view.nodes.get(str(current.parent));
    guard += 1;
  }
  edges.reverse();
  const names = [];
  for (const label of edges) {
    const separator = label.indexOf(':');
    if (separator === -1) continue;
    const kind = label.slice(0, separator);
    const argument = label.slice(separator + 1);
    if (kind === 'add_factor') {
      if (argument && names.indexOf(argument) === -1) names.push(argument);
    } else if (kind === 'remove_factor') {
      const at = names.indexOf(argument);
      if (at !== -1) names.splice(at, 1);
    } else if (kind === 'replace_factor') {
      const parts = argument.split('->');
      const at = names.indexOf(parts[0]);
      if (at !== -1) names.splice(at, 1, parts[1]);
    }
  }
  return names;
}

// ---- layout -------------------------------------------------------------
// Depth drives x; the leaves stack in node-id order, and every parent sits at
// the midpoint of its first and last child.  This is the Reingold-Tilford
// recursion with a running cursor instead of a contour table: each subtree
// reports how many leaf rows it occupies, and a parent lays its children out
// from top to bottom, pushing each one past the previous one's bottom edge so
// nothing overlaps.  The cursor wastes a little whitespace above a subtree whose
// first child is itself low, which costs nothing on a tree this small and buys
// a layout with no contour bookkeeping and no second pass.

function buildChildIndex(nodes) {
  const index = new Map();
  const link = (parentId, childId) => {
    if (!parentId || !childId || !nodes.has(parentId) || !nodes.has(childId)) return;
    let list = index.get(parentId);
    if (!list) {
      list = [];
      index.set(parentId, list);
    }
    if (list.indexOf(childId) === -1) list.push(childId);
  };
  for (const [id, node] of nodes) {
    const children = isObj(node.children) ? node.children : {};
    for (const label in children) link(id, str(children[label]));
  }
  // The parent field is authoritative even where a parent's own children map was
  // never flushed, so a node cannot go missing over a write order.
  for (const [id, node] of nodes) link(str(node.parent), id);
  for (const list of index.values()) list.sort(cmpNodeId);
  return index;
}

function layoutTree(nodes, rootId) {
  const index = buildChildIndex(nodes);
  const pos = new Map();
  const root = nodes.get(str(rootId)) || nodes.get(firstRoot(nodes));
  if (!root) return { pos, width: 0, height: 0 };

  // Bottom-up: every subtree gets a box height in leaf rows, the offset of its
  // own node inside that box, and -- for a child -- the origin of its box inside
  // the parent's box.  The three numbers are what the top-down pass needs.
  //
  // The pass is guarded rather than trusting the payload: a sidecar whose parent
  // chain loops back on itself is malformed input, and descending it twice is
  // the difference between a readable tree and a stack overflow.  The node is
  // seeded as a one-row leaf before its children are visited, so an edge that
  // closes a cycle finds the defaults waiting rather than undefined.
  const measured = new Set();
  const measure = (id) => {
    const node = nodes.get(id);
    if (!node || measured.has(id)) return;
    measured.add(id);
    node.boxHeight = 1;
    node.offset = 0;
    node.boxTop = 0;
    const kids = index.get(id) || [];
    if (!kids.length) return;
    let cursor = 0;
    for (const kidId of kids) {
      const kid = nodes.get(kidId);
      measure(kidId);
      if (!kid) continue;
      kid.boxTop = cursor;
      cursor += Number.isFinite(kid.boxHeight) ? kid.boxHeight : 1;
    }
    node.boxHeight = Math.max(cursor, 1);
    const first = nodes.get(kids[0]);
    const last = nodes.get(kids[kids.length - 1]);
    node.offset = (first.boxTop + first.offset + last.boxTop + last.offset) / 2;
  };
  measure(root.node_id);

  // Top-down: a child sits in its own box, which starts at the offset the
  // bottom-up pass recorded, so each generation is placed inside the one above.
  // The offsets above are in leaf rows; this is where a row becomes pixels.
  const placed = new Set();
  const place = (id, origin) => {
    if (placed.has(id)) return;
    placed.add(id);
    const node = nodes.get(id);
    const depth = Number.isFinite(node.depth) && node.depth >= 0 ? node.depth : 0;
    pos.set(id, { x: depth * COL_W, y: (origin + node.offset) * ROW_H, depth });
    for (const kidId of index.get(id) || []) {
      const kid = nodes.get(kidId);
      if (!kid) continue;
      place(kidId, origin + (Number.isFinite(kid.boxTop) ? kid.boxTop : 0));
    }
  };
  place(root.node_id, 0);

  let width = 0;
  let height = 0;
  for (const point of pos.values()) {
    width = Math.max(width, point.x);
    height = Math.max(height, point.y);
  }
  return { pos, width: width + NODE_R * 2, height: height + NODE_R * 2 + 10 };
}

// ---- descent path -------------------------------------------------------
// The chain the walk actually took to reach the node the last expansion created.
// It is read off the parent links rather than reassembled from the select events,
// because a select event says which sibling won, not the chain that led there;
// the tree's own parentage is the chain.

function descentPath(view) {
  const ids = new Set();
  const edges = new Set();
  let node = view.lastExpandedId ? view.nodes.get(str(view.lastExpandedId)) : null;
  let guard = 0;
  while (node && guard < 64) {
    ids.add(node.node_id);
    if (node.parent) {
      edges.add(node.node_id);
      const parent = view.nodes.get(str(node.parent));
      if (!parent) break;
      ids.add(parent.node_id);
      node = parent;
    } else {
      break;
    }
    guard += 1;
  }
  return { ids, edges };
}

// ---- edge kinds ---------------------------------------------------------
// The four programs the chain can propose through.  A node's program is the
// engine's `edge_kind`; when the journal prefix has not reached the record that
// carries it, the server's card is asked before the edge falls back to neutral.
// Nothing here maps one kind onto another -- `intuition_root` is drawn as what
// it is, and a kind outside the four is drawn as an ordinary edge.
const EDGE_KINDS = ['intuition_root', 'factor_edit', 'strategy_edit', 'joint_edit'];

function edgeKindOf(id, node) {
  const own = str(node && node.edge_kind);
  if (EDGE_KINDS.indexOf(own) !== -1) return own;
  const card = ViewerPolicy.cardFor(id, state.cards);
  const fromCard = card && isObj(card.edge) ? str(card.edge.kind) : '';
  return EDGE_KINDS.indexOf(fromCard) !== -1 ? fromCard : '';
}

// ---- view selection -----------------------------------------------------
// The live tree and the replayed tree are two renderings of one run, and they
// are the same reducer at two lengths of the event list.  Switching between
// them costs nothing because the event list itself is never rebuilt.

function rootHint() {
  if (state.sidecar && str(state.sidecar.root_id)) return str(state.sidecar.root_id);
  for (const event of state.events) {
    if (str(event.event) === 'run_start' && str(event.root_id)) return str(event.root_id);
  }
  return 'root';
}

function hasJournal() {
  return !!(state.runMeta && state.runMeta.has_journal === true);
}

function currentView() {
  if (!state.runId) return null;
  if (hasJournal()) {
    const upto = state.view === 'replay' ? state.replayIndex : state.events.length - 1;
    return replayEvents(state.events, upto, rootHint());
  }
  if (!state.sidecarNodes || !state.sidecarNodes.size) return null;
  const view = sidecarView(state.sidecar, new Map(state.sidecarNodes));
  return view;
}

// A viewer that has never reached its API must not look like a viewer showing
// an empty run: dashes, an idle badge and three silent cards read as "nothing
// happened here", which is a different problem from "nothing is connected".
function renderDisconnected() {
  const offline = !state.connected;
  // The panel keeps its own record of what it is showing, so a view that puts
  // something else in it has to clear that record.  Without this the last
  // signature survives the disconnect and the first poll after reconnecting
  // would decide the panel already matched and leave it empty.
  delete refs.detailPanel.dataset.panelSignature;
  delete refs.detailPanel.dataset.panelNode;
  refs.detailPanel.replaceChildren(el('p', 'empty', offline
    ? 'Not connected to the search server. The strip above says what could not be reached.'
    : 'No run selected. Choose one from the run list above.'));
  renderObservatoryEmpty(offline
    ? 'Not connected to the search server. The strip above says what could not be reached.'
    : 'No run selected. Choose one from the run list above.');
  if (offline) {
    // An empty dropdown reads as a broken control; a line of text reads as an
    // answer.  The picker is repopulated as soon as the server answers.
    renderRunPicker();
    refs.statusBadge.dataset.state = 'offline';
    refs.statusBadge.textContent = 'offline';
    refs.runId.textContent = DASH;
    for (const ref of [refs.statCredits, refs.statPhi, refs.statNodes, refs.statEvals,
      refs.statCache, refs.statWindow, refs.statUniverse, refs.statNames, refs.statSeed,
      refs.statLastEvent, refs.statAgentTurns]) {
      ref.textContent = DASH;
    }
    refs.statPhiFill.style.width = '0%';
  }
}

function render() {
  const view = currentView();
  state.current = view;
  if (!view) {
    renderDisconnected();
    return;
  }
  enrichFromSidecar(view, state.sidecarNodes);
  renderHeader(view);
  renderTree(view);
  renderDetail(view);
  renderObservatory(view);
  renderReplayControls();
}

// ---- run header ---------------------------------------------------------

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

function ledgerFor(view) {
  const status = state.status;
  const live = isObj(status) && isObj(status.credits) ? status.credits : {};
  const start = isObj(view.runStart) ? view.runStart : {};
  const end = isObj(view.runEnd) ? view.runEnd : {};
  const endCredits = isObj(end.credits) ? end.credits : {};
  const replaying = state.view === 'replay' && view.source === 'journal';

  // The budget belongs to a run, so while the page replays the denominator
  // has to come from the run the cursor is in and not from the newest run the
  // server is watching.  A continued run resets its budget, so the newer run's
  // total beside the older run's spend read as a spend no run had ever made.
  const total = replaying
    ? num(start.total_credits, 0)
    : num(has(live.total, start.total_credits), 0);
  let spent;
  if (replaying) {
    spent = num(view.creditsSpent, 0);
  } else {
    spent = num(has(live.spent, has(endCredits.spent, view.creditsSpent)), 0);
  }
  spent = Math.max(0, spent);

  let phi;
  if (replaying) phi = num(view.lastPhi, null);
  else phi = num(live.phi, null);
  if (phi === null || !Number.isFinite(phi)) {
    phi = total > 0 ? clamp(1 - spent / total, 0, 1) : 0;
  }

  let cacheHits;
  if (replaying) cacheHits = view.cacheHits;
  else cacheHits = num(has(status && status.cache_hits, end.cache_hits), view.cacheHits);

  let evaluations;
  if (replaying) evaluations = view.evaluations;
  else evaluations = num(status && status.evaluations, view.evaluations);

  return { total, spent, phi, cacheHits, evaluations };
}

// The run the page is showing.  While it replays, that is the run the cursor
// is in and not the newest one the tree belongs to: the sidecar holds the
// later run's id, so a reader scrubbing back into an earlier run was being
// told the name of a run they were not looking at.
function runIdFor(view) {
  const replaying = state.view === 'replay' && view.source === 'journal';
  const fromStart = str(view.runStart && view.runStart.run_id);
  const fromSidecar = str(state.sidecar && state.sidecar.run_id);
  const fallback = str(state.runId, DASH);
  return replaying
    ? str(fromStart, str(fromSidecar, fallback))
    : str(fromSidecar, str(fromStart, fallback));
}

// How many names the run on screen scored against, and where that number
// came from.  The header's own universe stat keeps the alias the tree and the
// agents trade under, because that is the identity the run was built on; this
// is the size of the book behind it.
//
// The facts the server carries describe one run -- the newest one in the
// journal -- and while the page replays, the run under the cursor may be an
// earlier one.  Putting the newer run's count beside the older run's numbers
// is the same mistake as borrowing its budget, so the server's facts are used
// only when they are the cursor's run's own; otherwise the run's own opening
// is asked, and a run that recorded neither is drawn as a dash rather than as
// a zero, because no names measured is not the same as no measurement taken.
function measuredUniverse(view) {
  const replaying = state.view === 'replay' && view.source === 'journal';
  const status = state.status;
  const facts = isObj(status) && isObj(status.universe) ? status.universe : {};
  const start = isObj(view.runStart) ? view.runStart : {};
  const cursorRun = str(start.run_id);
  const newestRun = str(status && status.run_id);
  const factsRun = str(facts.run_id);
  const serverScoped = !replaying
    || (!!cursorRun && cursorRun === newestRun && (!factsRun || factsRun === cursorRun));
  const count = num(has(serverScoped ? facts.symbol_count : null, start.universe_symbol_count), null);
  const code = str(has(serverScoped ? facts.index_code : null, start.universe_index_code));
  const source = serverScoped ? str(facts.source) : 'run_start';
  const text = count === null && !code
    ? DASH
    : (count === null ? code : (code ? `${count} \u00b7 ${code}` : String(count)));
  return { text: text, title: universeTitle(source) };
}

// Where the number came from, said where the reader can see it.  A number
// read from the cache's manifest now is not a number measured when the run
// ran, and the page says which of the two it is showing.
function universeTitle(source) {
  if (source === 'run_start') return 'measured when the run started';
  if (source === 'report') return 'measured from the cache when the run ended';
  if (source === 'cache') {
    return 'read from the cache\u2019s manifest now; not measured when the run ran';
  }
  return '';
}

function clockText(t) {
  const seconds = num(t, NaN);
  if (!Number.isFinite(seconds)) return DASH;
  const date = new Date(seconds * 1000);
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function renderHeader(view) {
  const status = state.status;
  // While the page replays, the badge says what the run looked like at the
  // cursor rather than what it looks like now: the server's reading covers the
  // whole journal, so a finished run would still say "running".
  const replaying = state.view === 'replay' && view && view.source === 'journal';
  const liveState = replaying
    ? str(view.runState, 'idle')
    : str(status && status.state, 'idle');
  refs.statusBadge.dataset.state = liveState;
  refs.statusBadge.textContent = liveState;
  refs.statusBadge.title = liveState === 'stopped' ? 'click to resume watching this run' : '';
  refs.statusBadge.style.cursor = liveState === 'stopped' ? 'pointer' : 'default';
  renderControls();

  refs.runId.textContent = runIdFor(view);

  const ledger = ledgerFor(view);
  refs.statCredits.textContent = ledger.total > 0 ? `${ledger.spent} / ${ledger.total}` : `${ledger.spent}`;
  refs.statPhi.textContent = fmt2(ledger.phi);
  refs.statPhiFill.style.width = `${clamp(ledger.phi, 0, 1) * 100}%`;
  refs.statNodes.textContent = String(view.nodes.size);
  refs.statEvals.textContent = Number.isFinite(ledger.evaluations) ? String(ledger.evaluations) : DASH;
  refs.statAgentTurns.textContent = String(arr(view.agentTurns).length);
  refs.statCache.textContent = Number.isFinite(ledger.cacheHits) ? String(ledger.cacheHits) : DASH;

  const start = isObj(view.runStart) ? view.runStart : {};
  const from = str(start.evaluation_start);
  const to = str(start.evaluation_end);
  refs.statWindow.textContent = from || to ? `${from || '?'} ${ARROW} ${to || '?'}` : DASH;
  refs.statUniverse.textContent = str(start.universe, DASH);
  const measured = measuredUniverse(view);
  refs.statNames.textContent = measured.text;
  refs.statNames.title = measured.title;
  refs.statSeed.textContent = start.seed === undefined ? DASH : str(start.seed);
  refs.statLastEvent.textContent = clockText(replaying ? view.lastT : (status && status.last_event_t));
}

// ---- tree canvas --------------------------------------------------------

const clampZoom = (k) => clamp(k, 0.12, 4);

// A fit answers a narrower question than a zoom does.  Zoom is a deliberate act
// and may travel as far as the operator likes; a fit is a claim about the whole
// tree, and the claim only holds while the tree stays legible.  The band is one
// in both directions: the top is the size the layout was drawn for -- COL_W,
// ROW_H and the label truncation are all tuned at scale 1, and a fit that
// enlarges past that buys empty canvas at the price of type that no longer
// matches anything else on the page.  The bottom keeps a deep run from
// collapsing into a strip of pixels.  Clamping the top is what stops a lone
// root from being blown up to fill a panel it has nothing to say to; a fit that
// is too small for its tree is a worse failure than one that is too large,
// because the operator can always zoom, and never the other way round.
const FIT_MIN = 0.15;
const FIT_MAX = 1;
const FIT_PAD = 24;
const clampFit = (k) => clamp(k, FIT_MIN, FIT_MAX);

let currentLayout = { pos: new Map(), width: 0, height: 0 };

// The frame in force is keyed on the content box it was computed for, so the
// same tree on the same canvas is fitted once and a tree that has grown is
// fitted again.
function layoutSignature() {
  return `${Math.round(currentLayout.width)}x${Math.round(currentLayout.height)}`;
}

function viewportGroup() {
  const svg = refs.treeSvg;
  let viewport = svg.querySelector('#viewport');
  if (!viewport) {
    viewport = svgEl('g', { id: 'viewport' });
    svg.appendChild(viewport);
  }
  while (svg.firstChild && svg.firstChild !== viewport) svg.removeChild(svg.firstChild);
  return viewport;
}

function applyTransform() {
  const viewport = refs.treeSvg.querySelector('#viewport');
  if (!viewport) return;
  const { x, y, k } = state.transform;
  viewport.setAttribute('transform', `translate(${x}, ${y}) scale(${k})`);
}

function renderTree(view) {
  const viewport = viewportGroup();
  currentLayout = layoutTree(view.nodes, view.rootId);
  const { pos } = currentLayout;
  const descent = view.hasJournal ? descentPath(view) : { ids: new Set(), edges: new Set() };

  // A node stays "new" for a beat after it first shows up rather than only on
  // the render that introduced it.  Polling redraws on a timer, and a mark that
  // was flashed and then immediately replaced by the next redraw would leave no
  // visible trace of the search growing.
  const now = Date.now();
  for (const id of view.nodes.keys()) {
    if (!state.firstSeen.has(id)) state.firstSeen.set(id, now);
  }
  const fresh = new Set();
  if (state.view !== 'replay') {
    for (const id of view.nodes.keys()) {
      if (now - state.firstSeen.get(id) < FLASH_MS) fresh.add(id);
    }
  }
  if (state.firstSeen.size > 4096) state.firstSeen = new Map();

  const fragment = document.createDocumentFragment();

  for (const [id, node] of view.nodes) {
    const child = pos.get(id);
    const parent = node.parent ? pos.get(str(node.parent)) : null;
    if (!child) continue;

    if (parent) {
      const x0 = parent.x + NODE_R + 1;
      const x1 = child.x - NODE_R - 1;
      const mid = (x0 + x1) / 2;
      const onPath = descent.edges.has(id);
      const isSelected = state.selected === id;
      const kind = edgeKindOf(id, node);
      const path = svgEl('path', {
        class: `edge${kind ? ` kind-${kind}` : ''}${onPath ? ' is-descent' : ''}${isSelected ? ' is-selected' : ''}`,
        d: `M${x0},${parent.y} C${mid},${parent.y} ${mid},${child.y} ${x1},${child.y}`,
      });
      const title = svgEl('title');
      title.textContent = [
        node.detail ? `${node.edge_label || DASH}\n${node.detail}` : str(node.edge_label, DASH),
        kind ? `built by: ${kind}` : '',
      ].filter(Boolean).join('\n');
      path.appendChild(title);
      fragment.appendChild(path);

      const label = str(node.edge_label, '');
      if (label) {
        const text = svgEl('text', {
          class: `edge-label${onPath ? ' is-descent' : ''}`,
          x: mid,
          y: (parent.y + child.y) / 2 - 4,
          'text-anchor': 'middle',
        });
        text.textContent = truncate(label, LABEL_MAX);
        const edgeTitle = svgEl('title');
        edgeTitle.textContent = label;
        text.appendChild(edgeTitle);
        fragment.appendChild(text);
      }
    }

    const verdict = verdictOf(node);
    const classes = ['node', `verdict-${verdict}`];
    if (state.selected === id) classes.push('is-selected');
    else if (descent.ids.has(id)) classes.push('is-descent');
    if (fresh.has(id)) classes.push('is-new');
    const group = svgEl('g', { class: classes.join(' '), 'data-node-id': id });
    // The hit rectangle goes in first so the node's own marks stay on top of it,
    // and so a press anywhere on the cell reaches the group rather than the
    // background beside it.
    group.appendChild(svgEl('rect', {
      class: 'node-hit',
      x: child.x - NODE_HIT_W / 2,
      y: child.y + NODE_HIT_TOP,
      width: NODE_HIT_W,
      height: NODE_HIT_H,
    }));
    group.appendChild(svgEl('circle', { cx: child.x, cy: child.y, r: NODE_R }));

    const glyph = svgEl('text', { class: 'glyph', x: child.x, y: child.y });
    glyph.textContent = verdict === 'passed' ? TICK : verdict === 'failed' ? CROSS : '?';
    group.appendChild(glyph);

    const idText = svgEl('text', { class: 'node-id', x: child.x, y: child.y + NODE_R + 9 });
    idText.textContent = node.node_id;
    group.appendChild(idText);

    const qText = svgEl('text', { class: 'node-q', x: child.x, y: child.y + NODE_R + 18 });
    qText.textContent = nodeQText(node);
    group.appendChild(qText);

    const tip = svgEl('title');
    tip.textContent = [
      `${node.node_id} \u2014 ${verdict.replace('pending', 'not evaluated')}`,
      `Q ${nodeQText(node)}`,
      `visits ${num(node.visits, 0)}`,
      node.edge_label ? str(node.edge_label) : '',
    ].filter(Boolean).join('\n');
    group.appendChild(tip);

    fragment.appendChild(group);
  }

  viewport.replaceChildren(fragment);
  applyTransform();
  maybeFit();
}

// Framing is computed from the laid-out content box and the canvas box, and
// from nothing else.  Measuring the rendered <g> instead reads back the very
// transform the last fit wrote into it, which compounds the scale on every
// render and leaves a tree that is correct on the first frame and enormous a
// few seconds later.  Both boxes are inputs and neither is touched by the
// result, so fitting the same tree twice is the same transform twice.
//
// The content box is floored at a single node so a tree with one node, or none
// laid out yet, divides by a real size; the scale is then clamped, because the
// ratio of a small box to a large canvas is the one number here that can be
// made arbitrarily large.
function fitView() {
  const { width, height, pos } = currentLayout;
  const rect = refs.canvasWrap.getBoundingClientRect();
  const canvasW = Math.max(rect.width, 1);
  const canvasH = Math.max(rect.height, 1);

  if (!pos.size) {
    state.transform = { x: 0, y: 0, k: 1 };
    state.fitSignature = layoutSignature();
    applyTransform();
    return;
  }

  const boxW = Math.max(width, NODE_R * 2);
  const boxH = Math.max(height, NODE_R * 2 + 10);
  const k = clampFit(Math.min(
    (canvasW - FIT_PAD * 2) / boxW,
    (canvasH - FIT_PAD * 2) / boxH,
  ));
  state.transform.k = k;
  // The box runs from the origin to the last mark, so the marks themselves sit
  // NODE_R to the left of it; that half node is the difference between a tree
  // that reads as centred and one that reads as slightly adrift.
  state.transform.x = (canvasW - boxW * k) / 2 + NODE_R * k;
  state.transform.y = (canvasH - boxH * k) / 2;
  state.fitSignature = layoutSignature();
  applyTransform();
}

// A fit is worth recomputing when the tree is no longer the tree the frame was
// built for, and not worth recomputing once the operator has panned or zoomed,
// because from that point the frame belongs to them.  Keying on the content box
// rather than on a one-shot flag is what lets the first frame of a run be
// replaced when it should: a run is opened before its journal arrives, so the
// opening frame is a lone root, and a flag latched at that moment would hold a
// root's worth of scale over a tree that is two orders of magnitude larger.
function maybeFit(force) {
  if (state.userAdjusted) return;
  if (!force && state.fitSignature === layoutSignature()) return;
  fitView();
}

// A nested scroller stops the wheel leaving it.  CSS `overscroll-behavior` alone
// was not enough here, because the runaway was not chain-out-of-a-scroller: the
// detail panel is the tallest thing on the page, so once the reader had scrolled
// the document down to reach the cards, any wheel over the panel kept scrolling
// the panel to its own end and then handed the remaining delta to the document,
// which scrolled on, and the reader lost the line they were reading.
//
// The rule is deliberately narrow: the panel scrolls while it still has somewhere
// to go, and stops dead at either end without touching the document.  A gesture
// that arrives with the panel already pinned is consumed rather than passed up, so
// a trackpad's momentum -- which arrives as many separate wheel events after the
// finger has lifted -- cannot leak into the page either.
function containWheel(element) {
  if (!element) return;
  element.addEventListener('wheel', (event) => {
    if (event.ctrlKey) return;
    const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
    if (!delta) return;
    const atTop = element.scrollTop <= 0;
    const atBottom = element.scrollTop + element.clientHeight >= element.scrollHeight - 1;
    // Room to move in this direction: let the browser scroll the panel natively,
    // which keeps smooth scrolling and keyboard scrolling working untouched.
    if ((delta < 0 && !atTop) || (delta > 0 && !atBottom)) return;
    event.preventDefault();
  }, { passive: false });
}

function wireCanvas() {
  const svg = refs.treeSvg;

  svg.addEventListener('wheel', (event) => {
    event.preventDefault();
    const rect = svg.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    const { x, y, k } = state.transform;
    // Zoom toward the cursor: the world point under the pointer is solved before
    // the scale changes and re-placed under the same pointer afterwards.
    const worldX = (px - x) / k;
    const worldY = (py - y) / k;
    const next = clampZoom(k * Math.exp(-event.deltaY * 0.0016));
    state.transform.k = next;
    state.transform.x = px - worldX * next;
    state.transform.y = py - worldY * next;
    state.userAdjusted = true;
    applyTransform();
  }, { passive: false });

  let dragging = false;
  let moved = 0;
  let origin = null;
  let pressed = null;

  svg.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 && event.button !== 1) return;
    pressed = null;
    const nodeGroup = event.target.closest ? event.target.closest('.node') : null;
    if (nodeGroup) pressed = nodeGroup.getAttribute('data-node-id');
    dragging = false;
    moved = 0;
    origin = { x: event.clientX, y: event.clientY, tx: state.transform.x, ty: state.transform.y };
    svg.setPointerCapture(event.pointerId);
  });

  svg.addEventListener('pointermove', (event) => {
    if (!origin) return;
    const dx = event.clientX - origin.x;
    const dy = event.clientY - origin.y;
    moved = Math.max(moved, Math.abs(dx) + Math.abs(dy));
    if (!dragging && moved > 4) {
      dragging = true;
      svg.classList.add('is-panning');
    }
    if (!dragging) return;
    state.transform.x = origin.tx + dx;
    state.transform.y = origin.ty + dy;
    state.userAdjusted = true;
    applyTransform();
    hideTip();
  });

  const release = (event) => {
    if (svg.hasPointerCapture && svg.hasPointerCapture(event.pointerId)) {
      svg.releasePointerCapture(event.pointerId);
    }
    if (!dragging && pressed) selectNode(pressed);
    dragging = false;
    origin = null;
    pressed = null;
    svg.classList.remove('is-panning');
  };
  svg.addEventListener('pointerup', release);
  svg.addEventListener('pointercancel', release);

  svg.addEventListener('mousemove', (event) => {
    if (dragging) return;
    const nodeGroup = event.target.closest ? event.target.closest('.node') : null;
    if (!nodeGroup) {
      hideTip();
      return;
    }
    const id = nodeGroup.getAttribute('data-node-id');
    // The tooltip reads the model the last render produced rather than
    // rebuilding it -- a pointer moves faster than a journal can be replayed.
    const node = state.current ? state.current.nodes.get(id) : null;
    if (!node) return;
    const tip = refs.nodeTip;
    tip.textContent = [
      `${node.node_id}  \u2014  ${verdictOf(node) === 'pending' ? 'not evaluated' : `gate ${verdictOf(node)}`}`,
      `Q ${nodeQText(node)}    visits ${num(node.visits, 0)}`,
      node.edge_label ? truncate(str(node.edge_label), 48) : '',
    ].filter(Boolean).join('\n');
    const rect = refs.canvasWrap.getBoundingClientRect();
    tip.hidden = false;
    const tipWidth = tip.offsetWidth;
    const tipHeight = tip.offsetHeight;
    tip.style.left = `${clamp(event.clientX - rect.left + 14, 4, Math.max(rect.width - tipWidth - 4, 4))}px`;
    tip.style.top = `${clamp(event.clientY - rect.top + 14, 4, Math.max(rect.height - tipHeight - 4, 4))}px`;
  });
  svg.addEventListener('mouseleave', hideTip);
}

function hideTip() {
  refs.nodeTip.hidden = true;
}

function selectNode(nodeId) {
  state.selected = state.selected === nodeId ? null : str(nodeId);
  if (state.selected) focusTalkOn(state.selected);
  render();
}

// The tree is the navigation surface and the transcript is where a node's story
// lives, so a click on a node aims Talk at that node's thread.  It only takes
// the operator to Talk when there is a thread to show: a run with no agent
// events, or a node nobody has spoken about, leaves the tab where it was --
// switching tabs to an empty pane would be a dead click with a cost.
function focusTalkOn(nodeId) {
  if (!state.current) return;
  const key = threadKeyForNode(state.current, nodeId);
  if (!key) return;
  state.tab = 'talk';
  state.talkFocus = str(nodeId);
}

// The thread a node belongs to: its own expansion if the chain recorded one,
// otherwise the intuition thread of the branch it sits in.
function threadKeyForNode(view, nodeId) {
  const id = str(nodeId);
  if (!id) return '';
  const keys = new Set(arr(view.agentTurns).map((turn) => threadOf(turn)));
  if (keys.has(`node:${id}`)) return `node:${id}`;
  const branchId = branchRootOf(view, id);
  const intuition = intuitionIdOfNode(view, branchId || id);
  if (intuition && keys.has(`int:${intuition}`)) return `int:${intuition}`;
  return '';
}

// The depth-one ancestor of a node -- the tree the intuition planted.
function branchRootOf(view, nodeId) {
  let node = view.nodes.get(str(nodeId));
  let guard = 0;
  while (node && node.parent && guard < 64) {
    const parent = view.nodes.get(str(node.parent));
    if (!parent) break;
    // The branch root is the last node before the root, so the walk stops on
    // the node whose parent is the root -- not on the root itself, which is
    // nobody's branch.
    if (!parent.parent) return node.node_id;
    node = parent;
    guard += 1;
  }
  return node ? node.node_id : '';
}

// A branch root's edge label is `root:<intuition id>`; that label is the only
// link between a node and the intuition that produced it.
function intuitionIdOfNode(view, nodeId) {
  const node = view.nodes.get(str(nodeId));
  if (!node) return '';
  const label = str(node.edge_label);
  return label.indexOf('root:') === 0 ? label.slice(5) : '';
}

// ---- detail panel -------------------------------------------------------

function kvTable(rows) {
  const table = el('div', 'kv');
  for (const row of rows) {
    if (row === null) continue;
    const [key, value, sub] = row;
    if (sub) {
      table.appendChild(el('div', 'kv-k', key));
      const holder = el('div', 'kv-sub');
      holder.appendChild(specRows(value, 1));
      table.appendChild(holder);
      continue;
    }
    const wrap = el('div', 'kv-row');
    wrap.appendChild(el('div', 'kv-k', key));
    wrap.appendChild(el('div', 'kv-v', value === null || value === undefined ? DASH : String(value)));
    table.appendChild(wrap);
  }
  return table;
}

// A spec payload is a plain dict of scalars with the occasional nested section, so
// it is rendered as an indented key/value list rather than a JSON blob -- the point
// of the panel is that a weighting or a gate threshold can be read without counting
// braces.  Two levels covers everything the runs actually carry (metrics ->
// metrics_by_year -> year, gating -> layers); past that the payload is still shown,
// as an indented block that breaks on its separators rather than one run-on line.
const SPEC_MAX_DEPTH = 2;

// A list of scalars reads inline; a list of objects is a section in its own right,
// one sub-list per row, because `gating.layers` is a list and printing it as a
// single row is what left the gate threshold unreadable.
function isSection(value) {
  if (isObj(value)) return true;
  return Array.isArray(value) && value.some((item) => isObj(item));
}

function sectionSize(value) {
  if (isObj(value)) return plural(Object.keys(value).length, 'field');
  return plural(arr(value).length, 'row');
}

// Past the depth the list handles the value is still worth showing -- a config the
// viewer cannot expand is not a reason to hide a field the run recorded.  Indented
// and pre-wrapped, so it breaks at a brace or a comma and never mid-number.
function specFallback(value) {
  let text;
  try {
    text = JSON.stringify(value, null, 2);
  } catch (_error) {
    text = String(value);
  }
  return el('pre', 'kv-json', text === undefined ? '(empty)' : text);
}

function specRows(value, depth) {
  const holder = el('div', 'kv');
  const keys = Array.isArray(value)
    ? value.map((_item, index) => String(index + 1))
    : isObj(value) ? Object.keys(value) : [];
  if (!keys.length) {
    const wrap = el('div', 'kv-row');
    wrap.appendChild(el('div', 'kv-k', ''));
    wrap.appendChild(el('div', 'kv-v', isObj(value) || Array.isArray(value)
      ? '(empty)'
      : value === null || value === undefined ? DASH : fmtScalar(value)));
    holder.appendChild(wrap);
    return holder;
  }
  for (const key of keys) {
    const entry = Array.isArray(value) ? value[Number(key)] : value[key];
    const wrap = el('div', 'kv-row');
    wrap.appendChild(el('div', 'kv-k', key));
    // A section that is about to be listed underneath says how big it is and no
    // more.  Printing the object here as well is what put a five-thousand-character
    // run of JSON in the value cell two lines above the same fields, readable.
    const expands = isSection(entry) && depth < SPEC_MAX_DEPTH;
    const deep = isSection(entry) && !expands;
    wrap.appendChild(el('div', `kv-v${expands ? ' is-summary' : ''}`,
      expands ? sectionSize(entry) : fmtScalar(entry)));
    holder.appendChild(wrap);
    if (expands) {
      const sub = el('div', 'kv-sub');
      sub.appendChild(specRows(entry, depth + 1));
      holder.appendChild(sub);
    } else if (deep) {
      const sub = el('div', 'kv-sub');
      sub.appendChild(specFallback(entry));
      holder.appendChild(sub);
    }
  }
  return holder;
}

function section(title, body, extraClass) {
  const node = el('div', extraClass ? `section ${extraClass}` : 'section');
  node.appendChild(el('h3', null, title));
  node.appendChild(body);
  return node;
}

// A table that may be wider than its card.  The wrapper scrolls, so a table
// with eleven columns never widens the page -- the cost of getting that wrong
// is a horizontal scrollbar on the document, which reads as a broken layout.
// It sits beside ``dataTable`` because the detail panel's nine-column factor
// table is the narrowest place it is needed: 300px of reading panel.
function tableScroll(table) {
  const wrap = el('div', 'table-scroll');
  wrap.appendChild(table);
  return wrap;
}

function dataTable(columns, rows) {
  const table = el('table', 'grid');
  const head = el('thead');
  const headRow = el('tr');
  for (const column of columns) {
    const cell = el('th', null, column.label);
    if (column.numeric) cell.style.textAlign = 'right';
    headRow.appendChild(cell);
  }
  head.appendChild(headRow);
  table.appendChild(head);
  const body = el('tbody');
  for (const row of rows) {
    const tr = el('tr');
    if (row.cls) tr.className = row.cls;
    for (const cell of row.cells) {
      const td = el('td', cell.numeric ? 'num' : null);
      if (cell.title) td.title = cell.title;
      td.textContent = cell.text === undefined || cell.text === null ? DASH : String(cell.text);
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  table.appendChild(body);
  return table;
}

// The five numbers a reader opens the panel for, and nothing else.  Everything the
// panel shows is still there below; this is a reading order, so the answer is at
// the top of the scroll rather than nine thousand pixels into a metrics payload.
// Sharpe and drawdown are lifted out of `metrics` because they are the two the eye
// goes to first and they are otherwise buried under twenty-three other keys.
function headline(node, q, verdict) {
  const metrics = isObj(node.metrics) ? node.metrics : {};
  const strip = el('div', 'headline');
  const tile = (label, value, cls) => {
    const box = el('div', `headline-tile${cls ? ` ${cls}` : ''}`);
    box.appendChild(el('span', 'headline-k', label));
    box.appendChild(el('span', 'headline-v', value));
    strip.appendChild(box);
  };
  const metric = (key) => (typeof metrics[key] === 'number' && Number.isFinite(metrics[key])
    ? fmtNumber(metrics[key])
    : DASH);
  tile('Q', q === null ? DASH : q.toFixed(4), 'is-primary');
  tile('visits', String(num(node.visits, 0)));
  tile('gate', verdict === 'pending' ? 'not evaluated' : verdict, `is-${verdict}`);
  tile('sharpe', metric('sharpe'));
  // The full name, not `max dd`: a truncated label on the one tile whose whole job
  // is to be read at a glance is worse than no label at all.
  tile('max drawdown', metric('max_drawdown'));
  return strip;
}

// What the panel is currently showing, as a string that changes exactly when the
// rendered markup would.  The panel is rebuilt from the node on every poll, and a
// poll is normally re-reading a node that has not moved: on a finished run the
// signature is identical every time, and on a running one only the node being
// worked on changes.  Comparing it lets the common poll leave the DOM alone.
//
// It is built from the fields the panel actually prints, not from the node
// object, so a node whose identity is stable but whose Q moved is rebuilt while a
// node that merely got a fresh object with the same numbers is not.  The values
// are stringified rather than hashed: at this size a hash would be a second thing
// to keep true, and a collision would silently freeze a panel.
function panelSignature(view, node) {
  if (!node) {
    return `none|${view.hasJournal ? 'journal' : 'sidecar'}`;
  }
  const factors = factorsOf(view, node);
  const expand = view.expandByNode.get(str(node.node_id));
  const select = view.selectByChild.get(str(node.node_id));
  return JSON.stringify([
    node.node_id,
    verdictOf(node),
    nodeQ(node),
    num(node.visits, 0),
    num(node.depth, 0),
    str(node.parent),
    str(node.edge_label),
    str(node.config_hash),
    node.q_sum,
    node.q_valid,
    node.gate_passed === true,
    arr(node.gate_failures),
    node.cached === true,
    num(node.credits_spent, 0),
    node.phi,
    str(node.skip_reason),
    factors,
    pathOf(view, node),
    // The payloads are the tall part of the panel, so they are the part it
    // matters not to rebuild.  A tuple is enough: a fresh object with the same
    // fields would serialise identically and is meant to be skipped.
    payloadShape(node.metrics),
    payloadShape(node.gating),
    payloadShape(node.composition),
    payloadShape(node.signal),
    expand ? [str(expand.seq), str(expand.chosen_label)] : null,
    select ? [str(select.seq), str(select.chosen_label)] : null,
    arr(node.offered).length,
  ]);
}

// A payload is compared by its structure and its scalar leaves, recursively.  Its
// keys decide how tall the section is and its values decide what the reader sees,
// and both of those are what the panel draws.
function payloadShape(value, depth) {
  const level = depth === undefined ? 0 : depth;
  if (level > 4) return typeof value;
  if (value === null || value === undefined || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map((item) => payloadShape(item, level + 1));
  const out = {};
  for (const key of Object.keys(value).sort()) out[key] = payloadShape(value[key], level + 1);
  return out;
}

// The scroll offset belongs to the reader.  A rebuild replaces the subtree that
// the offset is measured against, and the frame between removing the old children
// and adding the new ones leaves the panel empty: with 5300 pixels of content and
// an offset of 900, that intermediate state has nowhere to hold the offset and the
// browser is free to resolve it to zero, which the reader sees as the text sliding
// out from under them.  Reading the offset before the teardown and writing it back
// after the rebuild keeps it where it was left.  It is written back only when the
// panel is genuinely the same reading position -- a new node starts at the top,
// because a panel nobody has read yet has no position to restore.
function rebuildDetail(panel, build) {
  const held = panel.scrollTop;
  panel.replaceChildren();
  build();
  if (panel.scrollTop !== held) panel.scrollTop = held;
}

function renderDetail(view) {
  const panel = refs.detailPanel;
  const node = state.selected ? view.nodes.get(str(state.selected)) : null;
  const signature = panelSignature(view, node);

  if (panel.dataset.panelSignature === signature) return;

  // A different node is a different reading position: the reader has not seen it
  // yet, so the panel starts at the top rather than at wherever the previous
  // node happened to be left.  Only a re-render of the node already on screen
  // holds its offset.
  const switching = panel.dataset.panelNode !== str(state.selected, '\u0000');
  if (switching) panel.scrollTop = 0;
  rebuildDetail(panel, () => buildDetail(panel, view, node));
  panel.dataset.panelSignature = signature;
  panel.dataset.panelNode = str(state.selected, '\u0000');
}

// The server's card for a node, but only once the node has been measured.  A
// node's result is final the moment it is measured, so a card for a node the
// log has not reached yet would put a reading from the future on screen -- and
// a reader scrubbing back through a run must not see one.  A run with no
// journal has no order to be wrong about, so its card is used as it comes.
function cardAtCursor(view, node) {
  const card = ViewerPolicy.cardFor(node.node_id, state.cards);
  if (!card) return null;
  if (!view || view.source !== 'journal') return card;
  if (num(node.evaluatedAt, -1) < 0) return null;
  return card;
}

function buildDetail(panel, view, node) {
  if (!node) {
    panel.appendChild(el('p', 'empty',
      view.hasJournal
        ? 'Select a node to see its configuration, the actions it was offered and the scores it was chosen on.'
        : 'Select a node to see its configuration. This run has no event journal, so the decision history is not available.'));
    return;
  }

  const verdict = verdictOf(node);
  const head = el('div', 'detail-head');
  head.appendChild(el('span', 'detail-id', node.node_id));
  const chip = el('span', `chip verdict-${verdict}`, verdict === 'pending' ? 'not evaluated' : `gate ${verdict}`);
  head.appendChild(chip);
  panel.appendChild(head);

  const q = nodeQ(node);
  panel.appendChild(headline(node, q, verdict));

  // The server's card, when it has one.  Everything below it that used to be
  // composed here -- identity, factors, metrics, gating, composition, signal --
  // is already in the card, and printing both would be two sources for one
  // number.  A live run's nodes get cards from /api/cards as soon as the poll
  // sees them, so the fallback is left for a node the server has never described.
  const card = cardAtCursor(view, node);
  if (card) {
    panel.appendChild(renderCard(card));
  } else {
    renderLocalDetail(panel, view, node, q);
  }

  panel.appendChild(renderOfferedActions(view, node));
  panel.appendChild(renderSelectionBreakdown(view, node));
}

// Everything the panel shows when the server has no card for the node.  Kept
// whole rather than deleted: a live run's newest node exists in the journal
// before it exists in the sidecar, and that node still has to be inspectable.
function renderLocalDetail(panel, view, node, q) {
  // Identity first, then the configuration, then the payloads.  The factors a node
  // carries sit with the identity block because a reader comparing two nodes wants
  // the same four rows in the same place under each.
  panel.appendChild(section('node', kvTable([
    ['depth', num(node.depth, 0)],
    ['parent', node.parent ? str(node.parent) : DASH],
    ['edge label', node.edge_label ? str(node.edge_label) : DASH],
    ['config hash', node.config_hash ? str(node.config_hash) : DASH],
    ['visits', num(node.visits, 0)],
    ['q_sum', node.q_sum === null || node.q_sum === undefined ? DASH : fmtQ(node.q_sum)],
    ['q_valid', node.q_valid === null || node.q_valid === undefined ? DASH : num(node.q_valid, 0)],
    ['q_value', q === null ? DASH : q.toFixed(4)],
    ['gate_passed', node.gate_passed === true ? 'true' : 'false'],
    ['gate_failures', node.gate_failures.length ? node.gate_failures.join(', ') : '(none)'],
    ['served from cache', node.cached ? 'yes' : 'no'],
    ['credits at evaluation', node.credits_spent ? String(num(node.credits_spent, 0)) : DASH],
    ['phi at evaluation', node.phi === null || node.phi === undefined ? DASH : fmt2(node.phi)],
  ])));

  if (node.skip_reason) {
    const skip = el('p', 'note', `Skipped by the walk: ${node.skip_reason}`);
    panel.appendChild(skip);
  }

  const path = pathOf(view, node);
  const pathNode = el('div', 'path');
  if (!path.length) pathNode.textContent = 'root';
  path.forEach((step, index) => {
    if (index) pathNode.appendChild(el('span', 'path-sep', ARROW));
    pathNode.appendChild(el('span', null, step));
  });
  panel.appendChild(section('path', pathNode));

  const factors = factorsOf(view, node);
  const chipBox = el('div', 'factor-chips');
  if (!factors.length) chipBox.appendChild(el('span', 'note', 'no factors carried'));
  for (const name of factors) chipBox.appendChild(el('span', 'factor-chip', name));
  panel.appendChild(section(`factors (${factors.length})`, chipBox));

  // Everything below here is the payload, and it is styled as secondary so the eye
  // reads it after the numbers above rather than treating it as equally urgent.
  panel.appendChild(section('metrics', specRows(node.metrics, 0), 'is-secondary'));
  panel.appendChild(section('gating', specRows(node.gating, 0), 'is-secondary'));
  panel.appendChild(section('composition', specRows(node.composition, 0), 'is-secondary'));
  panel.appendChild(section('signal', specRows(node.signal, 0), 'is-secondary'));
}

// ---- the server's card ------------------------------------------------------
// Rendered as given.  No field here is derived: the differences and the roll-ups
// were computed on the Python side, where they can be tested without a DOM, and a
// page that recomputed them would be a second opinion about the same numbers.

const CARD_CRITIQUE_ORDER = [
  'source', 'diagnosis', 'evidence',
  'must_keep', 'success_criterion', 'confidence', 'issues', 'reading_rule',
];

// A text field off the card, with absence drawn as a dash.  An empty string is
// absence here: the server writes an empty change summary for a node that is not
// an edit of anything, and a blank cell would read as a value the panel failed to
// load.  A ``0`` or a ``false`` is a reading rather than an absence and is printed
// as one -- only "no value" becomes a dash.
function cardText(value) {
  const text = str(value).trim();
  return text ? text : DASH;
}

// Data availability is true, false, or "the record holds no reading for this
// factor".  The third is a dash.  ``false`` is a fact -- the factor's inputs could
// not be assembled -- and it says "no" rather than folding into the dash: a page
// that drew both the same way could not tell a factor whose data never loaded from
// a field it never received.
function readyText(value) {
  if (value === true) return 'yes';
  if (value === false) return 'no';
  return DASH;
}

// The two directive boxes, drawn as two boxes.  Which one the critique filled is
// the server's answer (``boxes``); an unfilled box says so instead of vanishing,
// because "nothing was asked of the strategy layer" is the fact that explains why
// the next child changed only factors.
function directiveBoxes(critique) {
  const wrap = el('div', 'card-boxes');
  for (const state of ViewerPolicy.boxStates(critique)) {
    const box = el('div', state.filled ? 'card-box is-filled' : 'card-box is-empty');
    box.appendChild(el('div', 'card-box-title', state.title));
    box.appendChild(el('div', 'card-box-body', state.filled ? state.text : 'not filled'));
    wrap.appendChild(box);
  }
  return wrap;
}

function critiqueTable(critique) {
  const rows = [];
  for (const key of CARD_CRITIQUE_ORDER) {
    const field = critique[key];
    if (!isObj(field)) continue;
    if (Array.isArray(field.items)) {
      if (!field.items.length) continue;
      rows.push([str(field.title), field.items.join('; ')]);
      continue;
    }
    const value = field.value;
    if (value === null || value === undefined || value === '') continue;
    rows.push([str(field.title), typeof value === 'number' ? fmtScalar(value) : str(value)]);
  }
  return rows.length ? kvTable(rows) : null;
}

// The aside is 300px wide, and a nine-column table cannot live there: `width:100%`
// squeezes each column to forty pixels, the browser breaks identifiers mid-word,
// and `procurement_cash_cost_intensity` arrives as five fragments.  One block per
// factor instead -- the name as a line of its own, the expression as code, the
// hypothesis as the paragraph it is, and the readings as chips.  Nothing the
// table carried is dropped.
function cardFactors(card) {
  const factors = arr(card.factors);
  if (!factors.length) return section('factors', el('p', 'note', 'no factors carried'));
  const body = el('div', 'factor-stack');
  for (const factor of factors) body.appendChild(factorBlock(factor));
  body.appendChild(el('p', 'note',
    'Data ready is whether the factor\u2019s inputs could be assembled (yes / no), and it is separate from Rank IC on purpose: a factor can be ready and worthless. The gate is the factor gate\u2019s verdict. The search admits a factor on data availability and never screens on it; the gate on the node itself is the strategy gate.'));
  return section(`factors (${factors.length})`, body);
}

function factorBlock(factor) {
  const block = el('div', 'factor-block');
  block.appendChild(el('span', 'factor-name', str(factor.name, DASH)));
  // The expression is code: its own line, its own font, and it breaks anywhere
  // rather than widening the panel.
  block.appendChild(el('code', 'factor-expression',
    factor.expression ? str(factor.expression) : DASH));
  const hypothesis = str(factor.hypothesis).trim();
  block.appendChild(el('p', 'factor-hypothesis', hypothesis || DASH));

  const metrics = el('div', 'factor-metrics');
  const metric = (label, value) => {
    const chip = el('span', 'factor-metric');
    chip.appendChild(el('span', 'factor-metric-k', label));
    chip.appendChild(el('span', 'factor-metric-v', value));
    metrics.appendChild(chip);
  };
  metric('data ready', readyText(factor.data_ready));
  metric('rank ic', fmtQ(factor.rank_ic));
  metric('rank icir', fmtQ(factor.rank_icir));
  metric('coverage', fmtQ(factor.coverage));
  metric('turnover', fmtQ(factor.turnover));
  metric('factor gate', str(factor.gate_status) ? str(factor.gate_status) : DASH);
  block.appendChild(metrics);

  // The failures are the reading a rejected gate is worth opening, so they get
  // their own line rather than a parenthetical inside a chip.
  const failures = arr(factor.gate_failures);
  if (failures.length) {
    block.appendChild(el('p', 'factor-failures', `gate failures: ${failures.join(', ')}`));
  }
  return block;
}

function cardHistory(card) {
  const steps = arr(card.history);
  const body = el('div', 'card-history');
  if (!steps.length) {
    body.appendChild(el('p', 'note', 'no history on record'));
    return section('change history', body);
  }
  steps.forEach((step, index) => {
    const block = el('div', 'card-step');
    const head = el('div', 'card-step-head');
    head.appendChild(el('span', 'card-step-id', str(step.node_id)));
    head.appendChild(el('span', 'chip', str(isObj(step.edge) ? step.edge.title : '')));
    head.appendChild(el('span', 'card-step-q', `own Q ${fmtQ(step.own_q)}`));
    const change = step.own_q_change;
    if (typeof change === 'number' && Number.isFinite(change)) {
      const sign = change > 0 ? '+' : '';
      head.appendChild(el('span', change >= 0 ? 'card-step-up' : 'card-step-down',
        `${sign}${change.toFixed(4)} vs parent`));
    }
    block.appendChild(head);

    // Who made this step and what it changed.  The plan asks the path to answer
    // "why was it edited, what did the edit do, what came of it" at every step;
    // the critique below answers the first, this answers the second, and the head's
    // own Q answers the third.  Drawn per step rather than once for the node: the
    // steps above the selected node are the ones a reader cannot recover from the
    // leaf's own card.
    block.appendChild(kvTable([
      ['producer', cardText(step.producer)],
      ['change summary', cardText(step.change_summary)],
    ]));

    const credits = num(step.credits_charged, 0);
    if (credits > 0) block.appendChild(el('p', 'note', `${plural(credits, 'credit')} charged`));
    const critique = isObj(step.critique) ? step.critique : null;
    if (critique) {
      const table = critiqueTable(critique);
      if (table) block.appendChild(table);
      block.appendChild(directiveBoxes(critique));
    } else if (index > 0) {
      block.appendChild(el('p', 'note', 'no critique recorded for this edit'));
    }
    if (step.error) block.appendChild(el('p', 'note', `error: ${str(step.error)}`));
    body.appendChild(block);
  });
  return section('change history (parent reading \u2192 critique \u2192 directive \u2192 result)', body);
}

function renderCard(card) {
  const holder = el('div', 'card');
  const intuition = isObj(card.intuition) ? card.intuition : {};
  const intuitionRows = [
    ['title', intuition.title],
    ['thesis', intuition.thesis],
    ['mechanism', intuition.mechanism],
    ['mechanism tags', arr(intuition.mechanism_tags).join(', ')],
    ['signal source', intuition.signal_source],
    ['horizon (days)', intuition.signal_horizon_days],
    ['direction', intuition.direction],
    ['failure mode', intuition.failure_mode],
    ['read from', intuition.source],
  ].filter((row) => row[1] !== null && row[1] !== undefined && row[1] !== '');

  const edge = isObj(card.edge) ? card.edge : {};
  holder.appendChild(section('edge', kvTable([
    // The edge's title rather than its key: ``intuition_root`` is a field value,
    // and a reader looking at the page has no key to look it up in.  The title is
    // the server's EDGE_TITLES entry, so an unknown kind still reads as itself.
    ['edge kind', cardText(edge.title || edge.kind)],
    ['label', cardText(card.edge_label)],
    ['depth', has(card.depth, DASH)],
  ])));
  // How this node came to exist: who wrote it, what its edit changed against the
  // parent, and which critique asked for it.  All three rows are drawn even when
  // the record holds none of them, because a dash is a readable fact -- it says
  // "no such record" rather than leaving the panel to be guessed at.
  holder.appendChild(section('provenance', kvTable([
    ['producer', cardText(card.producer)],
    ['change summary', cardText(card.change_summary)],
    ['critique id', cardText(card.critique_id)],
  ])));
  holder.appendChild(section('intuition',
    intuitionRows.length ? kvTable(intuitionRows) : el('p', 'note', 'no intuition on record')));
  if (isObj(card.critique)) {
    const critique = el('div');
    const table = critiqueTable(card.critique);
    if (table) critique.appendChild(table);
    critique.appendChild(directiveBoxes(card.critique));
    holder.appendChild(section('critique', critique));
  } else {
    holder.appendChild(section('critique', el('p', 'note',
      'this node was never critiqued (the first expansion of a branch fills both boxes without a critique)')));
  }

  holder.appendChild(cardFactors(card));
  holder.appendChild(section('metrics', specRows(isObj(card.metrics) ? card.metrics : {}), 'is-secondary'));

  const cadence = isObj(card.cadence) ? card.cadence : {};
  const credits = isObj(card.credits) ? card.credits : {};
  const failures = arr(card.gate_failures);
  holder.appendChild(section('cadence, gate and credits', kvTable([
    ['cadence', cadence.frequency ? `${str(cadence.frequency)} (from the ${str(cadence.source)})` : DASH],
    ['run default', cadence.run_default ? str(cadence.run_default) : DASH],
    ['strategy gate', card.gate_passed
      ? `passed${failures.length ? ` (${failures.join(', ')})` : ''}`
      : `failed${failures.length ? ` (${failures.join(', ')})` : ''}`],
    ['measurement', card.measurement_valid ? 'usable' : 'not usable'],
    ['credits this node', has(credits.node, DASH)],
    ['credits this run', has(credits.run_spent, DASH)],
  ])));

  holder.appendChild(cardHistory(card));
  return holder;
}

// The action menu the node's parent was offered, with the one entry that was
// taken marked.  A long untaken list is the whole diagnostic: an action that is
// offered at every parent and taken at none is a search paying for a branch it
// never walks.
function renderOfferedActions(view, node) {
  const body = el('div');
  const event = view.expandByNode.get(str(node.node_id));
  if (!event || !isObj(event)) {
    body.appendChild(el('p', 'note',
      node.node_id === view.rootId
        ? 'The root is where the walk starts, so it was never offered an action.'
        : 'No expand event was recorded for this node, so the actions offered at its parent are not in the journal.'));
    return section('offered actions', body);
  }
  const taken = isObj(event.taken) ? str(event.taken.label) : str(event.chosen_label);
  const offered = arr(event.offered);
  // The prior is one term of the old score.  A run that does not write one
  // would print a column of dashes beside the labels, so the column is there
  // only when a row carries a prior.
  const showPrior = candidatesHavePrior(offered)
    || candidatesHavePrior(isObj(event.taken) ? [event.taken] : []);
  const rows = [];
  for (const action of offered) {
    const label = str(action.label);
    const isTaken = label === taken;
    const cells = [
      { text: isTaken ? `${label} \u2605` : label, title: str(action.detail) },
      { text: str(action.kind), title: str(action.detail) },
      { text: isTaken ? 'taken' : 'not taken' },
    ];
    if (showPrior) cells.push({ text: fmtQ(action.prior), numeric: true });
    rows.push({
      cls: isTaken ? 'is-winner' : 'is-not-taken',
      cells: cells,
    });
  }
  if (taken && !offered.some((action) => str(action.label) === taken)) {
    const cells = [
      { text: `${taken} \u2605` },
      { text: str(isObj(event.taken) ? event.taken.kind : '') },
      { text: 'taken' },
    ];
    if (showPrior) {
      cells.push({ text: fmtQ(isObj(event.taken) ? event.taken.prior : null), numeric: true });
    }
    rows.push({
      cls: 'is-winner',
      cells: cells,
    });
  }
  const columns = [{ label: 'action' }, { label: 'kind' }, { label: '' }];
  if (showPrior) columns.push({ label: 'prior', numeric: true });
  body.appendChild(tableScroll(dataTable(columns, rows)));
  if (event.offered_truncated === true) {
    body.appendChild(el('p', 'note', 'The journal recorded only the first of the actions offered here.'));
  }
  const untaken = offered.filter((action) => str(action.label) !== taken).length;
  body.appendChild(el('p', 'note',
    `${offered.length} offered, ${taken ? 1 : 0} taken, ${untaken} left on the table.`));
  return section('offered actions', body);
}

// The most recent select event this node appeared in, with every sibling that
// was scored alongside it.  own q, the normalised q and the exploration bonus
// side by side are what separates "lost on a worse backtest" from "lost on an
// exploration term it could not catch up on".
function renderSelectionBreakdown(view, node) {
  const body = el('div');
  const event = view.selectByChild.get(str(node.node_id));
  if (!event || !isObj(event)) {
    body.appendChild(el('p', 'note',
      view.hasJournal
        ? 'This node has never appeared as a candidate in any select event, so it was never scored against its siblings.'
        : 'This run has no event journal, so no selection scores were recorded.'));
    return section('selection score breakdown', body);
  }
  const chosen = str(event.chosen_label);
  body.appendChild(el('p', 'note',
    `Selected as a candidate under ${str(event.parent_id, DASH)}; the walk took ${chosen || DASH}.`));
  const candidates = arr(event.candidates).filter(isObj);
  if (!candidates.length) {
    body.appendChild(el('p', 'note', 'The select event recorded no candidate scores.'));
    return section('selection score breakdown', body);
  }
  // The prior is one term of the old score.  A run that does not write one
  // would print a column of dashes beside real numbers, so the column is
  // there only when a row carries a prior.
  const showPrior = candidatesHavePrior(candidates);
  const rows = candidates.map((candidate) => {
    const label = str(candidate.label, str(candidate.child_id));
    const isWinner = !!chosen && label === chosen;
    const cells = [
      // Same rule as the ledger's hop table: the label is the identity, and
      // the aside's tables scroll rather than hide it behind a tooltip.
      { text: isWinner ? `${label} \u2605` : label, title: label },
      { text: candidateOwnQText(candidate), numeric: true },
      { text: fmtQ(candidate.q_norm), numeric: true },
    ];
    if (showPrior) cells.push({ text: fmtQ(candidate.prior), numeric: true });
    cells.push({ text: fmtQ(candidate.bonus), numeric: true });
    cells.push({ text: fmtQ(candidate.score), numeric: true });
    return {
      cls: isWinner ? 'is-winner' : 'is-not-taken',
      cells: cells,
    };
  });
  const columns = [
    { label: 'action' },
    { label: 'own q', numeric: true },
    { label: 'q norm', numeric: true },
  ];
  if (showPrior) columns.push({ label: 'prior', numeric: true });
  columns.push({ label: 'bonus', numeric: true });
  columns.push({ label: 'score', numeric: true });
  body.appendChild(tableScroll(dataTable(columns, rows)));
  return section('selection score breakdown', body);
}

// ---- the observatory ----------------------------------------------------
// One full-width panel under the tree, four readings of the same run.  The tab
// is page state, not DOM state: every poll may rebuild a pane, and a class on a
// button would be the only thing left remembering where the operator was.
//
// Each pane keeps a signature of what it drew and rebuilds only when that
// signature moves.  Polling runs every 1.5s and a rebuild is a full replaceChildren,
// which costs the reader their scroll offset inside the pane and restarts any
// running CSS animation -- so an unchanged reading must not touch the DOM.

const TAB_KEYS = ['log', 'talk', 'decisions', 'branches', 'coverage'];

const ROLE_GLYPHS = {
  intuition: 'I', novelty: 'N', factor: 'F', strategy: 'S', critique: 'C', other: '?',
};

const PHASE_VERBS = {
  draft: 'drafted',
  judge: 'judged',
  rewrite: 'rewrote',
  refuse: 'refused',
  propose: 'proposed',
  screen: 'screened',
  repair: 'repaired',
  design: 'designed',
  critique: 'diagnosed',
};

function roleChip(agent) {
  const key = Object.prototype.hasOwnProperty.call(ROLE_GLYPHS, str(agent)) ? str(agent) : 'other';
  const chip = el('span', `role-chip role-${key}`);
  chip.appendChild(el('span', 'role-glyph', ROLE_GLYPHS[key]));
  chip.appendChild(el('span', 'role-name', key));
  return chip;
}

function miniChip(text, cls) {
  return el('span', cls ? `mini-chip ${cls}` : 'mini-chip', text);
}

function statusChip(status) {
  const value = str(status);
  return el('span', `mini-chip status-${value || 'unknown'}`, value || DASH);
}

function cellValue(cell) {
  if (typeof cell === 'string' || typeof cell === 'number') return String(cell);
  if (cell && cell.text !== undefined && cell.text !== null) return String(cell.text);
  return DASH;
}

// ``dataTable`` writes text only; the transcript needs chips and disclosures
// inside cells, so this variant takes a node or a plain cell object.
function domTable(columns, rows, extraClass) {
  const table = el('table', extraClass ? `grid ${extraClass}` : 'grid');
  const thead = el('thead');
  const headRow = el('tr');
  for (const column of columns) {
    const th = el('th', column.numeric ? 'num' : null, column.label);
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);
  const body = el('tbody');
  for (const row of rows) {
    const tr = el('tr', row && row.cls ? row.cls : null);
    for (const cell of arr(row && row.cells)) {
      const td = el('td', cell && cell.numeric ? 'num' : null);
      if (cell && cell.title) td.title = cell.title;
      if (cell && cell.node) td.appendChild(cell.node);
      else td.textContent = cellValue(cell);
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  table.appendChild(body);
  return table;
}

function disclosure(key, summaryText, body, openByDefault) {
  const details = el('details', 'disclosure');
  const stored = state.talkOpen.get(key);
  const open = stored === undefined ? !!openByDefault : stored === true;
  if (open) details.open = true;
  details.appendChild(el('summary', 'disclosure-head', summaryText));
  details.appendChild(body);
  details.addEventListener('toggle', () => {
    state.talkOpen.set(key, details.open);
  });
  return details;
}

// A click-to-open line for text that is clamped in place.  A `title` tooltip is
// the usual answer and it is a trap: nothing on the page says the text is longer
// than it looks, and reading it needs a mouse.  No state is kept -- it is a
// sentence, not a reading position.
function inlineMore(summaryText, fullText) {
  const details = el('details', 'inline-more');
  details.appendChild(el('summary', 'inline-more-head', summaryText));
  details.appendChild(el('p', 'inline-more-body', fullText));
  return details;
}

// A paragraph of diagnosis is worth three lines and no more until it is asked
// for.  The toggle is hidden after insertion when the text did not actually
// clip, because a "more" that reveals nothing is a control that lies.
function clampedParagraph(text, key) {
  const wrap = el('div', 'clamp-wrap');
  const paragraph = el('p', 'clamp-text', text);
  if (state.talkOpen.get(key) === true) paragraph.classList.add('is-open');
  wrap.appendChild(paragraph);
  const button = el('button', 'link-btn', paragraph.classList.contains('is-open') ? 'less' : 'more');
  button.type = 'button';
  button.addEventListener('click', () => {
    const next = !paragraph.classList.contains('is-open');
    paragraph.classList.toggle('is-open', next);
    state.talkOpen.set(key, next);
    button.textContent = next ? 'less' : 'more';
  });
  wrap.appendChild(button);
  return wrap;
}

// Called once per rebuild, on the subtree that was just built.
function finalizeClamps(root) {
  for (const paragraph of root.querySelectorAll('.clamp-text')) {
    const button = paragraph.parentNode ? paragraph.parentNode.querySelector('.link-btn') : null;
    if (!button) continue;
    button.hidden = paragraph.scrollHeight <= paragraph.clientHeight + 2;
  }
}

// The one place #obs-meta is written.  The panes compute their own counts and
// hand them back; a pane that wrote the header itself left whichever tab
// rendered last describing a tab that was no longer on screen -- Branches says
// "3 branches", the operator clicks Talk, and the header keeps saying it.
function writeObsMeta(text) {
  if (refs.obsMeta) refs.obsMeta.textContent = str(text);
}

function renderObservatory(view) {
  if (!refs.observatory) return;
  for (const key of TAB_KEYS) {
    const button = document.getElementById(`tab-${key}`);
    if (button) {
      const active = key === state.tab;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    const pane = { log: refs.paneLog, talk: refs.paneTalk, decisions: refs.paneDecisions,
      branches: refs.paneBranches, coverage: refs.paneCoverage }[key];
    if (pane) pane.hidden = key !== state.tab;
  }
  // Exactly one tab renders, and it is the tab the header has to describe, so
  // the summary comes back from that pane and goes to the header here.
  let summary = '';
  if (state.tab === 'log') summary = renderLog(view);
  else if (state.tab === 'decisions') summary = renderDecisions(view);
  else if (state.tab === 'branches') summary = renderBranches(view);
  else if (state.tab === 'coverage') summary = renderCoverage(view);
  else summary = renderTalk(view);
  writeObsMeta(summary);
}

function setTab(key) {
  if (TAB_KEYS.indexOf(str(key)) === -1 || str(key) === state.tab) return;
  state.tab = str(key);
  render();
}

// One message for every pane, so a disconnected page never looks like a run
// that had nothing to say.
function renderObservatoryEmpty(message) {
  // The log keeps its shell.  The context box, the filter bar and the list are
  // permanent parts of the page, so a message about a run that is not on
  // screen belongs inside the list.  Wiping the pane here detached the whole
  // shell, and every later write went to a node that was no longer on the
  // page -- which left the pane showing its loading line for ever.
  if (refs.paneLog) {
    for (const box of [refs.logContext, refs.logBar]) {
      if (!box) continue;
      delete box.dataset.signature;
      box.replaceChildren();
    }
    if (refs.logRows) {
      refs.logRows.replaceChildren();
      state.logRows = new Map();
    }
    state.logCounts = null;
    state.logControls = {};
    logMessage(message);
  }
  for (const pane of [refs.paneDecisions, refs.paneBranches]) {
    if (!pane) continue;
    delete pane.dataset.signature;
    pane.replaceChildren(el('p', 'empty', message));
  }
  if (refs.talkBar) {
    delete refs.talkBar.dataset.signature;
    refs.talkBar.replaceChildren();
    refs.talkBar.hidden = true;
  }
  if (refs.talkScroll) {
    delete refs.talkScroll.dataset.signature;
    refs.talkScroll.replaceChildren(el('p', 'empty', message));
  }
  for (const body of [refs.factorCoverage, refs.creditFlow]) {
    if (!body) continue;
    delete body.dataset.signature;
    body.replaceChildren(el('p', 'empty', message));
  }
  // No run on screen is no counts to describe, and the header must not keep the
  // previous run's line while the panes say "choose one from the list above".
  writeObsMeta('');
}

// The intuitions the chain has spoken about, keyed by id.  Drafts and rewrites
// both write one, and both are the only place a branch's title and tags exist:
// the node records carry the id and not the prose.
function intuitionDrafts(view) {
  const index = new Map();
  for (const turn of arr(view.agentTurns)) {
    const payload = isObj(turn.payload) ? turn.payload : {};
    for (const draft of arr(payload.drafts).filter(isObj)) {
      if (str(draft.intuition_id)) index.set(str(draft.intuition_id), draft);
    }
    const rewritten = isObj(payload.rewritten) ? payload.rewritten : null;
    if (rewritten && str(rewritten.intuition_id)) index.set(str(rewritten.intuition_id), rewritten);
  }
  return index;
}

// ---- Talk ---------------------------------------------------------------
// One transcript, one ordering.  Threads are the journal's grouping key; a
// thread's own turns are its seq order; the list is newest thread first so the
// conversation the run is having right now is the first thing on screen.

function talkSignature(view, threads) {
  const shape = threads.map((thread) => `${thread.key}:${thread.firstSeq}-${thread.lastSeq}:${thread.turns.length}`);
  return [
    arr(view.agentTurns).length,
    num(view.lastSeq, -1),
    shape.join('|'),
    [...state.talkHidden].sort().join('+'),
    state.talkBranchOnly ? 1 : 0,
    str(state.selected),
    str(state.talkFocus),
  ].join('~');
}

function talkBarSignature(view, threads) {
  return [
    arr(view.agentTurns).length,
    threads.length,
    [...state.talkHidden].sort().join('+'),
    state.talkBranchOnly ? 1 : 0,
    str(state.selected),
  ].join('~');
}

function talkThreads(view) {
  const scope = state.talkBranchOnly ? branchScope(view) : '';
  // The branch's own intuition id is what the round's tables are filtered by.
  // Without it (a branch root whose edge carries no `root:<id>` label) the
  // scoped read degrades to "this branch's threads, oldest first" rather than
  // showing a round filtered to nothing.
  const scopedDraft = scope ? intuitionIdOfNode(view, scope) : '';
  const filter = scopedDraft ? { intuitionId: scopedDraft } : null;
  // Every turn is aged against the run's own opening, so `+21s` means twenty-one
  // seconds into the run rather than a wall clock that means nothing the next
  // morning.  A journal with no run_start falls back to the thread's own first
  // turn, which is the only other honest anchor there is.
  const startT = num(view.runStart && view.runStart.t, null);
  // Scoped, the transcript is one branch's story and reads in the order it
  // happened; unscoped it is a live feed and the newest thread is the one being
  // written, so it stays first.
  const newestFirst = !scope;
  const out = [];
  for (const thread of orderThreads(groupAgentTurns(view.agentTurns), newestFirst)) {
    if (scope) {
      // The round is the branch's prehistory: the intuition table that produced
      // its root lives there, not in the `int:` thread, which begins after the
      // draft was judged.  It is included as itself and filtered at render time
      // -- never copied into the branch's own thread, which would put the same
      // utterance in two places with two seqs.
      const isRound = thread.key === 'round';
      if (!isRound && !threadInScope(view, thread, scope)) continue;
    }
    const turns = thread.turns.filter((turn) => !state.talkHidden.has(str(turn.agent, 'agent')));
    if (!turns.length) continue;
    out.push(Object.assign({}, thread, {
      turns,
      startT: startT === null ? num(turns[0].t, null) : startT,
      draftFilter: filter,
    }));
  }
  return out;
}

function branchScope(view) {
  if (!state.selected) return '';
  return branchRootOf(view, state.selected);
}

function threadInScope(view, thread, branchId) {
  const nodeId = str(thread.node_id)
    || (str(thread.key).indexOf('node:') === 0 ? str(thread.key).slice(5) : '');
  if (nodeId && inSubtree(view, nodeId, branchId)) return true;
  const intuition = str(thread.intuition_id)
    || (str(thread.key).indexOf('int:') === 0 ? str(thread.key).slice(4) : '');
  if (!intuition) return false;
  return intuitionIdOfNode(view, branchId) === intuition;
}

function inSubtree(view, nodeId, ancestorId) {
  let node = view.nodes.get(str(nodeId));
  let guard = 0;
  while (node && guard < 64) {
    if (node.node_id === ancestorId) return true;
    node = node.parent ? view.nodes.get(str(node.parent)) : null;
    guard += 1;
  }
  return false;
}

function talkThreadTitle(view, thread, intuitions) {
  const nodeId = str(thread.node_id)
    || (str(thread.key).indexOf('node:') === 0 ? str(thread.key).slice(5) : '');
  const card = nodeId ? ViewerPolicy.cardFor(nodeId, state.cards) : null;
  const fromCard = card && isObj(card.intuition) ? str(card.intuition.title) : '';
  if (fromCard) return fromCard;
  const intuition = str(thread.intuition_id)
    || (str(thread.key).indexOf('int:') === 0 ? str(thread.key).slice(4) : '')
    || (nodeId ? intuitionIdOfNode(view, branchRootOf(view, nodeId)) : '');
  const draft = intuition ? intuitions.get(intuition) : null;
  if (draft && str(draft.title)) return str(draft.title);
  if (nodeId) return `node ${nodeId}`;
  return thread.key === 'round' ? 'round opening' : thread.key;
}

function talkThreadDepth(view, thread) {
  const nodeId = str(thread.node_id)
    || (str(thread.key).indexOf('node:') === 0 ? str(thread.key).slice(5) : '');
  if (!nodeId) return null;
  const node = view.nodes.get(nodeId);
  return node ? num(node.depth, 0) : null;
}

function talkThreadNode(view, thread) {
  const nodeId = str(thread.node_id)
    || (str(thread.key).indexOf('node:') === 0 ? str(thread.key).slice(5) : '');
  if (nodeId && view.nodes.has(nodeId)) return nodeId;
  const intuition = str(thread.intuition_id)
    || (str(thread.key).indexOf('int:') === 0 ? str(thread.key).slice(4) : '');
  if (!intuition) return '';
  for (const node of view.nodes.values()) {
    if (intuitionIdOfNode(view, node.node_id) === intuition) return node.node_id;
  }
  return '';
}

function renderTalk(view) {
  const scroll = refs.talkScroll;
  const threads = talkThreads(view);
  const turns = threads.reduce((total, thread) => total + thread.turns.length, 0);
  // The summary is computed before the signature guard: a pane that skipped its
  // rebuild because nothing changed still has to hand the header its line.
  const summary = !arr(view.agentTurns).length ? 'no transcript'
    : !threads.length ? 'no thread matches the filters'
      : `${turns} turns in ${threads.length} thread${threads.length === 1 ? '' : 's'}`;
  if (!scroll) return summary;
  // With no turns there is nothing to filter, and a lone disabled checkbox over
  // an empty transcript reads as a control that failed to load.
  if (refs.talkBar) refs.talkBar.hidden = !arr(view.agentTurns).length;
  renderTalkBar(view, threads);
  const signature = talkSignature(view, threads);
  if (scroll.dataset.signature === signature) return summary;

  // The newest thread is first, so the edge that grows is the top.  An operator
  // reading at the top is watching the run and gets moved to the newest turn; an
  // operator who has scrolled down into history keeps their place, because a
  // transcript that jumps under the eye is worse than one that is a poll behind.
  const pinned = scroll.scrollTop <= 48;
  const held = scroll.scrollTop;
  scroll.replaceChildren();
  scroll.dataset.signature = signature;

  if (!arr(view.agentTurns).length) {
    scroll.appendChild(el('p', 'empty', view.hasJournal
      ? 'This run recorded no agent turns. The proposal chain writes one `agent` event per utterance; a journal without them is a run from before the chain, and the tree and the scores are still here.'
      : 'This run has no event journal, so there is no conversation to show. The tree on the page is the sidecar alone.'));
    return summary;
  }
  if (!threads.length) {
    scroll.appendChild(el('p', 'empty', 'No thread matches the filters above.'));
    return summary;
  }

  const intuitions = intuitionDrafts(view);
  threads.forEach((thread, index) => {
    scroll.appendChild(talkThread(view, thread, index === 0, intuitions));
  });
  finalizeClamps(scroll);
  if (pinned) scroll.scrollTop = 0;
  else scroll.scrollTop = held;
  applyTalkFocus(view, scroll);
  flashNewestTurn(scroll, view);
  return summary;
}

function renderTalkBar(view, threads) {
  const bar = refs.talkBar;
  if (!bar) return;
  const signature = talkBarSignature(view, threads);
  if (bar.dataset.signature === signature) return;
  bar.dataset.signature = signature;
  bar.replaceChildren();

  const roles = el('div', 'role-filters');
  const counts = new Map();
  for (const turn of arr(view.agentTurns)) {
    const agent = str(turn.agent, 'agent');
    counts.set(agent, (counts.get(agent) || 0) + 1);
  }
  for (const agent of Object.keys(ROLE_GLYPHS)) {
    if (agent === 'other' || !counts.has(agent)) continue;
    const hidden = state.talkHidden.has(agent);
    const button = el('button', hidden ? 'role-toggle is-off' : 'role-toggle', '');
    button.type = 'button';
    button.appendChild(roleChip(agent));
    button.appendChild(el('span', 'role-count', String(counts.get(agent))));
    button.title = hidden ? `show ${agent}` : `hide ${agent}`;
    button.addEventListener('click', () => {
      if (state.talkHidden.has(agent)) state.talkHidden.delete(agent);
      else state.talkHidden.add(agent);
      render();
    });
    roles.appendChild(button);
  }
  bar.appendChild(roles);

  const scope = el('label', 'scope-toggle');
  const box = el('input');
  box.type = 'checkbox';
  box.checked = state.talkBranchOnly;
  box.disabled = !state.selected;
  box.addEventListener('change', () => {
    state.talkBranchOnly = box.checked;
    render();
  });
  scope.appendChild(box);
  scope.appendChild(el('span', null, 'only the selected node\u2019s branch'));
  if (!state.selected) scope.title = 'select a node in the tree first';
  bar.appendChild(scope);
}

// ---- who proposed it, and what the tree did with it ---------------------
// The agents speak before the expansion writes its `proposal` line, so no turn
// carries its own outcome: it is joined here, by node id, over events the page
// already holds.  Nothing about the run's order was changed to make the page
// easier to draw, and a turn whose node never got a proposal line simply shows
// no proposal part rather than an invented one.

function nodeFateText(view, nodeId) {
  if (!view || !view.nodes || !nodeId) return '';
  const node = view.nodes.get(nodeId);
  if (!node) return '';
  const skipped = str(node.skip_reason);
  if (skipped) return `skipped: ${skipped}`;
  const facts = [];
  if (node.evaluated) facts.push(node.gate_passed ? 'gate passed' : 'gate failed');
  if (view.expandByNode && view.expandByNode.has(nodeId)) facts.push('expanded');
  return facts.length ? facts.join(' \u00b7 ') : 'not evaluated yet';
}

function turnOutcome(view, turn) {
  const nodeId = str(turn && turn.node_id);
  if (!nodeId) return null;
  const parts = [];
  const proposal = view && view.proposalByNode ? view.proposalByNode.get(nodeId) : null;
  if (proposal) {
    const offered = num(proposal.offered, 0);
    const accepted = num(proposal.accepted, offered);
    const refused = arr(proposal.refusals).length;
    let text = `${offered} offered`;
    // `accepted` equal to `offered` is the quiet case; saying it twice would be a
    // label that carries no reading.
    if (accepted !== offered) text += ` \u00b7 ${accepted} accepted`;
    if (refused) text += ` \u00b7 ${refused} refused`;
    parts.push(['proposal', text]);
  }
  const fate = nodeFateText(view, nodeId);
  if (fate) parts.push(['tree', fate]);
  if (!parts.length) return null;
  const row = el('p', 'note turn-outcome');
  for (const [label, text] of parts) {
    const piece = el('span', 'turn-outcome-piece');
    piece.appendChild(el('span', 'steer-k', label));
    piece.appendChild(el('span', null, text));
    row.appendChild(piece);
  }
  return row;
}

// The node a turn belongs to, on the turn's own line.  A node the log does not
// hold yet is drawn as plain text: a chip that cannot be clicked must not look
// like one that can.
function nodeRef(view, nodeId) {
  const node = view && view.nodes ? view.nodes.get(nodeId) : null;
  if (!node) {
    const chip = miniChip(nodeId, 'node-chip is-muted');
    chip.title = `node ${nodeId} is not in this log`;
    return chip;
  }
  const button = el('button', 'path-link node-chip', nodeId);
  button.type = 'button';
  button.title = `select ${nodeId} in the tree`;
  button.addEventListener('click', () => selectNode(nodeId));
  return button;
}

function talkThread(view, thread, openByDefault, intuitions) {
  const card = el('article', 'talk-thread');
  card.dataset.thread = thread.key;
  const focusKey = state.talkFocus ? threadKeyForNode(view, state.talkFocus) : '';
  if (focusKey && focusKey === thread.key) card.classList.add('is-focused');

  const head = el('header', 'talk-thread-head');
  const identity = el('div', 'talk-thread-id');
  identity.appendChild(el('span', 'talk-thread-title', talkThreadTitle(view, thread, intuitions)));
  identity.appendChild(el('span', 'talk-thread-key', thread.key));
  head.appendChild(identity);

  const meta = el('div', 'talk-thread-meta');
  const depth = talkThreadDepth(view, thread);
  meta.appendChild(el('span', 'talk-thread-depth', depth === null ? `depth ${DASH}` : `depth ${depth}`));
  meta.appendChild(statusChip(thread.status));
  const target = talkThreadNode(view, thread);
  const focusButton = el('button', 'btn btn-small', 'focus in tree');
  focusButton.type = 'button';
  focusButton.disabled = !target;
  focusButton.title = target ? `select ${target} in the tree` : 'this thread has no node on the tree yet';
  focusButton.addEventListener('click', () => {
    if (target) selectNode(target);
  });
  meta.appendChild(focusButton);
  head.appendChild(meta);
  card.appendChild(head);

  const body = el('div', 'talk-thread-body');
  for (const block of mergeTurnBlocks(thread.turns)) {
    body.appendChild(talkBlock(view, thread, block, openByDefault, thread.draftFilter));
  }
  card.appendChild(body);
  return card;
}

function talkBlock(view, thread, block, openByDefault, draftFilter) {
  const wrap = el('section', `talk-block role-${block.agent}`);
  const head = el('div', 'talk-block-head');
  head.appendChild(roleChip(block.agent));
  head.appendChild(el('span', 'talk-block-count',
    `${block.turns.length} step${block.turns.length === 1 ? '' : 's'}`));
  wrap.appendChild(head);
  const list = el('ol', 'talk-steps');
  for (const turn of block.turns) list.appendChild(talkTurn(thread, turn, openByDefault, draftFilter, view));
  wrap.appendChild(list);
  return wrap;
}

function talkTurn(thread, turn, openByDefault, draftFilter, view) {
  const item = el('li', 'talk-turn');
  item.dataset.seq = String(turnSeq(turn));
  const line = el('div', 'talk-turn-line');
  line.appendChild(el('span', 'talk-verb', PHASE_VERBS[str(turn.phase)] || str(turn.phase, 'spoke')));
  line.appendChild(el('span', 'talk-turn-title', str(turn.title, DASH)));
  // A turn's own status, on the turn.  The thread chip reports the last status
  // written in that thread, so a `partial` in the middle of a thread that later
  // finished `ok` never reached the page -- and `partial` is the status the
  // journal keeps for a turn that did something incomplete.  `ok` on every line
  // would be noise; anything else is the reason the line is worth reading.
  const turnStatus = str(turn.status);
  if (turnStatus && turnStatus !== 'ok') line.appendChild(statusChip(turnStatus));
  // Which node this turn was spoken on.  The thread key already names it, but the
  // key belongs to the card, not to the line: a reader following one turn had no
  // way to see the node without reading the header.
  const nodeId = str(turn.node_id);
  if (nodeId) line.appendChild(nodeRef(view, nodeId));
  const clock = num(turn.t, null);
  const time = el('span', 'talk-time', relativeTime(thread, turn));
  if (clock !== null) time.title = clockText(clock);
  line.appendChild(time);
  item.appendChild(line);

  // The outcome sits above the disclosure rather than inside it: "who accepted
  // what" is the reason the line is read, and a fact one click away is a fact
  // most readers never see.
  const outcome = turnOutcome(view, turn);
  if (outcome) item.appendChild(outcome);

  const key = `${thread.key}|${turnSeq(turn)}`;
  const body = agentBody(turn, key, draftFilter);
  if (body) item.appendChild(disclosure(key, bodyLabel(turn), body, openByDefault));
  return item;
}

function relativeTime(thread, turn) {
  const start = num(thread.startT, null);
  const t = num(turn.t, null);
  if (t === null) return DASH;
  if (start === null) return clockText(t);
  const delta = Math.round(t - start);
  return `${delta < 0 ? '-' : '+'}${Math.abs(delta)}s`;
}

function bodyLabel(turn) {
  const phase = str(turn.phase);
  const labels = {
    draft: 'drafts',
    judge: 'verdicts',
    rewrite: 'original and rewrite',
    refuse: 'refusal',
    propose: 'sets and expressions',
    screen: 'per-factor results',
    repair: 'repair',
    design: 'composition',
    critique: 'diagnosis',
  };
  return labels[phase] || 'detail';
}

function agentBody(turn, key, draftFilter) {
  const payload = isObj(turn.payload) ? turn.payload : {};
  if (!Object.keys(payload).length) return el('p', 'note', 'this turn recorded no payload');
  switch (str(turn.agent)) {
    case 'intuition': return intuitionBody(payload, draftFilter);
    case 'novelty': return noveltyBody(payload, turn, draftFilter);
    case 'factor': return factorBody(payload, turn);
    case 'strategy': return strategyBody(payload, turn);
    case 'critique': return critiqueBody(payload, key);
    default: return el('p', 'note', `${str(turn.agent, 'this speaker')} has no renderer yet; the turn is recorded but not drawn.`);
  }
}

// What the narrowed table is: the branch's own draft, or an honest admission
// that this turn never mentioned the branch's draft and the whole table stayed.
function draftScopeNote(scope, id) {
  if (!scope.found) return `this turn does not mention ${id}; all ${scope.total} are shown`;
  if (!scope.narrowed) return `${id} is the only draft in this turn`;
  const hidden = scope.total - scope.items.length;
  return `${id} is the draft this branch was built from; the other ${hidden} in this turn belong to other branches`;
}

function intuitionBody(payload, draftFilter) {
  const wrap = el('div', 'talk-body-block');
  const allDrafts = arr(payload.drafts).filter(isObj);
  const requested = num(payload.requested, null);
  const returned = num(payload.returned, allDrafts.length);
  // The count line is the turn's own record and does not move when the table is
  // narrowed: an operator scoped to one branch still has to be able to see that
  // the round returned three drafts.
  wrap.appendChild(el('p', 'note',
    `${returned} returned of ${requested === null ? DASH : requested} requested`));
  if (str(payload.error)) wrap.appendChild(el('p', 'note is-error', str(payload.error)));
  if (!allDrafts.length) {
    wrap.appendChild(el('p', 'note', 'no draft came back'));
    return wrap;
  }
  const wanted = draftFilter ? str(draftFilter.intuitionId) : '';
  const scope = narrowToDraft(allDrafts, wanted);
  if (wanted) wrap.appendChild(el('p', 'note draft-scope', draftScopeNote(scope, wanted)));
  const drafts = scope.items;
  const rows = drafts.map((draft) => {
    const tags = el('div', 'tag-row');
    for (const tag of arr(draft.mechanism_tags)) tags.appendChild(el('span', 'tag-chip', str(tag)));
    // The model can add tags outside the 12-family list; they are part of what it
    // said, so they ride beside the classified ones rather than being dropped.
    for (const tag of arr(draft.extra_tags)) tags.appendChild(el('span', 'tag-chip is-extra', str(tag)));
    if (!tags.children.length) tags.appendChild(el('span', 'note', DASH));

    const cell = el('div', 'draft-cell');
    const detail = el('details', 'draft-detail');
    detail.appendChild(el('summary', 'draft-title', str(draft.title, DASH)));
    detail.appendChild(kvTable([
      ['thesis', cardText(draft.thesis)],
      ['mechanism', cardText(draft.mechanism)],
      ['signal source', cardText(draft.signal_source)],
      ['universe', cardText(draft.universe)],
      ['failure mode', cardText(draft.failure_mode)],
    ]));
    cell.appendChild(detail);
    // A draft carries three words about its own state: whether the chain has
    // judged it yet (`status`), what the judge said (`verdict`), and whether the
    // rewrite pass touched it.  Only the verdict reached the page before, and
    // only through the judge's table -- the draft's own card said nothing.
    const marks = el('div', 'tag-row');
    const draftStatus = str(draft.status);
    if (draftStatus) marks.appendChild(miniChip(draftStatus, `status-${draftStatus}`));
    const draftVerdict = str(draft.verdict);
    if (draftVerdict) marks.appendChild(el('span', `verdict-chip verdict-${draftVerdict}`, draftVerdict));
    if (draft.rewritten === true) marks.appendChild(miniChip('rewritten', 'status-partial'));
    else if (draft.rewritten === false) marks.appendChild(miniChip('not rewritten', 'is-muted'));
    if (marks.children.length) cell.appendChild(marks);
    if (wanted && str(draft.intuition_id) === wanted) {
      cell.appendChild(miniChip('this branch', 'branch-draft'));
    }
    cell.appendChild(el('span', 'draft-id', str(draft.intuition_id, DASH)));

    const horizon = num(draft.signal_horizon_days, null);
    return {
      cells: [
        { node: cell },
        { node: tags },
        { text: horizon === null ? DASH : `${horizon} d`, numeric: true },
        { text: str(draft.direction, DASH) },
      ],
    };
  });
  wrap.appendChild(tableScroll(domTable(
    [{ label: 'draft' }, { label: 'mechanism' }, { label: 'horizon', numeric: true }, { label: 'direction' }],
    rows,
    'talk-table',
  )));
  return wrap;
}

function noveltyBody(payload, turn, draftFilter) {
  const phase = str(turn.phase);
  if (phase === 'rewrite') return noveltyRewrite(payload);
  if (phase === 'refuse') return noveltyRefuse(payload);

  const wrap = el('div', 'talk-body-block');
  const allJudged = arr(payload.judged).filter(isObj);
  const counts = isObj(payload.counts) ? payload.counts : {};
  const novel = allJudged.filter((item) => str(item.verdict) === 'novel').length;
  const duplicate = allJudged.filter((item) => str(item.verdict) === 'duplicate').length;
  // Same rule as the drafts above: the round's tally is the turn's record and
  // stays whole; only the rows narrow to the branch's own verdict.
  wrap.appendChild(el('p', 'note',
    `${num(counts.novel, novel)} novel, ${num(counts.duplicate, duplicate)} duplicate`));
  if (!allJudged.length) {
    wrap.appendChild(el('p', 'note', 'no draft was judged'));
    return wrap;
  }
  const wanted = draftFilter ? str(draftFilter.intuitionId) : '';
  const scope = narrowToDraft(allJudged, wanted);
  if (wanted) wrap.appendChild(el('p', 'note draft-scope', draftScopeNote(scope, wanted)));
  const rows = scope.items.map((item) => {
    const verdict = str(item.verdict, DASH);
    const verdictCell = el('span', `verdict-chip verdict-${verdict}`, verdict);
    const mark = wanted && str(item.intuition_id) === wanted;
    const draftCell = el('div', 'draft-cell');
    draftCell.appendChild(el('span', 'draft-title', str(item.title, DASH)));
    if (mark) draftCell.appendChild(miniChip('this branch', 'branch-draft'));
    return {
      cls: verdict === 'duplicate' ? 'is-duplicate' : '',
      cells: [
        { node: draftCell, title: str(item.intuition_id) },
        { node: verdictCell },
        { text: str(item.nearest_id) ? str(item.nearest_id) : DASH },
        { text: str(item.reason) ? str(item.reason) : DASH },
        { text: str(item.steer) ? str(item.steer) : DASH },
      ],
    };
  });
  wrap.appendChild(tableScroll(domTable(
    [{ label: 'draft' }, { label: 'verdict' }, { label: 'nearest' }, { label: 'reason' }, { label: 'steer' }],
    rows,
    'talk-table',
  )));
  return wrap;
}

// The rewrite card is the intuition card's own object, drawn twice: before and
// after the novelty pass.  Both sides carry the same fields, and a field whose
// two values differ is marked on both sides, so what the rewrite changed is
// visible without diffing two blocks by eye.
// Presence has to survive to the comparison, so these read the raw text and the
// box draws the dash: `cardText` would turn an absent field into an em dash, and
// an em dash is a value -- it cannot be told apart from one the original had.
const REWRITE_FIELDS = [
  ['title', (draft) => str(draft.title).trim()],
  ['thesis', (draft) => str(draft.thesis).trim()],
  ['mechanism', (draft) => str(draft.mechanism).trim()],
  ['mechanism tags', (draft) => arr(draft.mechanism_tags).join(', ')],
  ['extra tags', (draft) => arr(draft.extra_tags).join(', ')],
  ['signal source', (draft) => str(draft.signal_source).trim()],
  ['horizon (days)', (draft) => (num(draft.signal_horizon_days, null) === null
    ? '' : String(num(draft.signal_horizon_days, 0)))],
  ['direction', (draft) => str(draft.direction).trim()],
  ['failure mode', (draft) => str(draft.failure_mode).trim()],
  ['universe', (draft) => str(draft.universe).trim()],
  ['verdict', (draft) => str(draft.verdict).trim()],
  ['status', (draft) => str(draft.status).trim()],
];

function rewriteValues(draft) {
  const values = {};
  for (const [label, read] of REWRITE_FIELDS) values[label] = read(draft);
  return values;
}

// What the pair of drafts says about one field, decided once so both halves of
// the card agree.  `no-before` is the common case on a thin original record: the
// rewritten draft has a value the original never carried, so there is nothing to
// compare it against and marking it as a change would say the same thing once per
// row.  `dropped` is the opposite and does deserve a mark: a value the original
// had, which the rewrite lost.
function rewriteDiff(before, after) {
  const diff = {};
  for (const [label] of REWRITE_FIELDS) {
    if (!before[label]) diff[label] = after[label] ? 'no-before' : 'absent-both';
    else if (!after[label]) diff[label] = 'dropped';
    else diff[label] = before[label] === after[label] ? 'same' : 'changed';
  }
  return diff;
}

// One side of the pair.  Only a field present on both sides and different gets
// the `changed` mark; a field the rewrite dropped says so in the right-hand cell,
// because two dashes cannot tell the reader which way the value went.
function rewriteBox(title, values, diff, side, cls) {
  const box = el('div', cls ? `rewrite-box ${cls}` : 'rewrite-box');
  box.appendChild(el('div', 'rewrite-box-title', title));
  const table = el('div', 'kv');
  for (const [label] of REWRITE_FIELDS) {
    const value = values[label];
    const state = diff[label];
    const row = el('div', 'kv-row');
    row.appendChild(el('div', 'kv-k', label));
    const cell = el('div', 'kv-v', value || DASH);
    if (state === 'changed') {
      row.classList.add('is-changed');
      cell.appendChild(miniChip('changed', 'delta-chip'));
    } else if (state === 'dropped' && side === 'rewritten') {
      cell.appendChild(miniChip('dropped in rewrite', 'delta-chip'));
    }
    row.appendChild(cell);
    table.appendChild(row);
  }
  box.appendChild(table);
  return box;
}

// The absent/unchanged distinction, said once instead of twelve times: whichever
// fields the original record actually carries are named, and the rest are told
// apart from "unchanged" in one line at the head of the card.
function rewriteCoverageNote(before) {
  const carried = REWRITE_FIELDS.filter(([label]) => before[label]).map(([label]) => label);
  const missing = REWRITE_FIELDS.length - carried.length;
  if (!missing) return null;
  if (!carried.length) {
    return el('p', 'note',
      'the original record carries none of these fields, so every row here has no before-state');
  }
  const noun = missing === 1 ? 'field has' : 'fields have';
  return el('p', 'note',
    `the original record carries only ${carried.join(', ')} \u2014 the other ${missing} ${noun} no before-state`);
}

function noveltyRewrite(payload) {
  const wrap = el('div', 'talk-body-block');
  const original = isObj(payload.original) ? payload.original : {};
  const rewritten = isObj(payload.rewritten) ? payload.rewritten : {};
  const head = el('div', 'rewrite-head');
  head.appendChild(el('span', `verdict-chip verdict-${str(payload.verdict, 'unknown')}`,
    str(payload.verdict, DASH)));
  if (payload.dropped === true) head.appendChild(miniChip('dropped', 'status-refused'));
  wrap.appendChild(head);
  if (str(payload.reason)) wrap.appendChild(el('p', 'note', `why it was a duplicate: ${str(payload.reason)}`));
  if (str(payload.steer)) {
    const steer = el('p', 'steer');
    steer.appendChild(el('span', 'steer-k', 'steer'));
    steer.appendChild(el('span', null, str(payload.steer)));
    wrap.appendChild(steer);
  }
  const before = rewriteValues(original);
  const after = rewriteValues(rewritten);
  const diff = rewriteDiff(before, after);
  const coverage = rewriteCoverageNote(before);
  if (coverage) wrap.appendChild(coverage);
  const grid = el('div', 'rewrite-grid');
  const left = rewriteBox('original', before, diff, 'original');
  if (str(original.intuition_id)) left.appendChild(el('span', 'draft-id', str(original.intuition_id)));
  grid.appendChild(left);
  const right = rewriteBox('rewritten', after, diff, 'rewritten', 'is-rewritten');
  if (str(rewritten.intuition_id)) right.appendChild(el('span', 'draft-id', str(rewritten.intuition_id)));
  grid.appendChild(right);
  wrap.appendChild(grid);
  return wrap;
}

function noveltyRefuse(payload) {
  const wrap = el('div', 'talk-body-block');
  const original = isObj(payload.original) ? payload.original : {};
  const head = el('div', 'rewrite-head');
  head.appendChild(el('p', 'note', `no usable rewrite of \u201c${str(original.title, DASH)}\u201d`));
  // A refusal carries two facts beyond the sentence: the draft is dropped, and
  // which draft it was.  Without the id the refusal cannot be matched to the
  // draft card that produced it.
  if (payload.dropped === true) head.appendChild(miniChip('dropped', 'status-refused'));
  wrap.appendChild(head);
  if (str(original.intuition_id)) {
    wrap.appendChild(el('span', 'draft-id', `original ${str(original.intuition_id)}`));
  }
  wrap.appendChild(el('p', 'refusal', str(payload.reason, DASH)));
  return wrap;
}

function factorBody(payload, turn) {
  const phase = str(turn.phase);
  if (phase === 'screen') return factorScreen(payload);
  if (phase === 'repair') return factorRepair(payload);
  return factorPropose(payload);
}

function factorPropose(payload) {
  const wrap = el('div', 'talk-body-block');
  const sets = arr(payload.sets).filter(isObj);
  wrap.appendChild(el('p', 'note', proposeSummary(payload)));
  if (str(payload.directive)) {
    const box = el('div', 'card-box is-filled');
    box.appendChild(el('div', 'card-box-title', 'critique directive'));
    box.appendChild(el('div', 'card-box-body', str(payload.directive)));
    wrap.appendChild(box);
  }
  if (!sets.length) {
    wrap.appendChild(el('p', 'note', 'no factor set came back'));
    return wrap;
  }
  for (const set of sets) {
    const drafts = arr(set.drafts).filter(isObj);
    wrap.appendChild(el('p', 'set-head', `set ${num(set.index, 0) + 1} \u00b7 ${drafts.length} factor${drafts.length === 1 ? '' : 's'}`));
    if (!drafts.length) {
      wrap.appendChild(el('p', 'note', 'an empty set was returned'));
      continue;
    }
    const rows = drafts.map((draft) => {
      const hypothesis = str(draft.hypothesis);
      // The cell keeps the clamp so a six-factor set stays scannable, and the
      // whole sentence sits one click behind it: a run with a longer prompt will
      // exceed the clamp, and a `title` attribute would hide that from anyone
      // without a mouse.
      const hypothesisCell = el('div', 'draft-cell hypo-cell');
      if (hypothesis) {
        hypothesisCell.appendChild(el('span', 'hypo-clamp', truncate(hypothesis, 64)));
        if (hypothesis.length > 64) hypothesisCell.appendChild(inlineMore('full hypothesis', hypothesis));
      } else {
        hypothesisCell.appendChild(el('span', null, DASH));
      }
      return {
        cells: [
          { text: str(draft.name, DASH) },
          { node: el('code', 'propose-expression', str(draft.expression, DASH)) },
          { node: hypothesisCell },
          { text: str(draft.family, DASH) },
        ],
      };
    });
    wrap.appendChild(tableScroll(domTable(
      [{ label: 'factor' }, { label: 'expression' }, { label: 'hypothesis' }, { label: 'family' }],
      rows,
      'talk-table',
    )));
  }
  return wrap;
}

function factorScreen(payload) {
  const wrap = el('div', 'talk-body-block');
  const sets = arr(payload.sets).filter(isObj);
  if (!sets.length) {
    wrap.appendChild(el('p', 'note', 'no screen result came back'));
    return wrap;
  }
  for (const set of sets) {
    const verdicts = arr(set.verdicts).filter(isObj);
    const keptNames = arr(set.kept).map((name) => str(name)).filter(Boolean);
    const droppedNames = arr(set.dropped).map((name) => str(name)).filter(Boolean);
    const head = el('p', 'set-head',
      `set ${num(set.index, 0) + 1} \u00b7 ${keptNames.length} kept, ${droppedNames.length} dropped`);
    if (set.rebound === true) head.appendChild(miniChip('rebound', 'status-partial'));
    wrap.appendChild(head);
    // The counts said how many survived; the names say which.  A set where the
    // surviving factor is the one the strategy later rests on cannot be read from
    // two numbers, so the two lists are drawn as chips under the head.
    for (const [label, names, cls] of [['kept', keptNames, 'is-keep'], ['dropped', droppedNames, 'is-dropped']]) {
      if (!names.length) continue;
      wrap.appendChild(el('p', 'set-head', `${label} (${names.length})`));
      const chips = el('div', 'tag-row');
      for (const name of names) chips.appendChild(el('span', `tag-chip ${cls}`, name));
      wrap.appendChild(chips);
    }
    if (str(set.refusal)) wrap.appendChild(el('p', 'refusal', str(set.refusal)));
    if (!verdicts.length) {
      wrap.appendChild(el('p', 'note', 'no factor was screened in this set'));
      continue;
    }
    const rows = verdicts.map((verdict) => {
      const read = factorVerdict(verdict);
      const statusCell = el('span', 'factor-status');
      const chip = miniChip(read.label, `status-${read.dropped ? 'rejected' : 'accepted'}`);
      // The code itself rides on the chip: "field missing" is the sentence, and
      // `field_not_in_cache` is what a search through the journal would find.
      if (read.raw) chip.title = read.raw;
      statusCell.appendChild(chip);
      if (verdict.data_available === false) statusCell.appendChild(miniChip('no data', 'status-refused'));
      // The factor gate's verdict is a separate field from the screen's own, and
      // the two are written in different vocabularies: `data_available` and
      // `accepted` are the same answer.  So they are compared as verdicts, not as
      // strings -- a string compare would chip every row of a run that says the
      // same thing twice, and show nothing where they actually disagree.
      const gateStatus = str(verdict.gate_status);
      if (gateStatus) {
        const gate = factorVerdict({ status: gateStatus });
        if (gate.dropped !== read.dropped) {
          statusCell.appendChild(miniChip(`gate ${gate.label}`, 'gate-chip'));
        }
      }
      if (arr(verdict.gate_failures).length) {
        statusCell.appendChild(el('span', 'factor-gate', arr(verdict.gate_failures).map((v) => str(v)).join(', ')));
      }
      // A verdict about a formula that does not show the formula cannot be read
      // on its own.  The expression goes under the name in the same cell: it is
      // too wide for its own column, and an eighth column would push the numbers
      // off the card.
      const nameCell = el('div', 'draft-cell factor-cell');
      nameCell.appendChild(el('span', 'factor-name', str(verdict.name, DASH)));
      nameCell.appendChild(el('code', 'factor-expression',
        str(verdict.expression) ? str(verdict.expression) : DASH));
      return {
        cls: read.dropped ? 'is-dropped' : '',
        cells: [
          { node: nameCell },
          { node: statusCell },
          { text: str(verdict.family, DASH) },
          { text: str(verdict.reason) ? str(verdict.reason) : DASH },
          { text: fmtQ(verdict.rank_ic), numeric: true },
          { text: fmtQ(verdict.rank_icir), numeric: true },
          { text: fmtQ(verdict.coverage), numeric: true },
          { text: fmtQ(verdict.turnover), numeric: true },
        ],
      };
    });
    wrap.appendChild(tableScroll(domTable(
      [
        { label: 'factor' }, { label: 'status' }, { label: 'family' }, { label: 'reason' },
        { label: 'rank ic', numeric: true }, { label: 'rank icir', numeric: true },
        { label: 'coverage', numeric: true }, { label: 'turnover', numeric: true },
      ],
      rows,
      'talk-table',
    )));
  }
  return wrap;
}

function factorRepair(payload) {
  const wrap = el('div', 'talk-body-block');
  wrap.appendChild(el('p', 'note', `attempt ${num(payload.attempt, 1)}`));
  // The trigger comes first: a repair is a response to a factor that was refused,
  // and without naming it the rewritten factor below has no visible cause.
  const refused = arr(payload.refused);
  if (refused.length) {
    wrap.appendChild(el('p', 'set-head', `${refused.length} refused`));
    const triggers = el('div', 'tag-row');
    for (const name of refused) triggers.appendChild(el('span', 'tag-chip is-refused', str(name)));
    wrap.appendChild(triggers);
  }
  const rewritten = arr(payload.rewritten).filter(isObj);
  if (rewritten.length) {
    const rows = rewritten.map((item) => {
      const read = factorVerdict(item);
      const chip = miniChip(read.label, `status-${read.dropped ? 'rejected' : 'accepted'}`);
      if (read.raw) chip.title = read.raw;
      return {
        cls: read.dropped ? 'is-dropped' : '',
        cells: [
          { text: str(item.name, DASH) },
          { node: chip },
          { text: str(item.reason) ? str(item.reason) : DASH },
        ],
      };
    });
    wrap.appendChild(tableScroll(domTable(
      [{ label: 'rewritten factor' }, { label: 'status' }, { label: 'reason' }],
      rows,
      'talk-table',
    )));
  } else {
    wrap.appendChild(el('p', 'note', 'the repair returned nothing usable'));
  }
  const dropped = arr(payload.dropped);
  if (dropped.length) {
    wrap.appendChild(el('p', 'set-head', `${dropped.length} dropped`));
    const chips = el('div', 'tag-row');
    for (const name of dropped) chips.appendChild(el('span', 'tag-chip is-dropped', str(name)));
    wrap.appendChild(chips);
  }
  return wrap;
}

function strategyBody(payload, turn) {
  // A joint expansion designs one strategy per set, so the index is what tells
  // two design cards in the same thread apart.  It is 0-based in the payload and
  // shown 1-based, the same way the factor tables name their sets.
  const setIndex = num(payload.index, null);
  const setText = setIndex === null ? DASH : String(setIndex + 1);
  if (str(turn.phase) === 'refuse') {
    const wrap = el('div', 'talk-body-block');
    const head = el('div', 'rewrite-head');
    head.appendChild(el('span', 'note', `set ${setText} refused`));
    wrap.appendChild(head);
    wrap.appendChild(el('p', 'refusal', str(payload.reason, DASH)));
    if (str(payload.directive)) {
      const box = el('div', 'card-box is-filled');
      box.appendChild(el('div', 'card-box-title', 'critique directive'));
      box.appendChild(el('div', 'card-box-body', str(payload.directive)));
      wrap.appendChild(box);
    }
    return wrap;
  }

  const wrap = el('div', 'talk-body-block');
  const composition = isObj(payload.composition) ? payload.composition : {};
  const signal = isObj(payload.signal) ? payload.signal : {};
  const cap = composition.weight_cap === null || composition.weight_cap === undefined
    ? DASH : fmtNumber(num(composition.weight_cap, 0));
  wrap.appendChild(kvTable([
    ['set', setText],
    ['name', str(payload.name, DASH)],
    ['top n', composition.top_n === undefined || composition.top_n === null ? DASH : String(composition.top_n)],
    ['weighting', str(composition.weighting, DASH)],
    ['weight cap', cap],
    ['cadence', str(payload.rebalance_frequency, DASH)],
    ['cadence note', str(payload.frequency_note) ? str(payload.frequency_note) : DASH],
    ['transform', str(signal.transform, DASH)],
    ['winsorize', signal.winsorize_lower === undefined && signal.winsorize_upper === undefined
      ? DASH
      : `${fmtNumber(num(signal.winsorize_lower, 0))} / ${fmtNumber(num(signal.winsorize_upper, 0))}`],
  ]));
  if (str(payload.hypothesis)) wrap.appendChild(el('p', 'note', str(payload.hypothesis)));
  if (str(payload.rule)) wrap.appendChild(el('p', 'note', `rule: ${str(payload.rule)}`));

  const factors = arr(payload.factor_names);
  wrap.appendChild(el('p', 'set-head', `factors (${factors.length})`));
  const chips = el('div', 'tag-row');
  for (const name of factors) chips.appendChild(el('span', 'tag-chip', str(name)));
  if (!factors.length) chips.appendChild(el('span', 'note', 'none named'));
  wrap.appendChild(chips);

  // The table above is the readable head of the strategy; the rest of the spec
  // is what makes it reproducible, and it is what a reader opens the turn for
  // when a result surprises them.  Transform and winsorisation stay out of the
  // collapsed copy because they are already two rows above.
  const restSignal = {};
  for (const key of Object.keys(signal)) {
    if (key === 'transform' || key === 'winsorize_lower' || key === 'winsorize_upper') continue;
    restSignal[key] = signal[key];
  }
  const gating = isObj(payload.gating) ? payload.gating : {};
  if (Object.keys(restSignal).length || Object.keys(gating).length) {
    const detail = el('details', 'draft-detail');
    detail.appendChild(el('summary', 'draft-title', 'full signal and gating'));
    const spec = el('div');
    if (Object.keys(restSignal).length) {
      spec.appendChild(el('p', 'set-head', 'signal'));
      spec.appendChild(specRows(restSignal, 0));
    }
    if (Object.keys(gating).length) {
      spec.appendChild(el('p', 'set-head', 'gating'));
      spec.appendChild(specRows(gating, 0));
    }
    detail.appendChild(spec);
    wrap.appendChild(detail);
  }

  if (str(payload.directive)) {
    const box = el('div', 'card-box is-filled');
    box.appendChild(el('div', 'card-box-title', 'critique directive'));
    box.appendChild(el('div', 'card-box-body', str(payload.directive)));
    wrap.appendChild(box);
  }
  return wrap;
}

function critiqueBody(critique, key) {
  const wrap = el('div', 'talk-body-block');
  const diagnosis = str(critique.diagnosis);
  if (diagnosis) wrap.appendChild(clampedParagraph(diagnosis, `${key}|diagnosis`));
  else wrap.appendChild(el('p', 'note', 'no diagnosis recorded'));

  const evidence = arr(critique.evidence);
  if (evidence.length) {
    wrap.appendChild(el('p', 'set-head', `evidence (${evidence.length})`));
    const list = el('ol', 'evidence');
    for (const item of evidence) list.appendChild(el('li', null, str(item)));
    wrap.appendChild(list);
  }
  wrap.appendChild(critiqueBoxes(critique));

  const mustKeep = arr(critique.must_keep);
  if (mustKeep.length) {
    wrap.appendChild(el('p', 'set-head', 'must keep'));
    const chips = el('div', 'tag-row');
    for (const item of mustKeep) chips.appendChild(el('span', 'tag-chip is-keep', str(item)));
    wrap.appendChild(chips);
  }
  if (str(critique.success_criterion)) {
    wrap.appendChild(el('p', 'criterion',
      `success criterion: ${str(critique.success_criterion)}`));
  }
  wrap.appendChild(confidenceBar(critique.confidence));
  // Who spoke, under what name, and the rule a fallback reading was built from.
  // The page draws a rule-built critique with the same boxes as a model-built
  // one, so without this line the two are indistinguishable.
  const meta = [];
  if (str(critique.critique_id)) meta.push(`critique id ${str(critique.critique_id)}`);
  if (str(critique.source)) meta.push(`source ${str(critique.source)}`);
  if (str(critique.reading_rule)) meta.push(`reading rule ${str(critique.reading_rule)}`);
  // How many candidates this critique's expansion then asked the agents for.  The
  // number is the critique's own consequence -- it decided the boxes, and the
  // boxes decided the bill -- so it belongs on the critique rather than only on
  // the expand line that follows it.
  const offered = num(critique.offered, null);
  if (offered !== null && offered > 0) {
    meta.push(`asked for ${offered} candidate${offered === 1 ? '' : 's'}`);
  }
  if (meta.length) wrap.appendChild(el('p', 'note critique-meta', meta.join(' \u00b7 ')));
  const issues = arr(critique.issues);
  if (issues.length) {
    wrap.appendChild(el('p', 'set-head', `issues (${issues.length})`));
    const list = el('ul', 'issues');
    for (const item of issues) list.appendChild(el('li', null, str(item)));
    wrap.appendChild(list);
  }
  return wrap;
}

// The two directive boxes as the critique wrote them.  The journal's critique is
// flat (`factor_directive` is a string) while the server's card nests the same
// text under `{value}`; both shapes are read, because a page that only knew one
// of them would draw an empty box for a critique that did ask for an edit.
function directiveText(critique, key) {
  const value = critique[key];
  if (isObj(value)) return str(value.value);
  return str(value);
}

function critiqueBoxes(critique) {
  const boxes = el('div', 'card-boxes');
  for (const [key, title] of [['factor_directive', 'factor directive'],
    ['strategy_directive', 'strategy directive']]) {
    const text = directiveText(critique, key).trim();
    const box = el('div', text ? 'card-box is-filled' : 'card-box is-empty');
    box.appendChild(el('div', 'card-box-title', title));
    box.appendChild(el('div', 'card-box-body', text || 'not filled'));
    boxes.appendChild(box);
  }
  return boxes;
}

function confidenceBar(value) {
  const row = el('div', 'confidence');
  row.appendChild(el('span', 'confidence-k', 'confidence'));
  const track = el('span', 'confidence-track');
  const fill = el('span', 'confidence-fill');
  const number = num(value, null);
  fill.style.width = number === null ? '0%' : `${clamp(number, 0, 1) * 100}%`;
  track.appendChild(fill);
  row.appendChild(track);
  row.appendChild(el('span', 'confidence-v', number === null ? DASH : number.toFixed(2)));
  return row;
}

// The newest turn gets a single pulse so a live run is visibly alive.  Only a
// seq that has not been flashed before is flashed: the poll that repeats the
// same last event must not restart the animation, which would leave the newest
// card flickering for as long as the run is idle.
function flashNewestTurn(scroll, view) {
  let newest = null;
  for (const turn of arr(view.agentTurns)) {
    if (newest === null || turnSeq(turn) > turnSeq(newest)) newest = turn;
  }
  if (newest === null) return;
  const seq = turnSeq(newest);
  if (seq <= state.talkSeenSeq) return;
  state.talkSeenSeq = seq;
  for (const item of scroll.querySelectorAll('.talk-turn')) {
    if (item.dataset.seq === String(seq)) item.classList.add('is-new');
  }
}

function applyTalkFocus(view, scroll) {
  const focus = str(state.talkFocus);
  if (!focus || state.talkFocusApplied === focus) return;
  const key = threadKeyForNode(view, focus);
  if (!key) return;
  for (const card of scroll.querySelectorAll('.talk-thread')) {
    if (card.dataset.thread === key) {
      card.scrollIntoView({ block: 'nearest' });
      state.talkFocusApplied = focus;
      return;
    }
  }
}

// ---- Decisions ----------------------------------------------------------
// Two readings of the same record: the score each evaluation produced, in the
// order the search produced them, and the ledger of descents -- for every hop,
// who was on the ballot, what each candidate's score was made of, and by how
// much the winner won.  The page draws the numbers the engine wrote; it does
// not normalise them again, because `score = q_norm + bonus` is the engine's
// sentence and a second opinion about it would be a different score.

function decisionsSignature(view) {
  const pane = refs.paneDecisions;
  // The width term exists so a resize redraws the chart, and it has to be coarse
  // enough not to fire on its own output: drawing the ledger can add a scrollbar,
  // which narrows the pane by twelve pixels and redraws it a second time.  A
  // 24px bucket caught exactly that; 200px does not.
  const width = pane ? Math.round(pane.clientWidth / 200) : 0;
  return [
    arr(view.evaluationSeries).length,
    arr(view.descents).length,
    view.nodes.size,
    num(view.lastSeq, -1),
    width,
    str(state.selected),
  ].join('~');
}

function renderDecisions(view) {
  const pane = refs.paneDecisions;
  const points = arr(view.evaluationSeries).length;
  const descents = arr(view.descents).length;
  const summary = view.hasJournal
    ? `${points} evaluation${points === 1 ? '' : 's'} \u00b7 ${descents} descent${descents === 1 ? '' : 's'}`
    : 'no journal';
  if (!pane) return summary;
  const signature = decisionsSignature(view);
  if (pane.dataset.signature === signature) return summary;
  pane.dataset.signature = signature;
  pane.replaceChildren();

  if (!view.hasJournal) {
    pane.appendChild(el('p', 'empty',
      'This run has no event journal, so neither the evaluations nor the descents were recorded. The tree is the sidecar alone.'));
    return summary;
  }

  const intuitions = intuitionDrafts(view);
  pane.appendChild(scoreChart(view, intuitions));
  pane.appendChild(descentLedger(view, intuitions));
  return summary;
}

function axisText(value) {
  return Number.isFinite(value) ? value.toFixed(3) : DASH;
}

function scoreChart(view, intuitions) {
  const wrap = el('div', 'chart-card');
  const head = el('div', 'chart-head');
  head.appendChild(el('h3', 'chart-title', 'own_q \u00b7 one point per evaluation, in the order made'));
  const legend = el('div', 'chart-legend');
  const item = (cls, text) => {
    const box = el('span', 'chart-legend-item');
    box.appendChild(el('span', `chart-dot ${cls}`));
    box.appendChild(el('span', null, text));
    legend.appendChild(box);
  };
  item('pt-pass', 'gate passed');
  item('pt-fail', 'gate failed');
  item('pt-unused', 'not usable');
  const best = el('span', 'chart-legend-item');
  best.appendChild(el('span', 'chart-line'));
  best.appendChild(el('span', null, 'best so far'));
  legend.appendChild(best);
  head.appendChild(legend);
  wrap.appendChild(head);

  const series = arr(view.evaluationSeries).filter(isObj);
  const points = series.filter((point) => typeof point.own_q === 'number' && Number.isFinite(point.own_q));
  if (!points.length) {
    wrap.appendChild(el('p', 'note', series.length
      ? 'Every evaluation in view came back without a usable own_q.'
      : 'No evaluation has been recorded yet.'));
    return wrap;
  }

  const width = Math.max(380, Math.round((refs.paneDecisions.clientWidth || 900) - 26));
  const height = 232;
  const padLeft = 52;
  const padRight = 16;
  const padTop = 14;
  const padBottom = 30;
  const plotW = Math.max(width - padLeft - padRight, 10);
  const plotH = Math.max(height - padTop - padBottom, 10);

  let low = 0;
  let high = 0;
  for (const point of points) {
    low = Math.min(low, point.own_q);
    high = Math.max(high, point.own_q);
  }
  if (low === high) {
    low -= 0.01;
    high += 0.01;
  }
  const pad = (high - low) * 0.1;
  const lo = low - pad;
  const hi = high + pad;
  const count = series.length;
  const xAt = (index) => (count === 1
    ? padLeft + plotW / 2
    : padLeft + (index / (count - 1)) * plotW);
  const yAt = (value) => padTop + (1 - (value - lo) / (hi - lo)) * plotH;

  const svg = svgEl('svg', {
    class: 'score-chart',
    viewBox: `0 0 ${width} ${height}`,
    width,
    height,
    role: 'img',
    'aria-label': 'own q by evaluation order',
  });

  // Frame and the two axis readings.  The grid line at zero is drawn apart from
  // the frame because zero is the one level a reader compares every point to.
  svg.appendChild(svgEl('rect', {
    class: 'chart-frame', x: padLeft, y: padTop, width: plotW, height: plotH,
  }));
  if (lo < 0 && hi > 0) {
    svg.appendChild(svgEl('line', {
      class: 'chart-zero', x1: padLeft, x2: padLeft + plotW, y1: yAt(0), y2: yAt(0),
    }));
  }
  const label = (x, y, text, anchor) => {
    const node = svgEl('text', { class: 'chart-tick', x, y, 'text-anchor': anchor || 'end' });
    node.textContent = text;
    svg.appendChild(node);
  };
  label(padLeft - 6, yAt(high) + 3, axisText(high));
  label(padLeft - 6, yAt(low) + 3, axisText(low));
  if (lo < 0 && hi > 0) label(padLeft - 6, yAt(0) + 3, '0');
  label(padLeft, height - 10, 'first', 'start');
  label(padLeft + plotW, height - 10, 'latest', 'end');

  // Best so far, as a step: the level only changes when a new evaluation beats
  // the running maximum, and the step is what makes "the record stood for six
  // evaluations" visible where a smoothed line would hide it.
  let running = null;
  const steps = [];
  series.forEach((point, index) => {
    const value = typeof point.own_q === 'number' && Number.isFinite(point.own_q) ? point.own_q : null;
    if (value === null) return;
    if (running === null || value > running) running = value;
    steps.push({ x: xAt(index), y: yAt(running) });
  });
  if (steps.length) {
    let path = `M${steps[0].x.toFixed(2)},${steps[0].y.toFixed(2)}`;
    for (let i = 1; i < steps.length; i += 1) {
      path += ` H${steps[i].x.toFixed(2)} V${steps[i].y.toFixed(2)}`;
    }
    svg.appendChild(svgEl('path', { class: 'chart-best', d: path }));
  }

  series.forEach((point, index) => {
    const value = typeof point.own_q === 'number' && Number.isFinite(point.own_q) ? point.own_q : null;
    const cls = point.usable === false ? 'pt-unused' : point.gate_passed === true ? 'pt-pass' : 'pt-fail';
    const x = xAt(index);
    const y = value === null ? padTop + plotH : yAt(value);
    const dot = svgEl('circle', { class: `chart-dot ${cls}`, cx: x, cy: y, r: 3.2 });
    const hit = svgEl('circle', { class: 'chart-hit', cx: x, cy: y, r: 9 });
    const title = svgEl('title');
    const branch = branchTitleForNode(view, point.node_id, intuitions);
    title.textContent = [
      str(point.node_id, DASH),
      branch,
      `own_q ${value === null ? DASH : value.toFixed(4)}`,
      `credits ${num(point.credits, 0)}`,
      point.usable === false ? 'not usable' : point.gate_passed === true ? 'gate passed' : 'gate failed',
    ].join(' \u00b7 ');
    hit.appendChild(title);
    svg.appendChild(dot);
    svg.appendChild(hit);
  });

  wrap.appendChild(svg);
  const unmeasured = series.length - points.length;
  wrap.appendChild(el('p', 'note', unmeasured
    ? `${points.length} of ${series.length} evaluations produced a reading; ${unmeasured} are drawn on the floor of the plot and marked not usable.`
    : `${points.length} evaluation${points.length === 1 ? '' : 's'}. The step line is the best own_q seen so far.`));
  return wrap;
}

function branchTitleForNode(view, nodeId, intuitions) {
  const root = branchRootOf(view, nodeId);
  const intuition = root ? intuitionIdOfNode(view, root) : '';
  const draft = intuition ? intuitions.get(intuition) : null;
  if (draft && str(draft.title)) return str(draft.title);
  return root ? `branch ${root}` : DASH;
}

function descentLedger(view, intuitions) {
  const wrap = el('div', 'ledger');
  const descents = arr(view.descents).slice().sort((a, b) => num(b.lastSeq, -1) - num(a.lastSeq, -1));
  wrap.appendChild(el('h3', 'ledger-title', `descent ledger \u00b7 ${descents.length}`));
  if (!descents.length) {
    wrap.appendChild(el('p', 'note', 'No descent has been recorded yet. A descent is the run of select events that takes the walk from where it stands down to a leaf.'));
    return wrap;
  }
  descents.forEach((descent, index) => wrap.appendChild(descentCard(view, descent, index, intuitions)));
  return wrap;
}

function pathToNode(view, node) {
  const chain = [];
  let current = node;
  let guard = 0;
  while (current && guard < 64) {
    chain.unshift(current);
    if (!current.parent) break;
    current = view.nodes.get(str(current.parent)) || null;
    guard += 1;
  }
  return chain;
}

function pathButton(view, nodeId, labelText) {
  const button = el('button', 'path-link', labelText);
  button.type = 'button';
  button.title = `select ${nodeId}`;
  button.addEventListener('click', () => selectNode(nodeId));
  return button;
}

function descentCard(view, descent, index, intuitions) {
  const card = el('article', 'descent');
  const finalId = str(descent.finalChildId);
  const finalNode = finalId ? view.nodes.get(finalId) : null;
  const chain = finalNode ? pathToNode(view, finalNode) : [];
  const refusedAt = str(descent.refusedAt);

  const head = el('header', 'descent-head');
  head.appendChild(el('span', 'descent-rank', `#${index + 1}`));
  const path = el('div', 'descent-path');
  if (chain.length) {
    path.appendChild(el('span', 'path-root', view.rootId));
    for (const node of chain) {
      if (node.node_id === view.rootId) continue;
      path.appendChild(el('span', 'path-sep', ARROW));
      path.appendChild(pathButton(view, node.node_id, node.node_id));
    }
  } else if (finalId) {
    path.appendChild(pathButton(view, finalId, finalId));
  } else {
    // Nothing was chosen anywhere in this attempt.  The card still has to say
    // where the walk was standing when it gave up, so the fork is the path.
    path.appendChild(el('span', 'path-root', view.rootId));
    if (refusedAt) {
      path.appendChild(el('span', 'path-sep', ARROW));
      path.appendChild(pathButton(view, refusedAt, refusedAt));
    }
    path.appendChild(el('span', 'path-sep', ARROW));
    // "no candidate" is false when the refusal hop printed scored candidates: the
    // fork had candidates, none of them untried.  The path says the same thing the
    // paragraph below it says.
    const refusedHop = arr(descent.hops).length
      ? arr(descent.hops)[arr(descent.hops).length - 1]
      : null;
    const untried = refusedHop
      ? arr(refusedHop.candidates).filter(isObj).some((candidate) => candidate.terminal !== true)
      : false;
    path.appendChild(el('span', 'path-dead', untried ? 'no untried child' : 'no candidate'));
  }
  head.appendChild(path);
  card.appendChild(head);

  const meta = el('div', 'descent-meta');
  meta.appendChild(el('span', null, `${arr(descent.hops).length} hop${arr(descent.hops).length === 1 ? '' : 's'}`));
  const ownQ = finalNode ? nodeQ(finalNode) : null;
  const arrival = refusedAt
    ? `no reachable sibling under ${refusedAt}`
    : finalId ? `arrived at ${finalId} \u00b7 own_q ${ownQ === null ? DASH : ownQ.toFixed(4)}` : 'no arrival recorded';
  meta.appendChild(el('span', refusedAt ? 'descent-final is-refused' : 'descent-final', arrival));
  // A descent that begins below the root is a backtrack: the walk had already
  // been down one child of that fork, came back, and tried the next.  Saying
  // where it restarted is the difference between a coherent attempt and a card
  // that appears to begin in mid-air.
  const startParent = str(descent.parentId);
  if (startParent && startParent !== str(view.rootId)) {
    meta.appendChild(el('span', 'descent-start', `attempted from ${startParent}`));
  }
  const branch = finalId ? branchTitleForNode(view, finalId, intuitions) : DASH;
  meta.appendChild(el('span', 'descent-branch', branch));
  card.appendChild(meta);

  const hops = arr(descent.hops).slice().sort((a, b) => hopDepth(a) - hopDepth(b));
  hops.forEach((hop, hopIndex) => card.appendChild(hopBlock(hop, hopIndex)));
  return card;
}

function hopDepth(hop) {
  const chosen = chosenOf(hop);
  return chosen ? num(chosen.depth, 0) : 0;
}

function hopBlock(hop, index) {
  const block = el('div', 'hop');
  const head = el('div', 'hop-head');
  head.appendChild(el('span', 'hop-rank', `hop ${index + 1}`));
  head.appendChild(el('span', 'hop-parent', `from ${str(hop.parent_id, DASH)}`));
  head.appendChild(el('span', 'hop-margin', marginText(hop)));
  if (hop.candidates_truncated === true) head.appendChild(miniChip('candidates truncated', 'status-partial'));
  block.appendChild(head);

  const candidates = arr(hop.candidates).filter(isObj);
  const chosen = chosenOf(hop);
  if (!chosen) {
    block.appendChild(el('p', 'refusal', refusalText(hop)));
  }
  if (!candidates.length) {
    block.appendChild(el('p', 'note', 'the select event recorded no candidate scores'));
    return block;
  }
  const winnerId = chosen ? str(chosen.child_id) : '';
  const winnerLabel = chosen ? str(hop.chosen_label) : '';
  let scale = 1e-9;
  for (const candidate of candidates) {
    scale = Math.max(scale, Math.abs(num(candidate.q_norm, 0)), Math.abs(num(candidate.bonus, 0)));
  }

  // The prior is one term of the old score.  A run that does not write one
  // would print a column of dashes beside real numbers, so the column is
  // there only when a row carries a prior.
  const showPrior = candidatesHavePrior(candidates);
  const rows = candidates.map((candidate) => {
    const label = str(candidate.label, str(candidate.child_id));
    const isWinner = (winnerLabel && label === winnerLabel)
      || (winnerId && str(candidate.child_id) === winnerId);
    const cells = [
      // The full label, not a 30-character cut: an action id is how a candidate
      // is identified, and the table scrolls sideways anyway.  `title` stays for
      // the pointer path, but nothing depends on hovering here.
      { text: isWinner ? `${label} \u2605` : label, title: label },
      { text: candidateOwnQText(candidate), numeric: true },
      { text: fmtQ(candidate.q_norm), numeric: true },
    ];
    if (showPrior) cells.push({ text: fmtQ(candidate.prior), numeric: true });
    cells.push({ text: fmtQ(candidate.bonus), numeric: true });
    cells.push({ text: fmtQ(candidate.score), numeric: true });
    cells.push({ node: scoreBars(candidate, scale) });
    cells.push({ text: candidate.terminal === true ? 'yes' : candidate.terminal === false ? 'no' : DASH });
    return {
      cls: isWinner ? 'is-winner' : 'is-not-taken',
      cells: cells,
    };
  });
  const columns = [
    { label: 'candidate' },
    { label: 'own q', numeric: true },
    { label: 'q norm', numeric: true },
  ];
  if (showPrior) columns.push({ label: 'prior', numeric: true });
  columns.push({ label: 'bonus', numeric: true });
  columns.push({ label: 'score', numeric: true });
  columns.push({ label: 'q norm / bonus' });
  columns.push({ label: 'terminal' });
  block.appendChild(tableScroll(domTable(columns, rows, 'hop-table')));
  return block;
}

function marginText(hop) {
  // A hop that took nothing has no margin to report.  Saying "only candidate"
  // there would be a different lie: the fork may have had several candidates
  // and none of them expandable.
  if (!chosenOf(hop)) return `no reachable sibling under ${str(hop.parent_id, DASH)}`;
  const candidates = arr(hop.candidates).filter(isObj);
  if (candidates.length <= 1) return 'only candidate';
  const margin = num(hop.margin, null);
  return margin === null ? `margin ${DASH}` : `won by ${margin.toFixed(3)}`;
}

// Two bars per candidate: the normalised Q diverging from the centre, and the
// exploration bonus added beside it.  The pair is what separates "lost on a
// worse backtest" from "lost on an exploration term it could not catch up on",
// and the bar is not allowed to say which is bigger than the table's own
// numbers -- it only shows the shape of a score the engine already wrote.
function scoreBars(candidate, scale) {
  const wrap = el('div', 'mini-bars');
  wrap.appendChild(miniBar(num(candidate.q_norm, null), scale, 'q', 'q norm'));
  wrap.appendChild(miniBar(num(candidate.bonus, null), scale, 'b', 'bonus'));
  return wrap;
}

function miniBar(value, scale, cls, label) {
  const row = el('div', 'mini-bar');
  const track = el('span', `mini-track ${cls}`);
  track.title = `${label} ${value === null ? DASH : value.toFixed(4)}`;
  const fill = el('span', 'mini-fill');
  if (value === null) {
    row.appendChild(track);
    row.appendChild(el('span', 'mini-v', DASH));
    return row;
  }
  const extent = Math.max(scale, 1e-9);
  const width = Math.min(Math.abs(value) / extent, 1) * 50;
  fill.style.width = `${width}%`;
  if (value >= 0) fill.style.left = '50%';
  else fill.style.right = '50%';
  track.appendChild(fill);
  row.appendChild(track);
  row.appendChild(el('span', 'mini-v', value.toFixed(3)));
  return row;
}

// ---- Branches -----------------------------------------------------------
// One row per intuition branch, computed from the reduced tree rather than read
// from a report: the tree is what the page is showing, and a summary that came
// from a second source could disagree with it.

function branchesSignature(view) {
  const parts = [view.nodes.size, num(view.lastSeq, -1), str(view.rootId), str(state.selected)];
  for (const node of view.nodes.values()) {
    parts.push(node.node_id, node.evaluated === true ? 1 : 0, node.gate_passed === true ? 1 : 0,
      nodeQ(node) === null ? '' : nodeQ(node).toFixed(6), node.terminal === true ? 1 : 0);
  }
  return parts.join('~');
}

function renderBranches(view) {
  const pane = refs.paneBranches;
  const index = buildChildIndex(view.nodes);
  const root = view.nodes.get(str(view.rootId));
  let branchIds = [];
  if (root) {
    branchIds = (index.get(root.node_id) || []).slice();
    const named = branchIds.filter((id) => {
      const node = view.nodes.get(id);
      return node && (intuitionIdOfNode(view, id) || edgeKindOf(id, node) === 'intuition_root');
    });
    if (named.length) branchIds = named;
  }
  // Counted before the signature guard so a pane that has nothing new to draw
  // still answers with the line the header should show.
  const summary = !root ? 'no tree'
    : !branchIds.length ? 'no branches'
      : `${branchIds.length} branch${branchIds.length === 1 ? '' : 'es'}`;
  if (!pane) return summary;
  const signature = branchesSignature(view);
  if (pane.dataset.signature === signature) return summary;
  pane.dataset.signature = signature;
  pane.replaceChildren();

  const intuitions = intuitionDrafts(view);
  if (!root) {
    pane.appendChild(el('p', 'empty', 'No tree is loaded yet.'));
    return summary;
  }
  if (!branchIds.length) {
    pane.appendChild(el('p', 'empty', root.node_id === view.rootId && view.nodes.size === 1
      ? 'The run has not opened a branch yet. Every branch starts as a child of the root.'
      : 'No branch root could be identified in this tree.'));
    return summary;
  }

  const rows = branchIds.map((id) => branchSummary(view, id, index, intuitions));
  // A branch with a live leaf is open, but "expanding" is a promise only a
  // running search can keep.  Once the stream has its end event -- or the
  // status has settled on finished/stopped -- the same leaves are "closed":
  // still expandable in principle, and not being expanded in this run.
  const closed = Boolean(view.runEnd)
    || ['finished', 'stopped'].includes(str(state.status && state.status.state));
  rows.sort((a, b) => {
    const av = a.best ? a.best.q : null;
    const bv = b.best ? b.best.q : null;
    if (av === null && bv === null) return cmpNodeId(a.branchId, b.branchId);
    if (av === null) return 1;
    if (bv === null) return -1;
    if (bv !== av) return bv - av;
    return cmpNodeId(a.branchId, b.branchId);
  });

  const tableRows = rows.map((row, position) => {
    const cell = el('div', 'branch-cell');
    const title = el('div', 'branch-title-line');
    const dot = el('span', `branch-dot b${position % 8}`);
    dot.textContent = String(position + 1);
    title.appendChild(dot);
    title.appendChild(el('span', 'branch-title', row.title || `branch ${row.branchId}`));
    cell.appendChild(title);
    const tags = el('div', 'tag-row');
    for (const tag of arr(row.draft && row.draft.mechanism_tags)) {
      tags.appendChild(el('span', 'tag-chip', str(tag)));
    }
    if (tags.children.length) cell.appendChild(tags);

    return {
      cls: row.branchId === str(state.selected) ? 'is-selected' : '',
      cells: [
        { node: cell },
        { text: row.branchId },
        { text: String(row.nodes.length), numeric: true },
        { text: String(row.leaves.length), numeric: true },
        { text: row.best ? `${row.best.q.toFixed(4)} (${row.best.node.node_id})` : DASH, numeric: true },
        { text: `${row.passed} / ${row.evaluated}`, numeric: true },
        { text: row.credits === null ? DASH : fmtNumber(row.credits), numeric: true },
        { node: miniChip(row.terminal ? 'terminal' : closed ? 'closed' : 'expanding',
          row.terminal ? 'status-refused' : closed ? 'status-partial' : 'status-ok') },
      ],
    };
  });

  const body = el('div', 'branch-body');
  body.appendChild(tableScroll(domTable(
    [
      { label: 'branch' }, { label: 'root' }, { label: 'nodes', numeric: true },
      { label: 'leaves', numeric: true }, { label: 'best own_q', numeric: true },
      { label: 'gates', numeric: true }, { label: 'credits', numeric: true }, { label: 'status' },
    ],
    tableRows,
    'branch-table',
  )));
  body.appendChild(el('p', 'note',
    'Sorted by best own_q, branches without a reading last. Gates is gate passes over evaluations. Credits is the sum of what the engine charged the branch\u2019s nodes, and a dash means no node in the branch reported a charge.'));
  pane.appendChild(body);
  // A row selects the branch root, which is also what the tree's own click does.
  for (const tr of body.querySelectorAll('tbody tr')) {
    const id = tr.children[1] ? tr.children[1].textContent : '';
    if (!id) continue;
    tr.classList.add('is-clickable');
    tr.addEventListener('click', () => selectNode(id));
  }
  return summary;
}

function branchSummary(view, branchId, index, intuitions) {
  const seen = new Set();
  const stack = [branchId];
  const nodes = [];
  while (stack.length) {
    const id = stack.pop();
    if (seen.has(id)) continue;
    seen.add(id);
    const node = view.nodes.get(id);
    if (!node) continue;
    nodes.push(node);
    for (const childId of index.get(id) || []) stack.push(childId);
  }
  const leaves = nodes.filter((node) => !(index.get(node.node_id) || []).length);
  let best = null;
  for (const node of nodes) {
    const q = nodeQ(node);
    if (q === null) continue;
    if (!best || q > best.q) best = { q, node };
  }
  const evaluated = nodes.filter((node) => node.evaluated === true).length;
  const passed = nodes.filter((node) => node.gate_passed === true).length;
  const charges = nodes.map((node) => node.credits_charged).filter((value) => typeof value === 'number');
  const credits = charges.length ? charges.reduce((total, value) => total + value, 0) : null;
  const intuition = intuitionIdOfNode(view, branchId);
  const draft = intuition ? intuitions.get(intuition) : null;
  return {
    branchId,
    intuition,
    draft: draft || null,
    title: draft && str(draft.title) ? str(draft.title) : '',
    nodes,
    leaves,
    best,
    evaluated,
    passed,
    credits,
    terminal: leaves.length > 0 && leaves.every((leaf) => leaf.terminal === true),
  };
}

// ---- Coverage -----------------------------------------------------------
// The two cards the page already had.  They answer a different question from
// the transcript -- which factors the run has touched, and what it spent doing
// it -- so they keep their renderers and only change address.

function coverageSignature(view) {
  return [
    view.nodes.size,
    arr(view.creditSeries).length,
    state.events.length,
    state.view,
    num(view.lastSeq, -1),
  ].join('~');
}

function renderCoverage(view) {
  const factorBody = refs.factorCoverage;
  const creditBody = refs.creditFlow;
  const evaluations = arr(view.creditSeries).length;
  const summary = `${view.nodes.size} nodes \u00b7 ${evaluations} evaluation${evaluations === 1 ? '' : 's'}`;
  if (!factorBody || !creditBody) return summary;
  const signature = coverageSignature(view);
  if (factorBody.dataset.signature === signature && creditBody.dataset.signature === signature) return summary;
  factorBody.dataset.signature = signature;
  creditBody.dataset.signature = signature;
  renderFactorCoverage(view);
  renderCreditFlow(view);
  return summary;
}

// ---- coverage -----------------------------------------------------------

function barRow(name, ratio, valueText, extraClass, flag) {
  const row = el('div', `bar-row${extraClass ? ` ${extraClass}` : ''}`);
  const nameCell = el('div', 'bar-name');
  nameCell.appendChild(el('span', null, name));
  if (flag) nameCell.appendChild(el('span', 'flag', flag));
  row.appendChild(nameCell);
  const track = el('div', 'bar-track');
  track.style.position = 'relative';
  const fill = el('span', 'bar-fill offered');
  fill.style.width = `${clamp(ratio, 0, 1) * 100}%`;
  track.appendChild(fill);
  row.appendChild(track);
  row.appendChild(el('div', 'bar-value', valueText));
  return row;
}

function renderFactorCoverage(view) {
  const body = refs.factorCoverage;
  body.replaceChildren();
  const counts = new Map();
  for (const node of view.nodes.values()) {
    for (const name of new Set(factorsOf(view, node))) {
      counts.set(name, (counts.get(name) || 0) + 1);
    }
  }
  const rows = [...counts.entries()].sort((a, b) => (b[1] - a[1]) || cmpNodeId(a[0], b[0]));
  body.appendChild(el('p', 'note',
    `${rows.length} distinct factor${rows.length === 1 ? '' : 's'} carried by ${view.nodes.size} nodes.`));
  if (!rows.length) {
    body.appendChild(el('p', 'note', 'No node carries a factor yet.'));
    return;
  }
  const max = rows[0][1];
  for (const [name, count] of rows.slice(0, COVERAGE_ROWS)) {
    body.appendChild(barRow(name, count / max, String(count)));
  }
  if (rows.length > COVERAGE_ROWS) {
    body.appendChild(el('p', 'note', `+ ${rows.length - COVERAGE_ROWS} further factors below.`));
  }
}

// ---- credit flow --------------------------------------------------------

function renderCreditFlow(view) {
  const body = refs.creditFlow;
  body.replaceChildren();

  const legend = el('div', 'spark-legend');
  const credits = el('span');
  const creditsMark = el('span', 'swatch-line');
  creditsMark.style.background = '#6ea8fe';
  credits.appendChild(creditsMark);
  credits.appendChild(document.createTextNode('credits spent'));
  legend.appendChild(credits);
  const phi = el('span');
  const phiMark = el('span', 'swatch-line');
  phiMark.style.background = '#e0b25a';
  phi.appendChild(phiMark);
  phi.appendChild(document.createTextNode('phi'));
  legend.appendChild(phi);
  body.appendChild(legend);

  if (!view.hasJournal && !view.creditSeries.length) {
    body.appendChild(el('p', 'note',
      'This run has no event journal, so the credit flow cannot be drawn from it.'));
    return;
  }

  // The line shows the whole run; the playhead shows how far the scrubber has
  // replayed into it.
  const series = state.view === 'replay' && view.source === 'journal'
    ? replayEvents(state.events, state.events.length - 1, rootHint()).creditSeries
    : view.creditSeries;
  const prefix = view.creditSeries.length;

  const width = 360;
  const height = 118;
  const padLeft = 6;
  const padBottom = 14;
  const svg = svgEl('svg', {
    class: 'sparkline',
    viewBox: `0 0 ${width} ${height}`,
    preserveAspectRatio: 'none',
  });
  svg.appendChild(svgEl('line', {
    class: 'spark-axis', x1: 0, y1: height - padBottom, x2: width, y2: height - padBottom,
    'vector-effect': 'non-scaling-stroke',
  }));

  if (!series.length) {
    const empty = el('p', 'note', 'No evaluation has been charged yet.');
    body.appendChild(svg);
    body.appendChild(empty);
    return;
  }

  const maxCredits = Math.max(...series.map((point) => num(point.credits, 0)), 1);
  const plotHeight = height - padBottom - 6;
  const xAt = (index) => (series.length === 1
    ? width / 2
    : padLeft + (index / (series.length - 1)) * (width - padLeft * 2));

  const creditsPath = series.map((point, index) =>
    `${index ? 'L' : 'M'}${xAt(index).toFixed(2)},${(height - padBottom - (num(point.credits, 0) / maxCredits) * plotHeight).toFixed(2)}`).join(' ');
  svg.appendChild(svgEl('path', { class: 'spark-credits', d: creditsPath, 'vector-effect': 'non-scaling-stroke' }));

  const phiPoints = series
    .map((point, index) => (typeof point.phi === 'number' && Number.isFinite(point.phi)
      ? { index, value: clamp(point.phi, 0, 1) }
      : null))
    .filter(Boolean);
  if (phiPoints.length) {
    const phiPath = phiPoints.map((point, order) =>
      `${order ? 'L' : 'M'}${xAt(point.index).toFixed(2)},${(height - padBottom - point.value * plotHeight).toFixed(2)}`).join(' ');
    svg.appendChild(svgEl('path', { class: 'spark-phi', d: phiPath, 'vector-effect': 'non-scaling-stroke' }));
  }

  if (prefix < series.length) {
    const head = series[clamp(prefix - 1, 0, series.length - 1)];
    const playhead = svgEl('line', {
      class: 'spark-playhead',
      x1: xAt(clamp(prefix - 1, 0, series.length - 1)),
      x2: xAt(clamp(prefix - 1, 0, series.length - 1)),
      y1: 2,
      y2: height - padBottom,
      'vector-effect': 'non-scaling-stroke',
    });
    svg.appendChild(playhead);
    body.appendChild(svg);
    body.appendChild(el('p', 'note',
      `Playhead at evaluation ${prefix} of ${series.length} \u2014 ${num(head.credits, 0)} credits spent.`));
    return;
  }

  body.appendChild(svg);
  body.appendChild(el('p', 'note',
    `${series.length} evaluations, ${num(series[series.length - 1].credits, 0)} credits spent`
    + `${view.cacheHits ? ` (${view.cacheHits} served from cache, not charged)` : ''}.`));
}

// ---- the flow log -------------------------------------------------------
// One chronological list of everything the run did, in the order it did it.
//
// The list is the reader's path through a run: what was asked, what came back,
// what was refused, what was chosen, what it measured, and what the search did
// next.  The tree answers "which configurations exist"; this answers "what
// happened", which the tree cannot.
//
// Three things make it usable while a run is still going.
//
//   * A row that is already on screen keeps its element.  The list is
//     reconciled rather than rebuilt, so a text selection inside a row
//     survives the next poll and an open row stays open.
//   * The list follows the newest record only while the reader is already at
//     the bottom.  A reader who has scrolled up to read something is not
//     dragged back down by the next record.
//   * A record's detail is built the first time it is opened.  Six hundred
//     records with their evidence already in the document would cost more than
//     the page is worth; six hundred closed rows cost one line each.

// The records the log shows.  While the page replays, that is the prefix up
// to the cursor: a reader scrubbing back sees the run as it was, and what came
// after the cursor is gone rather than merely hidden.
function logEvents() {
  const upto = state.view === 'replay' ? state.replayIndex : state.events.length - 1;
  return state.events.slice(0, Math.max(upto, 0) + 1);
}

function logRowsFor(events) {
  const rows = [];
  for (const event of arr(events)) {
    if (!isObj(event)) continue;
    rows.push(ViewerLog.describe(event));
  }
  return rows;
}

// Whether the list is showing its newest record.  The page's own scroll is
// recognised by the position the page put the list at, so a page following a
// live run cannot mistake its own scroll for the reader's and switch the
// follow off.
function logAtBottom() {
  const scroll = refs.logScroll;
  if (!scroll) return true;
  return scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 32;
}

function scrollLogToEnd() {
  const scroll = refs.logScroll;
  if (!scroll) return;
  scroll.scrollTop = scroll.scrollHeight;
  state.logPlaced = scroll.scrollTop;
}

// The line that stands in for the list when there is nothing to read.  It
// lives inside the list box, so the pane keeps one shape whether or not a run
// is on screen.
function logMessage(text) {
  const box = refs.logScroll;
  if (!box) return;
  let node = refs.logMessage;
  if (!node) {
    node = el('p', 'empty', text);
    node.id = 'log-message';
    box.appendChild(node);
    refs.logMessage = node;
  }
  node.textContent = text;
  node.hidden = false;
  if (refs.logNone) refs.logNone.hidden = true;
}

function renderLog(view) {
  if (!refs.paneLog) return '';
  if (typeof ViewerLog === 'undefined') return '';
  const events = logEvents();
  const rows = logRowsFor(events);
  const shown = ViewerLog.filterRows(rows, state.logFilters);
  const counts = ViewerLog.summarize(rows);

  renderLogContext(events);
  renderLogBar(rows, counts);

  const list = refs.logRows;
  if (list) reconcileLogRows(list, shown);
  if (refs.logNone) refs.logNone.hidden = shown.length > 0;
  // The standing line steps aside the moment there is something to read, and
  // says what is true about the run when there is not.
  if (rows.length > 0) {
    if (refs.logMessage) refs.logMessage.hidden = true;
  } else {
    const loading = state.status === null;
    const text = loading
      ? 'Loading this run\u2019s record\u2026'
      : hasJournal()
        ? 'This run has no recorded events yet.'
        : 'This run has no journal, so there is no recorded flow to read.';
    if (!refs.logMessage || refs.logMessage.textContent !== text) logMessage(text);
  }

  if (state.logFollow) scrollLogToEnd();

  const parts = [plural(shown.length, 'record')];
  if (shown.length !== rows.length) parts.push('of ' + plural(rows.length, 'record'));
  if (counts.warnings) {
    parts.push(counts.warnings + (counts.warnings === 1 ? ' with a problem' : ' with problems'));
  }
  if (counts.errors) parts.push(counts.errors + ' failed');
  if (state.view === 'replay' && events.length) {
    const last = events[events.length - 1];
    parts.push('replay at seq ' + str(last.seq));
  }
  return parts.join(' \u00b7 ');
}

// What the reader needs before the first line: which run this is, what it may
// spend, over which window it is scored, and whether it has ended.  Read from
// the records themselves, so it is true at the replay cursor as well as at the
// end of the run.
function renderLogContext(events) {
  const box = refs.logContext;
  if (!box) return;
  const context = ViewerLog.context(events);
  const signature = JSON.stringify(context.fields);
  if (box.dataset.signature === signature) return;
  box.dataset.signature = signature;
  box.replaceChildren();
  if (!context.fields.length) {
    box.appendChild(el('p', 'note',
      'This run has no journal, so there is no recorded flow to read.'));
    return;
  }
  const head = el('div', 'log-context-head');
  head.appendChild(el('h2', 'log-context-title', 'This run'));
  head.appendChild(el('span', 'log-context-state', ViewerLog.lifecycle(events)));
  box.appendChild(head);
  box.appendChild(kvTable(context.fields));
}

// The four questions a reader asks of a long log: which stage, which voice,
// how serious, and which node.  Each is independent, and an empty answer asks
// nothing.
function renderLogBar(rows, counts) {
  const bar = refs.logBar;
  if (!bar) return;
  const agents = Object.keys(counts.agents).sort();
  const signature = agents.join(',');
  if (bar.dataset.signature !== signature) {
    bar.dataset.signature = signature;
    bar.replaceChildren();
    const filters = el('div', 'log-filters');
    filters.appendChild(logSelect('stage', 'stage',
      [['', 'every stage']].concat(ViewerLog.STAGES.map((stage) => [stage.key, stage.label]))));
    filters.appendChild(logSelect('agent', 'voice',
      [['', 'every voice']].concat(agents.map((agent) => [agent, agent]))));
    filters.appendChild(logSelect('severity', 'severity',
      [['', 'every severity']].concat(ViewerLog.SEVERITIES.map((one) => [one, one]))));
    filters.appendChild(logSearch());
    filters.appendChild(logClear());
    bar.appendChild(filters);
    const tools = el('div', 'log-tools');
    tools.appendChild(logFollowButton());
    const countsNode = el('span', 'log-counts');
    tools.appendChild(countsNode);
    state.logCounts = countsNode;
    bar.appendChild(tools);
  }
  // The controls keep their own values, so changing a filter does not rebuild
  // the bar and take the reader's focus with it.
  syncLogControls();
  if (state.logCounts) {
    state.logCounts.textContent = Object.keys(counts.stages).sort()
      .map((stage) => stage + ' ' + counts.stages[stage]).join(' \u00b7 ');
  }
  updateLogFollow();
}

function syncLogControls() {
  const controls = state.logControls || {};
  for (const name of ['stage', 'agent', 'severity']) {
    const control = controls[name];
    if (!control) continue;
    const wanted = str(state.logFilters[name]);
    if (control.value !== wanted) control.value = wanted;
  }
}

function logSelect(name, label, options) {
  const wrap = el('label', 'log-filter');
  wrap.appendChild(el('span', 'log-filter-label', label));
  const select = el('select', 'picker picker-small log-select');
  select.dataset.filter = name;
  for (const option of options) {
    const node = el('option', null, option[1]);
    node.value = option[0];
    select.appendChild(node);
  }
  select.value = str(state.logFilters[name]);
  select.addEventListener('change', () => {
    state.logFilters[name] = select.value;
    render();
  });
  wrap.appendChild(select);
  state.logControls[name] = select;
  return wrap;
}

function logSearch() {
  const wrap = el('label', 'log-filter');
  wrap.appendChild(el('span', 'log-filter-label', 'node'));
  const input = el('input', 'log-search');
  input.type = 'search';
  input.placeholder = 'node id';
  input.value = str(state.logFilters.node);
  input.addEventListener('input', () => {
    state.logFilters.node = input.value;
    render();
  });
  wrap.appendChild(input);
  state.logControls.node = input;
  return wrap;
}

function logClear() {
  const button = el('button', 'btn btn-small', 'clear');
  button.type = 'button';
  button.title = 'show every record again';
  button.addEventListener('click', () => {
    state.logFilters = { stage: '', agent: '', severity: '', node: '' };
    if (state.logControls && state.logControls.node) state.logControls.node.value = '';
    render();
  });
  return button;
}

function logFollowButton() {
  const button = el('button', 'btn btn-small log-follow', 'follow');
  button.type = 'button';
  button.addEventListener('click', () => {
    state.logFollow = !state.logFollow;
    if (state.logFollow) scrollLogToEnd();
    updateLogFollow();
    render();
  });
  state.logControls.follow = button;
  return button;
}

function updateLogFollow() {
  const button = state.logControls && state.logControls.follow;
  if (!button) return;
  button.textContent = state.logFollow ? 'following' : 'follow';
  button.classList.toggle('is-active', state.logFollow);
  button.title = state.logFollow
    ? 'the list stays at the newest record'
    : 'the list stays where you left it; press to follow the run again';
}

// The rows already on screen are reused rather than rebuilt.  That is what
// keeps a text selection inside a row alive across a poll, and what keeps an
// open row open.
function reconcileLogRows(list, rows) {
  const wanted = new Set();
  for (const row of rows) wanted.add(row.key);
  for (const [key, entry] of state.logRows) {
    if (wanted.has(key)) continue;
    if (entry.element.parentNode) entry.element.parentNode.removeChild(entry.element);
    state.logRows.delete(key);
  }
  let previous = null;
  for (const row of rows) {
    let entry = state.logRows.get(row.key);
    if (!entry) {
      entry = { element: logRow(row) };
      state.logRows.set(row.key, entry);
    }
    const element = entry.element;
    const expected = previous ? previous.nextSibling : list.firstChild;
    if (expected !== element) list.insertBefore(element, expected);
    previous = element;
  }
}

function logRow(row) {
  const details = el('details', 'log-entry');
  details.dataset.key = row.key;
  details.dataset.stage = row.stage;
  details.dataset.severity = row.severity;
  const head = el('summary', 'log-head');
  head.appendChild(el('span', 'log-seq', row.seq === null ? DASH : String(row.seq)));
  head.appendChild(el('span', 'log-time', clockText(row.t)));
  head.appendChild(el('span', 'log-stage', row.stageLabel));
  head.appendChild(el('span', 'log-kind', row.kind));
  if (row.nodeId) head.appendChild(el('span', 'log-node', row.nodeId));
  const line = el('span', 'log-line');
  line.appendChild(el('span', 'log-title', row.title));
  if (row.summary) line.appendChild(el('span', 'log-summary', row.summary));
  head.appendChild(line);
  details.appendChild(head);

  // The evidence is built the first time the row is opened.  A closed row
  // costs one line, and a run writes several hundred of them.
  let built = false;
  details.addEventListener('toggle', () => {
    state.logOpen.set(row.key, details.open);
    if (!details.open || built) return;
    built = true;
    details.appendChild(logBody(row));
  });
  if (state.logOpen.get(row.key) === true) {
    details.open = true;
    built = true;
    details.appendChild(logBody(row));
  }
  return details;
}

function logBody(row) {
  const body = el('div', 'log-body');
  if (row.facts.length) body.appendChild(kvTable(row.facts));
  for (const group of arr(row.groups)) {
    const block = el('div', 'log-group');
    block.appendChild(el('h3', 'log-group-title', group.title));
    if (group.pairs) {
      block.appendChild(kvTable(group.pairs));
    } else {
      const list = el('ul', 'log-list');
      for (const item of arr(group.items)) list.appendChild(el('li', null, item));
      block.appendChild(list);
    }
    body.appendChild(block);
  }
  if (row.table) body.appendChild(logTable(row.table));
  if (row.nodeId) {
    const button = el('button', 'btn btn-small', 'Show ' + row.nodeId + ' in the tree');
    button.type = 'button';
    button.addEventListener('click', () => selectNode(row.nodeId));
    body.appendChild(button);
  }
  // The record as it was written, for anything this page had no reading for.
  const raw = el('details', 'log-raw');
  raw.appendChild(el('summary', 'log-raw-head', 'the record as written'));
  let text = '';
  try {
    text = JSON.stringify(row.raw, null, 2);
  } catch (_error) {
    text = String(row.raw);
  }
  raw.appendChild(el('pre', 'log-raw-body', text === undefined ? '(empty)' : text));
  body.appendChild(raw);
  return body;
}

function logTable(table) {
  const columns = arr(table.columns).filter((column) => {
    if (!column.onlyWhenPresent) return true;
    return arr(table.rows).some((row) => row[column.key] !== null && row[column.key] !== undefined);
  });
  const rows = arr(table.rows).map((row) => ({
    cls: row.chosen ? 'is-chosen' : null,
    cells: columns.map((column) => ({ numeric: !!column.numeric, text: logCell(row, column) })),
  }));
  return tableScroll(dataTable(columns, rows));
}

function logCell(row, column) {
  const value = row[column.key];
  if (column.key === 'label') {
    const text = str(value);
    if (!text) return DASH;
    return row.chosen ? '\u25b8 ' + text : text;
  }
  if (column.format === 'q4') return fmtQ(value);
  if (column.format === 'whole') {
    return typeof value === 'number' && Number.isFinite(value) ? String(Math.round(value)) : DASH;
  }
  if (column.format === 'yesno') {
    if (value === true) return 'yes';
    if (value === false) return 'no';
    return DASH;
  }
  const text = str(value);
  return text === '' ? DASH : text;
}

// ---- replay controls ----------------------------------------------------

function syncReplayAvailability(enabled) {
  refs.modeReplay.disabled = !enabled;
  refs.playBtn.disabled = !enabled || !state.events.length;
  refs.speedSelect.disabled = !enabled;
  refs.scrubber.disabled = !enabled;
  // The journal message describes a run that was selected and found to have no
  // journal.  With nothing selected it would be a lie, so the line stays hidden
  // until there is a run to be talking about.
  refs.replayReason.hidden = enabled || !state.runId;
  if (enabled || !state.runId) {
    if (enabled) refs.replayReason.textContent = '';
    return;
  }
  refs.replayReason.textContent =
    'This run predates the event journal, so it has no recorded decision history \u2014 the tree shown here is the sidecar alone.';
  refs.scrubReadout.textContent = 'no journal';
}

function renderReplayControls() {
  const enabled = hasJournal();
  const count = state.events.length;
  refs.scrubber.max = String(Math.max(count - 1, 0));
  if (enabled) {
    const index = state.view === 'replay' ? state.replayIndex : count - 1;
    const clamped = clamp(index, 0, Math.max(count - 1, 0));
    if (document.activeElement !== refs.scrubber) refs.scrubber.value = String(clamped);
    refs.scrubReadout.textContent = count
      ? `event ${clamped + 1} / ${count} \u00b7 seq ${num(state.events[clamped] && state.events[clamped].seq, 0)}`
      : 'no events yet';
  }
  syncReplayAvailability(enabled);
  refs.modeLive.classList.toggle('is-active', state.view !== 'replay');
  refs.modeReplay.classList.toggle('is-active', state.view === 'replay');
}

function setMode(mode) {
  if (mode === 'replay' && !hasJournal()) return;
  if (mode === 'replay' && !state.events.length) return;
  stopPlayback();
  state.view = mode;
  state.replayIndex = mode === 'replay' ? state.events.length - 1 : state.events.length - 1;
  render();
}

function setReplayIndex(index) {
  const target = clamp(Math.round(num(index, 0)), 0, Math.max(state.events.length - 1, 0));
  state.replayIndex = target;
  refs.scrubber.value = String(target);
  render();
}

function startPlayback() {
  if (!hasJournal() || !state.events.length) return;
  if (state.view !== 'replay') state.view = 'replay';
  if (state.replayIndex >= state.events.length - 1) state.replayIndex = 0;
  state.playing = true;
  refs.playBtn.textContent = 'Pause';
  playTick();
}

function playTick() {
  if (!state.playing) return;
  const step = Math.max(1, Math.round(num(refs.speedSelect.value, 5)));
  const last = state.events.length - 1;
  const next = Math.min(last, state.replayIndex + step);
  setReplayIndex(next);
  if (next >= last) {
    stopPlayback();
    return;
  }
  state.playTimer = setTimeout(playTick, 260);
}

function stopPlayback() {
  state.playing = false;
  clearTimeout(state.playTimer);
  state.playTimer = null;
  refs.playBtn.textContent = 'Play';
}

// ---- run control ---------------------------------------------------------
// Pause, resume and stop are a request to the search, not a change to this page.
// The page sends one word; the search reads it at its next iteration boundary,
// and the next poll reports what actually happened.  Nothing here assumes the
// request took effect, so a search that dies mid-request leaves the header
// saying so rather than saying what was asked for.
//
// Stop is deliberately not confirmed.  It cannot be taken back from a page, and a
// dialog asking permission to end a run someone deliberately clicked Stop on is
// a speed bump on the one control that has to work under time pressure.

async function sendControl(verb) {
  if (!state.runId) {
    showError('control: no run selected');
    return;
  }
  try {
    const response = await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ run: state.runId, state: verb }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      showError(`control: ${str(payload.error, `the server refused ${verb}`)}`);
      return;
    }
    clearError();
    if (verb === 'stop') refs.ctlStop.disabled = true;
    await poll();
  } catch (error) {
    showError(describeError(`control ${verb}`, error));
  }
}

// Which buttons make sense depends on what the run is doing, not on what was
// last clicked.  A finished run offers nothing; a held one offers resume and
// stop; a live one offers pause and stop.  Stop stays available while paused
// because waiting out a pause by stopping it again is the obvious thing to do
// and having to resume first would be a trap.
function renderControls() {
  const status = state.status || {};
  const live = str(status.state, 'idle');
  const control = str(status.control, 'running');
  const selected = Boolean(state.runId);
  const paused = control === 'paused';
  const over = live === 'finished' || live === 'stopped' || live === 'idle';
  refs.ctlPause.disabled = !selected || over || paused;
  refs.ctlResume.disabled = !selected || over || !paused;
  refs.ctlStop.disabled = !selected || over;
  const note = paused ? 'search is held — resume or stop'
    : over ? 'this run has ended'
      : 'applies at the search\'s next iteration boundary';
  refs.ctlPause.title = note;
  refs.ctlResume.title = note;
  refs.ctlStop.title = over ? note : 'end the run now and write the tree to disk';
}

function wireControls() {
  refs.runPicker.addEventListener('change', () => {
    const value = refs.runPicker.value;
    if (value && value !== state.runId) selectRun(value);
  });

  // The four readings share one panel; the tab is the only control, and the
  // choice lives in `state.tab` so a poll cannot lose it.
  for (const button of document.querySelectorAll('.tab')) {
    button.addEventListener('click', () => setTab(button.dataset.tab));
  }

  // Fit is also how the frame comes back once the operator has taken it: the
  // button says "frame the tree again", which is a statement that the frame
  // belongs to the page rather than to them until the next pan or zoom.
  refs.fitBtn.addEventListener('click', () => {
    state.userAdjusted = false;
    maybeFit(true);
  });

  refs.ctlPause.addEventListener('click', () => sendControl('paused'));
  refs.ctlResume.addEventListener('click', () => sendControl('running'));
  refs.ctlStop.addEventListener('click', () => sendControl('stop'));

  refs.modeLive.addEventListener('click', () => setMode('live'));
  refs.modeReplay.addEventListener('click', () => setMode('replay'));

  refs.playBtn.addEventListener('click', () => {
    if (state.playing) stopPlayback();
    else startPlayback();
  });

  refs.scrubber.addEventListener('input', () => {
    stopPlayback();
    if (state.view !== 'replay') state.view = 'replay';
    setReplayIndex(parseInt(refs.scrubber.value, 10) || 0);
  });

  refs.speedSelect.addEventListener('change', () => {
    if (state.playing) {
      clearTimeout(state.playTimer);
      playTick();
    }
  });

  refs.statusBadge.addEventListener('click', () => rearmWatch());

  // Half of what a fit is computed from is the canvas box, so a resize refits even
  // though the tree did not change.  A frame the operator set is left alone.
  window.addEventListener('resize', () => {
    render();
    maybeFit(true);
  });

  wireCanvas();

  // The same containment for the nested scrollers below the stage.  The tree
  // needs no entry: its handler already prevents the default on every wheel event,
  // because there the wheel means zoom rather than scroll.
  containWheel(refs.detailPanel);
  containWheel(refs.talkScroll);
  containWheel(refs.paneDecisions);
  containWheel(refs.paneBranches);
  containWheel(refs.paneCoverage);
  for (const card of document.querySelectorAll('.card-body')) containWheel(card);

  // The log follows the newest record only while the reader is at the bottom
  // of it.  The page's own scroll is recognised by the position the page put
  // the list at, so a page following a live run cannot mistake its own scroll
  // for the reader's and switch the follow off.
  if (refs.logScroll) {
    refs.logScroll.addEventListener('scroll', () => {
      if (!refs.logScroll) return;
      if (refs.logScroll.scrollTop === state.logPlaced) return;
      state.logFollow = logAtBottom();
      updateLogFollow();
    });
  }
}

// ---- boot ---------------------------------------------------------------

async function boot() {
  const runs = await loadRuns();
  clearError();
  if (!runs.length) {
    // A reachable server with nothing in it is a real, different answer from an
    // unreachable one, and it should not be retried into silence.
    showError('The search server is up but reported no runs.');
    render();
    return;
  }
  // /api/runs is newest-first, so the head of the list is the run to open.
  await selectRun(str(runs[0].id));
}

// The page is usually opened before, or alongside, the search it is meant to
// watch.  Retrying first contact on a timer means an operator who starts the
// server does not also have to reload the tab.
function scheduleReconnect() {
  clearTimeout(state.retryTimer);
  state.retryTimer = setTimeout(async () => {
    try {
      await boot();
    } catch (error) {
      showError(describeError('runs', error));
      scheduleReconnect();
    }
  }, 2500);
}

async function init() {
  bindRefs();
  wireControls();
  syncReplayAvailability(false);
  renderDisconnected();
  try {
    await boot();
  } catch (error) {
    showError(describeError('runs', error));
    renderDisconnected();
    scheduleReconnect();
  }
}

init();
