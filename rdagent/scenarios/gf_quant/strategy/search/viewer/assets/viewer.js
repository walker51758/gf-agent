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

// An action offered this many times and never taken is a defect signature: the
// search keeps paying for a menu it never picks from.  Two is too few to mean
// anything -- a node with two factor slots left has simply not found its third
// factor yet -- so the bar sits above the noise.
const NEVER_TAKEN_THRESHOLD = 3;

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
};

const refs = {};

function bindRefs() {
  const ids = [
    'run-picker', 'status-badge', 'run-id', 'stat-credits', 'stat-phi', 'stat-phi-fill',
    'stat-nodes', 'stat-evals', 'stat-cache', 'stat-window', 'stat-universe', 'stat-seed',
    'stat-last-event', 'error-strip', 'mode-live', 'mode-replay', 'play-btn', 'speed-select',
    'scrubber', 'scrub-readout', 'replay-reason', 'fit-btn', 'tree-svg', 'canvas-wrap',
    'node-tip', 'detail-panel', 'factor-coverage', 'action-coverage', 'credit-flow',
    'ctl-pause', 'ctl-resume', 'ctl-stop',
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
    option.textContent = `${str(run.label, str(run.id))} \u2014 ${nodes} nodes \u2014 ${run.has_journal === true ? 'journal' : 'no journal'}`;
    picker.appendChild(option);
  }
  if (previous) picker.value = previous;
}

async function selectRun(runId) {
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
  // A new run is a new reading position, and the panel's record of what it shows
  // names a node of the old run.  Clearing it is what lets the first panel of the
  // new run be built rather than suppressed as a match.
  delete refs.detailPanel.dataset.panelSignature;
  delete refs.detailPanel.dataset.panelNode;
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
  try {
    const payload = await apiGet(`/api/events?run=${encodeURIComponent(state.runId)}&since=${state.lastSeq}`);
    if (isObj(payload)) {
      const incoming = arr(payload.events).filter(isObj);
      for (const event of incoming) {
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
  const card = ViewerPolicy.cardFor(node && node.node_id, state.cards);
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
  const creditSeries = [];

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

  ensureNode(nodes, rootId, 0);

  const limit = Math.min(upto, events.length - 1);
  for (let index = 0; index <= limit; index += 1) {
    const event = events[index];
    if (!isObj(event)) continue;
    const seq = num(event.seq, index);
    lastSeq = seq;

    switch (str(event.event)) {
      case 'run_start': {
        runStart = event;
        if (str(event.root_id)) rootId = str(event.root_id);
        ensureNode(nodes, rootId, 0);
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
        expandByNode.set(node.node_id, event);
        lastExpandedId = node.node_id;
        break;
      }
      case 'evaluate': {
        const node = ensureNode(nodes, str(event.node_id), 0);
        if (!node) break;
        const valid = event.valid_q === undefined ? true : event.valid_q === true;
        node.evaluated = true;
        node.gate_passed = event.gate_passed === undefined ? valid : event.gate_passed === true;
        node.gate_failures = arr(event.gate_failures).map((value) => str(value));
        const q = typeof event.q === 'number' && Number.isFinite(event.q) ? event.q : null;
        node.q_value = valid ? q : null;
        if (typeof event.own_q === 'number' && Number.isFinite(event.own_q)) node.own_q = event.own_q;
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
        break;
      }
      case 'backprop': {
        // Post-state snapshots.  They are assigned, never re-derived: the engine
        // folds every valid Q along the path, and re-deriving that here would
        // only reproduce an approximation of a number we were handed exactly.
        for (const entry of arr(event.visited).filter(isObj)) {
          const node = ensureNode(nodes, str(entry.node_id), 0);
          if (!node) continue;
          node.visits = num(entry.visits, node.visits);
          const q = entry.q_value;
          if (typeof q === 'number' && Number.isFinite(q)) node.q_value = q;
        }
        break;
      }
      case 'skip': {
        const node = nodes.get(str(event.node_id));
        if (node) node.skip_reason = str(event.reason);
        break;
      }
      case 'state': {
        if (str(event.state) === 'stopped') stopReason = 'stopped by the operator';
        break;
      }
      case 'run_end': {
        runEnd = event;
        break;
      }
      default:
        break;
    }
  }

  return {
    source: 'journal',
    nodes,
    rootId,
    expandByNode,
    selectByChild,
    creditSeries,
    creditsSpent,
    evaluations,
    cacheHits,
    lastPhi,
    lastExpandedId,
    lastSeq,
    runStart,
    runEnd,
    stopReason,
    hasJournal: true,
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
function enrichFromSidecar(view, sidecarNodes) {
  if (!sidecarNodes || !sidecarNodes.size) return;
  for (const [id, node] of view.nodes) {
    const ref = sidecarNodes.get(id);
    if (!ref) continue;
    for (const key of ['signal', 'gating', 'composition', 'metrics', 'config_hash', 'skip_reason']) {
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
    if (node.q_sum === null || node.q_sum === undefined) node.q_sum = ref.q_sum;
    if (node.q_valid === null || node.q_valid === undefined) node.q_valid = ref.q_valid;
    if (node.edge_label === null || node.edge_label === undefined) node.edge_label = ref.edge_label;
    if (!node.detail) node.detail = ref.detail;
    if (!node.cached && ref.cached) node.cached = ref.cached;
    if (!node.gate_failures.length && ref.gate_failures.length) node.gate_failures = ref.gate_failures.slice();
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
  const why = offline ? 'not connected' : 'no run selected';
  refs.factorCoverage.replaceChildren(el('p', 'empty', why));
  refs.actionCoverage.replaceChildren(el('p', 'empty', why));
  refs.creditFlow.replaceChildren(el('p', 'empty', why));
  if (offline) {
    // An empty dropdown reads as a broken control; a line of text reads as an
    // answer.  The picker is repopulated as soon as the server answers.
    renderRunPicker();
    refs.statusBadge.dataset.state = 'offline';
    refs.statusBadge.textContent = 'offline';
    refs.runId.textContent = DASH;
    for (const ref of [refs.statCredits, refs.statPhi, refs.statNodes, refs.statEvals,
      refs.statCache, refs.statWindow, refs.statUniverse, refs.statSeed, refs.statLastEvent]) {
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
  renderFactorCoverage(view);
  renderActionCoverage(view);
  renderCreditFlow(view);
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

  const total = num(has(live.total, start.total_credits), 0);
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

function clockText(t) {
  const seconds = num(t, NaN);
  if (!Number.isFinite(seconds)) return DASH;
  const date = new Date(seconds * 1000);
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function renderHeader(view) {
  const status = state.status;
  const liveState = str(status && status.state, 'idle');
  refs.statusBadge.dataset.state = liveState;
  refs.statusBadge.textContent = liveState;
  refs.statusBadge.title = liveState === 'stopped' ? 'click to resume watching this run' : '';
  refs.statusBadge.style.cursor = liveState === 'stopped' ? 'pointer' : 'default';
  renderControls();

  refs.runId.textContent = str(
    state.sidecar && state.sidecar.run_id,
    str(view.runStart && view.runStart.run_id, str(state.runId, DASH)),
  );

  const ledger = ledgerFor(view);
  refs.statCredits.textContent = ledger.total > 0 ? `${ledger.spent} / ${ledger.total}` : `${ledger.spent}`;
  refs.statPhi.textContent = fmt2(ledger.phi);
  refs.statPhiFill.style.width = `${clamp(ledger.phi, 0, 1) * 100}%`;
  refs.statNodes.textContent = String(view.nodes.size);
  refs.statEvals.textContent = Number.isFinite(ledger.evaluations) ? String(ledger.evaluations) : DASH;
  refs.statCache.textContent = Number.isFinite(ledger.cacheHits) ? String(ledger.cacheHits) : DASH;

  const start = isObj(view.runStart) ? view.runStart : {};
  const from = str(start.evaluation_start);
  const to = str(start.evaluation_end);
  refs.statWindow.textContent = from || to ? `${from || '?'} ${ARROW} ${to || '?'}` : DASH;
  refs.statUniverse.textContent = str(start.universe, DASH);
  refs.statSeed.textContent = start.seed === undefined ? DASH : str(start.seed);
  refs.statLastEvent.textContent = clockText(status && status.last_event_t);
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
      const path = svgEl('path', {
        class: `edge${onPath ? ' is-descent' : ''}${isSelected ? ' is-selected' : ''}`,
        d: `M${x0},${parent.y} C${mid},${parent.y} ${mid},${child.y} ${x1},${child.y}`,
      });
      const title = svgEl('title');
      title.textContent = node.detail
        ? `${node.edge_label || DASH}\n${node.detail}`
        : str(node.edge_label, DASH);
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
  render();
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
  const card = ViewerPolicy.cardFor(node.node_id, state.cards);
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

// How much of a factor's hypothesis the table cell carries.  The whole sentence
// goes on the cell's title attribute; see ``cardFactors``.
const HYPOTHESIS_MAX = 48;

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

function cardFactors(card) {
  const factors = arr(card.factors);
  if (!factors.length) return section('factors', el('p', 'note', 'no factors carried'));
  const columns = [
    { label: 'factor' },
    { label: 'expression' },
    { label: 'hypothesis' },
    { label: 'data ready' },
    { label: 'rank ic', numeric: true },
    { label: 'rank icir', numeric: true },
    { label: 'coverage', numeric: true },
    { label: 'turnover', numeric: true },
    { label: 'factor gate' },
  ];
  const rows = factors.map((factor) => {
    const failures = arr(factor.gate_failures);
    const gate = factor.gate_status
      ? `${str(factor.gate_status)}${failures.length ? ` (${failures.join(', ')})` : ''}`
      : DASH;
    // The hypothesis is a sentence, not a label, and it shares the table with
    // seven other columns.  The cell carries as much as fits and the whole
    // sentence rides on its title, so the reading is shortened and never dropped.
    const hypothesis = str(factor.hypothesis).trim();
    return {
      cells: [
        { text: str(factor.name) },
        { text: factor.expression ? str(factor.expression) : DASH },
        { text: hypothesis ? truncate(hypothesis, HYPOTHESIS_MAX) : DASH,
          title: hypothesis || null },
        { text: readyText(factor.data_ready) },
        { text: fmtQ(factor.rank_ic) },
        { text: fmtQ(factor.rank_icir) },
        { text: fmtQ(factor.coverage) },
        { text: fmtQ(factor.turnover) },
        { text: gate },
      ],
    };
  });
  const body = el('div');
  body.appendChild(dataTable(columns, rows));
  body.appendChild(el('p', 'note',
    'Data ready is whether the factor\u2019s inputs could be assembled (yes / no), and it is a separate column from Rank IC on purpose: a factor can be ready and worthless. The gate column is the factor gate\u2019s verdict. The search admits a factor on data availability and never screens on it; the gate on the node itself is the strategy gate.'));
  return section(`factors (${factors.length})`, body);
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
  const rows = [];
  for (const action of offered) {
    const label = str(action.label);
    const isTaken = label === taken;
    rows.push({
      cls: isTaken ? 'is-winner' : 'is-not-taken',
      cells: [
        { text: isTaken ? `${label} \u2605` : label, title: str(action.detail) },
        { text: str(action.kind), title: str(action.detail) },
        { text: isTaken ? 'taken' : 'not taken' },
        { text: fmtQ(action.prior), numeric: true },
      ],
    });
  }
  if (taken && !offered.some((action) => str(action.label) === taken)) {
    rows.push({
      cls: 'is-winner',
      cells: [
        { text: `${taken} \u2605` },
        { text: str(isObj(event.taken) ? event.taken.kind : '') },
        { text: 'taken' },
        { text: fmtQ(isObj(event.taken) ? event.taken.prior : null), numeric: true },
      ],
    });
  }
  body.appendChild(dataTable(
    [{ label: 'action' }, { label: 'kind' }, { label: '' }, { label: 'prior', numeric: true }],
    rows,
  ));
  if (event.offered_truncated === true) {
    body.appendChild(el('p', 'note', 'The journal recorded only the first of the actions offered here.'));
  }
  const untaken = offered.filter((action) => str(action.label) !== taken).length;
  body.appendChild(el('p', 'note',
    `${offered.length} offered, ${taken ? 1 : 0} taken, ${untaken} left on the table.`));
  return section('offered actions', body);
}

// The most recent select event this node appeared in, with every sibling that
// was scored alongside it.  own q, the normalised q and the prior-scaled bonus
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
  const rows = candidates.map((candidate) => {
    const label = str(candidate.label, str(candidate.child_id));
    const isWinner = !!chosen && label === chosen;
    return {
      cls: isWinner ? 'is-winner' : 'is-not-taken',
      cells: [
        { text: isWinner ? `${truncate(label, 26)} \u2605` : truncate(label, 26), title: label },
        { text: fmtQ(candidate.own_q), numeric: true },
        { text: fmtQ(candidate.q_norm), numeric: true },
        { text: fmtQ(candidate.prior), numeric: true },
        { text: fmtQ(candidate.bonus), numeric: true },
        { text: fmtQ(candidate.score), numeric: true },
      ],
    };
  });
  body.appendChild(dataTable(
    [
      { label: 'action' },
      { label: 'own q', numeric: true },
      { label: 'q norm', numeric: true },
      { label: 'prior', numeric: true },
      { label: 'bonus', numeric: true },
      { label: 'score', numeric: true },
    ],
    rows,
  ));
  return section('selection score breakdown', body);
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

function actionCoverageRows(view) {
  const stats = new Map();
  const touch = (label) => {
    if (!label) return null;
    let entry = stats.get(label);
    if (!entry) {
      entry = { label, offered: 0, taken: 0 };
      stats.set(label, entry);
    }
    return entry;
  };
  for (const event of view.expandByNode.values()) {
    for (const action of arr(event.offered).filter(isObj)) {
      const entry = touch(str(action.label));
      if (entry) entry.offered += 1;
    }
    const taken = isObj(event.taken) ? str(event.taken.label) : str(event.chosen_label);
    const entry = touch(taken);
    if (entry) entry.taken += 1;
  }
  return [...stats.values()].sort((a, b) => (b.offered - a.offered) || cmpNodeId(a.label, b.label));
}

function renderActionCoverage(view) {
  const body = refs.actionCoverage;
  body.replaceChildren();
  if (!view.hasJournal) {
    body.appendChild(el('p', 'note',
      'This run has no event journal, so the actions offered and taken were never recorded.'));
    return;
  }
  const rows = actionCoverageRows(view);
  if (!rows.length) {
    body.appendChild(el('p', 'note', 'No action has been offered yet.'));
    return;
  }
  const defects = rows.filter((row) => row.taken === 0 && row.offered >= NEVER_TAKEN_THRESHOLD);
  body.appendChild(el('p', 'note',
    `${rows.length} distinct actions \u2014 ${defects.length} offered repeatedly and never taken.`));
  const max = Math.max(...rows.map((row) => row.offered), 1);
  for (const row of rows.slice(0, COVERAGE_ROWS)) {
    const entry = barRow(
      row.label,
      row.offered / max,
      `${row.offered} offered \u00b7 ${row.taken} taken`,
      row.taken === 0 ? 'is-defect' : '',
      row.taken === 0 && row.offered >= NEVER_TAKEN_THRESHOLD ? 'never taken' : '',
    );
    if (row.taken > 0) {
      const track = entry.children[1];
      const takenFill = el('span', 'bar-fill taken');
      takenFill.style.position = 'absolute';
      takenFill.style.left = '0';
      takenFill.style.top = '0';
      takenFill.style.height = '100%';
      takenFill.style.width = `${clamp(row.taken / max, 0, 1) * 100}%`;
      track.appendChild(takenFill);
    }
    body.appendChild(entry);
  }
  if (rows.length > COVERAGE_ROWS) {
    body.appendChild(el('p', 'note', `+ ${rows.length - COVERAGE_ROWS} further actions below.`));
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

  // The same containment for the two nested scrollers below the stage.  The tree
  // needs no entry: its handler already prevents the default on every wheel event,
  // because there the wheel means zoom rather than scroll.
  containWheel(refs.detailPanel);
  for (const card of document.querySelectorAll('.card-body')) containWheel(card);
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
