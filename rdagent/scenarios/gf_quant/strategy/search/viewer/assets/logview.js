// The event journal read as a log of the search's iteration flow.
//
// Everything in this file is arithmetic over the events: which stage a record
// belongs to, how serious it is, what it says, and which numbers it carries.
// None of it touches the document, so a test can run it under node against a
// real journal and check the reading without opening a browser.
//
// The journal is the only complete record of a run.  The tree says which
// configurations existed; the journal says what was asked, what was offered,
// what was refused, what was measured, and what the search did next.  A reader
// watching a run wants all of that in one order, so the log is built from the
// event stream rather than from the tree.
//
// Two rules hold everywhere here.  A field the record does not carry is drawn
// as a dash, never as a zero, because a zero reads as a measurement.  And a
// record this file has no reading for is still shown: an unrecognised event
// becomes a row that says what it was, so a journal written by a newer engine
// degrades into "one thing the page does not know yet" rather than into a
// silently shorter log.
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  } else {
    root.ViewerLog = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DASH = '\u2014';
  const ARROW = '\u2192';

  const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
  const arr = (v) => (Array.isArray(v) ? v : []);
  const str = (v, fallback) => {
    if (v === null || v === undefined) return fallback === undefined ? '' : fallback;
    return typeof v === 'string' ? v : String(v);
  };
  const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

  // ---- units -------------------------------------------------------------
  // One number, one spelling.  A Q is four decimals everywhere it appears.  A
  // ratio the walk computed -- a normalised score, a bonus, the margin between
  // the best two candidates -- is four as well, because it is the same kind of
  // quantity, and two roundings in two columns make them hard to compare.  Phi
  // and confidence are two decimals: they are read as a share of a budget and a
  // degree of belief rather than as scores.
  function q4(value) {
    const n = num(value);
    return n === null ? DASH : n.toFixed(4);
  }

  function f2(value) {
    const n = num(value);
    return n === null ? DASH : n.toFixed(2);
  }

  function whole(value) {
    const n = num(value);
    return n === null ? DASH : String(Math.round(n));
  }

  function yesNo(value) {
    if (value === true) return 'yes';
    if (value === false) return 'no';
    return DASH;
  }

  function windowText(start, end) {
    const from = str(start);
    const to = str(end);
    if (!from && !to) return '';
    return from + ' ' + ARROW + ' ' + (to || '?');
  }

  function joinParts(parts) {
    return arr(parts).filter((part) => part !== null && part !== undefined && part !== '')
      .map((part) => String(part)).join(' \u00b7 ');
  }

  // ---- the stages --------------------------------------------------------
  // A reader watching a run asks five questions in this order: is the run
  // alive, what is it thinking, what is it proposing, what did it choose, and
  // what did the choice measure.  The stages are those five questions.
  const STAGES = [
    { key: 'run', label: 'run' },
    { key: 'think', label: 'thinking' },
    { key: 'propose', label: 'proposal' },
    { key: 'choose', label: 'decision' },
    { key: 'measure', label: 'measurement' },
  ];

  const SEVERITIES = ['info', 'notice', 'warn', 'error'];

  function stageLabel(key) {
    for (const stage of STAGES) {
      if (stage.key === key) return stage.label;
    }
    return key || 'other';
  }

  // ---- how serious a record is -------------------------------------------

  function severityFor(event) {
    const source = isObj(event) ? event : {};
    switch (str(source.event)) {
      case 'state': {
        const state = str(source.state);
        if (state === 'paused') return 'warn';
        return 'notice';
      }
      case 'agent': {
        const status = str(source.status);
        if (status === 'error') return 'error';
        if (status === 'partial' || status === 'refused') return 'warn';
        return 'info';
      }
      case 'proposal':
        return arr(source.refusals).length ? 'warn' : 'info';
      case 'skip':
        return 'warn';
      case 'evaluate': {
        if (source.error) return 'error';
        if (source.gate_passed === false || source.measurement_valid === false) return 'warn';
        if (source.cached === true || source.recovered === true) return 'notice';
        return 'info';
      }
      case 'run_end':
        return 'notice';
      default:
        return 'info';
    }
  }

  function stageFor(event) {
    const source = isObj(event) ? event : {};
    switch (str(source.event)) {
      case 'run_start':
      case 'run_end':
      case 'state':
        return 'run';
      case 'agent':
      case 'critique':
        return 'think';
      case 'proposal':
      case 'skip':
        return 'propose';
      case 'select':
      case 'expand':
        return 'choose';
      case 'evaluate':
      case 'backprop':
        return 'measure';
      default:
        return 'other';
    }
  }

  // The node a record is about.  Several kinds name the node they belong to
  // under different keys, and a reader filtering by node wants all of them.
  function nodeOf(event) {
    const source = isObj(event) ? event : {};
    const direct = str(source.node_id);
    if (direct) return direct;
    const parent = str(source.parent_id);
    if (parent) return parent;
    const taken = isObj(source.taken) ? source.taken : {};
    const takenNode = isObj(taken.node) ? taken.node : {};
    return str(takenNode.node_id);
  }

  // ---- the reading of one record -----------------------------------------

  function runStartFacts(source) {
    const facts = [];
    facts.push(['run id', str(source.run_id) || DASH]);
    facts.push(['budget', whole(source.total_credits) + ' credits']);
    if (num(source.prev_credits_total)) {
      facts.push(['credits already spent', whole(source.prev_credits_total) + ' credits']);
    }
    if (num(source.nodes_loaded)) {
      facts.push(['nodes carried over', whole(source.nodes_loaded)]);
    }
    facts.push(['seed', source.seed === undefined ? DASH : str(source.seed)]);
    facts.push(['universe', str(source.universe) || DASH]);
    facts.push(['evaluation window', windowText(source.evaluation_start, source.evaluation_end) || DASH]);
    const effective = windowText(source.effective_evaluation_start, source.effective_evaluation_end);
    facts.push(['effective window', effective || DASH]);
    const scored = windowText(source.scored_start, source.scored_end);
    facts.push(['scored window', scored || DASH]);
    if (source.window_truncated !== undefined) {
      facts.push(['window truncated', yesNo(source.window_truncated)]);
    }
    facts.push(['backend', str(source.backend) || DASH]);
    facts.push(['q scale', q4(source.q_scale)]);
    facts.push(['c_puct', q4(source.c_puct)]);
    facts.push(['rebalance frequency', str(source.rebalance_frequency) || DASH]);
    facts.push(['sidecar version written', source.sidecar_version_written === undefined
      ? DASH : whole(source.sidecar_version_written)]);
    facts.push(['sidecar version loaded', source.sidecar_version_loaded === undefined
      ? DASH : whole(source.sidecar_version_loaded)]);
    facts.push(['continued', yesNo(source.continued)]);
    return facts;
  }

  function runEndFacts(source) {
    const credits = isObj(source.credits) ? source.credits : {};
    const facts = [];
    facts.push(['exit reason', str(source.exit_reason) || DASH]);
    facts.push(['stopped by the operator', yesNo(source.stopped)]);
    facts.push(['credits spent', whole(credits.spent) + ' credits']);
    facts.push(['credits total', whole(credits.total) + ' credits']);
    facts.push(['credits remaining', whole(credits.remaining) + ' credits']);
    facts.push(['credits unspent', whole(source.credits_unspent) + ' credits']);
    facts.push(['phi', f2(credits.phi)]);
    const byKind = isObj(credits.by_kind) ? credits.by_kind : {};
    const kinds = Object.keys(byKind).sort();
    if (kinds.length) {
      facts.push(['credits by kind', kinds.map((kind) => kind + ' ' + whole(byKind[kind])).join(', ')]);
    }
    facts.push(['evaluations', whole(source.evaluations)]);
    facts.push(['served from cache', whole(source.cache_hits)]);
    facts.push(['nodes', whole(source.nodes)]);
    facts.push(['best node', str(source.best_node) || DASH]);
    facts.push(['checkpoints written', whole(source.checkpoints_written)]);
    return facts;
  }

  function stateFacts(source) {
    const facts = [];
    const state = str(source.state);
    if (state === 'checkpoint') {
      // The checkpoint record is the setting, not a write: the search writes it
      // once at the start of a run, saying how often the tree is written while
      // the run goes on.  The writes themselves are counted in the run's end.
      if (source.every !== undefined) facts.push(['checkpoint every', whole(source.every) + ' credits']);
      if (source.enabled !== undefined) facts.push(['checkpointing on', yesNo(source.enabled)]);
      return facts;
    }
    facts.push(['state', state || DASH]);
    return facts;
  }

  // How often the tree is written while the run goes on.
  function checkpointCadence(source) {
    const every = num(source.every);
    if (every === null) return '';
    if (every <= 1) return 'the tree is written after every evaluation';
    return 'the tree is written every ' + whole(every) + ' credits';
  }

  // An agent turn's own payload, read for the counts that say how much came
  // back.  The prose itself lives in the Talk tab; here it is enough to know
  // that five drafts were asked for and three came back.
  function agentPayloadFacts(payload) {
    const facts = [];
    if (!isObj(payload)) return { facts: facts, groups: [] };
    if (payload.mode) facts.push(['mode', str(payload.mode)]);
    if (payload.returned !== undefined) facts.push(['returned', whole(payload.returned)]);
    if (payload.requested !== undefined) facts.push(['requested', whole(payload.requested)]);
    if (payload.set_count !== undefined) facts.push(['sets', whole(payload.set_count)]);
    const sets = arr(payload.sets).filter(isObj);
    if (sets.length) {
      let kept = 0;
      let dropped = 0;
      let drafts = 0;
      for (const set of sets) {
        kept += arr(set.kept).length;
        dropped += arr(set.dropped).length;
        drafts += arr(set.drafts).length;
      }
      facts.push(['sets offered', whole(sets.length)]);
      if (drafts) facts.push(['factors drafted', whole(drafts)]);
      if (kept || dropped) {
        facts.push(['kept', whole(kept)]);
        facts.push(['dropped', whole(dropped)]);
      }
    }
    const standalone = arr(payload.drafts).length;
    if (standalone) facts.push(['drafts', whole(standalone)]);
    if (payload.error) facts.push(['error', str(payload.error)]);
    const groups = [];
    const refusals = arr(payload.refusals).filter(isObj);
    if (refusals.length) {
      groups.push({
        title: 'refusals',
        items: refusals.map((refusal) => {
          const who = str(refusal.layer) || str(refusal.name) || str(refusal.agent) || 'proposal';
          const why = str(refusal.reason);
          return why ? who + ': ' + why : who;
        }),
      });
    }
    return { facts: facts, groups: groups };
  }

  function agentFacts(source) {
    const payload = isObj(source.payload) ? source.payload : {};
    const read = agentPayloadFacts(payload);
    const facts = [];
    facts.push(['agent', str(source.agent) || DASH]);
    facts.push(['phase', str(source.phase) || DASH]);
    facts.push(['status', str(source.status) || DASH]);
    facts.push(['thread', str(source.thread) || DASH]);
    if (source.node_id) facts.push(['node', str(source.node_id)]);
    if (source.intuition_id) facts.push(['intuition', str(source.intuition_id)]);
    return { facts: facts.concat(read.facts), groups: read.groups };
  }

  function critiqueFacts(source) {
    const facts = [];
    const groups = [];
    facts.push(['critique id', str(source.critique_id) || DASH]);
    facts.push(['source', str(source.source) || DASH]);
    facts.push(['confidence', f2(source.confidence)]);
    facts.push(['boxes asked for', arr(source.boxes).join(' + ') || DASH]);
    if (source.offered !== undefined) facts.push(['candidates asked for', whole(source.offered)]);
    facts.push(['diagnosis', str(source.diagnosis) || DASH]);
    facts.push(['success criterion', str(source.success_criterion) || DASH]);
    if (source.reading_rule) facts.push(['reading rule', str(source.reading_rule)]);
    const evidence = arr(source.evidence).map((item) => str(item)).filter(Boolean);
    if (evidence.length) groups.push({ title: 'evidence', items: evidence });
    const keep = arr(source.must_keep).map((item) => str(item)).filter(Boolean);
    if (keep.length) groups.push({ title: 'must keep', items: keep });
    const issues = arr(source.issues).map((item) => str(item)).filter(Boolean);
    if (issues.length) groups.push({ title: 'refused first', items: issues });
    if (source.factor_directive) {
      groups.push({ title: 'factor directive', items: [str(source.factor_directive)] });
    }
    if (source.strategy_directive) {
      groups.push({ title: 'strategy directive', items: [str(source.strategy_directive)] });
    }
    return { facts: facts, groups: groups };
  }

  function proposalFacts(source) {
    const facts = [];
    const groups = [];
    const offered = num(source.offered);
    const accepted = num(source.accepted);
    facts.push(['kind', str(source.kind) || DASH]);
    facts.push(['offered', whole(offered)]);
    facts.push(['accepted', whole(accepted === null ? offered : accepted)]);
    const refusals = arr(source.refusals).filter(isObj);
    facts.push(['refused', whole(refusals.length)]);
    if (refusals.length) {
      groups.push({
        title: 'refusals',
        items: refusals.map((refusal) => {
          const layer = str(refusal.layer) || str(refusal.name) || 'proposal';
          const why = str(refusal.reason);
          return why ? layer + ': ' + why : layer;
        }),
      });
    }
    return { facts: facts, groups: groups };
  }

  function skipFacts(source) {
    const facts = [];
    facts.push(['reason', str(source.reason) || DASH]);
    if (source.offered !== undefined) facts.push(['offered', whole(source.offered)]);
    if (source.accepted !== undefined) facts.push(['accepted', whole(source.accepted)]);
    if (source.required !== undefined) facts.push(['required', whole(source.required)]);
    const failures = arr(source.failures).map((item) => str(item)).filter(Boolean);
    if (failures.length) facts.push(['failures', failures.join('; ')]);
    if (source.error) facts.push(['error', str(source.error)]);
    return { facts: facts, groups: [] };
  }

  // The candidate rows of a select event, in the order the event lists them.
  // The prior is one term of the old score and a newer run does not write one,
  // so a table whose rows carry no prior has no prior column either; an older
  // run keeps its column.
  function candidateRows(source) {
    const candidates = arr(source.candidates).filter(isObj);
    const chosen = isObj(source.chosen) ? source.chosen : null;
    const rows = [];
    for (const candidate of candidates) {
      const childId = str(candidate.child_id);
      const isChosen = chosen !== null && childId !== '' && str(chosen.child_id) === childId;
      rows.push({
        label: str(candidate.label),
        childId: childId,
        depth: num(candidate.depth),
        ownQ: num(candidate.own_q),
        qNorm: num(candidate.q_norm),
        bonus: num(candidate.bonus),
        prior: num(candidate.prior),
        score: num(candidate.score),
        category: str(candidate.category),
        // Absence kept as absence: a candidate record that never wrote a terminal
        // flag has not been shown to be expandable, which is a different fact
        // from being known not to be.
        terminal: candidate.terminal === undefined ? null : candidate.terminal === true,
        chosen: isChosen,
      });
    }
    return rows;
  }

  function candidatesHavePrior(rows) {
    return arr(rows).some((row) => num(row.prior) !== null);
  }

  function selectFacts(source, rows) {
    const facts = [];
    facts.push(['parent', str(source.parent_id) || DASH]);
    facts.push(['chosen', str(source.chosen_label) || DASH]);
    facts.push(['chosen category', str(source.chosen_category) || DASH]);
    facts.push(['margin over the runner-up', q4(source.margin)]);
    facts.push(['candidates', whole(rows.length)]);
    if (source.candidates_truncated === true) facts.push(['candidates truncated', 'yes']);
    return facts;
  }

  function expandFacts(source) {
    const taken = isObj(source.taken) ? source.taken : {};
    const facts = [];
    facts.push(['parent', str(source.parent_id) || DASH]);
    facts.push(['depth', whole(source.depth)]);
    facts.push(['taken', str(taken.label) || DASH]);
    facts.push(['kind', str(taken.kind) || DASH]);
    facts.push(['detail', str(taken.detail) || DASH]);
    if (num(taken.prior) !== null) facts.push(['prior', q4(taken.prior)]);
    facts.push(['offered', whole(arr(source.offered).length)]);
    if (source.offered_truncated === true) facts.push(['offered truncated', 'yes']);
    const groups = [];
    const offered = arr(source.offered).filter(isObj);
    if (offered.length) {
      groups.push({
        title: 'offered',
        items: offered.map((action) => {
          const label = str(action.label);
          const kind = str(action.kind);
          const detail = str(action.detail);
          return joinParts([label, kind ? '(' + kind + ')' : '', detail]) || DASH;
        }),
      });
    }
    return { facts: facts, groups: groups };
  }

  // The numbers a measurement is read by.  The metric block carries a year by
  // year breakdown as well, which is far too much for a log line; the headline
  // figures are here and the whole block stays on the node's card.
  const METRIC_HEADLINES = [
    ['sharpe', 'sharpe'],
    ['annualized_return', 'annualised return'],
    ['excess_annualized_return', 'excess annualised return'],
    ['information_ratio', 'information ratio'],
    ['max_drawdown', 'max drawdown'],
    ['annual_turnover', 'annual turnover'],
    ['turnover', 'turnover per day'],
    ['win_rate', 'win rate'],
    ['observations', 'observations'],
  ];

  function evaluateFacts(source) {
    const facts = [];
    const groups = [];
    const gate = isObj(source.gate) ? source.gate : {};
    facts.push(['own q', q4(source.own_q)]);
    facts.push(['measurement valid', source.measurement_valid === undefined
      ? DASH : yesNo(source.measurement_valid)]);
    facts.push(['gate', source.gate_passed === undefined ? DASH
      : source.gate_passed === true ? 'passed' : 'failed']);
    const failures = arr(source.gate_failures).map((item) => str(item)).filter(Boolean);
    facts.push(['gate failures', failures.length ? failures.join('; ') : DASH]);
    const skipped = arr(gate.skipped).map((item) => str(item)).filter(Boolean);
    facts.push(['gate skipped', skipped.length ? skipped.join('; ') : DASH]);
    facts.push(['served from cache', source.cached === undefined ? DASH : yesNo(source.cached)]);
    if (source.recovered !== undefined) {
      facts.push(['recovered a previous reading', yesNo(source.recovered)]);
    }
    facts.push(['credits spent so far', whole(source.credits_spent) + ' credits']);
    facts.push(['phi', f2(source.phi)]);
    if (source.error) facts.push(['error', str(source.error)]);
    const metrics = isObj(source.metrics) ? source.metrics : {};
    const headline = [];
    for (const pair of METRIC_HEADLINES) {
      if (metrics[pair[0]] === undefined) continue;
      headline.push([pair[1], q4(metrics[pair[0]])]);
    }
    if (headline.length) groups.push({ title: 'metrics', items: [], pairs: headline });
    return { facts: facts, groups: groups };
  }

  function backpropRows(source) {
    const rows = [];
    for (const entry of arr(source.visited).filter(isObj)) {
      rows.push({
        nodeId: str(entry.node_id),
        ownQ: num(entry.own_q),
        subtreeBest: num(entry.subtree_best),
        visits: num(entry.visits),
      });
    }
    return rows;
  }

  // ---- one record, read --------------------------------------------------

  function describe(event) {
    const source = isObj(event) ? event : {};
    const kind = str(source.event, 'unknown');
    const stage = stageFor(source);
    const severity = severityFor(source);
    const seq = num(source.seq);
    const node = nodeOf(source);

    let title = kind;
    let summary = '';
    let facts = [];
    let groups = [];
    let table = null;

    switch (kind) {
      case 'run_start': {
        const continued = source.continued === true;
        title = continued ? 'Run continued' : 'Run started';
        summary = joinParts([
          whole(source.total_credits) + ' credits budget',
          windowText(source.evaluation_start, source.evaluation_end),
          'seed ' + (source.seed === undefined ? DASH : str(source.seed)),
        ]);
        facts = runStartFacts(source);
        break;
      }
      case 'run_end': {
        const credits = isObj(source.credits) ? source.credits : {};
        title = source.stopped === true ? 'Run stopped' : 'Run ended';
        summary = joinParts([
          'exit: ' + (str(source.exit_reason) || DASH),
          whole(credits.spent) + ' / ' + whole(credits.total) + ' credits',
          whole(source.evaluations) + ' evaluations',
        ]);
        facts = runEndFacts(source);
        break;
      }
      case 'state': {
        const state = str(source.state);
        if (state === 'checkpoint') {
          // This record is the setting, not a write: it says how often the tree
          // is written while the run goes on.
          title = source.enabled === false ? 'Checkpointing switched off' : 'Checkpointing configured';
          summary = checkpointCadence(source);
        } else if (state === 'paused') title = 'Search paused';
        else if (state === 'resumed') title = 'Search resumed';
        else if (state === 'stopped') title = 'Search stopped';
        else title = 'State: ' + (state || 'unknown');
        if (state !== 'checkpoint') {
          summary = source.every === undefined ? '' : 'every ' + whole(source.every) + ' credits';
        }
        facts = stateFacts(source);
        break;
      }
      case 'agent': {
        title = str(source.title) || (str(source.agent) + ' ' + str(source.phase));
        const status = str(source.status);
        summary = joinParts([str(source.agent), str(source.phase),
          status && status !== 'ok' ? status : '']);
        const read = agentFacts(source);
        facts = read.facts;
        groups = read.groups;
        break;
      }
      case 'critique': {
        title = 'Diagnosis for ' + (str(source.node_id) || 'the branch');
        const boxes = arr(source.boxes);
        summary = joinParts([
          boxes.length ? boxes.join(' + ') + ' box' + (boxes.length === 1 ? '' : 'es') : 'no box asked',
          'confidence ' + f2(source.confidence),
        ]);
        const read = critiqueFacts(source);
        facts = read.facts;
        groups = read.groups;
        break;
      }
      case 'proposal': {
        title = 'Proposal for ' + (str(source.node_id) || 'the branch');
        const offered = num(source.offered);
        const accepted = num(source.accepted);
        summary = joinParts([
          whole(offered) + ' offered',
          accepted === null ? '' : whole(accepted) + ' accepted',
          str(source.kind),
        ]);
        const read = proposalFacts(source);
        facts = read.facts;
        groups = read.groups;
        break;
      }
      case 'skip': {
        title = 'Skipped ' + (str(source.node_id) || 'a node');
        summary = str(source.reason) || 'no reason recorded';
        const read = skipFacts(source);
        facts = read.facts;
        groups = read.groups;
        break;
      }
      case 'select': {
        const rows = candidateRows(source);
        const chosen = isObj(source.chosen) ? source.chosen : {};
        title = 'Chose ' + (str(chosen.child_id) || str(source.chosen_label) || 'a candidate')
          + ' under ' + (str(source.parent_id) || 'the root');
        summary = joinParts([
          'margin ' + q4(source.margin),
          whole(rows.length) + ' candidates',
          str(source.chosen_category),
        ]);
        facts = selectFacts(source, rows);
        table = {
          title: 'candidates',
          // The prior is one term of the old score and a newer run does not write
          // one, so a table whose rows carry no prior has no prior column either;
          // an older run keeps its column.
          columns: [
            { key: 'label', label: 'label' },
            { key: 'childId', label: 'child' },
            { key: 'ownQ', label: 'own q', numeric: true, format: 'q4' },
            { key: 'qNorm', label: 'q norm', numeric: true, format: 'q4' },
            { key: 'bonus', label: 'bonus', numeric: true, format: 'q4' },
            { key: 'prior', label: 'prior', numeric: true, format: 'q4', onlyWhenPresent: true },
            { key: 'score', label: 'score', numeric: true, format: 'q4' },
            { key: 'category', label: 'category' },
            { key: 'terminal', label: 'terminal', format: 'yesno' },
          ],
          rows: rows,
        };
        // The prior is one term of the old score and a newer run does not write
        // one, so a table whose rows carry no prior has no prior column either;
        // an older run keeps its column.
        table.columns = table.columns.filter((column) => {
          if (column.key !== 'prior') return true;
          return candidatesHavePrior(rows);
        });
        break;
      }
      case 'expand': {
        const taken = isObj(source.taken) ? source.taken : {};
        title = 'Expanded ' + (str(source.node_id) || 'a node');
        summary = joinParts([
          'depth ' + whole(source.depth),
          str(taken.label),
          whole(arr(source.offered).length) + ' offered',
        ]);
        const read = expandFacts(source);
        facts = read.facts;
        groups = read.groups;
        break;
      }
      case 'evaluate': {
        title = 'Measured ' + (str(source.node_id) || 'a node');
        const failures = arr(source.gate_failures).length;
        if (source.error) {
          summary = joinParts(['failed', str(source.error)]);
        } else if (source.gate_passed === false) {
          summary = joinParts(['gate failed', failures ? failures + ' failures' : '']);
        } else if (source.measurement_valid === false) {
          summary = 'measurement withheld';
        } else if (source.cached === true) {
          summary = joinParts(['own q ' + q4(source.own_q), 'served from cache']);
        } else if (source.recovered === true) {
          summary = joinParts(['own q ' + q4(source.own_q), 'recovered a previous reading']);
        } else {
          summary = joinParts(['own q ' + q4(source.own_q), 'gate passed']);
        }
        const read = evaluateFacts(source);
        facts = read.facts;
        groups = read.groups;
        break;
      }
      case 'backprop': {
        const rows = backpropRows(source);
        const best = rows.reduce((carry, row) => {
          const value = num(row.subtreeBest);
          if (value === null) return carry;
          return carry === null ? value : Math.max(carry, value);
        }, null);
        title = 'Back-propagated from ' + (str(source.node_id) || 'a node');
        summary = joinParts([
          whole(rows.length) + ' nodes updated',
          best === null ? '' : 'subtree best ' + q4(best),
        ]);
        facts = [['node', str(source.node_id) || DASH]];
        table = {
          title: 'ancestors',
          columns: [
            { key: 'nodeId', label: 'node' },
            { key: 'ownQ', label: 'own q', numeric: true, format: 'q4' },
            { key: 'subtreeBest', label: 'subtree best', numeric: true, format: 'q4' },
            { key: 'visits', label: 'visits', numeric: true, format: 'whole' },
          ],
          rows: rows,
        };
        break;
      }
      default: {
        title = 'Unrecognised event: ' + (kind || 'unknown');
        summary = 'the journal carries a record this page has no reading for';
        facts = [['event', kind || 'unknown']];
        if (source.run_id) facts.push(['run id', str(source.run_id)]);
        const keys = Object.keys(source).filter((key) => !['event', 'seq', 't', 'run_id'].includes(key));
        facts.push(['fields', keys.length ? keys.join(', ') : DASH]);
        break;
      }
    }

    const agent = str(source.agent);
    const phase = str(source.phase);
    const status = str(source.status);

    return {
      key: (seq === null ? 'x' : String(seq)) + ':' + kind + ':' + node,
      seq: seq,
      t: num(source.t),
      kind: kind,
      stage: stage,
      stageLabel: stageLabel(stage),
      severity: severity,
      title: title,
      summary: summary,
      nodeId: node,
      agent: agent,
      phase: phase,
      status: status,
      facts: facts,
      groups: groups,
      table: table,
      raw: source,
    };
  }

  // ---- the run's own context ---------------------------------------------

  // The run a list of events ends in.  A journal accumulates across
  // continuation runs, so the opening and the closing that belong together are
  // the ones that share a run id.  Pairing the newest opening with an older
  // closing put one run's budget beside another run's spend, which is the same
  // number twice and neither of them right.
  function runScope(list) {
    const events = arr(list).filter(isObj);
    const starts = events.filter((event) => str(event.event) === 'run_start');
    const start = starts.length ? starts[starts.length - 1] : null;
    const runId = start ? str(start.run_id) : '';
    const ends = events.filter((event) => str(event.event) === 'run_end'
      && (!runId || !str(event.run_id) || str(event.run_id) === runId));
    return { start: start, end: ends.length ? ends[ends.length - 1] : null };
  }

  // What the reader needs before the first line of the log: what run this is,
  // what it is allowed to spend, over which window it is scored, and whether
  // it has ended.  Read from the events themselves, so it is true at the
  // replay cursor as well as at the end of the run.
  function context(events) {
    const list = arr(events).filter(isObj);
    const states = list.filter((event) => str(event.event) === 'state');
    const scope = runScope(list);
    const start = scope.start;
    const end = scope.end;
    const lastState = states.length ? states[states.length - 1] : null;

    const fields = [];
    if (start) {
      fields.push(['run id', str(start.run_id) || DASH]);
      fields.push(['budget', whole(start.total_credits) + ' credits']);
      fields.push(['universe', str(start.universe) || DASH]);
      fields.push(['seed', start.seed === undefined ? DASH : str(start.seed)]);
      fields.push(['evaluation window', windowText(start.evaluation_start, start.evaluation_end) || DASH]);
      const effective = windowText(start.effective_evaluation_start, start.effective_evaluation_end);
      fields.push(['effective window', effective || DASH]);
      const scored = windowText(start.scored_start, start.scored_end);
      fields.push(['scored window', scored || DASH]);
      if (start.window_truncated !== undefined) {
        fields.push(['window truncated', yesNo(start.window_truncated)]);
      }
      fields.push(['backend', str(start.backend) || DASH]);
      fields.push(['q scale', q4(start.q_scale)]);
      fields.push(['c_puct', q4(start.c_puct)]);
      if (num(start.prev_credits_total)) {
        fields.push(['credits before this run', whole(start.prev_credits_total) + ' credits']);
      }
      if (num(start.nodes_loaded)) {
        fields.push(['nodes carried over', whole(start.nodes_loaded)]);
      }
    }
    const credits = end && isObj(end.credits) ? end.credits : null;
    if (credits) {
      fields.push(['credits spent', whole(credits.spent) + ' of ' + whole(credits.total)]);
      fields.push(['credits remaining', whole(credits.remaining) + ' credits']);
      fields.push(['credits unspent', whole(end.credits_unspent) + ' credits']);
      fields.push(['phi', f2(credits.phi)]);
      fields.push(['exit reason', str(end.exit_reason) || DASH]);
      fields.push(['best node', str(end.best_node) || DASH]);
      fields.push(['checkpoints written', whole(end.checkpoints_written)]);
    } else {
      fields.push(['lifecycle', lifecycle(list)]);
    }
    if (lastState && str(lastState.state) === 'checkpoint') {
      fields.push(['checkpoint every', whole(lastState.every) + ' credits']);
    }
    return { start: start, end: end, fields: fields };
  }

  function lifecycle(list) {
    const events = arr(list).filter(isObj);
    const scope = runScope(events);
    const ended = scope.end;
    if (ended) {
      return str(ended.stopped) === 'true' || ended.stopped === true
        ? 'stopped by the operator'
        : 'finished, exit reason ' + (str(ended.exit_reason) || DASH);
    }
    const paused = events.some((event) => str(event.event) === 'state' && str(event.state) === 'paused');
    if (paused) return 'paused';
    if (scope.start) return 'running';
    return 'idle';
  }

  // ---- counting and filtering --------------------------------------------

  function summarize(rows) {
    const list = arr(rows);
    const stages = {};
    const severities = {};
    const agents = {};
    const nodes = {};
    let errors = 0;
    let warnings = 0;
    for (const row of list) {
      stages[row.stage] = (stages[row.stage] || 0) + 1;
      severities[row.severity] = (severities[row.severity] || 0) + 1;
      if (row.agent) agents[row.agent] = (agents[row.agent] || 0) + 1;
      if (row.nodeId) nodes[row.nodeId] = (nodes[row.nodeId] || 0) + 1;
      if (row.severity === 'error') errors += 1;
      if (row.severity === 'warn') warnings += 1;
    }
    return {
      total: list.length,
      stages: stages,
      severities: severities,
      agents: agents,
      nodes: nodes,
      errors: errors,
      warnings: warnings,
    };
  }

  // The filters are four independent questions.  An empty question asks
  // nothing and matches everything; the node question is a substring, because
  // a reader remembers "n0011" and not "node 11 of 76".
  function filterRows(rows, filters) {
    const asked = isObj(filters) ? filters : {};
    const stage = str(asked.stage);
    const agent = str(asked.agent);
    const severity = str(asked.severity);
    const node = str(asked.node).trim().toLowerCase();
    return arr(rows).filter((row) => {
      if (stage && row.stage !== stage) return false;
      if (agent && row.agent !== agent) return false;
      if (severity && row.severity !== severity) return false;
      if (node && str(row.nodeId).toLowerCase().indexOf(node) === -1) return false;
      return true;
    });
  }

  return {
    DASH: DASH,
    SEVERITIES: SEVERITIES,
    STAGES: STAGES,
    backpropRows: backpropRows,
    candidateRows: candidateRows,
    candidatesHavePrior: candidatesHavePrior,
    context: context,
    describe: describe,
    filterRows: filterRows,
    lifecycle: lifecycle,
    severityFor: severityFor,
    stageFor: stageFor,
    summarize: summarize,
  };
});
