// Pure decisions the viewer makes, kept out of viewer.js so they can be
// exercised without a DOM.  Nothing in this file touches the document: each
// function takes the data it needs and returns a value.
//
// Three of them exist because the page used to answer the same question in two
// places and the two answers disagreed -- a Q recomputed from q_sum/q_valid on
// the tree beside the server's own_q on the card, and a directive box that
// vanished from the critique table instead of showing as unfilled.  The rule
// lives here once, the page calls it, and a test can call it too.
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  } else {
    root.ViewerPolicy = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function isNumber(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }

  // The Q a reader sees for a node.  The card's own_q is the engine's reading as
  // the server wrote it, and the node's own_q is the same number out of the
  // journal or the sidecar; both are the measurement itself.  The gate is a
  // separate verdict and never decides whether a Q is shown.
  function qValue(node, card) {
    if (card && isNumber(card.own_q)) return card.own_q;
    if (node && isNumber(node.own_q)) return node.own_q;
    return null;
  }

  // The card for a node, when the server has sent one.  A live run's newest node
  // has a card as soon as the poll that saw it also fetched the cards, so this
  // returning null means the node is newer than the last card fetch.
  function cardFor(nodeId, cards) {
    if (!cards || typeof cards !== 'object') return null;
    const key = String(nodeId === null || nodeId === undefined ? '' : nodeId);
    if (!key) return null;
    const card = cards[key];
    return card && typeof card === 'object' ? card : null;
  }

  // The two directive boxes, always both of them.  A critique that filled one box
  // asked for one edit; the other box is a fact about the critique ("nothing was
  // asked of this layer") and dropping it from the table would hide that.
  function boxStates(critique) {
    const source = critique && typeof critique === 'object' ? critique : {};
    const boxes = source.boxes && typeof source.boxes === 'object' ? source.boxes : {};
    const out = [];
    for (const key of ['factor', 'strategy']) {
      const field = source[key + '_directive'];
      const filled = boxes[key] === true;
      const value = field && typeof field.value === 'string' ? field.value : '';
      out.push({ key: key, title: key + ' box', filled: filled, text: filled ? value : '' });
    }
    return out;
  }

  // Whether the card set has to be refetched.  Polling reads the event stream and
  // nothing else, so a card is stale as soon as an event that can change it
  // arrives.  The mark is the sequence number of the last such event, not a count
  // of nodes: a single node's evaluation produces no new node and is exactly the
  // moment its card has to stop saying "no result yet".  Comparing sequence
  // numbers keeps a run whose events are all critique or backprop from pulling
  // the whole card set on every tick.
  function shouldRefreshCards(previousSeq, nextSeq) {
    const previous = isNumber(previousSeq) ? previousSeq : 0;
    const next = isNumber(nextSeq) ? nextSeq : 0;
    return next > previous;
  }

  return {
    qValue: qValue,
    cardFor: cardFor,
    boxStates: boxStates,
    shouldRefreshCards: shouldRefreshCards,
  };
});
