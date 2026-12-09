# Agent collaboration: deferred work

## What the loop carries now

The critic reads each factor's expression and sign, the readings those factors produced, and the complete strategy specification that was executed — composition, signal, gating and rebalance. It writes a diagnosis, a factor-side request, a strategy-side request, a list of things it says must stay, and a success criterion.

The two requests reach the next proposal call as requirements of that call. The keep-list reaches it beside them, quoted as written, with the prompt stating that nothing checks it. Every critique has at least one non-empty factor or strategy request box; when a producer's own directive is empty because the critique asked the other layer for a change, the shared keep-list still reaches that producer.

Earlier requests are offered as history. They are not described as attempts: the record says a request was written, not that it was tried.

Key factor and portfolio readings come with a short definition. The prompt states, for this run, which cache fields and which factor operators can be served, which strategy settings this evaluation path honours with the values each accepts, which are fixed at run level, and which the engine implements but this path cannot reach. A companion setting is shown with the switch it depends on, so a fill ratio is offered only beside a policy that fills and a decay threshold only beside the window that enables it.

The prompt asks for observation, inference and suggestion in the diagnosis. The existing reply format and checks remain in place. The headings are guidance, and feasibility and causal claims are still left to the reader.

## Deferred

**Typed preserve with a difference check.** The keep-list is free text. Nothing parses it, nothing compares the next proposal against it, and a proposal that drops a preserved setting is accepted. Making it enforceable needs a typed form (which setting, which value), a comparison at admission, and a decision about what a mismatch does — refuse the proposal, record it, or only warn.

**Applied, declined or impossible, per request.** A critique is recorded as a whole. The expansion records refusals per layer, but nothing answers, for each individual request, whether it was applied, declined, or impossible with the available fields. Keying such a record needs an identity per request, which the critique does not carry.

**Checking the success criterion.** The criterion is stored and displayed; nothing evaluates it against the following measurement, so whether a change worked is answered by reading the numbers rather than by the pipeline.

**History of actual attempts.** Requests travel as text with no claim about what was tried. A branch record stating which change was applied on which node, and what the following measurement did, is not kept. That record is the redesign the current wording is waiting on.

**Proposals that were never measured.** A node carries the measurement it received. Candidates generated but dropped for credits or duplication leave no trace in the critic's material, so the critic cannot see that an option was already on the table and skipped.

**Temperature precedence.** Each layer passes its own value at the call site — the factor call 1.2, the strategy call 0.8, the critique 0.3 — so a value set in the model map or in the global settings is overridden and the configuration can report a number that is not the one in force. Deciding which source wins, and making the effective value visible where the setting is read, is deferred; no temperature is changed here.

## Known limits

The full expression improves what the critic can reason about, but it does not make every request feasible: the field vocabulary is smaller than the space of economic statements, and nothing checks feasibility before the producer is called. The producer is asked to explain, inside its hypothesis, when a requested change cannot be made; that explanation is the only signal, and it is prose.

A factor-set child that keeps the recorded factor names but changes their expressions is rejected by the name equality check. Repair covers only factors that failed data validation; a factor that validated, whose expression a critique asks to revise, has no supported path today, and revising a valid expression is deferred. The critic is not told which of its requests land in that gap.

The strategy proposal path has a second context builder that bypasses the shared helper carrying the request, the base specification and the keep-list. No caller uses it today; its behaviour is unchanged.

Long-only is fixed for newly written intuitions and for admission at the root. Rows already stored keep the direction they were recorded with and are not re-read against the current policy.
