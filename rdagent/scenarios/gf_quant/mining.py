"""Small orchestration layer connecting RD-Agent proposals to the V1 gate."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.gf_quant.conf import FACTOR_PROPOSAL_LOGGER_TAG
# ``describe_operators`` pulls in the developer package, which imports the
# LLM backend at module level.  The field vocabulary below is data, and the
# cache checks that read it must not require a language model to be
# installed, so the import happens where the prompt is built instead.
from rdagent.scenarios.gf_quant.metrics import format_factor_feedback
from rdagent.scenarios.gf_quant.service import FactorAcceptanceService, FactorCandidate, ProcessingResult


class CandidateProposer(Protocol):
    def propose(self, family: str, feedback: str | None = None) -> list[FactorCandidate]: ...


# The field vocabulary of each proposal arm.  Kept as data rather than as prose
# inside the prompt because the cache is checked against it before a run: a name
# offered here that the cache cannot load turns a legal proposal into a
# missing-file error after credits have been spent.
#
# These are *defaults*, not the whole story.  They were the only vocabulary the
# prompt ever carried, and they were wrong in both directions: narrower than the
# executor (twenty direct fields, three financial tables) and wider than the
# production cache (seven price files and no financial table at all).  The
# search path therefore passes ``fields=`` -- the intersection the cache can
# serve, built by ``strategy.search.field_catalog`` -- and these tuples remain
# for callers that have no cache to inspect, such as the mining loop's tests and
# ``GFMiningLoop`` run against the data machine.
PRICE_VOLUME_FIELDS = (
    "adjclose",
    "adjopen",
    "adjhigh",
    "adjlow",
    "volume",
    "amount",
    "turnover",
    "mv",
)
FUNDAMENTAL_FIELDS = (
    "mv",
    "pb",
    "pe",
    "ps",
    "balance__parent_equity",
    "balance__total_assets",
    "income__net_profit",
    "cashflow__net_oper_cash_flow",
    "industry",
)
PROMPT_FIELDS: dict[str, tuple[str, ...]] = {
    "price_volume": PRICE_VOLUME_FIELDS,
    "fundamental": FUNDAMENTAL_FIELDS,
}


def _describe_operators() -> str:
    """The operator catalogue, imported lazily (see the note by ``PROMPT_FIELDS``)."""

    from rdagent.scenarios.gf_quant.developer.coder import describe_operators

    return describe_operators()


def prompt_fields(family: str, fields: object = None) -> tuple[str, ...]:
    """The field list one prompt should show.

    ``fields`` is what the caller's cache can serve.  It may be given as a
    sequence (already family-specific) or as a mapping from family to sequence
    (the shape a cache report naturally takes).  ``None`` keeps the historical
    behaviour and returns the default tuple, which is the case for a caller with
    no cache in hand.
    """

    if fields is None:
        return PROMPT_FIELDS[family]
    if isinstance(fields, Mapping):
        return tuple(str(name) for name in fields.get(family, ()))
    return tuple(str(name) for name in fields)


class RDAGentDSLProposer:
    """Use RD-Agent's configured API backend to propose safe remote DSL factors."""

    def __init__(self, api_backend: Any | None = None) -> None:
        if api_backend is None:
            from rdagent.oai.llm_utils import APIBackend

            api_backend = APIBackend()
        self.api_backend = api_backend

    def propose(
        self,
        family: str,
        feedback: str | None = None,
        *,
        fields: object = None,
    ) -> list[FactorCandidate]:
        if family not in PROMPT_FIELDS:
            raise ValueError(f"Unsupported family: {family}")
        offered = prompt_fields(family, fields)
        if not offered:
            # Refusing here is the point of passing the cache in: a prompt with
            # no field list produces expressions that cannot be evaluated, and
            # the caller has to hear that from the proposer rather than from a
            # pyarrow error four layers down.
            raise ValueError(
                f"the cache serves no {family} field; there is nothing this family's prompt could ask for"
            )
        fields_text = ", ".join(offered)
        user_prompt = f"""
Propose 1-3 causal China A-share {family} factor candidates.
Available fields: {fields_text}.
Safe operators, one group per line:
{_describe_operators()}
plus numeric arithmetic +, -, *, /, ** and parentheses. Windows and shifts must
be positive integer literals and the winsorize quantile a literal in (0, 0.5).
Financial fields are point-in-time and become available on announcement date.
Capitalised quarterly operators require raw financial fields and align by the
accounting report period; never imitate YOY/QOQ with trading-day shifts.
Return a JSON object with key candidates. Each candidate must contain name,
family, hypothesis, and expression. Do not use future data.
Previous multi-metric feedback:
{feedback or 'No previous attempt.'}
""".strip()
        # The tag is what lets the backend raise the temperature for factor
        # proposals alone (see ``FACTOR_PROPOSAL_LOGGER_TAG``).
        with logger.tag(FACTOR_PROPOSAL_LOGGER_TAG):
            response = self.api_backend.build_messages_and_create_chat_completion(
                user_prompt=user_prompt,
                system_prompt="You are the factor proposal component of Microsoft RD-Agent(Q). Be concise and testable.",
                json_mode=True,
                json_target_type=dict[str, list[dict[str, str]]],
            )
        payload = json.loads(response)
        candidates = payload.get("candidates", [])
        return [
            FactorCandidate(
                name=item["name"],
                family=family,  # enforce the requested arm
                hypothesis=item.get("hypothesis", ""),
                expression=item["expression"],
                metadata={"proposal_backend": "rdagent"},
            )
            for item in candidates
        ]


@dataclass(frozen=True)
class MiningSummary:
    accepted: dict[str, ProcessingResult]
    attempts: tuple[ProcessingResult, ...]


class GFMiningLoop:
    """Iterate proposals until one accepted factor exists in each family."""

    def __init__(self, proposer: CandidateProposer, service: FactorAcceptanceService) -> None:
        self.proposer = proposer
        self.service = service

    def run(self, max_rounds_per_family: int = 5) -> MiningSummary:
        accepted: dict[str, ProcessingResult] = {}
        attempts: list[ProcessingResult] = []
        for family in ("price_volume", "fundamental"):
            feedback: str | None = None
            for _ in range(max_rounds_per_family):
                proposals = self.proposer.propose(family, feedback)
                if not proposals:
                    feedback = "No parseable candidate was returned; produce a simpler expression."
                    continue
                round_results: list[ProcessingResult] = []
                for candidate in proposals:
                    result = self.service.process(candidate)
                    attempts.append(result)
                    round_results.append(result)
                    if result.record.status == "accepted":
                        accepted[family] = result
                        break
                if family in accepted:
                    break
                last = round_results[-1]
                feedback = format_factor_feedback(last.record.metrics) + "\nGate failures: " + ", ".join(last.gate_failures)
        return MiningSummary(accepted, tuple(attempts))
