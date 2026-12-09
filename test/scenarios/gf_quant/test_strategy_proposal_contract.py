"""The proposal prompt and the validators behind it, kept in one contract.

The production failure this file exists for: proposals reached the engine and
every one of them was refused, for a ``risk_parity`` linkage the prompt never
stated, for a null the decoder cast with ``int()``, and for a book size the
search's own ladder cannot walk.  None of those were product bugs in isolation
-- the prompt and the validators had simply drifted apart, and nothing was
checking that they agree.

So these tests are written against the contract table rather than against a
hand-copied list of messages: each :class:`CrossFieldRule` carries the sentence
the prompt shows and a payload that breaks exactly that rule, and the suite
asserts both halves at once.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from rdagent.scenarios.gf_quant.registry import FactorRecord, FactorRegistry
from rdagent.scenarios.gf_quant.strategy import proposal as proposal_module
from rdagent.scenarios.gf_quant.strategy.candidate import (
    BOOK_SIZE_RUNGS,
    GATE_DIRECTIONS,
    INTERACTION_KINDS,
    MISSING_VALUE_POLICIES,
    RISK_PARITY_SHRINKAGE_KINDS,
    SCORE_TRANSFORM_KINDS,
    STANDARDIZE_KINDS,
    TRANSFORM_KINDS,
)
from rdagent.scenarios.gf_quant.strategy.orchestrator import StrategyProposalContext
from rdagent.scenarios.gf_quant.strategy.proposal import LLMStrategyProposalEngine, _default_text
from rdagent.scenarios.gf_quant.strategy.proposal_contract import (
    CROSS_FIELD_RULES,
    PROMPT_DEFAULTS,
    render_rules,
    rules_by_name,
)
from rdagent.scenarios.gf_quant.strategy.search import actions as actions_module
from rdagent.scenarios.gf_quant.strategy.search.tree import ROOT_TOP_N
from rdagent.scenarios.gf_quant.strategy.snapshot import build_factor_universe_snapshot, build_factor_working_set

FACTOR_NAMES = ("a", "b", "c")


class _StubBackend:
    def __init__(self, payload) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def build_messages_and_create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps(self.payload)


def _context(tmp_path) -> StrategyProposalContext:
    registry = FactorRegistry(tmp_path / "factors.sqlite")
    for position, name in enumerate(FACTOR_NAMES):
        registry.upsert(
            FactorRecord(
                factor_id=f"f{position}",
                name=name,
                family="fundamental",
                expression=f"cs_rank({name})",
                status="accepted",
                metrics={"Rank_IC": 0.02 + position * 0.01},
                artifact_path=f"G:/artifacts/{name}.parquet",
                artifact_checksum=(str(position + 1) * 64),
                metadata={"search_direction": name},
            )
        )
    snapshot = build_factor_universe_snapshot(registry, data_cutoff="2023-12-31")
    working = build_factor_working_set(snapshot, core_limit=3, conditional_limit=0)
    return StrategyProposalContext(
        epoch_id="epoch_001",
        trial_index=1,
        data_cutoff="2023-12-31",
        snapshot_id=snapshot.snapshot_id,
        working_set=working,
        prior_outcomes=(),
    )


def _compliant() -> dict:
    """A payload that satisfies every documented rule."""

    return {
        "name": "compliant",
        "hypothesis": "three complementary fundamentals",
        "factor_names": ["a", "b"],
        "rule": "equal rank blend then top 8",
        "top_n": 8,
        "weighting": "equal",
    }


def _run(payload: dict, tmp_path):
    return LLMStrategyProposalEngine(_StubBackend(payload))(_context(tmp_path))


def _prompt(tmp_path) -> str:
    backend = _StubBackend(_compliant())
    LLMStrategyProposalEngine(backend)(_context(tmp_path))
    return backend.calls[0]["user_prompt"]


def _prompt_keys(prompt: str) -> set[str]:
    """Field names the prompt offers, read off its own field list."""

    keys: set[str] = set()
    for line in prompt.splitlines():
        if not line.startswith("- "):
            continue
        head = line[2:].split(":", 1)[0]
        for token in re.split(r"\s+and\s+|,\s*", head):
            token = token.strip()
            if re.fullmatch(r"[a-z][a-z0-9_]*", token):
                keys.add(token)
    return keys


def _decoder_keys() -> set[str]:
    """Payload keys the engine actually reads, read off the decoder's source."""

    source = Path(proposal_module.__file__).read_text(encoding="utf-8")
    keys = set(re.findall(r'\(payload,\s*"([a-z0-9_]+)"', source))
    keys |= set(re.findall(r'payload\.get\("([a-z0-9_]+)"', source))
    keys |= set(re.findall(r'payload\["([a-z0-9_]+)"\]', source))
    return keys


# --------------------------------------------------------------------------- #
# The compliant case.
# --------------------------------------------------------------------------- #


def test_a_compliant_payload_becomes_a_candidate(tmp_path) -> None:
    candidate = _run(_compliant(), tmp_path)

    assert candidate.factor_names == ("a", "b")
    assert candidate.composition.top_n == 8
    assert candidate.rule == "equal rank blend then top 8"


def test_the_strategy_prompt_states_the_latest_critique_and_the_spec_it_revises(tmp_path) -> None:
    """The criticism arrives as a requirement, beside the settings it is about.

    Without the base specification the directive "move top_n to 12" names a move
    from a number the model cannot see; without the positive framing the call reads
    as a list of things to avoid.
    """

    from dataclasses import replace

    backend = _StubBackend(_compliant())
    context = replace(
        _context(tmp_path),
        critique_directive="把 top_n 从 8 调整到 12，并打开 holding_buffer",
        base_strategy={"top_n": 8, "weighting": "equal", "composition": {"top_n": 8}},
        must_keep=("行业中性",),
    )

    LLMStrategyProposalEngine(backend)(context)

    prompt = backend.calls[0]["user_prompt"]
    assert "the requirement of this call, not a list of things to avoid" in prompt
    assert "把 top_n 从 8 调整到 12，并打开 holding_buffer" in prompt
    # A joint node is designed before it is measured, so the heading names the
    # specification and makes no claim about what a backtest used.
    assert "Base strategy specification for this proposal" in prompt
    assert "actually ran on this node" not in prompt
    assert '"top_n": 8' in prompt
    # The keep-list is quoted beside the directive, and the wording does not
    # promise that a later step will check it.
    assert "行业中性" in prompt
    assert "nothing in this pipeline checks it automatically" in prompt


def test_the_root_strategy_prompt_is_unchanged_when_no_critique_exists(tmp_path) -> None:
    """A root has no critique and no base specification, so no block appears."""

    prompt = _prompt(tmp_path)

    assert "the requirement of this call" not in prompt
    assert "Base strategy specification for this proposal" not in prompt
    assert "nothing in this pipeline checks it automatically" not in prompt


def test_the_prompt_offers_no_field_the_decoder_does_not_read(tmp_path) -> None:
    prompt = _prompt(tmp_path)

    offered = _prompt_keys(prompt)
    unread = sorted(offered - _decoder_keys())

    assert not unread, f"the prompt offers fields nothing reads: {unread}"


# --------------------------------------------------------------------------- #
# Every conditional rule: stated in the prompt, enforced by the validators.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rule", CROSS_FIELD_RULES, ids=lambda rule: rule.name)
def test_every_rule_is_announced_in_the_prompt_and_enforced_by_the_decoder(tmp_path, rule) -> None:
    prompt = _prompt(tmp_path)
    assert rule.prompt in prompt, f"{rule.name}: the prompt does not state the rule"
    for key in rule.violation:
        assert key in prompt, f"{rule.name}: the prompt never names {key}"

    payload = {**_compliant(), **rule.violation}
    with pytest.raises(ValueError) as error:
        _run(payload, tmp_path)

    assert rule.failure in str(error.value), f"{rule.name}: expected {rule.failure!r}, got {error.value!r}"


def test_the_rule_block_is_rendered_from_the_table(tmp_path) -> None:
    prompt = _prompt(tmp_path)

    assert render_rules() in prompt
    assert len(CROSS_FIELD_RULES) == len(set(rule.name for rule in CROSS_FIELD_RULES))


# --------------------------------------------------------------------------- #
# Documented defaults: the prompt's promise is the decoder's behaviour.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("key", sorted(PROMPT_DEFAULTS), ids=lambda key: key)
def test_a_documented_default_is_announced_beside_its_field(tmp_path, key) -> None:
    prompt = _prompt(tmp_path)
    # The prompt is wrapped prose, so the comparison runs on flattened text and
    # stops at the field's own separator: the default has to be stated in this
    # field's sentence, not somewhere else in the list.
    flat = " ".join(prompt.split())
    pattern = rf"{re.escape(key)}\b[^;]{{0,200}}?default {re.escape(_default_text(key))}"

    assert key in prompt, f"{key} is never mentioned in the prompt"
    assert re.search(pattern, flat), f"{key}: the prompt does not state its default ({_default_text(key)})"


@pytest.mark.parametrize("key", sorted(PROMPT_DEFAULTS), ids=lambda key: key)
def test_a_null_field_takes_its_default_instead_of_crashing(tmp_path, key) -> None:
    """A JSON null is "not provided", never an ``int(None)`` TypeError."""

    payload = {**_compliant(), key: None}
    try:
        _run(payload, tmp_path)
    except ValueError as error:  # pragma: no cover - only for fields with no default
        assert key in str(error.value), f"{key}: the refusal does not name the field: {error}"


def test_a_null_whole_number_field_is_a_default_and_not_a_crash(tmp_path) -> None:
    """The three numeric keys that used to reach ``int()`` with a None."""

    payload = {
        **_compliant(),
        "signal_winsorize_min_samples": None,
        "holding_buffer_max_extra": None,
        "signal_lag": None,
    }
    candidate = _run(payload, tmp_path)

    assert candidate.signal.winsorize_min_samples == 1
    assert candidate.composition.holding_buffer_max_extra == 0
    assert candidate.backtest.signal_lag == 1


def test_a_null_gate_layer_field_is_readable(tmp_path) -> None:
    accepted = _run(
        {**_compliant(), "gating_layers": [{"factor": "a", "direction": "top", "quantile": 0.5, "min_pass": None}]},
        tmp_path,
    )
    assert accepted.gating.layers[0].min_pass == 1

    with pytest.raises(ValueError) as error:
        _run({**_compliant(), "gating_layers": [{"factor": "a", "direction": "top", "quantile": None}]}, tmp_path)
    assert "quantile" in str(error.value)


def test_a_null_integer_for_a_passthrough_field_does_not_truncate_silently(tmp_path) -> None:
    """A non-whole value fails closed in the spec instead of being truncated."""

    with pytest.raises(ValueError, match="winsorize_min_samples must be a whole number"):
        _run({**_compliant(), "signal_winsorize_min_samples": 2.5}, tmp_path)

    with pytest.raises(ValueError, match="signal_lag must be a whole number"):
        _run({**_compliant(), "signal_lag": 1.5}, tmp_path)


# --------------------------------------------------------------------------- #
# The book-size vocabulary is one constant for both arms of the search.
# --------------------------------------------------------------------------- #


def test_the_search_ladder_and_the_proposal_vocabulary_are_one_constant() -> None:
    engine = LLMStrategyProposalEngine(_StubBackend(_compliant()))

    assert actions_module.TOP_N_LADDER == BOOK_SIZE_RUNGS
    assert engine.book_size_rungs == BOOK_SIZE_RUNGS
    assert ROOT_TOP_N in BOOK_SIZE_RUNGS


def test_the_ladder_can_walk_off_every_book_size_the_proposal_may_name() -> None:
    """A proposal names a rung, so the ladder's next move is always a move."""

    for rung in BOOK_SIZE_RUNGS:
        widened = actions_module._replace(actions_module.TOP_N_LADDER, rung, forward=True)
        narrowed = actions_module._replace(actions_module.TOP_N_LADDER, rung, forward=False)
        assert widened is not actions_module._EXHAUSTED or narrowed is not actions_module._EXHAUSTED


def test_a_book_size_between_the_rungs_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError) as error:
        _run({**_compliant(), "top_n": 30}, tmp_path)

    message = str(error.value)
    assert "top_n must be one of the book sizes the search holds" in message
    for rung in BOOK_SIZE_RUNGS:
        assert str(rung) in message


# --------------------------------------------------------------------------- #
# The prompt's vocabulary is the validators' vocabulary.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("constant", "expected"),
    [
        (SCORE_TRANSFORM_KINDS, SCORE_TRANSFORM_KINDS),
        (TRANSFORM_KINDS, TRANSFORM_KINDS),
        (STANDARDIZE_KINDS, STANDARDIZE_KINDS),
        (MISSING_VALUE_POLICIES, MISSING_VALUE_POLICIES),
        (INTERACTION_KINDS, INTERACTION_KINDS),
        (RISK_PARITY_SHRINKAGE_KINDS, RISK_PARITY_SHRINKAGE_KINDS),
        (GATE_DIRECTIONS, GATE_DIRECTIONS),
    ],
    ids=lambda value: getattr(value, "__name__", "members"),
)
def test_the_prompt_renders_each_enum_from_the_validators_constant(tmp_path, constant, expected) -> None:
    prompt = _prompt(tmp_path)

    for member in expected:
        assert member in prompt, f"{member} is missing from the prompt vocabulary"


def test_the_prompt_does_not_announce_a_default_the_validator_requires(tmp_path) -> None:
    """``vol_target_window`` has no default: the validator demands it outright."""

    prompt = _prompt(tmp_path)

    assert "vol_target_window" in prompt
    assert "vol_target_window: integer >= 2 (default" not in prompt
    with pytest.raises(ValueError) as error:
        _run({**_compliant(), "vol_target_annual": 0.2}, tmp_path)
    assert "vol_target_window is required when vol_target_annual is provided" in str(error.value)


def test_the_staged_priority_default_is_the_one_the_prompt_states(tmp_path) -> None:
    """The prompt used to promise ``score`` while the validator resolved ``weight``."""

    prompt = _prompt(tmp_path)
    candidate = _run({**_compliant(), "staged_max_days": 3}, tmp_path)

    assert candidate.backtest.staged_priority == "weight"
    assert "defaulting to weight" in prompt


# --------------------------------------------------------------------------- #
# The four failure classes from the live run, as named regressions.
# --------------------------------------------------------------------------- #


def test_the_live_run_failures_are_all_readable_refusals_now(tmp_path) -> None:
    """Each of the three refusals the production run hit, message and all."""

    # 1. risk_parity parameters without the weighting: the message names them.
    with pytest.raises(ValueError) as risk:
        _run({**_compliant(), "weighting": "equal", "risk_parity_shrinkage": 0.5}, tmp_path)
    assert "require the risk_parity weighting" in str(risk.value)
    assert "risk_parity_shrinkage" in str(risk.value)

    # 2. A null integer field: a refusal that names the field, not a TypeError.
    with pytest.raises(ValueError) as library:
        _run({**_compliant(), "top_n": None}, tmp_path)
    assert "top_n" in str(library.value)
    assert not isinstance(library.value, TypeError)

    # 3. holding_buffer_retain above holding_buffer_entry.
    with pytest.raises(ValueError) as buffer:
        _run({**_compliant(), "holding_buffer_entry": 0.3, "holding_buffer_retain": 0.5}, tmp_path)
    assert "holding_buffer_retain must not exceed holding_buffer_entry" in str(buffer.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("risk_parity_budgets", {"600000.SH": 0.5}),
        ("risk_parity_window", 30),
        ("risk_parity_shrinkage_kind", "none"),
        ("risk_parity_shrinkage", 0.5),
        ("risk_parity_tolerance", 1e-6),
    ],
)
def test_every_field_the_risk_parity_guard_reads_is_named_in_its_rule(tmp_path, field, value) -> None:
    """The guard fires for five fields; the rule has to name all five.

    ``risk_parity_tolerance`` was in the guard's field set and missing from the
    rule's sentence, so a proposal that only echoed the prompt's key list could
    be refused with a message naming a field the rule never mentioned.
    """

    rule = rules_by_name()["risk_parity_linkage"]

    with pytest.raises(ValueError) as error:
        _run({**_compliant(), field: value}, tmp_path)

    assert field in str(error.value), f"the refusal does not name {field}: {error.value}"
    assert field in rule.prompt, f"the rule sentence never names {field}"
