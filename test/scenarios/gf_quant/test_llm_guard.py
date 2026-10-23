"""Plan 6.4's three model-call guards, and the wiring that installs them once.

Every test here runs against a backend that records what it was asked, so the
assertions are about counting, waiting and reuse rather than about any model's
answer.  Two of them are deliberately about *the numbers the plan fixed*: the
ceiling is 200 calls per round and a round is one invocation, so one test drives
exactly 200 calls and expects the 201st to be refused.  A ceiling nobody checks
is a comment.

The timeout is 300 seconds in production and tens of milliseconds here.  The
plan asked for 120; the user raised it to 300 after measuring 80-275 s calls
with a mean near 97, because 120 would have cut healthy calls.  The constant is
asserted below so the raised number cannot drift back unnoticed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from rdagent.scenarios.gf_quant.strategy.proposal import LLMStrategyProposalEngine
from rdagent.scenarios.gf_quant.strategy.search.factor_agent import FactorAgent
from rdagent.scenarios.gf_quant.strategy.search.llm_guard import (
    CACHE_FILENAME_PREFIX,
    DEFAULT_CALL_LIMIT,
    DEFAULT_CALL_TIMEOUT_SECONDS,
    LlmCallLimitExceeded,
    LlmCallTimeout,
    LlmGuard,
    prompt_digest,
)
from rdagent.scenarios.gf_quant.strategy.search.runner import (
    _resolve_agent_backend,
    build_agent_proposal_source,
)


class _Script:
    """A backend that answers deterministically and remembers the questions.

    ``delay`` makes one call slow enough for the timeout test to be about the
    guard's deadline rather than about the machine's speed.
    """

    def __init__(self, *, delay: float = 0.0, reply: str | None = None) -> None:
        self.delay = float(delay)
        self.reply = reply
        self.prompts: list[str] = []
        self.temperatures: list[Any] = []

    def _answer(self, user_prompt: str, temperature: Any) -> str:
        self.prompts.append(user_prompt)
        self.temperatures.append(temperature)
        if self.delay:
            time.sleep(self.delay)
        return self.reply if self.reply is not None else f"reply to {user_prompt}"

    def create(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        temperature: float | None = None,
        **_kwargs: Any,
    ) -> str:
        return self._answer(user_prompt, temperature)

    def build_messages_and_create_chat_completion(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        temperature: float | None = None,
        json_mode: bool = True,
        **_kwargs: Any,
    ) -> str:
        return self._answer(user_prompt, temperature)


# ---- the ceiling ------------------------------------------------------------


def test_the_ceiling_is_the_plans_two_hundred_calls_per_round() -> None:
    """The plan's number, and a round is one invocation.

    The loop drives the ceiling itself rather than asserting the constant alone:
    a limit moved to 1000 leaves the loop with 800 calls of headroom and no
    refusal to observe, which is what the plan's arithmetic forbids.
    """

    assert DEFAULT_CALL_LIMIT == 200, "plan 6.4 sets the round's ceiling at 200 calls"
    backend = _Script()
    guard = LlmGuard(backend)

    for index in range(200):
        assert guard.create(user_prompt=f"q{index}", system_prompt="s") == f"reply to q{index}"
    assert guard.calls == 200
    assert len(backend.prompts) == 200

    with pytest.raises(LlmCallLimitExceeded) as caught:
        guard.create(user_prompt="one too many", system_prompt="s")

    assert caught.value.used == 200
    assert caught.value.limit == 200
    payload = guard.as_payload()
    assert payload["hit_limit"] is True, "a round that used every call is out of budget"
    assert payload["limit_hits"] == 1
    assert len(backend.prompts) == 200, "the refused call must never reach the model"


def test_a_round_that_stops_short_of_the_ceiling_says_it_never_touched_it() -> None:
    guard = LlmGuard(_Script(), call_limit=5)
    guard.create(user_prompt="q", system_prompt="s")
    payload = guard.as_payload()
    assert payload["calls"] == 1
    assert payload["hit_limit"] is False
    assert payload["limit_hits"] == 0


# ---- the prompt cache -------------------------------------------------------


def test_the_same_prompt_inside_a_round_is_paid_for_once() -> None:
    backend = _Script()
    guard = LlmGuard(backend)

    first = guard.create(user_prompt="q", system_prompt="s", temperature=0.5)
    second = guard.create(user_prompt="q", system_prompt="s", temperature=0.5)

    assert first == second == "reply to q"
    assert backend.prompts == ["q"], "the second identical prompt must not reach the backend"
    payload = guard.as_payload()
    assert payload["calls"] == 1
    assert payload["cache_hits"] == 1
    assert payload["cache_misses"] == 1
    assert payload["cache_entries"] == 1


def test_the_same_prompt_at_another_temperature_is_another_question() -> None:
    """A cache keyed without the sampling parameters answers a question nobody asked.

    The two calls differ only in temperature, and the second must reach the
    backend: returning the first answer would put a 0.2 reply in the 0.8 slot.
    """

    backend = _Script()
    guard = LlmGuard(backend)

    guard.create(user_prompt="q", system_prompt="s", temperature=0.2)
    guard.create(user_prompt="q", system_prompt="s", temperature=0.8)

    # The production shape as well: the agents reach the backend through
    # ``build_messages_and_create_chat_completion``, so a key that dropped the
    # temperature there would be the defect a real run suffers.
    guard.build_messages_and_create_chat_completion(user_prompt="q2", system_prompt="s", temperature=0.2)
    guard.build_messages_and_create_chat_completion(user_prompt="q2", system_prompt="s", temperature=0.8)

    assert backend.prompts == ["q", "q", "q2", "q2"]
    assert backend.temperatures == [0.2, 0.8, 0.2, 0.8]
    assert guard.as_payload()["cache_hits"] == 0


def test_the_digest_covers_the_system_prompt_the_user_prompt_and_the_parameters() -> None:
    base = prompt_digest("system", "user", {"temperature": 0.5})
    assert base != prompt_digest("other system", "user", {"temperature": 0.5})
    assert base != prompt_digest("system", "other user", {"temperature": 0.5})
    assert base != prompt_digest("system", "user", {"temperature": 0.6})
    assert base == prompt_digest("system", "user", {"temperature": 0.5})


def test_a_new_guard_for_the_same_round_reads_the_answers_already_paid_for(tmp_path: Path) -> None:
    """The cache file is the round's, so a resumed process does not buy them twice."""

    backend = _Script()
    first = LlmGuard(backend, cache_dir=tmp_path, round_id="search_aaa")
    first.create(user_prompt="q", system_prompt="s")
    cache_path = Path(str(first.as_payload()["cache_path"]))
    assert cache_path.name == f"{CACHE_FILENAME_PREFIX}search_aaa.jsonl"

    second = LlmGuard(backend, cache_dir=tmp_path, round_id="search_aaa")
    assert second.as_payload()["cache_entries"] == 1
    assert second.create(user_prompt="q", system_prompt="s") == "reply to q"

    assert backend.prompts == ["q"]
    assert second.calls == 0, "a cache hit must not spend a call against the ceiling"
    assert second.as_payload()["cache_hits"] == 1


def test_a_later_round_does_not_read_the_previous_rounds_answers(tmp_path: Path) -> None:
    """Two rounds are two experiments; a continuation starts with an empty cache."""

    backend = _Script()
    LlmGuard(backend, cache_dir=tmp_path, round_id="search_first").create(user_prompt="q", system_prompt="s")
    second = LlmGuard(backend, cache_dir=tmp_path, round_id="search_second")
    second.create(user_prompt="q", system_prompt="s")

    assert backend.prompts == ["q", "q"]
    assert second.as_payload()["cache_hits"] == 0


def test_the_cache_file_holds_the_digest_and_the_reply_and_no_prompt_text(tmp_path: Path) -> None:
    backend = _Script(reply="ok")
    guard = LlmGuard(backend, cache_dir=tmp_path, round_id="search_aaa")
    guard.create(user_prompt="a prompt nobody should find in a log", system_prompt="s")

    written = Path(str(guard.as_payload()["cache_path"])).read_text(encoding="utf-8").splitlines()
    assert len(written) == 1
    record = json.loads(written[0])
    assert record["key"] == prompt_digest("s", "a prompt nobody should find in a log", {})
    assert record["response"] == "ok"
    assert "a prompt nobody should find in a log" not in written[0]


def test_a_torn_last_line_is_skipped_rather_than_failing_the_round(tmp_path: Path) -> None:
    """A process killed mid-write leaves half a line; the answers above it still count."""

    backend = _Script()
    first = LlmGuard(backend, cache_dir=tmp_path, round_id="search_aaa")
    first.create(user_prompt="q", system_prompt="s")
    cache_path = Path(str(first.as_payload()["cache_path"]))
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "half", "respo')

    second = LlmGuard(backend, cache_dir=tmp_path, round_id="search_aaa")
    assert second.as_payload()["cache_entries"] == 1
    assert second.create(user_prompt="q", system_prompt="s") == "reply to q"
    assert backend.prompts == ["q"]


# ---- the per-call ceiling ---------------------------------------------------


def test_the_timeout_is_three_hundred_seconds_and_not_the_plans_one_twenty() -> None:
    """Measured calls run 80-275 s here; 120 would cut healthy ones.

    The user set 300 after those measurements.  Asserted because the plan still
    says 120 and a later reader would otherwise "fix" this back.
    """

    assert DEFAULT_CALL_TIMEOUT_SECONDS == 300.0


def test_a_call_that_overruns_stops_the_wait_and_keeps_the_count() -> None:
    """The deadline stops the wait; it does not stop the call.

    The worker thread cannot be killed, so the backend still records the prompt.
    What the guard owes the round is a recorded failure instead of a hang, and a
    reply that is not cached as if it had arrived in time.
    """

    backend = _Script(delay=0.4)
    guard = LlmGuard(backend, timeout=0.05)

    started = time.monotonic()
    with pytest.raises(LlmCallTimeout) as caught:
        guard.create(user_prompt="slow", system_prompt="s")
    waited = time.monotonic() - started

    assert waited < 0.3, "the guard waited for the call instead of for its own deadline"
    assert caught.value.timeout == 0.05
    payload = guard.as_payload()
    assert payload["timeouts"] == 1
    assert payload["calls"] == 1, "the call was made, so it is counted against the ceiling"
    assert payload["cache_entries"] == 0, "a reply that never arrived must not be cached"

    time.sleep(0.5)  # let the abandoned thread finish before reading what it did
    assert backend.prompts == ["slow"], "the guard cannot unsend what it already sent"


def test_a_call_that_answers_inside_the_deadline_is_returned_untouched() -> None:
    guard = LlmGuard(_Script(delay=0.01), timeout=5.0)
    assert guard.create(user_prompt="q", system_prompt="s") == "reply to q"
    assert guard.as_payload()["timeouts"] == 0


# ---- what the guard forwards and what it refuses to leak --------------------


def test_everything_but_the_two_call_shapes_is_the_backends_own() -> None:
    backend = _Script()
    backend.settings = {"model": "scripted"}
    guard = LlmGuard(backend)

    assert guard.settings == {"model": "scripted"}

    with pytest.raises(AttributeError):
        guard._not_forwarded  # noqa: B018 - the point is that it raises


def test_the_two_call_shapes_are_counted_separately() -> None:
    backend = _Script()
    guard = LlmGuard(backend)

    guard.create(user_prompt="a", system_prompt="s")
    guard.build_messages_and_create_chat_completion(user_prompt="b", system_prompt="s", json_mode=True, temperature=0.7)

    payload = guard.as_payload()
    assert payload["calls"] == 2
    assert payload["calls_by_method"] == {"create": 1, "build_messages_and_create_chat_completion": 1}


def test_the_refusal_names_the_count_and_the_digest_and_never_the_prompt() -> None:
    """An exception travels into logs and reports; the prompt must not."""

    guard = LlmGuard(_Script(), call_limit=1)
    guard.create(user_prompt="THE SECRET PROMPT", system_prompt="s")

    with pytest.raises(LlmCallLimitExceeded) as caught:
        guard.create(user_prompt="THE SECRET PROMPT, again", system_prompt="s")

    message = str(caught.value)
    assert "THE SECRET PROMPT" not in message
    assert caught.value.digest[:12] in message


def test_a_limit_below_one_and_a_deadline_at_zero_are_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        LlmGuard(_Script(), call_limit=0)
    with pytest.raises(ValueError):
        LlmGuard(_Script(), timeout=0)


# ---- the wiring: one guard, every agent -------------------------------------


def test_the_resolved_backend_carries_the_rounds_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _Script()
    monkeypatch.setattr("rdagent.oai.llm_utils.APIBackend", lambda: backend)

    guard = _resolve_agent_backend(cache_dir=tmp_path / "llm_cache", round_id="search_abc")

    assert isinstance(guard, LlmGuard), "the production path has to come back guarded"
    assert guard._backend is backend
    payload = guard.as_payload()
    assert payload["round_id"] == "search_abc"
    assert Path(str(payload["cache_path"])).name == f"{CACHE_FILENAME_PREFIX}search_abc.jsonl"


def test_the_chain_hands_the_same_guard_to_every_agent_it_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Five agents, one count.

    All five are checked by identity: the three the chain builds itself and the
    two the caller passes in.  Two of the built clients are then made to call, so
    the sharing is shown by the single counter moving twice rather than by the
    attribute being the same object -- a per-agent guard would leave this one at
    zero while the run looked healthy.

    The calls arrive as ``build_messages_and_create_chat_completion`` because
    that is the shape ``intuition._ClientAdapter`` forwards to; the guard's own
    ``create`` exists for a backend whose only call shape is a plain callable.
    """

    backend = _Script()
    monkeypatch.setattr("rdagent.oai.llm_utils.APIBackend", lambda: backend)
    guard = _resolve_agent_backend(cache_dir=tmp_path / "llm_cache", round_id="search_abc")
    assert isinstance(guard, LlmGuard)

    factor_agent = FactorAgent(backend=guard, catalog=None)  # type: ignore[arg-type]
    strategy_engine = LLMStrategyProposalEngine(api_backend=guard)
    source, _ = build_agent_proposal_source(
        factor_agent=factor_agent,
        strategy_engine=strategy_engine,
        context_factory=None,
        run_frequency="monthly",
        directions={},
        backend=guard,
        memory_path=tmp_path / "intuition.sqlite",
        data_families=(),
        run_id="search_abc",
    )

    assert source.intuition_agent.client.backend is guard
    assert source.novelty_agent.client._adapter.backend is guard
    assert source.critique_agent.client.backend is guard
    assert source.factor_agent.backend is guard
    assert source.strategy_engine.api_backend is guard

    # And behaviourally: two different agents' calls land on the one counter.
    source.intuition_agent.client.create(user_prompt="intuition", system_prompt="s")
    source.critique_agent.client.create(user_prompt="critique", system_prompt="s")

    payload = guard.as_payload()
    assert payload["calls"] == 2, "each agent must not have its own guard"
    assert payload["calls_by_method"] == {"build_messages_and_create_chat_completion": 2}
    assert backend.prompts == ["intuition", "critique"]
