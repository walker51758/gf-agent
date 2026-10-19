"""The intuition layer's two temperatures have to reach the backend call.

Plan 4.4 asks for two different values: generation at 1.2 so the root varies
across rounds, and the novelty judge at 0.2 so the same pair gets the same
verdict twice.  Those numbers mean nothing unless they appear in the arguments
of the transport function, so that is what is asserted here.

There are two seams and both are pinned:

* :class:`IntuitionAgent` / :func:`judge_backend` must put the numbers into the
  call.  A recording backend says so.
* ``LiteLLMSettings``' ``complete_kwargs`` always carries a ``temperature``
  key, so a caller that passes one collides on ``**complete_kwargs``.  The
  backend folds the caller's value in before calling ``completion``; a stubbed
  ``completion`` says so, and a second assertion keeps the *default* untouched
  for every caller that says nothing.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    INTUITION_TEMPERATURE,
    IntuitionAgent,
    judge_backend,
)

JUDGE_TEMPERATURE = 0.2


def _payload(index: int) -> dict:
    return {
        "title": f"存货周转与毛利率背离的第{index}号直觉",
        "thesis": f"第{index}号：存货周转天数上升时，毛利率的下滑往往先于分析师下修出现。",
        "mechanism": f"分析师跟踪存在时滞，库存上升的公司不会立刻被下调预期。{index}",
        "mechanism_tags": ["inventory_cycle", "info_diffusion"],
        "signal_source": "财务报表与价格",
        "signal_horizon_days": 60,
        "universe": "全部 A 股",
        "direction": "long_short",
        "failure_mode": "在库存上升的样本里，下修与毛利率下滑同时发生即为反证。",
    }


class _RecordingBackend:
    """A backend that records every call and returns a valid batch."""

    def __init__(self, *, verdict: dict | None = None, count: int = 5) -> None:
        self.temperatures: list[float | None] = []
        self.calls = 0
        self.verdict = verdict
        self.count = count

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        self.calls += 1
        self.temperatures.append(temperature)
        if self.verdict is not None:
            return json.dumps(self.verdict, ensure_ascii=False)
        return json.dumps([_payload(index) for index in range(self.count)], ensure_ascii=False)


# --- the callers ------------------------------------------------------------


def test_generation_asks_for_the_round_temperature() -> None:
    backend = _RecordingBackend()
    IntuitionAgent(backend=backend).generate()
    assert backend.temperatures == [INTUITION_TEMPERATURE]
    assert INTUITION_TEMPERATURE == pytest.approx(1.2)


def test_a_structural_retry_keeps_the_round_temperature() -> None:
    # The retry is the same request with feedback attached; it must not drift
    # to the default just because it is the second call.
    backend = _RecordingBackend(verdict={"not": "a list"})
    IntuitionAgent(backend=backend).generate()
    assert backend.temperatures == [INTUITION_TEMPERATURE, INTUITION_TEMPERATURE]


def test_the_judge_asks_for_the_low_temperature() -> None:
    backend = _RecordingBackend(verdict={"verdicts": []})
    judge_backend(backend)(user_prompt="查重", system_prompt="judge")
    assert backend.temperatures == [JUDGE_TEMPERATURE]


def test_the_judge_temperature_is_adjustable_but_records_what_it_used() -> None:
    # ``judge_backend`` exposes the value as an argument; whatever is passed is
    # what arrives, so a caller cannot silently get the default.
    backend = _RecordingBackend(verdict={"verdicts": []})
    judge_backend(backend, temperature=0.05)(user_prompt="查重", system_prompt="judge")
    assert backend.temperatures == [0.05]


def test_generation_and_the_judge_do_not_share_one_number() -> None:
    # If somebody collapses the two constants into one, this is the test that
    # notices without having to reason about either value.
    generating = _RecordingBackend()
    judging = _RecordingBackend(verdict={"verdicts": []})
    IntuitionAgent(backend=generating).generate()
    judge_backend(judging)(user_prompt="查重", system_prompt="judge")
    assert generating.temperatures != judging.temperatures


# --- the transport ----------------------------------------------------------


class _FakeResponse:
    """The slice of a completion response the backend reads."""

    def __init__(self, content: str) -> None:
        message = types.SimpleNamespace(content=content)
        self.choices = [types.SimpleNamespace(message=message, finish_reason="stop")]


@pytest.fixture()
def litellm_backend(monkeypatch: pytest.MonkeyPatch):
    """A real ``LiteLLMAPIBackend`` whose ``completion`` is replaced by a recorder.

    The token and cost counters are stubbed as well: the assertions are about
    the arguments of ``completion``, and letting the real tokenizer run would
    need a network model lookup without testing anything this file cares about.
    """

    module = pytest.importorskip("rdagent.oai.backend.litellm")
    recorded: list[dict] = []

    def fake_completion(**kwargs):
        recorded.append(kwargs)
        return _FakeResponse(json.dumps([_payload(index) for index in range(5)], ensure_ascii=False))

    monkeypatch.setattr(module, "completion", fake_completion)
    monkeypatch.setattr(module, "completion_cost", lambda **_: 0.0, raising=False)
    monkeypatch.setattr(module, "token_counter", lambda **_: 1, raising=False)
    monkeypatch.setattr(module.LITELLM_SETTINGS, "chat_stream", False, raising=False)
    monkeypatch.setattr(module.LITELLM_SETTINGS, "log_llm_chat_content", False, raising=False)
    return module, recorded


def _backend(module):
    """A backend instance wired to the module's (stubbed) settings."""

    return module.LiteLLMAPIBackend()


def test_the_backend_accepts_an_explicit_temperature(litellm_backend) -> None:
    # Without the fold in ``_create_chat_completion_inner_function`` this call
    # raises ``TypeError: got multiple values for keyword argument
    # 'temperature'`` -- ``get_complete_kwargs`` always supplies one.
    module, recorded = litellm_backend
    backend = module.LiteLLMAPIBackend()
    backend._create_chat_completion_inner_function(
        messages=[{"role": "user", "content": "hi"}],
        temperature=INTUITION_TEMPERATURE,
    )
    assert recorded, "completion was never called"
    assert recorded[-1]["temperature"] == pytest.approx(INTUITION_TEMPERATURE)


def test_the_backend_keeps_the_settings_temperature_when_none_is_passed(litellm_backend) -> None:
    # The fold must not turn the caller's silence into ``None``: every other
    # agent in the repository relies on ``chat_temperature`` surviving.
    module, recorded = litellm_backend
    backend = module.LiteLLMAPIBackend()
    backend._create_chat_completion_inner_function(messages=[{"role": "user", "content": "hi"}])
    configured = backend.get_complete_kwargs()["temperature"]
    assert recorded[-1]["temperature"] == configured
    assert recorded[-1]["temperature"] is not None


def test_the_round_temperature_reaches_the_transport(litellm_backend) -> None:
    # End to end through the same adapter the production wiring uses: the value
    # 1.2 has to appear in the arguments of ``completion`` itself.
    module, recorded = litellm_backend
    backend = module.LiteLLMAPIBackend()
    IntuitionAgent(backend=backend).generate()
    temperatures = [call["temperature"] for call in recorded]
    assert temperatures and all(value == pytest.approx(INTUITION_TEMPERATURE) for value in temperatures)


def test_the_judge_temperature_reaches_the_transport(litellm_backend) -> None:
    module, recorded = litellm_backend
    backend = module.LiteLLMAPIBackend()
    judge_backend(backend)(user_prompt="查重", system_prompt="judge")
    assert recorded and recorded[-1]["temperature"] == pytest.approx(JUDGE_TEMPERATURE)
