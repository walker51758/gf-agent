"""改道链路的真多轮：两份平行历史、引述写法、缓存键、护栏旁路。

这里测的不是「有没有把参数传下去」，而是四件容易在别处悄悄失效的事：

* 历史真的到了后端，而且每轮只占两条消息——底座默认只留 10 条，五次重写要
  正好用满、一条不丢（每轮四条就只装得下两轮）；
* 直觉侧与查重侧各带自己的系统提示词与温度，对方的话只以引述形式出现；
* ``nearest_id`` 在直觉侧被解析成标题（裸 id 模型读不懂）；
* 缓存键包含历史，护栏旁路不涨 ``calls`` 但涨 ``uncounted_calls``。

后端是同一个假对象，两个智能体都从它走，所以「谁收到了什么」可以直接读。
"""

from __future__ import annotations

import json
import re
import time

import pytest

from rdagent.scenarios.gf_quant.strategy.search.intuition import (
    INTUITION_TEMPERATURE,
    IntuitionAgent,
    judge_backend,
    parse_intuitions,
)
from rdagent.scenarios.gf_quant.strategy.search.llm_guard import (
    LlmCallTimeout,
    LlmGuard,
    prompt_digest,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import (
    IntuitionMemory,
    NoveltyAgent,
    _JUDGE_SYSTEM,
    default_context_message_limit,
)
from rdagent.scenarios.gf_quant.strategy.search import report as report_module
from rdagent.scenarios.gf_quant.strategy.search.embedding import MAX_BATCH_SIZE, draft_text


# --- fixtures ----------------------------------------------------------------


def _payload(index: int) -> dict[str, object]:
    return {
        "title": f"第{index}号直觉：存货周转与毛利率背离",
        "thesis": f"第{index}号论点：库存上升而毛利率下滑时，分析师下修往往滞后一个季度。",
        "mechanism": f"分析师跟踪存在时滞，库存上升的公司不会立刻被下调预期。序号{index}",
        "mechanism_tags": ["inventory_cycle", "info_diffusion"],
        "signal_source": "财务报表与价格",
        "signal_horizon_days": 60,
        "universe": "全部 A 股",
        "direction": "long_short",
        "failure_mode": "库存上升样本里下修与毛利率下滑同时发生即为反证。",
    }


def _drafts(count: int = 5):
    return parse_intuitions(json.dumps([_payload(index) for index in range(count)], ensure_ascii=False))


def _rewrites(count: int):
    made = []
    for index in range(count):
        payload = _payload(0)
        payload["title"] = f"限电窗口下的高耗能行业毛利压缩（第{index}次改道）"
        payload["thesis"] = f"第{index}次改道：限电政策集中落地时，高耗能企业的产量与毛利先于分析师下调出现压缩。"
        payload["mechanism"] = f"第{index}次改道：政策冲击沿用电成本传导，卖方对产能利用率的修订滞后于公告。"
        payload["mechanism_tags"] = ["policy_and_regulation", "seasonality"]
        payload["signal_source"] = "行业用电与财务报表"
        (draft,) = parse_intuitions(json.dumps([payload], ensure_ascii=False))
        made.append(draft)
    return made


class _HashEmbedder:
    """Deterministic unit vectors, no network; see ``test_search_embedding``."""

    def __init__(self, *, dimensions: int = 64) -> None:
        self.model = "fake-embedding"
        self.dimensions = dimensions
        self.batch_size = MAX_BATCH_SIZE
        self.calls = 0

    def vector(self, text: str) -> list[float]:
        import hashlib

        import numpy as np

        seed = int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16], 16)
        raw = np.random.default_rng(seed).normal(size=self.dimensions)
        return (raw / np.linalg.norm(raw)).tolist()

    def embed(self, texts):
        self.calls += 1
        return [self.vector(text) for text in texts]

    def as_payload(self) -> dict:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
            "calls": self.calls,
            "batches": self.calls,
            "texts_sent": 0,
            "cache_hits": 0,
            "retries": 0,
            "failures": 0,
            "last_error": "",
            "reason": None,
        }


# --- doubles -----------------------------------------------------------------


class _Backend:
    """One backend for both agents; every call is recorded with its history.

    ``verdicts`` has one entry per judge call (a verdict applied to every draft
    in that prompt, or a mapping id -> verdict); ``nearest`` likewise, as a bare
    id applied to every duplicate or a mapping.  Draft ids are read out of the
    prompt because a rewritten draft's id is salted by the parser -- the real
    model reads them off the prompt too.
    """

    def __init__(self, *, redirects, verdicts, nearest=()) -> None:
        self.redirects = list(redirects)
        self.verdicts = list(verdicts)
        self.nearest = list(nearest)
        self.calls: list[dict] = []

    def build_messages_and_create_chat_completion(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        former_messages=None,
        temperature=None,
        json_mode: bool = True,
        **_: object,
    ) -> str:
        record = {
            "prompt": user_prompt,
            "system": system_prompt,
            "former_messages": [dict(message) for message in (former_messages or ())],
            "temperature": temperature,
        }
        if "判定口径" in user_prompt:
            self.calls.append({**record, "kind": "judge"})
            assert self.verdicts, "judge called more times than scripted"
            step = self.verdicts.pop(0)
            nearest = self.nearest.pop(0) if self.nearest else ""
            ids = re.findall(r"草稿 \d+（id=([^）]+)）", user_prompt)
            assert ids, "the judge prompt shows no draft block"
            entries = []
            for intuition_id in ids:
                verdict = step if isinstance(step, str) else step.get(intuition_id, "novel")
                if isinstance(nearest, str):
                    target = nearest if verdict == "duplicate" else ""
                else:
                    target = nearest.get(intuition_id, "") if verdict == "duplicate" else ""
                entries.append(
                    {
                        "intuition_id": intuition_id,
                        "verdict": verdict,
                        "nearest_id": target,
                        "reason": "同机制",
                        "steer": "换一个机制族" if verdict == "duplicate" else "",
                    }
                )
            reply = json.dumps(entries, ensure_ascii=False)
            self.calls[-1]["reply"] = reply
            return reply
        self.calls.append({**record, "kind": "intuition"})
        assert self.redirects, "the intuition agent was asked for more rewrites than scripted"
        reply = json.dumps([self.redirects.pop(0).as_payload()], ensure_ascii=False)
        self.calls[-1]["reply"] = reply
        return reply

    def of_kind(self, kind: str) -> list[dict]:
        return [call for call in self.calls if call["kind"] == kind]


def _memory(tmp_path) -> IntuitionMemory:
    return IntuitionMemory(tmp_path / "intuitions.sqlite")


def _wire(
    memory,
    backend: _Backend,
    *,
    embedder=None,
    run_id: str = "run1",
    context_message_limit: int | None = None,
) -> NoveltyAgent:
    intuition_agent = IntuitionAgent(backend=backend)
    agent = NoveltyAgent(
        memory,
        client=judge_backend(backend),
        regenerate=lambda draft, *, former_messages=None: intuition_agent.rewrite(
            [(0, draft)], former_messages=former_messages
        ),
        run_id=run_id,
        embedder=embedder or _HashEmbedder(),
        context_message_limit=context_message_limit,
    )
    return agent


def _historical(memory, index: int = 4):
    (draft,) = parse_intuitions(json.dumps([_payload(index)], ensure_ascii=False))
    memory.record(draft, run_id="run0")
    return draft


# --- ① the history reaches the backend ---------------------------------------


def test_the_former_messages_reach_the_backend(tmp_path) -> None:
    """Two messages per round: the second rewrite gets 2, the third gets 4."""

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    backend = _Backend(redirects=_rewrites(3), verdicts=["duplicate", "duplicate", "duplicate", "novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    rewrites = backend.of_kind("intuition")
    assert len(rewrites) == 3
    assert rewrites[0]["former_messages"] == []
    assert len(rewrites[1]["former_messages"]) == 2
    assert len(rewrites[2]["former_messages"]) == 4
    memory.close()


def test_both_sides_keep_their_own_system_prompt_and_temperature(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(1)
    backend = _Backend(redirects=_rewrites(2), verdicts=["duplicate", "novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    intuition_calls = backend.of_kind("intuition")
    judge_calls = backend.of_kind("judge")
    for call in intuition_calls:
        assert call["system"] != _JUDGE_SYSTEM
        assert call["temperature"] == pytest.approx(INTUITION_TEMPERATURE)
    for call in judge_calls:
        assert call["system"] == _JUDGE_SYSTEM
        assert call["temperature"] == pytest.approx(0.2)
    memory.close()


# --- ② the quotes -------------------------------------------------------------


def test_the_judges_verdict_is_quoted_on_the_intuition_side(tmp_path) -> None:
    """The other agent's JSON never sits in an assistant slot on this side."""

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    backend = _Backend(redirects=_rewrites(2), verdicts=["duplicate", "duplicate", "novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    history = backend.of_kind("intuition")[1]["former_messages"]
    roles = [message["role"] for message in history]
    assert roles == ["user", "assistant"]
    # The verdict is appended to this side's own question, as prose.
    merged = history[0]["content"]
    marker = merged.index("查重智能体说：")
    assert marker > 0, "the quote must follow the rewrite prompt, not replace it"
    assert "重复" in merged[marker:]
    # The judge's raw JSON never appears anywhere on this side: it is quoted in
    # prose, in a user slot, never handed over as the model's own words.
    judge_reply = backend.of_kind("judge")[0]["reply"]
    assert all(judge_reply not in message["content"] for message in history)
    memory.close()


def test_the_nearest_id_is_quoted_as_a_title(tmp_path) -> None:
    """The intuition side must know which mechanism it keeps hitting."""

    memory = _memory(tmp_path)
    historical = _historical(memory)
    drafts = _drafts(1)
    backend = _Backend(
        redirects=_rewrites(2),
        verdicts=["duplicate", "duplicate", "novel"],
        nearest=[{drafts[0].intuition_id: historical.intuition_id}, historical.intuition_id],
    )
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    history = backend.of_kind("intuition")[1]["former_messages"]
    merged = history[0]["content"]
    quote = merged[merged.index("查重智能体说："):]
    assert f"与《{historical.title}》重复" in quote
    # The bare id is unreadable to the intuition side; it must not survive in the
    # quote.  (It legitimately appears in the recall block of the rewrite prompt
    # that the quote is appended to, so the assertion is scoped to the quote.)
    assert historical.intuition_id not in quote
    memory.close()


def test_the_draft_is_quoted_on_the_judge_side(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(3)
    backend = _Backend(redirects=redirects, verdicts=["duplicate", "duplicate", "duplicate", "novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    # The first rewrite's judgement has nothing behind it: the round it belongs to
    # is still in flight.  The second one carries the first round in full.
    judge_calls = backend.of_kind("judge")
    assert judge_calls[1]["former_messages"] == []
    history = judge_calls[2]["former_messages"]
    roles = [message["role"] for message in history]
    assert roles == ["user", "assistant"]
    # Its own previous question, with the draft this side submitted appended.
    assert history[0]["content"].startswith(judge_calls[1]["prompt"])
    quoted = history[0]["content"][len(judge_calls[1]["prompt"]):]
    assert "直觉智能体提交了草稿" in quoted
    assert redirects[0].title in quoted
    assert "论点" in quoted and "机制" in quoted
    # Not the raw payload: no JSON braces in the quoted draft.
    assert "{" not in quoted
    # Its own previous answer sits in the assistant slot, as a conversation should.
    assert json.loads(history[1]["content"])[0]["verdict"] == "duplicate"
    memory.close()


def test_the_history_carries_both_agents_turns_with_roles(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(2)
    backend = _Backend(redirects=redirects, verdicts=["duplicate", "duplicate", "novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    history = backend.of_kind("intuition")[1]["former_messages"]
    assert history[0]["role"] == "user" and "槽位 0" in history[0]["content"]
    assert history[1]["role"] == "assistant"
    draft_reply = json.loads(history[1]["content"])
    assert draft_reply[0]["title"] == redirects[0].title
    memory.close()


# --- ③ isolation and the first call -------------------------------------------


def test_each_slot_has_its_own_history(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(2)
    redirects = _rewrites(3)
    backend = _Backend(
        redirects=redirects,
        verdicts=[
            {drafts[0].intuition_id: "duplicate", drafts[1].intuition_id: "duplicate"},
            "duplicate",
            "novel",
            "novel",
        ],
    )
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    rewrites = backend.of_kind("intuition")
    assert len(rewrites) == 3
    # Slots are resolved one after the other, so the order is: A's first try,
    # A's second try, then B's first try.  A's second try sees exactly one round,
    # and that round is A's own.
    assert redirects[0].title in rewrites[1]["prompt"]
    assert drafts[1].title not in rewrites[1]["prompt"]
    history = rewrites[1]["former_messages"]
    assert len(history) == 2
    assert history[0]["content"].startswith(rewrites[0]["prompt"])
    assert redirects[0].title in history[1]["content"]
    # Cross-slot isolation: nothing of B may appear in A's dialogue.
    whole = "\n".join(message["content"] for message in history)
    assert drafts[1].title not in whole
    assert drafts[1].thesis not in whole
    # B starts with a clean slate: A's dialogue never leaks into it.
    assert rewrites[2]["former_messages"] == []
    assert drafts[1].title in rewrites[2]["prompt"]
    memory.close()


def test_the_batch_judgement_carries_no_history(tmp_path) -> None:
    memory = _memory(tmp_path)
    drafts = _drafts(1)
    backend = _Backend(redirects=_rewrites(1), verdicts=["novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)
    assert backend.of_kind("judge")[0]["former_messages"] == []
    memory.close()


def test_the_rewrites_judgement_lists_the_other_four(tmp_path) -> None:
    """The block is「本批其它草稿」: the other four, not all five.

    The slot's own original is left out of that block -- it is what this rewrite
    is trying to get away from.  It stays a legal ``nearest_id`` because it comes
    in through the recall set, which is where a collision with it shows up.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(5)
    backend = _Backend(
        redirects=_rewrites(1),
        verdicts=[{drafts[0].intuition_id: "duplicate"}, "novel"],
    )
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    rewrite_judgement = backend.of_kind("judge")[1]["prompt"]
    peer_lines = [line for line in rewrite_judgement.splitlines() if line.startswith("  - 草稿（id=")]
    assert len(peer_lines) == 4
    assert all(drafts[0].intuition_id not in line for line in peer_lines)
    for sibling in drafts[1:]:
        assert any(sibling.title in line for line in peer_lines)
    memory.close()


# --- ④ the cache key and the bypass ------------------------------------------


def test_the_cache_key_includes_the_history() -> None:
    base = prompt_digest("system", "user", {"temperature": 0.2})
    with_history = prompt_digest(
        "system",
        "user",
        {"temperature": 0.2},
        [{"role": "user", "content": "第一轮"}, {"role": "assistant", "content": "答"}],
    )
    other_history = prompt_digest(
        "system",
        "user",
        {"temperature": 0.2},
        [{"role": "user", "content": "另一轮"}],
    )
    assert base != with_history
    assert with_history != other_history
    # Same history, same key: the cache must still hit when nothing changed.
    assert with_history == prompt_digest(
        "system",
        "user",
        {"temperature": 0.2},
        [{"role": "user", "content": "第一轮"}, {"role": "assistant", "content": "答"}],
    )


class _Counting:
    def __init__(self) -> None:
        self.calls = 0

    def build_messages_and_create_chat_completion(self, *, user_prompt: str, **_: object) -> str:
        self.calls += 1
        return f"reply {self.calls}"


def test_the_guard_bypass_does_not_touch_the_ceiling() -> None:
    backend = _Counting()
    guard = LlmGuard(backend, call_limit=1)
    guard.build_messages_and_create_chat_completion_uncounted(user_prompt="查重 1", system_prompt="judge")
    guard.build_messages_and_create_chat_completion_uncounted(user_prompt="查重 2", system_prompt="judge")
    assert guard.calls == 0
    assert guard.uncounted_calls == 2
    # The search's own ceiling is untouched: it can still make its one call.
    guard.build_messages_and_create_chat_completion(user_prompt="搜索", system_prompt="factor")
    assert guard.calls == 1
    payload = guard.as_payload()
    assert payload["calls"] == 1
    assert payload["uncounted_calls"] == 2
    assert payload["cache_misses"] == 3


def test_the_bypass_still_applies_the_timeout() -> None:
    class _Slow:
        def build_messages_and_create_chat_completion(self, *, user_prompt: str, **_: object) -> str:
            time.sleep(0.3)
            return "late"

    guard = LlmGuard(_Slow(), timeout=0.05)
    with pytest.raises(LlmCallTimeout):
        guard.build_messages_and_create_chat_completion_uncounted(user_prompt="查重", system_prompt="judge")
    assert guard.timeouts == 1
    assert guard.uncounted_calls == 1


# --- ⑤ the whole loop fits, truncation is the defensive path ------------------


def test_five_rounds_fit_under_the_default_cap_without_truncation(tmp_path) -> None:
    """Five rewrites, all refused: ten messages, nothing dropped.

    This is the shape plan 7b asks for.  Two messages a round is what makes it
    fit -- at four a round the cap holds only two and the third attempt would be
    blind to why the first two failed.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    backend = _Backend(
        redirects=_rewrites(5),
        verdicts=["duplicate"] * 6,
    )
    agent = _wire(memory, backend)
    outcome = agent.ensure_novel(drafts)

    assert default_context_message_limit() >= 10, "the default cap is what the plan counts on"
    lengths = [len(call["former_messages"]) for call in backend.of_kind("intuition")]
    assert lengths == [0, 2, 4, 6, 8]
    context = outcome.dialogue_contexts[0]
    assert context["rounds"] == 5
    assert context["truncated_rounds"] == 0
    assert context["accepted"] is False
    rendered = "\n".join(report_module._round_lines({"contexts": [context]}))
    assert "截断" not in rendered
    memory.close()


def test_truncation_is_recorded_and_the_cap_is_respected(tmp_path) -> None:
    """A smaller cap still drops whole rounds and says how many.

    The default cap cannot trigger this any more, so the guard is exercised
    through the injected limit: four attempts with room for two rounds.
    """

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    backend = _Backend(
        redirects=_rewrites(4),
        verdicts=["duplicate", "duplicate", "duplicate", "duplicate", "novel"],
    )
    agent = _wire(memory, backend, context_message_limit=4)
    outcome = agent.ensure_novel(drafts)

    assert [len(call["former_messages"]) for call in backend.of_kind("intuition")] == [0, 2, 4, 4]
    context = outcome.dialogue_contexts[0]
    assert context["rounds"] == 4
    assert context["truncated_rounds"] == 1
    assert context["accepted"] is True

    rendered = "\n".join(report_module._round_lines({"contexts": [context]}))
    assert "丢弃了最早 1 轮" in rendered
    memory.close()


def test_a_later_round_sees_the_earlier_assistant_text(tmp_path) -> None:
    """End to end: the history is not passed empty."""

    memory = _memory(tmp_path)
    drafts = _drafts(1)
    redirects = _rewrites(2)
    backend = _Backend(redirects=redirects, verdicts=["duplicate", "duplicate", "novel"])
    agent = _wire(memory, backend)
    agent.ensure_novel(drafts)

    history = backend.of_kind("intuition")[1]["former_messages"]
    first_reply = history[1]["content"]
    assert redirects[0].title in first_reply
    memory.close()
