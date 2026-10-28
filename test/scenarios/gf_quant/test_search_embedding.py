"""向量检索的地基：余弦、客户端、向量表、回填脚本。

这里的每一条都针对一个具体的失败方式：

* 余弦——长度不等、含 NaN、零向量都必须抛，不能返回一个看起来像相似度的数；
* 客户端——批量上限 8（20 条会断连）、重试、用尽后抛且消息不带 key 不带正文、
  返回条数与维度都要校验；
* 向量表——float32 存进去要能原样读回来，``text_hash`` 或模型对不上就算过期，
  记录被覆盖后旧向量必须消失；
* 回填脚本——幂等、``--dry-run`` 不写库、失败非零退出。

全程不打网络：客户端注入假的 transport，向量由文本哈希确定性地生成。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rdagent.scenarios.gf_quant.strategy.search.embedding import (
    MAX_BATCH_SIZE,
    EmbeddingClient,
    EmbeddingUnavailable,
    cosine,
    draft_text,
    text_hash,
)
from rdagent.scenarios.gf_quant.strategy.search.intuition import parse_intuitions
from rdagent.scenarios.gf_quant.strategy.search.novelty import IntuitionMemory

SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "backfill_intuition_embeddings.py"


# --- doubles -----------------------------------------------------------------


def _unit(text: str, dimensions: int) -> list[float]:
    """A deterministic unit vector for a text: same text, same direction."""

    seed = int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16], 16)
    raw = np.random.default_rng(seed).normal(size=dimensions)
    return (raw / np.linalg.norm(raw)).tolist()


class _IncompleteRead(Exception):
    """Stands in for ``http.client.IncompleteRead``: the endpoint cut us off."""


class _Transport:
    """A fake HTTP layer: records each request, answers from a small script."""

    def __init__(
        self,
        *,
        dimensions: int = 4,
        fail_first: int = 0,
        short_by: int = 0,
        extra_dimension: int = 0,
        leak: str = "",
    ) -> None:
        self.requests: list[dict] = []
        self.dimensions = dimensions
        self.fail_first = fail_first
        self.short_by = short_by
        self.extra_dimension = extra_dimension
        self.leak = leak

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        self.requests.append(dict(kwargs))
        if len(self.requests) <= self.fail_first:
            # A real transport error can echo the request back; the client must
            # scrub it before the message reaches a log.
            raise _IncompleteRead(f"connection dropped mid-body {self.leak}")
        texts = list(kwargs["input"])  # type: ignore[arg-type]
        keep = len(texts) - self.short_by
        width = self.dimensions + self.extra_dimension
        return SimpleNamespace(data=[{"embedding": _unit(text, width)} for text in texts[:keep]])


def _client(transport: _Transport, *, api_key: str = "sk-test", dimensions: int = 4, **kwargs: object) -> EmbeddingClient:
    return EmbeddingClient(
        model="qwen3.7-text-embedding",
        dimensions=dimensions,
        api_base="https://example.invalid/compatible-mode/v1",
        api_key=api_key,
        batch_size=int(kwargs.pop("batch_size", MAX_BATCH_SIZE)),
        max_attempts=int(kwargs.pop("max_attempts", 3)),
        transport=transport,
        sleep=lambda _seconds: None,
        **kwargs,
    )


class _Embedder:
    """The shape the novelty agent and the backfill script use."""

    def __init__(self, *, dimensions: int = 4, batch_size: int = 8, fail_marker: str = "") -> None:
        self.model = "fake-embedding"
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.fail_marker = fail_marker
        self.calls = 0
        self.texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts.extend(texts)
        if self.fail_marker and any(self.fail_marker in text for text in texts):
            raise EmbeddingUnavailable("endpoint down (fake)")
        return [_unit(text, self.dimensions) for text in texts]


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


def _draft(index: int):
    return parse_intuitions(json.dumps([_payload(index)], ensure_ascii=False))[0]


# --- cosine ------------------------------------------------------------------


def test_cosine_of_a_vector_with_itself_is_one() -> None:
    vector = [0.6, 0.8, 0.0]
    assert cosine(vector, vector) == pytest.approx(1.0)


def test_cosine_of_orthogonal_vectors_is_zero() -> None:
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_is_symmetric() -> None:
    left, right = [0.3, -0.4, 0.5], [0.1, 0.9, -0.2]
    assert cosine(left, right) == pytest.approx(cosine(right, left))


def test_cosine_refuses_a_length_mismatch() -> None:
    with pytest.raises(ValueError):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


def test_cosine_refuses_a_non_finite_component() -> None:
    with pytest.raises(ValueError):
        cosine([1.0, float("nan")], [1.0, 0.0])
    with pytest.raises(ValueError):
        cosine([1.0, float("inf")], [1.0, 0.0])


def test_cosine_refuses_a_zero_vector() -> None:
    with pytest.raises(ValueError):
        cosine([0.0, 0.0], [1.0, 0.0])


# --- the client --------------------------------------------------------------


def test_a_batch_of_eight_comes_back_in_input_order() -> None:
    transport = _Transport()
    client = _client(transport)
    texts = [f"第{index}条：库存与毛利" for index in range(MAX_BATCH_SIZE)]
    vectors = client.embed(texts)
    assert len(vectors) == MAX_BATCH_SIZE
    for text, vector in zip(texts, vectors):
        assert vector == pytest.approx(_unit(text, 4))


def test_the_client_never_asks_for_more_than_eight_texts() -> None:
    """The hard cap.  A 20-text request is what ``IncompleteRead`` was."""

    transport = _Transport()
    client = _client(transport)
    client.embed([f"文本 {index}" for index in range(20)])
    assert MAX_BATCH_SIZE == 8
    assert [len(request["input"]) for request in transport.requests] == [8, 8, 4]


def test_a_batch_size_above_the_cap_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        _client(_Transport(), batch_size=MAX_BATCH_SIZE + 1)


def test_a_failed_request_is_retried_and_the_batch_stays_small() -> None:
    transport = _Transport(fail_first=1)
    client = _client(transport)
    vectors = client.embed([f"文本 {index}" for index in range(MAX_BATCH_SIZE)])
    assert len(vectors) == MAX_BATCH_SIZE
    assert client.retries == 1
    assert client.failures == 1
    assert [len(request["input"]) for request in transport.requests] == [MAX_BATCH_SIZE, MAX_BATCH_SIZE]


def test_three_failures_raise_and_the_message_leaks_neither_key_nor_text() -> None:
    marker = "存货周转的秘密标记"
    key = "sk-unique-embedding-key-9f3a"
    transport = _Transport(fail_first=3, leak=f"{key} {marker}")
    client = _client(transport, api_key=key)
    with pytest.raises(EmbeddingUnavailable) as caught:
        client.embed([f"{marker} 的草稿"])
    message = str(caught.value)
    assert key not in message
    assert marker not in message
    assert "3 attempt" in message
    assert client.calls == 3


def test_a_response_with_fewer_vectors_than_texts_raises() -> None:
    transport = _Transport(short_by=1)
    client = _client(transport)
    with pytest.raises(EmbeddingUnavailable):
        client.embed(["一", "二", "三"])


def test_a_vector_of_the_wrong_width_raises() -> None:
    transport = _Transport(extra_dimension=1)
    client = _client(transport)
    with pytest.raises(EmbeddingUnavailable):
        client.embed(["一条文本"])


def test_the_same_text_is_embedded_once() -> None:
    """Repeat inside one batch and across two calls: one request either way."""

    transport = _Transport()
    client = _client(transport)
    client.embed(["同一段文字", "同一段文字"])
    assert [len(request["input"]) for request in transport.requests] == [1]
    # Only the texts that needed a request were sent.
    assert client.cache_hits == 0
    client.embed(["同一段文字"])
    assert [len(request["input"]) for request in transport.requests] == [1]
    assert client.cache_hits == 1


def test_the_payload_carries_the_counters_the_report_prints() -> None:
    client = _client(_Transport())
    client.embed(["甲", "乙"])
    payload = client.as_payload()
    assert payload["calls"] == 1
    assert payload["texts_sent"] == 2
    assert payload["batch_size"] == MAX_BATCH_SIZE
    assert payload["model"] == "qwen3.7-text-embedding"
    assert payload["reason"] is None


# --- the store ---------------------------------------------------------------


def _memory(tmp_path) -> IntuitionMemory:
    return IntuitionMemory(tmp_path / "intuitions.sqlite")


def test_the_vector_table_round_trips_the_floats(tmp_path) -> None:
    memory = _memory(tmp_path)
    draft = _draft(0)
    digest = text_hash(draft.title, draft.thesis, draft.mechanism)
    vector = _unit(draft_text(draft.title, draft.thesis, draft.mechanism), 4)
    memory.embedding_store.upsert(
        draft.intuition_id, vector, digest=digest, model="fake", dimensions=4
    )
    read = memory.embedding_store.fetch(
        draft.intuition_id, digest=digest, model="fake", dimensions=4
    )
    assert read is not None
    assert read.dtype == np.float32
    assert read.tolist() == pytest.approx(vector, rel=1e-6)
    assert memory.embedding_store.count() == 1
    memory.close()


def test_a_changed_text_makes_the_stored_vector_stale(tmp_path) -> None:
    memory = _memory(tmp_path)
    draft = _draft(0)
    memory.embedding_store.upsert(
        draft.intuition_id,
        _unit("x", 4),
        digest=text_hash(draft.title, draft.thesis, draft.mechanism),
        model="fake",
        dimensions=4,
    )
    stale = memory.embedding_store.fetch(
        draft.intuition_id,
        digest=text_hash(draft.title, "改过的论点", draft.mechanism),
        model="fake",
        dimensions=4,
    )
    assert stale is None
    assert memory.embedding_store.stale == 1
    memory.close()


def test_a_changed_model_or_width_makes_the_stored_vector_stale(tmp_path) -> None:
    memory = _memory(tmp_path)
    draft = _draft(0)
    digest = text_hash(draft.title, draft.thesis, draft.mechanism)
    memory.embedding_store.upsert(draft.intuition_id, _unit("x", 4), digest=digest, model="old", dimensions=4)
    assert memory.embedding_store.fetch(draft.intuition_id, digest=digest, model="new", dimensions=4) is None
    assert memory.embedding_store.fetch(draft.intuition_id, digest=digest, model="old", dimensions=8) is None
    memory.close()


def test_recording_a_row_clears_its_old_vector(tmp_path) -> None:
    """A rewrite replaces the row under the same id, so the vector must go."""

    memory = _memory(tmp_path)
    draft = _draft(0)
    digest = text_hash(draft.title, draft.thesis, draft.mechanism)
    memory.embedding_store.upsert(draft.intuition_id, _unit("x", 4), digest=digest, model="fake", dimensions=4)
    memory.record(draft, run_id="run1")
    assert memory.embedding_store.count() == 0
    memory.close()


# --- the backfill script -----------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("backfill_intuition_embeddings", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seeded_memory(tmp_path, count: int = 3) -> Path:
    path = tmp_path / "intuitions.sqlite"
    memory = IntuitionMemory(path)
    for index in range(count):
        memory.record(_draft(index), run_id="run0")
    memory.close()
    return path


def test_the_backfill_is_idempotent(tmp_path) -> None:
    module = _script()
    path = _seeded_memory(tmp_path)
    with IntuitionMemory(path) as memory:
        first = module.backfill(memory, _Embedder())
        second = module.backfill(memory, _Embedder())
    assert first["embedded"] == 3 and first["skipped"] == 0 and first["failed"] == 0
    assert second["embedded"] == 0 and second["skipped"] == 3
    with IntuitionMemory(path) as memory:
        assert memory.embedding_store.count() == 3


def test_the_backfill_dry_run_writes_nothing(tmp_path) -> None:
    module = _script()
    path = _seeded_memory(tmp_path)
    with IntuitionMemory(path) as memory:
        report = module.backfill(memory, _Embedder(), dry_run=True)
        assert report["would_embed"] == 3
        assert memory.embedding_store.count() == 0


def test_the_script_exits_non_zero_when_the_endpoint_fails(tmp_path, monkeypatch) -> None:
    module = _script()
    path = _seeded_memory(tmp_path)
    failing = _Embedder(fail_marker="存货周转")
    monkeypatch.setattr(
        module.EmbeddingClient,
        "from_settings",
        lambda settings=None, transport=None: failing,
    )
    assert module.main(["--memory-path", str(path)]) == 1
    with IntuitionMemory(path) as memory:
        assert memory.embedding_store.count() == 0
