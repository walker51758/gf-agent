"""查重链路的文本向量：调接口、算余弦、存取向量。

三件事分开放，因为它们的失败方式不一样：

* :class:`EmbeddingClient` 面对的是网络。百炼端点一次收 20 条会 ``IncompleteRead``
  （实测读了 234652 字节、声明还差 3738），所以 **一次请求最多 8 条**，写死在
  :data:`MAX_BATCH_SIZE` 里、由构造函数校验，不跟着配置放宽；分批必须在调用方
  做，客户端库一次会把整个列表发出去。重试用指数退避，用尽后抛
  :class:`EmbeddingUnavailable`。异常会进日志，所以消息里只放批大小、模型名、
  重试次数和异常类型，**不放 key、不放正文**。
* :func:`cosine` 是纯算术。端点的向量已经 L2 归一化，点积就等于余弦；但仍然
  显式除范数，因为换模型之后归一化不再成立，写成裸点积会静默给出错的相似度。
* :class:`EmbeddingStore` 是 ``intuitions_embeddings`` 那张表。``text_hash``
  存「标题+论点+机制」的 SHA-256：文本被改过（重写会用同一个 id 覆盖旧行）就对
  不上，旧向量必须重算而不是拿来用。``model`` 与 ``dimensions`` 同理，换了就
  是另一个向量空间，旧值全部作废。
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

import numpy as np

#: 一次请求的硬上限。20 条会 ``IncompleteRead``；降到 8 条并加重试后，库里 92
#: 条一次跑完没有失败。这不是可调参数，所以构造函数拒绝更大的值。
MAX_BATCH_SIZE = 8

#: 检索文本的三段分隔符。用 ``\x1f`` 而不是换行，避免「标题结尾+论点开头」被拼成
#: 另一句话的样子；哈希也用它，两边必须一致。
TEXT_SEPARATOR = "\x1f"

SCHEMA = """
CREATE TABLE IF NOT EXISTS intuitions_embeddings (
    intuition_id TEXT PRIMARY KEY,
    model        TEXT NOT NULL,
    dimensions   INTEGER NOT NULL,
    vector       BLOB NOT NULL,
    text_hash    TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
"""


class EmbeddingUnavailable(RuntimeError):
    """向量接口不可用：连不上、超时、或返回的形状不合规。

    这一轮判重就此失败、整轮停止。不退回旧的标签/二元组算法：那套口径本身不
    自洽，悄悄退回去只会让人以为查重还在工作。
    """


def draft_text(title: str, thesis: str, mechanism: str) -> str:
    """检索文本：标题 + 论点 + 机制。

    机制标签不进文本：标签体系本身不自洽（92 条用了 72 个标签、60 个自造、
    48 个只出现一次），把它塞进向量等于把噪声当语义。
    """

    return TEXT_SEPARATOR.join([str(title or ""), str(thesis or ""), str(mechanism or "")])


def text_hash(title: str, thesis: str, mechanism: str) -> str:
    """「标题+论点+机制」的 SHA-256，用来判断一条向量是否过期。"""

    body = TEXT_SEPARATOR.join([str(title or ""), str(thesis or ""), str(mechanism or "")])
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """两个等长向量的余弦相似度。

    长度不等、含非有限数、或任一侧是零向量时抛 :class:`ValueError`：这几种情况
    都没有定义良好的相似度，返回一个数只会让调用方以为测到了什么。
    """

    if len(left) != len(right):
        raise ValueError(f"cosine of vectors with different lengths: {len(left)} vs {len(right)}")
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    if first.ndim != 1 or second.ndim != 1:
        raise ValueError("cosine expects one-dimensional vectors")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError("cosine of a vector holding NaN or infinity")
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm == 0.0:
        raise ValueError("cosine of a zero vector is undefined")
    return float(np.dot(first, second) / norm)


def memo_key(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _litellm_embedding(**kwargs: Any) -> Any:
    """默认传输层：LiteLLM 的 ``embedding``。

    走路线 B——直接调 ``litellm.embedding`` 并显式传 ``api_base`` / ``api_key``，
    不碰底座的 ``_create_embedding_inner_function``：那条是因子挖掘的旧链，它只
    传 model 与 input，改它风险大且会牵连别的调用方。
    """

    from litellm import embedding as _embedding

    return _embedding(**kwargs)


class EmbeddingClient:
    """一个端点、一个小批量上限、一套重试。

    实例自己记账（``calls`` / ``cache_hits`` / ``retries`` / ``failures``），报告
    直接读这些数字。进程内的 memo 按文本哈希缓存向量：同一段文字在一轮里会反复
    出现（草稿先被判一次，再被重写一次），重复请求没有意义。
    """

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        api_base: str,
        api_key: str,
        batch_size: int = MAX_BATCH_SIZE,
        timeout_seconds: float = 120.0,
        max_attempts: int = 3,
        transport: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        backoff_seconds: float = 1.0,
    ) -> None:
        name = str(model or "").strip()
        if not name:
            raise ValueError("an embedding client needs a model name")
        if int(dimensions) < 1:
            raise ValueError(f"embedding dimensions {dimensions} must be positive")
        if not 1 <= int(batch_size) <= MAX_BATCH_SIZE:
            raise ValueError(
                f"embedding batch_size {batch_size} is outside 1..{MAX_BATCH_SIZE}: "
                "the endpoint drops the connection on larger batches"
            )
        if int(max_attempts) < 1:
            raise ValueError(f"embedding max_attempts {max_attempts} must be at least one")
        if float(timeout_seconds) <= 0:
            raise ValueError(f"embedding timeout {timeout_seconds} must be positive")
        self.model = name
        self.dimensions = int(dimensions)
        self.api_base = str(api_base or "")
        self.batch_size = int(batch_size)
        self.timeout_seconds = float(timeout_seconds)
        self.max_attempts = int(max_attempts)
        self.backoff_seconds = float(backoff_seconds)
        self._api_key = str(api_key or "")
        self._transport = transport or _litellm_embedding
        self._sleep = sleep
        self._memo: dict[str, list[float]] = {}
        # -- 读数，报告直接读 ------------------------------------------------
        self.calls = 0
        self.batches = 0
        self.texts_sent = 0
        self.cache_hits = 0
        self.retries = 0
        self.failures = 0
        self.last_error = ""

    # -- construction ------------------------------------------------------
    @property
    def litellm_model(self) -> str:
        """LiteLLM 要的模型串。``openai/`` 前缀选的是协议，不是另一个模型。"""

        return self.model if "/" in self.model else f"openai/{self.model}"

    def with_batch_size(self, batch_size: int) -> "EmbeddingClient":
        """同一个端点、同一条凭据，只换批量大小。

        回填脚本用它压小批量；构造函数仍然拒绝大于 :data:`MAX_BATCH_SIZE` 的值，
        所以这里也绕不过上限。
        """

        return EmbeddingClient(
            model=self.model,
            dimensions=self.dimensions,
            api_base=self.api_base,
            api_key=self._api_key,
            batch_size=batch_size,
            timeout_seconds=self.timeout_seconds,
            max_attempts=self.max_attempts,
            transport=self._transport,
            sleep=self._sleep,
            backoff_seconds=self.backoff_seconds,
        )

    @classmethod
    def from_settings(cls, settings: Any | None = None, *, transport: Callable[..., Any] | None = None) -> "EmbeddingClient":
        """按 ``GFScenarioSettings`` 组装，凭据只从环境变量读。

        key 缺失时抛 :class:`EmbeddingUnavailable`（而不是退回旧算法、也不是
        退回环境里的同名变量）：查重没有向量就没法检索，这一轮必须停下来报错。
        """

        if settings is None:
            from rdagent.scenarios.gf_quant.conf import GF_SCENARIO_SETTINGS

            settings = GF_SCENARIO_SETTINGS
        key_env = str(getattr(settings, "embedding_api_key_env", "") or "")
        if not key_env:
            raise EmbeddingUnavailable("the embedding api-key environment variable is not configured")
        key = (os.environ.get(key_env) or "").strip()
        if not key:
            raise EmbeddingUnavailable(
                f"{key_env} is not set: the novelty gate cannot retrieve neighbours without the embedding endpoint"
            )
        base = str(getattr(settings, "embedding_base_url", "") or "").strip()
        if not base:
            raise EmbeddingUnavailable("the embedding base URL is empty: configure GF_EMBEDDING_BASE_URL")
        return cls(
            model=str(settings.embedding_model),
            dimensions=int(settings.embedding_dimensions),
            api_base=base,
            api_key=key,
            batch_size=int(settings.embedding_batch_size),
            timeout_seconds=float(settings.embedding_timeout_seconds),
            max_attempts=int(settings.embedding_max_attempts),
            transport=transport,
        )

    # -- the one public call ------------------------------------------------
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """把一批文本换成向量，顺序与输入一一对应。

        memo 命中的直接复用；没命中的按 :attr:`batch_size` 分批请求。返回前校验
        条数与维度，不符即抛 :class:`EmbeddingUnavailable`——半个答案比没有答案
        更难查。
        """

        prepared = [str(text or "") for text in texts]
        if not prepared:
            return []
        vectors: dict[int, list[float]] = {}
        # One request per distinct text, not per position: a batch can repeat a
        # text (a draft whose wording equals a library row's for instance), and
        # paying for it twice buys the same numbers.
        missing: dict[str, str] = {}
        for index, text in enumerate(prepared):
            key = memo_key(text)
            cached = self._memo.get(key)
            if cached is not None:
                vectors[index] = cached
                self.cache_hits += 1
                continue
            if key in missing:
                # Same text later in the same batch: served from this call's own
                # result below, so no second request.  Not counted as a cache
                # hit -- nothing was cached when the batch was built.
                continue
            missing[key] = text
        keys = list(missing)
        for start in range(0, len(keys), self.batch_size):
            chunk = keys[start : start + self.batch_size]
            embedded = self._embed_batch([missing[key] for key in chunk])
            for key, vector in zip(chunk, embedded):
                self._memo[key] = vector
        for index, text in enumerate(prepared):
            if index in vectors:
                continue
            vector = self._memo.get(memo_key(text))
            if vector is None:  # 只可能出现在上面 zip 长度不一致时；宁可抛也不要补空
                raise EmbeddingUnavailable(f"embedding returned nothing for text at position {index}")
            vectors[index] = vector
        return [vectors[index] for index in range(len(prepared))]

    # -- internals ---------------------------------------------------------
    def _embed_batch(self, batch: Sequence[str]) -> list[list[float]]:
        size = len(batch)
        last: BaseException | None = None
        for attempt in range(1, self.max_attempts + 1):
            self.calls += 1
            try:
                response = self._transport(
                    model=self.litellm_model,
                    input=list(batch),
                    api_base=self.api_base,
                    api_key=self._api_key,
                    timeout=self.timeout_seconds,
                )
            except BaseException as error:  # noqa: BLE001 - 每次失败都记，用尽再抛
                last = error
                self.failures += 1
                self.last_error = type(error).__name__
                if attempt < self.max_attempts:
                    self.retries += 1
                    self._sleep(self.backoff_seconds * (2 ** (attempt - 1)))
                continue
            self.batches += 1
            self.texts_sent += size
            return self._vectors_from(response, size=size)
        raise EmbeddingUnavailable(
            f"embedding request failed after {self.max_attempts} attempt(s) with a batch of {size} "
            f"text(s) (model {self.model}): {self._safe_detail(last, batch)}"
        )

    def _vectors_from(self, response: Any, *, size: int) -> list[list[float]]:
        data = getattr(response, "data", None)
        if data is None and isinstance(response, Mapping):
            data = response.get("data")
        if isinstance(data, (list, tuple)):
            entries = list(data)
        else:
            raise EmbeddingUnavailable(
                f"embedding response carried no data list (batch of {size}, model {self.model})"
            )
        vectors: list[list[float]] = []
        for item in entries:
            embedding = item.get("embedding") if isinstance(item, Mapping) else getattr(item, "embedding", None)
            if embedding is None:
                raise EmbeddingUnavailable(f"embedding response item has no embedding (batch of {size})")
            try:
                vectors.append([float(value) for value in embedding])
            except (TypeError, ValueError) as error:
                raise EmbeddingUnavailable(
                    f"embedding response item is not a list of numbers (batch of {size}): {type(error).__name__}"
                ) from error
        if len(vectors) != size:
            raise EmbeddingUnavailable(
                f"embedding response returned {len(vectors)} vectors for {size} text(s)"
            )
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise EmbeddingUnavailable(
                    f"embedding vector has {len(vector)} dimensions, configured {self.dimensions} "
                    f"(model {self.model})"
                )
            if not np.all(np.isfinite(np.asarray(vector, dtype=np.float64))):
                raise EmbeddingUnavailable("embedding vector holds NaN or infinity")
        return vectors

    def _safe_detail(self, error: BaseException | None, batch: Sequence[str]) -> str:
        """异常消息里能进日志的那一小段。

        原文里若出现了 key 或这一批的任何一条正文，就整段丢掉，只留类型名——异常
        会进日志、进报告，那两处都不该出现凭据或草稿原文。
        """

        if error is None:
            return "no error recorded"
        detail = f"{type(error).__name__}: {error}"
        secret = self._api_key
        if (secret and secret in detail) or any(text and text in detail for text in batch):
            return f"{type(error).__name__} (message withheld: it echoed the credential or the request text)"
        return detail[:200]

    # -- reporting ----------------------------------------------------------
    def as_payload(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
            "calls": self.calls,
            "batches": self.batches,
            "texts_sent": self.texts_sent,
            "cache_hits": self.cache_hits,
            "retries": self.retries,
            "failures": self.failures,
            "last_error": self.last_error,
            "reason": None,
        }


class EmbeddingStore:
    """``intuitions_embeddings`` 表，与直觉表共用一条连接。

    离开 :class:`~novelty.IntuitionMemory` 单独成类，是因为两者回答的问题不同：
    那张表记「这个机制试过没有、结果如何」，这张表记「这段文字在向量空间里长什么
    样」。混在一起会让迁移逻辑同时管两件事。
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._migrated = False
        #: 读数：写了几条、读了几次、判定过期的几次。
        self.writes = 0
        self.reads = 0
        self.stale = 0

    def migrate(self) -> None:
        if self._migrated:
            return
        self._connection.executescript(SCHEMA)
        self._connection.commit()
        self._migrated = True

    # -- writes ------------------------------------------------------------
    def upsert(
        self,
        intuition_id: str,
        vector: Sequence[float],
        *,
        digest: str,
        model: str,
        dimensions: int,
        created_at: str | None = None,
    ) -> None:
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1 or array.size != int(dimensions):
            raise ValueError(
                f"vector for {intuition_id!r} has shape {array.shape}, expected ({int(dimensions)},)"
            )
        self.migrate()
        self._connection.execute(
            "INSERT INTO intuitions_embeddings (intuition_id, model, dimensions, vector, text_hash, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(intuition_id) DO UPDATE SET"
            " model=excluded.model, dimensions=excluded.dimensions, vector=excluded.vector,"
            " text_hash=excluded.text_hash, created_at=excluded.created_at",
            (str(intuition_id), str(model), int(dimensions), array.tobytes(), str(digest), created_at or utc_now()),
        )
        self._connection.commit()
        self.writes += 1

    def delete(self, intuition_id: str) -> None:
        self.migrate()
        self._connection.execute("DELETE FROM intuitions_embeddings WHERE intuition_id = ?", (str(intuition_id),))
        self._connection.commit()

    # -- reads -------------------------------------------------------------
    def fetch(
        self,
        intuition_id: str,
        *,
        digest: str,
        model: str,
        dimensions: int,
    ) -> np.ndarray | None:
        """这一条的向量，且文本哈希、模型、维度都对得上；否则 ``None``。

        ``None`` 有两种含义——没有向量，或向量过期——两种都必须重算，所以不再区分。
        """

        self.migrate()
        row = self._connection.execute(
            "SELECT model, dimensions, vector, text_hash FROM intuitions_embeddings WHERE intuition_id = ?",
            (str(intuition_id),),
        ).fetchone()
        if row is None:
            return None
        self.reads += 1
        stored_model, stored_dimensions, blob, stored_digest = row[0], row[1], row[2], row[3]
        if (
            str(stored_digest) != str(digest)
            or str(stored_model) != str(model)
            or int(stored_dimensions) != int(dimensions)
        ):
            self.stale += 1
            return None
        vector = np.frombuffer(blob, dtype=np.float32)
        if vector.size != int(dimensions):
            self.stale += 1
            return None
        return vector

    def count(self) -> int:
        self.migrate()
        row = self._connection.execute("SELECT COUNT(*) FROM intuitions_embeddings").fetchone()
        return int(row[0])

    def intuition_ids(self) -> tuple[str, ...]:
        self.migrate()
        return tuple(
            str(row[0]) for row in self._connection.execute("SELECT intuition_id FROM intuitions_embeddings").fetchall()
        )
