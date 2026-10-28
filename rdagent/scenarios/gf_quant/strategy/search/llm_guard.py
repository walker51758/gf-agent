"""The three guards plan 6.4 puts around every model call of one round.

The plan's arithmetic section asks for three things beside the credit budget,
because an agent round can burn money without spending a single credit: a cap on
how many calls a round may make, a ceiling on how long one call may take, and a
cache so the same prompt is never paid for twice inside a round.

**Call ceiling.** ``200`` calls per round.  A round is one invocation of the
search, so a continuation starts its count again -- the plan says 「单轮」, and a
run that inherits a tree is not inheriting last run's spending.  Exceeding the
ceiling raises :class:`LlmCallLimitExceeded`; it does not return a substitute
answer, because a placeholder in place of a model reply would be recorded as
what the agent said.

**Per-call ceiling.** ``300`` seconds, not the plan's 120.  Measured single
calls on this backend run 80-275 seconds with a mean near 97, so 120 would cut
ordinary calls -- a guard that fails the healthy case is worse than none,
because every timeout costs a rewrite attempt and the round's slots.  The user
set 300 after those measurements; the number is a ceiling on waiting, not a
promise that a slow call is wrong.

The wait is a guard and **not a cancellation**: the call runs in a worker thread
and is abandoned when the deadline passes.  The thread keeps running to
completion -- Python cannot kill it -- so a timed-out call still reaches the
model and still costs whatever the vendor charges.  What the timeout buys is
that the round stops waiting and can record the failure instead of hanging.

**Prompt cache.** Within one round, the same prompt (system, user, every
sampling parameter and the conversation history) resolves to the same reply
without a second call.  The key is a hash of those inputs, so the cache never
stores prompt text -- only the digest, the sampling parameters and the reply.
The history is part of the key because the redirect dialogue sends the same
prompt text with a longer history each round: without it, round three would be
answered with round one's text.  The cache lives in a JSONL file under the
round's own work directory and its name carries the round's token, so a
continuation does not read the previous round's entries: the plan asks for
reuse 「同一提示词」, and two rounds are two experiments.

**The bypass.** Plan 7a takes the novelty gate (and the rewrites it triggers)
out of the call ceiling: dedup is a per-round prerequisite, not part of the
search.  ``create_uncounted`` / ``build_messages_and_create_chat_completion_uncounted``
are that channel.  They still apply the timeout and the cache, and they are
counted separately in ``uncounted_calls`` -- the bypass is named, not silent.

Nothing here is a runtime switch.  The three numbers are constructor arguments
with the plan's defaults, and the search wires the guard once, around the one
backend all five agents are given.
"""

from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

#: Plan 6.4: 「单轮最多 200 次模型调用」.
DEFAULT_CALL_LIMIT = 200

#: 300 seconds, not the plan's 120.  Measured calls on this backend run 80-275
#: seconds (mean ~97), so 120 interrupted healthy calls; the ceiling is there to
#: stop a hang, and it was raised after measurement rather than guessed.
DEFAULT_CALL_TIMEOUT_SECONDS = 300.0

#: Prefix of the per-round cache file.  The round token follows it, so two rounds
#: sharing a work directory never read each other's entries.
CACHE_FILENAME_PREFIX = "llm_cache_"

CACHE_DIRECTORY_NAME = "llm_cache"


class LlmCallLimitExceeded(RuntimeError):
    """The round has used its whole call budget.

    Separate from ``ValueError`` because this is not a malformed argument: the
    run asked for one more call than the plan allows, and the caller may decide
    to end the round.  The message carries the counts and the prompt digest and
    never the prompt itself -- an exception travels into logs.
    """

    def __init__(self, *, used: int, limit: int, digest: str) -> None:
        self.used = int(used)
        self.limit = int(limit)
        self.digest = str(digest)
        super().__init__(
            f"LLM call limit reached: {self.used} of {self.limit} calls already used in this "
            f"round (prompt digest {self.digest[:12]})"
        )


class LlmCallTimeout(RuntimeError):
    """One call did not answer inside the per-call ceiling.

    The worker thread is still running when this is raised.  See the module
    docstring: the deadline stops the wait, it does not stop the call.
    """

    def __init__(self, *, waited: float, timeout: float, digest: str) -> None:
        self.waited = float(waited)
        self.timeout = float(timeout)
        self.digest = str(digest)
        super().__init__(
            f"LLM call timed out after {self.waited:.1f}s (limit {self.timeout:.1f}s; "
            f"prompt digest {self.digest[:12]})"
        )


def _sampling_params(**values: Any) -> dict[str, Any]:
    """The parameters that were actually given.

    ``None`` is dropped rather than kept: ``temperature=None`` means "the
    backend's own default", so it must hash the same as not passing it at all.
    """

    return {key: value for key, value in values.items() if value is not None}


def _normalised_history(former_messages: object) -> list[dict[str, str]]:
    """The history as a cache-key-safe value: role and content, nothing else.

    Anything malformed is dropped rather than raising: this runs while building
    a cache key, and a key must never be the reason a call fails.  Dropping a
    malformed entry can only make two different histories hash the same, and a
    backend would have refused those entries anyway.
    """

    if not former_messages:
        return []
    normalised: list[dict[str, str]] = []
    for message in former_messages:
        if isinstance(message, Mapping):
            role = message.get("role")
            content = message.get("content")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
        if role is None and content is None:
            continue
        normalised.append({"role": str(role or ""), "content": str(content or "")})
    return normalised


def prompt_digest(
    system_prompt: str,
    user_prompt: str,
    params: Mapping[str, Any],
    former_messages: object = None,
) -> str:
    """The cache key: everything that can change the reply, and nothing else.

    System, user, the sampling parameters and the conversation history go in.  A
    prompt asked twice at two temperatures is two questions, and a cache keyed
    without the temperature would answer the second with the first one's text --
    the defect the tests for this module exist to catch.  The same holds, and
    more quietly, for the history: the redirect dialogue sends the *same* prompt
    text with a longer history each round, so a key without it would return
    round one's answer to round three.
    """

    body = json.dumps(
        {
            "system": system_prompt,
            "user": user_prompt,
            "params": {str(key): value for key, value in params.items()},
            "history": _normalised_history(former_messages),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class LlmGuard:
    """A backend wrapper that counts, times and caches one round's calls.

    Only the two call shapes the five agents use are implemented; everything
    else (settings, ``__call__``, whatever the next agent needs) is forwarded to
    the backend untouched, so wrapping cannot quietly change behaviour the
    callers already rely on.
    """

    def __init__(
        self,
        backend: Any,
        *,
        cache_dir: str | Path | None = None,
        call_limit: int = DEFAULT_CALL_LIMIT,
        timeout: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        round_id: str | None = None,
    ) -> None:
        if int(call_limit) < 1:
            raise ValueError("a call limit below one would refuse every call")
        if float(timeout) <= 0:
            raise ValueError("a non-positive timeout would fail every call")
        self._backend = backend
        self.call_limit = int(call_limit)
        self.timeout = float(timeout)
        # The round's own token.  It names the cache file, so a continuation that
        # reuses the work directory cannot read the previous round's answers.
        self.round_id = str(round_id) if round_id else uuid.uuid4().hex[:12]
        self.calls = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.timeouts = 0
        self.limit_hits = 0
        self.calls_by_method: dict[str, int] = {}
        #: The bypass channel's own counters.  Kept apart from ``calls`` so the
        #: report can print 「搜索期调用 N 次 / 查重调用 M 次」 without either
        #: number borrowing the other's meaning.
        self.uncounted_calls = 0
        self.uncounted_cache_hits = 0
        self.uncounted_by_method: dict[str, int] = {}
        self._cache: dict[str, str] = {}
        self.cache_path: Path | None = None
        if cache_dir is not None:
            directory = Path(cache_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self.cache_path = directory / f"{CACHE_FILENAME_PREFIX}{self.round_id}.jsonl"
            self._load_cache()

    # -- the two call shapes the agents use ---------------------------------

    def create(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        temperature: float | None = None,
        former_messages: list | None = None,
        **kwargs: Any,
    ) -> str:
        params = _sampling_params(temperature=temperature, **kwargs)
        return self._invoke(
            "create",
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            params=params,
            former_messages=former_messages,
            counted=True,
        )

    def build_messages_and_create_chat_completion(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        json_mode: bool = False,
        temperature: float | None = None,
        former_messages: list | None = None,
        **kwargs: Any,
    ) -> str:
        params = _sampling_params(json_mode=bool(json_mode), temperature=temperature, **kwargs)
        return self._invoke(
            "build_messages_and_create_chat_completion",
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            params=params,
            former_messages=former_messages,
            counted=True,
        )

    # -- the explicit bypass (plan 7a) ---------------------------------------

    def create_uncounted(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        temperature: float | None = None,
        former_messages: list | None = None,
        **kwargs: Any,
    ) -> str:
        """``create`` outside the 200-call ceiling.

        The novelty gate and the rewrites it triggers are a per-round
        prerequisite, not part of the search, so plan 7a takes them out of the
        budget.  Everything else still applies: the timeout, the prompt cache
        and this object's own counters -- ``uncounted_calls`` instead of
        ``calls``.  It is a named channel, not a quiet exception to the count.
        """

        params = _sampling_params(temperature=temperature, **kwargs)
        return self._invoke(
            "create",
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            params=params,
            former_messages=former_messages,
            counted=False,
        )

    def build_messages_and_create_chat_completion_uncounted(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        json_mode: bool = False,
        temperature: float | None = None,
        former_messages: list | None = None,
        **kwargs: Any,
    ) -> str:
        params = _sampling_params(json_mode=bool(json_mode), temperature=temperature, **kwargs)
        return self._invoke(
            "build_messages_and_create_chat_completion",
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            params=params,
            former_messages=former_messages,
            counted=False,
        )

    # -- everything else is the backend's ------------------------------------

    def __getattr__(self, name: str) -> Any:
        # A guard never forwards its own private names: otherwise a half-built
        # instance would recurse through ``__getattr__`` looking for ``_backend``.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._backend, name)

    # -- the guard itself ----------------------------------------------------

    def _invoke(
        self,
        method: str,
        *,
        user_prompt: str,
        system_prompt: str,
        params: Mapping[str, Any],
        former_messages: list | None = None,
        counted: bool = True,
    ) -> str:
        key = prompt_digest(system_prompt, user_prompt, params, former_messages)
        cached = self._cache.get(key)
        if cached is not None:
            # A hit costs nothing: no call, no credit against the ceiling.
            if counted:
                self.cache_hits += 1
            else:
                self.uncounted_cache_hits += 1
            return cached
        self.cache_misses += 1
        if counted:
            if self.calls >= self.call_limit:
                self.limit_hits += 1
                raise LlmCallLimitExceeded(used=self.calls, limit=self.call_limit, digest=key)
            self.calls += 1
            self.calls_by_method[method] = self.calls_by_method.get(method, 0) + 1
        else:
            # The bypass does not consult the ceiling at all -- that is what
            # "not part of the 200-call budget" means -- but it is still
            # counted, timed and cached like every other call.
            self.uncounted_calls += 1
            self.uncounted_by_method[method] = self.uncounted_by_method.get(method, 0) + 1
        call = self._dispatch(method)
        kwargs: dict[str, Any] = {"user_prompt": user_prompt, "system_prompt": system_prompt, **params}
        if former_messages:
            kwargs["former_messages"] = list(former_messages)
        text = self._timed(call, key=key, kwargs=kwargs)
        self._cache[key] = text
        self._append_cache(key, text, params)
        return text

    def _dispatch(self, method: str) -> Any:
        backend = self._backend
        if method == "create" and not hasattr(backend, "create"):
            # The same fallback ``intuition._ClientAdapter`` applies: the
            # repository's own backend has one call shape, and a caller reaching
            # for the other name still has to be served.
            return backend.build_messages_and_create_chat_completion
        return getattr(backend, method)

    def _timed(self, call: Any, *, key: str, kwargs: Mapping[str, Any]) -> str:
        """Run one call in a worker thread and wait at most ``self.timeout``.

        The worker is a daemon thread and is never joined: when the deadline
        passes, the call keeps running and its result is dropped.  Python cannot
        interrupt a thread, so this is what "guard" has to mean here.
        """

        box: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def _run() -> None:
            try:
                box.put(("ok", call(**kwargs)))
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller's thread
                box.put(("error", error))

        threading.Thread(target=_run, name="llm-guard-call", daemon=True).start()
        started = time.monotonic()
        try:
            status, value = box.get(timeout=self.timeout)
        except queue.Empty:
            self.timeouts += 1
            raise LlmCallTimeout(
                waited=time.monotonic() - started,
                timeout=self.timeout,
                digest=key,
            ) from None
        if status == "error":
            raise value
        return value

    # -- the cache file ------------------------------------------------------

    def _load_cache(self) -> None:
        """Read this round's own file; a torn or foreign line is skipped, not raised on.

        The file is written one line per call and flushed immediately, so a
        process killed mid-write can leave a partial last line.  Refusing the
        whole cache because its tail is torn would throw away every correct
        answer above it.
        """

        if self.cache_path is None or not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except ValueError:
                    continue
                if not isinstance(record, Mapping):
                    continue
                key, response = record.get("key"), record.get("response")
                if isinstance(key, str) and isinstance(response, str):
                    self._cache[key] = response

    def _append_cache(self, key: str, response: str, params: Mapping[str, Any]) -> None:
        if self.cache_path is None:
            return
        record = {
            "key": key,
            "params": {str(name): value for name, value in params.items()},
            "response": response,
            "response_digest": hashlib.sha256(response.encode("utf-8")).hexdigest()[:12],
        }
        with self.cache_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")

    # -- reporting -----------------------------------------------------------

    def as_payload(self) -> dict[str, Any]:
        """The counters the report prints, taken from this object and nowhere else."""

        return {
            "calls": self.calls,
            "limit": self.call_limit,
            # "Touched the ceiling" includes using exactly the last call: a round
            # that stopped at 200 of 200 is as out of budget as one that asked
            # for a 201st.
            "hit_limit": self.calls >= self.call_limit,
            "limit_hits": self.limit_hits,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_entries": len(self._cache),
            "timeouts": self.timeouts,
            "timeout_seconds": self.timeout,
            "calls_by_method": dict(self.calls_by_method),
            "uncounted_calls": self.uncounted_calls,
            "uncounted_cache_hits": self.uncounted_cache_hits,
            "uncounted_by_method": dict(self.uncounted_by_method),
            "round_id": self.round_id,
            "cache_path": None if self.cache_path is None else str(self.cache_path),
            "reason": None,
        }
