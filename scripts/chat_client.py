"""A minimal OpenAI-compatible chat client, so the A/B can run without litellm.

The repository's own backend (``APIBackend``) is the right thing in production,
and the runner will use it.  This script needs to run on a machine where the
``litellm`` extra is not installed -- which is the machine the first A/B was run
on -- and the experiment only needs one call shape: a user prompt, a system
prompt, and a JSON object or array back.

Three deliberate limits:

* **It reports, it does not repair.**  A non-200, a truncated body, or a
  payload without ``choices`` raises, and the caller records the failure.  The
  alternative -- returning an empty string and letting the parser treat it as
  "the model said nothing" -- would make a network problem look like a content
  result.
* **The key is read from the environment, never logged.**  Nothing in this file
  prints it, and the request object that holds it is not stored.
* **No retry loop.**  One attempt, so a quota error surfaces immediately instead
  of turning a 3-group run into a 20-minute wait followed by the same error.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek/deepseek-flash"
DEFAULT_TIMEOUT = 180


class ChatClientError(RuntimeError):
    """The endpoint was reachable but the exchange failed."""


def _model_name(raw: str) -> str:
    """``deepseek/deepseek-flash`` -> ``deepseek-flash``.

    The repository's model string carries a LiteLLM provider prefix; the
    OpenAI-compatible endpoint wants the bare model name.
    """

    return raw.split("/", 1)[1] if "/" in raw else raw


def _read_env_file(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


def _setting(env_path: str, *names: str, default: str = "") -> str:
    """Environment first, then the repo ``.env``, then the default."""

    file_values = _read_env_file(env_path)
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    for name in names:
        if file_values.get(name):
            return file_values[name]
    return default


class ChatClient:
    """``create(user_prompt=..., system_prompt=...) -> str`` over HTTP."""

    def __init__(
        self,
        *,
        env_path: str,
        base_url: str = "",
        model: str = "",
        timeout: int = DEFAULT_TIMEOUT,
        json_mode: bool = True,
    ) -> None:
        import requests

        self._requests = requests
        key = _setting(env_path, "GFAGENT_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY")
        if not key:
            raise ChatClientError("no DeepSeek key in the environment or .env")
        self.api_key = key
        self.base_url = (base_url or _setting(env_path, "GF_LLM_BASE_URL", default=DEFAULT_BASE_URL)).rstrip("/")
        self.model = _model_name(model or _setting(env_path, "GF_LLM_CHAT_MODEL", default=DEFAULT_MODEL))
        self.timeout = timeout
        self.json_mode = json_mode
        self.calls = 0

    def __call__(self, *, user_prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        return self.create(user_prompt=user_prompt, system_prompt=system_prompt, temperature=temperature)

    def create(
        self,
        *,
        user_prompt: str,
        system_prompt: str,
        temperature: float | None = None,
        json_mode: bool | None = None,
    ) -> str:
        use_json = self.json_mode if json_mode is None else json_mode
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if temperature is not None:
            body["temperature"] = float(temperature)
        if use_json:
            body["response_format"] = {"type": "json_object"}
        self.calls += 1
        response = self._requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.timeout,
        )
        if response.status_code != 200:
            # The body may contain the request echo; truncate rather than log it
            # whole, and never include the key.
            raise ChatClientError(f"HTTP {response.status_code}: {response.text[:300]}")
        payload = _payload_from(response.content)
        try:
            return payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatClientError(f"unexpected response shape: {exc}") from exc


def _payload_from(content: bytes) -> Mapping[str, Any]:
    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        raise ChatClientError("empty response body")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ChatClientError(f"response is not JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ChatClientError("response is not a JSON object")
    return payload
