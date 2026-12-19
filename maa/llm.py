"""A tiny provider-agnostic chat client (stdlib only).

Supports provider = mock | openai | anthropic over plain REST (urllib), with:
  * a disk cache keyed by the full request so reruns never re-spend tokens,
  * token + USD usage accounting,
  * retries with backoff.

Only the task content is ever sent to the provider. No personal data, keys, or
file paths are included in requests. Keys are read from the environment.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import config

# Global pacing so concurrent workers share one request rate (for rate-limited
# free tiers). Set MAA_MIN_INTERVAL to the minimum seconds between API calls.
_rate_lock = threading.Lock()
_last_call = [0.0]


def _pace() -> None:
    interval = float(os.environ.get("MAA_MIN_INTERVAL", "0") or 0)
    if interval <= 0:
        return
    with _rate_lock:
        wait = _last_call[0] + interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls
        self.usd += other.usd

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens, "calls": self.calls, "usd": round(self.usd, 6)}


@dataclass
class LLMClient:
    provider: str = field(default_factory=lambda: config.PROVIDER)
    model: str = field(default_factory=lambda: config.MODEL)
    use_cache: bool = True
    mock_fn: Optional[Callable] = None   # callable(messages, system) -> str, for tests
    total: Usage = field(default_factory=Usage)

    # ---- public API --------------------------------------------------------
    def chat(self, messages: list[dict], system: str | None = None,
             temperature: float = 0.0, max_tokens: int = 512, tag: str = "") -> dict:
        """Return {"text": str, "usage": Usage}. `tag` distinguishes otherwise
        identical stochastic samples so each is cached separately."""
        key = self._cache_key(messages, system, temperature, max_tokens, tag)
        cached = self._cache_get(key) if self.use_cache else None
        if cached is not None:
            cu = cached["usage"]
            u = Usage(prompt_tokens=cu["prompt_tokens"],
                      completion_tokens=cu["completion_tokens"], calls=cu["calls"])
            u.usd = self._cost(u)        # recompute in case pricing changed
            self.total.add(u)
            return {"text": cached["text"], "usage": u}

        if self.provider != "mock":
            _pace()
        text, pt, ct = self._dispatch(messages, system, temperature, max_tokens)
        u = Usage(prompt_tokens=pt, completion_tokens=ct, calls=1)
        u.usd = self._cost(u)
        self.total.add(u)
        if self.use_cache:
            self._cache_put(key, {"text": text, "usage": u.as_dict()})
        return {"text": text, "usage": u}

    # ---- dispatch ----------------------------------------------------------
    def _dispatch(self, messages, system, temperature, max_tokens):
        if self.provider == "mock":
            return self._mock(messages, system)
        if self.provider == "openai":
            return self._openai(messages, system, temperature, max_tokens)
        if self.provider == "gemini":
            return self._gemini(messages, system, temperature, max_tokens)
        if self.provider == "anthropic":
            return self._anthropic(messages, system, temperature, max_tokens)
        raise ValueError(f"unknown provider {self.provider!r}")

    def _mock(self, messages, system):
        if self.mock_fn is not None:
            text = self.mock_fn(messages, system)
        else:
            text = "Let me think. The answer is 0."
        pt = sum(len(m["content"].split()) for m in messages) + (len(system.split()) if system else 0)
        return text, pt, len(text.split())

    def _openai_compatible(self, messages, system, temperature, max_tokens, base, key):
        """OpenAI /chat/completions shape — also used by Gemini's compat endpoint."""
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        body = {"model": self.model, "messages": msgs,
                "temperature": temperature, "max_tokens": max_tokens}
        data = self._post(f"{base}/chat/completions", body,
                          {"Authorization": f"Bearer {key}"})
        choices = data.get("choices") or [{}]
        text = (choices[0].get("message") or {}).get("content") or ""
        u = data.get("usage", {})
        return text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))

    def _openai(self, messages, system, temperature, max_tokens):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return self._openai_compatible(messages, system, temperature, max_tokens, base, key)

    def _gemini(self, messages, system, temperature, max_tokens):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set")
        base = os.environ.get("GEMINI_BASE_URL",
                              "https://generativelanguage.googleapis.com/v1beta/openai")
        return self._openai_compatible(messages, system, temperature, max_tokens, base, key)

    def _anthropic(self, messages, system, temperature, max_tokens):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature}
        if system:
            body["system"] = system
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
        data = self._post(f"{base}/messages", body,
                          {"x-api-key": key, "anthropic-version": "2023-06-01"})
        text = "".join(blk.get("text", "") for blk in data.get("content", []))
        u = data.get("usage", {})
        return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))

    # ---- http with retries -------------------------------------------------
    def _post(self, url: str, body: dict, headers: dict) -> dict:
        payload = json.dumps(body).encode("utf-8")
        hdr = {"Content-Type": "application/json", **headers}
        last = None
        for attempt in range(config.MAX_RETRIES):
            try:
                req = urllib.request.Request(url, data=payload, headers=hdr, method="POST")
                with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (429, 500, 502, 503, 529):
                    time.sleep(min(2 ** attempt, 20))
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}")
            except (urllib.error.URLError, TimeoutError) as e:
                last = e
                time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"request failed after retries: {last}")

    # ---- cost / cache ------------------------------------------------------
    def _cost(self, u: Usage) -> float:
        pin, pout = config.price_for(self.model)
        return u.prompt_tokens / 1e6 * pin + u.completion_tokens / 1e6 * pout

    def _cache_key(self, messages, system, temperature, max_tokens, tag) -> str:
        blob = json.dumps({"p": self.provider, "m": self.model, "s": system,
                           "msg": messages, "t": temperature, "mt": max_tokens, "tag": tag},
                          sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str):
        return config.CACHE / f"{key}.json"

    def _cache_get(self, key: str):
        p = self._cache_path(key)
        if p.exists():
            return json.loads(p.read_text())
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        self._cache_path(key).write_text(json.dumps(value))
