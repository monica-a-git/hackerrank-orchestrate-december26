"""Free-tier resilient Gemini router with per-model cooldowns, RPD exhaustion, and fallback."""

from __future__ import annotations

import asyncio
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from config import (
    DEFAULT_MODEL_MIN_INTERVAL_SECONDS,
    MODEL_MIN_INTERVAL_SECONDS,
    ROLE_MODEL_CHAINS,
    estimate_standard_cost_usd,
    get_gemini_api_keys,
)

RoleType = Literal["agent", "vlm", "eval"]
AttemptAction = Literal[
    "cooldown",
    "exhausted",
    "unavailable",
    "retry_without_thinking",
    "auth_error",
    "error",
]

_STATUS_CODE_RE = re.compile(r"\b(400|401|403|404|429|500|502|503|504)\b")
_RETRY_IN_RE = re.compile(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


class FallbackAttempt(BaseModel):
    """Record of a skipped or failed model attempt during routing."""

    model: str
    api_key_index: int
    reason: str
    status_code: int | None = None
    action: AttemptAction


class LLMResponse(BaseModel):
    """Structured response returned by GeminiRouter."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    text: str
    raw_response: Any = None
    model_used: str
    api_key_index: int = 0
    fallback_attempts: list[FallbackAttempt] = Field(default_factory=list)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_ms: float = 0.0
    estimated_standard_cost_usd: float = 0.0
    actual_cost_usd: float = 0.0


class AllModelsExhaustedError(RuntimeError):
    """Raised when every model and API key in the fallback chain is exhausted."""

    def __init__(self, message: str, attempts: list[FallbackAttempt] | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts or []


@dataclass
class _SlotState:
    cooldown_until: float = 0.0
    exhausted: bool = False
    exhausted_reason: str = ""
    transient_strikes: int = 0
    server_error_strikes: int = 0
    last_request_at: float = 0.0
    disable_thinking: bool = False


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    match = _STATUS_CODE_RE.search(str(exc))
    return int(match.group(1)) if match else None


def _is_daily_exhaustion(msg_lower: str) -> bool:
    markers = (
        "per day",
        "per_day",
        "requestsperday",
        "per_model_per_day",
        "rpd",
        "daily limit",
        "daily quota",
    )
    return any(m in msg_lower for m in markers)


def _parse_retry_after_seconds(msg: str) -> float | None:
    match = _RETRY_IN_RE.search(msg)
    return float(match.group(1)) if match else None


def _build_effective_config(
    model: str,
    role: RoleType,
    base_config: types.GenerateContentConfig | dict[str, Any] | None,
    disable_thinking: bool,
) -> types.GenerateContentConfig:
    if base_config is None:
        cfg = types.GenerateContentConfig()
    elif isinstance(base_config, dict):
        cfg = types.GenerateContentConfig(**base_config)
    else:
        cfg = base_config.model_copy(deep=True)

    if disable_thinking:
        cfg.thinking_config = None
        return cfg

    if cfg.thinking_config is None:
        if "2.5" in model:
            budget = 0 if "lite" in model else 256
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=budget)
        else:
            level = (
                types.ThinkingLevel.MINIMAL
                if ("lite" in model or role == "eval")
                else types.ThinkingLevel.LOW
            )
            cfg.thinking_config = types.ThinkingConfig(thinking_level=level)
    return cfg


def _extract_text(resp: Any) -> str:
    text = getattr(resp, "text", None)
    if text is not None:
        return str(text)
    candidates = getattr(resp, "candidates", None) or []
    parts_out: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            pt = getattr(part, "text", None)
            if pt:
                parts_out.append(str(pt))
    return "".join(parts_out)


class GeminiRouter:
    """Rate-limit-aware Gemini router with ordered model fallback and API key rotation."""

    def __init__(
        self,
        api_keys: list[str] | None = None,
        client_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
        async_sleeper: Callable[[float], Any] | None = None,
        min_interval_override: float | None = None,
        base_cooldown_seconds: float = 5.0,
        max_transient_429s: int = 3,
        max_total_wait_seconds: float = 120.0,
        jitter_ratio: float = 0.1,
    ) -> None:
        self._api_keys = list(api_keys) if api_keys is not None else get_gemini_api_keys()
        self._client_factory = client_factory or (lambda key: genai.Client(api_key=key))
        self._clients: dict[int, Any] = {}
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._async_sleeper = async_sleeper or asyncio.sleep
        self._min_interval_override = min_interval_override
        self._base_cooldown_seconds = base_cooldown_seconds
        self._max_transient_429s = max_transient_429s
        self._max_total_wait_seconds = max_total_wait_seconds
        self._jitter_ratio = jitter_ratio
        self._lock = threading.Lock()
        self._states: dict[tuple[int, str], _SlotState] = {}

    @property
    def api_keys_count(self) -> int:
        return len(self._api_keys)

    def get_client(self, api_key_index: int = 0) -> Any:
        """Return (or lazily create) the underlying genai.Client for an API key index."""
        if not self._api_keys:
            raise RuntimeError(
                "No Gemini API key configured. Set GEMINI_API_KEY or GEMINI_API_KEYS in .env or environment."
            )
        with self._lock:
            if api_key_index not in self._clients:
                self._clients[api_key_index] = self._client_factory(self._api_keys[api_key_index])
            return self._clients[api_key_index]

    def _slot(self, key_idx: int, model: str) -> _SlotState:
        key = (key_idx, model)
        if key not in self._states:
            self._states[key] = _SlotState()
        return self._states[key]

    def _min_interval(self, model: str) -> float:
        if self._min_interval_override is not None:
            return self._min_interval_override
        return MODEL_MIN_INTERVAL_SECONDS.get(model, DEFAULT_MODEL_MIN_INTERVAL_SECONDS)

    def get_model_states(self) -> dict[str, dict[str, Any]]:
        """Snapshot per-slot cooldown/exhaustion state for diagnostics and tests."""
        with self._lock:
            return {
                f"key{k_idx}:{model}": {
                    "cooldown_until": st.cooldown_until,
                    "exhausted": st.exhausted,
                    "exhausted_reason": st.exhausted_reason,
                    "transient_strikes": st.transient_strikes,
                    "server_error_strikes": st.server_error_strikes,
                    "disable_thinking": st.disable_thinking,
                }
                for (k_idx, model), st in self._states.items()
            }

    def _resolve_chain(
        self, role: RoleType, models_override: list[str] | None
    ) -> list[str]:
        if models_override is not None:
            return list(models_override)
        if role not in ROLE_MODEL_CHAINS:
            raise ValueError(f"Unknown role {role!r}; expected one of {list(ROLE_MODEL_CHAINS)}")
        return list(ROLE_MODEL_CHAINS[role])

    def _pick_ready_slot(
        self, models: list[str]
    ) -> tuple[int, str, float, bool] | tuple[None, None, float | None, bool]:
        """Select first non-exhausted, non-cooling slot; else return min wait time."""
        now = self._clock()
        with self._lock:
            earliest_ready: float | None = None
            any_alive = False
            for model in models:
                for key_idx in range(len(self._api_keys)):
                    st = self._slot(key_idx, model)
                    if st.exhausted:
                        continue
                    any_alive = True
                    if st.cooldown_until > now:
                        wait = st.cooldown_until - now
                        earliest_ready = wait if earliest_ready is None else min(earliest_ready, wait)
                        continue
                    pacing_wait = 0.0
                    min_iv = self._min_interval(model)
                    if st.last_request_at > 0 and min_iv > 0:
                        elapsed = now - st.last_request_at
                        if elapsed < min_iv:
                            pacing_wait = min_iv - elapsed
                    return key_idx, model, pacing_wait, st.disable_thinking
            return None, None, earliest_ready, any_alive

    def _mark_request_sent(self, key_idx: int, model: str) -> None:
        now = self._clock()
        with self._lock:
            self._slot(key_idx, model).last_request_at = now

    def _mark_request_succeeded(self, key_idx: int, model: str) -> None:
        with self._lock:
            st = self._slot(key_idx, model)
            st.transient_strikes = 0
            st.server_error_strikes = 0

    def _handle_failure(
        self,
        key_idx: int,
        model: str,
        models: list[str],
        exc: Exception,
    ) -> tuple[FallbackAttempt, bool]:
        """Classify failure, update slot state, and return (attempt, retry_immediately)."""
        status_code = _extract_status_code(exc)
        msg = str(exc)
        msg_lower = msg.lower()
        now = self._clock()

        with self._lock:
            st = self._slot(key_idx, model)

            if status_code in (401, 403) or "api_key_invalid" in msg_lower or "api key not valid" in msg_lower:
                for m in models:
                    ms = self._slot(key_idx, m)
                    ms.exhausted = True
                    ms.exhausted_reason = f"auth_error ({status_code})"
                return (
                    FallbackAttempt(
                        model=model,
                        api_key_index=key_idx,
                        reason=msg[:240],
                        status_code=status_code,
                        action="auth_error",
                    ),
                    False,
                )

            if (
                status_code == 404
                or "not_found" in msg_lower
                or "is not found" in msg_lower
                or "not supported for generatecontent" in msg_lower
            ):
                st.exhausted = True
                st.exhausted_reason = f"unavailable ({status_code})"
                return (
                    FallbackAttempt(
                        model=model,
                        api_key_index=key_idx,
                        reason=msg[:240],
                        status_code=status_code,
                        action="unavailable",
                    ),
                    False,
                )

            if status_code == 400 and "thinking" in msg_lower and not st.disable_thinking:
                st.disable_thinking = True
                return (
                    FallbackAttempt(
                        model=model,
                        api_key_index=key_idx,
                        reason=msg[:240],
                        status_code=status_code,
                        action="retry_without_thinking",
                    ),
                    True,
                )

            is_rate_limit = (
                status_code == 429
                or "resource_exhausted" in msg_lower
                or "rate limit" in msg_lower
                or "quota" in msg_lower
            )
            if is_rate_limit:
                if _is_daily_exhaustion(msg_lower):
                    st.exhausted = True
                    st.exhausted_reason = "daily_quota_exhausted"
                    return (
                        FallbackAttempt(
                            model=model,
                            api_key_index=key_idx,
                            reason=msg[:240],
                            status_code=status_code or 429,
                            action="exhausted",
                        ),
                        False,
                    )

                st.transient_strikes += 1
                if st.transient_strikes >= self._max_transient_429s:
                    st.exhausted = True
                    st.exhausted_reason = f"repeated_429 ({st.transient_strikes}x)"
                    return (
                        FallbackAttempt(
                            model=model,
                            api_key_index=key_idx,
                            reason=msg[:240],
                            status_code=status_code or 429,
                            action="exhausted",
                        ),
                        False,
                    )

                parsed_retry = _parse_retry_after_seconds(msg)
                base_wait = (
                    parsed_retry
                    if parsed_retry is not None
                    else min(60.0, self._base_cooldown_seconds * (2 ** (st.transient_strikes - 1)))
                )
                jitter = random.uniform(0.0, self._jitter_ratio * base_wait) if self._jitter_ratio > 0 else 0.0
                st.cooldown_until = now + base_wait + jitter
                return (
                    FallbackAttempt(
                        model=model,
                        api_key_index=key_idx,
                        reason=msg[:240],
                        status_code=status_code or 429,
                        action="cooldown",
                    ),
                    False,
                )

            is_transient_server = (
                status_code in (500, 502, 503, 504)
                or "unavailable" in msg_lower
                or "overloaded" in msg_lower
                or "timed out" in msg_lower
                or "timeout" in msg_lower
                or "connection" in msg_lower
            )
            if is_transient_server:
                st.server_error_strikes += 1
                base_wait = min(
                    120.0,
                    self._base_cooldown_seconds * (2 ** min(st.server_error_strikes - 1, 5)),
                )
                jitter = random.uniform(0.0, self._jitter_ratio * base_wait) if self._jitter_ratio > 0 else 0.0
                st.cooldown_until = now + base_wait + jitter
                return (
                    FallbackAttempt(
                        model=model,
                        api_key_index=key_idx,
                        reason=msg[:240],
                        status_code=status_code,
                        action="cooldown",
                    ),
                    False,
                )

            st.exhausted = True
            st.exhausted_reason = f"non_retryable ({status_code})"
            return (
                FallbackAttempt(
                    model=model,
                    api_key_index=key_idx,
                    reason=msg[:240],
                    status_code=status_code,
                    action="error",
                ),
                False,
            )

    def _build_llm_response(
        self,
        raw_resp: Any,
        model_used: str,
        key_idx: int,
        attempts: list[FallbackAttempt],
        latency_ms: float,
    ) -> LLMResponse:
        usage = getattr(raw_resp, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        cached_input_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        thinking_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)

        std_cost = estimate_standard_cost_usd(
            model_used,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
        )
        return LLMResponse(
            text=_extract_text(raw_resp),
            raw_response=raw_resp,
            model_used=model_used,
            api_key_index=key_idx,
            fallback_attempts=attempts,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            latency_ms=round(latency_ms, 2),
            estimated_standard_cost_usd=std_cost,
            actual_cost_usd=0.0,
        )

    def generate_content(
        self,
        role: RoleType,
        contents: Any,
        config: types.GenerateContentConfig | dict[str, Any] | None = None,
        models_override: list[str] | None = None,
    ) -> LLMResponse:
        """Synchronously call Gemini using ordered model fallback and rate-limit recovery."""
        if not self._api_keys:
            raise RuntimeError(
                "No Gemini API key configured. Set GEMINI_API_KEY or GEMINI_API_KEYS in .env or environment."
            )
        models = self._resolve_chain(role, models_override)
        attempts: list[FallbackAttempt] = []
        total_waited = 0.0

        while True:
            key_idx, model, wait_sec, third = self._pick_ready_slot(models)
            if key_idx is None or model is None:
                any_alive = bool(third)
                if not any_alive or wait_sec is None:
                    raise AllModelsExhaustedError(
                        f"All models exhausted for role={role!r}: {models}", attempts=attempts
                    )
                sleep_for = max(0.05, wait_sec)
                if total_waited + sleep_for > self._max_total_wait_seconds:
                    raise AllModelsExhaustedError(
                        f"Exceeded max wait ({self._max_total_wait_seconds}s) waiting for cooldowns on role={role!r}",
                        attempts=attempts,
                    )
                self._sleeper(sleep_for)
                total_waited += sleep_for
                continue

            if wait_sec > 0:
                self._sleeper(wait_sec)
                total_waited += wait_sec

            disable_thinking = bool(third)
            while True:
                eff_cfg = _build_effective_config(model, role, config, disable_thinking)
                client = self.get_client(key_idx)
                t0 = self._clock()
                self._mark_request_sent(key_idx, model)
                try:
                    raw_resp = client.models.generate_content(
                        model=model, contents=contents, config=eff_cfg
                    )
                    self._mark_request_succeeded(key_idx, model)
                    latency_ms = max(0.0, (self._clock() - t0) * 1000.0)
                    return self._build_llm_response(raw_resp, model, key_idx, attempts, latency_ms)
                except Exception as exc:
                    attempt, retry_same = self._handle_failure(key_idx, model, models, exc)
                    attempts.append(attempt)
                    if retry_same:
                        disable_thinking = True
                        continue
                    break

    async def agenerate_content(
        self,
        role: RoleType,
        contents: Any,
        config: types.GenerateContentConfig | dict[str, Any] | None = None,
        models_override: list[str] | None = None,
    ) -> LLMResponse:
        """Asynchronously call Gemini using ordered model fallback and rate-limit recovery."""
        if not self._api_keys:
            raise RuntimeError(
                "No Gemini API key configured. Set GEMINI_API_KEY or GEMINI_API_KEYS in .env or environment."
            )
        models = self._resolve_chain(role, models_override)
        attempts: list[FallbackAttempt] = []
        total_waited = 0.0

        while True:
            key_idx, model, wait_sec, third = self._pick_ready_slot(models)
            if key_idx is None or model is None:
                any_alive = bool(third)
                if not any_alive or wait_sec is None:
                    raise AllModelsExhaustedError(
                        f"All models exhausted for role={role!r}: {models}", attempts=attempts
                    )
                sleep_for = max(0.05, wait_sec)
                if total_waited + sleep_for > self._max_total_wait_seconds:
                    raise AllModelsExhaustedError(
                        f"Exceeded max wait ({self._max_total_wait_seconds}s) waiting for cooldowns on role={role!r}",
                        attempts=attempts,
                    )
                await self._async_sleeper(sleep_for)
                total_waited += sleep_for
                continue

            if wait_sec > 0:
                await self._async_sleeper(wait_sec)
                total_waited += wait_sec

            disable_thinking = bool(third)
            while True:
                eff_cfg = _build_effective_config(model, role, config, disable_thinking)
                client = self.get_client(key_idx)
                t0 = self._clock()
                self._mark_request_sent(key_idx, model)
                try:
                    raw_resp = await client.aio.models.generate_content(
                        model=model, contents=contents, config=eff_cfg
                    )
                    self._mark_request_succeeded(key_idx, model)
                    latency_ms = max(0.0, (self._clock() - t0) * 1000.0)
                    return self._build_llm_response(raw_resp, model, key_idx, attempts, latency_ms)
                except Exception as exc:
                    attempt, retry_same = self._handle_failure(key_idx, model, models, exc)
                    attempts.append(attempt)
                    if retry_same:
                        disable_thinking = True
                        continue
                    break


_DEFAULT_ROUTER_LOCK = threading.Lock()
_DEFAULT_ROUTER: GeminiRouter | None = None


def get_default_router() -> GeminiRouter:
    """Return a shared singleton GeminiRouter instance."""
    global _DEFAULT_ROUTER
    with _DEFAULT_ROUTER_LOCK:
        if _DEFAULT_ROUTER is None:
            _DEFAULT_ROUTER = GeminiRouter()
        return _DEFAULT_ROUTER
