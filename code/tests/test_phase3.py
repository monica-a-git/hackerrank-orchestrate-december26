"""Phase 3 tests: resilient GeminiRouter fallback/cooldown/cost & cached media_vlm inspector."""

from __future__ import annotations

import asyncio
from collections import Counter
import json
from types import SimpleNamespace

import pytest

from llm.client import AllModelsExhaustedError, GeminiRouter
from tools.metrics_tools import CaseContext
from tools.media_vlm import (
    MediaVLMCache,
    get_unique_media_catalog_entries,
    inspect_creative_media,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    async def asleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeAPIError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _fake_raw_response(
    text: str,
    prompt_tokens: int = 1000,
    cached_tokens: int = 200,
    output_tokens: int = 250,
    thoughts_tokens: int = 50,
):
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        cached_content_token_count=cached_tokens,
        candidates_token_count=output_tokens,
        thoughts_token_count=thoughts_tokens,
    )
    return SimpleNamespace(text=text, usage_metadata=usage)


def _make_fake_client(handler):
    class _Models:
        def generate_content(self, model, contents, config):
            return handler(model, contents, config)

    class _AsyncModels:
        async def generate_content(self, model, contents, config):
            return handler(model, contents, config)

    return SimpleNamespace(models=_Models(), aio=SimpleNamespace(models=_AsyncModels()))


def test_router_rpm_429_cooldown_immediate_failover_no_sleep():
    """RPM 429 must immediately fail over to the next model without sleeping."""
    clock = _FakeClock()
    calls: list[str] = []

    def handler(model, contents, config):
        calls.append(model)
        if model == "gemini-3.8-flash":
            raise _FakeAPIError(429, "429 RESOURCE_EXHAUSTED: RPM limit exceeded, retry in 12s")
        return _fake_raw_response('{"ok": true}')

    router = GeminiRouter(
        api_keys=["fake-key-1"],
        client_factory=lambda _: _make_fake_client(handler),
        clock=clock,
        sleeper=clock.sleep,
        min_interval_override=0.0,
        jitter_ratio=0.0,
    )

    resp = router.generate_content("agent", "hello")
    assert resp.model_used == "gemini-4-hydrogen"
    assert resp.text == '{"ok": true}'
    assert clock.sleeps == []
    assert len(resp.fallback_attempts) == 1
    assert resp.fallback_attempts[0].model == "gemini-3.8-flash"
    assert resp.fallback_attempts[0].action == "cooldown"
    assert resp.input_tokens == 1000
    assert resp.cached_input_tokens == 200
    assert resp.output_tokens == 250
    assert resp.thinking_tokens == 50
    assert resp.actual_cost_usd == 0.0
    assert resp.estimated_standard_cost_usd > 0.0

    # A second immediate call must skip cooling gemini-3.8-flash without calling it again
    resp2 = router.generate_content("agent", "hello again")
    assert resp2.model_used == "gemini-4-hydrogen"
    assert calls == ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-hydrogen"]


def test_router_rpd_429_marks_exhausted_and_skips_permanently():
    """Daily/RPD 429 must mark the model exhausted even after clock advances."""
    clock = _FakeClock()
    calls: list[str] = []

    def handler(model, contents, config):
        calls.append(model)
        if model == "gemini-3.8-flash":
            raise _FakeAPIError(429, "Quota exceeded for RequestsPerDay per_model_per_day")
        return _fake_raw_response("ok")

    router = GeminiRouter(
        api_keys=["fake-key-1"],
        client_factory=lambda _: _make_fake_client(handler),
        clock=clock,
        sleeper=clock.sleep,
        min_interval_override=0.0,
    )

    r1 = router.generate_content("vlm", "test")
    assert r1.model_used == "gemini-3.6-flash"
    states = router.get_model_states()
    assert states["key0:gemini-3.8-flash"]["exhausted"] is True

    # Even much later, exhausted model is skipped
    clock.now += 3600.0
    r2 = router.generate_content("vlm", "test2")
    assert r2.model_used == "gemini-3.6-flash"
    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"]


def test_router_sleeps_only_when_all_models_cooling_and_raises_when_all_exhausted():
    """Router sleeps only when every alive model is cooling, and raises when all exhausted."""
    clock = _FakeClock()
    attempts_m1 = {"n": 0}

    def handler_recover(model, contents, config):
        if model == "m1":
            attempts_m1["n"] += 1
            if attempts_m1["n"] == 1:
                raise _FakeAPIError(503, "503 Service Unavailable")
            return _fake_raw_response("recovered")
        raise _FakeAPIError(429, "RPM limit exceeded, retry in 10s")

    router = GeminiRouter(
        api_keys=["fake-key-1"],
        client_factory=lambda _: _make_fake_client(handler_recover),
        clock=clock,
        sleeper=clock.sleep,
        min_interval_override=0.0,
        base_cooldown_seconds=4.0,
        jitter_ratio=0.0,
    )

    resp = router.generate_content("eval", "ping", models_override=["m1", "m2"])
    assert resp.model_used == "m1"
    assert resp.text == "recovered"
    assert clock.sleeps == [4.0]

    # All models RPD exhausted -> AllModelsExhaustedError immediately
    def handler_dead(model, contents, config):
        raise _FakeAPIError(429, "Daily quota limit reached (RPD)")

    router_dead = GeminiRouter(
        api_keys=["fake-key-1"],
        client_factory=lambda _: _make_fake_client(handler_dead),
        clock=clock,
        sleeper=clock.sleep,
        min_interval_override=0.0,
    )
    with pytest.raises(AllModelsExhaustedError) as exc_info:
        router_dead.generate_content("eval", "ping", models_override=["m1", "m2"])
    assert len(exc_info.value.attempts) == 2


def test_router_async_and_thinking_400_fallback():
    """agenerate_content works and strips thinking_config on 400 thinking errors."""
    clock = _FakeClock()
    seen_configs: list[object] = []

    def handler(model, contents, config):
        seen_configs.append(config.thinking_config)
        if config.thinking_config is not None:
            raise _FakeAPIError(400, "Thinking level is not supported for this model")
        return _fake_raw_response("async-ok")

    router = GeminiRouter(
        api_keys=["fake-key-1"],
        client_factory=lambda _: _make_fake_client(handler),
        clock=clock,
        sleeper=clock.sleep,
        async_sleeper=clock.asleep,
        min_interval_override=0.0,
    )

    resp = asyncio.run(router.agenerate_content("agent", "hi", models_override=["gemini-3.8-flash"]))
    assert resp.text == "async-ok"
    assert seen_configs[0] is not None
    assert seen_configs[1] is None
    assert resp.fallback_attempts[0].action == "retry_without_thinking"


def test_media_vlm_text_only_uses_zero_vlm_calls(tmp_path):
    """text_only ads (case_01 / ad_12) must never invoke the VLM."""
    calls = {"n": 0}

    def handler(model, contents, config):
        calls["n"] += 1
        return _fake_raw_response("{}")

    router = GeminiRouter(
        api_keys=["fake-key"],
        client_factory=lambda _: _make_fake_client(handler),
        min_interval_override=0.0,
    )
    cache = MediaVLMCache(tmp_path / "cache.json")
    ctx = CaseContext.from_case_id("case_01")

    res = inspect_creative_media(ctx, "ad_12", router=router, cache=cache)
    assert calls["n"] == 0
    assert res["vlm_called"] is False
    assert res["media_type"] == "text_only"
    assert res["visual_analysis"]["media_type"] == "text_only"
    assert "ad_12" in res["source_ids"]


def test_media_vlm_image_carousel_video_and_disk_cache(tmp_path):
    """Verify image, 1-call carousel, inline mp4 + video segments, and atomic cache hits."""
    recorded_calls: list[tuple[str, list[str]]] = []

    def handler(model, contents, config):
        part_summary = []
        if isinstance(contents, list):
            for item in contents:
                if isinstance(item, str):
                    part_summary.append("text")
                else:
                    mime = getattr(getattr(item, "inline_data", None), "mime_type", None)
                    part_summary.append(f"part:{mime}")
        recorded_calls.append((model, part_summary))
        payload = {
            "media_type": "mocked",
            "visual_summary": "Detected creative details.",
            "on_screen_text": ["Order ahead in the app"],
            "timeline": [
                {
                    "timestamp_range": "00:03-00:04",
                    "scene_description": "Phone shot showing order ahead in the app",
                    "on_screen_text": ["Order ahead in the app"],
                    "audio_or_voiceover": "Order ahead",
                }
            ],
        }
        return _fake_raw_response(json.dumps(payload))

    router = GeminiRouter(
        api_keys=["fake-key"],
        client_factory=lambda _: _make_fake_client(handler),
        min_interval_override=0.0,
    )
    cache_path = tmp_path / "media_vlm_cache.json"
    cache = MediaVLMCache(cache_path)

    # 1. Peer single image (case_33 / ad_91)
    res_img = inspect_creative_media(
        CaseContext.from_case_id("case_33"), "ad_91", router=router, cache=cache
    )
    assert res_img["vlm_called"] is True
    assert res_img["cache_hit"] is False
    assert res_img["ad_source"] == "peer"
    assert recorded_calls[-1][1] == ["part:image/jpeg", "text"]

    # 2. 3-slide carousel in 1 VLM call (case_32 / ad_103)
    res_car = inspect_creative_media(
        CaseContext.from_case_id("case_32"), "ad_103", router=router, cache=cache
    )
    assert res_car["vlm_called"] is True
    assert res_car["media_type"] == "carousel"
    assert recorded_calls[-1][1].count("part:image/jpeg") == 3

    # 3. Native inline video + cutoff-filtered video_segment_metrics (case_01 / ad_13)
    res_vid = inspect_creative_media(
        CaseContext.from_case_id("case_01"), "ad_13", router=router, cache=cache
    )
    assert res_vid["vlm_called"] is True
    assert res_vid["media_type"] == "video"
    assert recorded_calls[-1][1] == ["part:video/mp4", "text"]
    assert "video-segment_02" in res_vid["source_ids"]
    seg_ranges = [
        s["timestamp_range"]
        for d in res_vid["video_segment_metrics"]
        for s in d["segments"]
    ]
    assert "00:03–00:04" in seg_ranges

    # 4. Reload cache from disk and confirm 0 additional VLM calls + prior entries preserved
    reloaded_cache = MediaVLMCache(cache_path)
    assert len(reloaded_cache.keys()) == 3
    res_vid_cached = inspect_creative_media(
        CaseContext.from_case_id("case_01"), "ad_13", router=router, cache=reloaded_cache
    )
    assert res_vid_cached["vlm_called"] is False
    assert res_vid_cached["cache_hit"] is True
    assert len(recorded_calls) == 3


def test_unique_media_catalog_count():
    """Confirm exact minimum unique media sets across ads.sqlite (80 non-empty sets)."""
    entries = get_unique_media_catalog_entries()
    counts = Counter(e["media_type"] for e in entries)
    assert len(entries) == 80
    assert counts == {"image": 49, "video": 28, "carousel": 3}
