"""Cached native Gemini multimodal creative inspector (text, image, carousel, video)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any

# Allow running directly as `python code/tools/media_vlm.py --smoke`
_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from google.genai import types

from config import (
    DATASET_DIR,
    MEDIA_VLM_CACHE_PATH,
    MEDIA_VLM_PROMPT_VERSION,
    VIDEO_INLINE_MAX_BYTES,
    VLM_CONCURRENCY,
)
from llm.client import GeminiRouter, get_default_router
from tools.brief_tools import get_ad_catalog, _normalize_ad_row
from tools.db import query_all
from tools.metrics_tools import CaseContext, get_performance_metrics

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def canonical_media_key(media_paths: list[str]) -> str:
    """Return a canonical newline-joined string identifying a unique media asset set."""
    return "\n".join(p.strip() for p in media_paths if p.strip())


def cache_entry_key(
    media_paths: list[str],
    prompt_version: str = MEDIA_VLM_PROMPT_VERSION,
) -> str:
    """Build deterministic cache key from prompt_version and canonical media path set."""
    return f"{prompt_version}::{canonical_media_key(media_paths)}"


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _parse_vlm_json(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {"raw_text": raw_text, "parse_error": True}


class MediaVLMCache:
    """Thread-safe persistent atomic JSON cache for creative VLM analyses."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or MEDIA_VLM_CACHE_PATH
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] | None = None

    def _read_disk(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            content = self.cache_path.read_text(encoding="utf-8")
            if not content.strip():
                return {}
            loaded = json.loads(content)
            return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if self._data is None:
                self._data = self._read_disk()
            entry = self._data.get(key)
            return dict(entry) if entry is not None else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            disk_data = self._read_disk()
            if self._data:
                disk_data.update(self._data)
            disk_data[key] = value
            self._data = disk_data

            fd, tmp_name = tempfile.mkstemp(
                prefix=".media_vlm_", suffix=".tmp", dir=str(self.cache_path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    json.dump(disk_data, handle, ensure_ascii=False, indent=2, sort_keys=True)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, self.cache_path)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

    def keys(self) -> list[str]:
        with self._lock:
            if self._data is None:
                self._data = self._read_disk()
            return list(self._data.keys())


def _build_image_prompt(ad: dict[str, Any]) -> str:
    return (
        "You are inspecting a static marketing ad image for an agency budget & creative review.\n"
        f"Brand: {ad.get('brand', '')}\n"
        f"Ad Copy: {ad.get('ad_copy') or ''}\n"
        f"CTA Button: {ad.get('cta') or ''}\n\n"
        "Analyze ONLY what is visibly present in the image and copy. Quote exact on-screen text verbatim.\n"
        "Return a single valid JSON object with these exact keys:\n"
        "{\n"
        '  "media_type": "image",\n'
        '  "visual_summary": "concise 2-3 sentence description of the image scene and focal point",\n'
        '  "subjects_and_objects": ["list of visible people, products, logos, backgrounds"],\n'
        '  "on_screen_text": ["exact text strings visible inside the image"],\n'
        '  "offer_and_cta": "exact visible offer/promo/price/CTA shown in the image or copy",\n'
        '  "language_detected": "ISO/language name of visible text",\n'
        '  "hook_and_framing": "what grabs attention first, shot framing, layout or composition",\n'
        '  "notable_details": ["specific details relevant to eligibility, market/location cues, or A/B tests"]\n'
        "}"
    )


def _build_carousel_prompt(ad: dict[str, Any], slide_count: int) -> str:
    return (
        f"You are inspecting a {slide_count}-slide marketing carousel ad in a single review.\n"
        f"Brand: {ad.get('brand', '')}\n"
        f"Ad Copy: {ad.get('ad_copy') or ''}\n"
        f"CTA Button: {ad.get('cta') or ''}\n\n"
        "Inspect each numbered slide carefully in order. Quote exact on-screen text verbatim.\n"
        "Return a single valid JSON object with these exact keys:\n"
        "{\n"
        '  "media_type": "carousel",\n'
        f'  "slide_count": {slide_count},\n'
        '  "slides": [\n'
        '    {"slide_number": 1, "visual_summary": "...", "on_screen_text": ["..."], "notable_details": ["..."]}\n'
        "  ],\n"
        '  "overall_progression": "how the story/product presentation evolves from Slide 1 to the final slide",\n'
        '  "subjects_and_objects": ["all key visible products, people, backgrounds across slides"],\n'
        '  "on_screen_text": ["all exact text strings visible across slides"],\n'
        '  "offer_and_cta": "visible offer, product claims, or CTA across slides",\n'
        '  "language_detected": "language of visible text",\n'
        '  "hook_and_framing": "what Slide 1 opens with and how framing/composition shifts",\n'
        '  "notable_details": ["details relevant to market, SKU/product match, or creative edit tests"]\n'
        "}"
    )


def _build_video_prompt(ad: dict[str, Any]) -> str:
    return (
        "You are inspecting a marketing video ad for an agency budget & creative-editing review.\n"
        f"Brand: {ad.get('brand', '')}\n"
        f"Ad Copy: {ad.get('ad_copy') or ''}\n"
        f"CTA Button: {ad.get('cta') or ''}\n\n"
        "Watch the entire video carefully and measure all timestamps from 00:00 (start of this video) "
        "using MM:SS-MM:SS or MM:SS format. Quote exact on-screen captions/text and spoken lines.\n"
        "Pay special attention to the opening 00:00-00:03, when the product/app/demo first appears, "
        "and when any CTA or offer appears.\n"
        "Return a single valid JSON object with these exact keys:\n"
        "{\n"
        '  "media_type": "video",\n'
        '  "visual_summary": "concise summary of the video creative from opening to end card",\n'
        '  "opening_shot_00_00_to_00_03": "exact visual and on-screen/audio description of 00:00-00:03",\n'
        '  "timeline": [\n'
        '    {"timestamp_range": "00:00-00:03", "scene_description": "...", "on_screen_text": ["..."], "audio_or_voiceover": "..."}\n'
        "  ],\n"
        '  "on_screen_text": ["all exact on-screen text strings with approximate timestamps if helpful"],\n'
        '  "spoken_audio_summary": "summary or key quotes of spoken voiceover/dialogue/music",\n'
        '  "product_demo_timestamp": "MM:SS-MM:SS when core product/app/UI demo is shown, or null",\n'
        '  "cta_timestamp": "MM:SS-MM:SS when CTA / end card appears, or null",\n'
        '  "subjects_and_objects": ["visible people, phones/devices, products, locations, logos"],\n'
        '  "offer_and_cta": "exact visible offer and CTA",\n'
        '  "language_detected": "language of text/audio",\n'
        '  "hook_and_framing": "what hooks viewers first vs what is delayed",\n'
        '  "notable_details": ["specific creative issues, late demos, text legibility, or market cues"]\n'
        "}"
    )


def _build_text_only_analysis(ad: dict[str, Any]) -> dict[str, Any]:
    copy_text = (ad.get("ad_copy") or "").strip()
    cta = (ad.get("cta") or "").strip()
    brand = (ad.get("brand") or "").strip()
    return {
        "media_type": "text_only",
        "visual_summary": f"Text-only ad for {brand} with no image or video attachment.",
        "subjects_and_objects": [],
        "on_screen_text": [copy_text] if copy_text else [],
        "offer_and_cta": cta or None,
        "language_detected": "unknown",
        "hook_and_framing": copy_text.splitlines()[0] if copy_text else "",
        "notable_details": ["No visual media attached (text_only ad)."],
    }


def _mime_for_image(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def _invoke_vlm_with_media(
    ad: dict[str, Any],
    router: GeminiRouter,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    media_type = ad["media_type"]
    media_paths = [DATASET_DIR / rel for rel in ad["media_paths"]]
    cfg = types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json")

    uploaded_file = None
    upload_client = None
    try:
        if media_type == "image":
            img_path = media_paths[0]
            contents: Any = [
                types.Part.from_bytes(
                    data=img_path.read_bytes(), mime_type=_mime_for_image(img_path)
                ),
                _build_image_prompt(ad),
            ]
        elif media_type == "carousel":
            parts: list[Any] = []
            total = len(media_paths)
            for idx, img_path in enumerate(media_paths, start=1):
                parts.append(f"Slide {idx} of {total}:")
                parts.append(
                    types.Part.from_bytes(
                        data=img_path.read_bytes(), mime_type=_mime_for_image(img_path)
                    )
                )
            parts.append(_build_carousel_prompt(ad, total))
            contents = parts
        elif media_type == "video":
            vid_path = media_paths[0]
            size = vid_path.stat().st_size
            if size <= VIDEO_INLINE_MAX_BYTES:
                video_part: Any = types.Part.from_bytes(
                    data=vid_path.read_bytes(), mime_type="video/mp4"
                )
            else:
                upload_client = router.get_client(0)
                uploaded_file = upload_client.files.upload(file=str(vid_path))
                for _ in range(30):
                    state = getattr(uploaded_file, "state", None)
                    state_str = str(getattr(state, "name", state)).upper()
                    if "ACTIVE" in state_str:
                        break
                    if "FAILED" in state_str:
                        raise RuntimeError(f"Gemini Files upload failed for {vid_path}: {state_str}")
                    time.sleep(1.0)
                    uploaded_file = upload_client.files.get(name=uploaded_file.name)
                video_part = uploaded_file
            contents = [video_part, _build_video_prompt(ad)]
        else:
            raise ValueError(f"Unsupported media_type for VLM call: {media_type!r}")

        llm_resp = router.generate_content("vlm", contents, config=cfg)
        parsed = _parse_vlm_json(llm_resp.text)
        usage = {
            "input_tokens": llm_resp.input_tokens,
            "cached_input_tokens": llm_resp.cached_input_tokens,
            "output_tokens": llm_resp.output_tokens,
            "thinking_tokens": llm_resp.thinking_tokens,
            "latency_ms": llm_resp.latency_ms,
            "estimated_standard_cost_usd": llm_resp.estimated_standard_cost_usd,
            "actual_cost_usd": llm_resp.actual_cost_usd,
            "fallback_attempts": [a.model_dump() for a in llm_resp.fallback_attempts],
        }
        return parsed, llm_resp.model_used, usage
    finally:
        if uploaded_file is not None and upload_client is not None:
            try:
                upload_client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def analyze_ad_media(
    ad: dict[str, Any],
    router: GeminiRouter | None = None,
    cache: MediaVLMCache | None = None,
) -> dict[str, Any]:
    """Analyze an ad's media asset set via disk cache or native Gemini VLM."""
    media_paths = ad.get("media_paths") or []
    if ad.get("media_type") == "text_only" or not media_paths:
        return {
            "media_key": "",
            "cache_key": cache_entry_key([]),
            "vlm_called": False,
            "cache_hit": False,
            "model_used": None,
            "usage": {
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "latency_ms": 0.0,
                "estimated_standard_cost_usd": 0.0,
                "actual_cost_usd": 0.0,
                "fallback_attempts": [],
            },
            "visual_analysis": _build_text_only_analysis(ad),
        }

    c_key = cache_entry_key(media_paths)
    active_cache = cache if cache is not None else MediaVLMCache()
    cached = active_cache.get(c_key)
    if cached is not None:
        return {
            "media_key": canonical_media_key(media_paths),
            "cache_key": c_key,
            "vlm_called": False,
            "cache_hit": True,
            "model_used": cached.get("model_used"),
            "usage": cached.get("usage", {}),
            "visual_analysis": cached.get("visual_analysis", {}),
        }

    active_router = router if router is not None else get_default_router()
    parsed, model_used, usage = _invoke_vlm_with_media(ad, active_router)
    cache_record = {
        "prompt_version": MEDIA_VLM_PROMPT_VERSION,
        "media_key": canonical_media_key(media_paths),
        "media_type": ad["media_type"],
        "representative_ad_id": ad["ad_id"],
        "brand": ad.get("brand"),
        "model_used": model_used,
        "usage": usage,
        "visual_analysis": parsed,
    }
    active_cache.set(c_key, cache_record)

    return {
        "media_key": canonical_media_key(media_paths),
        "cache_key": c_key,
        "vlm_called": True,
        "cache_hit": False,
        "model_used": model_used,
        "usage": usage,
        "visual_analysis": parsed,
    }


def inspect_creative_media(
    ctx: CaseContext,
    ad_id: str,
    router: GeminiRouter | None = None,
    cache: MediaVLMCache | None = None,
) -> dict[str, Any]:
    """Return ad copy/CTA, cached VLM visual analysis, and cutoff-filtered video segments."""
    catalog = get_ad_catalog(ctx.campaign_id, ad_ids=[ad_id], include_peers=True)
    if not catalog:
        raise KeyError(f"Ad {ad_id!r} not found in campaign {ctx.campaign_id!r}")
    ad = catalog[0]

    vlm_res = analyze_ad_media(ad, router=router, cache=cache)

    is_peer = ad["ad_source"] == "peer"
    perf = get_performance_metrics(ctx, include_peers=is_peer)
    delivery_pool = perf["peer_deliveries"] if is_peer else perf["deliveries"]

    video_segments_by_delivery: list[dict[str, Any]] = []
    segment_source_ids: list[str] = []
    for d in delivery_pool:
        if d["ad_id"] != ad_id:
            continue
        segs = d.get("video_segments") or []
        if segs:
            video_segments_by_delivery.append(
                {
                    "delivery_id": d["delivery_id"],
                    "scope_id": d["scope_id"],
                    "delivery_date": d["delivery_date"],
                    "segments": segs,
                }
            )
            for s in segs:
                segment_source_ids.append(s["segment_report_id"])

    return {
        "case_id": ctx.case_id,
        "as_of": ctx.as_of,
        "ad_id": ad["ad_id"],
        "campaign_id": ad["campaign_id"],
        "ad_source": ad["ad_source"],
        "brand": ad["brand"],
        "ad_copy": ad["ad_copy"],
        "cta": ad["cta"],
        "media_type": ad["media_type"],
        "media_paths": ad["media_paths"],
        "vlm_called": vlm_res["vlm_called"],
        "cache_hit": vlm_res["cache_hit"],
        "model_used": vlm_res["model_used"],
        "usage": vlm_res["usage"],
        "visual_analysis": vlm_res["visual_analysis"],
        "video_segment_metrics": video_segments_by_delivery,
        "source_ids": sorted({ad["ad_id"], *segment_source_ids}),
    }


def get_unique_media_catalog_entries() -> list[dict[str, Any]]:
    """Return one representative normalized ad dict per unique non-empty media_paths tuple."""
    rows = query_all("ads", "SELECT * FROM ads ORDER BY ad_id")
    seen: set[str] = set()
    unique_entries: list[dict[str, Any]] = []
    for row in rows:
        ad = _normalize_ad_row(row)
        if ad["media_type"] == "text_only" or not ad["media_paths"]:
            continue
        c_key = canonical_media_key(ad["media_paths"])
        if c_key not in seen:
            seen.add(c_key)
            unique_entries.append(ad)
    return unique_entries


def prewarm_all_media(
    router: GeminiRouter | None = None,
    cache: MediaVLMCache | None = None,
    max_workers: int = VLM_CONCURRENCY,
) -> dict[str, int]:
    """Pre-warm disk cache across every unique non-empty media set in ads.sqlite."""
    entries = get_unique_media_catalog_entries()
    active_router = router if router is not None else get_default_router()
    active_cache = cache if cache is not None else MediaVLMCache()

    stats = {"total_unique": len(entries), "cache_hits": 0, "vlm_calls": 0, "errors": 0}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {
            pool.submit(analyze_ad_media, ad, active_router, active_cache): ad for ad in entries
        }
        for idx, fut in enumerate(as_completed(futures), start=1):
            ad = futures[fut]
            try:
                res = fut.result()
                if res["cache_hit"]:
                    stats["cache_hits"] += 1
                    tag = "CACHE"
                elif res["vlm_called"]:
                    stats["vlm_calls"] += 1
                    tag = f"VLM({res['model_used']})"
                else:
                    tag = "SKIP"
                print(
                    f"[{idx}/{len(entries)}] {ad['ad_id']} ({ad['media_type']}): {tag}",
                    flush=True,
                )
            except Exception as exc:
                stats["errors"] += 1
                print(
                    f"[{idx}/{len(entries)}] {ad['ad_id']} ({ad['media_type']}): ERROR {exc}",
                    flush=True,
                )
    return stats


def _run_smoke() -> int:
    targets = [
        ("case_01", "ad_13"),   # Starbucks video (.mp4)
        ("case_01", "ad_12"),   # Starbucks text_only (0 VLM calls)
        ("case_33", "ad_91"),   # Meesho peer single image (.jpg)
        ("case_32", "ad_103"),  # CHAGEE 3-slide carousel (.jpg)
        ("case_01", "ad_13"),   # Repeat to verify disk cache hit (0 VLM calls)
    ]
    router = get_default_router()
    cache = MediaVLMCache()

    for idx, (case_id, ad_id) in enumerate(targets, start=1):
        ctx = CaseContext.from_case_id(case_id)
        res = inspect_creative_media(ctx, ad_id, router=router, cache=cache)
        print(f"\n=== SMOKE {idx}/{len(targets)}: {case_id} / {ad_id} ({res['media_type']}) ===")
        print(
            json.dumps(
                {
                    "vlm_called": res["vlm_called"],
                    "cache_hit": res["cache_hit"],
                    "model_used": res["model_used"],
                    "usage": res["usage"],
                    "source_ids": res["source_ids"],
                    "visual_analysis": res["visual_analysis"],
                    "video_segment_metrics_count": sum(
                        len(d["segments"]) for d in res["video_segment_metrics"]
                    ),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Cached Gemini VLM creative inspector")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true", help="Run smoke test on 4 sample ads + cache hit")
    group.add_argument("--prewarm-all", action="store_true", help="Pre-warm all unique media in ads.sqlite")
    args = parser.parse_args()

    if args.smoke:
        return _run_smoke()
    if args.prewarm_all:
        stats = prewarm_all_media()
        print("\nPrewarm summary:", json.dumps(stats))
        return 0 if stats["errors"] == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
