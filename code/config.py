"""Central configuration, filesystem paths, free-tier model chains, and pricing."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

load_dotenv(REPO_ROOT / ".env", override=False)

DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
ROOT_OUTPUT_CSV = REPO_ROOT / "output.csv"

EVALUATION_DIR = CODE_DIR / "evaluation"
TRACES_DIR = CODE_DIR / "traces"
CACHE_DIR = CODE_DIR / "cache"
MEDIA_VLM_CACHE_PATH = CACHE_DIR / "media_vlm_cache.json"
MEDIA_VLM_PROMPT_VERSION = "v1"
VIDEO_INLINE_MAX_BYTES = 15 * 1024 * 1024

DB_PATHS: dict[str, Path] = {
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

# Ordered Google AI Studio free-tier fallback chains
AGENT_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]
VLM_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]
EVAL_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.6-flash",
]
ROLE_MODEL_CHAINS: dict[str, list[str]] = {
    "agent": AGENT_MODELS,
    "vlm": VLM_MODELS,
    "eval": EVAL_MODELS,
}

DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", AGENT_MODELS[0])
DEFAULT_VLM_MODEL = os.getenv("VLM_MODEL", VLM_MODELS[0])
DEFAULT_EVAL_MODEL = os.getenv("EVAL_MODEL", EVAL_MODELS[0])

# Free-tier concurrency and pacing defaults
VLM_CONCURRENCY = int(os.getenv("VLM_CONCURRENCY", "2"))
AGENT_CONCURRENCY = int(os.getenv("AGENT_CONCURRENCY", "3"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", str(AGENT_CONCURRENCY)))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_BACKOFF_SECONDS = float(os.getenv("RETRY_BACKOFF_SECONDS", "1.5"))

DEFAULT_MODEL_MIN_INTERVAL_SECONDS = float(os.getenv("DEFAULT_MODEL_MIN_INTERVAL_SECONDS", "3.0"))
MODEL_MIN_INTERVAL_SECONDS: dict[str, float] = {
    "gemini-3.8-flash": 4.0,
    "gemini-4-hydrogen": 4.0,
    "gemini-3.6-flash": 4.0,
    "gemini-3.5-flash-lite": 2.0,
    "gemini-3.1-flash-lite": 2.0,
    "gemini-2.5-flash-lite": 2.0,
    "gemini-2.5-flash": 4.0,
}

# Standard published USD per 1M tokens (used for equivalent-cost reporting alongside $0.00 Free Tier)
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gemini-3.8-flash": {"input": 0.30, "cached_input": 0.075, "output": 2.50},
    "gemini-4-hydrogen": {"input": 0.30, "cached_input": 0.075, "output": 2.50},
    "gemini-3.6-flash": {"input": 0.30, "cached_input": 0.075, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
    "gemini-3.1-flash-lite": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
    "gemini-2.5-flash-lite": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "cached_input": 0.075, "output": 2.50},
    "default": {"input": 0.30, "cached_input": 0.075, "output": 2.50},
}


def get_gemini_api_keys() -> list[str]:
    """Return deduplicated Gemini API keys from GEMINI_API_KEYS and/or GEMINI_API_KEY."""
    keys: list[str] = []
    multi = os.getenv("GEMINI_API_KEYS", "")
    if multi:
        for item in multi.split(","):
            cleaned = item.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
    single = os.getenv("GEMINI_API_KEY", "").strip()
    if single and single not in keys:
        keys.append(single)
    return keys


def estimate_standard_cost_usd(
    model: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
) -> float:
    """Estimate standard published-rate USD cost for token usage."""
    rates = MODEL_PRICING.get(model, MODEL_PRICING["default"])
    uncached_input = max(0, input_tokens - cached_input_tokens)
    billed_output = max(0, output_tokens) + max(0, thinking_tokens)
    cost = (
        (uncached_input / 1_000_000.0) * rates["input"]
        + (max(0, cached_input_tokens) / 1_000_000.0) * rates["cached_input"]
        + (billed_output / 1_000_000.0) * rates["output"]
    )
    return round(cost, 8)


OUTPUT_CSV_COLUMNS: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
