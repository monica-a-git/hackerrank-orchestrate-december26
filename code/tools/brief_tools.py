"""Tools for retrieving campaign briefs and ad creative catalog entries."""

from __future__ import annotations

from typing import Any

from config import DATASET_DIR
from tools.db import load_all_briefs, query_all

_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def _classify_media(media_paths: list[str]) -> str:
    if not media_paths:
        return "text_only"
    if any(any(p.lower().endswith(ext) for ext in _VIDEO_EXTS) for p in media_paths):
        return "video"
    if len(media_paths) > 1:
        return "carousel"
    return "image"


def _normalize_ad_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_media = row.get("media_path") or ""
    media_paths = [line.strip() for line in raw_media.splitlines() if line.strip()]
    resolved_paths = [str((DATASET_DIR / rel).resolve()) for rel in media_paths]
    return {
        "ad_id": row["ad_id"],
        "campaign_id": row["campaign_id"],
        "ad_source": row["ad_source"],
        "brand": row["brand"],
        "ad_copy": row.get("ad_copy"),
        "cta": row.get("cta"),
        "media_path_raw": raw_media,
        "media_paths": media_paths,
        "resolved_media_paths": resolved_paths,
        "media_type": _classify_media(media_paths),
    }


def get_campaign_brief(campaign_id: str) -> dict[str, Any]:
    """Return the parsed campaign brief for campaign_id."""
    briefs = load_all_briefs()
    if campaign_id not in briefs:
        raise KeyError(f"No brief found for campaign_id={campaign_id!r}")
    return dict(briefs[campaign_id])


def get_ad_catalog(
    campaign_id: str,
    ad_ids: list[str] | None = None,
    include_peers: bool = True,
) -> list[dict[str, Any]]:
    """Return ad catalog rows for campaign_id, splitting carousel media paths cleanly."""
    clauses = ["campaign_id = ?"]
    params: list[Any] = [campaign_id]

    if not include_peers:
        clauses.append("ad_source = 'campaign'")

    if ad_ids is not None:
        if not ad_ids:
            return []
        placeholders = ",".join("?" for _ in ad_ids)
        clauses.append(f"ad_id IN ({placeholders})")
        params.extend(ad_ids)

    sql = (
        "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand "
        f"FROM ads WHERE {' AND '.join(clauses)} ORDER BY ad_source, ad_id"
    )
    rows = query_all("ads", sql, tuple(params))
    return [_normalize_ad_row(r) for r in rows]
