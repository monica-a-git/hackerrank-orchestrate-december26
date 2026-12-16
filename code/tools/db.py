"""Read-only SQLite access, CSV/brief loaders, and strict ISO date cutoff helpers."""

from __future__ import annotations

import csv
import datetime as dt
import functools
import re
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from config import (
    BRIEFS_DIR,
    DB_PATHS,
    MARKETING_REQUESTS_CSV,
    SAMPLE_REQUESTS_CSV,
)

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
_ID_SUFFIX_RE = re.compile(r"(\d+)$")


def parse_iso_date(date_str: str) -> dt.date:
    """Parse an ISO-8601 YYYY-MM-DD date string strictly."""
    return dt.date.fromisoformat(date_str.strip())


def is_on_or_before(date_str: str | None, as_of: str) -> bool:
    """Return True iff date_str is non-empty and <= as_of (strict ISO date comparison)."""
    if not date_str:
        return False
    return parse_iso_date(date_str) <= parse_iso_date(as_of)


def is_after(date_str: str | None, as_of: str) -> bool:
    """Return True iff date_str is non-empty and strictly > as_of."""
    if not date_str:
        return False
    return parse_iso_date(date_str) > parse_iso_date(as_of)


def id_numeric_suffix(record_id: str) -> int:
    """Extract trailing integer from IDs like 'ad-limit_10' for deterministic tie-breaking."""
    match = _ID_SUFFIX_RE.search(record_id or "")
    return int(match.group(1)) if match else 0


def connect_ro(db_name: str) -> sqlite3.Connection:
    """Open a read-only SQLite connection with Row factory."""
    if db_name not in DB_PATHS:
        raise KeyError(f"Unknown database name: {db_name!r}")
    db_path = DB_PATHS[db_name]
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite file not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_connection(db_name: str) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a read-only SQLite connection and closing it cleanly."""
    conn = connect_ro(db_name)
    try:
        yield conn
    finally:
        conn.close()


def query_all(db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Execute a read-only SELECT query and return rows as dictionaries."""
    with db_connection(db_name) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    return float(raw)


def _normalize_request_row(row: dict[str, str]) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "campaign_id": row["campaign_id"],
        "question": row["question"],
        "as_of": row["as_of"],
        "decision_deadline": row["decision_deadline"],
        "budget_usd": float(row["budget_usd"]),
        "objective": row["objective"],
        "success_event": row["success_event"],
        "outcome_value_usd": _parse_optional_float(row.get("outcome_value_usd")),
        "incentive_cost_usd": _parse_optional_float(row.get("incentive_cost_usd")),
        "secondary_metric": row["secondary_metric"],
        "secondary_operator": row["secondary_operator"],
        "secondary_limit_pct": float(row["secondary_limit_pct"]),
    }


def load_requests(sample: bool = False) -> list[dict[str, Any]]:
    """Load and parse marketing requests from CSV."""
    csv_path = SAMPLE_REQUESTS_CSV if sample else MARKETING_REQUESTS_CSV
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return [_normalize_request_row(r) for r in csv.DictReader(handle)]


def load_request_by_case_id(case_id: str, include_sample: bool = True) -> dict[str, Any]:
    """Look up a single request row by case_id."""
    candidates = load_requests(sample=False)
    if include_sample:
        candidates = candidates + load_requests(sample=True)
    for row in candidates:
        if row["case_id"] == case_id:
            return row
    raise KeyError(f"Unknown case_id: {case_id!r}")


def _parse_brief_sections(raw_text: str) -> tuple[str, dict[str, str]]:
    title = ""
    sections: dict[str, str] = {}
    current_heading: str | None = None
    buffer: list[str] = []

    for line in raw_text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            if current_heading is not None:
                sections[current_heading] = "\n".join(buffer).strip()
            current_heading = line[3:].strip().lower().replace(" ", "_")
            buffer = []
        elif current_heading is not None:
            buffer.append(line)

    if current_heading is not None:
        sections[current_heading] = "\n".join(buffer).strip()
    return title, sections


@functools.lru_cache(maxsize=1)
def load_all_briefs() -> dict[str, dict[str, Any]]:
    """Load and index all 30 campaign brief markdown files by campaign_id."""
    briefs: dict[str, dict[str, Any]] = {}
    for md_path in sorted(BRIEFS_DIR.glob("*.md")):
        raw_text = md_path.read_text(encoding="utf-8")
        match = _CAMPAIGN_ID_RE.search(raw_text)
        if not match:
            raise ValueError(f"Campaign ID missing from brief: {md_path}")
        campaign_id = match.group(1).strip()
        title, sections = _parse_brief_sections(raw_text)
        briefs[campaign_id] = {
            "campaign_id": campaign_id,
            "file_name": md_path.name,
            "file_path": str(md_path),
            "title": title,
            "raw_text": raw_text,
            "about": sections.get("what_the_campaign_is_about", ""),
            "success_criteria": sections.get("success_criteria", ""),
            "budget": sections.get("budget", ""),
            "sections": sections,
        }
    return briefs
