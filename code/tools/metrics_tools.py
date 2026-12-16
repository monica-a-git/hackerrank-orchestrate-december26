"""Cutoff-safe metrics, eligibility, ad-limit, and A/B comparison tools."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from tools.db import (
    id_numeric_suffix,
    is_after,
    is_on_or_before,
    load_request_by_case_id,
    query_all,
)


@dataclass(frozen=True)
class CaseContext:
    """Immutable request context locking case_id, campaign_id, and as_of cutoff."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    @classmethod
    def from_request(cls, row: dict[str, Any]) -> CaseContext:
        return cls(
            case_id=row["case_id"],
            campaign_id=row["campaign_id"],
            question=row["question"],
            as_of=row["as_of"],
            decision_deadline=row["decision_deadline"],
            budget_usd=float(row["budget_usd"]),
            objective=row["objective"],
            success_event=row["success_event"],
            outcome_value_usd=row.get("outcome_value_usd"),
            incentive_cost_usd=row.get("incentive_cost_usd"),
            secondary_metric=row["secondary_metric"],
            secondary_operator=row["secondary_operator"],
            secondary_limit_pct=float(row["secondary_limit_pct"]),
        )

    @classmethod
    def from_case_id(cls, case_id: str, include_sample: bool = True) -> CaseContext:
        return cls.from_request(load_request_by_case_id(case_id, include_sample=include_sample))


def _format_ms_ts(ms: int) -> str:
    """Format millisecond timestamp as MM:SS or MM:SS.x when fractional seconds exist."""
    total_sec = ms / 1000.0
    minutes = int(total_sec // 60)
    rem = total_sec - minutes * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{minutes:02d}:{int(round(rem)):02d}"
    sec_str = f"{rem:04.1f}" if rem < 10 else f"{rem:05.1f}"
    return f"{minutes:02d}:{sec_str}"


def _select_latest_snapshot(
    rows: list[dict[str, Any]],
    as_of: str,
    key_fields: tuple[str, ...],
    settled_field: str,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Filter rows to reported_on <= as_of and return the latest snapshot per key."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not is_on_or_before(row.get("reported_on"), as_of):
            continue
        key = tuple(row[k] for k in key_fields)
        grouped[key].append(row)

    selected: dict[tuple[Any, ...], dict[str, Any]] = {}
    for key, candidates in grouped.items():
        candidates.sort(
            key=lambda r: (
                r["reported_on"],
                1 if r.get(settled_field) is not None else 0,
                id_numeric_suffix(r["report_id"]),
            ),
            reverse=True,
        )
        selected[key] = candidates[0]
    return selected


def compute_primary_metric(
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    outcome_status: str = "confirmed",
    signed_contribution_usd: float | None = None,
) -> dict[str, Any]:
    """Compute primary metric dictionary matching output_json.md and sample_output.csv."""
    unit_map = {
        "cost_per_outcome": "USD",
        "max_confirmed_outcomes": "count",
        "net_value": "USD",
    }
    unit = unit_map.get(objective, "USD")

    if outcome_status != "confirmed" or qualifying_outcomes is None:
        return {
            "name": objective,
            "value": None,
            "unit": unit,
            "status": outcome_status,
        }

    if objective == "cost_per_outcome":
        if qualifying_outcomes <= 0:
            return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
        return {
            "name": objective,
            "value": round(spend_usd / qualifying_outcomes, 2),
            "unit": "USD",
            "status": "confirmed",
        }

    if objective == "max_confirmed_outcomes":
        return {
            "name": objective,
            "value": int(qualifying_outcomes),
            "unit": "count",
            "status": "confirmed",
        }

    if objective == "net_value":
        unit_val = outcome_value_usd if outcome_value_usd is not None else signed_contribution_usd
        inc = incentive_cost_usd or 0.0
        outcomes_per_dollar = round(qualifying_outcomes / spend_usd, 6) if spend_usd > 0 else None
        if unit_val is None:
            return {
                "name": objective,
                "value": None,
                "unit": "USD",
                "status": "unavailable",
                "outcomes_per_spend_usd": outcomes_per_dollar,
            }
        net_val = round(qualifying_outcomes * (unit_val - inc) - spend_usd, 2)
        return {
            "name": objective,
            "value": net_val,
            "unit": "USD",
            "status": "confirmed",
            "net_value_per_spend_usd": round(net_val / spend_usd, 2) if spend_usd > 0 else None,
            "outcomes_per_spend_usd": outcomes_per_dollar,
        }

    raise ValueError(f"Unsupported objective: {objective!r}")


def compute_secondary_metric(
    metric_name: str,
    operator: str,
    limit_pct: float,
    report_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute secondary metric rate, status, and limit pass/fail at cutoff."""
    base: dict[str, Any] = {
        "name": metric_name,
        "value": None,
        "unit": "percent",
        "status": "unavailable",
        "operator": operator,
        "limit": limit_pct,
        "meets_limit": None,
    }
    if report_row is None:
        return base

    base["report_id"] = report_row["report_id"]
    base["reported_on"] = report_row["reported_on"]
    base["settles_on"] = report_row.get("settles_on")
    base["window_days"] = report_row["window_days"]

    numerator = report_row.get("numerator")
    denominator = report_row.get("denominator")

    if numerator is None:
        base["status"] = "pending"
        return base

    if denominator is None or denominator <= 0:
        base["status"] = "unavailable"
        return base

    raw_pct = (numerator / denominator) * 100.0
    if operator == "<=":
        meets = raw_pct <= limit_pct + 1e-9
    elif operator == ">=":
        meets = raw_pct >= limit_pct - 1e-9
    else:
        raise ValueError(f"Unsupported secondary_operator: {operator!r}")

    base["value"] = round(raw_pct, 2)
    base["status"] = "confirmed"
    base["meets_limit"] = meets
    base["numerator"] = int(numerator)
    base["denominator"] = int(denominator)
    return base


def get_case_eligibility(ctx: CaseContext) -> dict[str, Any]:
    """Retrieve case scopes and cutoff-filtered ad limits (active vs future-announced)."""
    scopes = query_all(
        "case_scopes",
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (ctx.case_id,),
    )
    scope_ids = [s["scope_id"] for s in scopes]
    scope_map = {s["scope_id"]: s for s in scopes}

    active_limits: list[dict[str, Any]] = []
    future_announced_limits: list[dict[str, Any]] = []
    governing_by_pair: dict[tuple[str, str], dict[str, Any]] = {}

    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        raw_limits = query_all(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) "
            "ORDER BY effective_on, reported_on, limit_id",
            tuple(scope_ids),
        )
        by_pair_active: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for lim in raw_limits:
            if not is_on_or_before(lim["reported_on"], ctx.as_of):
                continue
            lim_copy = dict(lim)
            if is_after(lim["effective_on"], ctx.as_of):
                lim_copy["active_on_as_of"] = False
                future_announced_limits.append(lim_copy)
            else:
                lim_copy["active_on_as_of"] = True
                active_limits.append(lim_copy)
                by_pair_active[(lim["scope_id"], lim["ad_id"])].append(lim_copy)

        for pair, pair_lims in by_pair_active.items():
            pair_lims.sort(
                key=lambda r: (
                    r["effective_on"],
                    r["reported_on"],
                    id_numeric_suffix(r["limit_id"]),
                ),
                reverse=True,
            )
            gov = dict(pair_lims[0])
            scope_cap = scope_map[pair[0]].get("max_spend_usd")
            ad_cap = gov.get("max_spend_usd")
            if gov.get("remaining_capacity") == 0:
                ad_cap = 0.0
            caps = [c for c in (scope_cap, ad_cap) if c is not None]
            gov["effective_max_spend_usd"] = min(caps) if caps else None
            governing_by_pair[pair] = gov

    source_ids = sorted(
        {s["scope_id"] for s in scopes}
        | {l["limit_id"] for l in active_limits}
        | {l["limit_id"] for l in future_announced_limits}
    )

    return {
        "case_id": ctx.case_id,
        "as_of": ctx.as_of,
        "scopes": scopes,
        "scope_map": scope_map,
        "active_limits": active_limits,
        "governing_active_limits": {f"{k[0]}|{k[1]}": v for k, v in governing_by_pair.items()},
        "governing_by_pair": governing_by_pair,
        "future_announced_limits": future_announced_limits,
        "source_ids": source_ids,
    }


def _load_delivery_details(
    ctx: CaseContext,
    deliveries: list[dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    scope_map: dict[str, dict[str, Any]],
    governing_by_pair: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    if not deliveries:
        return [], set()

    deliv_ids = [d["delivery_id"] for d in deliveries]
    placeholders = ",".join("?" for _ in deliv_ids)

    raw_outcomes = query_all(
        "outcome_reports",
        f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders})",
        tuple(deliv_ids),
    )
    latest_outcomes = _select_latest_snapshot(
        raw_outcomes, ctx.as_of, ("delivery_id", "event"), "count"
    )

    raw_secs = query_all(
        "secondary_reports",
        f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders})",
        tuple(deliv_ids),
    )
    latest_secs = _select_latest_snapshot(
        raw_secs, ctx.as_of, ("delivery_id", "metric"), "numerator"
    )

    raw_vsm = query_all(
        "video_segment_metrics",
        f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) "
        "ORDER BY delivery_id, segment_start_ms",
        tuple(deliv_ids),
    )
    vsm_by_deliv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in raw_vsm:
        if not is_on_or_before(seg["reported_on"], ctx.as_of):
            continue
        starts = seg["playbacks_at_start"]
        cta_clicks = seg.get("cta_clicks")
        seg_copy = dict(seg)
        seg_copy["timestamp_range"] = (
            f"{_format_ms_ts(seg['segment_start_ms'])}–{_format_ms_ts(seg['segment_end_ms'])}"
        )
        seg_copy["cta_clicks_per_100_starts"] = (
            round((cta_clicks / starts) * 100.0, 2)
            if cta_clicks is not None and starts > 0
            else None
        )
        vsm_by_deliv[seg["delivery_id"]].append(seg_copy)

    outcomes_by_deliv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (_, _), row in latest_outcomes.items():
        outcomes_by_deliv[row["delivery_id"]].append(row)

    secs_by_deliv: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (did, metric), row in latest_secs.items():
        secs_by_deliv[did][metric] = row

    enriched: list[dict[str, Any]] = []
    source_ids: set[str] = set()

    for d in deliveries:
        did = d["delivery_id"]
        sid = d["scope_id"]
        aid = d["ad_id"]
        ad_info = ads_by_id.get(aid, {})
        sc_info = scope_map.get(sid, {})
        deliv_outcomes = sorted(
            outcomes_by_deliv.get(did, []), key=lambda r: (r["stage"], r["event"])
        )
        funnel_events = [o for o in deliv_outcomes if o["stage"] == "funnel"]
        outcome_events = [o for o in deliv_outcomes if o["stage"] == "outcome"]

        matching_outcome = next(
            (o for o in outcome_events if o["event"] == ctx.success_event), None
        )
        if matching_outcome is None:
            outcome_status = "unavailable"
            qualifying_outcomes = None
        elif matching_outcome["count"] is None:
            outcome_status = "pending"
            qualifying_outcomes = None
        else:
            outcome_status = "confirmed"
            qualifying_outcomes = int(matching_outcome["count"])

        sec_map = secs_by_deliv.get(did, {})
        matching_sec_row = sec_map.get(ctx.secondary_metric)
        sec_metric = compute_secondary_metric(
            ctx.secondary_metric, ctx.secondary_operator, ctx.secondary_limit_pct, matching_sec_row
        )
        prim_metric = compute_primary_metric(
            ctx.objective,
            float(d["spend_usd"]),
            qualifying_outcomes,
            outcome_value_usd=ctx.outcome_value_usd,
            incentive_cost_usd=ctx.incentive_cost_usd,
            outcome_status=outcome_status,
        )

        gov_limit = governing_by_pair.get((sid, aid))
        segments = vsm_by_deliv.get(did, [])

        source_ids.add(did)
        source_ids.add(sid)
        source_ids.add(aid)
        for o in deliv_outcomes:
            source_ids.add(o["report_id"])
        for sr in sec_map.values():
            source_ids.add(sr["report_id"])
        for seg in segments:
            source_ids.add(seg["segment_report_id"])
        if gov_limit:
            source_ids.add(gov_limit["limit_id"])

        enriched.append(
            {
                "delivery_id": did,
                "scope_id": sid,
                "ad_id": aid,
                "ad_source": ad_info.get("ad_source"),
                "brand": ad_info.get("brand"),
                "delivery_date": d["delivery_date"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "interactions": d.get("interactions"),
                "video_starts": d.get("video_starts"),
                "spend_usd": float(d["spend_usd"]),
                "eligible": sc_info.get("eligible"),
                "scope_max_spend_usd": sc_info.get("max_spend_usd"),
                "governing_ad_limit": gov_limit,
                "qualifying_outcomes": qualifying_outcomes,
                "matching_outcome_report": matching_outcome,
                "primary": prim_metric,
                "secondary": sec_metric,
                "funnel_events": funnel_events,
                "outcome_events": outcome_events,
                "all_secondary_reports": list(sec_map.values()),
                "video_segments": segments,
            }
        )

    return enriched, source_ids


def _rollup_scope_ad(
    ctx: CaseContext,
    deliveries: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Roll up delivery metrics per (scope_id, ad_id) across one or more deliveries."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in deliveries:
        grouped[(item["scope_id"], item["ad_id"])].append(item)

    rolled: dict[tuple[str, str], dict[str, Any]] = {}
    for pair, items in grouped.items():
        if len(items) == 1:
            it = items[0]
            rolled[pair] = {
                "scope_id": pair[0],
                "ad_id": pair[1],
                "delivery_ids": [it["delivery_id"]],
                "spend_usd": it["spend_usd"],
                "qualifying_outcomes": it["qualifying_outcomes"],
                "primary": it["primary"],
                "secondary": it["secondary"],
                "eligible": it["eligible"],
                "scope_max_spend_usd": it["scope_max_spend_usd"],
                "governing_ad_limit": it["governing_ad_limit"],
            }
            continue

        total_spend = sum(it["spend_usd"] for it in items)
        out_statuses = [it["primary"]["status"] for it in items]
        if all(s == "confirmed" for s in out_statuses):
            total_outcomes: int | None = sum(int(it["qualifying_outcomes"]) for it in items)
            out_status = "confirmed"
        elif any(s == "pending" for s in out_statuses):
            total_outcomes = None
            out_status = "pending"
        else:
            total_outcomes = None
            out_status = "unavailable"

        prim = compute_primary_metric(
            ctx.objective,
            total_spend,
            total_outcomes,
            outcome_value_usd=ctx.outcome_value_usd,
            incentive_cost_usd=ctx.incentive_cost_usd,
            outcome_status=out_status,
        )

        sec_statuses = [it["secondary"]["status"] for it in items]
        if all(s == "confirmed" for s in sec_statuses):
            tot_num = sum(int(it["secondary"]["numerator"]) for it in items)
            tot_den = sum(int(it["secondary"]["denominator"]) for it in items)
            pooled_row = {
                "report_id": ",".join(it["secondary"]["report_id"] for it in items),
                "reported_on": max(it["secondary"]["reported_on"] for it in items),
                "settles_on": None,
                "window_days": items[0]["secondary"]["window_days"],
                "numerator": tot_num,
                "denominator": tot_den,
            }
            sec = compute_secondary_metric(
                ctx.secondary_metric, ctx.secondary_operator, ctx.secondary_limit_pct, pooled_row
            )
        elif any(s == "pending" for s in sec_statuses):
            sec = {
                "name": ctx.secondary_metric,
                "value": None,
                "unit": "percent",
                "status": "pending",
                "operator": ctx.secondary_operator,
                "limit": ctx.secondary_limit_pct,
                "meets_limit": None,
            }
        else:
            sec = {
                "name": ctx.secondary_metric,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": ctx.secondary_operator,
                "limit": ctx.secondary_limit_pct,
                "meets_limit": None,
            }

        rolled[pair] = {
            "scope_id": pair[0],
            "ad_id": pair[1],
            "delivery_ids": [it["delivery_id"] for it in items],
            "spend_usd": round(total_spend, 2),
            "qualifying_outcomes": total_outcomes,
            "primary": prim,
            "secondary": sec,
            "eligible": items[0]["eligible"],
            "scope_max_spend_usd": items[0]["scope_max_spend_usd"],
            "governing_ad_limit": items[0]["governing_ad_limit"],
        }
    return rolled


def get_performance_metrics(
    ctx: CaseContext,
    include_peers: bool = False,
) -> dict[str, Any]:
    """Retrieve cutoff-safe delivery, outcome, secondary, limit, and video segment data."""
    elig = get_case_eligibility(ctx)
    scope_map = dict(elig["scope_map"])
    scope_ids = list(scope_map.keys())

    ads_rows = query_all("ads", "SELECT * FROM ads WHERE campaign_id = ?", (ctx.campaign_id,))
    ads_by_id = {a["ad_id"]: a for a in ads_rows}

    client_deliveries_raw: list[dict[str, Any]] = []
    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        rows = query_all(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) "
            "ORDER BY delivery_date, delivery_id",
            tuple(scope_ids),
        )
        client_deliveries_raw = [
            r for r in rows if is_on_or_before(r["delivery_date"], ctx.as_of)
        ]

    client_deliveries, client_sources = _load_delivery_details(
        ctx, client_deliveries_raw, ads_by_id, scope_map, elig["governing_by_pair"]
    )
    by_scope_ad = _rollup_scope_ad(ctx, client_deliveries)

    peer_deliveries: list[dict[str, Any]] = []
    peer_sources: set[str] = set()
    if include_peers:
        peer_ad_ids = [aid for aid, a in ads_by_id.items() if a["ad_source"] == "peer"]
        if peer_ad_ids:
            placeholders = ",".join("?" for _ in peer_ad_ids)
            p_delivs = query_all(
                "delivery_report",
                f"SELECT * FROM delivery_report WHERE ad_id IN ({placeholders}) "
                "ORDER BY delivery_date, delivery_id",
                tuple(peer_ad_ids),
            )
            p_delivs = [r for r in p_delivs if is_on_or_before(r["delivery_date"], ctx.as_of)]
            p_scope_ids = sorted({r["scope_id"] for r in p_delivs})
            if p_scope_ids:
                sc_ph = ",".join("?" for _ in p_scope_ids)
                p_scopes = query_all(
                    "case_scopes",
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({sc_ph}) AND case_id IS NULL",
                    tuple(p_scope_ids),
                )
                p_scope_map = {s["scope_id"]: s for s in p_scopes}
                p_delivs = [r for r in p_delivs if r["scope_id"] in p_scope_map]
                peer_deliveries, peer_sources = _load_delivery_details(
                    ctx, p_delivs, ads_by_id, p_scope_map, {}
                )

    all_sources = sorted(set(elig["source_ids"]) | client_sources | peer_sources)
    return {
        "case_id": ctx.case_id,
        "campaign_id": ctx.campaign_id,
        "as_of": ctx.as_of,
        "deliveries": client_deliveries,
        "by_scope_ad": {f"{k[0]}|{k[1]}": v for k, v in by_scope_ad.items()},
        "by_scope_ad_map": by_scope_ad,
        "peer_deliveries": peer_deliveries,
        "source_ids": all_sources,
    }


def get_ab_comparisons(ctx: CaseContext) -> dict[str, Any]:
    """Retrieve cutoff-safe A/B comparisons with pooled multi-delivery arm metrics."""
    perf = get_performance_metrics(ctx, include_peers=False)
    deliv_map = {d["delivery_id"]: d for d in perf["deliveries"]}
    deliv_ids = list(deliv_map.keys())
    if not deliv_ids:
        return {"case_id": ctx.case_id, "as_of": ctx.as_of, "comparisons": [], "source_ids": []}

    placeholders = ",".join("?" for _ in deliv_ids)
    raw_ab = query_all(
        "ab_tests",
        f"SELECT * FROM ab_tests WHERE delivery_id IN ({placeholders}) "
        "ORDER BY comparison_id, arm_id, delivery_id",
        tuple(deliv_ids),
    )

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_ab:
        if not is_on_or_before(row["reported_on"], ctx.as_of):
            continue
        by_comp[row["comparison_id"]].append(row)

    comparisons: list[dict[str, Any]] = []
    source_ids: set[str] = set()

    for comp_id in sorted(by_comp.keys()):
        comp_rows = by_comp[comp_id]
        source_ids.add(comp_id)
        arms_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in comp_rows:
            arms_grouped[r["arm_id"]].append(r)

        arms_out: list[dict[str, Any]] = []
        for arm_id in sorted(arms_grouped.keys()):
            arm_rows = arms_grouped[arm_id]
            arm_delivs = [deliv_map[r["delivery_id"]] for r in arm_rows]
            total_spend = round(sum(d["spend_usd"] for d in arm_delivs), 2)

            out_statuses = [d["primary"]["status"] for d in arm_delivs]
            if all(s == "confirmed" for s in out_statuses):
                total_outcomes: int | None = sum(int(d["qualifying_outcomes"]) for d in arm_delivs)
                out_status = "confirmed"
            elif any(s == "pending" for s in out_statuses):
                total_outcomes = None
                out_status = "pending"
            else:
                total_outcomes = None
                out_status = "unavailable"

            pooled_primary = compute_primary_metric(
                ctx.objective,
                total_spend,
                total_outcomes,
                outcome_value_usd=ctx.outcome_value_usd,
                incentive_cost_usd=ctx.incentive_cost_usd,
                outcome_status=out_status,
            )

            sec_statuses = [d["secondary"]["status"] for d in arm_delivs]
            if all(s == "confirmed" for s in sec_statuses):
                tot_num = sum(int(d["secondary"]["numerator"]) for d in arm_delivs)
                tot_den = sum(int(d["secondary"]["denominator"]) for d in arm_delivs)
                pooled_sec_row = {
                    "report_id": ",".join(d["secondary"]["report_id"] for d in arm_delivs),
                    "reported_on": max(d["secondary"]["reported_on"] for d in arm_delivs),
                    "settles_on": None,
                    "window_days": arm_delivs[0]["secondary"]["window_days"],
                    "numerator": tot_num,
                    "denominator": tot_den,
                }
                pooled_secondary = compute_secondary_metric(
                    ctx.secondary_metric,
                    ctx.secondary_operator,
                    ctx.secondary_limit_pct,
                    pooled_sec_row,
                )
            elif any(s == "pending" for s in sec_statuses):
                pooled_secondary = {
                    "name": ctx.secondary_metric,
                    "value": None,
                    "unit": "percent",
                    "status": "pending",
                    "operator": ctx.secondary_operator,
                    "limit": ctx.secondary_limit_pct,
                    "meets_limit": None,
                }
            else:
                pooled_secondary = {
                    "name": ctx.secondary_metric,
                    "value": None,
                    "unit": "percent",
                    "status": "unavailable",
                    "operator": ctx.secondary_operator,
                    "limit": ctx.secondary_limit_pct,
                    "meets_limit": None,
                }

            for d in arm_delivs:
                source_ids.add(d["delivery_id"])
                if d["matching_outcome_report"]:
                    source_ids.add(d["matching_outcome_report"]["report_id"])
                if d["secondary"].get("report_id"):
                    source_ids.add(d["secondary"]["report_id"])

            arms_out.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted({d["ad_id"] for d in arm_delivs}),
                    "scope_ids": sorted({d["scope_id"] for d in arm_delivs}),
                    "delivery_ids": [d["delivery_id"] for d in arm_delivs],
                    "spend_usd": total_spend,
                    "qualifying_outcomes": total_outcomes,
                    "primary": pooled_primary,
                    "secondary": pooled_secondary,
                    "assignment_methods": [r["assignment_method"] for r in arm_rows],
                    "changed_element": arm_rows[0]["changed_element"],
                    "held_fixed": arm_rows[0]["held_fixed"],
                    "reported_on": max(r["reported_on"] for r in arm_rows),
                }
            )

        comparisons.append(
            {
                "comparison_id": comp_id,
                "reported_on": max(r["reported_on"] for r in comp_rows),
                "arms": arms_out,
            }
        )

    return {
        "case_id": ctx.case_id,
        "as_of": ctx.as_of,
        "comparisons": comparisons,
        "source_ids": sorted(source_ids),
    }
