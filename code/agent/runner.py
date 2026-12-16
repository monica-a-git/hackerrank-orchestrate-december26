"""Tool-hydrated single-pass + conditional repair runner with atomic trace logging."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from google.genai import types
from pydantic import ValidationError

from agent.prompts import build_repair_contents, build_synthesis_contents
from config import TRACES_DIR
from llm.client import GeminiRouter, LLMResponse, get_default_router
from schemas import CampaignPlan, _format_number
from tools.brief_tools import get_ad_catalog, get_campaign_brief
from tools.db import parse_iso_date
from tools.media_vlm import MediaVLMCache, inspect_creative_media
from tools.metrics_tools import (
    CaseContext,
    get_ab_comparisons,
    get_case_eligibility,
    get_performance_metrics,
)
from tools.validator import validate_plan_draft

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_CONTRIBUTION_RE = re.compile(r"Contribution\s+is\s+\$(\d+(?:\.\d+)?)", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _parse_plan_json(raw_text: str) -> tuple[CampaignPlan | None, str | None]:
    cleaned = _strip_fences(raw_text)
    candidate = cleaned
    if not candidate.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON output: {exc}"
    try:
        plan = CampaignPlan.model_validate(parsed)
        return plan, None
    except ValidationError as exc:
        return None, f"Pydantic CampaignPlan validation error: {exc}"


def _compact_creative_inspection(insp: dict[str, Any]) -> dict[str, Any]:
    """Trim runtime token/cache boilerplate before embedding creative analysis into dossier."""
    return {
        "ad_id": insp["ad_id"],
        "ad_source": insp["ad_source"],
        "brand": insp["brand"],
        "ad_copy": insp["ad_copy"],
        "cta": insp["cta"],
        "media_type": insp["media_type"],
        "media_paths": insp["media_paths"],
        "visual_analysis": insp["visual_analysis"],
        "video_segment_metrics": insp["video_segment_metrics"],
        "source_ids": insp["source_ids"],
    }


def _build_decision_metrics_template(
    elig: dict[str, Any],
    perf: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build exact DecisionMetricItem templates for all eligible-scope client deliveries."""
    scope_map = elig["scope_map"]
    templates: list[dict[str, Any]] = []
    for (sid, aid), rolled in sorted(
        perf["by_scope_ad_map"].items(), key=lambda kv: (kv[0][0], kv[0][1])
    ):
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            continue
        prim = dict(rolled["primary"])
        sec = dict(rolled["secondary"])
        sec_out: dict[str, Any] = {
            "name": sec["name"],
            "value": None if sec["value"] is None else _format_number(sec["value"]),
            "unit": sec["unit"],
            "status": sec["status"],
            "operator": sec["operator"],
            "limit": _format_number(sec["limit"]),
            "meets_limit": sec["meets_limit"],
        }
        if sec.get("numerator") is not None:
            sec_out["numerator"] = int(sec["numerator"])
        if sec.get("denominator") is not None:
            sec_out["denominator"] = int(sec["denominator"])

        templates.append(
            {
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "spend_usd": _format_number(rolled["spend_usd"]),
                "qualifying_outcomes": rolled["qualifying_outcomes"],
                "primary": {
                    "name": prim["name"],
                    "value": None if prim["value"] is None else _format_number(prim["value"]),
                    "unit": prim["unit"],
                    "status": prim["status"],
                },
                "secondary": sec_out,
            }
        )
    return templates


def _compute_effective_caps(elig: dict[str, Any], perf: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute tighter active cap per eligible (scope_id, ad_id)."""
    scope_map = elig["scope_map"]
    gov_map = elig["governing_by_pair"]
    pairs: set[tuple[str, str]] = set()
    for sid, aid in perf["by_scope_ad_map"].keys():
        if scope_map.get(sid, {}).get("eligible") == 1:
            pairs.add((sid, aid))
    for (sid, aid) in gov_map.keys():
        if scope_map.get(sid, {}).get("eligible") == 1:
            pairs.add((sid, aid))

    caps_out: list[dict[str, Any]] = []
    for sid, aid in sorted(pairs):
        sc = scope_map[sid]
        scope_cap = sc.get("max_spend_usd")
        gov = gov_map.get((sid, aid))
        ad_cap = gov.get("max_spend_usd") if gov else None
        if gov and gov.get("remaining_capacity") == 0:
            ad_cap = 0.0
        candidates = [float(c) for c in (scope_cap, ad_cap) if c is not None]
        eff_cap = min(candidates) if candidates else None
        caps_out.append(
            {
                "scope_id": sid,
                "ad_id": aid,
                "scope_max_spend_usd": scope_cap,
                "governing_ad_limit": {
                    "limit_id": gov["limit_id"],
                    "max_spend_usd": gov["max_spend_usd"],
                    "remaining_capacity": gov["remaining_capacity"],
                    "effective_on": gov["effective_on"],
                    "reported_on": gov["reported_on"],
                    "reason": gov["reason"],
                }
                if gov
                else None,
                "effective_max_spend_usd": eff_cap,
            }
        )
    return caps_out


def _is_special_booking_structure(ctx: CaseContext, elig: dict[str, Any]) -> str | None:
    """Return reason if question/limits specify indivisible blocks or fixed non-proratable options."""
    q_lower = ctx.question.lower()
    if any(
        kw in q_lower
        for kw in ("complete block", "no partial blocks", "full-budget alternatives", "at most one")
    ) or any("indivisible booking" in (l.get("reason") or "").lower() for l in elig["active_limits"]):
        return "Indivisible single-block reservation rule active; book at most one complete quoted block."
    if "cannot be prorated" in q_lower or "fixed booking options" in q_lower:
        return "Fixed non-proratable booking options/bundle rule active; evaluate exact fixed option combinations."
    return None


def _compute_greedy_baseline(
    ctx: CaseContext,
    elig: dict[str, Any],
    perf: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic greedy rollout respecting eligibility, caps, and secondary guardrails."""
    special_reason = _is_special_booking_structure(ctx, elig)
    if special_reason:
        return {"disabled_reason": special_reason}
    if ctx.budget_usd <= 0:
        return {"allocations": [], "unallocated_budget_usd": 0}

    scope_map = elig["scope_map"]
    gov_map = elig["governing_by_pair"]
    eligible_candidates: list[tuple[tuple[float, float, str, str], dict[str, Any]]] = []

    for (sid, aid), rolled in perf["by_scope_ad_map"].items():
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            continue
        sec = rolled["secondary"]
        prim = rolled["primary"]
        if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
            continue
        if prim.get("status") != "confirmed" or prim.get("value") is None:
            continue

        gov = gov_map.get((sid, aid))
        if gov and gov.get("remaining_capacity") == 0:
            continue
        ad_cap = gov.get("max_spend_usd") if gov else None
        if ad_cap is not None and float(ad_cap) <= 0:
            continue
        scope_cap = sc.get("max_spend_usd")
        if scope_cap is not None and float(scope_cap) <= 0:
            continue

        if ctx.objective == "cost_per_outcome":
            sort_key = (float(prim["value"]), -float(rolled["qualifying_outcomes"] or 0), sid, aid)
        elif ctx.objective == "max_confirmed_outcomes":
            sort_key = (-float(prim["value"]), -float(rolled["qualifying_outcomes"] or 0), sid, aid)
        else:  # net_value: rank by net_value_per_spend_usd DESC, then net_value DESC
            nv_per_dollar = prim.get("net_value_per_spend_usd")
            if nv_per_dollar is None:
                nv_per_dollar = float(prim["value"]) / max(1e-9, float(rolled["spend_usd"]))
            sort_key = (-float(nv_per_dollar), -float(prim["value"]), sid, aid)

        eligible_candidates.append(
            (
                sort_key,
                {
                    "scope_id": sid,
                    "ad_id": aid,
                    "scope_cap": float(scope_cap) if scope_cap is not None else None,
                    "ad_cap": float(ad_cap) if ad_cap is not None else None,
                },
            )
        )

    eligible_candidates.sort(key=lambda x: x[0])

    remaining_budget = float(ctx.budget_usd)
    remaining_scope_cap: dict[str, float] = {
        sid: float(sc["max_spend_usd"])
        for sid, sc in scope_map.items()
        if sc.get("max_spend_usd") is not None
    }
    allocs: list[dict[str, Any]] = []

    for _, cand in eligible_candidates:
        if remaining_budget <= 1e-9:
            break
        sid = cand["scope_id"]
        aid = cand["ad_id"]
        bounds = [remaining_budget]
        if sid in remaining_scope_cap:
            bounds.append(remaining_scope_cap[sid])
        if cand["ad_cap"] is not None:
            bounds.append(cand["ad_cap"])
        alloc_amt = min(bounds)
        if alloc_amt <= 1e-6:
            continue
        alloc_clean = _format_number(alloc_amt)
        allocs.append(
            {
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "allocation_usd": alloc_clean,
            }
        )
        remaining_budget = max(0.0, remaining_budget - float(alloc_amt))
        if sid in remaining_scope_cap:
            remaining_scope_cap[sid] = max(0.0, remaining_scope_cap[sid] - float(alloc_amt))

    return {
        "allocations": allocs,
        "unallocated_budget_usd": _format_number(remaining_budget),
    }


def _compute_projected_net_value_hints(
    ctx: CaseContext,
    elig: dict[str, Any],
    perf: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute exact projected net_value hints when ad_limits.reason gives per-ad contribution."""
    if ctx.objective != "net_value" or ctx.outcome_value_usd is not None:
        return []
    scope_map = elig["scope_map"]
    gov_map = elig["governing_by_pair"]
    hints: list[dict[str, Any]] = []
    for (sid, aid), rolled in sorted(perf["by_scope_ad_map"].items()):
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            continue
        gov = gov_map.get((sid, aid))
        if not gov or not gov.get("reason"):
            continue
        match = _CONTRIBUTION_RE.search(gov["reason"])
        if not match:
            continue
        contrib = float(match.group(1))
        inc = float(ctx.incentive_cost_usd or 0.0)
        spend = float(rolled["spend_usd"])
        outcomes = rolled["qualifying_outcomes"]
        if outcomes is None or spend <= 0:
            continue
        outcomes_per_dollar = outcomes / spend
        res_price = float(gov["max_spend_usd"]) if gov.get("max_spend_usd") is not None else float(ctx.budget_usd)
        proj_outcomes = math.floor(res_price * outcomes_per_dollar)
        unit_net = contrib - inc
        proj_net_val = round(proj_outcomes * unit_net - res_price, 2)
        hints.append(
            {
                "scope_id": sid,
                "ad_id": aid,
                "limit_id": gov["limit_id"],
                "reservation_price_usd": _format_number(res_price),
                "historical_spend_usd": _format_number(spend),
                "historical_outcomes": outcomes,
                "outcomes_per_spend_usd": round(outcomes_per_dollar, 6),
                "projected_outcomes_floor": proj_outcomes,
                "signed_contribution_usd": contrib,
                "incentive_cost_usd": inc,
                "unit_net_contribution_usd": round(unit_net, 4),
                "projected_net_value_usd": proj_net_val,
                "secondary_status": rolled["secondary"]["status"],
                "secondary_meets_limit": rolled["secondary"]["meets_limit"],
            }
        )
    return hints


def _compute_indivisible_block_hints(
    ctx: CaseContext,
    elig: dict[str, Any],
    perf: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute exact floor outcome projections for indivisible signed booking blocks."""
    q_lower = ctx.question.lower()
    is_indivisible = any(
        kw in q_lower for kw in ("complete block", "no partial blocks")
    ) or any("indivisible booking" in (l.get("reason") or "").lower() for l in elig["active_limits"])
    if not is_indivisible:
        return []

    scope_map = elig["scope_map"]
    gov_map = elig["governing_by_pair"]
    hints: list[dict[str, Any]] = []
    for (sid, aid), rolled in sorted(perf["by_scope_ad_map"].items()):
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            continue
        gov = gov_map.get((sid, aid))
        if not gov or gov.get("max_spend_usd") is None:
            continue
        block_price = float(gov["max_spend_usd"])
        spend = float(rolled["spend_usd"])
        outcomes = rolled["qualifying_outcomes"]
        if spend <= 0 or outcomes is None or block_price <= 0:
            continue
        proj_outcomes = math.floor((block_price / spend) * outcomes)
        hints.append(
            {
                "scope_id": sid,
                "ad_id": aid,
                "limit_id": gov["limit_id"],
                "block_price_usd": _format_number(block_price),
                "fits_budget": block_price <= float(ctx.budget_usd) + 1e-6,
                "historical_spend_usd": _format_number(spend),
                "historical_outcomes": outcomes,
                "projected_outcomes_floor": proj_outcomes,
                "secondary_status": rolled["secondary"]["status"],
                "secondary_meets_limit": rolled["secondary"]["meets_limit"],
            }
        )
    return hints


def hydrate_case_dossier(
    ctx: CaseContext,
    cache: MediaVLMCache | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all deterministic Phase 2/3 tools for ctx and build a compact, cutoff-safe dossier."""
    tool_calls: list[dict[str, Any]] = []
    active_cache = cache if cache is not None else MediaVLMCache()

    brief = get_campaign_brief(ctx.campaign_id)
    tool_calls.append(
        {"tool": "get_campaign_brief", "args": {"campaign_id": ctx.campaign_id}, "summary": brief["title"]}
    )

    elig = get_case_eligibility(ctx)
    tool_calls.append(
        {
            "tool": "get_case_eligibility",
            "args": {"case_id": ctx.case_id, "as_of": ctx.as_of},
            "summary": {
                "scopes": len(elig["scopes"]),
                "active_limits": len(elig["active_limits"]),
                "future_announced_limits": len(elig["future_announced_limits"]),
            },
        }
    )

    perf = get_performance_metrics(ctx, include_peers=True)
    tool_calls.append(
        {
            "tool": "get_performance_metrics",
            "args": {"case_id": ctx.case_id, "as_of": ctx.as_of, "include_peers": True},
            "summary": {
                "deliveries": len(perf["deliveries"]),
                "scope_ad_pairs": len(perf["by_scope_ad_map"]),
                "peer_deliveries": len(perf["peer_deliveries"]),
            },
        }
    )

    ab_data = get_ab_comparisons(ctx)
    tool_calls.append(
        {
            "tool": "get_ab_comparisons",
            "args": {"case_id": ctx.case_id, "as_of": ctx.as_of},
            "summary": {"comparisons": len(ab_data["comparisons"])},
        }
    )

    catalog = get_ad_catalog(ctx.campaign_id, include_peers=True)
    tool_calls.append(
        {
            "tool": "get_ad_catalog",
            "args": {"campaign_id": ctx.campaign_id, "include_peers": True},
            "summary": {"ads": len(catalog)},
        }
    )

    # Identify all ads referenced by deliveries, active/future limits, or peer benchmarks
    case_ad_ids: set[str] = {d["ad_id"] for d in perf["deliveries"]}
    for lim in elig["active_limits"] + elig["future_announced_limits"]:
        case_ad_ids.add(lim["ad_id"])
    for pd in perf["peer_deliveries"]:
        case_ad_ids.add(pd["ad_id"])

    # Also include peer ads if question/limits hint at peer/creative/language/video comparison
    q_lower = ctx.question.lower()
    creative_hint = any(
        kw in q_lower
        for kw in (
            "peer",
            "competitor",
            "borrow",
            "creative",
            "copy",
            "video",
            "image",
            "still",
            "opening",
            "timestamp",
            "language",
            "cta",
            "parlour",
            "storefront",
        )
    )
    if creative_hint or perf["peer_deliveries"]:
        for ad in catalog:
            if ad["ad_source"] == "peer" or ad["brand"].lower() in q_lower:
                case_ad_ids.add(ad["ad_id"])

    creative_inspections: list[dict[str, Any]] = []
    creative_sources: set[str] = set()
    for aid in sorted(case_ad_ids):
        try:
            insp = inspect_creative_media(ctx, aid, cache=active_cache)
            creative_inspections.append(_compact_creative_inspection(insp))
            creative_sources.update(insp["source_ids"])
            tool_calls.append(
                {
                    "tool": "inspect_creative_media",
                    "args": {"case_id": ctx.case_id, "ad_id": aid},
                    "summary": {
                        "media_type": insp["media_type"],
                        "cache_hit": insp["cache_hit"],
                        "vlm_called": insp["vlm_called"],
                        "segments": sum(len(x["segments"]) for x in insp["video_segment_metrics"]),
                    },
                }
            )
        except KeyError:
            continue

    days_until_deadline = (parse_iso_date(ctx.decision_deadline) - parse_iso_date(ctx.as_of)).days
    retrieved_source_ids = sorted(
        {ctx.case_id, ctx.campaign_id}
        | {a["ad_id"] for a in catalog}
        | set(elig["source_ids"])
        | set(perf["source_ids"])
        | set(ab_data["source_ids"])
        | creative_sources
    )

    dossier: dict[str, Any] = {
        "request": {
            "case_id": ctx.case_id,
            "campaign_id": ctx.campaign_id,
            "question": ctx.question,
            "as_of": ctx.as_of,
            "decision_deadline": ctx.decision_deadline,
            "days_until_deadline": days_until_deadline,
            "budget_usd": _format_number(ctx.budget_usd),
            "objective": ctx.objective,
            "success_event": ctx.success_event,
            "outcome_value_usd": ctx.outcome_value_usd,
            "incentive_cost_usd": ctx.incentive_cost_usd,
            "secondary_metric": ctx.secondary_metric,
            "secondary_operator": ctx.secondary_operator,
            "secondary_limit_pct": _format_number(ctx.secondary_limit_pct),
        },
        "campaign_brief": {
            "campaign_id": brief["campaign_id"],
            "title": brief["title"],
            "raw_text": brief["raw_text"],
        },
        "scopes": elig["scopes"],
        "active_ad_limits": elig["active_limits"],
        "future_announced_limits": elig["future_announced_limits"],
        "effective_caps": _compute_effective_caps(elig, perf),
        "deliveries": perf["deliveries"],
        "by_scope_ad": list(perf["by_scope_ad_map"].values()),
        "peer_deliveries": perf["peer_deliveries"],
        "ab_comparisons": ab_data["comparisons"],
        "creative_inspections": creative_inspections,
        "eligible_decision_metrics_template": _build_decision_metrics_template(elig, perf),
        "greedy_allocation_baseline": _compute_greedy_baseline(ctx, elig, perf),
        "projected_net_value_hints": _compute_projected_net_value_hints(ctx, elig, perf),
        "indivisible_block_hints": _compute_indivisible_block_hints(ctx, elig, perf),
        "retrieved_source_ids": retrieved_source_ids,
    }
    return dossier, tool_calls


def _llm_record(resp: LLMResponse, attempt_num: int, phase: str) -> dict[str, Any]:
    return {
        "attempt": attempt_num,
        "phase": phase,
        "model_used": resp.model_used,
        "api_key_index": resp.api_key_index,
        "fallback_attempts": [a.model_dump() for a in resp.fallback_attempts],
        "input_tokens": resp.input_tokens,
        "cached_input_tokens": resp.cached_input_tokens,
        "output_tokens": resp.output_tokens,
        "thinking_tokens": resp.thinking_tokens,
        "latency_ms": resp.latency_ms,
        "estimated_standard_cost_usd": resp.estimated_standard_cost_usd,
        "actual_cost_usd": resp.actual_cost_usd,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".trace_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def trace_path_for_case(case_id: str, mode: str = "scored", trace_dir: Path | None = None) -> Path:
    """Resolve per-case trace file path."""
    if trace_dir is not None:
        return trace_dir / f"{case_id}.json"
    if mode == "sample":
        return TRACES_DIR / "sample" / f"{case_id}.json"
    return TRACES_DIR / f"{case_id}.json"


def run_case(
    ctx: CaseContext,
    router: GeminiRouter | None = None,
    mode: str = "scored",
    trace_dir: Path | None = None,
    cache: MediaVLMCache | None = None,
    max_repairs: int = 2,
) -> dict[str, Any]:
    """Hydrate dossier, synthesize CampaignPlan, run deterministic validator + conditional repair."""
    active_router = router if router is not None else get_default_router()
    dossier, tool_calls = hydrate_case_dossier(ctx, cache=cache)
    allowed_sources = set(dossier["retrieved_source_ids"])

    llm_calls: list[dict[str, Any]] = []
    validation_results: list[dict[str, Any]] = []

    cfg_low = types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json")
    resp = active_router.generate_content("agent", build_synthesis_contents(dossier), config=cfg_low)
    llm_calls.append(_llm_record(resp, 1, "synthesize"))

    last_text = resp.text
    plan, parse_err = _parse_plan_json(last_text)
    if parse_err is not None or plan is None:
        val_res: dict[str, Any] = {"valid": False, "errors": [parse_err or "Parse error"], "warnings": []}
    else:
        val_res = validate_plan_draft(ctx, plan, retrieved_source_ids=allowed_sources)
    validation_results.append(val_res)

    repair_idx = 0
    while not val_res["valid"] and repair_idx < max_repairs:
        repair_idx += 1
        cfg_repair = types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            thinking_config=(
                types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM)
                if repair_idx >= 2
                else None
            ),
        )
        repair_contents = build_repair_contents(
            dossier, last_text, val_res["errors"], val_res.get("warnings")
        )
        resp = active_router.generate_content("agent", repair_contents, config=cfg_repair)
        llm_calls.append(_llm_record(resp, 1 + repair_idx, f"repair_{repair_idx}"))
        last_text = resp.text
        plan, parse_err = _parse_plan_json(last_text)
        if parse_err is not None or plan is None:
            val_res = {"valid": False, "errors": [parse_err or "Parse error"], "warnings": []}
        else:
            val_res = validate_plan_draft(ctx, plan, retrieved_source_ids=allowed_sources)
        validation_results.append(val_res)

    final_plan_dict = plan.model_dump() if (val_res["valid"] and plan is not None) else None
    trace = {
        "case_id": ctx.case_id,
        "campaign_id": ctx.campaign_id,
        "as_of": ctx.as_of,
        "mode": mode,
        "status": "valid" if val_res["valid"] else "invalid",
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "validation_results": validation_results,
        "final_plan": final_plan_dict,
    }
    out_trace_path = trace_path_for_case(ctx.case_id, mode=mode, trace_dir=trace_dir)
    _atomic_write_json(out_trace_path, trace)
    return trace
