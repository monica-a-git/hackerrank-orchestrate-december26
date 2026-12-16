"""Hybrid deterministic + batched LLM-as-judge evaluator and usage report generator."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
from typing import Any

_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from google.genai import types

from agent.runner import hydrate_case_dossier, trace_path_for_case
from config import (
    CACHE_DIR,
    EVALUATION_DIR,
    MEDIA_VLM_CACHE_PATH,
    ROOT_OUTPUT_CSV,
    TRACES_DIR,
    estimate_standard_cost_usd,
)
from llm.client import GeminiRouter, get_default_router
from schemas import CampaignPlan
from tools.db import load_requests
from tools.media_vlm import MediaVLMCache
from tools.metrics_tools import (
    CaseContext,
    get_ab_comparisons,
    get_case_eligibility,
    get_performance_metrics,
)
from tools.validator import validate_plan_draft

EVAL_JUDGE_CACHE_PATH = CACHE_DIR / "eval_judge_cache.json"
EVAL_JUDGE_USAGE_PATH = CACHE_DIR / "eval_judge_usage.json"
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_CORE_TOOLS = {
    "get_campaign_brief",
    "get_case_eligibility",
    "get_performance_metrics",
    "get_ab_comparisons",
    "get_ad_catalog",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".eval_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def _plan_hash(plan: CampaignPlan) -> str:
    canonical = json.dumps(plan.model_dump(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _extract_retrieved_source_ids(ctx: CaseContext, trace: dict[str, Any] | None) -> set[str]:
    elig = get_case_eligibility(ctx)
    perf = get_performance_metrics(ctx, include_peers=True)
    ab_data = get_ab_comparisons(ctx)
    sids = (
        {ctx.case_id, ctx.campaign_id}
        | set(elig["source_ids"])
        | set(perf["source_ids"])
        | set(ab_data["source_ids"])
    )
    if trace:
        for tc in trace.get("tool_calls") or []:
            if tc.get("tool") == "inspect_creative_media":
                aid = (tc.get("args") or {}).get("ad_id")
                if aid:
                    sids.add(aid)
    return sids


def audit_case_deterministic(
    ctx: CaseContext,
    plan: CampaignPlan,
    trace: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run Layer-1 deterministic audit across Evidence, Reasoning, and Decision pillars."""
    evidence_errors: list[str] = []
    evidence_warnings: list[str] = []
    reasoning_errors: list[str] = []
    reasoning_warnings: list[str] = []
    decision_errors: list[str] = []
    decision_warnings: list[str] = []

    elig = get_case_eligibility(ctx)
    perf = get_performance_metrics(ctx, include_peers=True)
    ab_data = get_ab_comparisons(ctx)
    retrieved_ids = _extract_retrieved_source_ids(ctx, trace)

    # 1. Evidence Audit
    if trace is None:
        evidence_errors.append("Missing execution trace JSON.")
        logged_tools: set[str] = set()
    else:
        logged_tools = {tc.get("tool") for tc in (trace.get("tool_calls") or [])}
        missing_core = sorted(_CORE_TOOLS - logged_tools)
        if missing_core:
            evidence_errors.append(f"Trace missing core tool calls: {missing_core}")
        if (perf["deliveries"] or elig["active_limits"]) and "inspect_creative_media" not in logged_tools:
            evidence_warnings.append("No inspect_creative_media call logged for case with deliveries/limits.")

    # Check future_announced_limits not applied as active caps
    future_by_pair = {
        (l["scope_id"], l["ad_id"]): l for l in elig["future_announced_limits"]
    }
    gov_map = elig["governing_by_pair"]
    for alloc in plan.allocations:
        amt = float(alloc.allocation_usd)
        if amt <= 1e-6:
            continue
        pair = (alloc.scope.scope_id, alloc.ad_variant_id)
        fut = future_by_pair.get(pair)
        gov = gov_map.get(pair)
        if fut and gov and gov["max_spend_usd"] is not None and amt > float(gov["max_spend_usd"]) + 1e-6:
            evidence_errors.append(
                f"Allocation ${amt} on {pair} appears to use future_announced_limit {fut['limit_id']} "
                f"(effective_on={fut['effective_on']} > as_of={ctx.as_of}) instead of active cap ${gov['max_spend_usd']}."
            )

    # Check creative_recommendations source_ids
    for cr in plan.creative_recommendations:
        if cr.source_id is not None and cr.source_id not in retrieved_ids:
            evidence_errors.append(f"Creative recommendation cites unretrieved/invalid source_id={cr.source_id!r}.")

    # 2. Reasoning Audit
    scope_map = elig["scope_map"]
    by_sa = perf["by_scope_ad_map"]
    dm_map = {(dm.scope.scope_id, dm.ad_variant_id): dm for dm in plan.decision_metrics}

    for (sid, aid), rolled in by_sa.items():
        if scope_map.get(sid, {}).get("eligible") != 1:
            continue
        dm = dm_map.get((sid, aid))
        if dm is None:
            reasoning_warnings.append(f"decision_metrics omits eligible delivery ({aid}, {sid}).")
            continue
        exp_prim = rolled["primary"]
        if dm.primary.name != exp_prim["name"]:
            reasoning_errors.append(
                f"decision_metrics ({aid}, {sid}) primary.name={dm.primary.name!r} != {exp_prim['name']!r}"
            )
        elif not (ctx.objective == "net_value" and ctx.outcome_value_usd is None and dm.primary.status == "projected"):
            if dm.primary.status != exp_prim["status"] or dm.primary.value != exp_prim["value"]:
                reasoning_errors.append(
                    f"decision_metrics ({aid}, {sid}) primary ({dm.primary.status}, {dm.primary.value}) "
                    f"!= computed ({exp_prim['status']}, {exp_prim['value']})"
                )

        exp_sec = rolled["secondary"]
        if (
            dm.secondary.status != exp_sec["status"]
            or dm.secondary.value != exp_sec["value"]
            or dm.secondary.meets_limit != exp_sec["meets_limit"]
        ):
            reasoning_errors.append(
                f"decision_metrics ({aid}, {sid}) secondary ({dm.secondary.status}, {dm.secondary.value}, "
                f"meets={dm.secondary.meets_limit}) != computed ({exp_sec['status']}, {exp_sec['value']}, meets={exp_sec['meets_limit']})"
            )

    # Verify analyzed comparison IDs/arms & proposed comparison math
    comp_by_id = {c["comparison_id"]: c for c in ab_data["comparisons"]}
    for comp in plan.comparisons:
        if comp.status == "analyzed":
            if comp.comparison_id not in comp_by_id:
                reasoning_errors.append(f"Analyzed comparison {comp.comparison_id!r} missing from cutoff-safe ab_tests.")
            else:
                expected_arms = {a["arm_id"] for a in comp_by_id[comp.comparison_id]["arms"]}
                if not set(comp.arms).issubset(expected_arms) and not expected_arms.issubset(set(comp.arms)):
                    reasoning_warnings.append(
                        f"Analyzed comparison {comp.comparison_id} arms {comp.arms} differ from {sorted(expected_arms)}."
                    )

    # 3. Decision Audit (full validate_plan_draft + objective alignment)
    val_res = validate_plan_draft(ctx, plan, retrieved_source_ids=retrieved_ids)
    for err in val_res["errors"]:
        if "Post-cutoff citation" in err or "Unknown or out-of-scope source_id" in err or "not retrieved" in err:
            evidence_errors.append(err)
        elif "Proposed comparison" in err or "Analyzed comparison" in err or "decision_metrics" in err:
            reasoning_errors.append(err)
        else:
            decision_errors.append(err)
    decision_warnings.extend(val_res["warnings"])

    # Objective dominance sanity warning (skip for full-budget reservation / creative restriction prompts)
    q_lower = ctx.question.lower()
    special_constraint = any(
        kw in q_lower
        for kw in (
            "full-budget",
            "reservation",
            "mutually exclusive",
            "parlour",
            "storefront",
            "language",
            "approved",
            "sign-off",
            "reserve an experiment",
            "reopen",
            "complete block",
            "partial blocks",
            "cannot be prorated",
            "fixed booking",
        )
    )
    if not special_constraint and ctx.budget_usd > 0 and plan.allocations:
        funded_pairs = {(a.scope.scope_id, a.ad_variant_id): float(a.allocation_usd) for a in plan.allocations}
        funded_scores = []
        for (sid, aid), amt in funded_pairs.items():
            if amt > 0 and (sid, aid) in by_sa:
                p = by_sa[(sid, aid)]["primary"]
                if p.get("status") == "confirmed" and p.get("value") is not None:
                    score = -float(p["value"]) if ctx.objective == "cost_per_outcome" else float(p["value"])
                    funded_scores.append((score, sid, aid))

        if funded_scores and float(plan.unallocated_budget_usd) >= 1.0:
            worst_funded_score = min(s[0] for s in funded_scores)
            for (sid, aid), rolled in by_sa.items():
                if (sid, aid) in funded_pairs:
                    continue
                if scope_map.get(sid, {}).get("eligible") != 1:
                    continue
                sec = rolled["secondary"]
                prim = rolled["primary"]
                if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
                    continue
                if prim.get("status") != "confirmed" or prim.get("value") is None:
                    continue
                gov = gov_map.get((sid, aid))
                if gov and (gov.get("remaining_capacity") == 0 or (gov.get("max_spend_usd") is not None and float(gov["max_spend_usd"]) <= 0)):
                    continue
                cand_score = -float(prim["value"]) if ctx.objective == "cost_per_outcome" else float(prim["value"])
                if cand_score > worst_funded_score + 1e-6:
                    decision_warnings.append(
                        f"Unfunded eligible passing placement ({aid}, {sid}) has superior primary={prim['value']} vs funded minimum."
                    )

    ev_status = "FAIL" if evidence_errors else ("WARN" if evidence_warnings else "PASS")
    re_status = "FAIL" if reasoning_errors else ("WARN" if reasoning_warnings else "PASS")
    de_status = "FAIL" if decision_errors else ("WARN" if decision_warnings else "PASS")

    return {
        "evidence": {"status": ev_status, "errors": evidence_errors, "warnings": evidence_warnings},
        "reasoning": {"status": re_status, "errors": reasoning_errors, "warnings": reasoning_warnings},
        "decision": {"status": de_status, "errors": decision_errors, "warnings": decision_warnings},
    }


class _AtomicJsonDictCache:
    """Thread-safe persistent JSON dict cache."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] | None = None

    def _read_disk(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            raw = self.path.read_text(encoding="utf-8")
            obj = json.loads(raw) if raw.strip() else {}
            return obj if isinstance(obj, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, key: str) -> Any:
        with self._lock:
            if self._data is None:
                self._data = self._read_disk()
            return self._data.get(key)

    def set_many(self, updates: dict[str, Any]) -> None:
        with self._lock:
            disk = self._read_disk()
            if self._data:
                disk.update(self._data)
            disk.update(updates)
            self._data = disk
            _atomic_write_json(self.path, disk)


def _strip_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _parse_judge_batch_response(raw_text: str) -> dict[str, dict[str, Any]]:
    cleaned = _strip_fences(raw_text)
    parsed = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        s1, e1 = cleaned.find("["), cleaned.rfind("]")
        s2, e2 = cleaned.find("{"), cleaned.rfind("}")
        if s1 != -1 and e1 > s1:
            try:
                parsed = json.loads(cleaned[s1 : e1 + 1])
            except json.JSONDecodeError:
                pass
        elif s2 != -1 and e2 > s2:
            try:
                parsed = json.loads(cleaned[s2 : e2 + 1])
            except json.JSONDecodeError:
                pass

    items: list[dict[str, Any]] = []
    if isinstance(parsed, list):
        items = [x for x in parsed if isinstance(x, dict)]
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("verdicts"), list):
            items = [x for x in parsed["verdicts"] if isinstance(x, dict)]
        elif "case_id" in parsed:
            items = [parsed]

    out: dict[str, dict[str, Any]] = {}
    for item in items:
        cid = item.get("case_id")
        if cid:
            v = str(item.get("verdict", "WARN")).upper()
            if v not in ("PASS", "WARN", "FAIL"):
                v = "WARN"
            out[cid] = {
                "verdict": v,
                "answers_question": bool(item.get("answers_question", True)),
                "creative_grounded": bool(item.get("creative_grounded", True)),
                "comparisons_sound": bool(item.get("comparisons_sound", True)),
                "reason": str(item.get("reason") or "Evaluated by judge."),
            }
    return out


_JUDGE_SYSTEM_PROMPT = """You are a strict QA evaluator auditing marketing agency campaign plans.
For each item in the input batch (containing the client's question, cutoff-safe evidence summary, and the agent's generated plan), check:
1. answers_question: Does the plan (allocations, unallocated budget, and rationale) directly answer every requirement and constraint in the question?
2. creative_grounded: Do creative_recommendations (and creative claims in rationale) accurately follow from the supplied creative_inspections and video_segment_metrics without fabricating details or timestamps?
3. comparisons_sound: Do analyzed and proposed comparisons isolate the right variable, cite accurate findings, and address cost/timing/deadline feasibility when specified?

Return ONLY a JSON array of objects, one per case_id in the batch:
[
  {
    "case_id": "<case_id>",
    "verdict": "PASS" | "WARN" | "FAIL",
    "answers_question": true | false,
    "creative_grounded": true | false,
    "comparisons_sound": true | false,
    "reason": "1-2 concise sentences justifying the verdict"
  }
]
Use "FAIL" only for substantive errors (unanswered core requirement, fabricated creative/timestamp claim, contradictory numbers, or clearly wrong comparison logic). Use "WARN" for minor omissions or phrasing gaps. Use "PASS" when solid."""


def _build_judge_case_summary(ctx: CaseContext, plan: CampaignPlan, media_cache: MediaVLMCache) -> dict[str, Any]:
    dossier, _ = hydrate_case_dossier(ctx, cache=media_cache)
    return {
        "case_id": ctx.case_id,
        "question": ctx.question,
        "as_of": ctx.as_of,
        "decision_deadline": ctx.decision_deadline,
        "budget_usd": dossier["request"]["budget_usd"],
        "objective": ctx.objective,
        "secondary_rule": f"{ctx.secondary_metric} {ctx.secondary_operator} {ctx.secondary_limit_pct}%",
        "scopes": [
            {
                "scope_id": s["scope_id"],
                "country": s["country"],
                "region": s["region"],
                "eligible": s["eligible"],
                "max_spend_usd": s["max_spend_usd"],
                "platform": s["platform"],
                "channel": s["channel"],
                "language": s["language"],
            }
            for s in dossier["scopes"]
        ],
        "active_ad_limits": [
            {"scope_id": l["scope_id"], "ad_id": l["ad_id"], "max_spend_usd": l["max_spend_usd"], "remaining_capacity": l["remaining_capacity"], "reason": l["reason"]}
            for l in dossier["active_ad_limits"]
        ],
        "future_announced_limits": [
            {"scope_id": l["scope_id"], "ad_id": l["ad_id"], "max_spend_usd": l["max_spend_usd"], "effective_on": l["effective_on"], "reason": l["reason"]}
            for l in dossier["future_announced_limits"]
        ],
        "eligible_decision_metrics_template": dossier["eligible_decision_metrics_template"],
        "projected_net_value_hints": dossier["projected_net_value_hints"],
        "indivisible_block_hints": dossier["indivisible_block_hints"],
        "ab_comparisons": dossier["ab_comparisons"],
        "creative_inspections": [
            {
                "ad_id": c["ad_id"],
                "ad_source": c["ad_source"],
                "ad_copy": c["ad_copy"],
                "cta": c["cta"],
                "media_type": c["media_type"],
                "visual_summary": (c.get("visual_analysis") or {}).get("visual_summary"),
                "on_screen_text": (c.get("visual_analysis") or {}).get("on_screen_text"),
                "timeline": (c.get("visual_analysis") or {}).get("timeline"),
                "video_segment_metrics": c.get("video_segment_metrics"),
            }
            for c in dossier["creative_inspections"]
        ],
        "plan": {
            "allocations": [a.to_output_dict() for a in plan.allocations],
            "unallocated_budget_usd": plan.unallocated_budget_usd,
            "creative_recommendations": [c.to_output_dict() for c in plan.creative_recommendations],
            "comparisons": [c.to_output_dict() for c in plan.comparisons],
            "rationale": plan.rationale,
        },
    }


def _run_judge_batch(
    batch: list[tuple[CaseContext, CampaignPlan, str]],
    router: GeminiRouter,
    judge_cache: _AtomicJsonDictCache,
    usage_records: list[dict[str, Any]],
    usage_lock: threading.Lock,
    media_cache: MediaVLMCache,
) -> dict[str, dict[str, Any]]:
    summaries = [_build_judge_case_summary(ctx, plan, media_cache) for ctx, plan, _ in batch]
    cfg = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
    prompt_body = json.dumps(summaries, ensure_ascii=False, separators=(",", ":"))
    resp = router.generate_content(
        "eval",
        [_JUDGE_SYSTEM_PROMPT, f"Evaluate these {len(summaries)} cases:\n{prompt_body}"],
        config=cfg,
    )

    with usage_lock:
        usage_records.append(
            {
                "case_ids": [ctx.case_id for ctx, _, _ in batch],
                "model_used": resp.model_used,
                "input_tokens": resp.input_tokens,
                "cached_input_tokens": resp.cached_input_tokens,
                "output_tokens": resp.output_tokens,
                "thinking_tokens": resp.thinking_tokens,
                "latency_ms": resp.latency_ms,
                "estimated_standard_cost_usd": resp.estimated_standard_cost_usd,
                "actual_cost_usd": resp.actual_cost_usd,
                "fallback_attempts": [a.model_dump() for a in resp.fallback_attempts],
            }
        )

    parsed = _parse_judge_batch_response(resp.text)
    results: dict[str, dict[str, Any]] = {}
    cache_updates: dict[str, Any] = {}

    missing: list[tuple[CaseContext, CampaignPlan, str]] = []
    for ctx, plan, p_hash in batch:
        if ctx.case_id in parsed:
            entry = {
                "case_id": ctx.case_id,
                "plan_hash": p_hash,
                "model_used": resp.model_used,
                **parsed[ctx.case_id],
            }
            results[ctx.case_id] = entry
            cache_updates[f"{ctx.case_id}::{p_hash}"] = entry
        else:
            missing.append((ctx, plan, p_hash))

    # Fallback single-case retry for any missing ID in batch output
    for ctx, plan, p_hash in missing:
        single_sum = [_build_judge_case_summary(ctx, plan, media_cache)]
        s_resp = router.generate_content(
            "eval",
            [_JUDGE_SYSTEM_PROMPT, f"Evaluate this 1 case:\n{json.dumps(single_sum, ensure_ascii=False)}"],
            config=cfg,
        )
        with usage_lock:
            usage_records.append(
                {
                    "case_ids": [ctx.case_id],
                    "model_used": s_resp.model_used,
                    "input_tokens": s_resp.input_tokens,
                    "cached_input_tokens": s_resp.cached_input_tokens,
                    "output_tokens": s_resp.output_tokens,
                    "thinking_tokens": s_resp.thinking_tokens,
                    "latency_ms": s_resp.latency_ms,
                    "estimated_standard_cost_usd": s_resp.estimated_standard_cost_usd,
                    "actual_cost_usd": s_resp.actual_cost_usd,
                    "fallback_attempts": [a.model_dump() for a in s_resp.fallback_attempts],
                }
            )
        s_parsed = _parse_judge_batch_response(s_resp.text)
        item = s_parsed.get(
            ctx.case_id,
            {
                "verdict": "WARN",
                "answers_question": True,
                "creative_grounded": True,
                "comparisons_sound": True,
                "reason": "Judge response omitted case_id after retry.",
            },
        )
        entry = {"case_id": ctx.case_id, "plan_hash": p_hash, "model_used": s_resp.model_used, **item}
        results[ctx.case_id] = entry
        cache_updates[f"{ctx.case_id}::{p_hash}"] = entry

    if cache_updates:
        judge_cache.set_many(cache_updates)
    return results


def _overall_verdict(det: dict[str, Any], judge: dict[str, Any] | None) -> str:
    statuses = [det["evidence"]["status"], det["reasoning"]["status"], det["decision"]["status"]]
    if judge is not None:
        statuses.append(judge.get("verdict", "WARN"))
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "PASS_WITH_WARNINGS"
    return "PASS"


def _render_evaluation_md(
    mode: str,
    records: list[dict[str, Any]],
) -> str:
    total = len(records)
    overall_counts = Counter(r["overall_verdict"] for r in records)
    ev_counts = Counter(r["deterministic"]["evidence"]["status"] for r in records)
    re_counts = Counter(r["deterministic"]["reasoning"]["status"] for r in records)
    de_counts = Counter(r["deterministic"]["decision"]["status"] for r in records)
    judge_counts = Counter(
        (r["judge"]["verdict"] if r["judge"] is not None else "SKIPPED") for r in records
    )

    lines: list[str] = [
        f"# Campaign Agent Evaluation Report ({mode})",
        "",
        "## Summary",
        "",
        f"- **Cases Evaluated:** {total}",
        f"- **Overall PASS:** {overall_counts.get('PASS', 0)} / {total}",
        f"- **Overall PASS_WITH_WARNINGS:** {overall_counts.get('PASS_WITH_WARNINGS', 0)} / {total}",
        f"- **Overall FAIL:** {overall_counts.get('FAIL', 0)} / {total}",
        "",
        "| Pillar | PASS | WARN | FAIL | SKIPPED |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Evidence | {ev_counts.get('PASS', 0)} | {ev_counts.get('WARN', 0)} | {ev_counts.get('FAIL', 0)} | 0 |",
        f"| Reasoning | {re_counts.get('PASS', 0)} | {re_counts.get('WARN', 0)} | {re_counts.get('FAIL', 0)} | 0 |",
        f"| Decision | {de_counts.get('PASS', 0)} | {de_counts.get('WARN', 0)} | {de_counts.get('FAIL', 0)} | 0 |",
        f"| LLM Judge | {judge_counts.get('PASS', 0)} | {judge_counts.get('WARN', 0)} | {judge_counts.get('FAIL', 0)} | {judge_counts.get('SKIPPED', 0)} |",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Judge | Trace Steps | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for rec in records:
        cid = rec["case_id"]
        det = rec["deterministic"]
        judge = rec["judge"]
        j_status = judge["verdict"] if judge is not None else "SKIPPED"
        trace = rec.get("trace")
        if trace:
            n_tools = len(trace.get("tool_calls") or [])
            llm_calls = trace.get("llm_calls") or []
            models_used = sorted({c.get("model_used") or "?" for c in llm_calls})
            t_steps = f"tools={n_tools}, llm_calls={len(llm_calls)} ({','.join(models_used)}), trace={trace.get('status')}"
        else:
            t_steps = "trace=missing"

        reasons: list[str] = []
        for pillar in ("evidence", "reasoning", "decision"):
            for e in det[pillar]["errors"]:
                reasons.append(f"[{pillar} ERR] {e}")
            for w in det[pillar]["warnings"]:
                reasons.append(f"[{pillar} WARN] {w}")
        if judge is not None and judge.get("reason"):
            reasons.append(f"[judge] {judge['reason']}")
        if not reasons:
            reasons.append("All deterministic checks passed.")

        reason_cell = " ".join(reasons).replace("|", "/").replace("\n", " ").strip()
        lines.append(
            f"| `{cid}` | **{rec['overall_verdict']}** | {det['evidence']['status']} | "
            f"{det['reasoning']['status']} | {det['decision']['status']} | {j_status} | "
            f"{t_steps} | {reason_cell} |"
        )

    lines.append("")
    return "\n".join(lines)


def _aggregate_usage_rows(
    requests_count: int,
    traces: list[dict[str, Any]],
    vlm_cache_path: Path,
    judge_usage_records: list[dict[str, Any]],
) -> dict[str, Any]:
    by_model_component: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "estimated_standard_cost_usd": 0.0,
        }
    )

    for tr in traces:
        for call in tr.get("llm_calls") or []:
            model = call.get("model_used") or "unknown"
            bucket = by_model_component[(model, "agent")]
            bucket["calls"] += 1
            bucket["input_tokens"] += int(call.get("input_tokens") or 0)
            bucket["cached_input_tokens"] += int(call.get("cached_input_tokens") or 0)
            bucket["output_tokens"] += int(call.get("output_tokens") or 0)
            bucket["thinking_tokens"] += int(call.get("thinking_tokens") or 0)
            bucket["estimated_standard_cost_usd"] += float(
                call.get("estimated_standard_cost_usd") or 0.0
            )

    if vlm_cache_path.exists():
        vlm_data = json.loads(vlm_cache_path.read_text(encoding="utf-8"))
        for entry in vlm_data.values():
            model = entry.get("model_used") or "unknown"
            usage = entry.get("usage") or {}
            bucket = by_model_component[(model, "vlm_prewarm")]
            bucket["calls"] += 1
            bucket["input_tokens"] += int(usage.get("input_tokens") or 0)
            bucket["cached_input_tokens"] += int(usage.get("cached_input_tokens") or 0)
            bucket["output_tokens"] += int(usage.get("output_tokens") or 0)
            bucket["thinking_tokens"] += int(usage.get("thinking_tokens") or 0)
            bucket["estimated_standard_cost_usd"] += float(
                usage.get("estimated_standard_cost_usd")
                or estimate_standard_cost_usd(
                    model,
                    int(usage.get("input_tokens") or 0),
                    int(usage.get("cached_input_tokens") or 0),
                    int(usage.get("output_tokens") or 0),
                    int(usage.get("thinking_tokens") or 0),
                )
            )

    judge_by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "estimated_standard_cost_usd": 0.0,
        }
    )
    for rec in judge_usage_records:
        model = rec.get("model_used") or "unknown"
        jb = judge_by_model[model]
        jb["calls"] += 1
        jb["input_tokens"] += int(rec.get("input_tokens") or 0)
        jb["cached_input_tokens"] += int(rec.get("cached_input_tokens") or 0)
        jb["output_tokens"] += int(rec.get("output_tokens") or 0)
        jb["thinking_tokens"] += int(rec.get("thinking_tokens") or 0)
        jb["estimated_standard_cost_usd"] += float(rec.get("estimated_standard_cost_usd") or 0.0)

    return {
        "requests_count": requests_count,
        "by_model_component": dict(sorted(by_model_component.items())),
        "judge_by_model": dict(sorted(judge_by_model.items())),
    }


def _render_usage_report_md(
    mode: str,
    requests_count: int,
    traces: list[dict[str, Any]],
    vlm_cache_path: Path,
    judge_usage_records: list[dict[str, Any]],
) -> str:
    agg = _aggregate_usage_rows(requests_count, traces, vlm_cache_path, judge_usage_records)
    denom = max(1, requests_count)

    lines: list[str] = [
        f"# Token Usage and Cost Report ({mode})",
        "",
        f"Covers the `{mode}` run across **{requests_count}** requests (plus the pre-warmed VLM creative cache used to generate `output.csv`).",
        "All calls ran on **Google AI Studio Free Tier (`$0.00` actual cost)**; standard published-rate equivalents are shown for transparency.",
        "",
        "## Production Run Per-Model Breakdown (Agent + Pre-Warmed VLM)",
        "",
        "| Provider | Model | Component | Calls | Input Tokens | Cached Input | Output Tokens | Thinking Tokens | Total Tokens | Std Equiv Cost (USD) | Actual Free-Tier Cost |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    agent_totals = Counter()
    agent_cost = 0.0
    vlm_totals = Counter()
    vlm_cost = 0.0

    for (model, comp), stats in agg["by_model_component"].items():
        tot_tok = stats["input_tokens"] + stats["output_tokens"] + stats["thinking_tokens"]
        lines.append(
            f"| Google AI Studio | `{model}` | {comp} | {stats['calls']:,} | "
            f"{stats['input_tokens']:,} | {stats['cached_input_tokens']:,} | "
            f"{stats['output_tokens']:,} | {stats['thinking_tokens']:,} | {tot_tok:,} | "
            f"${stats['estimated_standard_cost_usd']:.6f} | $0.00 |"
        )
        target = agent_totals if comp == "agent" else vlm_totals
        target["calls"] += stats["calls"]
        target["input"] += stats["input_tokens"]
        target["cached"] += stats["cached_input_tokens"]
        target["output"] += stats["output_tokens"]
        target["thinking"] += stats["thinking_tokens"]
        target["total"] += tot_tok
        if comp == "agent":
            agent_cost += stats["estimated_standard_cost_usd"]
        else:
            vlm_cost += stats["estimated_standard_cost_usd"]

    comb_calls = agent_totals["calls"] + vlm_totals["calls"]
    comb_in = agent_totals["input"] + vlm_totals["input"]
    comb_cached = agent_totals["cached"] + vlm_totals["cached"]
    comb_out = agent_totals["output"] + vlm_totals["output"]
    comb_think = agent_totals["thinking"] + vlm_totals["thinking"]
    comb_total = agent_totals["total"] + vlm_totals["total"]
    comb_cost = agent_cost + vlm_cost

    lines.extend(
        [
            "",
            "## Overall Production Totals & Per-Request Averages",
            "",
            f"- **Requests in Run:** {requests_count}",
            f"- **Agent-Only Totals:** {agent_totals['calls']:,} calls | {agent_totals['input']:,} input ({agent_totals['cached']:,} cached) | {agent_totals['output']:,} output | {agent_totals['thinking']:,} thinking | **{agent_totals['total']:,} total tokens** | Std Equiv: `${agent_cost:.6f}` | Actual: `$0.00`",
            f"- **Agent-Only Per-Request Averages (`/{denom}`):** {agent_totals['calls']/denom:.3f} calls/req | **{agent_totals['total']/denom:,.1f} tokens/req** | Std Equiv: `${agent_cost/denom:.6f}/req` | Actual: `$0.00/req`",
            f"- **Pre-Warmed VLM Cache Totals:** {vlm_totals['calls']:,} calls | {vlm_totals['input']:,} input | {vlm_totals['output']:,} output | {vlm_totals['thinking']:,} thinking | **{vlm_totals['total']:,} total tokens** | Std Equiv: `${vlm_cost:.6f}` | Actual: `$0.00`",
            f"- **Combined Production Totals (Agent + VLM):** {comb_calls:,} calls | {comb_in:,} input ({comb_cached:,} cached) | {comb_out:,} output | {comb_think:,} thinking | **{comb_total:,} total tokens** | Std Equiv: `${comb_cost:.6f}` | Actual: `$0.00`",
            f"- **Combined Per-Request Averages (`/{denom}`):** {comb_calls/denom:.3f} calls/req | **{comb_total/denom:,.1f} tokens/req** | Std Equiv: `${comb_cost/denom:.6f}/req` | Actual: `$0.00/req`",
            "",
            "## Evaluator Judge Usage (Separate QA Pass)",
            "",
            "| Provider | Model | Role | Calls | Input Tokens | Cached Input | Output Tokens | Thinking Tokens | Total Tokens | Std Equiv Cost (USD) | Actual Free-Tier Cost |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    j_calls = j_in = j_cached = j_out = j_think = 0
    j_cost = 0.0
    if not agg["judge_by_model"]:
        lines.append("| Google AI Studio | _(skipped / cached)_ | eval_judge | 0 | 0 | 0 | 0 | 0 | 0 | $0.000000 | $0.00 |")
    else:
        for model, js in agg["judge_by_model"].items():
            jt = js["input_tokens"] + js["output_tokens"] + js["thinking_tokens"]
            lines.append(
                f"| Google AI Studio | `{model}` | eval_judge | {js['calls']:,} | "
                f"{js['input_tokens']:,} | {js['cached_input_tokens']:,} | "
                f"{js['output_tokens']:,} | {js['thinking_tokens']:,} | {jt:,} | "
                f"${js['estimated_standard_cost_usd']:.6f} | $0.00 |"
            )
            j_calls += js["calls"]
            j_in += js["input_tokens"]
            j_cached += js["cached_input_tokens"]
            j_out += js["output_tokens"]
            j_think += js["thinking_tokens"]
            j_cost += js["estimated_standard_cost_usd"]

    lines.append("")
    lines.append(
        f"- **Judge Totals:** {j_calls:,} calls | {j_in:,} input ({j_cached:,} cached) | {j_out:,} output | {j_think:,} thinking | **{(j_in+j_out+j_think):,} total tokens** | Std Equiv: `${j_cost:.6f}` | Actual: `$0.00`"
    )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    mode: str = "scored",
    resume: bool = False,
    cases_filter: set[str] | None = None,
    skip_judge: bool = False,
    batch_size: int = 5,
    concurrency: int = 2,
    router: GeminiRouter | None = None,
    trace_dir: Path | None = None,
    predictions_csv: Path | None = None,
    judge_cache_path: Path | None = None,
    judge_usage_path: Path | None = None,
    vlm_cache_path: Path | None = None,
    eval_md_path: Path | None = None,
    usage_md_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic + batched LLM-as-judge evaluation and write reports."""
    is_sample = mode == "sample"
    all_requests = load_requests(sample=is_sample)
    requests = (
        [r for r in all_requests if r["case_id"] in cases_filter]
        if cases_filter
        else all_requests
    )

    pred_csv = predictions_csv or (
        CACHE_DIR / "sample_predictions.csv" if is_sample else ROOT_OUTPUT_CSV
    )
    pred_rows: dict[str, dict[str, str]] = {}
    if pred_csv.exists():
        with pred_csv.open("r", encoding="utf-8", newline="") as f:
            pred_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    j_cache = _AtomicJsonDictCache(judge_cache_path or EVAL_JUDGE_CACHE_PATH)
    u_path = judge_usage_path or EVAL_JUDGE_USAGE_PATH
    usage_records: list[dict[str, Any]] = []
    if resume and u_path.exists():
        try:
            loaded = json.loads(u_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                usage_records.extend(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    usage_lock = threading.Lock()
    media_cache = MediaVLMCache(vlm_cache_path or MEDIA_VLM_CACHE_PATH)

    det_by_case: dict[str, dict[str, Any]] = {}
    plans_by_case: dict[str, CampaignPlan | None] = {}
    traces_by_case: dict[str, dict[str, Any] | None] = {}
    judge_by_case: dict[str, dict[str, Any] | None] = {}
    uncached_for_judge: list[tuple[CaseContext, CampaignPlan, str]] = []

    for req in requests:
        cid = req["case_id"]
        ctx = CaseContext.from_request(req)
        t_path = trace_path_for_case(cid, mode=mode, trace_dir=trace_dir)
        trace: dict[str, Any] | None = None
        if t_path.exists():
            try:
                trace = json.loads(t_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                trace = None
        traces_by_case[cid] = trace

        plan: CampaignPlan | None = None
        if cid in pred_rows:
            try:
                plan = CampaignPlan.from_csv_row(pred_rows[cid])
            except Exception:
                plan = None
        if plan is None and trace and isinstance(trace.get("final_plan"), dict):
            try:
                plan = CampaignPlan.model_validate(trace["final_plan"])
            except Exception:
                plan = None
        plans_by_case[cid] = plan

        if plan is None:
            det_by_case[cid] = {
                "evidence": {"status": "FAIL", "errors": ["Missing trace/prediction plan."], "warnings": []},
                "reasoning": {"status": "FAIL", "errors": ["Missing plan."], "warnings": []},
                "decision": {"status": "FAIL", "errors": ["Missing plan."], "warnings": []},
            }
            judge_by_case[cid] = None
            continue

        det = audit_case_deterministic(ctx, plan, trace)
        det_by_case[cid] = det

        if not skip_judge:
            p_hash = _plan_hash(plan)
            cached = j_cache.get(f"{cid}::{p_hash}") if resume else None
            if cached is not None:
                judge_by_case[cid] = cached
            else:
                uncached_for_judge.append((ctx, plan, p_hash))
                judge_by_case[cid] = None
        else:
            judge_by_case[cid] = None

    if not skip_judge and uncached_for_judge:
        active_router = router if router is not None else get_default_router()
        batches = [
            uncached_for_judge[i : i + max(1, batch_size)]
            for i in range(0, len(uncached_for_judge), max(1, batch_size))
        ]
        print(
            f"Evaluator Judge: {len(uncached_for_judge)} uncached cases in {len(batches)} batches (batch_size={batch_size})",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [
                pool.submit(
                    _run_judge_batch, b, active_router, j_cache, usage_records, usage_lock, media_cache
                )
                for b in batches
            ]
            for idx, fut in enumerate(as_completed(futs), start=1):
                batch_res = fut.result()
                judge_by_case.update(batch_res)
                print(f"[Judge Batch {idx}/{len(batches)}] evaluated {len(batch_res)} cases", flush=True)
        _atomic_write_json(u_path, usage_records)

    records: list[dict[str, Any]] = []
    traces_list: list[dict[str, Any]] = []
    for req in requests:
        cid = req["case_id"]
        det = det_by_case[cid]
        judge = judge_by_case.get(cid)
        tr = traces_by_case.get(cid)
        if tr is not None:
            traces_list.append(tr)
        records.append(
            {
                "case_id": cid,
                "deterministic": det,
                "judge": judge,
                "trace": tr,
                "overall_verdict": _overall_verdict(det, judge),
            }
        )

    is_full_scored = (not is_sample) and (cases_filter is None)
    out_eval_md = eval_md_path or (
        EVALUATION_DIR / "evaluation.md" if is_full_scored else CACHE_DIR / "eval_preview_evaluation.md"
    )
    out_usage_md = usage_md_path or (
        EVALUATION_DIR / "usage_report.md" if is_full_scored else CACHE_DIR / "eval_preview_usage_report.md"
    )

    _atomic_write_text(out_eval_md, _render_evaluation_md(mode, records))
    _atomic_write_text(
        out_usage_md,
        _render_usage_report_md(
            mode,
            len(requests),
            traces_list,
            vlm_cache_path or MEDIA_VLM_CACHE_PATH,
            usage_records,
        ),
    )

    verdict_counts = dict(Counter(r["overall_verdict"] for r in records))
    fail_cases = [r["case_id"] for r in records if r["overall_verdict"] == "FAIL"]
    summary = {
        "mode": mode,
        "total_evaluated": len(records),
        "verdict_counts": verdict_counts,
        "fail_cases": fail_cases,
        "evaluation_md": str(out_eval_md),
        "usage_report_md": str(out_usage_md),
    }
    print(f"Evaluation complete: {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate campaign agent outputs and usage")
    parser.add_argument("--mode", choices=["sample", "scored"], default="scored")
    parser.add_argument("--resume", action="store_true", help="Reuse cached judge verdicts")
    parser.add_argument("--cases", type=str, default="", help="Optional comma-separated case_id filter")
    parser.add_argument("--skip-judge", action="store_true", help="Run deterministic audit only")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    cases_filter = {c.strip() for c in args.cases.split(",") if c.strip()} if args.cases else None
    res = run_evaluation(
        mode=args.mode,
        resume=args.resume,
        cases_filter=cases_filter,
        skip_judge=args.skip_judge,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
    )
    return 0 if not res["fail_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
