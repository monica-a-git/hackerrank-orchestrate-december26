"""Compare sample_predictions.csv against ground-truth sample_output.csv and trace telemetry."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any

_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from config import CACHE_DIR, SAMPLE_OUTPUT_CSV, TRACES_DIR
from schemas import CampaignPlan
from tools.db import load_requests
from tools.metrics_tools import CaseContext
from tools.validator import validate_plan_draft


def _alloc_set(allocs: list[dict[str, Any]]) -> set[tuple[str, str, float]]:
    return {
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in allocs
    }


def _dm_map(dms: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in dms}


def evaluate_sample_predictions(
    pred_csv: Path | None = None,
    gt_csv: Path | None = None,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    pred_path = pred_csv or (CACHE_DIR / "sample_predictions.csv")
    gt_path = gt_csv or SAMPLE_OUTPUT_CSV
    t_dir = trace_dir or (TRACES_DIR / "sample")

    reqs = {r["case_id"]: r for r in load_requests(sample=True)}
    with gt_path.open("r", encoding="utf-8", newline="") as f:
        gt_rows = {r["case_id"]: r for r in csv.DictReader(f)}
    with pred_path.open("r", encoding="utf-8", newline="") as f:
        pred_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    total = len(gt_rows)
    validator_pass = 0
    alloc_exact = 0
    unalloc_exact = 0
    dm_exact = 0
    comp_presence_exact = 0
    comp_status_exact = 0
    comp_feas_applicable = 0
    comp_feas_exact = 0
    creative_presence_exact = 0
    creative_target_exact = 0

    mismatches: list[dict[str, Any]] = []
    failure_buckets = Counter()

    for cid, gt_raw in sorted(gt_rows.items()):
        pred_raw = pred_rows.get(cid)
        if pred_raw is None:
            failure_buckets["missing_prediction"] += 1
            mismatches.append({"case_id": cid, "issues": ["missing_prediction"]})
            continue

        ctx = CaseContext.from_request(reqs[cid])
        pred_plan = CampaignPlan.from_csv_row(pred_raw)
        val_res = validate_plan_draft(ctx, pred_plan)
        if val_res["valid"]:
            validator_pass += 1
        else:
            failure_buckets["validator_error"] += 1

        gt_allocs = json.loads(gt_raw["allocations_json"])
        pred_allocs = json.loads(pred_raw["allocations_json"])
        gt_unalloc = round(float(gt_raw["unallocated_budget_usd"]), 2)
        pred_unalloc = round(float(pred_raw["unallocated_budget_usd"]), 2)

        a_match = _alloc_set(gt_allocs) == _alloc_set(pred_allocs)
        u_match = abs(gt_unalloc - pred_unalloc) <= 1e-6
        if a_match:
            alloc_exact += 1
        if u_match:
            unalloc_exact += 1

        gt_dm = _dm_map(json.loads(gt_raw["decision_metrics_json"]))
        pred_dm = _dm_map(json.loads(pred_raw["decision_metrics_json"]))
        dm_match = set(gt_dm.keys()) == set(pred_dm.keys())
        if dm_match:
            for k, gm in gt_dm.items():
                pm = pred_dm[k]
                if (
                    gm["primary"]["name"] != pm["primary"]["name"]
                    or gm["primary"]["status"] != pm["primary"]["status"]
                    or gm["primary"]["value"] != pm["primary"]["value"]
                    or gm["secondary"]["status"] != pm["secondary"]["status"]
                    or gm["secondary"]["value"] != pm["secondary"]["value"]
                    or gm["secondary"]["meets_limit"] != pm["secondary"]["meets_limit"]
                ):
                    dm_match = False
                    break
        if dm_match:
            dm_exact += 1

        gt_comp = json.loads(gt_raw["comparisons_json"])
        pred_comp = json.loads(pred_raw["comparisons_json"])
        cp_pres = (len(gt_comp) > 0) == (len(pred_comp) > 0)
        if cp_pres:
            creative_or_comp_ok = True
            comp_presence_exact += 1
        else:
            creative_or_comp_ok = False

        gt_comp_sig = sorted((c["status"], c.get("comparison_id")) for c in gt_comp)
        pred_comp_sig = sorted((c["status"], c.get("comparison_id")) for c in pred_comp)
        cs_match = gt_comp_sig == pred_comp_sig
        if cs_match:
            comp_status_exact += 1

        gt_feas = [
            (c.get("estimated_cost_usd"), c.get("available_for_test_usd"), c.get("fits_budget"))
            for c in gt_comp
            if "estimated_cost_usd" in c or "fits_budget" in c
        ]
        if gt_feas:
            comp_feas_applicable += 1
            pred_feas = [
                (c.get("estimated_cost_usd"), c.get("available_for_test_usd"), c.get("fits_budget"))
                for c in pred_comp
                if "estimated_cost_usd" in c or "fits_budget" in c
            ]
            if gt_feas == pred_feas:
                comp_feas_exact += 1
            else:
                failure_buckets["comparison_feasibility_mismatch"] += 1

        gt_cr = json.loads(gt_raw["creative_recommendations_json"])
        pred_cr = json.loads(pred_raw["creative_recommendations_json"])
        cr_pres = (len(gt_cr) > 0) == (len(pred_cr) > 0)
        if cr_pres:
            creative_presence_exact += 1
        gt_cr_ads = sorted(str(c.get("ad_variant_id")) for c in gt_cr)
        pred_cr_ads = sorted(str(c.get("ad_variant_id")) for c in pred_cr)
        if gt_cr_ads == pred_cr_ads:
            creative_target_exact += 1

        case_issues: list[str] = []
        if not val_res["valid"]:
            case_issues.append(f"validator_errors={val_res['errors']}")
        if not a_match:
            failure_buckets["allocation_mismatch"] += 1
            case_issues.append(f"alloc gt={gt_allocs} vs pred={pred_allocs}")
        if not u_match:
            failure_buckets["unallocated_mismatch"] += 1
            case_issues.append(f"unalloc gt={gt_unalloc} vs pred={pred_unalloc}")
        if not dm_match:
            failure_buckets["decision_metrics_mismatch"] += 1
            case_issues.append(
                f"decision_metrics keys gt={len(gt_dm)} vs pred={len(pred_dm)} (values/keys differ)"
            )
        if not creative_or_comp_ok or not cs_match:
            failure_buckets["comparisons_mismatch"] += 1
            case_issues.append(f"comparisons gt={gt_comp_sig} vs pred={pred_comp_sig}")
        if not cr_pres or gt_cr_ads != pred_cr_ads:
            failure_buckets["creative_recs_mismatch"] += 1
            case_issues.append(f"creative_recs gt_ads={gt_cr_ads} vs pred_ads={pred_cr_ads}")

        if case_issues:
            mismatches.append({"case_id": cid, "issues": case_issues})

    # Telemetry from traces
    total_llm_calls = 0
    repaired_cases = 0
    model_counts: Counter[str] = Counter()
    tot_in = tot_cached = tot_out = tot_think = 0
    tot_std_cost = 0.0
    trace_count = 0

    for cid in sorted(gt_rows.keys()):
        tp = t_dir / f"{cid}.json"
        if not tp.exists():
            continue
        trace_count += 1
        tr = json.loads(tp.read_text(encoding="utf-8"))
        calls = tr.get("llm_calls") or []
        total_llm_calls += len(calls)
        if len(calls) > 1:
            repaired_cases += 1
        for c in calls:
            model_counts[c.get("model_used") or "unknown"] += 1
            tot_in += int(c.get("input_tokens") or 0)
            tot_cached += int(c.get("cached_input_tokens") or 0)
            tot_out += int(c.get("output_tokens") or 0)
            tot_think += int(c.get("thinking_tokens") or 0)
            tot_std_cost += float(c.get("estimated_standard_cost_usd") or 0.0)

    return {
        "total_cases": total,
        "predictions_present": len(pred_rows),
        "validator_pass": f"{validator_pass}/{total}",
        "allocations_exact": f"{alloc_exact}/{total}",
        "unallocated_exact": f"{unalloc_exact}/{total}",
        "decision_metrics_exact": f"{dm_exact}/{total}",
        "comparisons_presence_exact": f"{comp_presence_exact}/{total}",
        "comparisons_status_id_exact": f"{comp_status_exact}/{total}",
        "comparisons_feasibility_exact": f"{comp_feas_exact}/{comp_feas_applicable}",
        "creative_presence_exact": f"{creative_presence_exact}/{total}",
        "creative_target_exact": f"{creative_target_exact}/{total}",
        "telemetry": {
            "traces_found": trace_count,
            "total_llm_calls": total_llm_calls,
            "avg_calls_per_case": round(total_llm_calls / max(1, trace_count), 3),
            "repaired_cases": repaired_cases,
            "repair_rate_pct": round((repaired_cases / max(1, trace_count)) * 100, 1),
            "model_distribution": dict(model_counts),
            "input_tokens": tot_in,
            "cached_input_tokens": tot_cached,
            "output_tokens": tot_out,
            "thinking_tokens": tot_think,
            "total_tokens": tot_in + tot_out + tot_think,
            "estimated_standard_cost_usd": round(tot_std_cost, 6),
            "actual_free_tier_cost_usd": 0.0,
        },
        "failure_buckets": dict(failure_buckets),
        "mismatches": mismatches,
    }


def main() -> int:
    report = evaluate_sample_predictions()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
