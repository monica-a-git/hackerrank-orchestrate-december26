"""Phase 5 tests: hybrid deterministic + batched LLM-as-judge evaluator and reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from agent.runner import hydrate_case_dossier
from config import SAMPLE_OUTPUT_CSV, TRACES_DIR
from evaluation.main import _build_judge_case_summary, audit_case_deterministic, run_evaluation
from llm.client import GeminiRouter
from schemas import AllocationItem, CampaignPlan, EvidenceRefItem, ScopeRef
from tools.media_vlm import MediaVLMCache
from tools.metrics_tools import CaseContext
from tools.validator import validate_plan_draft


def _fake_raw_response(text: str):
    usage = SimpleNamespace(
        prompt_token_count=1000,
        cached_content_token_count=200,
        candidates_token_count=400,
        thoughts_token_count=50,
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


def _load_sample_plan(case_id: str) -> CampaignPlan:
    with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["case_id"] == case_id:
                return CampaignPlan.from_csv_row(r)
    raise KeyError(case_id)


def test_deterministic_audit_passes_clean_sample_trace_and_catches_violations():
    """Verify deterministic audit passes clean case_01 trace and fails post-cutoff / budget errors."""
    ctx = CaseContext.from_case_id("case_01")
    trace = json.loads((TRACES_DIR / "sample" / "case_01.json").read_text(encoding="utf-8"))
    plan = CampaignPlan.model_validate(trace["final_plan"])

    clean = audit_case_deterministic(ctx, plan, trace)
    assert clean["evidence"]["status"] in ("PASS", "WARN")
    assert clean["evidence"]["errors"] == []
    assert clean["reasoning"]["errors"] == []
    assert clean["decision"]["errors"] == []

    # Inject post-cutoff citation + budget mismatch
    bad_plan = plan.model_copy(deep=True)
    bad_plan.evidence_refs.append(
        EvidenceRefItem(source_id="secondary-report_05", detail="Post-cutoff leak")
    )
    bad_plan.unallocated_budget_usd = 99
    bad_res = audit_case_deterministic(ctx, bad_plan, trace)
    assert bad_res["evidence"]["status"] == "FAIL"
    assert bad_res["decision"]["status"] == "FAIL"


def test_batched_judge_packing_cache_resume_and_markdown_reports(tmp_path):
    """Verify 7 cases pack into 2 batches (5+2), resume hits cache (0 calls), and LF reports render."""
    cases = ["case_01", "case_02", "case_03", "case_12", "case_13", "case_33", "case_637"]
    fake_traces_dir = tmp_path / "traces"
    fake_traces_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = tmp_path / "preds.csv"

    rows = []
    for cid in cases:
        plan = _load_sample_plan(cid)
        rows.append(plan.to_csv_row())
        trace = {
            "case_id": cid,
            "campaign_id": "campaign_03",
            "as_of": "2026-06-05",
            "mode": "sample",
            "status": "valid",
            "tool_calls": [
                {"tool": "get_campaign_brief"},
                {"tool": "get_case_eligibility"},
                {"tool": "get_performance_metrics"},
                {"tool": "get_ab_comparisons"},
                {"tool": "get_ad_catalog"},
                {"tool": "inspect_creative_media"},
            ],
            "llm_calls": [
                {
                    "model_used": "gemini-4-hydrogen",
                    "input_tokens": 1000,
                    "cached_input_tokens": 0,
                    "output_tokens": 200,
                    "thinking_tokens": 50,
                    "estimated_standard_cost_usd": 0.000925,
                }
            ],
            "validation_results": [{"valid": True, "errors": [], "warnings": []}],
            "final_plan": plan.model_dump(),
        }
        (fake_traces_dir / f"{cid}.json").write_text(json.dumps(trace), encoding="utf-8")

    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    batch_sizes: list[int] = []

    def judge_handler(model, contents, config):
        batch_data = json.loads(contents[1].split(":\n", 1)[1])
        batch_sizes.append(len(batch_data))
        verdicts = [
            {
                "case_id": item["case_id"],
                "verdict": "PASS",
                "answers_question": True,
                "creative_grounded": True,
                "comparisons_sound": True,
                "reason": "Grounded and complete.",
            }
            for item in batch_data
        ]
        return _fake_raw_response(json.dumps(verdicts))

    router = GeminiRouter(
        api_keys=["fake-eval-key"],
        client_factory=lambda _: _make_fake_client(judge_handler),
        min_interval_override=0.0,
    )
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"
    j_cache = tmp_path / "judge_cache.json"
    j_usage = tmp_path / "judge_usage.json"

    res1 = run_evaluation(
        mode="sample",
        resume=False,
        cases_filter=set(cases),
        skip_judge=False,
        batch_size=5,
        concurrency=1,
        router=router,
        trace_dir=fake_traces_dir,
        predictions_csv=pred_csv,
        judge_cache_path=j_cache,
        judge_usage_path=j_usage,
        eval_md_path=eval_md,
        usage_md_path=usage_md,
    )
    assert res1["total_evaluated"] == 7
    assert res1["fail_cases"] == []
    assert sorted(batch_sizes) == [2, 5]

    # Resume must make 0 additional LLM judge calls
    res2 = run_evaluation(
        mode="sample",
        resume=True,
        cases_filter=set(cases),
        skip_judge=False,
        batch_size=5,
        concurrency=1,
        router=router,
        trace_dir=fake_traces_dir,
        predictions_csv=pred_csv,
        judge_cache_path=j_cache,
        judge_usage_path=j_usage,
        eval_md_path=eval_md,
        usage_md_path=usage_md,
    )
    assert res2["total_evaluated"] == 7
    assert len(batch_sizes) == 2

    eval_bytes = eval_md.read_bytes()
    usage_bytes = usage_md.read_bytes()
    assert b"\r" not in eval_bytes and b"\r" not in usage_bytes
    eval_text = eval_bytes.decode("utf-8")
    usage_text = usage_bytes.decode("utf-8")
    for cid in cases:
        assert cid in eval_text
    assert "7,000" in usage_text  # 7 * 1000 agent input tokens
    assert "Evaluator Judge Usage" in usage_text


def test_validator_metric_fidelity_and_zero_dollar_gates():
    """Validator catches primary.name typos, fraction-vs-percent values, wrong values, missing metrics, and $0 allocs."""
    ctx = CaseContext.from_case_id("case_01")
    plan = _load_sample_plan("case_01")

    # 1. primary.name typo
    p1 = plan.model_copy(deep=True)
    p1.decision_metrics[0].primary.name = "content_per_outcome"
    assert any("primary.name" in e for e in validate_plan_draft(ctx, p1)["errors"])

    # 2. fraction-vs-percent secondary.value
    p2 = plan.model_copy(deep=True)
    p2.decision_metrics[0].secondary.value = 0.12
    assert any("secondary.value" in e for e in validate_plan_draft(ctx, p2)["errors"])

    # 3. wrong numeric primary.value
    p3 = plan.model_copy(deep=True)
    p3.decision_metrics[0].primary.value = 99.99
    assert any("primary.value" in e for e in validate_plan_draft(ctx, p3)["errors"])

    # 4. missing eligible delivery
    p4 = plan.model_copy(deep=True)
    p4.decision_metrics.pop()
    assert any("missing eligible delivery" in e for e in validate_plan_draft(ctx, p4)["errors"])

    # 5. $0 allocation entry
    p5 = plan.model_copy(deep=True)
    p5.allocations.append(
        AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=0)
    )
    assert any("Zero-dollar allocation" in e for e in validate_plan_draft(ctx, p5)["errors"])


def test_indivisible_block_hints_and_judge_context_summary():
    """Verify indivisible block hints, greedy disabling on special blocks, and enriched judge summary."""
    ctx_197 = CaseContext.from_case_id("case_197", include_sample=False)
    dossier_197, _ = hydrate_case_dossier(ctx_197)
    assert "disabled_reason" in dossier_197["greedy_allocation_baseline"]
    hints = {(h["scope_id"], h["ad_id"]): h for h in dossier_197["indivisible_block_hints"]}
    assert hints[("scope_417", "ad_75")]["projected_outcomes_floor"] == 20
    assert hints[("scope_417", "ad_76")]["projected_outcomes_floor"] == 32

    ctx_442 = CaseContext.from_case_id("case_442", include_sample=False)
    dossier_442, _ = hydrate_case_dossier(ctx_442)
    assert "disabled_reason" in dossier_442["greedy_allocation_baseline"]

    ctx_01 = CaseContext.from_case_id("case_01")
    plan_01 = _load_sample_plan("case_01")
    summary = _build_judge_case_summary(ctx_01, plan_01, MediaVLMCache())
    assert "scopes" in summary and len(summary["scopes"]) > 0
    assert "eligible_decision_metrics_template" in summary
    assert len(summary["eligible_decision_metrics_template"]) == 4
