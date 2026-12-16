"""Phase 2 verification tests: schemas, cutoff-safe SQL tools, and deterministic validator."""

from __future__ import annotations

import csv
import json

import pytest

from config import OUTPUT_CSV_COLUMNS, SAMPLE_OUTPUT_CSV
from schemas import CampaignPlan, EvidenceRefItem
from tools.brief_tools import get_ad_catalog, get_campaign_brief
from tools.db import load_requests
from tools.metrics_tools import (
    CaseContext,
    compute_primary_metric,
    get_ab_comparisons,
    get_case_eligibility,
    get_performance_metrics,
)
from tools.validator import validate_plan_draft


def _load_sample_pairs() -> list[tuple[dict, dict[str, str]]]:
    reqs = {r["case_id"]: r for r in load_requests(sample=True)}
    with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8", newline="") as handle:
        outs = list(csv.DictReader(handle))
    assert len(outs) == 37
    return [(reqs[row["case_id"]], row) for row in outs]


@pytest.mark.parametrize("req,out_row", _load_sample_pairs(), ids=lambda x: x["case_id"] if isinstance(x, dict) and "case_id" in x else None)
def test_all_37_sample_outputs_pass_validator_and_roundtrip(req, out_row):
    """Every ground-truth row in sample_output.csv must parse, round-trip, and validate cleanly."""
    plan = CampaignPlan.from_csv_row(out_row)
    csv_dict = plan.to_csv_row()

    assert list(csv_dict.keys()) == OUTPUT_CSV_COLUMNS
    assert csv_dict["case_id"] == req["case_id"]
    assert "\n" not in csv_dict["allocations_json"]
    assert "\n" not in csv_dict["decision_metrics_json"]

    # Confirm compact JSON round-trip parses cleanly
    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        assert isinstance(json.loads(csv_dict[col]), list)

    ctx = CaseContext.from_request(req)
    res = validate_plan_draft(ctx, plan)
    assert res["valid"] is True, f"{req['case_id']} failed validation: {res['errors']}"
    assert res["errors"] == []


@pytest.mark.parametrize(
    "case_id",
    [
        "case_01",
        "case_02",
        "case_03",
        "case_12",
        "case_13",
        "case_27",
        "case_33",
        "case_34",
        "case_35",
        "case_636",
        "case_637",
    ],
)
def test_computed_metrics_match_sample_output_exactly(case_id):
    """Tool-computed primary/secondary metrics must match sample_output.csv values & statuses."""
    pairs = {r["case_id"]: (r, o) for r, o in _load_sample_pairs()}
    req, out_row = pairs[case_id]
    ctx = CaseContext.from_request(req)
    perf = get_performance_metrics(ctx, include_peers=False)
    by_sa = perf["by_scope_ad_map"]

    expected_dms = json.loads(out_row["decision_metrics_json"])
    for dm in expected_dms:
        sid = dm["scope"]["scope_id"]
        aid = dm["ad_variant_id"]
        computed = by_sa[(sid, aid)]
        assert computed["primary"]["name"] == dm["primary"]["name"]
        assert computed["primary"]["status"] == dm["primary"]["status"]
        assert computed["primary"]["value"] == dm["primary"]["value"]

        assert computed["secondary"]["status"] == dm["secondary"]["status"]
        assert computed["secondary"]["value"] == dm["secondary"]["value"]
        assert computed["secondary"]["meets_limit"] == dm["secondary"]["meets_limit"]


def test_cutoff_blocks_post_as_of_reports_case_01():
    """case_01 (as_of=2026-06-05) must never surface or allow citing secondary-report_05 (2026-06-08)."""
    ctx = CaseContext.from_case_id("case_01")
    perf = get_performance_metrics(ctx)
    assert "secondary-report_05" not in perf["source_ids"]
    ad12_seattle = perf["by_scope_ad_map"][("scope_29", "ad_12")]
    assert ad12_seattle["secondary"]["status"] == "pending"
    assert ad12_seattle["secondary"]["value"] is None
    assert ad12_seattle["secondary"]["meets_limit"] is None

    # Fabricating a citation to secondary-report_05 must be rejected
    pairs = {r["case_id"]: o for r, o in _load_sample_pairs()}
    plan = CampaignPlan.from_csv_row(pairs["case_01"])
    plan.evidence_refs.append(
        EvidenceRefItem(source_id="secondary-report_05", detail="Leaked post-cutoff")
    )
    res = validate_plan_draft(ctx, plan)
    assert res["valid"] is False
    assert any("Post-cutoff citation" in err and "secondary-report_05" in err for err in res["errors"])


def test_settled_zero_supersedes_pending_snapshot_case_55():
    """case_55 delivery_828 must supersede pending outcome-report_1660 with confirmed 0 outcome-report_1661."""
    ctx = CaseContext.from_case_id("case_55", include_sample=False)
    perf = get_performance_metrics(ctx)
    d828 = next(d for d in perf["deliveries"] if d["delivery_id"] == "delivery_828")
    assert d828["matching_outcome_report"]["report_id"] == "outcome-report_1661"
    assert d828["qualifying_outcomes"] == 0
    assert d828["primary"]["status"] == "unavailable"
    assert d828["primary"]["value"] is None


def test_ad_limits_cutoff_future_effective_and_chronological_revision():
    """Verify reported_on cutoff, effective_on split, cap increases, and remaining_capacity=0."""
    # case_50: ad-limit_11 (2026-01-28 > as_of 2026-01-27) excluded; ad-limit_10 ($47) governs over ad-limit_09 ($91)
    elig_50 = get_case_eligibility(CaseContext.from_case_id("case_50", include_sample=False))
    assert "ad-limit_11" not in elig_50["source_ids"]
    gov_50 = elig_50["governing_by_pair"][("scope_287", "ad_01")]
    assert gov_50["limit_id"] == "ad-limit_10"
    assert gov_50["max_spend_usd"] == 47.0

    # case_100: later active signed limit ad-limit_494 ($95) increases provisional ad-limit_493 ($75)
    elig_100 = get_case_eligibility(CaseContext.from_case_id("case_100", include_sample=False))
    gov_100 = elig_100["governing_by_pair"][("scope_1383", "ad_127")]
    assert gov_100["limit_id"] == "ad-limit_494"
    assert gov_100["max_spend_usd"] == 95.0

    # case_62: ad-limit_139 (reported_on<=as_of, effective_on=2026-10-11 > as_of=2026-10-07) is future-only
    elig_62 = get_case_eligibility(CaseContext.from_case_id("case_62", include_sample=False))
    gov_62 = elig_62["governing_by_pair"][("scope_674", "ad_135")]
    assert gov_62["limit_id"] == "ad-limit_138"
    assert gov_62["max_spend_usd"] == 0.0
    assert gov_62["remaining_capacity"] == 0
    assert any(l["limit_id"] == "ad-limit_139" for l in elig_62["future_announced_limits"])


def test_ab_comparisons_single_and_multi_delivery_pooling():
    """Verify ab-test_01 (case_01) and multi-delivery arm pooling in ab-test_412 (case_412)."""
    ab_01 = get_ab_comparisons(CaseContext.from_case_id("case_01"))
    assert len(ab_01["comparisons"]) == 1
    comp = ab_01["comparisons"][0]
    assert comp["comparison_id"] == "ab-test_01"
    arms = {a["arm_id"]: a for a in comp["arms"]}
    assert arms["arm_01"]["primary"]["value"] == 6.0
    assert arms["arm_01"]["secondary"]["value"] == 12.0
    assert arms["arm_01"]["secondary"]["meets_limit"] is False
    assert arms["arm_02"]["primary"]["value"] == 9.0
    assert arms["arm_02"]["secondary"]["value"] == 4.0
    assert arms["arm_02"]["secondary"]["meets_limit"] is True

    ab_412 = get_ab_comparisons(CaseContext.from_case_id("case_412", include_sample=False))
    comp_412 = next(c for c in ab_412["comparisons"] if c["comparison_id"] == "ab-test_412")
    arms_412 = {a["arm_id"]: a for a in comp_412["arms"]}
    assert arms_412["arm_02"]["delivery_ids"] == ["delivery_536", "delivery_537"]
    assert arms_412["arm_02"]["spend_usd"] == pytest.approx(528.08 + 352.08)


def test_brief_catalog_carousels_and_peer_deliveries():
    """Verify campaign briefs, carousel media path splitting, and peer isolation."""
    brief = get_campaign_brief("campaign_18")
    assert brief["campaign_id"] == "campaign_18"
    assert "Amazon Grocery" in brief["raw_text"]

    chagee_ads = get_ad_catalog("campaign_22", include_peers=True)
    ad_103 = next(a for a in chagee_ads if a["ad_id"] == "ad_103")
    assert ad_103["media_type"] == "carousel"
    assert len(ad_103["media_paths"]) == 3

    ctx_33 = CaseContext.from_case_id("case_33")
    perf_33 = get_performance_metrics(ctx_33, include_peers=True)
    assert any(p["ad_id"] == "ad_91" and p["ad_source"] == "peer" for p in perf_33["peer_deliveries"])
    assert all(d["ad_source"] == "campaign" for d in perf_33["deliveries"])


def test_net_value_and_incentive_cost_math():
    """Verify net_value formula with outcome_value_usd and incentive_cost_usd."""
    res = compute_primary_metric(
        "net_value",
        spend_usd=50.0,
        qualifying_outcomes=10,
        outcome_value_usd=26.0,
        incentive_cost_usd=2.0,
    )
    assert res["value"] == 190.0
    assert res["net_value_per_spend_usd"] == 3.8

    # case_59 uses ad_limits signed contribution (outcome_value_usd=None, incentive_cost_usd=0.55)
    ctx_59 = CaseContext.from_case_id("case_59", include_sample=False)
    perf_59 = get_performance_metrics(ctx_59)
    assert perf_59["deliveries"]


def test_validator_rejects_violations():
    """Verify validator catches budget, eligibility, limit, pending, peer, and unretrieved errors."""
    pairs = {r["case_id"]: (r, o) for r, o in _load_sample_pairs()}

    # (a) Budget mismatch
    ctx_01 = CaseContext.from_request(pairs["case_01"][0])
    bad = CampaignPlan.from_csv_row(pairs["case_01"][1])
    bad.unallocated_budget_usd = 99
    assert any("Budget mismatch" in e for e in validate_plan_draft(ctx_01, bad)["errors"])

    # (b) Ineligible scope
    ctx_02 = CaseContext.from_request(pairs["case_02"][0])
    inelig = get_case_eligibility(ctx_02)["scopes"]
    inelig_sid = next(s["scope_id"] for s in inelig if s["eligible"] == 0)
    bad2 = CampaignPlan.from_csv_row(pairs["case_02"][1])
    bad2.allocations[0].scope.scope_id = inelig_sid
    assert any("not eligible" in e for e in validate_plan_draft(ctx_02, bad2)["errors"])

    # (c) Fails secondary limit (ad_13 in scope_110 has 12% > 10%)
    bad3 = CampaignPlan.from_csv_row(pairs["case_01"][1])
    bad3.allocations[0].ad_variant_id = "ad_13"
    assert any("fails secondary limit" in e for e in validate_plan_draft(ctx_01, bad3)["errors"])

    # (d) Pending secondary metric (ad_12 in scope_29)
    bad4 = CampaignPlan.from_csv_row(pairs["case_01"][1])
    bad4.allocations[1].ad_variant_id = "ad_12"
    assert any("pending secondary metric" in e for e in validate_plan_draft(ctx_01, bad4)["errors"])

    # (e) Exceeds active ad_limit ($0 cap on ad_75 in case_35)
    ctx_35 = CaseContext.from_request(pairs["case_35"][0])
    bad5 = CampaignPlan.from_csv_row(pairs["case_35"][1])
    bad5.allocations[0].ad_variant_id = "ad_75"
    bad5.allocations[0].allocation_usd = 20
    bad5.unallocated_budget_usd = 50
    assert any("exceeds active ad_limit" in e for e in validate_plan_draft(ctx_35, bad5)["errors"])

    # (f) Citing unretrieved source_id when retrieved_source_ids is enforced
    plan_01 = CampaignPlan.from_csv_row(pairs["case_01"][1])
    res_unret = validate_plan_draft(ctx_01, plan_01, retrieved_source_ids={"scope_110"})
    assert res_unret["valid"] is False
    assert any("not retrieved by tools" in e for e in res_unret["errors"])

    # (g) Allocating rollout budget to a peer ad (ad_91 in case_33)
    ctx_33 = CaseContext.from_request(pairs["case_33"][0])
    bad7 = CampaignPlan.from_csv_row(pairs["case_33"][1])
    bad7.allocations[0].ad_variant_id = "ad_91"
    assert any("ad_source='peer'" in e for e in validate_plan_draft(ctx_33, bad7)["errors"])
