"""Deterministic validator for CampaignPlan outputs against cutoff-safe evidence."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import ValidationError

from schemas import CampaignPlan
from tools.brief_tools import get_ad_catalog
from tools.db import is_after, query_all
from tools.metrics_tools import (
    CaseContext,
    get_ab_comparisons,
    get_case_eligibility,
    get_performance_metrics,
)


def _collect_post_cutoff_ids(as_of: str) -> set[str]:
    """Collect IDs across all dated tables whose delivery/report date is strictly > as_of."""
    post_ids: set[str] = set()
    table_specs = [
        ("delivery_report", "delivery_id", "delivery_date"),
        ("outcome_reports", "report_id", "reported_on"),
        ("secondary_reports", "report_id", "reported_on"),
        ("ad_limits", "limit_id", "reported_on"),
        ("ab_tests", "comparison_id", "reported_on"),
        ("video_segment_metrics", "segment_report_id", "reported_on"),
    ]
    for db_name, id_col, date_col in table_specs:
        rows = query_all(db_name, f"SELECT {id_col} AS rid, {date_col} AS dt FROM {db_name}")
        for row in rows:
            if is_after(row["dt"], as_of):
                post_ids.add(row["rid"])
    return post_ids


def validate_plan_draft(
    ctx: CaseContext,
    plan: CampaignPlan | dict[str, Any],
    retrieved_source_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Validate schema, budget math, eligibility, caps, guardrails, comparisons, and citations."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        raw_plan = plan.model_dump() if isinstance(plan, CampaignPlan) else plan
        plan_obj = CampaignPlan.model_validate(raw_plan)
    except ValidationError as exc:
        return {
            "valid": False,
            "errors": [f"Schema validation error: {exc}"],
            "warnings": [],
        }

    if plan_obj.case_id != ctx.case_id:
        errors.append(f"case_id mismatch: plan has {plan_obj.case_id!r}, expected {ctx.case_id!r}")

    # 1. Budget reconciliation
    if plan_obj.unallocated_budget_usd < -1e-6:
        errors.append(f"Negative unallocated_budget_usd: {plan_obj.unallocated_budget_usd}")

    alloc_sum = 0.0
    scope_alloc_totals: dict[str, float] = defaultdict(float)
    for item in plan_obj.allocations:
        amt = float(item.allocation_usd)
        if amt < -1e-6:
            errors.append(
                f"Negative allocation_usd ({amt}) for {item.ad_variant_id} in {item.scope.scope_id}"
            )
        elif abs(amt) <= 1e-6:
            errors.append(
                f"Zero-dollar allocation entry for {item.ad_variant_id} in {item.scope.scope_id}; omit unfunded placements"
            )
        alloc_sum += amt
        scope_alloc_totals[item.scope.scope_id] += amt

    total_accounted = alloc_sum + float(plan_obj.unallocated_budget_usd)
    if abs(total_accounted - ctx.budget_usd) > 1e-6:
        errors.append(
            f"Budget mismatch: allocations ({alloc_sum}) + unallocated "
            f"({plan_obj.unallocated_budget_usd}) = {total_accounted}, expected {ctx.budget_usd}"
        )

    # Load cutoff-safe ground truth for this case
    elig = get_case_eligibility(ctx)
    perf = get_performance_metrics(ctx, include_peers=True)
    ab_data = get_ab_comparisons(ctx)
    catalog = get_ad_catalog(ctx.campaign_id, include_peers=True)

    scope_map = elig["scope_map"]
    governing_by_pair = elig["governing_by_pair"]
    by_scope_ad = perf["by_scope_ad_map"]
    ads_by_id = {a["ad_id"]: a for a in catalog}
    all_ads_rows = query_all("ads", "SELECT ad_id, campaign_id, ad_source FROM ads")
    all_ads_by_id = {a["ad_id"]: a for a in all_ads_rows}

    # 2. Eligibility, caps, and secondary guardrails on funded placements
    for item in plan_obj.allocations:
        amt = float(item.allocation_usd)
        if amt <= 1e-6:
            continue

        sid = item.scope.scope_id
        aid = item.ad_variant_id

        sc = scope_map.get(sid)
        if sc is None:
            errors.append(f"Funded scope {sid!r} does not belong to case {ctx.case_id!r}")
        elif sc.get("eligible") != 1:
            errors.append(f"Funded scope {sid!r} is not eligible (eligible={sc.get('eligible')})")

        ad_row = all_ads_by_id.get(aid)
        if ad_row is None:
            errors.append(f"Funded ad {aid!r} does not exist in ads.sqlite")
        else:
            if ad_row["ad_source"] != "campaign":
                errors.append(f"Funded ad {aid!r} has ad_source={ad_row['ad_source']!r}, must be 'campaign'")
            if ad_row["campaign_id"] != ctx.campaign_id:
                errors.append(
                    f"Funded ad {aid!r} belongs to {ad_row['campaign_id']!r}, expected {ctx.campaign_id!r}"
                )

        gov_lim = governing_by_pair.get((sid, aid))
        if gov_lim is not None:
            if gov_lim.get("remaining_capacity") == 0:
                errors.append(
                    f"Funded placement ({aid}, {sid}) has remaining_capacity=0 under {gov_lim['limit_id']}"
                )
            lim_cap = gov_lim.get("max_spend_usd")
            if lim_cap is not None and amt > float(lim_cap) + 1e-6:
                errors.append(
                    f"Funded placement ({aid}, {sid}) allocation ${amt} exceeds active ad_limit "
                    f"${lim_cap} ({gov_lim['limit_id']})"
                )

        rolled = by_scope_ad.get((sid, aid))
        if rolled is None:
            warnings.append(f"Funded placement ({aid}, {sid}) has no historical delivery by cutoff")
        else:
            sec = rolled["secondary"]
            if sec["status"] == "confirmed" and sec["meets_limit"] is False:
                errors.append(
                    f"Funded placement ({aid}, {sid}) fails secondary limit "
                    f"({sec['value']}% vs {sec['operator']} {sec['limit']}%)"
                )
            elif sec["status"] == "pending":
                errors.append(
                    f"Funded placement ({aid}, {sid}) has pending secondary metric at cutoff"
                )
            elif sec["status"] == "unavailable":
                warnings.append(
                    f"Funded placement ({aid}, {sid}) has unavailable secondary metric at cutoff"
                )

    for sid, tot in scope_alloc_totals.items():
        sc = scope_map.get(sid)
        if sc is not None and sc.get("max_spend_usd") is not None:
            if tot > float(sc["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"Scope {sid!r} total allocation ${tot} exceeds scope max_spend_usd ${sc['max_spend_usd']}"
                )

    # 3. Decision metrics internal consistency & deterministic metric fidelity
    dm_pairs: set[tuple[str, str]] = set()
    allow_projected = (ctx.objective == "net_value" and ctx.outcome_value_usd is None) or (
        "project" in ctx.question.lower()
    )
    for dm in plan_obj.decision_metrics:
        sid = dm.scope.scope_id
        aid = dm.ad_variant_id
        dm_pairs.add((sid, aid))
        if sid not in scope_map:
            errors.append(f"decision_metrics scope {sid!r} does not belong to case {ctx.case_id!r}")
        if aid not in all_ads_by_id:
            errors.append(f"decision_metrics ad {aid!r} not found in ads.sqlite")

        if dm.primary.name != ctx.objective:
            errors.append(
                f"decision_metrics ({aid}, {sid}) primary.name={dm.primary.name!r} "
                f"!= objective {ctx.objective!r}"
            )
        if dm.secondary.name != ctx.secondary_metric:
            errors.append(
                f"decision_metrics ({aid}, {sid}) secondary.name={dm.secondary.name!r} "
                f"!= secondary_metric {ctx.secondary_metric!r}"
            )

        if dm.secondary.operator != ctx.secondary_operator:
            errors.append(
                f"decision_metrics ({aid}, {sid}) secondary operator {dm.secondary.operator!r} "
                f"!= {ctx.secondary_operator!r}"
            )
        if abs(float(dm.secondary.limit) - ctx.secondary_limit_pct) > 1e-6:
            errors.append(
                f"decision_metrics ({aid}, {sid}) secondary limit {dm.secondary.limit} "
                f"!= {ctx.secondary_limit_pct}"
            )

        if dm.primary.status in ("pending", "unavailable") and dm.primary.value is not None:
            errors.append(
                f"decision_metrics ({aid}, {sid}) primary status is {dm.primary.status} so value must be null"
            )
        if dm.primary.status == "confirmed" and dm.primary.value is None:
            errors.append(
                f"decision_metrics ({aid}, {sid}) primary status is confirmed so value cannot be null"
            )

        if dm.secondary.status in ("pending", "unavailable"):
            if dm.secondary.value is not None or dm.secondary.meets_limit is not None:
                errors.append(
                    f"decision_metrics ({aid}, {sid}) secondary status is {dm.secondary.status} "
                    "so value and meets_limit must be null"
                )
        elif dm.secondary.status == "confirmed":
            if dm.secondary.value is None or dm.secondary.meets_limit is None:
                errors.append(
                    f"decision_metrics ({aid}, {sid}) secondary status is confirmed "
                    "so value and meets_limit cannot be null"
                )

        rolled = by_scope_ad.get((sid, aid))
        if rolled is not None:
            exp_prim = rolled["primary"]
            if not (allow_projected and dm.primary.status == "projected"):
                if dm.primary.status != exp_prim["status"]:
                    errors.append(
                        f"decision_metrics ({aid}, {sid}) primary.status={dm.primary.status!r} "
                        f"!= computed {exp_prim['status']!r}"
                    )
                elif (
                    dm.primary.value is not None
                    and exp_prim["value"] is not None
                    and abs(float(dm.primary.value) - float(exp_prim["value"])) > 0.02
                ):
                    errors.append(
                        f"decision_metrics ({aid}, {sid}) primary.value={dm.primary.value} "
                        f"!= computed {exp_prim['value']}"
                    )

            exp_sec = rolled["secondary"]
            if dm.secondary.status != exp_sec["status"]:
                errors.append(
                    f"decision_metrics ({aid}, {sid}) secondary.status={dm.secondary.status!r} "
                    f"!= computed {exp_sec['status']!r}"
                )
            elif (
                dm.secondary.value is not None
                and exp_sec["value"] is not None
                and abs(float(dm.secondary.value) - float(exp_sec["value"])) > 0.02
            ):
                errors.append(
                    f"decision_metrics ({aid}, {sid}) secondary.value={dm.secondary.value} "
                    f"!= computed {exp_sec['value']}"
                )
            if dm.secondary.meets_limit != exp_sec["meets_limit"]:
                errors.append(
                    f"decision_metrics ({aid}, {sid}) secondary.meets_limit={dm.secondary.meets_limit} "
                    f"!= computed {exp_sec['meets_limit']}"
                )

    for (sid, aid) in sorted(by_scope_ad.keys()):
        if scope_map.get(sid, {}).get("eligible") == 1 and (sid, aid) not in dm_pairs:
            errors.append(
                f"decision_metrics is missing eligible delivery ({aid}, {sid})"
            )

    # 4. Comparisons internal consistency
    valid_comp_ids = {c["comparison_id"] for c in ab_data["comparisons"]}
    for comp in plan_obj.comparisons:
        if comp.status == "analyzed":
            if not comp.comparison_id or comp.comparison_id not in valid_comp_ids:
                errors.append(
                    f"Analyzed comparison {comp.comparison_id!r} not found in cutoff-safe ab_tests for case {ctx.case_id!r}"
                )
            if not comp.finding or not comp.finding.strip():
                errors.append("Analyzed comparison is missing non-empty 'finding'")
        elif comp.status == "proposed":
            if comp.comparison_id is not None:
                errors.append(
                    f"Proposed comparison must have comparison_id=null, got {comp.comparison_id!r}"
                )
            if not comp.decision_rule or not comp.decision_rule.strip():
                errors.append("Proposed comparison is missing non-empty 'decision_rule'")
            if comp.estimated_cost_usd is not None and comp.available_for_test_usd is not None:
                if abs(float(comp.available_for_test_usd) - float(plan_obj.unallocated_budget_usd)) > 1e-6:
                    errors.append(
                        f"Proposed comparison available_for_test_usd ({comp.available_for_test_usd}) "
                        f"!= unallocated_budget_usd ({plan_obj.unallocated_budget_usd})"
                    )
                if comp.fits_budget is not None:
                    expected_fits = (
                        float(comp.available_for_test_usd) >= float(comp.estimated_cost_usd) - 1e-6
                    )
                    if comp.fits_budget != expected_fits:
                        errors.append(
                            f"Proposed comparison fits_budget ({comp.fits_budget}) "
                            f"inconsistent with available ({comp.available_for_test_usd}) vs cost ({comp.estimated_cost_usd})"
                        )

    # 5. Evidence references & strict post-cutoff citation ban
    valid_source_ids = (
        {ctx.case_id, ctx.campaign_id}
        | set(ads_by_id.keys())
        | set(elig["source_ids"])
        | set(perf["source_ids"])
        | set(ab_data["source_ids"])
    )
    post_cutoff_ids = _collect_post_cutoff_ids(ctx.as_of)

    for ev in plan_obj.evidence_refs:
        sid = ev.source_id
        if sid in post_cutoff_ids:
            errors.append(f"Post-cutoff citation not allowed (as_of={ctx.as_of}): {sid!r}")
        elif sid not in valid_source_ids:
            errors.append(f"Unknown or out-of-scope source_id for case {ctx.case_id!r}: {sid!r}")
        elif retrieved_source_ids is not None and sid not in (
            retrieved_source_ids | {ctx.case_id, ctx.campaign_id}
        ):
            errors.append(f"Cited source_id was not retrieved by tools: {sid!r}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }
