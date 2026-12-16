"""Pydantic v2 output contract schemas and compact CSV serialization."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from config import OUTPUT_CSV_COLUMNS

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def _format_number(val: float | int) -> int | float:
    """Return an int when a float is an exact integer, else round to 2 decimals."""
    if isinstance(val, bool):
        return val  # pragma: no cover
    if isinstance(val, int):
        return val
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)


def _format_budget_str(val: float | int) -> str:
    """Format unallocated_budget_usd as clean integer string when whole, else 2 decimals."""
    return str(_format_number(val))


def _compact_json(obj: Any) -> str:
    """Serialize to compact single-line UTF-8 JSON matching output.csv contract."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class ScopeRef(BaseModel):
    """Reference to a placement scope."""

    model_config = ConfigDict(extra="forbid")

    scope_id: str


class AllocationItem(BaseModel):
    """Funded placement entry in allocations_json."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int

    def to_output_dict(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
            "allocation_usd": _format_number(self.allocation_usd),
        }


class PrimaryMetric(BaseModel):
    """Primary objective metric for an ad and scope."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | int | None
    unit: str
    status: MetricStatus

    def to_output_dict(self) -> dict[str, Any]:
        val = None if self.value is None else _format_number(self.value)
        return {
            "name": self.name,
            "value": val,
            "unit": self.unit,
            "status": self.status,
        }


class SecondaryMetric(BaseModel):
    """Secondary guardrail metric and limit check."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None

    def to_output_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "value": None if self.value is None else _format_number(self.value),
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": _format_number(self.limit),
            "meets_limit": self.meets_limit,
        }
        if self.numerator is not None:
            data["numerator"] = self.numerator
        if self.denominator is not None:
            data["denominator"] = self.denominator
        return data


class DecisionMetricItem(BaseModel):
    """Decision-supporting primary & secondary metrics for one (ad, scope)."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None

    def to_output_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if self.spend_usd is not None:
            data["spend_usd"] = _format_number(self.spend_usd)
        if self.qualifying_outcomes is not None:
            data["qualifying_outcomes"] = self.qualifying_outcomes
        data["primary"] = self.primary.to_output_dict()
        data["secondary"] = self.secondary.to_output_dict()
        return data


class CreativeRecommendationItem(BaseModel):
    """Recommended creative edit or new creative brief item."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            data["reference"] = self.reference
        if self.reason is not None:
            data["reason"] = self.reason
        if self.source_id is not None:
            data["source_id"] = self.source_id
        return data


class ComparisonItem(BaseModel):
    """Analyzed historical A/B test or proposed follow-up experiment."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    def to_output_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": list(self.arms),
            "varied": list(self.varied),
            "held_fixed": list(self.held_fixed),
        }
        if self.finding is not None:
            data["finding"] = self.finding
        if self.estimated_cost_usd is not None:
            data["estimated_cost_usd"] = _format_number(self.estimated_cost_usd)
        if self.available_for_test_usd is not None:
            data["available_for_test_usd"] = _format_number(self.available_for_test_usd)
        if self.fits_budget is not None:
            data["fits_budget"] = self.fits_budget
        if self.fits_deadline is not None:
            data["fits_deadline"] = self.fits_deadline
        if self.decision_rule is not None:
            data["decision_rule"] = self.decision_rule
        return data


class EvidenceRefItem(BaseModel):
    """Source citation supporting a claim in the plan."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    detail: str

    def to_output_dict(self) -> dict[str, str]:
        return {"source_id": self.source_id, "detail": self.detail}


class CampaignPlan(BaseModel):
    """Complete allocation and reasoning plan corresponding to one output.csv row."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, str]:
        """Serialize into an ordered 8-column dictionary ready for csv.DictWriter."""
        row = {
            "case_id": self.case_id,
            "allocations_json": _compact_json([a.to_output_dict() for a in self.allocations]),
            "unallocated_budget_usd": _format_budget_str(self.unallocated_budget_usd),
            "decision_metrics_json": _compact_json(
                [m.to_output_dict() for m in self.decision_metrics]
            ),
            "creative_recommendations_json": _compact_json(
                [c.to_output_dict() for c in self.creative_recommendations]
            ),
            "comparisons_json": _compact_json([c.to_output_dict() for c in self.comparisons]),
            "evidence_refs_json": _compact_json([e.to_output_dict() for e in self.evidence_refs]),
            "rationale": self.rationale,
        }
        return {col: row[col] for col in OUTPUT_CSV_COLUMNS}

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> CampaignPlan:
        """Deserialize a CSV row (e.g. from sample_output.csv) into CampaignPlan."""
        unalloc_raw = float(row["unallocated_budget_usd"])
        unalloc: float | int = _format_number(unalloc_raw)
        return cls(
            case_id=row["case_id"],
            allocations=json.loads(row["allocations_json"]),
            unallocated_budget_usd=unalloc,
            decision_metrics=json.loads(row["decision_metrics_json"]),
            creative_recommendations=json.loads(row["creative_recommendations_json"]),
            comparisons=json.loads(row["comparisons_json"]),
            evidence_refs=json.loads(row["evidence_refs_json"]),
            rationale=row["rationale"],
        )
