"""Phase 4 unit tests (mocked LLM, zero API quota)."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

from agent.runner import hydrate_case_dossier, run_case
from llm.client import GeminiRouter
from main import run_pipeline
from schemas import CampaignPlan
from tools.db import load_requests
from tools.media_vlm import MediaVLMCache
from tools.metrics_tools import CaseContext


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeAPIError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _fake_raw_response(text: str):
    usage = SimpleNamespace(
        prompt_token_count=800,
        cached_content_token_count=400,
        candidates_token_count=300,
        thoughts_token_count=20,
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


def test_router_repeated_503_cooldown_never_exhausts_and_resets_on_success():
    """Repeated 503 overload must cool down without marking exhausted and reset on recovery."""
    clock = _FakeClock()
    attempts = {"n": 0}

    def handler(model, contents, config):
        attempts["n"] += 1
        if attempts["n"] <= 6:
            raise _FakeAPIError(503, "503 UNAVAILABLE: overloaded")
        return _fake_raw_response("recovered")

    router = GeminiRouter(
        api_keys=["fake-key"],
        client_factory=lambda _: _make_fake_client(handler),
        clock=clock,
        sleeper=clock.sleep,
        min_interval_override=0.0,
        base_cooldown_seconds=2.0,
        max_total_wait_seconds=200.0,
        jitter_ratio=0.0,
    )
    resp = router.generate_content("agent", "ping", models_override=["gemini-3.8-flash"])
    assert resp.text == "recovered"
    state = router.get_model_states()["key0:gemini-3.8-flash"]
    assert state["exhausted"] is False
    assert state["server_error_strikes"] == 0


def test_hydrate_case_dossier_cutoff_cache_and_spillover():
    """Hydration respects cutoff, uses pre-warmed cache (0 VLM calls), and computes spillover."""
    # case_01: post-cutoff secondary-report_05 excluded; greedy baseline selects ad_12/scope_110 ($55) + ad_13/scope_29 ($110)
    ctx_01 = CaseContext.from_case_id("case_01")
    dossier_01, tools_01 = hydrate_case_dossier(ctx_01)
    assert "secondary-report_05" not in dossier_01["retrieved_source_ids"]
    assert dossier_01["greedy_allocation_baseline"]["unallocated_budget_usd"] == 15
    assert len(dossier_01["greedy_allocation_baseline"]["allocations"]) == 2
    vlm_calls = [
        t for t in tools_01 if t["tool"] == "inspect_creative_media" and t["summary"]["vlm_called"]
    ]
    assert vlm_calls == []

    # case_16: multi-ad spillover in same scope (ad_69 $30 cap + ad_70 $45 inside scope_93 $75 cap)
    ctx_16 = CaseContext.from_case_id("case_16")
    dossier_16, _ = hydrate_case_dossier(ctx_16)
    scope_93_allocs = [
        a for a in dossier_16["greedy_allocation_baseline"]["allocations"] if a["scope"]["scope_id"] == "scope_93"
    ]
    assert len(scope_93_allocs) == 2
    assert sum(a["allocation_usd"] for a in scope_93_allocs) == 75

    # case_33: peer ad_91 included in creative_inspections and peer_deliveries
    ctx_33 = CaseContext.from_case_id("case_33")
    dossier_33, _ = hydrate_case_dossier(ctx_33)
    assert any(c["ad_id"] == "ad_91" and c["ad_source"] == "peer" for c in dossier_33["creative_inspections"])


def _gt_plan_json(case_id: str) -> str:
    with open("dataset/sample_output.csv", "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                plan = CampaignPlan.from_csv_row(row)
                return json.dumps(plan.model_dump(), ensure_ascii=False)
    raise KeyError(case_id)


def test_run_case_single_pass_and_conditional_repair(tmp_path):
    """Valid Call 1 exits in 1 LLM call; invalid Call 1 triggers conditional repair (2 LLM calls)."""
    ctx = CaseContext.from_case_id("case_01")
    valid_json = _gt_plan_json("case_01")

    # 1. Single pass
    calls_1 = {"n": 0}

    def handler_ok(model, contents, config):
        calls_1["n"] += 1
        return _fake_raw_response(valid_json)

    router_ok = GeminiRouter(
        api_keys=["fake"],
        client_factory=lambda _: _make_fake_client(handler_ok),
        min_interval_override=0.0,
    )
    trace_ok = run_case(ctx, router=router_ok, mode="sample", trace_dir=tmp_path)
    assert trace_ok["status"] == "valid"
    assert len(trace_ok["llm_calls"]) == 1
    assert calls_1["n"] == 1
    assert (tmp_path / "case_01.json").exists()

    # 2. Repair loop (Call 1 has wrong unallocated budget -> fails validator -> Call 2 repairs)
    bad_dict = json.loads(valid_json)
    bad_dict["unallocated_budget_usd"] = 999
    bad_json = json.dumps(bad_dict)

    calls_2 = {"n": 0}

    def handler_repair(model, contents, config):
        calls_2["n"] += 1
        return _fake_raw_response(bad_json if calls_2["n"] == 1 else valid_json)

    router_rep = GeminiRouter(
        api_keys=["fake"],
        client_factory=lambda _: _make_fake_client(handler_repair),
        min_interval_override=0.0,
    )
    trace_rep = run_case(ctx, router=router_rep, mode="sample", trace_dir=tmp_path / "rep")
    assert trace_rep["status"] == "valid"
    assert len(trace_rep["llm_calls"]) == 2
    assert trace_rep["validation_results"][0]["valid"] is False
    assert trace_rep["validation_results"][1]["valid"] is True


def test_main_resume_and_lf_csv_output(tmp_path):
    """--resume skips completed valid traces with 0 LLM calls and writes LF UTF-8 8-column CSV."""
    reqs = {r["case_id"]: r for r in load_requests(sample=True)}
    subset = {"case_01", "case_02"}

    calls = {"n": 0}

    def handler(model, contents, config):
        calls["n"] += 1
        # Identify case_id from prompt dossier
        prompt_str = "\n".join(contents)
        cid = "case_01" if '"case_id":"case_01"' in prompt_str else "case_02"
        return _fake_raw_response(_gt_plan_json(cid))

    router = GeminiRouter(
        api_keys=["fake"],
        client_factory=lambda _: _make_fake_client(handler),
        min_interval_override=0.0,
    )
    out_csv = tmp_path / "sample_out.csv"
    t_dir = tmp_path / "traces"

    res1 = run_pipeline(
        mode="sample",
        resume=False,
        cases_filter=subset,
        concurrency=1,
        router=router,
        trace_dir=t_dir,
        output_csv=out_csv,
    )
    assert res1["written_rows"] == 2
    assert calls["n"] == 2

    # Second run with resume=True must make 0 LLM calls
    res2 = run_pipeline(
        mode="sample",
        resume=True,
        cases_filter=subset,
        concurrency=1,
        router=router,
        trace_dir=t_dir,
        output_csv=out_csv,
    )
    assert res2["written_rows"] == 2
    assert calls["n"] == 2

    raw = out_csv.read_bytes()
    assert b"\r" not in raw
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == ["case_01", "case_02"]
    assert all(r["case_id"] in reqs for r in rows)
