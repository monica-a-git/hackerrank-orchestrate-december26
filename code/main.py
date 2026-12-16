"""Documented CLI entry point for generating campaign plans and output.csv."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

# Ensure code/ is importable when invoked as `python code/main.py` from repo root
_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from pydantic import ValidationError

from agent.runner import run_case, trace_path_for_case
from config import (
    AGENT_CONCURRENCY,
    CACHE_DIR,
    OUTPUT_CSV_COLUMNS,
    ROOT_OUTPUT_CSV,
)
from llm.client import GeminiRouter, get_default_router
from schemas import CampaignPlan
from tools.db import load_requests
from tools.media_vlm import MediaVLMCache
from tools.metrics_tools import CaseContext


def _load_valid_trace(trace_path: Path) -> dict[str, Any] | None:
    if not trace_path.exists():
        return None
    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") != "valid":
            return None
        final_plan = data.get("final_plan")
        if not isinstance(final_plan, dict):
            return None
        CampaignPlan.model_validate(final_plan)
        return data
    except (OSError, json.JSONDecodeError, ValidationError):
        return None


def _write_csv_atomic(output_path: Path, rows: list[dict[str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".out_", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=OUTPUT_CSV_COLUMNS,
                lineterminator="\n",
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, output_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def run_pipeline(
    mode: str = "scored",
    resume: bool = False,
    cases_filter: set[str] | None = None,
    concurrency: int = AGENT_CONCURRENCY,
    router: GeminiRouter | None = None,
    trace_dir: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    """Execute the campaign planning pipeline over sample or scored requests."""
    is_sample = mode == "sample"
    all_requests = load_requests(sample=is_sample)
    if cases_filter:
        requests = [r for r in all_requests if r["case_id"] in cases_filter]
    else:
        requests = all_requests

    out_path = output_csv or (
        CACHE_DIR / "sample_predictions.csv" if is_sample else ROOT_OUTPUT_CSV
    )
    active_router = router if router is not None else get_default_router()
    shared_cache = MediaVLMCache()

    completed_traces: dict[str, dict[str, Any]] = {}
    pending_contexts: list[CaseContext] = []

    for req in requests:
        cid = req["case_id"]
        t_path = trace_path_for_case(cid, mode=mode, trace_dir=trace_dir)
        if resume:
            existing = _load_valid_trace(t_path)
            if existing is not None:
                completed_traces[cid] = existing
                continue
        pending_contexts.append(CaseContext.from_request(req))

    print(
        f"Mode={mode} | Total={len(requests)} | Resumed={len(completed_traces)} | Pending={len(pending_contexts)} | Concurrency={concurrency}",
        flush=True,
    )

    errors: list[str] = []
    if pending_contexts:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            future_map = {
                pool.submit(
                    run_case,
                    ctx,
                    active_router,
                    mode,
                    trace_dir,
                    shared_cache,
                ): ctx
                for ctx in pending_contexts
            }
            for idx, fut in enumerate(as_completed(future_map), start=1):
                ctx = future_map[fut]
                try:
                    trace = fut.result()
                    completed_traces[ctx.case_id] = trace
                    last_call = trace["llm_calls"][-1] if trace["llm_calls"] else {}
                    status = trace["status"]
                    if status != "valid":
                        val_errs = trace["validation_results"][-1].get("errors", [])
                        errors.append(f"{ctx.case_id}: invalid ({val_errs})")
                    print(
                        f"[{idx}/{len(pending_contexts)}] {ctx.case_id}: {status} "
                        f"| calls={len(trace['llm_calls'])} | model={last_call.get('model_used')}",
                        flush=True,
                    )
                except Exception as exc:
                    errors.append(f"{ctx.case_id}: {type(exc).__name__}: {exc}")
                    print(
                        f"[{idx}/{len(pending_contexts)}] {ctx.case_id}: ERROR {exc}",
                        flush=True,
                    )

    # Rebuild CSV strictly in input request order from all available valid traces
    csv_rows: list[dict[str, str]] = []
    missing_cases: list[str] = []
    for req in requests:
        cid = req["case_id"]
        trace = completed_traces.get(cid)
        if trace and trace.get("status") == "valid" and trace.get("final_plan"):
            plan = CampaignPlan.model_validate(trace["final_plan"])
            csv_rows.append(plan.to_csv_row())
        else:
            missing_cases.append(cid)

    if csv_rows:
        _write_csv_atomic(out_path, csv_rows)

    summary = {
        "mode": mode,
        "output_csv": str(out_path),
        "total_requests": len(requests),
        "written_rows": len(csv_rows),
        "missing_or_invalid": missing_cases,
        "errors": errors,
    }
    print(f"Finished: {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign planning agent")
    parser.add_argument(
        "--mode",
        choices=["sample", "scored"],
        default="scored",
        help="Run against 37 sample requests or 500 scored requests (default: scored)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cases with an existing valid trace and rebuild output CSV",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="",
        help="Optional comma-separated list of case_ids to run",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=AGENT_CONCURRENCY,
        help=f"Worker thread count (default: {AGENT_CONCURRENCY})",
    )
    args = parser.parse_args()

    cases_filter = (
        {c.strip() for c in args.cases.split(",") if c.strip()} if args.cases else None
    )
    summary = run_pipeline(
        mode=args.mode,
        resume=args.resume,
        cases_filter=cases_filter,
        concurrency=args.concurrency,
    )
    return 0 if (not summary["missing_or_invalid"] and not summary["errors"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
