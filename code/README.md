# Campaign Budget Allocation Agent — HackerRank Orchestrate (December 2026)

Solution for **"Are the Campaigns Working?"**, producing cutoff-safe budget allocations, decision metrics, A/B comparison analyses/proposals, creative recommendations, and grounded evidence citations across all 500 scored requests in `dataset/marketing_requests.csv`.

## Architecture Overview

1. **Deterministic Cutoff-Safe SQLite & Validation Layer (`tools/`, `schemas.py`)**
   - `tools/db.py`, `tools/brief_tools.py`, `tools/metrics_tools.py`: Read-only (`mode=ro`) SQLite queries across all 8 campaign databases (`ads`, `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`) plus markdown briefs and request CSVs.
   - `CaseContext` locks `case_id`, `campaign_id`, and `as_of` in Python so the LLM can never alter or bypass the reporting cutoff. Enforces `delivery_date <= as_of`, `reported_on <= as_of`, latest snapshot resolution (distinguishing settled `0` from pending `null`), `effective_on <= as_of` caps (separating `future_announced_limits`), tighter bounds between `case_scopes.max_spend_usd` and active `ad_limits.max_spend_usd`, `remaining_capacity`, `net_value` (with `incentive_cost_usd` and projected hints), and indivisible-block / non-proratable bundle hints.
   - `tools/validator.py` (`validate_plan_draft`): Deterministic gate verifying budget reconciliation (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`), zero `$0` allocation entries, scope/ad eligibility and cap compliance, secondary guardrail satisfaction, exact `primary.name` / `secondary.name` / numeric values (`<= 0.02`) / statuses / `meets_limit` / eligible-delivery coverage in `decision_metrics_json`, and valid cutoff-safe `source_id` citations.

2. **Pre-Warmed Cached Multimodal Creative Inspector (`tools/media_vlm.py`, `cache/media_vlm_cache.json`)**
   - Analyzes all 80 unique creative asset sets once and persists atomic JSON results keyed by `(canonical_media_key, prompt_version)`:
     - `text_only` ads: 0 VLM calls.
     - Single `.jpg` images & multi-slide carousels: 1 VLM call per asset set (`Slide 1`..`Slide N` combined for carousels).
     - Native `.mp4` videos: 1 VLM call producing `MM:SS–MM:SS` timestamped timelines aligned with `video_segment_metrics.sqlite`.

3. **Free-Tier Resilient Gemini Router (`llm/client.py`, `config.py`)**
   - `GeminiRouter` wraps `google-genai` with automatic model failover across ordered Free-Tier chains (`AGENT_MODELS`, `VLM_MODELS`, `EVAL_MODELS`), tracking transient RPM `429` / server overload `503` cooldowns separately from daily RPD exhaustion, plus token, cache-hit, and standard-rate equivalent cost accounting.

4. **Tool-Hydrated Single-Pass + Conditional-Repair Agent (`agent/runner.py`, `agent/prompts.py`)**
   - `hydrate_case_dossier(ctx)` gathers all deterministic evidence, pooled A/B comparisons, cached VLM analyses, deterministic allocation/net-value/indivisible-block hints, and the exact allowed `retrieved_source_ids` set.
   - `run_case(ctx, router)` runs Call 1 (`CampaignPlan` structured output), validates deterministically via `validate_plan_draft`, and triggers targeted repair (up to 2 retries) only if schema parsing or validation fails. Per-case traces are saved atomically in `traces/<case_id>.json`.

5. **Hybrid Evaluator (`evaluation/main.py`)**
   - Layer 1 deterministic trace & output audit (100% of 500 cases, 0 API calls) plus Layer 2 batched 5-case LLM-as-judge (`EVAL_MODELS`, cached in `cache/eval_judge_cache.json`), generating `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

Place or extract the contents of `code.zip` into `code/` inside the challenge repository alongside `dataset/` (keep `code/__init__.py` omitted so Python's stdlib `code` module is never shadowed).

```bash
pip install -r code/requirements.txt
cp code/.env.example .env
# Edit .env at the repository root and set GEMINI_API_KEY
```

*(Note: `config.py` reads `.env` from `REPO_ROOT / ".env"`. On Windows PowerShell, use `Copy-Item code\.env.example .env` and `python` in place of `python3` if needed.)*

## Reproduction Commands (Run from Repository Root)

- **Regenerate `output.csv` at repository root** (supports `--resume` using `traces/`, `--mode sample`, `--cases`, and `--concurrency`):

  ```bash
  python3 code/main.py
  ```

- **Regenerate evaluation and usage reports** (`code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`):

  ```bash
  python3 code/evaluation/main.py --mode scored --resume
  ```

- **Run full unit and 37-sample contract test suite** (`70` tests, including `37/37` `dataset/sample_output.csv` validation):

  ```bash
  python3 -m pytest code/tests/ -v
  ```

- **Optional: rebuild VLM creative cache from scratch**:

  ```bash
  python3 code/tools/media_vlm.py --prewarm-all
  ```

## How A/B Comparisons Are Used

- `get_ab_comparisons(ctx)` loads `ab_tests.sqlite` records strictly with `reported_on <= as_of`, pooling `spend_usd`, qualifying `success_event` outcomes, and `secondary_reports` numerators/denominators across all deliveries belonging to each `arm_id`.
- For **completed tests** (`status: "analyzed"`), the agent cites exact `comparison_id` and `arm_id` values and attributes lift to a specific creative element only when held-fixed controls (`held_fixed`) isolate `varied`.
- For **proposed follow-up tests** (`status: "proposed"`, `comparison_id: null`), the agent defines concrete `arms`, `varied`, `held_fixed`, and `decision_rule`. Whenever the request specifies test pricing or a result deadline, it also calculates `estimated_cost_usd`, `available_for_test_usd` (equal to `unallocated_budget_usd`), `fits_budget`, and day-zero `fits_deadline` (delivery duration + reporting/settlement days). Rollout `allocations_json` + `unallocated_budget_usd` always reconcile to `budget_usd` — proposed test costs are never subtracted from `unallocated_budget_usd`.

## How the Evaluator Reviews Decisions

`evaluation/main.py` checks every scored case across four pillars:

1. **Evidence (Deterministic):** Confirms core tool retrieval in `traces/<case_id>.json`, scope coverage, creative VLM/copy retrieval where applicable, and zero post-`as_of` or future `effective_on > as_of` leakage.
2. **Reasoning (Deterministic):** Independently recomputes `decision_metrics_json` values/statuses/`meets_limit`, pooled A/B metrics, test budget/deadline feasibility math, and validates that every `source_id` in `evidence_refs_json` and `creative_recommendations_json` exists in cutoff-valid retrieved evidence.
3. **Decision (Deterministic):** Re-runs `validate_plan_draft` (budget reconciliation, caps, eligibility, guardrails, no `$0` allocations, exact metric fidelity) and checks for unexplained objective-dominance violations.
4. **LLM Judge (Batched 5-case review on `EVAL_MODELS`):** Audits `rationale` completeness against `question`, creative/timestamp grounding, and comparison variable isolation.

Scored verification result in `evaluation/evaluation.md`: **500 / 500 Overall PASS** (`0` warnings, `0` failures across all four pillars).

## Costs, Caching, and Nondeterminism

From `evaluation/usage_report.md` (500 scored requests, executed on Google AI Studio Free Tier):

| Scope | Calls | Input Tokens (Cached) | Output Tokens | Thinking Tokens | Total Tokens | Std Equiv Cost (USD) | Actual Free-Tier Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agent-Only Totals** | 600 | 6,240,005 (364,774) | 722,782 | 29,123 | 6,991,910 | $1.171522 | $0.00 |
| **Agent Per-Request Avg (`/500`)** | 1.200 | — | — | — | 13,983.8 | $0.002343/req | $0.00/req |
| **Pre-Warmed VLM Cache Totals** | 80 | 146,824 (0) | 51,167 | 297 | 198,288 | $0.172707 | $0.00 |
| **Combined Production Totals** | **680** | **6,386,829 (364,774)** | **773,949** | **29,420** | **7,190,198** | **$1.344229** | **$0.00** |
| **Combined Per-Request Avg (`/500`)** | **1.360** | — | — | — | **14,380.4** | **$0.002688/req** | **$0.00/req** |
| **Evaluator Judge Totals** | 108 | 1,127,810 (0) | 48,011 | 0 | 1,175,821 | $0.131985 | $0.00 |

- **Nondeterminism:** Exact wording in `rationale`, tie-breaking, and Free-Tier dynamic failover across `AGENT_MODELS` under transient `429`/`503` limits can vary slightly across fresh uncached runs.
- **Stabilizers:** All numeric primary/secondary metrics, caps, and A/B poolings are pre-computed in Python; media inspection is cached in `cache/media_vlm_cache.json`; every plan passes Pydantic + `validate_plan_draft`; and `traces/<case_id>.json` allows exact `--resume` reconstruction of `output.csv`.
