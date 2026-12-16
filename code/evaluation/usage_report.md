# Token Usage and Cost Report (scored)

Covers the `scored` run across **500** requests (plus the pre-warmed VLM creative cache used to generate `output.csv`).
All calls ran on **Google AI Studio Free Tier (`$0.00` actual cost)**; standard published-rate equivalents are shown for transparency.

## Production Run Per-Model Breakdown (Agent + Pre-Warmed VLM)

| Provider | Model | Component | Calls | Input Tokens | Cached Input | Output Tokens | Thinking Tokens | Total Tokens | Std Equiv Cost (USD) | Actual Free-Tier Cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google AI Studio | `gemini-3.1-flash-lite` | agent | 39 | 422,243 | 28,429 | 44,966 | 0 | 467,209 | $0.058079 | $0.00 |
| Google AI Studio | `gemini-3.5-flash-lite` | agent | 514 | 5,361,863 | 336,345 | 618,011 | 1,815 | 5,981,689 | $0.758891 | $0.00 |
| Google AI Studio | `gemini-3.6-flash` | agent | 19 | 190,879 | 0 | 19,975 | 402 | 211,256 | $0.108206 | $0.00 |
| Google AI Studio | `gemini-3.6-flash` | vlm_prewarm | 40 | 67,390 | 0 | 24,222 | 297 | 91,909 | $0.081514 | $0.00 |
| Google AI Studio | `gemini-3.8-flash` | agent | 3 | 29,729 | 0 | 3,592 | 0 | 33,321 | $0.017899 | $0.00 |
| Google AI Studio | `gemini-3.8-flash` | vlm_prewarm | 40 | 79,434 | 0 | 26,945 | 0 | 106,379 | $0.091193 | $0.00 |
| Google AI Studio | `gemini-4-hydrogen` | agent | 25 | 235,291 | 0 | 36,238 | 26,906 | 298,435 | $0.228447 | $0.00 |

## Overall Production Totals & Per-Request Averages

- **Requests in Run:** 500
- **Agent-Only Totals:** 600 calls | 6,240,005 input (364,774 cached) | 722,782 output | 29,123 thinking | **6,991,910 total tokens** | Std Equiv: `$1.171522` | Actual: `$0.00`
- **Agent-Only Per-Request Averages (`/500`):** 1.200 calls/req | **13,983.8 tokens/req** | Std Equiv: `$0.002343/req` | Actual: `$0.00/req`
- **Pre-Warmed VLM Cache Totals:** 80 calls | 146,824 input | 51,167 output | 297 thinking | **198,288 total tokens** | Std Equiv: `$0.172707` | Actual: `$0.00`
- **Combined Production Totals (Agent + VLM):** 680 calls | 6,386,829 input (364,774 cached) | 773,949 output | 29,420 thinking | **7,190,198 total tokens** | Std Equiv: `$1.344229` | Actual: `$0.00`
- **Combined Per-Request Averages (`/500`):** 1.360 calls/req | **14,380.4 tokens/req** | Std Equiv: `$0.002688/req` | Actual: `$0.00/req`

## Evaluator Judge Usage (Separate QA Pass)

| Provider | Model | Role | Calls | Input Tokens | Cached Input | Output Tokens | Thinking Tokens | Total Tokens | Std Equiv Cost (USD) | Actual Free-Tier Cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google AI Studio | `gemini-3.1-flash-lite` | eval_judge | 20 | 235,058 | 0 | 8,884 | 0 | 243,942 | $0.027059 | $0.00 |
| Google AI Studio | `gemini-3.5-flash-lite` | eval_judge | 88 | 892,752 | 0 | 39,127 | 0 | 931,879 | $0.104926 | $0.00 |

- **Judge Totals:** 108 calls | 1,127,810 input (0 cached) | 48,011 output | 0 thinking | **1,175,821 total tokens** | Std Equiv: `$0.131985` | Actual: `$0.00`
