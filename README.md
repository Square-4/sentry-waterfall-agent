# Sentry Waterfall Agent

A reproducible multi-turn incident triage agent behind a 4-slot **waterfall LLM router**, instrumented with native **Sentry Python SDK 3.x Agent Tracing** (`invoke_agent` -> sibling `chat` + `execute_tool` spans + `Conversations`).

Built for the **DEV.to Sentry Agent Tracing Challenge** (`#sentrychallenge`). Inspired by the slot-ladder failover, cooldown circuit breaker, empty SSE prelude detection, and 94% context-limit spillover guard patterns from my personal `llm-waterfall-router` project (reimplemented from scratch here with zero API keys or private config).

## Why Waterfall Routers Hide Agent Bugs

Standard uptime checks stay green when an agent runs behind a multi-provider fallback ladder because rank `#4` eventually answers `HTTP 200`. Sentry Agent Tracing exposes the three silent failures hidden underneath:

1. **Cooldown-blind retry storm (`HTTP 429` + silent `HTTP 200` empty SSE streams):** Without tripping per-slot cooldowns on both `429` and zero-payload SSE EOF (`EmptyStreamError`), every turn hammers dead upstream slots before reaching a healthy provider.
2. **Unguided tool-call retry loop (`execute_tool` errors):** When `search_docs` returns a generic error on malformed JSON arguments (`top_k: "all"`), the model burns extra round-trips guessing blindly instead of fixing arguments in one step from field-level Pydantic schema hints.
3. **Context-window spillover to a 20x costlier fallback model:** Raw runbook + log outputs push prompt size from `~1.6k` tokens past `94%` of cheaper slot limits (`3,200`, `4,096`, and even `8,192` tokens), silently skipping `slot-1`, `slot-2`, and `slot-3` and landing on `slot-4-fallback-heavy` (`$1.50/1M in, $6.00/1M out`).

## Measured Local Benchmark (`Buggy` vs `Fixed`)

Measured deterministically with `python run_demo.py --mode both --capture-local` (4-turn scripted triage conversation, simulated per-slot latencies and pricing in [`pricing.py`](pricing.py), `$0` API spend):

| Metric | Buggy | Fixed | Delta |
| --- | ---: | ---: | ---: |
| Total latency (s) | `6.963` | `2.113` | `-69.7%` |
| Total chat attempts | `20` | `10` | `-50.0%` |
| HTTP 429 failures | `6` | `1` | `-83.3%` |
| Empty SSE stream (HTTP 200) | `4` | `1` | `-75.0%` |
| Skipped via cooldown (0ms) | `0` | `14` | circuit breaker |
| Skipped via 94% context limit | `16` | `0` | spillover guard |
| Tool calls total | `6` | `4` | `-33.3%` |
| Failed tool calls | `3` | `1` | `-66.7%` |
| Peak prompt tokens (1 call) | `9,215` | `1,652` | `-82.1%` |
| Total input tokens | `47,207` | `8,120` | `-82.8%` |
| Total output tokens | `673` | `567` | `-15.8%` |
| Estimated cost (USD, simulated pricing) | `$0.070374` | `$0.000779` | `-98.9%` |

*(Numbers above come from the local capture run in `artifacts/latest_metrics.json`; rerun after configuring `SENTRY_DSN` to compare live Sentry dashboard totals.)*

## Span Hierarchy (Native `sentry-sdk>=3.0.0`)

```text
invoke_agent waterfall-triage-agent      (sentry.op = gen_ai.invoke_agent, is_segment = True)
├── chat primary-pro-sim                 (sentry.op = gen_ai.chat, status = error, error.type = RateLimitError)
│   └── http.client POST ...             (HTTP 429)
├── chat secondary-stream-sim            (sentry.op = gen_ai.chat, status = error, error.type = EmptyStreamError)
│   └── http.client POST ...             (HTTP 200 text/event-stream, 0 payload chunks)
├── chat tertiary-flash-sim              (sentry.op = gen_ai.chat, status = ok, usage tokens + cost)
├── execute_tool search_docs             (sentry.op = gen_ai.execute_tool, status = error, ValidationError)
└── execute_tool search_docs             (sentry.op = gen_ai.execute_tool, status = ok)
```

Every turn shares an opaque conversation ID via `sentry_sdk.ai.set_conversation_id(...)` so Sentry groups multi-turn calls inside **AI Agents -> Conversations**.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) Verify behavior & Sentry 3.x span schema (no DSN required)
.\.venv\Scripts\python.exe -m pytest -v

# 2) Run before/after benchmark and write artifacts/captured_spans.json
.\.venv\Scripts\python.exe run_demo.py --mode both --capture-local

# 3) Send live traces to Sentry (free Developer plan, no card needed)
Copy-Item .env.example .env
# Paste your Python project SENTRY_DSN into .env (never commit .env), then:
.\.venv\Scripts\python.exe run_demo.py --mode both --run-tag live1
```

## Architecture

- [`pricing.py`](pricing.py) — 4-slot ladder specs, context limits, simulated latencies, and per-token pricing.
- [`cooldown.py`](cooldown.py) — Thread-safe per-slot cooldown circuit breaker (`RPM`, `EMPTY_STREAM`, `TIMEOUT`, `ERROR`).
- [`mock_providers.py`](mock_providers.py) — Deterministic OpenAI-compatible FastAPI mock upstream (HTTP `429`, HTTP `200` empty SSE keepalive stream, healthy cheap `3.2k` slot, 20x cost `128k` fallback).
- [`tools.py`](tools.py) — `search_docs`, `read_log_chunk`, `save_incident_summary` with buggy vs fixed Pydantic schema hints and payload truncation.
- [`telemetry.py`](telemetry.py) — Native `sentry-sdk 3.x` helpers (`start_span`, `set_attribute`, `span.status`, `data_collection`, `set_conversation_id`).
- [`waterfall_router.py`](waterfall_router.py) — Waterfall routing loop with `gen_ai.chat` spans and spillover / cooldown telemetry.
- [`agent.py`](agent.py) — Multi-turn triage loop emitting sibling `gen_ai.chat` and `gen_ai.execute_tool` spans under `gen_ai.invoke_agent`.
- [`tests/test_agent.py`](tests/test_agent.py) — Unit & span-schema verification tests.

## License

MIT — Satyam Choudhary (2026)
