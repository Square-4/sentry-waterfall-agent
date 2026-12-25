# sentry-waterfall-agent

I asked my LLM router for Kimi K3.1 Pro. Nemotron 3 Ultra answered, with `200 OK`, and my log said Kimi. Sentry Agent Tracing showed the swap: `gen_ai.request.model` and `gen_ai.response.model` didn't match on 43 of 44 answers.

This repo has:

- **[`sentry_model_swap.py`](sentry_model_swap.py)**: one file that flags swapped models in your own Sentry traces ([how to use it](#catch-swaps-in-your-own-agent))
- **[A demo page](https://square-4.github.io/sentry-waterfall-agent/)**: paste a provider's response and see if you got the model you asked for
- **[A Sentry blind spot](#where-it-cant-help-swaps-sentry-itself-doesnt-see)**: with streaming, two popular libraries make Sentry show the wrong model, with a script that reproduces it and a patch
- **The traced agent and route auditor** behind the numbers

Built for the DEV.to Sentry Agent Tracing Challenge (`#sentrychallenge`).

## Catch swaps in your own agent

`sentry_model_swap.py` is one file with no dependencies. Sentry records `gen_ai.request.model` and `gen_ai.response.model` but does not compare them ([filed as getsentry/sentry-python#8612](https://github.com/getsentry/sentry-python/issues/8612)); this hook does, on any span that has both. It needs `sentry-sdk` 3.x:

```python
import sentry_sdk
from sentry_model_swap import model_swap_guard

sentry_sdk.init(dsn="...", traces_sample_rate=1.0, before_send_span=model_swap_guard())
```

Swapped spans get `model_swap.detected` and `model_swap.detail` (`"asked -> answered"`). Search or alert on `has:model_swap.detail`. Answers nobody named get `model_swap.unverified`. Dated or numbered versions of the same model are not flagged. Use `model_swap_guard(same=[("my-alias", "gpt-5.5")])` for your own aliases and `then=` to keep an existing `before_send_span` hook.

### Where it can't help: swaps Sentry itself doesn't see

The hook compares the two names Sentry recorded, so it is only as good as those names. `check_integrations.py` points nine AI libraries at a local server that always answers as a different model, and reads back what Sentry recorded. It needs no API keys. A missing name does not stay missing: Sentry's server [fills it in with the requested one](https://github.com/getsentry/relay/blob/2fade7c98223a2dfd1b3fee6d0a173f917a59fa3/relay-event-normalization/src/eap/ai.rs#L59-L71), so in Sentry it looks like a match ([first seen by zkasuran](https://dev.to/zkasuran/sentrys-trace-said-gemini-flash-latest-google-served-gemini-36-flash-2j7a) with Gemini streaming). The hook marks those spans `model_swap.unverified` before they are sent. Results with `sentry-sdk` 3.1.0 on 23 Dec 2026 (`results/integration_check.json`):

| Library | Normal call | Streaming call |
|---|---|---|
| openai, anthropic, langchain, pydantic-ai | real model | real model |
| huggingface_hub (with `base_url`) | real model, but the server's URL as the requested one | same |
| **openai-agents** (Chat Completions) | real model | **shows the requested model as the one that answered** |
| **litellm** | real model | **shows the requested model** (LiteLLM's own stream chunks already carry that name) |
| google-genai | real model | answering model missing, so Sentry shows the requested one ([#5812](https://github.com/getsentry/sentry-python/issues/5812)) |
| mistralai | answering model missing, so Sentry shows the requested one ([#7999](https://github.com/getsentry/sentry-python/issues/7999)) | no span for `chat.stream` |

`check_live_streaming.py` repeats the openai-agents case against a real provider and also saves the name from the raw HTTP response. Asking InferAll for Kimi K3.1 Pro, Nemotron answered every time; Sentry recorded Nemotron for the normal call and Kimi for the streaming one (`results/live_streaming_check.json`). The Agents SDK builds its final streamed response from the requested name, and the integration copies it. The real name is only in the chunks. `patches/sentry-openai-agents-streaming.diff` reads it from there. Sentry's bot drafted a similar fix in October ([#7810](https://github.com/getsentry/sentry-python/pull/7810)), which was closed without being merged. Filed as [#8613](https://github.com/getsentry/sentry-python/issues/8613).

![Sentry says Kimi answered, the response says Nemotron](docs/screenshots/12-streaming-blind-spot.png)

## Route audit: which model does each route really serve?

```powershell
.\.venv\Scripts\python.exe audit_routes.py --calls 3 --run-tag audit1
```

That audits my router. To audit any other OpenAI-compatible provider or gateway, give it the address, the models, and the name of the environment variable that holds your key:

```powershell
.\.venv\Scripts\python.exe audit_routes.py --base-url https://api.example.com/v1 --api-key-env MY_KEY --models model-a,model-b --run-tag check1
```

`--header "Name: value"` adds request headers and `--variant` labels the run on every span, so two settings can be compared in Sentry.

In router mode, `audit_routes.py` reads the router's `/status`, pins each configured route and asks "Which AI model are you?" a few times. Every call is a `gen_ai.chat` span with `gen_ai.request.model` (what the router asked for) and `gen_ai.response.model` (what the provider says answered); each route is one `invoke_agent route-auditor` trace, all in one Sentry conversation. In Explore → Traces, search spans for `gen_ai.response.model:*nemotron*` to see every swap.

Result on 22 Dec 2026 (`results/route_audit_audit1.json`): 45 routes, 135 calls, 45 answers. 9 routes served the model they asked for, 8 served a different one (every InferAll route that answered, all as `nvidia/nemotron-3-ultra-550b-a55b`, 23 of 23 answers), and 28 never answered (`503` busy or no provider, `404` not free right now, timeouts, a retired model, daily caps).

### What the swap was hiding

The five swapped models were then requested from InferAll directly, with its default routing and with `X-Inferall-Routing: exact` (`results/route_audit_inferall_auto1.json`, `results/route_audit_inferall_exact1.json`). Default: 5 of 5 answered as Nemotron. Exact: GLM-5.3 returned `410` (end of life 2026-10-28), Mistral Large 4 returned `410` (end of life 2026-12-15), Kimi K3.1 Pro and MiniMax M3.1 Flash gave no answer within 60 s (3 of 3 each). GLM-5.3 Flash gave no answer within 45 s (3 of 3) in a retest the next morning (`results/route_audit_inferall_exact2.json`), because the first try hit the account's daily free limit. That limit also cut short some GLM-5.3 and Mistral calls.

### Is swapping common? (8 more free providers)

To test whether InferAll was just doing what every free provider does, I ran the same check directly against 86 free models on 8 other providers on 23 Dec 2026 (`results/route_audit_wide.json`): 258 calls, 136 answers. 60 returned the requested model (including dated pins and `-latest` choices), 25 gave no answer, and 1 changed its name: NVIDIA NIM's `nvidia/nemotron-3.5-super-vl-120b-a12b` answered as `private/nvidia/nemotron-3.5-super-120b-a12b`. That could be an alias; image requests, which would settle it, all returned `503`. 21 of the 60 rest on a single answer, because my test ran into OVHcloud's and AMD's rate limits (a slower OVHcloud retest hit the same limit). Models marked `retested` in the file were asked again one at a time, because the first run went over the provider's rate limit. The OVHcloud retest (`results/route_audit_ovh_retest.json`) hit the limit on 18 of 19 models even at one call every 31 seconds, so the first run's OVHcloud answers stand.

## Live mode: real free models

`--live` runs the same agent and tools against real free-tier models through my own private `llm-waterfall-router` (not published) running on `127.0.0.1:8080`. Each slot pins one route of that router, so real upstream failures (timeouts, `410 Gone`, rate limits) reach the trace untouched.

```powershell
.\.venv\Scripts\python.exe run_demo.py --live --mode both --run-tag live1
```

The live ladder is `LIVE_LADDER` in `pricing.py`: Kimi K3.1 Pro on NVIDIA NIM, Kimi K3.1 Pro on InferAll, DeepSeek V4.1 Flash on Zro, and Mistral Large 4 on NVIDIA NIM. Results depend on what the providers do that day. You need a router that accepts these slot ids, so this mode is mainly here to show how the live traces were made.

What the live traces showed that the mock never could: the InferAll "Kimi K3.1 Pro" route answers as `nvidia/nemotron-3-ultra-550b-a55b` every time. The router logs it as Kimi; only `gen_ai.response.model` on the chat span shows the swap. Live mode flags this as `waterfall.model_mismatch`, and the fixed router puts that slot on a one-hour cooldown.

To be told about swaps, create a Sentry metric monitor on spans with the filter `has:waterfall.model_mismatch_detail`, counted per hour, threshold above 0. A dashboard table of `gen_ai.request.model`, `gen_ai.response.model` and `count(spans)` with the same filter shows who really answered:

![Dashboard of requested model vs model that answered](docs/screenshots/10-model-swap-dashboard.png)

InferAll documents this: its default `auto` routing may answer a busy free model with another free model and names the real one in the response's `model` field (`X-Inferall-Routing: exact` turns it off). The provider is honest; my router just never read that field.

Set `LIVE_INFERALL_SLOT` to pick which InferAll key the live ladder uses (each account gets 25 free calls a day). Each finished run is kept in `results/live_run_<n>.json`; `python summarize_runs.py` prints medians and ranges across them. Five runs of each version on 22 and 23 Dec 2026, median (min-max):

| | Buggy (n=5) | Fixed (n=5) |
|---|---:|---:|
| Total time (s) | 238.4 (142.7-282.7) | 61.9 (43.8-68.6) |
| Failed model calls | 9 (8-10) | 1 (1-2) |
| Waiting on timeouts (s) | 160.1 (60.1-200.2) | 20.0 (0.0-20.0) |
| Answers from a swapped model | 9 (8-9) | 1 (1-1) |
| Input tokens | 119,216 (114,704-119,730) | 36,040 (23,757-46,769) |
| Output tokens | 2,124 (1,828-2,190) | 4,865 (3,822-5,498) |

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# tests (no DSN needed)
.\.venv\Scripts\python.exe -m pytest -v

# local before/after run
.\.venv\Scripts\python.exe run_demo.py --mode both --capture-local

# live traces to Sentry
Copy-Item .env.example .env
# add SENTRY_DSN to .env
.\.venv\Scripts\python.exe run_demo.py --mode both --run-tag live1
```

## The mock lab: three quiet failures, no API keys

The agent is a 4-turn incident triage agent behind a 4-slot fallback router. The routing patterns come from my own older `llm-waterfall-router`, rebuilt here with local mock providers and made-up prices.

Normal uptime checks stay green because slot 4 eventually returns `200 OK`. Once you look at the actual traces, three things break silently underneath:

1. **Retry storms on 429 and empty SSE streams:** If a slot doesn't go into cooldown after a `429` or an `HTTP 200` stream that ends with zero chunks (`EmptyStreamError`), every turn keeps hitting the dead slots first.
2. **Tool retry loops:** Returning a vague error on bad JSON args (`top_k: "all"`) makes the model guess over and over instead of fixing the call in one retry from Pydantic field hints.
3. **20x cost spillover:** Dumping raw logs and runbooks pushes prompts past 94% of the cheaper slots (`3200`, `4096`, `8192`), skipping slots 1-3 and hitting the expensive fallback (`$1.50/1M` in, `$6.00/1M` out) without throwing an error.

### Mock run numbers (buggy vs fixed)

From `python run_demo.py --mode both --capture-local` (4-turn scripted triage run, mocked latencies/prices in `pricing.py`, zero API spend):

| Metric | Buggy | Fixed | Delta |
| --- | ---: | ---: | ---: |
| Total latency (s) | 6.963 | 2.113 | -69.7% |
| Chat attempts | 20 | 10 | -50.0% |
| HTTP 429s | 6 | 1 | -83.3% |
| Empty SSE (HTTP 200) | 4 | 1 | -75.0% |
| Skipped by cooldown | 0 | 14 | circuit breaker |
| Skipped by 94% limit | 16 | 0 | spillover guard |
| Tool calls | 6 | 4 | -33.3% |
| Failed tool calls | 3 | 1 | -66.7% |
| Peak prompt tokens | 9,215 | 1,652 | -82.1% |
| Total input tokens | 47,207 | 8,120 | -82.8% |
| Total output tokens | 673 | 567 | -15.8% |
| Est. cost (mock prices) | $0.070374 | $0.000779 | -98.9% |

Numbers are from `artifacts/latest_metrics.json`. Set `SENTRY_DSN` and rerun if you want to compare in your own Sentry project.

## Files

- `sentry_model_swap.py`: the drop-in swap detector
- `demo/`: the template and build script for the demo page (`docs/index.html`)
- `pricing.py`: mock slot ladder (context caps, latencies, prices) and the live ladder
- `cooldown.py`: thread-safe per-slot cooldown state
- `mock_providers.py`: local FastAPI mock server (`429`, empty SSE `200`, healthy `3.2k` slot, expensive `128k` fallback)
- `tools.py`: `search_docs`, `read_log_chunk`, `save_incident_summary` (buggy vs fixed validation and truncation)
- `telemetry.py`: `sentry-sdk 3.x` helpers (`start_span`, `set_attribute`, `span.status`, `set_conversation_id`)
- `waterfall_router.py`: routing loop and spillover/cooldown spans
- `agent.py`: multi-turn triage loop
- `check_integrations.py`: which Sentry AI integrations record the model that really answered
- `check_live_streaming.py`: the same question against a real provider, using the OpenAI Agents SDK
- `patches/`: a small local fix for the openai-agents streaming case
- `audit_routes.py`: route auditor (requested vs answered model, for my router or any OpenAI-compatible API)
- `summarize_runs.py`: medians and ranges across the saved live runs
- `results/`: saved live run metrics and the route audit
- `tests/test_agent.py`: unit and span checks
- `tests/test_no_router.py`: the live commands explain themselves when no router is running
- `tests/test_live_router.py`: live-mode logic (model swap, all slots failing, audit verdicts) against a fake upstream
- `tests/test_model_swap.py`, `tests/test_demo_page.py`: the swap rules, also run through Sentry's own OpenAI integration and against the demo page

## License

MIT. Satyam Choudhary (2026)
