---
title: My LLM router said "200 OK" while quietly burning 90x the money. Sentry Agent Tracing showed me why.
published: false
tags: devchallenge, sentrychallenge, ai, python
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

<!-- BEFORE PUBLISHING: read this whole post out loud once and change any sentence that doesn't sound like you. Replace every [BRACKET] and every image path. -->

## What I Built

I run my own **waterfall LLM router**: an ordered list of model "slots". If slot 1 fails, the request falls to slot 2, then 3, then 4. It's a cheap way to stay up on free and low-cost model tiers.

The problem with a waterfall is that **it always looks healthy from the outside.** As long as *some* slot eventually answers, you get `200 OK`. Meanwhile, underneath:

- a provider is rate-limiting you (`429`) and you keep hammering it anyway,
- another provider returns `200` with an SSE stream that **sends nothing and closes**,
- your prompt got too big for the cheap model, so every call silently lands on the expensive one.

None of that shows up in uptime checks. So I built a small **incident-triage agent** that sits on top of this kind of router, traced it with **Sentry Agent Tracing**, and used the traces to find and fix three bugs.

**The setup, honestly:**

- **Agent:** a 4-turn incident-triage agent with 3 tools (`search_docs`, `read_log_chunk`, `save_incident_summary`).
- **Harness:** plain Python + `httpx`, OpenAI-compatible chat API, no agent framework.
- **Models:** to make the bugs reproducible for anyone (and not burn my free-tier keys), the 4 providers are **local mock servers** that copy real failure behaviour I've hit:

| Slot | Mock model | Context | Behaviour | Price per 1M (in/out) |
|---|---|---|---|---|
| 1 | `primary-pro-sim` | 8,192 | always `429`, `Retry-After: 60` | $0.40 / $1.60 |
| 2 | `secondary-stream-sim` | 4,096 | `200` + empty SSE stream | $0.25 / $1.25 |
| 3 | `tertiary-flash-sim` | 3,200 | healthy, cheap, small window | $0.075 / $0.30 |
| 4 | `fallback-heavy-128k-sim` | 128,000 | healthy, **20x** slot 3's input price | $1.50 / $6.00 |

The failures and prices are simulated. **The traces are real**: every span below was sent by the Sentry Python SDK and screenshotted from my Sentry project.

## Demo

[INSERT VIDEO LINK: 60–90s screen recording of `python run_demo.py --mode both` and then the two traces in Sentry]

Run it yourself (no API keys needed; a free Sentry DSN is optional):

```bash
git clone https://github.com/Square-4/sentry-waterfall-agent
cd sentry-waterfall-agent
python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # paste your SENTRY_DSN (optional)
python run_demo.py --mode both
```

## Code

https://github.com/Square-4/sentry-waterfall-agent

## How I Traced My Agent with Sentry

I used `sentry-sdk` **3.1.0** with GenAI input/output capture turned on:

```python
sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
)
```

My harness has no framework integration, so I created the spans by hand, following Sentry's AI agent span conventions:

- **One trace per agent turn.** Each turn opens an `invoke_agent waterfall-triage-agent` span (`gen_ai.invoke_agent`).
- **One `gen_ai.chat` span per router attempt,** including the failed ones. This was the key decision: if I only traced the *winning* call, the waste would be invisible. Each chat span has the model, token usage, cost, and custom attributes like `waterfall.slot_id` and `waterfall.context_spillover`.
- **One `gen_ai.execute_tool` span per tool call**, with the arguments and result. Bad calls are marked as errors, so they show up red.
- **Conversations:** `sentry_sdk.ai.set_conversation_id(...)` ties the 4 turns of a run together, so each run is one conversation in Sentry.

Two problems I hit while wiring it up, in case they save someone time:

1. **All my runs collapsed into one giant trace.** In a long-running process the SDK reuses one trace ID until told otherwise. Calling `sentry_sdk.new_trace()` before each turn fixed it.
2. **Cost showed as "—".** Sentry prices calls from model names it knows, and my mock model names aren't real. Setting `gen_ai.cost.input_tokens`, `gen_ai.cost.output_tokens` and `gen_ai.cost.total_tokens` on each chat span made the cost columns and charts work.

Where things show up in Sentry: **Dashboards → AI Agents Overview** for the charts, **Explore → Agents** for the traces table and the **Conversations** tab, and each trace's **Agent Activity** tab for the step-by-step timeline.

## What the Traces Showed

I ran the same 4-turn conversation twice: once with the router's bugs (**buggy**) and once with the fixes (**fixed**).

### 1. How the agent performs

This is the Conversations tab in Sentry, one row per run:

| | Buggy | Fixed |
|---|---:|---:|
| Duration | 6.0s | 2.0s |
| LLM calls | 20 | 10 |
| Errors | 13 | 3 |
| Cost | **$0.0704** | **< $0.01** |

The demo's own totals agree with Sentry:

| Metric | Buggy | Fixed | Change |
|---|---:|---:|---:|
| Total latency | ~6.8s | ~1.9s | −72% |
| HTTP 429 failures | 6 | 1 | −83% |
| Empty SSE streams (HTTP 200) | 4 | 1 | −75% |
| Failed tool calls | 3 | 1 | −67% |
| Input tokens | 47,207 | 8,120 | −83% |
| Biggest single prompt | 9,215 tokens | 1,652 tokens | −82% |
| Calls that landed on the expensive slot | 6 of 10 | 0 of 8 | |
| Cost (simulated prices) | $0.0704 | $0.00078 | **−98.9% (~90x cheaper)** |

*(Latency changes by a few percent between runs; the token and cost numbers are identical every run.)*

### 2. What went wrong

**Bug 1: retrying providers that were clearly down.**
Opening the first buggy turn in Sentry, the Agent Activity timeline shows the same pattern over and over: `primary-pro-sim` fails with a **RateLimitError (HTTP 429, Retry-After 60s)**, then `secondary-stream-sim` fails, then `tertiary-flash-sim` finally answers. Then the next call does **the exact same thing again**. The router never remembered that a slot was down. One turn took **4.95s across 33 spans with 12 errors.**

The `secondary-stream-sim` failure is the nasty one. The HTTP status is `200`. Only the span, which records that the stream closed with zero content, shows it actually failed.

**Bug 2: a tool-call loop.**
The model called `search_docs` with `top_k: "all"` instead of a number. My tool returned a generic "invalid input", so the model kept guessing. The timeline shows **three red `search_docs` spans in a row**, each with slightly different arguments, before it got it right.

**Bug 3: a silent 20x cost spillover.**
This was the most expensive bug, and nothing else would have caught it. My tools returned **full runbooks and raw log dumps** into the prompt. By turns 3 and 4, prompts were **9,215 tokens**, over the cheap slot's limit. The router correctly skipped slots that couldn't fit the prompt, and every call fell through to `fallback-heavy-128k-sim`, the **20x more expensive** model. No errors. No alerts. Just `200 OK`.

In Sentry, the bottom of the buggy timeline shows `fallback-heavy-128k-sim` taking a **4.5K-token** call, and the model breakdown on **Explore → Agents** puts **$0.0701** of the cost on the expensive model and just **$0.001** on the cheap one.

### 3. How I fixed it

1. **Cooldowns (a circuit breaker).** A `429` *or* an empty stream now puts that slot on a cooldown (using `Retry-After`, or 5 minutes for empty streams). Later calls skip it instantly. In the fixed trace, `primary-pro-sim` and `secondary-stream-sim` each fail **once**, and every later call goes straight to `tertiary-flash-sim`.
2. **Useful tool errors.** Bad arguments now return the exact field and what's wrong (`top_k: Input should be a valid integer`), using Pydantic. The model fixes it on the next try: **1 red `search_docs` span instead of 3.**
3. **Smaller tool outputs.** `search_docs` now returns only id, title and summary, and `read_log_chunk` returns only `WARN`/`ERROR` lines. The biggest prompt dropped from **9,215 to 1,652 tokens**, so **8 of 8** calls stayed on the cheap model.

The fixed first turn: **1.30s, 13 spans, 3 errors** (the two one-time slot failures plus one tool error), down from 4.95s, 33 spans and 12 errors.

## Traces and Screenshots

<!-- Images load straight from the GitHub repo; no upload needed. -->

**Buggy turn: the retry storm.** The same three slots tried again and again, with the 429 shown on the selected span:

![Buggy turn timeline in Sentry Agent Activity](https://raw.githubusercontent.com/Square-4/sentry-waterfall-agent/main/docs/screenshots/03-buggy-turn1-top.png)

**Buggy turn, further down: the tool-call loop and the spillover** onto the expensive 128k model:

![Buggy turn spilling onto fallback-heavy-128k-sim](https://raw.githubusercontent.com/Square-4/sentry-waterfall-agent/main/docs/screenshots/04-buggy-turn1-spillover.png)

**Fixed turn: each broken slot fails once, then gets skipped:**

![Fixed turn timeline in Sentry Agent Activity](https://raw.githubusercontent.com/Square-4/sentry-waterfall-agent/main/docs/screenshots/05-fixed-turn1.png)

**All 8 turns side by side.** Buggy turns (bottom) cost $0.01–0.03 each and use up to 18K tokens. Fixed turns (top) stay under $0.01 and 1–3K tokens:

![Traces table in Sentry](https://raw.githubusercontent.com/Square-4/sentry-waterfall-agent/main/docs/screenshots/02-traces-table.png)

**AI Agents dashboard:** runs, cost, duration, LLM calls by model, tokens and tool calls:

![AI Agents Overview dashboard](https://raw.githubusercontent.com/Square-4/sentry-waterfall-agent/main/docs/screenshots/01-agents-dashboard.png)

[ADD: screenshot of Explore → Agents → Conversations showing the buggy and fixed conversations]

## Bonus

**Conversations:** each run is one conversation (`conv_waterfall_buggy_live2` and `conv_waterfall_fixed_live2`). Opening the buggy one gives a single readable transcript of the whole incident: the user's question, the red `search_docs` failures, the final answer, and the totals (**20 LLM calls, 47K tokens, $0.0704, 13 errors**) at the top. Comparing the two conversations was the fastest way to explain the bug to someone else.

**Broken tool calls:** the three red `search_docs` spans in a row, each with different wrong arguments, were the clearest sign the agent was guessing. That's what led to the validation-error fix.

**Wasted tokens:** the model breakdown showed **$0.0701** spent on the most expensive model and **$0.001** on the cheap one. Nothing was failing, so nothing would have alerted. That was the biggest saving: about **90x cheaper** after trimming tool outputs.

**What I'd do next:** point the same tracing at my real router with real free-tier models, and set a Sentry alert on cost per conversation, so a spillover pages me instead of showing up on a bill.

---

*AI use: I used AI coding assistants to help scaffold the code and draft this post. I ran everything myself and checked the traces and numbers in my own Sentry project.*
