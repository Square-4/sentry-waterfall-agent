# 60–90 Second Demo Video Script (`#sentrychallenge`)

Record your screen at 1080p (no webcam needed; clear voiceover or captions work great).

1. **0:00–0:12 — The Hook (Terminal / Diagram)**
   - Show the 4-slot waterfall ladder in `README.md`.
   - Say: *"When you put an AI agent behind a waterfall LLM router, uptime stays green even when things silently break — as long as fallback slot 4 returns HTTP 200. I instrumented a 4-turn incident triage agent with native Sentry SDK 3.1.0 Agent Tracing to catch what hides underneath."*

2. **0:12–0:32 — Run the Demo (`Buggy` vs `Fixed`)**
   - Run `.\.venv\Scripts\python.exe run_demo.py --mode both --run-tag demo` in PowerShell.
   - Highlight the printed table: latency drops `6.96s -> 2.11s` (`-69.7%`), failed tool calls `3 -> 1`, peak prompt `9,215 -> 1,652` tokens (`-82.1%`), and cost `$0.070 -> $0.0008` (`-98.9%`).

3. **0:32–0:58 — Inside Sentry (`Buggy` Trace)**
   - Open **AI Agents -> Conversations -> `conv_waterfall_buggy_...`**.
   - Click Turn 1: point at the red `chat primary-pro-sim` (`429`), the red `chat secondary-stream-sim` (**HTTP 200** yet `EmptyStreamError`!), and the **3 consecutive red `execute_tool search_docs`** spans (`ValidationError`).
   - Click Turn 3: point at `waterfall.skipped_context_slots = ["slot-1-primary-pro", "slot-2-secondary-stream", "slot-3-tertiary-cheap"]` and `chat fallback-heavy-128k-sim` (`9,215` prompt tokens, 20x cost).

4. **0:58–1:18 — Inside Sentry (`Fixed` Trace)**
   - Open **AI Agents -> Conversations -> `conv_waterfall_fixed_...`**.
   - Show Turn 1 tripping cooldown once + `search_docs` recovering on attempt 2 via Pydantic schema hints.
   - Show Turn 3 skipping slots 1 & 2 in `0ms` and winning cleanly on `tertiary-flash-sim` (`1,652` tokens max, `0` spillovers).

5. **1:18–1:25 — Wrap**
   - Flash the GitHub repo URL + `pytest -v` (`2 passed`).
