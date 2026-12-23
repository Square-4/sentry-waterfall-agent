"""Run the instrumented waterfall triage agent in buggy vs. fixed mode."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import sentry_sdk
from dotenv import load_dotenv
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration

from agent import AGENT_NAME, RunMetrics, run_triage_conversation
from cooldown import CooldownManager
from mock_providers import create_mock_provider_app
from pricing import LIVE_LADDER
from telemetry import init_sentry
from waterfall_router import WaterfallRouter

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


async def run_scenario(
    *,
    mode: str,
    conversation_id: str,
) -> RunMetrics:
    app = create_mock_provider_app()
    transport = httpx.ASGITransport(app=app)
    cooldowns = CooldownManager(state_path=None)
    fixed_mode = mode == "fixed"

    async with httpx.AsyncClient(transport=transport, base_url="http://mock-upstream.local") as client:
        router = WaterfallRouter(
            http_client=client,
            cooldowns=cooldowns,
            use_cooldowns=fixed_mode,
            cooldown_on_empty_stream=fixed_mode,
            fixed_hint_aware=fixed_mode,
            agent_name=AGENT_NAME,
        )
        return await run_triage_conversation(
            router=router,
            mode=mode,
            conversation_id=conversation_id,
            fixed_mode=fixed_mode,
        )


async def run_live_scenario(
    *,
    mode: str,
    conversation_id: str,
    router_url: str,
) -> RunMetrics:
    """Same agent and tools, but every slot is a real free-tier model behind my local router."""
    cooldowns = CooldownManager(state_path=None)
    fixed_mode = mode == "fixed"

    async with httpx.AsyncClient() as client:
        router = WaterfallRouter(
            http_client=client,
            cooldowns=cooldowns,
            ladder=LIVE_LADDER,
            base_url=router_url,
            use_cooldowns=fixed_mode,
            cooldown_on_empty_stream=fixed_mode,
            fixed_hint_aware=fixed_mode,
            agent_name=AGENT_NAME,
            timeout_s=20.0,
            live=True,
        )
        return await run_triage_conversation(
            router=router,
            mode=f"live-{mode}",
            conversation_id=conversation_id,
            fixed_mode=fixed_mode,
        )


def _pct_delta(before: float, after: float) -> str:
    if before == 0:
        return "n/a"
    pct = ((after - before) / before) * 100.0
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.1f}%"


def print_comparison(buggy: RunMetrics, fixed: RunMetrics) -> None:
    rows = [
        ("Total latency (s)", f"{buggy.total_latency_s:.3f}", f"{fixed.total_latency_s:.3f}", _pct_delta(buggy.total_latency_s, fixed.total_latency_s)),
        ("Total chat attempts", str(buggy.chat_attempts_total), str(fixed.chat_attempts_total), _pct_delta(buggy.chat_attempts_total, fixed.chat_attempts_total)),
        ("HTTP 429 failures", str(buggy.chat_failures_429), str(fixed.chat_failures_429), _pct_delta(buggy.chat_failures_429, fixed.chat_failures_429)),
        ("Empty SSE stream (HTTP 200)", str(buggy.chat_failures_empty_stream), str(fixed.chat_failures_empty_stream), _pct_delta(buggy.chat_failures_empty_stream, fixed.chat_failures_empty_stream)),
        ("Other failures (timeout, 4xx/5xx)", str(buggy.chat_failures_other), str(fixed.chat_failures_other), _pct_delta(buggy.chat_failures_other, fixed.chat_failures_other)),
        ("Answered by a different model", str(buggy.model_mismatches), str(fixed.model_mismatches), "model swap"),
        ("Turns where every slot failed", str(buggy.turns_failed), str(fixed.turns_failed), ""),
        ("Skipped via cooldown (0ms)", str(buggy.skipped_cooldown), str(fixed.skipped_cooldown), "circuit breaker"),
        ("Skipped via 94% context limit", str(buggy.skipped_context), str(fixed.skipped_context), "spillover guard"),
        ("Tool calls total", str(buggy.tool_calls_total), str(fixed.tool_calls_total), _pct_delta(buggy.tool_calls_total, fixed.tool_calls_total)),
        ("Failed tool calls", str(buggy.tool_calls_failed), str(fixed.tool_calls_failed), _pct_delta(buggy.tool_calls_failed, fixed.tool_calls_failed)),
        ("Peak prompt tokens (1 call)", str(buggy.peak_prompt_tokens), str(fixed.peak_prompt_tokens), _pct_delta(buggy.peak_prompt_tokens, fixed.peak_prompt_tokens)),
        ("Total input tokens", str(buggy.input_tokens_total), str(fixed.input_tokens_total), _pct_delta(buggy.input_tokens_total, fixed.input_tokens_total)),
        ("Total output tokens", str(buggy.output_tokens_total), str(fixed.output_tokens_total), _pct_delta(buggy.output_tokens_total, fixed.output_tokens_total)),
        ("Estimated cost (USD)", f"${buggy.estimated_cost_usd:.6f}", f"${fixed.estimated_cost_usd:.6f}", _pct_delta(buggy.estimated_cost_usd, fixed.estimated_cost_usd)),
    ]
    print("\n=== Waterfall Triage Agent: Buggy vs Fixed ===")
    print(f"{'Metric':<32} {'Buggy':>14} {'Fixed':>14} {'Delta':>16}")
    print("-" * 78)
    for label, b_val, f_val, delta in rows:
        print(f"{label:<32} {b_val:>14} {f_val:>14} {delta:>16}")
    print(f"\nBuggy winning slots: {buggy.winning_slots}")
    print(f"Fixed winning slots: {fixed.winning_slots}")


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="Run Sentry-instrumented waterfall agent demo.")
    parser.add_argument("--mode", choices=("buggy", "fixed", "both"), default="both")
    parser.add_argument("--capture-local", action="store_true", help="Write captured Sentry transactions to artifacts/captured_spans.json")
    parser.add_argument("--run-tag", default="20261220", help="Suffix for conversation IDs to distinguish demo runs in Sentry.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use real free-tier models through a local llm-waterfall-router instead of the mock providers.",
    )
    args = parser.parse_args()

    captured_spans: list[dict[str, Any]] = []
    router_url = os.getenv("LIVE_ROUTER_URL", "http://127.0.0.1:8080").strip().rstrip("/")
    if args.live:
        try:
            httpx.get(router_url, timeout=15)
        except httpx.HTTPError as exc:
            raise SystemExit(
                f"--live needs a router at {router_url} ({type(exc).__name__}). "
                "Set LIVE_ROUTER_URL, or leave out --live to use the mock providers."
            ) from None
        print(f"[live] Real models through {router_url} (slots: {', '.join(s.model_id for s in LIVE_LADDER)})")
    dsn = os.getenv("SENTRY_DSN", "").strip()
    env_name = os.getenv("SENTRY_ENVIRONMENT", "development").strip() or "development"
    sample_rate = float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "1.0"))
    local_only_capture = args.capture_local and not dsn

    def _capture_span(span: dict[str, Any], _hint: Any) -> dict[str, Any] | None:
        if args.capture_local:
            captured_spans.append(span)
        return None if local_only_capture else span

    live_sentry = init_sentry(
        dsn=dsn if dsn else ("https://public@example.invalid/1" if local_only_capture else None),
        environment=env_name,
        traces_sample_rate=sample_rate,
        before_send_span=_capture_span if args.capture_local else None,
        # Avoid 30 orphan mock-server root traces from the in-process FastAPI test app
        # while keeping HttpxIntegration so nested http.client spans stay inside gen_ai.chat.
        disabled_integrations=[FastApiIntegration(), StarletteIntegration()],
    )
    if dsn:
        print(f"[sentry] Live DSN configured (environment={env_name}, traces_sample_rate={sample_rate})")
    elif local_only_capture:
        print("[sentry] Local capture mode (no network sends; writing serialized Sentry 3.x spans locally).")
    else:
        print("[sentry] No SENTRY_DSN set, running in simulation mode.")

    async def _run() -> dict[str, RunMetrics]:
        results: dict[str, RunMetrics] = {}
        for mode_name in ("buggy", "fixed"):
            if args.mode not in (mode_name, "both"):
                continue
            if args.live:
                results[mode_name] = await run_live_scenario(
                    mode=mode_name,
                    conversation_id=f"conv_live_{mode_name}_{args.run_tag}",
                    router_url=router_url,
                )
            else:
                results[mode_name] = await run_scenario(
                    mode=mode_name,
                    conversation_id=f"conv_waterfall_{mode_name}_{args.run_tag}",
                )
        return results

    results = asyncio.run(_run())
    if live_sentry:
        sentry_sdk.flush(timeout=15)
        if dsn:
            print("[sentry] Flushed traces to Sentry.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_payload = {k: asdict(v) for k, v in results.items()}
    metrics_path = ARTIFACTS_DIR / ("latest_live_metrics.json" if args.live else "latest_metrics.json")
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[output] Wrote metrics to {metrics_path}")

    if args.capture_local:
        spans_path = ARTIFACTS_DIR / "captured_spans.json"
        spans_path.write_text(json.dumps(captured_spans, indent=2, default=str), encoding="utf-8")
        print(f"[output] Wrote {len(captured_spans)} captured spans to {spans_path}")

    if "buggy" in results and "fixed" in results:
        print_comparison(results["buggy"], results["fixed"])
    else:
        for mode_name, metrics in results.items():
            print(f"\n=== {mode_name.upper()} ===")
            print(json.dumps({k: v for k, v in asdict(metrics).items() if k != "attempts_log"}, indent=2))


if __name__ == "__main__":
    main()
