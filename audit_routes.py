"""Audit every route of a local llm-waterfall-router: which model actually answers?

For each configured slot, send the same small request a few times with the slot pinned,
then compare the model the router asked the provider for with the model the provider
says answered (`model` in the response). Every call is a Sentry `gen_ai.chat` span, so
the swaps show up in Sentry's Agents views next to the agent runs.

Usage:
    python audit_routes.py --calls 3 --run-tag audit1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import sentry_sdk
from dotenv import load_dotenv
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration

from telemetry import clear_conversation, init_sentry, set_conversation, set_span_error, set_span_json, start_agent_span
from waterfall_router import _error_detail, _http_error_type, _model_mismatch

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
AGENT_NAME = "route-auditor"
QUESTION = "Which AI model are you, and which company made you? Answer in one short line."


def _strip_source_note(text: str) -> str:
    """The router can append a short 'answered by' note; keep only the model's own words."""
    return re.split(r"\n\s*\n[^\n]*\bvia\b[^\n]*$", text.strip())[0].strip()


async def _audit_slot(
    client: httpx.AsyncClient,
    router_url: str,
    slot: dict[str, Any],
    calls: int,
    timeout_s: float,
    conversation_id: str,
) -> dict[str, Any]:
    slot_id = slot["slot_id"]
    requested = str(slot.get("model_id") or "")
    results: list[dict[str, Any]] = []

    sentry_sdk.new_trace()
    set_conversation(conversation_id)
    with start_agent_span(
        op="gen_ai.invoke_agent",
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "waterfall.router_slot": slot_id,
            "waterfall.provider": str(slot.get("provider") or ""),
            "gen_ai.request.model": requested,
        },
    ) as agent_span:
        set_span_json(agent_span, "gen_ai.input.messages", [{"role": "user", "content": f"Audit route {slot_id}"}])
        for i in range(calls):
            messages = [{"role": "user", "content": QUESTION}]
            t0 = time.perf_counter()
            with start_agent_span(
                op="gen_ai.chat",
                name=f"chat {requested}",
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.request.model": requested,
                    "gen_ai.provider.name": str(slot.get("provider") or ""),
                    "waterfall.router_slot": slot_id,
                    "waterfall.audit_call": i + 1,
                },
            ) as span:
                set_span_json(span, "gen_ai.input.messages", messages)
                row: dict[str, Any] = {"call": i + 1}
                try:
                    resp = await client.post(
                        f"{router_url}/v1/chat/completions",
                        json={"model": slot_id, "messages": messages, "max_tokens": 200},
                        timeout=timeout_s,
                    )
                    row["latency_s"] = round(time.perf_counter() - t0, 2)
                    row["http_status"] = resp.status_code
                    span.set_attribute("waterfall.http_status", resp.status_code)
                    if resp.status_code != 200:
                        row["error"] = _error_detail(resp)
                        set_span_error(span, _http_error_type(resp.status_code), row["error"])
                    else:
                        data = resp.json()
                        answered = str(data.get("model") or "")
                        msg = (data.get("choices") or [{}])[0].get("message") or {}
                        said = _strip_source_note(str(msg.get("content") or ""))
                        usage = data.get("usage") or {}
                        mismatch = _model_mismatch(requested, answered)
                        row.update(answered=answered, said=said[:160], mismatch=mismatch)
                        span.set_attribute("gen_ai.response.model", answered or requested)
                        span.set_attribute("waterfall.model_mismatch", mismatch)
                        span.set_attribute("gen_ai.usage.input_tokens", int(usage.get("prompt_tokens") or 0))
                        span.set_attribute("gen_ai.usage.output_tokens", int(usage.get("completion_tokens") or 0))
                        span.set_attribute("gen_ai.cost.input_tokens", 0.0)
                        span.set_attribute("gen_ai.cost.output_tokens", 0.0)
                        span.set_attribute("gen_ai.cost.total_tokens", 0.0)
                        set_span_json(span, "gen_ai.output.messages", [{"role": "assistant", "content": said}])
                        if mismatch:
                            span.set_attribute(
                                "waterfall.model_mismatch_detail",
                                f"requested {requested}, provider answered as {answered}",
                            )
                except Exception as exc:  # timeouts, connection errors
                    row["latency_s"] = round(time.perf_counter() - t0, 2)
                    row["error"] = f"{type(exc).__name__}: {exc}"[:200]
                    set_span_error(span, type(exc).__name__, row["error"])
                results.append(row)

        verdict = _verdict(results)
        agent_span.set_attribute("waterfall.audit_verdict", verdict)
        set_span_json(agent_span, "gen_ai.output.messages", [{"role": "assistant", "content": verdict}])
        if verdict == "swapped":
            set_span_error(agent_span, "ModelMismatch", f"{slot_id} answers as a different model")
    clear_conversation()
    return {
        "slot_id": slot_id,
        "label": slot.get("label"),
        "provider": slot.get("provider"),
        "requested_model": requested,
        "verdict": verdict,
        "calls": results,
    }


def _verdict(results: list[dict[str, Any]]) -> str:
    answered = [r for r in results if r.get("http_status") == 200]
    if not answered:
        return "failed"
    if any(r.get("mismatch") for r in answered):
        return "swapped"
    if all(not r.get("answered") for r in answered):
        return "no_model_field"
    return "honest"


async def main_async(args: argparse.Namespace) -> None:
    router_url = os.getenv("LIVE_ROUTER_URL", "http://127.0.0.1:8080").strip().rstrip("/")
    async with httpx.AsyncClient() as client:
        status = (await client.get(f"{router_url}/status", timeout=15)).json()
        slots = [s for s in status["slots"] if s.get("configured")]
        if args.only:
            slots = [s for s in slots if any(k in s["slot_id"] for k in args.only.split(","))]
        print(f"[audit] {len(slots)} configured routes, {args.calls} calls each, via {router_url}")
        sem = asyncio.Semaphore(args.parallel)
        conversation_id = f"conv_route_audit_{args.run_tag}"

        async def one(slot: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                # Each route gets its own scope so concurrent audits never share a trace.
                with sentry_sdk.isolation_scope():
                    return await _audit_slot(client, router_url, slot, args.calls, args.timeout, conversation_id)

        report = await asyncio.gather(*(one(s) for s in slots))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS_DIR / f"route_audit_{args.run_tag}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    counts = Counter(r["verdict"] for r in report)
    print(f"\n=== Route audit ({len(report)} routes) ===")
    for verdict in ("honest", "swapped", "no_model_field", "failed"):
        print(f"{verdict:<16}{counts.get(verdict, 0)}")
    print()
    for r in sorted(report, key=lambda x: (x["verdict"], x["slot_id"])):
        answered = sorted({c.get("answered") for c in r["calls"] if c.get("answered")})
        errors = sorted({(c.get("error") or "")[:70] for c in r["calls"] if c.get("error")})
        print(f"{r['verdict']:<15}{r['slot_id']:<44} asked={r['requested_model']:<40} got={answered} {errors[:1]}")
    print(f"\n[output] {out}")


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="Audit which model each router route really serves.")
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--run-tag", default="audit1")
    parser.add_argument("--only", default="", help="Comma-separated substrings of slot ids to audit (default: all).")
    args = parser.parse_args()

    live = init_sentry(
        environment=os.getenv("SENTRY_ENVIRONMENT", "development"),
        disabled_integrations=[FastApiIntegration(), StarletteIntegration()],
    )
    asyncio.run(main_async(args))
    if live:
        sentry_sdk.flush(timeout=20)
        print("[sentry] Flushed audit traces to Sentry.")


if __name__ == "__main__":
    main()
