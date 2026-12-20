"""Deterministic local OpenAI-compatible mock upstream provider for zero-cost testing.

Simulates real waterfall failure modes:
- slot-1-primary-pro: HTTP 429 RPM rate limit with Retry-After: 60
- slot-2-secondary-stream: HTTP 200 SSE stream emitting keepalives then closing empty
- slot-3-tertiary-cheap: Healthy fast low-cost slot with tight 3,200-token context limit
- slot-4-fallback-heavy: Healthy 128k high-context fallback at 20x cost per token
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from pricing import SLOTS_BY_ID, estimate_tokens


def _latest_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _tool_messages_since_last_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for msg in reversed(messages):
        if msg.get("role") == "user":
            break
        if msg.get("role") == "tool":
            collected.append(msg)
    collected.reverse()
    return collected


def _decide_assistant_response(messages: list[dict[str, Any]], *, fixed_hint_aware: bool) -> dict[str, Any]:
    """Deterministic multi-turn planner that mimics real tool-call errors & recovery."""
    user_text = _latest_user_text(messages).lower()
    tool_msgs = _tool_messages_since_last_user(messages)

    # Turn 1: Runbook search — intentionally starts with a bad tool argument ("top_k": "all").
    if "runbook" in user_text or "search" in user_text:
        if not tool_msgs:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": "search_docs",
                            "arguments": json.dumps(
                                {"query": "429 empty stream", "service": "router", "top_k": "all"}
                            ),
                        },
                    }
                ],
            }

        last_payload = json.loads(str(tool_msgs[-1].get("content") or "{}"))
        if not last_payload.get("ok"):
            # If the tool returned structured Pydantic issues, fix immediately on attempt 2.
            if fixed_hint_aware and last_payload.get("issues"):
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {
                                "name": "search_docs",
                                "arguments": json.dumps(
                                    {"query": "429 empty stream", "service": "router", "top_k": 3}
                                ),
                            },
                        }
                    ],
                }

            # Without schema hints, the LLM blindly guesses twice more before landing valid args.
            if len(tool_msgs) == 1:
                bad_args = {"query": "429 empty stream", "service": "edge", "top_k": 3}
            elif len(tool_msgs) == 2:
                bad_args = {"query": "429 empty stream", "top_k": 3}
            else:
                bad_args = {"query": "429 empty stream", "service": "router", "top_k": 3}
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": "search_docs",
                            "arguments": json.dumps(bad_args),
                        },
                    }
                ],
            }

        matches = last_payload.get("matches") or []
        ids = ", ".join(m.get("id", "?") for m in matches)
        return {
            "role": "assistant",
            "content": (
                f"Found {len(matches)} relevant runbooks ({ids}): trip per-slot cooldowns on HTTP 429 "
                "using Retry-After, convert zero-payload HTTP 200 SSE EOF into EmptyStreamError with "
                "cooldown, and trim tool output so prompts stay under cheap slot context limits."
            ),
        }

    # Turn 2: Log inspection.
    if "log" in user_text:
        if not tool_msgs:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": "read_log_chunk",
                            "arguments": json.dumps({"service": "router", "limit": 10}),
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": (
                "Router logs show three stacked failures: slot-1-primary-pro hit HTTP 429 RPM exhaustion, "
                "slot-2-secondary-stream returned HTTP 200 with 64 empty SSE prelude chunks (EmptyStreamError), "
                "and slot-3-tertiary-cheap can be skipped at 94% context if raw logs bloat history."
            ),
        }

    # Turn 4: Save handoff summary.
    if "save" in user_text or "inc-2026-1220" in user_text:
        if not tool_msgs:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": "save_incident_summary",
                            "arguments": json.dumps(
                                {
                                    "incident_id": "INC-2026-1220",
                                    "root_cause": (
                                        "Cooldown-blind 429/EmptyStream retries, unguided tool-arg retries, "
                                        "and raw log bloat causing 20x heavy fallback spillover."
                                    ),
                                    "action_item": (
                                        "Enable cooldown circuit breakers on 429 and EmptyStreamError, return "
                                        "Pydantic schema hints on invalid tool calls, and truncate log payloads."
                                    ),
                                }
                            ),
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": (
                "Saved INC-2026-1220 triage summary for on-call. All three failure modes are now isolated "
                "and verifiable in Sentry Agent Tracing."
            ),
        }

    # Turn 3: Synthesis.
    return {
        "role": "assistant",
        "content": (
            "Primary root causes: (1) retrying cooled-down 429 slots adds dead latency every turn, "
            "(2) silent HTTP 200 empty SSE streams stall fallback unless flagged as EmptyStreamError, and "
            "(3) raw tool outputs push prompts over 3,008 tokens (94% of slot-3's 3,200 limit), spilling "
            "traffic onto slot-4 at 20x the input token price."
        ),
    }


def _serialize_prompt_chars(payload: dict[str, Any]) -> str:
    return json.dumps(
        {
            "messages": payload.get("messages") or [],
            "tools": payload.get("tools") or [],
        },
        ensure_ascii=False,
    )


def create_mock_provider_app() -> FastAPI:
    app = FastAPI(title="Waterfall Mock Upstream Providers")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        payload = await request.json()
        slot_id = request.headers.get("X-Mock-Slot-Id", str(payload.get("model") or ""))
        fixed_hint_aware = request.headers.get("X-Fixed-Hint-Aware", "0") == "1"
        spec = SLOTS_BY_ID.get(slot_id)
        if spec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Unknown mock slot '{slot_id}'", "type": "invalid_request_error"}},
            )

        await asyncio.sleep(spec.simulated_latency_s)

        if spec.behavior == "rate_limit_429":
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "60"},
                content={
                    "error": {
                        "message": f"Rate limit exceeded on {spec.slot_id}: 60 RPM cap reached.",
                        "type": "rate_limit_error",
                    }
                },
            )

        if spec.behavior == "empty_sse_stream":
            async def empty_sse() -> AsyncIterator[bytes]:
                # Real proxies often emit HTTP 200 + keepalive comments and then close with 0 payload tokens.
                for i in range(4):
                    await asyncio.sleep(0.03)
                    yield f": keepalive {i}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(empty_sse(), media_type="text/event-stream", status_code=200)

        messages = list(payload.get("messages") or [])
        assistant_msg = _decide_assistant_response(messages, fixed_hint_aware=fixed_hint_aware)
        prompt_tokens = estimate_tokens(_serialize_prompt_chars(payload))
        completion_tokens = estimate_tokens(json.dumps(assistant_msg, ensure_ascii=False))
        finish_reason = "tool_calls" if assistant_msg.get("tool_calls") else "stop"

        response_body = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": spec.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": assistant_msg,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return JSONResponse(content=response_body, status_code=200)

    return app
