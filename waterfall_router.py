"""Multi-provider waterfall LLM router instrumented with Sentry Agent Tracing spans.

Inspired by llm-waterfall-router: ordered slot ladder, HTTP 429 cooldown circuit breaker,
HTTP 200 SSE empty-stream prelude detection, and 94% context-window spillover checks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from cooldown import CooldownManager
from pricing import DEFAULT_LADDER, SlotSpec, estimate_cost_usd, estimate_tokens
from telemetry import set_span_error, set_span_json, start_agent_span


class EmptyStreamError(RuntimeError):
    """Raised when an upstream SSE stream returns HTTP 200 and closes with zero payload."""


@dataclass
class AttemptRecord:
    slot_id: str
    rank: int
    provider_name: str
    model_id: str
    status: str  # ok | http_429 | empty_stream | skipped_cooldown | skipped_context | error
    latency_s: float
    error_message: str | None = None


@dataclass
class RouterResponse:
    slot: SlotSpec
    message: dict[str, Any]
    finish_reason: str
    response_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    attempts: list[AttemptRecord] = field(default_factory=list)


def _estimate_payload_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    import json

    raw = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
    return estimate_tokens(raw)


def _parse_sse_payload_chunks(body_text: str) -> list[str]:
    """Count real non-comment data chunks (ignoring keepalive comments and [DONE])."""
    chunks: list[str] = []
    for line in body_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if stripped.startswith("data:"):
            data = stripped[5:].strip()
            if data and data != "[DONE]":
                chunks.append(data)
    return chunks


class WaterfallRouter:
    """Routes chat completions down an ordered slot ladder with Sentry gen_ai.chat spans."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        cooldowns: CooldownManager,
        ladder: tuple[SlotSpec, ...] = DEFAULT_LADDER,
        base_url: str = "http://mock-upstream.local",
        use_cooldowns: bool = True,
        cooldown_on_empty_stream: bool = True,
        fixed_hint_aware: bool = False,
        agent_name: str = "waterfall-triage-agent",
    ) -> None:
        self._client = http_client
        self._cooldowns = cooldowns
        self._ladder = ladder
        self._base_url = base_url.rstrip("/")
        self._use_cooldowns = use_cooldowns
        self._cooldown_on_empty_stream = cooldown_on_empty_stream
        self._fixed_hint_aware = fixed_hint_aware
        self._agent_name = agent_name

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_instructions: str,
        turn_number: int,
    ) -> RouterResponse:
        est_tokens = _estimate_payload_tokens(messages, tools)
        max_ctx = max(s.context_limit for s in self._ladder)
        attempts: list[AttemptRecord] = []
        skipped_cooldown: list[str] = []
        skipped_context: list[str] = []

        for slot in self._ladder:
            # Guard 1: Context-window preflight (matches 94% rule in llm-waterfall-router).
            if est_tokens > int(slot.context_limit * 0.94) and max_ctx >= est_tokens:
                skipped_context.append(slot.slot_id)
                attempts.append(
                    AttemptRecord(
                        slot_id=slot.slot_id,
                        rank=slot.rank,
                        provider_name=slot.provider_name,
                        model_id=slot.model_id,
                        status="skipped_context",
                        latency_s=0.0,
                        error_message=(
                            f"est_tokens={est_tokens} > 94% of {slot.context_limit}"
                        ),
                    )
                )
                continue

            # Guard 2: Cooldown circuit breaker (disabled in buggy mode to expose retry storm).
            if self._use_cooldowns:
                cd = self._cooldowns.get(slot.slot_id)
                if cd is not None:
                    skipped_cooldown.append(slot.slot_id)
                    attempts.append(
                        AttemptRecord(
                            slot_id=slot.slot_id,
                            rank=slot.rank,
                            provider_name=slot.provider_name,
                            model_id=slot.model_id,
                            status="skipped_cooldown",
                            latency_s=0.0,
                            error_message=f"cooldown:{cd.reason}",
                        )
                    )
                    continue

            span_name = f"chat {slot.model_id}"
            t0 = time.perf_counter()
            with start_agent_span(
                op="gen_ai.chat",
                name=span_name,
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": slot.model_id,
                    "gen_ai.provider.name": slot.provider_name,
                    "gen_ai.agent.name": self._agent_name,
                    "gen_ai.system_instructions": system_instructions,
                    "waterfall.slot_id": slot.slot_id,
                    "waterfall.rank": slot.rank,
                    "waterfall.turn_number": turn_number,
                    "waterfall.estimated_prompt_tokens": est_tokens,
                    "waterfall.slot_context_limit": slot.context_limit,
                    "waterfall.skipped_cooldown_count": len(skipped_cooldown),
                    "waterfall.skipped_context_count": len(skipped_context),
                },
            ) as span:
                set_span_json(span, "gen_ai.tool.definitions", tools)
                set_span_json(span, "gen_ai.input.messages", messages)
                if skipped_cooldown:
                    set_span_json(span, "waterfall.skipped_cooldown_slots", skipped_cooldown)
                if skipped_context:
                    set_span_json(span, "waterfall.skipped_context_slots", skipped_context)

                try:
                    resp = await self._client.post(
                        f"{self._base_url}/v1/chat/completions",
                        headers={
                            "X-Mock-Slot-Id": slot.slot_id,
                            "X-Fixed-Hint-Aware": "1" if self._fixed_hint_aware else "0",
                        },
                        json={
                            "model": slot.model_id,
                            "messages": messages,
                            "tools": tools,
                        },
                        timeout=15.0,
                    )
                    latency_s = time.perf_counter() - t0
                    content_type = resp.headers.get("content-type", "")

                    if resp.status_code == 429:
                        retry_after_raw = resp.headers.get("Retry-After")
                        retry_after = int(retry_after_raw) if retry_after_raw and retry_after_raw.isdigit() else 60
                        err_msg = f"HTTP 429 rate limit on {slot.slot_id} (Retry-After={retry_after}s)"
                        if self._use_cooldowns:
                            self._cooldowns.record_failure(
                                slot.slot_id,
                                status_code=429,
                                reason="RPM",
                                error_text=err_msg,
                                retry_after_s=retry_after,
                            )
                        span.set_attribute("waterfall.http_status", 429)
                        span.set_attribute("waterfall.fallback_triggered", True)
                        span.set_attribute("waterfall.fallback_reason", "http_429_rpm")
                        set_span_error(span, "RateLimitError", err_msg)
                        attempts.append(
                            AttemptRecord(
                                slot_id=slot.slot_id,
                                rank=slot.rank,
                                provider_name=slot.provider_name,
                                model_id=slot.model_id,
                                status="http_429",
                                latency_s=latency_s,
                                error_message=err_msg,
                            )
                        )
                        continue

                    if "text/event-stream" in content_type:
                        payload_chunks = _parse_sse_payload_chunks(resp.text)
                        if not payload_chunks:
                            err_msg = (
                                f"HTTP 200 SSE stream closed with 0 payload chunks on {slot.slot_id}"
                            )
                            if self._cooldown_on_empty_stream:
                                self._cooldowns.record_failure(
                                    slot.slot_id,
                                    status_code=200,
                                    reason="EMPTY_STREAM",
                                    error_text=err_msg,
                                    retry_after_s=300,
                                )
                            span.set_attribute("waterfall.http_status", 200)
                            span.set_attribute("waterfall.empty_sse_stream", True)
                            span.set_attribute("waterfall.fallback_triggered", True)
                            span.set_attribute("waterfall.fallback_reason", "empty_sse_stream")
                            set_span_error(span, "EmptyStreamError", err_msg)
                            attempts.append(
                                AttemptRecord(
                                    slot_id=slot.slot_id,
                                    rank=slot.rank,
                                    provider_name=slot.provider_name,
                                    model_id=slot.model_id,
                                    status="empty_stream",
                                    latency_s=latency_s,
                                    error_message=err_msg,
                                )
                            )
                            continue

                    resp.raise_for_status()
                    data = resp.json()
                    choice = data["choices"][0]
                    message = choice["message"]
                    finish_reason = str(choice.get("finish_reason") or "stop")
                    usage = data.get("usage") or {}
                    in_tok = int(usage.get("prompt_tokens") or est_tokens)
                    out_tok = int(usage.get("completion_tokens") or 0)
                    cost_usd = estimate_cost_usd(slot.slot_id, in_tok, out_tok)
                    response_id = str(data.get("id") or "")

                    span.set_attribute("waterfall.http_status", 200)
                    span.set_attribute("waterfall.fallback_triggered", False)
                    span.set_attribute("gen_ai.response.model", str(data.get("model") or slot.model_id))
                    span.set_attribute("gen_ai.response.id", response_id)
                    set_span_json(span, "gen_ai.output.messages", [message])
                    set_span_json(span, "gen_ai.response.finish_reasons", [finish_reason])
                    span.set_attribute("gen_ai.usage.input_tokens", in_tok)
                    span.set_attribute("gen_ai.usage.output_tokens", out_tok)
                    span.set_attribute("waterfall.estimated_cost_usd", round(cost_usd, 6))
                    # Simulated models are unknown to Sentry's price table, so report our own cost.
                    in_cost = (in_tok / 1_000_000.0) * slot.input_usd_per_1m
                    out_cost = (out_tok / 1_000_000.0) * slot.output_usd_per_1m
                    span.set_attribute("gen_ai.cost.input_tokens", round(in_cost, 8))
                    span.set_attribute("gen_ai.cost.output_tokens", round(out_cost, 8))
                    span.set_attribute("gen_ai.cost.total_tokens", round(in_cost + out_cost, 8))
                    span.set_attribute(
                        "waterfall.context_spillover",
                        bool(skipped_context),
                    )
                    if skipped_context:
                        span.set_attribute("waterfall.spillover_reason", "context_limit_94pct")

                    attempts.append(
                        AttemptRecord(
                            slot_id=slot.slot_id,
                            rank=slot.rank,
                            provider_name=slot.provider_name,
                            model_id=slot.model_id,
                            status="ok",
                            latency_s=latency_s,
                        )
                    )
                    return RouterResponse(
                        slot=slot,
                        message=message,
                        finish_reason=finish_reason,
                        response_id=response_id,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost_usd,
                        attempts=attempts,
                    )

                except Exception as exc:
                    latency_s = time.perf_counter() - t0
                    err_msg = f"{type(exc).__name__}: {exc}"
                    if self._use_cooldowns:
                        self._cooldowns.record_failure(
                            slot.slot_id,
                            status_code=None,
                            reason="ERROR",
                            error_text=err_msg,
                            retry_after_s=45,
                        )
                    span.set_attribute("waterfall.fallback_triggered", True)
                    span.set_attribute("waterfall.fallback_reason", type(exc).__name__)
                    set_span_error(span, type(exc).__name__, err_msg)
                    attempts.append(
                        AttemptRecord(
                            slot_id=slot.slot_id,
                            rank=slot.rank,
                            provider_name=slot.provider_name,
                            model_id=slot.model_id,
                            status="error",
                            latency_s=latency_s,
                            error_message=err_msg,
                        )
                    )

        raise RuntimeError(f"All waterfall slots exhausted: {attempts}")
