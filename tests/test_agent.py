"""Tests verifying buggy vs. fixed waterfall behaviors and Sentry 3.x GenAI spans."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import sentry_sdk

from agent import AGENT_NAME, run_triage_conversation
from cooldown import CooldownManager
from mock_providers import create_mock_provider_app
from waterfall_router import WaterfallRouter


def _run_with_capture(mode: str):
    captured_spans: list[dict[str, Any]] = []

    def before_send_span(span: dict[str, Any], _hint: Any) -> dict[str, Any] | None:
        captured_spans.append(span)
        return None  # Drop locally so tests never hit the network.

    sentry_sdk.init(
        dsn="https://public@example.invalid/1",
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        before_send_span=before_send_span,
    )

    app = create_mock_provider_app()
    transport = httpx.ASGITransport(app=app)
    cooldowns = CooldownManager(state_path=None)
    fixed_mode = mode == "fixed"

    async def _go():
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
                conversation_id=f"conv_test_{mode}",
                fixed_mode=fixed_mode,
            )

    metrics = asyncio.run(_go())
    sentry_sdk.flush(timeout=5)
    return metrics, captured_spans


def test_fixed_mode_eliminates_retry_storm_spillover_and_reduces_cost():
    buggy, _ = _run_with_capture("buggy")
    fixed, _ = _run_with_capture("fixed")

    # Buggy mode retries 429 & empty SSE on every call, loops 3 bad tool calls, and spills to slot-4.
    assert buggy.chat_failures_429 > fixed.chat_failures_429 == 1
    assert buggy.chat_failures_empty_stream > fixed.chat_failures_empty_stream == 1
    assert buggy.skipped_cooldown == 0
    assert fixed.skipped_cooldown > 0
    assert buggy.skipped_context > 0
    assert fixed.skipped_context == 0
    assert "slot-4-fallback-heavy" in buggy.winning_slots
    assert "slot-4-fallback-heavy" not in fixed.winning_slots

    # Tool-call recovery & token compaction improvements.
    assert buggy.tool_calls_failed == 3
    assert fixed.tool_calls_failed == 1
    assert fixed.peak_prompt_tokens < buggy.peak_prompt_tokens
    assert fixed.input_tokens_total < buggy.input_tokens_total
    assert fixed.estimated_cost_usd < buggy.estimated_cost_usd
    assert fixed.total_latency_s < buggy.total_latency_s
    assert len(fixed.saved_summaries) == 1
    assert len(buggy.saved_summaries) == 1


def test_sentry_gen_ai_span_hierarchy_and_conversation_id():
    _metrics, spans = _run_with_capture("fixed")

    invoke_spans = [sp for sp in spans if (sp.get("attributes") or {}).get("sentry.op") == "gen_ai.invoke_agent"]
    chat_spans = [sp for sp in spans if (sp.get("attributes") or {}).get("sentry.op") == "gen_ai.chat"]
    tool_spans = [sp for sp in spans if (sp.get("attributes") or {}).get("sentry.op") == "gen_ai.execute_tool"]

    assert len(invoke_spans) == 4  # 4 scripted turns
    assert len(chat_spans) >= 4
    assert len(tool_spans) >= 3

    invoke_ids = {sp["span_id"] for sp in invoke_spans}
    for sp in invoke_spans:
        attrs = sp["attributes"]
        assert sp.get("is_segment") is True
        assert attrs.get("gen_ai.agent.name") == AGENT_NAME
        assert attrs.get("gen_ai.conversation.id") == "conv_test_fixed"

    # chat and execute_tool spans must be direct siblings under invoke_agent.
    for sp in chat_spans + tool_spans:
        assert sp.get("parent_span_id") in invoke_ids
        assert sp["attributes"].get("gen_ai.conversation.id") == "conv_test_fixed"

    # Confirm 429 and EmptyStreamError spans are surfaced with error status + error.type.
    err_types = {
        sp["attributes"].get("error.type")
        for sp in chat_spans
        if sp.get("status") == "error"
    }
    assert "RateLimitError" in err_types
    assert "EmptyStreamError" in err_types

    # Confirm malformed tool call was marked with error status + ValidationError.
    tool_err_types = {
        sp["attributes"].get("error.type")
        for sp in tool_spans
        if sp.get("status") == "error"
    }
    assert "ValidationError" in tool_err_types
