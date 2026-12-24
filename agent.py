"""Multi-turn incident triage agent emitting Sentry invoke_agent, chat, and execute_tool spans."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import sentry_sdk

from telemetry import (
    clear_conversation,
    set_conversation,
    set_span_error,
    set_span_json,
    start_agent_span,
)
from tools import TOOL_DEFINITIONS, execute_tool
from waterfall_router import AllSlotsExhaustedError, AttemptRecord, WaterfallRouter

AGENT_NAME = "waterfall-triage-agent"
SYSTEM_INSTRUCTIONS = (
    "You are an incident triage agent running behind a multi-provider waterfall LLM router. "
    "Use search_docs, read_log_chunk, and save_incident_summary to isolate latency, error, "
    "and cost spikes, then summarize concisely."
)

SCRIPTED_TURNS: tuple[str, ...] = (
    "Check why waterfall-auto slowed down on service router and search runbooks for HTTP 429 and empty stream.",
    "Pull the recent router logs and identify what failed inside the waterfall ladder.",
    "Summarize which slots failed and how to stop the latency and cost spike.",
    "Save the incident summary for INC-2026-1220 so on-call can review it.",
)


@dataclass
class RunMetrics:
    mode: str
    conversation_id: str
    total_latency_s: float
    turns_completed: int
    chat_attempts_total: int
    chat_failures_429: int
    chat_failures_empty_stream: int
    skipped_cooldown: int
    skipped_context: int
    tool_calls_total: int
    tool_calls_failed: int
    input_tokens_total: int
    output_tokens_total: int
    estimated_cost_usd: float
    winning_slots: list[str] = field(default_factory=list)
    peak_prompt_tokens: int = 0
    chat_failures_other: int = 0
    turns_failed: int = 0
    model_mismatches: int = 0
    saved_summaries: list[dict[str, str]] = field(default_factory=list)
    attempts_log: list[AttemptRecord] = field(default_factory=list)


async def run_triage_conversation(
    *,
    router: WaterfallRouter,
    mode: str,
    conversation_id: str,
    fixed_mode: bool,
    turns: tuple[str, ...] = SCRIPTED_TURNS,
    max_tool_hops_per_turn: int = 6,
) -> RunMetrics:
    """Run a multi-turn conversation with Sentry Conversations + sibling chat/tool spans."""
    set_conversation(conversation_id)
    history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_INSTRUCTIONS}]
    saved_summaries: list[dict[str, str]] = []
    attempts_log: list[AttemptRecord] = []
    winning_slots: list[str] = []

    chat_attempts_total = 0
    chat_failures_429 = 0
    chat_failures_empty_stream = 0
    chat_failures_other = 0
    turns_completed = 0
    turns_failed = 0
    model_mismatches = 0
    skipped_cooldown = 0
    skipped_context = 0
    tool_calls_total = 0
    tool_calls_failed = 0
    input_tokens_total = 0
    output_tokens_total = 0
    estimated_cost_usd = 0.0
    peak_prompt_tokens = 0

    t_start = time.perf_counter()
    try:
        for turn_idx, user_msg in enumerate(turns, start=1):
            history.append({"role": "user", "content": user_msg})

            # One trace per agent turn; Conversations groups the turns via conversation_id.
            sentry_sdk.new_trace()
            with start_agent_span(
                op="gen_ai.invoke_agent",
                name=f"invoke_agent {AGENT_NAME}",
                attributes={
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": AGENT_NAME,
                    "waterfall.mode": mode,
                    "waterfall.turn_number": turn_idx,
                },
            ) as agent_span:
                set_span_json(agent_span, "gen_ai.input.messages", history)

                final_assistant_msg: dict[str, Any] | None = None
                final_slot = ""
                for _hop in range(max_tool_hops_per_turn):
                    # Child span: gen_ai.chat (one per upstream waterfall attempt).
                    try:
                        response = await router.complete(
                            messages=history,
                            tools=TOOL_DEFINITIONS,
                            system_instructions=SYSTEM_INSTRUCTIONS,
                            turn_number=turn_idx,
                        )
                    except AllSlotsExhaustedError as exc:
                        # Every slot failed: end this turn with an error instead of crashing the run.
                        attempts_log.extend(exc.attempts)
                        for att in exc.attempts:
                            if att.status == "skipped_cooldown":
                                skipped_cooldown += 1
                            elif att.status == "skipped_context":
                                skipped_context += 1
                            else:
                                chat_attempts_total += 1
                                if att.status == "http_429":
                                    chat_failures_429 += 1
                                elif att.status == "empty_stream":
                                    chat_failures_empty_stream += 1
                                else:
                                    chat_failures_other += 1
                        turns_failed += 1
                        set_span_error(agent_span, "AllSlotsExhaustedError", str(exc))
                        final_assistant_msg = {
                            "role": "assistant",
                            "content": "Every model in the waterfall failed for this turn.",
                        }
                        history.append(final_assistant_msg)
                        break
                    attempts_log.extend(response.attempts)
                    for att in response.attempts:
                        if att.status == "skipped_cooldown":
                            skipped_cooldown += 1
                        elif att.status == "skipped_context":
                            skipped_context += 1
                        else:
                            chat_attempts_total += 1
                            if att.status == "http_429":
                                chat_failures_429 += 1
                            elif att.status == "empty_stream":
                                chat_failures_empty_stream += 1
                            elif att.status != "ok":
                                chat_failures_other += 1

                    final_slot = response.slot.slot_id
                    winning_slots.append(final_slot)
                    if response.model_mismatch:
                        model_mismatches += 1
                    input_tokens_total += response.input_tokens
                    output_tokens_total += response.output_tokens
                    estimated_cost_usd += response.cost_usd
                    peak_prompt_tokens = max(peak_prompt_tokens, response.input_tokens)
                    history.append(response.message)

                    tool_calls = response.message.get("tool_calls") or []
                    if not tool_calls:
                        turns_completed += 1
                        final_assistant_msg = response.message
                        break

                    # Sibling spans: gen_ai.execute_tool directly under invoke_agent.
                    for call in tool_calls:
                        fn = call["function"]
                        tool_name = str(fn["name"])
                        raw_args = str(fn.get("arguments") or "{}")
                        tool_desc = next(
                            (
                                t["function"]["description"]
                                for t in TOOL_DEFINITIONS
                                if t["function"]["name"] == tool_name
                            ),
                            "",
                        )
                        tool_calls_total += 1
                        with start_agent_span(
                            op="gen_ai.execute_tool",
                            name=f"execute_tool {tool_name}",
                            attributes={
                                "gen_ai.operation.name": "execute_tool",
                                "gen_ai.agent.name": AGENT_NAME,
                                "gen_ai.tool.name": tool_name,
                                "gen_ai.tool.description": tool_desc,
                                "gen_ai.tool.call.arguments": raw_args,
                                "waterfall.mode": mode,
                            },
                        ) as tool_span:
                            ok, result_json, err_type, err_msg = execute_tool(
                                tool_name,
                                raw_args,
                                fixed_mode=fixed_mode,
                                saved_summaries=saved_summaries,
                            )
                            tool_span.set_attribute("gen_ai.tool.call.result", result_json)
                            if not ok:
                                tool_calls_failed += 1
                                set_span_error(
                                    tool_span,
                                    err_type or "ToolError",
                                    err_msg or "Tool execution failed",
                                )

                            history.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call["id"],
                                    "name": tool_name,
                                    "content": result_json,
                                }
                            )

                if final_assistant_msg is not None:
                    set_span_json(agent_span, "gen_ai.output.messages", [final_assistant_msg])
                agent_span.set_attribute("waterfall.final_slot", final_slot)
    finally:
        clear_conversation()

    return RunMetrics(
        mode=mode,
        conversation_id=conversation_id,
        total_latency_s=round(time.perf_counter() - t_start, 3),
        turns_completed=turns_completed,
        chat_attempts_total=chat_attempts_total,
        chat_failures_429=chat_failures_429,
        chat_failures_empty_stream=chat_failures_empty_stream,
        skipped_cooldown=skipped_cooldown,
        skipped_context=skipped_context,
        tool_calls_total=tool_calls_total,
        tool_calls_failed=tool_calls_failed,
        input_tokens_total=input_tokens_total,
        output_tokens_total=output_tokens_total,
        estimated_cost_usd=round(estimated_cost_usd, 6),
        winning_slots=winning_slots,
        peak_prompt_tokens=peak_prompt_tokens,
        chat_failures_other=chat_failures_other,
        turns_failed=turns_failed,
        model_mismatches=model_mismatches,
        saved_summaries=saved_summaries,
        attempts_log=attempts_log,
    )
