"""Slot metadata and simulated per-token pricing for the waterfall ladder."""

from __future__ import annotations

import os

from dataclasses import dataclass


@dataclass(frozen=True)
class SlotSpec:
    slot_id: str
    rank: int
    provider_name: str
    model_id: str
    context_limit: int
    input_usd_per_1m: float
    output_usd_per_1m: float
    simulated_latency_s: float
    behavior: str = "healthy"  # healthy | rate_limit_429 | empty_sse_stream | live
    upstream_model: str = ""  # live mode: the model the router asks the provider for


DEFAULT_LADDER: tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id="slot-1-primary-pro",
        rank=1,
        provider_name="openai",
        model_id="primary-pro-sim",
        context_limit=8192,
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
        simulated_latency_s=0.32,
        behavior="rate_limit_429",
    ),
    SlotSpec(
        slot_id="slot-2-secondary-stream",
        rank=2,
        provider_name="anthropic",
        model_id="secondary-stream-sim",
        context_limit=4096,
        input_usd_per_1m=0.25,
        output_usd_per_1m=1.25,
        simulated_latency_s=0.48,
        behavior="empty_sse_stream",
    ),
    SlotSpec(
        slot_id="slot-3-tertiary-cheap",
        rank=3,
        provider_name="google",
        model_id="tertiary-flash-sim",
        context_limit=3200,
        input_usd_per_1m=0.075,
        output_usd_per_1m=0.30,
        simulated_latency_s=0.11,
        behavior="healthy",
    ),
    SlotSpec(
        slot_id="slot-4-fallback-heavy",
        rank=4,
        provider_name="deepseek",
        model_id="fallback-heavy-128k-sim",
        context_limit=128000,
        input_usd_per_1m=1.50,
        output_usd_per_1m=6.00,
        simulated_latency_s=0.29,
        behavior="healthy",
    ),
)

# Live mode: real free-tier slots on my own llm-waterfall-router (127.0.0.1:8080).
# Each model_id pins one slot of that router, so real upstream errors pass straight through.
# The order follows the router's own rank (its Intelligence Index position), best model first.
# Prices are 0: these are free tiers, so the real money cost is $0. Token counts come from
# the providers' own usage reports.
LIVE_LADDER: tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id="live-1-kimi-k31-pro-nim",
        rank=12,
        provider_name="nvidia-nim",
        model_id="rank12_nim_kimi_k31_pro_k1",
        context_limit=1_048_576,
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        simulated_latency_s=0.0,
        behavior="live",
        upstream_model="moonshotai/kimi-k3.1-pro",
    ),
    SlotSpec(
        slot_id="live-2-kimi-k31-pro-inferall",
        rank=12,
        provider_name="inferall",
        # Each InferAll account allows 25 free calls a day; LIVE_INFERALL_SLOT picks which key.
        model_id=os.getenv("LIVE_INFERALL_SLOT", "rank12_inferall_kimi_k31_pro_k1"),
        context_limit=1_048_576,
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        simulated_latency_s=0.0,
        behavior="live",
        upstream_model="moonshotai/kimi-k3.1-pro",
    ),
    SlotSpec(
        slot_id="live-3-deepseek-v41-flash-zro",
        rank=20,
        provider_name="zro",
        model_id="rank20_zro_deepseek_v41_flash_k1",
        context_limit=1_048_576,
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        simulated_latency_s=0.0,
        behavior="live",
        upstream_model="deepseek-v4.1-flash",
    ),
    SlotSpec(
        slot_id="live-4-mistral-large4-nim",
        rank=35,
        provider_name="nvidia-nim",
        model_id="rank35_nim_mistral_large4_k1",
        context_limit=262_144,
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        simulated_latency_s=0.0,
        behavior="live",
        upstream_model="mistralai/mistral-large-4-1t-a52b",
    ),
)

SLOTS_BY_ID: dict[str, SlotSpec] = {s.slot_id: s for s in DEFAULT_LADDER + LIVE_LADDER}


def estimate_cost_usd(slot_id: str, input_tokens: int, output_tokens: int) -> float:
    spec = SLOTS_BY_ID[slot_id]
    return (
        (input_tokens / 1_000_000.0) * spec.input_usd_per_1m
        + (output_tokens / 1_000_000.0) * spec.output_usd_per_1m
    )


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) matching the router heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
