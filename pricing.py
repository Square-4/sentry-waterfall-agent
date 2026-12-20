"""Slot metadata and simulated per-token pricing for the waterfall ladder."""

from __future__ import annotations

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
    behavior: str = "healthy"  # healthy | rate_limit_429 | empty_sse_stream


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

SLOTS_BY_ID: dict[str, SlotSpec] = {s.slot_id: s for s in DEFAULT_LADDER}


def estimate_cost_usd(slot_id: str, input_tokens: int, output_tokens: int) -> float:
    spec = SLOTS_BY_ID[slot_id]
    return (
        (input_tokens / 1_000_000.0) * spec.input_usd_per_1m
        + (output_tokens / 1_000_000.0) * spec.output_usd_per_1m
    )


def estimate_tokens(text: str) -> int:
    """Fast deterministic approximation (~4 chars/token) matching router.py heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
