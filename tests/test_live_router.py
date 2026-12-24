"""Live-mode router logic, tested offline with a fake upstream (no real models are called)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from cooldown import CooldownManager
from pricing import LIVE_LADDER
from sentry_model_swap import is_model_swap
from waterfall_router import AllSlotsExhaustedError, WaterfallRouter

MESSAGES = [{"role": "user", "content": "hi"}]


def _ok(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "r1",
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        },
    )


def _router(handler, *, use_cooldowns: bool) -> tuple[WaterfallRouter, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://router.local")
    router = WaterfallRouter(
        http_client=client,
        cooldowns=CooldownManager(state_path=None),
        ladder=LIVE_LADDER,
        base_url="http://router.local",
        use_cooldowns=use_cooldowns,
        cooldown_on_empty_stream=use_cooldowns,
        live=True,
        timeout_s=5.0,
    )
    return router, client


def _call(router: WaterfallRouter):
    return router.complete(messages=MESSAGES, tools=[], system_instructions="", turn_number=1)


def test_model_mismatch_detection():
    assert is_model_swap("moonshotai/kimi-k3.1-pro", "nvidia/nemotron-3-ultra-550b-a55b")
    assert not is_model_swap("deepseek-v4.1-flash", "deepseek-v4.1-flash")
    assert not is_model_swap("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash-1017")
    assert not is_model_swap("", "anything")


def test_swapped_model_is_flagged_then_skipped_when_fixed():
    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        if "nim_kimi" in model:
            return httpx.Response(504, json={"error": {"message": "timed out", "code": "pinned_slot_failed"}})
        if "inferall_kimi" in model:
            return _ok("nvidia/nemotron-3-ultra-550b-a55b")
        return _ok("deepseek-v4.1-flash")

    async def go():
        router, client = _router(handler, use_cooldowns=True)
        async with client:
            first = await _call(router)
            second = await _call(router)
        return first, second

    first, second = asyncio.run(go())
    assert first.slot.slot_id == "live-2-kimi-k31-pro-inferall"
    assert first.model_mismatch is True
    # The fixed router cools both the failing slot and the swapped one, so the next call goes to DeepSeek.
    assert second.slot.slot_id == "live-3-deepseek-v41-flash-zro"
    assert second.model_mismatch is False
    assert [a.status for a in second.attempts[:2]] == ["skipped_cooldown", "skipped_cooldown"]


def test_all_slots_failing_raises_with_attempts():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(410, json={"error": {"message": "end of life", "code": "pinned_slot_failed"}})

    async def go():
        router, client = _router(handler, use_cooldowns=False)
        async with client:
            await _call(router)

    with pytest.raises(AllSlotsExhaustedError) as info:
        asyncio.run(go())
    assert [a.status for a in info.value.attempts] == ["http_410"] * len(LIVE_LADDER)


def test_audit_verdicts():
    from audit_routes import _verdict

    assert _verdict([{"http_status": 503}, {"error": "ReadTimeout"}]) == "failed"
    assert _verdict([{"http_status": 200, "answered": "deepseek-v4.1-flash", "mismatch": False}]) == "honest"
    assert _verdict(
        [
            {"http_status": 200, "answered": "deepseek-v4.1-flash", "mismatch": False},
            {"http_status": 200, "answered": "nvidia/nemotron-3-ultra-550b-a55b", "mismatch": True},
        ]
    ) == "swapped"
    assert _verdict([{"http_status": 200, "answered": "", "mismatch": False}]) == "no_model_field"


def test_audit_any_openai_compatible_provider(monkeypatch):
    import argparse

    from audit_routes import _audit_slot, _targets

    monkeypatch.setenv("MY_KEY", "test-key")
    args = argparse.Namespace(
        base_url="https://llm.test/v1/", models="kimi-k3.1-pro, glm-5.3", api_key_env="MY_KEY",
        header=["X-Routing: exact"], provider="", variant="exact", only="",
    )
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"model": "nemotron-3-ultra", "choices": [{"message": {"content": "hi"}}]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            url, slots, headers = await _targets(client, args)
            return url, slots, await _audit_slot(client, url, slots[0], 1, 5, "conv_test", headers)

    url, slots, report = asyncio.run(go())
    assert url == "https://llm.test/v1/chat/completions"
    assert [s["model_id"] for s in slots] == ["kimi-k3.1-pro", "glm-5.3"]
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert seen[0].headers["x-routing"] == "exact"
    assert report["verdict"] == "swapped"


def test_missing_model_name_is_not_replaced_by_the_requested_one(monkeypatch):
    from contextlib import contextmanager

    import audit_routes
    import waterfall_router

    spans = []

    class FakeSpan(dict):
        set_attribute = dict.__setitem__

    @contextmanager
    def record(*, op, name, attributes=None):
        spans.append(FakeSpan(attributes or {}))
        yield spans[-1]

    monkeypatch.setattr(waterfall_router, "start_agent_span", record)
    monkeypatch.setattr(audit_routes, "start_agent_span", record)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    async def go():
        router, client = _router(handler, use_cooldowns=True)
        async with client:
            await _call(router)
            slot = {"slot_id": "kimi-k3.1-pro", "model_id": "kimi-k3.1-pro"}
            return await audit_routes._audit_slot(client, "http://router.local/v1/chat/completions", slot, 1, 5, "conv_test")

    report = asyncio.run(go())
    chats = [s for s in spans if s["gen_ai.operation.name"] == "chat"]
    assert len(chats) == 2
    assert all("gen_ai.response.model" not in s and s["waterfall.response_model_missing"] for s in chats)
    assert report["verdict"] == "no_model_field"


def test_audit_retries_when_max_tokens_is_not_supported():
    from audit_routes import _audit_slot

    def handler(request: httpx.Request) -> httpx.Response:
        if "max_tokens" in json.loads(request.content):
            return httpx.Response(400, json={"error": {"message": "Use 'max_completion_tokens' instead of 'max_tokens'."}})
        return _ok("gpt-5.5-2026-04-23")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _audit_slot(client, "http://x.test/v1/chat/completions", {"slot_id": "gpt-5.5", "model_id": "gpt-5.5"}, 1, 5, "conv_test")

    assert asyncio.run(go())["verdict"] == "honest"


def test_unfinished_turns_are_not_counted_as_completed():
    from agent import run_triage_conversation

    def handler(request: httpx.Request) -> httpx.Response:
        call = {"id": "c1", "type": "function", "function": {"name": "search_docs", "arguments": "{}"}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(200, json={"model": "x", "choices": [{"message": message}]})

    async def go():
        router, client = _router(handler, use_cooldowns=False)
        async with client:
            return await run_triage_conversation(
                router=router, mode="fixed", conversation_id="conv_test", fixed_mode=True, turns=("hi",), max_tool_hops_per_turn=2
            )

    metrics = asyncio.run(go())
    assert (metrics.turns_completed, metrics.turns_failed) == (0, 0)
