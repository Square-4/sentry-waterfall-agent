"""The swap hook, checked on model names and end to end through Sentry's own OpenAI integration."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import sentry_sdk
from openai import OpenAI
from sentry_sdk.transport import Transport

from sentry_model_swap import is_model_swap, model_swap_guard


@pytest.mark.parametrize(
    ("asked", "answered"),
    [
        ("moonshotai/kimi-k3.1-pro", "nvidia/nemotron-3-ultra-550b-a55b"),
        ("z-ai/glm-5.3", "z-ai/glm-5.3-flash"),
        ("gpt-4o", "gpt-4o-mini"),
        ("llama3.1:8b", "llama3.1:70b"),
        ("qwen3:4b", "qwen3:32b"),
        ("ft:gpt-4o-2024-08-06:acme::abc", "ft:gpt-4o-mini-2024-07-18:acme::xyz"),
        ("ft:gpt-4o-2024-08-06:acme::abc", "gpt-4o-mini"),
        ("gemini-2.5-flash", "gemini-2.5-flash-lite"),
        ("gemini-flash-latest", "gemini-3.1-pro"),
        ("claude-sonnet-4-20250514", "claude-sonnet-4-5-20250929"),
        ("claude-sonnet-4-0", "claude-sonnet-4-5-20250929"),
        ("command-r-08-2024", "command-r-03-2024"),
        ("phi-3-mini-4k-instruct", "phi-3-mini-128k-instruct"),
        ("accounts/fireworks/models/llama-v3p1-70b-instruct", "accounts/fireworks/models/llama-v3p1-8b-instruct"),
        ("o3", "o3-mini"),
        ("gpt-4o-latest", "gpt-4o-mini"),
        ("gpt-4-0613", "gpt-4-1106-preview"),
        ("deepseek-v4", "deepseek-v14"),
        ("gpt-5", "gpt-5.5"),
        ("claude-opus-4", "claude-opus-4-5"),
        ("claude-opus-4-5", "claude-haiku-4-5-20251001"),
    ],
)
def test_real_swaps_are_flagged(asked, answered):
    assert is_model_swap(asked, answered)


@pytest.mark.parametrize(
    ("asked", "answered"),
    [
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001"),
        ("gpt-4o", "gpt-4o-2024-08-06"),
        ("llama3.1", "llama3.1:latest"),
        ("ft:gpt-4o-2024-08-06:acme::abc", "ft:gpt-4o-2024-08-06:acme::abc"),
        ("models/gemini-2.5-flash", "gemini-2.5-flash-001"),
        ("gemini-2.5-flash", "gemini-2.5-flash-preview-05-20"),
        ("gemini-flash-latest", "gemini-3.1-flash"),
        ("claude-3-5-sonnet-latest", "claude-3-5-sonnet-20241022"),
        ("claude-sonnet-4-0", "claude-sonnet-4-20250514"),
        ("jp.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929"),
        ("mistral.mistral-large-2407-v1:0", "mistral-large-2407"),
        ("command-r", "command-r-08-2024"),
        ("deepseek/deepseek-r1:nitro", "deepseek/deepseek-r1"),
        ("gpt-3.5-turbo", "gpt-3.5-turbo-0125"),
        ("gpt-4", "gpt-4-0613"),
        ("gpt-4", "gpt-4-1106-preview"),
        ("mistral-large-latest", "mistral-large-2411"),
        ("~z-ai/glm-latest:free", "z-ai/glm-5.3"),
        ("deepseek/deepseek-v4.1-flash-1214-free", "deepseek-v4-1-flash-261214"),
        ("~recursive/flint-latest:free", "recursive/flint-v1.1:free"),
        ("moonshotai/kimi-k3.1-pro", "kimi-k3.1-pro"),
        ("z-ai/glm-5.3:free", "Z-AI/GLM-5.3"),
        ("z-ai/glm-5.3-flash-free", "zai-org/glm-5.3-flash"),
        ("claude-sonnet-4-5@20250929", "claude-sonnet-4-5-20250929"),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929"),
        ("openrouter/auto", "nvidia/nemotron-3-ultra-550b-a55b"),
        ("https://my-endpoint.example/v1", "gpt-4o"),
        ("gpt-4o", None),
        (None, "gpt-4o"),
    ],
)
def test_pins_aliases_and_missing_names_are_not_flagged(asked, answered):
    assert not is_model_swap(asked, answered)


def test_custom_pairs_and_chained_hook():
    span = {"name": "chat", "attributes": {"gen_ai.request.model": "fast", "gen_ai.response.model": "gpt-5.5"}}
    assert "model_swap.detail" not in model_swap_guard(same=[("fast", "openai/gpt-5.5")])(span, {})["attributes"]

    def mine(s, hint):
        s["attributes"]["mine"] = 1
        return s

    out = model_swap_guard(then=mine)(span, {})["attributes"]
    assert out["model_swap.detected"] is True and out["mine"] == 1


@pytest.mark.parametrize(
    "attributes, status, unverified",
    [
        ({"gen_ai.operation.name": "chat"}, "ok", True),
        ({"gen_ai.operation.name": "generate_content", "gen_ai.response.model": ""}, "ok", True),
        ({"gen_ai.operation.name": "chat", "gen_ai.response.model": "asked"}, "ok", False),
        ({"gen_ai.operation.name": "chat", "gen_ai.response.model": "other"}, "ok", False),
        ({"gen_ai.operation.name": "chat"}, "error", False),  # no answer, so nobody to name
        ({"gen_ai.operation.name": "invoke_agent"}, "ok", False),
        ({}, "ok", False),
    ],
)
def test_marks_answers_nobody_named(attributes, status, unverified):
    span = {"status": status, "attributes": {"gen_ai.request.model": "asked", **attributes}}
    assert ("model_swap.unverified" in model_swap_guard()(span, {})["attributes"]) is unverified


class _SwappingProvider(BaseHTTPRequestHandler):
    """An OpenAI-compatible server that answers as vendor/other-model, except when asked for 'pinned'."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        model = "pinned-20260101" if body["model"] == "pinned" else "vendor/other-model"
        base = {"id": "c1", "created": 1, "model": model}
        self.send_response(200)
        if body.get("stream"):
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for choice in (
                {"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ):
                chunk = {**base, "object": "chat.completion.chunk", "choices": [choice]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        message = {"role": "assistant", "content": "hi"}
        choices = [{"index": 0, "message": message, "finish_reason": "stop"}]
        data = json.dumps({**base, "object": "chat.completion", "choices": choices}).encode()
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_flags_swaps_through_sentrys_openai_integration():
    envelopes = []

    class Capture(Transport):
        def capture_envelope(self, envelope):
            envelopes.append(envelope)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SwappingProvider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        sentry_sdk.init(
            dsn="http://key@localhost/1",
            traces_sample_rate=1.0,
            transport=Capture,
            before_send_span=model_swap_guard(),
        )
        client = OpenAI(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="test")
        for model, stream in (("asked", False), ("asked", True), ("pinned", False)):
            with sentry_sdk.traces.start_span(name="turn"):
                messages = [{"role": "user", "content": "x"}]
                response = client.chat.completions.create(model=model, messages=messages, stream=stream)
                if stream:
                    list(response)
        sentry_sdk.flush()
    finally:
        server.shutdown()
        sentry_sdk.init(dsn="")

    spans = [
        span["attributes"]
        for envelope in envelopes
        for item in envelope.items
        if item.type == "span"
        for span in json.loads(item.get_bytes())["items"]
        if "gen_ai.request.model" in span["attributes"]
    ]
    details = [s.get("model_swap.detail", {}).get("value") for s in spans]
    assert sorted(details, key=str) == [None, "asked -> vendor/other-model", "asked -> vendor/other-model"]
