"""Which Sentry AI integrations can see a model swap?

A local fake server answers every request as a different model from the one asked for. Each
library calls it once normally and once streaming, and we read what Sentry recorded. Nothing
leaves your machine and no API keys are needed.

    pip install openai openai-agents anthropic google-genai langchain langchain-openai \
        litellm huggingface_hub mistralai "pydantic-ai-slim[openai]"
    python check_integrations.py                    # every library that is installed
    python check_integrations.py openai_agents      # just one
"""

from __future__ import annotations

import asyncio
import http.server
import importlib
import importlib.metadata as metadata
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ASKED = "asked-model"
MESSAGES = [{"role": "user", "content": "hi"}]
RESULTS = Path(__file__).resolve().parent / "results" / "integration_check.json"


def answer_name(stream: bool) -> str:
    """A different name for each call, so a late span can't be mistaken for the other call's."""
    return "other-model-stream" if stream else "other-model-whole"


class FakeProvider(http.server.BaseHTTPRequestHandler):
    """Speaks just enough of the OpenAI, Anthropic and Gemini APIs."""

    def log_message(self, *args: object) -> None:
        pass

    def reply(self, body: str, kind: str = "application/json") -> None:
        data = body.encode()
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
        stream = bool(request.get("stream")) or "stream" in self.path
        model = answer_name(stream)
        if "enerateContent" in self.path:
            self.gemini(model, stream)
        elif self.path.endswith("/messages"):
            self.anthropic(model, stream)
        else:
            self.openai(model, stream)

    def openai(self, model: str, stream: bool) -> None:
        base = {"id": "c1", "created": 1, "model": model}
        usage = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        if not stream:
            message = {"role": "assistant", "content": "hi"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            return self.reply(json.dumps({**base, "object": "chat.completion", "choices": [choice], "usage": usage}))
        chunk = {**base, "object": "chat.completion.chunk"}
        first = {"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}
        last = {"index": 0, "delta": {}, "finish_reason": "stop"}
        chunks = [{**chunk, "choices": [first]}, {**chunk, "choices": [last]}, {**chunk, "choices": [], "usage": usage}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self.reply(body, "text/event-stream")

    def anthropic(self, model: str, stream: bool) -> None:
        message = {
            "id": "m1", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1},
        }
        if not stream:
            return self.reply(json.dumps({**message, "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}))
        events = [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        self.reply("".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events), "text/event-stream")

    def gemini(self, model: str, stream: bool) -> None:
        body = json.dumps({
            "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6},
            "modelVersion": model, "responseId": "r1",
        })
        self.reply(f"data: {body}\n\n", "text/event-stream") if stream else self.reply(body)


# Each caller makes one call and returns the model name the library itself hands back, if any.


def openai(url: str, stream: bool) -> str | None:
    from openai import OpenAI

    result = OpenAI(base_url=f"{url}/v1", api_key="x").chat.completions.create(model=ASKED, messages=MESSAGES, stream=stream)
    return list(result)[0].model if stream else result.model


def openai_agents(url: str, stream: bool) -> str | None:
    from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
    from openai import AsyncOpenAI

    set_tracing_disabled(True)
    client = AsyncOpenAI(base_url=f"{url}/v1", api_key="x")
    agent = Agent(name="agent", model=OpenAIChatCompletionsModel(model=ASKED, openai_client=client))

    async def run() -> None:
        if stream:
            async for _ in Runner.run_streamed(agent, "hi").stream_events():
                pass
        else:
            await Runner.run(agent, "hi")

    asyncio.run(run())
    return None


def anthropic(url: str, stream: bool) -> str | None:
    from anthropic import Anthropic

    result = Anthropic(base_url=url, api_key="x").messages.create(model=ASKED, max_tokens=9, messages=MESSAGES, stream=stream)
    return list(result)[0].message.model if stream else result.model


def google_genai(url: str, stream: bool) -> str | None:
    from google import genai

    client = genai.Client(api_key="x", http_options={"base_url": url})
    if stream:
        return list(client.models.generate_content_stream(model=ASKED, contents="hi"))[0].model_version
    return client.models.generate_content(model=ASKED, contents="hi").model_version


def langchain(url: str, stream: bool) -> str | None:
    from langchain_openai import ChatOpenAI

    chat = ChatOpenAI(model=ASKED, base_url=f"{url}/v1", api_key="x", stream_usage=True)
    if stream:
        names = [chunk.response_metadata.get("model_name") for chunk in chat.stream("hi")]
        return next((name for name in names if name), None)
    return chat.invoke("hi").response_metadata.get("model_name")


def litellm(url: str, stream: bool) -> str | None:
    import litellm as library

    result = library.completion(model=f"openai/{ASKED}", api_base=f"{url}/v1", api_key="x", messages=MESSAGES, stream=stream)
    return list(result)[0].model if stream else result.model


def huggingface_hub(url: str, stream: bool) -> str | None:
    from huggingface_hub import InferenceClient

    client = InferenceClient(base_url=f"{url}/v1", api_key="x")
    result = client.chat.completions.create(model=ASKED, messages=MESSAGES, stream=stream)
    return list(result)[0].model if stream else result.model


def pydantic_ai(url: str, stream: bool) -> str | None:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    agent = Agent(OpenAIChatModel(ASKED, provider=OpenAIProvider(base_url=f"{url}/v1", api_key="x")))

    async def run() -> None:
        if stream:
            async with agent.run_stream("hi") as result:
                async for _ in result.stream_text():
                    pass
        else:
            await agent.run("hi")

    asyncio.run(run())
    return None


def mistral(url: str, stream: bool) -> str | None:
    try:
        from mistralai import Mistral
    except ImportError:
        from mistralai.client import Mistral

    chat = Mistral(api_key="x", server_url=url).chat
    if stream:
        return list(chat.stream(model=ASKED, messages=MESSAGES))[0].data.model
    return chat.complete(model=ASKED, messages=MESSAGES).model


LIBRARIES = {
    "openai": (openai, "openai"),
    "openai_agents": (openai_agents, "openai-agents"),
    "anthropic": (anthropic, "anthropic"),
    "google_genai": (google_genai, "google-genai"),
    "langchain": (langchain, "langchain"),
    "litellm": (litellm, "litellm"),
    "huggingface_hub": (huggingface_hub, "huggingface_hub"),
    "pydantic_ai": (pydantic_ai, "pydantic-ai-slim"),
    "mistral": (mistral, "mistralai"),
}


def verdict(recorded: str | None, spans: int, expected: str) -> str:
    if not spans:
        return "no span"
    if recorded is None:
        return "answering model missing"
    return "real model" if recorded == expected else "WRONG: shows the requested model" if recorded == ASKED else "other"


def check(name: str) -> list[dict]:
    """Runs in its own process, because Sentry patches a library for the whole process."""
    import sentry_sdk
    from sentry_sdk.transport import Transport

    from sentry_model_swap import model_swap_guard

    envelopes: list = []

    class Memory(Transport):
        def capture_envelope(self, envelope: object) -> None:
            envelopes.append(envelope)

    module = importlib.import_module(f"sentry_sdk.integrations.{name}")
    integration = next(
        value for key, value in vars(module).items()
        if key.endswith("Integration") and getattr(value, "__module__", "") == module.__name__
    )
    sentry_sdk.init(
        dsn="https://public@example.invalid/1", transport=Memory, traces_sample_rate=1.0,
        auto_enabling_integrations=False, integrations=[integration()], before_send_span=model_swap_guard(),
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    caller, package = LIBRARIES[name]
    rows = []
    for stream in (False, True):
        envelopes.clear()
        sentry_sdk.new_trace()
        with sentry_sdk.traces.start_span(name="check"):
            returned = caller(f"http://127.0.0.1:{server.server_port}", stream)
        time.sleep(1.5)  # LiteLLM finishes its span from a background thread.
        sentry_sdk.flush()
        found = []
        for item in (item for envelope in envelopes for item in envelope.items):
            for span in (item.payload.json or {}).get("items", []) if item.payload.json else []:
                values = {k: v.get("value") for k, v in (span.get("attributes") or {}).items() if isinstance(v, dict)}
                if values.get("gen_ai.operation.name") == "invoke_agent" or not values.get("gen_ai.request.model"):
                    continue
                found.append((span.get("status"), values))
        status, values = found[-1] if found else (None, {})
        recorded = values.get("gen_ai.response.model")
        rows.append({
            "library": package, "version": metadata.version(package), "stream": stream,
            "requested_recorded": values.get("gen_ai.request.model"), "answered": answer_name(stream),
            "answered_recorded": recorded, "library_returns": returned, "span_status": status,
            "result": verdict(recorded, len(found), answer_name(stream)),
            "caught_by_guard": bool(values.get("model_swap.detected")),
            "marked_unverified": bool(values.get("model_swap.unverified")),
        })
    return rows


def installed(package: str) -> bool:
    try:
        return bool(metadata.version(package))
    except metadata.PackageNotFoundError:
        return False


def main() -> None:
    names = sys.argv[1:] or [name for name, (_, package) in LIBRARIES.items() if installed(package)]
    rows: list[dict] = []
    for name in names:
        run = subprocess.run([sys.executable, __file__, "--worker", name], capture_output=True, text=True, timeout=180)
        line = next((x for x in run.stdout.splitlines() if x.startswith("ROWS ")), None)
        if not line:
            print(f"{name}: failed\n{run.stderr[-600:]}")
            continue
        rows += (new := json.loads(line[5:]))
        for r in new:
            kind = "stream" if r["stream"] else "whole"
            print(f"{r['library']:18} {r['version']:9} {kind:7} {r['result']:34} guard "
                  f"{'caught it' if r['caught_by_guard'] else 'marked it unverified' if r['marked_unverified'] else '-'}")
    if not sys.argv[1:]:
        payload = {"sentry_sdk": metadata.version("sentry-sdk"), "rows": rows}
        RESULTS.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print("ROWS " + json.dumps(check(sys.argv[2])))
    else:
        main()
