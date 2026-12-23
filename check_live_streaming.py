"""Compare what a provider sent with what Sentry recorded, using the OpenAI Agents SDK.

    SWAP_KEY=... python check_live_streaming.py --base-url https://api.example.com/v1 --model some/model [--stream]

The name in the raw response is read below the SDK, from the HTTP bytes, and saved on the outer
span as `wire.response_model`. Set SENTRY_DSN to see both names in the same trace.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re

import httpx
import sentry_sdk
from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from dotenv import load_dotenv
from openai import AsyncOpenAI
from sentry_sdk.integrations.openai_agents import OpenAIAgentsIntegration


class Tee(httpx.AsyncByteStream):
    def __init__(self, inner: httpx.AsyncByteStream, seen: bytearray) -> None:
        self.inner, self.seen = inner, seen

    async def __aiter__(self):
        async for part in self.inner:
            self.seen.extend(part)
            yield part

    async def aclose(self) -> None:
        await self.inner.aclose()


class Wire(httpx.AsyncHTTPTransport):
    """Keeps a copy of the response bytes on their way to the SDK."""

    seen = bytearray()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.headers["accept-encoding"] = "identity"
        response = await super().handle_async_request(request)
        response.stream = Tee(response.stream, self.seen)
        return response


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--label", default="sentry-sdk as released")
    args = parser.parse_args()
    load_dotenv()

    recorded: list[dict] = []

    def keep(span: dict, _hint: object) -> dict:
        values = span.get("attributes") or {}
        if values.get("gen_ai.operation.name") == "chat":
            recorded.append({k: values.get(f"gen_ai.{k}.model") for k in ("request", "response")})
        return span

    sentry_sdk.init(
        dsn=os.environ.get("SENTRY_DSN") or "https://public@example.invalid/1",
        traces_sample_rate=1.0,
        auto_enabling_integrations=False,
        integrations=[OpenAIAgentsIntegration()],
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        before_send_span=keep,
    )
    set_tracing_disabled(True)
    client = AsyncOpenAI(
        base_url=args.base_url, api_key=os.environ["SWAP_KEY"], max_retries=0, timeout=60,
        http_client=httpx.AsyncClient(transport=Wire()),
    )
    agent = Agent(name="swap-check", model=OpenAIChatCompletionsModel(model=args.model, openai_client=client))
    question = "Which AI model are you? Answer in one short sentence."
    kind = "streaming" if args.stream else "not streaming"
    sentry_sdk.ai.set_conversation_id("conv_streaming_blind_spot")
    with sentry_sdk.traces.start_span(name=f"swap check: {kind}, {args.label}") as span:
        if args.stream:
            result = Runner.run_streamed(agent, question)
            async for _ in result.stream_events():
                pass
        else:
            result = await Runner.run(agent, question)
        names = sorted(set(re.findall(r'"model"\s*:\s*"([^"]+)"', Wire.seen.decode("utf-8", "replace"))))
        span.set_attribute("wire.response_model", ", ".join(names))
    sentry_sdk.flush(10)
    print(json.dumps({"kind": kind, "sdk": args.label, "on_the_wire": names, "sentry_recorded": recorded, "said": str(result.final_output)[:160]}))


if __name__ == "__main__":
    asyncio.run(main())
