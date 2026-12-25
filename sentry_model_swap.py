"""Catch silent model swaps in Sentry Agent Tracing. One file, standard library only.

Sentry already records the model you asked for (`gen_ai.request.model`) and the model that
answered (`gen_ai.response.model`), but it does not compare them, and a swapped call still
looks healthy. This hook compares them on any span that has both, whether an integration
(OpenAI, Anthropic, LiteLLM, ...) or your own code made it:

    import sentry_sdk
    from sentry_model_swap import model_swap_guard

    sentry_sdk.init(dsn="...", traces_sample_rate=1.0, before_send_span=model_swap_guard())

A swapped span gets `model_swap.detected: true` and `model_swap.detail: "asked -> answered"`.
Search or alert on `has:model_swap.detail`.

If nothing recorded who answered, the span gets `model_swap.unverified: true`. This has to happen
here, before the span is sent: Sentry's server fills a missing `gen_ai.response.model` with the
requested name, so in Sentry an unknown answer looks the same as a matching one.

Version pins are not swaps: `claude-haiku-4-5` answered by `claude-haiku-4-5-20251001` is fine.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable

REQUESTED = "gen_ai.request.model"
ANSWERED = "gen_ai.response.model"
OPERATION = "gen_ai.operation.name"
# Calls that get an answer from a model. Agent and tool spans can carry the requested name too.
_MODEL_CALLS = {"chat", "text_completion", "generate_content", "responses"}

# Asking for one of these means "you choose", so any answer is what you asked for.
_ROUTER_CHOICE = {"auto", "free", "default"}
# Cloud prefixes that are not part of the model name, e.g. "us.anthropic.claude-...".
_CLOUD_PREFIX = re.compile(r"^(?:(?:[a-z]{2}|apac|global)\.)?(?:anthropic|amazon|meta|mistral|cohere)\.")
# ":free", ":nitro" or Bedrock's ":0" say how a model is served. ":8b" and ":70b" are different models.
_SERVING_TAG = re.compile(r":(?:free|nitro|floor|online|exacto|extended|thinking|beta|latest|\d+)$")
# What may follow the family name when "-latest" is resolved: a version, not a size like "mini".
_LATEST = re.compile(r"^[a-z]?\d")
# What a provider adds when it resolves an alias: a date, a build number, or "-v1".
_VERSION_PIN = re.compile(
    r"-(\d{4}-\d{2}-\d{2}|preview-\d{2}-\d{2,4}|\d{2}-\d{4}|\d{8}|\d{6}|\d{3,4}|v\d+)(?:-preview|-v\d+)?$"
)


def normalize(model: str) -> str:
    """Drop the vendor path, price tags (':free', '-free') and '-latest' from a model id."""
    name = _SERVING_TAG.sub("", model.strip().lower().rsplit("/", 1)[-1]).replace("@", "-")
    name = _CLOUD_PREFIX.sub("", name).removesuffix("-free").removesuffix("-latest")
    return name.replace(".", "-").replace(":", "-")


def _split_pin(name: str) -> tuple[str, str]:
    """Split "gpt-4o-2024-08-06" into ("gpt-4o", "20240806")."""
    pin = _VERSION_PIN.search(name)
    family, version = (name[: pin.start()], re.sub(r"\D", "", pin.group(1))) if pin else (name, "")
    # "claude-sonnet-4-0" is another way to write "claude-sonnet-4".
    return family.removesuffix("-0"), version


def is_model_swap(asked: Any, answered: Any, same: Iterable[tuple[str, str]] = ()) -> bool:
    """True when `answered` is a different model from `asked`, not just a pinned version of it."""
    if not isinstance(asked, str) or not isinstance(answered, str):
        return False
    # Sentry's Hugging Face integration can record the server's URL as the requested model.
    if "://" in asked:
        return False
    a, b = normalize(asked), normalize(answered)
    if not a or not b or a == b or a in _ROUTER_CHOICE:
        return False
    if any({a, b} == {normalize(x), normalize(y)} for x, y in same):
        return False
    # "glm-latest" lets the provider pick the version, so "glm-5.3" is a fair answer.
    if "-latest" in asked.lower():
        if b.startswith(a + "-") and _LATEST.match(b[len(a) + 1 :]):
            return False
        # "gemini-flash-latest" -> "gemini-3.1-flash": the version sits in the middle.
        if a == "-".join(part for part in b.split("-") if not re.fullmatch(r"v?\d+", part)):
            return False
    (a, a_pin), (b, b_pin) = _split_pin(a), _split_pin(b)
    if a != b:
        return True
    # Same family. Two different pins are a swap, unless one is a shorter way to write the
    # other, as with "1214" and "261214".
    short, long = sorted((a_pin, b_pin), key=len)
    return not (short == long or not short or (len(short) >= 4 and long.endswith(short)))


def model_swap_guard(
    then: Callable[[Any, Any], Any] | None = None,
    same: Iterable[tuple[str, str]] = (),
) -> Callable[[Any, Any], Any]:
    """Build a `before_send_span` hook.

    then: your own `before_send_span` hook, called afterwards.
    same: pairs of names to treat as one model, e.g. [("my-alias", "gpt-5.5")].
    """
    pairs = tuple(same)

    def hook(span: Any, hint: Any) -> Any:
        attributes = span.get("attributes") or {}
        asked, answered = attributes.get(REQUESTED), attributes.get(ANSWERED)
        if is_model_swap(asked, answered, pairs):
            attributes["model_swap.detected"] = True
            attributes["model_swap.detail"] = f"{asked} -> {answered}"
        elif asked and not answered and attributes.get(OPERATION) in _MODEL_CALLS and span.get("status") != "error":
            attributes["model_swap.unverified"] = True
        return then(span, hint) if then else span

    return hook
