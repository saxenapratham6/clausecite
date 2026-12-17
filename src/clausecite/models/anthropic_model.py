"""Claude, through the Anthropic Python SDK.

Credentials come from the environment the SDK reads by default
(`ant auth login`, or ANTHROPIC_API_KEY).

Structured outputs constrain the answer to the shared schema. Adaptive
thinking is on, and `effort` is set explicitly, because its default differs
between Claude models. Server-side refusal fallback is on by default; when a
fallback model answers, the outcome records it, and the report counts those
answers separately so they are never credited silently to the model asked.
"""

from __future__ import annotations


import anthropic

from ..prompt import SCHEMA, parse, system_prompt, user_message
from .base import ModelConfig, Outcome

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicAdapter:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.client = anthropic.AsyncAnthropic(max_retries=4)

    async def extract(self, pages: list[str]) -> Outcome:
        p = self.config.params
        kwargs: dict = dict(
            model=self.config.model,
            max_tokens=int(p.get("max_tokens", 32000)),
            system=system_prompt(),
            messages=[{"role": "user", "content": user_message(pages)}],
            thinking={"type": "adaptive"},
            output_config={
                "effort": p.get("effort", "high"),
                "format": {"type": "json_schema", "schema": SCHEMA},
            },
        )
        fallbacks = p.get("fallbacks", "default")
        if fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = fallbacks
        try:
            async with self.client.beta.messages.stream(**kwargs) as stream:
                msg = await stream.get_final_message()
        except anthropic.BadRequestError as e:
            return Outcome("error", error=f"bad request: {e.message}")
        except anthropic.APIStatusError as e:
            return Outcome("error", error=f"HTTP {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return Outcome("error", error=f"connection: {e}")

        usage = msg.usage
        fallback = any(getattr(it, "type", "") == "fallback_message" for it in (usage.iterations or []))
        out = Outcome(
            "ok",
            input_tokens=usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0),
            output_tokens=usage.output_tokens,
            served_by=msg.model,
            fallback=fallback,
        )
        if msg.stop_reason == "refusal":
            out.status = "refusal"
            cat = getattr(msg.stop_details, "category", None) if msg.stop_details else None
            out.error = f"refusal ({cat})"
            return out
        if msg.stop_reason == "max_tokens":
            out.status = "truncated"
            return out
        text = next((b.text for b in msg.content if b.type == "text"), "")
        out.raw = text
        try:
            out.prediction = parse(text)
        except ValueError as e:
            out.status, out.error = "parse_error", str(e)
        return out


async def count_input_tokens(config: ModelConfig, pages: list[str]) -> int:
    """Exact input tokens for one contract (the count_tokens endpoint is free)."""
    client = anthropic.AsyncAnthropic()
    r = await client.messages.count_tokens(
        model=config.model,
        system=system_prompt(),
        messages=[{"role": "user", "content": user_message(pages)}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
    )
    return r.input_tokens
