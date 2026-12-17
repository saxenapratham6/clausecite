"""GPT models and open models, through the OpenAI Python SDK.

Uses the Chat Completions API, which OpenAI and most open-model servers
(vLLM, SGLang, Together, Fireworks and others) accept. Point `base_url` and
`api_key_env` at an OpenAI-compatible server to run an open model.

`params.json_mode` picks how the answer is constrained:
- "schema" (default): response_format with the shared JSON schema, strict.
- "object": response_format json_object, for servers without schema support.
- "none": no constraint; the answer is parsed from the text.
Any other key in `params` is passed through to the request (for example
`reasoning_effort` or `max_completion_tokens`).
"""

from __future__ import annotations

import os

import openai

from ..prompt import SCHEMA, parse, system_prompt, user_message
from .base import ModelConfig, Outcome

_OWN = {"json_mode"}


class OpenAIAdapter:
    def __init__(self, config: ModelConfig):
        self.config = config
        key = os.environ.get(config.api_key_env) if config.api_key_env else None
        if config.api_key_env and not key:
            raise RuntimeError(f"{config.name}: set the {config.api_key_env} environment variable")
        self.client = openai.AsyncOpenAI(base_url=config.base_url, api_key=key, max_retries=4)

    async def extract(self, pages: list[str]) -> Outcome:
        p = dict(self.config.params)
        mode = p.get("json_mode", "schema")
        extra = {k: v for k, v in p.items() if k not in _OWN}
        if mode == "schema":
            extra["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "clauses", "schema": SCHEMA, "strict": True},
            }
        elif mode == "object":
            extra["response_format"] = {"type": "json_object"}
        try:
            r = await self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt()},
                    {"role": "user", "content": user_message(pages)},
                ],
                **extra,
            )
        except openai.APIStatusError as e:
            return Outcome("error", error=f"HTTP {e.status_code}: {e.message}")
        except openai.APIConnectionError as e:
            return Outcome("error", error=f"connection: {e}")

        choice = r.choices[0]
        out = Outcome(
            "ok",
            input_tokens=r.usage.prompt_tokens if r.usage else 0,
            output_tokens=r.usage.completion_tokens if r.usage else 0,
            served_by=r.model or self.config.model,
        )
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            out.status, out.error = "refusal", str(refusal)[:200]
            return out
        if choice.finish_reason == "length":
            out.status = "truncated"
            return out
        out.raw = choice.message.content or ""
        try:
            out.prediction = parse(out.raw)
        except ValueError as e:
            out.status, out.error = "parse_error", str(e)
        return out
