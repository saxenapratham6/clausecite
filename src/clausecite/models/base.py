from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..prompt import Prediction


@dataclass
class ModelConfig:
    """One entry of configs/models.toml."""

    name: str
    provider: str  # anthropic | openai | keyword
    model: str = ""
    base_url: str | None = None
    api_key_env: str | None = None
    input_per_mtok: float | None = None  # USD per million input tokens
    output_per_mtok: float | None = None  # USD per million output tokens
    params: dict[str, Any] = field(default_factory=dict)  # provider-specific

    def cost(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.input_per_mtok is None or self.output_per_mtok is None:
            return None
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


@dataclass
class Outcome:
    status: str  # ok | refusal | truncated | parse_error | error
    prediction: Prediction | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    served_by: str = ""  # the model that actually answered
    fallback: bool = False  # a server-side fallback model answered
    error: str = ""
    raw: str = ""


class Adapter(Protocol):
    config: ModelConfig

    async def extract(self, pages: list[str]) -> Outcome: ...


def build(config: ModelConfig) -> Adapter:
    if config.provider == "anthropic":
        from .anthropic_model import AnthropicAdapter

        return AnthropicAdapter(config)
    if config.provider == "openai":
        from .openai_model import OpenAIAdapter

        return OpenAIAdapter(config)
    if config.provider == "keyword":
        from .keyword import KeywordAdapter

        return KeywordAdapter(config)
    raise ValueError(f"unknown provider {config.provider!r} for model {config.name!r}")
