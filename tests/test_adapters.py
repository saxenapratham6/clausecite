"""Adapters against fake SDK clients: no network, no cost."""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from clausecite.models import ModelConfig
from clausecite.models.anthropic_model import AnthropicAdapter
from clausecite.models.keyword import KeywordAdapter
from clausecite.models.openai_model import OpenAIAdapter

ANSWER = json.dumps({"clauses": [{"category": "Governing Law", "present": True,
                                  "excerpts": [{"quote": "laws of Delaware", "page": 1}]}]})


class FakeStream:
    def __init__(self, msg, seen):
        self.msg, self.seen = msg, seen

    def __call__(self, **kwargs):
        self.seen.update(kwargs)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get_final_message(self):
        return self.msg


def claude_msg(stop="end_turn", text=ANSWER, iterations=None, model="claude-opus-5-5"):
    usage = NS(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0,
               cache_creation_input_tokens=None, iterations=iterations)
    return NS(model=model, stop_reason=stop, stop_details=NS(category="cyber") if stop == "refusal" else None,
              usage=usage, content=[NS(type="thinking", thinking=""), NS(type="text", text=text)])


def run_claude(msg, **params):
    cfg = ModelConfig("claude", "anthropic", "claude-opus-5-5", input_per_mtok=4, output_per_mtok=20, params=params)
    a = AnthropicAdapter(cfg)
    seen: dict = {}
    a.client = NS(beta=NS(messages=NS(stream=FakeStream(msg, seen))))
    return asyncio.run(a.extract(["The laws of Delaware govern."])), seen, cfg


def test_claude_request_shape_and_ok_answer():
    out, seen, cfg = run_claude(claude_msg(), effort="high")
    assert out.status == "ok" and out.prediction.clauses[0].excerpts[0].page == 1
    assert seen["thinking"] == {"type": "adaptive"}
    assert seen["output_config"]["effort"] == "high"
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["fallbacks"] == "default" and seen["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in seen and "tool_choice" not in seen
    assert cfg.cost(out.input_tokens, out.output_tokens) == pytest.approx(0.008)


def test_claude_fallback_can_be_turned_off():
    _, seen, _ = run_claude(claude_msg(), fallbacks="")
    assert "fallbacks" not in seen and "betas" not in seen


def test_claude_refusal_truncation_and_fallback_are_recorded():
    assert run_claude(claude_msg(stop="refusal"))[0].status == "refusal"
    assert run_claude(claude_msg(stop="max_tokens"))[0].status == "truncated"
    assert run_claude(claude_msg(text="oops"))[0].status == "parse_error"
    fb = run_claude(claude_msg(iterations=[NS(type="message"), NS(type="fallback_message")], model="claude-opus-5"))[0]
    assert fb.status == "ok" and fb.fallback and fb.served_by == "claude-opus-5"


def gpt_response(finish="stop", content=ANSWER, refusal=None):
    return NS(model="gpt-test", usage=NS(prompt_tokens=900, completion_tokens=100),
              choices=[NS(finish_reason=finish, message=NS(content=content, refusal=refusal))])


def run_gpt(resp, monkeypatch, **params):
    monkeypatch.setenv("TEST_KEY", "k")
    cfg = ModelConfig("gpt", "openai", "gpt-test", api_key_env="TEST_KEY", params=params)
    a = OpenAIAdapter(cfg)
    seen: dict = {}

    async def create(**kw):
        seen.update(kw)
        return resp

    a.client = NS(chat=NS(completions=NS(create=create)))
    return asyncio.run(a.extract(["page one"])), seen


def test_openai_compatible_adapter(monkeypatch):
    out, seen = run_gpt(gpt_response(), monkeypatch, reasoning_effort="high")
    assert out.status == "ok" and out.input_tokens == 900 and out.served_by == "gpt-test"
    assert seen["response_format"]["json_schema"]["strict"] is True
    assert seen["reasoning_effort"] == "high" and "json_mode" not in seen
    assert [m["role"] for m in seen["messages"]] == ["system", "user"]
    assert run_gpt(gpt_response(finish="length"), monkeypatch)[0].status == "truncated"
    assert run_gpt(gpt_response(refusal="no"), monkeypatch)[0].status == "refusal"
    _, seen = run_gpt(gpt_response(content="```json\n" + ANSWER + "\n```"), monkeypatch, json_mode="none")
    assert "response_format" not in seen


def test_openai_adapter_requires_its_key(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISSING_KEY"):
        OpenAIAdapter(ModelConfig("open", "openai", "m", api_key_env="MISSING_KEY"))


def test_keyword_baseline_quotes_sentences_with_pages():
    pages = ["Intro text here.", "This Agreement shall be governed by the laws of the State of Ohio. Other text."]
    out = asyncio.run(KeywordAdapter(ModelConfig("kw", "keyword")).extract(pages))
    gl = out.prediction.by_category()["Governing Law"]
    assert gl.present and gl.excerpts[0].page == 2
    assert gl.excerpts[0].quote.startswith("This Agreement shall be governed")
    assert not out.prediction.by_category()["Insurance"].present
