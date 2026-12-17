import asyncio
import json

import clausecite.runner as runner
from clausecite.models.base import ModelConfig, Outcome
from clausecite.prompt import Prediction


class Fake:
    def __init__(self, config, fail=()):
        self.config, self.fail, self.calls = config, set(fail), 0

    async def extract(self, pages):
        self.calls += 1
        if pages[0] in self.fail:
            return Outcome("error", error="boom")
        return Outcome("ok", prediction=Prediction(clauses=[]), input_tokens=1_000_000, output_tokens=0)


def test_resume_retry_and_budget(data_dir, tmp_path, monkeypatch):
    ids = json.loads((data_dir / "split.json").read_text())["ids"]
    first_page = {json.loads(l)["id"]: json.loads(l)["pages"][0] for l in open(data_dir / "docs.jsonl")}
    cfg = ModelConfig("fake", "fake", "m", input_per_mtok=1.0, output_per_mtok=1.0)
    out = tmp_path / "fake.jsonl"

    fake = Fake(cfg, fail=[first_page[ids[0]]])
    monkeypatch.setattr(runner, "build", lambda c: fake)
    c1 = asyncio.run(runner.run_model(cfg, data_dir / "docs.jsonl", ids, out, concurrency=1))
    assert c1["ran"] == 3 and c1["spent_usd"] == 2.0

    fake2 = Fake(cfg)
    monkeypatch.setattr(runner, "build", lambda c: fake2)
    c2 = asyncio.run(runner.run_model(cfg, data_dir / "docs.jsonl", ids, out, concurrency=1))
    assert fake2.calls == 1 and c2["skipped"] == 2  # only the failed one is retried
    assert {r["status"] for r in runner.read_runs(out).values()} == {"ok"}

    out2 = tmp_path / "budget.jsonl"
    fake3 = Fake(cfg)
    monkeypatch.setattr(runner, "build", lambda c: fake3)
    c3 = asyncio.run(runner.run_model(cfg, data_dir / "docs.jsonl", ids, out2, concurrency=1, budget_usd=1.5))
    assert c3["ran"] == 2 and c3["stopped_for_budget"] == 1


def test_load_configs_reads_the_shipped_file():
    from pathlib import Path

    cfgs = runner.load_configs(Path(__file__).parents[1] / "configs" / "models.toml")
    opus = cfgs["claude-opus-5-5"]
    assert opus.provider == "anthropic" and opus.model == "claude-opus-5-5"
    assert opus.params["effort"] == "high" and opus.cost(1_000_000, 100_000) == 6.0
    assert cfgs["keyword-baseline"].provider == "keyword"
    assert cfgs["gpt"].params["json_mode"] == "schema"
