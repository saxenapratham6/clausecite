"""Run a model over the evaluation contracts, with resume and a spend cap."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import tomllib
from pathlib import Path

from .cuad import read_docs
from .models import ModelConfig, build

_OWN_KEYS = {"provider", "model", "base_url", "api_key_env", "input_per_mtok", "output_per_mtok"}


def load_configs(path: Path) -> dict[str, ModelConfig]:
    raw = tomllib.loads(path.read_text())
    out = {}
    for name, m in raw.get("models", {}).items():
        out[name] = ModelConfig(
            name=name,
            provider=m["provider"],
            model=m.get("model", ""),
            base_url=m.get("base_url") or None,
            api_key_env=m.get("api_key_env") or None,
            input_per_mtok=m.get("input_per_mtok"),
            output_per_mtok=m.get("output_per_mtok"),
            params={k: v for k, v in m.items() if k not in _OWN_KEYS},
        )
    return out


def read_runs(path: Path) -> dict[str, dict]:
    """Latest record per contract. Failed records are kept but retried."""
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["doc_id"]] = r
    return out


async def run_model(
    config: ModelConfig,
    docs_path: Path,
    ids: list[str],
    out_path: Path,
    *,
    concurrency: int = 4,
    budget_usd: float | None = None,
    retry_failed: bool = True,
) -> dict:
    """Extract clauses from each contract in `ids`; append one JSON line per
    contract to out_path. Contracts already done are skipped, so an
    interrupted run picks up where it stopped. Stops starting new contracts
    once the recorded spend reaches budget_usd."""
    if not config.model and config.provider != "keyword":
        raise RuntimeError(f"{config.name}: set `model` in configs/models.toml")
    adapter = build(config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_runs(out_path)
    spent = sum(r.get("cost_usd") or 0.0 for r in done.values())
    todo = [i for i in ids if i not in done or (retry_failed and done[i]["status"] != "ok")]
    docs = {d["id"]: d for d in read_docs(docs_path, todo)}
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    counts = {"ran": 0, "skipped": len(ids) - len(todo), "stopped_for_budget": 0}

    async def one(doc_id: str, f) -> None:
        nonlocal spent
        async with sem:
            if budget_usd is not None and spent >= budget_usd:
                counts["stopped_for_budget"] += 1
                return
            doc = docs[doc_id]
            t0 = time.perf_counter()
            try:
                o = await adapter.extract(doc["pages"])
            except Exception as e:  # a bug in an adapter must not stop the run
                from .models.base import Outcome

                o = Outcome("error", error=f"{type(e).__name__}: {e}")
            latency = time.perf_counter() - t0
            cost = config.cost(o.input_tokens, o.output_tokens)
            rec = {
                "doc_id": doc_id,
                "model": config.name,
                "status": o.status,
                "prediction": o.prediction.model_dump() if o.prediction else None,
                "input_tokens": o.input_tokens,
                "output_tokens": o.output_tokens,
                "cost_usd": cost,
                "latency_s": round(latency, 3),
                "served_by": o.served_by,
                "fallback": o.fallback,
                "error": o.error,
            }
            async with lock:
                spent += cost or 0.0
                counts["ran"] += 1
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{config.name}] {counts['ran']}/{len(todo)} {doc_id} {o.status} "
                      f"{latency:.1f}s ${spent:.2f} total", file=sys.stderr)

    with open(out_path, "a") as f:
        await asyncio.gather(*(one(i, f) for i in todo))
    counts["spent_usd"] = round(spent, 4)
    return counts
