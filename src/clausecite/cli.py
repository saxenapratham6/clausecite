"""Command line: clausecite data | estimate | run | report | all."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .categories import NAMES
from .cuad import download, make_split, prepare, read_docs
from .prompt import system_prompt, user_message
from .report import latex, markdown, text
from .runner import load_configs, read_runs, run_model
from .score import gold_stats, score_model

DATA = Path("data")
RUNS = Path("runs")
RESULTS = Path("results")
CONFIG = Path("configs/models.toml")
CHARS_PER_TOKEN = 4.0
# Rough output range per contract: the JSON answer alone, and the answer plus
# a generous allowance for reasoning tokens.
OUTPUT_LOW, OUTPUT_HIGH = 1_500, 8_000


def _split_ids() -> list[str]:
    p = DATA / "split.json"
    if not p.exists():
        sys.exit("No evaluation split yet. Run `clausecite data` first.")
    return json.loads(p.read_text())["ids"]


def cmd_data(a: argparse.Namespace) -> None:
    zip_path = Path(a.zip) if a.zip else download(DATA / "CUAD_v1.zip")
    if not (DATA / "docs.jsonl").exists() or a.rebuild:
        print(f"Reading {zip_path} and aligning gold spans to PDF pages...", file=sys.stderr)
        stats = prepare(zip_path, DATA, limit=a.limit)
        print(json.dumps({k: v for k, v in stats.__dict__.items() if k != "unaligned_examples"}), file=sys.stderr)
    ids = make_split(DATA / "docs.jsonl", DATA / "split.json", n=a.n, max_pages=a.max_pages)
    print(f"Evaluation split: {len(ids)} contracts (data/split.json)")


def cmd_estimate(a: argparse.Namespace) -> None:
    configs = load_configs(Path(a.config))
    names = a.models or [n for n, c in configs.items() if c.provider != "keyword"]
    docs = list(read_docs(DATA / "docs.jsonl", _split_ids()))
    chars = sum(len(system_prompt()) + len(user_message(d["pages"])) for d in docs)
    approx_in = int(chars / CHARS_PER_TOKEN)
    print(f"{len(docs)} contracts, about {approx_in:,} input tokens per model "
          f"(characters / {CHARS_PER_TOKEN:g}; exact counts differ by tokenizer).")
    print(f"Output assumed {OUTPUT_LOW:,} to {OUTPUT_HIGH:,} tokens per contract, reasoning included.\n")
    total_lo = total_hi = 0.0
    for n in names:
        c = configs[n]
        tokens_in = approx_in
        if a.exact and c.provider == "anthropic":
            from .models.anthropic_model import count_input_tokens

            async def count() -> int:
                return sum(await asyncio.gather(*(count_input_tokens(c, d["pages"]) for d in docs)))

            tokens_in = asyncio.run(count())
        lo = c.cost(tokens_in, OUTPUT_LOW * len(docs))
        hi = c.cost(tokens_in, OUTPUT_HIGH * len(docs))
        if lo is None:
            print(f"  {n:<24} prices not set in {a.config}")
            continue
        total_lo, total_hi = total_lo + lo, total_hi + hi
        print(f"  {n:<24} ${lo:,.2f} to ${hi:,.2f}   ({tokens_in:,} input tokens)")
    print(f"\n  {'total':<24} ${total_lo:,.2f} to ${total_hi:,.2f}")


def cmd_run(a: argparse.Namespace) -> None:
    configs = load_configs(Path(a.config))
    ids = _split_ids()[: a.limit] if a.limit else _split_ids()
    for n in a.models:
        if n not in configs:
            sys.exit(f"Unknown model {n!r}. Configured: {', '.join(configs)}")
        counts = asyncio.run(
            run_model(configs[n], DATA / "docs.jsonl", ids, RUNS / f"{n}.jsonl",
                      concurrency=a.concurrency, budget_usd=a.budget_usd)
        )
        print(f"{n}: {json.dumps(counts)}")


def cmd_report(a: argparse.Namespace) -> None:
    ids = _split_ids()
    docs = list(read_docs(DATA / "docs.jsonl", ids))
    runs = sorted(RUNS.glob("*.jsonl"))
    if not runs:
        sys.exit("No runs yet. Run `clausecite run --models ...` first.")
    results = {
        "categories": list(NAMES),
        "gold": gold_stats(docs),
        "eligible": json.loads((DATA / "split.json").read_text()).get("eligible", 0),
        "models": {p.stem: score_model(docs, read_runs(p)) for p in runs},
    }
    stats = DATA / "stats.json"
    if stats.exists():
        results["alignment"] = json.loads(stats.read_text())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(results, indent=2))
    md = markdown(results)
    (RESULTS / "results.md").write_text(md)
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text(latex(results))
    print(text(results))
    print(f"\nFull tables: {RESULTS / 'results.md'}   LaTeX: {a.tex}")


def cmd_all(a: argparse.Namespace) -> None:
    if not (DATA / "split.json").exists():
        cmd_data(argparse.Namespace(zip=None, rebuild=False, limit=None, n=a.n, max_pages=a.max_pages))
    cmd_run(a)
    cmd_report(argparse.Namespace(tex=a.tex))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="clausecite", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def split_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--n", type=int, default=100, help="contracts in the evaluation split (default 100)")
        p.add_argument("--max-pages", type=int, default=40, help="skip longer contracts (default 40)")

    def run_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--models", nargs="+", required=True, help="names from configs/models.toml")
        p.add_argument("--config", default=str(CONFIG))
        p.add_argument("--limit", type=int, help="only the first N contracts of the split")
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--budget-usd", type=float, help="stop starting new contracts past this spend")

    p = sub.add_parser("data", help="download CUAD, align gold spans to pages, pick the split")
    p.add_argument("--zip", help="use a local CUAD_v1.zip instead of downloading")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--limit", type=int, help=argparse.SUPPRESS)
    split_args(p)
    p.set_defaults(fn=cmd_data)

    p = sub.add_parser("estimate", help="estimate what a run costs, before spending anything")
    p.add_argument("--models", nargs="*")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--exact", action="store_true", help="count Claude input tokens with the free count_tokens API")
    p.set_defaults(fn=cmd_estimate)

    p = sub.add_parser("run", help="run models over the split (resumes)")
    run_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="score every run and write results/ and paper/tables.tex")
    p.add_argument("--tex", default="paper/tables.tex")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("all", help="data, run and report in one go")
    run_args(p)
    split_args(p)
    p.add_argument("--tex", default="paper/tables.tex")
    p.set_defaults(fn=cmd_all)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
