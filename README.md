# ClauseCite

**A public benchmark for extracting clauses from long contracts with quotes and page numbers a reviewer can check. Expert labels from CUAD, mapped to PDF pages; every quote and page a model returns is verified against the contract text, with no model grading another.**

![ClauseCite building the split, estimating cost, running the baseline and scoring it](docs/demo.gif)

*The demo runs on three sample contracts bundled with the tests. Results on the 100-contract split are below once the first full run is in.*

## Results

| Model | Evidence F1 (95% CI) | Presence F1 | Verbatim quotes | Citation accuracy | Cost per contract | Median latency |
|---|---|---|---|---|---|---|
| *pending the first full run* | | | | | | |

`clausecite report` writes this table to `results/results.md`, and the LaTeX tables for the [technical report](paper/clausecite.pdf). No number here is estimated by hand.

## Quick start

```sh
pip install "clausecite[all] @ git+https://github.com/saxenapratham6/clausecite"
ant auth login                  # or set ANTHROPIC_API_KEY; set OPENAI_API_KEY for GPT
clausecite estimate --models claude-opus-5-5 gpt      # what a run will cost, before you spend
clausecite all --models keyword-baseline claude-opus-5-5 gpt
```

`clausecite all` downloads CUAD (checksum verified), builds the page-aligned split, runs each model, and writes the results. Runs resume where they stopped, and `--budget-usd 20` stops a run at a spending cap.

## The task

Each model reads a contract as page-tagged text (`<page number="N">…</page>`) and answers, for 12 clause types, whether the clause is present and, if so, gives up to three verbatim excerpts with the page each starts on. Every model gets the same text, the same prompt and the same JSON schema.

**Clause types:** Governing Law, Expiration Date, Renewal Term, Notice Period To Terminate Renewal, Termination For Convenience, Change Of Control, Anti-Assignment, Exclusivity, Non-Compete, Cap On Liability, Audit Rights, Insurance.

## Metrics

| Metric | What counts |
|---|---|
| **Evidence F1** (main score) | A clause is found only if one of the model's excerpts overlaps an expert-labeled span with token Jaccard of at least 0.5, CUAD's own threshold. 95% CI from 1,000 bootstrap resamples of contracts. |
| Presence F1 | Whether the model said the clause is there, ignoring the quote. |
| Verbatim quotes | Share of excerpts that appear word for word in the contract (case, spacing and punctuation ignored). |
| Citation accuracy | Share of excerpts that appear word for word *and* lie on the page the model named. |
| Cost, latency | From the token counts each API reports, at list prices, reasoning tokens included; wall-clock time per contract. |

A request that fails, is refused, runs out of tokens or returns invalid JSON counts as "absent" for every clause: the score is what a user would get.

## Data

[CUAD v1](https://arxiv.org/abs/2103.06268) (Hendrycks et al., 2021): 510 commercial contracts from SEC filings, annotated by law students and reviewed by lawyers, released under CC BY 4.0. CUAD's labels are character offsets into plain text with no page breaks, so `clausecite data` finds each labeled span in the text of each PDF page. Spans that differ slightly between the two renderings are placed by fixed-length anchors, and only contracts whose every span is placed join the split. The split is 100 contracts of up to 40 pages, chosen by a salted hash of the title, so anyone gets the same set. Contract text is downloaded from CUAD's Zenodo record, never redistributed here.

## Models

Models are defined in [`configs/models.toml`](configs/models.toml):

- **Claude** (`claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) through the Anthropic API, with adaptive thinking at a fixed effort, streamed, with structured JSON output. If a model declines and the API's fallback model answers, the run records which model answered and the report counts those answers separately. Set `fallbacks = ""` to turn that off.
- **GPT** through the OpenAI API, with strict JSON-schema output. Fill in the model name and prices.
- **Any open-weight model** behind an OpenAI-compatible endpoint (vLLM, Ollama, Together, Fireworks and others): set `base_url`, `model` and the key's environment variable.
- **A keyword baseline** that quotes the first matching sentences. Free, and a floor every model should clear.

## Layout

```
src/clausecite/
  cuad.py        download, page alignment, split
  text.py        normalization, exact and anchor matching
  prompt.py      the shared prompt, JSON schema and parser
  models/        Anthropic, OpenAI-compatible and keyword adapters
  runner.py      concurrent, resumable runs with a spending cap
  score.py       metrics and bootstrap intervals
  report.py      Markdown, terminal and LaTeX tables
paper/           the technical report (LaTeX)
```

## Development

```sh
pip install -e ".[dev]"
pytest                          # no network or API keys needed
python scripts/make_fixture.py  # rebuild the sample contracts (needs pdflatex)
python scripts/render-demo.py   # rebuild docs/demo.gif from real output
cd paper && latexmk -pdf clausecite.tex
```

## Citation

If you use ClauseCite, please cite CUAD, which it is built on:

```bibtex
@inproceedings{hendrycks2021cuad,
  title     = {CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review},
  author    = {Hendrycks, Dan and Burns, Collin and Chen, Anya and Ball, Spencer},
  booktitle = {NeurIPS Datasets and Benchmarks},
  year      = {2021}
}
```

## License

Code: MIT. CUAD is CC BY 4.0 and is downloaded from its source, not included here.
