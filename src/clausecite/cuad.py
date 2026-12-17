"""Build the ClauseCite dataset from CUAD v1.

CUAD (Hendrycks et al., 2021) has expert labels for 41 clause categories in
510 commercial contracts, released under CC BY 4.0. Its answers are character
offsets into plain text, with no page numbers. We read each contract's PDF,
extract text page by page, and locate every gold span on its pages. That
gives a gold page citation for each span, which CUAD does not have.

The archive is not redistributed here: `clausecite data --download` fetches it
from Zenodo and checks its MD5.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .categories import NAMES
from .pdfpages import pdf_pages
from .text import PageIndex, compact

CUAD_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
CUAD_MD5 = "c38f490a984420b8a62600db401fafd5"
SPLIT_SALT = "clausecite-v1"


def download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and _md5(dest) == CUAD_MD5:
        return dest
    tmp = dest.with_suffix(".part")
    print(f"Downloading CUAD v1 (106 MB) from Zenodo to {dest}", file=sys.stderr)
    req = urllib.request.Request(CUAD_URL, headers={"User-Agent": "clausecite/0.1"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = _md5(tmp)
    if got != CUAD_MD5:
        tmp.unlink()
        raise RuntimeError(f"CUAD_v1.zip MD5 mismatch: expected {CUAD_MD5}, got {got}")
    tmp.rename(dest)
    return dest


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def doc_id(title: str) -> str:
    return hashlib.sha1(title.encode()).hexdigest()[:12]


@dataclass
class Stats:
    contracts: int = 0
    no_pdf: int = 0
    no_text: int = 0
    spans: int = 0
    exact: int = 0
    anchors: int = 0
    unaligned: int = 0
    unaligned_examples: list[str] = field(default_factory=list)


def prepare(zip_path: Path, out_dir: Path, limit: int | None = None) -> Stats:
    """Write docs.jsonl (one contract per line) and stats.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = Stats()
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        json_name = next(n for n in names if n.endswith("CUAD_v1.json"))
        cuad = json.loads(z.read(json_name))
        pdfs: dict[str, str] = {}
        for n in names:
            if n.lower().endswith(".pdf") and "/__macosx/" not in n.lower():
                stem = n.rsplit("/", 1)[-1][:-4]
                pdfs[compact(stem)] = n
        with open(out_dir / "docs.jsonl", "w") as out:
            for entry in cuad["data"][:limit]:
                stats.contracts += 1
                rec = _one(z, entry, pdfs, stats)
                if rec is not None:
                    out.write(json.dumps(rec) + "\n")
    (out_dir / "stats.json").write_text(json.dumps(stats.__dict__, indent=2))
    return stats


def _one(z: zipfile.ZipFile, entry: dict, pdfs: dict[str, str], stats: Stats) -> dict | None:
    title = entry["title"]
    pdf_name = pdfs.get(compact(title))
    if pdf_name is None:
        stats.no_pdf += 1
        return None
    pages = pdf_pages(z.read(pdf_name))
    chars = sum(len(p) for p in pages)
    if not pages or chars / len(pages) < 200:  # scanned image, no text layer
        stats.no_text += 1
        return None
    index = PageIndex(pages)
    gold: dict[str, list[dict]] = {}
    unaligned: dict[str, int] = {}
    qas = entry["paragraphs"][0]["qas"]
    for qa in qas:
        cat = qa["id"].rsplit("__", 1)[-1]
        if cat not in NAMES:
            continue
        spans = gold.setdefault(cat, [])
        seen: set[str] = set()
        for ans in qa.get("answers", []):
            text = ans["text"].strip()
            if not text or compact(text) in seen:
                continue
            seen.add(compact(text))
            stats.spans += 1
            m = index.locate(text)
            if m is None:
                stats.unaligned += 1
                unaligned[cat] = unaligned.get(cat, 0) + 1
                if len(stats.unaligned_examples) < 20:
                    stats.unaligned_examples.append(f"{title} / {cat}: {text[:80]}")
                spans.append({"text": text, "pages": [], "method": "none"})
                continue
            setattr(stats, m.method, getattr(stats, m.method) + 1)
            spans.append({"text": text, "pages": list(m.pages), "method": m.method})
    parts = pdf_name.split("/")
    return {
        "id": doc_id(title),
        "title": title,
        "contract_type": parts[-2] if len(parts) >= 2 else "",
        "n_pages": len(pages),
        "pages": pages,
        "gold": {c: gold.get(c, []) for c in NAMES},
        "unaligned": sum(unaligned.values()),
    }


def make_split(docs_path: Path, out: Path, n: int, max_pages: int) -> list[str]:
    """Pick the evaluation contracts deterministically.

    Keeps contracts whose gold spans all aligned to pages and that have at
    most `max_pages` pages, then orders them by a salted hash of the title
    and takes the first n. The salt is fixed, so the split is reproducible.
    """
    eligible = []
    for d in read_docs(docs_path):
        if d["unaligned"] == 0 and d["n_pages"] <= max_pages:
            key = hashlib.sha256(f"{SPLIT_SALT}:{d['title']}".encode()).hexdigest()
            eligible.append((key, d["id"]))
    eligible.sort()
    ids = [i for _, i in eligible[:n]]
    out.write_text(json.dumps({"n": n, "max_pages": max_pages, "salt": SPLIT_SALT, "eligible": len(eligible), "ids": ids}, indent=2))
    return ids


def read_docs(path: Path, ids: list[str] | None = None):
    want = set(ids) if ids is not None else None
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if want is None or d["id"] in want:
                yield d
