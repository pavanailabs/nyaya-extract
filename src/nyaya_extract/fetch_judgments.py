"""Download a stratified sample of pre-2017 Supreme Court judgment PDFs (AWS Open Data, CC-BY-4.0),
extract and clean text, and cut it into preamble + passage chunks sized like InLegalNER examples.

Source: s3://indian-supreme-court-judgments (Dattam Labs / vanga). Pre-2017 only, so nothing overlaps
the InLegalNER test period (2017+). Metadata (petitioner, respondent, judge, citation, date) is kept
per chunk for label consistency checks.

Usage: python -m nyaya_extract.fetch_judgments --per-year 40 --out data/raw_judgments/chunks.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

BUCKET = "https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com"
YEARS = range(2005, 2017)

_MARGIN = re.compile(r"^\s*[A-Ha-hc]\s*$")  # SCR margin letters on their own line
_PAGE_NO = re.compile(r"^\s*\d{1,4}\s*$")
_RUNNING_HEAD = re.compile(r"^.{0,80}\bv\.\s.{0,80}$")  # "SWAMI NATH v. NIRMAL SINGH" page header
_INLINE_MARGIN = re.compile(r"(?<=[a-z,;]) [A-H] (?=[a-z])")  # stray margin letter inside a sentence


def clean(text: str, title_head: str) -> str:
    lines = []
    for ln in text.splitlines():
        if _MARGIN.match(ln) or _PAGE_NO.match(ln):
            continue
        if title_head and ln.strip().upper().startswith(title_head) and _RUNNING_HEAD.match(ln.strip()):
            continue
        lines.append(ln.strip())
    t = "\n".join(lines)
    t = re.sub(r"-\n(?=[a-z])", "", t)  # de-hyphenate line breaks
    t = re.sub(r"(?<![.:;\n])\n(?!\n)", " ", t)  # join wrapped lines
    t = _INLINE_MARGIN.sub(" ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def split_preamble(t: str) -> tuple[str, str]:
    """Preamble = header up to and including the bench line '[... JJ.]'; fallback first 700 chars."""
    m = re.search(r"\[[^\]]{3,200}?J{1,2}\.?\s*\]", t)
    cut = m.end() if m and m.end() < 2500 else min(700, len(t))
    return t[:cut].strip(), t[cut:].strip()


def passages(body: str, lo: int = 120, hi: int = 600) -> list[str]:
    sents = re.split(r"(?<=[.?!])\s+(?=[A-Z(\"'])", body)
    out, cur = [], ""
    for s in sents:
        if len(cur) + len(s) < hi:
            cur = (cur + " " + s).strip()
        else:
            if len(cur) >= lo:
                out.append(cur)
            cur = s
    if len(cur) >= lo:
        out.append(cur)
    return out


def process(rec: dict, pdf_dir: str) -> list[dict]:
    import pymupdf
    import httpx

    year, path = rec["year"], rec["path"]
    fp = os.path.join(pdf_dir, f"{path}_EN.pdf")
    if not os.path.exists(fp):
        r = httpx.get(f"{BUCKET}/data/pdf/year={year}/english/{path}_EN.pdf", timeout=120)
        if r.status_code != 200:
            return []
        with open(fp, "wb") as f:
            f.write(r.content)
    try:
        doc = pymupdf.open(fp)
        raw = "\n".join(p.get_text() for p in doc)
    except Exception:  # noqa: BLE001 - skip unreadable PDFs
        return []
    head = (rec.get("petitioner") or "").upper()[:15]
    t = clean(raw, head)
    pre, body = split_preamble(t)
    meta = {k: rec.get(k) for k in ("petitioner", "respondent", "judge", "citation", "case_id", "decision_date")}
    base = {"doc": path, "year": int(year), "meta": meta}
    rows = [dict(base, id=f"{path}#pre", source="preamble", text=pre)]
    ps = passages(body)
    for i, p in enumerate(ps):
        rows.append(dict(base, id=f"{path}#p{i}", source="judgment", text=p))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/raw_judgments/metadata")
    ap.add_argument("--per-year", type=int, default=40)
    ap.add_argument("--max-passages-per-doc", type=int, default=12)
    ap.add_argument("--out", default="data/raw_judgments/chunks.jsonl")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pdf_dir = os.path.join(os.path.dirname(a.out), "pdf")
    os.makedirs(pdf_dir, exist_ok=True)
    recs = []
    for y in YEARS:
        df = pd.read_parquet(os.path.join(a.meta, f"{y}.parquet"))
        df = df[df["path"].notna()]
        recs += df.sample(n=min(a.per_year, len(df)), random_state=a.seed + y).to_dict("records")
    print(f"{len(recs)} judgments sampled", file=sys.stderr)
    n_docs = n_rows = 0
    with open(a.out, "w", encoding="utf-8") as fo, ThreadPoolExecutor(4) as ex:
        for rows in ex.map(lambda r: process(r, pdf_dir), recs):
            if not rows:
                continue
            pre, ps = rows[0], rows[1:]
            rng.shuffle(ps)
            for r in [pre] + ps[: a.max_passages_per_doc]:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_rows += 1
            n_docs += 1
            if n_docs % 50 == 0:
                print(f"{n_docs} docs, {n_rows} chunks", file=sys.stderr, flush=True)
    print(f"done: {n_docs} docs, {n_rows} chunks -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
