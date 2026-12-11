"""Sample High Court judgments from the 2012-2016 partitions (AWS Open Data, CC-BY-4.0, Dattam Labs) and cut them into passages.

Why: 81% of InLegalNER test judgment rows are High Court / district court text, and run (c)'s dev errors
are concentrated there; dataset (b) was Supreme Court only. The 2012-2016 partitions were meant to keep the
time split (InLegalNER test is 2017+), but the partition year is not the decision year: some judgments in
them were decided in 2017 or later (the date at the end of the CNR id). build_release flags those rows as
`decided_2017_or_later`; see DECISIONS.md, 2026-12-11 15:36.

Passages are ranked so the pool is rich in the entity types the labellers agreed on least
(ORG, GPE, COURT, CASE_NUMBER), without loosening the exact-agreement filter applied later.

Usage: python -m nyaya_extract.fetch_hc --per-bench-year 4 --out data/raw_hc/chunks_judgment.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pyarrow.dataset as ds
import pyarrow.fs as pafs

from .fetch_judgments import passages

BUCKET = "indian-high-court-judgments"
HTTP = f"https://{BUCKET}.s3.ap-south-1.amazonaws.com"
YEARS = range(2012, 2017)
COLS = ["title", "judge", "pdf_link", "cnr", "decision_date", "court", "pdf_exists"]

# cues for the weak types; used only to rank passages, never as labels
_CUES = re.compile(
    r"\b(Bank|Ltd|Limited|Corporation|Company|Commission|Ministry|Department|Board|Authority|Society|Union of India|"
    r"Government|Municipal|Panchayat|University|Police Station|Bench|Tribunal|Court|Magistrate|District|Village|Tehsil|Taluk|"
    r"W\.?P\.?|S\.?L\.?P|Crl\.?|Writ Petition|Appeal No|Case No|No\.\s*\d+\s*(of|/)\s*\d{4})\b"
)
_HEAD_END = re.compile(r"^\s*(?:CAV |COMMON |ORAL )?(?:JUDGMENT|JUDGEMENT|ORDER)\b.*$", re.M | re.I)


def strip_repeats(text: str) -> str:
    """Drop page furniture: short lines repeated 3+ times (running heads, case-number footers, page markers)."""
    lines = [l.strip() for l in text.splitlines()]
    c = collections.Counter(l for l in lines if 0 < len(l) < 120)
    keep = [l for l in lines if c[l] < 3 and not re.fullmatch(r"(?:Page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?", l, re.I)]
    t = "\n".join(keep)
    t = re.sub(r"-\n(?=[a-z])", "", t)
    t = re.sub(r"(?<![.:;\n])\n(?!\n)", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def body_of(text: str) -> str:
    m = _HEAD_END.search(text[:6000])
    return text[m.end():] if m else text[1500:]


def english(s: str) -> bool:
    return sum(c.isascii() for c in s) / max(1, len(s)) > 0.97


def sample_docs(per: int, seed: int) -> list[dict]:
    fs = pafs.S3FileSystem(anonymous=True, region="ap-south-1")
    rng = random.Random(seed)
    out = []
    for y in YEARS:
        sel = pafs.FileSelector(f"{BUCKET}/metadata/parquet/year={y}", recursive=True)
        files = [f.path for f in fs.get_file_info(sel) if f.path.endswith(".parquet")]
        for fp in files:
            t = ds.dataset(fp, filesystem=fs, format="parquet").to_table(columns=COLS).to_pylist()
            t = [r for r in t if r["pdf_link"]]  # pdf_exists is False on every row; a 200 on download is the real check
            parts = fp.split("/")
            court, bench = parts[-3].split("=")[1], parts[-2].split("=")[1]
            for r in rng.sample(t, min(per, len(t))):
                r.update(year=y, court_code=court, bench=bench, decision_date=str(r["decision_date"])[:10])
                out.append(r)
        print(f"{y}: {len(out)} docs sampled so far", file=sys.stderr, flush=True)
    return out


def process(rec: dict, pdf_dir: str) -> list[dict]:
    import httpx
    import pymupdf

    name = os.path.basename(rec["pdf_link"])
    key = f"data/pdf/year={rec['year']}/court={rec['court_code']}/bench={rec['bench']}/{name}"
    fp = os.path.join(pdf_dir, name)
    if not os.path.exists(fp):
        r = httpx.get(f"{HTTP}/{key}", timeout=120)
        if r.status_code != 200:
            return []
        with open(fp, "wb") as f:
            f.write(r.content)
    try:
        raw = "\n".join(p.get_text() for p in pymupdf.open(fp))
    except Exception:  # noqa: BLE001 - unreadable/scanned PDFs are skipped
        return []
    if len(raw) < 3000:  # one-page orders and scans without a text layer
        return []
    ps = [p for p in passages(body_of(strip_repeats(raw))) if english(p)]
    meta = {k: rec.get(k) for k in ("title", "judge", "cnr", "decision_date", "court")}
    doc = name.rsplit(".", 1)[0]
    return [{"doc": doc, "year": rec["year"], "meta": meta, "id": f"HC_{doc}#p{i}", "source": "judgment",
             "court_level": "high_court", "text": p} for i, p in enumerate(ps)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bench-year", type=int, default=4)
    ap.add_argument("--max-passages-per-doc", type=int, default=10)
    ap.add_argument("--cue-share", type=float, default=0.7, help="share of each doc's passages drawn from cue-rich ones")
    ap.add_argument("--out", default="data/raw_hc/chunks_judgment.jsonl")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pdf_dir = os.path.join(os.path.dirname(a.out), "pdf")
    os.makedirs(pdf_dir, exist_ok=True)
    recs = sample_docs(a.per_bench_year, a.seed)
    print(f"{len(recs)} judgments sampled", file=sys.stderr)
    n_docs = n_rows = n_cue = 0
    with open(a.out, "w", encoding="utf-8") as fo, ThreadPoolExecutor(8) as ex:
        for rows in ex.map(lambda r: process(r, pdf_dir), recs):
            if not rows:
                continue
            rng.shuffle(rows)
            cue = [r for r in rows if len(_CUES.findall(r["text"])) >= 2]
            rest = [r for r in rows if len(_CUES.findall(r["text"])) < 2]
            k = a.max_passages_per_doc
            pick = cue[: round(k * a.cue_share)]
            pick += rest[: k - len(pick)]
            pick += cue[len(pick):k] if len(pick) < k else []
            for r in pick[:k]:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_rows += len(pick[:k])
            n_cue += sum(r in cue for r in pick[:k])
            n_docs += 1
            if n_docs % 50 == 0:
                print(f"{n_docs} docs, {n_rows} passages", file=sys.stderr, flush=True)
    print(f"done: {n_docs} docs, {n_rows} passages ({n_cue} cue-rich) -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
