"""Convert InLegalNER (HF parquet, Label Studio format) into Nyaya-Extract gold JSONL.

Output rows: {id, text, source: preamble|judgment, court_level, domain, url, entities:[{type,text,start,end}]}
Usage: python -m nyaya_extract.prepare_inlegalner [--in data/inlegalner/data] [--out data/eval]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import pandas as pd

from .schema import ENTITY_TYPES


def _court_level(tag: str) -> str:
    if "supremecourt" in tag:
        return "supreme_court"
    if "districtcourt" in tag:
        return "district_court"
    if "high_court" in tag:
        return "high_court"
    return "other"


def convert_row(row) -> dict:
    meta_src = row["meta"]["source"]
    m = re.match(r"(\S+)\s+(judgement|preamble)\s+(\S+)", meta_src)
    tag, kind, url = (m.group(1), m.group(2), m.group(3)) if m else (meta_src, "judgement", "")
    domain = tag.split("_")[0]
    text = row["data"]["text"]
    ents = []
    for ann in row["annotations"]:
        for r in ann["result"]:
            v = r["value"]
            t = v["labels"][0]
            assert t in ENTITY_TYPES, t
            assert text[v["start"] : v["end"]] == v["text"], (row["id"], v)
            ents.append({"type": t, "text": v["text"], "start": int(v["start"]), "end": int(v["end"])})
    ents.sort(key=lambda e: (e["start"], e["end"]))
    return {
        "id": str(row["id"]),
        "text": text,
        "source": "preamble" if kind == "preamble" else "judgment",
        "court_level": _court_level(tag),
        "domain": domain,
        "url": url,
        "entities": ents,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/inlegalner/data")
    ap.add_argument("--out", default="data/eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "dev", "test"):
        df = pd.read_parquet(glob.glob(os.path.join(a.inp, f"{split}-*.parquet"))[0])
        rows = [convert_row(r) for _, r in df.iterrows()]
        path = os.path.join(a.out, f"inlegalner_{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ent = sum(len(r["entities"]) for r in rows)
        n_pre = sum(r["source"] == "preamble" for r in rows)
        print(f"{split}: {len(rows)} rows ({n_pre} preamble), {n_ent} entities -> {path}")


if __name__ == "__main__":
    main()
