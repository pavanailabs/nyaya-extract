"""Verify machine-labelled rows before they become training data.

Checks, per row:
  1. Output parses as schema JSON with known entity types.
  2. Every span occurs verbatim in the input text (no hallucinated or "corrected" spans).
  3. Preamble rows: official metadata (petitioner / respondent / judge from the Supreme Court record) is
     used as a consistency check. A labelled PETITIONER that fuzzy-matches the official *respondent*
     (or vice versa) is a role swap -> reject. Agreement rates are reported for the dataset card.

Rejected rows go to data/rejected with the reason, so rejection statistics can be published.
Usage: python -m nyaya_extract.verify --chunks CHUNKS.jsonl --preds PREDS.jsonl --out data/sft/b_verified.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

from rapidfuzz import fuzz

from .schema import ENTITY_TYPES
from .score import parse_output


def _names(s: str | None) -> list[str]:
    if not s:
        return []
    s = re.sub(r"\b(AND )?(ORS|ANR|OTHERS)\.?", "", s.upper())
    return [p.strip(" .,") for p in re.split(r",| AND ", s) if len(p.strip(" .,")) > 2]


def _match(span: str, names: list[str]) -> bool:
    sp = span.upper()
    return any(fuzz.partial_ratio(sp, n) >= 85 for n in names)


def check(row: dict, raw: str | None) -> tuple[list[dict] | None, str, dict]:
    ents = parse_output(raw)
    if ents is None:
        return None, "invalid_json", {}
    if any(e["type"] not in ENTITY_TYPES for e in ents):
        return None, "unknown_type", {}
    if any(e["text"] not in row["text"] or not e["text"].strip() for e in ents):
        return None, "span_not_verbatim", {}
    stats = {}
    if row.get("source") == "preamble" and row.get("meta"):
        pet, res = _names(row["meta"].get("petitioner")), _names(row["meta"].get("respondent"))
        judges = _names(row["meta"].get("judge"))
        for e in ents:
            if e["type"] == "PETITIONER" and res and _match(e["text"], res) and not _match(e["text"], pet):
                return None, "role_swap", {}
            if e["type"] == "RESPONDENT" and pet and _match(e["text"], pet) and not _match(e["text"], res):
                return None, "role_swap", {}
        stats["pet_found"] = any(e["type"] == "PETITIONER" and _match(e["text"], pet) for e in ents) if pet else None
        stats["res_found"] = any(e["type"] == "RESPONDENT" and _match(e["text"], res) for e in ents) if res else None
        stats["judge_found"] = any(e["type"] == "JUDGE" and _match(e["text"], judges) for e in ents) if judges else None
    return ents, "ok", stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rejected", default="data/rejected/b_rejected.jsonl")
    a = ap.parse_args()
    chunks = {json.loads(l)["id"]: json.loads(l) for l in open(a.chunks, encoding="utf-8")}
    preds = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(a.preds, encoding="utf-8")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    os.makedirs(os.path.dirname(a.rejected), exist_ok=True)
    reasons, agree, types = Counter(), Counter(), Counter()
    with open(a.out, "w", encoding="utf-8") as fo, open(a.rejected, "w", encoding="utf-8") as fr:
        for cid, row in chunks.items():
            if cid not in preds:
                reasons["missing"] += 1
                continue
            ents, why, st = check(row, preds[cid])
            reasons[why] += 1
            if ents is None:
                fr.write(json.dumps({"id": cid, "reason": why, "raw": preds[cid]}, ensure_ascii=False) + "\n")
                continue
            for k, v in st.items():
                if v is not None:
                    agree[f"{k}_{v}"] += 1
            types.update(e["type"] for e in ents)
            fo.write(json.dumps(dict(row, entities=ents), ensure_ascii=False) + "\n")
    report = {"reasons": dict(reasons), "metadata_agreement": dict(agree), "entity_types": dict(types)}
    with open(os.path.splitext(a.out)[0] + ".report.json", "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
