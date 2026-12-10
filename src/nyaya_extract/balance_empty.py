"""Downsample rows with no entities so their share matches a target (InLegalNER train: ~0.20).

Agreement filtering keeps "both labellers found nothing" rows more often than hard rows,
which would teach the model to under-extract. Seeded, so the dataset is reproducible.

Usage: python -m nyaya_extract.balance_empty --in X.jsonl --out Y.jsonl --target 0.20
"""

from __future__ import annotations

import argparse
import json
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    full = [r for r in rows if r["entities"]]
    empty = [r for r in rows if not r["entities"]]
    k = min(len(empty), round(a.target * len(full) / (1 - a.target)))
    keep = set(id(r) for r in random.Random(a.seed).sample(empty, k))
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            if r["entities"] or id(r) in keep:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"non_empty": len(full), "empty_before": len(empty), "empty_kept": k, "total": len(full) + k}))


if __name__ == "__main__":
    main()
