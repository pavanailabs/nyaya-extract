"""Fixed, stratified subset of the InLegalNER test split for the Kaggle reproduce notebook.

Strata = (court_level, source), allocated proportionally (largest-remainder), seeded. The full-test
predictions are released too, so anyone can re-score all 4,501 rows; the subset exists only so a
fresh T4 run finishes in about an hour.

Usage: python -m nyaya_extract.make_subset --gold data/eval/inlegalner_test.jsonl --n 500 --out data/eval/test_subset500.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.gold, encoding="utf-8")]
    strata = collections.defaultdict(list)
    for r in rows:
        strata[(r.get("court_level"), r["source"])].append(r)
    quota = {k: a.n * len(v) / len(rows) for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - alloc[k], reverse=True)[: a.n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(a.seed)
    pick = []
    for k in sorted(strata):
        pick += rng.sample(sorted(strata[k], key=lambda r: r["id"]), alloc[k])
    pick.sort(key=lambda r: r["id"])
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in pick:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(pick), "alloc": {f"{k[0]}/{k[1]}": v for k, v in sorted(alloc.items())}}))


if __name__ == "__main__":
    main()
