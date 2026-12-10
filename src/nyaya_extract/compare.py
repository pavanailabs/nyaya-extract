"""Paired, document-level bootstrap of the micro-F1 difference between two systems.

Examples from one judgment are correlated, so we resample *documents* (gold `url`) rather than rows.
Usage: python -m nyaya_extract.compare --gold G.jsonl --a tuned.jsonl --b baseline.jsonl [--n 2000]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from .score import aggregate, score_example


def paired_bootstrap(gold: list[dict], pa: dict, pb: dict, n: int = 2000, seed: int = 0) -> dict:
    docs = defaultdict(list)
    for g in gold:
        docs[g.get("url") or g["id"]].append(g)
    keys = list(docs)
    ca = {g["id"]: score_example(g, pa.get(g["id"])) for g in gold}
    cb = {g["id"]: score_example(g, pb.get(g["id"])) for g in gold}
    fa = aggregate(list(ca.values()))["micro_f1"]
    fb = aggregate(list(cb.values()))["micro_f1"]
    rng = random.Random(seed)
    deltas = []
    for _ in range(n):
        ids = [g["id"] for k in (keys[rng.randrange(len(keys))] for _ in keys) for g in docs[k]]
        deltas.append(aggregate([ca[i] for i in ids])["micro_f1"] - aggregate([cb[i] for i in ids])["micro_f1"])
    deltas.sort()
    return {
        "f1_a": fa,
        "f1_b": fb,
        "delta": fa - fb,
        "delta_ci95": (deltas[int(0.025 * n)], deltas[int(0.975 * n) - 1]),
        "p_delta_le_0": sum(d <= 0 for d in deltas) / n,
        "n_docs": len(keys),
    }


def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    gold = _read(a.gold)
    res = paired_bootstrap(gold, {r["id"]: r["raw"] for r in _read(a.a)}, {r["id"]: r["raw"] for r in _read(a.b)}, n=a.n)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
