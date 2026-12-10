"""Drop training rows that near-duplicate any InLegalNER dev/test example (MinHash LSH on word 5-grams).

Usage: python -m nyaya_extract.decontam --train data/sft/b_verified.jsonl --out data/sft/b_clean.jsonl
"""

from __future__ import annotations

import argparse
import json
import re

from datasketch import MinHash, MinHashLSH

REF = ["data/eval/inlegalner_dev.jsonl", "data/eval/inlegalner_test.jsonl"]


def mh(text: str, n: int = 5) -> MinHash:
    w = re.findall(r"\w+", text.lower())
    m = MinHash(num_perm=128)
    for i in range(max(1, len(w) - n + 1)):
        m.update(" ".join(w[i : i + n]).encode())
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    lsh = MinHashLSH(threshold=a.threshold, num_perm=128)
    for path in REF:
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            if len(r["text"]) > 40:
                lsh.insert(f"{path}:{r['id']}", mh(r["text"]))
    kept = dropped = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.train, encoding="utf-8"):
            r = json.loads(l)
            if lsh.query(mh(r["text"])):
                dropped += 1
                continue
            fo.write(l)
            kept += 1
    print(json.dumps({"kept": kept, "dropped_near_duplicates": dropped, "threshold": a.threshold}))


if __name__ == "__main__":
    main()
