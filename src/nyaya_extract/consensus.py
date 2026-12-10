"""Build dataset (b): Supreme Court passages labelled by two independent annotators, kept only on agreement,
plus preambles labelled from the official case record.

Annotator 1: Adaptive Data (datasets.adapt under a Blueprint of InLegalNER guidelines + policy).
Annotator 2: Nyaya-Extract run (a) (Qwen3.5-4B fine-tuned on InLegalNER train).
A passage is kept only if both outputs pass verification (schema, known types, verbatim spans) and their
entity multisets match exactly after normalisation. Agreement statistics go into the dataset card.

Usage: python -m nyaya_extract.consensus --chunks data/raw_judgments/chunks_judgment.jsonl \
  --a1 data/adaptive/sc_judgment/preds.jsonl --a2 data/model_labels/run_a_sc_judgment.jsonl \
  --preamble data/sft/b_preamble.jsonl --out data/sft/b_consensus.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from .score import norm
from .verify import check


def _key(ents: list[dict]) -> Counter:
    return Counter((e["type"], norm(e["text"])) for e in ents)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--a1", required=True)
    ap.add_argument("--a2", required=True)
    ap.add_argument("--preamble", help="optional preamble rows labelled from official metadata")
    ap.add_argument("--a2-name", default="run_a", help="name of annotator 2, recorded in label_source")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda p: {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(p, encoding="utf-8") if l.strip()}  # noqa: E731
    a1, a2 = rd(a.a1), rd(a.a2)
    st = Counter()
    per_type_agree, per_type_total = Counter(), Counter()
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.chunks, encoding="utf-8"):
            row = json.loads(l)
            if row["id"] not in a1 or row["id"] not in a2:
                st["missing"] += 1
                continue
            e1, w1, _ = check(row, a1[row["id"]])
            e2, w2, _ = check(row, a2[row["id"]])
            if e1 is None or e2 is None:
                st[f"reject_a1_{w1}" if e1 is None else f"reject_a2_{w2}"] += 1
                continue
            k1, k2 = _key(e1), _key(e2)
            for t in {t for t, _ in k1 | k2}:
                per_type_total[t] += 1
                per_type_agree[t] += {k: v for k, v in k1.items() if k[0] == t} == {k: v for k, v in k2.items() if k[0] == t}
            if k1 != k2:
                st["disagree"] += 1
                continue
            st["agree"] += 1
            fo.write(json.dumps(dict(row, entities=e1, label_source=f"consensus_adaptive_data+{a.a2_name}"), ensure_ascii=False) + "\n")
        n_pre = 0
        for l in open(a.preamble, encoding="utf-8") if a.preamble else []:
            fo.write(l)
            n_pre += 1
    both_ok = st["agree"] + st["disagree"]
    report = {
        "passages": dict(st),
        "row_agreement_rate": st["agree"] / both_ok if both_ok else 0,
        "per_type_row_agreement": {t: round(per_type_agree[t] / per_type_total[t], 3) for t in sorted(per_type_total)},
        "preamble_rows_from_official_record": n_pre,
    }
    json.dump(report, open(a.out.replace(".jsonl", ".report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
