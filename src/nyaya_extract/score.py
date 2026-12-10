"""Scorer for Nyaya-Extract.

Gold rows (JSONL): {"id", "text", "source" ("preamble"|"judgment"), "entities": [{"type","text"}]}
Pred rows (JSONL): {"id", "raw"}  -- raw model output string, parsed here so JSON failures count.

Matching is strict on (type, normalized span) as a multiset per example. Normalization collapses
whitespace, strips surrounding punctuation and casefolds, so formatting noise is not scored as an error
but a partial span is.

Usage: python -m nyaya_extract.score --gold gold.jsonl --pred pred.jsonl [--out metrics.json]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from .schema import ENTITY_TYPES

_WS = re.compile(r"\s+")
_EDGE_PUNCT = " \t\n.,;:()[]{}\"'"


def norm(s: str) -> str:
    return _WS.sub(" ", s).strip(_EDGE_PUNCT).casefold()


def parse_output(raw: str) -> list[dict] | None:
    """Return the entity list, or None if the output is not valid schema JSON."""
    if raw is None:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(s[start : end + 1])
    except json.JSONDecodeError:
        return None
    ents = obj.get("entities") if isinstance(obj, dict) else None
    if not isinstance(ents, list):
        return None
    out = []
    for e in ents:
        if not (isinstance(e, dict) and isinstance(e.get("type"), str) and isinstance(e.get("text"), str)):
            return None
        out.append({"type": e["type"].strip().upper(), "text": e["text"]})
    return out


@dataclass
class ExampleCounts:
    tp: Counter = field(default_factory=Counter)  # per type
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    valid_json: bool = True
    n_pred: int = 0
    n_halluc: int = 0
    source: str = ""


def score_example(gold: dict, raw: str | None) -> ExampleCounts:
    c = ExampleCounts(source=gold.get("source", ""))
    preds = parse_output(raw)
    if preds is None:
        c.valid_json = False
        preds = []
    g = Counter((e["type"], norm(e["text"])) for e in gold["entities"])
    p = Counter((e["type"], norm(e["text"])) for e in preds)
    ntext = norm(gold["text"])
    c.n_pred = len(preds)
    c.n_halluc = sum(1 for e in preds if norm(e["text"]) and norm(e["text"]) not in ntext)
    for key in g | p:
        t = key[0]
        m = min(g[key], p[key])
        c.tp[t] += m
        c.fp[t] += p[key] - m
        c.fn[t] += g[key] - m
    return c


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return pr, rc, f1


def aggregate(rows: list[ExampleCounts]) -> dict:
    tp, fp, fn = Counter(), Counter(), Counter()
    for r in rows:
        tp.update(r.tp)
        fp.update(r.fp)
        fn.update(r.fn)
    T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p, r, f = _prf(T, F, N)
    per_type = {}
    for t in ENTITY_TYPES:
        if tp[t] + fn[t] == 0:  # type absent from gold: not scored in macro
            continue
        tp_, fp_, fn_ = tp[t], fp[t], fn[t]
        pr, rc, f1 = _prf(tp_, fp_, fn_)
        per_type[t] = {"precision": pr, "recall": rc, "f1": f1, "support": tp_ + fn_}
    n_pred = sum(x.n_pred for x in rows)
    return {
        "n_examples": len(rows),
        "micro_precision": p,
        "micro_recall": r,
        "micro_f1": f,
        "macro_f1": sum(v["f1"] for v in per_type.values()) / len(per_type) if per_type else 0.0,
        "json_valid_rate": sum(x.valid_json for x in rows) / len(rows) if rows else 0.0,
        "hallucinated_span_rate": sum(x.n_halluc for x in rows) / n_pred if n_pred else 0.0,
        "per_type": per_type,
    }


def bootstrap_ci(rows: list[ExampleCounts], metric: str, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        vals.append(aggregate(sample)[metric])
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def evaluate(gold: list[dict], preds: dict[str, str], n_boot: int = 1000) -> dict:
    rows = [score_example(g, preds.get(g["id"])) for g in gold]
    out = {"all": aggregate(rows)}
    for m in ("micro_f1", "macro_f1"):
        out["all"][m + "_ci95"] = bootstrap_ci(rows, m, n=n_boot) if n_boot else None
    for src in sorted({r.source for r in rows if r.source}):
        out[src] = aggregate([r for r in rows if r.source == src])
    out["n_missing_predictions"] = sum(1 for g in gold if g["id"] not in preds)
    return out


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    gold = _read_jsonl(a.gold)
    preds = {r["id"]: r["raw"] for r in _read_jsonl(a.pred)}
    res = evaluate(gold, preds, n_boot=a.n_boot)
    s = json.dumps(res, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(s)
    a_ = res["all"]
    print(
        f"micro-F1 {a_['micro_f1']:.4f} {a_['micro_f1_ci95']}  macro-F1 {a_['macro_f1']:.4f}  "
        f"json-valid {a_['json_valid_rate']:.3f}  halluc {a_['hallucinated_span_rate']:.3f}  "
        f"missing {res['n_missing_predictions']}"
    )


if __name__ == "__main__":
    main()
