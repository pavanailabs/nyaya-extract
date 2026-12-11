"""Ablation (f): a separate Adaptive Data Blueprint for preambles (pre-registered in runs/DECISIONS.md, 2026-12-11 13:04).

  python -m nyaya_extract.preamble_f pilot-make --version v1 --seed 13      # 100 InLegalNER-train preambles -> input + gold
  python -m nyaya_extract.adaptive_label launch --blueprint preamble-v1 --input data/adaptive/f_pilot_v1/input.jsonl --name f_pilot_v1
  python -m nyaya_extract.adaptive_label fetch ...  --out data/adaptive/f_pilot_v1/preds.jsonl
  python -m nyaya_extract.preamble_f pilot-score --version v1               # gated F1 on all 100 rows + keep rate

Gates (fixed by the pre-registration, identical in pilot and full run):
  1. verify.check: valid JSON, known types, every span verbatim in the input
  2. drop entities whose type is not one of the 5 preamble types
  3. drop the row if it has no PETITIONER or no RESPONDENT
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from .build_sft import to_completion
from .schema import SYSTEM_PROMPT, user_prompt
from .verify import check

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/eval/inlegalner_train.jsonl"
PREAMBLE_TYPES = ("COURT", "PETITIONER", "RESPONDENT", "JUDGE", "LAWYER")
SHOT_SEED, N_SHOTS = 7, 8

PREAMBLE_POLICY_V1 = """You are labelling the PREAMBLE (header) of an Indian court judgment: the part before the judgment text begins.
It usually holds the court name, case number, parties with their addresses, the bench, the counsel appearing, and dates.

Label ONLY these 5 types. Every other kind of thing in a preamble is left unlabelled.
COURT: the full name of the court as written, e.g. "High Court Of Kerala At Ernakulam", "Madurai Bench Of Madras High Court", "Metropolitan Magistrate, Dwarka Courts". Not "the court" or "this Hon'ble Court".
PETITIONER: each named petitioner / appellant / applicant / plaintiff / complainant of THIS case, e.g. "State", "Afroj Ali", "M/s. ABC Pvt. Ltd.". One entity per party.
RESPONDENT: each named respondent / opposite party / accused / defendant of THIS case. One entity per party.
JUDGE: each judge on the bench, name only.
LAWYER: each counsel appearing, name only. Look in blocks such as "For the Petitioner(s):", "For Appellant:", "Counsel for the respondents", "Advocate", "Sr. Advocate", "learned counsel", "APP", "Govt. Pleader". One entity per name, including every name in a long list.

Do NOT label in a preamble (these are never annotated there):
- dates, case numbers, FIR numbers, police stations, places, addresses, statutes, sections or provisions;
- parents, spouses and guardians ("S/o Sh. Sarjan Ali", "W/o ...", "D/o ...") - they are not parties;
- generic role words ("Petitioner", "Respondent No.2", "the appellant", "Accused") and designations on their own.

Span rules:
1. Copy each span character-for-character from the input (keep odd spacing, OCR errors and capitalisation). Never correct or expand.
2. Leave out honorifics and titles: Mr., Ms., Mrs., Sh., Shri, Smt., Kum., Dr., Adv., Hon'ble, Justice, Mr. Justice, and suffixes such as "J.", "C.J.", "Advocate", "Sr. Adv.".
3. Leave out co-party tails: "& Ors.", "and others", "and another", "Anr.", "etc.".
4. Leave out addresses and parentage that follow a party name ("Afroj Ali, S/o ..., R/o ..." -> "Afroj Ali").
5. Output only the JSON object {"entities": [...]} in order of appearance, nothing else."""

BLUEPRINTS = {"preamble-v1": PREAMBLE_POLICY_V1}


def _train_preambles() -> list[dict]:
    return [r for r in (json.loads(l) for l in open(TRAIN, encoding="utf-8")) if r["source"] == "preamble"]


def shots() -> list[dict]:
    pre = [r for r in _train_preambles() if len(r["text"]) < 1500]
    return random.Random(SHOT_SEED).sample(pre, N_SHOTS)


def blueprint(version: str) -> str:
    ex = "\n\n".join(f"Input:\n{r['text'].strip()}\nOutput:\n{to_completion(r['entities'])}" for r in shots())
    return BLUEPRINTS[version] + "\n\nExamples:\n\n" + ex


def gate(row: dict, raw: str | None) -> list[dict] | None:
    ents, _, _ = check(row, raw)
    if ents is None:
        return None
    ents = [e for e in ents if e["type"] in PREAMBLE_TYPES]
    types = {e["type"] for e in ents}
    if "PETITIONER" not in types or "RESPONDENT" not in types:
        return None
    return ents


def cmd_pilot_make(a) -> None:
    out = ROOT / f"data/adaptive/f_pilot_{a.version}"
    used = {r["id"] for r in shots()}
    for p in sorted((ROOT / "data/adaptive").glob("f_pilot_*/gold.jsonl")):  # earlier pilots: keep samples disjoint
        if p.parent != out:
            used |= {json.loads(l)["id"] for l in open(p, encoding="utf-8")}
    pool = [r for r in _train_preambles() if r["id"] not in used]
    rows = random.Random(a.seed).sample(pool, 100)
    os.makedirs(out, exist_ok=True)
    with open(out / "input.jsonl", "w", encoding="utf-8") as fi, open(out / "gold.jsonl", "w", encoding="utf-8") as fg:
        for r in rows:
            fi.write(json.dumps({"row_id": r["id"], "prompt": SYSTEM_PROMPT + "\n\n" + user_prompt(r["text"])}, ensure_ascii=False) + "\n")
            fg.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} train preambles (excluded {len(used)} used ids) -> {out}")


def cmd_pilot_score(a) -> None:
    from .score import evaluate

    d = ROOT / f"data/adaptive/f_pilot_{a.version}"
    gold = [json.loads(l) for l in open(d / "gold.jsonl", encoding="utf-8")]
    raw = {r["id"]: r["raw"] for r in (json.loads(l) for l in open(d / "preds.jsonl", encoding="utf-8"))}
    gated, kept = {}, 0
    for g in gold:
        ents = gate(g, raw.get(g["id"]))
        kept += ents is not None
        gated[g["id"]] = to_completion(ents or [])  # a gated-out row counts as an empty prediction
    m_gated, m_raw = evaluate(gold, gated)["all"], evaluate(gold, raw)["all"]
    res = {"version": a.version, "n": len(gold), "keep_rate": kept / len(gold),
           "gated_micro_f1": m_gated["micro_f1"], "gated_micro_f1_ci95": m_gated["micro_f1_ci95"],
           "gated_precision": m_gated.get("micro_precision"), "gated_recall": m_gated.get("micro_recall"),
           "raw_micro_f1": m_raw["micro_f1"], "missing_preds": sum(g["id"] not in raw for g in gold),
           "per_type": evaluate(gold, gated)["preamble"]["per_type"], "go": m_gated["micro_f1"] >= 0.60}
    (d / "score.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_type"}, indent=1))
    for t, v in res["per_type"].items():
        print(f"  {t:11s} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  n {v['support']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("pilot-make")
    m.add_argument("--version", required=True)
    m.add_argument("--seed", type=int, required=True)
    s = sp.add_parser("pilot-score")
    s.add_argument("--version", required=True)
    a = ap.parse_args()
    {"pilot-make": cmd_pilot_make, "pilot-score": cmd_pilot_score}[a.cmd](a)


if __name__ == "__main__":
    main()
