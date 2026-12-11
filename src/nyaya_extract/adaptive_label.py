"""Label text chunks with Adaptive Data (`datasets.adapt`) under a Blueprint, then fetch the results.

Blueprint = InLegalNER-style type definitions + verbatim/no-invention policy + gold few-shot examples
taken from InLegalNER *train* (never dev/test).

  python -m nyaya_extract.adaptive_label make  --in CHUNKS.jsonl --out data/adaptive/X/input.jsonl [--limit N]
  python -m nyaya_extract.adaptive_label launch --input data/adaptive/X/input.jsonl --name X [--estimate]
  python -m nyaya_extract.adaptive_label fetch  --dataset-id ID --input data/adaptive/X/input.jsonl --out data/adaptive/X/preds.jsonl

`fetch` writes {id, raw} rows (same format as run_model), so `score` can grade a pilot on dev directly.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from .build_sft import to_completion
from .schema import SYSTEM_PROMPT, TYPE_DEFINITIONS, user_prompt

ROOT = Path(__file__).resolve().parents[2]
FEWSHOT_SRC = ROOT / "data/eval/inlegalner_train.jsonl"

POLICY = """Policy (must follow):
1. Output only the JSON object, nothing else: no prose, no markdown fences, no reasoning.
2. Every "text" value must be copied character-for-character from the input, including odd spacing, OCR errors and capitalisation. Never correct, expand or normalise a span.
3. Never invent an entity that is not in the input. When unsure whether something is an entity, leave it out.
4. Do not rephrase, summarise or answer the input; only extract.
5. PRECEDENT includes the case name and its citation when they appear together. A case number inside a precedent is not a separate CASE_NUMBER.
6. In a preamble, the parties before "v." / "versus" are PETITIONER and those after are RESPONDENT; names inside the bench brackets "[... JJ.]" are JUDGE.
7. Label only specific named things. Do NOT label generic references: "the High Court", "trial Court", "Hon'ble Court" (no place name) are not COURT; "the Act", "Act of 1996", "the said Rules" are not STATUTE; "Petitioner No.1", "the appellant", "the respondents" are not PETITIONER/RESPONDENT.
8. A court is COURT only with its distinguishing name, e.g. "High Court of Kerala", "Supreme Court of India", "Sessions Court, Pune".
9. Short back-references to an earlier-cited case ("X (supra)", "Y's case") are not PRECEDENT.
10. DATE is a calendar date ("12.03.2015", "5th May, 2010"); a bare year or a time of day is not a DATE.
11. LAWYER is used only in preambles (counsel appearing). Counsel named inside judgment text ("Mr. Sibal argued") is OTHER_PERSON only if clearly a person in the case; otherwise leave it out."""


def blueprint(n_shots: int = 16, seed: int = 7) -> str:
    rows = [json.loads(l) for l in open(FEWSHOT_SRC, encoding="utf-8")]
    rng = random.Random(seed)
    # Prefer short, entity-dense examples; mix preamble and judgment.
    pool = [r for r in rows if 80 < len(r["text"]) < 500 and len(r["entities"]) >= 2]
    pre = [r for r in rows if r["source"] == "preamble" and len(r["text"]) < 900]
    shots = rng.sample(pool, n_shots - 2) + rng.sample(pre, 2)
    ex = "\n\n".join(f"Input:\n{r['text'].strip()}\nOutput:\n{to_completion(r['entities'])}" for r in shots)
    return (
        "You are a legal annotator labelling Indian court judgments for named-entity extraction.\n\n"
        + TYPE_DEFINITIONS + "\n\n" + POLICY + "\n\nExamples:\n\n" + ex
    )


def cmd_make(a) -> None:
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    if a.limit:
        rows = random.Random(0).sample(rows, min(a.limit, len(rows)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"row_id": r["id"], "prompt": SYSTEM_PROMPT + "\n\n" + user_prompt(r["text"])}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {a.out}")


def _blueprint(name: str) -> str:
    if name == "judgment":
        return blueprint()
    from .preamble_f import blueprint as preamble_blueprint

    return preamble_blueprint(name)


def cmd_launch(a) -> None:
    from .adaption_client import client, log, upload_file, wait_dataset

    c = client()
    ds = a.dataset_id or upload_file(a.input, f"{a.name}.jsonl")
    if not a.dataset_id:
        wait_dataset(ds, poll=10, timeout=1800)
    params = dict(
        column_mapping={"prompt": "prompt"},
        recipe_specification={"recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}},
        brand_controls={"blueprint": _blueprint(a.blueprint), "length": "minimal"},
        training_type="instruction_dataset",
        estimate=a.estimate,
        job_specification={"idempotency_key": f"{a.name}-adapt-v1"},
    )
    r = c.datasets.adapt(ds, **params)
    log("datasets.adapt", {"dataset_id": ds, **{k: v for k, v in params.items() if k != "brand_controls"}, "blueprint": a.blueprint, "blueprint_chars": len(params["brand_controls"]["blueprint"])}, r)
    print(json.dumps({"dataset_id": ds, **r.model_dump(mode="json", exclude={"blueprint"})}, indent=1))


def cmd_fetch(a) -> None:
    from .adaption_client import client, log

    c = client()
    data = c.datasets.download(a.dataset_id, file_format="jsonl").read()
    raw_path = Path(a.out).with_suffix(".download.jsonl")
    raw_path.write_bytes(data)
    rows = [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]
    log("datasets.download", {"dataset_id": a.dataset_id}, {"rows": len(rows), "columns": sorted(rows[0]) if rows else []})
    by_prompt = {json.loads(l)["prompt"]: json.loads(l)["row_id"] for l in open(a.input, encoding="utf-8")}
    n_ok = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            prompt = r.get("original_prompt") or r.get("prompt") or r.get("enhanced_prompt")
            rid = r.get("row_id") or by_prompt.get(prompt)
            comp = r.get("enhanced_completion") or r.get("completion")
            if rid is None:
                continue
            n_ok += 1
            f.write(json.dumps({"id": rid, "raw": comp}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} downloaded, {n_ok} mapped to ids -> {a.out}; columns: {sorted(rows[0]) if rows else []}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--in", dest="inp", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--limit", type=int)
    l = sp.add_parser("launch")
    l.add_argument("--input", required=True)
    l.add_argument("--name", required=True)
    l.add_argument("--dataset-id")
    l.add_argument("--estimate", action="store_true")
    l.add_argument("--blueprint", default="judgment", help="judgment (default) or preamble-v1 / -v2 / -v3")
    fe = sp.add_parser("fetch")
    fe.add_argument("--dataset-id", required=True)
    fe.add_argument("--input", required=True)
    fe.add_argument("--out", required=True)
    a = ap.parse_args()
    {"make": cmd_make, "launch": cmd_launch, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
