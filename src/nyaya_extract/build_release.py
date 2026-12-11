"""Assemble the release folders for Hugging Face and Kaggle (nothing is uploaded here).

  release/out/hf_model/     merged weights + tokenizer + README (model card) + adapter/ + ablations/ + DECISIONS.md + results/
  release/out/hf_dataset/   README (dataset card) + data/{adaptive_only,sc_consensus,hc_consensus,adaptive_preambles}.jsonl + reports/
  release/out/kaggle_model/ model-metadata.json + instance/ (same files as hf_model, framework=transformers)
  release/out/kaggle_dataset/ dataset-metadata.json + same files as hf_dataset

Refuses to build while either card still contains "TODO" unless --allow-todo (for a dry run).

Usage: python -m nyaya_extract.build_release --model-dir models/run_c [--allow-todo]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil

HF_MODEL_REPO = "pbasheerabad/nyaya-extract-qwen3.5-4b"
HF_DATASET_REPO = "pbasheerabad/nyaya-extract-silver-legal-ner"
KAGGLE_OWNER = "pavanbasheerabad"
KAGGLE_MODEL_SLUG = "nyaya-extract"
KAGGLE_DATASET_SLUG = "nyaya-extract-silver-legal-ner"
PUBLIC_BASE = "Qwen/Qwen3.5-4B"

DATA = {
    "adaptive_only": ("data/sft/e/final_gold.jsonl", "adaptive_data"),
    "sc_consensus": ("data/sft/b_final_gold.jsonl", None),
    "hc_consensus": ("data/sft/hc_final_gold.jsonl", None),
    "adaptive_preambles": ("data/sft/f/hc_pre_gated.jsonl", "adaptive_data_preamble_v1"),
}
_DECIDED = re.compile(r"_(\d{4})-\d\d-\d\d")  # High Court CNR ids end in the decision date
ABLATIONS_README = """# Ablation adapters (not the released model)

LoRA adapters on `Qwen/Qwen3.5-4B`, trained with Adaption AutoScientist on **Adaptive Data labels only**. No InLegalNER
training rows were used. The training data also holds 292 Supreme Court preambles labelled from official court records, and the two labelling Blueprints contain 24 InLegalNER-train few-shots (see the model card). They are published so that the Adaptive-Data-only results in the model card can be checked.

| Folder | Run | Training data | InLegalNER test micro-F1 |
|---|---|---|---|
| `f_strict_adapter/` | (f-strict), the number we quote | `adaptive_only` + `adaptive_preambles`, without rows decided in 2017 or later (12,042 rows) | 0.791 |
| `f_adapter/` | (f) | `adaptive_only` + `adaptive_preambles` (12,306 rows) | 0.797 |

Load with PEFT on the base model's `Qwen3_5ForConditionalGeneration` class, as `merge_adapter.py` in the GitHub repo
does; `AutoModelForCausalLM` silently ignores the adapter keys. Use the same prompt as the released model.
"""
ABLATION_ADAPTERS = {"f_adapter": "models/run_f/adapter", "f_strict_adapter": "models/run_fs/adapter"}
REPORTS = ["data/sft/b_consensus.report.json", "data/sft/hc_consensus.report.json",
           "data/sft/e/sc_a1_verified.report.json", "data/sft/e/hc_a1_verified.report.json"]
REPRODUCE = {  # Kaggle reproduce notebook inputs (InLegalNER-derived files are MIT, see notice)
    "data/eval/test_subset500.jsonl": "test_subset500.jsonl",
    "data/eval/test_subset500_pred_mlx.jsonl": "test_subset500_pred_mlx.jsonl",
    "data/eval/inlegalner_test.jsonl": "inlegalner_test_full.jsonl",
    "runs/run_c/test.jsonl": "predictions/test_nyaya_extract.jsonl",
    "runs/b1_qwen35_4b_base/test.jsonl": "predictions/test_b1_qwen35_4b_base.jsonl",
    "runs/b2_qwen35_397b_defs/test.jsonl": "predictions/test_b2_qwen35_397b_defs.jsonl",
}
INLEGALNER_NOTICE = """test_subset500.jsonl and inlegalner_test_full.jsonl are converted from the InLegalNER test split
(https://huggingface.co/datasets/opennyaiorg/InLegalNER), Kalamkar et al., "Named Entity Recognition in
Indian court judgments", NLLP 2022. Licence: MIT. Redistributed here only so the Kaggle reproduce notebook
can score models without a gated download.
"""
RESULTS = {  # released alongside the model so every table number can be re-checked
    "test_nyaya_extract.json": "runs/run_c/test_metrics.json",
    "test_b1_qwen35_4b_base.json": "runs/b1_qwen35_4b_base/test_metrics.json",
    "test_b1_qwen35_4b_defs.json": "runs/b1_qwen35_4b_defs/test_metrics.json",
    "test_b2_qwen35_397b_defs.json": "runs/b2_qwen35_397b_defs/test_metrics.json",
    **{f"dev_run_{r}.json": f"runs/run_{r}/dev_metrics.json" for r in ("a", "a2", "b", "c", "d", "e", "f", "fs")},
    **{f"test_run_{r}.json": f"runs/run_{r}/test_metrics.json" for r in ("e", "f", "fs")},
    "compare_f_test.json": "runs/compare_f_test.json",
    "compare_fs_test.json": "runs/compare_fs_test.json",
    "test_predictions_nyaya_extract.jsonl": "runs/run_c/test.jsonl",
}


def _copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) or os.path.islink(dst):
        os.remove(dst)
    if src.endswith(".safetensors"):
        os.link(src, dst)  # hard link: 8.5 GB, no second copy on disk
    else:
        shutil.copy2(src, dst)


def _card_ok(path: str, allow: bool) -> None:
    if "TODO" in open(path, encoding="utf-8").read() and not allow:
        raise SystemExit(f"{path} still has TODO markers; fill them or pass --allow-todo for a dry run")


def build_model(model_dir: str, out: str, allow: bool) -> None:
    card = "release/hf_model/README.md"
    _card_ok(card, allow)
    m = os.path.join(out, "hf_model")
    shutil.rmtree(m, ignore_errors=True)
    for f in os.listdir(os.path.join(model_dir, "merged")):
        _copy(os.path.join(model_dir, "merged", f), os.path.join(m, f))
    ad = os.path.join(m, "adapter")
    for f in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        _copy(os.path.join(model_dir, "adapter", f), os.path.join(ad, f))
    cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
    cfg["base_model_name_or_path"] = PUBLIC_BASE  # AutoScientist writes its internal mirror name
    json.dump(cfg, open(os.path.join(ad, "adapter_config.json"), "w"), indent=2)
    for name, src in ABLATION_ADAPTERS.items():  # LoRA adapters of the Adaptive-Data-only ablations (not the release)
        if not os.path.exists(os.path.join(src, "adapter_model.safetensors")):
            print(f"  (skipping missing ablation adapter {src})")
            continue
        dst = os.path.join(m, "ablations", name)
        for f in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
            _copy(os.path.join(src, f), os.path.join(dst, f))
        cfg = json.load(open(os.path.join(dst, "adapter_config.json")))
        cfg["base_model_name_or_path"] = PUBLIC_BASE
        json.dump(cfg, open(os.path.join(dst, "adapter_config.json"), "w"), indent=2)
    if os.path.isdir(os.path.join(m, "ablations")):
        with open(os.path.join(m, "ablations", "README.md"), "w") as f:
            f.write(ABLATIONS_README)
    _copy(card, os.path.join(m, "README.md"))
    _copy("runs/DECISIONS.md", os.path.join(m, "DECISIONS.md"))
    for png in sorted(glob.glob("release/visualize/*.png")):  # Adaption Visualize charts, linked from the card
        _copy(png, os.path.join(m, "visualize", os.path.basename(png)))
    for name, src in RESULTS.items():
        if os.path.exists(src):
            _copy(src, os.path.join(m, "results", name))
        else:
            print(f"  (skipping missing result {src})")
    k = os.path.join(out, "kaggle_model")
    shutil.rmtree(k, ignore_errors=True)
    body = open(card, encoding="utf-8").read().split("---", 2)[2].strip()
    os.makedirs(os.path.join(k, "instance"))
    json.dump({"ownerSlug": KAGGLE_OWNER, "title": "Nyaya-Extract", "slug": KAGGLE_MODEL_SLUG,
               "subtitle": "Indian court judgments → legal entities as JSON (Qwen3.5-4B fine-tune)",
               "isPrivate": False, "description": body, "publishTime": "", "provenanceSources": ""},
              open(os.path.join(k, "model-metadata.json"), "w"), indent=2)
    json.dump({"ownerSlug": KAGGLE_OWNER, "modelSlug": KAGGLE_MODEL_SLUG, "instanceSlug": "4b",
               "framework": "transformers", "overview": "Merged bf16 weights of Nyaya-Extract-4B (LoRA on Qwen3.5-4B).",
               "usage": body, "licenseName": "Apache 2.0", "fineTunable": True, "trainingData": [],
               "modelInstanceType": "ExternalVariant", "baseModelInstanceId": 0,
               "externalBaseModelUrl": f"https://huggingface.co/{PUBLIC_BASE}"},
              open(os.path.join(k, "instance", "model-instance-metadata.json"), "w"), indent=2)
    for root, _, files in os.walk(m):
        for f in files:
            src = os.path.join(root, f)
            rel = os.path.relpath(src, m)
            if rel != "README.md" and not rel.startswith("ablations"):  # ablation adapters are on HF only
                _copy(src, os.path.join(k, "instance", rel))
    print(f"model -> {m} and {k}")


def build_dataset(out: str, allow: bool) -> None:
    card = "release/hf_dataset/README.md"
    _card_ok(card, allow)
    d = os.path.join(out, "hf_dataset")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "data"))
    for name, (src, default_source) in DATA.items():
        n = 0
        with open(os.path.join(d, "data", f"{name}.jsonl"), "w", encoding="utf-8") as fo:
            for line in open(src, encoding="utf-8"):
                r = json.loads(line)
                r.setdefault("label_source", default_source)
                m_ = _DECIDED.search(r.get("doc") or r["id"])
                r["decided_2017_or_later"] = bool(m_ and int(m_.group(1)) >= 2017)
                r["entities"] = [{"type": e["type"], "text": e["text"]} for e in r["entities"]]
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        print(f"  {name}: {n} rows")
    for rp in REPORTS:
        _copy(rp, os.path.join(d, "reports", os.path.basename(rp)))
    _copy(card, os.path.join(d, "README.md"))
    k = os.path.join(out, "kaggle_dataset")
    shutil.rmtree(k, ignore_errors=True)
    shutil.copytree(d, k)
    rp = os.path.join(k, "reproduce")
    for f in ("__init__.py", "schema.py", "score.py", "compare.py"):
        _copy(os.path.join("src/nyaya_extract", f), os.path.join(rp, "nyaya_extract", f))
    for src, dst in REPRODUCE.items():
        _copy(src, os.path.join(rp, dst))
    with open(os.path.join(rp, "LICENSE-InLegalNER.txt"), "w") as f:
        f.write(INLEGALNER_NOTICE)
    json.dump({"title": "Nyaya-Extract silver legal NER (Indian judgments)",
               "id": f"{KAGGLE_OWNER}/{KAGGLE_DATASET_SLUG}",
               "subtitle": "Indian SC/HC judgment passages labelled with Adaption Adaptive Data",
               "description": open(card, encoding="utf-8").read().split("---", 2)[2].strip(),
               "licenses": [{"name": "CC-BY-4.0"}]},
              open(os.path.join(k, "dataset-metadata.json"), "w"), indent=2)
    print(f"dataset -> {d} and {k}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/run_c")
    ap.add_argument("--out", default="release/out")
    ap.add_argument("--allow-todo", action="store_true")
    a = ap.parse_args()
    build_model(a.model_dir, a.out, a.allow_todo)
    build_dataset(a.out, a.allow_todo)


if __name__ == "__main__":
    main()
