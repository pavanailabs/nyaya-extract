"""Generate reproduce.ipynb + kernel-metadata.json for the Kaggle reproduce notebook.

Usage: python kaggle/reproduce/make_notebook.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER = "pavanbasheerabad"
DATASET = f"{OWNER}/nyaya-extract-silver-legal-ner"
MODEL = f"{OWNER}/nyaya-extract/transformers/4b"

cells = [
    ("md", """# Nyaya-Extract-4B: reproduce the headline result

This notebook re-runs, on a fresh Kaggle GPU, the main claim of
[Nyaya-Extract-4B](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b):
**fine-tuning Qwen3.5-4B with Adaption AutoScientist takes it from about 0.30 to about 0.89 strict micro-F1 on the expert-labelled, time-split InLegalNER test set.**

What it does:
1. Runs the **released model** and the **untuned base model** (`Qwen/Qwen3.5-4B`, same prompt) on a fixed, stratified **500-row subset** of InLegalNER test. This takes about 1–2 h on a T4. The full 4,501 rows would take about 8 h.
2. Scores both with the project's scorer and a paired, document-level bootstrap.
3. Checks that this GPU run matches the reported run (Apple MLX) on the same 500 rows.
4. Re-scores the **released predictions for all 4,501 test rows**, to reproduce the headline table.

Inputs:
- The Kaggle model `nyaya-extract`.
- The Kaggle dataset `nyaya-extract-silver-legal-ner`. Its `reproduce/` folder holds the scorer code, the test subset and the released predictions.

The InLegalNER test rows are © their authors, MIT licence (Kalamkar et al., 2022)."""),
    ("code", """import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.0", "accelerate"], check=True)"""),
    ("code", """import glob, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = glob.glob("/kaggle/input/**/reproduce/nyaya_extract", recursive=True)[0].rsplit("/nyaya_extract", 1)[0]
sys.path.insert(0, DATA)
from nyaya_extract.schema import SYSTEM_PROMPT
from nyaya_extract.score import evaluate
from nyaya_extract.compare import paired_bootstrap

MODEL = os.path.dirname(glob.glob("/kaggle/input/**/model.safetensors", recursive=True)[0])
BASE = "Qwen/Qwen3.5-4B"
RUN_BASELINE = True     # set False to skip the untuned model (saves ~half the time)
BATCH, MAX_NEW = 10, 1536
print("data:", DATA, "\\nmodel:", MODEL)
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
gold = read(f"{DATA}/test_subset500.jsonl")
print(len(gold), "test rows in the subset")"""),
    ("code", """def generate(model, tok, prompts):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
    return tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

def run(model_id, rows, out_path):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto").eval()
    rows = sorted(rows, key=lambda r: len(r["text"]))  # less padding; order does not affect scores
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as out:
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            prompts = [tok.apply_chat_template([{"role": "user", "content": SYSTEM_PROMPT + "\\n\\nText:\\n" + r["text"]}],
                                               add_generation_prompt=True, tokenize=False, enable_thinking=False) for r in chunk]
            try:
                texts = generate(model, tok, prompts)
            except torch.OutOfMemoryError:  # long preambles + a rambling untuned model: retry one row at a time
                torch.cuda.empty_cache()
                texts = [t for p in prompts for t in generate(model, tok, [p])]
            for r, t in zip(chunk, texts):
                out.write(json.dumps({"id": r["id"], "raw": t}, ensure_ascii=False) + "\\n")
            if (i // BATCH) % 10 == 0:
                print(f"{i + len(chunk)}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f}s -> {out_path}")

run(MODEL, gold, "pred_nyaya_extract.jsonl")
if RUN_BASELINE:
    run(BASE, gold, "pred_base.jsonl")"""),
    ("code", """def show(name, m):
    a = m["all"]
    print(f"{name:34s} micro-F1 {a['micro_f1']:.3f}  (95% CI {a['micro_f1_ci95'][0]:.3f}-{a['micro_f1_ci95'][1]:.3f})"
          f"  macro-F1 {a['macro_f1']:.3f}  valid-JSON {a['json_valid_rate']:.3f}  hallucinated {a['hallucinated_span_rate']:.4f}")

preds = lambda p: {r["id"]: r["raw"] for r in read(p)}
tuned = preds("pred_nyaya_extract.jsonl")
show("Nyaya-Extract-4B (this run, GPU)", evaluate(gold, tuned))
if RUN_BASELINE:
    base = preds("pred_base.jsonl")
    show("Qwen3.5-4B untuned (this run, GPU)", evaluate(gold, base))
    d = paired_bootstrap(gold, base, tuned, n=2000, seed=0)
    print(f"\\ngain over untuned base: {d['f1_b'] - d['f1_a']:+.3f}  "
          f"(paired document bootstrap, 95% CI {-d['delta_ci95'][1]:+.3f} to {-d['delta_ci95'][0]:+.3f}, {d['n_docs']} documents)")"""),
    ("md", """## Same run as reported?

The reported numbers came from Apple MLX inference. Here the same 500 rows run through PyTorch/CUDA.
Numerical differences between the two backends can change a handful of greedy decodes, so expect a small difference. The paired CI below should contain 0."""),
    ("code", """mlx = preds(f"{DATA}/test_subset500_pred_mlx.jsonl")
show("Nyaya-Extract-4B (reported, MLX)", evaluate(gold, mlx))
d = paired_bootstrap(gold, mlx, tuned, n=2000, seed=0)
print(f"GPU - MLX: {d['f1_b'] - d['f1_a']:+.4f}  (95% CI {-d['delta_ci95'][1]:+.4f} to {-d['delta_ci95'][0]:+.4f})")"""),
    ("md", "## Headline table from the released full-test predictions (4,501 rows)"),
    ("code", """full_gold = read(f"{DATA}/inlegalner_test_full.jsonl")
for name, f in [("Qwen3.5-4B untuned", "test_b1_qwen35_4b_base.jsonl"),
                ("Qwen3.5-397B zero-shot (+type defs)", "test_b2_qwen35_397b_defs.jsonl"),
                ("Nyaya-Extract-4B", "test_nyaya_extract.jsonl")]:
    show(name, evaluate(full_gold, preds(f"{DATA}/predictions/{f}")))"""),
]


def nb_cell(kind, src):
    c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [nb_cell(k, s) for k, s in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(HERE, "reproduce.ipynb"), "w"), indent=1)
json.dump({"id": f"{OWNER}/nyaya-extract-reproduce-the-headline-result", "title": "Nyaya-Extract: reproduce the headline result",
           "code_file": "reproduce.ipynb", "language": "python", "kernel_type": "notebook", "is_private": False,
           "enable_gpu": True, "enable_internet": True, "dataset_sources": [DATASET],
           "model_sources": [f"{MODEL}/1"], "competition_sources": [], "kernel_sources": []},
          open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=1)
print("wrote reproduce.ipynb and kernel-metadata.json")
