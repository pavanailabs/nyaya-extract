"""Generate predictions for a gold JSONL with one of several backends; writes {id, raw} JSONL.

Backends:
  mlx      local Apple-silicon inference with mlx-lm (base model or a merged/fused fine-tune), greedy
  adaption hosted model via the Adaption chat-completions API (large zero-shot baseline B2)
  hf       transformers on CUDA (used by the Kaggle reproduce notebook)

Resumable: ids already present in --out are skipped.
Usage: python -m nyaya_extract.run_model --backend mlx --model Qwen/Qwen3.5-4B --gold data/eval/inlegalner_dev.jsonl --out runs/b1/dev.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from .schema import SYSTEM_PROMPT, TYPE_DEFINITIONS, user_prompt

MAX_NEW = 1536


PROMPT_VARIANT = "base"


def messages(text: str) -> list[dict]:
    # "base": the exact single-turn prompt the SFT rows use. "defs": base + annotation-guideline type
    # definitions, a stronger prompt for zero-shot baselines so they are not judged on unknown conventions.
    head = SYSTEM_PROMPT if PROMPT_VARIANT == "base" else SYSTEM_PROMPT + "\n\n" + TYPE_DEFINITIONS
    return [{"role": "user", "content": head + "\n\n" + user_prompt(text)}]


def run_mlx(model_id: str, rows: list[dict], out, batch: int, adapter: str | None) -> None:
    from mlx_lm import batch_generate, load

    import mlx.core as mx

    model, tok = load(model_id, adapter_path=adapter)

    def gen(chunk: list[dict]) -> list[str]:
        prompts = [
            tok.apply_chat_template(messages(r["text"]), add_generation_prompt=True, enable_thinking=False)
            for r in chunk
        ]
        try:
            return batch_generate(model, tok, prompts, max_tokens=MAX_NEW, verbose=False).texts
        except RuntimeError as e:  # Metal OOM on long/degenerate batches: free memory, split and retry
            if "Memory" not in str(e) or len(chunk) == 1:
                raise
            mx.clear_cache()
            h = len(chunk) // 2
            return gen(chunk[:h]) + gen(chunk[h:])
        finally:
            mx.clear_cache()

    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        t0 = time.time()
        for r, txt in zip(chunk, gen(chunk)):
            out.write(json.dumps({"id": r["id"], "raw": txt}, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i + len(chunk)}/{len(rows)}  {time.time() - t0:.1f}s/batch", file=sys.stderr, flush=True)


def run_adaption(model_id: str, rows: list[dict], out, workers: int) -> None:
    from .adaption_client import client

    c = client()

    def one(r):
        for attempt in range(5):
            try:
                resp = c.chat.completions.create(
                    model=model_id, messages=messages(r["text"]), temperature=0, max_tokens=MAX_NEW,
                    reasoning_effort="none",
                )
                return r["id"], resp.choices[0].message.content
            except Exception as e:  # noqa: BLE001 - retry transient API errors
                if attempt == 4:
                    return r["id"], f"__ERROR__ {e}"
                time.sleep(2**attempt)

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for rid, txt in ex.map(one, rows):
            out.write(json.dumps({"id": rid, "raw": txt}, ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0:
                out.flush()
                print(f"{done}/{len(rows)}", file=sys.stderr, flush=True)


def run_hf(model_id: str, rows: list[dict], out, batch: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        prompts = [
            tok.apply_chat_template(messages(r["text"]), add_generation_prompt=True, tokenize=False, enable_thinking=False)
            for r in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for r, txt in zip(chunk, texts):
            out.write(json.dumps({"id": r["id"], "raw": txt}, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i + len(chunk)}/{len(rows)}", file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "adaption", "hf"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prompt", choices=["base", "defs"], default="base")
    a = ap.parse_args()
    global PROMPT_VARIANT
    PROMPT_VARIANT = a.prompt
    rows = [json.loads(l) for l in open(a.gold, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    rows = [r for r in rows if r["id"] not in done]
    # Sort by length so batches pad less (mlx/hf); order does not matter for scoring.
    rows.sort(key=lambda r: len(r["text"]))
    print(f"{len(rows)} to do ({len(done)} already done)", file=sys.stderr)
    with open(a.out, "a", encoding="utf-8") as out:
        if a.backend == "mlx":
            run_mlx(a.model, rows, out, a.batch, a.adapter)
        elif a.backend == "adaption":
            run_adaption(a.model, rows, out, a.workers)
        else:
            run_hf(a.model, rows, out, a.batch)


if __name__ == "__main__":
    main()
