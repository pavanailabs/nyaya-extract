"""Upload an SFT file as a raw dataset and launch an AutoScientist run on it.

Same settings as run (a): Qwen/Qwen3.5-4B, instruction tuning, max_iterations=2.
Every call is logged to runs/adaption_log.jsonl.

Usage: python -m nyaya_extract.train --sft data/sft/b_adaption.jsonl --name nyaya-b-adaption
"""

from __future__ import annotations

import argparse
import json

from .adaption_client import client, log, upload_file, wait_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--hparams", help="JSON file of fixed hyperparameters (skips the search; use --iterations 1)")
    a = ap.parse_args()
    ds = upload_file(a.sft, f"{a.name}.jsonl", raw_mapping={"prompt": "prompt", "completion": "completion"})
    st = wait_dataset(ds)
    print("dataset", ds, st.get("status") if isinstance(st, dict) else st)
    params = dict(dataset_id=ds, model=a.model, training_method="instruction",
                  max_iterations=a.iterations, idempotency_key=f"{a.name}-qwen35-4b-v1")
    if a.hparams:
        params["hyperparams"] = json.load(open(a.hparams, encoding="utf-8"))
    exp = client().autoscientist.create(**params)
    log("autoscientist.create", params, exp)
    d = exp.model_dump() if hasattr(exp, "model_dump") else exp
    print(json.dumps(d, default=str, indent=1)[:800])


if __name__ == "__main__":
    main()
