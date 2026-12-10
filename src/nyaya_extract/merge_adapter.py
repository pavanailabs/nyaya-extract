"""Download an AutoScientist result and produce merged bf16 safetensors weights for release + MLX eval.

Usage:
  python -m nyaya_extract.merge_adapter --experiment <id> --out models/nyaya-extract-4b
  python -m nyaya_extract.merge_adapter --adapter path/to/peft_adapter --base Qwen/Qwen3.5-4B --out models/x
Writes <out>/adapter (PEFT, as downloaded) and <out>/merged (full weights + tokenizer).
"""

from __future__ import annotations

import argparse
import io
import os
import tarfile
import zipfile
from pathlib import Path


def download(experiment: str, dest: Path) -> Path:
    from .adaption_client import client, log

    c = client()
    run = c.autoscientist.get(experiment)
    log("autoscientist.get", {"experiment_id": experiment}, run)
    if not run.download_available:
        raise SystemExit(f"download not available yet (status={run.status})")
    resp = c.autoscientist.download(experiment)
    data = resp.read()
    log("autoscientist.download", {"experiment_id": experiment}, {"bytes": len(data)})
    dest.mkdir(parents=True, exist_ok=True)
    if data[:4] == b"\x28\xb5\x2f\xfd":  # zstd magic: AutoScientist ships a .tar.zst
        import zstandard

        data = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
    buf = io.BytesIO(data)
    if zipfile.is_zipfile(buf):
        zipfile.ZipFile(buf).extractall(dest)
    else:
        buf.seek(0)
        try:
            tarfile.open(fileobj=buf).extractall(dest, filter="data")
        except tarfile.ReadError:
            (dest / "artifact.bin").write_bytes(data)
    # Locate the folder holding adapter_config.json (LoRA) first, else config.json (full weights).
    dirs = [dest, *[p for p in dest.rglob("*") if p.is_dir()]]
    for marker in ("adapter_config.json", "config.json"):
        for p in dirs:
            if (p / marker).exists():
                return p
    raise SystemExit(f"no adapter/model config found under {dest}: {[str(x) for x in dest.rglob('*')][:20]}")


def merge(adapter_dir: Path, base: str, out: Path) -> None:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    # Load the checkpoint's own architecture (Qwen3.5 = Qwen3_5ForConditionalGeneration). AutoModelForCausalLM
    # would give the text-only class whose module paths differ, and PEFT then silently skips every LoRA weight.
    src = adapter_dir if not (adapter_dir / "adapter_config.json").exists() else base
    cls = getattr(transformers, AutoConfig.from_pretrained(src).architectures[0])
    model = cls.from_pretrained(src, dtype=torch.bfloat16)
    if src == base:
        probe = next(n for n, _ in model.named_parameters() if n.endswith("mlp.down_proj.weight"))
        before = dict(model.named_parameters())[probe].detach().clone()
        pm = PeftModel.from_pretrained(model, adapter_dir)
        n_lora_b = [p for n, p in pm.named_parameters() if "lora_B" in n]
        if not n_lora_b or all(float(p.abs().max()) == 0 for p in n_lora_b):
            raise SystemExit("adapter weights did not load (all lora_B are zero): module path mismatch")
        model = pm.merge_and_unload()
        delta = float((dict(model.named_parameters())[probe].float() - before.float()).abs().max())
        if delta == 0:
            raise SystemExit(f"merge changed nothing on {probe}")
        print(f"merge ok: max|delta| on {probe} = {delta:.3e}")
    model.save_pretrained(out, safe_serialization=True)
    for f in ("chat_template.jinja", "preprocessor_config.json", "processor_config.json"):
        if (adapter_dir / f).exists():
            (out / f).write_bytes((adapter_dir / f).read_bytes())
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print(f"merged -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment")
    ap.add_argument("--adapter")
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    adapter = Path(a.adapter) if a.adapter else download(a.experiment, out / "adapter")
    merge(adapter, a.base, out / "merged")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
