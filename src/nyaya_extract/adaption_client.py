"""Thin wrapper over the `adaption` SDK: one client, every call logged to runs/adaption_log.jsonl.

The log is evidence for the "use of Adaptive Data / AutoScientist" criterion, so log every platform call.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

import httpx
from adaption import Adaption
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "runs" / "adaption_log.jsonl"

load_dotenv(ROOT / ".env")


def client() -> Adaption:
    return Adaption()


def log(op: str, params: dict, result) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(result, "model_dump"):
        result = result.model_dump(mode="json")
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "op": op, "params": params, "result": result}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def upload_file(path: str | Path, name: str, *, raw_mapping: dict | None = None) -> str:
    """Upload a local file as a new dataset. With raw_mapping, ingest as a raw trainable dataset."""
    path = Path(path)
    fmt = path.suffix.lstrip(".")
    c = client()
    source: dict = {"name": name, "file_format": fmt}
    if raw_mapping:
        source |= {"processing_mode": "raw", "column_mapping": raw_mapping}
    r = c.datasets.create(source=source)
    log("datasets.create", {"source": source, "file": str(path)}, r)
    ui = r.upload_instructions
    with open(path, "rb") as f:
        resp = httpx.request(ui.method, ui.url, content=f.read(), timeout=600)
    resp.raise_for_status()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    done = c.datasets.upload.complete_by_id(r.dataset_id, file_size_bytes=path.stat().st_size, sha256=sha)
    log("datasets.upload.complete", {"dataset_id": r.dataset_id, "s3_key": ui.s3_key}, done)
    return r.dataset_id


def wait_dataset(dataset_id: str, *, poll: int = 15, timeout: int = 3600) -> dict:
    c = client()
    t0 = time.time()
    while True:
        try:
            s = c.datasets.get_status(dataset_id).model_dump(mode="json")
        except Exception as e:  # noqa: BLE001 - transient network errors must not end the wait
            print(f"[{int(time.time() - t0)}s] {dataset_id}: status check failed ({type(e).__name__}), retrying", flush=True)
            time.sleep(poll)
            continue
        state = str(s.get("status", "")).lower()
        print(f"[{int(time.time() - t0)}s] {dataset_id}: {state}", flush=True)
        if state in {"ready", "completed", "succeeded", "failed", "error", "awaiting_input"} or time.time() - t0 > timeout:
            log("datasets.get_status", {"dataset_id": dataset_id}, s)
            return s
        time.sleep(poll)
