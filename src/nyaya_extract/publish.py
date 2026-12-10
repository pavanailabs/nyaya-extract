"""Upload the assembled release (from build_release) to Hugging Face and Kaggle.

Private by default. Pass --public only when the cards are final; Kaggle models/datasets are created
private and can be made public from their settings page (or by re-running with --public on HF).

Usage:
  python -m nyaya_extract.publish --hf            # model + dataset repos on HF (private)
  python -m nyaya_extract.publish --kaggle        # model + instance + dataset on Kaggle (private)
  python -m nyaya_extract.publish --hf --public   # make HF repos public
"""

from __future__ import annotations

import argparse
import os
import subprocess

from dotenv import load_dotenv

from .build_release import HF_DATASET_REPO, HF_MODEL_REPO

OUT = "release/out"


def hf(public: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    for repo, kind, folder in ((HF_MODEL_REPO, "model", "hf_model"), (HF_DATASET_REPO, "dataset", "hf_dataset")):
        api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
        api.update_repo_settings(repo, repo_type=kind, private=not public)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=os.path.join(OUT, folder),
                          commit_message="Nyaya-Extract release")
        print(f"HF {kind}: https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo} ({'public' if public else 'private'})")


def kaggle() -> None:
    def run(*args: str) -> None:
        print("$ kaggle", " ".join(args))
        subprocess.run(["kaggle", *args], check=True)

    run("models", "create", "-p", os.path.join(OUT, "kaggle_model"))
    run("models", "instances", "create", "-p", os.path.join(OUT, "kaggle_model", "instance"), "--dir-mode", "tar")
    run("datasets", "create", "-p", os.path.join(OUT, "kaggle_dataset"), "--dir-mode", "zip")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--kaggle", action="store_true")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    load_dotenv(".env")
    if a.public:
        for f in ("hf_model/README.md", "hf_dataset/README.md"):
            if "TODO" in open(os.path.join(OUT, f), encoding="utf-8").read():
                raise SystemExit(f"refusing --public: {f} still has TODO markers")
    if a.hf:
        hf(a.public)
    if a.kaggle:
        kaggle()


if __name__ == "__main__":
    main()
