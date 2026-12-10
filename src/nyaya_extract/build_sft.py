"""Turn gold JSONL (see prepare_inlegalner) into prompt/completion SFT rows.

Usage: python -m nyaya_extract.build_sft --in data/eval/inlegalner_train.jsonl --out data/sft/a_inlegalner.jsonl
"""

from __future__ import annotations

import argparse
import json
import os

from .schema import SYSTEM_PROMPT, user_prompt


def to_completion(entities: list[dict]) -> str:
    return json.dumps({"entities": [{"type": e["type"], "text": e["text"]} for e in entities]}, ensure_ascii=False)


def to_prompt(text: str) -> str:
    return SYSTEM_PROMPT + "\n\n" + user_prompt(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for path in a.inp:
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                fo.write(json.dumps({"id": r["id"], "prompt": to_prompt(r["text"]), "completion": to_completion(r["entities"])}, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} rows -> {a.out}")


if __name__ == "__main__":
    main()
