"""Write a shareable copy of runs/adaption_log.jsonl with pre-signed URLs (temporary AWS credentials) removed.

Usage: python -m nyaya_extract.redact_log [--in runs/adaption_log.jsonl] [--out runs/adaption_log.public.jsonl]
"""

from __future__ import annotations

import argparse
import re

_URL = re.compile(r"https://[^\s\"']*X-Amz-[^\s\"']*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="runs/adaption_log.jsonl")
    ap.add_argument("--out", default="runs/adaption_log.public.jsonl")
    a = ap.parse_args()
    n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for line in open(a.inp, encoding="utf-8"):
            red, k = _URL.subn("<presigned-url-redacted>", line)
            n += k
            fo.write(red)
    print(f"redacted {n} pre-signed URLs -> {a.out}")


if __name__ == "__main__":
    main()
