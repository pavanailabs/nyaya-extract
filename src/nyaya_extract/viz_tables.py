"""Write the small tables we upload to Adaption Visualize (it charts from datasets on the platform).

  release/visualize/nyaya_test_results.csv          model x slice x type: F1, precision, recall, support (test)
  release/visualize/nyaya_dataset_entity_counts.csv entity type x config x court level x text kind: count

Visualize samples only the first 5,000 rows of a dataset, so both tables are aggregated.
Usage: python -m nyaya_extract.viz_tables
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter

from .build_release import DATA

MODELS = {  # label shown in the chart -> test metrics file
    "Qwen3.5-4B untuned": "runs/b1_qwen35_4b_base/test_metrics.json",
    "Qwen3.5-397B zero-shot": "runs/b2_qwen35_397b_defs/test_metrics.json",
    "(e) Adaptive Data only": "runs/run_e/test_metrics.json",
    "(f) Adaptive Data only + preamble Blueprint": "runs/run_f/test_metrics.json",
    "(f-strict) same, no rows decided 2017+": "runs/run_fs/test_metrics.json",
    "(c) Nyaya-Extract released": "runs/run_c/test_metrics.json",
}
OUT = "release/visualize"


def results() -> int:
    n = 0
    with open(os.path.join(OUT, "nyaya_test_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "slice", "entity_type", "f1", "precision", "recall", "support"])
        for model, path in MODELS.items():
            m = json.load(open(path))
            for sl in ("all", "judgment", "preamble"):
                x = m[sl]
                w.writerow([model, sl, "ALL (micro)", round(x["micro_f1"], 4), round(x["micro_precision"], 4),
                            round(x["micro_recall"], 4), ""])
                for t, v in x["per_type"].items():
                    w.writerow([model, sl, t, round(v["f1"], 4), round(v["precision"], 4), round(v["recall"], 4), v["support"]])
                    n += 1
                n += 1
    return n


def entity_counts() -> int:
    c = Counter()
    for config, (path, _) in DATA.items():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            level = r.get("court_level") or ("high_court" if r["id"].startswith(("HC_", "HCPRE_")) else "supreme_court")
            for e in r["entities"]:
                c[(e["type"], config, level, r.get("source", "judgment"))] += 1
    with open(os.path.join(OUT, "nyaya_dataset_entity_counts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entity_type", "config", "court_level", "text_kind", "entity_count"])
        for k, v in sorted(c.items()):
            w.writerow([*k, v])
    return len(c)


def main() -> None:
    print("results rows", results(), "| entity-count rows", entity_counts())


if __name__ == "__main__":
    main()
