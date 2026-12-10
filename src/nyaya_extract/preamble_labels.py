"""Label Supreme Court Reports (SCR) preambles from the official case record, without a model.

SCR headers look like:  "[2010] 10 S.C.R. 1002 SWAMI NATH v. NIRMAL SINGH (SLP (Civil) No. 8317 of 2006)
SEPTEMBER 7, 2010 [ALTAMAS KABIR, A.K. PATNAIK AND ANIL R. DAVE, JJ.]"
We parse the structure to get verbatim spans (PETITIONER before "v.", RESPONDENT after it, JUDGE inside the
bench brackets), then keep a row only if every span agrees with the official metadata (fuzzy >= 80), so
OCR-garbled headers are dropped rather than mislabelled.

Usage: python -m nyaya_extract.preamble_labels --chunks data/raw_judgments/chunks.jsonl --out data/sft/b_preamble.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from rapidfuzz import fuzz

MONTHS = r"(?:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)"
_V = re.compile(r"\s(?:v\.|V\.|vs\.?|VS\.?|versus|VERSUS)\s")
_BENCH = re.compile(r"\[([^\]]{3,250}?),?\s*J{1,2}\s*\.?\s*\]")
_CITE = re.compile(r"^\s*\[\d{4}\]\s*\d+\s*S\.?\s*C\.?\s*R\.?\s*\d+\s*")


def _span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start] in " .,;:-\n":
        start += 1
    while end > start and text[end - 1] in " ,;:-\n":
        end -= 1
    return start, end


_OTHERS = re.compile(r"(?:[\s,]*(?:AND|&)\s*(?:ORS|ANR|OTHERS|ANOTHER)\.?|[\s,]*ETC\.?)+\s*$", re.I)
_TITLE = re.compile(r"[\s,]*(?:C\.?\s?J\.?I?|J)\.?\s*$")


def _strip_others(text: str, s: int, e: int) -> int:
    m = _OTHERS.search(text[s:e])
    return s + m.start() if m else e


def _ok(span: str, official: str | None) -> bool:
    if not official:
        return False
    return fuzz.token_set_ratio(span.upper(), official.upper()) >= 80


def label(row: dict) -> tuple[list[dict] | None, str]:
    t = row["text"]
    meta = row.get("meta") or {}
    m = _V.search(t)
    b = _BENCH.search(t)
    if not m or not b or b.start() < m.end():
        return None, "no_structure"
    cite = _CITE.match(t)
    p0 = cite.end() if cite else 0
    ps, pe = _span(t, p0, m.start())
    # respondent ends at the case-number parenthesis or the date line, whichever comes first
    rest = t[m.end() : b.start()]
    cut = re.search(r"\(|" + MONTHS + r"\s+\d", rest)
    rs, re_ = _span(t, m.end(), m.end() + (cut.start() if cut else len(rest)))
    pe, re_ = _strip_others(t, ps, pe), _strip_others(t, rs, re_)
    pet, res = t[ps:pe], t[rs:re_]
    if not (_ok(pet, meta.get("petitioner")) and _ok(res, meta.get("respondent"))):
        return None, "party_mismatch"
    ents = [{"type": "PETITIONER", "text": pet, "start": ps}, {"type": "RESPONDENT", "text": res, "start": rs}]
    inner_start = b.start(1)
    for jm in re.finditer(r"[^,]+?(?=,|\s+AND\s+|$)", b.group(1)):
        js, je = _span(t, inner_start + jm.start(), inner_start + jm.end())
        name = re.sub(r"^(AND)\s+", "", t[js:je])
        js = je - len(name)
        tm = _TITLE.search(t[js:je])
        if tm:
            je = js + tm.start()
        if je - js < 3 or t[js:je].upper().strip(". ") in {"AND", "JJ", "J", "CJ", "CJI"}:
            continue
        ents.append({"type": "JUDGE", "text": t[js:je], "start": js})
    judges = [e for e in ents if e["type"] == "JUDGE"]
    if not judges or not any(fuzz.partial_ratio(j["text"].upper(), (meta.get("judge") or "").upper()) >= 80 for j in judges):
        return None, "judge_mismatch"
    ents.sort(key=lambda e: e["start"])
    assert all(t[e["start"] : e["start"] + len(e["text"])] == e["text"] for e in ents)
    return [{"type": e["type"], "text": e["text"]} for e in ents], "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    why = Counter()
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.chunks, encoding="utf-8"):
            r = json.loads(l)
            if r["source"] != "preamble":
                continue
            ents, w = label(r)
            why[w] += 1
            if ents:
                fo.write(json.dumps(dict(r, entities=ents, label_source="official_metadata"), ensure_ascii=False) + "\n")
    print(json.dumps(dict(why)))


if __name__ == "__main__":
    main()
