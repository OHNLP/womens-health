#!/usr/bin/env python3
"""
COEQUaL_fibroids_nlp.py
Author: TBH 12.2.2026

Rule-based NLP for detecting UTERINE FIBROIDS in free-text clinical notes and
radiology/imaging reports. Labels: positive | negative | no mention.

Self-contained: requires Python 3.8+ and only the standard library.

Appended columns: fibroid, fibroid_evidence, fibroid_n_mentions, fibroid_certainty

Usage
-----
    python COEQUaL_fibroids_nlp.py --self-test
    python COEQUaL_fibroids_nlp.py --input notes.csv --out labeled.csv
    python COEQUaL_fibroids_nlp.py --input notes.csv --out labeled.csv \\
        --text-col note_text --patient-col patient_id --patient-rollup
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

csv.field_size_limit(10_000_000)

# =====================================================================
# Tokenization / windowing helpers
# =====================================================================

WORD_RE = re.compile(r"\w+(?:['-]\w+)*")


def tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def char_to_word_index(char_pos: int, tokens: List[Tuple[str, int, int]]) -> int:
    for i, (_, s, e) in enumerate(tokens):
        if s <= char_pos < e or char_pos < s:
            return i
    return max(0, len(tokens) - 1)


def window_text(tokens, text: str, center: int, half_window: int) -> str:
    if not tokens:
        return text
    s_idx = max(0, center - half_window)
    e_idx = min(len(tokens) - 1, center + half_window)
    return text[tokens[s_idx][1]:tokens[e_idx][2]]


def left_window_text(tokens, text: str, center: int, n_words: int) -> str:
    if not tokens:
        return ""
    s_idx = max(0, center - n_words)
    e_idx = min(len(tokens) - 1, center)
    return text[tokens[s_idx][1]:tokens[e_idx][2]]


def right_window_text(tokens, text: str, center: int, n_words: int) -> str:
    if not tokens:
        return ""
    s_idx = min(len(tokens) - 1, center)
    e_idx = min(len(tokens) - 1, center + n_words)
    return text[tokens[s_idx][1]:tokens[e_idx][2]]


def squeeze(s: str, limit: int = 220) -> str:
    return re.sub(r"\s+", " ", s).strip()[:limit]


def sentence_around(text: str, pos: int) -> str:
    start = max(text.rfind(".", 0, pos), text.rfind("?", 0, pos),
                text.rfind("!", 0, pos)) + 1
    ends = [i for i in (text.find(".", pos), text.find("?", pos),
                        text.find("!", pos)) if i != -1]
    return text[start:min(ends) if ends else len(text)]


# =====================================================================
# FIBROID rules
# =====================================================================

FIB_WINDOW = 6  # +/- words around each mention

FIBROID_MENTION_RE = re.compile(
    r"\b(?:fibroid|myomatous|leiomyoma|(?:uterus|uterine)\s*myoma)\w{0,5}",
    re.IGNORECASE,
)

FIB_NEGATIVE_RES = [re.compile(p, re.I) for p in [
    # denial
    r"\bdenies\b", r"\bdenied\b", r"\bno evidence\b", r"\bnot identified\b",
    r"\bno longer\b", r"\bresolved\b", r"\bwithout\b",
    r"\bno\s+(?:\w+\s+){0,2}?(?:fibroid|myoma|leiomyoma)\w*",
    r"\b(?:not|never|n't)\s+found\s+to\s+have\s+(?:\w+\s+){0,3}?"
    r"(?:fibroid|myoma|leiomyoma)\w*",
    # uncertainty / differential
    r"\bvs\.?\b", r"\bversus\b", r"\brule\s+out\b", r"\br/o\b",
    r"\b(?:assess|eval|evaluate|evaluation|screen|check)\s+for\b",
    r"\bmay\s+be\s+related\b", r"\brelated\s+to\b", r"\bwill\s+order\b",
    r"\bpossible\b", r"\bpossibly\b", r"\bsuspect(?:ed|ious)?\b",
    r"\bconcern(?:ing)?\s+for\b", r"\bmay\s+represent\b", r"\bcould\s+represent\b",
    r"(?:fibroid|myoma|leiomyoma)\w*\s*:?\s*none\b",
    # patient-education boilerplate
    r"\btumors?\b", r"\bnon-?cancerous\b", r"-\+", r"\bsuch\s+as\b",
    r"\bproblems?\s+with\s+the\s+uterus\b",
    r"\bdifferential\b", r"\bddx\b", r"\bd/?dx\b",
    # work-up phrasing near the mention
    r"\bfor\s+(?:evaluation|eval)\b", r"\bevaluation\s+for\b", r"\bfor\s+hysterectomy\b",
]]

# ICD-9 218.x (uterine leiomyoma) next to the mention -> confirmed, always wins
FIB_DXCODE_RE = re.compile(
    r"(?:fibroid|myomatous|leiomyoma|(?:uterus|uterine)\s*myoma)\w{0,5}"
    r"(?:\s+\w+){0,4}?\s*\(?\s*218\.\d",
    re.IGNORECASE,
)

# Positive overrides that beat incidental nearby negative words
FIB_POSITIVE_RES = [re.compile(p, re.I) for p in [
    r"(?<!not )(?<!never )(?<!n't )"
    r"found\s+to\s+have\s+(?:\w+\s+){0,3}?(?:fibroid|myoma|leiomyoma)\w*",
    r"\b(?:fundal|mid|intramural|subserosal|submucosal|pedunculated|"
    r"posterior|anterior|lateral|cornual|cervical)\b[\w\s/.-]{0,20}?"
    r"(?:fibroid|myoma|leiomyoma)\w*",
]]

# Hypothetical phrasing blocks the positive overrides
FIB_HYPOTHETICAL_RES = [re.compile(p, re.I) for p in [
    r"\bmay\s+represent\b", r"\bcould\s+represent\b", r"\bmay\s+be\s+related\b",
    r"\bvs\.?\b", r"\bversus\b", r"\brule\s+out\b", r"\br/o\b",
]]

FIB_PMH_DENIAL_RE = re.compile(r"\bno\s+past\s+medical\s+history\s+of\b", re.I)
FIB_DDX_SENTENCE_RE = re.compile(r"\b(?:differential|d/?dx)\b", re.I)


def label_fibroid(text: str) -> Dict[str, object]:
    empty = {"label": "no mention", "evidence": "", "n_mentions": 0, "certainty": ""}
    if not text:
        return empty
    tokens = tokenize_with_spans(text)
    mentions = list(FIBROID_MENTION_RE.finditer(text))
    if not mentions:
        return empty

    def pos(snip):
        return {"label": "positive", "evidence": snip,
                "n_mentions": len(mentions), "certainty": "Positive"}

    first_snip = ""
    for m in mentions:
        c = char_to_word_index(m.start(), tokens)
        win = window_text(tokens, text, c, FIB_WINDOW)
        snip = squeeze(window_text(tokens, text, c, 12))
        first_snip = first_snip or snip

        if FIB_DXCODE_RE.search(win):
            return pos(snip)
        sent = sentence_around(text, m.start())
        if FIB_DDX_SENTENCE_RE.search(sent) or FIB_PMH_DENIAL_RE.search(sent):
            continue
        hypothetical = any(p.search(win) for p in FIB_HYPOTHETICAL_RES)
        if not hypothetical and any(p.search(win) for p in FIB_POSITIVE_RES):
            return pos(snip)
        if not any(p.search(win) for p in FIB_NEGATIVE_RES):
            return pos(snip)

    return {"label": "negative", "evidence": first_snip,
            "n_mentions": len(mentions), "certainty": "Negated"}


# =====================================================================
# Driver
# =====================================================================

def read_rows(path: Path, text_col: str):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                if text_col not in (reader.fieldnames or []):
                    raise ValueError(f"Column '{text_col}' not in {reader.fieldnames}")
                for row in reader:
                    yield reader.fieldnames, row
            return
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def _print_counts(title: str, counts: Dict[str, int], n: int) -> None:
    print(f"\n{title}")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<24} {v:>8}  ({v / max(n, 1):.1%})")


# =====================================================================
# Self-test (synthetic examples only - no real patient text)
# =====================================================================

FIB_TEST_CASES: List[Tuple[str, str]] = [
    ("positive", "Ultrasound shows a fibroid uterus with multiple fibroids."),
    ("positive", "Three fibroids identified within the myometrium."),
    ("positive", "Large intramural fibroid measuring 4 cm."),
    ("positive", "Findings most likely consistent with a uterine fibroid."),
    ("negative", "No evidence of uterine fibroids."),
    ("negative", "No fibroids identified on this study."),
    ("negative", "Fibroids are no longer seen following treatment."),
    ("negative", "Possible fibroid versus adenomyosis; cannot be confirmed."),
    ("no mention", "Patient presents for routine follow-up of hypertension."),
    ("positive", "History of leiomyoma of the uterus (218.9)."),
    ("negative", "Differential DDx: appendicitis, ovarian cyst, fibroid, UTI, "
                 "diverticulitis, kidney stone."),
    ("positive", "CT showed she was found to have uterine fibroids and gallstones "
                 "without cholecystitis."),
    ("negative", "Pelvic ultrasound performed; she was not found to have fibroids."),
    ("positive", "Uterus 9 x 5 x 6 cm with a 3 cm fundal fibroid; suspected adenomyosis."),
    ("negative", "Findings may represent an ovary or a pedunculated fibroid versus mass."),
    ("negative", "Patient has no past medical history of diabetes; asthma; fibroids."),
]

OUT_COLS = ['fibroid', 'fibroid_evidence', 'fibroid_n_mentions', 'fibroid_certainty']
POS_COL = "any_fibroid"


def to_row(res: Dict[str, object]) -> Dict[str, object]:
    return dict(zip(OUT_COLS, [res["label"], res["evidence"],
                               res["n_mentions"], res["certainty"]]))


def run(input_csv: Path, out_csv: Path, text_col: str, patient_col: str,
        patient_rollup: bool, limit: int = 0) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    patients: Dict[str, bool] = {}
    n = 0
    writer = None

    with out_csv.open("w", encoding="utf-8", newline="") as fout:
        for fieldnames, row in read_rows(input_csv, text_col):
            if limit and n >= limit:
                break
            if writer is None:
                extra = [c for c in OUT_COLS if c not in fieldnames]
                writer = csv.DictWriter(fout, fieldnames=list(fieldnames) + extra)
                writer.writeheader()

            res = label_fibroid(row.get(text_col) or "")
            row.update(to_row(res))
            writer.writerow(row)

            n += 1
            counts[res["label"]] = counts.get(res["label"], 0) + 1
            if patient_rollup and patient_col in row:
                key = str(row[patient_col])
                patients[key] = patients.get(key, False) or res["label"] == "positive"

    print(f"\nRows processed: {n}")
    _print_counts("UTERINE FIBROIDS labels:", counts, n)
    print(f"\nWrote -> {out_csv}")

    if patient_rollup and patients:
        roll = out_csv.with_name(out_csv.stem + "_patient_level.csv")
        with roll.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([patient_col, POS_COL])
            for k, v in patients.items():
                w.writerow([k, v])
        print(f"Patients: {len(patients)} | positive: {sum(patients.values())}")
        print(f"Wrote -> {roll}")


def self_test() -> int:
    print("UTERINE FIBROIDS rule self-test\n" + "-" * 78)
    bad = 0
    for expected, text in FIB_TEST_CASES:
        got = label_fibroid(text)["label"]
        bad += got != expected
        print(f"[{'PASS' if got == expected else 'FAIL'}] want={expected:<10} "
              f"got={got:<10} :: {squeeze(text, 55)}")
    print(f"{len(FIB_TEST_CASES) - bad}/{len(FIB_TEST_CASES)} passed")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, help="input CSV (one note per row)")
    ap.add_argument("--out", type=Path, default=Path("out/fibroid_labeled.csv"))
    ap.add_argument("--text-col", default="Report", help="column holding note text")
    ap.add_argument("--patient-col", default="patient_id")
    ap.add_argument("--patient-rollup", action="store_true",
                    help="also write a one-row-per-patient CSV")
    ap.add_argument("--limit", type=int, default=0, help="process first N rows (0 = all)")
    ap.add_argument("--self-test", action="store_true", help="run built-in examples and exit")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(1 if self_test() else 0)
    if not args.input or not args.input.exists():
        ap.error("--input CSV is required and must exist")
    run(args.input, args.out, args.text_col, args.patient_col,
        args.patient_rollup, args.limit)


if __name__ == "__main__":
    main()
