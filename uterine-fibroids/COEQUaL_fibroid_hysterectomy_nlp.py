#!/usr/bin/env python3
"""
COEQUaL_fibroid_hysterectomy_nlp.py
Author: TBH 12.2.2026

Rule-based NLP for detecting (1) PRIOR HYSTERECTOMY and (2) UTERINE FIBROIDS
in free-text clinical notes and radiology imaging reports.

Each note gets one document-level label per concept:

    positive   = the note documents the condition / procedure
    negative   = the concept is mentioned, but every mention is negated,
                 hypothetical, planned, educational, or part of a differential
    no mention = the concept never appears

Approach: mention detection -> word-window context -> mention certainty ->
document label. All negation cues are anchored to a window around the mention,
so unrelated text elsewhere in the note can't flip a label.

Input is a CSV with one note per row. All input columns are kept, and these
columns are appended:

    hysterectomy, hyst_evidence, hyst_n_mentions, hyst_rule
    fibroid, fibroid_evidence, fibroid_n_mentions, fibroid_certainty

Usage
-----
    python COEQUaL_fibroid_hysterectomy_nlp.py --self-test
    python COEQUaL_fibroid_hysterectomy_nlp.py --input notes.csv --out labeled.csv
    python COEQUaL_fibroid_hysterectomy_nlp.py --input notes.csv --out labeled.csv \
        --text-col note_text --patient-col patient_id --patient-rollup

Requires Python 3.8+ and only the standard library.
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
# PRIOR HYSTERECTOMY rules
# =====================================================================

HYST_LEFT_WINDOW = 25    # words before a mention searched for history context
HYST_RIGHT_WINDOW = 12   # words after a mention (dx code, date, etc.)
HYST_NEG_WINDOW = 10     # symmetric window for exclusion cues

HYST_MENTION_RE = re.compile(r"\bhysterectom(?:y|ies)\b", re.IGNORECASE)

# H1 - named surgical procedures
HYST_STRONG_PROC_RES = [re.compile(p, re.I) for p in [
    r"\bsupra[-\s]?cervical\s+hysterectomy\b",
    r"\btotal\s+abdominal\s+hysterectomy\b",
    r"\btotal\s+laparoscopic\s+hysterectomy\b",
    r"\btotal\s+vaginal\s+hysterectomy\b",
    r"\bradical\s+hysterectomy\b",
    r"\bpartial\s+hysterectomy\b",
    r"\bsubtotal\s+hysterectomy\b",
    r"\babdominal\s+hysterectomy\b",
    r"\bvaginal\s+hysterectomy\b",
    r"\blaparoscopic\s+hysterectomy\b",
    r"\brobotic(?:[-\s]assisted)?\s+hysterectomy\b",
    r"\bTAH\s*/\s*BSO\b",
    r"\bTAH[-\s]?BSO\b",
    r"\bLAVH\b",
    r"\bTLH\b",
    r"\bLSH\b",
    r"\bs\s*/\s*p\s+(?:\w+\s+){0,3}?hysterectomy\b",
    r"\bstatus\s+post\s+(?:\w+\s+){0,3}?hysterectomy\b",
]]

# H0 - "no uterus" surrogates (no 'hysterectomy' token required)
HYST_NO_UTERUS_RES = [re.compile(p, re.I) for p in [
    r"\b(?:she|patient|pt)\s+(?:no\s+longer\s+has|does\s+not\s+have|doesn't\s+have)\s+"
    r"(?:a\s+|an\s+|her\s+)?uterus\b",
    r"\bno\s+longer\s+has\s+(?:a\s+|an\s+|her\s+)?uterus\b",
    r"\buterus\s+(?:is\s+)?(?:surgically\s+)?absent\b",
    r"\babsent\s+uterus\b",
    r"\bstatus\s+post\s+removal\s+of\s+(?:the\s+)?uterus\b",
    r"\bhysterectomized\b",
]]

# H3 - history/section context to the LEFT of the mention
HYST_HISTORY_RES = [re.compile(p, re.I) for p in [
    r"\bPSH\b", r"\bPMH\b", r"\bPSHx\b", r"\bPMHx\b", r"\bHPI\b",
    r"\bactive\s+problem\s+list\b", r"\bproblem\s+list\b",
    r"\bpast\s+surgical\s+history\b", r"\bsurgical\s+history\b",
    r"\bpast\s+medical\s+history\b", r"\bhistory\s+of\s+present\s+illness\b",
    r"\bpersonal\s+hx\b", r"\bsurgical\s+hx\b",
    r"\bprocedure\s+laterality\s+date\b", r"\bprocedure\s+date\b",
    r"\bsurgery\s+description\b", r"\bproblem\s+comments\b",
    r"\bprior\b", r"\bprevious(?:ly)?\b", r"\bhistory\b", r"\bhx\b",
    r"\bh\s*/\s*o\b", r"\bs\s*/\s*p\b", r"\bstatus\s+post\b", r"\bunderwent\b",
    r"\bpost[-\s]?op(?:erative)?\b", r"\bfinal\s+diagnosis\b", r"\bsurg\s+path\b",
]]

# H2 - past-tense performance (either side of the mention)
HYST_PAST_TENSE_RES = [re.compile(p, re.I) for p in [
    r"\b(?:had|underwent|received|has\s+had|s/p|status\s+post)\s+"
    r"(?:\w+\s+){0,6}?hysterectom(?:y|ies)\b",
    r"\bhysterectom(?:y|ies)\b\s+(?:\w+\s+){0,4}?"
    r"(?:\d{1,2}\s+years?\s+ago|\d+\s+(?:months?|weeks?)\s+ago|in\s+\d{4})",
    r"\bhysterectom(?:y|ies)\s+(?:was\s+)?(?:performed|done|completed)\b",
]]

# H4 - ICD-9 V-code / ICD-10 Z-code / numeric dx code right after the mention
HYST_CODE_RE = re.compile(
    r"\(\s*(?:V\d{2}(?:\.\d{1,2})?|Z\d{2}(?:\.\d{1,3})?|\d{3}(?:\.\d{1,2})?)\s*\)")

# H5 - date token right after the mention (real date or a de-id placeholder)
HYST_DATE_RE = re.compile(
    r"(?:\[\*\*\s*DATE\s*\*\*\]|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}\b|"
    r"\b(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)

# Exclusions - every cue is anchored to the hysterectomy token itself
HYST_EXCLUSION_RES = [re.compile(p, re.I) for p in [
    # patient-education / conditional boilerplate
    r"\bif\s+you\s+(?:had|have\s+had|have|ever\s+had)\s+(?:a\s+)?hysterectom(?:y|ies)\b",
    r"\bif\s+(?:a\s+)?(?:patient|woman|women)\s+(?:had|has\s+had|have\s+had)\s+"
    r"(?:a\s+)?hysterectom(?:y|ies)\b",
    r"\b(?:patients?|women)\s+who\s+(?:have\s+had|had|have)\s+(?:a\s+)?hysterectom(?:y|ies)\b",
    # future / planned / offered / discussed / declined
    r"\b(?:plan(?:s|ned|ning)?|scheduled|recommend(?:ed|s|ing)?|consider(?:ing|ed|s)?|"
    r"offered|discuss(?:ed|ing)?|desires?|declin(?:ed|es|ing)|refus(?:ed|es|ing)|"
    r"candidate\s+for|will\s+undergo|would\s+like|elects?\s+for|opt(?:ed|s|ing)?\s+for|"
    r"indications?\s+for|consent(?:ed)?\s+for|risks?\s+and\s+benefits\s+of|"
    r"counsel(?:ed|ing)?\s+(?:on|about|regarding\s+)?)\s+(?:\w+\s+){0,5}?hysterectom(?:y|ies)\b",
    r"\bhysterectom(?:y|ies)\s+(?:\w+\s+){0,4}?"
    r"(?:is|was|were|are|will\s+be|to\s+be)\s+(?:\w+\s+){0,2}?"
    r"(?:discussed|planned|scheduled|offered|recommended|considered)\b",
    # being evaluated / referred for a hysterectomy
    r"\b(?:evaluation|eval|evaluated|work\s*-?up|referred?|referral|here|seen|"
    r"presents?|being\s+seen)\s+(?:\w+\s+){0,4}?for\s+(?:\w+\s+){0,3}?hysterectom(?:y|ies)\b",
    r"\bfor\s+(?:evaluation|eval)\s+(?:\w+\s+){0,3}?(?:of\s+|for\s+)?hysterectom(?:y|ies)\b",
    r"\bevaluation\s+for\s+hysterectom(?:y|ies)\b",
    # hypothetical
    r"\bhysterectom(?:y|ies)\s+would\b",
    r"\b(?:performing|doing|having|undergoing|proceeding\s+with)\s+(?:a\s+)?"
    r"hysterectom(?:y|ies)\s+would\b",
    r"\b(?:a\s+)?hysterectom(?:y|ies)\s+would\s+(?:\w+\s+){0,3}?"
    r"(?:increase|decrease|help|require|be|mean|result|reduce|raise|lower)\b",
    r"\bif\s+(?:she|he|the\s+patient|pt)\s+(?:were|was)\s+to\s+"
    r"(?:have|undergo|get)\s+(?:a\s+)?hysterectom(?:y|ies)\b",
    # explicit denial
    r"\bno\s+(?:prior\s+|previous\s+|history\s+of\s+|h/o\s+)?hysterectom(?:y|ies)\b",
    r"\b(?:denies|denied|denying|negative\s+for)\s+(?:\w+\s+){0,4}?hysterectom(?:y|ies)\b",
    r"\bhysterectom(?:y|ies)\s*[:\-]\s*(?:no|none|denies|negative|not\s+done)\b",
    r"\bhysterectom(?:y|ies)\s*(?:none|denies|negative|not\s+done)\b",
    r"\bhysterectom(?:y|ies)\s*[-\u2013:]?\s*never\b",
    # family history
    r"\b(?:mother|sister|aunt|grandmother|daughter|maternal|paternal|"
    r"family\s+(?:history|hx))\s+(?:\w+\s+){0,6}?hysterectom(?:y|ies)\b",
]]


def _hyst_mention_certainty(text: str, tokens, m: re.Match) -> Tuple[str, str]:
    """Return (certainty, rule) for one mention. Exclusions win, then H1-H5."""
    c = char_to_word_index(m.start(), tokens)

    if any(rx.search(window_text(tokens, text, c, HYST_NEG_WINDOW))
           for rx in HYST_EXCLUSION_RES):
        return "Negated", "exclusion"

    left = left_window_text(tokens, text, c, HYST_LEFT_WINDOW)
    right = right_window_text(tokens, text, c, HYST_RIGHT_WINDOW)
    both = window_text(tokens, text, c, max(HYST_LEFT_WINDOW, HYST_RIGHT_WINDOW))

    if any(rx.search(window_text(tokens, text, c, 6)) for rx in HYST_STRONG_PROC_RES):
        return "Positive", "H1_named_procedure"
    if any(rx.search(both) for rx in HYST_PAST_TENSE_RES):
        return "Positive", "H2_past_tense"
    if any(rx.search(left) for rx in HYST_HISTORY_RES):
        return "Positive", "H3_history_context"
    if HYST_CODE_RE.search(right):
        return "Positive", "H4_dx_code"
    if HYST_DATE_RE.search(right):
        return "Positive", "H5_dated_entry"
    return "Unlabeled", ""


def label_hysterectomy(text: str) -> Dict[str, object]:
    if not text:
        return {"label": "no mention", "evidence": "", "n_mentions": 0, "rule": ""}
    tokens = tokenize_with_spans(text)

    for rx in HYST_NO_UTERUS_RES:
        mm = rx.search(text)
        if mm:
            c = char_to_word_index(mm.start(), tokens)
            return {"label": "positive",
                    "evidence": squeeze(window_text(tokens, text, c, 14)),
                    "n_mentions": len(HYST_MENTION_RE.findall(text)) or 1,
                    "rule": "H0_no_uterus"}

    mentions = list(HYST_MENTION_RE.finditer(text))
    if not mentions:
        return {"label": "no mention", "evidence": "", "n_mentions": 0, "rule": ""}

    first_snip = ""
    for m in mentions:
        cert, rule = _hyst_mention_certainty(text, tokens, m)
        snip = squeeze(window_text(tokens, text, char_to_word_index(m.start(), tokens), 18))
        first_snip = first_snip or snip
        if cert == "Positive":
            return {"label": "positive", "evidence": snip,
                    "n_mentions": len(mentions), "rule": rule}
    return {"label": "negative", "evidence": first_snip,
            "n_mentions": len(mentions), "rule": ""}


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

OUT_COLS = ["hysterectomy", "hyst_evidence", "hyst_n_mentions", "hyst_rule",
            "fibroid", "fibroid_evidence", "fibroid_n_mentions", "fibroid_certainty"]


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


def run(input_csv: Path, out_csv: Path, text_col: str, patient_col: str,
        patient_rollup: bool, limit: int = 0) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    hyst_counts: Dict[str, int] = {}
    fib_counts: Dict[str, int] = {}
    rule_counts: Dict[str, int] = {}
    patients: Dict[str, Dict[str, bool]] = {}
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

            text = row.get(text_col) or ""
            h = label_hysterectomy(text)
            f = label_fibroid(text)
            row.update({
                "hysterectomy": h["label"], "hyst_evidence": h["evidence"],
                "hyst_n_mentions": h["n_mentions"], "hyst_rule": h["rule"],
                "fibroid": f["label"], "fibroid_evidence": f["evidence"],
                "fibroid_n_mentions": f["n_mentions"], "fibroid_certainty": f["certainty"],
            })
            writer.writerow(row)

            n += 1
            hyst_counts[h["label"]] = hyst_counts.get(h["label"], 0) + 1
            fib_counts[f["label"]] = fib_counts.get(f["label"], 0) + 1
            if h["rule"]:
                rule_counts[h["rule"]] = rule_counts.get(h["rule"], 0) + 1
            if patient_rollup and patient_col in row:
                p = patients.setdefault(str(row[patient_col]),
                                        {"hyst": False, "fib": False})
                p["hyst"] |= h["label"] == "positive"
                p["fib"] |= f["label"] == "positive"

    print(f"\nRows processed: {n}")
    _print_counts("Prior-hysterectomy labels:", hyst_counts, n)
    _print_counts("Hysterectomy positive-rule attribution:", rule_counts, n)
    _print_counts("Fibroid labels:", fib_counts, n)
    print(f"\nWrote -> {out_csv}")

    if patient_rollup and patients:
        roll = out_csv.with_name(out_csv.stem + "_patient_level.csv")
        with roll.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([patient_col, "any_prior_hysterectomy", "any_fibroid"])
            for k, v in patients.items():
                w.writerow([k, v["hyst"], v["fib"]])
        print(f"Patients: {len(patients)} | hysterectomy+: "
              f"{sum(v['hyst'] for v in patients.values())} | fibroid+: "
              f"{sum(v['fib'] for v in patients.values())}")
        print(f"Wrote -> {roll}")


# =====================================================================
# Self-test (synthetic examples only - no real patient text)
# =====================================================================

HYST_TEST_CASES: List[Tuple[str, str]] = [
    ("negative", "If you had a hysterectomy for a non-cancerous condition, you may "
                 "no longer need routine Pap tests."),
    ("positive", "PSH: Appendectomy; [**DATE**] Total Abdominal Hysterectomy (V45.77);"),
    ("positive", "Past Surgical History Procedure Laterality Date Cholecystectomy "
                 "Hysterectomy Surgery Description: Total Abdominal Hysterectomy"),
    ("positive", "HPI: Patient is s/p TAH/BSO on [**DATE**] for pelvic pain; "
                 "operative report notes supracervical hysterectomy."),
    ("positive", "Past Surgical History Procedure Laterality Date Knee surgery "
                 "Partial hysterectomy"),
    ("positive", "She underwent a hysterectomy [**DATE**]."),
    ("positive", "Patient reports a hysterectomy 5 years ago."),
    ("positive", "She no longer has a uterus."),
    ("positive", "FINAL DIAGNOSIS - Surg path specimen: Uterus, supracervical hysterectomy"),
    ("positive", "Procedure Date Partial hysterectomy [**DATE**]"),
    ("positive", "PSH Hysterectomy Tubal Ligation (V25.2)."),
    ("negative", "Birth control/hysterectomy- never-"),
    ("negative", "Risks and benefits of hysterectomy were discussed; patient will consider."),
    ("negative", "Patient denies prior hysterectomy."),
    ("negative", "Mother had a hysterectomy at age 50."),
    ("no mention", "Routine follow-up for hypertension."),
]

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


def self_test() -> int:
    failures = 0
    for name, cases, fn in (("Hysterectomy", HYST_TEST_CASES, label_hysterectomy),
                            ("Fibroid", FIB_TEST_CASES, label_fibroid)):
        print(f"\n{name} rule self-test\n" + "-" * 78)
        bad = 0
        for expected, text in cases:
            got = fn(text)["label"]
            ok = got == expected
            bad += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] want={expected:<10} got={got:<10} "
                  f":: {squeeze(text, 55)}")
        print(f"{len(cases) - bad}/{len(cases)} passed")
        failures += bad
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, help="input CSV (one note per row)")
    ap.add_argument("--out", type=Path, default=Path("out/labeled_notes.csv"))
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
