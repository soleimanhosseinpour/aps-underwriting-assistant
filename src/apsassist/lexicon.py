"""Rule-based baseline: medical-term dictionary + NegEx-style context rules.

This mirrors the classic approach (term dictionary -> concept bookmarks per
page). Two variants:
  naive   – any mention counts as the applicant's active impairment
  context – sentence-level rules for negation, rule-out, family history and
            past history (NegEx-style trigger words)
It is fast, free and explainable, and it is the baseline the LLM must beat.
"""
from __future__ import annotations

import re

from .schema import APSExtraction, Impairment, Lab

TERMS = {
    "diabetes_t2": [r"type (2|ii) diabetes", r"\bT2DM\b", r"\bDM2\b", r"non-insulin dependent diabetes"],
    "diabetes_t1": [r"type (1|i) diabetes", r"\bT1DM\b", r"insulin-dependent diabetes"],
    "hypertension": [r"hypertension", r"\bHTN\b", r"high blood pressure"],
    "hyperlipidemia": [r"hyperlipidemia", r"\bHLD\b", r"dyslipidemia", r"high cholesterol"],
    "cad": [r"coronary artery disease", r"\bCAD\b", r"ischemic heart disease"],
    "myocardial_infarction": [r"myocardial infarction", r"\bN?STEMI\b", r"heart attack", r"\bMI\b"],
    "atrial_fibrillation": [r"atrial fibrillation", r"\bAFib\b", r"paroxysmal AF\b"],
    "stroke": [r"\bstroke\b", r"\bCVA\b", r"transient ischemic attack", r"\bTIA\b"],
    "breast_cancer": [r"breast cancer", r"ductal carcinoma", r"\bDCIS\b"],
    "prostate_cancer": [r"prostate cancer", r"adenocarcinoma of the prostate"],
    "colon_cancer": [r"colon cancer", r"colorectal (adeno)?carcinoma", r"colorectal cancer"],
    "melanoma": [r"melanoma"],
    "depression": [r"major depressive disorder", r"\bMDD\b", r"\bdepression\b"],
    "anxiety": [r"generalized anxiety disorder", r"\bGAD\b", r"anxiety disorder"],
    "sleep_apnea": [r"sleep apnea", r"\bOSA\b"],
    "asthma": [r"asthma", r"reactive airway disease"],
    "copd": [r"\bCOPD\b", r"chronic obstructive pulmonary", r"emphysema"],
    "obesity": [r"\bobesity\b"],
    "ckd": [r"chronic kidney disease", r"\bCKD\b", r"chronic renal insufficiency"],
    "hepatitis_c": [r"hepatitis C", r"\bHCV\b", r"hep C"],
    "alcohol_use_disorder": [r"alcohol use disorder", r"alcohol dependence", r"\bETOH abuse\b"],
}


def _compile(pattern: str) -> re.Pattern:
    """Abbreviations such as CAD or OSA are case-sensitive; phrases are not."""
    core = pattern.replace(r"\b", "").replace("N?", "")
    return re.compile(pattern, 0 if core[:2].isupper() else re.IGNORECASE)


COMPILED = {c: [_compile(p) for p in pats] for c, pats in TERMS.items()}

NEG = re.compile(r"\b(denies|no (known )?(history|hx)? ?(of)?|negative for|no known|without)\b", re.IGNORECASE)
RULEOUT = re.compile(r"\b(rule out|r/o|ruled out|excluded|not consistent with)\b", re.IGNORECASE)
FAMILY = re.compile(r"\b(family history|mother|father|brother|sister|grandmother|grandfather|uncle|aunt)\b", re.IGNORECASE)
HISTORY = re.compile(r"\b(history of|hx of|PMH|past history|s/p|in remission|resolved|treated|NED)\b", re.IGNORECASE)
SENT = re.compile(r"(?<=[.;])\s+|\n")


def classify_context(sentence: str, start: int) -> str:
    before = sentence[:start]
    if FAMILY.search(sentence):
        return "family_history"
    if RULEOUT.search(sentence):
        return "ruled_out"
    if NEG.search(before):
        return "ruled_out"
    if HISTORY.search(sentence):
        return "history"
    return "active"


def tag_pages(pages: list[str], use_context: bool = True) -> list[Impairment]:
    """All mentions (one Impairment per code per page), with page bookmarks."""
    out: list[Impairment] = []
    for pno, page in enumerate(pages, start=1):
        for sent in SENT.split(page):
            for code, pats in COMPILED.items():
                for pat in pats:
                    m = pat.search(sent)
                    if m:
                        status = classify_context(sent, m.start()) if use_context else "active"
                        out.append(Impairment(code=code, status=status, page=pno, evidence=sent.strip()))
                        break
    return out


def aggregate(mentions: list[Impairment]) -> list[Impairment]:
    """One entry per code. A positive (active/history) mention wins over negative ones."""
    best: dict[str, Impairment] = {}
    rank = {"active": 3, "history": 2, "ruled_out": 1, "family_history": 0}
    for m in mentions:
        cur = best.get(m.code)
        if cur is None or rank[m.status] > rank[cur.status]:
            best[m.code] = m
    return list(best.values())


LAB_PATTERNS = [
    ("hba1c", re.compile(r"(?:HbA1c|A1c)\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)),
    ("ldl", re.compile(r"LDL\s*(\d+)", re.IGNORECASE)),
    ("bmi", re.compile(r"BMI\s*(\d+(?:\.\d+)?)", re.IGNORECASE)),
    ("egfr", re.compile(r"eGFR\s*(\d+)", re.IGNORECASE)),
]
BP = re.compile(r"\bBP\s*(\d{2,3})\s*/\s*(\d{2,3})", re.IGNORECASE)


def extract_labs(pages: list[str]) -> list[Lab]:
    labs: list[Lab] = []
    for pno, page in enumerate(pages, start=1):
        for name, pat in LAB_PATTERNS:
            labs += [Lab(name=name, value=float(v), page=pno) for v in pat.findall(page)]
        for s, d in BP.findall(page):
            labs += [Lab(name="systolic_bp", value=float(s), page=pno), Lab(name="diastolic_bp", value=float(d), page=pno)]
    return labs


def smoker_status(pages: list[str]) -> str:
    text = "\n".join(pages).lower()
    if re.search(r"current smoker|smokes \d+|cigarettes/day", text):
        return "current"
    if re.search(r"former smoker|quit smoking|ex-smoker", text):
        return "former"
    if re.search(r"never smoker|non-smoker|denies tobacco", text):
        return "never"
    return "unknown"


def lexicon_extract(pages: list[str], use_context: bool = True) -> APSExtraction:
    return APSExtraction(impairments=aggregate(tag_pages(pages, use_context)), labs=extract_labs(pages),
                         smoker=smoker_status(pages))
