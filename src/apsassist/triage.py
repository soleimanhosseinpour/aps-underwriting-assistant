"""Transparent, editable triage rules (rules.yaml) applied to an extraction."""
from __future__ import annotations

from pathlib import Path

import yaml

from .schema import APSExtraction, Triage

CANCERS = {"breast_cancer", "prostate_cancer", "colon_cancer", "melanoma"}
DEFAULT_RULES = Path(__file__).with_name("rules.yaml")
LEVELS = ["simple", "moderate", "complex"]


def load_rules(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or DEFAULT_RULES).read_text())


def _year(s: str | None) -> int | None:
    try:
        return int(str(s)[:4])
    except (TypeError, ValueError):
        return None


def _matches(level: dict, ex: APSExtraction, ref_year: int, recent_years: int | None) -> list[str]:
    reasons = []
    own = [i for i in ex.impairments if i.status in ("active", "history")]
    codes = {i.code for i in own}
    for c in sorted(codes & set(level.get("impairments_any", []))):
        reasons.append(f"impairment: {c}")
    cancers = [i for i in own if i.code in CANCERS]
    if level.get("recent_cancer_years"):
        n = level["recent_cancer_years"]
        for i in cancers:
            y = _year(i.onset)
            if i.status == "active" or y is None or ref_year - y <= n:
                reasons.append(f"cancer within {n} years: {i.code} ({i.onset or 'date unknown'})")
    if level.get("any_cancer"):
        for i in cancers:
            y = _year(i.onset)
            if not (recent_years and y is not None and ref_year - y <= recent_years):
                reasons.append(f"history of cancer: {i.code} ({i.onset})")
    for lab, thr in (level.get("labs_max") or {}).items():
        vals = [x.value for x in ex.labs if x.name == lab]
        if vals and max(vals) >= thr:
            reasons.append(f"{lab} max {max(vals):g} >= {thr:g}")
    if ex.smoker in (level.get("smoker") or []):
        reasons.append(f"smoker: {ex.smoker}")
    n_min = level.get("impairment_count_at_least")
    if n_min and len(codes) >= n_min:
        reasons.append(f"{len(codes)} impairments")
    return reasons


def triage(ex: APSExtraction, rules: dict | None = None) -> Triage:
    rules = rules or load_rules()
    ref = rules.get("reference_year", 2026)
    recent = (rules.get("complex") or {}).get("recent_cancer_years")
    for level in ("complex", "moderate"):
        reasons = _matches(rules.get(level) or {}, ex, ref, recent)
        if reasons:
            return Triage(level=level, reasons=reasons)
    return Triage(level="simple", reasons=["no rule matched"])
