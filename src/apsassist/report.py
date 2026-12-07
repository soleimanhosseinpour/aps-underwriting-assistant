"""Underwriter-facing summary: triage level + reasons, impairments with page links, key labs."""
from __future__ import annotations

from .schema import IMPAIRMENTS, APSExtraction, Triage


def to_markdown(doc_id: str, ex: APSExtraction, tri: Triage, n_pages: int) -> str:
    own = [i for i in ex.impairments if i.status in ("active", "history")]
    other = [i for i in ex.impairments if i.status not in ("active", "history")]
    lines = [f"# APS summary: {doc_id}  ({n_pages} pages)", "",
             f"**Triage: {tri.level.upper()}**: " + "; ".join(tri.reasons), "",
             "> Decision support only. The underwriter makes the risk decision.", "",
             "## Applicant impairments", "", "| Impairment | Status | Onset | Page | Evidence | Check |",
             "|---|---|---|---|---|---|"]
    for i in sorted(own, key=lambda x: (x.status != "active", x.code)):
        check = "verified" if i.verified else ("**review**" if i.verified is False else "")
        lines.append(f"| {IMPAIRMENTS.get(i.code, i.code)} | {i.status} | {i.onset or ''} | p.{i.page} | "
                     f"{(i.evidence or '')[:90]} | {check} |")
    if not own:
        lines.append("| none found | | | | | |")
    lines += ["", "## Key values"]
    for name, label in [("hba1c", "HbA1c (%)"), ("systolic_bp", "Systolic BP"), ("bmi", "BMI"), ("ldl", "LDL"),
                        ("egfr", "eGFR")]:
        vals = [x for x in ex.labs if x.name == name]
        if vals:
            hi = max(vals, key=lambda x: x.value)
            lines.append(f"- {label}: max {hi.value:g} (p.{hi.page}), {len(vals)} readings")
    lines.append(f"- Smoking: {ex.smoker}")
    if other:
        lines += ["", "## Mentioned but NOT the applicant's impairment"]
        lines += [f"- {IMPAIRMENTS.get(i.code, i.code)}: {i.status.replace('_', ' ')} (p.{i.page})" for i in other]
    return "\n".join(lines)
