"""Scoring against synthetic ground truth.

* impairment P/R/F1     – a code counts as positive if its status is active or history
                          (the applicant has / had it). Micro-averaged over documents.
* distractor error rate – of the gold negatives that ARE mentioned (ruled out, family
                          history), the share wrongly reported as the applicant's impairment.
* status accuracy       – active vs history, on correctly found impairments.
* page accuracy         – cited page is one where the impairment is really mentioned.
* lab accuracy          – max HbA1c / systolic BP / BMI within tolerance.
* triage                – accuracy, confusion matrix, and UNDER-triage rate (sending a
                          complex case to a simpler queue: the costly error).
"""
from __future__ import annotations

from collections import Counter

from .schema import APSExtraction, Impairment
from .triage import LEVELS, triage

POS = ("active", "history")
TOL = {"hba1c": 0.05, "systolic_bp": 0.5, "bmi": 0.05}


def _pos(ex: APSExtraction) -> dict[str, Impairment]:
    return {i.code: i for i in ex.impairments if i.status in POS}


def _max(ex: APSExtraction, name: str) -> float | None:
    v = [x.value for x in ex.labs if x.name == name]
    return max(v) if v else None


def merge_hybrid(llm: APSExtraction, lex: APSExtraction) -> APSExtraction:
    """LLM output + any positive the rule-based tagger found that the LLM missed (flagged as unverified)."""
    have = set(_pos(llm))
    extra = [i.model_copy(update={"verified": False}) for c, i in _pos(lex).items() if c not in have]
    return llm.model_copy(update={"impairments": llm.impairments + extra,
                                  "labs": llm.labs or lex.labs,
                                  "smoker": llm.smoker if llm.smoker != "unknown" else lex.smoker})


def score(golds: list[APSExtraction], preds: list[APSExtraction]) -> dict:
    tp = fp = fn = 0
    dis_total = dis_err = 0
    status_ok = status_n = page_ok = page_n = 0
    lab_ok: Counter = Counter()
    lab_n: Counter = Counter()
    smoker_ok = 0
    conf: Counter = Counter()
    per_code: dict[str, Counter] = {}
    for g, p in zip(golds, preds):
        gp, pp = _pos(g), _pos(p)
        for c in set(gp) | set(pp):
            k = per_code.setdefault(c, Counter())
            if c in gp and c in pp:
                tp += 1
                k["tp"] += 1
                status_n += 1
                status_ok += gp[c].status == pp[c].status
                if pp[c].page is not None:
                    page_n += 1
                    page_ok += pp[c].page in (gp[c].all_pages or [gp[c].page])
            elif c in pp:
                fp += 1
                k["fp"] += 1
            else:
                fn += 1
                k["fn"] += 1
        distractors = {i.code for i in g.impairments if i.status not in POS} - set(gp)
        dis_total += len(distractors)
        dis_err += len(distractors & set(pp))
        for lab, tol in TOL.items():
            gv, pv = _max(g, lab), _max(p, lab)
            if gv is not None:
                lab_n[lab] += 1
                lab_ok[lab] += pv is not None and abs(gv - pv) <= tol
        smoker_ok += g.smoker == p.smoker
        conf[(triage(g).level, triage(p).level)] += 1

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    n = len(golds)
    under = sum(v for (gl, pl), v in conf.items() if LEVELS.index(pl) < LEVELS.index(gl))
    return {
        "n_docs": n, "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "distractor_error_rate": dis_err / dis_total if dis_total else 0.0,
        "status_accuracy": status_ok / status_n if status_n else None,
        "page_accuracy": page_ok / page_n if page_n else None,
        "lab_accuracy": {k: lab_ok[k] / lab_n[k] for k in lab_n},
        "smoker_accuracy": smoker_ok / n if n else None,
        "triage_accuracy": sum(v for (gl, pl), v in conf.items() if gl == pl) / n if n else None,
        "under_triage_rate": under / n if n else None,
        "triage_confusion": {f"{gl}->{pl}": v for (gl, pl), v in sorted(conf.items())},
        "per_code_f1": {c: (2 * k["tp"] / (2 * k["tp"] + k["fp"] + k["fn"])) for c, k in sorted(per_code.items())},
    }
