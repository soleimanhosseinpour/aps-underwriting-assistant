import json

from apsassist.evaluate import merge_hybrid, score
from apsassist.lexicon import lexicon_extract, tag_pages
from apsassist.llm_extract import verify
from apsassist.report import to_markdown
from apsassist.schema import APSExtraction, Impairment, Lab
from apsassist.synth import generate_dataset, generate_document
from apsassist.triage import triage

PAGES = [
    ("Visit 2024. Assessment: T2DM, suboptimally controlled. Labs: HbA1c 9.4%, LDL 140 mg/dL.\n"
     "Family history: Mother with breast cancer at age 60."),
    ("Denies chest pain. No history of coronary artery disease.\nVitals: BP 152/96 mmHg, HR 70, BMI 31.2 kg/m2.\n"
     "Social: current smoker, 10 cigarettes/day."),
]


def test_negex_context_rules():
    ex = lexicon_extract(PAGES)
    status = {i.code: i.status for i in ex.impairments}
    assert status == {"diabetes_t2": "active", "breast_cancer": "family_history", "cad": "ruled_out"}
    assert ex.smoker == "current"
    assert max(x.value for x in ex.labs if x.name == "systolic_bp") == 152
    naive = {i.code: i.status for i in lexicon_extract(PAGES, use_context=False).impairments}
    assert naive["cad"] == "active"  # the naive tagger is fooled by the negation


def test_page_bookmarks():
    hits = tag_pages(PAGES)
    assert any(h.code == "cad" and h.page == 2 for h in hits)


def test_triage_rules():
    ex = lexicon_extract(PAGES)
    t = triage(ex)
    assert t.level == "complex" and any("hba1c" in r for r in t.reasons)
    simple = APSExtraction(impairments=[Impairment(code="hyperlipidemia", status="active")],
                           labs=[Lab(name="systolic_bp", value=124)], smoker="never")
    assert triage(simple).level == "simple"
    old_cancer = APSExtraction(impairments=[Impairment(code="melanoma", status="history", onset="2010")])
    recent_cancer = APSExtraction(impairments=[Impairment(code="melanoma", status="history", onset="2023")])
    assert triage(old_cancer).level == "moderate" and triage(recent_cancer).level == "complex"


def test_generator_ground_truth_is_consistent():
    d = generate_document("X", 1)
    text = "\n".join(d.pages)
    for imp in d.truth.impairments:
        if imp.status in ("active", "history"):
            assert imp.evidence and imp.evidence in d.pages[imp.page - 1]
            assert imp.page in imp.all_pages
    for lab in d.truth.labs:
        assert f"{lab.value:g}" in text
    docs = generate_dataset(5, seed=3)
    assert [x.model_dump() for x in docs] == [x.model_dump() for x in generate_dataset(5, seed=3)]


def test_score_perfect_and_distractors():
    docs = generate_dataset(20, seed=11, hard=0.0)
    golds = [d.truth for d in docs]
    r = score(golds, golds)
    assert r["f1"] == 1.0 and r["triage_accuracy"] == 1.0 and r["distractor_error_rate"] == 0.0
    naive = score(golds, [lexicon_extract(d.pages, use_context=False) for d in docs])
    assert naive["distractor_error_rate"] == 1.0 and naive["precision"] < 1.0


def test_verify_evidence_and_fix_page():
    ex = APSExtraction(impairments=[
        Impairment(code="cad", status="ruled_out", page=1, evidence="No history of coronary artery disease"),
        Impairment(code="diabetes_t2", status="active", page=1, evidence="Assessment: T2DM, suboptimaly controlled"),
        Impairment(code="asthma", status="active", page=1, evidence="severe persistent asthma since 2001"),
    ])
    v = verify(ex, PAGES)
    assert v.impairments[0].verified and v.impairments[0].page == 2       # page corrected
    assert v.impairments[1].verified                                      # fuzzy match tolerates typo
    assert v.impairments[2].verified is False                             # invented quote is flagged


def test_hybrid_and_report():
    llm = APSExtraction(impairments=[Impairment(code="diabetes_t2", status="active", page=1, verified=True)])
    hyb = merge_hybrid(llm, lexicon_extract(PAGES))
    assert {i.code for i in hyb.impairments} == {"diabetes_t2"} and hyb.smoker == "current"
    md = to_markdown("D1", lexicon_extract(PAGES), triage(lexicon_extract(PAGES)), 2)
    assert "Triage: COMPLEX" in md and "NOT the applicant" in md
    json.loads(hyb.model_dump_json())
