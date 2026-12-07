"""Synthetic Attending Physician Statements (APS) with ground truth.

Real APS files are protected health information, so there is no public
dataset. This generator writes multi-page clinic records that contain the
things that make APS review hard in practice:

* abbreviations and varied wording (T2DM / DM2 / "type 2 diabetes"),
* negations ("denies chest pain, no hx of CAD"),
* ruled-out work-ups ("r/o MI - troponin negative"),
* family history that must NOT be counted as the applicant's impairment,
* lab values spread over several visits, medications, smoking status,
* the important fact sometimes appearing only once, on a late page,
* scanned-record noise: OCR typos ("hypertenison", "atrial fibrilation"),
* diagnoses given only as ICD-10 codes ("Dx: E11.9"),
* paraphrases with no textbook term ("BP elevated on repeat visits, started lisinopril"),
* hedged exclusions ("CAD was considered but felt unlikely") and casual family
  history ("Dad had a heart attack in his fifties").
The share of these harder forms is set by `hard` (default 0.35). Keyword rules
are expected to struggle with them; that is the point of the comparison.

Each document carries the exact ground truth (impairments, status, pages,
labs) so extraction and triage can be scored automatically.
"""
from __future__ import annotations

import random

from .schema import APSDocument, APSExtraction, Impairment, Lab, Medication

DOC_YEAR = 2026

# code -> (surface forms, typical meds, plausible "history" phrasing?)
SURFACE = {
    "diabetes_t2": (["type 2 diabetes mellitus", "T2DM", "DM2", "type II diabetes", "non-insulin dependent diabetes"],
                    ["metformin 1000 mg BID", "empagliflozin 10 mg daily", "sitagliptin 100 mg daily"]),
    "diabetes_t1": (["type 1 diabetes", "T1DM", "insulin-dependent diabetes since childhood"],
                    ["insulin glargine 22 units qHS", "insulin lispro sliding scale"]),
    "hypertension": (["hypertension", "HTN", "essential hypertension", "high blood pressure"],
                     ["lisinopril 20 mg daily", "amlodipine 5 mg daily", "hydrochlorothiazide 25 mg daily"]),
    "hyperlipidemia": (["hyperlipidemia", "HLD", "dyslipidemia", "high cholesterol"],
                       ["atorvastatin 40 mg daily", "rosuvastatin 10 mg daily"]),
    "cad": (["coronary artery disease", "CAD", "ischemic heart disease"], ["aspirin 81 mg daily", "clopidogrel 75 mg"]),
    "myocardial_infarction": (["myocardial infarction", "NSTEMI", "STEMI", "heart attack"], ["metoprolol 50 mg BID"]),
    "atrial_fibrillation": (["atrial fibrillation", "AFib", "paroxysmal AF"], ["apixaban 5 mg BID"]),
    "stroke": (["stroke", "CVA", "transient ischemic attack (TIA)"], ["clopidogrel 75 mg daily"]),
    "breast_cancer": (["breast cancer", "invasive ductal carcinoma of the left breast", "DCIS"], ["tamoxifen 20 mg"]),
    "prostate_cancer": (["prostate cancer", "adenocarcinoma of the prostate"], ["tamsulosin 0.4 mg"]),
    "colon_cancer": (["colon cancer", "colorectal adenocarcinoma"], []),
    "melanoma": (["melanoma", "malignant melanoma of the back"], []),
    "depression": (["major depressive disorder", "MDD", "depression"], ["sertraline 50 mg daily", "escitalopram 10 mg"]),
    "anxiety": (["generalized anxiety disorder", "GAD", "anxiety disorder"], ["buspirone 10 mg BID"]),
    "sleep_apnea": (["obstructive sleep apnea", "OSA"], ["CPAP nightly"]),
    "asthma": (["asthma", "mild intermittent asthma", "reactive airway disease"], ["albuterol inhaler PRN"]),
    "copd": (["COPD", "chronic obstructive pulmonary disease", "emphysema"], ["tiotropium inhaler daily"]),
    "obesity": (["obesity", "morbid obesity", "class II obesity"], []),
    "ckd": (["chronic kidney disease stage 3", "CKD 3a", "chronic renal insufficiency"], []),
    "hepatitis_c": (["hepatitis C", "HCV infection", "chronic hep C"], ["sofosbuvir/velpatasvir (completed)"]),
    "alcohol_use_disorder": (["alcohol use disorder", "alcohol dependence", "ETOH abuse"], ["naltrexone 50 mg daily"]),
}
ICD10 = {"diabetes_t2": "E11.9", "diabetes_t1": "E10.9", "hypertension": "I10", "hyperlipidemia": "E78.5",
         "cad": "I25.10", "myocardial_infarction": "I25.2", "atrial_fibrillation": "I48.91", "stroke": "Z86.73",
         "breast_cancer": "Z85.3", "prostate_cancer": "Z85.46", "colon_cancer": "Z85.038", "melanoma": "Z85.820",
         "depression": "F33.1", "anxiety": "F41.1", "sleep_apnea": "G47.33", "asthma": "J45.909", "copd": "J44.9",
         "obesity": "E66.9", "ckd": "N18.31", "hepatitis_c": "B18.2", "alcohol_use_disorder": "F10.20"}
PARAPHRASE = {
    "diabetes_t2": "elevated A1c on two occasions, diabetes, type 2, started oral agents",
    "hypertension": "BP elevated on repeat visits, started lisinopril for elevated blood pressure",
    "hyperlipidemia": "elevated LDL on fasting panel, statin started for lipid disorder",
    "cad": "multivessel coronary disease on catheterization",
    "atrial_fibrillation": "irregularly irregular rhythm on ECG consistent with a-fib, anticoagulated",
    "depression": "low mood and anhedonia meeting criteria for a depressive episode, on SSRI",
    "anxiety": "chronic excessive worry, diagnosed with an anxiety condition, on buspirone",
    "sleep_apnea": "sleep study showed AHI 28, uses CPAP nightly",
    "asthma": "intermittent wheeze responsive to bronchodilator, reactive airways",
    "obesity": "weight management counseling for BMI over 30",
    "ckd": "persistently reduced kidney function, eGFR in the 40s for over a year",
}
HEDGED = ["{s} was considered but felt unlikely after a normal work-up.",
          "Screened for {s}: not present.", "Concern for {s} not supported by imaging."]
CASUAL_FAMILY = ["Her mom passed from {s} at {a}.", "Dad had {s} in his fifties.", "Pt's sibling recently dx with {s}."]
CANCERS = {"breast_cancer", "prostate_cancer", "colon_cancer", "melanoma"}
EVENTS = {"myocardial_infarction", "stroke"}  # usually "history" events
WEIGHTS = {"hypertension": 8, "hyperlipidemia": 7, "diabetes_t2": 5, "obesity": 5, "depression": 4, "anxiety": 4,
           "asthma": 3, "sleep_apnea": 3, "cad": 2, "myocardial_infarction": 1.5, "atrial_fibrillation": 1.5,
           "breast_cancer": 1.5, "prostate_cancer": 1.2, "copd": 1.2, "ckd": 1, "stroke": 0.8, "melanoma": 0.8,
           "colon_cancer": 0.7, "hepatitis_c": 0.6, "alcohol_use_disorder": 0.8, "diabetes_t1": 0.5}
NEGATION_TEMPLATES = ["Denies {s}.", "No history of {s}.", "Negative for {s}.", "Pt denies any hx of {s}.",
                      "No known {s}."]
RULEOUT_TEMPLATES = ["Work-up to rule out {s}: results negative, {s} excluded.",
                     "r/o {s} - testing unremarkable, not consistent with {s}."]
FAMILY = ["Mother", "Father", "Brother", "Sister", "Maternal grandmother", "Paternal uncle"]
FIRST = ["Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey", "Jamie", "Riley", "Avery", "Quinn"]
LAST = ["Nguyen", "Smith", "Patel", "Garcia", "Kowalski", "Okafor", "Martin", "Chen", "Haddad", "Rossi"]
FILLER = ["Patient is alert and oriented x3, in no acute distress.", "HEENT: normocephalic, atraumatic.",
          "Lungs clear to auscultation bilaterally.", "Abdomen soft, non-tender, non-distended.",
          "Extremities: no edema.", "Discussed diet and regular exercise.", "Return to clinic as scheduled.",
          "Immunizations reviewed and up to date.", "Reviewed outside records.", "Skin: warm and dry."]


def _choose_impairments(rng: random.Random) -> list[str]:
    n = rng.choices([0, 1, 2, 3, 4, 5], weights=[20, 28, 25, 15, 8, 4])[0]
    codes = list(WEIGHTS)
    chosen: list[str] = []
    while len(chosen) < n:
        c = rng.choices(codes, weights=[WEIGHTS[x] for x in codes])[0]
        if c in chosen or (c == "diabetes_t1" and "diabetes_t2" in chosen) or (
                c == "diabetes_t2" and "diabetes_t1" in chosen):
            continue
        chosen.append(c)
        if c == "myocardial_infarction" and "cad" not in chosen and rng.random() < 0.8:
            chosen.append("cad")
    return chosen


def _ocr(word: str, rng: random.Random) -> str:
    """One OCR-style typo in a long word (swap two letters or drop one)."""
    if len(word) < 7 or word.isupper():
        return word
    i = rng.randrange(2, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:] if rng.random() < 0.5 else word[:i] + word[i + 1:]


def _surface(code: str, rng: random.Random, hard: float) -> tuple[str, str]:
    """Returns (form, text) where form is plain | ocr | icd | paraphrase."""
    s = rng.choice(SURFACE[code][0])
    if rng.random() >= hard:
        return "plain", s
    forms = ["ocr", "icd"] + (["paraphrase"] if code in PARAPHRASE else [])
    form = rng.choice(forms)
    if form == "ocr":
        words = s.split()
        j = max(range(len(words)), key=lambda k: len(words[k]))
        words[j] = _ocr(words[j], rng)
        return form, " ".join(words)
    if form == "icd":
        return form, f"ICD-10 {ICD10[code]}"
    return form, PARAPHRASE[code]


def generate_document(doc_id: str, seed: int, hard: float = 0.35) -> APSDocument:
    rng = random.Random(seed)
    codes = _choose_impairments(rng)
    n_pages = rng.randint(4, 9)
    pages: list[list[str]] = [[] for _ in range(n_pages)]
    truth = APSExtraction()
    smoker = rng.choices(["never", "former", "current"], weights=[6, 3, 2])[0]
    if "copd" in codes:
        smoker = rng.choice(["former", "current"])
    truth.smoker = smoker

    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    sex = rng.choice(["M", "F"])
    if "breast_cancer" in codes and sex == "M":
        sex = "F"
    if "prostate_cancer" in codes:
        sex = "M"
    age = rng.randint(28, 68)
    visit_years = sorted(rng.sample(range(DOC_YEAR - 6, DOC_YEAR + 1), k=min(n_pages, 7)))
    while len(visit_years) < n_pages:
        visit_years.append(visit_years[-1])
    for i in range(n_pages):
        pages[i].append(f"ATTENDING PHYSICIAN STATEMENT - Page {i + 1} of {n_pages}")
        pages[i].append(f"Patient: {name}   Sex: {sex}   Age at record request: {age}   Record ID: {doc_id}")
        pages[i].append(f"Visit date: {visit_years[i]}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")

    # --- applicant's own impairments
    for c in codes:
        _, meds = SURFACE[c]
        # where it appears: sometimes only once on a late page (the "needle")
        if rng.random() < 0.25:
            mention_pages = [rng.randint(max(0, n_pages - 3), n_pages - 1)]
        else:
            mention_pages = sorted(rng.sample(range(n_pages), k=rng.randint(1, min(3, n_pages))))
        first_visit = visit_years[mention_pages[0]]
        if c in CANCERS or c in EVENTS or (c == "hepatitis_c" and rng.random() < 0.7):
            status = "history"
            onset = rng.randint(first_visit - 12, first_visit - 1)
        else:
            status = "active"
            onset = rng.randint(first_visit - 10, first_visit)
        first_line = ""
        for j, pg in enumerate(mention_pages):
            form, s = _surface(c, rng, hard)
            if status == "history":
                detail = {"breast_cancer": "s/p lumpectomy and radiation, in remission",
                          "prostate_cancer": "s/p radical prostatectomy, PSA undetectable",
                          "colon_cancer": "s/p resection and chemotherapy, NED on surveillance colonoscopy",
                          "melanoma": "s/p wide local excision, no recurrence",
                          "myocardial_infarction": "treated with PCI and stent",
                          "stroke": "no residual deficits",
                          "hepatitis_c": "treated, sustained virologic response"}.get(c, "resolved")
                line = rng.choice([f"PMH: {s} ({onset}), {detail}.", f"History of {s} in {onset}; {detail}.",
                                   f"Past history significant for {s} dx {onset}, {detail}."])
            else:
                ctrl = rng.choice(["well controlled", "suboptimally controlled", "stable", "ongoing"])
                line = rng.choice([f"Assessment: {s}, {ctrl}.", f"Problem list: {s} (dx {onset}) - {ctrl}.",
                                   f"Pt with known {s} since {onset}, {ctrl}.", f"Dx: {s}. Continue current plan."])
                if form == "paraphrase":
                    line = rng.choice([f"Since {onset}: {s}.", f"Assessment: {s}; {ctrl}."])
            pages[pg].append(line)
            first_line = first_line or line
            if j == 0 and meds:
                med = rng.choice(meds)
                pages[pg].append(f"Medications: {med}.")
                truth.medications.append(Medication(name=med.split()[0], page=pg + 1))
        truth.impairments.append(Impairment(code=c, status=status, onset=str(onset), page=mention_pages[0] + 1,
                                            evidence=first_line, all_pages=[p + 1 for p in mention_pages]))

    # --- distractors: negations, rule-outs, family history (must not be counted)
    negatable = [c for c in SURFACE if c not in codes]
    for c in rng.sample(negatable, k=rng.randint(1, 3)):
        pg = rng.randrange(n_pages)
        tmpl = rng.choice(HEDGED if rng.random() < hard else NEGATION_TEMPLATES)
        pages[pg].append(tmpl.format(s=rng.choice(SURFACE[c][0])))
        truth.impairments.append(Impairment(code=c, status="ruled_out", page=pg + 1))
    if rng.random() < 0.35:
        c = rng.choice([x for x in ["myocardial_infarction", "stroke", "breast_cancer", "colon_cancer"]
                        if x not in codes] or ["stroke"])
        pg = rng.randrange(n_pages)
        pages[pg].append(rng.choice(RULEOUT_TEMPLATES).format(s=rng.choice(SURFACE[c][0])))
        truth.impairments.append(Impairment(code=c, status="ruled_out", page=pg + 1))
    for _ in range(rng.randint(0, 2)):
        c = rng.choice(["breast_cancer", "colon_cancer", "myocardial_infarction", "diabetes_t2", "stroke",
                        "prostate_cancer", "alcohol_use_disorder"])
        if c in codes:
            continue
        pg = rng.randrange(n_pages)
        if rng.random() < hard:
            pages[pg].append(rng.choice(CASUAL_FAMILY).format(s=rng.choice(SURFACE[c][0]), a=rng.randint(45, 80)))
        else:
            rel = rng.choice(FAMILY)
            pages[pg].append(f"Family history: {rel} with {rng.choice(SURFACE[c][0])} at age {rng.randint(45, 80)}.")
        truth.impairments.append(Impairment(code=c, status="family_history", page=pg + 1))

    # --- vitals and labs (consistent with impairments), on several visits
    for pg in sorted(rng.sample(range(n_pages), k=min(n_pages, rng.randint(2, 4)))):
        sbp = rng.randint(138, 168) if "hypertension" in codes else rng.randint(108, 132)
        dbp = rng.randint(86, 102) if "hypertension" in codes else rng.randint(66, 84)
        bmi = round(rng.uniform(30.5, 42.0) if "obesity" in codes else rng.uniform(20.5, 29.4), 1)
        pages[pg].append(f"Vitals: BP {sbp}/{dbp} mmHg, HR {rng.randint(58, 92)}, BMI {bmi} kg/m2.")
        truth.labs += [Lab(name="systolic_bp", value=sbp, page=pg + 1), Lab(name="diastolic_bp", value=dbp, page=pg + 1),
                       Lab(name="bmi", value=bmi, page=pg + 1)]
        if rng.random() < 0.7:
            a1c = round(rng.uniform(6.6, 10.8) if any(c in codes for c in ("diabetes_t2", "diabetes_t1"))
                        else rng.uniform(4.8, 5.9), 1)
            ldl = rng.randint(135, 195) if "hyperlipidemia" in codes else rng.randint(70, 129)
            pages[pg].append(f"Labs: HbA1c {a1c}%, LDL {ldl} mg/dL, eGFR "
                             f"{rng.randint(38, 58) if 'ckd' in codes else rng.randint(75, 110)} mL/min.")
            truth.labs += [Lab(name="hba1c", value=a1c, page=pg + 1), Lab(name="ldl", value=ldl, page=pg + 1)]

    smoke_line = {"never": "Social: never smoker. Drinks socially.",
                  "former": f"Social: former smoker, quit {rng.randint(DOC_YEAR - 15, DOC_YEAR - 1)}.",
                  "current": f"Social: current smoker, {rng.randint(5, 25)} cigarettes/day, counseled on cessation."}
    pages[rng.randrange(n_pages)].append(smoke_line[smoker])

    for pg in pages:  # pad with routine exam text and shuffle the clinical lines after the header
        body = pg[3:] + rng.sample(FILLER, k=rng.randint(3, 6))
        rng.shuffle(body)
        pg[3:] = body
    return APSDocument(doc_id=doc_id, pages=["\n".join(p) for p in pages], truth=truth)


def generate_dataset(n: int, seed: int = 7, hard: float = 0.35) -> list[APSDocument]:
    return [generate_document(f"APS-{i:04d}", seed * 100_003 + i, hard) for i in range(n)]
