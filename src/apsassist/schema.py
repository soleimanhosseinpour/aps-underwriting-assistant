from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["active", "history", "ruled_out", "family_history"]

# Canonical impairment codes used everywhere (lexicon, generator, LLM prompt, triage rules)
IMPAIRMENTS = {
    "diabetes_t2": "Type 2 diabetes mellitus",
    "diabetes_t1": "Type 1 diabetes mellitus",
    "hypertension": "Hypertension",
    "hyperlipidemia": "Hyperlipidemia",
    "cad": "Coronary artery disease",
    "myocardial_infarction": "Myocardial infarction",
    "atrial_fibrillation": "Atrial fibrillation",
    "stroke": "Stroke / TIA",
    "breast_cancer": "Breast cancer",
    "prostate_cancer": "Prostate cancer",
    "colon_cancer": "Colorectal cancer",
    "melanoma": "Melanoma",
    "depression": "Major depressive disorder",
    "anxiety": "Generalized anxiety disorder",
    "sleep_apnea": "Obstructive sleep apnea",
    "asthma": "Asthma",
    "copd": "COPD",
    "obesity": "Obesity",
    "ckd": "Chronic kidney disease",
    "hepatitis_c": "Hepatitis C",
    "alcohol_use_disorder": "Alcohol use disorder",
}


class Impairment(BaseModel):
    code: str = Field(description="one of the canonical codes")
    status: Status
    onset: str | None = Field(None, description="year or date first diagnosed, if stated")
    details: str | None = Field(None, description="stage, severity, treatment, control")
    page: int | None = Field(None, description="1-based page where the evidence is")
    evidence: str = Field("", description="short verbatim quote from that page")
    verified: bool | None = None
    all_pages: list[int] = Field(default_factory=list, description="ground truth only: every page that mentions it")


class Lab(BaseModel):
    name: Literal["hba1c", "systolic_bp", "diastolic_bp", "ldl", "total_cholesterol", "bmi", "egfr", "alt"]
    value: float
    date: str | None = None
    page: int | None = None


class Medication(BaseModel):
    name: str
    page: int | None = None


class APSExtraction(BaseModel):
    impairments: list[Impairment] = []
    labs: list[Lab] = []
    medications: list[Medication] = []
    smoker: Literal["current", "former", "never", "unknown"] = "unknown"


class Triage(BaseModel):
    level: Literal["simple", "moderate", "complex"]
    reasons: list[str] = []


class APSDocument(BaseModel):
    doc_id: str
    pages: list[str]
    truth: APSExtraction | None = None   # only for synthetic documents
