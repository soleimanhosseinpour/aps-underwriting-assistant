"""LLM extraction with page-level evidence, plus evidence verification.

Backends:
  * Gemini (cloud)                    – LLM_BACKEND=gemini, GEMINI_API_KEY
  * any OpenAI-compatible endpoint    – LLM_BACKEND=openai, OPENAI_BASE_URL, LLM_MODEL
    e.g. a self-hosted model served with vLLM (Llama, Qwen, NuExtract) so medical
    records never leave the company network.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import time

from pydantic import ValidationError

from .schema import IMPAIRMENTS, APSExtraction

SYSTEM = ("You are an assistant to a life-insurance underwriter. You read Attending Physician Statements "
          "and extract only facts written in the record. Never infer a diagnosis that is not written.")

PROMPT = """Pages of an Attending Physician Statement (APS):
{pages}

Extract the APPLICANT's medical impairments using ONLY these codes:
{codes}

For each impairment give:
- code
- status: "active" (current condition / under treatment), "history" (past, resolved or in remission),
  "ruled_out" (explicitly denied, negative work-up or excluded), or "family_history" (a relative has it)
- onset (year if written), details (stage/control/treatment, short), page (number),
  evidence (verbatim quote <= 25 words from that page)
Also extract labs (hba1c, systolic_bp, diastolic_bp, ldl, bmi, egfr) with value and page,
medications (name, page) and smoker status (current/former/never/unknown).

Return JSON: {{"impairments": [...], "labs": [...], "medications": [...], "smoker": "..."}}"""


def format_pages(pages: list[str]) -> str:
    return "\n\n".join(f"=== PAGE {i} ===\n{p}" for i, p in enumerate(pages, start=1))


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0) if m else text)


class Extractor:
    def __init__(self, backend: str | None = None, model: str | None = None):
        self.backend = backend or os.environ.get("LLM_BACKEND", "gemini")
        if self.backend == "gemini":
            from google import genai

            self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
            self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        else:
            from openai import OpenAI

            self.client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"),
                                 api_key=os.environ.get("OPENAI_API_KEY", "local"))
            self.model = model or os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    def _complete(self, prompt: str) -> str:
        for attempt in range(4):
            try:
                if self.backend == "gemini":
                    from google.genai import types

                    r = self.client.models.generate_content(
                        model=self.model, contents=prompt,
                        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0,
                                                           response_mime_type="application/json"))
                    return r.text or ""
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0.0, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
                return r.choices[0].message.content or ""
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        return ""

    def extract(self, pages: list[str]) -> APSExtraction:
        codes = "\n".join(f"- {k}: {v}" for k, v in IMPAIRMENTS.items())
        prompt = PROMPT.format(pages=format_pages(pages), codes=codes)
        for _ in range(2):
            raw = self._complete(prompt)
            try:
                data = _parse(raw)
                data["impairments"] = [i for i in data.get("impairments", []) if i.get("code") in IMPAIRMENTS]
                data["labs"] = [x for x in data.get("labs", []) if x.get("name") in
                                {"hba1c", "systolic_bp", "diastolic_bp", "ldl", "total_cholesterol", "bmi", "egfr", "alt"}
                                and isinstance(x.get("value"), (int, float))]
                return verify(APSExtraction.model_validate(data), pages)
            except (ValueError, ValidationError) as e:
                prompt += f"\n\nThe previous output was invalid ({str(e)[:200]}). Return valid JSON only."
        return APSExtraction()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def verify(ex: APSExtraction, pages: list[str], threshold: float = 0.85) -> APSExtraction:
    """Mark each impairment verified if its quote is (nearly) found on the cited page.
    If not on the cited page but on another, fix the page number. Unverified items
    stay in the output, flagged for the underwriter."""
    for imp in ex.impairments:
        q = _norm(imp.evidence)
        if not q:
            imp.verified = False
            continue
        order = ([imp.page] if imp.page and 1 <= imp.page <= len(pages) else []) + list(range(1, len(pages) + 1))
        imp.verified = False
        for pno in order:
            text = _norm(pages[pno - 1])
            if q in text or _fuzzy_contains(q, text, threshold):
                imp.verified, imp.page = True, pno
                break
    return ex


def _fuzzy_contains(q: str, text: str, threshold: float) -> bool:
    n = len(q)
    if n == 0 or len(text) < n // 2:
        return False
    step = max(1, n // 4)
    best = 0.0
    for i in range(0, max(1, len(text) - n + 1), step):
        best = max(best, difflib.SequenceMatcher(None, q, text[i: i + n]).ratio())
        if best >= threshold:
            return True
    return False
