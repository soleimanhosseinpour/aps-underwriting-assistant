# APS Underwriting Assistant — medical-record triage for life insurance

A prototype that reads an **Attending Physician Statement (APS)**, the multi-page medical record
that life-insurance underwriters review by hand, and returns:

* the applicant's **impairments** (active vs past), each with the **page and a verbatim quote**,
* key values (HbA1c, blood pressure, BMI, LDL, eGFR) and smoking status,
* things that are mentioned but are **not** the applicant's condition (denied, ruled out, family history),
* a **triage level** (simple / moderate / complex) with the rule that triggered it, so the file
  goes to the right underwriting queue. It is decision support, not a risk decision.

## Why this problem (Munich Re evidence)

| Source | What it says |
|---|---|
| Munich Re Canada (Life), *Machine Learning Engineer*, Toronto | Role operationalises proprietary and off-the-shelf models (Llama, GPT-4o, NuExtract are named) to solve challenges in **medical risk assessment** |
| Munich Re Canada, *Large language models in underwriting and claims* (2024) | Much underwriting data is unstructured and locked in documents such as APS; LLMs can extract and summarise the impairments relevant to an underwriter |
| Munich Re Life US, *Integrating ML for efficient underwriting of APS records* | Medical records are among the most time-consuming documents; digitised APS can be indexed with medical-concept bookmarks per page and triaged by medical complexity (e.g. diabetes, cancer, coronary disease) |
| Munich Re Life US, *alitheia: Beyond the model* | Putting manuals and EHRs into an LLM alone is not practical; the value is in combining LLMs with underwriter expertise and controls |

The prototype follows that direction: **LLM extraction + verifiable evidence + transparent,
underwriter-editable rules**, with a self-hosted model option so medical data can stay in-house.

## Pipeline

```
APS (PDF / text) ─► pages ─┬─► rule baseline: term dictionary + NegEx-style context ──► page bookmarks
                           └─► LLM extraction (Gemini or self-hosted via OpenAI-compatible API, e.g. vLLM)
                                   └─► evidence check: quote must be on the cited page (fuzzy match);
                                       wrong page is corrected, missing quote ⇒ flagged "review"
                     hybrid = LLM + any positive the rules found that the LLM missed (flagged)
                ─► triage rules (rules.yaml, editable by underwriters) ─► Markdown summary + JSON
```

## Data: synthetic APS with ground truth

Real APS are protected health information, so `synth.py` generates multi-page records with
exact labels: impairments with status and pages, labs, medications, smoking. Besides plain
wording it adds, at a configurable rate (`--hard`, default 0.35), the things that make real
records hard: OCR typos from scanned pages, diagnoses given only as ICD-10 codes, paraphrases
without textbook terms, hedged exclusions ("considered but felt unlikely") and casual
family history ("Dad had a heart attack in his fifties").

## Results

### Rule-based baselines (300 synthetic APS, measured, no LLM)

| Method | Precision | Recall | F1 | Distractor errors* | Triage accuracy | Under-triage** |
|---|---|---|---|---|---|---|
| keyword dictionary (naive) | 0.330 | 0.835 | 0.473 | 1.000 | 0.400 | 0.000 |
| dictionary + NegEx-style rules | 0.597 | 0.835 | 0.696 | 0.332 | 0.610 | 0.020 |
| same rules, template-only text (`--hard 0`) | 1.000 | 1.000 | 1.000 | 0.000 | 0.950 | 0.000 |

\* share of denied / ruled-out / family-history mentions wrongly reported as the applicant's impairment.
\** complex cases sent to a simpler queue (the costly error).

**What this shows:** on clean template text, keyword rules look perfect, so a synthetic
benchmark without realistic variation would be meaningless. With realistic phrasing the rules
miss 16% of impairments, report a third of the family-history and ruled-out mentions as the
applicant's own, and triage only 61% of files correctly. Example (`process_aps.py --demo`): a
sibling's "ETOH abuse" and a hepatitis C that was "considered but felt unlikely" are counted as
the applicant's, which sends a moderate file to the complex queue.

### LLM and hybrid (fill in after `run_eval.py --llm`)

| Method | Precision | Recall | F1 | Distractor errors | Page accuracy | Evidence verified | Triage acc. | Under-triage | s/doc |
|---|---|---|---|---|---|---|---|---|---|
| Gemini 2.5 Flash | | | | | | | | | |
| hybrid (Gemini + rules) | | | | | | | | | |
| self-hosted Qwen2.5-7B (vLLM) | | | | | | | | | |

## Quick start

```bash
pip install -e ".[local,dev]" && pytest
python scripts/run_eval.py --n 300                         # rule baselines (no API)
python scripts/process_aps.py --demo --method negex        # example summary

export GEMINI_API_KEY=...
python scripts/run_eval.py --n 100 --llm                   # LLM + hybrid
python scripts/process_aps.py path/to/record.pdf --method hybrid

# keep data in-house: any OpenAI-compatible server, e.g. vLLM
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
LLM_BACKEND=openai OPENAI_BASE_URL=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
  python scripts/run_eval.py --n 100 --llm --name local-qwen7b
```

## Design decisions

* **Evidence or it didn't happen**: every impairment carries a page and quote; the quote is
  checked against the page in code. Underwriters can jump to the source, and unsupported items
  are flagged rather than silently trusted.
* **Status matters as much as the term**: "no history of CAD" and "father had CAD" contain the
  term but are not the applicant's impairment. The metrics score this explicitly.
* **Rules for routing, not for risk**: triage thresholds live in `rules.yaml`, readable and
  editable by underwriters, and every decision lists the rule that fired (auditability).
* **Under-triage reported separately**: sending a complex case to a fast lane is far more
  costly than the reverse, so it is tracked on its own.
* **Self-hosting path**: the same code runs against a local model via an OpenAI-compatible
  endpoint, relevant when medical records cannot leave the company network.

## Limitations

Synthetic data can't replace a validation set of real, de-identified APS labelled by
underwriters; the generator's phenomena and rates are assumptions. The impairment list and
triage thresholds are illustrative, not an underwriting manual.

## Sources

- [Munich Re Canada: Machine Learning Engineer (Toronto)](https://careerstore.munichre.com/job/Toronto-Machine-Learning-Engineer-ON/1157566255)
- [Munich Re Canada: Large language models in underwriting and claims](https://www.munichre.com/ca-life/en/perspectives/2024/large-language-models-in-underwriting-and-claims.html)
- [Munich Re Life US: Integrating ML for efficient underwriting of APS records](https://www.munichre.com/us-life/en/insights/future-of-risk/integrating-machine-learning-efficient-underwriting-attending-physician-statements-records.en.html)
- [Munich Re Life US: Beyond the model, alitheia](https://www.munichre.com/us-life/en/insights/future-of-risk/beyond-the-model-building-assessments-risk-tools-for-EHRs-in-alitheia.en.html)
