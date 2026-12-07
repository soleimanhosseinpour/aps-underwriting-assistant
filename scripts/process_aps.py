"""Process one APS (PDF or text) into an underwriter summary.

  python scripts/process_aps.py record.pdf --method llm    --out outputs/
  python scripts/process_aps.py record.txt --method negex                # no API, rule-based
  python scripts/process_aps.py --demo                                   # a synthetic record

Text files: pages separated by form feeds (\\f) or lines '=== PAGE n ==='.
"""
import argparse
import re
from pathlib import Path

from apsassist.evaluate import merge_hybrid
from apsassist.lexicon import lexicon_extract
from apsassist.report import to_markdown
from apsassist.synth import generate_document
from apsassist.triage import triage

p = argparse.ArgumentParser()
p.add_argument("path", nargs="?")
p.add_argument("--method", choices=["negex", "llm", "hybrid"], default="hybrid")
p.add_argument("--out", default="outputs")
p.add_argument("--demo", action="store_true")
a = p.parse_args()


def read_pages(path: str) -> list[str]:
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader

        return [pg.extract_text() or "" for pg in PdfReader(path).pages]
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"\f|^=== PAGE \d+ ===$", text, flags=re.MULTILINE)
    return [x.strip() for x in parts if x.strip()]


if a.demo:
    doc = generate_document("DEMO-001", 2024)
    pages, doc_id = doc.pages, doc.doc_id
else:
    pages, doc_id = read_pages(a.path), Path(a.path).stem

if a.method == "negex":
    ex = lexicon_extract(pages)
else:
    from apsassist.llm_extract import Extractor

    ex = Extractor().extract(pages)
    if a.method == "hybrid":
        ex = merge_hybrid(ex, lexicon_extract(pages))
md = to_markdown(doc_id, ex, triage(ex), len(pages))
Path(a.out).mkdir(parents=True, exist_ok=True)
Path(a.out, f"{doc_id}.md").write_text(md)
Path(a.out, f"{doc_id}.json").write_text(ex.model_dump_json(indent=2))
print(md)
