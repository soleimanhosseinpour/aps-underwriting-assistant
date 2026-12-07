"""Generate synthetic APS documents and compare extraction methods.

  python scripts/run_eval.py --n 200                       # rule-based baselines only (no API key)
  python scripts/run_eval.py --n 100 --llm                 # + Gemini and hybrid
  LLM_BACKEND=openai OPENAI_BASE_URL=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
      python scripts/run_eval.py --n 100 --llm --name local-qwen7b   # self-hosted model
"""
import argparse
import json
import time
from pathlib import Path

from apsassist.evaluate import merge_hybrid, score
from apsassist.lexicon import lexicon_extract
from apsassist.synth import generate_dataset

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=200)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--hard", type=float, default=0.35, help="share of hard phrasings (0 = templates only)")
p.add_argument("--llm", action="store_true")
p.add_argument("--name", default="")
a = p.parse_args()

docs = generate_dataset(a.n, a.seed, a.hard)
golds = [d.truth for d in docs]
Path("data").mkdir(exist_ok=True)
with open(f"data/synthetic_aps_n{a.n}_seed{a.seed}.jsonl", "w") as f:
    f.writelines(d.model_dump_json() + "\n" for d in docs)

results, timing = {}, {}
for name, fn in [("lexicon_naive", lambda d: lexicon_extract(d.pages, use_context=False)),
                 ("lexicon_negex", lambda d: lexicon_extract(d.pages, use_context=True))]:
    t0 = time.perf_counter()
    preds = [fn(d) for d in docs]
    timing[name] = (time.perf_counter() - t0) / len(docs)
    results[name] = score(golds, preds)

if a.llm:
    from apsassist.llm_extract import Extractor

    ex = Extractor()
    label = a.name or ex.model.split("/")[-1]
    t0 = time.perf_counter()
    llm_preds = []
    for i, d in enumerate(docs):
        llm_preds.append(ex.extract(d.pages))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(docs)}")
    timing[label] = (time.perf_counter() - t0) / len(docs)
    results[label] = score(golds, llm_preds)
    lex = [lexicon_extract(d.pages) for d in docs]
    results[f"hybrid({label}+negex)"] = score(golds, [merge_hybrid(p, x) for p, x in zip(llm_preds, lex)])
    verified = [i.verified for p in llm_preds for i in p.impairments if i.status in ("active", "history")]
    results[label]["evidence_verified_rate"] = sum(bool(v) for v in verified) / len(verified) if verified else None

for k in results:
    results[k]["seconds_per_doc"] = timing.get(k, timing.get(k.split("(")[-1].split("+")[0], None))
Path("results").mkdir(exist_ok=True)
out = Path(f"results/eval_n{a.n}_seed{a.seed}_hard{a.hard}{'_' + a.name if a.name else ''}.json")
out.write_text(json.dumps(results, indent=1))

cols = ["precision", "recall", "f1", "distractor_error_rate", "status_accuracy", "page_accuracy",
        "triage_accuracy", "under_triage_rate"]
print("| Method | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
for k, r in results.items():
    print(f"| {k} | " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
print(json.dumps({k: {"lab_accuracy": r["lab_accuracy"], "smoker": r["smoker_accuracy"],
                      "confusion": r["triage_confusion"]} for k, r in results.items()}, indent=1))
