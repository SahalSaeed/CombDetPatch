"""Run RAG-augmented explanation (M3) on the top-N highest-confidence positives.

Inputs : results/tables/eval_<dataset>_preds.json (from src/detection/evaluate.py)
Outputs: results/tables/rag_<dataset>.csv
         results/tables/rag_<dataset>.json (raw)
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.rag.retriever import CWERetriever
from src.rag.explain import explain
from src.llm_client import have_real_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--n", type=int, default=C.NUM_RAG_SAMPLES)
    ap.add_argument("--name", default="rag")
    args = ap.parse_args()

    data = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    rows = []
    # Rank by highest confidence in positive class
    triples = list(zip(data["code"], data["conf_pos"], data["y_true"], data["cwe"]))
    triples.sort(key=lambda t: -t[1])
    sample = triples[:args.n]
    retriever = CWERetriever()
    print(f"[rag-eval] running on {len(sample)} samples; provider={'OpenAI' if have_real_key() else 'mock'}")

    for i, (code, conf, gold, gold_cwe) in enumerate(sample):
        ex = explain(code, retriever=retriever)
        cwe_match = (str(ex.get("cwe", "")).upper() == str(gold_cwe).upper())
        rows.append({
            "i": i,
            "gold_label": int(gold),
            "gold_cwe": str(gold_cwe),
            "pred_conf": float(conf),
            "pred_cwe": str(ex.get("cwe", "")),
            "cwe_match": bool(cwe_match),
            "explanation_len": len(str(ex.get("explanation", ""))),
            "explanation": str(ex.get("explanation", ""))[:240],
            "retrieved_top1": (ex.get("retrieved") or [""])[0],
            "provider": ex.get("_provider", "openai"),
        })
        if i % 10 == 0:
            print(f"  {i}/{len(sample)} cwe_match_so_far={sum(r['cwe_match'] for r in rows)}/{len(rows)}")

    out = C.TABLES / f"{args.name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[rag-eval] wrote {out}")
    summary = {
        "n": len(rows),
        "cwe_match_rate": float(sum(r["cwe_match"] for r in rows) / max(1, len(rows))),
        "mean_explanation_len": float(sum(r["explanation_len"] for r in rows) / max(1, len(rows))),
        "provider": "openai" if have_real_key() else "mock",
    }
    (C.TABLES / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
