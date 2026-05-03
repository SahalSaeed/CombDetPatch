"""Run CoT patch generation (M4) on the CVEfixes-Python subset and verify.

Outputs
-------
results/tables/patch_eval.csv
results/tables/patch_eval_summary.json
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.patch.generate import generate_patch
from src.patch.verify import bleu_rouge, semgrep_pass
from src.llm_client import have_real_key


def main():
    df = pd.read_parquet(C.SUBSETS / "cvefixes_python.parquet").head(C.NUM_PATCH_SAMPLES)
    print(f"[patch-eval] running on {len(df)} pairs; provider={'OpenAI' if have_real_key() else 'mock'}")
    rows = []
    for i, r in df.iterrows():
        out = generate_patch(r["buggy"], r["cwe"])
        patched = out.get("patched_code", r["buggy"])
        scores = bleu_rouge(patched, r["fix"])
        sg_buggy = semgrep_pass(r["buggy"], language="python")
        sg_patched = semgrep_pass(patched, language="python")
        rows.append({
            "id": r.get("id", f"pair_{i}"),
            "cwe": r["cwe"],
            "bleu4": scores["bleu4"],
            "rougeL": scores["rougeL"],
            "semgrep_buggy_clean": sg_buggy,
            "semgrep_patched_clean": sg_patched,
            "fixed_by_patch": (not sg_buggy) and sg_patched,
            "provider": out.get("_provider", "openai"),
            "patched_code": patched,
        })
        if i % 10 == 0:
            print(f"  {i}/{len(df)} avg_bleu={sum(x['bleu4'] for x in rows)/max(1,len(rows)):.3f}")

    pdf = pd.DataFrame(rows)
    out_csv = C.TABLES / "patch_eval.csv"
    pdf.to_csv(out_csv, index=False)
    summary = {
        "n": len(pdf),
        "mean_bleu4": float(pdf["bleu4"].mean()),
        "mean_rougeL": float(pdf["rougeL"].mean()),
        "semgrep_pass_rate_patched": float(pdf["semgrep_patched_clean"].mean()),
        "fix_rate": float(pdf["fixed_by_patch"].mean()),
        "provider": "openai" if have_real_key() else "mock",
    }
    (C.TABLES / "patch_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[patch-eval] wrote {out_csv}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
