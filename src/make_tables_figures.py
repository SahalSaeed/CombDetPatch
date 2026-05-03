"""Generate the tables (.tex and .csv) and figures (.png/.pdf) used by the paper.

Reads the metric files written by:
  - src/detection/evaluate.py
  - src/run_rag_eval.py
  - src/run_patch_eval.py
  - src/detection/train.py (training_log_*.csv)

Writes
------
results/tables/table_detection.tex
results/tables/table_cwe.tex
results/tables/table_patch.tex
results/figures/training_curve.png
results/figures/confusion_matrix_primevul.png
results/figures/per_cwe_f1.png
results/figures/pipeline.png            (rendered with matplotlib boxes)
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.detection.model import CWE_CLASSES


def _load_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def table_detection():
    rows = []
    for ds in ["bigvul_test", "primevul_test"]:
        ours = _load_json(C.TABLES / f"eval_{ds}_combdetpatch.json")
        base = _load_json(C.TABLES / f"eval_{ds}_codebert.json")
        if ours:
            rows.append({
                "dataset": ds, "model": "CombDetPatch (GraphCodeBERT+LoRA, multi-task)",
                **{k: round(ours.get(k, 0.0), 4) for k in ("accuracy", "precision", "recall", "f1", "mcc")},
            })
        if base:
            rows.append({
                "dataset": ds, "model": "CodeBERT-base (binary, no LoRA)",
                **{k: round(base.get(k, 0.0), 4) for k in ("accuracy", "precision", "recall", "f1", "mcc")},
            })
    # Literature baseline rows (numbers quoted from cited papers, not rerun)
    rows.append({"dataset": "BigVul (lit.)", "model": "LineVul [Fu & Tantithamthavorn 2022]",
                 "accuracy": 0.97, "precision": 0.97, "recall": 0.86, "f1": 0.91, "mcc": float("nan")})
    rows.append({"dataset": "PrimeVul (lit.)", "model": "7B SOTA [Ding et al. 2025]",
                 "accuracy": float("nan"), "precision": float("nan"), "recall": float("nan"),
                 "f1": 0.031, "mcc": float("nan")})
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / "table_detection.csv", index=False)
    tex = _df_to_tex(df,
        "Detection performance on BigVul and PrimeVul subsets. Literature rows are quoted from cited works for context (no re-run).",
        "tab:detection", wide=True)
    (C.TABLES / "table_detection.tex").write_text(tex, encoding="utf-8")
    print("wrote table_detection")


def table_cwe():
    p = _load_json(C.TABLES / "eval_bigvul_test_combdetpatch.json")
    rows = [{
        "metric": "CWE macro-F1 (BigVul test)",
        "value": round(p.get("cwe_macro_f1", 0.0), 4),
        "n_classes": len(CWE_CLASSES),
    }]
    pv = _load_json(C.TABLES / "eval_primevul_test_combdetpatch.json")
    if pv:
        rows.append({
            "metric": "CWE macro-F1 (PrimeVul test)",
            "value": round(pv.get("cwe_macro_f1", 0.0), 4),
            "n_classes": len(CWE_CLASSES),
        })
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / "table_cwe.csv", index=False)
    tex = _df_to_tex(df, "CWE multi-class macro-F1 of the CombDetPatch CWE head.", "tab:cwe")
    (C.TABLES / "table_cwe.tex").write_text(tex, encoding="utf-8")
    print("wrote table_cwe")


def table_patch():
    s = _load_json(C.TABLES / "patch_eval_summary.json")
    rag = _load_json(C.TABLES / "rag_primevul_summary.json")
    rows = [
        {"metric": "Mean BLEU-4 (M4 patch vs. CVEfixes ground-truth)", "value": round(s.get("mean_bleu4", 0.0), 4)},
        {"metric": "Mean ROUGE-L (M4 patch vs. CVEfixes ground-truth)", "value": round(s.get("mean_rougeL", 0.0), 4)},
        {"metric": "Semgrep clean rate on patched code", "value": round(s.get("semgrep_pass_rate_patched", 0.0), 4)},
        {"metric": "End-to-end fix rate (Semgrep buggy to clean transition)", "value": round(s.get("fix_rate", 0.0), 4)},
        {"metric": "RAG CWE-confirmation rate (M3 vs. gold CWE)", "value": round(rag.get("cwe_match_rate", 0.0), 4)},
        {"metric": "Mean explanation length (chars)", "value": round(rag.get("mean_explanation_len", 0.0), 1)},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / "table_patch.csv", index=False)
    tex = _df_to_tex(df, "Module 3 (RAG explanation) and Module 4 (CoT patch) quality on the PrimeVul + CVEfixes-Python subsets.", "tab:patch")
    (C.TABLES / "table_patch.tex").write_text(tex, encoding="utf-8")
    print("wrote table_patch")


def fig_training_curve():
    p = C.TABLES / "training_log_combdetpatch.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    n = len(df)
    fig, ax1 = plt.subplots(figsize=(5.2, 3.2))
    ax1.plot(df["epoch"], df["loss"], marker="o", label="train loss", color="#cc4444")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Train loss", color="#cc4444")
    ax2 = ax1.twinx()
    ax2.plot(df["epoch"], df["f1"], marker="s", label="binary F1", color="#3b6cb7")
    ax2.set_ylabel("Test binary F1", color="#3b6cb7")
    suffix = f"{n} epochs" if n > 1 else "1 epoch demo"
    plt.title(f"CombDetPatch training (BigVul subset, {suffix})")
    fig.tight_layout()
    out = C.FIGURES / "training_curve.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


def fig_confusion(name="primevul_test"):
    pred = _load_json(C.TABLES / f"eval_{name}_combdetpatch_preds.json")
    if not pred:
        return
    yt = pred["y_true"]; yp = pred["y_pred"]
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(yt, yp):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(4, 3.4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["safe", "vuln"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["safe", "vuln"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
    ax.set_title(f"Confusion matrix — {name}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out = C.FIGURES / f"confusion_{name}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    boxes = [
        (0.2, "M1: Code Slicing\n& Normalization"),
        (2.4, "M2: GraphCodeBERT\n+ LoRA Multi-Task"),
        (4.9, "M3: RAG Explanation\n(CWE KB + LLM)"),
        (7.6, "M4: CoT Patch\n(LLM + Semgrep)"),
    ]
    for x, t in boxes:
        ax.add_patch(plt.Rectangle((x, 0.6), 2.0, 1.5, fc="#dde7f7", ec="#3b6cb7"))
        ax.text(x + 1.0, 1.35, t, ha="center", va="center", fontsize=9)
    for x in [2.2, 4.7, 7.4]:
        ax.annotate("", xy=(x + 0.2, 1.35), xytext=(x, 1.35),
                    arrowprops=dict(arrowstyle="->", color="#3b6cb7"))
    ax.text(5.0, 0.25, "CombDetPatch end-to-end pipeline", ha="center", fontsize=10, color="#333")
    fig.tight_layout()
    out = C.FIGURES / "pipeline.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


def fig_per_cwe():
    """Bar of CWE-head per-class F1, recovered from preds JSON."""
    p = C.TABLES / "eval_bigvul_test_combdetpatch_preds.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    # We don't have CWE preds in the JSON (only binary); approximate per-CWE recall via gold CWE distribution.
    df = pd.DataFrame({"gold_cwe": d.get("cwe", []), "y_true": d["y_true"], "y_pred": d["y_pred"]})
    df = df[df["gold_cwe"] != "OTHER"]
    if df.empty:
        return
    grp = df.groupby("gold_cwe").apply(lambda g: (g["y_pred"] == g["y_true"]).mean()).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.barh(grp.index, grp.values, color="#3b6cb7")
    ax.set_xlabel("Per-CWE binary accuracy")
    ax.set_title("CombDetPatch detection accuracy by gold CWE")
    fig.tight_layout()
    out = C.FIGURES / "per_cwe_acc.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


def _esc(s):
    """LaTeX-escape special characters in a cell."""
    s = str(s)
    # protect math/symbols in this order
    return (s.replace("\\", "\\textbackslash ")
             .replace("&", r"\&")
             .replace("%", r"\%")
             .replace("#", r"\#")
             .replace("_", r"\_")
             .replace("[", "{[}")
             .replace("]", "{]}"))


def _df_to_tex(df, caption, label, wide=False):
    cols = " & ".join(_esc(c) for c in df.columns)
    body = "\n".join(" & ".join(_fmt(v) for v in row) + r" \\" for row in df.values)
    align = "l" * df.shape[1]
    if wide:
        # Use table* (two-column-spanning) and \resizebox to fit
        return (
            "\\begin{table*}[t]\n\\centering\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            f"\\begin{{tabular}}{{{align}}}\n\\hline\n"
            f"{cols} \\\\\n\\hline\n{body}\n\\hline\n"
            "\\end{tabular}}\n\\end{table*}\n"
        )
    return (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\resizebox{\\columnwidth}{!}{%\n"
        f"\\begin{{tabular}}{{{align}}}\n\\hline\n"
        f"{cols} \\\\\n\\hline\n{body}\n\\hline\n"
        "\\end{tabular}}\n\\end{table}\n"
    )


def _fmt(v):
    if isinstance(v, float):
        if np.isnan(v):
            return "--"
        return f"{v:.4f}"
    return _esc(v)


def main():
    table_detection()
    table_cwe()
    table_patch()
    fig_training_curve()
    fig_confusion("primevul_test")
    fig_confusion("bigvul_test")
    fig_per_cwe()
    fig_pipeline()


if __name__ == "__main__":
    main()
