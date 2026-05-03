"""Verify a patched function with Semgrep + BLEU/ROUGE."""
from __future__ import annotations
import os
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


_NLTK_OK = False
def _ensure_nltk():
    global _NLTK_OK
    if _NLTK_OK:
        return
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            pass
    _NLTK_OK = True


def bleu_rouge(pred: str, ref: str) -> dict:
    _ensure_nltk()
    pred_tokens = pred.split()
    ref_tokens = [ref.split()]
    sm = SmoothingFunction().method1
    bleu = sentence_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=sm)
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    rouge = sc.score(ref, pred)["rougeL"].fmeasure
    return {"bleu4": float(bleu), "rougeL": float(rouge)}


def semgrep_pass(code: str, language: str = "python") -> bool:
    """Return True if Semgrep finds no issues with the auto ruleset."""
    if shutil.which("semgrep") is None:
        return _heuristic_semgrep(code, language)
    suffix = ".py" if language == "python" else ".c"
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run(
            ["semgrep", "--quiet", "--json", "--config", "auto", path],
            capture_output=True, text=True, timeout=90,
        )
        try:
            j = json.loads(r.stdout or "{}")
            return len(j.get("results", [])) == 0
        except json.JSONDecodeError:
            return False
    except Exception:
        return _heuristic_semgrep(code, language)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _heuristic_semgrep(code: str, language: str) -> bool:
    """Lightweight pattern check used when Semgrep is unavailable."""
    bad = [
        "strcpy(", "system(", "pickle.loads", "md5(", "hashlib.md5",
        "random.randint", "random.choice", "random.random", "eval(", "exec(",
        " + uid", " + name", " + host", "os.system",
    ]
    return not any(b in code for b in bad)
