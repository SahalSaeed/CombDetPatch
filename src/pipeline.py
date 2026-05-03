"""End-to-end CombDetPatch pipeline.

Usage
-----
python src/pipeline.py --code "vulnerable function string" --language c
python src/pipeline.py --file path/to/code.py --language py
"""
from __future__ import annotations
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import sys
import json
import argparse
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.detection.model import CombDetPatchModel, get_tokenizer, ID2CWE
from src.data.normalize import normalize
from src.rag.retriever import CWERetriever
from src.rag.explain import explain
from src.patch.generate import generate_patch
from src.patch.verify import bleu_rouge, semgrep_pass


def detect(code: str, ckpt_path: Path, normalize_lang: str = "c") -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = state.get("model_name", C.DETECTION_MODEL_NAME)
    use_lora = state.get("use_lora", True)
    tok = get_tokenizer(model_name)
    model = CombDetPatchModel(model_name=model_name, use_lora=use_lora).to(device)
    model.load_state_dict(state["state_dict"], strict=False)
    model.eval()

    norm = normalize(code, normalize_lang)
    enc = tok(norm, truncation=True, padding="max_length", max_length=C.MAX_SEQ_LEN, return_tensors="pt").to(device)
    with torch.no_grad():
        log_b, log_c = model(enc["input_ids"], enc["attention_mask"])
        prob_b = torch.softmax(log_b, dim=-1)[0]
        prob_c = torch.softmax(log_c, dim=-1)[0]
    return {
        "is_vulnerable": bool(prob_b.argmax().item()),
        "vuln_confidence": float(prob_b[1].item()),
        "predicted_cwe": ID2CWE[int(prob_c.argmax().item())],
        "cwe_confidence": float(prob_c.max().item()),
    }


def run(code: str, ckpt_path: Path, language: str = "c") -> dict:
    detection = detect(code, ckpt_path, normalize_lang=language)
    out = {"detection": detection}
    if detection["vuln_confidence"] >= C.RAG_CONFIDENCE_THRESHOLD:
        retriever = CWERetriever()
        explanation = explain(code, retriever=retriever)
        cwe = explanation.get("cwe") or detection["predicted_cwe"]
        patch = generate_patch(code, cwe, explanation.get("explanation", ""))
        sg_pass = semgrep_pass(patch.get("patched_code", code), language="python" if language == "py" else "c")
        out.update({
            "explanation": explanation,
            "patch": patch,
            "semgrep_passed": sg_pass,
        })
    else:
        out["note"] = "Detection confidence below RAG threshold; no explanation/patch generated."
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=str, default=None)
    ap.add_argument("--file", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=str(C.CHECKPOINTS / "combdetpatch_lora.pt"))
    ap.add_argument("--language", type=str, default="c", choices=["c", "py"])
    args = ap.parse_args()
    if args.file:
        code = Path(args.file).read_text(encoding="utf-8")
    elif args.code:
        code = args.code
    else:
        raise SystemExit("provide --code or --file")
    out = run(code, Path(args.ckpt), language=args.language)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
