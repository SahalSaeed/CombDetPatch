"""Embed CWE entries with HF transformers (MiniLM) + mean-pooling, save vectors.

We use raw transformers instead of sentence-transformers to avoid a known
segfault on Windows when transformers 4.46 + sentence-transformers 5.x +
torch 2.5 are loaded together. Cosine similarity is computed in numpy at
retrieval time (faiss is optional).
"""
from __future__ import annotations
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C


def _mean_pool(last_hidden, mask):
    mask = mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def _embed(texts, model_name=C.EMBED_MODEL, batch=8, device=None):
    from transformers import AutoTokenizer, AutoModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = texts[i:i+batch]
            enc = tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            o = model(**enc)
            v = _mean_pool(o.last_hidden_state, enc["attention_mask"])
            v = torch.nn.functional.normalize(v, p=2, dim=-1)
            out.append(v.cpu().numpy())
    return np.concatenate(out, axis=0).astype("float32")


def main():
    cwe_path = C.KB / "cwe.json"
    if not cwe_path.exists():
        from src.rag.build_cwe_kb import main as build_cwe
        build_cwe()
    entries = json.loads(cwe_path.read_text(encoding="utf-8"))
    texts = [f"{e['id']} {e['name']}. {e['desc']} Example: {e['example']}" for e in entries]
    print(f"[index] embedding {len(texts)} CWE entries with {C.EMBED_MODEL} ...")
    vecs = _embed(texts)
    np.save(C.KB / "cwe_vectors.npy", vecs)
    (C.KB / "cwe_texts.json").write_text(json.dumps(texts, indent=2), encoding="utf-8")
    print(f"[index] wrote cwe_vectors.npy ({vecs.shape}) -> {C.KB}")


if __name__ == "__main__":
    main()
