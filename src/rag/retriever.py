"""Top-k cosine retrieval over the CWE knowledge base.

Uses raw transformers + numpy dot product (faiss optional for our 50-entry KB).
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.rag.build_index import _embed


class CWERetriever:
    def __init__(self):
        self.entries = json.loads((C.KB / "cwe.json").read_text(encoding="utf-8"))
        self.texts = json.loads((C.KB / "cwe_texts.json").read_text(encoding="utf-8"))
        self.vectors = np.load(C.KB / "cwe_vectors.npy")  # (N, D), L2-normalised

    def retrieve(self, query: str, k: int = C.RETRIEVE_K):
        q = _embed([query])  # (1, D)
        sims = (self.vectors @ q.T).ravel()
        idxs = np.argsort(-sims)[:k]
        out = []
        for i in idxs:
            e = self.entries[i]
            out.append({"score": float(sims[i]), "id": e["id"], "name": e["name"],
                        "desc": e["desc"], "example": e["example"]})
        return out
