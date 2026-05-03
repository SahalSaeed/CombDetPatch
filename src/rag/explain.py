"""Module 3 - prompt the LLM with retrieved CWE context to explain a vulnerability."""
from __future__ import annotations
import json
from src.llm_client import chat_json
from src.rag.retriever import CWERetriever


SYSTEM = (
    "You are a senior application-security engineer. Given a function, decide "
    "whether it is vulnerable, identify the most likely CWE, point to the "
    "suspicious lines, and give a short root-cause explanation. Answer as "
    "STRICT JSON with EXACTLY these keys: is_vulnerable (bool), cwe (string "
    "like 'CWE-89'), vulnerable_lines (list of int line numbers, max 5), "
    "explanation (one short sentence, <=200 chars), fix_hint (one short "
    "sentence, <=200 chars). Do NOT echo the function body. Do NOT include "
    "any other keys. Keep total output under 400 characters."
)

MAX_CODE_CHARS = 3000


def _build_user(code: str, retrieved):
    if len(code) > MAX_CODE_CHARS:
        code = code[:MAX_CODE_CHARS] + "\n/* ... truncated for prompt size */"
    ctx = "\n".join(f"- {r['id']} {r['name']}: {r['desc']}" for r in retrieved)
    return (
        f"Knowledge-base context (top-{len(retrieved)} CWE candidates):\n{ctx}\n\n"
        f"Function under analysis:\n```\n{code}\n```\n"
        "Return STRICT JSON only with the keys listed above."
    )


def explain(code: str, retriever: CWERetriever | None = None) -> dict:
    retriever = retriever or CWERetriever()
    retrieved = retriever.retrieve(code, k=3)
    user = _build_user(code, retrieved)
    out = chat_json(SYSTEM, user, max_tokens=600)
    out.setdefault("retrieved", [r["id"] for r in retrieved])
    return out
