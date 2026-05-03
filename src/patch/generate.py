"""Generate a patch for a vulnerable function using the CoT prompt."""
from __future__ import annotations
from src.llm_client import chat_json
from src.patch.cot_prompt import SYSTEM, build_user

MAX_CODE_CHARS = 3000


def generate_patch(code: str, cwe: str, explanation: str = "") -> dict:
    if len(code) > MAX_CODE_CHARS:
        code = code[:MAX_CODE_CHARS] + "\n/* ... truncated for prompt size */"
    user = build_user(code, cwe, explanation)
    # 2048 leaves enough room for the patched function to be returned in full
    # without truncating the JSON closing braces.
    out = chat_json(SYSTEM, user, max_tokens=2048)
    out.setdefault("root_cause", "")
    out.setdefault("minimum_change", "")
    out.setdefault("patched_code", code)
    return out
