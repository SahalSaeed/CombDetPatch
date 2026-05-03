"""Three-step Chain-of-Thought patch generation prompt (Module 4).

Adapted from Nong et al. 2024 (VSP) and aligned with the proposed methodology
in Section 3.5 of the literature review:
  Step 1: state the root cause in one sentence.
  Step 2: identify the minimum code change required.
  Step 3: emit the patched function.
We pack all three steps into a single LLM call and require strict-JSON output.
"""
from __future__ import annotations

SYSTEM = (
    "You are an expert secure-coding engineer. Given a function and a candidate "
    "CWE, perform the following three reasoning steps internally, then return "
    "STRICT JSON only with keys: root_cause (string), minimum_change (string), "
    "patched_code (string).\n"
    "Step 1: state the root cause in one sentence.\n"
    "Step 2: identify the minimum code change that eliminates the vulnerability "
    "while preserving functionality.\n"
    "Step 3: produce the patched function in the same language."
)


def build_user(code: str, cwe: str, explanation: str = "") -> str:
    expl = f"Explanation: {explanation}\n" if explanation else ""
    return (
        f"CWE: {cwe}\n{expl}"
        f"Vulnerable function:\n```\n{code}\n```\n"
        "Return STRICT JSON only."
    )
