"""Provider-agnostic LLM wrapper with a deterministic mock fallback.

If `OPENAI_API_KEY` is set in the environment, we call `gpt-4o-mini` via the
official OpenAI SDK. Otherwise we return a deterministic, structured mock so
the pipeline still runs end-to-end (the paper documents which results came
from the mock and which from the real API).
"""
from __future__ import annotations
import json
import os
import re
import hashlib
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C


_HAVE_KEY = bool(os.environ.get("OPENAI_API_KEY", "").strip())
_CLIENT = None

CACHE_DIR = ROOT / "data" / "llm_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(key: str) -> Path:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{h}.json"


def _client():
    global _CLIENT
    if _CLIENT is None and _HAVE_KEY:
        from openai import OpenAI
        _CLIENT = OpenAI()
    return _CLIENT


def chat_json(system: str, user: str, *, model: str = C.LLM_MODEL,
              temperature: float = C.LLM_TEMPERATURE, max_tokens: int = 800) -> dict:
    """Send a chat request, expect a JSON object back. Returns dict."""
    cache_key = f"{model}|{temperature}|{system}|{user}"
    cp = _cache_path(cache_key)
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))

    if not _HAVE_KEY:
        out = _mock_response(user)
        out["_provider"] = "mock"
        cp.write_text(json.dumps(out), encoding="utf-8")
        return out

    cl = _client()
    last_txt = ""
    for attempt in range(3):
        try:
            resp = cl.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            txt = resp.choices[0].message.content or "{}"
            last_txt = txt
            try:
                out = json.loads(txt)
            except json.JSONDecodeError:
                # gpt-4o-mini occasionally truncates at max_tokens; try to repair
                out = _repair_json(txt)
                if out is None:
                    raise
            out["_provider"] = "openai"
            cp.write_text(json.dumps(out), encoding="utf-8")
            return out
        except Exception as e:
            if attempt == 2:
                print(f"[llm] giving up after 3 tries: {e}; using mock")
                out = _mock_response(user)
                out["_provider"] = "openai_failed_mock"
                cp.write_text(json.dumps(out), encoding="utf-8")
                return out
            time.sleep(1.5 * (attempt + 1))
    return {}


# --- JSON repair -------------------------------------------------------------

def _repair_json(txt: str):
    """Best-effort recovery of a JSON object truncated at max_tokens.

    gpt-4o-mini in JSON mode never starts with anything other than `{`, but
    it can be cut off mid-string or mid-list. We close any open string, then
    close any open brackets in LIFO order, then try to load again.
    """
    s = txt.strip()
    if not s.startswith("{"):
        return None
    # Walk and track stack; ignore brackets inside strings.
    stack = []
    in_str = False
    esc = False
    last_good = 0
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
            if not stack:
                last_good = i + 1
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()
    # If a string is still open, close it
    repaired = s
    if in_str:
        repaired += '"'
    # Close any remaining brackets
    for ch in reversed(stack):
        repaired += "}" if ch == "{" else "]"
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        # Last resort: return everything up to the last balanced object
        if last_good:
            try:
                return json.loads(s[:last_good])
            except json.JSONDecodeError:
                return None
        return None


# --- Mock fallback -----------------------------------------------------------

_MOCK_PATTERNS = [
    (r"strcpy\s*\(", "CWE-119", "Unbounded copy via strcpy can overflow the destination buffer.",
     "Replace strcpy with strncpy or snprintf and ensure NUL termination."),
    (r"\b(printf|fprintf)\s*\([^,]+\)", "CWE-134", "Unsanitised user input used as a printf format string.",
     "Use printf(\"%s\", input) instead of printf(input)."),
    (r"system\s*\(", "CWE-78", "Concatenated input passed to system() enables OS command injection.",
     "Use execve / subprocess.run with an argv list and validation."),
    (r"\bmd5\b|hashlib\.md5", "CWE-327", "MD5 is cryptographically broken for passwords/tokens.",
     "Use a memory-hard KDF like scrypt or argon2 with a per-user salt."),
    (r"pickle\.loads", "CWE-502", "pickle.loads on untrusted data executes arbitrary code.",
     "Switch to json.loads or another safe deserialiser."),
    (r"SELECT\s.+\+.+", "CWE-89", "SQL string concatenation enables SQL injection.",
     "Use parameterised queries (db.execute(sql, (param,)))."),
    (r"open\s*\([^)]*\+", "CWE-22", "Path concatenation without canonical-prefix check enables traversal.",
     "Use os.path.realpath and verify it starts with the allowed base."),
    (r"random\.(?:randint|choice|random)\b", "CWE-330", "random module is not cryptographically secure.",
     "Use the secrets module for tokens and crypto randomness."),
    (r"defusedxml|fromstring\b", "CWE-611", "Standard XML parsers expand external entities (XXE).",
     "Use defusedxml to disable entity expansion."),
    (r"requests\.get\s*\([^)]*\)", "CWE-918", "Outbound request to user-controlled URL enables SSRF.",
     "Validate the host against an allow-list before issuing the request."),
    (r"free\s*\(", "CWE-416", "Pointer used after free.",
     "Set the pointer to NULL after free to make use-after-free fail loudly."),
    (r"->\s*\w+\s*=", "CWE-476", "Possible NULL dereference on struct field write.",
     "Check the pointer for NULL before dereferencing."),
]


def _mock_response(user: str) -> dict:
    """Deterministic stand-in. Pattern-matches one CWE and emits an explanation+patch."""
    for pat, cwe, expl, fix_hint in _MOCK_PATTERNS:
        if re.search(pat, user, flags=re.IGNORECASE):
            patched = _apply_naive_fix(user, cwe)
            return {
                "is_vulnerable": True,
                "cwe": cwe,
                "vulnerable_lines": [],
                "explanation": expl,
                "fix_hint": fix_hint,
                "root_cause": expl,
                "minimum_change": fix_hint,
                "patched_code": patched,
                "_provider": "mock",
            }
    return {
        "is_vulnerable": False,
        "cwe": "OTHER",
        "vulnerable_lines": [],
        "explanation": "No standard vulnerability pattern matched by the deterministic mock.",
        "fix_hint": "Manual review recommended.",
        "root_cause": "n/a",
        "minimum_change": "n/a",
        "patched_code": user,
        "_provider": "mock",
    }


def _apply_naive_fix(code: str, cwe: str) -> str:
    """Tiny deterministic 'fix' so BLEU/ROUGE has something to score."""
    if cwe == "CWE-119":
        return re.sub(r"strcpy\s*\(([^,]+),\s*([^)]+)\)",
                      r"strncpy(\1, \2, sizeof(\1)-1); \1[sizeof(\1)-1]=0",
                      code)
    if cwe == "CWE-89":
        return re.sub(r"\"\s*\+\s*([A-Za-z_][\w]*)\s*\+\s*\"",
                      r"?\", (\1,)", code)
    if cwe == "CWE-78":
        return code.replace("os.system(", "subprocess.run([")
    if cwe == "CWE-502":
        return code.replace("pickle.loads", "json.loads")
    if cwe == "CWE-330":
        return code.replace("random.randint", "secrets.randbelow")
    if cwe == "CWE-327":
        return code.replace("md5", "scrypt")
    return code


def have_real_key() -> bool:
    return _HAVE_KEY
