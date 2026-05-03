"""Module 1 - lightweight code normalization (variable renaming + comment strip).

We deliberately avoid a heavy AST/CFG dependency for the demonstration. Tree-sitter
based callee-stub extraction is documented in the methodology as future work.
"""
from __future__ import annotations
import re

_C_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_PY_COMMENT_RE = re.compile(r"#[^\n]*")
_TRIPLE_RE = re.compile(r"('''|\"\"\")[\s\S]*?\1")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z_0-9]*)\b")

C_KEYWORDS = {
    "void","int","char","short","long","float","double","unsigned","signed",
    "if","else","for","while","do","switch","case","break","continue","return",
    "struct","enum","typedef","union","sizeof","const","static","extern","goto",
    "NULL","true","false","auto","volatile","register","inline","main","printf",
    "scanf","strcpy","strncpy","strlen","memcpy","memset","malloc","free",
    "fopen","fclose","fread","fwrite","exit","abort","system","getenv",
    "default","fprintf","stderr","stdout","stdin","include","define",
}
PY_KEYWORDS = {
    "def","return","if","else","elif","for","while","import","from","as","try",
    "except","finally","raise","class","with","yield","lambda","pass","break",
    "continue","in","is","not","and","or","True","False","None","self","print",
    "len","range","str","int","float","list","dict","tuple","set","open","input",
    "type","isinstance","getattr","setattr","__init__","__main__",
}


def normalize(code: str, language: str = "c") -> str:
    """Strip comments and rename user identifiers to var_0, var_1, ...

    Keeps language keywords and the small library-call vocabulary intact so that
    the model still has a useful signal about what API is being called.
    """
    if not code:
        return ""
    if language == "py":
        code = _TRIPLE_RE.sub("", code)
        code = _PY_COMMENT_RE.sub("", code)
        keywords = PY_KEYWORDS
    else:
        code = _C_COMMENT_RE.sub("", code)
        keywords = C_KEYWORDS

    counter = {"n": 0}
    mapping: dict[str, str] = {}

    def repl(m):
        ident = m.group(1)
        if ident in keywords or ident.isupper():
            return ident
        if ident not in mapping:
            mapping[ident] = f"var_{counter['n']}"
            counter["n"] += 1
        return mapping[ident]

    return _IDENT_RE.sub(repl, code)
