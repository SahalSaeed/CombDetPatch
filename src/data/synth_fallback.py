"""Synthetic BigVul-style fallback used only if HF download fails.

Generates plausible vulnerable C functions (buffer overflows, format-string,
double-free) and matched safe versions. Quality is low; the only purpose is
to keep the rest of the pipeline runnable for demonstration.
"""
from __future__ import annotations
import random
from pathlib import Path
import pandas as pd
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C


VULN_TEMPLATES = [
    ("CWE-119", "void v{i}(char *src){{ char buf[16]; strcpy(buf, src); }}"),
    ("CWE-787", "void v{i}(int *p, int n){{ for(int i=0;i<=n;i++) p[i]=i; }}"),
    ("CWE-476", "void v{i}(struct s *p){{ p->x = 1; }}"),
    ("CWE-416", "void v{i}(){{ char *p=malloc(8); free(p); printf(\"%s\",p); }}"),
    ("CWE-134", "void v{i}(char *u){{ printf(u); }}"),
    ("CWE-20",  "int v{i}(int x){{ int a[10]; return a[x]; }}"),
    ("CWE-125", "int v{i}(int *p, int n){{ return p[n]; }}"),
    ("CWE-264", "void v{i}(){{ setuid(0); system(\"/bin/sh\"); }}"),
    ("CWE-200", "void v{i}(){{ printf(\"key=%s\\n\", getenv(\"SECRET\")); }}"),
    ("CWE-189", "int v{i}(int a, int b){{ return a*b; }}"),
]
SAFE_TEMPLATES = [
    "void s{i}(const char *src){{ char buf[16]; strncpy(buf, src, sizeof(buf)-1); buf[15]=0; }}",
    "void s{i}(int *p, int n){{ for(int i=0;i<n;i++) p[i]=i; }}",
    "void s{i}(struct s *p){{ if(p) p->x = 1; }}",
    "void s{i}(){{ char *p=malloc(8); if(p){{ free(p); p=NULL; }} }}",
    "void s{i}(const char *u){{ printf(\"%s\", u); }}",
    "int s{i}(int x){{ int a[10]; if(x>=0 && x<10) return a[x]; return -1; }}",
    "int s{i}(int *p, int n, int k){{ if(k<n) return p[k]; return -1; }}",
    "void s{i}(){{ /* drop privs */ if(setuid(getuid())!=0) return; }}",
    "void s{i}(){{ /* never log secrets */ printf(\"redacted\\n\"); }}",
    "long s{i}(long a, long b){{ if(b!=0 && a>LONG_MAX/b) return -1; return a*b; }}",
]


def _gen(n, vuln=True):
    rng = random.Random(C.SEED + (1 if vuln else 2))
    rows = []
    for i in range(n):
        if vuln:
            cwe, tmpl = rng.choice(VULN_TEMPLATES)
            rows.append({"code": tmpl.format(i=i), "label": 1, "cwe": cwe})
        else:
            tmpl = rng.choice(SAFE_TEMPLATES)
            rows.append({"code": tmpl.format(i=i), "label": 0, "cwe": "OTHER"})
    return rows


def build_synthetic_bigvul():
    train = pd.DataFrame(_gen(750, True) + _gen(750, False))
    test = pd.DataFrame(_gen(200, True) + _gen(200, False))
    train = train.sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    test = test.sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    train.to_parquet(C.SUBSETS / "bigvul_train.parquet", index=False)
    test.to_parquet(C.SUBSETS / "bigvul_test.parquet", index=False)
    print(f"[synth] wrote train={len(train)} test={len(test)}")
    return len(train), len(test)
