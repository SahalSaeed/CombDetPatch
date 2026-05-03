"""CodeBERT-base binary baseline (no LoRA, same data, same heads).

Wrapper that re-uses src/detection/train.py with --baseline.
"""
from __future__ import annotations
import os
import sys
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C


if __name__ == "__main__":
    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    env["PYTHONPATH"] = str(ROOT)
    cmd = [sys.executable, str(ROOT / "src" / "detection" / "train.py"),
           "--baseline", "--epochs", str(C.EPOCHS), "--batch", str(C.TRAIN_BATCH),
           "--max_train", str(C.TRAIN_SIZE), "--max_test", str(C.TEST_SIZE)]
    subprocess.run(cmd, env=env, check=True)
