"""Evaluate a trained CombDetPatch / baseline checkpoint on a parquet split."""
from __future__ import annotations
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import sys
import json
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.detection.model import CombDetPatchModel, get_tokenizer
from src.detection.train import CodeDS, evaluate_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, required=True, help="parquet path")
    ap.add_argument("--out", type=str, required=True, help="json metrics path")
    ap.add_argument("--max_rows", type=int, default=2000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model_name = state.get("model_name", C.DETECTION_MODEL_NAME)
    use_lora = state.get("use_lora", True)
    tok = get_tokenizer(model_name)
    model = CombDetPatchModel(model_name=model_name, use_lora=use_lora).to(device)
    model.load_state_dict(state["state_dict"], strict=False)
    df = pd.read_parquet(args.data).head(args.max_rows)
    loader = DataLoader(CodeDS(df, tok), batch_size=C.EVAL_BATCH, shuffle=False)
    m = evaluate_model(model, loader, device)
    save = {k: v for k, v in m.items() if k not in ("y_true", "y_pred", "conf_pos")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(save, f, indent=2)
    # Also store predictions for confusion matrix and confidence-ranked sampling
    extras = {"y_true": m["y_true"], "y_pred": m["y_pred"], "conf_pos": m["conf_pos"], "code": df["code"].astype(str).tolist(), "cwe": df.get("cwe", pd.Series(["OTHER"]*len(df))).astype(str).tolist()}
    with open(args.out.replace(".json", "_preds.json"), "w") as f:
        json.dump(extras, f)
    print(json.dumps(save, indent=2))


if __name__ == "__main__":
    main()
