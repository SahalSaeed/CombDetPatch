"""Train CombDetPatch detection model on the BigVul subset.

Saves
-----
results/checkpoints/combdetpatch_lora.pt    (LoRA adapters + heads)
results/tables/training_log.csv             (per-epoch metrics)
"""
from __future__ import annotations
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import sys
import time
import json
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.detection.model import CombDetPatchModel, get_tokenizer, CWE2ID
from src.data.normalize import normalize


class CodeDS(Dataset):
    def __init__(self, df, tokenizer, max_len=C.MAX_SEQ_LEN, normalize_code=True, language="c"):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len
        self.normalize_code = normalize_code
        self.language = language

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        code = str(row["code"])
        if self.normalize_code:
            code = normalize(code, self.language)
        enc = self.tok(code, truncation=True, padding="max_length",
                       max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(int(row["label"])),
            "cwe": torch.tensor(CWE2ID.get(str(row.get("cwe", "OTHER")), CWE2ID["OTHER"])),
        }


def evaluate_model(model, loader, device):
    model.eval()
    yp_bin, yt_bin, yp_cwe, yt_cwe, conf_pos = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            log_b, log_c = model(ids, mask)
            prob_b = torch.softmax(log_b, dim=-1)
            yp_bin.extend(prob_b.argmax(dim=-1).cpu().tolist())
            yt_bin.extend(batch["label"].tolist())
            conf_pos.extend(prob_b[:, 1].cpu().tolist())
            yp_cwe.extend(log_c.argmax(dim=-1).cpu().tolist())
            yt_cwe.extend(batch["cwe"].tolist())
    acc = accuracy_score(yt_bin, yp_bin)
    p, r, f, _ = precision_recall_fscore_support(yt_bin, yp_bin, average="binary", zero_division=0)
    mcc = matthews_corrcoef(yt_bin, yp_bin) if len(set(yt_bin)) > 1 else 0.0
    cwe_macro_f1 = precision_recall_fscore_support(yt_cwe, yp_cwe, average="macro", zero_division=0)[2]
    return {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "mcc": float(mcc),
        "cwe_macro_f1": float(cwe_macro_f1),
        "y_true": yt_bin,
        "y_pred": yp_bin,
        "conf_pos": conf_pos,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch", type=int, default=C.TRAIN_BATCH)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--max_train", type=int, default=C.TRAIN_SIZE)
    ap.add_argument("--max_test", type=int, default=C.TEST_SIZE)
    ap.add_argument("--out", type=str, default=str(C.CHECKPOINTS / "combdetpatch_lora.pt"))
    ap.add_argument("--baseline", action="store_true",
                    help="Train CodeBERT baseline (no LoRA, no CWE head used in eval)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device}")

    train_df = pd.read_parquet(C.SUBSETS / "bigvul_train.parquet").head(args.max_train)
    test_df = pd.read_parquet(C.SUBSETS / "bigvul_test.parquet").head(args.max_test)
    print(f"[train] train={len(train_df)} test={len(test_df)}")

    if args.baseline:
        model_name = C.BASELINE_MODEL_NAME
        use_lora = False
        out_path = str(C.CHECKPOINTS / "codebert_baseline.pt")
    else:
        model_name = C.DETECTION_MODEL_NAME
        use_lora = True
        out_path = args.out

    tok = get_tokenizer(model_name)
    model = CombDetPatchModel(model_name=model_name, use_lora=use_lora).to(device)
    print(f"[train] params total={sum(p.numel() for p in model.parameters()):,} "
          f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    train_loader = DataLoader(CodeDS(train_df, tok), batch_size=args.batch, shuffle=True)
    test_loader = DataLoader(CodeDS(test_df, tok), batch_size=C.EVAL_BATCH, shuffle=False)

    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    ce = torch.nn.CrossEntropyLoss()

    log_rows = []
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        total = 0.0
        for step, batch in enumerate(train_loader):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            yb = batch["label"].to(device)
            yc = batch["cwe"].to(device)
            log_b, log_c = model(ids, mask)
            loss = ce(log_b, yb) + 0.5 * ce(log_c, yc)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item()
            if step % 25 == 0:
                print(f"  epoch={ep} step={step}/{len(train_loader)} loss={loss.item():.4f}")
        avg_loss = total / max(1, len(train_loader))
        metrics = evaluate_model(model, test_loader, device)
        dt = time.time() - t0
        print(f"[train] epoch={ep} loss={avg_loss:.4f} acc={metrics['accuracy']:.4f} "
              f"f1={metrics['f1']:.4f} mcc={metrics['mcc']:.4f} cwe_macro_f1={metrics['cwe_macro_f1']:.4f} time={dt:.1f}s")
        log_rows.append({
            "epoch": ep, "loss": avg_loss, "elapsed_s": dt,
            "accuracy": metrics["accuracy"], "precision": metrics["precision"],
            "recall": metrics["recall"], "f1": metrics["f1"], "mcc": metrics["mcc"],
            "cwe_macro_f1": metrics["cwe_macro_f1"],
        })

    state = {"state_dict": model.state_dict(), "model_name": model_name, "use_lora": use_lora}
    torch.save(state, out_path)
    print(f"[train] saved checkpoint -> {out_path}")
    name = "baseline" if args.baseline else "combdetpatch"
    log_path = C.TABLES / f"training_log_{name}.csv"
    pd.DataFrame(log_rows).to_csv(log_path, index=False)
    print(f"[train] log -> {log_path}")


if __name__ == "__main__":
    main()
