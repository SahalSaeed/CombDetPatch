"""Module 2 - GraphCodeBERT + LoRA + multi-task heads (binary + CWE).

Architecture
------------
Encoder    : microsoft/graphcodebert-base (RoBERTa, 125M)
PEFT       : LoRA adapters on attention query/value projections (r=16, a=32)
Heads      : two linear classification heads on the [CLS] token
   - binary head: 2 classes (vuln / safe)
   - CWE head   : 11 classes (top-10 CWE in BigVul + OTHER)
Loss       : L = CE(binary) + 0.5 * CE(CWE)
"""
from __future__ import annotations
import torch
from torch import nn
from transformers import RobertaModel, RobertaTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import config as C


CWE_CLASSES = [
    "CWE-119","CWE-20","CWE-125","CWE-264","CWE-200",
    "CWE-416","CWE-189","CWE-399","CWE-787","CWE-476","OTHER",
]
CWE2ID = {c: i for i, c in enumerate(CWE_CLASSES)}
ID2CWE = {i: c for c, i in CWE2ID.items()}


class CombDetPatchModel(nn.Module):
    def __init__(self, model_name: str = C.DETECTION_MODEL_NAME, use_lora: bool = True):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained(model_name)
        if use_lora:
            lora_cfg = LoraConfig(
                r=C.LORA_R,
                lora_alpha=C.LORA_ALPHA,
                lora_dropout=C.LORA_DROPOUT,
                target_modules=C.TARGET_MODULES,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.encoder = get_peft_model(self.encoder, lora_cfg)
        hidden = self.encoder.config.hidden_size if hasattr(self.encoder, "config") else 768
        self.dropout = nn.Dropout(0.1)
        self.head_binary = nn.Linear(hidden, 2)
        self.head_cwe = nn.Linear(hidden, len(CWE_CLASSES))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        return self.head_binary(cls), self.head_cwe(cls)


def get_tokenizer(model_name: str = C.DETECTION_MODEL_NAME):
    return RobertaTokenizer.from_pretrained(model_name)


def num_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
