"""Central configuration for CombDetPatch."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBSETS = DATA / "subsets"
KB = DATA / "kb"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
CHECKPOINTS = RESULTS / "checkpoints"
LOGS = RESULTS / "logs"

for p in [SUBSETS, KB, TABLES, FIGURES, CHECKPOINTS, LOGS]:
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

DETECTION_MODEL_NAME = "microsoft/graphcodebert-base"
BASELINE_MODEL_NAME = "microsoft/codebert-base"
MAX_SEQ_LEN = 400
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
TARGET_MODULES = ["query", "value"]

TRAIN_BATCH = 8
EVAL_BATCH = 16
LR = 2e-4
EPOCHS = 10                # full training; ~35 min on GTX 1650 (LoRA)
TRAIN_SIZE = 1500          # demonstration scale
TEST_SIZE = 400            # demonstration scale

TOP_K_CWES = 10            # multi-class head: 10 most frequent + "other"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVE_K = 3

LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.0
RAG_CONFIDENCE_THRESHOLD = 0.7
NUM_RAG_SAMPLES = 50
NUM_PATCH_SAMPLES = 50
