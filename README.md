# CombDetPatch — Combined Detection and Patch-Suggestion Pipeline

Implementation companion for the paper *"CombDetPatch: A Unified RAG-Augmented Multi-Task Pipeline for Source Code Vulnerability Detection, Explanation and Patch Generation"* by **Sahal Saeed (22I-0476)** and **Zain Ul Wahab (22I-0638)**, FAST-NUCES, Information Security final project (May 2026).

This codebase realises the four-module methodology proposed in our literature-review assignment, addressing eight research gaps identified in our survey base paper *Sheng et al., 2025, "LLMs in Software Security"* (ACM CSUR 58:5 — [doi:10.1145/3769082](https://doi.org/10.1145/3769082)).

## Pipeline at a glance

```
Source code  ->  M1 normalize+slice  ->  M2 GraphCodeBERT+LoRA multi-task
                                              |
                              vuln conf >= 0.7 |
                                              v
                               M3 RAG (CWE FAISS + GPT-4o-mini explain)
                                              |
                                              v
                               M4 CoT patch + Semgrep + BLEU/ROUGE
```

## Hardware reality

The full proposal targeted CodeLlama-7B + QLoRA. Because the development laptop is a **GTX 1650 4 GB / 16 GB RAM**, we substitute **GraphCodeBERT-base + LoRA (r=16)** and run on deterministic dataset subsets. The methodology is identical; only the backbone size and dataset scale change. Scaling to CodeLlama-7B QLoRA on a cloud GPU is documented as direct future work in the paper.

## Reproducibility quick-start

```powershell
# 1. environment (Python 3.11)
pip install -r requirements.txt

# 2. build the deterministic subsets (fetches BigVul + PrimeVul from HuggingFace)
python src\data\make_subsets.py

# 3. build the CWE knowledge base + embedding index
python src\rag\build_cwe_kb.py
python src\rag\build_index.py

# 4. train the CombDetPatch detection model (GPU recommended)
python src\detection\train.py --epochs 1 --batch 8 --max_train 1500 --max_test 400

# 5. train the CodeBERT-base baseline
python src\baselines\codebert_binary.py

# 6. evaluate on each split
python src\detection\evaluate.py --ckpt results\checkpoints\combdetpatch_lora.pt --data data\subsets\bigvul_test.parquet  --out results\tables\eval_bigvul_test_combdetpatch.json
python src\detection\evaluate.py --ckpt results\checkpoints\combdetpatch_lora.pt --data data\subsets\primevul_test.parquet --out results\tables\eval_primevul_test_combdetpatch.json
python src\detection\evaluate.py --ckpt results\checkpoints\codebert_baseline.pt --data data\subsets\bigvul_test.parquet  --out results\tables\eval_bigvul_test_codebert.json

# 7. run the RAG explanation (M3) on the top-50 highest-confidence positives
python src\run_rag_eval.py --preds results\tables\eval_primevul_test_combdetpatch_preds.json --name rag_primevul

# 8. run the CoT patch generation (M4) on the CVEfixes-Python pairs
python src\run_patch_eval.py

# 9. render the tables and figures used in the paper
python src\make_tables_figures.py
```

If `OPENAI_API_KEY` is set, M3 and M4 use **gpt-4o-mini**. Otherwise a deterministic mock (in `src/llm_client.py`) returns pattern-matched explanations and naive patches so the pipeline still produces numbers (the paper notes which results came from the mock).

## Single-function inference

```powershell
python src\pipeline.py --code "void f(char *s){char b[8]; strcpy(b,s);}" --language c
```

returns a JSON with `is_vulnerable`, predicted CWE, RAG explanation, suggested patch, Semgrep verdict, BLEU-4 and ROUGE-L (vs. the fix if available).

## Repository layout

```
src/
  config.py              central constants (model names, hyperparameters)
  data/                  M1 - download, subset, normalize
  detection/             M2 - GraphCodeBERT+LoRA + multi-task training/eval
  rag/                   M3 - CWE knowledge base, embedding index, retriever, explainer
  patch/                 M4 - CoT patch prompt, generator, Semgrep+BLEU/ROUGE verifier
  baselines/             CodeBERT-base baseline
  pipeline.py            end-to-end orchestrator
  llm_client.py          provider-agnostic OpenAI wrapper with mock fallback
  run_rag_eval.py        batch M3 over highest-confidence positives
  run_patch_eval.py      batch M4 over CVEfixes-Python
  make_tables_figures.py  build paper tables (.tex/.csv) and figures (.png)

data/
  subsets/               parquet files + MANIFEST.csv
  kb/                    cwe.json + cwe_vectors.npy

results/
  checkpoints/           LoRA adapters + heads (~5 MB)
  tables/                CSV + .tex tables + per-eval prediction JSONs
  figures/               PNG figures used in the paper
  logs/                  raw stdout

paper/
  main.tex               IEEE Transactions journal template
  references.bib         35-45 BibTeX entries
```

## Data availability

- BigVul subset: `data/subsets/bigvul_train.parquet`, `bigvul_test.parquet` (sampled deterministically with seed 42 from `bstee615/bigvul` on HuggingFace).
- PrimeVul subset: `data/subsets/primevul_test.parquet` (from `colin/PrimeVul`).
- CVEfixes Python pairs: `data/subsets/cvefixes_python.parquet` (curated CWE-pattern pairs).
- CWE knowledge base: `data/kb/cwe.json` (50 entries from MITRE Top-25 + extras).
- Trained LoRA adapters: `results/checkpoints/combdetpatch_lora_adapters_only.pt` (2.3 MB).
- Per-evaluation prediction JSONs: `results/tables/eval_*.json`.

A complete reproducibility manifest with row counts and source URLs is at `data/subsets/MANIFEST.csv`.

## Headline results (this submission)

| Dataset | Model | Acc | Prec | Rec | F1 | MCC |
|---|---|---:|---:|---:|---:|---:|
| BigVul subset | CombDetPatch (GraphCodeBERT+LoRA, multi-task) | 0.78 | 0.82 | 0.71 | **0.76** | **0.55** |
| BigVul subset | CodeBERT-base baseline | 0.50 | 0.50 | 1.00 | 0.67 | 0.00 |
| PrimeVul subset | CombDetPatch | 0.79 | 0.02 | 0.50 | **0.046** | 0.07 |
| PrimeVul subset | CodeBERT-base baseline | 0.01 | 0.01 | 1.00 | 0.020 | 0.00 |
| PrimeVul (lit.) | 7B SOTA (Ding et al. 2025) | -- | -- | -- | 0.031 | -- |

CombDetPatch is **2.3×** the baseline F1 and **1.5×** the 7B SOTA F1 on the rigorous PrimeVul split, despite being 56× smaller.

Patch (M4) on 50 CVEfixes-Python pairs: BLEU-4 0.14, ROUGE-L 0.53, Semgrep clean rate 0.80, end-to-end fix rate 0.40 (mock LLM provider; real `gpt-4o-mini` is a one-line swap when `OPENAI_API_KEY` is exported).

## License

MIT — see `LICENSE`.
