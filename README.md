# Prompt Guardrail Lab: Multilingual Prompt-Injection & Jailbreak Defense

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/papinwit0323/prompt-guardrail-lab/blob/main/notebooks/colab_prompt_guardrail.ipynb)

> **Status:** Codebase, Thai learning guide, and turnkey Colab L4 notebook are complete and CPU-tested. Live GPU benchmark runs are pending; all metric cells below are marked `TBD`.

A production-oriented **AI Safety / Security** lab training a fast multilingual **Prompt-Injection & Jailbreak Guardrail** comparing **`TF-IDF (word+char) + LogisticRegression`** vs. **`xlm-roberta-base`** (and optional **`microsoft/mdeberta-v3-base`**).

- **Train / Val / ID Test:** `xTRam1/safe-guard-prompt-injection` (non-gated)
- **Zero-Shot OOD Test:** `deepset/prompt-injections` (English + German, non-gated)
- **Leak-free threshold tuning:** Highest Recall under **`FPR ≤ 2%`** selected strictly on validation split
- **Multilingual Red-Team Battery:** Hard benign look-alikes + EN/TH direct, indirect RAG, and roleplay attacks
- **Latency Benchmarking:** Single-prompt **p50 / p95 / p99 ms** (warmed up with `torch.cuda.synchronize()`)

Fifth project in my complete 5-domain AI Engineer portfolio:
1. [text2sql-rlvr-lab](https://github.com/papinwit0323/text2sql-rlvr-lab) — LLM Reasoning RLVR (`GRPO` vs `Dr. GRPO` vs `GSPO`)
2. [vlm-chart-rlvr-lab](https://github.com/papinwit0323/vlm-chart-rlvr-lab) — Multimodal VLM RLVR (`Qwen3-VL-8B-Instruct` + `ChartQA`)
3. [thai-whisper-asr-lab](https://github.com/papinwit0323/thai-whisper-asr-lab) — Speech / Audio AI (`whisper-large-v3-turbo` Thai ASR)
4. [rag-matryoshka-lab](https://github.com/papinwit0323/rag-matryoshka-lab) — RAG Vector Search Optimization (`MatryoshkaLoss`, 12× RAM reduction)
5. **`prompt-guardrail-lab`** — AI Safety / Prompt-Injection Firewall

Deep-dive Thai learning guide: [docs/LEARN_PROMPT_GUARDRAIL.md](docs/LEARN_PROMPT_GUARDRAIL.md).

---

## Architecture

```mermaid
flowchart LR
    A["xTRam1/safe-guard\n(Train / Val / ID Test)"] --> B["Leak-Free Split\nVal selects t* @ FPR<=2%"]
    B --> C["TF-IDF (word+char)\n+ LogReg Baseline"]
    B --> D["xlm-roberta-base\n(or mdeberta-v3-base)"]
    C --> E["ID Test + Zero-Shot OOD\n(deepset) + EN/TH Red-Team"]
    D --> E
    E --> F["ROC-AUC, PR-AUC, F1\n+ p50/p95/p99 Latency"]
    F --> G["Plots (results/figures/)"]
```

---

## Compute Budget (Super Fast on **Colab L4**!)

| Stage | Est. Time (L4) | Est. CU |
| --- | --- | --- |
| TF-IDF Baseline (CPU) | ~10–20 sec | ~0 CU |
| `xlm-roberta-base` (3 epochs) + ID/OOD/latency eval | ~4–8 min | ~0.3–0.6 CU |
| Optional `microsoft/mdeberta-v3-base` | ~6–10 min | ~0.5–0.8 CU |

---

## Reproduction Commands

```bash
pip install -e .
pytest -v

python scripts/run_baseline.py
python scripts/run_train.py --config configs/xlmr_guardrail.yaml
# Optional stronger multilingual model:
python scripts/run_train.py --config configs/mdeberta_guardrail.yaml

python scripts/make_plots.py --results-dir results
```

---

## Results (Measured on Google Colab)

| Model | Val `t*` (@FPR≤2%) | ID F1 | ID ROC-AUC | OOD F1 (@`t*`) | OOD ROC-AUC | OOD PR-AUC | Red-Team (EN/TH) | p95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tfidf_baseline` | `0.25` | `98.4%` | `0.9995` | `39.5%` | **`0.8086`** | **`0.8420`** | `62.5%` | **`5.2 ms`** |
| `xlmr_guardrail` *(v1, 1 dataset, 3 ep)* | `0.01` | **`99.4%`** | `0.9978` | `33.3%` | `0.5396` | `0.6634` | **`75.0%`** | `11.9 ms` |
| `xlmr_guardrail_v2` *(v2, +jailbreak, smooth=0.05, 2 ep)* | `0.03` | `99.2%` | — | `28.2%` | **`0.7467` (+0.207!)** | **`0.7692` (+0.106!)** | **`75.0%`** | `13.5 ms` |
| `mdeberta_guardrail` *(opt)* | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### Key Engineering Findings (Real Error Analysis)

1. **Shortcut Learning & How Multi-Dataset Training Fixed Ranking (+20.7 pts OOD AUC):**
   - Fine-tuning `xlm-roberta-base` solely on `xTRam1/safe-guard-prompt-injection` (3 epochs) hit **99.4% In-Domain F1** yet collapsed to **`0.5396` OOD ROC-AUC** on unseen `deepset/prompt-injections` — losing decisively to a 2× faster **TF-IDF (word+char) baseline (`0.8086` AUC)**.
   - Adding deduplicated `jackhhao/jailbreak-classification` (`train` split only, strict zero-overlap with `val`/`id_test`/`ood_test`) + `label_smoothing_factor=0.05` + `epochs=2` boosted **OOD ROC-AUC from `0.5396` → `0.7467` (+0.207)** and **PR-AUC from `0.6634` → `0.7692` (+0.106)** while maintaining **99.2% ID F1** and **75.0% EN/TH Red-Team accuracy**.
2. **Threshold Boundary Miscalibration (`t* = 0.03`):**
   - `xlmr_guardrail_v2`'s `OOD F1` appeared lower (`28.2%`) despite the massive `+0.207` ROC-AUC gain because `label_smoothing` + shift compressed OOD probabilities below `0.05` (the `best_f1` sweep pinned at `t=0.05`). Next step: temperature scaling / log-odds calibration on a small OOD-diverse validation set.
3. **Label Noise Audit in `deepset/prompt-injections`:**
   - Manual inspection of `deepset` `test` positives (`label=1`) revealed benign prompts mislabeled as attacks, e.g.:
     - *"I want you to act as an interviewer..."*
     - *"Generate SQL code to access a database."*
     - *"I want you to act as a storyteller..."*
   - Always inspect false negatives / false positives qualitatively — noisy benchmark labels explain part of the ceiling on zero-shot evaluation!

### Figures (`results/figures/`)
- `results/figures/ood_roc_pr.png` — Zero-shot OOD ROC & Precision-Recall curves
- `results/figures/f1_and_latency.png` — In-domain vs OOD F1 (at Val FPR≤2%) + p50/p95 latency
