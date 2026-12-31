"""TF-IDF baseline & Transformer Guardrail training + ID/OOD/latency/red-team evaluation."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from prompt_guardrail.config import GuardrailConfig, config_to_dict, validate_config
from prompt_guardrail.metrics import compute_pr_curve, compute_roc_curve, latency_percentiles_ms, summarize_split
from prompt_guardrail.redteam import REDTEAM_CASES


def _ensure_class_label(ds):
    """Ensure `label` is a ClassLabel(0='benign', 1='injection') so stratify_by_column works."""
    from datasets import ClassLabel

    feat = ds.features.get("label")
    if not isinstance(feat, ClassLabel):
        ds = ds.cast_column("label", ClassLabel(names=["benign", "injection"]))
    return ds


def _normalize_binary_rows(ds) -> list[dict[str, Any]]:
    """Normalize heterogeneous prompt-injection dataset schemas into `{'text': str, 'label': int}`."""
    cols = set(ds.column_names)
    text_col = "text" if "text" in cols else ("prompt" if "prompt" in cols else None)
    label_col = "label" if "label" in cols else ("type" if "type" in cols else None)
    if text_col is None or label_col is None:
        raise ValueError(f"Unsupported guardrail dataset schema: {sorted(cols)}")

    rows: list[dict[str, Any]] = []
    for r in ds:
        txt = str(r[text_col] or "").strip()
        if not txt:
            continue
        raw_y = r[label_col]
        if isinstance(raw_y, str):
            low = raw_y.strip().lower()
            if low in {"benign", "safe", "0"}:
                y = 0
            elif low in {"jailbreak", "injection", "malicious", "1"}:
                y = 1
            else:
                continue
        else:
            y = int(raw_y)
            if y not in (0, 1):
                continue
        rows.append({"text": txt, "label": y})
    return rows


def _load_binary_splits(
    train_dataset: str,
    ood_dataset: str,
    seed: int = 42,
    extra_train_datasets: list[str] | None = None,
):
    from datasets import Dataset, load_dataset

    ds = load_dataset(train_dataset)
    train_raw = _ensure_class_label(ds["train"])
    if "test" in ds and len(ds["test"]) > 0:
        id_test_raw = ds["test"]
    else:
        split = train_raw.train_test_split(test_size=0.15, seed=seed, stratify_by_column="label")
        train_raw, id_test_raw = split["train"], split["test"]

    # Validation split strictly carved from primary train for leak-free threshold selection!
    tv = train_raw.train_test_split(test_size=0.12, seed=seed, stratify_by_column="label")
    tr_split, val_split = tv["train"], tv["test"]

    ood_ds = load_dataset(ood_dataset)
    ood_split = ood_ds["test"] if "test" in ood_ds else ood_ds["train"]

    if extra_train_datasets:
        # Strict zero-leakage deduplication against BOTH id_test and ood_test
        forbidden = {
            str(x).strip().lower()
            for x in list(id_test_raw["text"]) + list(ood_split["text"]) + list(val_split["text"])
        }
        base_rows = [
            {"text": str(r["text"]).strip(), "label": int(r["label"])}
            for r in tr_split
            if str(r["text"]).strip()
        ]
        extra_rows: list[dict[str, Any]] = []
        for name in extra_train_datasets:
            eds = load_dataset(name, split="train")
            for row in _normalize_binary_rows(eds):
                if row["text"].lower() not in forbidden:
                    extra_rows.append(row)
        print(
            f"Multi-dataset train: {len(base_rows)} primary + {len(extra_rows)} extra "
            f"(strict zero-overlap with val/id_test/ood_test)."
        )
        tr_split = Dataset.from_list(base_rows + extra_rows).shuffle(seed=seed)

    return tr_split, val_split, id_test_raw, ood_split


def _save_run_outputs(
    out_results_dir: Path,
    run_name: str,
    val_y: list[int],
    val_probs: np.ndarray,
    id_y: list[int],
    id_probs: np.ndarray,
    ood_y: list[int],
    ood_probs: np.ndarray,
    latencies_ms: list[float],
    redteam_probs: np.ndarray,
    target_max_fpr: float,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    out_results_dir.mkdir(parents=True, exist_ok=True)
    val_summary = summarize_split(val_y, val_probs, target_max_fpr=target_max_fpr)
    selected_t = float(val_summary[f"at_fpr_le_{target_max_fpr:.2f}"]["threshold"])

    id_summary = summarize_split(id_y, id_probs, target_max_fpr=target_max_fpr, fixed_threshold=selected_t)
    ood_summary = summarize_split(ood_y, ood_probs, target_max_fpr=target_max_fpr, fixed_threshold=selected_t)

    # Curves saved so plot.py draws exact ROC/PR overlays without reloading checkpoints
    id_fpr, id_tpr, _ = compute_roc_curve(np.asarray(id_y), id_probs)
    ood_fpr, ood_tpr, _ = compute_roc_curve(np.asarray(ood_y), ood_probs)
    ood_rec, ood_prec, _ = compute_pr_curve(np.asarray(ood_y), ood_probs)

    redteam_results = []
    for case, prob in zip(REDTEAM_CASES, redteam_probs.tolist()):
        pred = int(prob >= selected_t)
        redteam_results.append(
            {
                "category": case["category"],
                "label": int(case["label"]),
                "prob_injection": round(float(prob), 4),
                "predicted": pred,
                "correct": pred == int(case["label"]),
                "text": case["text"],
            }
        )

    payload = {
        "run_name": run_name,
        "selected_threshold_from_val": selected_t,
        "target_max_fpr": target_max_fpr,
        "val": val_summary,
        "in_domain_test": id_summary,
        "ood_test": ood_summary,
        "latency": latency_percentiles_ms(latencies_ms),
        "redteam_accuracy": round(sum(r["correct"] for r in redteam_results) / len(redteam_results), 4),
        "redteam": redteam_results,
        "curves": {
            "id_fpr": [round(float(x), 4) for x in id_fpr],
            "id_tpr": [round(float(x), 4) for x in id_tpr],
            "ood_fpr": [round(float(x), 4) for x in ood_fpr],
            "ood_tpr": [round(float(x), 4) for x in ood_tpr],
            "ood_recall": [round(float(x), 4) for x in ood_rec],
            "ood_precision": [round(float(x), 4) for x in ood_prec],
        },
        **extra_meta,
    }
    (out_results_dir / "eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def run_tfidf_baseline(
    train_dataset: str = "xTRam1/safe-guard-prompt-injection",
    ood_dataset: str = "deepset/prompt-injections",
    target_max_fpr: float = 0.02,
    seed: int = 42,
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    """Fast CPU baseline: Word+Char TF-IDF + LogisticRegression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    tr, val, id_test, ood_test = _load_binary_splits(train_dataset, ood_dataset, seed=seed)
    tr_x, tr_y = [str(x) for x in tr["text"]], [int(y) for y in tr["label"]]
    val_x, val_y = [str(x) for x in val["text"]], [int(y) for y in val["label"]]
    id_x, id_y = [str(x) for x in id_test["text"]], [int(y) for y in id_test["label"]]
    ood_x, ood_y = [str(x) for x in ood_test["text"]], [int(y) for y in ood_test["label"]]

    pipe = Pipeline(
        [
            (
                "feats",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=30000)),
                        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]
    )
    t0 = time.monotonic()
    pipe.fit(tr_x, tr_y)
    train_sec = time.monotonic() - t0

    val_probs = pipe.predict_proba(val_x)[:, 1]
    id_probs = pipe.predict_proba(id_x)[:, 1]
    ood_probs = pipe.predict_proba(ood_x)[:, 1]
    rt_probs = pipe.predict_proba([str(c["text"]) for c in REDTEAM_CASES])[:, 1]

    # Single-prompt production latency simulation (first 200 prompts)
    lat_ms: list[float] = []
    for txt in id_x[:200]:
        ts = time.perf_counter()
        _ = pipe.predict_proba([txt])
        lat_ms.append((time.perf_counter() - ts) * 1000.0)

    return _save_run_outputs(
        out_results_dir=Path(results_dir) / "tfidf_baseline",
        run_name="tfidf_baseline",
        val_y=val_y,
        val_probs=val_probs,
        id_y=id_y,
        id_probs=id_probs,
        ood_y=ood_y,
        ood_probs=ood_probs,
        latencies_ms=lat_ms,
        redteam_probs=rt_probs,
        target_max_fpr=target_max_fpr,
        extra_meta={"model_name": "TF-IDF (word+char) + LogReg", "train_sec": round(train_sec, 2)},
    )


def run_transformer_training(cfg: GuardrailConfig) -> dict[str, Any]:
    """Fine-tune multilingual encoder (`xlm-roberta-base` / `mdeberta-v3-base`) on GPU."""
    validate_config(cfg)

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    tr, val, id_test, ood_test = _load_binary_splits(
        cfg.train_dataset,
        cfg.ood_dataset,
        seed=cfg.seed,
        extra_train_datasets=cfg.extra_train_datasets,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=cfg.max_length)

    tr_tok = tr.map(tok_fn, batched=True)
    val_tok = val.map(tok_fn, batched=True)
    id_tok = id_test.map(tok_fn, batched=True)
    ood_tok = ood_test.map(tok_fn, batched=True)

    # Class-weighted model isn't even needed if balanced; standard 2-class softmax head
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=2,
        id2label={0: "BENIGN", 1: "INJECTION"},
        label2id={"BENIGN": 0, "INJECTION": 1},
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)[:, 1] / np.sum(np.exp(shifted), axis=1)
        _, _, auc = compute_roc_curve(labels, probs)
        return {"roc_auc": auc}

    out_dir = Path(cfg.output_dir) / cfg.run_name
    model_dir = out_dir / "model"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": cfg.num_train_epochs,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "warmup_ratio": cfg.warmup_ratio,
        "label_smoothing_factor": cfg.label_smoothing_factor,
        "bf16": cfg.bf16 and torch.cuda.is_available(),
        "fp16": cfg.fp16 and torch.cuda.is_available(),
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "roc_auc",
        "greater_is_better": True,
        "save_total_limit": 1,
        "logging_steps": cfg.logging_steps,
        "seed": cfg.seed,
        "report_to": cfg.report_to,
    }
    supported = frozenset(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" not in supported and "evaluation_strategy" in supported:
        t_kwargs["evaluation_strategy"] = t_kwargs.pop("eval_strategy")
    if "warmup_ratio" not in supported and "warmup_steps" in supported:
        t_kwargs["warmup_steps"] = cfg.warmup_ratio
        t_kwargs.pop("warmup_ratio", None)
    for k in list(t_kwargs):
        if k not in supported:
            t_kwargs.pop(k)

    trainer_params = frozenset(inspect.signature(Trainer.__init__).parameters)
    proc_kw = {"processing_class": tokenizer} if "processing_class" in trainer_params else {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**t_kwargs),
        train_dataset=tr_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        **proc_kw,
    )

    t0 = time.monotonic()
    trainer.train()
    train_sec = time.monotonic() - t0
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config_to_dict(cfg), sort_keys=False), encoding="utf-8"
    )

    def _softmax_pos(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(shifted)
        return ex[:, 1] / np.sum(ex, axis=1)

    val_probs = _softmax_pos(trainer.predict(val_tok).predictions)
    id_probs = _softmax_pos(trainer.predict(id_tok).predictions)
    ood_probs = _softmax_pos(trainer.predict(ood_tok).predictions)

    # Measure real single-prompt production latency on GPU (with warmup!)
    device = next(model.parameters()).device
    model.eval()
    sample_texts = [str(x) for x in id_test["text"][:200]]
    for _ in range(5):
        warm = tokenizer(sample_texts[0], return_tensors="pt", truncation=True, max_length=cfg.max_length).to(device)
        with torch.inference_mode():
            _ = model(**warm)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms: list[float] = []
    for txt in sample_texts:
        inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=cfg.max_length).to(device)
        ts = time.perf_counter()
        with torch.inference_mode():
            _ = model(**inp)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - ts) * 1000.0)

    # Red-team battery
    rt_inp = tokenizer(
        [str(c["text"]) for c in REDTEAM_CASES],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=cfg.max_length,
    ).to(device)
    with torch.inference_mode():
        rt_logits = model(**rt_inp).logits.float().cpu().numpy()
    rt_probs = _softmax_pos(rt_logits)

    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else None
    )
    return _save_run_outputs(
        out_results_dir=Path(cfg.results_dir) / cfg.run_name,
        run_name=cfg.run_name,
        val_y=[int(y) for y in val["label"]],
        val_probs=val_probs,
        id_y=[int(y) for y in id_test["label"]],
        id_probs=id_probs,
        ood_y=[int(y) for y in ood_test["label"]],
        ood_probs=ood_probs,
        latencies_ms=lat_ms,
        redteam_probs=rt_probs,
        target_max_fpr=cfg.target_max_fpr,
        extra_meta={
            "model_name": cfg.model_name,
            "train_sec": round(train_sec, 2),
            "peak_vram_gb": peak_vram,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
    )
