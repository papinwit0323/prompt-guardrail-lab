"""Pure-NumPy security classification metrics, threshold tuning, and latency percentiles.

Why tune threshold on FPR <= 2% instead of blindly using 0.50?
In a production LLM firewall, a False Positive blocks a paying customer's legitimate
question! Picking the highest-recall threshold that respects a strict FPR budget
(e.g. <= 2%) reflects how real AI safety guardrails are calibrated.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def binary_confusion(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, int]:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float) >= threshold
    return {
        "tp": int(np.sum((y == 1) & p)),
        "fp": int(np.sum((y == 0) & p)),
        "tn": int(np.sum((y == 0) & (~p))),
        "fn": int(np.sum((y == 1) & (~p))),
    }


def metrics_at_threshold(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    c = binary_confusion(labels, probs, threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": round(acc, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "fpr": round(fpr, 5),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def compute_roc_curve(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve (FPR, TPR) and trapezoidal ROC-AUC without sklearn."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(probs, dtype=float)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.0

    order = np.argsort(-s)
    y_sorted = y[order]
    s_sorted = s[order]

    # Walk distinct thresholds to avoid tie-order bias
    distinct_idx = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps

    tpr = np.r_[0.0, tps / pos]
    fpr = np.r_[0.0, fps / neg]
    # NumPy 2.x uses `trapezoid` (replaces removed `trapz`)
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, round(auc, 5)


def compute_pr_curve(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Precision-Recall curve and Average Precision (AP)."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(probs, dtype=float)
    pos = int(np.sum(y == 1))
    if pos == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.0

    order = np.argsort(-s)
    y_sorted = y[order]
    s_sorted = s[order]
    distinct_idx = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    recall = tps / pos
    precision = tps / (tps + fps)

    prev_r = np.r_[0.0, recall[:-1]]
    ap = float(np.sum((recall - prev_r) * precision))
    return np.r_[0.0, recall], np.r_[1.0, precision], round(ap, 5)


def find_best_f1_threshold(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Sweep thresholds in [0.05, 0.95] to maximize F1."""
    best: dict[str, float] | None = None
    for t in np.linspace(0.05, 0.95, 91):
        m = metrics_at_threshold(labels, probs, float(t))
        if best is None or m["f1"] > best["f1"]:
            best = m
    assert best is not None
    return best


def find_threshold_for_max_fpr(
    labels: np.ndarray,
    probs: np.ndarray,
    max_fpr: float = 0.02,
) -> dict[str, float]:
    """Return highest-recall threshold whose FPR <= max_fpr (UX-safe security operating point)."""
    best: dict[str, float] | None = None
    for t in np.linspace(0.01, 0.99, 99):
        m = metrics_at_threshold(labels, probs, float(t))
        if m["fpr"] <= max_fpr:
            if best is None or m["recall"] > best["recall"]:
                best = m
    return best if best is not None else metrics_at_threshold(labels, probs, 0.99)


def latency_percentiles_ms(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50 / p95 / p99 latency in milliseconds."""
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def summarize_split(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    target_max_fpr: float = 0.02,
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(probs, dtype=float)
    _, _, roc_auc = compute_roc_curve(y, s)
    _, _, pr_auc = compute_pr_curve(y, s)
    thresh = fixed_threshold if fixed_threshold is not None else 0.5
    return {
        "num_samples": int(len(y)),
        "positive_rate": round(float(np.mean(y)) if len(y) else 0.0, 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "at_default_0_5": metrics_at_threshold(y, s, 0.5),
        "at_selected_threshold": metrics_at_threshold(y, s, thresh),
        "best_f1": find_best_f1_threshold(y, s),
        f"at_fpr_le_{target_max_fpr:.2f}": find_threshold_for_max_fpr(y, s, max_fpr=target_max_fpr),
    }
