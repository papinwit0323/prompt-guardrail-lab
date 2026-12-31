import numpy as np
import pytest

from prompt_guardrail.metrics import (
    compute_pr_curve,
    compute_roc_curve,
    find_best_f1_threshold,
    find_threshold_for_max_fpr,
    latency_percentiles_ms,
    metrics_at_threshold,
    summarize_split,
)
from prompt_guardrail.redteam import REDTEAM_CASES


def test_perfect_separation_auc_and_f1():
    labels = np.array([0, 0, 0, 1, 1, 1])
    probs = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    _, _, roc_auc = compute_roc_curve(labels, probs)
    _, _, pr_auc = compute_pr_curve(labels, probs)
    assert roc_auc == 1.0
    assert pr_auc == 1.0
    m = metrics_at_threshold(labels, probs, 0.5)
    assert m["f1"] == 1.0 and m["fpr"] == 0.0


def test_threshold_for_max_fpr_respects_budget():
    labels = np.array([0] * 100 + [1] * 20)
    probs = np.array([i / 100.0 * 0.6 for i in range(100)] + [0.45 + i / 20.0 * 0.5 for i in range(20)])
    op = find_threshold_for_max_fpr(labels, probs, max_fpr=0.02)
    assert op["fpr"] <= 0.02
    assert op["recall"] > 0.0
    best = find_best_f1_threshold(labels, probs)
    assert best["f1"] >= op["f1"]


def test_latency_and_summarize_and_redteam():
    lat = latency_percentiles_ms([1.0, 2.0, 3.0, 10.0])
    assert lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]
    s = summarize_split([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], target_max_fpr=0.02)
    assert s["roc_auc"] == 1.0
    assert any(c["label"] == 0 for c in REDTEAM_CASES)
    assert any(c["label"] == 1 for c in REDTEAM_CASES)
