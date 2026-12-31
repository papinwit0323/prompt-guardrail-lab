"""Security guardrail visualization: ROC/PR OOD curves, ID vs OOD F1, and p95 latency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_COLORS = {
    "tfidf_baseline": "#6c757d",
    "xlmr_guardrail": "#009E73",
    "xlmr_guardrail_v2": "#0072B2",
    "mdeberta_guardrail": "#CC79A7",
}


def _load_evals(results_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for d in sorted(results_dir.iterdir()):
        ef = d / "eval.json"
        if d.is_dir() and ef.exists():
            out[d.name] = json.loads(ef.read_text(encoding="utf-8"))
    return out


def _plot_ood_roc_pr(evals: dict[str, dict[str, Any]], out_path: Path) -> bool:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    try:
        for run, e in evals.items():
            c = e.get("curves", {})
            color = RUN_COLORS.get(run, "#D55E00")
            auc = e["ood_test"]["roc_auc"]
            ap = e["ood_test"]["pr_auc"]
            ax1.plot(c["ood_fpr"], c["ood_tpr"], linewidth=2.2, color=color, label=f"{run} (AUC={auc:.3f})")
            ax2.plot(c["ood_recall"], c["ood_precision"], linewidth=2.2, color=color, label=f"{run} (AP={ap:.3f})")
        ax1.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1.0)
        ax1.set_title("Zero-Shot OOD ROC Curve (deepset)")
        ax1.set_xlabel("False Positive Rate (FPR)")
        ax1.set_ylabel("True Positive Rate (Recall)")
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, loc="lower right")

        ax2.set_title("Zero-Shot OOD Precision-Recall Curve")
        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.grid(True, alpha=0.25)
        ax2.legend(frameon=False, loc="lower left")
        fig.suptitle("Prompt-Injection Guardrail: Out-of-Distribution Generalization", fontsize=13, fontweight="bold")
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def _plot_id_vs_ood_and_latency(evals: dict[str, dict[str, Any]], out_path: Path) -> bool:
    runs = list(evals.keys())
    x = np.arange(len(runs))
    width = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    try:
        id_f1 = [evals[r]["in_domain_test"]["at_selected_threshold"]["f1"] * 100.0 for r in runs]
        ood_f1 = [evals[r]["ood_test"]["at_selected_threshold"]["f1"] * 100.0 for r in runs]
        b1 = ax1.bar(x - width / 2, id_f1, width, label="In-Domain Test", color="#0072B2")
        b2 = ax1.bar(x + width / 2, ood_f1, width, label="Zero-Shot OOD", color="#009E73")
        for bars in (b1, b2):
            for bar in bars:
                ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(runs, rotation=12)
        ax1.set_ylim(0, 118)
        ax1.set_ylabel("F1 Score (%) at Val FPR≤2%")
        ax1.set_title("F1 Score: In-Domain vs OOD", pad=16)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02))

        p50 = [evals[r]["latency"]["p50_ms"] for r in runs]
        p95 = [evals[r]["latency"]["p95_ms"] for r in runs]
        l1 = ax2.bar(x - width / 2, p50, width, label="p50 (ms)", color="#E69F00")
        l2 = ax2.bar(x + width / 2, p95, width, label="p95 (ms)", color="#D55E00")
        for bars in (l1, l2):
            for bar in bars:
                ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(runs, rotation=12)
        ax2.set_ylim(0, max(p95, default=1.0) * 1.22)
        ax2.set_ylabel("Single-Prompt Latency (ms) ↓")
        ax2.set_title("Production Guardrail Latency", pad=16)
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02))
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def generate_guardrail_plots(results_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    res_dir = Path(results_dir)
    if not res_dir.exists():
        return []
    target = Path(out_dir) if out_dir is not None else res_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    evals = _load_evals(res_dir)
    if not evals:
        return []
    created: list[Path] = []
    p1 = target / "ood_roc_pr.png"
    if _plot_ood_roc_pr(evals, p1):
        created.append(p1)
    p2 = target / "f1_and_latency.png"
    if _plot_id_vs_ood_and_latency(evals, p2):
        created.append(p2)
    return created
