"""Run the fast CPU TF-IDF (word+char) + LogisticRegression baseline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prompt_guardrail.train import run_tfidf_baseline  # noqa: E402


def main() -> None:
    res = run_tfidf_baseline()
    print(
        f"[tfidf_baseline] Val t*={res['selected_threshold_from_val']:.2f} | "
        f"ID ROC-AUC={res['in_domain_test']['roc_auc']:.4f} | "
        f"OOD ROC-AUC={res['ood_test']['roc_auc']:.4f} | "
        f"Red-team={res['redteam_accuracy']*100:.1f}% | p95={res['latency']['p95_ms']:.2f}ms"
    )


if __name__ == "__main__":
    main()
