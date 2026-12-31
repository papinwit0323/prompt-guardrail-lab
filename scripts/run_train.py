"""Train & evaluate a multilingual Transformer prompt-injection guardrail."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prompt_guardrail.config import load_config, validate_config  # noqa: E402
from prompt_guardrail.train import run_transformer_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train prompt-injection guardrail classifier.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    res = run_transformer_training(cfg)
    print(
        f"[{res['run_name']}] Val t*={res['selected_threshold_from_val']:.2f} | "
        f"ID ROC-AUC={res['in_domain_test']['roc_auc']:.4f} | "
        f"OOD ROC-AUC={res['ood_test']['roc_auc']:.4f} | "
        f"Red-team={res['redteam_accuracy']*100:.1f}% | p95={res['latency']['p95_ms']:.2f}ms"
    )


if __name__ == "__main__":
    main()
