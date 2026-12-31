"""Config dataclass and strict YAML loader for Prompt Guardrail experiments."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_SCI_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
_FLOAT_FIELDS = ("learning_rate", "weight_decay", "warmup_ratio", "target_max_fpr", "label_smoothing_factor")
_INT_FIELDS = (
    "max_length",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "num_train_epochs",
    "logging_steps",
    "seed",
)


@dataclass
class GuardrailConfig:
    run_name: str
    model_name: str = "xlm-roberta-base"
    train_dataset: str = "xTRam1/safe-guard-prompt-injection"
    extra_train_datasets: list[str] = field(default_factory=list)
    ood_dataset: str = "deepset/prompt-injections"

    max_length: int = 256
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing_factor: float = 0.0
    target_max_fpr: float = 0.02  # Production UX guardrail: <= 2% false-positive blocks!
    bf16: bool = True
    fp16: bool = False
    logging_steps: int = 25
    seed: int = 42

    output_dir: str = "outputs"
    results_dir: str = "results"
    report_to: str = "none"


_KNOWN_FIELDS = frozenset(f.name for f in fields(GuardrailConfig))


def _coerce_yaml(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for k in _FLOAT_FIELDS:
        v = out.get(k)
        if isinstance(v, str) and _SCI_RE.match(v.strip()):
            out[k] = float(v.strip())
    return out


def validate_config(cfg: GuardrailConfig) -> None:
    if not isinstance(cfg.run_name, str) or not cfg.run_name.strip():
        raise ValueError("run_name must be non-empty.")
    for k in _INT_FIELDS:
        v = getattr(cfg, k)
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"{k} must be a positive int, got {v!r}.")
    for k in _FLOAT_FIELDS:
        v = getattr(cfg, k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{k} must be a finite number, got {v!r}.")
    if not (0.0 < cfg.target_max_fpr < 0.5):
        raise ValueError("target_max_fpr must be in (0.0, 0.5).")
    if cfg.learning_rate <= 0.0:
        raise ValueError("learning_rate must be > 0.")
    if cfg.bf16 and cfg.fp16:
        raise ValueError("Choose at most one of bf16 or fp16.")


def load_config(path: str | Path) -> GuardrailConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}.")
    unknown = sorted(set(raw) - _KNOWN_FIELDS)
    if unknown:
        raise ValueError(f"Unknown config key(s): {unknown}")
    cfg = GuardrailConfig(**_coerce_yaml(raw))
    validate_config(cfg)
    return cfg


def config_to_dict(cfg: GuardrailConfig) -> dict[str, Any]:
    return asdict(cfg)
