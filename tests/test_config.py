from pathlib import Path
import math
import pytest

from prompt_guardrail.config import GuardrailConfig, load_config, validate_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_load_shipped_configs():
    xlmr = load_config(CONFIG_DIR / "xlmr_guardrail.yaml")
    xlmr_v2 = load_config(CONFIG_DIR / "xlmr_guardrail_v2.yaml")
    mdeb = load_config(CONFIG_DIR / "mdeberta_guardrail.yaml")
    assert xlmr.model_name == "xlm-roberta-base"
    assert xlmr_v2.label_smoothing_factor == 0.05
    assert xlmr_v2.extra_train_datasets == ["jackhhao/jailbreak-classification"]
    assert mdeb.model_name == "microsoft/mdeberta-v3-base"
    assert xlmr.target_max_fpr == 0.02


def test_reject_bad_configs(tmp_path):
    with pytest.raises(ValueError, match="target_max_fpr"):
        validate_config(GuardrailConfig(run_name="x", target_max_fpr=0.9))
    with pytest.raises(ValueError, match="finite"):
        validate_config(GuardrailConfig(run_name="x", learning_rate=math.nan))
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_name: x\nfoo: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(bad)
