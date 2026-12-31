import ast
import json
from pathlib import Path

from prompt_guardrail.plot import generate_guardrail_plots

ROOT = Path(__file__).resolve().parent.parent
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_generate_guardrail_plots_and_notebook_valid(tmp_path):
    for run, id_f1, ood_f1, p95 in (
        ("tfidf_baseline", 0.88, 0.62, 0.8),
        ("xlmr_guardrail", 0.96, 0.84, 7.5),
    ):
        d = tmp_path / run
        d.mkdir()
        (d / "eval.json").write_text(
            json.dumps(
                {
                    "in_domain_test": {"at_selected_threshold": {"f1": id_f1}, "roc_auc": id_f1 + 0.02},
                    "ood_test": {"at_selected_threshold": {"f1": ood_f1}, "roc_auc": ood_f1 + 0.05, "pr_auc": ood_f1 + 0.03},
                    "latency": {"p50_ms": p95 * 0.6, "p95_ms": p95, "p99_ms": p95 * 1.3},
                    "curves": {
                        "ood_fpr": [0.0, 0.1, 1.0],
                        "ood_tpr": [0.0, ood_f1, 1.0],
                        "ood_recall": [0.0, ood_f1, 1.0],
                        "ood_precision": [1.0, ood_f1, 0.5],
                    },
                }
            ),
            encoding="utf-8",
        )
    created = generate_guardrail_plots(tmp_path)
    assert {p.name for p in created} == {"ood_roc_pr.png", "f1_and_latency.png"}
    for p in created:
        assert p.read_bytes().startswith(PNG_MAGIC)

    nb = json.loads((ROOT / "notebooks" / "colab_prompt_guardrail.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = [
            (l[: len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
            for l in "".join(cell["source"]).splitlines()
        ]
        ast.parse("\n".join(lines), filename=f"cell_{idx}.py")
