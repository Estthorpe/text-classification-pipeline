#This test Fails CI if the finetuned model's macro F1 drops below the threshold.
#Model must not be deployed if this test fails

import json
from pathlib import Path

import pytest

def test_finetuned_model_meets_f1_gate():
    """
    Regression gate: fine tuned model must achieve minimum macro F1
    """
    metrics_path = Path("docs/test_metrics.json")

    if not metrics_path.exists(): 
        pytest.skip(
            "docs/test_metrics.json not found "
            "Run 'make evaluate' before running this test"
    )

    with open(metrics_path) as f:
        metrics = json.load(f)

    from src.config.settings import get_settings
    settings = get_settings()
    threshold = settings.evaluation.min_macro_f1

    actual_f1 = metrics["test_macro_f1"]

    assert actual_f1 >= threshold, (
        f"❌ EVALUATION GATE FAILED\n"
        f"Model macro F1: {actual_f1:.4f}\n"
        f"Required minimum: {threshold}\n"
        f"The model does not meet the quality standard for deployment.\n"
        f"Review the confusion matrix in docs/confusion_matrix.png\n"
        f"and the full report in docs/evaluation_report.md"
    )

def test_baseline_model_meets_f1_gate():
    """
    Regression gate for the TF-IDF baseline
    The baseline must also meet a minimum standard
    """
    baseline_path = Path("docs/baseline_metrics.json")

    if not baseline_path.exists():
        pytest.skip("docs/baseline_metrics.json not found. Run 'make train' first. ")

    with open(baseline_path) as f:
        metrics = json.load(f)

    from src.config.settings import get_settings
    settings = get_settings()
    threshold = settings.evaluation.min_baseline_f1

    actual_f1 = metrics["test_macro_f1"]

    assert actual_f1 >= threshold, (
       f"❌ BASELINE GATE FAILED: macro F1 {actual_f1:.4f} < {threshold}\n"
        f"Something is seriously wrong with data or baseline model." 
    )


def test_finetuned_beats_baseline():
    """
    The finetuned model must beat the baseline
    if it doesn't, the fine tuning adds no value and complexity
    it's not justified
    """
    ft_path = Path("docs/test_metrics.json")
    bl_path = Path("docs/baseline_metrics.json")

    if not ft_path.exists() or not bl_path.exists():
        pytest.skip("Metrics files not found. Run 'make_train' and 'make_evaluate' first")

    with open(ft_path) as f:
        ft_metrics = json.load(f)
    with open(bl_path) as f:
        bl_metrics = json.load(f)

    ft_f1 = ft_metrics["test_macro_f1"]
    bl_f1 = bl_metrics["test_macro_f1"]

    assert ft_f1 > bl_f1, (
        f"❌ FINE-TUNED MODEL DOES NOT BEAT BASELINE\n"
        f"Fine-tuned macro F1: {ft_f1:.4f}\n"
        f"Baseline macro F1:   {bl_f1:.4f}\n"
        f"If fine-tuning doesn't improve on TF-IDF, reconsider hyperparameters."
    )

    