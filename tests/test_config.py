import pytest
from pathlib import Path
from src.config.settings import load_settings, get_settings


def test_settings_load_successfully():
    """
    verify the config file loads without errors
    """
    settings = load_settings("configs/default.yaml")

    assert settings is not None 


def test_data_categories_are_strings():
    """
    verify that the categories list is not empty and contains only strings"""
    settings = load_settings("configs/default.yaml")

    assert len(settings.data.categories) > 0, "categories list must not be empty"

    for cat in settings.data.categories:
        assert isinstance(cat, str), f"category '{cat}' is not a string"


def test_split_ratios_sum_to_one():
    """verify that the train/val/test ratios sum to 1.0"""
    settings = load_settings("configs/default.yaml")
    d = settings.data
    
    total = round(d.train_ratio + d.val_ratio + d.test_ratio, 6)  # round to avoid floating point issues
    assert total == 1.0, f"Rations sum to {total}, expected 1.0"


def test_evaluation_thresholds_are_valid():
    """verify that the evaluation thresholds are between 0 and 1"""
    settings = load_settings("configs/default.yaml")
    e = settings.evaluation

    assert 0.0 <= e.min_macro_f1 <= 1.0, f"min_macro_f1 {e.min_macro_f1} must be between 0 and 1"
    assert 0.0 <= e.min_baseline_f1 <= 1.0, f"min_baseline_f1 {e.min_baseline_f1} must be between 0 and 1"
    assert settings.evaluation.min_baseline_f1 < settings.evaluation.min_macro_f1, "baseline threshold should be lower than the fine-tuned model threshold"


def test_missing_config_raises_file_not_found():
    """verify that loading a non-existent config file raises FileNotFoundError"""
    with pytest.raises(FileNotFoundError):
        load_settings("configs/non_existent.yaml")


