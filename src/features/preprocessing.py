# src/features/preprocessing.py

# ── What this module does ─────────────────────────────────────────────────────
# Takes the validated raw DataFrame (from Phase 2).
# Splits it into train/val/test using stratified sampling (leak-free).
# Tokenises text using DistilBERT's tokeniser.
# Saves processed splits to Parquet.
# Logs split statistics to MLflow.

from pathlib import Path
from typing import Tuple

import mlflow
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.config.settings import get_settings


def create_stratified_splits(
        df: pd.DataFrame,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame into train/val/test using stratified sampling.
    Stratification preserves class distribution in each split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    # Step 1: split off test set
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        stratify=df["label"].values,

        random_state=seed,
    )
    logger.info(f"Test split: {len(test_df)} documents")

    # Step 2: split remainder into train and val
    # val_ratio relative to the remaining data (not original).
    # If original is 100, test=15 (15%), remainder=85.
    # We want val=15% of original = 15 docs from the 85.
    # 15/85 ≈ 0.176 is the val fraction of the remainder.
    relative_val_size = val_ratio / (train_ratio + val_ratio)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df["label"].values,

        random_state=seed,
    )
    logger.info(
        f"Split complete: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    return train_df, val_df, test_df


def tokenise_dataframe(
        df: pd.DataFrame,
        tokeniser: AutoTokenizer,
        max_length: int,
) -> pd.DataFrame:
    """
    Add tokenised columns to a DataFrame.
    Tokenisation is done once and saved to Parquet so training
    runs never re-tokenise from scratch.
    """
    logger.info(f"Tokenising {len(df)} documents (max_length={max_length})")

    encodings = tokeniser(
        df["text"].tolist(),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors=None,
    )

    df = df.copy()  # avoid SettingWithCopyWarning

    df["input_ids"] = encodings["input_ids"]
    # input_ids: list of integer token IDs for each document.
    # e.g. [101, 2079, 4937, ..., 102, 0, 0] (101=[CLS], 102=[SEP], 0=[PAD])

    df["attention_mask"] = encodings["attention_mask"]
    # attention_mask: 1 for real tokens, 0 for padding tokens.
    # The model uses this to ignore padding during attention computation.

    logger.info("Tokenisation complete")
    return df


def encode_labels(df: pd.DataFrame, categories: list[str]) -> Tuple[pd.DataFrame, dict]:

    """
    Convert string labels to integer indices.
    Returns the modified DataFrame AND the label_to_id mapping dict.
    The mapping is needed later to decode integer predictions back to strings.
    """
    sorted_categories = sorted(categories)
    # sorted(): alphabetical sort — deterministic regardless of input order.
    # Same mapping every run: {"rec.sport.baseball": 0, "sci.med": 1, ...}

    label_to_id = {label: idx for idx, label in enumerate(sorted_categories)}

    df = df.copy()
    df["label_id"] = df["label"].map(label_to_id)
    # .map(dict): replaces each string label with its integer index.

    logger.info(f"Label encoding: {label_to_id}")
    return df, label_to_id


def run_preprocessing_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    """
    Full preprocessing pipeline: load -> split -> tokenise -> save.
    Entry point for `make` and for training scripts.
    """
    settings = get_settings()

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(settings.mlflow.experiment_name)

    with mlflow.start_run(run_name="preprocessing"):

        # Load validated raw data
        logger.info(f"Loading raw data from {settings.data.raw_data_path}")
        df = pd.read_parquet(settings.data.raw_data_path)

        # Create splits
        train_df, val_df, test_df = create_stratified_splits(
            df,
            train_ratio=settings.data.train_ratio,
            val_ratio=settings.data.val_ratio,
            test_ratio=settings.data.test_ratio,
            seed=settings.training.seed,
        )

        # Log split sizes to MLflow
        mlflow.log_metric("train_size", len(train_df))
        mlflow.log_metric("val_size", len(val_df))
        mlflow.log_metric("test_size", len(test_df))
        mlflow.log_param("seed", settings.training.seed)
        mlflow.log_param("max_length", settings.model.max_length)

        # Load tokeniser
        logger.info(f"Loading tokeniser: {settings.model.pretrained_model_name}")
        tokeniser = AutoTokenizer.from_pretrained(settings.model.pretrained_model_name)

        # Encode labels
        train_df, label_to_id = encode_labels(train_df, settings.data.categories)

        val_df, _  = encode_labels(val_df, settings.data.categories)
        test_df, _ = encode_labels(test_df, settings.data.categories)

        # Tokenise all three splits
        train_df = tokenise_dataframe(train_df, tokeniser, settings.model.max_length)
        val_df   = tokenise_dataframe(val_df,   tokeniser, settings.model.max_length)
        test_df  = tokenise_dataframe(test_df,  tokeniser, settings.model.max_length)

        # Save processed splits to Parquet
        processed_dir = Path(settings.data.processed_data_path).parent
        processed_dir.mkdir(parents=True, exist_ok=True)

        train_path = processed_dir / "train.parquet"
        val_path   = processed_dir / "val.parquet"
        test_path  = processed_dir / "test.parquet"

        train_df.to_parquet(train_path, index=False)
        val_df.to_parquet(val_path,     index=False)
        test_df.to_parquet(test_path,   index=False)

        logger.info(f"Saved processed splits to {processed_dir}")
        mlflow.log_param("label_to_id", label_to_id)

    return train_df, val_df, test_df