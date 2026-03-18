# src/validation/contracts.py

# ── What this module does ─────────────────────────────────────────────────────
# Defines the Pandera schema for the full dataset DataFrame.
# Pandera validates column types, null rates, value ranges, and
# custom checks — all enforced in a single schema.validate(df) call.
# If validation fails, a SchemaError is raised with row-level detail.

import pandas as pd
import pandera as pa
from pandera import Column, DataFrameSchema, Check
from loguru import logger

from src.config.settings import get_settings


def build_document_schema(categories: list[str]) -> DataFrameSchema:
    """
    Build the Pandera schema for the raw documents DataFrame.
    """
    return DataFrameSchema(
        columns={
            "doc_id": Column(
                str,
                # str: every value in this column must be a string
                nullable=False,
                # nullable=False: no NaN/None values allowed
                unique=True,
                # unique=True: every doc_id must be different
                # Why? Duplicate IDs would cause silent bugs in joins/lookups
            ),
            "text": Column(
                str,
                nullable=False,
                checks=[
                    Check(
                        lambda s: s.str.len() >= 10,
                        # lambda s: applies this function to the entire column (Series s)
                        # s.str.len(): length of each string
                        # >= 10: each length must be at least 10
                        # Returns a boolean Series: True for valid, False for invalid
                        error="Text must be at least 10 characters long",
                    ),
                    Check(
                        lambda s: s.str.len() <= 100_000,
                        # Upper bound: 100,000 chars is ~50 pages.
                        # Larger documents indicate a data quality issue
                        # (e.g., an entire book was ingested as one document).
                        error="Text exceeds maximum length of 100,000 characters",
                    ),
                    Check(
                        lambda s: s.isna().mean() < 0.01,
                        # isna().mean(): fraction of null values
                        # < 0.01: less than 1% null is acceptable
                        # This is a column-level check (not element-level)
                        error="More than 1% of text values are null",
                    ),
                ],
            ),
            "label": Column(
                str,
                nullable=False,
                checks=[
                    Check.isin(categories),
                    # isin: every label value must be in the categories list.
                    # This prevents unknown categories from slipping through.
                ],
            ),
            "source": Column(
                str,
                nullable=False,
            ),
        },
        checks=[
            # DataFrame-level checks (run after all column checks pass)
            Check(
                lambda df: len(df) >= 100,
                # The whole DataFrame must have at least 100 rows.
                # Less than 100 documents means something went badly wrong
                # in ingestion and we should stop before training on garbage.
                error="Dataset must contain at least 100 documents",
            ),
            Check(
                lambda df: df["label"].nunique() == len(categories),
                # All expected categories must be present in the data.
                # If one category has zero documents, training will fail.
                error=f"Dataset must contain all {len(categories)} categories",
            ),
        ],
        coerce=False,
        # coerce=False: don't silently convert types.
        # If a column is the wrong type, raise an error instead of fixing it.
    )


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate a DataFrame against the document schema.
    """
    settings = get_settings()
    schema = build_document_schema(categories=settings.data.categories)

    logger.info(f"Validating DataFrame with shape {df.shape}")

    try:
        validated_df = schema.validate(df, lazy=True)
        # lazy=True: collect ALL validation failures before raising.
        # Without lazy=True, Pandera stops at the first failure.
        # lazy=True gives you the full picture of what's wrong with the data.

        logger.info("DataFrame validation passed — all checks satisfied")
        return validated_df

    except pa.errors.SchemaErrors as e:
        # SchemaErrors (plural) is raised when lazy=True is used.
        # It contains a DataFrame of all failures.
        logger.error(f"Validation failed with {len(e.failure_cases)} failures:")
        logger.error(f"\n{e.failure_cases}")
        # e.failure_cases: a DataFrame showing which rows failed which checks.
        raise
        # re-raise the exception after logging.
        # The pipeline caller (run_ingestion_pipeline) will catch this
        # and handle it appropriately.


def run_validation_pipeline() -> None:
    """
    Load the raw Parquet file and validate it.
    Entry point for `make validate`.
    """
    settings = get_settings()
    raw_path = settings.data.raw_data_path

    logger.info(f"Loading data from {raw_path} for validation")
    df = pd.read_parquet(raw_path)

    validate_dataframe(df)
    logger.info("Validation pipeline complete — dataset is clean")


if __name__ == "__main__":
    run_validation_pipeline()