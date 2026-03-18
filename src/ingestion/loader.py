#loads the 20 Newsgroups dataset from Scikit-learn and saves it as a csv file in the data directory
from pathlib import Path
from typing import Optional

import mlflow
import pandas as pd
from loguru import logger
from sklearn.datasets import fetch_20newsgroups

from src.config.settings import get_settings
from src.ingestion.schemas import DocumentBatch, RawDocument

def load_raw_data(
    categories: Optional[list[str]] = None,
    subset: str = "all",
) -> pd.DataFrame:
    """
    Load 20 Newsgroups data, validate each document, return a dataframe
    """
    settings = get_settings()

    if categories is None:
        categories = settings.data.categories

    logger.info(f"Loading 20 Newsgroups data with categories: {categories}")


#Load raw data from sklearn and convert to dataframe
    newsgroups = fetch_20newsgroups(
    subset=subset,
    categories=categories,
    remove=("headers", "footers", "quotes")  # Remove metadata to focus on content
)
    logger.info(f"loaded {len(newsgroups.data)} raw documents")

#Validate each document
    valid_docs = []
    invalid_count = 0

    for i, (text, target_idx) in enumerate(
        zip(newsgroups.data, newsgroups.target)
        ):
        label = newsgroups.target_names[target_idx]

        try:
            doc = RawDocument(doc_id=str(i), 
                              text=text, 
                              label=label,
                              source="20newsgroups",
                              )
            valid_docs.append(doc)
        except Exception as e:
            invalid_count += 1
            logger.warning(f"Document{1} failed validation: {e}")
    if len(valid_docs) == 0:
        raise ValueError("No valid documents found in the dataset")

    logger.info(
            f"Validation complete:  {len(valid_docs)} valid, {invalid_count} invalid"
            f"({invalid_count / (len(valid_docs) + invalid_count):.1%} rejection rate)"
        )
#Convert valid documents to dataframe
    batch = DocumentBatch(documents=valid_docs)

    df = pd.DataFrame([doc.model_dump() for doc in batch.documents])
    logger.info(f"Created DataFrame with shape {df.shape}")
    return df

def save_raw_data(df: pd.DataFrame, output_path: Optional[str] = None) -> Path:
    """
    Save validated DataFrame to a Parquet Format
    """
    settings = get_settings()

    if output_path is None:
        output_path = settings.data.raw_data_path

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(path, index=False)
    logger.info(f"Saved {len(df)} documents to {path}")
    return path


def run_ingestion_pipeline() -> pd.DataFrame:
    settings = get_settings()
    """
    Run the full ingestion pipeline: load, validate, save
    """
    #Main entry point: called by `make ingest` command. Loads raw data, validates, saves, returns dataframe
    #it coordinates: load -> validate -> save -> log to MLflow
    #returns the validated DataFrame
    
    #set up MLflow tracking
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(settings.mlflow.experiment_name)

    with mlflow.start_run(run_name="ingestion"):
        #Log Parameters
        mlflow.log_param("categories", settings.data.categories)
        mlflow.log_param("dataset", "20newsgroups")
        mlflow.log_param("subset", "all")

        #run the pipeline
        df = load_raw_data()
        output_path = save_raw_data(df)

        #Log metric
        mlflow.log_metric("num_documents", len(df))
        mlflow.log_metric("num_categories", df["label"].nunique())

        #log class distribution as metrics
        label_counts = df["label"].value_counts()
        for label, count in label_counts.items():
            #Sanitise label name for MLflow: "sci.med" -> class_sci_med"
            clean_label = label.replace(".", "_")
            mlflow.log_metric(f"class_{clean_label}_count", count)

        mlflow.log_metric("min_text_length", df["text"].str.len().min())
        mlflow.log_metric("max_text_length", df["text"].str.len().max())
        mlflow.log_metric("mean_text_length", df["text"].str.len().mean())
        # str.len(): applies Python's len() to every string in the column.
        # .min(), .max(), .mean(): pandas aggregation methods.

        # Log the output file as an MLflow artefact
        mlflow.log_artifact(str(output_path))
        # log_artifact: copies the file into the MLflow run's artefact store.
        # This means the dataset version is permanently linked to this run.

        logger.info(
            f"Ingestion complete. "
            f"{len(df)} documents across {df['label'].nunique()} categories. "
            f"Saved to {output_path}"
        )

    return df


if __name__ == "__main__":
    run_ingestion_pipeline()