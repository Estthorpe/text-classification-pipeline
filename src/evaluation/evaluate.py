from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from loguru import logger
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config.settings import get_settings


def predict_on_dataframe(
    df: pd.DataFrame,
    model_path: str,
):
    settings = get_settings()

    logger.info(f"Loading model from {model_path} for evaluation")
    tokeniser = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    all_preds = []
    batch_size = settings.training.batch_size * 2

    for i in range(0, len(df), batch_size):
        batch = df.iloc[i : i + batch_size]
        input_ids = torch.tensor(batch["input_ids"].tolist())
        attention_mask = torch.tensor(batch["attention_mask"].tolist())

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        preds = outputs.logits.argmax(dim=1).numpy()
        all_preds.extend(preds.tolist())

    return pd.Series(all_preds).to_numpy()


def evaluate(
    test_df: pd.DataFrame,
    model_path: str,
    id_to_label: dict,
    output_dir: str = "docs",
) -> dict:
    settings = get_settings()

    logger.info("Running evaluation harness on test set...")
    preds = predict_on_dataframe(test_df, model_path)
    true_labels = test_df["label_id"].values

    macro_f1 = f1_score(true_labels, preds, average="macro")
    report = classification_report(
        true_labels,
        preds,
        target_names=[id_to_label[i] for i in sorted(id_to_label.keys())],
        output_dict=True,
    )

    logger.info(f"Test macro F1: {macro_f1:.4f}")

    cm = confusion_matrix(true_labels, preds)
    label_names = [id_to_label[i] for i in sorted(id_to_label.keys())]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=label_names,
        yticklabels=label_names,
        cmap="Blues",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — Test Set\nMacro F1: {macro_f1:.4f}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    cm_path = output_path / "confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    logger.info(f"Confusion matrix saved to {cm_path}")

    test_df = test_df.copy()
    test_df["pred"] = preds
    test_df["text_length"] = test_df["text"].str.len()

    test_df["length_bin"] = pd.qcut(
        test_df["text_length"],
        q=4,
        labels=["short", "medium-short", "medium-long", "long"],
        duplicates="drop",
    )

    slice_results = {}
    for bin_label in test_df["length_bin"].unique():
        slice_df = test_df[test_df["length_bin"] == bin_label]
        if len(slice_df) > 0:
            slice_f1 = f1_score(
                slice_df["label_id"],
                slice_df["pred"],
                average="macro",
                zero_division=0,
            )
            slice_results[str(bin_label)] = {
                "macro_f1": round(slice_f1, 4),
                "n_docs": len(slice_df),
            }

    logger.info(f"Slice evaluation results: {slice_results}")

    report_path = output_path / "evaluation_report.md"
    _write_evaluation_report(report_path, macro_f1, report, slice_results, cm_path)

    metrics = {
        "test_macro_f1": macro_f1,
        "slice_results": slice_results,
        "per_class": {k: v for k, v in report.items() if isinstance(v, dict)},
    }
    return metrics


def _write_evaluation_report(
    path: Path,
    macro_f1: float,
    classification_dict: dict,
    slice_results: dict,
    cm_path: Path,
) -> None:
    """Write a human-readable Markdown evaluation report."""
    settings = get_settings()
    gate = settings.evaluation.min_macro_f1

    status = "PASSED" if macro_f1 >= gate else "FAILED"

    lines = [
        "# Evaluation Report\n",
        "\n",
        "**Model:** DistilBERT fine-tuned on 20 Newsgroups (4 categories)\n",
        "**Dataset:** Test set\n",
        "\n",
        "## Quality Gate\n",
        "\n",
        "| Metric | Value | Threshold | Status |\n",
        "|--------|-------|-----------|--------|\n",
        f"| Macro F1 | {macro_f1:.4f} | {gate} | {status} |\n",
        "\n",
        "## Per-Class Metrics\n",
        "\n",
        "| Class | Precision | Recall | F1 | Support |\n",
        "|-------|-----------|--------|-----|--------|\n",
    ]

    for label, m in classification_dict.items():
        if isinstance(m, dict) and "f1-score" in m:
            lines.append(
                f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1-score']:.3f} | {int(m['support'])} |\n"
            )

    lines += [
        "\n",
        "## Slice Evaluation (by Document Length)\n",
        "\n",
        "| Length Slice | Macro F1 | N Documents |\n",
        "|-------------|----------|-------------|\n",
    ]

    for bin_name, metrics in slice_results.items():
        lines.append(
            f"| {bin_name} | {metrics['macro_f1']:.4f} | {metrics['n_docs']} |\n"
        )

    lines += [
        "\n",
        "## Confusion Matrix\n",
        "\n",
        f"![Confusion Matrix]({cm_path.name})\n",
    ]


    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    logger.info(f"Evaluation report written to {path}")