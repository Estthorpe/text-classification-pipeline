# text-classification-pipeline

> Production-grade NLP document classification system.
> Data ingestion → validation → preprocessing → fine-tuning → evaluation → serving.
> Built to demonstrate end-to-end AI Engineering capability.

---

## System Overview

This system classifies text documents into topic categories using a fine-tuned DistilBERT transformer.
It demonstrates a complete AI Engineering lifecycle:
```
Raw Documents → Pydantic Validation → Pandera Schema Checks
    → Stratified Splits → DistilBERT Fine-tuning → MLflow Tracking
    → Evaluation Harness (F1 gates) → FastAPI Serving
```

**Dataset:** 20 Newsgroups (scikit-learn built-in — no download needed)
**Categories:** sci.med · sci.space · talk.politics.guns · rec.sport.baseball
**Model:** DistilBERT fine-tuned — ~83% macro F1 on test set

---

## Architecture
```
src/
├── config/        → Pydantic-settings config, loaded from configs/default.yaml
├── ingestion/     → Loads 20 Newsgroups, validates each document, saves to Parquet
├── validation/    → Pandera DataFrame schema — fails if data violates contracts
├── features/      → Tokenisation (HuggingFace), stratified splits, label encoding
├── models/        → TF-IDF baseline + DistilBERT Trainer fine-tuning
├── evaluation/    → Evaluation harness: F1, confusion matrix, slice analysis
└── serving/       → FastAPI: /health, /classify, /classify_batch
```

---

## Quick Start
```bash
# Install
pip install -r requirements.txt

# Run full pipeline
make ingest && make train && make evaluate && make test

# Start API
make serve
# → http://localhost:8000/docs  (interactive Swagger UI)
```

---

## Key Engineering Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Validation | Pandera | Declarative schema, row-level error reporting |
| Config | pydantic-settings + YAML | Type-safe, readable, environment-aware |
| Baseline | TF-IDF + LogReg | Fast, interpretable, must be beaten before adding complexity |
| Fine-tuning | DistilBERT | 40% smaller than BERT, 97% accuracy, CPU-feasible |
| Tracking | MLflow (local) | No cloud account needed, full experiment history |
| Serving | FastAPI + uvicorn | Typed contracts, auto-validated, no Docker needed |
| Evaluation gate | pytest assertion | Macro F1 < 0.80 fails CI — no silent degradation |

---

## Tests
```bash
make test
```

Tests cover:
- Config loading and validation
- Document schema (Pydantic)
- DataFrame validation (Pandera)
- Preprocessing (no leakage, correct splits)
- API contract (422 on bad input, correct response schema)
- **Evaluation gate: macro F1 must be ≥ 0.80 (fails CI if not)**

---

## Skills Demonstrated

| Skill | Where |
|-------|-------|
| Data contracts (Pydantic + Pandera) | `src/ingestion/`, `src/validation/` |
| Reproducible pipelines | `src/features/preprocessing.py` |
| Transformer fine-tuning | `src/models/trainer.py` |
| Evaluation-as-tests | `tests/test_evaluation_gate.py` |
| MLflow tracking | Throughout all pipeline stages |
| Production API (FastAPI) | `src/serving/api.py` |
| CI (GitHub Actions) | `.github/workflows/ci.yml` |

---

## Portfolio Context

This project merges:
- **P1 (Data Pipeline Engine):** ingestion, schema validation, Pydantic contracts, MLflow logging
- **P3 (NLP Document Classifier):** DistilBERT fine-tuning, evaluation harness, FastAPI serving

Together they form a complete, production-grade AI system suitable for legal, compliance, and content moderation use cases.
```

---

## Final Repo Structure — Complete
```
text-classification-pipeline/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── configs/
│   └── default.yaml
│
├── data/               ← created at runtime by make ingest
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── model_card.md
│   ├── runbook.md
│   ├── evaluation_report.md  ← created by make evaluate
│   ├── confusion_matrix.png  ← created by make evaluate
│   ├── test_metrics.json     ← created by make evaluate
│   └── baseline_metrics.json ← created by make train
│
├── models/             ← created at runtime by make train
│   ├── baseline_pipeline.pkl
│   └── distilbert_finetuned/
│
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── schemas.py
│   ├── validation/
│   │   ├── __init__.py
│   │   └── contracts.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline.py
│   │   ├── trainer.py
│   │   └── train.py          ← orchestrator (run make train)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluate.py
│   └── serving/
│       ├── __init__.py
│       ├── api.py
│       └── schemas.py
│
├── tests/
│   ├── test_config.py
│   ├── test_ingestion.py
│   ├── test_validation.py
│   ├── test_preprocessing.py ← (write as an exercise — patterns match above)
│   ├── test_evaluation_gate.py
│   └── test_api.py
│
├── .env.example
├── .gitignore
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md


## Live Demo
```bash
# Start the Streamlit demo app
streamlit run app.py
```

## Project Results

| Metric | Value |
|--------|-------|
| Test Macro F1 | **0.9289** |
| Validation Macro F1 | **0.9216** |
| Baseline (TF-IDF) Macro F1 | ~0.85 |
| Fine-tuning improvement | +~8% over baseline |

## Evaluation Gate

This project enforces a hard quality gate in CI:
```
tests/test_evaluation_gate.py::test_finetuned_model_meets_f1_gate PASSED
tests/test_evaluation_gate.py::test_baseline_model_meets_f1_gate  PASSED
tests/test_evaluation_gate.py::test_finetuned_beats_baseline      PASSED
```

Macro F1 below 0.80 **fails CI and blocks deployment**.