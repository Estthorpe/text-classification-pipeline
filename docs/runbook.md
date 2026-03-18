# Operations Runbook

## Setup (First Time)
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
make ingest      # Downloads and validates the dataset
make validate    # Runs Pandera schema checks
make train       # Trains baseline + fine-tunes DistilBERT (~20 mins CPU)
make evaluate    # Generates evaluation report and metrics JSON
make test        # Runs all tests including evaluation gates

# 3. Start the API
make serve       # FastAPI on http://localhost:8000
```

## Daily Operations

### Check API Health
```bash
curl http://localhost:8000/health
```
Expected: `{"status": "ok", "model_loaded": true}`

### View Experiment Tracking
```bash
make mlflow-ui
# Navigate to http://localhost:5000
```

### Classify a Document
```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Your document text here, at least 10 characters.", "doc_id": "doc-001"}'
```

## Retraining Procedure

1. Add new training data to `data/raw/` (must match schema in `src/validation/contracts.py`)
2. Run `make validate` — must pass before proceeding
3. Run `make train`
4. Run `make evaluate` — must produce `test_macro_f1 >= 0.80`
5. Run `make test` — evaluation gate must pass
6. If all gates pass, restart the API: stop uvicorn, `make serve`

## Rollback Procedure

If a new model degrades performance:
1. Stop the API
2. Copy the previous model: `cp -r models/distilbert_finetuned_backup models/distilbert_finetuned`
3. Restart the API: `make serve`
4. Verify: `curl http://localhost:8000/health`

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `model_loaded: false` | Model not trained yet | Run `make train` |
| 422 on `/classify` | Text too short or empty | Send text with ≥ 10 characters |
| Evaluation gate fails | Model underperforms | Check MLflow for training metrics; review data quality |
| `SchemaError` during validate | Bad data in input | Check `data/raw/` for malformed files |