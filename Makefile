.PHONY: install lint typecheck test ingest validate train evaluate serve mlflow-ui all

install:
	pip install -r requirements.txt

lint:
	ruff check src/ tests/ --fix

typecheck:
	mypy src/ --ignore-missing-imports

test:
	python -m pytest tests/ -v --tb=short

ingest:
	python -m src.ingestion.loader

validate:
	python -m src.validation.contracts

train:
	python -m src.models.train

evaluate:
	python -m src.evaluation.evaluate

serve:
	uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload

mlflow-ui:
	mlflow ui --backend-store-uri mlruns

all: lint typecheck test