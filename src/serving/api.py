# src/serving/api.py

# ── What this module does ─────────────────────────────────────────────────────
# Defines the FastAPI application with three endpoints:
#   GET  /health          → liveness check
#   POST /classify        → classify a single document
#   POST /classify_batch  → classify multiple documents
# The model is loaded once at startup and cached in memory.
# No Docker needed — run with: uvicorn src.serving.api:app --reload

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config.settings import get_settings
from src.serving.schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
)


# ── Global model state ────────────────────────────────────────────────────────
# We store the model and tokeniser in a global dict.
# This is a simple approach suitable for a single-process server.
# In production with multiple workers, you'd use a model registry.
model_state: dict = {
    "model": None,
    "tokeniser": None,
    "id_to_label": None,
    "loaded": False,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    
    Code BEFORE `yield` runs at server startup.
    Code AFTER `yield` runs at server shutdown.
    
    Why use lifespan instead of @app.on_event?
    lifespan is the modern FastAPI approach (since FastAPI 0.93).
    @app.on_event("startup") is deprecated.
    
    Why load the model at startup?
    Loading a transformer model takes 1–5 seconds. If we loaded it
    on every request, the first request after idle would be very slow.
    Loading at startup means the first request is as fast as all others.
    """
    # ── Startup ───────────────────────────────────────────────────────────────
    settings = get_settings()
    model_path = settings.serving.model_path

    if not Path(model_path).exists():
        logger.warning(
            f"Model path {model_path} does not exist. "
            f"Server will start but /classify will return 503. "
            f"Run `make train` to create the model."
        )
        # We don't crash the server if the model isn't there yet.
        # This allows testing the API structure without a trained model.
    else:
        logger.info(f"Loading model from {model_path}...")
        model_state["tokeniser"] = AutoTokenizer.from_pretrained(model_path)
        model_state["model"] = AutoModelForSequenceClassification.from_pretrained(model_path)
        model_state["model"].eval()
        # eval(): disable dropout for deterministic inference

        # Build id_to_label from model's config
        model_state["id_to_label"] = {
            int(k): v
            for k, v in model_state["model"].config.id2label.items()
            # id2label is stored in model's config during training.
            # int(k): config stores keys as strings; we convert to int.
        }
        model_state["loaded"] = True
        logger.info("Model loaded successfully. Server ready.")

    yield
    # ── Shutdown ──────────────────────────────────────────────────────────────
    # Clean up resources on shutdown (optional for a small service)
    model_state["model"] = None
    model_state["tokeniser"] = None
    logger.info("Server shutting down. Model resources released.")


# ── Create FastAPI app ────────────────────────────────────────────────────────
app = FastAPI(
    title="Text Classification Pipeline API",
    description=(
        "Production API for classifying news documents into categories. "
        "Built with DistilBERT fine-tuned on 20 Newsgroups."
    ),
    version="1.0.0",
    lifespan=lifespan,
    # lifespan: connects our startup/shutdown logic to the app.
)


def _run_inference(texts: list[str]) -> list[dict]:
    """
    Run inference on a list of texts.
    
    Internal helper: validates model is loaded, tokenises, runs forward pass,
    applies softmax, returns list of prediction dicts.
    
    Args:
        texts: List of text strings to classify.
    
    Returns:
        List of dicts with keys: predicted_label, confidence, all_scores
    
    Raises:
        HTTPException 503: if model is not loaded.
    """
    if not model_state["loaded"]:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `make train` then restart the server.",
        )
        # 503 Service Unavailable: the server is up but can't serve requests.
        # This is the correct HTTP status when a dependency (the model) is missing.
        # 500 (Internal Server Error) would imply a bug; 503 implies a setup issue.

    settings = get_settings()

    # Tokenise
    encoding = model_state["tokeniser"](
        texts,
        max_length=settings.model.max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
        # return_tensors="pt": return PyTorch tensors (not lists).
        # The model expects tensors.
    )

    # Run inference
    with torch.no_grad():
        outputs = model_state["model"](
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
        )
        # outputs.logits: shape (n_texts, num_classes)

    probs = torch.nn.functional.softmax(outputs.logits, dim=1).numpy()
    # softmax: converts logits to probabilities that sum to 1.
    # dim=1: apply softmax along the class dimension (within each row).
    # .numpy(): convert to numpy for easier manipulation.

    results = []
    id_to_label = model_state["id_to_label"]

    for i, prob_row in enumerate(probs):
        pred_id = int(np.argmax(prob_row))
        # argmax: index of the highest probability = predicted class

        all_scores = {
            id_to_label[j]: round(float(prob_row[j]), 4)
            for j in range(len(prob_row))
        }
        # round(..., 4): 4 decimal places. Enough precision, not excessive.
        # float(): convert numpy float32 to Python float for JSON serialisation.
        # JSON doesn't know about numpy types — they must be Python primitives.

        results.append({
            "predicted_label": id_to_label[pred_id],
            "confidence": round(float(prob_row[pred_id]), 4),
            "all_scores": all_scores,
        })

    return results


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Liveness check endpoint.
    
    GET /health
    Returns: {"status": "ok", "model_loaded": true}
    
    Why async?
    FastAPI supports async (non-blocking) endpoints.
    This endpoint does no blocking I/O, but async is the
    FastAPI convention for endpoints, so we follow it.
    
    Why is this endpoint important?
    Kubernetes, load balancers, and monitoring tools call /health
    to check if the service is alive. Without it, the infrastructure
    can't automatically restart a failed service.
    """
    return HealthResponse(
        status="ok",
        model_loaded=model_state["loaded"],
    )


@app.post("/classify", response_model=ClassifyResponse)
async def classify_single(request: ClassifyRequest) -> ClassifyResponse:
    """
    Classify a single document.
    
    POST /classify
    Body: {"text": "NASA announced a new mission to Mars...", "doc_id": "optional"}
    Returns: ClassifyResponse with predicted_label and confidence scores.
    
    FastAPI automatically:
    - Validates the request body against ClassifyRequest
    - Returns 422 if validation fails (wrong types, missing fields)
    - Serialises the response to JSON matching ClassifyResponse
    """
    logger.info(f"Classify request: doc_id={request.doc_id}, text_length={len(request.text)}")

    results = _run_inference([request.text])
    result = results[0]

    return ClassifyResponse(
        doc_id=request.doc_id,
        predicted_label=result["predicted_label"],
        confidence=result["confidence"],
        all_scores=result["all_scores"],
    )


@app.post("/classify_batch", response_model=BatchClassifyResponse)
async def classify_batch(request: BatchClassifyRequest) -> BatchClassifyResponse:
    """
    Classify a batch of documents in a single request.
    
    POST /classify_batch
    Body: {"texts": ["text 1...", "text 2...", ...]}
    Returns: list of predictions.
    
    Why batch inference?
    Neural networks process batches in parallel on GPU/CPU.
    10 requests of batch_size=1 is slower than 1 request of batch_size=10.
    For bulk document processing (common in legal/compliance use cases),
    batch endpoints are essential.
    """
    logger.info(f"Batch classify request: {len(request.texts)} documents")

    results = _run_inference(request.texts)

    predictions = [
        ClassifyResponse(
            predicted_label=r["predicted_label"],
            confidence=r["confidence"],
            all_scores=r["all_scores"],
        )
        for r in results
    ]

    return BatchClassifyResponse(
        predictions=predictions,
        total_processed=len(predictions),
    )