# tests/test_api.py

# ── What this test file does ──────────────────────────────────────────────────
# Tests the API contract without needing a running server.
# Uses FastAPI's TestClient which runs requests in-process (synchronously).
# Verifies: correct response structure, correct status codes, input validation.

import pytest
from fastapi.testclient import TestClient
from src.serving.api import app

# TestClient: FastAPI's built-in test utility.
# It wraps the app so tests can make HTTP requests without starting a server.
client = TestClient(app)


def test_health_endpoint_returns_200():
    """Health check must always return 200."""
    response = client.get("/health")
    assert response.status_code == 200
    # HTTP 200 OK: the standard "everything is fine" status code.


def test_health_response_has_correct_schema():
    """Health response must match HealthResponse schema."""
    response = client.get("/health")
    data = response.json()
    # .json(): parse the JSON response body as a Python dict.

    assert "status" in data
    assert "model_loaded" in data
    assert data["status"] == "ok"
    assert isinstance(data["model_loaded"], bool)


def test_classify_empty_text_returns_422():
    """
    Empty text must be rejected with HTTP 422 Unprocessable Entity.
    
    422 is the FastAPI/Pydantic standard for validation errors.
    This test verifies that our input validation works —
    bad data never reaches the model.
    """
    response = client.post("/classify", json={"text": ""})
    assert response.status_code == 422


def test_classify_short_text_returns_422():
    """Text shorter than 10 chars must be rejected."""
    response = client.post("/classify", json={"text": "Hi"})
    assert response.status_code == 422


def test_classify_missing_text_returns_422():
    """Requests without a 'text' field must be rejected."""
    response = client.post("/classify", json={"doc_id": "123"})
    # Missing the required 'text' field.
    assert response.status_code == 422


def test_batch_empty_list_returns_422():
    """Batch requests with empty texts list must be rejected."""
    response = client.post("/classify_batch", json={"texts": []})
    assert response.status_code == 422


def test_batch_too_large_returns_422():
    """Batch requests exceeding 100 items must be rejected."""
    texts = ["This is a valid text document with enough characters." for _ in range(101)]
    response = client.post("/classify_batch", json={"texts": texts})
    assert response.status_code == 422


def test_classify_returns_correct_response_shape_when_model_loaded():
    """
    If model is loaded, /classify must return the full ClassifyResponse structure.
    Skip if model isn't trained yet.
    """
    health = client.get("/health").json()
    if not health["model_loaded"]:
        pytest.skip("Model not loaded — run `make train` first")

    response = client.post(
        "/classify",
        json={
            "text": "The spacecraft launched from Cape Canaveral and successfully "
                    "entered orbit around Mars after a seven-month journey.",
            "doc_id": "test-001",
        },
    )
    assert response.status_code == 200
    data = response.json()

    # Verify response schema
    assert "predicted_label" in data
    assert "confidence" in data
    assert "all_scores" in data
    assert "doc_id" in data
    assert data["doc_id"] == "test-001"

    # Verify confidence is a valid probability
    assert 0.0 <= data["confidence"] <= 1.0

    # Verify all_scores contains all 4 categories
    assert len(data["all_scores"]) == 4

    # Verify scores sum to ~1.0 (softmax property)
    total = sum(data["all_scores"].values())
    assert abs(total - 1.0) < 0.01