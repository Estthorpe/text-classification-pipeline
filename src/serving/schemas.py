#Defines the typed contracts for the API's inputs and outputs

from pydantic import BaseModel, field_validator
from typing import Optional

class ClassifyRequest(BaseModel):
    """
    Request Schema for POST / Classify.
    """

    text: str
    doc_id: Optional[str] = None
    #doc_id is optional
    @field_validator("text")
    @classmethod
    def text_must_be_non_empty(cls, v: str) -> str:
        """Rejects empty text before it reaches the  model
        """
        if not v.strip():
            raise ValueError("text must not be empty")
        if len(v.strip()) < 10:
            raise ValueError("text must be at least 10 characters long")
        
        return v.strip()
    
class ClassifyResponse(BaseModel):
    """
    Response schema for POST /classify
    """
    doc_id: Optional[str] = None
    predicted_label: str
    confidence: float
    all_scores: dict[str, float]
    model_version: str = "distilbert-finetuned-v1"

class BatchClassifyRequest(BaseModel):
    """Request schema for POST / classify_batch"""

    texts: list[str]
    @field_validator("texts")
    @classmethod
    def texts_must_not_be_empty(cls, v: list) -> list:
        if len(v) == 0:
            raise ValueError("texts list must not be empty") 
        if len(v) > 100:
            raise ValueError("Maximum batch size is 100 texts per request")
        return v
    

class BatchClassifyResponse(BaseModel):
    """Response schema for POST / classify_batch"""

    predictions: list[ClassifyResponse]
    total_processed: int


class HealthResponse(BaseModel):
    """Response schema for GET /health"""
    status:str 
    model_loaded: bool