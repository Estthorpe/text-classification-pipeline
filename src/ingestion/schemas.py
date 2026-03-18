from pydantic import BaseModel, field_validator, model_validator

class RawDocument(BaseModel):
    """ Represents a single raw document as it neters the pipeline"""
    doc_id: str
    text: str
    label: str
    source: str = "20newsgroups"  # Default source

    @field_validator('text')
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 10:
            raise ValueError(
                f"Document text is too short (got {len(cleaned)} chars, minimum 10). "
                f"Text: {cleaned!r}"
            )
 
        return cleaned 
    
    @field_validator('label')
    @classmethod
    def label_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Document label must not be empty")
        return v.strip()


    @model_validator(mode="after")
    def doc_id_must_be_non_empty(self) -> "RawDocument":
        if not self.doc_id.strip():
            raise ValueError("Document ID must not be empty")
        return self


class DocumentBatch(BaseModel):
    """ Represents a batch of documents for processing """
    documents: list[RawDocument]

    @field_validator('documents')
    @classmethod
    def batch_must_not_be_empty(cls, v: list)-> list:
        if len(v) == 0:
            raise ValueError("Document batch must contain at least one document")  
        return v

    