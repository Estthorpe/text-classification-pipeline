import pandas as pd
import pytest
import pandera as pa
from src.validation.contracts import build_document_schema, validate_dataframe

def make_valid_df() -> pd.DataFrame:
    """Helper function to create a valid DataFrame for testing."""
    return pd.DataFrame({
        "doc_id": ["1", "2", "3"],
        "text": [
            "This is a valid medical document about surgery and treatment.",
            "Space exploration and NASA missions to the Moon and Mars.",
            "Baseball statistics and player performance analysis data.",
        ],
        "label": ["sci.med", "sci.space", "rec.sport.baseball"],
        "source": ["20newsgroups", "20newsgroups", "20newsgroups"],
    })

class TestValidateDataFrame:

    def test_valid_dataframe_passes(self):
        """A correctly formed DataFrame should pass validation without errors."""
        df = make_valid_df()
        categories = ["sci.med", "sci.space", "rec.sport.baseball"]
        schema = build_document_schema(categories)
        result = schema.validate(df)
        assert result is not None

    def test_null_text_fails(self):
        """Null text values must be caught by validation"""
        df = make_valid_df()
        df.loc[0, "text"] = None  # Introduce a null value in the text column
        categories = ["sci.med", "sci.space", "rec.sport.baseball"]
        schema = build_document_schema(categories)
        with pytest.raises(pa.errors.SchemaError, match="More than 1% of text values are null"):
            schema.validate(df)

    def test_invalid_label_fails(self):
        """Labels not in the allowed categories should fail validation"""
        df = make_valid_df()
        df.loc[0, "label"] = "unknown.category"  # Introduce an invalid label
        categories = ["sci.med", "sci.space", "rec.sport.baseball"]
        schema = build_document_schema(categories)
        with pytest.raises(pa.errors.SchemaError): 
            schema.validate(df, lazy=True)


    def test_short_text_fails(self):
        """Text shorter than 10 characters should fail validation"""
        df = make_valid_df()
        df.loc[0, "text"] = "Hi"  # Introduce a short text value
        categories = ["sci.med", "sci.space", "rec.sport.baseball"]
        schema = build_document_schema(categories)
        with pytest.raises(pa.errors.SchemaError):
            schema.validate(df, lazy=True)



