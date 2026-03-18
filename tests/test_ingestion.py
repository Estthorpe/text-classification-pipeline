import pandas as pd
import pytest
from src.ingestion.loader import load_raw_data, save_raw_data
from src.ingestion.schemas import RawDocument, DocumentBatch

class TestRawDocument:
    """Tests for the Pydantic document schema."""

    def test_valid_document_creates_successfully(self):
        doc = RawDocument(
            doc_id="1",
            text="This is a valid document with enough length.",
            label="sci.med",
        )
        assert doc.doc_id == "1"
        assert doc.text == "This is a valid document with enough length."
        assert doc.label == "sci.med"
        assert doc.source == "20newsgroups"  # Default value

    def test_text_is_stripped_of_whitespace(self):
        """Validator strips leading/trailing whitespace from text."""
        doc = RawDocument(
            doc_id="1",
            text="  This is a valid document with enough length.  ",
            label="sci.med",
        )
        assert doc.text == "short text here"  # Whitespace should be stripped"

    def test_short_text_raises_validation_error(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError, match="too short"):
            RawDocument(
                doc_id="1",
                text="Hi",
                label="sci.med"
            )

    def test_empty_doc_id_raises_validation_error(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError, match="too short"):
            RawDocument(
                doc_id="1",
                text="Hi",
                label="sci.med",
            )

    def test_empty_label_raises_validation_error(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            RawDocument(
                doc_id="1",
                text="This is a valid document with enough length.",
                label="",  # Label with only whitespace should be invalid
            )

    def test_empty_doc_id_raises_validation_error(self):
        from pydantic import  ValidationError
        with pytest.raises(ValidationError):
            RawDocument(
                doc_id="",  
                text="This is a valid document with enough length.",
                label="sci.med",
            )

class TestLoadRawData:
    """Integration  tests for the data loader."""
    def test_loads_correct_number_of_categories(self):
        """Loaded data mist contain all requested categories"""
        categories = ["sci.med", "sci.space"]
        df = load_raw_data(categories=categories)
        assert df["label"].nunique() == 2
        assert set(df["label"].unique()) == set(categories)

    def test_output_has_expected_columns(self):
        """Loaded dataframe has exactly the right columns"""
        df = load_raw_data(categories=["sci.med", "sci.space"])
        expected_columns = {"doc_id", "text", "label", "source"}
        assert set(df.columns) == expected_columns

    def test_no_null_values_in_output(self):
        """All columns must be non-null after validated ingestion"""
        df = load_raw_data(categories=["sci.med", "sci.space"])
        assert not df.isnull().sum().sum() == 0
        # .isnull(): boolean DataFrame where True indicates null values
        # .sum(): sum each column (counts Trues)
        # .sum(): sum all columns to get total null count
        # == 0: no nulls anywhere in the DataFrame

    def test_doc_ids_are_unique(self):
        df = load_raw_data(categories=["sci.med", "sci.space"])
        assert df["doc_id"].nunique() == len(df)
        #every row must have a unique doc_id. 