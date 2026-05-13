# tests/test_classifier.py

import pandas as pd
import pytest
from data_loader import clean_data, validate_schema


def _sample_df():
    return pd.DataFrame({
        "review_id":    [1, 2, 3],
        "customer_name": ["Alice", "Bob", "Carol"],
        "review_text":  ["Great product!", "  ", "Terrible experience, never again."],
        "rating":       [5, 3, 1],
        "date":         ["2024-01-01", "2024-01-02", "2024-01-03"],
    })


def test_clean_data_removes_blank_reviews():
    df = _sample_df()
    cleaned = clean_data(df)
    assert len(cleaned) == 2
    assert "  " not in cleaned["review_text"].values


def test_validate_schema_passes_on_valid_df():
    df = _sample_df()
    validate_schema(df)  # should not raise


def test_validate_schema_raises_on_missing_column():
    df = _sample_df().drop(columns=["rating"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(df)


def test_clean_data_resets_index():
    df = _sample_df()
    cleaned = clean_data(df)
    assert list(cleaned.index) == list(range(len(cleaned)))
