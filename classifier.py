# classifier.py — sentiment, urgency, and category classification using HuggingFace transformers

import pandas as pd
import logging
from transformers import pipeline
from config import (
    SENTIMENT_MODEL, ZERO_SHOT_MODEL,
    URGENCY_LABELS, CATEGORY_LABELS,
    BATCH_SIZE, MAX_TEXT_LENGTH
)

logger = logging.getLogger(__name__)


def _truncate(texts: list[str], max_len: int = MAX_TEXT_LENGTH) -> list[str]:
    return [t[:max_len] for t in texts]


def classify_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Label each review POSITIVE / NEGATIVE with a confidence score."""
    logger.info("Loading sentiment model...")
    sentiment_pipe = pipeline(
        "text-classification",
        model=SENTIMENT_MODEL,
        truncation=True,
        max_length=MAX_TEXT_LENGTH,
        batch_size=BATCH_SIZE,
    )

    texts = _truncate(df["review_text"].tolist())
    logger.info(f"Running sentiment classification on {len(texts):,} reviews...")
    results = sentiment_pipe(texts)

    df["sentiment"]            = [r["label"] for r in results]
    df["sentiment_confidence"] = [round(r["score"], 4) for r in results]
    logger.info("Sentiment classification complete")
    return df


def classify_urgency(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-shot classify each review as urgent / moderate / low priority."""
    logger.info("Loading zero-shot model for urgency classification...")
    zs_pipe = pipeline(
        "zero-shot-classification",
        model=ZERO_SHOT_MODEL,
        batch_size=max(1, BATCH_SIZE // 4),  # zero-shot is heavier
    )

    texts = _truncate(df["review_text"].tolist())
    logger.info(f"Running urgency classification on {len(texts):,} reviews...")
    results = zs_pipe(texts, candidate_labels=URGENCY_LABELS)

    df["urgency"] = [r["labels"][0] for r in results]
    logger.info("Urgency classification complete")
    return df


def classify_category(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-shot classify each review into a business category."""
    logger.info("Running category classification...")
    zs_pipe = pipeline(
        "zero-shot-classification",
        model=ZERO_SHOT_MODEL,
        batch_size=max(1, BATCH_SIZE // 4),
    )

    texts = _truncate(df["review_text"].tolist())
    results = zs_pipe(texts, candidate_labels=CATEGORY_LABELS)

    df["category"]            = [r["labels"][0] for r in results]
    df["category_confidence"] = [round(r["scores"][0], 4) for r in results]
    logger.info("Category classification complete")
    return df


def run_all(df: pd.DataFrame) -> pd.DataFrame:
    """Run sentiment → urgency → category in sequence."""
    df = classify_sentiment(df)
    df = classify_urgency(df)
    df = classify_category(df)
    return df
