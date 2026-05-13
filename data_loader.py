# data_loader.py — load and validate customer review data

import pandas as pd
import logging
import os
from config import DATA_PATH

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"review_id", "customer_name", "review_text", "rating", "date"}


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded {len(df):,} reviews from {DATA_PATH}")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_text = df["review_text"].isnull().sum()
    if null_text > 0:
        logger.warning(f"{null_text} reviews have missing text — they will be skipped")

    logger.info(f"Schema valid | {len(df):,} rows | Rating range: {df['rating'].min()}–{df['rating'].max()}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["review_text"]).copy()
    df["review_text"] = df["review_text"].str.strip()
    df = df[df["review_text"].str.len() > 5]
    df = df.reset_index(drop=True)
    logger.info(f"{len(df):,} reviews ready for classification after cleaning")
    return df
