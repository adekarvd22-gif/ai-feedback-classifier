# config.py — paths, model names, and classification settings

import os

# --- Paths ---
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")

DATA_PATH           = os.path.join(DATA_DIR,   "customer_reviews.csv")
OUTPUT_PATH         = os.path.join(OUTPUT_DIR, "classified_feedback.csv")
REPORT_PATH         = os.path.join(OUTPUT_DIR, "summary_report.txt")

# --- HuggingFace Models ---
SENTIMENT_MODEL  = "distilbert-base-uncased-finetuned-sst-2-english"
ZERO_SHOT_MODEL  = "facebook/bart-large-mnli"

# --- Classification Labels ---
URGENCY_LABELS = ["urgent", "moderate", "low priority"]

CATEGORY_LABELS = [
    "product quality",
    "customer service",
    "pricing and value",
    "delivery and shipping",
    "user experience",
    "technical issue",
]

# --- Processing ---
BATCH_SIZE       = 16
MAX_TEXT_LENGTH  = 512
