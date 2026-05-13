# pipeline.py — master orchestrator for the AI Feedback Classifier

import logging
import sys
import os
import time
from datetime import datetime
from config import OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, "pipeline.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def run_step(name: str, func, *args, **kwargs):
    logger.info(f"\n{'=' * 60}\nSTEP: {name}\n{'=' * 60}")
    start = time.time()
    try:
        result = func(*args, **kwargs)
        logger.info(f"✓ {name} completed in {time.time() - start:.2f}s")
        return result
    except Exception as e:
        logger.error(f"✗ {name} failed: {e}")
        raise


def main():
    logger.info(f"\n{'#' * 60}\n  AI CUSTOMER FEEDBACK CLASSIFIER\n  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'#' * 60}")
    start_total = time.time()

    from data_loader import load_data, validate_schema, clean_data
    from classifier import run_all
    from report_generator import save_classified_output, generate_report

    # Step 1 — Load & validate
    df = run_step("Data Loading", load_data)
    run_step("Schema Validation", validate_schema, df)
    df = run_step("Data Cleaning", clean_data, df)

    # Step 2 — Classify
    df = run_step("AI Classification (Sentiment + Urgency + Category)", run_all, df)

    # Step 3 — Output
    run_step("Save Classified Output", save_classified_output, df)
    run_step("Generate Summary Report", generate_report, df)

    logger.info(
        f"\n{'#' * 60}\n"
        f"  PIPELINE COMPLETE\n"
        f"  Total time     : {time.time() - start_total:.2f}s\n"
        f"  Reviews processed: {len(df):,}\n"
        f"  Outputs saved to : outputs/\n"
        f"{'#' * 60}\n"
    )


if __name__ == "__main__":
    main()
