# report_generator.py — generate structured business summary from classified feedback

import pandas as pd
import logging
import os
from datetime import datetime
from config import OUTPUT_PATH, REPORT_PATH, OUTPUT_DIR

logger = logging.getLogger(__name__)


def save_classified_output(df: pd.DataFrame) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Classified feedback saved to {OUTPUT_PATH}")


def generate_report(df: pd.DataFrame) -> None:
    total        = len(df)
    positive     = (df["sentiment"] == "POSITIVE").sum()
    negative     = (df["sentiment"] == "NEGATIVE").sum()
    pos_pct      = round(positive / total * 100, 1)
    neg_pct      = round(negative / total * 100, 1)

    urgent_count = (df["urgency"] == "urgent").sum()
    urgent_pct   = round(urgent_count / total * 100, 1)

    top_categories  = df["category"].value_counts().head(3)
    urgent_negative = df[(df["urgency"] == "urgent") & (df["sentiment"] == "NEGATIVE")]

    lines = [
        "=" * 60,
        "  AI CUSTOMER FEEDBACK CLASSIFIER — SUMMARY REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "OVERVIEW",
        f"  Total reviews analyzed : {total:,}",
        f"  Positive               : {positive:,}  ({pos_pct}%)",
        f"  Negative               : {negative:,}  ({neg_pct}%)",
        f"  Urgent issues flagged  : {urgent_count:,}  ({urgent_pct}%)",
        "",
        "TOP FEEDBACK CATEGORIES",
    ]
    for cat, count in top_categories.items():
        pct = round(count / total * 100, 1)
        lines.append(f"  {cat:<30} {count:>4} reviews  ({pct}%)")

    lines += [
        "",
        "URGENT NEGATIVE REVIEWS (action required)",
        f"  {len(urgent_negative)} reviews flagged as urgent & negative",
        "",
    ]

    if not urgent_negative.empty:
        lines.append("  Sample urgent issues:")
        for _, row in urgent_negative.head(5).iterrows():
            snippet = row["review_text"][:120].replace("\n", " ")
            lines.append(f"  [{row['category']}] {snippet}...")

    lines += ["", "=" * 60]

    report_text = "\n".join(lines)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info(f"Summary report saved to {REPORT_PATH}")
    print("\n" + report_text)
