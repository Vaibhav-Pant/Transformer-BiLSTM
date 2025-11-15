import pandas as pd
import re
import os
from datetime import datetime

# ==========================
# CONFIG
# ==========================
RAW_PATH = "../processed/hatexplain_binary.csv"
CLEAN_PATH = "../processed/hatexplain_cleaned.csv"
LOG_PATH = "../logs/clean_hatexplain.log"

# ==========================
# LOGGING FUNCTION
# ==========================
def log_message(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")
    print(message)

# ==========================
# TEXT CLEANING FUNCTION
# ==========================
def clean_text(text):
    text = str(text).lower()

    # Remove placeholders like <user>, <url>, <number>, etc.
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove punctuation and special characters (except apostrophes)
    text = re.sub(r"[^a-z\s']", " ", text)

    # Remove extra spaces and newlines
    text = re.sub(r"\s+", " ", text).strip()

    return text

# ==========================
# MAIN EXECUTION
# ==========================
def main():
    os.makedirs("../processed", exist_ok=True)
    df = pd.read_csv(RAW_PATH)

    log_message(f"Loaded dataset: {df.shape}")
    df["text"] = df["text"].apply(clean_text)

    # Drop duplicates and empty rows
    df = df.drop_duplicates(subset=["text"]).dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
    log_message(f"✅ Cleaned data saved to: {CLEAN_PATH}")
    log_message(f"Final dataset shape: {df.shape}")
    log_message(f"Label counts:\n{df['category'].value_counts()}")
    log_message("----- Cleaning completed successfully -----\n")

if __name__ == "__main__":
    main()
