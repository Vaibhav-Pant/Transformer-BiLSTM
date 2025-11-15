import os
import json
import pandas as pd
from collections import Counter
from datetime import datetime

# ==========================
# CONFIG
# ==========================
RAW_PATH = "../raw/HateXplain.json"
PROCESSED_PATH = "../processed/hatexplain_binary.csv"
LOG_PATH = "../logs/preprocess_hatexplain.log"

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
# LOAD DATA
# ==========================
def load_json(path):
    log_message(f"Loading JSON dataset from: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    log_message(f"Loaded {len(data)} entries.")
    return data

# ==========================
# MAJORITY LABEL FUNCTION
# ==========================
def get_majority_label(annotators):
    """
    Given list of annotator dicts:
    e.g. [{"label": "offensive"}, {"label": "normal"}, {"label": "offensive"}]
    returns: "offensive"
    """
    labels = [ann["label"].lower() for ann in annotators if "label" in ann]
    if not labels:
        return None
    majority = Counter(labels).most_common(1)[0][0]
    return majority

# ==========================
# CONVERT TO CSV
# ==========================
def process_hatexplain(raw_json):
    texts, labels = [], []

    for pid, content in raw_json.items():
        text = " ".join(content.get("post_tokens", []))
        majority_label = get_majority_label(content.get("annotators", []))

        if not majority_label or not text.strip():
            continue

        # Map to binary
        if majority_label in ["offensive", "hatespeech"]:
            final_label = "offensive"
        elif majority_label == "normal":
            final_label = "non-offensive"
        else:
            continue  # skip unrecognized labels

        texts.append(text)
        labels.append(final_label)

    df = pd.DataFrame({"text": texts, "category": labels})
    log_message(f"✅ Processed dataset shape: {df.shape}")

    # Count imbalance
    counts = df["category"].value_counts()
    log_message(f"Class distribution:\n{counts}")

    return df

# ==========================
# MAIN EXECUTION
# ==========================
def main():
    os.makedirs("../processed", exist_ok=True)
    data = load_json(RAW_PATH)
    df = process_hatexplain(data)

    df.to_csv(PROCESSED_PATH, index=False, encoding="utf-8")
    log_message(f"💾 Saved processed binary CSV to: {PROCESSED_PATH}")
    log_message("----- Preprocessing completed successfully -----\n")

if __name__ == "__main__":
    main()
