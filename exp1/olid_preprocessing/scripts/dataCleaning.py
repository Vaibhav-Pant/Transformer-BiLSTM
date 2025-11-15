import os
import pandas as pd
import re
import logging
from datetime import datetime

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
RAW_PATH = os.path.join(BASE_DIR, "raw", "olid-training-v1.0.tsv")
PROCESSED_PATH = os.path.join(BASE_DIR, "processed", "olid_clean.csv")
LOGS_PATH = os.path.join(BASE_DIR, "logs")

os.makedirs(LOGS_PATH, exist_ok=True)

# --- Logging setup ---
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(LOGS_PATH, f"preprocessing_{timestamp}.log")

logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.info("Preprocessing started for OLID dataset.")

try:
    # --- Load data ---
    df = pd.read_csv(RAW_PATH, sep='\t', encoding='utf-8')
    logging.info(f"Loaded dataset with shape {df.shape} from {RAW_PATH}")

    # --- Keep relevant columns ---
    if 'subtask_a' not in df.columns:
        raise ValueError("Column 'subtask_a' not found in TSV file.")
    
    df = df[['id', 'tweet', 'subtask_a']]

    # --- Rename columns ---
    df.rename(columns={'tweet': 'text', 'subtask_a': 'category'}, inplace=True)

    # --- Map labels ---
    label_map = {
        'NOT': 'not_offensive',
        'OFF': 'offensive'
    }
    df['category'] = df['category'].map(label_map)

    # --- Clean text ---
    def clean_text(text):
        text = re.sub(r'@\w+', '', text)          # remove mentions
        text = re.sub(r'http\S+', '', text)       # remove URLs
        text = re.sub(r'[^A-Za-z\s]', '', text)   # remove special chars/numbers
        text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
        return text.lower()

    df['text'] = df['text'].apply(clean_text)
    logging.info("Text cleaning completed.")

    # --- Drop missing ---
    df.dropna(subset=['text', 'category'], inplace=True)
    logging.info(f"Final cleaned dataset shape: {df.shape}")

    # --- Save processed CSV ---
    df.to_csv(PROCESSED_PATH, index=False)
    logging.info(f"Saved processed dataset to {PROCESSED_PATH}")

    print("✅ Preprocessing completed successfully.")
    print(f"Cleaned CSV saved at: {PROCESSED_PATH}")
    print(f"Logs saved at: {log_file}")

except Exception as e:
    logging.error(f"Error during preprocessing: {e}", exc_info=True)
    print(f"❌ Error: {e}")
