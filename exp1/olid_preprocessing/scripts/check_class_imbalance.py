import pandas as pd
import os
from datetime import datetime
# import matplotlib.pyplot as plt

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PROCESSED_CSV = os.path.join(BASE_DIR, "processed", "olid_clean.csv")
LOGS_PATH = os.path.join(BASE_DIR, "logs")
os.makedirs(LOGS_PATH, exist_ok=True)

# --- Load dataset ---
df = pd.read_csv(PROCESSED_CSV)

# --- Count classes ---
class_counts = df['category'].value_counts()
print("Class distribution:\n", class_counts)
print("\nPercentage distribution:")
print((class_counts / len(df) * 100).round(2))

# --- Save log ---
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(LOGS_PATH, f"class_distribution_{timestamp}.txt")

with open(log_file, "w") as f:
    f.write("OLID Class Distribution Log\n")
    f.write("="*50 + "\n")
    f.write(f"Total rows: {len(df)}\n")
    f.write("Class counts:\n")
    f.write(class_counts.to_string() + "\n")
    f.write("\nPercentage distribution:\n")
    f.write(((class_counts / len(df) * 100).round(2)).to_string() + "\n")

print(f"\nLog saved to: {log_file}")

# --- Optional: Plot bar chart ---
# plt.figure(figsize=(5,4))
# class_counts.plot(kind='bar', color=['skyblue', 'salmon'])
# plt.title("OLID Class Distribution")
# plt.xlabel("Category")
# plt.ylabel("Count")
# plt.tight_layout()
# plt.savefig(os.path.join(LOGS_PATH, f"class_distribution_{timestamp}.png"))
# plt.show()
