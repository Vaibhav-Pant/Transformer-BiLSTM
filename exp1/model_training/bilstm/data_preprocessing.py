import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pandas as pd
import numpy as np
import os

# Load your dataset
df = pd.read_csv("../../olid_preprocessing/processed/balanced_eda_cleaned.csv")


# Split train/test (same as transformer)
SEED = 42
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["category"], random_state=SEED)

# Word-level tokenization
MAX_VOCAB_SIZE = 20000
MAX_LEN = 128

tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(train_df["text"])

# Convert text to sequences
X_train_seq = tokenizer.texts_to_sequences(train_df["text"])
X_test_seq = tokenizer.texts_to_sequences(test_df["text"])

# Pad sequences
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding='post', truncating='post')

# Encode labels
# label_encoder = LabelEncoder()
# y_train = label_encoder.fit_transform(train_df["label"])
# y_test = label_encoder.transform(test_df["label"])


label_encoder = LabelEncoder()
train_df["label"] = label_encoder.fit_transform(train_df["category"])
test_df["label"] = label_encoder.transform(test_df["category"])

# Encode labels for BiLSTM training
y_train = train_df["label"].values
y_test = test_df["label"].values



# Convert to tensors
X_train_tensor = torch.tensor(X_train_pad, dtype=torch.long)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test_pad, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# Custom dataset class
class TextDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Create PyTorch datasets
train_dataset = TextDataset(X_train_tensor, y_train_tensor)
test_dataset = TextDataset(X_test_tensor, y_test_tensor)

# DataLoaders
BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Save tokenizer for reuse later
import pickle
# os.makedirs("bilstm", exist_ok=True)  # Create folder if it doesn't exist
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# ✅ Also save label encoder
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("✅ Data preprocessing complete!")
print("Train size:", len(train_loader.dataset))
print("Test size:", len(test_loader.dataset))
print("Vocab size:", len(tokenizer.word_index))
