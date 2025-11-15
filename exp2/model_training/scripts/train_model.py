import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ===============================
# GPU CHECK
# ===============================
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
else:
    print("⚠️ GPU not detected. Training will run on CPU.")






# ===============================
# CONFIGURATION
# ===============================
EXP_NAME = "exp2"
BASE_DIR = "../../../../Experiments"


# MODEL = "roberta_model"
# MODEL = "bert_model"
MODEL = "hate_bert"

EXP_DIR = os.path.join(BASE_DIR, EXP_NAME, "model_training", MODEL, "results")
LOG_DIR = os.path.join(BASE_DIR, EXP_NAME, "model_training", MODEL, "logs")
MODEL_DIR = os.path.join(BASE_DIR, EXP_NAME, "model_training", MODEL, "models")

os.makedirs(EXP_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# DATA_PATH = os.path.join(BASE_DIR, EXP_NAME, "olid_preprocessing", "processed", "balanced_eda_cleaned.csv")
DATA_PATH = "../../hateXplain_preprocessing/processed/hatexplain_binary.csv"


# -------------------------
        # Roberta model
# -------------------------
# MODEL_NAME = "roberta-base"  # or "bert-base-uncased"

# -------------------------
        # bert model
# -------------------------
# MODEL_NAME = "bert-base-uncased"  # or "bert-base-uncased"

# -------------------------
        # Hate- bert model
# -------------------------
MODEL_NAME = "GroNLP/hateBERT"  # or "bert-base-uncased"


MAX_LEN = 128
EPOCHS = 4
# BATCH_SIZE = 16
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
SEED = 42

# ===============================
# SEED FIX FOR REPRODUCIBILITY
# ===============================
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ===============================
# LOAD DATASET
# ===============================
print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)

df = df[["text", "category"]]
df["label"] = df["category"].astype("category").cat.codes

train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# ===============================
# TOKENIZATION
# ===============================
print("🔠 Tokenizing text...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=MAX_LEN)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset = train_dataset.rename_column("label", "labels")
test_dataset = test_dataset.rename_column("label", "labels")

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# ===============================
# MODEL INITIALIZATION
# ===============================
num_labels = len(df["category"].unique())
print(f"🧠 Loading model: {MODEL_NAME} with {num_labels} labels")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

# Move model to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("Model device:", next(model.parameters()).device)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("✅ Model is on device:", next(model.parameters()).device)


# ===============================
# METRICS
# ===============================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
        "precision": precision_score(labels, preds, average="weighted"),
        "recall": recall_score(labels, preds, average="weighted"),
    }


# ===============================
# TRAINING CONFIG
# ===============================
training_args = TrainingArguments(
    output_dir=MODEL_DIR,
    logging_dir=LOG_DIR,
    logging_strategy="epoch",   
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to=["none"],
    logging_first_step=True,
    fp16=True  
)



# ===============================
# TRAINER
# ===============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# ===============================
# RESUME CHECKPOINT
# ===============================
last_checkpoint = None
if os.path.isdir(MODEL_DIR):
    checkpoints = [os.path.join(MODEL_DIR, d) for d in os.listdir(MODEL_DIR) if d.startswith("checkpoint-")]
    if checkpoints:
        last_checkpoint = max(checkpoints, key=os.path.getctime)
        print(f"🔁 Found checkpoint: {last_checkpoint}")
    else:
        print("🆕 No previous checkpoint found.")
else:
    print("🆕 Starting from scratch.")

# ===============================
# TRAINING
# ===============================
print("🚀 Starting training...")
trainer.train(resume_from_checkpoint=last_checkpoint)

# ===============================
# EVALUATION
# ===============================
print("📊 Evaluating model...")
results = trainer.evaluate()
print("✅ Final Results:", results)


# ===============================
# SAVE MODEL & TOKENIZER
# ===============================
final_model_dir = os.path.join(MODEL_DIR, "final")
trainer.save_model(final_model_dir)
tokenizer.save_pretrained(final_model_dir)

# ===============================
# SAVE RESULTS CSV
# ===============================
results_path = os.path.join(EXP_DIR, "results.csv")
pd.DataFrame([results]).to_csv(results_path, index=False)

# ===============================
# PLOT TRAINING GRAPHS
# ===============================
log_history = trainer.state.log_history

# Training Loss
loss_epochs, loss_train = [], []
for entry in log_history:
    if 'epoch' in entry and 'loss' in entry:
        loss_epochs.append(entry['epoch'])
        loss_train.append(entry['loss'])

if loss_epochs and loss_train:
    plt.figure()
    plt.plot(loss_epochs, loss_train, label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.savefig(os.path.join(EXP_DIR, "training_loss_curve.png"))

# Evaluation Accuracy
eval_epochs, eval_acc = [], []
for entry in log_history:
    if 'epoch' in entry and 'eval_accuracy' in entry:
        eval_epochs.append(entry['epoch'])
        eval_acc.append(entry['eval_accuracy'])

if eval_epochs and eval_acc:
    plt.figure()
    plt.plot(eval_epochs, eval_acc, label='Evaluation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Evaluation Accuracy Curve')
    plt.legend()
    plt.savefig(os.path.join(EXP_DIR, "evaluation_accuracy_curve.png"))

# Confusion Matrix
preds_output = trainer.predict(test_dataset)
pred_labels = np.argmax(preds_output.predictions, axis=1)
true_labels = preds_output.label_ids
cm = confusion_matrix(true_labels, pred_labels)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=df["category"].unique(),
            yticklabels=df["category"].unique())
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(EXP_DIR, "confusion_matrix.png"))

print(f"💾 Model saved at: {final_model_dir}")
print(f"📈 Results and plots saved at: {EXP_DIR}")