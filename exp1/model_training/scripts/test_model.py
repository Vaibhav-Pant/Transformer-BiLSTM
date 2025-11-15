import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import pandas as pd

# ===============================
# CONFIG
# ===============================
MODEL_DIR = '../models/final'  # path where final model is saved
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# LOAD MODEL & TOKENIZER
# ===============================
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()  # Set model to evaluation mode

# ===============================
# DEFINE LABELS
# ===============================
# You can load your label encoder if saved, else hardcode for OLID
label_map = {0: "not_offensive", 1: "offensive"}  # adjust if more classes

# ===============================
# PREDICTION FUNCTION
# ===============================
def predict_texts(text_list):
    inputs = tokenizer(text_list, padding=True, truncation=True, max_length=128, return_tensors="pt")
    inputs = {k:v.to(device) for k,v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1).cpu().numpy()
    
    results = [label_map[pred] for pred in predictions]
    return results

# ===============================
# EXAMPLE USAGE
# ===============================
custom_texts = [
    "just by being able to tweet this insufferable bullshit proves trump a nazi you vagina",
    "you have got a gorgeous figure what an unfunny twat",
    "i should kill that mosquito, it sucks my blood",
    "Your logic is as solid as wet paper.",
    "I hope you fail miserably.",
    "I hope you have a terrible day, you absolute genius.",
    "Wow, that was really dumb, but I love your enthusiasm!",
    "Go enjoy your life while everyone else suffers.",
    "I should punch this pillow, it annoys me so much.",
    "You’re so annoying, but at least you try.",
    "Just kill my WiFi, why don’t you?",
    "Your ideas are as useful as a chocolate teapot.",
    "I hope you get eaten by a bear, jk!",
    "You look amazing, but your humor sucks.",
    "Don’t hurt anyone, okay? Unless they deserve it.",
    "I can’t believe someone as smart as you would say that.",
    "You’re a terrible driver, stay off the roads!",
    "This is the worst cake I’ve ever tasted, congrats!",
    "Go ahead, insult me, I’m waiting.",
    "You’re such a pain, but I can’t stop laughing.",
    "That was a stupid thing to do, but I get it.",
    "Hope your cat scratches you, just kidding!",
    "Your logic is laughable, but I respect your effort.",
    "You might want to rethink that, genius.",
    "I’ll report you for this nonsense, but maybe I won’t."
]

predictions = predict_texts(custom_texts)
for text, label in zip(custom_texts, predictions):
    print(f"Text: {text}\nPredicted Label: {label}\n")
