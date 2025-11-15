# import pandas as pd
# import random
# import nltk
# from nltk.corpus import wordnet
# from nltk.tokenize import word_tokenize
# from tqdm import tqdm
# import os
# import logging

# # Setup logging
# os.makedirs("logs", exist_ok=True)
# logging.basicConfig(filename="../logs/data_augmentation.log", level=logging.INFO,
#                     format='%(asctime)s - %(levelname)s - %(message)s')

# # Ensure NLTK resources are available
# nltk.download('punkt_tab')
# nltk.download('wordnet')
# nltk.download('averaged_perceptron_tagger')

# # === Helper Functions ===

# def get_synonyms(word):
#     """Return synonyms for a word using WordNet."""
#     synonyms = set()
#     for syn in wordnet.synsets(word):
#         for lemma in syn.lemmas():
#             synonym = lemma.name().replace("_", " ").lower()
#             if synonym != word:
#                 synonyms.add(synonym)
#     return list(synonyms)

# def synonym_replacement(text, n=1):
#     """Replace up to n words in a sentence with synonyms."""
#     words = word_tokenize(text)
#     new_words = words.copy()
#     random_word_list = list(set(words))
#     random.shuffle(random_word_list)
#     replaced = 0
#     for random_word in random_word_list:
#         synonyms = get_synonyms(random_word)
#         if len(synonyms) >= 1:
#             synonym = random.choice(synonyms)
#             new_words = [synonym if word == random_word else word for word in new_words]
#             replaced += 1
#         if replaced >= n:
#             break
#     return ' '.join(new_words)

# # === Load Dataset ===
# input_path = "../processed/olid_clean.csv"  # your cleaned OLID file
# df = pd.read_csv(input_path)

# # === Clean Texts if in List Format ===
# def clean_list_format(text):
#     try:
#         if isinstance(text, str) and text.startswith('['):
#             val = eval(text)
#             if isinstance(val, list) and len(val) > 0:
#                 return val[0]
#         return text
#     except:
#         return text

# df['text'] = df['text'].apply(clean_list_format)

# # === Check Class Balance ===
# class_counts = df['category'].value_counts()
# logging.info(f"Original Class Counts:\n{class_counts}")

# # === Augment Minority Class ===
# majority_class = class_counts.idxmax()
# minority_class = class_counts.idxmin()
# n_to_generate = class_counts[majority_class] - class_counts[minority_class]

# minority_df = df[df['category'] == minority_class]
# augmented_texts = []
# augmented_ids = []
# augmented_labels = []

# for i in tqdm(range(n_to_generate), desc="Generating synthetic samples"):
#     row = minority_df.sample(1).iloc[0]
#     original_id = row['id']
#     new_text = synonym_replacement(row['text'])
#     new_text = clean_list_format(new_text)
#     augmented_texts.append(new_text)
#     augmented_ids.append(f"aug_{original_id}")
#     augmented_labels.append(minority_class)

# # === Create Augmented DataFrame ===
# aug_df = pd.DataFrame({
#     'ID': augmented_ids,
#     'aug_id': [f"aug_{id}" for id in augmented_ids],  # For clarity, duplicate column name as per requirement
#     'text': augmented_texts,
#     'category': augmented_labels
# })

# # === Combine Original + Augmented Data ===
# df['aug_id'] = ['-' for _ in range(len(df))]  # '-' for original samples
# balanced_df = pd.concat([df, aug_df], ignore_index=True)

# # === Save Final Dataset ===
# os.makedirs("processed", exist_ok=True)
# output_path = "../processed/balanced_cleaned.csv"
# balanced_df.to_csv(output_path, index=False)

# logging.info(f"Balanced dataset saved at {output_path}")
# logging.info(f"Final Class Counts:\n{balanced_df['category'].value_counts()}")

# print("✅ Balanced dataset created successfully!")
# print(f"Saved at: {output_path}")
# print("\nClass Distribution After Balancing:\n", balanced_df['category'].value_counts())






import pandas as pd
import random
import nltk
import re
from nltk.corpus import wordnet, words
from nltk.tokenize import word_tokenize
from tqdm import tqdm
import os
import logging
import html

# Setup
# os.makedirs("logs", exist_ok=True)
logging.basicConfig(filename="../logs/data_augmentation2.log", level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Downloads
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('words')

english_vocab = set(w.lower() for w in words.words())

# === Utility ===
def basic_clean(text):
    """Clean unwanted symbols, HTML encodings, usernames, hashtags."""
    text = html.unescape(text)  # convert &amp; → &
    text = re.sub(r'@[\w_]+', '', text)  # remove @user
    text = re.sub(r'#\w+', '', text)  # remove hashtags
    text = re.sub(r'http\S+', '', text)  # remove URLs
    text = re.sub(r'[^A-Za-z0-9\s]', '', text)  # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()  # normalize spaces
    return text

def get_synonyms(word):
    """Return valid English synonyms using WordNet."""
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            s = lemma.name().replace("_", " ").lower()
            if s != word and s in english_vocab and len(s) > 2:
                synonyms.add(s)
    return list(synonyms)

def synonym_replacement(words, n=1):
    new_words = words.copy()
    random_word_list = list(set(words))
    random.shuffle(random_word_list)
    replaced = 0
    for random_word in random_word_list:
        synonyms = get_synonyms(random_word)
        if synonyms:
            synonym = random.choice(synonyms)
            new_words = [synonym if w == random_word else w for w in new_words]
            replaced += 1
        if replaced >= n:
            break
    return new_words

def random_deletion(words, p=0.1):
    if len(words) == 1:
        return words
    new_words = [w for w in words if random.uniform(0, 1) > p]
    return new_words if new_words else [random.choice(words)]

def random_swap(words, n=1):
    new_words = words.copy()
    for _ in range(n):
        idx1, idx2 = random.sample(range(len(new_words)), 2)
        new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
    return new_words

def eda_augment(text):
    """Apply a random EDA operation."""
    words_list = word_tokenize(text)
    if len(words_list) < 3:
        return text
    choice = random.choice(["sr", "rd", "rs"])
    if choice == "sr":
        new_words = synonym_replacement(words_list, n=1)
    elif choice == "rd":
        new_words = random_deletion(words_list, p=0.1)
    else:
        new_words = random_swap(words_list, n=1)
    return " ".join(new_words)

# === Load Dataset ===
input_path = "../processed/olid_clean.csv"
df = pd.read_csv(input_path)

# Clean any list-format text
def fix_format(text):
    if isinstance(text, str) and text.startswith('['):
        try:
            val = eval(text)
            if isinstance(val, list):
                return val[0]
        except:
            return text
    return text

df['text'] = df['text'].apply(fix_format)
df['text'] = df['text'].apply(basic_clean)

# === Balance Dataset ===
class_counts = df['category'].value_counts()
logging.info(f"Original Class Counts:\n{class_counts}")

majority = class_counts.idxmax()
minority = class_counts.idxmin()
n_to_generate = class_counts[majority] - class_counts[minority]

minority_df = df[df['category'] == minority]

aug_texts, aug_ids, aug_labels = [], [], []

for i in tqdm(range(n_to_generate), desc="Generating EDA samples"):
    row = minority_df.sample(1).iloc[0]
    new_text = eda_augment(row['text'])
    new_text = basic_clean(new_text)
    aug_texts.append(new_text)
    aug_ids.append(f"aug_{row['id']}")
    aug_labels.append(minority)

aug_df = pd.DataFrame({
    'id': aug_ids,
    'aug_id': aug_ids,
    'text': aug_texts,
    'category': aug_labels
})

df['aug_id'] = ['-' for _ in range(len(df))]
balanced_df = pd.concat([df, aug_df], ignore_index=True)

# === Save ===
os.makedirs("processed", exist_ok=True)
output_path = "../processed/balanced_eda_cleaned.csv"
balanced_df.to_csv(output_path, index=False)

logging.info(f"Balanced dataset saved at {output_path}")
logging.info(f"Final Class Counts:\n{balanced_df['category'].value_counts()}")

print("✅ EDA-based balanced dataset created successfully!")
print(balanced_df['category'].value_counts())
