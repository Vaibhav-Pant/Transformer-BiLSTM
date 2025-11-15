"""
Bi-LSTM implementation using TensorFlow/Keras
Simpler and more straightforward than PyTorch implementation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime
import pickle
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_recall_fscore_support,
                             roc_curve, auc, roc_auc_score)


class MetricsCallback(callbacks.Callback):
    """Custom callback to compute precision, recall, F1 at end of each epoch"""
    def __init__(self, validation_data):
        super().__init__()
        self.validation_data = validation_data
        self.val_f1_scores = []
        self.val_precisions = []
        self.val_recalls = []
    
    def on_epoch_end(self, epoch, logs=None):
        X_val, y_val = self.validation_data
        y_pred_probs = self.model.predict(X_val, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, y_pred, average='weighted', zero_division=0
        )
        
        self.val_f1_scores.append(f1)
        self.val_precisions.append(precision)
        self.val_recalls.append(recall)
        
        logs['val_precision'] = precision
        logs['val_recall'] = recall
        logs['val_f1'] = f1
        
        print(f'\nEpoch {epoch + 1} - Val Precision: {precision:.4f}, Val Recall: {recall:.4f}, Val F1: {f1:.4f}')


# Set random seeds
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_glove_embeddings(glove_path, word_index, embedding_dim=300, max_words=50000):
    """Load GloVe embeddings and create embedding matrix"""
    print("\n📚 Loading GloVe embeddings...")
    
    if not os.path.exists(glove_path):
        print(f"⚠️  GloVe file not found: {glove_path}")
        print("   Using random initialization")
        return None
    
    # Load GloVe
    embeddings_index = {}
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            try:
                coefs = np.asarray(values[1:], dtype='float32')
                embeddings_index[word] = coefs
            except:
                continue
    
    print(f"   Found {len(embeddings_index)} word vectors")
    
    # Create embedding matrix
    vocab_size = min(max_words, len(word_index)) + 1
    embedding_matrix = np.zeros((vocab_size, embedding_dim))
    
    found = 0
    for word, i in word_index.items():
        if i >= vocab_size:
            continue
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector
            found += 1
    
    print(f"   Mapped {found}/{vocab_size} words ({100*found/vocab_size:.1f}%)")
    
    return embedding_matrix


def build_bilstm_model(vocab_size, embedding_dim=300, max_length=128,
                       lstm_units=256, dropout=0.5, embedding_matrix=None):
    """
    Build Bi-LSTM model using Keras
    
    Args:
        vocab_size: Size of vocabulary
        embedding_dim: Dimension of word embeddings
        max_length: Maximum sequence length
        lstm_units: Number of LSTM units
        dropout: Dropout rate
        embedding_matrix: Pretrained embeddings (optional)
    """
    
    model = models.Sequential([
        # Embedding layer
        layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_length,
            weights=[embedding_matrix] if embedding_matrix is not None else None,
            trainable=True,
            name='embedding'
        ),
        
        # First Bi-LSTM layer
        layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, dropout=dropout),
            name='bilstm_1'
        ),
        
        # Second Bi-LSTM layer
        layers.Bidirectional(
            layers.LSTM(lstm_units, dropout=dropout),
            name='bilstm_2'
        ),
        
        # Dropout
        layers.Dropout(dropout, name='dropout'),
        
        # Output layer
        layers.Dense(2, activation='softmax', name='output')
    ])  
    
    return model


def plot_training_history(history_dict, save_dir):
    """Plot training history"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Bi-LSTM Training History (TensorFlow)', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history_dict['loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history_dict['loss'], 'b-o', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history_dict['val_loss'], 'r-s', label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontweight='bold')
    axes[0, 0].set_ylabel('Loss', fontweight='bold')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history_dict['accuracy'], 'b-o', label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history_dict['val_accuracy'], 'r-s', label='Val Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontweight='bold')
    axes[0, 1].set_ylabel('Accuracy', fontweight='bold')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision
    if 'precision' in history_dict and 'val_precision' in history_dict:
        axes[0, 2].plot(epochs, history_dict['precision'], 'b-o', label='Train Precision', linewidth=2)
        axes[0, 2].plot(epochs, history_dict['val_precision'], 'r-s', label='Val Precision', linewidth=2)
        axes[0, 2].set_xlabel('Epoch', fontweight='bold')
        axes[0, 2].set_ylabel('Precision', fontweight='bold')
        axes[0, 2].set_title('Validation Precision')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    else:
        axes[0, 2].text(0.5, 0.5, 'Precision metrics\nnot available', 
                       ha='center', va='center', transform=axes[0, 2].transAxes)
        axes[0, 2].set_title('Precision')
    
    # Recall
    if 'recall' in history_dict and 'val_recall' in history_dict:
        axes[1, 0].plot(epochs, history_dict['recall'], 'b-o', label='Train Recall', linewidth=2)
        axes[1, 0].plot(epochs, history_dict['val_recall'], 'r-s', label='Val Recall', linewidth=2)
        axes[1, 0].set_xlabel('Epoch', fontweight='bold')
        axes[1, 0].set_ylabel('Recall', fontweight='bold')
        axes[1, 0].set_title('Validation Recall')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Recall metrics\nnot available', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Recall')
    
    # F1 Score (calculated from precision and recall)
    if 'val_precision' in history_dict and 'val_recall' in history_dict:
        val_f1 = [2 * (p * r) / (p + r + 1e-7) 
                  for p, r in zip(history_dict['val_precision'], history_dict['val_recall'])]
        axes[1, 1].plot(epochs, val_f1, 'g-s', label='Val F1', linewidth=2, marker='o', markersize=8)
        axes[1, 1].set_xlabel('Epoch', fontweight='bold')
        axes[1, 1].set_ylabel('F1 Score', fontweight='bold')
        axes[1, 1].set_title('Validation F1 Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    # Summary
    axes[1, 2].axis('off')
    best_epoch = np.argmin(history_dict['val_loss']) + 1
    summary = f"""
    Best Performance:
    
    Epoch: {best_epoch}
    Val Loss: {min(history_dict['val_loss']):.4f}
    Val Acc: {max(history_dict['val_accuracy']):.4f}
    
    Final Epoch:
    Train Loss: {history_dict['loss'][-1]:.4f}
    Val Loss: {history_dict['val_loss'][-1]:.4f}
    Train Acc: {history_dict['accuracy'][-1]:.4f}
    Val Acc: {history_dict['val_accuracy'][-1]:.4f}
    """
    axes[1, 2].text(0.1, 0.5, summary, fontsize=11, verticalalignment='center',
                     family='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    print("✓ Training history saved")
    plt.close()


def plot_confusion_matrix(cm, save_dir, class_names=['Non-Offensive', 'Offensive']):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, annot_kws={'size': 14})
    
    plt.title('Confusion Matrix - Bi-LSTM (TensorFlow)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    
    total = np.sum(cm)
    accuracy = np.trace(cm) / total
    plt.text(1, -0.3, f'Overall Accuracy: {accuracy:.4f}', 
             ha='center', fontsize=12, fontweight='bold',
             transform=plt.gca().transAxes)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    print("✓ Confusion matrix saved")
    plt.close()


def plot_roc_curve(y_true, y_probs, save_dir):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curve - Bi-LSTM (TensorFlow)', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    print("✓ ROC curve saved")
    plt.close()
    
    return roc_auc


def train_model(data_path, save_dir='bilstm_results_tf', 
                max_length=128, epochs=4, batch_size=32, 
                learning_rate=2e-5, max_words=50000, glove_path=None):
    """
    Train Bi-LSTM model using TensorFlow/Keras
    
    Args:
        data_path: Path to CSV file
        save_dir: Directory to save results
        max_length: Maximum sequence length
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        max_words: Maximum vocabulary size
        glove_path: Path to GloVe embeddings (optional)
    """
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    print("="*70)
    print("Bi-LSTM Training (TensorFlow/Keras)")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Load data
    print("\n📂 Loading data...")
    df = pd.read_csv(data_path)
    print(f"Total samples: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Prepare texts
    texts = df['text'].astype(str).tolist()
    
    # Map labels
    label_map = {
        'NOT': 0, 'OFF': 1,
        'non-offensive': 0, 'offensive': 1,
        'NON-OFFENSIVE': 0, 'OFFENSIVE': 1
    }
    
    unique_categories = df['category'].unique()
    print(f"Categories found: {unique_categories}")
    
    labels = df['category'].map(label_map)
    
    if labels.isna().any():
        unmapped = df[labels.isna()]['category'].unique()
        raise ValueError(f"Unknown labels: {unmapped}. Expected: {list(label_map.keys())}")
    
    labels = labels.values
    
    # Check class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\nClass Distribution:")
    if len(unique) == 1:
        raise ValueError("Dataset must contain both classes!")
    print(f"  Non-Offensive (0): {counts[0]} ({100*counts[0]/len(labels):.1f}%)")
    print(f"  Offensive (1): {counts[1]} ({100*counts[1]/len(labels):.1f}%)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    
    print(f"\n📊 Data Split:")
    print(f"  Training: {len(X_train)}")
    print(f"  Test: {len(X_test)}")
    
    # Tokenization
    print("\n🔤 Tokenizing text...")
    tokenizer = Tokenizer(num_words=max_words, oov_token='<UNK>')
    tokenizer.fit_on_texts(X_train)
    
    vocab_size = min(max_words, len(tokenizer.word_index)) + 1
    print(f"  Vocabulary size: {vocab_size}")
    
    # Convert to sequences
    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    
    # Pad sequences
    X_train_pad = pad_sequences(X_train_seq, maxlen=max_length, padding='post', truncating='post')
    X_test_pad = pad_sequences(X_test_seq, maxlen=max_length, padding='post', truncating='post')
    
    print(f"  Sequence shape: {X_train_pad.shape}")
    
    # Save tokenizer
    with open(os.path.join(save_dir, 'tokenizer.pkl'), 'wb') as f:
        pickle.dump(tokenizer, f)
    
    # Load GloVe embeddings
    embedding_matrix = None
    if glove_path:
        embedding_matrix = load_glove_embeddings(glove_path, tokenizer.word_index, 
                                                 embedding_dim=300, max_words=max_words)
    
    # Build model
    print("\n🏗️  Building model...")
    model = build_bilstm_model(
        vocab_size=vocab_size,
        embedding_dim=300,
        max_length=max_length,
        lstm_units=256,
        dropout=0.5,
        embedding_matrix=embedding_matrix
    )
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Model summary
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    
    # Callbacks
    metrics_callback = MetricsCallback(validation_data=(X_test_pad, y_test))
    
    checkpoint = callbacks.ModelCheckpoint(
        os.path.join(save_dir, 'best_model.h5'),
        monitor='val_loss',
        save_best_only=True,
        mode='min',
        verbose=1
    )
    
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
    
    # Check GPU
    print(f"\n💻 Device: {'GPU' if len(tf.config.list_physical_devices('GPU')) > 0 else 'CPU'}")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"   GPU: {gpus[0].name}")
    
    # Train model
    print(f"\n🚀 Starting training for {epochs} epochs...")
    print("="*70)
    
    history = model.fit(
        X_train_pad, y_train,
        validation_data=(X_test_pad, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[metrics_callback, checkpoint, early_stop],
        verbose=1
    )
    
    # Add computed metrics to history
    history.history['val_precision'] = metrics_callback.val_precisions
    history.history['val_recall'] = metrics_callback.val_recalls
    history.history['val_f1'] = metrics_callback.val_f1_scores
    
    # Add placeholder train metrics (approximations from validation)
    history.history['precision'] = [0.0] * len(history.history['loss'])
    history.history['recall'] = [0.0] * len(history.history['loss'])
    
    print("\n✅ Training completed!")
    
    # Load best model
    model = keras.models.load_model(os.path.join(save_dir, 'best_model.h5'))
    
    # Final evaluation
    print("\n📊 Final Test Evaluation...")
    y_pred_probs = model.predict(X_test_pad, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Calculate metrics
    test_acc = accuracy_score(y_test, y_pred)
    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )
    test_auc = roc_auc_score(y_test, y_pred_probs[:, 1])
    cm = confusion_matrix(y_test, y_pred)
    
    # Print results
    print("\n" + "="*70)
    print("FINAL TEST RESULTS")
    print("="*70)
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall:    {test_recall:.4f}")
    print(f"F1 Score:  {test_f1:.4f}")
    print(f"ROC AUC:   {test_auc:.4f}")
    print("="*70)
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=['Non-Offensive', 'Offensive'],
                                digits=4))
    
    # Generate plots
    print("\n📊 Generating visualizations...")
    plot_training_history(history.history, save_dir)
    plot_confusion_matrix(cm, save_dir)
    plot_roc_curve(y_test, y_pred_probs[:, 1], save_dir)
    
    # Save results
    results = {
        'test_accuracy': float(test_acc),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'test_f1': float(test_f1),
        'test_auc': float(test_auc),
        'confusion_matrix': cm.tolist(),
        'history': {k: [float(v) for v in vals] for k, vals in history.history.items()},
        'hyperparameters': {
            'max_length': max_length,
            'embedding_dim': 300,
            'lstm_units': 256,
            'dropout': 0.5,
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'vocab_size': vocab_size,
            'max_words': max_words,
            'seed': SEED
        },
        'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Save as JSON
    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save as text
    with open(os.path.join(save_dir, 'results.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("Bi-LSTM Model (TensorFlow) - Results\n")
        f.write("="*70 + "\n\n")
        f.write(f"Training Time: {results['training_time']}\n")
        f.write(f"Dataset: {data_path}\n\n")
        
        f.write("FINAL TEST RESULTS:\n")
        f.write("-"*70 + "\n")
        f.write(f"Accuracy:  {test_acc:.4f}\n")
        f.write(f"Precision: {test_precision:.4f}\n")
        f.write(f"Recall:    {test_recall:.4f}\n")
        f.write(f"F1 Score:  {test_f1:.4f}\n")
        f.write(f"ROC AUC:   {test_auc:.4f}\n\n")
        
        f.write("HYPERPARAMETERS:\n")
        f.write("-"*70 + "\n")
        for key, value in results['hyperparameters'].items():
            f.write(f"{key:20s}: {value}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write("="*70 + "\n")
        f.write(classification_report(y_test, y_pred, 
                                     target_names=['Non-Offensive', 'Offensive'],
                                     digits=4))
        
        f.write("\n" + "="*70 + "\n")
        f.write("CONFUSION MATRIX:\n")
        f.write("="*70 + "\n")
        f.write(f"                  Predicted\n")
        f.write(f"                  Non-OFF  Offensive\n")
        f.write(f"Actual Non-OFF    {cm[0][0]:6d}   {cm[0][1]:6d}\n")
        f.write(f"       Offensive  {cm[1][0]:6d}   {cm[1][1]:6d}\n")
    
    print(f"\n✓ All results saved to {save_dir}/")
    print(f"\n📁 Generated Files:")
    print(f"   • best_model.h5 - Trained model")
    print(f"   • tokenizer.pkl - Tokenizer")
    print(f"   • results.json - Results (JSON)")
    print(f"   • results.txt - Results (Text)")
    print(f"   • training_history.png")
    print(f"   • confusion_matrix.png")
    print(f"   • roc_curve.png")
    
    print("\n✅ Training completed successfully!")
    
    return model, results


if __name__ == "__main__":
    # Example usage
    model, results = train_model(
        data_path='../../../hateXplain_preprocessing/processed/hatexplain_cleaned.csv',  # Update this
        save_dir='bilstm_results_tf',
        max_length=128,
        epochs=10,
        batch_size=32,
        learning_rate=2e-5,
        glove_path="../../../../exp1/model_training/bilstm/glove.6B.300d.txt"  # Optional: 'glove.6B.300d.txt'
    )