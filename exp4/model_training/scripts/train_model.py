"""
Ensemble Model: Transformer Embeddings + Bi-LSTM Classifier
Uses pre-trained transformer to extract features, then Bi-LSTM for classification
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_recall_fscore_support,
                             roc_curve, auc, roc_auc_score)

# Set seeds
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
torch.manual_seed(SEED)


class TransformerFeatureExtractor:
    """Extract features from pre-trained transformer models"""
    
    def __init__(self, model_name, max_length=128, device='cuda'):
        """
        Args:
            model_name: Transformer model name (e.g., 'bert-base-uncased', 'roberta-base', 'GroNLP/hateBERT')
            max_length: Maximum sequence length
            device: 'cuda' or 'cpu'
        """
        self.model_name = model_name
        self.max_length = max_length
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        print(f"\n🔧 Loading transformer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        print(f"   Device: {self.device}")
        if self.device == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    def extract_features(self, texts, batch_size=32):
        """
        Extract transformer embeddings from texts
        
        Args:
            texts: List of text strings
            batch_size: Batch size for processing
            
        Returns:
            numpy array of shape (num_samples, max_length, hidden_size)
        """
        print(f"\n📊 Extracting features from {len(texts)} texts...")
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding='max_length',
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # Extract features
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Use last hidden state: (batch_size, seq_length, hidden_size)
                embeddings = outputs.last_hidden_state
                
                # Move back to CPU and convert to numpy
                embeddings = embeddings.cpu().numpy()
                all_embeddings.append(embeddings)
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"   Processed {i + len(batch_texts)}/{len(texts)} texts")
        
        # Concatenate all batches
        all_embeddings = np.concatenate(all_embeddings, axis=0)
        print(f"   Feature shape: {all_embeddings.shape}")
        
        return all_embeddings


def build_bilstm_on_transformer(input_shape, lstm_units=128, dropout=0.5):
    """
    Build Bi-LSTM model that takes transformer embeddings as input
    
    Args:
        input_shape: (sequence_length, embedding_dim) - from transformer
        lstm_units: Number of LSTM units
        dropout: Dropout rate
    """
    
    model = models.Sequential([
        # Input layer - expects transformer embeddings
        layers.Input(shape=input_shape),
        
        # Bi-LSTM layers
        layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, dropout=dropout),
            name='bilstm_1'
        ),
        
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


class MetricsCallback(callbacks.Callback):
    """Custom callback for metrics"""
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
        
        print(f'\nEpoch {epoch + 1} - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')


def plot_training_history(history_dict, save_dir, model_name):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Training History - {model_name} + Bi-LSTM', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history_dict['loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history_dict['loss'], 'b-o', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history_dict['val_loss'], 'r-s', label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontweight='bold')
    axes[0, 0].set_ylabel('Loss', fontweight='bold')
    axes[0, 0].set_title('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history_dict['accuracy'], 'b-o', label='Train Acc', linewidth=2)
    axes[0, 1].plot(epochs, history_dict['val_accuracy'], 'r-s', label='Val Acc', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontweight='bold')
    axes[0, 1].set_ylabel('Accuracy', fontweight='bold')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score
    if 'val_f1' in history_dict:
        axes[1, 0].plot(epochs, history_dict['val_f1'], 'g-s', linewidth=2, marker='o', markersize=8)
        axes[1, 0].set_xlabel('Epoch', fontweight='bold')
        axes[1, 0].set_ylabel('F1 Score', fontweight='bold')
        axes[1, 0].set_title('Validation F1 Score')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Summary
    axes[1, 1].axis('off')
    best_epoch = np.argmax(history_dict['val_f1']) + 1 if 'val_f1' in history_dict else 1
    summary = f"""
    Best Performance:
    
    Epoch: {best_epoch}
    Val Loss: {min(history_dict['val_loss']):.4f}
    Val Acc: {max(history_dict['val_accuracy']):.4f}
    Val F1: {max(history_dict.get('val_f1', [0])):.4f}
    
    Final:
    Train Loss: {history_dict['loss'][-1]:.4f}
    Val Loss: {history_dict['val_loss'][-1]:.4f}
    """
    axes[1, 1].text(0.1, 0.5, summary, fontsize=11, verticalalignment='center',
                     family='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    print("✓ Training history saved")
    plt.close()


def plot_confusion_matrix(cm, save_dir, model_name):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-Offensive', 'Offensive'],
                yticklabels=['Non-Offensive', 'Offensive'],
                cbar_kws={'label': 'Count'}, annot_kws={'size': 14})
    
    plt.title(f'Confusion Matrix - {model_name} + Bi-LSTM', fontsize=16, fontweight='bold', pad=20)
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


def plot_roc_curve(y_true, y_probs, save_dir, model_name):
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
    plt.title(f'ROC Curve - {model_name} + Bi-LSTM', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    print("✓ ROC curve saved")
    plt.close()
    
    return roc_auc


def train_ensemble_model(data_path, transformer_name, save_dir,
                        max_length=128, epochs=4, batch_size=32, 
                        learning_rate=2e-5, lstm_units=128, 
                        feature_extraction_batch_size=None):
    """
    Train ensemble model: Transformer features + Bi-LSTM classifier
    
    Args:
        data_path: Path to CSV file
        transformer_name: Transformer model ('bert-base-uncased', 'roberta-base', 'GroNLP/hateBERT')
        save_dir: Directory to save results
        max_length: Maximum sequence length
        epochs: Number of training epochs
        batch_size: Batch size for Bi-LSTM training
        learning_rate: Learning rate
        lstm_units: LSTM hidden units
        feature_extraction_batch_size: Batch size for feature extraction (default: same as batch_size)
    """
    
    if feature_extraction_batch_size is None:
        feature_extraction_batch_size = batch_size
    
    os.makedirs(save_dir, exist_ok=True)
    
    model_short_name = transformer_name.split('/')[-1]
    
    print("="*70)
    print(f"Ensemble Training: {model_short_name} + Bi-LSTM")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Load data
    print("\n📂 Loading dataset...")
    df = pd.read_csv(data_path)
    print(f"Total samples: {len(df)}")
    
    texts = df['text'].astype(str).tolist()
    
    # Map labels
    label_map = {
        'NOT': 0, 'OFF': 1,
        'not_offensive': 0, 'offensive': 1,
        'non-offensive': 0, 'offensive': 1,
        'NOT_OFFENSIVE': 0, 'OFFENSIVE': 1
    }
    
    labels = df['category'].map(label_map).values
    
    # Check distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\nClass Distribution:")
    print(f"  Non-Offensive (0): {counts[0]} ({100*counts[0]/len(labels):.1f}%)")
    print(f"  Offensive (1): {counts[1]} ({100*counts[1]/len(labels):.1f}%)")
    
    # Split data
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    
    print(f"\n📊 Data Split:")
    print(f"  Training: {len(X_train_text)}")
    print(f"  Test: {len(X_test_text)}")
    
    # Extract transformer features
    print(f"\n🔬 Extracting {model_short_name} features...")
    feature_extractor = TransformerFeatureExtractor(
        model_name=transformer_name,
        max_length=max_length,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    print("\n   Extracting training features...")
    X_train_features = feature_extractor.extract_features(X_train_text, batch_size=feature_extraction_batch_size)
    
    print("\n   Extracting test features...")
    X_test_features = feature_extractor.extract_features(X_test_text, batch_size=feature_extraction_batch_size)
    
    # Get feature dimensions
    seq_length = X_train_features.shape[1]
    embedding_dim = X_train_features.shape[2]
    
    print(f"\n📐 Feature dimensions:")
    print(f"   Sequence length: {seq_length}")
    print(f"   Embedding dim: {embedding_dim}")
    print(f"   Train shape: {X_train_features.shape}")
    print(f"   Test shape: {X_test_features.shape}")
    
    # Build Bi-LSTM model
    print("\n🏗️  Building Bi-LSTM classifier...")
    model = build_bilstm_on_transformer(
        input_shape=(seq_length, embedding_dim),
        lstm_units=lstm_units,
        dropout=0.5
    )
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    
    # Callbacks
    metrics_callback = MetricsCallback(
        validation_data=(X_test_features, y_test),
        # batch_size= 32 # Use same batch size for prediction
    )
    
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
    print(f"\n💻 TensorFlow Device: {'GPU' if len(tf.config.list_physical_devices('GPU')) > 0 else 'CPU'}")
    
    # Train model
    print(f"\n🚀 Training Bi-LSTM on {model_short_name} features...")
    print(f"   NOTE: Training Bi-LSTM for {epochs} epochs")
    print(f"   Transformer is FROZEN (not being trained)")
    print("="*70)
    
    history = model.fit(
        X_train_features, y_train,
        validation_data=(X_test_features, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[metrics_callback, checkpoint, early_stop],
        verbose=1
    )
    
    # Add metrics to history
    history.history['val_precision'] = metrics_callback.val_precisions
    history.history['val_recall'] = metrics_callback.val_recalls
    history.history['val_f1'] = metrics_callback.val_f1_scores
    
    print("\n✅ Training completed!")
    
    # Load best model
    model = keras.models.load_model(os.path.join(save_dir, 'best_model.h5'))
    
    # Final evaluation
    print("\n📊 Final Test Evaluation...")
    
    # Predict in batches to avoid OOM
    y_pred_probs_list = []
    prediction_batch_size = min(batch_size, 16)  # Smaller batch for prediction
    
    for i in range(0, len(X_test_features), prediction_batch_size):
        batch_X = X_test_features[i:i+prediction_batch_size]
        batch_probs = model.predict(batch_X, verbose=0)
        y_pred_probs_list.append(batch_probs)
    
    y_pred_probs = np.concatenate(y_pred_probs_list, axis=0)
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
    plot_training_history(history.history, save_dir, model_short_name)
    plot_confusion_matrix(cm, save_dir, model_short_name)
    plot_roc_curve(y_test, y_pred_probs[:, 1], save_dir, model_short_name)
    
    # Save results
    results = {
        'transformer_model': transformer_name,
        'test_accuracy': float(test_acc),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'test_f1': float(test_f1),
        'test_auc': float(test_auc),
        'confusion_matrix': cm.tolist(),
        'history': {k: [float(v) for v in vals] for k, vals in history.history.items()},
        'hyperparameters': {
            'transformer': transformer_name,
            'max_length': max_length,
            'lstm_units': lstm_units,
            'dropout': 0.5,
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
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
        f.write(f"Ensemble Model: {model_short_name} + Bi-LSTM\n")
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
    
    print(f"\n✓ All results saved to {save_dir}/")
    print(f"\n📁 Generated Files:")
    print(f"   • best_model.h5 - Trained Bi-LSTM model")
    print(f"   • results.json - Results (JSON)")
    print(f"   • results.txt - Results (Text)")
    print(f"   • training_history.png")
    print(f"   • confusion_matrix.png")
    print(f"   • roc_curve.png")
    
    print("\n✅ Ensemble training completed successfully!")
    
    return model, results


if __name__ == "__main__":
    # Configuration
    DATA_PATH = '../../dataProcessing/hatexplain_cleaned.csv'
    
    # Choose transformer model
    # TRANSFORMER = 'bert-base-uncased'
    TRANSFORMER = 'roberta-base'
    # TRANSFORMER = 'GroNLP/hateBERT'
    
    modal = "roberta_hateXplain"

    model_name = TRANSFORMER.split('/')[-1]
    SAVE_DIR = f'../{modal}/result_hatexplain_bilstm'
    
    # Train ensemble
    # NOTE: epochs=10 for Bi-LSTM training (not transformer)
    # Transformer is frozen, only Bi-LSTM trains
    model, results = train_ensemble_model(
        data_path=DATA_PATH,
        transformer_name=TRANSFORMER,
        save_dir=SAVE_DIR,
        max_length=128,
        epochs=7,                          # Bi-LSTM training epochs (increased from 4)
        batch_size=32,                      # Training batch size
        learning_rate=2e-5,                 # Can try 1e-3 or 1e-4 for better Bi-LSTM learning
        lstm_units=128,
        feature_extraction_batch_size=16    # Smaller batch for feature extraction to avoid OOM
    )