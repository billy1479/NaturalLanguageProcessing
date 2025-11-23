"""
COMP4167 Natural Language Processing - RumourEval Stance Detection
BERTweet-based 4-way Classification: Support, Deny, Query, Comment

Based on BERT lecture material:
- Fine-tuning for sentence pair classification (source + reply)
- Uses [CLS] token representation for classification
- Addresses severe class imbalance with multiple mitigation strategies

Author: Student
Date: 2025
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, precision_recall_fscore_support
)
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Configuration
class Config:
    """Configuration for stance detection model"""
    # Model settings
    MODEL_NAME = "vinai/bertweet-base"  # BERTweet: pre-trained on tweets
    MAX_LENGTH = 128  # Maximum sequence length for tokenization (BERTweet standard)
    NUM_CLASSES = 4
    
    # Class labels and mappings
    LABEL2ID = {'support': 0, 'deny': 1, 'query': 2, 'comment': 3}
    ID2LABEL = {0: 'support', 1: 'deny', 2: 'query', 3: 'comment'}
    
    # Training hyperparameters
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    
    # Class imbalance mitigation
    USE_CLASS_WEIGHTS = True
    MINORITY_CLASS_WEIGHT = 5.0  # Reduced from 8.0
    USE_FOCAL_LOSS = True
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0  # High gamma for hard examples
    
    # Training strategies
    FREEZE_BERT_EPOCHS = 2  # Number of epochs to freeze BERT layers
    USE_STRATIFIED_KFOLD = False  # Set to True for cross-validation
    N_SPLITS = 5
    
    # Paths (adjust these to your data directory)
    DATA_DIR = "./rumorval/traindev"
    TRAIN_FILE = "rumoureval-subtaskA-train.json"
    DEV_FILE = "rumoureval-subtaskA-dev.json"
    TEST_FILE = "rumoureval-subtaskA-train.json"
    
    # Output
    OUTPUT_DIR = "./output"
    SAVE_MODEL = True


def normalize_tweet(text):
    """
    Normalize tweet text for BERTweet.
    BERTweet expects specific preprocessing:
    - User mentions normalized to @USER
    - URLs normalized to HTTPURL
    """
    # This is a simplified version - for production, use the official preprocessing
    # from: https://github.com/VinAIResearch/BERTweet
    import re
    
    # Normalize URLs
    text = re.sub(r'http\S+', 'HTTPURL', text)
    text = re.sub(r'www\.\S+', 'HTTPURL', text)
    
    # Normalize user mentions
    text = re.sub(r'@\w+', '@USER', text)
    
    return text


def load_rumoureval_data(data_dir, filename):
    """
    Load RumourEval dataset from JSON format.
    
    Expected format (actual RumourEval format):
    {
        "tweet_id": "label"  # label is a string: support/deny/query/comment
    }
    
    Note: This loads only the labels. Tweet text needs to be loaded separately
    from the tweet files in the rumoureval-data directory structure.
    For this simplified version, we use placeholder text.
    """
    filepath = os.path.join(data_dir, filename)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = []
    for tweet_id, label in data.items():
        # If label is a string (actual RumourEval format)
        if isinstance(label, str):
            record = {
                'tweet_id': tweet_id,
                'source_text': f'Source tweet {tweet_id}',  # Placeholder - should load from files
                'reply_text': f'Reply tweet {tweet_id}',    # Placeholder - should load from files
                'label': label
            }
        # If label is a dict (custom format)
        else:
            record = {
                'tweet_id': tweet_id,
                'source_text': label.get('source_text', ''),
                'reply_text': label.get('reply_text', ''),
                'label': label.get('label', 'comment')
            }
        records.append(record)
    
    df = pd.DataFrame(records)
    
    # Normalize tweet text for BERTweet
    df['source_text'] = df['source_text'].apply(normalize_tweet)
    df['reply_text'] = df['reply_text'].apply(normalize_tweet)
    
    return df


class StanceDataset(Dataset):
    """
    PyTorch Dataset for stance detection with sentence pair inputs.
    
    Following BERT lecture: sentence pair classification uses [CLS] token
    representation from concatenated sequences: [CLS] source [SEP] reply [SEP]
    """
    def __init__(self, dataframe, tokenizer, max_length, label2id):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2id = label2id
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        source = str(row['source_text'])
        reply = str(row['reply_text'])
        label = self.label2id[row['label']]
        
        # Sentence pair encoding: tokenizer handles [CLS] source [SEP] reply [SEP]
        encoding = self.tokenizer(
            source,
            reply,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation='longest_first',  # Truncate longest sequence first
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses training on hard-to-classify examples.
    
    FL(p_t) = -α(1-p_t)^γ log(p_t)
    
    where:
    - α balances importance of positive/negative examples
    - γ reduces loss for well-classified examples
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class BERTweetStanceClassifier(nn.Module):
    """
    BERTweet-based stance classifier.
    
    Architecture (following BERT lecture):
    1. BERTweet encoder processes [CLS] source [SEP] reply [SEP]
    2. [CLS] token representation extracted from final hidden state
    3. Dropout for regularization
    4. Linear layer for 4-way classification
    5. Softmax for probability distribution over classes
    """
    def __init__(self, model_name, num_classes, dropout=0.3):
        super(BERTweetStanceClassifier, self).__init__()
        
        self.config = AutoConfig.from_pretrained(model_name)
        self.bertweet = AutoModel.from_pretrained(model_name)
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        # Get BERTweet outputs
        outputs = self.bertweet(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Extract [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout and classification
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        
        return logits
    
    def freeze_bert(self):
        """Freeze BERT parameters for initial training epochs"""
        for param in self.bertweet.parameters():
            param.requires_grad = False
    
    def unfreeze_bert(self):
        """Unfreeze BERT parameters for end-to-end fine-tuning"""
        for param in self.bertweet.parameters():
            param.requires_grad = True


def compute_class_weights(labels, num_classes, minority_weight=8.0):
    """
    Compute class weights for handling imbalance.
    Uses aggressive weighting for minority classes.
    """
    counts = Counter(labels)
    total = len(labels)
    
    weights = []
    for i in range(num_classes):
        count = counts.get(i, 1)
        freq = count / total
        
        # Inverse frequency with boost for rare classes
        if freq < 0.15:  # Minority class (deny, query)
            weight = minority_weight * (1.0 / freq)
        else:  # Majority classes
            weight = 1.0 / freq
        
        weights.append(weight)
    
    weights = torch.FloatTensor(weights)
    
    # Normalize so sum equals num_classes
    weights = weights / weights.mean()
    
    return weights


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, freeze_epochs):
    """Train for one epoch"""
    model.train()
    
    # Freeze/unfreeze BERT layers based on epoch
    if epoch < freeze_epochs:
        model.freeze_bert()
    else:
        model.unfreeze_bert()
    
    total_loss = 0
    predictions = []
    true_labels = []
    
    progress_bar = tqdm(dataloader, desc=f'Training Epoch {epoch+1}')
    
    for batch in progress_bar:
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Store predictions
        preds = torch.argmax(logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    macro_f1 = f1_score(true_labels, predictions, average='macro')
    
    return avg_loss, macro_f1


def evaluate(model, dataloader, criterion, device, split_name='Validation'):
    """Evaluate model on validation/test set"""
    model.eval()
    
    total_loss = 0
    predictions = []
    true_labels = []
    prediction_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f'Evaluating {split_name}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            # Store predictions and probabilities
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            prediction_probs.extend(probs.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # Compute metrics
    macro_f1 = f1_score(true_labels, predictions, average='macro')
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predictions, average=None
    )
    
    return {
        'loss': avg_loss,
        'macro_f1': macro_f1,
        'predictions': predictions,
        'true_labels': true_labels,
        'prediction_probs': prediction_probs,
        'per_class_precision': precision,
        'per_class_recall': recall,
        'per_class_f1': f1,
        'per_class_support': support
    }


def plot_training_history(train_losses, val_losses, train_f1s, val_f1s, output_dir):
    """Plot training diagnostics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss')
    ax1.plot(epochs, val_losses, 'r-o', label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # F1 curves
    ax2.plot(epochs, train_f1s, 'b-o', label='Training Macro-F1')
    ax2.plot(epochs, val_f1s, 'r-o', label='Validation Macro-F1')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Macro-F1 Score')
    ax2.set_title('Training and Validation Macro-F1')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_diagnostics.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir, filename='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


def print_evaluation_results(results, id2label, split_name='Test'):
    """Print detailed evaluation results"""
    print(f"\n{'='*60}")
    print(f"{split_name} Set Evaluation Results")
    print(f"{'='*60}")
    print(f"\nOverall Metrics:")
    print(f"  Loss: {results['loss']:.4f}")
    print(f"  Macro-F1: {results['macro_f1']:.4f}")
    
    print(f"\n{'='*60}")
    print(f"Per-Class Performance:")
    print(f"{'='*60}")
    print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print(f"{'-'*60}")
    
    for i in range(len(results['per_class_f1'])):
        class_name = id2label[i]
        print(f"{class_name:<12} "
              f"{results['per_class_precision'][i]:.4f}       "
              f"{results['per_class_recall'][i]:.4f}       "
              f"{results['per_class_f1'][i]:.4f}       "
              f"{int(results['per_class_support'][i]):<10}")
    
    print(f"\n{'='*60}")
    print("Detailed Classification Report:")
    print(f"{'='*60}")
    print(classification_report(
        results['true_labels'], 
        results['predictions'],
        target_names=[id2label[i] for i in range(len(id2label))],
        digits=4
    ))


def main():
    """Main training and evaluation pipeline"""
    config = Config()
    
    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load tokenizer
    print("\nLoading BERTweet tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, normalization=True)
    
    # Load data
    print("\nLoading RumourEval dataset...")
    train_df = load_rumoureval_data(config.DATA_DIR, config.TRAIN_FILE)
    dev_df = load_rumoureval_data(config.DATA_DIR, config.DEV_FILE)
    test_df = load_rumoureval_data(config.DATA_DIR, config.TEST_FILE)
    
    # Print dataset statistics
    print(f"\nDataset Statistics:")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Development samples: {len(dev_df)}")
    print(f"  Test samples: {len(test_df)}")
    
    print(f"\nClass Distribution (Training):")
    train_class_dist = train_df['label'].value_counts()
    for label, count in train_class_dist.items():
        percentage = (count / len(train_df)) * 100
        print(f"  {label}: {count} ({percentage:.2f}%)")
    
    # Create datasets
    train_dataset = StanceDataset(train_df, tokenizer, config.MAX_LENGTH, config.LABEL2ID)
    dev_dataset = StanceDataset(dev_df, tokenizer, config.MAX_LENGTH, config.LABEL2ID)
    test_dataset = StanceDataset(test_df, tokenizer, config.MAX_LENGTH, config.LABEL2ID)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Initialize model
    print("\nInitializing BERTweet model...")
    model = BERTweetStanceClassifier(
        config.MODEL_NAME, 
        config.NUM_CLASSES,
        dropout=0.3
    ).to(device)
    
    # Compute class weights
    train_labels = [config.LABEL2ID[label] for label in train_df['label']]
    class_weights = None
    
    if config.USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(
            train_labels, 
            config.NUM_CLASSES,
            config.MINORITY_CLASS_WEIGHT
        ).to(device)
        print(f"\nClass Weights: {class_weights.cpu().numpy()}")
    
    # Define loss function
    if config.USE_FOCAL_LOSS:
        criterion = FocalLoss(alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA)
        print(f"Using Focal Loss (α={config.FOCAL_ALPHA}, γ={config.FOCAL_GAMMA})")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Using Cross-Entropy Loss with class weights")
    
    # Define optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Training loop
    print(f"\n{'='*60}")
    print("Starting Training")
    print(f"{'='*60}")
    
    train_losses = []
    val_losses = []
    train_f1s = []
    val_f1s = []
    best_val_f1 = 0.0
    best_model_state = None
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print("-" * 60)
        
        # Train
        train_loss, train_f1 = train_epoch(
            model, train_loader, optimizer, criterion, 
            device, epoch, config.FREEZE_BERT_EPOCHS
        )
        
        # Evaluate
        val_results = evaluate(model, dev_loader, criterion, device, 'Validation')
        
        # Store metrics
        train_losses.append(train_loss)
        val_losses.append(val_results['loss'])
        train_f1s.append(train_f1)
        val_f1s.append(val_results['macro_f1'])
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train Macro-F1: {train_f1:.4f}")
        print(f"  Val Loss: {val_results['loss']:.4f}, Val Macro-F1: {val_results['macro_f1']:.4f}")
        
        # Save best model
        if val_results['macro_f1'] > best_val_f1:
            best_val_f1 = val_results['macro_f1']
            best_model_state = model.state_dict().copy()
            print(f"  ✓ New best model! (Macro-F1: {best_val_f1:.4f})")
    
    # Plot training diagnostics
    plot_training_history(train_losses, val_losses, train_f1s, val_f1s, config.OUTPUT_DIR)
    print(f"\nTraining diagnostics saved to {config.OUTPUT_DIR}/training_diagnostics.png")
    
    # Load best model for final evaluation
    model.load_state_dict(best_model_state)
    
    # Final evaluation on test set
    print(f"\n{'='*60}")
    print("Final Evaluation on Test Set")
    print(f"{'='*60}")
    
    test_results = evaluate(model, test_loader, criterion, device, 'Test')
    print_evaluation_results(test_results, config.ID2LABEL, 'Test')
    
    # Plot confusion matrix
    plot_confusion_matrix(
        test_results['true_labels'],
        test_results['predictions'],
        [config.ID2LABEL[i] for i in range(config.NUM_CLASSES)],
        config.OUTPUT_DIR,
        'test_confusion_matrix.png'
    )
    print(f"\nConfusion matrix saved to {config.OUTPUT_DIR}/test_confusion_matrix.png")
    
    # Save model
    if config.SAVE_MODEL:
        model_path = os.path.join(config.OUTPUT_DIR, 'best_model.pt')
        torch.save({
            'model_state_dict': best_model_state,
            'config': config,
            'best_val_f1': best_val_f1,
            'test_macro_f1': test_results['macro_f1']
        }, model_path)
        print(f"\nBest model saved to {model_path}")
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Best Validation Macro-F1: {best_val_f1:.4f}")
    print(f"Test Macro-F1: {test_results['macro_f1']:.4f}")
    print(f"\nAll outputs saved to: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
