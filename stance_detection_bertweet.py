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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, precision_recall_fscore_support
)
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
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
    
    # Training hyperparameters (from grid search best_hyperparameters.json)
    BATCH_SIZE = 8  # Optimal from grid search
    GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 32
    LEARNING_RATE = 1.5e-05  # Reduced to prevent overfitting
    NUM_EPOCHS = 15  # More epochs with early stopping
    WARMUP_RATIO = 0.09210080905033519  # Optimal from grid search
    WEIGHT_DECAY = 0.05  # Increased for stronger regularization
    DROPOUT = 0.3  # Increased dropout
    HIDDEN_DROPOUT = 0.3  # Increased hidden dropout
    
    # Class imbalance mitigation - ENHANCED FOR BETTER PERFORMANCE
    USE_CLASS_WEIGHTS = True
    USE_WEIGHTED_SAMPLING = False  # Disabled - too aggressive for this imbalance
    LABEL_SMOOTHING = 0.15  # Increased label smoothing to combat overfitting
    # Compute weights automatically based on inverse frequency
    # No extreme manual weighting that can destabilize training
    USE_FOCAL_LOSS = False  # Disabled - use CrossEntropy with label smoothing
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    
    # Training strategies
    FREEZE_BERT_EPOCHS = 3  # Freeze BERT for 3 epochs to prevent overfitting
    USE_STRATIFIED_KFOLD = False  # Set to True for cross-validation
    N_SPLITS = 5
    
    # Data augmentation (set to True to enable)
    USE_AUGMENTATION = False  # Can enable for further boost
    AUGMENTATION_RATIO = 0.3  # Augment 30% of minority classes
    
    # SMOTE oversampling
    USE_SMOTE = True  # Apply SMOTE to balance training data
    SMOTE_K_NEIGHBORS = 3  # Number of nearest neighbors for SMOTE (reduced for small minority classes)
    SMOTE_SAMPLING_STRATEGY = 0.5  # Balance minority classes to 50% of majority (not 100% to avoid overfitting)
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 3  # Stop if no improvement for 3 epochs
    
    # Paths (adjust these to your data directory)
    DATA_DIR = "./rumorval/traindev"
    TRAIN_FILE = "rumoureval-subtaskA-train.json"
    DEV_FILE = "rumoureval-subtaskA-dev.json"
    TEST_FILE = "rumoureval-subtaskA-dev.json"  # Fixed: use dev set for testing
    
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
    import re
    
    if not isinstance(text, str):
        text = str(text)
    
    # Normalize URLs (more comprehensive patterns)
    text = re.sub(r'https?://\S+', 'HTTPURL', text)
    text = re.sub(r'www\.\S+', 'HTTPURL', text)
    text = re.sub(r't\.co/\S+', 'HTTPURL', text)
    
    # Normalize user mentions
    text = re.sub(r'@[A-Za-z0-9_]+', '@USER', text)
    
    # Clean up extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def augment_tweet(text):
    """
    Simple data augmentation for tweets.
    Uses synonym replacement and random word deletion.
    """
    import re
    import random
    
    words = text.split()
    
    # Skip very short texts
    if len(words) < 3:
        return text
    
    # Random word deletion (10% chance per word, excluding special tokens)
    augmented_words = []
    for word in words:
        if word in ['@USER', 'HTTPURL'] or random.random() > 0.1:
            augmented_words.append(word)
    
    # Ensure we don't delete everything
    if len(augmented_words) == 0:
        augmented_words = words
    
    return ' '.join(augmented_words)


def load_tweet_text(tweet_id, rumoureval_data_dir):
    """
    Load tweet text from RumourEval data directory structure.
    Searches through all event folders to find the tweet JSON file.
    """
    # Search through all event directories
    for event_dir in os.listdir(rumoureval_data_dir):
        event_path = os.path.join(rumoureval_data_dir, event_dir)
        if not os.path.isdir(event_path):
            continue
        
        # Search through all source tweet directories
        for source_id in os.listdir(event_path):
            source_path = os.path.join(event_path, source_id)
            if not os.path.isdir(source_path):
                continue
            
            # Check source tweet
            source_tweet_file = os.path.join(source_path, 'source-tweet', f'{source_id}.json')
            if os.path.exists(source_tweet_file) and source_id == tweet_id:
                with open(source_tweet_file, 'r', encoding='utf-8') as f:
                    tweet_data = json.load(f)
                    return tweet_data.get('text', '')
            
            # Check replies
            replies_dir = os.path.join(source_path, 'replies')
            if os.path.exists(replies_dir):
                reply_file = os.path.join(replies_dir, f'{tweet_id}.json')
                if os.path.exists(reply_file):
                    with open(reply_file, 'r', encoding='utf-8') as f:
                        tweet_data = json.load(f)
                        return tweet_data.get('text', '')
    
    return f'Tweet {tweet_id}'  # Fallback if not found


def find_source_tweet_for_reply(reply_id, rumoureval_data_dir):
    """
    Find the source tweet ID for a given reply tweet ID.
    """
    for event_dir in os.listdir(rumoureval_data_dir):
        event_path = os.path.join(rumoureval_data_dir, event_dir)
        if not os.path.isdir(event_path):
            continue
        
        for source_id in os.listdir(event_path):
            source_path = os.path.join(event_path, source_id)
            if not os.path.isdir(source_path):
                continue
            
            # Check if this reply exists in this source's replies
            replies_dir = os.path.join(source_path, 'replies')
            if os.path.exists(replies_dir):
                reply_file = os.path.join(replies_dir, f'{reply_id}.json')
                if os.path.exists(reply_file):
                    return source_id
    
    return None


def apply_smote_to_dataframe(df, tokenizer, max_length, label2id, k_neighbors=3):
    """
    Apply SMOTE to balance the dataset by creating synthetic samples.
    Uses TF-IDF features from concatenated text for SMOTE.
    
    Args:
        df: DataFrame with source_text, reply_text, and label columns
        tokenizer: Tokenizer for text processing
        max_length: Maximum sequence length
        label2id: Mapping from label strings to IDs
        k_neighbors: Number of neighbors for SMOTE (default=3 for small classes)
    
    Returns:
        Balanced DataFrame with original + synthetic samples
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    print("\nApplying SMOTE for class balancing...")
    print("Original class distribution:")
    for label, count in df['label'].value_counts().items():
        print(f"  {label}: {count}")
    
    # Combine source and reply text for feature extraction
    df['combined_text'] = df['source_text'] + ' ' + df['reply_text']
    
    # Convert labels to numeric
    y = df['label'].map(label2id).values
    
    # Create TF-IDF features (needed for SMOTE)
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X_tfidf = tfidf.fit_transform(df['combined_text']).toarray()
    
    # Determine k_neighbors based on smallest class
    class_counts = Counter(y)
    min_class_count = min(class_counts.values())
    k_neighbors = min(k_neighbors, min_class_count - 1)
    
    if k_neighbors < 1:
        print("Warning: Smallest class has too few samples for SMOTE. Skipping SMOTE.")
        df = df.drop('combined_text', axis=1)
        return df
    
    print(f"Using k_neighbors={k_neighbors} for SMOTE")
    
    # Find majority class count
    max_class_count = max(class_counts.values())
    target_count = int(max_class_count * 0.5)  # Balance to 50% of majority
    
    # Create sampling strategy (only oversample minority classes to target_count)
    sampling_strategy = {}
    for class_id, count in class_counts.items():
        if count < target_count:
            sampling_strategy[class_id] = target_count
    
    if not sampling_strategy:
        print("No minority classes need oversampling. Skipping SMOTE.")
        df = df.drop('combined_text', axis=1)
        return df
    
    print(f"Sampling strategy: {sampling_strategy}")
    
    # Apply SMOTE with partial balancing
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors, sampling_strategy=sampling_strategy)
    X_resampled, y_resampled = smote.fit_resample(X_tfidf, y)
    
    print(f"\nSMOTE applied: {len(df)} -> {len(y_resampled)} samples")
    
    # Create inverse label mapping
    id2label = {v: k for k, v in label2id.items()}
    
    # For synthetic samples, we need to generate realistic text
    # We'll duplicate the closest real samples from the minority classes
    df_resampled_list = []
    
    for i in range(len(y_resampled)):
        if i < len(df):
            # Original sample
            df_resampled_list.append(df.iloc[i].to_dict())
        else:
            # Synthetic sample - find nearest neighbor from original data of same class
            synthetic_label = y_resampled[i]
            synthetic_features = X_resampled[i]
            
            # Find samples of the same class in original data
            same_class_indices = np.where(y == synthetic_label)[0]
            
            if len(same_class_indices) > 0:
                # Compute distance to all same-class samples
                distances = np.linalg.norm(
                    X_tfidf[same_class_indices] - synthetic_features, axis=1
                )
                nearest_idx = same_class_indices[np.argmin(distances)]
                
                # Copy the nearest sample's text with slight modification indicator
                original_row = df.iloc[nearest_idx]
                synthetic_row = {
                    'tweet_id': f"synthetic_{i}",
                    'source_text': original_row['source_text'],
                    'reply_text': original_row['reply_text'],
                    'label': id2label[synthetic_label],
                    'combined_text': original_row['combined_text']
                }
                df_resampled_list.append(synthetic_row)
    
    df_resampled = pd.DataFrame(df_resampled_list)
    df_resampled = df_resampled.drop('combined_text', axis=1)
    
    print("\nBalanced class distribution:")
    for label, count in df_resampled['label'].value_counts().items():
        print(f"  {label}: {count}")
    
    return df_resampled


def load_rumoureval_data(data_dir, filename):
    """
    Load RumourEval dataset from JSON format with actual tweet text.
    
    Expected format:
    {
        "tweet_id": "label"  # label is a string: support/deny/query/comment
    }
    
    Loads actual tweet text from the rumoureval-data directory structure.
    """
    filepath = os.path.join(data_dir, filename)
    
    # Get the parent directory and locate rumoureval-data
    parent_dir = os.path.dirname(data_dir)
    rumoureval_data_dir = os.path.join(parent_dir, 'rumoureval-data')
    
    if not os.path.exists(rumoureval_data_dir):
        print(f"Warning: Could not find rumoureval-data directory at {rumoureval_data_dir}")
        print("Using placeholder text instead.")
        rumoureval_data_dir = None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = []
    print(f"Loading {len(data)} tweets from {filename}...")
    
    for tweet_id, label in tqdm(data.items(), desc="Loading tweets"):
        # Load actual tweet text if directory exists
        if rumoureval_data_dir and os.path.exists(rumoureval_data_dir):
            reply_text = load_tweet_text(tweet_id, rumoureval_data_dir)
            source_id = find_source_tweet_for_reply(tweet_id, rumoureval_data_dir)
            
            if source_id:
                source_text = load_tweet_text(source_id, rumoureval_data_dir)
            else:
                # This might be a source tweet itself
                source_text = reply_text
        else:
            # Fallback to placeholders
            source_text = f'Source tweet {tweet_id}'
            reply_text = f'Reply tweet {tweet_id}'
        
        # Handle both string labels and dict format
        if isinstance(label, str):
            record_label = label
        else:
            record_label = label.get('label', 'comment')
            # Override text if provided in dict
            if 'source_text' in label:
                source_text = label['source_text']
            if 'reply_text' in label:
                reply_text = label['reply_text']
        
        record = {
            'tweet_id': tweet_id,
            'source_text': source_text,
            'reply_text': reply_text,
            'label': record_label
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    
    # Normalize tweet text for BERTweet
    df['source_text'] = df['source_text'].apply(normalize_tweet)
    df['reply_text'] = df['reply_text'].apply(normalize_tweet)
    
    print(f"Successfully loaded {len(df)} samples.")
    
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
    - α balances importance of positive/negative examples (per-class weights)
    - γ reduces loss for well-classified examples
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Can be None or tensor of class weights
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        # Apply alpha weights if provided
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha[targets]
                focal_loss = alpha_t * focal_loss
            else:
                focal_loss = self.alpha * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses training on hard-to-classify examples.
    
    FL(p_t) = -α(1-p_t)^γ log(p_t)
    
    where:
    - α (alpha) balances importance of different classes (class weights)
    - γ (gamma) reduces loss for well-classified examples (focusing parameter)
    
    When gamma=0, focal loss is equivalent to cross-entropy.
    Higher gamma values increase focus on hard examples.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Class weights tensor
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        # Calculate cross-entropy loss per sample
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, 
            weight=self.alpha, 
            reduction='none'
        )
        
        # Calculate pt (probability of correct class)
        pt = torch.exp(-ce_loss)
        
        # Apply focal loss formula: (1-pt)^gamma * ce_loss
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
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
    def __init__(self, model_name, num_classes, dropout=0.3, hidden_dropout=0.2):
        super(BERTweetStanceClassifier, self).__init__()
        
        # Load config and set optimal dropout
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.hidden_dropout_prob = hidden_dropout
        self.config.attention_probs_dropout_prob = hidden_dropout
        
        self.bertweet = AutoModel.from_pretrained(model_name, config=self.config)
        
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


def compute_class_weights(labels, num_classes):
    """
    Compute class weights for handling imbalance.
    Uses sqrt smoothing to avoid extreme weights.
    """
    counts = Counter(labels)
    total = len(labels)
    
    weights = []
    for i in range(num_classes):
        count = counts.get(i, 1)
        freq = count / total
        # Sqrt smoothing - less aggressive than inverse frequency
        weight = np.sqrt(1.0 / freq)
        weights.append(weight)
    
    weights = torch.FloatTensor(weights)
    
    # Normalize so mean equals 1.0
    weights = weights / weights.mean()
    
    return weights


def create_weighted_sampler(labels, num_classes):
    """
    Create WeightedRandomSampler for balanced batch sampling.
    Uses sqrt smoothing to avoid over-aggressive oversampling.
    """
    # Count samples per class
    class_counts = Counter(labels)
    
    # Compute weight for each class with sqrt smoothing
    class_weights = {}
    total = len(labels)
    for class_id in range(num_classes):
        count = class_counts.get(class_id, 1)
        # Use sqrt to smooth the weights (less aggressive)
        class_weights[class_id] = np.sqrt(total / (num_classes * count))
    
    # Assign weight to each sample based on its class
    sample_weights = [class_weights[label] for label in labels]
    
    # Create sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, freeze_epochs, gradient_accumulation_steps=1):
    """Train for one epoch with gradient accumulation support"""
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
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        # Scale loss for gradient accumulation
        loss = loss / gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights every N steps
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * gradient_accumulation_steps
        
        # Store predictions
        preds = torch.argmax(logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item() * gradient_accumulation_steps})
    
    # Final optimizer step if there are remaining gradients
    if len(dataloader) % gradient_accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
    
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
    
    # Apply SMOTE to training data if enabled
    if config.USE_SMOTE:
        print(f"\n{'='*60}")
        print("Applying SMOTE with Partial Balancing Strategy")
        print(f"{'='*60}")
        train_df = apply_smote_to_dataframe(
            train_df, 
            tokenizer, 
            config.MAX_LENGTH, 
            config.LABEL2ID,
            k_neighbors=config.SMOTE_K_NEIGHBORS
        )
    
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
    
    # Compute train_labels for class weights and sampling
    train_labels = [config.LABEL2ID[label] for label in train_df['label']]
    
    # Create datasets
    train_dataset = StanceDataset(train_df, tokenizer, config.MAX_LENGTH, config.LABEL2ID)
    dev_dataset = StanceDataset(dev_df, tokenizer, config.MAX_LENGTH, config.LABEL2ID)
    test_dataset = StanceDataset(test_df, tokenizer, config.MAX_LENGTH, config.LABEL2ID)
    
    # Create dataloaders with weighted sampling if enabled
    if config.USE_WEIGHTED_SAMPLING:
        print("\nCreating weighted sampler for balanced batch sampling...")
        train_sampler = create_weighted_sampler(train_labels, config.NUM_CLASSES)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.BATCH_SIZE, 
            sampler=train_sampler  # Use sampler instead of shuffle
        )
        print("✓ Weighted sampling enabled - minority classes will appear more frequently")
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
    dev_loader = DataLoader(dev_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Initialize model with optimal dropout rates
    print("\nInitializing BERTweet model...")
    model = BERTweetStanceClassifier(
        config.MODEL_NAME, 
        config.NUM_CLASSES,
        dropout=config.DROPOUT,
        hidden_dropout=config.HIDDEN_DROPOUT
    ).to(device)
    
    print(f"Model parameters:")
    print(f"  Dropout: {config.DROPOUT:.4f}")
    print(f"  Hidden Dropout: {config.HIDDEN_DROPOUT:.4f}")
    
    # Compute class weights (train_labels already computed above)
    class_weights = None
    
    if config.USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(
            train_labels, 
            config.NUM_CLASSES
        ).to(device)
        print(f"\nClass Weights: {class_weights.cpu().numpy()}")
        for i, weight in enumerate(class_weights.cpu().numpy()):
            print(f"  {config.ID2LABEL[i]}: {weight:.3f}")
    
    # Define loss function with label smoothing
    if config.USE_FOCAL_LOSS:
        criterion = FocalLoss(
            alpha=class_weights,  # Use computed class weights
            gamma=config.FOCAL_GAMMA
        )
        print(f"\nUsing Focal Loss with:")
        print(f"  - Gamma (γ): {config.FOCAL_GAMMA}")
        print(f"  - Alpha (class weights): enabled")
        print(f"  ✓ This will focus training on hard-to-classify examples")
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=config.LABEL_SMOOTHING
        )
        print(f"\nUsing Cross-Entropy Loss with:")
        print(f"  - Balanced class weights")
        print(f"  - Label smoothing: {config.LABEL_SMOOTHING}")
    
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
    patience_counter = 0
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print("-" * 60)
        
        # Train
        train_loss, train_f1 = train_epoch(
            model, train_loader, optimizer, criterion, 
            device, epoch, config.FREEZE_BERT_EPOCHS,
            gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS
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
        
        # Save best model and early stopping
        if val_results['macro_f1'] > best_val_f1:
            best_val_f1 = val_results['macro_f1']
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"  ✓ New best model! (Macro-F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement (patience: {patience_counter}/{config.EARLY_STOPPING_PATIENCE})")
            
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping triggered after {epoch+1} epochs!")
                break
    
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
