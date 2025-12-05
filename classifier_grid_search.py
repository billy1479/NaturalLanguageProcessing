"""
Grid Search Hyperparameter Tuning for BERTweet Stance Detection

This script performs grid search over key hyperparameters for the best model
configuration from the classification notebook (CombinedLossTrainer with BERTweet).

Key hyperparameters tuned:
- Learning rate
- Focal loss gamma
- Label smoothing factor
- Dropout rate
- Weight decay
- Batch size / gradient accumulation steps
"""

import json
import itertools
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import Counter
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Data Loading Functions (from notebook)
# ============================================================================

def load_rumourval(path: Path) -> pd.DataFrame:
    """Load RumourEval dataset which contains tweet_id -> label mappings."""
    if not path.exists():
        raise FileNotFoundError(f'File not found: {path}')
    
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = [{'tweet_id': tid, 'label': label} for tid, label in data.items()]
    return pd.DataFrame(records)


def load_tweet_content(tweet_id: str, data_dir: Path) -> Optional[Dict]:
    """Load tweet content for a given tweet ID from the rumoureval-data directory."""
    for event_dir in data_dir.iterdir():
        if not event_dir.is_dir():
            continue
        
        # Check as source tweet directory
        tweet_dir = event_dir / str(tweet_id)
        if tweet_dir.exists():
            source_tweet_file = tweet_dir / "source-tweet" / f"{tweet_id}.json"
            if source_tweet_file.exists():
                with source_tweet_file.open('r', encoding='utf-8') as f:
                    tweet_data = json.load(f)
                    tweet_data['tweet_type'] = 'source'
                    tweet_data['event'] = event_dir.name
                    return tweet_data
        
        # Search in replies directories
        for source_dir in event_dir.iterdir():
            if not source_dir.is_dir():
                continue
            replies_dir = source_dir / "replies"
            if replies_dir.exists():
                reply_file = replies_dir / f"{tweet_id}.json"
                if reply_file.exists():
                    with reply_file.open('r', encoding='utf-8') as f:
                        tweet_data = json.load(f)
                        tweet_data['tweet_type'] = 'reply'
                        tweet_data['event'] = event_dir.name
                        # Get source tweet for context
                        source_tweet_dir = source_dir / "source-tweet"
                        if source_tweet_dir.exists():
                            for source_file in source_tweet_dir.glob("*.json"):
                                with source_file.open('r', encoding='utf-8') as sf:
                                    source_data = json.load(sf)
                                    tweet_data['source_tweet_text'] = source_data.get('text', '')
                        return tweet_data
    return None


def load_full_dataset(label_df: pd.DataFrame, rumoureval_data_dir: Path) -> pd.DataFrame:
    """Load full dataset with tweet content."""
    records = []
    for _, row in label_df.iterrows():
        tweet_id = str(row['tweet_id'])
        tweet_data = load_tweet_content(tweet_id, rumoureval_data_dir)
        
        if tweet_data:
            record = {
                'tweet_id': tweet_id,
                'label': row['label'],
                'text': tweet_data.get('text', ''),
                'event': tweet_data.get('event', ''),
                'tweet_type': tweet_data.get('tweet_type', ''),
                'event_source_text': tweet_data.get('source_tweet_text', ''),
                'in_reply_to_status_id': tweet_data.get('in_reply_to_status_id', None),
            }
            records.append(record)
    
    return pd.DataFrame(records)


def prepare_text_pairs(df: pd.DataFrame, max_context_tweets: int = 2) -> pd.DataFrame:
    """Prepare text pairs for stance detection with local thread context."""
    prepared_data = []
    
    tweet_lookup = {}
    for idx, row in df.iterrows():
        tweet_id = str(row['tweet_id']) if pd.notna(row['tweet_id']) else None
        if tweet_id:
            tweet_lookup[tweet_id] = row
    
    for idx, row in df.iterrows():
        source_text = row['event_source_text'] if pd.notna(row.get('event_source_text')) else ""
        reply_text = row['text'] if pd.notna(row['text']) else ""
        
        context_texts = []
        current_reply_to = row.get('in_reply_to_status_id')
        
        for _ in range(max_context_tweets):
            if pd.notna(current_reply_to):
                parent_id = str(int(current_reply_to)) if isinstance(current_reply_to, float) else str(current_reply_to)
                if parent_id in tweet_lookup:
                    parent_row = tweet_lookup[parent_id]
                    parent_text = parent_row['text'] if pd.notna(parent_row['text']) else ""
                    if parent_text and parent_text != source_text and parent_text != reply_text:
                        context_texts.append(parent_text)
                    current_reply_to = parent_row.get('in_reply_to_status_id')
                else:
                    break
            else:
                break
        
        context_texts = context_texts[::-1]
        combined_source = f"{source_text} [CONTEXT] {' [CONTEXT] '.join(context_texts)}" if context_texts else source_text
        
        prepared_data.append({
            'text_pair': (combined_source, reply_text),
            'source_text': source_text,
            'reply_text': reply_text,
            'label': row['label'],
            'tweet_id': row['tweet_id'],
            'has_context': len(context_texts) > 0
        })
    
    return pd.DataFrame(prepared_data)


def add_stance_features(source: str, reply: str) -> tuple:
    """Add explicit stance indicators based on linguistic patterns."""
    reply_lower = reply.lower()
    
    has_question = '?' in reply
    query_words = ['really', 'source', 'proof', 'where', 'when', 'how', 'what', 'true']
    query_score = sum(1 for w in query_words if w in reply_lower)
    
    deny_words = ['fake', 'false', 'wrong', 'lie', 'hoax', 'not true', 'debunk', 'bs']
    deny_score = sum(1 for w in deny_words if w in reply_lower)
    
    support_words = ['confirmed', 'true', 'correct', 'agree', 'yes', 'exactly', 'right']
    support_score = sum(1 for w in support_words if w in reply_lower)
    
    hints = []
    if has_question or query_score >= 2:
        hints.append("[QUERY_SIGNAL]")
    if deny_score >= 1:
        hints.append("[DENY_SIGNAL]")
    if support_score >= 1:
        hints.append("[SUPPORT_SIGNAL]")
    
    enhanced_reply = " ".join(hints) + " " + reply if hints else reply
    return source, enhanced_reply


def oversample_minority_classes(df: pd.DataFrame, target_ratio: float = 0.5) -> pd.DataFrame:
    """Oversample minority classes (deny, support) to improve their representation."""
    label_counts = Counter(df['label'])
    majority_count = max(label_counts.values())
    
    minority_classes = ['deny', 'support']
    oversampled_records = []
    
    for idx, row in df.iterrows():
        oversampled_records.append(row.to_dict())
        
        if row['label'] in minority_classes:
            current_count = label_counts[row['label']]
            target_count = int(majority_count * target_ratio)
            
            if current_count < target_count:
                oversample_factor = target_count / current_count
                num_duplicates = int(oversample_factor - 1)
                remainder = oversample_factor - 1 - num_duplicates
                
                for _ in range(num_duplicates):
                    oversampled_records.append(row.to_dict())
                
                if random.random() < remainder:
                    oversampled_records.append(row.to_dict())
    
    return pd.DataFrame(oversampled_records)


# ============================================================================
# Dataset Class
# ============================================================================

class StanceDetectionDataset(Dataset):
    """Custom Dataset class for stance detection task."""
    
    def __init__(self, text_pairs: List, labels: List, tokenizer, max_length: int = 130):
        self.text_pairs = text_pairs
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        source, reply = self.text_pairs[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            source,
            reply,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        result = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
        if 'token_type_ids' in encoding:
            result['token_type_ids'] = encoding['token_type_ids'].flatten()
        
        return result


# ============================================================================
# Loss Functions
# ============================================================================

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance."""
    
    def __init__(self, alpha=None, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ============================================================================
# Custom Trainer with Combined Loss
# ============================================================================

class CombinedLossTrainer(Trainer):
    """
    Advanced trainer combining focal loss with label smoothing.
    """
    
    def __init__(
        self,
        focal_alpha=None,
        focal_gamma: float = 2.0,
        smoothing: float = 0.1,
        focal_weight: float = 0.7,
        smoothing_weight: float = 0.3,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction='mean')
        self.smoothing = smoothing
        self.focal_weight = focal_weight
        self.smoothing_weight = smoothing_weight
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Focal loss component
        focal_loss = self.focal_loss(logits, labels)
        
        # Label smoothing component
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, labels.unsqueeze(1), 1.0 - self.smoothing)
        
        smoothing_loss = (-true_dist * log_probs).sum(dim=-1).mean()
        
        # Combine losses
        total_loss = self.focal_weight * focal_loss + self.smoothing_weight * smoothing_loss
        
        return (total_loss, outputs) if return_outputs else total_loss


# ============================================================================
# Grid Search Configuration
# ============================================================================

HYPERPARAMETER_GRID = {
    # Learning rate options (expanded range)
    'learning_rate': [5e-6, 8e-6, 1e-5, 1.5e-5, 2e-5, 3e-5, 4e-5, 5e-5, 7e-5, 1e-4],
    
    # Focal loss gamma (focusing parameter) - wider range
    'focal_gamma': [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
    
    # Label smoothing factor - finer granularity
    'smoothing': [0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25],
    
    # Weight decay for regularization - expanded
    'weight_decay': [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
    
    # Dropout rate (only applicable with custom model)
    'dropout_rate': [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
    
    # Effective batch size options (batch_size * gradient_accumulation)
    'effective_batch_size': [16, 32, 48, 64, 96, 128, 256],
    
    # Warmup ratio - new parameter
    'warmup_ratio': [0.0, 0.05, 0.1, 0.15, 0.2],
    
    # Focal/smoothing loss weight balance - new parameter
    'focal_weight': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    
    # Max sequence length - new parameter
    'max_length': [96, 128, 130, 160, 192],
    
    # Number of training epochs
    'num_epochs': [5, 8, 10, 12, 15, 20],
}

# Reduced grid for faster search (still expanded)
REDUCED_HYPERPARAMETER_GRID = {
    'learning_rate': [5e-6, 1e-5, 2e-5, 3e-5, 5e-5],
    'focal_gamma': [1.0, 1.5, 2.0, 2.5, 3.0],
    'smoothing': [0.0, 0.05, 0.1, 0.15],
    'weight_decay': [0.01, 0.03, 0.05, 0.1],
    'warmup_ratio': [0.05, 0.1, 0.15],
    'focal_weight': [0.6, 0.7, 0.8],
}


def compute_metrics(eval_pred) -> Dict[str, float]:
    """Compute evaluation metrics."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, average='macro'
    )
    accuracy = accuracy_score(labels, predictions)
    f1_per_class = f1_score(labels, predictions, average=None)
    
    return {
        'accuracy': accuracy,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
    }


def calculate_class_weights(labels: np.ndarray, num_classes: int, beta: float = 0.999) -> torch.Tensor:
    """Calculate effective number of samples weights (Cui et al., 2019)."""
    samples_per_class = np.array([(labels == i).sum() for i in range(num_classes)])
    effective_num = 1.0 - np.power(beta, samples_per_class)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float)


def run_single_experiment(
    hyperparams: Dict[str, Any],
    train_dataset: Dataset,
    val_dataset: Dataset,
    tokenizer,
    label_encoder,
    class_weights_tensor: torch.Tensor,
    device: torch.device,
    model_name: str = "vinai/bertweet-base",
    output_dir: str = "./grid_search_output",
    max_epochs: int = 10,
    early_stopping_patience: int = 3,
) -> Dict[str, Any]:
    """
    Run a single training experiment with given hyperparameters.
    
    Returns:
        Dictionary with hyperparameters and evaluation results
    """
    logger.info(f"Running experiment with: {hyperparams}")
    
    # Create fresh model
    num_labels = len(label_encoder.classes_)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={i: label for i, label in enumerate(label_encoder.classes_)},
        label2id={label: i for i, label in enumerate(label_encoder.classes_)}
    )
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)
    
    # Calculate batch size and gradient accumulation
    effective_batch_size = hyperparams.get('effective_batch_size', 64)
    base_batch_size = 16
    gradient_accumulation_steps = max(1, effective_batch_size // base_batch_size)
    
    # Get warmup ratio and epochs from hyperparams
    warmup_ratio = hyperparams.get('warmup_ratio', 0.1)
    num_epochs = hyperparams.get('num_epochs', max_epochs)
    
    # Training arguments
    exp_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_output_dir = f"{output_dir}/exp_{exp_timestamp}"
    
    training_args = TrainingArguments(
        output_dir=exp_output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=base_batch_size,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=hyperparams.get('learning_rate', 2e-5),
        weight_decay=hyperparams.get('weight_decay', 0.05),
        warmup_ratio=warmup_ratio,
        max_grad_norm=0.5,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        lr_scheduler_type="cosine",
        logging_dir=f'{exp_output_dir}/logs',
        logging_steps=50,
        report_to=None,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
    )
    
    # Create trainer with hyperparameters
    focal_gamma = hyperparams.get('focal_gamma', 2.0)
    smoothing = hyperparams.get('smoothing', 0.1)
    focal_weight = hyperparams.get('focal_weight', 0.7)
    
    # Adjust focal/smoothing weights based on smoothing value
    if smoothing == 0:
        focal_weight, smoothing_weight = 1.0, 0.0
    else:
        smoothing_weight = 1.0 - focal_weight
    
    trainer = CombinedLossTrainer(
        focal_alpha=class_weights_tensor,
        focal_gamma=focal_gamma,
        smoothing=smoothing,
        focal_weight=focal_weight,
        smoothing_weight=smoothing_weight,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )
    
    # Train
    start_time = datetime.now()
    train_result = trainer.train()
    training_time = (datetime.now() - start_time).total_seconds()
    
    # Evaluate
    eval_result = trainer.evaluate()
    
    # Compile results
    result = {
        'hyperparams': hyperparams,
        'eval_f1_macro': eval_result.get('eval_f1_macro', 0),
        'eval_f1_weighted': eval_result.get('eval_f1_weighted', 0),
        'eval_accuracy': eval_result.get('eval_accuracy', 0),
        'eval_precision_macro': eval_result.get('eval_precision_macro', 0),
        'eval_recall_macro': eval_result.get('eval_recall_macro', 0),
        'training_loss': train_result.training_loss,
        'training_time_seconds': training_time,
        'output_dir': exp_output_dir,
    }
    
    logger.info(f"Experiment completed - F1 Macro: {result['eval_f1_macro']:.4f}")
    
    # Cleanup to free GPU memory
    del model
    del trainer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return result


def run_grid_search(
    train_dataset: Dataset,
    val_dataset: Dataset,
    tokenizer,
    label_encoder,
    class_weights_tensor: torch.Tensor,
    device: torch.device,
    param_grid: Dict[str, List] = None,
    model_name: str = "vinai/bertweet-base",
    output_dir: str = "./grid_search_output",
    max_epochs: int = 10,
    early_stopping_patience: int = 3,
    max_combinations: int = None,
) -> List[Dict[str, Any]]:
    """
    Run grid search over hyperparameter combinations.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        tokenizer: BERTweet tokenizer
        label_encoder: Label encoder
        class_weights_tensor: Class weights for focal loss
        device: torch device
        param_grid: Dictionary of hyperparameters and their values
        model_name: HuggingFace model name
        output_dir: Output directory for results
        max_epochs: Maximum training epochs per experiment
        early_stopping_patience: Early stopping patience
        max_combinations: Maximum number of combinations to try (random sample)
    
    Returns:
        List of result dictionaries sorted by F1 macro score
    """
    if param_grid is None:
        param_grid = REDUCED_HYPERPARAMETER_GRID
    
    # Generate all combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    all_combinations = list(itertools.product(*param_values))
    
    logger.info(f"Total hyperparameter combinations: {len(all_combinations)}")
    
    # Optionally sample a subset
    if max_combinations and len(all_combinations) > max_combinations:
        random.seed(42)
        all_combinations = random.sample(all_combinations, max_combinations)
        logger.info(f"Sampled {max_combinations} combinations for search")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Run experiments
    results = []
    for i, combination in enumerate(all_combinations):
        hyperparams = dict(zip(param_names, combination))
        logger.info(f"\n{'='*60}")
        logger.info(f"Experiment {i+1}/{len(all_combinations)}")
        logger.info(f"{'='*60}")
        
        try:
            result = run_single_experiment(
                hyperparams=hyperparams,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                tokenizer=tokenizer,
                label_encoder=label_encoder,
                class_weights_tensor=class_weights_tensor,
                device=device,
                model_name=model_name,
                output_dir=output_dir,
                max_epochs=max_epochs,
                early_stopping_patience=early_stopping_patience,
            )
            results.append(result)
            
            # Save intermediate results
            with open(f"{output_dir}/grid_search_results.json", 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            results.append({
                'hyperparams': hyperparams,
                'error': str(e),
                'eval_f1_macro': 0,
            })
    
    # Sort by F1 macro
    results = sorted(results, key=lambda x: x.get('eval_f1_macro', 0), reverse=True)
    
    # Save final results
    with open(f"{output_dir}/grid_search_results_final.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    return results


def print_grid_search_summary(results: List[Dict[str, Any]], top_n: int = 10):
    """Print summary of grid search results."""
    print("\n" + "="*80)
    print("GRID SEARCH RESULTS SUMMARY")
    print("="*80)
    
    print(f"\nTop {min(top_n, len(results))} configurations by F1 Macro:\n")
    
    for i, result in enumerate(results[:top_n]):
        print(f"\n--- Rank {i+1} ---")
        print(f"F1 Macro: {result.get('eval_f1_macro', 0):.4f}")
        print(f"F1 Weighted: {result.get('eval_f1_weighted', 0):.4f}")
        print(f"Accuracy: {result.get('eval_accuracy', 0):.4f}")
        print(f"Training Time: {result.get('training_time_seconds', 0):.1f}s")
        print("Hyperparameters:")
        for k, v in result.get('hyperparams', {}).items():
            print(f"  - {k}: {v}")
    
    # Best configuration
    if results:
        best = results[0]
        print("\n" + "="*80)
        print("BEST CONFIGURATION")
        print("="*80)
        print(f"F1 Macro: {best.get('eval_f1_macro', 0):.4f}")
        print(f"Hyperparameters: {best.get('hyperparams', {})}")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main function to run grid search."""
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Set seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Paths
    base = Path('.')
    data_dir = base / 'rumorval' / 'traindev'
    rumoureval_data_dir = base / 'rumorval' / 'rumoureval-data'
    train_path = data_dir / 'rumoureval-subtaskA-train.json'
    dev_path = data_dir / 'rumoureval-subtaskA-dev.json'
    
    # Load data
    logger.info("Loading datasets...")
    train_df = load_rumourval(train_path)
    dev_df = load_rumourval(dev_path)
    
    logger.info(f"Train rows: {len(train_df)}, Dev rows: {len(dev_df)}")
    
    # Load full tweet content
    logger.info("Loading tweet content...")
    train_full = load_full_dataset(train_df, rumoureval_data_dir)
    dev_full = load_full_dataset(dev_df, rumoureval_data_dir)
    
    logger.info(f"Train with content: {len(train_full)}, Dev with content: {len(dev_full)}")
    
    # Prepare text pairs
    logger.info("Preparing text pairs...")
    train_prepared = prepare_text_pairs(train_full, max_context_tweets=2)
    dev_prepared = prepare_text_pairs(dev_full, max_context_tweets=2)
    
    # Add stance features
    logger.info("Adding stance features...")
    train_prepared['text_pair'] = train_prepared['text_pair'].apply(
        lambda x: add_stance_features(x[0], x[1])
    )
    dev_prepared['text_pair'] = dev_prepared['text_pair'].apply(
        lambda x: add_stance_features(x[0], x[1])
    )
    
    # Oversample minority classes
    logger.info("Oversampling minority classes...")
    train_prepared_oversampled = oversample_minority_classes(train_prepared, target_ratio=0.6)
    train_prepared_oversampled = train_prepared_oversampled.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)
    
    # Label encoding
    label_encoder = LabelEncoder()
    all_labels = pd.concat([train_prepared['label'], dev_prepared['label']])
    label_encoder.fit(all_labels)
    
    train_prepared_oversampled['label_encoded'] = label_encoder.transform(
        train_prepared_oversampled['label']
    )
    dev_prepared['label_encoded'] = label_encoder.transform(dev_prepared['label'])
    
    logger.info(f"Labels: {list(label_encoder.classes_)}")
    
    # Initialize tokenizer
    model_name = "vinai/bertweet-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    
    # Add special tokens
    stance_special_tokens = ['[QUERY_SIGNAL]', '[DENY_SIGNAL]', '[SUPPORT_SIGNAL]']
    tokenizer.add_special_tokens({'additional_special_tokens': stance_special_tokens})
    
    # Create datasets
    max_length = 130
    train_dataset = StanceDetectionDataset(
        text_pairs=train_prepared_oversampled['text_pair'].tolist(),
        labels=train_prepared_oversampled['label_encoded'].tolist(),
        tokenizer=tokenizer,
        max_length=max_length
    )
    val_dataset = StanceDetectionDataset(
        text_pairs=dev_prepared['text_pair'].tolist(),
        labels=dev_prepared['label_encoded'].tolist(),
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Validation dataset: {len(val_dataset)} samples")
    
    # Calculate class weights
    class_weights_tensor = calculate_class_weights(
        np.array(train_prepared_oversampled['label_encoded']),
        len(label_encoder.classes_)
    ).to(device)
    
    logger.info(f"Class weights: {class_weights_tensor}")
    
    # Run grid search
    logger.info("\n" + "="*60)
    logger.info("STARTING GRID SEARCH")
    logger.info("="*60)
    
    results = run_grid_search(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        label_encoder=label_encoder,
        class_weights_tensor=class_weights_tensor,
        device=device,
        param_grid=REDUCED_HYPERPARAMETER_GRID,
        model_name=model_name,
        output_dir="./grid_search_output",
        max_epochs=10,
        early_stopping_patience=3,
        max_combinations=50,  # Increased for expanded hyperparameter space
    )
    
    # Print summary
    print_grid_search_summary(results)
    
    return results


if __name__ == "__main__":
    results = main()
