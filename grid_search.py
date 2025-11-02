import random
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import CrossEntropyLoss
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from itertools import product

# --- Twitter-specific data augmentation ---
class TweetSpecificAugmenter:
    def __init__(self, prob=0.5):
        self.prob = prob
        print("✓ Tweet-specific augmenter initialized")
    def augment(self, text: str) -> str:
        words = text.split()
        augmented_words = []
        for word in words:
            if word.startswith('#') and random.random() < self.prob:
                if random.random() < 0.5:
                    word = word[1:]
                else:
                    word = word.replace('_', ' ')
            elif word.startswith('@') and random.random() < self.prob:
                word = random.choice(['@USER', '@user', '[USER]'])
            elif word.startswith('http') and random.random() < self.prob:
                word = random.choice(['[URL]', 'HTTPURL', '[LINK]'])
            elif word.isupper() and len(word) > 2 and random.random() < self.prob:
                word = word.title()
            augmented_words.append(word)
        result = ' '.join(augmented_words)
        if random.random() < self.prob / 2:
            result = result.encode('ascii', 'ignore').decode('ascii')
        return result

# --- Data loading and pipeline ---
def load_tweet_content(tweet_id: str, data_dir: Path):
    for event_dir in data_dir.iterdir():
        if not event_dir.is_dir():
            continue
        tweet_dir = event_dir / str(tweet_id)
        if not tweet_dir.exists():
            continue
        source_tweet_file = tweet_dir / "source-tweet" / f"{tweet_id}.json"
        if source_tweet_file.exists():
            with source_tweet_file.open('r', encoding='utf-8') as f:
                tweet_data = json.load(f)
                tweet_data['tweet_type'] = 'source'
                tweet_data['event'] = event_dir.name
                return tweet_data
        replies_dir = tweet_dir.parent / "replies"
        if replies_dir.exists():
            reply_file = replies_dir / f"{tweet_id}.json"
            if reply_file.exists():
                with reply_file.open('r', encoding='utf-8') as f:
                    tweet_data = json.load(f)
                    tweet_data['tweet_type'] = 'reply'
                    tweet_data['event'] = event_dir.name
                    return tweet_data
    for event_dir in data_dir.iterdir():
        if not event_dir.is_dir():
            continue
        for source_dir in event_dir.iterdir():
            if not source_dir.is_dir():
                continue
            replies_dir = source_dir / "replies"
            if not replies_dir.exists():
                continue
            reply_file = replies_dir / f"{tweet_id}.json"
            if reply_file.exists():
                with reply_file.open('r', encoding='utf-8') as f:
                    tweet_data = json.load(f)
                    tweet_data['tweet_type'] = 'reply'
                    tweet_data['event'] = event_dir.name
                    tweet_data['source_tweet_id'] = source_dir.name
                    return tweet_data
    return None

def create_full_dataset(labels_df: pd.DataFrame, rumoureval_data_dir: Path, augmenter=None) -> pd.DataFrame:
    records = []
    for idx, row in labels_df.iterrows():
        tweet_id = row['tweet_id']
        label = row['label']
        tweet_data = load_tweet_content(tweet_id, rumoureval_data_dir)
        if tweet_data:
            text = tweet_data.get('text', '')
            if augmenter is not None and text:
                text = augmenter.augment(text)
            record = {
                'tweet_id': tweet_id,
                'label': label,
                'text': text,
                'user_screen_name': tweet_data.get('user', {}).get('screen_name', ''),
                'user_name': tweet_data.get('user', {}).get('name', ''),
                'created_at': tweet_data.get('created_at', ''),
                'retweet_count': tweet_data.get('retweet_count', 0),
                'favorite_count': tweet_data.get('favorite_count', 0),
                'tweet_type': tweet_data.get('tweet_type', ''),
                'event': tweet_data.get('event', ''),
                'source_tweet_id': tweet_data.get('source_tweet_id', ''),
                'in_reply_to_status_id': tweet_data.get('in_reply_to_status_id', ''),
                'lang': tweet_data.get('lang', '')
            }
        else:
            record = {
                'tweet_id': tweet_id,
                'label': label,
                'text': '',
                'user_screen_name': '',
                'user_name': '',
                'created_at': '',
                'retweet_count': 0,
                'favorite_count': 0,
                'tweet_type': 'missing',
                'event': '',
                'source_tweet_id': '',
                'in_reply_to_status_id': '',
                'lang': ''
            }
        records.append(record)
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(labels_df)} tweets...")
    return pd.DataFrame(records)

# --- Data Preparation ---
base = Path('.')
data_dir = base / 'rumorval' / 'traindev'
train_path = data_dir / 'rumoureval-subtaskA-train.json'
dev_path = data_dir / 'rumoureval-subtaskA-dev.json'
rumoureval_data_dir = base / 'rumorval' / 'rumoureval-data'

train_df = pd.read_json(train_path, orient='index').reset_index().rename(columns={'index': 'tweet_id', 0: 'label'})
dev_df = pd.read_json(dev_path, orient='index').reset_index().rename(columns={'index': 'tweet_id', 0: 'label'})

augmenter = TweetSpecificAugmenter(prob=0.5)
print("Loading tweet content for training set with augmentation...")
train_full = create_full_dataset(train_df, rumoureval_data_dir, augmenter=augmenter)
print("Loading tweet content for dev set (no augmentation)...")
dev_full = create_full_dataset(dev_df, rumoureval_data_dir, augmenter=None)

# --- Prepare text pairs ---
def prepare_text_pairs(df):
    prepared_data = []
    for idx, row in df.iterrows():
        source_text = row.get('event_source_text', '') if pd.notna(row.get('event_source_text', '')) else ''
        reply_text = row['text'] if pd.notna(row['text']) else ''
        text_pair = f"{source_text} [SEP] {reply_text}"
        prepared_data.append({
            'text_pair': text_pair,
            'source_text': source_text,
            'reply_text': reply_text,
            'label': row['label'],
            'tweet_id': row['tweet_id']
        })
    return pd.DataFrame(prepared_data)


print("Preparing text pairs for training...")
train_prepared = prepare_text_pairs(train_full)
print("Preparing text pairs for validation...")
dev_prepared = prepare_text_pairs(dev_full)

# --- Debug: Print label distribution ---
print("\nTrain label distribution:")
print(train_prepared['label_encoded'].value_counts())
print("\nDev label distribution:")
print(dev_prepared['label_encoded'].value_counts())

# --- Label encoding ---
label_encoder = LabelEncoder()
all_labels = pd.concat([train_prepared['label'], dev_prepared['label']])
label_encoder.fit(all_labels)
train_prepared['label_encoded'] = label_encoder.transform(train_prepared['label'])
dev_prepared['label_encoded'] = label_encoder.transform(dev_prepared['label'])
num_labels = len(label_encoder.classes_)

# --- Dataset class ---
class StanceDetectionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=130):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

max_length = 130
model_name = "vinai/bertweet-base"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
train_dataset = StanceDetectionDataset(
    texts=train_prepared['text_pair'].tolist(),
    labels=train_prepared['label_encoded'].tolist(),
    tokenizer=tokenizer,
    max_length=max_length
)
val_dataset = StanceDetectionDataset(
    texts=dev_prepared['text_pair'].tolist(),
    labels=dev_prepared['label_encoded'].tolist(),
    tokenizer=tokenizer,
    max_length=max_length
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Class weights and WeightedTrainer ---
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_prepared['label_encoded']),
    y=train_prepared['label_encoded']
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fn = CrossEntropyLoss(weight=class_weights_tensor)
        loss = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# --- Metrics ---
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=0)
    accuracy = accuracy_score(labels, predictions)
    # Debug: print confusion matrix for first eval in each run
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, predictions)
    print("Confusion matrix:\n", cm)
    return {
        'accuracy': accuracy,
        'f1_weighted': f1,
        'precision_weighted': precision,
        'recall_weighted': recall,
    }

# --- Grid Search ---

# Expanded grid search parameters
param_grid = {
    'learning_rate': [2e-5, 3e-5, 5e-5],
    'per_device_train_batch_size': [8, 16],
    'num_train_epochs': [3, 4, 5, 6, 7, 8, 9, 10],
    'weight_decay': [0.0, 0.01, 0.1],
    'warmup_steps': [0, 250, 500],
    'max_grad_norm': [0.5, 1.0, 2.0],
    'gradient_accumulation_steps': [1, 2, 4],
}



best_params = None
best_f1 = 0.0
results = []

for lr, batch_size, epochs, weight_decay, warmup_steps, max_grad_norm, grad_accum_steps in product(
    param_grid['learning_rate'],
    param_grid['per_device_train_batch_size'],
    param_grid['num_train_epochs'],
    param_grid['weight_decay'],
    param_grid['warmup_steps'],
    param_grid['max_grad_norm'],
    param_grid['gradient_accumulation_steps']
):
    print(f"\n=== Training with lr={lr}, batch_size={batch_size}, epochs={epochs}, weight_decay={weight_decay}, warmup_steps={warmup_steps}, max_grad_norm={max_grad_norm}, grad_accum_steps={grad_accum_steps} ===")
    training_args = TrainingArguments(
        output_dir=f'./bertweet_stance_detection/grid_lr{lr}_bs{batch_size}_ep{epochs}_wd{weight_decay}_wu{warmup_steps}_mg{max_grad_norm}_ga{grad_accum_steps}',
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=16,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        logging_dir='./logs',
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        fp16=torch.cuda.is_available(),
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=lr,
        lr_scheduler_type="linear",
        report_to=None,
        max_grad_norm=max_grad_norm
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={i: label for i, label in enumerate(label_encoder.classes_)},
        label2id={label: i for i, label in enumerate(label_encoder.classes_)}
    ).to(device)
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    train_result = trainer.train()
    eval_results = trainer.evaluate()
    f1 = eval_results.get('f1_weighted', 0)
    print(f"Weighted F1: {f1:.4f}")
    results.append({'params': {
        'lr': lr,
        'batch_size': batch_size,
        'epochs': epochs,
        'weight_decay': weight_decay,
        'warmup_steps': warmup_steps,
        'max_grad_norm': max_grad_norm,
        'gradient_accumulation_steps': grad_accum_steps
    }, 'f1': f1})
    if f1 > best_f1:
        best_f1 = f1
        best_params = {
            'lr': lr,
            'batch_size': batch_size,
            'epochs': epochs,
            'weight_decay': weight_decay,
            'warmup_steps': warmup_steps,
            'max_grad_norm': max_grad_norm,
            'gradient_accumulation_steps': grad_accum_steps
        }
print("\n=== Grid Search Complete ===")
print(f"Best Weighted F1: {best_f1:.4f} with params: {best_params}")
print("All results:")
for r in results:
    print(f"Params: {r['params']}, Weighted F1: {r['f1']:.4f}")
