"""
Improved LLM Prompting Classifier for RumourEval Stance Detection
Fixes:
1. Label extraction that doesn't parse explanation text
2. Stricter prompts for single-word output
3. Fixed CoT with FINAL: marker
4. Fixed two-stage classification logic
5. Better prototypical example selection
"""

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
SAMPLE_SIZE = 100  # Set to None for full evaluation
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# =============================================================================
# PROMPT TEMPLATES (FIXED - Strict single-word output)
# =============================================================================

ZERO_SHOT_TEMPLATE = """<|system|>
You are a stance classifier. Classify the reply's stance toward the source tweet.
Output ONLY one lowercase word: support, deny, query, or comment.
No explanation. No punctuation. Just one word.<|end|>
<|user|>
Source Tweet: {source_text}

Reply Tweet: {reply_text}

Stance:<|end|>
<|assistant|>
"""

FEW_SHOT_TEMPLATE = """<|system|>
You are a stance classifier. Output ONLY one lowercase word: support, deny, query, or comment.<|end|>
<|user|>
Examples:

Source: {ex1_source}
Reply: {ex1_reply}
Stance: {ex1_label}

Source: {ex2_source}
Reply: {ex2_reply}
Stance: {ex2_label}

Source: {ex3_source}
Reply: {ex3_reply}
Stance: {ex3_label}

Source: {ex4_source}
Reply: {ex4_reply}
Stance: {ex4_label}

Now classify:
Source: {source_text}
Reply: {reply_text}

Stance:<|end|>
<|assistant|>
"""

COT_TEMPLATE = """<|system|>
You are a stance classifier. Analyze the reply's stance toward the source tweet.
Think step by step, then on the LAST line write exactly: FINAL: [label]
where [label] is one of: support, deny, query, comment<|end|>
<|user|>
Source Tweet: {source_text}

Reply Tweet: {reply_text}

Analysis:<|end|>
<|assistant|>
"""

STAGE1_TEMPLATE = """<|system|>
Determine if this reply takes a clear stance (agrees, disagrees, or questions) OR is just a neutral comment.
Output ONLY one word: stance OR comment<|end|>
<|user|>
Source: {source_text}
Reply: {reply_text}

Type:<|end|>
<|assistant|>
"""

STAGE2_TEMPLATE = """<|system|>
This reply takes a stance. Classify as:
- support (agrees with source)
- deny (disagrees with source)
- query (questions the source)
Output ONLY one word.<|end|>
<|user|>
Source: {source_text}
Reply: {reply_text}

Stance:<|end|>
<|assistant|>
"""


# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================

def load_rumourval(path: Path) -> pd.DataFrame:
    """Load RumourEval dataset from JSON."""
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    records = [{'tweet_id': tid, 'label': label} for tid, label in data.items()]
    return pd.DataFrame(records)


def load_tweet_content(tweet_id: str, data_dir: Path) -> Optional[Dict]:
    """Load tweet content by searching through event directories."""
    for event_dir in data_dir.iterdir():
        if not event_dir.is_dir():
            continue
        
        # Check as source tweet
        tweet_dir = event_dir / str(tweet_id)
        if tweet_dir.exists():
            source_file = tweet_dir / "source-tweet" / f"{tweet_id}.json"
            if source_file.exists():
                with source_file.open('r', encoding='utf-8') as f:
                    data = json.load(f)
                    data['tweet_type'] = 'source'
                    data['event'] = event_dir.name
                    return data
        
        # Check in replies
        for source_dir in event_dir.iterdir():
            if not source_dir.is_dir():
                continue
            reply_file = source_dir / "replies" / f"{tweet_id}.json"
            if reply_file.exists():
                with reply_file.open('r', encoding='utf-8') as f:
                    data = json.load(f)
                    data['tweet_type'] = 'reply'
                    data['event'] = event_dir.name
                    data['source_tweet_id'] = source_dir.name
                    return data
    return None


def load_source_tweet_text(event: str, source_id: str, data_dir: Path) -> str:
    """Load source tweet text for an event."""
    if not event or not source_id:
        return ""
    source_file = data_dir / event / source_id / "source-tweet" / f"{source_id}.json"
    if source_file.exists():
        try:
            with source_file.open('r', encoding='utf-8') as f:
                return json.load(f).get('text', '')
        except (json.JSONDecodeError, KeyError):
            pass
    return ""


def create_full_dataset(labels_df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Create dataset with tweet content and source text."""
    records = []
    for idx, row in labels_df.iterrows():
        tweet_data = load_tweet_content(row['tweet_id'], data_dir)
        
        if tweet_data:
            # Get source text
            if tweet_data['tweet_type'] == 'source':
                source_text = tweet_data.get('text', '')
            else:
                source_text = load_source_tweet_text(
                    tweet_data.get('event', ''),
                    tweet_data.get('source_tweet_id', ''),
                    data_dir
                )
            
            records.append({
                'tweet_id': row['tweet_id'],
                'label': row['label'],
                'text': tweet_data.get('text', ''),
                'event_source_text': source_text,
                'tweet_type': tweet_data['tweet_type'],
                'event': tweet_data.get('event', '')
            })
        else:
            records.append({
                'tweet_id': row['tweet_id'],
                'label': row['label'],
                'text': '',
                'event_source_text': '',
                'tweet_type': 'missing',
                'event': ''
            })
        
        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1}/{len(labels_df)} tweets...")
    
    return pd.DataFrame(records)


# =============================================================================
# LABEL EXTRACTION (FIXED - Don't parse explanation text)
# =============================================================================

def extract_label(prediction_text: str) -> str:
    """
    Extract label by looking at FIRST word only.
    Do NOT parse explanation text that follows.
    """
    text_lower = prediction_text.lower().strip()
    
    # Remove common explanation delimiters and take first part only
    for delimiter in [' - ', ' – ', ': ', '\n', '. ', ', ', '(']:
        if delimiter in text_lower:
            text_lower = text_lower.split(delimiter)[0].strip()
            break
    
    # Get first word
    first_word = text_lower.split()[0] if text_lower.split() else ''
    first_word = first_word.strip('.,!?;:"\'-')
    
    # Exact match on first word (highest priority)
    if first_word in ['comment', 'comments', 'commenting']:
        return 'comment'
    if first_word in ['support', 'supports', 'supporting']:
        return 'support'
    if first_word in ['deny', 'denies', 'denying', 'denial']:
        return 'deny'
    if first_word in ['query', 'queries', 'querying', 'question', 'questioning']:
        return 'query'
    
    # Check if label appears anywhere in truncated text
    if 'support' in text_lower and 'deny' not in text_lower:
        return 'support'
    if 'deny' in text_lower or 'deni' in text_lower:
        return 'deny'
    if 'query' in text_lower or 'question' in text_lower:
        return 'query'
    if 'comment' in text_lower:
        return 'comment'
    
    # Default to comment (majority class)
    return 'comment'


def parse_cot_output(output: str) -> str:
    """Extract classification from CoT output looking for FINAL: marker."""
    text_lower = output.lower()
    
    # Look for explicit FINAL: marker
    if 'final:' in text_lower:
        final_part = text_lower.split('final:')[-1].strip()
        first_word = final_part.split()[0] if final_part.split() else ''
        first_word = first_word.strip('.,!?;:"\'-')
        
        for label in ['support', 'deny', 'query', 'comment']:
            if first_word.startswith(label[:4]):
                return label
    
    # Look for "classification:" pattern
    if 'classification:' in text_lower:
        final_part = text_lower.split('classification:')[-1].strip()
        return extract_label(final_part)
    
    # Look for "stance is" pattern
    if 'stance is' in text_lower:
        final_part = text_lower.split('stance is')[-1].strip()
        return extract_label(final_part)
    
    # Last resort: check last line
    lines = [l.strip() for l in text_lower.split('\n') if l.strip()]
    if lines:
        return extract_label(lines[-1])
    
    return extract_label(text_lower)


# =============================================================================
# FEW-SHOT EXAMPLE SELECTION (Prototypical)
# =============================================================================

def get_best_few_shot_examples(df: pd.DataFrame, n_per_class: int = 1) -> List[Dict]:
    """Select clear, prototypical examples using keyword matching."""
    examples = []
    
    # Keywords that indicate clear stance
    indicators = {
        'support': ['agree', 'true', 'correct', 'exactly', 'yes', 'right', 'confirmed'],
        'deny': ['false', 'fake', 'wrong', 'lie', 'hoax', 'not true', 'nonsense', 'bs'],
        'query': [r'\?', 'really', 'source', 'evidence', 'where', 'how do you know', 'proof'],
        'comment': []  # Will use examples WITHOUT stance indicators
    }
    
    stance_words = indicators['support'] + indicators['deny'] + indicators['query']
    
    for label in ['support', 'deny', 'query', 'comment']:
        subset = df[(df['label'] == label) & 
                   (df['text'] != '') & 
                   (df['event_source_text'] != '')]
        
        if len(subset) == 0:
            continue
        
        if label == 'comment':
            # For comment: prefer examples WITHOUT stance indicators
            mask = ~subset['text'].str.lower().str.contains(
                '|'.join(stance_words), na=False, regex=True
            )
            filtered = subset[mask] if mask.any() else subset
        else:
            # For stance classes: prefer examples WITH their indicators
            mask = subset['text'].str.lower().str.contains(
                '|'.join(indicators[label]), na=False, regex=True
            )
            filtered = subset[mask] if mask.any() else subset
        
        # Prefer shorter examples (clearer)
        filtered = filtered.copy()
        filtered['_len'] = filtered['text'].str.len()
        filtered = filtered[filtered['_len'] < 200].sort_values('_len')
        
        if len(filtered) >= n_per_class:
            selected = filtered.head(n_per_class)
        else:
            selected = subset.sample(n=min(n_per_class, len(subset)), random_state=RANDOM_SEED)
        
        examples.extend(selected.to_dict('records'))
    
    return examples


def get_simple_few_shot_examples(df: pd.DataFrame, n_per_class: int = 1) -> List[Dict]:
    """Fallback: randomly sample balanced examples."""
    examples = []
    for label in ['support', 'deny', 'query', 'comment']:
        subset = df[(df['label'] == label) & (df['text'] != '') & (df['event_source_text'] != '')]
        if len(subset) >= n_per_class:
            samples = subset.sample(n=n_per_class, random_state=RANDOM_SEED)
            examples.extend(samples.to_dict('records'))
    return examples


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(model_name: str):
    """Load model with 4-bit NF4 quantization."""
    print(f"Loading model: {model_name}")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    
    print(f"✓ Model loaded on {model.device}")
    return model, tokenizer


# =============================================================================
# INFERENCE FUNCTIONS
# =============================================================================

def generate_prediction(model, tokenizer, prompt: str, max_new_tokens: int = 10) -> str:
    """Generate prediction from LLM."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
            use_cache=False
        )
    
    input_length = inputs['input_ids'].shape[1]
    generated_tokens = outputs[0][input_length:]
    prediction = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    
    return prediction


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def evaluate_zero_shot(model, tokenizer, test_df: pd.DataFrame, sample_size: Optional[int] = None):
    """Zero-shot evaluation."""
    print("\n" + "=" * 60)
    print("ZERO-SHOT EVALUATION")
    print("=" * 60)
    
    test_subset = test_df.sample(n=min(sample_size, len(test_df)), random_state=RANDOM_SEED) if sample_size else test_df
    test_subset = test_subset[(test_subset['text'] != '') & (test_subset['event_source_text'] != '')]
    
    predictions, raw_outputs = [], []
    
    for _, row in tqdm(test_subset.iterrows(), total=len(test_subset), desc="Zero-shot"):
        prompt = ZERO_SHOT_TEMPLATE.format(
            source_text=row['event_source_text'][:500],
            reply_text=row['text'][:300]
        )
        raw_output = generate_prediction(model, tokenizer, prompt, max_new_tokens=5)
        predictions.append(extract_label(raw_output))
        raw_outputs.append(raw_output)
    
    return predictions, raw_outputs, test_subset


def evaluate_few_shot(model, tokenizer, test_df: pd.DataFrame, 
                      few_shot_examples: List[Dict], sample_size: Optional[int] = None):
    """Few-shot evaluation with prototypical examples."""
    print("\n" + "=" * 60)
    print("FEW-SHOT EVALUATION")
    print("=" * 60)
    
    test_subset = test_df.sample(n=min(sample_size, len(test_df)), random_state=RANDOM_SEED) if sample_size else test_df
    test_subset = test_subset[(test_subset['text'] != '') & (test_subset['event_source_text'] != '')]
    
    predictions, raw_outputs = [], []
    
    for _, row in tqdm(test_subset.iterrows(), total=len(test_subset), desc="Few-shot"):
        prompt = FEW_SHOT_TEMPLATE.format(
            ex1_source=few_shot_examples[0]['event_source_text'][:200],
            ex1_reply=few_shot_examples[0]['text'][:150],
            ex1_label=few_shot_examples[0]['label'],
            ex2_source=few_shot_examples[1]['event_source_text'][:200],
            ex2_reply=few_shot_examples[1]['text'][:150],
            ex2_label=few_shot_examples[1]['label'],
            ex3_source=few_shot_examples[2]['event_source_text'][:200],
            ex3_reply=few_shot_examples[2]['text'][:150],
            ex3_label=few_shot_examples[2]['label'],
            ex4_source=few_shot_examples[3]['event_source_text'][:200],
            ex4_reply=few_shot_examples[3]['text'][:150],
            ex4_label=few_shot_examples[3]['label'],
            source_text=row['event_source_text'][:500],
            reply_text=row['text'][:300]
        )
        raw_output = generate_prediction(model, tokenizer, prompt, max_new_tokens=5)
        predictions.append(extract_label(raw_output))
        raw_outputs.append(raw_output)
    
    return predictions, raw_outputs, test_subset


def evaluate_cot(model, tokenizer, test_df: pd.DataFrame, sample_size: Optional[int] = None):
    """Chain-of-Thought evaluation."""
    print("\n" + "=" * 60)
    print("CHAIN-OF-THOUGHT EVALUATION")
    print("=" * 60)
    
    test_subset = test_df.sample(n=min(sample_size, len(test_df)), random_state=RANDOM_SEED) if sample_size else test_df
    test_subset = test_subset[(test_subset['text'] != '') & (test_subset['event_source_text'] != '')]
    
    predictions, raw_outputs = [], []
    
    for _, row in tqdm(test_subset.iterrows(), total=len(test_subset), desc="CoT"):
        prompt = COT_TEMPLATE.format(
            source_text=row['event_source_text'][:500],
            reply_text=row['text'][:300]
        )
        raw_output = generate_prediction(model, tokenizer, prompt, max_new_tokens=150)
        predictions.append(parse_cot_output(raw_output))
        raw_outputs.append(raw_output)
    
    return predictions, raw_outputs, test_subset


def evaluate_two_stage(model, tokenizer, test_df: pd.DataFrame, sample_size: Optional[int] = None):
    """Two-stage classification: Comment vs Stance → S/D/Q."""
    print("\n" + "=" * 60)
    print("TWO-STAGE CLASSIFICATION EVALUATION")
    print("=" * 60)
    
    test_subset = test_df.sample(n=min(sample_size, len(test_df)), random_state=RANDOM_SEED) if sample_size else test_df
    test_subset = test_subset[(test_subset['text'] != '') & (test_subset['event_source_text'] != '')]
    
    predictions, raw_outputs = [], []
    
    for _, row in tqdm(test_subset.iterrows(), total=len(test_subset), desc="Two-Stage"):
        # Stage 1: Comment vs Stance
        prompt1 = STAGE1_TEMPLATE.format(
            source_text=row['event_source_text'][:500],
            reply_text=row['text'][:300]
        )
        stage1_out = generate_prediction(model, tokenizer, prompt1, max_new_tokens=5).lower().strip()
        
        # Parse Stage 1 output
        if stage1_out.startswith('comment') or 'comment' in stage1_out.split()[0] if stage1_out else False:
            predictions.append('comment')
            raw_outputs.append(f"S1:{stage1_out}")
            continue
        
        # Stage 2: Classify S/D/Q
        prompt2 = STAGE2_TEMPLATE.format(
            source_text=row['event_source_text'][:500],
            reply_text=row['text'][:300]
        )
        stage2_out = generate_prediction(model, tokenizer, prompt2, max_new_tokens=5)
        
        label = extract_label(stage2_out)
        # If stage2 returns comment (shouldn't happen), default to support
        if label == 'comment':
            label = 'support'
        
        predictions.append(label)
        raw_outputs.append(f"S1:{stage1_out}|S2:{stage2_out}")
    
    return predictions, raw_outputs, test_subset


def evaluate_performance(y_true: List[str], y_pred: List[str], 
                        raw_outputs: List[str], method_name: str) -> float:
    """Calculate and display metrics."""
    print(f"\n{'=' * 60}")
    print(f"{method_name} RESULTS")
    print(f"{'=' * 60}")
    
    labels = ['support', 'deny', 'query', 'comment']
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=labels, 
                               target_names=['Support', 'Deny', 'Query', 'Comment'], 
                               zero_division=0))
    
    macro_f1 = f1_score(y_true, y_pred, average='macro', labels=labels)
    print(f"\n*** Macro F1 Score: {macro_f1:.4f} ***")
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    print("              Pred:  S    D    Q    C")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    for i, label in enumerate(['Support', 'Deny  ', 'Query ', 'Comment']):
        print(f"True {label}", cm[i])
    
    # Prediction distribution
    print("\nPrediction Distribution:")
    pred_counts = pd.Series(y_pred).value_counts()
    for label in labels:
        count = pred_counts.get(label, 0)
        print(f"  {label:8s}: {count:3d} ({100 * count / len(y_pred):5.1f}%)")
    
    # Failure analysis
    print("\n" + "=" * 60)
    print("FAILURE MODE ANALYSIS")
    print("=" * 60)
    
    comment_ratio = sum(1 for p in y_pred if p == 'comment') / len(y_pred)
    print(f"\n1. Comment prediction rate: {comment_ratio:.1%}")
    
    print("\n2. Per-class recall:")
    for label in ['support', 'deny', 'query']:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        total = sum(1 for t in y_true if t == label)
        if total > 0:
            print(f"   {label:8s}: {100 * tp / total:5.1f}% ({tp}/{total})")
    
    print("\n3. Sample errors:")
    shown = 0
    for t, p, out in zip(y_true, y_pred, raw_outputs):
        if t != p and shown < 3:
            print(f"\n   True: {t:8s} | Pred: {p:8s}")
            print(f"   Output: '{out[:80]}'")
            shown += 1
    
    return macro_f1


# =============================================================================
# MAIN
# =============================================================================

def main():
    # Paths
    base = Path('.')
    data_dir = base / 'rumorval' / 'traindev'
    rumoureval_data_dir = base / 'rumorval' / 'rumoureval-data'
    
    # Load labels
    print("Loading datasets...")
    train_df = load_rumourval(data_dir / 'rumoureval-subtaskA-train.json')
    dev_df = load_rumourval(data_dir / 'rumoureval-subtaskA-dev.json')
    
    print(f"Train: {len(train_df)}, Dev: {len(dev_df)}")
    print("\nLabel distribution:")
    print(dev_df['label'].value_counts())
    
    # Load full content
    print("\nLoading tweet content...")
    train_full = create_full_dataset(train_df, rumoureval_data_dir)
    dev_full = create_full_dataset(dev_df, rumoureval_data_dir)
    
    # Load model
    model, tokenizer = load_model(MODEL_NAME)
    
    # Get few-shot examples
    print("\nSelecting prototypical few-shot examples...")
    few_shot_examples = get_best_few_shot_examples(train_full, n_per_class=1)
    if len(few_shot_examples) < 4:
        print("⚠️ Using simple selection fallback...")
        few_shot_examples = get_simple_few_shot_examples(train_full, n_per_class=1)
    
    print(f"Selected {len(few_shot_examples)} examples:")
    for ex in few_shot_examples:
        print(f"  {ex['label']}: {ex['text'][:60]}...")
    
    results = {}
    
    # Zero-Shot
    start = time.time()
    preds, outputs, subset = evaluate_zero_shot(model, tokenizer, dev_full, SAMPLE_SIZE)
    y_true = subset['label'].tolist()
    results['zero_shot'] = evaluate_performance(y_true, preds, outputs, "Zero-Shot")
    print(f"⏱️ {time.time() - start:.1f}s")
    
    # Few-Shot
    start = time.time()
    preds, outputs, subset = evaluate_few_shot(model, tokenizer, dev_full, few_shot_examples, SAMPLE_SIZE)
    y_true = subset['label'].tolist()
    results['few_shot'] = evaluate_performance(y_true, preds, outputs, "Few-Shot")
    print(f"⏱️ {time.time() - start:.1f}s")
    
    # Chain-of-Thought
    start = time.time()
    preds, outputs, subset = evaluate_cot(model, tokenizer, dev_full, SAMPLE_SIZE)
    y_true = subset['label'].tolist()
    results['cot'] = evaluate_performance(y_true, preds, outputs, "Chain-of-Thought")
    print(f"⏱️ {time.time() - start:.1f}s")
    
    # Two-Stage
    start = time.time()
    preds, outputs, subset = evaluate_two_stage(model, tokenizer, dev_full, SAMPLE_SIZE)
    y_true = subset['label'].tolist()
    results['two_stage'] = evaluate_performance(y_true, preds, outputs, "Two-Stage")
    print(f"⏱️ {time.time() - start:.1f}s")
    
    # Summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"\n{'Method':<20} {'Macro F1':>10}")
    print("-" * 35)
    for method, f1 in results.items():
        print(f"{method:<20} {f1:>10.4f}")
    
    best = max(results, key=results.get)
    print(f"\n🏆 Best: {best} (F1: {results[best]:.4f})")
    
    # Save
    with open('prompting_results_improved.json', 'w') as f:
        json.dump({
            'model': MODEL_NAME,
            'sample_size': SAMPLE_SIZE,
            'results': {k: float(v) for k, v in results.items()}
        }, f, indent=2)
    print("\n✓ Results saved to prompting_results_improved.json")


if __name__ == "__main__":
    main()
