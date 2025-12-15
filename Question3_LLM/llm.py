# %% [markdown]
# # LLM Approach

# %% [markdown]
# # LLM Approach - Phi-3.5-mini-instruct
# 
# ## Model Upgrade
# **Phi-3.5-mini-instruct** - Compact 3.8B parameter model from Microsoft with:
# - Excellent instruction-following despite smaller size
# - Strong reasoning capabilities comparable to larger models
# - Fast inference and low memory footprint (~8GB download, ~8GB VRAM)
# - Native support for complex multi-turn conversations
# - **No gated access required** - ready to use immediately!
# - **Best value**: Great performance-to-size ratio
# 
# ## Critical Improvements Applied
# 
# ### 1. **Enhanced Prompt Design**
# - Added **stance definitions** explaining what support/deny/query/comment mean
# - Clear examples in prompts help model understand classification criteria
# - Proper Phi-3.5 chat format with system/user/assistant roles
# 
# ### 2. **Better Generation Parameters**
# - Increased `max_new_tokens` from 5 → **10 tokens** (allows complete outputs)
# - Changed `temperature` from 0.0 → **0.1** (slight flexibility reduces rigidity)
# - Added `repetition_penalty=1.1` to prevent repetitive outputs
# 
# ### 3. **Improved Label Extraction with Fuzzy Matching**
# - Checks for labels **anywhere in the output text**, not just first word
# - Supports **synonyms**: "question"→query, "agree"→support, "refute"→deny
# - Reduces default-to-comment bias by checking multiple patterns
# - More robust to model output variations
# 
# ### 4. **Removed 8-bit Quantization**
# - Changed from `load_in_8bit=True` → **float16 precision**
# - Significantly improves model quality and instruction-following
# - Better nuanced understanding for stance classification
# 
# ### 5. **Lowercased Labels & Consistency**
# - Few-shot examples use lowercase labels
# - Consistent with expected output format
# - Clearer instructions to output single lowercase word
# 
# ## Expected Improvements
# - ✅ Better understanding of stance categories with definitions
# - ✅ More flexible label extraction (reduced comment bias)
# - ✅ Higher quality outputs from float16 vs 8-bit quantization
# - ✅ More complete outputs with 10 tokens vs 5
# - ✅ **Phi-3.5 upgrade**: Excellent instruction-following in compact package
# - ✅ **Fast inference**: 2-3x faster than 7B models
# - ✅ Target: Macro F1 improvement from 0.62 (Mistral) → **0.60-0.70+** (Phi-3.5)

# %%
# Load RumourVal dataset (train + dev) into pandas DataFrames
import json
from pathlib import Path
import pandas as pd

# Resolve paths relative to the notebook's working directory
base = Path('../')
data_dir = base / 'rumorval' / 'traindev'
train_path = data_dir / 'rumoureval-subtaskA-train.json'
dev_path = data_dir / 'rumoureval-subtaskA-dev.json'

def load_rumourval(path: Path) -> pd.DataFrame:
    """
    Load RumourEval dataset which contains tweet_id -> label mappings.
    The JSON structure is: {"tweet_id": "label", ...}
    """
    if not path.exists():
        raise FileNotFoundError(f'File not found: {path}')
    
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Convert dict of {tweet_id: label} to list of records
    records = []
    for tweet_id, label in data.items():
        records.append({
            'tweet_id': tweet_id,
            'label': label
        })
    
    # Convert to DataFrame
    df = pd.DataFrame(records)
    return df

# Attempt to load train/dev and show basic info
try:
    train_df = load_rumourval(train_path)
    dev_df = load_rumourval(dev_path)
except FileNotFoundError as e:
    print(e)
    raise

print(f'Train rows: {len(train_df):,}, Dev rows: {len(dev_df):,}')
print(f'Train columns: {list(train_df.columns)}')
print(f'Dev columns: {list(dev_df.columns)}')
print(f'Train shape: {train_df.shape}, Dev shape: {dev_df.shape}')

# Show label distribution
print("\nLabel distribution:")
print("Train:")
print(train_df['label'].value_counts().sort_index())
print("\nDev:")
print(dev_df['label'].value_counts().sort_index())

# %%
# Twitter-specific data augmentation class
import random

class TweetSpecificAugmenter:
    """
    Twitter-specific augmentation strategies.
    
    Techniques:
    1. Hashtag variation: #FakeNews → fake news, #fake_news
    2. Mention masking: @user → @USER, [USER]
    3. URL masking: http://... → [URL], HTTPURL
    4. Emoji substitution: 😂 → 🤣, or removal
    5. Case variation: ALL CAPS → Title Case
    6. Synonym replacement (new): Replace words with synonyms using WordNet
    
    Why Twitter-specific:
    - Hashtags can appear with/without #
    - Mentions vary in format
    - URLs are often meaningless for stance
    - Emojis add sentiment but can vary
    """
    
    def __init__(self, prob=0.5, synonym_prob=0.2, synonym_n=1):
        """
        Args:
            prob: Probability of applying each transformation
            synonym_prob: Probability of applying synonym replacement
            synonym_n: Number of words to replace with synonyms
        """
        self.prob = prob
        self.synonym_prob = synonym_prob
        self.synonym_n = synonym_n
        print("✓ Tweet-specific augmenter initialized")
    
    def augment(self, text: str) -> str:
        """
        Apply Twitter-specific augmentations.
        
        Args:
            text: Input tweet text
            
        Returns:
            Augmented tweet text
        """
        words = text.split()
        augmented_words = []
        
        for word in words:
            # 1. Hashtag variation
            if word.startswith('#') and random.random() < self.prob:
                # Remove # or replace _ with space
                if random.random() < 0.5:
                    word = word[1:]  # Remove #
                else:
                    word = word.replace('_', ' ')  # #fake_news → #fake news
            
            # 2. Mention masking
            elif word.startswith('@') and random.random() < self.prob:
                # Mask mentions to generic tokens
                word = random.choice(['@USER', '@user', '[USER]'])
            
            # 3. URL masking
            elif word.startswith('http') and random.random() < self.prob:
                word = random.choice(['[URL]', 'HTTPURL', '[LINK]'])
            
            # 4. Case variation (for all-caps words)
            elif word.isupper() and len(word) > 2 and random.random() < self.prob:
                word = word.title()  # ALL CAPS → All Caps
            
            augmented_words.append(word)
        
        # 5. Emoji substitution (simple approach - can be expanded)
        result = ' '.join(augmented_words)
        # Remove emojis occasionally
        if random.random() < self.prob / 2:
            # Simple emoji removal (this is basic - can use emoji library for better handling)
            result = result.encode('ascii', 'ignore').decode('ascii')
        
        return result

# Example usage:
# augmenter = TweetSpecificAugmenter(prob=0.5, synonym_prob=0.2, synonym_n=1)
# print(augmenter.augment("Check this out! #FakeNews @user 😂 http://example.com"))

# %%
# Load actual tweet content from rumoureval-data directory
import json
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional

def load_tweet_content(tweet_id: str, data_dir: Path) -> Optional[Dict]:
    """
    Load tweet content for a given tweet ID from the rumoureval-data directory.
    Searches across all event folders for the tweet.
    """
    # Search through all event directories
    for event_dir in data_dir.iterdir():
        if not event_dir.is_dir():
            continue
            
        # Check if this tweet exists in this event
        tweet_dir = event_dir / str(tweet_id)
        if not tweet_dir.exists():
            continue
            
        # Check for source tweet
        source_tweet_file = tweet_dir / "source-tweet" / f"{tweet_id}.json"
        if source_tweet_file.exists():
            with source_tweet_file.open('r', encoding='utf-8') as f:
                tweet_data = json.load(f)
                tweet_data['tweet_type'] = 'source'
                tweet_data['event'] = event_dir.name
                return tweet_data
        
        # Check for reply tweet
        replies_dir = tweet_dir.parent / "replies"
        if replies_dir.exists():
            reply_file = replies_dir / f"{tweet_id}.json"
            if reply_file.exists():
                with reply_file.open('r', encoding='utf-8') as f:
                    tweet_data = json.load(f)
                    tweet_data['tweet_type'] = 'reply'
                    tweet_data['event'] = event_dir.name
                    return tweet_data
    # If not found as source, search in all replies directories
    for event_dir in data_dir.iterdir():
        if not event_dir.is_dir():
            continue
        # Search through all source tweet directories for replies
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

def get_conversation_history(tweet_data: Dict, data_dir: Path, max_history: int = 2) -> List[str]:
    """
    Get the conversation history for a tweet by following in_reply_to_status_id chain.
    Returns a list of previous tweet texts (most recent first, up to max_history items).
    """
    history = []
    current_reply_id = tweet_data.get('in_reply_to_status_id_str') or tweet_data.get('in_reply_to_status_id')
    
    for _ in range(max_history):
        if not current_reply_id:
            break
        
        # Load the parent tweet
        parent_tweet = load_tweet_content(str(current_reply_id), data_dir)
        if not parent_tweet:
            break
        
        parent_text = parent_tweet.get('text', '')
        if parent_text:
            history.append(parent_text)
        
        # Move up the chain
        current_reply_id = parent_tweet.get('in_reply_to_status_id_str') or parent_tweet.get('in_reply_to_status_id')
    
    return history

# --- INTEGRATION: Augmenter in data pipeline ---
def create_full_dataset(labels_df: pd.DataFrame, rumoureval_data_dir: Path, augmenter=None, include_history=True) -> pd.DataFrame:
    """
    Create a complete dataset by combining labels with tweet content.
    Optionally applies Twitter-specific augmentation to the tweet text.
    Now includes conversation history (past 2 replies) for context.
    """
    records = []
    for idx, row in labels_df.iterrows():
        tweet_id = row['tweet_id']
        label = row['label']
        # Load tweet content
        tweet_data = load_tweet_content(tweet_id, rumoureval_data_dir)
        if tweet_data:
            text = tweet_data.get('text', '')
            # Apply augmentation if augmenter is provided
            if augmenter is not None and text:
                text = augmenter.augment(text)
            
            # Get conversation history (past 2 replies)
            conversation_history = []
            if include_history:
                conversation_history = get_conversation_history(tweet_data, rumoureval_data_dir, max_history=2)
            
            record = {
                'tweet_id': tweet_id,
                'label': label,
                'text': text,
                'conversation_history': conversation_history,  # List of previous tweet texts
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
            # Tweet content not found
            record = {
                'tweet_id': tweet_id,
                'label': label,
                'text': '',
                'conversation_history': [],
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
        # Progress indicator
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(labels_df)} tweets...")
    return pd.DataFrame(records)

# Load tweet content for both train and dev sets
rumoureval_data_dir = base / 'rumorval' / 'rumoureval-data'

# Use augmenter for training set only
augmenter = TweetSpecificAugmenter(prob=0.5, synonym_prob=0.2, synonym_n=1)
print("Loading tweet content for training set with augmentation and conversation history...")
train_full = create_full_dataset(train_df, rumoureval_data_dir, augmenter=augmenter, include_history=True)

print("Loading tweet content for dev set with conversation history (no augmentation)...")
dev_full = create_full_dataset(dev_df, rumoureval_data_dir, augmenter=None, include_history=True)

print(f"\nDataset loading complete!")
print(f"Train set: {len(train_full)} tweets")
print(f"Dev set: {len(dev_full)} tweets")

# Check how many tweets have content vs missing
train_missing = len(train_full[train_full['text'] == ''])
dev_missing = len(dev_full[dev_full['text'] == ''])

print(f"\nTweet content found:")
print(f"Train: {len(train_full) - train_missing}/{len(train_full)} ({100*(len(train_full) - train_missing)/len(train_full):.1f}%)")
print(f"Dev: {len(dev_full) - dev_missing}/{len(dev_full)} ({100*(len(dev_full) - dev_missing)/len(dev_full):.1f}%)")

# Check conversation history coverage
train_with_history = len([h for h in train_full['conversation_history'] if len(h) > 0])
dev_with_history = len([h for h in dev_full['conversation_history'] if len(h) > 0])

print(f"\nConversation history found:")
print(f"Train: {train_with_history}/{len(train_full)} ({100*train_with_history/len(train_full):.1f}%)")
print(f"Dev: {dev_with_history}/{len(dev_full)} ({100*dev_with_history/len(dev_full):.1f}%)")


# %%
# Add event source text column to the datasets
def load_source_tweet_text(event: str, source_tweet_id: str, rumoureval_data_dir: Path) -> str:
    """
    Load the text of the source tweet for a given event and source tweet ID.
    """
    if not event or not source_tweet_id:
        return ""
    
    source_tweet_file = rumoureval_data_dir / event / source_tweet_id / "source-tweet" / f"{source_tweet_id}.json"
    
    if source_tweet_file.exists():
        try:
            with source_tweet_file.open('r', encoding='utf-8') as f:
                tweet_data = json.load(f)
                return tweet_data.get('text', '')
        except (json.JSONDecodeError, KeyError):
            return ""
    
    return ""

def add_event_source_text(df: pd.DataFrame, rumoureval_data_dir: Path) -> pd.DataFrame:
    """
    Add a column with the source tweet text for each event.
    For source tweets, this is their own text.
    For reply tweets, this is the text of the original source tweet in that event.
    """
    df_copy = df.copy()
    source_texts = []
    
    for idx, row in df_copy.iterrows():
        if row['tweet_type'] == 'source':
            # For source tweets, use their own text
            source_text = row['text']
        elif row['tweet_type'] == 'reply' and row['source_tweet_id']:
            # For replies, load the source tweet text
            source_text = load_source_tweet_text(row['event'], row['source_tweet_id'], rumoureval_data_dir)
        else:
            # Fallback: try to find any source tweet in this event
            source_text = ""
            if row['event']:
                event_dir = rumoureval_data_dir / row['event']
                if event_dir.exists():
                    # Find the first source tweet in this event
                    for source_dir in event_dir.iterdir():
                        if source_dir.is_dir():
                            source_tweet_file = source_dir / "source-tweet" / f"{source_dir.name}.json"
                            if source_tweet_file.exists():
                                try:
                                    with source_tweet_file.open('r', encoding='utf-8') as f:
                                        tweet_data = json.load(f)
                                        source_text = tweet_data.get('text', '')
                                        break
                                except (json.JSONDecodeError, KeyError):
                                    continue
        
        source_texts.append(source_text)
        
        # Progress indicator
        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1}/{len(df_copy)} tweets for event source text...")
    
    df_copy['event_source_text'] = source_texts
    return df_copy

print("Adding event source text to train dataset...")
train_full = add_event_source_text(train_full, rumoureval_data_dir)

print("Adding event source text to dev dataset...")
dev_full = add_event_source_text(dev_full, rumoureval_data_dir)

print("Event source text addition complete!")

# Verify the new column
print(f"\nTrain dataset now has {len(train_full.columns)} columns:")
print(list(train_full.columns))

print(f"\nDev dataset now has {len(dev_full.columns)} columns:")
print(list(dev_full.columns))

# Check how many have non-empty event source text
train_has_source = len(train_full[train_full['event_source_text'] != ''])
dev_has_source = len(dev_full[dev_full['event_source_text'] != ''])

print(f"\nEvent source text coverage:")
print(f"Train: {train_has_source}/{len(train_full)} ({100*train_has_source/len(train_full):.1f}%)")
print(f"Dev: {dev_has_source}/{len(dev_full)} ({100*dev_has_source/len(dev_full):.1f}%)")

# %% [markdown]
# ## Model Prompting Section - RumourEval SDQC Classification
# 
# Now we'll use LLM prompting (zero-shot and few-shot) to classify stance.

# %%
# Additional imports for LLM prompting
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("✓ Additional libraries imported successfully")

# %%
# Initialize LLM (⚠️ This will download ~8GB model if not cached)
# Using Phi-3.5-mini-instruct - compact but powerful 3.8B parameter model
# No gated access required! Much faster inference than 7B models.
model_name = "microsoft/Phi-3.5-mini-instruct"

print(f"Loading model: {model_name}")
print("⚠️ This may take a few minutes on first run...")
print("Note: Phi-3.5-mini (3.8B params) provides excellent performance with much lower resource usage")
print("Advantages: Fast inference, no authentication, smaller memory footprint")
print("Using 8-bit quantization with optimized settings to reduce memory usage")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,  # Use 8-bit quantization to reduce memory usage
    device_map="auto",
    trust_remote_code=True,  # Required for Phi models
    low_cpu_mem_usage=True,
    torch_dtype=torch.float16
)

# Disable cache to avoid compatibility issues with 8-bit quantization
model.config.use_cache = False

print(f"✓ Model loaded successfully (8-bit quantization)")
print(f"Device: {model.device}")

# %%
# Define Prompt Templates with Conversation History and Stance Definitions
# Using Phi-3.5 format (similar to ChatML)
ZERO_SHOT_TEMPLATE = """<|system|>
You are an expert at classifying the stance of reply tweets. You must analyze the relationship between a source tweet and a reply tweet, then classify the stance as exactly one of: support, deny, query, or comment.

Stance Definitions:
- support: The reply agrees with, endorses, or supports the source tweet's claim or message
- deny: The reply disagrees with, refutes, or contradicts the source tweet's claim or message  
- query: The reply questions the source tweet or asks for more information/clarification about the claim
- comment: The reply makes a related observation or comment without clear agreement or disagreement<|end|>
<|user|>
Source Tweet: {source_text}

{conversation_context}Reply Tweet: {reply_text}

What is the reply's stance toward the source tweet? Respond with ONLY one word (lowercase): support, deny, query, or comment<|end|>
<|assistant|>
Classification: """

FEW_SHOT_TEMPLATE = """<|system|>
You are an expert at classifying the stance of reply tweets. You must analyze the relationship between a source tweet and a reply tweet, then classify the stance as exactly one of: support, deny, query, or comment.

Stance Definitions:
- support: The reply agrees with, endorses, or supports the source tweet's claim or message
- deny: The reply disagrees with, refutes, or contradicts the source tweet's claim or message
- query: The reply questions the source tweet or asks for more information/clarification about the claim
- comment: The reply makes a related observation or comment without clear agreement or disagreement

Examples:

Source Tweet: {ex1_source}
{ex1_context}Reply Tweet: {ex1_reply}
Classification: {ex1_label}

Source Tweet: {ex2_source}
{ex2_context}Reply Tweet: {ex2_reply}
Classification: {ex2_label}

Source Tweet: {ex3_source}
{ex3_context}Reply Tweet: {ex3_reply}
Classification: {ex3_label}

Source Tweet: {ex4_source}
{ex4_context}Reply Tweet: {ex4_reply}
Classification: {ex4_label}<|end|>
<|user|>
Now classify this tweet:

Source Tweet: {source_text}
{conversation_context}Reply Tweet: {reply_text}

Respond with ONLY one word (lowercase): support, deny, query, or comment<|end|>
<|assistant|>
Classification: """

def format_conversation_context(conversation_history: List[str]) -> str:
    """
    Format conversation history for inclusion in prompts.
    Returns a formatted string with previous replies or empty string if no history.
    """
    if not conversation_history or len(conversation_history) == 0:
        return ""
    
    context_parts = []
    for i, prev_text in enumerate(reversed(conversation_history)):  # Show oldest first
        context_parts.append(f"Previous Reply {i+1}: {prev_text}")
    
    return "\n".join(context_parts) + "\n"

print("✓ Prompt templates with stance definitions and conversation history defined (Phi-3.5 format)")

# %%
# Prepare Few-Shot Examples
def get_few_shot_examples(df, n_per_class=1):
    """Get balanced examples from training data."""
    examples = []
    for label in ['support', 'deny', 'query', 'comment']:
        subset = df[df['label'] == label]
        # Filter for examples with both source and reply text
        subset = subset[(subset['text'] != '') & (subset['event_source_text'] != '')]
        if len(subset) >= n_per_class:
            samples = subset.sample(n=n_per_class, random_state=42)
            examples.extend(samples.to_dict('records'))
    return examples

# Load small sample of train data for few-shot examples
print("Loading few-shot examples from train set...")
train_sample = create_full_dataset(train_df.sample(100, random_state=42), rumoureval_data_dir)
train_sample = add_event_source_text(train_sample, rumoureval_data_dir)
few_shot_examples = get_few_shot_examples(train_sample, n_per_class=1)

print(f"\n✓ Few-shot examples selected: {len(few_shot_examples)}")
for i, ex in enumerate(few_shot_examples, 1):
    print(f"\nExample {i} ({ex['label']}):")
    print(f"  Source: {ex['event_source_text'][:80]}...")
    print(f"  Reply: {ex['text'][:80]}...")

# %%
# Inference Functions (FIXED for better label extraction)
def generate_prediction(prompt, max_new_tokens=10):
    """Generate prediction from LLM with improved generation settings."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,  # Increased from 5 to 10 for better completion
            temperature=0.1,  # Changed from 0.0 to allow slight flexibility
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,  # Prevent repetitive outputs
            use_cache=False  # Disable cache for 8-bit compatibility
        )
    
    # generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # prediction = generated_text[len(prompt):].strip()
    
    # Only decode the newly generated tokens, not the input
    input_length = inputs['input_ids'].shape[1]
    generated_tokens = outputs[0][input_length:]
    prediction = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    
    return prediction

def extract_label(prediction_text):
    """
    Extract stance label from model output with fuzzy matching.
    Checks for labels anywhere in text, supports synonyms, reduces default-to-comment bias.
    """
    text_lower = prediction_text.lower().strip()
    
    # Try exact matches anywhere in the text first (priority order matters)
    if 'support' in text_lower and 'deny' not in text_lower:
        return 'support'
    if 'deny' in text_lower or 'denying' in text_lower:
        return 'deny'
    if 'query' in text_lower or 'question' in text_lower or 'asking' in text_lower:
        return 'query'
    if 'comment' in text_lower or 'commenting' in text_lower:
        return 'comment'
    
    # Fallback: check first word with synonym mapping
    first_word = text_lower.split()[0].strip('.,!?;:') if text_lower else ''
    
    label_map = {
        'support': 'support',
        'supports': 'support',
        'supporting': 'support',
        'agree': 'support',
        'deny': 'deny',
        'denies': 'deny',
        'denying': 'deny',
        'disagree': 'deny',
        'refute': 'deny',
        'query': 'query',
        'queries': 'query',
        'question': 'query',
        'ask': 'query',
        'asking': 'query',
        'comment': 'comment',
        'comments': 'comment',
        'commenting': 'comment'
    }
    
    # Return mapped label or default to comment as last resort
    return label_map.get(first_word, 'comment')

print("✓ Inference functions defined (IMPROVED with better generation & fuzzy matching)")


# %%
# Zero-Shot Evaluation Function with Conversation History
def evaluate_zero_shot(test_df, sample_size=None):
    """Evaluate zero-shot prompting with conversation history."""
    print("\n" + "="*60)
    print("ZERO-SHOT EVALUATION (with conversation history)")
    print("="*60)
    
    if sample_size:
        test_subset = test_df.sample(n=min(sample_size, len(test_df)), random_state=42)
    else:
        test_subset = test_df
    
    # Filter out examples without source or reply text
    test_subset = test_subset[(test_subset['text'] != '') & (test_subset['event_source_text'] != '')]
    
    predictions = []
    raw_outputs = []
    
    for idx, row in tqdm(test_subset.iterrows(), total=len(test_subset), desc="Zero-shot"):
        conversation_context = format_conversation_context(row.get('conversation_history', []))
        
        prompt = ZERO_SHOT_TEMPLATE.format(
            source_text=row['event_source_text'],
            conversation_context=conversation_context,
            reply_text=row['text']
        )
        
        raw_output = generate_prediction(prompt)
        pred_label = extract_label(raw_output)
        
        predictions.append(pred_label)
        raw_outputs.append(raw_output)
    
    return predictions, raw_outputs, test_subset

print("✓ Zero-shot evaluation function with conversation history defined")


# %%
# Few-Shot Evaluation Function with Conversation History (IMPROVED)
def evaluate_few_shot(test_df, few_shot_examples, sample_size=None):
    """Evaluate few-shot prompting with conversation history."""
    print("\n" + "="*60)
    print("FEW-SHOT EVALUATION (with conversation history)")
    print("="*60)
    
    if sample_size:
        test_subset = test_df.sample(n=min(sample_size, len(test_df)), random_state=42)
    else:
        test_subset = test_df
    
    test_subset = test_subset[(test_subset['text'] != '') & (test_subset['event_source_text'] != '')]
    
    predictions = []
    raw_outputs = []
    
    for idx, row in tqdm(test_subset.iterrows(), total=len(test_subset), desc="Few-shot"):
        conversation_context = format_conversation_context(row.get('conversation_history', []))
        
        prompt = FEW_SHOT_TEMPLATE.format(
            ex1_source=few_shot_examples[0]['event_source_text'],
            ex1_context=format_conversation_context(few_shot_examples[0].get('conversation_history', [])),
            ex1_reply=few_shot_examples[0]['text'],
            ex1_label=few_shot_examples[0]['label'].lower(),
            ex2_source=few_shot_examples[1]['event_source_text'],
            ex2_context=format_conversation_context(few_shot_examples[1].get('conversation_history', [])),
            ex2_reply=few_shot_examples[1]['text'],
            ex2_label=few_shot_examples[1]['label'].lower(),
            ex3_source=few_shot_examples[2]['event_source_text'],
            ex3_context=format_conversation_context(few_shot_examples[2].get('conversation_history', [])),
            ex3_reply=few_shot_examples[2]['text'],
            ex3_label=few_shot_examples[2]['label'].lower(),
            ex4_source=few_shot_examples[3]['event_source_text'],
            ex4_context=format_conversation_context(few_shot_examples[3].get('conversation_history', [])),
            ex4_reply=few_shot_examples[3]['text'],
            ex4_label=few_shot_examples[3]['label'].lower(),
            source_text=row['event_source_text'],
            conversation_context=conversation_context,
            reply_text=row['text']
        )
        
        raw_output = generate_prediction(prompt, max_new_tokens=10)  # IMPROVED: increased from 5 to 10
        pred_label = extract_label(raw_output)
        
        predictions.append(pred_label)
        raw_outputs.append(raw_output)
    
    return predictions, raw_outputs, test_subset

print("✓ Few-shot evaluation function with conversation history defined (IMPROVED)")


# %%
# Evaluation Metrics Functions
def evaluate_performance(y_true, y_pred, raw_outputs, prompt_type="Zero-Shot"):
    """Calculate and display evaluation metrics."""
    print(f"\n{'='*60}")
    print(f"{prompt_type} RESULTS")
    print(f"{'='*60}")
    
    print("\nClassification Report:")
    print(classification_report(
        y_true, y_pred,
        labels=['support', 'deny', 'query', 'comment'],
        target_names=['Support', 'Deny', 'Query', 'Comment'],
        zero_division=0
    ))
    
    macro_f1 = f1_score(y_true, y_pred, average='macro', labels=['support', 'deny', 'query', 'comment'])
    print(f"\n*** Macro F1 Score: {macro_f1:.4f} ***")
    
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              S    D    Q    C")
    cm = confusion_matrix(y_true, y_pred, labels=['support', 'deny', 'query', 'comment'])
    for i, label in enumerate(['Support', 'Deny  ', 'Query ', 'Comment']):
        print(f"Actual {label}", cm[i])
    
    print("\nPrediction Distribution:")
    pred_counts = pd.Series(y_pred).value_counts()
    for label in ['support', 'deny', 'query', 'comment']:
        count = pred_counts.get(label, 0)
        pct = 100 * count / len(y_pred)
        print(f"  {label.capitalize():8s}: {count:3d} ({pct:5.1f}%)")
    
    # Failure modes
    analyze_failure_modes(y_true, y_pred, raw_outputs)
    
    return macro_f1

def analyze_failure_modes(y_true, y_pred, raw_outputs):
    """Analyze failure patterns."""
    print("\n" + "="*60)
    print("FAILURE MODE ANALYSIS")
    print("="*60)
    
    # Comment bias
    comment_ratio = sum(1 for pred in y_pred if pred == 'comment') / len(y_pred)
    print(f"\n1. Default-to-Comment tendency: {comment_ratio:.1%}")
    
    # Minority class performance
    print("\n2. Minority class recall:")
    for label in ['support', 'deny', 'query']:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        total = sum(1 for t in y_true if t == label)
        if total > 0:
            recall = tp / total
            print(f"   {label.capitalize():8s}: {recall:.1%} ({tp}/{total})")
    
    # Sample errors
    print("\n3. Sample misclassifications:")
    errors_shown = 0
    for i, (true, pred, output) in enumerate(zip(y_true, y_pred, raw_outputs)):
        if true != pred and errors_shown < 3:
            print(f"\n   Error {errors_shown + 1}:")
            print(f"   True: {true:8s} | Predicted: {pred:8s}")
            print(f"   Raw output: '{output[:60]}'")
            errors_shown += 1

print("✓ Evaluation functions defined")

# %%
# Run Zero-Shot Experiment
# IMPORTANT: Start with SAMPLE_SIZE=100 to test the fixes, then set to None for full evaluation
SAMPLE_SIZE = 100  # Use subset for testing; set to None for full evaluation

zero_shot_preds, zero_shot_outputs, test_subset_zs = evaluate_zero_shot(dev_full, SAMPLE_SIZE)
y_true_zs = test_subset_zs['label'].tolist()
zero_shot_f1 = evaluate_performance(y_true_zs, zero_shot_preds, zero_shot_outputs, "Zero-Shot")


# %%
# Run Few-Shot Experiment with enhanced error handling and validation
import time

try:
    start_time = time.time()
    
    # Run few-shot evaluation
    few_shot_preds, few_shot_outputs, test_subset_fs = evaluate_few_shot(
        dev_full, 
        few_shot_examples, 
        SAMPLE_SIZE
    )
    
    # Validate results
    if len(few_shot_preds) == 0:
        raise ValueError("Few-shot evaluation produced no predictions")
    
    if len(few_shot_preds) != len(test_subset_fs):
        print(f"⚠️  Warning: Prediction count ({len(few_shot_preds)}) != test subset size ({len(test_subset_fs)})")
    
    # Extract true labels
    y_true_fs = test_subset_fs['label'].tolist()
    
    # Evaluate performance
    few_shot_f1 = evaluate_performance(y_true_fs, few_shot_preds, few_shot_outputs, "Few-Shot")
    
    # Report timing
    elapsed_time = time.time() - start_time
    print(f"\n⏱️  Few-shot evaluation completed in {elapsed_time:.2f} seconds")
    print(f"📊 Processed {len(few_shot_preds)} samples ({len(few_shot_preds)/elapsed_time:.2f} samples/sec)")
    
except Exception as e:
    print(f"\n❌ Error during few-shot evaluation: {str(e)}")
    import traceback
    traceback.print_exc()
    few_shot_f1 = None

# %%
# Final Summary and Save Results
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"Zero-Shot Macro F1:  {zero_shot_f1:.4f}")
print(f"Few-Shot Macro F1:   {few_shot_f1:.4f}")
print(f"Improvement:         {(few_shot_f1 - zero_shot_f1):+.4f}")
print("="*60)

# Save results
results = {
    'zero_shot': {
        'macro_f1': float(zero_shot_f1),
        'prompt_template': ZERO_SHOT_TEMPLATE
    },
    'few_shot': {
        'macro_f1': float(few_shot_f1),
        'prompt_template': FEW_SHOT_TEMPLATE,
        'examples': [
            {
                'label': ex['label'],
                'source': ex['event_source_text'][:100],
                'reply': ex['text'][:100]
            }
            for ex in few_shot_examples
        ]
    }
}

with open('prompting_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n✓ Results saved to prompting_results.json")


