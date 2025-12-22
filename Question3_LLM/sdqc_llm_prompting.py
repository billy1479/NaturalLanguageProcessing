"""
SDQC Stance Detection with LLM Prompting
=========================================
RumourEval 2017 Task 8 - Subtask A

This module implements various LLM prompting strategies for 4-way stance classification:
- Support, Deny, Query, Comment (SDQC)

Techniques implemented:
1. Zero-shot prompting with multiple templates
2. Few-shot prompting with balanced example selection
3. Chain of Stance (CoS) structured reasoning
4. Contextual calibration for class imbalance
5. Logits-based classification
6. Self-consistency sampling with majority voting

Supported models:
- FLAN-T5 (780M - best for classification)
- Phi-3-mini (3.8B - efficient)
- Mistral-7B (with 4-bit quantization)

Author: [Your Name]
Course: COMP4167 Natural Language Processing
"""

import json
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Set seeds for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# =============================================================================
# Data Classes and Configuration
# =============================================================================

@dataclass
class StanceExample:
    """Represents a single stance detection example."""
    source_text: str
    reply_text: str
    label: Optional[str] = None
    tweet_id: Optional[str] = None
    source_id: Optional[str] = None


@dataclass
class PromptConfig:
    """Configuration for prompting strategies."""
    strategy: str = "zero_shot"  # zero_shot, few_shot, chain_of_stance
    num_few_shot: int = 2  # examples per class for few-shot
    use_calibration: bool = True
    use_self_consistency: bool = False
    num_consistency_samples: int = 5
    temperature: float = 0.7
    max_new_tokens: int = 50
    use_logits: bool = False  # logits-based vs generation-based


LABEL_MAP = {
    "support": 0,
    "deny": 1,
    "query": 2,
    "comment": 3,
}

LABEL_NAMES = ["support", "deny", "query", "comment"]


# =============================================================================
# Data Loading - RumourEval 2017 Format
# =============================================================================

def load_rumoureval_data(
    data_dir: str,
    split: str = "train"
) -> List[StanceExample]:
    """
    Load RumourEval 2017 data from the standard directory structure.
    
    Args:
        data_dir: Path to the rumoureval data directory
        split: One of 'train', 'dev', or 'test'
    
    Returns:
        List of StanceExample objects
    """
    examples = []
    data_path = Path(data_dir)
    
    # RumourEval structure: data_dir/rumours/event/source_tweet/replies/
    # with annotations in a separate file
    
    # Try loading from processed JSON if available
    json_path = data_path / f"{split}.json"
    if json_path.exists():
        with open(json_path, 'r') as f:
            data = json.load(f)
        for item in data:
            examples.append(StanceExample(
                source_text=item.get('source_text', ''),
                reply_text=item.get('reply_text', ''),
                label=item.get('label', '').lower(),
                tweet_id=item.get('tweet_id'),
                source_id=item.get('source_id')
            ))
        return examples
    
    # Otherwise, load from raw RumourEval format
    # This handles the nested directory structure
    annotations_path = data_path / f"{split}-key.json"
    if annotations_path.exists():
        with open(annotations_path, 'r') as f:
            annotations = json.load(f)
    else:
        annotations = {}
    
    # Walk through event directories
    rumours_path = data_path / "rumours" if (data_path / "rumours").exists() else data_path
    
    for event_dir in rumours_path.iterdir():
        if not event_dir.is_dir():
            continue
        
        for source_dir in event_dir.iterdir():
            if not source_dir.is_dir():
                continue
            
            # Load source tweet
            source_file = source_dir / "source-tweet" / f"{source_dir.name}.json"
            if not source_file.exists():
                continue
            
            with open(source_file, 'r') as f:
                source_data = json.load(f)
            source_text = source_data.get('text', '')
            
            # Load replies
            replies_dir = source_dir / "replies"
            if not replies_dir.exists():
                continue
            
            for reply_file in replies_dir.glob("*.json"):
                with open(reply_file, 'r') as f:
                    reply_data = json.load(f)
                
                tweet_id = reply_file.stem
                reply_text = reply_data.get('text', '')
                label = annotations.get(tweet_id, {}).get('label', 'comment').lower()
                
                examples.append(StanceExample(
                    source_text=source_text,
                    reply_text=reply_text,
                    label=label,
                    tweet_id=tweet_id,
                    source_id=source_dir.name
                ))
    
    return examples


def load_from_dataframe(df, source_col='source_text', reply_col='reply_text', 
                        label_col='label') -> List[StanceExample]:
    """Load data from a pandas DataFrame."""
    examples = []
    for _, row in df.iterrows():
        examples.append(StanceExample(
            source_text=str(row[source_col]),
            reply_text=str(row[reply_col]),
            label=str(row[label_col]).lower() if label_col in row else None
        ))
    return examples


# =============================================================================
# Prompt Templates
# =============================================================================

class PromptTemplates:
    """Collection of prompt templates for stance detection."""
    
    # Zero-shot templates
    ZERO_SHOT_BASIC = """Classify the stance of the reply toward the source claim.

[SOURCE CLAIM]
{source_text}

[REPLY]
{reply_text}

STANCE OPTIONS:
- SUPPORT: The reply agrees with or supports the claim
- DENY: The reply disagrees with or refutes the claim
- QUERY: The reply questions the claim or asks for evidence
- COMMENT: The reply is neutral commentary

What is the stance? Answer with exactly one word: SUPPORT, DENY, QUERY, or COMMENT."""

    ZERO_SHOT_DETAILED = """You are an expert at analyzing social media conversations about rumors and claims.

[SOURCE CLAIM]
{source_text}

[REPLY TO THE CLAIM]
{reply_text}

Analyze the reply's stance toward the source claim. Consider:
- Does the reply express agreement or disagreement?
- Does the reply ask questions about the claim's truthfulness?
- Is the reply neutral/tangential to the claim?

IMPORTANT: All four stance categories are equally important. Look carefully for:
- DENY: Any contradiction, disagreement, or counter-claim
- QUERY: Any question about truth, request for evidence, or uncertainty
- SUPPORT: Any agreement, endorsement, or supporting evidence
- COMMENT: Only if truly neutral and unrelated to the claim's veracity

Stance (answer with one word - SUPPORT, DENY, QUERY, or COMMENT):"""

    # Chain of Stance template
    CHAIN_OF_STANCE = """Analyze this social media exchange step by step.

[SOURCE CLAIM]
{source_text}

[REPLY]
{reply_text}

Step 1 - LINGUISTIC CUES:
Identify key language patterns:
- Agreement markers: "yes", "true", "exactly", "right", retweet language
- Disagreement markers: "no", "false", "wrong", "fake", negations
- Question markers: "?", "really?", "source?", "proof?", doubt expressions
- Neutral markers: tangential topics, jokes, meta-commentary

Step 2 - EMOTIONAL/RHETORICAL ANALYSIS:
- What emotion does the reply convey? (anger, support, skepticism, neutrality)
- Are there rhetorical devices? (sarcasm, irony, emphasis)

Step 3 - STANCE RELATIONSHIP:
How does the reply relate to the SOURCE CLAIM's truthfulness?
- Does it affirm the claim? → SUPPORT
- Does it contradict the claim? → DENY
- Does it question the claim? → QUERY
- Is it unrelated to veracity? → COMMENT

Step 4 - FINAL CLASSIFICATION:
Based on the above analysis, the stance is:"""

    # Few-shot template header
    FEW_SHOT_HEADER = """Classify the stance of replies toward source claims.

STANCE DEFINITIONS:
- SUPPORT: The reply agrees with, endorses, or supports the claim
- DENY: The reply disagrees with, refutes, or contradicts the claim
- QUERY: The reply questions the claim or requests evidence
- COMMENT: The reply is neutral commentary not about the claim's truth

Examples:
{examples}

Now classify this new example:

[SOURCE CLAIM]
{source_text}

[REPLY]
{reply_text}

Stance:"""

    FEW_SHOT_EXAMPLE = """
[SOURCE CLAIM]
{source_text}

[REPLY]
{reply_text}

Stance: {label}
"""

    @classmethod
    def get_zero_shot_templates(cls) -> List[str]:
        """Return list of zero-shot templates for ensemble/voting."""
        return [cls.ZERO_SHOT_BASIC, cls.ZERO_SHOT_DETAILED]


# =============================================================================
# Few-Shot Example Selection
# =============================================================================

class FewShotSelector:
    """Select balanced few-shot examples using various strategies."""
    
    def __init__(
        self,
        examples: List[StanceExample],
        embedding_model: Optional[str] = None
    ):
        self.examples = examples
        self.examples_by_label = self._group_by_label()
        self.embeddings = None
        
        if embedding_model:
            self._compute_embeddings(embedding_model)
    
    def _group_by_label(self) -> Dict[str, List[StanceExample]]:
        """Group examples by their stance label."""
        grouped = {label: [] for label in LABEL_NAMES}
        for ex in self.examples:
            if ex.label in grouped:
                grouped[ex.label].append(ex)
        return grouped
    
    def _compute_embeddings(self, model_name: str):
        """Compute embeddings for similarity-based selection."""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
            texts = [f"{ex.source_text} {ex.reply_text}" for ex in self.examples]
            self.embeddings = model.encode(texts, show_progress_bar=False)
        except ImportError:
            print("sentence-transformers not installed. Using random selection.")
            self.embeddings = None
    
    def select_balanced_random(
        self,
        n_per_class: int = 2,
        seed: Optional[int] = None
    ) -> List[StanceExample]:
        """Select n random examples per class."""
        if seed:
            random.seed(seed)
        
        selected = []
        for label in LABEL_NAMES:
            available = self.examples_by_label[label]
            n_select = min(n_per_class, len(available))
            selected.extend(random.sample(available, n_select))
        
        random.shuffle(selected)
        return selected
    
    def select_by_similarity(
        self,
        query_example: StanceExample,
        n_per_class: int = 1
    ) -> List[StanceExample]:
        """Select most similar examples per class using embeddings."""
        if self.embeddings is None:
            return self.select_balanced_random(n_per_class)
        
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        query_text = f"{query_example.source_text} {query_example.reply_text}"
        query_emb = model.encode([query_text])[0]
        
        # Compute similarities
        similarities = np.dot(self.embeddings, query_emb)
        
        selected = []
        for label in LABEL_NAMES:
            label_indices = [
                i for i, ex in enumerate(self.examples) 
                if ex.label == label
            ]
            if not label_indices:
                continue
            
            label_sims = [(i, similarities[i]) for i in label_indices]
            label_sims.sort(key=lambda x: x[1], reverse=True)
            
            for idx, _ in label_sims[:n_per_class]:
                selected.append(self.examples[idx])
        
        return selected
    
    def select_diverse(self, n_per_class: int = 2) -> List[StanceExample]:
        """Select diverse examples within each class."""
        selected = []
        
        for label in LABEL_NAMES:
            available = self.examples_by_label[label]
            if len(available) <= n_per_class:
                selected.extend(available)
                continue
            
            # Select examples with varying lengths for diversity
            sorted_by_len = sorted(available, key=lambda x: len(x.reply_text))
            step = len(sorted_by_len) // n_per_class
            indices = [i * step for i in range(n_per_class)]
            selected.extend([sorted_by_len[i] for i in indices])
        
        random.shuffle(selected)
        return selected


# =============================================================================
# Model Loading Utilities
# =============================================================================

def load_model_and_tokenizer(
    model_name: str,
    quantization: Optional[str] = None,
    device_map: str = "auto"
) -> Tuple:
    """
    Load model and tokenizer with optional quantization.
    
    Args:
        model_name: HuggingFace model name or path
        quantization: None, '4bit', or '8bit'
        device_map: Device mapping strategy
    
    Returns:
        Tuple of (model, tokenizer)
    """
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    
    # Determine model type
    is_seq2seq = any(x in model_name.lower() for x in ['t5', 'flan', 'bart'])
    ModelClass = AutoModelForSeq2SeqLM if is_seq2seq else AutoModelForCausalLM
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Quantization config
    model_kwargs = {"device_map": device_map, "trust_remote_code": True}
    
    if quantization == "4bit":
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16
    
    model = ModelClass.from_pretrained(model_name, **model_kwargs)
    model.eval()
    
    return model, tokenizer


# =============================================================================
# Contextual Calibration
# =============================================================================

class ContextualCalibrator:
    """
    Implements contextual calibration to correct for label bias.
    
    The technique calibrates predictions by measuring model's prior bias
    on content-free inputs and adjusting accordingly.
    """
    
    def __init__(self, model, tokenizer, prompt_template: str):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.calibration_factors = None
    
    def compute_calibration_factors(
        self,
        null_inputs: List[str] = None
    ) -> Dict[str, float]:
        """
        Compute calibration factors using null/content-free inputs.
        
        Args:
            null_inputs: List of content-free strings. Defaults to ["N/A", "", "[EMPTY]"]
        
        Returns:
            Dictionary mapping labels to calibration factors
        """
        if null_inputs is None:
            null_inputs = ["N/A", "", "[EMPTY]", "..."]
        
        # Get predictions on null inputs
        null_probs = {label: [] for label in LABEL_NAMES}
        
        for null_text in null_inputs:
            prompt = self.prompt_template.format(
                source_text=null_text,
                reply_text=null_text
            )
            probs = self._get_label_probabilities(prompt)
            for label, prob in probs.items():
                null_probs[label].append(prob)
        
        # Average probabilities across null inputs
        self.calibration_factors = {
            label: np.mean(probs) for label, probs in null_probs.items()
        }
        
        # Normalize to prevent division issues
        min_factor = min(self.calibration_factors.values())
        if min_factor < 1e-6:
            for label in self.calibration_factors:
                self.calibration_factors[label] = max(
                    self.calibration_factors[label], 1e-6
                )
        
        print("Calibration factors (null input priors):")
        for label, factor in self.calibration_factors.items():
            print(f"  {label}: {factor:.4f}")
        
        return self.calibration_factors
    
    def _get_label_probabilities(self, prompt: str) -> Dict[str, float]:
        """Get probability of each label token given the prompt."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, -1, :]  # Last token logits
        
        # Get log probabilities for each label
        label_probs = {}
        for label in LABEL_NAMES:
            label_tokens = self.tokenizer.encode(label, add_special_tokens=False)
            if label_tokens:
                token_id = label_tokens[0]
                label_probs[label] = torch.softmax(logits, dim=-1)[token_id].item()
            else:
                label_probs[label] = 0.25  # Uniform fallback
        
        return label_probs
    
    def calibrate(self, raw_probs: Dict[str, float]) -> Dict[str, float]:
        """Apply calibration to raw probabilities."""
        if self.calibration_factors is None:
            return raw_probs
        
        calibrated = {}
        for label, prob in raw_probs.items():
            calibrated[label] = prob / self.calibration_factors.get(label, 1.0)
        
        # Normalize
        total = sum(calibrated.values())
        if total > 0:
            calibrated = {k: v / total for k, v in calibrated.items()}
        
        return calibrated


# =============================================================================
# Main Classifier Class
# =============================================================================

class SDQCLLMClassifier:
    """
    LLM-based classifier for SDQC stance detection.
    
    Supports multiple prompting strategies and calibration techniques.
    """
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-large",
        quantization: Optional[str] = None,
        config: Optional[PromptConfig] = None
    ):
        self.model_name = model_name
        self.config = config or PromptConfig()
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name, quantization
        )
        self.is_seq2seq = any(
            x in model_name.lower() for x in ['t5', 'flan', 'bart']
        )
        self.calibrator = None
        self.few_shot_examples = None
    
    def setup_calibration(self, template: str = None):
        """Initialize contextual calibration."""
        template = template or PromptTemplates.ZERO_SHOT_BASIC
        self.calibrator = ContextualCalibrator(
            self.model, self.tokenizer, template
        )
        self.calibrator.compute_calibration_factors()
    
    def setup_few_shot(
        self,
        train_examples: List[StanceExample],
        n_per_class: int = 2,
        selection_strategy: str = "balanced"
    ):
        """Setup few-shot examples from training data."""
        selector = FewShotSelector(train_examples)
        
        if selection_strategy == "diverse":
            self.few_shot_examples = selector.select_diverse(n_per_class)
        else:
            self.few_shot_examples = selector.select_balanced_random(
                n_per_class, seed=RANDOM_SEED
            )
        
        print(f"Selected {len(self.few_shot_examples)} few-shot examples:")
        for label in LABEL_NAMES:
            count = sum(1 for ex in self.few_shot_examples if ex.label == label)
            print(f"  {label}: {count}")
    
    def _build_prompt(self, example: StanceExample) -> str:
        """Build prompt based on configured strategy."""
        if self.config.strategy == "chain_of_stance":
            return PromptTemplates.CHAIN_OF_STANCE.format(
                source_text=example.source_text,
                reply_text=example.reply_text
            )
        
        elif self.config.strategy == "few_shot" and self.few_shot_examples:
            examples_text = ""
            for ex in self.few_shot_examples:
                examples_text += PromptTemplates.FEW_SHOT_EXAMPLE.format(
                    source_text=ex.source_text,
                    reply_text=ex.reply_text,
                    label=ex.label.upper()
                )
            
            return PromptTemplates.FEW_SHOT_HEADER.format(
                examples=examples_text,
                source_text=example.source_text,
                reply_text=example.reply_text
            )
        
        else:  # zero_shot
            return PromptTemplates.ZERO_SHOT_DETAILED.format(
                source_text=example.source_text,
                reply_text=example.reply_text
            )
    
    def _generate_prediction(self, prompt: str, temperature: float = 0.0) -> str:
        """Generate prediction using text generation."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.model.device)
        
        gen_kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": temperature > 0,
            "temperature": temperature if temperature > 0 else None,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        
        with torch.no_grad():
            if self.is_seq2seq:
                outputs = self.model.generate(
                    inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **gen_kwargs
                )
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                outputs = self.model.generate(
                    **inputs,
                    **gen_kwargs
                )
                # Decode only the new tokens
                response = self.tokenizer.decode(
                    outputs[0][inputs.input_ids.shape[1]:],
                    skip_special_tokens=True
                )
        
        return response.strip()
    
    def _logits_prediction(self, prompt: str) -> Tuple[str, Dict[str, float]]:
        """Predict using logits-based scoring."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            
            if self.is_seq2seq:
                # For seq2seq, generate and get logits
                decoder_input = self.tokenizer(
                    "", return_tensors="pt"
                ).input_ids.to(self.model.device)
                logits = outputs.logits[0, -1, :]
            else:
                logits = outputs.logits[0, -1, :]
        
        # Get probabilities for each label
        probs = {}
        for label in LABEL_NAMES:
            # Try both capitalized and lowercase
            for label_variant in [label, label.upper(), label.capitalize()]:
                tokens = self.tokenizer.encode(
                    label_variant, add_special_tokens=False
                )
                if tokens:
                    token_id = tokens[0]
                    prob = torch.softmax(logits, dim=-1)[token_id].item()
                    probs[label] = max(probs.get(label, 0), prob)
                    break
            if label not in probs:
                probs[label] = 0.0
        
        # Apply calibration if available
        if self.config.use_calibration and self.calibrator:
            probs = self.calibrator.calibrate(probs)
        
        prediction = max(probs, key=probs.get)
        return prediction, probs
    
    def _extract_label(self, response: str) -> str:
        """Extract stance label from model response."""
        response_lower = response.lower().strip()
        
        # Check for exact matches first
        for label in LABEL_NAMES:
            if response_lower == label:
                return label
            if response_lower.startswith(label):
                return label
        
        # Check for label anywhere in response
        for label in LABEL_NAMES:
            if label in response_lower:
                return label
        
        # Fallback patterns
        if any(word in response_lower for word in ['agree', 'support', 'true', 'yes']):
            return 'support'
        if any(word in response_lower for word in ['disagree', 'deny', 'false', 'no', 'fake']):
            return 'deny'
        if any(word in response_lower for word in ['question', 'query', 'ask', '?']):
            return 'query'
        
        # Default fallback
        return 'comment'
    
    def predict_single(
        self,
        example: StanceExample,
        return_confidence: bool = False
    ) -> Union[str, Tuple[str, Dict[str, float]]]:
        """
        Predict stance for a single example.
        
        Args:
            example: StanceExample to classify
            return_confidence: Whether to return confidence scores
        
        Returns:
            Predicted label, optionally with confidence dict
        """
        prompt = self._build_prompt(example)
        
        if self.config.use_logits:
            prediction, confidence = self._logits_prediction(prompt)
        else:
            if self.config.use_self_consistency:
                predictions = []
                for _ in range(self.config.num_consistency_samples):
                    response = self._generate_prediction(
                        prompt, temperature=self.config.temperature
                    )
                    pred = self._extract_label(response)
                    predictions.append(pred)
                
                # Majority vote
                counter = Counter(predictions)
                prediction = counter.most_common(1)[0][0]
                confidence = {
                    label: counter.get(label, 0) / len(predictions)
                    for label in LABEL_NAMES
                }
            else:
                response = self._generate_prediction(prompt, temperature=0.0)
                prediction = self._extract_label(response)
                confidence = {label: 1.0 if label == prediction else 0.0 
                             for label in LABEL_NAMES}
        
        if return_confidence:
            return prediction, confidence
        return prediction
    
    def predict_batch(
        self,
        examples: List[StanceExample],
        show_progress: bool = True
    ) -> List[str]:
        """Predict stance for multiple examples."""
        predictions = []
        iterator = tqdm(examples) if show_progress else examples
        
        for example in iterator:
            pred = self.predict_single(example)
            predictions.append(pred)
        
        return predictions
    
    def evaluate(
        self,
        examples: List[StanceExample],
        show_progress: bool = True
    ) -> Dict:
        """
        Evaluate classifier on a dataset.
        
        Returns:
            Dictionary with metrics, confusion matrix, and per-class results
        """
        predictions = self.predict_batch(examples, show_progress)
        true_labels = [ex.label for ex in examples]
        
        # Convert to numeric for sklearn
        y_true = [LABEL_MAP.get(l, 3) for l in true_labels]
        y_pred = [LABEL_MAP.get(l, 3) for l in predictions]
        
        # Compute metrics
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')
        
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(4)), zero_division=0
        )
        
        conf_matrix = confusion_matrix(y_true, y_pred, labels=list(range(4)))
        
        # Per-class metrics
        per_class = {}
        for i, label in enumerate(LABEL_NAMES):
            per_class[label] = {
                'precision': precision[i],
                'recall': recall[i],
                'f1': f1[i],
                'support': support[i]
            }
        
        results = {
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'accuracy': np.mean(np.array(y_true) == np.array(y_pred)),
            'per_class': per_class,
            'confusion_matrix': conf_matrix,
            'predictions': predictions,
            'true_labels': true_labels
        }
        
        return results
    
    def print_evaluation_report(self, results: Dict):
        """Print formatted evaluation report."""
        print("\n" + "=" * 60)
        print("EVALUATION REPORT")
        print("=" * 60)
        
        print(f"\nOverall Metrics:")
        print(f"  Macro F1:    {results['macro_f1']:.4f}")
        print(f"  Weighted F1: {results['weighted_f1']:.4f}")
        print(f"  Accuracy:    {results['accuracy']:.4f}")
        
        print(f"\nPer-Class Performance:")
        print(f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
        print("-" * 56)
        
        for label in LABEL_NAMES:
            metrics = results['per_class'][label]
            print(f"{label:<10} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                  f"{metrics['f1']:<12.4f} {metrics['support']:<10}")
        
        print(f"\nConfusion Matrix:")
        print(f"{'':>10}", end='')
        for label in LABEL_NAMES:
            print(f"{label[:4]:>8}", end='')
        print()
        
        for i, label in enumerate(LABEL_NAMES):
            print(f"{label:<10}", end='')
            for j in range(4):
                print(f"{results['confusion_matrix'][i, j]:>8}", end='')
            print()


# =============================================================================
# Prompt Comparison Experiment
# =============================================================================

def run_prompt_comparison(
    train_examples: List[StanceExample],
    test_examples: List[StanceExample],
    model_name: str = "google/flan-t5-large",
    quantization: str = None
):
    """
    Run comparison of different prompting strategies.
    
    Compares:
    1. Zero-shot basic
    2. Zero-shot detailed
    3. Few-shot (2 per class)
    4. Chain of Stance
    5. Zero-shot with calibration
    6. Few-shot with self-consistency
    """
    results = {}
    
    strategies = [
        ("Zero-shot Basic", PromptConfig(strategy="zero_shot")),
        ("Zero-shot + Calibration", PromptConfig(strategy="zero_shot", use_calibration=True)),
        ("Few-shot (2/class)", PromptConfig(strategy="few_shot", num_few_shot=2)),
        ("Chain of Stance", PromptConfig(strategy="chain_of_stance")),
        ("Few-shot + Self-Consistency", PromptConfig(
            strategy="few_shot", 
            use_self_consistency=True,
            num_consistency_samples=5,
            temperature=0.7
        )),
    ]
    
    for name, config in strategies:
        print(f"\n{'=' * 60}")
        print(f"Testing: {name}")
        print('=' * 60)
        
        classifier = SDQCLLMClassifier(
            model_name=model_name,
            quantization=quantization,
            config=config
        )
        
        if config.use_calibration:
            classifier.setup_calibration()
        
        if config.strategy == "few_shot":
            classifier.setup_few_shot(train_examples, n_per_class=config.num_few_shot)
        
        eval_results = classifier.evaluate(test_examples)
        results[name] = eval_results
        classifier.print_evaluation_report(eval_results)
        
        # Clean up GPU memory
        del classifier
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Summary comparison
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Strategy':<35} {'Macro-F1':<12} {'Accuracy':<12}")
    print("-" * 59)
    
    for name in results:
        print(f"{name:<35} {results[name]['macro_f1']:<12.4f} "
              f"{results[name]['accuracy']:<12.4f}")
    
    return results


# =============================================================================
# Example Usage and Main
# =============================================================================

def create_sample_data() -> Tuple[List[StanceExample], List[StanceExample]]:
    """Create sample data for testing (replace with actual data loading)."""
    
    # Sample training examples (balanced)
    train_examples = [
        # Support examples
        StanceExample(
            source_text="Breaking: Major earthquake reported in California",
            reply_text="Yes, I felt it too! This is real, my whole house shook.",
            label="support"
        ),
        StanceExample(
            source_text="New study shows coffee reduces heart disease risk",
            reply_text="Finally some good news! I knew my coffee habit was healthy.",
            label="support"
        ),
        
        # Deny examples
        StanceExample(
            source_text="Celebrity X has passed away according to reports",
            reply_text="This is completely false. I just saw them post on Instagram.",
            label="deny"
        ),
        StanceExample(
            source_text="Government announces new tax increase",
            reply_text="Fake news! The official statement says the opposite.",
            label="deny"
        ),
        
        # Query examples
        StanceExample(
            source_text="Massive fire breaks out at downtown building",
            reply_text="Source? I haven't seen any news about this.",
            label="query"
        ),
        StanceExample(
            source_text="Company Y to lay off 10,000 employees",
            reply_text="Has this been confirmed? Any official statement?",
            label="query"
        ),
        
        # Comment examples
        StanceExample(
            source_text="Breaking: Stock market drops 500 points",
            reply_text="Time to buy the dip lol",
            label="comment"
        ),
        StanceExample(
            source_text="Famous restaurant chain closing all locations",
            reply_text="I never liked their food anyway",
            label="comment"
        ),
    ]
    
    # Sample test examples
    test_examples = [
        StanceExample(
            source_text="Reports of active shooter at shopping mall",
            reply_text="Praying for everyone's safety",
            label="comment"
        ),
        StanceExample(
            source_text="New phone model exploding reported by users",
            reply_text="Any evidence? Sounds like competitor propaganda",
            label="query"
        ),
        StanceExample(
            source_text="Hurricane approaching Florida coast",
            reply_text="Already evacuated. This storm is massive!",
            label="support"
        ),
        StanceExample(
            source_text="Politician claims economy at all-time high",
            reply_text="The numbers don't support this at all. Unemployment is rising.",
            label="deny"
        ),
    ]
    
    return train_examples, test_examples


def main():
    """Main function demonstrating usage."""
    print("SDQC Stance Detection with LLM Prompting")
    print("=" * 60)
    
    # Create sample data (replace with actual data loading)
    train_examples, test_examples = create_sample_data()
    
    print(f"\nLoaded {len(train_examples)} training examples")
    print(f"Loaded {len(test_examples)} test examples")
    
    # Distribution check
    print("\nTraining label distribution:")
    train_labels = Counter(ex.label for ex in train_examples)
    for label in LABEL_NAMES:
        print(f"  {label}: {train_labels.get(label, 0)}")
    
    # Initialize classifier with FLAN-T5 (good for limited resources)
    print("\n" + "=" * 60)
    print("Initializing FLAN-T5-large classifier...")
    print("=" * 60)
    
    config = PromptConfig(
        strategy="few_shot",
        num_few_shot=2,
        use_calibration=True,
        use_self_consistency=False
    )
    
    try:
        classifier = SDQCLLMClassifier(
            model_name="google/flan-t5-large",
            quantization=None,  # FLAN-T5-large fits in ~3GB
            config=config
        )
        
        # Setup calibration
        print("\nSetting up contextual calibration...")
        classifier.setup_calibration()
        
        # Setup few-shot examples
        print("\nSetting up few-shot examples...")
        classifier.setup_few_shot(train_examples, n_per_class=2)
        
        # Evaluate
        print("\nEvaluating on test set...")
        results = classifier.evaluate(test_examples)
        classifier.print_evaluation_report(results)
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Running with sample predictions for demonstration...")
    
    print("\n" + "=" * 60)
    print("To run full comparison, use: run_prompt_comparison(train, test)")
    print("=" * 60)


if __name__ == "__main__":
    main()
