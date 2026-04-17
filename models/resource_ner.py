"""
models/resource_ner.py -- Resource NER Tagger (BERT + CRF)
===========================================================

WHAT IS NER? (Named Entity Recognition)
  Standard NER finds "person names", "organizations", "locations".
  OUR NER finds RESOURCE MENTIONS:
    "need food and clean water urgently" ->
      "food"  tagged as NEED-FOOD
      "water" tagged as NEED-WATER
  We also find OFFERS: "distributing blankets near shelter"
      "blankets" -> OFFER-FOOD (broadly)
      "shelter"  -> OFFER-SHELTER

WHAT IS BIO TAGGING?
  We can't just label words in isolation -- "clean water" is one entity.
  BIO scheme handles multi-word entities:
    B = Beginning of entity  (first word)
    I = Inside entity        (continuation words)
    O = Outside              (not part of any entity)

  Example:
    "need  food  and  clean  water  urgently"
  BIO:  O     B-NF   O    O      B-NW     O
    where NF = NEED-FOOD, NW = NEED-WATER

  Why not just label each word independently?
  Because "B-FOOD" followed by "I-FOOD" = "clean water" as ONE entity.
  Without BIO, we'd think "clean" and "water" are two separate entities.

WHAT IS A CRF LAYER?
  Problem: BERT gives a score to each tag for each word independently.
  It might predict: O -> I-NEED-FOOD (invalid! I must follow B)
  
  CRF (Conditional Random Field) adds GRAMMAR RULES for tag sequences:
    - I-NEED-FOOD can only follow B-NEED-FOOD or I-NEED-FOOD
    - B-NEED-FOOD can follow anything
  
  Think of CRF as a spell-checker for tag sequences.
  It picks the BEST VALID sequence of tags given all grammar constraints.

WEAK SUPERVISION (key concept):
  Our datasets have tweet-level labels (disaster vs not) but NOT word-level
  NER labels. Getting human annotators to label every word is expensive.
  
  Instead: we write REGEX RULES that automatically create NER labels.
  This is called "weak supervision" -- imperfect but cheap labels.
  Paper reference: Snorkel (Ratner et al., 2017) popularized this idea.
  
  Example rule:
    Pattern = r"need(s)?\s+(food|meals|groceries)"
    -> Label "food" / "meals" / "groceries" as B-NEED-FOOD

Usage:
  python models/resource_ner.py --train
"""

import os
import re
import sys
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from tqdm import tqdm

# torchcrf: CRF layer for PyTorch. Install: pip install torchcrf
from torchcrf import CRF

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -- Tag definitions -------------------------------------------
NER_TAGS = [
    "O",
    "B-NEED-FOOD",    "I-NEED-FOOD",
    "B-NEED-WATER",   "I-NEED-WATER",
    "B-NEED-MEDICAL", "I-NEED-MEDICAL",
    "B-NEED-SHELTER", "I-NEED-SHELTER",
    "B-NEED-RESCUE",  "I-NEED-RESCUE",
    "B-OFFER-FOOD",   "I-OFFER-FOOD",
    "B-OFFER-WATER",  "I-OFFER-WATER",
    "B-OFFER-MEDICAL","I-OFFER-MEDICAL",
    "B-OFFER-SHELTER","I-OFFER-SHELTER",
    "B-OFFER-RESCUE", "I-OFFER-RESCUE",
]

TAG2ID = {tag: idx for idx, tag in enumerate(NER_TAGS)}
ID2TAG = {idx: tag for tag, idx in TAG2ID.items()}
NUM_TAGS = len(NER_TAGS)


# ==============================================================
# WEAK SUPERVISION: Auto-label tweets using regex patterns
# ==============================================================

# Each entry: (compiled_regex, entity_type, need_or_offer, target_group)
# target_group: which regex group contains the entity word(s) to tag

WEAK_SUPERVISION_PATTERNS = [
    # -- NEED-FOOD ---------------------------------------------
    (re.compile(r"\bneed(?:s|ing|ed)?\s+(food|meals?|groceries|ration|rice|bread|nutrition)\b", re.I),
     "FOOD", "NEED", 1),
    (re.compile(r"\blook(?:ing)?\s+for\s+(food|meals?|groceries)\b", re.I),
     "FOOD", "NEED", 1),
    (re.compile(r"\b(food|meal)\s+shortage\b", re.I),
     "FOOD", "NEED", 1),
    (re.compile(r"\bstarving\b.*?\b(food)\b", re.I),
     "FOOD", "NEED", 1),
    (re.compile(r"\bno\s+(food|meals?|ration)\b", re.I),
     "FOOD", "NEED", 1),
    (re.compile(r"\b(food|meal)\s+(?:supply|supplies|packet|aid)\s+needed\b", re.I),
     "FOOD", "NEED", 1),
    
    # -- OFFER-FOOD --------------------------------------------
    (re.compile(r"\bdistribut\w+\s+(food|meals?|ration|rice|bread|groceries)\b", re.I),
     "FOOD", "OFFER", 1),
    (re.compile(r"\bprovid\w+\s+(food|meals?|ration|groceries)\b", re.I),
     "FOOD", "OFFER", 1),
    (re.compile(r"\b(food|meal)\s+distribution\b", re.I),
     "FOOD", "OFFER", 1),
    (re.compile(r"\bdonating\s+(food|meals?|groceries)\b", re.I),
     "FOOD", "OFFER", 1),
    (re.compile(r"\bserv(?:ing|ed)\s+(food|meals?|ration)\b", re.I),
     "FOOD", "OFFER", 1),
    
    # -- NEED-WATER --------------------------------------------
    (re.compile(r"\bneed(?:s|ing|ed)?\s+(water|drinking\s+water|clean\s+water|potable\s+water)\b", re.I),
     "WATER", "NEED", 1),
    (re.compile(r"\bneed(?:s|ing|ed)?\s+(water)\b", re.I),
     "WATER", "NEED", 1),
    (re.compile(r"\bno\s+(clean\s+water|drinking\s+water|water\s+supply)\b", re.I),
     "WATER", "NEED", 1),
    (re.compile(r"\b(water)\s+shortage\b", re.I),
     "WATER", "NEED", 1),
    (re.compile(r"\blook(?:ing)?\s+for\s+(water|drinking\s+water)\b", re.I),
     "WATER", "NEED", 1),
    
    # -- OFFER-WATER ------------------------------------------
    (re.compile(r"\bdistribut\w+\s+(water|clean\s+water|drinking\s+water)\b", re.I),
     "WATER", "OFFER", 1),
    (re.compile(r"\bsupply(?:ing)?\s+(water|clean\s+water)\b", re.I),
     "WATER", "OFFER", 1),
    (re.compile(r"\b(water)\s+distribution\b", re.I),
     "WATER", "OFFER", 1),
    
    # -- NEED-MEDICAL -----------------------------------------
    (re.compile(r"\bneed(?:s|ing|ed)?\s+(medical|medicine|medicines|medication|doctor|nurse|hospital|ambulance|first\s+aid)\b", re.I),
     "MEDICAL", "NEED", 1),
    (re.compile(r"\binjured?\s+(?:people|persons?|survivors?)\b", re.I),
     "MEDICAL", "NEED", 0),  # group 0 = whole match
    (re.compile(r"\bno\s+(medical|medicine|medication)\s+(?:help|supplies|aid|access)\b", re.I),
     "MEDICAL", "NEED", 1),
    (re.compile(r"\b(medical|medicine)\s+(?:supply|supplies|aid)\s+needed\b", re.I),
     "MEDICAL", "NEED", 1),
    (re.compile(r"\bcritically\s+injured\b", re.I),
     "MEDICAL", "NEED", 0),
    
    # -- OFFER-MEDICAL ----------------------------------------
    (re.compile(r"\bprovid\w+\s+(medical|medicine|first\s+aid|treatment|healthcare)\b", re.I),
     "MEDICAL", "OFFER", 1),
    (re.compile(r"\b(medical)\s+(?:team|camp|clinic|unit|personnel)\s+(?:deployed|available|arrived)\b", re.I),
     "MEDICAL", "OFFER", 1),
    (re.compile(r"\bdoctors?\s+(?:are\s+)?(?:helping|treating|at|available)\b", re.I),
     "MEDICAL", "OFFER", 0),
    (re.compile(r"\bfield\s+hospital\b", re.I),
     "MEDICAL", "OFFER", 0),
    
    # -- NEED-SHELTER -----------------------------------------
    (re.compile(r"\bneed(?:s|ing|ed)?\s+(shelter|housing|accommodation|tent|tents|temporary\s+home)\b", re.I),
     "SHELTER", "NEED", 1),
    (re.compile(r"\bhomeless\b|\bdisplaced\b|\bevacuated\b", re.I),
     "SHELTER", "NEED", 0),
    (re.compile(r"\bno\s+(shelter|roof|home)\b", re.I),
     "SHELTER", "NEED", 1),
    (re.compile(r"\blook(?:ing)?\s+for\s+(shelter|housing|accommodation)\b", re.I),
     "SHELTER", "NEED", 1),
    
    # -- OFFER-SHELTER ----------------------------------------
    (re.compile(r"\bprovid\w+\s+(shelter|housing|accommodation|tents?)\b", re.I),
     "SHELTER", "OFFER", 1),
    (re.compile(r"\b(shelter|relief\s+camp|evacuation\s+camp)\s+(?:open|available|set\s+up)\b", re.I),
     "SHELTER", "OFFER", 1),
    (re.compile(r"\bopened?\s+(shelter|camp|relief\s+center)\b", re.I),
     "SHELTER", "OFFER", 1),
    (re.compile(r"\bhosting\s+(?:families|evacuees|survivors)\b", re.I),
     "SHELTER", "OFFER", 0),
    
    # -- NEED-RESCUE ------------------------------------------
    (re.compile(r"\bneed(?:s|ing|ed)?\s+(rescue|help|assistance|evacuation)\b", re.I),
     "RESCUE", "NEED", 1),
    (re.compile(r"\btrapped\b|\bstranded\b", re.I),
     "RESCUE", "NEED", 0),
    (re.compile(r"\bsend\s+(help|rescue|aid)\b", re.I),
     "RESCUE", "NEED", 1),
    (re.compile(r"\b(?:please\s+)?(?:help|save)\s+us\b", re.I),
     "RESCUE", "NEED", 0),
    (re.compile(r"\bsos\b|#sos\b", re.I),
     "RESCUE", "NEED", 0),
    
    # -- OFFER-RESCUE -----------------------------------------
    (re.compile(r"\b(rescue)\s+(?:operation|team|mission|effort)\b", re.I),
     "RESCUE", "OFFER", 1),
    (re.compile(r"\brescuing\b|\bsearching\b.*?\b(?:survivors|missing)\b", re.I),
     "RESCUE", "OFFER", 0),
    (re.compile(r"\bvolunteer(?:s|ing)?\b.*?\b(rescue|help|relief)\b", re.I),
     "RESCUE", "OFFER", 1),
    (re.compile(r"\bsearch\s+and\s+rescue\b", re.I),
     "RESCUE", "OFFER", 0),
    (re.compile(r"\bhelicopt\w+\s+(?:rescue|airlifting|evacuating)\b", re.I),
     "RESCUE", "OFFER", 0),
]


def apply_weak_supervision(text: str) -> List[Tuple[int, int, str]]:
    """
    Apply all weak supervision patterns to text.
    
    Returns:
        List of (start_char, end_char, tag_prefix) tuples.
        Example: [(5, 9, "B-NEED-FOOD"), (9, 14, "I-NEED-FOOD")]
        
    The FIRST matched span gets B- prefix, subsequent words get I- prefix.
    """
    text_lower = text.lower()
    annotations = []  # (start, end, full_tag)
    
    for pattern, entity, direction, group in WEAK_SUPERVISION_PATTERNS:
        for match in pattern.finditer(text):
            if group == 0:
                # Tag the entire match span
                start, end = match.start(), match.end()
                entity_text = match.group(0)
            else:
                try:
                    start, end = match.start(group), match.end(group)
                    entity_text = match.group(group)
                except IndexError:
                    continue
            
            if not entity_text.strip():
                continue
            
            # Tag each word in the entity span: first word gets B-, rest get I-
            words = entity_text.split()
            char_pos = start
            for w_idx, word in enumerate(words):
                # Find where this word starts in the original text
                word_start = text.find(word, char_pos)
                if word_start == -1:
                    word_start = char_pos
                word_end = word_start + len(word)
                
                prefix = "B" if w_idx == 0 else "I"
                full_tag = f"{prefix}-{direction}-{entity}"
                annotations.append((word_start, word_end, full_tag))
                
                char_pos = word_end
    
    return annotations


def tokenize_and_label(text: str,
                       tokenizer,
                       max_len: int,
                       annotations: List[Tuple[int, int, str]]
                       ) -> Tuple[List[int], List[int]]:
    """
    Tokenize text with BIO labels aligned to subword tokens.
    
    Challenge: BERT splits words into subwords.
    "flooding" -> ["flood", "##ing"]
    
    We need BIO labels for each SUBWORD token, not just each word.
    Convention: only the FIRST subword of a word gets the B- or I- tag.
    All ## continuation tokens get the special label -100 (ignored in loss).
    
    Returns:
        (input_ids, label_ids) where label_ids align with input_ids
    """
    # Build a character-level label array
    # Each character in the original text gets its BIO tag
    char_labels = ["O"] * len(text)
    for start, end, tag in annotations:
        for i in range(start, min(end, len(text))):
            char_labels[i] = tag
    
    # Tokenize with word-level offsets
    encoding = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_offsets_mapping=True,
    )
    
    input_ids    = encoding["input_ids"]
    offset_map   = encoding["offset_mapping"]  # (start_char, end_char) per token
    
    label_ids = []
    for token_idx, (token_start, token_end) in enumerate(offset_map):
        if token_start == 0 and token_end == 0:
            # Special token ([CLS], [SEP], [PAD])
            label_ids.append(-100)  # -100 = PyTorch ignores this in loss
        else:
            # Get the label at the start character of this token
            char_tag = char_labels[token_start] if token_start < len(char_labels) else "O"
            label_ids.append(TAG2ID.get(char_tag, TAG2ID["O"]))
    
    return input_ids, label_ids


# -- NER Dataset -----------------------------------------------
class NERDataset(Dataset):
    """Dataset that applies weak supervision to create NER labels."""
    
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int) -> None:
        self.data      = []
        self.tokenizer = tokenizer
        self.max_len   = max_len
        
        logger.info(f"Building NER dataset from {len(df):,} tweets...")
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Weak supervision labeling"):
            text = str(row.get("tweet_text", "")).strip()
            if not text:
                continue
            
            # Apply weak supervision to get character-level annotations
            annotations = apply_weak_supervision(text)
            
            # Tokenize and align labels
            input_ids, label_ids = tokenize_and_label(
                text, tokenizer, max_len, annotations
            )
            
            self.data.append({
                "input_ids": torch.tensor(input_ids,  dtype=torch.long),
                "labels":    torch.tensor(label_ids,  dtype=torch.long),
                "attention_mask": torch.tensor(
                    encoding_attention_mask(input_ids, tokenizer.pad_token_id),
                    dtype=torch.long
                ),
            })
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]


def encoding_attention_mask(input_ids: List[int], pad_id: int) -> List[int]:
    """Create attention mask: 1 for real tokens, 0 for padding."""
    return [1 if token_id != pad_id else 0 for token_id in input_ids]


# -- BERT-CRF Model --------------------------------------------
class ResourceNER(nn.Module):
    """
    BERT + CRF for resource entity recognition.
    
    Architecture:
      BERT encoder -> token-level hidden states [batch, seq_len, 768]
        -> Linear projection -> emission scores [batch, seq_len, num_tags]
        -> CRF -> best valid tag sequence
    
    CRF (Conditional Random Field):
      Takes emission scores from BERT and adds transition scores
      (how likely is tag B to follow tag A).
      Picks the tag sequence with the highest total score that obeys BIO grammar.
    """
    
    def __init__(self, model_name: str, num_tags: int = NUM_TAGS,
                 dropout: float = 0.2) -> None:
        super().__init__()
        
        logger.info(f"Loading NER base model: {model_name}")
        self.bert    = AutoModel.from_pretrained(model_name)
        hidden_size  = self.bert.config.hidden_size  # 768
        
        self.dropout = nn.Dropout(dropout)
        
        # Linear layer: maps 768-dim BERT output -> num_tags emission scores
        # These scores are the input to the CRF
        self.linear  = nn.Linear(hidden_size, num_tags)
        
        # CRF layer from torchcrf library
        # batch_first=True: expects [batch_size, seq_len, num_tags] not [seq_len, batch_size, num_tags]
        self.crf     = CRF(num_tags, batch_first=True)
    
    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                labels: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[List]]:
        """
        Args:
            input_ids     : Token IDs, shape [batch, seq_len]
            attention_mask: 0/1 mask,  shape [batch, seq_len]
            labels        : BIO tag IDs, shape [batch, seq_len] (None at inference)
        
        Returns:
            If labels given: (loss, None)  -- training mode
            If no labels:    (0, predictions)  -- inference mode
              predictions: list of lists of tag IDs (one list per batch item)
        """
        # BERT forward pass -> all token hidden states
        outputs      = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_out = self.dropout(outputs.last_hidden_state)  # [B, seq_len, 768]
        
        # Linear: 768 -> num_tags emission scores for each position
        emissions    = self.linear(sequence_out)  # [B, seq_len, num_tags]
        
        # Create CRF mask: CRF needs bool mask, True = real token, False = padding
        # ALSO mask out positions with label=-100 (special tokens)
        crf_mask = attention_mask.bool()
        if labels is not None:
            # -100 positions (special tokens) should be ignored
            crf_mask = crf_mask & (labels != -100)
        
        if labels is not None:
            # TRAINING: compute negative log-likelihood loss
            # Replace -100 with 0 for CRF (it won't look at masked positions)
            clean_labels = labels.clone()
            clean_labels[clean_labels == -100] = 0
            
            # CRF loss = negative log-likelihood of correct tag sequence
            loss = -self.crf(emissions, clean_labels, mask=crf_mask, reduction="mean")
            return loss, None
        else:
            # INFERENCE: decode best tag sequence using Viterbi algorithm
            # Viterbi: dynamic programming to find the highest-scoring valid sequence
            predictions = self.crf.decode(emissions, mask=crf_mask)
            return torch.tensor(0.0), predictions


# -- Training --------------------------------------------------
def train(config_path: str = "config.yaml") -> None:
    """Full NER training pipeline with weak supervision labels."""
    
    config = yaml.safe_load(open(config_path))
    ner_cfg = config["ner"]
    paths   = config["paths"]
    
    torch.manual_seed(ner_cfg["seed"])
    np.random.seed(ner_cfg["seed"])
    
    # Load data
    train_path = os.path.join(paths["processed_dir"], "train.csv")
    val_path   = os.path.join(paths["processed_dir"], "val.csv")
    
    if not os.path.exists(train_path):
        logger.error("Run preprocessing/dataset_merger.py first")
        sys.exit(1)
    
    # Only use disaster-relevant tweets for NER training
    # Non-humanitarian tweets have no resource entities to find
    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    train_df = train_df[train_df["label"] != "not_humanitarian"].copy()
    val_df   = val_df[val_df["label"]   != "not_humanitarian"].copy()
    logger.info(f"Disaster tweets -- Train: {len(train_df):,} | Val: {len(val_df):,}")
    
    # Tokenizer
    model_name = config["models"]["ner_model"]
    tokenizer  = AutoTokenizer.from_pretrained(model_name)
    max_len    = ner_cfg["max_len"]
    
    # Build datasets (this runs weak supervision)
    train_dataset = NERDataset(train_df, tokenizer, max_len)
    val_dataset   = NERDataset(val_df,   tokenizer, max_len)
    
    train_loader = DataLoader(train_dataset, batch_size=ner_cfg["batch_size"],
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=ner_cfg["batch_size"],
                              shuffle=False, num_workers=0)
    
    # Model
    model = ResourceNER(model_name).to(DEVICE)
    
    optimizer = AdamW(model.parameters(), lr=ner_cfg["learning_rate"])
    total_steps = len(train_loader) * ner_cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=50, num_training_steps=total_steps
    )
    
    os.makedirs(paths["models_dir"], exist_ok=True)
    ckpt_path = os.path.join(paths["models_dir"], config["models"]["ner_ckpt"])
    best_loss = float("inf")
    
    print("\n" + "=" * 60)
    print("  Training NER Model")
    print("=" * 60)
    
    for epoch in range(1, ner_cfg["epochs"] + 1):
        # Training
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch} [train]", leave=False):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)
            
            optimizer.zero_grad()
            loss, _ = model(input_ids, attention_mask, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating", leave=False):
                input_ids      = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels         = batch["labels"].to(DEVICE)
                loss, _ = model(input_ids, attention_mask, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"  Epoch {epoch}/{ner_cfg['epochs']} | "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "tag2id": TAG2ID,
                "id2tag": ID2TAG,
                "model_name": model_name,
                "max_len": max_len,
            }, ckpt_path)
            print(f"  ✅ Best model saved (Val Loss: {avg_val_loss:.4f})")
    
    print(f"\n  NER training complete. Model saved to {ckpt_path}")
    print("  Next: python evaluation/ner_eval.py")


# -- Inference helper ------------------------------------------
class NERPredictor:
    """Wraps the saved NER model for inference. Used by the API."""
    
    def __init__(self, config_path: str = "config.yaml") -> None:
        config     = yaml.safe_load(open(config_path))
        paths      = config["paths"]
        ckpt_path  = os.path.join(paths["models_dir"], config["models"]["ner_ckpt"])
        
        if os.path.exists(ckpt_path):
            ckpt       = torch.load(ckpt_path, map_location=DEVICE)
            model_name = ckpt.get("model_name", config["models"]["ner_model"])
            self.max_len  = ckpt.get("max_len", config["ner"]["max_len"])
            self.id2tag   = ckpt.get("id2tag", ID2TAG)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model    = ResourceNER(model_name)
            self.model.load_state_dict(ckpt["model_state_dict"])
        else:
            logger.warning("No NER checkpoint found. Using untrained model.")
            model_name = config["models"]["ner_model"]
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model    = ResourceNER(model_name)
            self.max_len  = config["ner"]["max_len"]
            self.id2tag   = ID2TAG
        
        self.model.to(DEVICE)
        self.model.eval()
    
    def predict(self, text: str) -> List[Dict]:
        """
        Run NER on one tweet text.
        
        Returns list of entity dicts:
          [{"entity": "NEED-FOOD", "text": "food", "start": 5, "end": 9, "confidence": 0.91}]
        """
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        
        input_ids      = encoding["input_ids"].to(DEVICE)
        attention_mask = encoding["attention_mask"].to(DEVICE)
        offset_map     = encoding["offset_mapping"][0].tolist()
        
        with torch.no_grad():
            _, predictions = self.model(input_ids, attention_mask)
        
        if not predictions:
            return []
        
        # Convert tag IDs back to tag names and group into entities
        tag_sequence = [self.id2tag.get(tag_id, "O") for tag_id in predictions[0]]
        entities     = self._extract_entities(text, tag_sequence, offset_map)
        return entities
    
    def _extract_entities(self, text: str,
                          tags: List[str],
                          offsets: List[Tuple[int, int]]) -> List[Dict]:
        """Group consecutive B-/I- tags into entity spans."""
        entities  = []
        current   = None  # {entity_type, start_char, end_char, tokens}
        
        for tag, (char_start, char_end) in zip(tags, offsets):
            if char_start == 0 and char_end == 0:
                continue  # Special token
            
            if tag.startswith("B-"):
                # Save previous entity if any
                if current:
                    entities.append(self._finalize_entity(text, current))
                entity_type = tag[2:]  # Remove "B-"
                current = {"entity": entity_type, "start": char_start, "end": char_end}
            
            elif tag.startswith("I-") and current:
                entity_type = tag[2:]
                if entity_type == current["entity"]:
                    current["end"] = char_end  # Extend current entity
                else:
                    # Entity type mismatch -- save old, start new
                    entities.append(self._finalize_entity(text, current))
                    current = {"entity": entity_type, "start": char_start, "end": char_end}
            
            else:  # "O"
                if current:
                    entities.append(self._finalize_entity(text, current))
                    current = None
        
        if current:
            entities.append(self._finalize_entity(text, current))
        
        return entities
    
    def _finalize_entity(self, text: str, span: Dict) -> Dict:
        """Build the final entity dictionary."""
        return {
            "entity":     span["entity"],
            "text":       text[span["start"]:span["end"]].strip(),
            "start":      span["start"],
            "end":        span["end"],
            "confidence": 0.85,  # Placeholder; for production, compute from emission probs
        }


# -- CLI entrypoint --------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",   action="store_true")
    parser.add_argument("--predict", type=str, help="Test NER on a single tweet")
    parser.add_argument("--demo",    action="store_true", help="Run weak supervision demo")
    parser.add_argument("--config",  default="config.yaml")
    args = parser.parse_args()
    
    if args.demo:
        test_texts = [
            "People are trapped and need food water and medical help urgently",
            "Volunteers distributing food packets near flood relief camp",
            "Search and rescue teams deployed in affected area",
            "No clean drinking water available in camp for 3 days",
        ]
        print("\nWeak Supervision Demo")
        print("=" * 60)
        for text in test_texts:
            annotations = apply_weak_supervision(text)
            print(f"\nText: {text}")
            if annotations:
                for start, end, tag in annotations:
                    print(f"  [{start}:{end}] '{text[start:end]}' -> {tag}")
            else:
                print("  (no entities detected)")
    
    elif args.train:
        train(args.config)
    
    elif args.predict:
        predictor = NERPredictor(args.config)
        entities = predictor.predict(args.predict)
        print(f"\nInput: {args.predict}")
        print("Entities:")
        for ent in entities:
            print(f"  {ent['entity']:<20} '{ent['text']}'")
        if not entities:
            print("  (none found)")
