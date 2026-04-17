"""
models/disaster_classifier.py  --  BERTweet Disaster Classifier
================================================================
Two-head classifier:
  Head 1: 5-class disaster category
  Head 2: 5-level severity

Works on CPU and GPU (auto-detected). All bugs fixed for your exact
dataset (CrisisNLP + HumAID, 95k rows, pandas 3.x, Python 3.9).

Usage:
  python models/disaster_classifier.py --train
  python models/disaster_classifier.py --predict "need food and water"
"""

import os, sys, time, logging, argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, AutoModel,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")
if DEVICE.type == "cpu":
    logger.info("No GPU detected. Training on CPU (~2-4 hours).")
    logger.info("Tip: Use Kaggle T4 GPU for 20-minute training.")

# ---- Label definitions ----
DISASTER_LABELS = [
    "infrastructure_damage",
    "affected_individuals",
    "donation_needs",
    "rescue_volunteering",
    "not_humanitarian",
]
SEVERITY_LABELS = ["none", "low", "medium", "high", "critical"]

LABEL2ID = {l: i for i, l in enumerate(DISASTER_LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
SEV2ID   = {s: i for i, s in enumerate(SEVERITY_LABELS)}
ID2SEV   = {i: s for s, i in SEV2ID.items()}

SEVERITY_FROM_LABEL = {
    "infrastructure_damage": "high",
    "affected_individuals":  "critical",
    "donation_needs":        "medium",
    "rescue_volunteering":   "critical",
    "not_humanitarian":      "none",
}


# =========================================================
# DATASET
# =========================================================
class DisasterDataset(Dataset):
    """
    Wraps the processed CSV so DataLoader can iterate in batches.
    __len__  : total number of tweets
    __getitem__: one tweet as a dict of tensors
    """
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int) -> None:
        self.texts      = df["tweet_text"].fillna("").tolist()
        self.labels     = [LABEL2ID.get(str(l), 4) for l in df["label"].tolist()]
        self.severities = [
            SEV2ID.get(SEVERITY_FROM_LABEL.get(str(l), "none"), 0)
            for l in df["label"].tolist()
        ]
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx],     dtype=torch.long),
            "severity":       torch.tensor(self.severities[idx], dtype=torch.long),
        }


# =========================================================
# CLASS WEIGHTS  --  crash-proof version
# =========================================================
def safe_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """
    Compute per-class weights handling the case where some classes
    have ZERO samples in this split (which makes sklearn crash with
    'classes should have valid labels that are in y').

    Fix: only compute weights for classes that actually appear,
    then fill a full-size tensor (default weight 1.0 for missing classes).
    """
    labels_arr = np.array(labels)
    present    = np.unique(labels_arr)          # only classes that exist in data

    weights_present = compute_class_weight(
        class_weight="balanced",
        classes=present,
        y=labels_arr,
    )

    # Build full tensor, weight=1.0 for absent classes (no penalty either way)
    full = torch.ones(num_classes, dtype=torch.float)
    for cls, w in zip(present, weights_present):
        full[int(cls)] = float(w)

    return full.to(DEVICE)


# =========================================================
# MODEL
# =========================================================
class DisasterClassifier(nn.Module):
    """
    BERTweet encoder shared by two classification heads.

    Architecture:
      BERTweet -> [CLS] 768-dim -> dropout
        -> Head1: Linear(768,5)  disaster category
        -> Head2: Linear(768,5)  severity level
    """
    def __init__(self, model_name: str, num_labels: int = 5,
                 num_severity: int = 5, dropout: float = 0.3) -> None:
        super().__init__()
        logger.info(f"Loading pretrained model: {model_name}")
        self.bert          = AutoModel.from_pretrained(model_name)
        hidden             = self.bert.config.hidden_size   # 768
        self.dropout       = nn.Dropout(dropout)
        self.classifier    = nn.Linear(hidden, num_labels)
        self.severity_head = nn.Linear(hidden, num_severity)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        out     = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls     = self.dropout(out.last_hidden_state[:, 0, :])  # [B, 768]
        logits  = self.classifier(cls)       # [B, 5]
        sev_log = self.severity_head(cls)    # [B, 5]
        return logits, sev_log


# =========================================================
# TRAINING
# =========================================================
def train_one_epoch(model, loader, optimizer, scheduler,
                    cls_weights, sev_weights, epoch: int) -> float:
    """One full pass through training data. Returns average loss."""
    model.train()
    loss_fn     = nn.CrossEntropyLoss(weight=cls_weights)
    sev_loss_fn = nn.CrossEntropyLoss(weight=sev_weights)
    total_loss  = 0.0
    bar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)

    for batch in bar:
        ids   = batch["input_ids"].to(DEVICE)
        mask  = batch["attention_mask"].to(DEVICE)
        lbls  = batch["label"].to(DEVICE)
        sevs  = batch["severity"].to(DEVICE)

        optimizer.zero_grad()
        logits, sev_logits = model(ids, mask)

        loss = 0.7 * loss_fn(logits, lbls) + 0.3 * sev_loss_fn(sev_logits, sevs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        bar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / len(loader)


def evaluate(model, loader) -> Tuple[float, float, List[int]]:
    """Evaluate without updating weights. Returns (loss, macro_f1, preds)."""
    model.eval()
    total_loss, all_labels, all_preds = 0.0, [], []
    loss_fn = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbls = batch["label"].to(DEVICE)

            logits, _ = model(ids, mask)
            total_loss += loss_fn(logits, lbls).item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(lbls.cpu().numpy())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / len(loader), macro_f1, all_preds


# =========================================================
# MAIN TRAIN FUNCTION
# =========================================================
def train(config_path: str = "config.yaml") -> None:
    config  = yaml.safe_load(open(config_path, encoding="utf-8"))
    cls_cfg = config["classifier"]
    paths   = config["paths"]

    SEED = cls_cfg["seed"]
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ---- Load data ----
    train_path = os.path.join(paths["processed_dir"], "train.csv")
    val_path   = os.path.join(paths["processed_dir"], "val.csv")

    if not os.path.exists(train_path):
        logger.error(f"Not found: {train_path}")
        logger.error("Run: python preprocessing/dataset_merger.py  first")
        sys.exit(1)

    train_df = pd.read_csv(train_path, encoding="utf-8")
    val_df   = pd.read_csv(val_path,   encoding="utf-8")

    # Drop rows with missing text or label
    train_df = train_df.dropna(subset=["tweet_text","label"]).reset_index(drop=True)
    val_df   = val_df.dropna(subset=["tweet_text","label"]).reset_index(drop=True)

    logger.info(f"Train: {len(train_df):,} rows | Val: {len(val_df):,} rows")

    # ---- Tokenizer ----
    model_name = config["models"]["bertweet_model"]
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer  = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    max_len    = cls_cfg["max_len"]
    batch_size = cls_cfg["batch_size"]

    # ---- Datasets & Loaders ----
    train_ds = DisasterDataset(train_df, tokenizer, max_len)
    val_ds   = DisasterDataset(val_df,   tokenizer, max_len)

    # num_workers=0 required on Windows (multiprocessing issues)
    nw = 0 if sys.platform == "win32" else 2
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=nw, pin_memory=(DEVICE.type=="cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=nw, pin_memory=(DEVICE.type=="cuda"))

    # ---- Class weights (crash-proof) ----
    train_labels = [LABEL2ID.get(str(l), 4) for l in train_df["label"].tolist()]
    train_sevs   = [SEV2ID.get(SEVERITY_FROM_LABEL.get(str(l), "none"), 0)
                    for l in train_df["label"].tolist()]

    cls_weights = safe_class_weights(train_labels, len(DISASTER_LABELS))
    sev_weights = safe_class_weights(train_sevs,   len(SEVERITY_LABELS))
    logger.info(f"Label weights  : {cls_weights.cpu().numpy().round(2)}")
    logger.info(f"Severity weights: {sev_weights.cpu().numpy().round(2)}")

    # ---- Model ----
    model = DisasterClassifier(model_name).to(DEVICE)

    # ---- Optimizer & Scheduler ----
    optimizer = AdamW(model.parameters(),
                      lr=cls_cfg["learning_rate"],
                      weight_decay=cls_cfg["weight_decay"])

    total_steps = len(train_loader) * cls_cfg["epochs"]
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cls_cfg["warmup_steps"],
        num_training_steps=total_steps,
    )

    # ---- Training loop ----
    os.makedirs(paths["models_dir"], exist_ok=True)
    ckpt_path = os.path.join(paths["models_dir"], config["models"]["classifier_ckpt"])
    best_f1   = 0.0

    # Time estimate
    secs_per_batch = 0.08 if DEVICE.type == "cuda" else 1.8
    est_min = (len(train_loader) * secs_per_batch * cls_cfg["epochs"]) / 60
    logger.info(f"Estimated training time: ~{est_min:.0f} min on {DEVICE}")

    print("\n" + "="*60)
    print("  Starting BERTweet Fine-Tuning")
    print("="*60)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}

    for epoch in range(1, cls_cfg["epochs"] + 1):
        t0 = time.time()

        train_loss          = train_one_epoch(model, train_loader, optimizer,
                                              scheduler, cls_weights, sev_weights, epoch)
        val_loss, val_f1, _ = evaluate(model, val_loader)

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        print(f"  Epoch {epoch}/{cls_cfg['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss:   {val_loss:.4f} | "
              f"Val F1:     {val_f1:.4f} | "
              f"Time: {elapsed/60:.1f}m")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "epoch":             epoch,
                "model_state_dict":  model.state_dict(),
                "val_f1":            val_f1,
                "label2id":          LABEL2ID,
                "id2label":          ID2LABEL,
                "sev2id":            SEV2ID,
                "id2sev":            ID2SEV,
                "model_name":        model_name,
                "max_len":           max_len,
            }, ckpt_path)
            print(f"  --> Best model saved (F1={val_f1:.4f})")

    print(f"\n  Training complete. Best Val F1: {best_f1:.4f}")
    print(f"  Checkpoint: {ckpt_path}")
    print("\n  Next: python models/resource_ner.py --train")


# =========================================================
# INFERENCE  (used by API)
# =========================================================
class DisasterPredictor:
    """Load saved checkpoint and run inference on single tweets."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        config     = yaml.safe_load(open(config_path, encoding="utf-8"))
        paths      = config["paths"]
        ckpt_path  = os.path.join(paths["models_dir"], config["models"]["classifier_ckpt"])

        if os.path.exists(ckpt_path):
            ckpt       = torch.load(ckpt_path, map_location=DEVICE)
            model_name = ckpt.get("model_name", config["models"]["bertweet_model"])
            self.max_len  = ckpt.get("max_len",  config["classifier"]["max_len"])
            self.id2label = ckpt.get("id2label", ID2LABEL)
            self.id2sev   = ckpt.get("id2sev",   ID2SEV)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
            self.model     = DisasterClassifier(model_name)
            self.model.load_state_dict(ckpt["model_state_dict"])
            logger.info(f"Loaded classifier from {ckpt_path}  (F1={ckpt.get('val_f1',0):.4f})")
        else:
            logger.warning(f"No checkpoint at {ckpt_path}. Using random weights.")
            model_name = config["models"]["bertweet_model"]
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
            self.model     = DisasterClassifier(model_name)
            self.max_len   = config["classifier"]["max_len"]
            self.id2label  = ID2LABEL
            self.id2sev    = ID2SEV

        self.model.to(DEVICE).eval()

    def predict(self, text: str) -> Dict:
        enc = self.tokenizer(
            text, max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt",
        )
        with torch.no_grad():
            ids  = enc["input_ids"].to(DEVICE)
            mask = enc["attention_mask"].to(DEVICE)
            logits, sev_logits = self.model(ids, mask)

        probs     = torch.softmax(logits,     dim=-1)[0].cpu().numpy()
        sev_probs = torch.softmax(sev_logits, dim=-1)[0].cpu().numpy()

        label_id = int(np.argmax(probs))
        sev_id   = int(np.argmax(sev_probs))
        label    = self.id2label[label_id]

        return {
            "label":               label,
            "label_confidence":    float(probs[label_id]),
            "severity":            self.id2sev[sev_id],
            "severity_confidence": float(sev_probs[sev_id]),
            "is_disaster":         label != "not_humanitarian",
            "all_probs":           {self.id2label[i]: float(p) for i, p in enumerate(probs)},
        }


# =========================================================
# CLI
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",   action="store_true")
    parser.add_argument("--predict", type=str)
    parser.add_argument("--config",  default="config.yaml")
    args = parser.parse_args()

    if args.train:
        train(args.config)

    elif args.predict:
        p = DisasterPredictor(args.config)
        r = p.predict(args.predict)
        print(f"\nText: {args.predict}")
        print(f"  Label     : {r['label']}  ({r['label_confidence']:.2%})")
        print(f"  Severity  : {r['severity']}")
        print(f"  Is disaster: {r['is_disaster']}")
        print("\n  All probabilities:")
        for lbl, prob in sorted(r["all_probs"].items(), key=lambda x: -x[1]):
            bar = "#" * int(20 * prob)
            print(f"    {lbl:<30} {prob:.3f}  {bar}")
    else:
        print("Usage:")
        print("  python models/disaster_classifier.py --train")
        print("  python models/disaster_classifier.py --predict 'need rescue'")
