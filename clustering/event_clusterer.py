"""
clustering/event_clusterer.py — Event Clustering with HDBSCAN
==============================================================
CONCEPT: SEMANTIC EMBEDDINGS
  BERTweet converts each tweet into a 768-number vector (embedding).
  Similar tweets → similar vectors (close in 768-dimensional space).
  "Need rescue in flood area" and "people trapped need help" are semantically
  similar → their vectors will be close together → they cluster together.

WHY HDBSCAN OVER K-MEANS?
  K-Means problem: you must specify K (number of clusters) upfront.
  We don't know how many disaster events are happening at any time!
  
  HDBSCAN advantages:
    ✅ Automatically finds the number of clusters
    ✅ Handles arbitrary cluster shapes (not just spherical like K-Means)
    ✅ Labels outlier tweets as "noise" (label=-1) — useful, not an error
    ✅ Works well with mixed-density data (some events have many tweets,
       some have few)
  
  Noise points (label=-1): tweets that don't belong to any cluster.
  We treat each noise tweet as a "mini-cluster" of 1 — a standalone alert.

FEATURE ENGINEERING:
  We combine:
    [lat_normalized, lon_normalized, hour_normalized, bert_embedding[0:768]]
  = 771-dimensional feature vector per tweet.
  
  The spatial (lat/lon) and temporal (hour) features help group tweets that
  are about the same geographic event around the same time.

Usage:
  python clustering/event_clusterer.py
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import Counter

import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# hdbscan: Hierarchical Density-Based Clustering
# pip install hdbscan
import hdbscan

# transformers: to get BERTweet embeddings
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from geolocation.place_ner import GeoFusion
from preprocessing.metadata_extractor import MetadataExtractor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Embedding extraction ──────────────────────────────────────
class TweetEmbedder:
    """
    Converts tweet text → 768-dim BERTweet embedding via mean pooling.
    
    Mean pooling: average all token hidden states (except padding) into
    one 768-dim vector. This is a simple, effective approach that works
    better than just using [CLS] for semantic similarity tasks.
    """
    
    def __init__(self, model_name: str = "vinai/bertweet-base",
                 max_len: int = 128) -> None:
        logger.info(f"Loading embedding model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model     = AutoModel.from_pretrained(model_name)
        self.model.to(DEVICE)
        self.model.eval()
        self.max_len   = max_len
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Embed a batch of tweet texts.
        
        Args:
            texts: List of tweet strings
        
        Returns:
            numpy array of shape [len(texts), 768]
        """
        encoding = self.tokenizer(
            texts,
            max_length=self.max_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        input_ids      = encoding["input_ids"].to(DEVICE)
        attention_mask = encoding["attention_mask"].to(DEVICE)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # outputs.last_hidden_state: [batch, seq_len, 768]
            hidden = outputs.last_hidden_state
            
            # Mean pooling: average only real token positions (not padding)
            # Expand mask to same shape as hidden states for broadcasting
            mask_expanded = attention_mask.unsqueeze(-1).float()  # [B, seq_len, 1]
            sum_hidden    = (hidden * mask_expanded).sum(dim=1)   # [B, 768]
            sum_mask      = mask_expanded.sum(dim=1).clamp(min=1e-9)  # [B, 1]
            embeddings    = sum_hidden / sum_mask  # [B, 768]
        
        return embeddings.cpu().numpy()
    
    def embed_all(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed all tweets in batches (avoids memory overflow on CPU).
        
        CPU tip: batch_size=16-32 is safe. Larger batches are faster but need more RAM.
        """
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding tweets"):
            batch_texts = texts[i : i + batch_size]
            emb = self.embed_batch(batch_texts)
            all_embeddings.append(emb)
        
        return np.vstack(all_embeddings)  # [total_tweets, 768]


# ── Feature building ──────────────────────────────────────────
def build_features(df: pd.DataFrame,
                   embeddings: np.ndarray,
                   geo_fusion: Optional[GeoFusion] = None
                   ) -> Tuple[np.ndarray, List[Dict]]:
    """
    Build feature matrix for clustering by combining:
      - Normalized lat/lon (spatial signal)
      - Normalized hour of day (temporal signal)
      - BERTweet embedding (semantic signal)
    
    Normalization: scale each feature to [0, 1] range so spatial features
    don't dominate the 768-dim semantic features.
    
    Returns:
        (feature_matrix [N, 771], geo_info_list [N])
    """
    extractor = MetadataExtractor()
    geo_results = []
    
    # Extract geo info for each tweet
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting geo"):
        meta = extractor.extract(row)
        
        if geo_fusion and not meta["has_gps"]:
            # Try richer geo fusion for rows without GPS
            # Note: this calls Nominatim for new places — can be slow
            # For large datasets, consider running geo fusion separately
            geo = {
                "lat":  None, "lon": None,
                "confidence": 0.0, "source": "none"
            }
        elif meta["has_gps"]:
            geo = {"lat": meta["lat"], "lon": meta["lon"],
                   "confidence": 1.0, "source": "gps_metadata"}
        else:
            geo = {"lat": None, "lon": None, "confidence": 0.0, "source": "none"}
        
        # Add timestamp info
        ts = meta["timestamp"]
        geo["hour"] = ts.hour if ts else 12  # Default to noon if no timestamp
        geo["hashtags"] = meta["hashtags"]
        geo_results.append(geo)
    
    # Build spatial-temporal features
    # For tweets without GPS, use mean lat/lon (center of dataset)
    all_lats = [g["lat"] for g in geo_results if g["lat"] is not None]
    all_lons = [g["lon"] for g in geo_results if g["lon"] is not None]
    mean_lat = np.mean(all_lats) if all_lats else 0.0
    mean_lon = np.mean(all_lons) if all_lons else 0.0
    
    lats  = np.array([g["lat"]  if g["lat"]  is not None else mean_lat for g in geo_results])
    lons  = np.array([g["lon"]  if g["lon"]  is not None else mean_lon for g in geo_results])
    hours = np.array([g["hour"] for g in geo_results], dtype=float)
    
    # Normalize to [0, 1]
    def norm(arr: np.ndarray) -> np.ndarray:
        rng = arr.max() - arr.min()
        if rng < 1e-9:
            return np.zeros_like(arr)
        return (arr - arr.min()) / rng
    
    lat_norm  = norm(lats).reshape(-1, 1)   # [N, 1]
    lon_norm  = norm(lons).reshape(-1, 1)   # [N, 1]
    hour_norm = norm(hours).reshape(-1, 1)  # [N, 1]
    
    # Concatenate: [lat, lon, hour, embedding_768] = 771 features
    # Weight spatial features more: multiply by 5 so they have influence
    # against 768 embedding dimensions
    features = np.hstack([
        lat_norm  * 5,  # Scale spatial features
        lon_norm  * 5,
        hour_norm * 2,
        embeddings,     # [N, 768]
    ])  # → [N, 771]
    
    return features, geo_results


# ── Clustering ────────────────────────────────────────────────
def run_hdbscan(features: np.ndarray,
                min_cluster_size: int = 5,
                min_samples: int = 3) -> np.ndarray:
    """
    Run HDBSCAN on the feature matrix.
    
    Key parameters:
      min_cluster_size: Minimum tweets to form a cluster.
                        Smaller = more clusters (but more noise);
                        Larger = fewer, more reliable clusters.
      min_samples     : Controls how conservative the algorithm is.
                        Higher = stricter clustering = more noise points.
    
    Returns:
        labels array where -1 = noise (doesn't belong to any cluster)
    """
    logger.info(f"Running HDBSCAN on {features.shape[0]} tweets...")
    logger.info(f"  min_cluster_size={min_cluster_size}, min_samples={min_samples}")
    
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",           # Standard distance metric
        cluster_selection_method="eom",  # Excess of Mass (default, works well)
        core_dist_n_jobs=-1,          # Use all CPU cores for distance computation
    )
    
    labels = clusterer.fit_predict(features)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    logger.info(f"Found {n_clusters} clusters, {n_noise} noise points")
    
    return labels


# ── Cluster summarization ─────────────────────────────────────
def summarize_cluster(cluster_df: pd.DataFrame,
                      geo_results: List[Dict],
                      cluster_id: int) -> Dict:
    """
    Build a JSON-friendly summary for one cluster.
    
    Args:
        cluster_df : DataFrame of tweets in this cluster
        geo_results: Parallel list of geo dicts for each tweet
        cluster_id : Integer cluster ID
    
    Returns:
        Dictionary with all cluster info (for API and dashboard)
    """
    # Get geo info for tweets in this cluster
    indices     = cluster_df.index.tolist()
    cluster_geo = [geo_results[i] for i in range(len(geo_results)) if i in indices]
    
    # Compute cluster center: mean of non-None lat/lon
    valid_lats  = [g["lat"] for g in cluster_geo if g["lat"] is not None]
    valid_lons  = [g["lon"] for g in cluster_geo if g["lon"] is not None]
    center_lat  = float(np.mean(valid_lats)) if valid_lats else None
    center_lon  = float(np.mean(valid_lons)) if valid_lons else None
    
    # Dominant label
    labels_list = cluster_df["label"].tolist()
    label_counts = Counter(labels_list)
    dominant_label = label_counts.most_common(1)[0][0]
    
    # Dominant severity
    severity_order = {"critical": 4, "high": 3, "medium": 2, "low": 1, "none": 0}
    severities = cluster_df.get("severity", pd.Series(["none"] * len(cluster_df)))
    max_sev = max(severities.tolist(), key=lambda s: severity_order.get(s, 0),
                  default="none")
    
    # Time range
    timestamps = []
    if "timestamp" in cluster_df.columns:
        timestamps = [t for t in cluster_df["timestamp"].tolist()
                      if t and str(t) not in ("nan", "None", "")]
    
    # Resource needs: collect hashtags from cluster tweets
    all_hashtags = []
    if "tweet_text" in cluster_df.columns:
        import re
        for text in cluster_df["tweet_text"].astype(str).tolist():
            htags = re.findall(r"#(\w+)", text, re.I)
            all_hashtags.extend([h.lower() for h in htags])
    
    # Most representative tweets (up to 3)
    sample_tweets = cluster_df["tweet_text"].astype(str).head(3).tolist()
    
    return {
        "cluster_id":       int(cluster_id),
        "tweet_count":      len(cluster_df),
        "center_lat":       center_lat,
        "center_lon":       center_lon,
        "dominant_label":   dominant_label,
        "severity":         max_sev,
        "start_time":       str(timestamps[0])  if timestamps else None,
        "end_time":         str(timestamps[-1]) if len(timestamps) > 1 else None,
        "top_hashtags":     [h for h, _ in Counter(all_hashtags).most_common(5)],
        "label_distribution": {k: int(v) for k, v in label_counts.items()},
        "sample_tweets":    sample_tweets,
    }


# ── Main pipeline ─────────────────────────────────────────────
def run_clustering(config_path: str = "config.yaml") -> None:
    """Full clustering pipeline: embed → feature build → HDBSCAN → save."""
    
    config = yaml.safe_load(open(config_path))
    paths  = config["paths"]
    clust  = config["clustering"]
    
    # Load test data
    test_path = os.path.join(paths["processed_dir"], "test.csv")
    if not os.path.exists(test_path):
        logger.error("Run preprocessing/dataset_merger.py first")
        sys.exit(1)
    
    df = pd.read_csv(test_path)
    # Filter to disaster tweets only
    df = df[df["label"] != "not_humanitarian"].copy().reset_index(drop=True)
    logger.info(f"Clustering {len(df):,} disaster tweets from test set")
    
    # Embed tweets
    embedder   = TweetEmbedder(model_name=config["models"]["bertweet_model"])
    texts      = df["tweet_text"].fillna("").tolist()
    embeddings = embedder.embed_all(texts, batch_size=32)
    
    # Build features
    features, geo_results = build_features(df, embeddings)
    
    # Run HDBSCAN
    labels = run_hdbscan(features,
                         min_cluster_size=clust["min_cluster_size"],
                         min_samples=clust["min_samples"])
    
    df["cluster_id"] = labels
    
    # Summarize each cluster
    cluster_ids = sorted(set(labels))
    clusters = []
    
    for cid in cluster_ids:
        cluster_mask = df["cluster_id"] == cid
        cluster_df   = df[cluster_mask].copy()
        
        summary = summarize_cluster(cluster_df, geo_results, cid)
        summary["is_noise"] = (cid == -1)
        clusters.append(summary)
    
    # Save
    out_path = paths["clusters_file"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(clusters, f, indent=2, default=str)
    
    # Print summary
    n_real = sum(1 for c in clusters if not c["is_noise"])
    n_noise = sum(1 for c in clusters if c["is_noise"])
    largest = max((c for c in clusters if not c["is_noise"]),
                  key=lambda x: x["tweet_count"], default=None)
    
    print("\n" + "=" * 60)
    print(f"  CLUSTERING COMPLETE")
    print(f"  Found {n_real} clusters + {n_noise} noise cluster")
    print(f"  Saved to: {out_path}")
    if largest:
        loc = f"lat={largest['center_lat']:.2f}, lon={largest['center_lon']:.2f}" \
              if largest["center_lat"] else "unknown location"
        print(f"  Largest cluster: {largest['tweet_count']} tweets near [{loc}]")
        print(f"    Severity: {largest['severity']}")
        print(f"    Label: {largest['dominant_label']}")
    print("=" * 60)
    print("\n  Next: python api/app.py  (start the API server)")


if __name__ == "__main__":
    run_clustering()
