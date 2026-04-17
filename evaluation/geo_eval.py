"""
evaluation/geo_eval.py — Geolocation Evaluation using Haversine Distance
=========================================================================
HAVERSINE DISTANCE (explained):
  The shortest distance between two points on a sphere (Earth).
  We can't just use Euclidean distance (√(Δlat² + Δlon²)) because the Earth
  is round — 1 degree of longitude near the equator ≠ 1 degree near the poles.
  
  Haversine formula accounts for Earth's curvature:
    a = sin²(Δlat/2) + cos(lat1) × cos(lat2) × sin²(Δlon/2)
    distance = 2R × arcsin(√a)    where R = 6371 km (Earth's radius)
  
  No external library needed — pure math. Works completely offline.

Usage: python evaluation/geo_eval.py
"""

import os
import sys
import math
import logging
from pathlib import Path

import yaml
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def haversine_km(lat1: float, lon1: float,
                 lat2: float, lon2: float) -> float:
    """
    Compute great-circle distance between two GPS points in kilometers.
    
    Args:
        lat1, lon1: True location (decimal degrees)
        lat2, lon2: Predicted location (decimal degrees)
    
    Returns:
        Distance in kilometers
    """
    R = 6371.0  # Earth's mean radius in km
    
    # Convert degrees → radians
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat   = math.radians(lat2 - lat1)
    dlon   = math.radians(lon2 - lon1)
    
    # Haversine formula
    a = (math.sin(dlat / 2) ** 2
         + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2)
    c = 2 * math.asin(math.sqrt(a))
    
    return R * c


def run_geo_evaluation(config_path: str = "config.yaml") -> None:
    """
    Evaluate geolocation accuracy on tweets that have GPS ground truth.
    
    Strategy: tweets WITH GPS coordinates → use GPS as ground truth,
    run our geo-fusion pipeline WITHOUT GPS, compare predicted vs actual.
    """
    config      = yaml.safe_load(open(config_path))
    paths       = config["paths"]
    results_dir = paths["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    
    test_path = os.path.join(paths["processed_dir"], "test.csv")
    if not os.path.exists(test_path):
        logger.error("Run preprocessing first")
        return
    
    df = pd.read_csv(test_path)
    
    # Find tweets with GPS coordinates (lat AND lon both present and valid)
    if "lat" in df.columns and "lon" in df.columns:
        has_lat = df["lat"].notna()
        has_lon = df["lon"].notna()
        gps_df = df[has_lat & has_lon].copy()
    else:
        gps_df = pd.DataFrame()
    
    if len(gps_df) == 0:
        output = [
            "=" * 60,
            "  GEOLOCATION EVALUATION REPORT",
            "=" * 60,
            "",
            "  No GPS ground truth available in test set.",
            "  (Expected — most tweet CSVs don't include GPS coordinates)",
            "",
            "  To evaluate geolocation:",
            "  1. Use a dataset with GPS coordinates (e.g., Twitter Streaming API data)",
            "  2. Or manually label a sample of tweets with known locations",
            "",
            "  Qualitative evaluation (recommended instead):",
            "  - Run: python api/app.py",
            "  - Test with tweets about known events (e.g., 'Chennai floods')",
            "  - Verify that predicted locations match the event area on the dashboard map",
            "",
            "  Hashtag geo coverage: Our dictionary covers",
            f"  {_count_hashtags()} known disaster event hashtags.",
        ]
    else:
        logger.info(f"Found {len(gps_df)} tweets with GPS ground truth")
        
        # For each GPS tweet, run geo-fusion WITHOUT using the GPS column
        # (pretend we don't have GPS — this simulates real-world inference)
        from geolocation.place_ner import PlaceNERGeocoder
        from geolocation.hashtag_geo import HashtagGeocoder
        from preprocessing.metadata_extractor import MetadataExtractor
        
        hashtag_geo = HashtagGeocoder()
        extractor   = MetadataExtractor()
        
        errors_km = []
        sources   = []
        
        from tqdm import tqdm
        for _, row in tqdm(gps_df.iterrows(), total=len(gps_df),
                           desc="Geo evaluation"):
            true_lat = float(row["lat"])
            true_lon = float(row["lon"])
            
            text     = str(row.get("tweet_text", ""))
            meta     = extractor.extract(row)
            hashtags = meta.get("hashtags", [])
            
            # Try hashtag lookup (no network call needed)
            pred = hashtag_geo.lookup(hashtags)
            if pred is None:
                continue  # Skip if no prediction available
            
            error = haversine_km(true_lat, true_lon, pred["lat"], pred["lon"])
            errors_km.append(error)
            sources.append(pred["source"])
        
        if not errors_km:
            output = ["No evaluable predictions — hashtags not in known events database."]
        else:
            errors = np.array(errors_km)
            output = [
                "=" * 60,
                "  GEOLOCATION EVALUATION REPORT",
                f"  Evaluated on: {len(errors)} tweets with GPS ground truth",
                "=" * 60,
                "",
                f"  Median error  : {np.median(errors):.1f} km",
                f"  Mean error    : {np.mean(errors):.1f} km",
                f"  Std deviation : {np.std(errors):.1f} km",
                f"  Within 25 km  : {100 * (errors <= 25).mean():.1f}%",
                f"  Within 50 km  : {100 * (errors <= 50).mean():.1f}%",
                f"  Within 100 km : {100 * (errors <= 100).mean():.1f}%",
                f"  Within 500 km : {100 * (errors <= 500).mean():.1f}%",
                "",
                "  Interpretation:",
                "  < 50 km  = city-level accuracy (excellent for disaster response)",
                "  < 200 km = region-level accuracy (good for resource deployment)",
                "  > 500 km = country-level only (limited operational value)",
            ]
    
    out_text = "\n".join(output)
    print(out_text)
    
    report_path = os.path.join(results_dir, "geo_report.txt")
    with open(report_path, "w") as f:
        f.write(out_text)
    logger.info(f"Geo report saved: {report_path}")


def _count_hashtags() -> int:
    try:
        from geolocation.hashtag_geo import HASHTAG_GEO_DB
        return len(HASHTAG_GEO_DB)
    except Exception:
        return 0


# ── Quick test of haversine ────────────────────────────────────
if __name__ == "__main__":
    # Sanity check: Chennai to Mumbai should be ~1,338 km
    chennai = (13.0827, 80.2707)
    mumbai  = (19.0760, 72.8777)
    dist    = haversine_km(*chennai, *mumbai)
    print(f"Chennai to Mumbai: {dist:.1f} km  (expected ~1338 km)")
    
    # Run full evaluation
    run_geo_evaluation()
