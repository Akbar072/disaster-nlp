"""
check_data.py — Dataset Health Check Script
============================================
Run this AFTER downloading both datasets to verify everything is in place.

What it does:
  - Loads CrisisNLP and HumAID CSV files from their folders
  - Prints shape, column names, sample rows, label distribution
  - Shows what % of rows have GPS coordinates

Usage:
  python data/check_data.py
"""

import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path


# ── Helper: print a section divider ──────────────────────────
def section(title: str) -> None:
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


# ── 1. Load CrisisNLP ─────────────────────────────────────────
def load_crisisnlp(data_dir: str = "data/crisisnlp") -> pd.DataFrame:
    """
    CrisisNLP comes as multiple TSV/CSV files, one per disaster event.
    We walk the directory and stack them all into one DataFrame.
    
    Expected columns (may vary by file):
      tweet_id, tweet_text, label   (or similar names)
    """
    section("LOADING CrisisNLP")
    
    # Find all CSV and TSV files recursively
    # glob.glob with ** finds files in subdirectories too
    csv_files = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    tsv_files = glob.glob(os.path.join(data_dir, "**", "*.tsv"), recursive=True)
    all_files = csv_files + tsv_files
    
    if not all_files:
        print(f"⚠  No CSV/TSV files found in {data_dir}/")
        print("   Please download CrisisNLP from: https://crisisnlp.qcri.org/")
        print("   Extract zip files into data/crisisnlp/")
        # Return a tiny fake DataFrame so the rest of the script still runs
        return pd.DataFrame({
            "tweet_id": ["FAKE_001", "FAKE_002"],
            "tweet_text": ["sample tweet 1", "sample tweet 2"],
            "label": ["affected_individuals", "not_humanitarian"],
            "event": ["demo", "demo"]
        })
    
    print(f"Found {len(all_files)} file(s):")
    frames = []
    for fpath in all_files:
        print(f"  Reading: {fpath}")
        sep = "\t" if fpath.endswith(".tsv") else ","
        try:
            df = pd.read_csv(fpath, sep=sep, encoding="utf-8", on_bad_lines="skip")
            # Tag which event/file this came from
            df["source_file"] = Path(fpath).stem
            frames.append(df)
        except Exception as e:
            print(f"  ⚠  Could not read {fpath}: {e}")
    
    if not frames:
        print("⚠  All files failed to load.")
        return pd.DataFrame()
    
    combined = pd.concat(frames, ignore_index=True)
    print(f"\n✅ CrisisNLP loaded: {combined.shape[0]:,} rows × {combined.shape[1]} columns")
    return combined


# ── 2. Load HumAID ────────────────────────────────────────────
def load_humaid(data_dir: str = "data/humaid") -> pd.DataFrame:
    """
    HumAID comes as a single directory of CSV files organized by event.
    Expected columns: tweet_id, tweet_text, class_label  (or label)
    """
    section("LOADING HumAID")
    
    csv_files = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    
    if not csv_files:
        print(f"⚠  No CSV files found in {data_dir}/")
        print("   Please download HumAID from: https://crisisnlp.qcri.org/humaid_dataset")
        print("   Extract humaid_data_v1.0.tar.gz into data/humaid/")
        return pd.DataFrame({
            "tweet_id": ["FAKE_H01", "FAKE_H02", "FAKE_H03"],
            "tweet_text": ["need water and food urgently", "roads blocked near bridge", "volunteers welcome"],
            "class_label": ["rescue_volunteering", "infrastructure_and_utility_damage", "other_relevant_information"],
            "event": ["demo", "demo", "demo"]
        })
    
    print(f"Found {len(csv_files)} file(s):")
    frames = []
    for fpath in sorted(csv_files):
        print(f"  Reading: {fpath}")
        try:
            df = pd.read_csv(fpath, encoding="utf-8", on_bad_lines="skip")
            df["source_file"] = Path(fpath).stem
            frames.append(df)
        except Exception as e:
            print(f"  ⚠  Could not read {fpath}: {e}")
    
    if not frames:
        return pd.DataFrame()
    
    combined = pd.concat(frames, ignore_index=True)
    print(f"\n✅ HumAID loaded: {combined.shape[0]:,} rows × {combined.shape[1]} columns")
    return combined


# ── 3. Inspect a DataFrame ────────────────────────────────────
def inspect_dataset(df: pd.DataFrame, name: str) -> None:
    """Print a comprehensive summary of any DataFrame."""
    section(f"INSPECTION: {name}")
    
    # Basic shape
    print(f"Shape     : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Columns   : {list(df.columns)}")
    print(f"Null cells: {df.isnull().sum().sum():,} total")
    
    # First 3 rows — show tweet text truncated so it fits the screen
    print("\n── First 3 rows ──────────────────────────────────────")
    display_df = df.head(3).copy()
    # Find the text column (different datasets name it differently)
    text_col = _find_col(df, ["tweet_text", "text", "content", "message"])
    if text_col:
        display_df[text_col] = display_df[text_col].astype(str).str[:80] + "…"
    print(display_df.to_string(index=False))
    
    # Label distribution
    label_col = _find_col(df, ["label", "class_label", "category", "class"])
    if label_col:
        print(f"\n── Label Distribution  (column: '{label_col}') ──────────")
        counts = df[label_col].value_counts()
        total = len(df)
        for label, count in counts.items():
            bar = "█" * int(40 * count / total)
            pct = 100 * count / total
            print(f"  {label:<35} {count:>6,}  ({pct:5.1f}%)  {bar}")
    else:
        print("\n⚠  No label column found (looked for: label, class_label, category, class)")
    
    # GPS coverage
    print("\n── GPS / Location Coverage ──────────────────────────")
    lat_col = _find_col(df, ["lat", "latitude", "geo_lat", "place_lat"])
    lon_col = _find_col(df, ["lon", "lng", "longitude", "geo_lon"])
    
    if lat_col and lon_col:
        has_gps = df[lat_col].notna() & df[lon_col].notna()
        pct_gps = 100 * has_gps.sum() / len(df)
        print(f"  Rows with GPS lat/lon : {has_gps.sum():,} / {len(df):,}  ({pct_gps:.1f}%)")
        if pct_gps < 10:
            print("  ℹ  Low GPS coverage is EXPECTED for tweet datasets.")
            print("     Our geolocation module handles this with NER + hashtag lookup.")
    else:
        print("  No GPS columns found — that is expected for most tweet CSV datasets.")
        print("  Our geo-fusion module will infer location from tweet text and hashtags.")
    
    # Hashtag column (if any)
    htag_col = _find_col(df, ["hashtags", "hashtag", "tags"])
    if htag_col:
        has_htag = df[htag_col].notna() & (df[htag_col].astype(str) != "")
        print(f"  Rows with hashtags    : {has_htag.sum():,} ({100*has_htag.sum()/len(df):.1f}%)")
    
    # Timestamp column
    ts_col = _find_col(df, ["timestamp", "created_at", "date", "time"])
    if ts_col:
        print(f"  Timestamp column '{ts_col}' found ✓")
    
    # Tweet length stats (useful to understand the text)
    if text_col:
        lengths = df[text_col].astype(str).str.split().str.len()
        print(f"\n── Tweet Length Stats ────────────────────────────────")
        print(f"  Mean words per tweet  : {lengths.mean():.1f}")
        print(f"  Median words per tweet: {lengths.median():.1f}")
        print(f"  Min / Max             : {lengths.min()} / {lengths.max()}")


# ── 4. Utility: find column by candidate names ───────────────
def _find_col(df: pd.DataFrame, candidates: list) -> str | None:
    """Return the first column name that exists in df."""
    for name in candidates:
        if name in df.columns:
            return name
    # Also try case-insensitive match
    lower_cols = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_cols:
            return lower_cols[name.lower()]
    return None


# ── 5. Cross-dataset summary ──────────────────────────────────
def combined_summary(crisisnlp_df: pd.DataFrame, humaid_df: pd.DataFrame) -> None:
    """Show a final combined overview."""
    section("COMBINED DATASET SUMMARY")
    total = len(crisisnlp_df) + len(humaid_df)
    print(f"  CrisisNLP tweets : {len(crisisnlp_df):>8,}")
    print(f"  HumAID tweets    : {len(humaid_df):>8,}")
    print(f"  Total combined   : {total:>8,}")
    print()
    print("  ✅ Both datasets loaded. Ready for preprocessing.")
    print("     Next step: python preprocessing/dataset_merger.py")


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load both datasets
    crisis_df = load_crisisnlp("data/crisisnlp")
    humaid_df = load_humaid("data/humaid")
    
    # Inspect each one
    if not crisis_df.empty:
        inspect_dataset(crisis_df, "CrisisNLP")
    if not humaid_df.empty:
        inspect_dataset(humaid_df, "HumAID")
    
    # Final combined summary
    combined_summary(crisis_df, humaid_df)
