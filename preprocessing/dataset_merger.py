"""
preprocessing/dataset_merger.py  --  Dataset Merging and Splitting Pipeline
"""
import os, sys, glob, re, logging
from pathlib import Path
from typing import Tuple

import yaml
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))
from preprocessing.cleaner import TweetCleaner

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---- Five unified output labels ----
NOT_HUMANITARIAN = "not_humanitarian"
INFRASTRUCTURE   = "infrastructure_damage"
AFFECTED         = "affected_individuals"
DONATION         = "donation_needs"
RESCUE           = "rescue_volunteering"

# ---- Master label map (verified against every real file) ----
MASTER_LABEL_MAP = {
    # INFRASTRUCTURE
    "infrastructure_and_utilities_damage":          INFRASTRUCTURE,
    "infrastructure_and_utility_damage":            INFRASTRUCTURE,
    "infrastructure_and_utilities":                 INFRASTRUCTURE,
    "infrastructure_damage":                        INFRASTRUCTURE,
    "infrastructure":                               INFRASTRUCTURE,
    # AFFECTED INDIVIDUALS
    "injured_or_dead_people":                       AFFECTED,
    "injured_and_dead":                             AFFECTED,
    "deaths_reports":                               AFFECTED,
    "affected_people":                              AFFECTED,
    "displaced_people_and_evacuations":             AFFECTED,
    "displaced_people":                             AFFECTED,
    "missing_trapped_or_found_people":              AFFECTED,
    "missing,_trapped,_or_found_people":            AFFECTED,
    "missing_or_found_people":                      AFFECTED,
    "people_missing_or_found":                      AFFECTED,
    # DONATION / RESOURCE NEEDS
    "donation_needs_or_offers_or_volunteering_services": DONATION,
    "donations_of_money":                           DONATION,
    "donations_of_supplies_and/or_volunteer_work":  DONATION,
    "shelter_and_supplies":                         DONATION,
    "needs_of_those_affected":                      DONATION,
    "money":                                        DONATION,
    "urgent_needs":                                 DONATION,
    "requests_or_urgent_needs":                     DONATION,
    "treatment":                                    DONATION,
    # RESCUE / VOLUNTEERING
    "rescue_volunteering_or_donation_effort":       RESCUE,
    "volunteer_or_professional_services":           RESCUE,
    "humanitarian_aid_provided":                    RESCUE,
    "requests_for_help/needs":                      RESCUE,
    "response_efforts":                             RESCUE,
    # NOT HUMANITARIAN
    "not_related_or_irrelevant":                    NOT_HUMANITARIAN,
    "not_related_to_crisis":                        NOT_HUMANITARIAN,
    "not_relevant":                                 NOT_HUMANITARIAN,
    "not_humanitarian":                             NOT_HUMANITARIAN,
    "not_informative":                              NOT_HUMANITARIAN,
    "informative":                                  NOT_HUMANITARIAN,
    "non-government":                               NOT_HUMANITARIAN,
    "nongovernment":                                NOT_HUMANITARIAN,
    "other_useful_information":                     NOT_HUMANITARIAN,
    "other_relevant_information":                   NOT_HUMANITARIAN,
    "other_relevant":                               NOT_HUMANITARIAN,
    "sympathy_and_emotional_support":               NOT_HUMANITARIAN,
    "sympathy_and_support":                         NOT_HUMANITARIAN,
    "personal_updates,_sympathy,_support":          NOT_HUMANITARIAN,
    "personal_updates":                             NOT_HUMANITARIAN,
    "personal_only":                                NOT_HUMANITARIAN,
    "personal":                                     NOT_HUMANITARIAN,
    "caution_and_advice":                           NOT_HUMANITARIAN,
    "praying":                                      NOT_HUMANITARIAN,
    "yes":                                          NOT_HUMANITARIAN,
    "no":                                           NOT_HUMANITARIAN,
    "traditional_media":                            NOT_HUMANITARIAN,
    "not_physical_landslide":                       NOT_HUMANITARIAN,
    "physical_landslide":                           NOT_HUMANITARIAN,
    "animal_management":                            NOT_HUMANITARIAN,
    "disease_transmission":                         NOT_HUMANITARIAN,
    "disease_signs_or_symptoms":                    NOT_HUMANITARIAN,
    "prevention":                                   NOT_HUMANITARIAN,
}

SEVERITY_MAP = {
    RESCUE:           "critical",
    AFFECTED:         "critical",
    INFRASTRUCTURE:   "high",
    DONATION:         "medium",
    NOT_HUMANITARIAN: "none",
}


def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _norm_label(raw):
    """lowercase -> strip -> spaces to underscore"""
    s = str(raw).lower().strip()
    s = re.sub(r"\s+", "_", s)
    return s


def _find_col(df, candidates):
    for name in candidates:
        if name in df.columns:
            return name
    for col in df.columns:
        if col.lower() in candidates:
            return col
    return None


def _load_file(fpath):
    """Load CSV or TSV, auto-detect separator."""
    # Detect tab-separation by peeking at first line
    try:
        with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
            first = fh.readline()
        sep = "\t" if ("\t" in first) else ","
    except Exception:
        sep = "\t" if fpath.endswith(".tsv") else ","

    try:
        # encoding_errors replaces the old 'errors' param (added in pandas 1.3).
        # We try the modern form first, fall back for older installs.
        try:
            # Modern pandas (>=1.3): encoding_errors + on_bad_lines
            return pd.read_csv(fpath, sep=sep, dtype=str,
                               on_bad_lines="skip", encoding="utf-8",
                               encoding_errors="replace")
        except TypeError:
            try:
                # pandas 1.0-1.2: on_bad_lines exists but not encoding_errors
                return pd.read_csv(fpath, sep=sep, dtype=str,
                                   on_bad_lines="skip", encoding="utf-8")
            except TypeError:
                # pandas < 1.0: use legacy error_bad_lines
                return pd.read_csv(fpath, sep=sep, dtype=str,
                                   error_bad_lines=False, encoding="utf-8")
    except Exception as e:
        logger.warning(f"Skip {Path(fpath).name}: {e}")
        return pd.DataFrame()


def _build_frame(df, fpath, domain):
    """Extract tweet_text + label_raw from one raw DataFrame."""
    text_col  = _find_col(df, ["tweet_text", "text", "content", "message", "tweet"])
    label_col = _find_col(df, ["label", "class_label", "category", "annotation", "tweet_class"])
    if text_col is None or label_col is None:
        return pd.DataFrame()

    out = pd.DataFrame({
        "tweet_text": df[text_col].astype(str),
        "label_raw":  df[label_col].astype(str),
        "event_name": Path(fpath).stem,
        "domain":     domain,
    })

    id_col = _find_col(df, ["tweet_id", "id", "tweetid"])
    if id_col:
        out["tweet_id"] = df[id_col].astype(str)
    else:
        out["tweet_id"] = [f"{domain}_{Path(fpath).stem}_{i}" for i in range(len(out))]

    return out


def load_crisisnlp(data_dir):
    logger.info(f"Loading CrisisNLP from {data_dir} ...")
    files = (glob.glob(os.path.join(data_dir,"**","*.csv"), recursive=True) +
             glob.glob(os.path.join(data_dir,"**","*.tsv"), recursive=True))
    frames = []
    for fp in sorted(files):
        raw = _load_file(fp)
        if raw.empty:
            continue
        out = _build_frame(raw, fp, "crisisnlp")
        if out.empty:
            continue
        frames.append(out)
        logger.info(f"  Loaded {len(out):,} rows from {Path(fp).name}")
    if not frames:
        logger.warning("No CrisisNLP data found!")
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    logger.info(f"CrisisNLP total: {len(combined):,} rows")
    return combined


def load_humaid(data_dir):
    logger.info(f"Loading HumAID from {data_dir} ...")
    files = glob.glob(os.path.join(data_dir,"**","*.csv"), recursive=True)
    frames = []
    for fp in sorted(files):
        raw = _load_file(fp)
        if raw.empty:
            continue
        out = _build_frame(raw, fp, "humaid")
        if out.empty:
            continue
        frames.append(out)
        logger.info(f"  Loaded {len(out):,} rows from {Path(fp).name}")
    if not frames:
        logger.warning("No HumAID data found!")
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    logger.info(f"HumAID total: {len(combined):,} rows")
    return combined


def map_labels(df):
    """
    Map raw labels to 5 unified categories.
    Uses .copy().reset_index(drop=True) at every filter step to avoid
    the 'cannot reindex on axis with duplicate labels' crash.
    """
    df = df.copy().reset_index(drop=True)          # own copy, clean index

    df["label_norm"] = df["label_raw"].apply(_norm_label)
    df["label"]      = df["label_norm"].map(MASTER_LABEL_MAP)

    bad = df["label"].isna()
    if bad.sum() > 0:
        top_bad = df.loc[bad, "label_norm"].value_counts().head(10)
        logger.warning(f"Dropping {bad.sum():,} rows. Unknown labels:\n{top_bad.to_string()}")

    # filter + fresh copy + fresh index -- all three together kill the crash
    df = df[~bad].copy().reset_index(drop=True)
    df["severity"] = df["label"].map(SEVERITY_MAP).fillna("none")
    return df


def clean_texts(df, cleaner):
    logger.info(f"Cleaning {len(df):,} tweet texts ...")
    df = df.copy().reset_index(drop=True)          # fresh index before apply

    try:
        from tqdm import tqdm
        tqdm.pandas(desc="Cleaning")
        # Use .values to strip the index from the returned Series before assigning
        df["tweet_text_clean"] = df["tweet_text"].progress_apply(
            lambda t: cleaner.clean_and_filter(str(t))
        ).values
    except Exception:
        df["tweet_text_clean"] = df["tweet_text"].apply(
            lambda t: cleaner.clean_and_filter(str(t))
        ).values

    before = len(df)
    df = df.dropna(subset=["tweet_text_clean"]).copy().reset_index(drop=True)
    logger.info(f"Cleaned: {before:,} -> {len(df):,} rows ({before-len(df):,} dropped)")
    return df


def stratified_split(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    train_val, test = train_test_split(
        df, test_size=test_ratio, random_state=seed, stratify=df["label"]
    )
    val_frac = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val, test_size=val_frac, random_state=seed, stratify=train_val["label"]
    )
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))


def run_pipeline(config_path="config.yaml"):
    config = load_config(config_path)
    paths  = config["paths"]
    os.makedirs(paths["processed_dir"], exist_ok=True)

    cleaner = TweetCleaner()

    crisis_df = load_crisisnlp(paths["crisisnlp_dir"])
    humaid_df = load_humaid(paths["humaid_dir"])

    crisis_df = map_labels(crisis_df)
    humaid_df = map_labels(humaid_df)
    logger.info(f"After mapping -- CrisisNLP: {len(crisis_df):,}  HumAID: {len(humaid_df):,}")

    crisis_df = clean_texts(crisis_df, cleaner)
    humaid_df = clean_texts(humaid_df, cleaner)

    KEEP = ["tweet_id","tweet_text_clean","label","severity","domain","event_name"]
    crisis_df = crisis_df[[c for c in KEEP if c in crisis_df.columns]].copy()
    humaid_df = humaid_df[[c for c in KEEP if c in humaid_df.columns]].copy()
    crisis_df = crisis_df.rename(columns={"tweet_text_clean":"tweet_text"})
    humaid_df = humaid_df.rename(columns={"tweet_text_clean":"tweet_text"})

    # Cross-domain test sets (Novelty contribution 1)
    _, _, crisis_test = stratified_split(crisis_df, seed=42)
    _, _, humaid_test = stratified_split(humaid_df, seed=42)
    crisis_test.to_csv(os.path.join(paths["processed_dir"],"crisisnlp_test.csv"), index=False)
    humaid_test.to_csv(os.path.join(paths["processed_dir"],"humaid_test.csv"),   index=False)

    combined = pd.concat([crisis_df, humaid_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"\nCombined: {len(combined):,} rows")
    for lbl, cnt in combined["label"].value_counts().items():
        logger.info(f"  {lbl:<30} {cnt:>7,}  ({100*cnt/len(combined):.1f}%)")

    train, val, test = stratified_split(combined, seed=42)
    train.to_csv(os.path.join(paths["processed_dir"],"train.csv"), index=False)
    val.to_csv(  os.path.join(paths["processed_dir"],"val.csv"),   index=False)
    test.to_csv( os.path.join(paths["processed_dir"],"test.csv"),  index=False)

    print("\n" + "="*60)
    print("STEP 3 COMPLETE")
    print("="*60)
    print(f"  Train : {len(train):,} rows  ->  data/processed/train.csv")
    print(f"  Val   : {len(val):,} rows  ->  data/processed/val.csv")
    print(f"  Test  : {len(test):,} rows  ->  data/processed/test.csv")
    print(f"  CrisisNLP test : {len(crisis_test):,}")
    print(f"  HumAID test    : {len(humaid_test):,}")
    print()
    print("  Next step: python models/disaster_classifier.py --train")


if __name__ == "__main__":
    run_pipeline()
