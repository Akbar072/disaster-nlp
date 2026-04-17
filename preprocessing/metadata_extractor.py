"""
preprocessing/metadata_extractor.py — Tweet Metadata Extraction
=================================================================
WHAT THIS DOES:
  Extracts structured signals from each tweet row — timestamp, GPS coords,
  hashtags, and engagement numbers. Most rows in our CSV will NOT have GPS.
  That is completely normal and handled gracefully (returns None for missing fields).

  This metadata feeds into:
    - geo_fusion.py  (uses GPS coordinates if present)
    - event_clusterer.py  (uses timestamp for temporal clustering)
    - hashtag_geo.py  (uses hashtag list for location lookup)

Usage:
  from preprocessing.metadata_extractor import MetadataExtractor
  extractor = MetadataExtractor()
  meta = extractor.extract(row)  # row is a pandas Series (one CSV row)
"""

import re
import logging
from datetime import datetime
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class MetadataExtractor:
    """
    Extracts and normalizes metadata from a single tweet row (pandas Series).
    
    Handles missing data gracefully — returns None for any field that
    isn't present rather than crashing.
    """
    
    # Column name candidates for each field.
    # Different datasets name their columns differently, so we try several options.
    _TIMESTAMP_COLS  = ["timestamp", "created_at", "date", "time", "tweet_date"]
    _LAT_COLS        = ["lat", "latitude", "geo_lat", "place_lat", "coordinates_lat"]
    _LON_COLS        = ["lon", "lng", "longitude", "geo_lon", "place_lon", "coordinates_lon"]
    _HASHTAG_COLS    = ["hashtags", "hashtag", "tags", "tweet_hashtags"]
    _RETWEET_COLS    = ["retweet_count", "rt_count", "retweets"]
    _LIKE_COLS       = ["favorite_count", "like_count", "likes", "favorites"]
    _FOLLOWERS_COLS  = ["user_followers_count", "followers", "follower_count"]
    
    # Regex to extract hashtags directly from tweet text (fallback)
    _RE_HASHTAG = re.compile(r"#(\w+)", re.IGNORECASE)
    
    def extract(self, row: pd.Series) -> dict:
        """
        Extract all available metadata from one tweet row.
        
        Args:
            row: One row from a pandas DataFrame (tweet data)
        
        Returns:
            Dictionary with keys:
              timestamp   : datetime or None
              lat         : float or None
              lon         : float or None
              hashtags    : list of strings (may be empty)
              retweet_count : int or None
              like_count    : int or None
              followers     : int or None
              has_gps       : bool  (convenience flag)
        """
        return {
            "timestamp":     self._extract_timestamp(row),
            "lat":           self._extract_float(row, self._LAT_COLS),
            "lon":           self._extract_float(row, self._LON_COLS),
            "hashtags":      self._extract_hashtags(row),
            "retweet_count": self._extract_int(row, self._RETWEET_COLS),
            "like_count":    self._extract_int(row, self._LIKE_COLS),
            "followers":     self._extract_int(row, self._FOLLOWERS_COLS),
            # Convenience flag: True only if BOTH lat AND lon are valid numbers
            "has_gps":       self._has_gps(row),
        }
    
    # ── Private extraction helpers ────────────────────────────
    
    def _find_col(self, row: pd.Series, candidates: list) -> Optional[str]:
        """Return the first candidate column name that exists in this row."""
        for col in candidates:
            if col in row.index:
                return col
        # Case-insensitive fallback
        lower_index = {c.lower(): c for c in row.index}
        for col in candidates:
            if col.lower() in lower_index:
                return lower_index[col.lower()]
        return None
    
    def _extract_float(self, row: pd.Series, candidates: list) -> Optional[float]:
        """
        Extract a float value (lat or lon) from row.
        Returns None if column not found or value is NaN/empty.
        """
        col = self._find_col(row, candidates)
        if col is None:
            return None
        val = row[col]
        if pd.isna(val) or val == "" or val is None:
            return None
        try:
            f = float(val)
            # Sanity check: valid lat is -90 to 90, lon is -180 to 180
            # We can't easily check which one this is without context, so just
            # check it's in the overall valid range
            if not (-180 <= f <= 180):
                return None
            return f
        except (ValueError, TypeError):
            return None
    
    def _extract_int(self, row: pd.Series, candidates: list) -> Optional[int]:
        """Extract an integer value (counts) from row."""
        col = self._find_col(row, candidates)
        if col is None:
            return None
        val = row[col]
        if pd.isna(val) or val == "" or val is None:
            return None
        try:
            return int(float(str(val)))  # float() first handles "123.0" strings
        except (ValueError, TypeError):
            return None
    
    def _extract_timestamp(self, row: pd.Series) -> Optional[datetime]:
        """
        Parse a timestamp from various formats into a Python datetime object.
        
        Handles common formats:
          "2024-01-15T10:30:00"   (ISO 8601)
          "Mon Jan 15 10:30:00 +0000 2024"  (Twitter's old format)
          "2024-01-15 10:30:00"
          "2024/01/15"
        """
        col = self._find_col(row, self._TIMESTAMP_COLS)
        if col is None:
            return None
        val = row[col]
        if pd.isna(val) or val == "" or val is None:
            return None
        
        # Try pandas to_datetime which handles many formats automatically
        try:
            ts = pd.to_datetime(str(val), utc=True, errors="coerce")
            if pd.isna(ts):
                return None
            # Convert to naive datetime (strip timezone info) for simplicity
            return ts.to_pydatetime().replace(tzinfo=None)
        except Exception:
            return None
    
    def _extract_hashtags(self, row: pd.Series) -> list:
        """
        Extract hashtag list from dedicated column OR from tweet text.
        
        First tries a dedicated hashtag column (some datasets have this).
        Falls back to regex-parsing the tweet text for # symbols.
        
        Returns list of hashtag strings WITHOUT the # symbol.
        E.g., ["KeralaFloods", "rescue", "IndiaFlood"]
        """
        # Try dedicated hashtag column first
        col = self._find_col(row, self._HASHTAG_COLS)
        if col is not None:
            val = row[col]
            if val and not pd.isna(val) and str(val).strip():
                raw = str(val)
                # Column might be formatted as: "#tag1 #tag2" or "tag1,tag2" or "['tag1', 'tag2']"
                # Strip # symbols and split on common separators
                tags = re.findall(r"[#]?(\w+)", raw)
                if tags:
                    return [t.lower() for t in tags if len(t) > 1]
        
        # Fallback: extract from tweet text using regex
        text_col = self._find_col(row, ["tweet_text", "text", "content", "message"])
        if text_col is not None:
            text = str(row[text_col])
            tags = self._RE_HASHTAG.findall(text)
            return [t.lower() for t in tags if len(t) > 1]
        
        return []  # Return empty list, never None
    
    def _has_gps(self, row: pd.Series) -> bool:
        """Return True only if both valid lat AND lon are present."""
        lat = self._extract_float(row, self._LAT_COLS)
        lon = self._extract_float(row, self._LON_COLS)
        return lat is not None and lon is not None


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    extractor = MetadataExtractor()
    
    # Simulate different row formats we might see in the datasets
    test_rows = [
        pd.Series({
            "tweet_id": "001",
            "tweet_text": "Need food and water #KeralaFloods #rescue",
            "created_at": "2018-08-20T14:30:00",
            "lat": 10.8505,
            "lon": 76.2711,
            "retweet_count": 45,
        }),
        pd.Series({
            "tweet_id": "002",
            "tweet_text": "Roads blocked near bridge #HarveyFlood",
            "timestamp": "2017-08-27 08:15:00",
            # No GPS — this is the common case
            "favorite_count": 12,
        }),
        pd.Series({
            "tweet_id": "003",
            "tweet_text": "Distributing supplies at camp #SyriaRefugees",
            # No metadata at all — only text
        }),
    ]
    
    print("MetadataExtractor Demo")
    print("=" * 60)
    for i, row in enumerate(test_rows, 1):
        meta = extractor.extract(row)
        print(f"\nRow {i}:")
        for key, val in meta.items():
            print(f"  {key:<16}: {val}")
