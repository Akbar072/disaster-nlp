"""
api/app.py -- FastAPI REST Endpoint
====================================
WHAT IS AN API? (Plain English)
  Like a restaurant counter:
    You (caller)  ->  send an order (HTTP request with JSON)
    Kitchen (our ML models)  ->  processes it
    Returns your dish (JSON response with predictions)

WHAT IS FastAPI?
  A modern Python web framework. Very fast, auto-generates interactive docs.
  Open http://localhost:8000/docs after starting to test ALL endpoints
  with a nice web UI -- no curl commands needed.

SWAGGER UI (/docs):
  FastAPI automatically creates an interactive web page where you can:
    1. Click on any endpoint
    2. Click "Try it out"
    3. Fill in the JSON
    4. Click "Execute"
    5. See the response
  No external tools needed!

STARTUP:
  uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
  Then open: http://localhost:8000/docs
"""

import os
import sys
import json
import time
import logging
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any
from collections import defaultdict
from datetime import datetime

import yaml
import pandas as pd

# fastapi: Web framework. Handles HTTP requests, auto-generates /docs.
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# pydantic: Data validation. Defines the shape of request and response JSON.
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# -- Pydantic models (define JSON structure) -------------------
class TweetMetadata(BaseModel):
    """Optional metadata that can accompany a tweet."""
    timestamp: Optional[str] = None
    hashtags:  Optional[List[str]] = []
    lat:       Optional[float] = None
    lon:       Optional[float] = None


class AnalyzeRequest(BaseModel):
    """Input JSON for POST /analyze"""
    text: str
    metadata: Optional[TweetMetadata] = None


class ResourceEntity(BaseModel):
    entity:     str
    text:       str
    confidence: float


class LocationResult(BaseModel):
    lat:        Optional[float]
    lon:        Optional[float]
    confidence: float
    source:     str


class AnalyzeResponse(BaseModel):
    """Output JSON for POST /analyze"""
    is_disaster:          bool
    disaster_confidence:  float
    label:                str
    severity:             str
    resources:            List[ResourceEntity]
    location:             LocationResult
    cluster_id:           Optional[int]
    timestamp:            Optional[str]
    processing_time_ms:   float


# -- Rate limiter (simple in-memory) --------------------------
class RateLimiter:
    """
    Simple per-IP rate limiter.
    Allows max N requests per minute per IP address.
    Uses a sliding window approach: counts requests in last 60 seconds.
    """
    
    def __init__(self, max_rpm: int = 60) -> None:
        self.max_rpm  = max_rpm
        self.requests: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()
    
    def is_allowed(self, ip: str) -> bool:
        with self._lock:
            now = time.time()
            window_start = now - 60.0
            # Remove requests older than 60 seconds
            self.requests[ip] = [t for t in self.requests[ip] if t > window_start]
            if len(self.requests[ip]) >= self.max_rpm:
                return False
            self.requests[ip].append(now)
            return True


# -- Load config -----------------------------------------------
CONFIG_PATH = "config.yaml"
config = yaml.safe_load(open(CONFIG_PATH))

# -- App initialization ----------------------------------------
app = FastAPI(
    title     = "Disaster NLP API",
    description = """
    Social Media-Based Disaster Zone & Resource Identification API.
    
    Built at NIT Trichy. Analyzes tweets to detect disaster events,
    extract resource needs, and geolocate affected areas.
    
    **All models run locally -- no paid APIs.**
    """,
    version = "1.0.0",
)

# CORS middleware: allows the dashboard HTML to call this API from a browser
# Without CORS, browsers block cross-origin requests for security.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # In production, restrict to your dashboard domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rate_limiter = RateLimiter(max_rpm=config["api"]["rate_limit_rpm"])

# -- Model holders (loaded at startup) -------------------------
class ModelRegistry:
    """Holds all loaded models as class attributes (global singletons)."""
    classifier  = None
    ner         = None
    geo_fusion  = None
    clusters    = None
    stream_df   = None
    stream_idx  = 0
    models_loaded = False


@app.on_event("startup")
async def load_models() -> None:
    """Load all ML models when the server starts."""
    logger.info("Loading models...")
    start = time.time()
    
    try:
        from models.disaster_classifier import DisasterPredictor
        ModelRegistry.classifier = DisasterPredictor(CONFIG_PATH)
        logger.info("✅ Classifier loaded")
    except Exception as e:
        logger.warning(f"Classifier not loaded: {e}")
    
    try:
        from models.resource_ner import NERPredictor
        ModelRegistry.ner = NERPredictor(CONFIG_PATH)
        logger.info("✅ NER model loaded")
    except Exception as e:
        logger.warning(f"NER not loaded: {e}")
    
    try:
        from geolocation.place_ner import GeoFusion
        ModelRegistry.geo_fusion = GeoFusion(CONFIG_PATH)
        logger.info("✅ Geo fusion loaded")
    except Exception as e:
        logger.warning(f"Geo fusion not loaded: {e}")
    
    # Load clusters JSON
    clusters_path = config["paths"]["clusters_file"]
    if os.path.exists(clusters_path):
        with open(clusters_path) as f:
            ModelRegistry.clusters = json.load(f)
        logger.info(f"✅ Loaded {len(ModelRegistry.clusters)} clusters")
    
    # Load test CSV for simulate_stream
    test_path = os.path.join(config["paths"]["processed_dir"], "test.csv")
    if os.path.exists(test_path):
        ModelRegistry.stream_df = pd.read_csv(test_path)
        logger.info(f"✅ Stream simulation ready: {len(ModelRegistry.stream_df)} tweets")
    
    elapsed = time.time() - start
    ModelRegistry.models_loaded = (
        ModelRegistry.classifier is not None
    )
    logger.info(f"Startup complete in {elapsed:.1f}s. "
                f"Models loaded: {ModelRegistry.models_loaded}")


# -- Rate limit middleware -------------------------------------
@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Check rate limit before processing any request."""
    client_ip = request.client.host if request.client else "unknown"
    
    if not rate_limiter.is_allowed(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Max 60 requests/minute."}
        )
    
    return await call_next(request)


# -- Endpoints -------------------------------------------------

@app.get("/health", summary="Health check")
async def health() -> Dict:
    """
    Check if the API is running and models are loaded.
    
    Returns:
        {"status": "ok", "models_loaded": true}
    """
    return {
        "status":        "ok",
        "models_loaded": ModelRegistry.models_loaded,
        "timestamp":     datetime.now().isoformat(),
    }


@app.post("/analyze", response_model=AnalyzeResponse,
          summary="Analyze a tweet for disaster content")
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """
    Main analysis endpoint. Given a tweet text:
    1. Classifies as disaster / not-disaster
    2. Detects severity level
    3. Extracts resource mentions (NEED/OFFER + type)
    4. Geolocates using 4-signal fusion
    
    **Try it**: Click "Try it out", paste a tweet text, click Execute.
    
    Example input:
    ```json
    {
      "text": "need food and water in Chennai flood area urgent",
      "metadata": {"hashtags": ["ChennaiFloods"]}
    }
    ```
    """
    start_time = time.time()
    
    text     = request.text.strip()
    metadata = request.metadata or TweetMetadata()
    
    if not text:
        raise HTTPException(status_code=400, detail="text field is required")
    
    # -- Disaster classification --------------------------------
    is_disaster    = False
    confidence     = 0.0
    label          = "not_humanitarian"
    severity       = "none"
    
    if ModelRegistry.classifier:
        cls_result  = ModelRegistry.classifier.predict(text)
        is_disaster = cls_result["is_disaster"]
        confidence  = cls_result["label_confidence"]
        label       = cls_result["label"]
        severity    = cls_result["severity"]
    else:
        # Fallback: simple keyword check if model not loaded
        keywords = ["flood", "earthquake", "fire", "rescue", "trapped",
                    "need", "urgent", "help", "missing", "damage"]
        is_disaster = any(kw in text.lower() for kw in keywords)
        confidence  = 0.5 if is_disaster else 0.9
    
    # -- Resource NER ------------------------------------------
    resources = []
    if ModelRegistry.ner and is_disaster:
        entities = ModelRegistry.ner.predict(text)
        resources = [
            ResourceEntity(
                entity=e["entity"],
                text=e["text"],
                confidence=e.get("confidence", 0.8),
            )
            for e in entities
        ]
    
    # -- Geolocation -------------------------------------------
    import pandas as pd
    
    # Build a fake "row" from metadata for geo fusion
    row_data = {}
    if metadata.lat:  row_data["lat"] = metadata.lat
    if metadata.lon:  row_data["lon"] = metadata.lon
    row = pd.Series(row_data)
    
    if ModelRegistry.geo_fusion:
        geo = ModelRegistry.geo_fusion.fuse(
            row=row,
            tweet_text=text,
            hashtags=metadata.hashtags or [],
        )
    else:
        # Fallback: try hashtag lookup directly
        from geolocation.hashtag_geo import HashtagGeocoder
        geo_result = HashtagGeocoder().lookup(metadata.hashtags or [])
        geo = geo_result or {"lat": None, "lon": None, "confidence": 0.0, "source": "none"}
    
    location = LocationResult(
        lat=geo.get("lat"),
        lon=geo.get("lon"),
        confidence=geo.get("confidence", 0.0),
        source=geo.get("source", "none"),
    )
    
    # -- Cluster assignment ------------------------------------
    cluster_id = None
    if ModelRegistry.clusters and location.lat and location.lon:
        cluster_id = _find_nearest_cluster(location.lat, location.lon)
    
    elapsed_ms = (time.time() - start_time) * 1000
    
    return AnalyzeResponse(
        is_disaster         = is_disaster,
        disaster_confidence = round(confidence, 4),
        label               = label,
        severity            = severity,
        resources           = resources,
        location            = location,
        cluster_id          = cluster_id,
        timestamp           = metadata.timestamp,
        processing_time_ms  = round(elapsed_ms, 1),
    )


@app.get("/clusters", summary="Get all active event clusters as GeoJSON")
async def get_clusters() -> Dict:
    """
    Returns all clustered disaster events as a GeoJSON FeatureCollection.
    The dashboard map reads this endpoint to draw markers.
    
    GeoJSON is a standard format for geographic data -- Leaflet.js reads it natively.
    """
    if not ModelRegistry.clusters:
        return {"type": "FeatureCollection", "features": []}
    
    features = []
    for cluster in ModelRegistry.clusters:
        if cluster.get("center_lat") is None:
            continue
        if cluster.get("is_noise") and cluster.get("tweet_count", 0) < 2:
            continue  # Skip tiny noise clusters
        
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [cluster["center_lon"], cluster["center_lat"]],
            },
            "properties": {
                "cluster_id":     cluster["cluster_id"],
                "tweet_count":    cluster["tweet_count"],
                "severity":       cluster["severity"],
                "dominant_label": cluster["dominant_label"],
                "start_time":     cluster.get("start_time"),
                "end_time":       cluster.get("end_time"),
                "top_hashtags":   cluster.get("top_hashtags", []),
                "sample_tweets":  cluster.get("sample_tweets", []),
                "label_dist":     cluster.get("label_distribution", {}),
            }
        }
        features.append(feature)
    
    return {"type": "FeatureCollection", "features": features}


@app.get("/simulate_stream", summary="Simulate live tweet stream from test data")
async def simulate_stream() -> Dict:
    """
    Returns the NEXT tweet from the test set with its analysis.
    
    PURPOSE: Simulates a live Twitter stream WITHOUT needing the Twitter API.
    Call this endpoint repeatedly (every 2 seconds) to see tweets being
    analyzed in real-time -- the dashboard's "SIMULATE LIVE" button does this.
    
    WHY THIS IS VALID:
    We replay our test set as if it were live data. The model has never seen
    the test set during training, so these are genuine held-out predictions.
    """
    if ModelRegistry.stream_df is None:
        raise HTTPException(status_code=503, detail="Stream data not loaded")
    
    df = ModelRegistry.stream_df
    
    # Wrap around when we reach the end
    idx = ModelRegistry.stream_idx % len(df)
    ModelRegistry.stream_idx += 1
    
    row  = df.iloc[idx]
    text = str(row.get("tweet_text", "")).strip()
    
    if not text:
        return {"status": "skipped", "reason": "empty tweet"}
    
    # Build analyze request and call the main endpoint
    from fastapi.testclient import TestClient
    
    # Inline analysis (avoid HTTP roundtrip)
    import pandas as pd
    
    # Classifier
    is_disaster, confidence, label, severity = False, 0.5, "not_humanitarian", "none"
    if ModelRegistry.classifier:
        r = ModelRegistry.classifier.predict(text)
        is_disaster = r["is_disaster"]
        confidence  = r["label_confidence"]
        label       = r["label"]
        severity    = r["severity"]
    
    # NER
    resources = []
    if ModelRegistry.ner and is_disaster:
        entities = ModelRegistry.ner.predict(text)
        resources = [{"entity": e["entity"], "text": e["text"]} for e in entities]
    
    # Hashtags from text
    import re
    hashtags = re.findall(r"#(\w+)", text, re.I)
    
    # Geo
    from geolocation.hashtag_geo import HashtagGeocoder
    geo = HashtagGeocoder().lookup(hashtags)
    if geo is None:
        geo = {"lat": None, "lon": None, "confidence": 0.0, "source": "none"}
    
    return {
        "status":              "ok",
        "tweet_index":         int(idx),
        "tweet_text":          text,
        "is_disaster":         is_disaster,
        "disaster_confidence": round(confidence, 3),
        "label":               label,
        "severity":            severity,
        "resources":           resources,
        "location":            geo,
        "true_label":          str(row.get("label", "")),  # For comparison
    }


@app.get("/stats", summary="Overall system statistics")
async def get_stats() -> Dict:
    """Summary statistics for the counter strip on the dashboard."""
    clusters = ModelRegistry.clusters or []
    
    severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0, "none": 0}
    total_tweets = 0
    
    for c in clusters:
        sev = c.get("severity", "none")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        total_tweets += c.get("tweet_count", 0)
    
    return {
        "active_clusters": len([c for c in clusters if not c.get("is_noise")]),
        "critical_clusters": severity_counts.get("critical", 0),
        "high_clusters":     severity_counts.get("high", 0),
        "total_tweets_analyzed": total_tweets,
        "stream_position": ModelRegistry.stream_idx,
    }


def _find_nearest_cluster(lat: float, lon: float) -> Optional[int]:
    """Find the cluster whose center is closest to the given coordinates."""
    import math
    
    best_id   = None
    best_dist = float("inf")
    
    for cluster in (ModelRegistry.clusters or []):
        c_lat = cluster.get("center_lat")
        c_lon = cluster.get("center_lon")
        if c_lat is None or c_lon is None:
            continue
        
        dist = math.sqrt((lat - c_lat) ** 2 + (lon - c_lon) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_id   = cluster["cluster_id"]
    
    return best_id


# -- Run directly ----------------------------------------------
if __name__ == "__main__":
    import uvicorn
    api_cfg = config["api"]
    print("\n" + "=" * 60)
    print("  Starting Disaster NLP API")
    print("=" * 60)
    print(f"  URL      : http://localhost:{api_cfg['port']}")
    print(f"  Docs     : http://localhost:{api_cfg['port']}/docs  <- test here!")
    print(f"  Health   : http://localhost:{api_cfg['port']}/health")
    print("=" * 60)
    uvicorn.run("api.app:app", host=api_cfg["host"], port=api_cfg["port"],
                reload=True, log_level="info")
