"""
simulate_demo.py — End-to-End Live Demo Script
================================================
Run this to show the ENTIRE system working in one terminal window.

What it does:
  1. Starts FastAPI server in a background thread
  2. Waits for models to load
  3. Reads 50 tweets from test.csv one by one (1 second delay)
  4. Calls POST /analyze for each tweet
  5. Prints color-coded output:
       GREEN  = non-disaster tweet (skipped)
       YELLOW = low/medium severity disaster tweet
       RED    = high/critical alert tweet
  6. Prints final statistics summary

Usage:
  python simulate_demo.py

This script is the demo to show evaluators. No extra setup needed
beyond having trained models and processed data.
"""

import os
import sys
import time
import json
import threading
import subprocess
from pathlib import Path
from typing import Dict, List

# colorama: Adds cross-platform colored terminal text (works on Windows too)
# GREEN, YELLOW, RED colors without any extra terminal setup
try:
    from colorama import init, Fore, Back, Style
    init(autoreset=True)  # Reset color after each print
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False
    # Fallback: define dummy color objects that return empty strings
    class _NoColor:
        def __getattr__(self, _): return ""
    Fore = Style = Back = _NoColor()

import requests
import pandas as pd

# ── Configuration ─────────────────────────────────────────────
API_BASE     = "http://localhost:8000"
TEST_CSV     = "data/processed/test.csv"
N_TWEETS     = 50          # How many tweets to simulate
DELAY_SEC    = 1.0         # Seconds between tweets
STARTUP_WAIT = 12          # Seconds to wait for FastAPI to start


# ── Color helpers ─────────────────────────────────────────────
def green(text: str) -> str:
    return f"{Fore.GREEN}{text}{Style.RESET_ALL}"

def yellow(text: str) -> str:
    return f"{Fore.YELLOW}{text}{Style.RESET_ALL}"

def red(text: str) -> str:
    return f"{Fore.RED}{Style.BRIGHT}{text}{Style.RESET_ALL}"

def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Style.RESET_ALL}"

def bold(text: str) -> str:
    return f"{Style.BRIGHT}{text}{Style.RESET_ALL}"


# ── Start FastAPI server in background ───────────────────────
def start_api_server() -> subprocess.Popen:
    """
    Start uvicorn in a background subprocess.
    We use Popen (non-blocking) so our demo script keeps running.
    """
    print(cyan("\n━━━ Starting FastAPI server in background... ━━━"))
    
    # Build the uvicorn command
    cmd = [
        sys.executable, "-m", "uvicorn",
        "api.app:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--log-level", "warning",  # Quiet logs so they don't clutter demo output
    ]
    
    # stdout=subprocess.DEVNULL suppresses server output in this terminal
    # We redirect stderr to a log file for debugging
    log_file = open("api_server.log", "w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=log_file,
        cwd=os.getcwd(),
    )
    print(f"  Server PID: {proc.pid}")
    print(f"  Logs: api_server.log")
    return proc


def wait_for_api(max_wait: int = STARTUP_WAIT) -> bool:
    """
    Poll /health endpoint until server is ready or timeout.
    Returns True if server started successfully.
    """
    print(cyan(f"\nWaiting for API to start (up to {max_wait}s)..."), end="", flush=True)
    
    for i in range(max_wait):
        try:
            resp = requests.get(f"{API_BASE}/health", timeout=2)
            if resp.status_code == 200:
                data = resp.json()
                print(green(f" ✅ Ready! Models loaded: {data.get('models_loaded', False)}"))
                return True
        except Exception:
            pass
        print(".", end="", flush=True)
        time.sleep(1)
    
    print(red(" ✗ Timeout"))
    return False


# ── Analyze one tweet ─────────────────────────────────────────
def analyze_tweet(text: str, hashtags: List[str] = None) -> Dict:
    """
    Call POST /analyze for a single tweet.
    Returns the response dict or an error dict.
    """
    payload = {
        "text": text,
        "metadata": {
            "hashtags": hashtags or [],
        }
    }
    
    try:
        resp = requests.post(
            f"{API_BASE}/analyze",
            json=payload,
            timeout=30,  # Longer timeout for CPU inference
        )
        return resp.json()
    except requests.exceptions.Timeout:
        return {"error": "timeout", "is_disaster": False, "severity": "none"}
    except Exception as e:
        return {"error": str(e), "is_disaster": False, "severity": "none"}


# ── Print one tweet result ─────────────────────────────────────
def print_tweet_result(i: int, text: str, result: Dict) -> str:
    """
    Print colored analysis result for one tweet.
    Returns the severity category for statistics tracking.
    """
    is_disaster = result.get("is_disaster", False)
    severity    = result.get("severity", "none")
    label       = result.get("label", "unknown")
    confidence  = result.get("disaster_confidence", 0.0)
    resources   = result.get("resources", [])
    location    = result.get("location", {})
    error       = result.get("error")
    
    # Truncate tweet for display
    display_text = text[:90] + ("…" if len(text) > 90 else "")
    
    if error:
        print(yellow(f"  [{i:3d}] ⚠ ERROR: {error}"))
        return "error"
    
    if not is_disaster:
        # Non-disaster: print in green (just log, don't alert)
        print(green(f"  [{i:3d}] ✓ {display_text}"))
        return "non_disaster"
    
    elif severity in ("high", "critical"):
        # High/critical: RED ALERT
        print()
        print(red(f"  ┌─ [{i:3d}] 🚨 CRITICAL ALERT ─────────────────────────────────"))
        print(red(f"  │  Text    : {display_text}"))
        print(red(f"  │  Category: {label}  |  Severity: {severity.upper()}  |  Conf: {confidence:.2f}"))
        if resources:
            res_str = ", ".join(f"{r.get('entity','?')}:{r.get('text','?')}" for r in resources[:3])
            print(red(f"  │  Resources: {res_str}"))
        if location.get("lat"):
            print(red(f"  │  Location: {location['lat']:.3f}, {location['lon']:.3f}"
                       f" (conf={location.get('confidence',0):.2f}, src={location.get('source','?')})"))
        print(red(f"  └{'─'*63}"))
        print()
        return "alert"
    
    else:
        # Low/medium: YELLOW warning
        print(yellow(f"  [{i:3d}] ⚠ [{severity.upper():<6}] {display_text}"))
        if resources:
            res_str = ", ".join(r.get("entity", "?") for r in resources[:2])
            print(yellow(f"         Resources: {res_str}"))
        return "warning"


# ── Main demo ─────────────────────────────────────────────────
def run_demo() -> None:
    """Main demo function. Orchestrates the full end-to-end simulation."""
    
    print()
    print(cyan("━" * 65))
    print(cyan("  Disaster NLP — End-to-End Live Demo"))
    print(cyan("  NIT Trichy MTech CSE Project"))
    print(cyan("━" * 65))
    
    # ── Start server ───────────────────────────────────────────
    server_proc = start_api_server()
    
    # Wait for it to be ready
    if not wait_for_api():
        print(red("\n✗ API failed to start. Check api_server.log for errors."))
        print(yellow("  Alternative: open a second terminal and run:"))
        print(yellow("  uvicorn api.app:app --reload"))
        print(yellow("  Then run this demo again."))
        server_proc.terminate()
        sys.exit(1)
    
    # ── Load test data ─────────────────────────────────────────
    if not os.path.exists(TEST_CSV):
        print(red(f"\n✗ Test data not found: {TEST_CSV}"))
        print(yellow("  Run: python preprocessing/dataset_merger.py"))
        server_proc.terminate()
        sys.exit(1)
    
    df = pd.read_csv(TEST_CSV)
    # Sample N_TWEETS rows, mix of disaster and non-disaster
    # Ensure we have some of each for a good demo
    disaster_rows    = df[df["label"] != "not_humanitarian"].sample(
        min(35, len(df[df["label"] != "not_humanitarian"])), random_state=42
    )
    non_disaster_rows = df[df["label"] == "not_humanitarian"].sample(
        min(15, len(df[df["label"] == "not_humanitarian"])), random_state=42
    )
    sample_df = pd.concat([disaster_rows, non_disaster_rows]).sample(
        frac=1, random_state=42  # Shuffle so they're interleaved
    ).head(N_TWEETS).reset_index(drop=True)
    
    print(f"\n{cyan('━'*65)}")
    print(f"  Processing {len(sample_df)} tweets  |  1 second delay each")
    print(f"  {green('GREEN')} = non-disaster  |  "
          f"{yellow('YELLOW')} = low/medium  |  "
          f"{red('RED')} = critical alert")
    print(f"{cyan('━'*65)}\n")
    
    # ── Process each tweet ─────────────────────────────────────
    stats = {
        "total":       0,
        "non_disaster": 0,
        "warning":     0,
        "alert":       0,
        "error":       0,
        "response_times_ms": [],
    }
    
    import re
    
    for i, (_, row) in enumerate(sample_df.iterrows(), 1):
        text      = str(row.get("tweet_text", "")).strip()
        true_label = str(row.get("label", "unknown"))
        
        if not text:
            continue
        
        # Extract hashtags from tweet text
        hashtags = re.findall(r"#(\w+)", text, re.I)
        
        t_start = time.time()
        result  = analyze_tweet(text, hashtags)
        elapsed = (time.time() - t_start) * 1000
        
        category = print_tweet_result(i, text, result)
        
        stats["total"] += 1
        stats[category] = stats.get(category, 0) + 1
        if not result.get("error"):
            stats["response_times_ms"].append(elapsed)
        
        time.sleep(DELAY_SEC)
    
    # ── Final statistics ───────────────────────────────────────
    print(f"\n{cyan('━'*65)}")
    print(bold(cyan("  DEMO COMPLETE — Final Statistics")))
    print(f"{cyan('━'*65)}")
    print(f"  Tweets processed   : {stats['total']}")
    print(green(f"  Non-disaster       : {stats['non_disaster']}"))
    print(yellow(f"  Low/medium alerts  : {stats.get('warning', 0)}"))
    print(red(f"  HIGH/CRITICAL alerts: {stats.get('alert', 0)}"))
    
    if stats["response_times_ms"]:
        avg_ms = sum(stats["response_times_ms"]) / len(stats["response_times_ms"])
        max_ms = max(stats["response_times_ms"])
        print(f"\n  Avg inference time : {avg_ms:.0f} ms / tweet")
        print(f"  Max inference time : {max_ms:.0f} ms / tweet")
    
    disaster_count = stats.get("warning", 0) + stats.get("alert", 0)
    if stats["total"] > 0:
        detection_rate = 100 * disaster_count / stats["total"]
        print(f"  Disaster detection : {disaster_count}/{stats['total']} ({detection_rate:.1f}%)")
    
    print(f"\n{cyan('━'*65)}")
    print(bold("  SYSTEM COMPONENTS DEMONSTRATED:"))
    print("  ✅ BERTweet fine-tuned disaster classifier")
    print("  ✅ BERT-CRF resource NER tagger")
    print("  ✅ 4-signal geolocation fusion")
    print("  ✅ FastAPI REST endpoint")
    print("  ✅ Simulated live stream (no Twitter API needed)")
    print()
    print(f"  Dashboard: {cyan('http://localhost:8080')}  (open dashboard/index.html)")
    print(f"  API Docs : {cyan('http://localhost:8000/docs')}")
    print(f"{cyan('━'*65)}\n")
    
    # ── Cleanup ────────────────────────────────────────────────
    input(yellow("  Press ENTER to stop the API server and exit..."))
    server_proc.terminate()
    print(green("  Server stopped. Demo complete!"))


if __name__ == "__main__":
    try:
        run_demo()
    except KeyboardInterrupt:
        print(yellow("\n\n  Demo interrupted by user."))
        sys.exit(0)
