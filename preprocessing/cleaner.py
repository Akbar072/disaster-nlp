"""
preprocessing/cleaner.py -- Tweet Text Cleaning Pipeline
=========================================================
WHAT THIS DOES (plain English):
  Raw tweets are very noisy: URLs, @mentions, emojis, retweet prefixes, and
  hashtags all need to be handled. If we feed noisy text to BERT, it wastes
  its capacity on junk. Clean text -> better model performance.

TOKENIZATION (new concept):
  Tokenization = splitting text into smaller units (tokens) before feeding
  to a model. BERT splits words into subwords (e.g., "flooding" -> "flood", "##ing").
  We clean text BEFORE tokenization so the model sees meaningful content.

LIBRARIES USED:
  - re        : Python's built-in regex engine (pattern matching in text)
  - emoji     : Converts 😢 -> "crying_face" so BERT can read it as a word
  - langdetect: Detects language (English, French, etc.) using n-gram statistics.
                Runs completely offline -- no API call needed.

Usage:
  from preprocessing.cleaner import TweetCleaner
  cleaner = TweetCleaner()
  clean_text = cleaner.clean("RT @user: Need food #KeralaFloods 😢 http://t.co/xyz")
  # -> "need food Kerala Floods crying face"
"""

import re
import logging
from typing import Optional

# emoji: converts emoji to text. Install: pip install emoji
import emoji

# langdetect: detects text language offline. Install: pip install langdetect
from langdetect import detect, LangDetectException

logger = logging.getLogger(__name__)


class TweetCleaner:
    """
    Cleans raw tweet text for NLP processing.
    
    Design principle: every cleaning step is a separate method so you can
    call them individually or chain them all with .clean()
    """
    
    # -- Pre-compiled regex patterns (compiled once at init for speed) --
    # re.compile() converts a pattern string into a fast regex object.
    # We compile once, then reuse thousands of times -> much faster than
    # calling re.sub() with a string pattern each time.
    
    _RE_URL = re.compile(
        r"http\S+|www\.\S+",
        re.IGNORECASE
    )
    # Matches @username mentions (can contain letters, numbers, underscores)
    _RE_MENTION = re.compile(r"@\w+")
    
    # RT prefix: tweets that start with "RT @user:" are retweets
    _RE_RT = re.compile(r"^RT\s+@\w+:\s*", re.IGNORECASE)
    
    # Hashtag pattern: #KeralaFloods -> we want "Kerala Floods"
    # The regex finds a capital letter or boundary within the tag
    _RE_HASHTAG = re.compile(r"#(\w+)")
    
    # Multiple whitespace -> single space
    _RE_WHITESPACE = re.compile(r"\s+")
    
    # Special characters that don't add meaning (keep letters, digits, punctuation)
    _RE_SPECIAL = re.compile(r"[^\w\s,.'!?;:\-]")
    
    def __init__(self, remove_urls: bool = True,
                       remove_mentions: bool = True,
                       expand_hashtags: bool = True,
                       convert_emojis: bool = True,
                       min_words: int = 3) -> None:
        """
        Args:
            remove_urls     : Delete http:// links (they carry no semantic info)
            remove_mentions : Delete @usernames (we want content, not who said it)
            expand_hashtags : Turn #KeralaFloods into "Kerala Floods"
            convert_emojis  : Turn 😢 into "crying_face" (readable by BERT)
            min_words       : Tweets shorter than this after cleaning are discarded
        """
        self.remove_urls      = remove_urls
        self.remove_mentions  = remove_mentions
        self.expand_hashtags  = expand_hashtags
        self.convert_emojis   = convert_emojis
        self.min_words        = min_words
    
    # -- Individual cleaning steps -----------------------------
    
    def strip_rt_prefix(self, text: str) -> str:
        """Remove 'RT @username:' from the start of retweets."""
        return self._RE_RT.sub("", text).strip()
    
    def remove_url(self, text: str) -> str:
        """Delete all URLs. They are useless for semantic meaning."""
        return self._RE_URL.sub(" ", text)
    
    def remove_mention(self, text: str) -> str:
        """Delete @username mentions."""
        return self._RE_MENTION.sub(" ", text)
    
    def expand_hashtag(self, text: str) -> str:
        """
        Expand CamelCase hashtags to readable words.
        
        #KeralaFloods -> "Kerala Floods"
        #nepal2015earthquake -> "nepal2015earthquake"  (no CamelCase, keep as is)
        
        Algorithm: Find capital letters within the hashtag and insert spaces before them.
        """
        def _expand(match: re.Match) -> str:
            tag = match.group(1)  # text after the # symbol
            # Insert space before each capital letter that follows a lowercase letter
            # e.g., "KeralaFloods" -> "Kerala Floods"
            expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)
            # Also split on digits following letters: "Nepal2015" -> "Nepal 2015"
            expanded = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", expanded)
            expanded = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", expanded)
            return expanded
        
        return self._RE_HASHTAG.sub(_expand, text)
    
    def convert_emoji(self, text: str) -> str:
        """
        Convert emoji to their text description.
        
        emoji.demojize() is the function that does this:
          😢 -> :crying_face:
        
        We then strip the colons so it reads naturally:
          :crying_face: -> crying face
        """
        # demojize converts emoji to :name: format
        text = emoji.demojize(text, delimiters=(" ", " "))
        # Remove any leftover colon characters that might appear
        text = text.replace("_", " ")
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Replace multiple spaces/newlines/tabs with a single space."""
        return self._RE_WHITESPACE.sub(" ", text).strip()
    
    def to_lowercase(self, text: str) -> str:
        """Convert all text to lowercase for consistency."""
        return text.lower()
    
    # -- Main pipeline -----------------------------------------
    
    def clean(self, text: str) -> str:
        """
        Run all cleaning steps in the correct order.
        
        Order matters:
          1. Remove RT prefix first (so later steps don't process @username twice)
          2. Expand hashtags BEFORE removing # (we want the word content)
          3. Convert emoji BEFORE removing special chars (emoji -> readable text)
          4. Remove URLs and mentions (no longer needed after emoji conversion)
          5. Lowercase everything
          6. Normalize whitespace last
        
        Returns:
            Cleaned text string, or empty string if text is None/empty.
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Remove "RT @user:" prefix
        text = self.strip_rt_prefix(text)
        
        # Step 2: Expand hashtags (#KeralaFloods -> "Kerala Floods")
        if self.expand_hashtags:
            text = self.expand_hashtag(text)
        
        # Step 3: Convert emoji to text (😢 -> "crying face")
        if self.convert_emojis:
            text = self.convert_emoji(text)
        
        # Step 4: Remove URLs (http://... adds nothing useful)
        if self.remove_urls:
            text = self.remove_url(text)
        
        # Step 5: Remove @mentions
        if self.remove_mentions:
            text = self.remove_mention(text)
        
        # Step 6: Remove remaining special characters (keep letters, digits, basic punctuation)
        text = re.sub(r"[^\w\s,.'!?;:\-]", " ", text)
        
        # Step 7: Lowercase
        text = self.to_lowercase(text)
        
        # Step 8: Normalize whitespace
        text = self.normalize_whitespace(text)
        
        return text
    
    def is_english(self, text: str) -> bool:
        """
        Detect if text is English using langdetect.
        
        langdetect uses character n-gram frequency statistics, the same
        approach as the Compact Language Detector used in Chrome browser.
        It works completely offline -- no API call.
        
        Returns False for very short text (unreliable detection below ~10 chars).
        """
        if not text or len(text.split()) < 3:
            # Too short to reliably detect -- assume English to keep the tweet
            return True
        try:
            return detect(text) == "en"
        except LangDetectException:
            # langdetect fails on some edge cases (e.g. all numbers)
            return True  # Keep it -- better to include than discard
    
    def clean_and_filter(self, text: str) -> Optional[str]:
        """
        Clean tweet text AND apply quality filters.
        
        Returns:
            Cleaned text if it passes all filters.
            None if the tweet should be discarded (too short, not English, etc.)
        """
        if not text or not isinstance(text, str):
            return None
        
        cleaned = self.clean(text)
        
        # Filter 1: Minimum length (very short tweets have no useful content)
        if len(cleaned.split()) < self.min_words:
            return None
        
        # Filter 2: English only (our models are trained on English)
        if not self.is_english(cleaned):
            return None
        
        return cleaned


# -- Quick test when run directly -----------------------------
if __name__ == "__main__":
    cleaner = TweetCleaner()
    
    test_tweets = [
        "RT @CNN: Massive flooding in Kerala 😢 #KeralaFloods need rescue http://t.co/abc123",
        "@user need food water and medical help #NepalEarthquake 🙏🏽",
        "#HarveyFlood survivors looking for clean water and shelter near Houston",
        "RT @RedCross: Distributing food supplies #SyriaRefugees https://bit.ly/xyz",
        "just had coffee lol 😂",  # Non-disaster, should be kept but won't classify as disaster
        "Hilfe! Überschwemmung in Deutschland",  # German - should be filtered
    ]
    
    print("TweetCleaner Demo")
    print("=" * 60)
    for tweet in test_tweets:
        result = cleaner.clean_and_filter(tweet)
        status = "✅ KEPT" if result else "❌ FILTERED"
        print(f"\n{status}")
        print(f"  RAW   : {tweet[:80]}")
        print(f"  CLEAN : {result or '(discarded)'}")
