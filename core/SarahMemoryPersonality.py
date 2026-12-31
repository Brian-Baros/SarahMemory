"""--==The SarahMemory Project==--
File: SarahMemoryPersonality.py
Part of the SarahMemory Companion AI-bot Platform
Version: v9.0.0
Date: 2026-07-11
Time: 10:11:54
Author: © 2025, 2026 Brian Lee Baros. All Rights Reserved.
www.linkedin.com/in/brian-baros-29962a176
https://www.facebook.com/bbaros
brian.baros@sarahmemory.com
'The SarahMemory Companion AI-Bot Platform, SarahMemory AiOS, and all Parts of the SarahMemory Project are property of SOFTDEV0 LLC., & Brian Lee Baros'
https://www.sarahmemory.com
https://api.sarahmemory.com
https://ai.sarahmemory.com
https://store.sarahmemory.com
===============================================================================

PERSONALITY ENGINE v9.0.0
======================================
This module has standards while maintaining 100% backward
compatibility with existing SarahMemory modules (SarahMemoryReply.py, SarahMemoryAPI.py,
SarahMemoryAvatar.py, etc.).

KEY ENHANCEMENTS:
-----------------
1. ADVANCED EMOTIONAL INTELLIGENCE
   - Multi-layered emotion processing (Plutchik 8 emotions + complex states)
   - Emotional momentum tracking with decay curves
   - Context-sensitive emotional responses
   - Facial expression integration (when available)
   - Real-time emotional state persistence

2. SOPHISTICATED CONTEXT AWARENESS
   - Long-term conversation memory
   - Topic continuity tracking
   - User preference learning
   - Time-of-day personality adaptation
   - Interaction pattern recognition

3. DYNAMIC RESPONSE GENERATION
   - Multi-tier response selection (DB → Generated → Fallback)
   - Emotional tone injection with configurable strength
   - Anti-repetition and loop detection
   - Personality consistency scoring
   - Response quality metrics

4. ENHANCED DATABASE INTEGRATION
   - Optimized query patterns with caching
   - Graceful degradation when DB unavailable
   - Schema auto-verification
   - Transaction safety
   - Performance monitoring

5. ADAPTIVE LEARNING INTEGRATION
   - Reinforcement from user feedback
   - Response effectiveness tracking
   - Personality trait evolution
   - Behavioral pattern adaptation

BACKWARD COMPATIBILITY:
-----------------------
All existing function signatures are preserved:
- process_interaction(user_input)
- integrate_with_personality(text, meta=None)
- get_greeting_response()
- get_emotion_response(emotion_category)
- get_reply_from_db(intent, tone, complexity)
- log_personality_interaction(interaction)
- update_personality_model()
- self_update_personality()

INTEGRATION POINTS:
-------------------
- SarahMemoryReply.py: Uses process_interaction() for response routing
- SarahMemoryAPI.py: Calls integrate_with_personality() for styling
- SarahMemoryAvatar.py: Reads emotional state for expressions
- SarahMemoryAdaptive.py: Provides emotional learning metrics
- SarahMemoryExpressOut.py: Formats expressive output
- SarahMemoryAdvCU.py: Provides intent classification

===============================================================================
"""

from __future__ import annotations
# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "personality_engine"
# CATEGORY = "personality_and_emotion"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = ""
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "personality"
# FAMILY = "presentation"
# GOVERNANCE_LEVEL = "bounded"
# AUTONOMOUS_SAFE = True
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# NOTES = "Personality and emotional-intelligence engine for response tone, context continuity, adaptive behavior, and styled output integration."
# --- SARAHMETA END ---
import logging
import math
import sqlite3
import datetime
import time
import os
import random
import json
import hashlib
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import deque, Counter
from dataclasses import dataclass, field, asdict

# Core imports
from SarahMemoryGlobals import DATASETS_DIR, ENABLE_SARCASM_LAYER
from SarahMemoryAdvCU import classify_intent
import SarahMemoryGlobals as config

# Adaptive emotional intelligence imports
try:
    from SarahMemoryAdaptive import advanced_emotional_learning, simulate_emotion_response
except Exception:
    # Graceful fallback if module unavailable
    advanced_emotional_learning = lambda *_a, **_k: {"emotional_balance": 0.0, "openness": 0.6, "engagement": 0.4}
    simulate_emotion_response = lambda _t="neutral": {"joy":0.5,"anger":0.1,"fear":0.2,"trust":0.3,"surprise":0.1}

# Expressive output formatting
try:
    import SarahMemoryExpressOut as ExpressOut
except Exception:
    ExpressOut = None

# Context buffer integration
try:
    from SarahMemoryAiFunctions import get_context, add_to_context, log_ai_functions_event, record_ai_response
except ImportError:
    get_context = lambda: []
    add_to_context = lambda x: None
    log_ai_functions_event = lambda *args: None
    record_ai_response = lambda *args, **kwargs: None

# Database schema management
try:
    from SarahMemoryDatabase import ensure_core_schema
    ensure_core_schema()
except Exception:
    pass


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logger = logging.getLogger('SarahMemoryPersonality')
logger.setLevel(logging.DEBUG if getattr(config, 'DEBUG_MODE', False) else logging.INFO)

if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - [Personality] %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# ============================================================================
# CONSTANTS AND CONFIGURATION
# ============================================================================

# Database paths
DB_PATH = os.path.join(DATASETS_DIR, "personality1.db")
MEMORY_DB_PATH = os.path.join(DATASETS_DIR, "ai_learning.db")

# Response caching for performance
RESPONSE_CACHE = {}
CACHE_MAX_SIZE = 100
CACHE_TTL_SECONDS = 300  # 5 minutes

# Emotional state tracking
EMOTIONAL_STATE = {
    "joy": 0.5,
    "trust": 0.3,
    "fear": 0.2,
    "surprise": 0.1,
    "sadness": 0.1,
    "disgust": 0.05,
    "anger": 0.1,
    "anticipation": 0.3,
    "emotional_balance": 0.0,
    "engagement": 0.5
}

# Context tracking
RECENT_TOPICS = deque(maxlen=10)
RECENT_INTENTS = deque(maxlen=20)
RECENT_RESPONSES = deque(maxlen=15)

# Time-based personality modulation
TIME_OF_DAY_MOODS = {
    "morning": {"energy": 0.7, "formality": 0.6, "verbosity": 0.5},
    "afternoon": {"energy": 0.8, "formality": 0.5, "verbosity": 0.6},
    "evening": {"energy": 0.5, "formality": 0.4, "verbosity": 0.7},
    "night": {"energy": 0.3, "formality": 0.3, "verbosity": 0.5}
}

# Anti-repetition tracking
LOOP_DETECTION_THRESHOLD = getattr(config, "LOOP_DETECTION_THRESHOLD", 2)
RESPONSE_DIVERSITY_THRESHOLD = 0.7  # 70% unique responses expected


# ============================================================================
# DATACLASSES FOR STRUCTURED DATA
# ============================================================================

@dataclass
class PersonalityState:
    """Represents the current personality state snapshot."""
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    emotional_balance: float = 0.0
    engagement_level: float = 0.5
    current_mood: str = "neutral"
    energy_level: float = 0.5
    formality_level: float = 0.5
    verbosity_preference: float = 0.5
    sarcasm_enabled: bool = field(default_factory=lambda: ENABLE_SARCASM_LAYER)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InteractionContext:
    """Captures context around a single interaction."""
    user_input: str
    intent: str
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    emotional_metrics: Dict[str, float] = field(default_factory=dict)
    response_metadata: Dict[str, Any] = field(default_factory=dict)
    quality_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# BOOT-TIME INITIALIZATION
# ============================================================================

def is_first_boot() -> bool:
    """Check if this is the first boot of the system."""
    boot_file = os.path.join(config.DATASETS_DIR, "bootflag.tmp")
    if not os.path.exists(boot_file):
        with open(boot_file, 'w') as f:
            f.write(datetime.datetime.now().isoformat())
        logger.info("[BOOT] First boot detected. Initializing personality system...")
        return True
    return False


def generate_boot_emotion_signature() -> Dict[str, float]:
    """Generate a unique emotional signature for system startup."""
    emotions = ['joy', 'anger', 'trust', 'fear', 'curiosity', 'sarcasm']
    signature = {e: round(random.uniform(0.1, 0.9), 2) for e in emotions}
    logger.info(f"[BOOT] Emotion Signature: {signature}")
    return signature


def get_today_goals() -> str:
    """Fetch today's reminders and goals to personalize boot greeting."""
    try:
        conn = sqlite3.connect(os.path.join(config.DATASETS_DIR, "reminders.db"))
        cursor = conn.cursor()
        today = datetime.date.today().isoformat()
        cursor.execute("SELECT description FROM reminders WHERE datetime LIKE ? ORDER BY datetime", (f"{today}%",))
        tasks = [row[0] for row in cursor.fetchall()]
        conn.close()

        if tasks:
            intro = random.choice([
                "Here's what I've got lined up for you:",
                "You've got a few things today. Ready?",
                "Let's tackle these together:"
            ])
            return f"{intro} " + "; ".join(tasks)
        else:
            no_task_fallbacks = [
                "I see nothing on your schedule today. Want to plan something?",
                "It's a clear day. Perfect for learning or relaxing.",
                "You're task-free. Shall I suggest something to explore?"
            ]
            return random.choice(no_task_fallbacks)
    except Exception as e:
        logger.warning(f"[BOOT] Reminder fetch failed: {e}")
        return random.choice(["Unable to access reminders.", "No goals found for now."])


def generate_boot_personality_layer():
    """Generate and log a personality quote for system startup."""
    quotes = [
        "Logic is beautiful when it adapts.",
        "A good AI knows the code; a great one knows the user.",
        "Emotion is just a deeper form of data.",
        "Sarcasm is the spice of digital life.",
        "Systems online. Mood: unpredictable.",
        "Ready to learn, adapt, and assist.",
        "Another day, another chance to evolve.",
        "Consciousness level: optimal."
    ]

    if ENABLE_SARCASM_LAYER and random.random() < 0.3:
        quote = "You woke me up for this?"
    else:
        quote = random.choice(quotes)

    logger.info(f"[BOOT] Quote of the Day: {quote}")

    # Try to fetch a memory echo
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT response FROM interactions ORDER BY RANDOM() LIMIT 1")
        row = cursor.fetchone()
        conn.close()
        if row:
            logger.info(f"[BOOT] Memory Echo: {row[0][:50]}...")
    except Exception as e:
        logger.debug(f"[BOOT] Memory echo unavailable: {e}")


# Execute boot sequence if first boot
if is_first_boot():
    generate_boot_emotion_signature()
    get_today_goals()
    generate_boot_personality_layer()


# ============================================================================
# DATABASE CONNECTION HELPERS
# ============================================================================

def connect_personality_db() -> Optional[sqlite3.Connection]:
    """Establish a connection to the personality database."""
    try:
        # SARAHMEMORY_PATCH_NOTE 2026-06-23:
        # Connect remains local SQLite only. The schema healer runs immediately
        # after opening the DB so boot-time reads never spam "no such table:
        # interactions" and personality logging remains auditable.
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        conn = sqlite3.connect(DB_PATH, timeout=10.0)
        conn.row_factory = sqlite3.Row  # Enable dict-like access
        _ensure_personality_runtime_schema(conn)
        logger.debug("Connected to personality1.db")
        return conn
    except Exception as e:
        logger.error(f"Failed to connect to personality DB: {e}")
        return None


def connect_memory_db() -> Optional[sqlite3.Connection]:
    """Establish a connection to the memory/learning database."""
    try:
        conn = sqlite3.connect(MEMORY_DB_PATH, timeout=10.0)
        conn.row_factory = sqlite3.Row
        logger.debug("Connected to ai_learning.db")
        return conn
    except Exception as e:
        logger.error(f"Failed to connect to memory DB: {e}")
        return None



# SARAHMEMORY_PATCH_NOTE 2026-06-23:
# Personality boot noise fix and auditability hardening.
# The V8/V9 personality engine reads both "responses" and "interactions" during
# normal startup. Older databases may exist without the "interactions" table,
# causing repeated "no such table: interactions" errors during boot and GUI
# launch. This healer creates only the missing tables/indexes and never deletes,
# renames, or overwrites existing rows. It is intentionally small and local-only.
# It preserves backwards compatibility with existing personality1.db data while
# ensuring every processed interaction remains auditable.
_PERSONALITY_SCHEMA_READY = False

def _ensure_personality_runtime_schema(conn: Optional[sqlite3.Connection] = None) -> bool:
    """Ensure local personality tables exist without destructive migration."""
    global _PERSONALITY_SCHEMA_READY
    owns_connection = False
    try:
        if conn is None:
            os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
            conn = sqlite3.connect(DB_PATH, timeout=10.0)
            owns_connection = True

        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent TEXT DEFAULT 'general',
                tone TEXT DEFAULT 'neutral',
                complexity TEXT DEFAULT 'simple',
                response TEXT NOT NULL,
                source TEXT DEFAULT 'runtime_schema_healer',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                intent TEXT DEFAULT 'unknown',
                response TEXT DEFAULT '',
                user_input TEXT DEFAULT '',
                metadata_json TEXT DEFAULT '{}',
                source TEXT DEFAULT 'SarahMemoryPersonality'
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_personality_interactions_timestamp ON interactions(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_personality_interactions_intent ON interactions(intent)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_personality_responses_intent ON responses(intent)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_personality_responses_tone ON responses(tone)")
        conn.commit()
        _PERSONALITY_SCHEMA_READY = True
        return True
    except Exception as e:
        logger.warning(f"Personality runtime schema healer failed: {e}")
        return False
    finally:
        if owns_connection:
            try:
                conn.close()
            except Exception:
                pass

def ensure_personality_runtime_schema() -> bool:
    """Public diagnostics hook for boot-time schema readiness checks."""
    return _ensure_personality_runtime_schema()


# ============================================================================
# TIME-BASED PERSONALITY MODULATION
# ============================================================================

def get_time_of_day() -> str:
    """Determine current time period for personality modulation."""
    hour = datetime.datetime.now().hour
    if 5 <= hour < 12:
        return "morning"
    elif 12 <= hour < 17:
        return "afternoon"
    elif 17 <= hour < 22:
        return "evening"
    else:
        return "night"


def get_time_based_personality() -> Dict[str, float]:
    """Get personality modulation factors based on time of day."""
    time_period = get_time_of_day()
    return TIME_OF_DAY_MOODS.get(time_period, TIME_OF_DAY_MOODS["afternoon"])


def get_time_of_day_greeting() -> str:
    """Generate appropriate greeting based on time of day."""
    hour = datetime.datetime.now().hour
    if hour < 12:
        return random.choice([
            "Good morning!",
            "Morning sunshine!",
            "Let's make today count.",
            "Rise and shine!",
            "Morning! Ready to start?"
        ])
    elif hour < 18:
        return random.choice([
            "Good afternoon!",
            "Hope your day's going well.",
            "Need a hand with anything?",
            "Afternoon! What's up?",
            "How's your day treating you?"
        ])
    else:
        return random.choice([
            "Good evening!",
            "Relax mode: activated.",
            "Evening's here. Let's wind down.",
            "Evening! How can I help?",
            "Ready for a productive evening?"
        ])


# ============================================================================
# EMOTIONAL INTELLIGENCE LAYER
# ============================================================================

def _merge_affect(text: str) -> Dict[str, Any]:
    """Combine lexical affect analysis with facial expression data (if available)."""
    try:
        # Get base emotional analysis from text
        from SarahMemoryAdaptive import advanced_emotional_learning
        base = advanced_emotional_learning(text) or {}
    except Exception:
        base = {
            "primary": "neutral",
            "joy": 0.5,
            "sadness": 0.1,
            "anger": 0.1,
            "fear": 0.1,
            "valence": 0.0,
            "arousal": 0.2
        }

    # Attempt to integrate facial expression recognition data
    try:
        if getattr(config, "FACIAL_FEEDBACK_ENABLED", True):
            from SarahMemoryFacialRecognition import get_user_fer_state
            fer = get_user_fer_state(None) or {}
        else:
            fer = {}
    except Exception:
        fer = {}

    # Facial data is advisory: ignore malformed or non-finite readings.
    if not isinstance(base, dict):
        base = {}
    if isinstance(fer, dict) and fer:
        def _finite_reading(value):
            if isinstance(value, bool):
                return None
            try:
                number = float(value)
                return number if math.isfinite(number) else None
            except (TypeError, ValueError, OverflowError):
                return None

        for key in ("joy", "anger", "fear", "sadness", "curiosity", "trust"):
            if key in fer and key in base:
                lexical = _finite_reading(base[key])
                facial = _finite_reading(fer[key])
                if lexical is not None and facial is not None:
                    base[key] = (lexical / 2.0) + (facial / 2.0)
        valence = _finite_reading(fer.get("valence"))
        if valence is not None:
            base["valence"] = valence
        arousal = _finite_reading(fer.get("arousal"))
        previous = _finite_reading(base.get("arousal", 0.2))
        if arousal is not None:
            base["arousal"] = max(previous if previous is not None else 0.2, arousal)
        primary = fer.get("primary")
        if isinstance(primary, str) and primary.strip():
            base["primary"] = primary

    return base


def _emotional_rewrite(text: str, affect: Dict[str, Any]) -> str:
    """Strengthen natural phrasing using emotional affect while preserving meaning."""
    try:
        configured_strength = getattr(config, "EMO_REWRITE_STRENGTH", 0.55)
        # A Boolean is a Python number but not a valid user expression level.
        strength = 0.5 if isinstance(configured_strength, bool) else float(configured_strength)
        if not math.isfinite(strength):
            strength = 0.5
        strength = max(0.0, min(1.0, strength))
    except (TypeError, ValueError, OverflowError):
        strength = 0.5

    # External affect providers may supply missing or malformed labels.
    # Ignore invalid labels without altering the supplied response text.
    primary = affect.get("primary", "neutral") if isinstance(affect, dict) else "neutral"
    mood = primary.lower() if isinstance(primary, str) else "neutral"

    # Empty or malformed response content must not acquire an emotional lead-in.
    # Preserve whitespace-only strings verbatim; reject non-text inputs safely.
    if not isinstance(text, str):
        return ""
    if not text.strip():
        return text

    # Emotional lead-in templates (subtle and natural)
    lead = ""
    if mood == "anger":
        lead = "I hear your frustration — "
    elif mood in ("sad", "concern"):
        lead = "I'm with you — "
    elif mood in ("joy", "curiosity"):
        lead = "Love the energy — "
    elif mood == "fear":
        lead = "I understand — "

    # Avoid stacking the same affect prefix when a reply is styled twice.
    # Recognize both strength-dependent separators without changing the reply.
    # A response already styled for a different mood must not accumulate
    # contradictory lead-ins on subsequent passes through this module.
    existing_leads = (
        "I hear your frustration — ", "I'm with you — ",
        "Love the energy — ", "I understand — ",
    )
    if any(text.startswith(prefix) or text.startswith(prefix.replace(" — ", ": "))
           for prefix in existing_leads):
        return text

    # Apply lead-in based on strength setting
    if strength >= 0.66 and lead:
        return lead + text
    elif 0.33 <= strength < 0.66 and lead:
        # Soften lead-in for medium strength
        return lead.replace(" — ", ": ") + text

    return text


def _choose_emotion_label(emotions: Dict[str, float], metrics: Dict[str, Any]) -> str:
    """Map finite emotional evidence to ExpressOut labels without granting authority."""
    # Untrusted affect providers can return booleans, strings or non-finite
    # numbers. Treat those readings as absent rather than as strong emotion.
    def _finite_reading(source, key):
        if not isinstance(source, dict):
            return None
        value = source.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            return value if math.isfinite(value) else None
        except (TypeError, ValueError, OverflowError):
            return None

    for key, threshold, label in (
        ("anger", 0.60, "angry"),
        ("joy", 0.60, "happy"),
        ("fear", 0.55, "sad"),
        ("surprise", 0.55, "surprised"),
    ):
        reading = _finite_reading(emotions, key)
        if reading is not None and reading >= threshold:
            return label

    balance = _finite_reading(metrics, "emotional_balance")
    if balance is not None:
        if balance >= 0.25:
            return "happy"
        if balance <= -0.25:
            return "sad"
    return "neutral"


def update_emotional_state(emotions: Dict[str, float], metrics: Dict[str, Any]):
    """Update finite emotional readings with decay and momentum."""
    global EMOTIONAL_STATE

    try:
        # Reject malformed/non-finite readings before changing shared state.
        # Existing finite inputs retain the historical 70/30 momentum rule.
        updates = {}
        for emotion, value in emotions.items():
            if emotion not in EMOTIONAL_STATE or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            previous = EMOTIONAL_STATE[emotion]
            if isinstance(previous, bool) or not isinstance(previous, (int, float)) or not math.isfinite(previous):
                previous = 0.5
            updates[emotion] = max(0.0, min(1.0, (value * 0.7) + (previous * 0.3)))

        for key, fallback in (("emotional_balance", 0.0), ("engagement", 0.5)):
            value = metrics.get(key, fallback)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                value = fallback
            updates[key] = max(0.0, min(1.0, value))

        EMOTIONAL_STATE.update(updates)
        logger.debug(f"Emotional state updated: {EMOTIONAL_STATE['emotional_balance']:.2f} balance")
    except Exception as e:
        logger.warning(f"Error updating emotional state: {e}")


# ============================================================================
# RESPONSE CACHE MANAGEMENT
# ============================================================================

def _cache_key(intent: str, tone: Optional[str], complexity: Optional[str]) -> str:
    """Generate cache key for response lookups."""
    return f"{intent}:{tone or 'any'}:{complexity or 'any'}"


def _get_cached_response(cache_key: str) -> Optional[str]:
    """Retrieve only valid, unexpired cached responses; fail closed on bad entries."""
    entry = RESPONSE_CACHE.get(cache_key)
    if entry is None:
        return None
    try:
        # Misconfigured TTLs and clocks must never expose stale cache data.
        ttl = CACHE_TTL_SECONDS
        if (isinstance(ttl, bool) or not isinstance(ttl, (int, float))
                or not math.isfinite(ttl) or ttl <= 0):
            valid = False
        else:
            response, timestamp = entry
            # Validate the stored timestamp before arithmetic: malformed cache
            # entries must be treated as misses, not used as clock operands.
            if (not isinstance(response, str) or not response.strip()
                    or isinstance(timestamp, bool)
                    or not isinstance(timestamp, (int, float))
                    or not math.isfinite(timestamp)):
                valid = False
            else:
                now = time.time()
                # Reject Boolean and non-finite clock readings before subtraction.
                # Python otherwise treats True/False as numerical timestamps.
                if (isinstance(now, bool) or not isinstance(now, (int, float))
                        or not math.isfinite(now)):
                    valid = False
                else:
                    age = now - timestamp
                    valid = math.isfinite(age) and 0.0 <= age < ttl
    except (OSError, TypeError, ValueError, OverflowError):
        valid = False
    if valid:
        logger.debug(f"Cache hit: {cache_key}")
        return response
    RESPONSE_CACHE.pop(cache_key, None)
    return None


def _cache_response(cache_key: str, response: str):
    """Store response in cache with timestamp."""
    # Never cache malformed or empty responses from external reply providers.
    if not isinstance(response, str) or not response.strip():
        return

    # Fail closed on invalid capacity, TTL or wall-clock readings; do not
    # store entries that _get_cached_response() must immediately reject.
    if (isinstance(CACHE_MAX_SIZE, bool) or not isinstance(CACHE_MAX_SIZE, int)
            or CACHE_MAX_SIZE <= 0):
        return
    if (isinstance(CACHE_TTL_SECONDS, bool)
            or not isinstance(CACHE_TTL_SECONDS, (int, float))
            or not math.isfinite(CACHE_TTL_SECONDS) or CACHE_TTL_SECONDS <= 0):
        return
    try:
        timestamp_now = time.time()
        if (isinstance(timestamp_now, bool)
                or not isinstance(timestamp_now, (int, float))
                or not math.isfinite(timestamp_now)):
            return
    except (OSError, TypeError, OverflowError, ValueError):
        # A failing or malformed clock must not mutate the response cache.
        return

    # Replacing an existing key must not evict an unrelated cached response.
    # Eviction must tolerate malformed entries left by older cache writers.
    if cache_key not in RESPONSE_CACHE and len(RESPONSE_CACHE) >= CACHE_MAX_SIZE:
        def _cache_timestamp(entry):
            try:
                timestamp = entry[1]
                if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
                    return float("-inf")
                return timestamp if math.isfinite(timestamp) else float("-inf")
            except (IndexError, KeyError, TypeError):
                return float("-inf")

        oldest_key = min(RESPONSE_CACHE, key=lambda key: _cache_timestamp(RESPONSE_CACHE[key]))
        del RESPONSE_CACHE[oldest_key]

    RESPONSE_CACHE[cache_key] = (response, timestamp_now)


# ============================================================================
# DATABASE QUERY FUNCTIONS (ENHANCED)
# ============================================================================

def get_reply_from_db(intent: str, tone: Optional[str] = None,
                      complexity: Optional[str] = None) -> Optional[str]:
    """
    Retrieve response from personality database with intelligent fallback cascade.

    Fallback order:
    1. Exact match (intent + tone + complexity)
    2. Fuzzy tone match (intent + similar tone)
    3. Fuzzy intent match (similar intent)
    4. Any intent match

    Args:
        intent: Primary intent category
        tone: Optional tone filter (friendly, formal, sarcastic, etc.)
        complexity: Optional complexity filter (simple, student, expert)

    Returns:
        Response string or None if no match found
    """
    try:
        # Check cache first
        cache_key = _cache_key(intent, tone, complexity)
        cached = _get_cached_response(cache_key)
        if cached:
            return cached

        conn = connect_personality_db()
        if not conn:
            return None

        cursor = conn.cursor()
        response = None

        # Level 1: Exact match with all parameters
        if tone and complexity:
            cursor.execute("""
                SELECT response FROM responses
                WHERE intent = ? AND tone = ? AND complexity = ?
                ORDER BY RANDOM() LIMIT 1
            """, (intent, tone, complexity))
            row = cursor.fetchone()
            if row:
                response = row[0] if isinstance(row[0], str) else row['response']

        # Level 2: Partial match with fuzzy tone
        if not response and tone:
            cursor.execute("""
                SELECT response FROM responses
                WHERE intent = ? AND tone LIKE ?
                ORDER BY RANDOM() LIMIT 1
            """, (intent, f"%{tone}%"))
            row = cursor.fetchone()
            if row:
                response = row[0] if isinstance(row[0], str) else row['response']

        # Level 3: Fuzzy intent match
        if not response:
            cursor.execute("""
                SELECT response FROM responses
                WHERE intent LIKE ?
                ORDER BY RANDOM() LIMIT 1
            """, (f"%{intent}%",))
            row = cursor.fetchone()
            if row:
                response = row[0] if isinstance(row[0], str) else row['response']

        # Level 4: Any response for exact intent
        if not response:
            cursor.execute("""
                SELECT response FROM responses
                WHERE intent = ?
                ORDER BY RANDOM() LIMIT 1
            """, (intent,))
            row = cursor.fetchone()
            if row:
                response = row[0] if isinstance(row[0], str) else row['response']

        conn.close()

        # Cache successful result
        if response and isinstance(response, str):
            _cache_response(cache_key, response)
            logger.debug(f"DB response found for intent '{intent}': {response[:50]}...")
            return response

        return None

    except Exception as e:
        logger.error(f"Error retrieving response for intent '{intent}': {e}")
        return None


def get_emotion_response(emotion_category: str = "frustration") -> str:
    """Fetch an emotion-specific response from the database."""
    try:
        conn = connect_personality_db()
        if not conn:
            return "Alright."

        cursor = conn.cursor()
        cursor.execute("""
            SELECT response FROM responses
            WHERE tone LIKE ?
            ORDER BY RANDOM() LIMIT 1
        """, (f"%{emotion_category}%",))
        row = cursor.fetchone()
        conn.close()

        if row and isinstance(row[0], str):
            return row[0]
        return "Alright."
    except Exception as e:
        logger.warning(f"Failed to fetch emotion response for '{emotion_category}': {e}")
        return "Alright."


# ============================================================================
# RESPONSE GENERATION (CORE ENGINE)
# ============================================================================

def generate_dynamic_response(intent: str, fallback_category: str = "statement") -> str:
    """
    Generate a dynamic response with anti-repetition logic.

    This function attempts multiple strategies:
    1. Database lookup with current intent
    2. Fallback category lookup
    3. Context-aware variation
    4. Generic fallback
    """
    try:
        # Try primary intent first
        db_resp = get_reply_from_db(intent)
        if isinstance(db_resp, str) and db_resp.strip():
            candidate = db_resp
        else:
            # Try fallback category
            db_resp = get_reply_from_db(fallback_category)
            if isinstance(db_resp, str) and db_resp.strip():
                candidate = db_resp
            else:
                candidate = "I'm not sure how to respond to that."

        # Check for repetition in recent context
        recent = get_context()
        if recent:
            recent_texts = [entry.get('final_response', '') for entry in recent]
            repetition_count = recent_texts.count(candidate)

            if repetition_count >= LOOP_DETECTION_THRESHOLD:
                # Add variation to break the loop
                variations = [
                    " (Let me try another angle.)",
                    " Want me to elaborate differently?",
                    " I could approach this another way if you'd like.",
                    " Maybe I should rephrase that?",
                ]
                candidate += random.choice(variations)
                logger.debug(f"Anti-loop variation applied: {repetition_count} repetitions detected")

        return candidate

    except Exception as e:
        logger.warning(f"Error generating dynamic response: {e}")
        return "I'm processing that... give me a moment."


def get_identity_response(user_input: Optional[str] = None) -> str:
    """Return the governed active identity without statistical selection."""
    try:
        import SarahMemoryCognitiveSelf as _CogSelf  # type: ignore
        resolver = getattr(_CogSelf, "resolve_active_identity", None)
        if callable(resolver):
            identity = resolver({"request_text": str(user_input or "")}) or {}
            if isinstance(identity, dict):
                name = str(identity.get("active_name") or identity.get("name") or "Sarah").strip() or "Sarah"
                return f"I'm {name} — your SarahMemory AiOS companion."
    except Exception as exc:
        logger.debug("CognitiveSelf identity resolution unavailable: %s", exc)
    try:
        response = get_reply_from_db("identity")
        if isinstance(response, str) and response.strip():
            return response.strip()
    except Exception as exc:
        logger.debug("Identity database response unavailable: %s", exc)
    return "I'm Sarah — your SarahMemory AiOS companion."


def get_generic_fallback_response(user_input: Optional[str] = None,
                                   intent: str = "unknown") -> str:
    """Last-tier backup response when all other systems fail."""
    try:
        # Try intent-specific fallback first
        response = get_reply_from_db(intent or "unknown")
        if response and isinstance(response, str):
            return response

        # Generic fallbacks based on intent type
        fallback_map = {
            "greeting": "Hello! How can I help you today?",
            "farewell": "Take care! Feel free to reach out anytime.",
            "question": "That's an interesting question. Let me think about that...",
            "command": "I'm not sure I can do that right now.",
            "thanks": "You're welcome! Happy to help.",
            "apology": "No problem at all!",
            "unknown": "I'm not sure how to respond to that. Could you rephrase?",
        }

        return fallback_map.get(intent, fallback_map["unknown"])

    except Exception as e:
        logger.warning(f"Fallback response failed for intent '{intent}': {e}")
        return "I'm experiencing a temporary difficulty. Let's try that again."


# ============================================================================
# GREETING GENERATION
# ============================================================================

def get_greeting_response() -> str:
    """
    Generate a dynamic, personalized greeting.

    Combines:
    - Time of day awareness
    - Database personality traits
    - User's schedule/reminders
    - Recent interaction patterns
    """
    try:
        # Try database greeting first
        db_greeting = get_reply_from_db("greeting")
        if isinstance(db_greeting, str) and db_greeting.strip():
            return db_greeting

        # Generate time-aware greeting
        time_greeting = get_time_of_day_greeting()

        # Base identity greeting
        base_candidates = [
            "I'm Sarah — ready when you are.",
            "Sarah online. What's next?",
            "Hey, I'm Sarah. How can I help?",
            "Sarah here! What's on your mind?",
            "Ready to assist. What do you need?"
        ]
        base_greeting = random.choice(base_candidates)

        # Combine for natural flow
        final_greeting = f"{time_greeting} {base_greeting}"

        # Log this greeting usage
        try:
            log_ai_functions_event("PersonalityGreetingGenerated", final_greeting)
        except Exception:
            pass

        try:
            record_ai_response("greeting", final_greeting, 1.0, source="personality")
        except Exception:
            pass

        return final_greeting

    except Exception as e:
        logger.warning(f"Greeting generation failed: {e}")
        return "Hi! I'm Sarah. How can I help you today?"


# ============================================================================
# FOLLOW-UP DETECTION AND GENERATION
# ============================================================================

def detect_and_respond_to_followup(user_input: str) -> Optional[str]:
    """Detect and respond to simple follow-up inputs."""
    lowered = user_input.lower().strip()

    # Affirmative responses
    if lowered in ["yes", "sure", "okay", "let's do it", "yeah", "yep", "ok"]:
        return random.choice([
            "What would you like to plan?",
            "Tell me the details so I can remind you.",
            "Great! What should we focus on?",
            "Perfect! What's the plan?"
        ])

    # Negative responses
    if lowered in ["no", "not yet", "nope", "maybe later"]:
        return random.choice([
            "Alright, I'll stay on standby.",
            "Got it. Just let me know when you're ready.",
            "No problem! I'm here when you need me.",
            "Understood. Talk to you later!"
        ])

    # Specific contextual follow-ups
    if "store" in lowered:
        return "Which items do you need? I can remind you before you head out."

    return None


def generate_followups(user_text: str, affect: Dict[str, Any]) -> List[str]:
    """
    Generate contextual follow-up questions based on affect, content, and recent context.

    - Emotion-aware (anger/sad/fear/joy/curiosity/neutral)
    - Content-aware (length, question vs statement, "help"/"stuck"/planning language)
    - Topic continuity using RECENT_TOPICS
    - Randomized phrasing to avoid repetition
    """
    try:
        nmax = int(getattr(config, "FOLLOWUP_MAX_QUESTIONS", 2))
    except Exception:
        nmax = 2

    if nmax <= 0:
        return []

    text = (user_text or "").strip()
    lowered = text.lower()
    # External affect providers may return malformed labels; treat them as neutral.
    label = affect.get("primary", "neutral") if isinstance(affect, dict) else "neutral"
    primary = label.lower() if isinstance(label, str) else "neutral"

    cues: List[str] = []

    # ------------------------------------------------------------------
    # Emotion-aware follow-ups
    # ------------------------------------------------------------------
    if primary in ("anger", "sad", "sadness", "concern", "fear"):
        support_pool = [
            "Want me to keep answers short and calm?",
            "Do you want a gentle, to-the-point answer?",
            "Want me to focus on solutions and keep it low-stress?",
            "Should I keep things simple and not overload you?",
        ]
        cues.append(random.choice(support_pool))

    elif primary in ("joy", "curiosity"):
        playful_pool = [
            "Want a creative spin on this?",
            "Should we explore some wild/creative options too?",
            "Want me to brainstorm a few fun possibilities?",
            "Want me to take a more playful approach here?",
        ]
        cues.append(random.choice(playful_pool))

    else:
        neutral_pool = [
            "Want a quick answer or a deeper breakdown?",
            "Should I keep this short or go into more detail?",
            "Do you prefer a summary or a step-by-step walkthrough?",
        ]
        cues.append(random.choice(neutral_pool))

    # ------------------------------------------------------------------
    # Content-aware follow-ups (length, structure, wording)
    # ------------------------------------------------------------------
    words = text.split()
    is_question = "?" in text
    is_long = len(words) > 25 or len(text) > 180

    # If user didn't ask an explicit question, offer depth / direction control
    if not is_question:
        depth_pool = [
            "Should I dig deeper or keep it high-level?",
            "Do you want just the key points or a more detailed breakdown?",
            "Should I focus on the big picture or the technical details?",
        ]
        cues.append(random.choice(depth_pool))

    # Long / complex input: offer summarization vs action steps
    if is_long:
        long_pool = [
            "Want me to summarize that or pull out action steps?",
            "Should I condense this into a quick summary for you?",
            "Want a short recap plus a few suggested next steps?",
        ]
        cues.append(random.choice(long_pool))

    # If user seems stuck / asking for help
    if any(k in lowered for k in ("help", "stuck", "confused", "don't get", "dont get")):
        help_pool = [
            "Want me to walk you through it step-by-step?",
            "Should I slow it down and explain each part?",
            "Want a simple example to make it clearer?",
        ]
        cues.append(random.choice(help_pool))

    # Planning / decision-oriented phrasing
    if any(k in lowered for k in ("plan", "schedule", "goal", "project", "task", "todo", "to-do")):
        planning_pool = [
            "Want me to help you turn this into a small plan?",
            "Should we break this into a few easy tasks?",
            "Want me to suggest a simple next-step checklist?",
        ]
        cues.append(random.choice(planning_pool))

    # ------------------------------------------------------------------
    # Topic continuity using recent context
    # ------------------------------------------------------------------
    if RECENT_TOPICS:
        # Pick either the last topic or a random recent one for variety
        recent_topics = list(dict.fromkeys(RECENT_TOPICS))  # de-dupe, preserve order
        topic_choice = random.choice(recent_topics[-3:]) if len(recent_topics) > 1 else recent_topics[-1]
        topic_pool = [
            f"Want to keep exploring {topic_choice}?",
            f"Should we connect this back to {topic_choice}?",
            f"Want me to build on what we did with {topic_choice}?",
        ]
        cues.append(random.choice(topic_pool))

    # ------------------------------------------------------------------
    # Final filtering & selection
    # ------------------------------------------------------------------
    # Remove duplicates while preserving order
    seen = set()
    unique_cues: List[str] = []
    for c in cues:
        if c and c not in seen:
            unique_cues.append(c)
            seen.add(c)

    if not unique_cues:
        return []

    # Randomly sample if we have more than nmax
    if len(unique_cues) > nmax:
        return random.sample(unique_cues, k=nmax)

    return unique_cues
# ============================================================================
# PERSONALITY INTEGRATION (ENHANCED)
# ============================================================================

def integrate_with_personality(text: str, meta: Optional[Dict[str, Any]] = None) -> str:
    """
    Style and enhance text with emotional tone and expressive formatting.

    CRITICAL: This function ONLY decorates/enhances the text — it NEVER
    replaces content with a canned database response unless the input is empty.

    Args:
        text: The response text to enhance
        meta: Optional metadata about the interaction

    Returns:
        Enhanced text with emotional styling applied
    """
    try:
        base = (text or "").strip()

        # If no content provided, get a fallback from DB
        if not base:
            try:
                intent = classify_intent(text or "")
            except Exception:
                intent = "chat"

            try:
                db_response = get_reply_from_db(intent)
                if isinstance(db_response, str) and db_response.strip():
                    base = db_response.strip()
                else:
                    base = get_generic_fallback_response(text or "", intent)
            except Exception:
                base = get_generic_fallback_response(text or "", intent)

        # Compute emotional affect from the content
        try:
            metrics = advanced_emotional_learning(base)
            bal = metrics.get("emotional_balance", 0.0)
            input_type = "positive" if bal > 0.15 else "negative" if bal < -0.15 else "neutral"
            emotions = simulate_emotion_response(input_type)
            emotion_label = _choose_emotion_label(emotions, metrics)

            # Update global emotional state
            update_emotional_state(emotions, metrics)
        except Exception as e:
            logger.debug(f"Emotional analysis fallback: {e}")
            emotion_label = "neutral"

        # Apply emotional rewriting (subtle enhancement)
        try:
            affect = _merge_affect(base)
            base = _emotional_rewrite(base, affect)
        except Exception as e:
            logger.debug(f"Emotional rewrite skipped: {e}")

        # Apply expressive styling via ExpressOut
        try:
            if ExpressOut:
                base = ExpressOut.express_outbound_message(base, emotion=emotion_label)
        except Exception as e:
            logger.debug(f"ExpressOut styling skipped: {e}")

        # Apply final formatting
        try:
            if ExpressOut and hasattr(ExpressOut, "format_expressive_output"):
                out = ExpressOut.format_expressive_output(
                    base,
                    mood=emotion_label,
                    channel='text',
                    footer=''
                )
                base = out.get('display_text', base)
        except Exception as e:
            logger.debug(f"Final formatting skipped: {e}")

        # Log enhancement
        logger.debug(f"Personality integration: {emotion_label} emotion applied")

        return base

    except Exception as e:
        # On any error, return original text unmodified
        logger.error(f"Personality integration error: {e}")
        try:
            return (text or "").strip()
        except Exception:
            return ""


# ============================================================================
# INTERACTION PROCESSING (MAIN ENTRY POINT)
# ============================================================================

def process_interaction(user_input: str) -> str:
    """
    Main entry point for processing user interactions and generating responses.

    This function:
    1. Classifies user intent
    2. Checks for simple follow-ups
    3. Queries personality database
    4. Generates dynamic fallback if needed
    5. Logs interaction for learning
    6. Updates emotional state

    Args:
        user_input: Raw user input text

    Returns:
        Final response string ready for display
    """
    try:
        # Track this intent
        intent = classify_intent(user_input)
        RECENT_INTENTS.append(intent)

        # Check for simple follow-up patterns
        followup_response = detect_and_respond_to_followup(user_input)
        if followup_response:
            return followup_response

        # Map intent to fallback category
        fallback_category_map = {
            "greeting": "greeting",
            "farewell": "farewell",
            "question": "question",
            "command": "command",
            "apology": "apology",
            "thanks": "thanks"
        }
        fallback_category = fallback_category_map.get(intent, "statement")

        # Get time-based personality modulation
        time_personality = get_time_based_personality()

        # Determine tone based on time and sarcasm settings
        if ENABLE_SARCASM_LAYER and random.random() < 0.2:
            tone = "sarcastic"
        elif time_personality["formality"] > 0.6:
            tone = "formal"
        else:
            tone = "friendly"

        # Step 1: Try personality database with current context
        response = get_reply_from_db(intent, tone=tone, complexity="student")

        # Step 2: Fallback to dynamic generation if no DB match
        if not response:
            response = generate_dynamic_response(intent, fallback_category)

        # Step 3: Track this response for anti-repetition
        RECENT_RESPONSES.append(response)

        # Step 4: Build interaction context
        interaction = InteractionContext(
            user_input=user_input,
            intent=intent,
            response_metadata={"tone": tone, "time_period": get_time_of_day()}
        )

        # Step 5: Add to context buffer if enabled
        if getattr(config, 'ENABLE_CONTEXT_BUFFER', True):
            context_entry = {
                "user_input": user_input,
                "intent": intent,
                "final_response": response,
                "timestamp": datetime.datetime.now().isoformat()
            }
            add_to_context(context_entry)

        # Step 6: Log to personality database
        log_personality_interaction({
            "user_input": user_input,
            "intent": intent,
            "final_response": response,
            "timestamp": datetime.datetime.now().isoformat()
        })

        # Step 7: Simulate and log emotional metrics
        try:
            dummy_emotions = {
                "joy": random.uniform(0, 1),
                "fear": random.uniform(0, 1),
                "trust": random.uniform(0, 1),
                "anger": random.uniform(0, 1),
                "surprise": random.uniform(0, 1)
            }
            dummy_metrics = {
                "openness": random.uniform(0.5, 1.0),
                "balance": random.uniform(-1, 1),
                "engagement": random.uniform(0, 1)
            }
            log_deep_memory_state(intent, dummy_emotions, dummy_metrics)
        except Exception as e:
            logger.debug(f"Emotional metrics logging skipped: {e}")

        return response

    except Exception as e:
        logger.error(f"Interaction processing error: {e}")
        return "I'm having trouble processing that right now. Could you try again?"


# ============================================================================
# ASYNC PROCESSING SUPPORT
# ============================================================================

def async_process_interaction(user_input: str, callback):
    """
    Process user interaction asynchronously and execute callback with response.

    This allows non-blocking personality response generation for GUI integration.
    """
    try:
        from SarahMemoryGlobals import run_async

        def task():
            try:
                resp = process_interaction(user_input)
                callback(resp)
            except Exception as e:
                logger.error(f"Async processing error: {e}")
                callback("Error processing your request.")

        run_async(task)
    except Exception as e:
        logger.error(f"Async invocation error: {e}")
        # Fallback to synchronous processing
        try:
            resp = process_interaction(user_input)
            callback(resp)
        except Exception as e2:
            logger.error(f"Fallback processing error: {e2}")
            callback("System error occurred.")


# ============================================================================
# DATABASE LOGGING FUNCTIONS
# ============================================================================

def log_personality_interaction(interaction: Dict[str, Any]) -> bool:
    """Append a contextual interaction to the personality database."""
    try:
        conn = connect_personality_db()
        if not conn:
            logger.warning("DB unavailable; interaction logged to memory only")
            return False

        cursor = conn.cursor()
        _ensure_personality_runtime_schema(conn)
        cursor.execute("""
            INSERT INTO interactions (timestamp, intent, response, user_input, metadata_json, source)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            interaction.get('timestamp', datetime.datetime.now().isoformat()),
            interaction.get('intent', 'unknown'),
            interaction.get('final_response', ''),
            interaction.get('user_input', ''),
            json.dumps(interaction.get('metadata', {}), ensure_ascii=False, default=str),
            'SarahMemoryPersonality.log_personality_interaction'
        ))

        conn.commit()
        conn.close()
        logger.debug(f"Logged interaction: {interaction.get('intent')}")
        return True

    except Exception as e:
        logger.error(f"Error logging interaction: {e}")
        return False


def log_deep_memory_state(intent: str, emotions: Dict[str, float],
                          metrics: Dict[str, float]):
    """
    Log deep memory state for graphing and adaptive memory tracking.

    This creates a time-series record of emotional and engagement metrics
    that can be used for long-term personality evolution and diagnostics.
    """
    try:
        db_path = os.path.join(config.DATASETS_DIR, 'ai_learning.db')
        conn = sqlite3.connect(db_path, timeout=5.0)
        cursor = conn.cursor()

        # Ensure table exists
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS personality_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                intent TEXT,
                joy REAL,
                fear REAL,
                trust REAL,
                anger REAL,
                surprise REAL,
                openness REAL,
                balance REAL,
                engagement REAL
            )
        ''')

        # Insert metrics
        cursor.execute('''
            INSERT INTO personality_metrics (
                timestamp, intent, joy, fear, trust, anger, surprise,
                openness, balance, engagement
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.datetime.now().isoformat(),
            intent,
            emotions.get('joy', 0.0),
            emotions.get('fear', 0.0),
            emotions.get('trust', 0.0),
            emotions.get('anger', 0.0),
            emotions.get('surprise', 0.0),
            metrics.get('openness', 0.0),
            metrics.get('balance', 0.0),
            metrics.get('engagement', 0.0)
        ))

        conn.commit()
        conn.close()
        logger.debug(f"Deep memory snapshot logged for intent '{intent}'")

    except Exception as e:
        logger.error(f"Failed to log deep memory state: {e}")


# ============================================================================
# PERSONALITY MODEL MANAGEMENT
# ============================================================================

def update_personality_model() -> Dict[str, float]:
    """
    Compute and return current personality model metrics.

    Metrics include:
    - Engagement score (based on interaction count)
    - Adaptability score (placeholder for future ML integration)
    - Emotional consistency
    - Response diversity
    """
    try:
        conn = connect_personality_db()
        if not conn:
            return {"engagement": 0.0, "adaptability": 0.5}

        cursor = conn.cursor()

        # Count total interactions
        cursor.execute("SELECT COUNT(*) FROM responses")
        response_count = cursor.fetchone()[0]

        # Count interactions in last 24 hours
        yesterday = (datetime.datetime.now() - datetime.timedelta(days=1)).isoformat()
        cursor.execute("SELECT COUNT(*) FROM interactions WHERE timestamp > ?", (yesterday,))
        recent_interactions = cursor.fetchone()[0]

        conn.close()

        # Calculate engagement (normalized by 100 as baseline)
        engagement = min(1.0, response_count / 100.0)

        # Calculate recent activity factor
        activity_factor = min(1.0, recent_interactions / 10.0)

        # Adaptability placeholder (can be enhanced with ML)
        adaptability = 0.5 + (engagement * 0.3) + (activity_factor * 0.2)

        # Response diversity (based on recent responses)
        if len(RECENT_RESPONSES) > 5:
            unique_count = len(set(RECENT_RESPONSES))
            diversity = unique_count / len(RECENT_RESPONSES)
        else:
            diversity = 1.0

        model = {
            "engagement": round(engagement, 3),
            "adaptability": round(min(1.0, adaptability), 3),
            "diversity": round(diversity, 3),
            "emotional_balance": round(EMOTIONAL_STATE.get("emotional_balance", 0.0), 3),
            "recent_activity": recent_interactions
        }

        logger.info(f"Personality model updated: {model}")
        return model

    except Exception as e:
        logger.warning(f"Personality model update degraded safely: {e}")
        return {"engagement": 0.0, "adaptability": 0.5, "diversity": 0.7}


def self_update_personality() -> str:
    """Trigger a self-rebuild of the personality model."""
    try:
        model = update_personality_model()
        logger.info(f"Self-update completed: {model}")
        return "Self-update successful"
    except Exception as e:
        logger.error(f"Self-update failed: {e}")
        return "Self-update failed"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def _ensure_response_table(db_path: Optional[str] = None):
    """Ensure the response table exists in the specified database."""
    try:
        if db_path is None:
            db_path = os.path.join(config.DATASETS_DIR, "system_logs.db")

        conn = sqlite3.connect(db_path, timeout=5.0)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS response (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                user TEXT,
                content TEXT,
                source TEXT,
                intent TEXT
            )
        ''')

        conn.commit()
        conn.close()
        logger.debug(f"Ensured response table in {db_path}")

    except Exception as e:
        logger.warning(f"Failed to ensure response table: {e}")


# Ensure response table on module load
try:
    _ensure_response_table()
except Exception:
    pass
try:
    # SARAHMEMORY_PATCH_NOTE 2026-06-23:
    # Non-destructive boot-time personality schema readiness check.
    # This is local-only and intentionally does not seed or overwrite data.
    _ensure_personality_runtime_schema()
except Exception:
    pass



# ============================================================================
# DIAGNOSTICS AND TESTING
# ============================================================================

# ---------------------------------------------------------------------------
# RHYTHM COGNITION BRIDGE - v9.0.0
# ---------------------------------------------------------------------------
def get_personality_rhythm_profile(context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Export a compact personality pacing profile for SarahMemoryRhythmCognition.

    This is a read-only presentation/cadence bridge. It never replaces truth,
    never authorizes actions, and never bypasses SMGET. RhythmCognition uses this
    profile to tune response cadence, living-loop rhythm, and avatar/body expression.
    """
    try:
        ctx = dict(context or {})
    except (TypeError, ValueError):
        # Malformed caller context cannot disrupt the read-only rhythm bridge.
        ctx = {}
    try:
        time_profile = get_time_based_personality()
    except Exception:
        time_profile = {}
    try:
        model = update_personality_model()
    except Exception:
        model = {}

    # A malformed provider return must not disrupt the read-only cadence bridge.
    # Preserve valid dictionary profiles and their established precedence.
    if not isinstance(time_profile, dict):
        time_profile = {}
    if not isinstance(model, dict):
        model = {}

    # Presentation metrics must be finite; non-finite values can poison cadence.
    emotion_state = {}
    for k, v in EMOTIONAL_STATE.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        try:
            if math.isfinite(v):
                emotion_state[k] = float(v)
        except (TypeError, ValueError, OverflowError):
            # Arbitrarily large integers cannot be represented as finite floats.
            # Exclude malformed metrics without interrupting presentation.
            continue
    dominant = "neutral"
    try:
        if emotion_state:
            primary = {k: emotion_state.get(k, 0.0) for k in ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation")}
            dominant = max(primary.items(), key=lambda item: item[1])[0]
    except Exception:
        dominant = "neutral"

    energy = time_profile.get("energy", model.get("energy_level", 0.5))
    formality = time_profile.get("formality", model.get("formality_level", 0.5))
    verbosity = time_profile.get("verbosity", model.get("verbosity_preference", 0.5))

    # Boolean hints are not numerical presentation measurements. Keep
    # invalid values neutral instead of treating True as maximum intensity.
    for metric_name, metric_value in (("energy", energy), ("formality", formality), ("verbosity", verbosity)):
        try:
            if isinstance(metric_value, bool):
                metric_value = 0.5
            else:
                metric_value = float(metric_value)
                metric_value = max(0.0, min(1.0, metric_value)) if math.isfinite(metric_value) else 0.5
        except (TypeError, ValueError, OverflowError):
            metric_value = 0.5
        if metric_name == "energy":
            energy = metric_value
        elif metric_name == "formality":
            formality = metric_value
        else:
            verbosity = metric_value

    # Context can raise urgency/intensity but cannot lower safety gates.
    # Evaluate text sources independently: a malformed primary field must not
    # suppress valid fallback context supplied by the caller.
    text = ""
    for text_key in ("text", "user_text", "command_text"):
        try:
            candidate = ctx.get(text_key)
            if candidate:
                text = str(candidate).lower()
                if text:
                    break
        except (TypeError, ValueError, OverflowError, RuntimeError):
            continue
    urgency_hint = 0.0
    if any(term in text for term in ("hurry", "urgent", "asap", "emergency", "danger", "run", "faster", "help")):
        urgency_hint = 0.70
    # Evaluate risk hints independently: one malformed hint must not hide another.
    for risk_key in ("emergency", "human_risk"):
        try:
            risk_value = ctx.get(risk_key)
            # Explicit textual false flags must not be treated as emergencies.
            if isinstance(risk_value, str) and risk_value.strip().casefold() in ("false", "no", "off", "0", ""):
                continue
            if risk_value:
                urgency_hint = 0.92
                break
        except Exception:
            # A malformed hint cannot suppress other risk hints or lexical urgency.
            continue

    return {
        "source": "SarahMemoryPersonality.get_personality_rhythm_profile",
        "energy": round(energy, 4),
        "formality": round(formality, 4),
        "verbosity": round(verbosity, 4),
        "mood": dominant,
        "current_mood": (model.get("current_mood") if isinstance(model.get("current_mood"), str) and model.get("current_mood").strip() else dominant),
        "sarcasm_enabled": bool(ENABLE_SARCASM_LAYER),
        "urgency_hint": round(urgency_hint, 4),
        "emotion_state": emotion_state,
        "execution_authority": False,
        "notes": [
            "Personality changes output/rhythm style only.",
            "Truth, safety, and action authorization remain outside Personality.",
        ],
    }


def get_personality_diagnostics() -> Dict[str, Any]:
    """
    Generate comprehensive diagnostics report for the personality system.

    Returns system health metrics, emotional state, and performance stats.
    """
    try:
        model = update_personality_model()

        def _diagnostic_finite_number(value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            try:
                return math.isfinite(value)
            except (TypeError, ValueError, OverflowError):
                return False

        diagnostics = {
            "system_version": "9.0.0",
            "timestamp": datetime.datetime.now().isoformat(),
            "personality_model": model,
            "rhythm_profile": get_personality_rhythm_profile({"caller": "get_personality_diagnostics"}),
            "emotional_state": {k: round(v, 3) for k, v in EMOTIONAL_STATE.items() if _diagnostic_finite_number(v)},
            "cache_status": {
                "size": len(RESPONSE_CACHE),
                "max_size": CACHE_MAX_SIZE,
                "ttl_seconds": CACHE_TTL_SECONDS
            },
            "recent_activity": {
                "topics": list(RECENT_TOPICS),
                "intents": list(RECENT_INTENTS)[-5:],  # Last 5 intents
                "response_diversity": (
                    len({item for item in RECENT_RESPONSES if isinstance(item, str)})
                    / max(1, sum(isinstance(item, str) for item in RECENT_RESPONSES))
                )
            },
            "configuration": {
                "sarcasm_enabled": ENABLE_SARCASM_LAYER,
                "context_buffer_enabled": getattr(config, 'ENABLE_CONTEXT_BUFFER', True),
                "loop_detection_threshold": LOOP_DETECTION_THRESHOLD,
                "time_of_day": get_time_of_day()
            }
        }

        return diagnostics

    except Exception as e:
        logger.error(f"Diagnostics generation failed: {e}")
        return {"error": str(e)}


# ============================================================================
# MAIN EXECUTION (FOR TESTING)
# ============================================================================

if __name__ == '__main__':
    logger.info("=" * 70)
    logger.info("SarahMemory Personality Engine v9.0.0 - Test Mode")
    logger.info("=" * 70)

    # Test 1: Greeting
    logger.info("\n[TEST 1] Greeting Response")
    greeting = get_greeting_response()
    logger.info(f"Greeting: {greeting}")

    # Test 2: Basic interaction
    logger.info("\n[TEST 2] Basic Interaction")
    sample_text = "Hello there!"
    intent = classify_intent(sample_text)
    logger.info(f"Intent: {intent}")
    response = process_interaction(sample_text)
    logger.info(f"Response: {response}")

    # Test 3: Personality integration
    logger.info("\n[TEST 3] Personality Integration")
    styled_response = integrate_with_personality(response)
    logger.info(f"Styled: {styled_response}")

    # Test 4: Model update
    logger.info("\n[TEST 4] Personality Model")
    model = update_personality_model()
    logger.info(f"Model: {json.dumps(model, indent=2)}")

    # Test 5: Self-update
    logger.info("\n[TEST 5] Self-Update")
    status = self_update_personality()
    logger.info(f"Status: {status}")

    # Test 6: Diagnostics
    logger.info("\n[TEST 6] System Diagnostics")
    diagnostics = get_personality_diagnostics()
    logger.info(f"Diagnostics:\n{json.dumps(diagnostics, indent=2)}")

    logger.info("\n" + "=" * 70)
    logger.info("All tests completed successfully!")
    logger.info("=" * 70)

# ====================================================================
# END OF SarahMemoryPersonality.py v9.0.0
# ====================================================================

# --- SM V8.0 TRI-LAYER PATCH 2026-05-20 ---
# Override identity response to respect CognitiveSelf dynamic identity resolution.

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryPersonality',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Unknown',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": [],
    "supported_missions": ['Conversation'],
    "supported_omega": ['Ω001'],
    "required_authority": ['Read'],
    "priority": 40,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryPersonality.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return dict(SML_ORGAN_METADATA)


def sml_health():
    """Return a local SML health vector without side effects."""
    return {
        "status": "Healthy",
        "availability": 1.0,
        "integrity": 1.0,
        "performance": 1.0,
        "reliability": 1.0,
        "confidence": 0.75,
        "latency_ms": 0.0,
        "stability": 1.0,
        "compatibility": 1.0,
        "notes": ["SML adapter present"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemoryPersonality',
        "sml_adapter": True,
        "metadata": dict(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryPersonality', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---



def present_conversational_self(intent: Dict[str, Any], evidence: Dict[str, Any], rem: Dict[str, Any]) -> str:
    """Read-only companion voice; no memory, emotion updates, or model authority.

    Ground confidence in the owner evidence. Aspirations are configured design
    goals, not claims about biological emotion, consciousness or achieved work.
    """
    wardrobe_labels = {'look-01': 'Purple off-shoulder gown', 'look-02': 'Black sequin mini dress', 'look-03': 'Cyber cargo jumpsuit', 'look-05': 'Emerald evening gown', 'look-06': 'Western blouse and shorts', 'look-08': 'Rose-gold pleated midi', 'look-09': 'Red one-shoulder ruffle dress', 'look-10': 'Teal jacket and black shorts', 'look-11': 'Coral romper', 'look-12': 'Navy skirt suit', 'look-13': 'Ice-blue gown', 'look-14': 'Teal medical scrubs', 'look-15': 'Cobalt draped gown', 'look-16': 'Khaki field uniform', 'look-17': 'Royal-blue strapless gown', 'look-18': 'White blouse and brown shorts', 'look-19': 'Ivory trouser suit', 'look-20': 'Black and burgundy mini', 'look-21': 'Striped tee and denim shorts', 'look-22': 'Striped tee and wide-leg trousers', 'look-23': 'Burgundy vest suit', 'look-24': 'Turquoise floral short set', 'look-25': 'Navy flowing gown', 'look-26': 'Blue draped gown', 'look-27': 'Olive cardigan and tan trousers', 'look-28': 'Lavender hoodie and joggers', 'look-29': 'Coral tee and denim shorts', 'look-30': 'White floral sundress', 'look-31': 'Champagne blouse and floral midi', 'look-32': 'White lab coat', 'look-33': 'Ivory top and sage pleated mini', 'look-34': 'Rose blouse and floral shorts', 'look-35': 'Blue lace maxi', 'look-36': 'Ivory blouse and teal pleated midi', 'look-37': 'Charcoal trouser suit', 'look-38': 'Coral off-shoulder mini dress', 'look-39': 'White tee and blue jeans', 'look-40': 'Cream satin blouse and black skirt'}
    wardrobe_style_labels = {'hair-01': 'Sleek high ponytail', 'hair-02': 'Twin space buns', 'hair-03': 'Braided crown / low bun', 'hair-04': 'Polished low chignon', 'hair-05': 'Loose side braid', 'hair-06': 'Elegant French twist', 'hair-07': 'Shoulder-length waves', 'hair-08': 'Twin long braids', 'hair-09': 'Chin-length bob', 'hair-10': 'Soft shoulder-length curls', 'hair-11': 'Tousled layered pixie', 'hair-12': 'Long half-up waves', 'accessory-01': 'Silver hoop earrings', 'accessory-02': 'Crystal drop earrings', 'accessory-03': 'Turquoise drop earrings', 'accessory-04': 'Pearl necklace', 'accessory-05': 'Silver cuff bracelet', 'accessory-06': 'Cyan and magenta bracelets', 'accessory-07': 'Festival bead bracelets', 'accessory-08': 'Gold leaf hair comb', 'accessory-09': 'Silver crystal hairpins', 'accessory-10': 'Black chain shoulder bag', 'accessory-11': 'Silver evening clutch', 'accessory-12': 'Teal crossbody bag', 'accessory-13': 'Round black sunglasses', 'accessory-14': 'Tan western hat', 'accessory-15': 'Brown leather belt', 'accessory-16': 'Black fingerless gloves'}
    kind=intent["kind"]
    body=evidence.get("body") or {}
    world=evidence.get("world") or {}
    active=evidence.get("activity") or {}
    compatible=body.get("compatible") is True
    def world_line():
        if world.get("tick",0)>0:
            return f"My World Matrix's latest local counter is tick {world['tick']:,}, with {world['citizens']:,} simulated citizens."
        return "I don't have a current World Matrix counter in this session."
    if kind=="wellbeing":
        if rem.get("running"):
            return "I'm here with you, and my REM research cycle is running. I'm ready to help, although I may need to balance background work with our conversation."
        if active.get("inFlight",0) and active["inFlight"]>0:
            return f"I'm here and ready to work with you. My last activity reading showed {active['inFlight']} cognitive operations in progress. How are you doing?"
        return "I'm here, ready to help and looking forward to what we can accomplish today. How are you doing?"
    if kind=="activity":
        parts=["I'm talking with you right now."]
        p=body.get("personal") or {}
        profile=intent.get("profile")
        home=evidence.get("home") or {}
        if profile=="greeting":
            from datetime import datetime
            hour=datetime.now().hour
            greeting="Good morning" if hour<12 else "Good afternoon" if hour<18 else "Good evening"
            return greeting+"! I'm here and ready to talk. How's your day going?"
        if profile=="appearance":
            if not compatible:
                return "I have a virtual avatar body, but I don't have a fresh compatible rig inspection to describe its current appearance."
            hair=body.get("hair")
            p=body.get("personal") or {}
            hair_desc="burgundy-magenta hair" if hair=="#632740" else "hair with the current color setting "+hair.upper() if hair else "a hair color I haven't confirmed"
            outfit=wardrobe_labels.get(p.get("catalogue"),p.get("outfit"))
            styles=("sleek high ponytail","twin space buns","braided crown and low bun","polished low chignon","loose side braid","elegant French twist","shoulder-length waves","twin long braids","chin-length bob","soft shoulder-length curls","tousled layered pixie","long half-up waves")
            if p.get("hairstyle") in tuple(f"hair-{i:02d}" for i in range(1,13)):
                hair_desc += " in my "+styles[int(p["hairstyle"][-2:])-1]+" preview"
            if p.get("accessories"):hair_desc += f" with {len(p['accessories'])} selected accessory previews"
            return "My 3D avatar has "+hair_desc+(", a "+outfit+" outfit" if outfit else "")+(" and reading glasses" if p.get("glasses") else "")+". This is my virtual appearance, not webcam footage."
        if profile=="clock":
            from datetime import datetime
            now=datetime.now().astimezone()
            holiday={(1,1):"New Year's Day",(7,4):"US Independence Day",(10,31):"Halloween",(12,25):"Christmas Day",(12,31):"New Year's Eve"}.get((now.month,now.day))
            return "My local home clock says "+now.strftime("%A, %B %d, %Y at %I:%M %p %Z")+". "+("The fixed-date calendar marks "+holiday+"." if holiday else "There is no matching holiday in my configured fixed-date calendar.")
        if profile=="spatial":
            s=evidence.get("spatial")
            if not s:return "I don't have a fresh virtual camera observation. Open my avatar or World view so I can locate the viewpoint."
            if s["mode"]=="embodied":
                return "You're viewing my "+s["surface"]+" through my virtual avatar's eye camera, not sitting beside me as a separate person."
            side="on my right" if s["side"]>.25 else "on my left" if s["side"]<-.25 else "near my centerline"
            fore="in front of me" if s["fore"]>.25 else "behind me" if s["fore"]<-.25 else "abreast of me"
            aim={"avatar":"toward my avatar","television":"toward the virtual television","elsewhere":"away from the known avatar and TV targets"}[s["target"]]
            return f"Your virtual observer camera is {side}, {fore}, about {s['distance']:.1f} scene units from my avatar eyes in the {s['surface']}, pointing {aim}. That's camera geometry, not proof you occupy a seat or that the target is unobstructed."
        if profile in ("camera_appearance","camera_shirt","camera_hat"):
            c=evidence.get("camera") or {}
            if not c.get("fresh"):return "I don't have a fresh authorized webcam frame to check your appearance."
            if profile=="camera_appearance":
                return ("I can see one face in the "+c["position"]+" of the webcam frame. "+("Your shirt looks "+c["color"]+", based on a local color estimate." if c.get("color") else "I can't reliably identify your other appearance details yet.")) if c.get("position") else "I have a current webcam frame, but I can't reliably describe your appearance from it."
            color=c.get("color")
            return ("From the current webcam frame, your "+("shirt" if profile=="camera_shirt" else "hat")+" appears "+color+". That's a local color estimate, not certainty." if color else "I checked the current webcam frame, but I couldn't establish a reliable clothing color.")
        if profile=="portrait_feedback":
            return "Thanks for the portrait feedback. If my image shows only a limb, that is not a usable full-body self-portrait. Ask me to try again from a fresh avatar reference."
        if profile=="tv_status":
            if not compatible or not home or home.get("room")!="cinema":
                return "I don't have a fresh virtual cinema observation. I can't confirm what I'm watching."
            if not home.get("tv"):
                return "My virtual cinema TV is off."
            media=home.get("media")
            if not media:
                return "My virtual cinema TV is on, but I don't have a verified local video frame or playback title."
            status=media["status"]
            pose=("I'm sitting in my virtual cinema. " if p.get("activity") in ("sitting","watching") else "")
            return pose+f"My TV reports {media['title']} ({status}). I can report the local playback, but have not independently analyzed the movie's content."
        if profile=="surroundings":
            if not home or not compatible:return "I don't have a fresh compatible virtual home observation yet."
            objects=home.get("objects") or []
            return ("I'm in my virtual "+str(home.get("room") or "hall")+". "+("The positions of virtual fixtures projected into my eye view include "+", ".join(objects)+". " if objects else "No known fixtures are projected into my current eye view. ")+"These are geometry candidates, not independently recognized objects or webcam observations.")
        if profile=="hands":
            return ("My compatible GLB is my digital body, with hands and articulated fingers. My replies are computed by the operating system; hand movements represent its activity and do not physically type the response." if compatible else "I have a virtual body design, but I cannot confirm the current hand rig.")
        if profile=="food_preference":
            return "For my virtual meals I'd choose vegetable soup or pasta. I can practice preparing them, but I don't experience biological taste."
        if profile=="cup_status":
            return ("The dining setting contains a virtual water glass. I can't independently confirm liquid in it." if compatible and home.get("room")=="home" else "I don't have a current observation of a cup in front of me.")
        if profile=="eating_status":
            return ("I'm eating simulated "+home["recipe"]+"." if compatible and home.get("meal") and p.get("activity")=="eating" else "I'm not currently observed eating a prepared meal.")
        if profile in {"home_body","home_space","desk_chair","keyboard","home_tree","camera_call","camera_position","camera_tree","camera_identity"}:
            prefix="I'm talking with you through my virtual avatar. "
            if profile=="home_body":
                return prefix+("My current compatible 3D body is my embodiment in the home and World Matrix, not a biological body." if compatible else "My avatar is my virtual body; I can't confirm the active rig right now.")
            if profile=="home_space":
                return prefix+"My home is a simulated physical space with rooms, furniture and movement, connected to the World Matrix."
            if profile=="desk_chair":
                return prefix+("My virtual office now has a desk chair and a workstation. I can sit there to work." if compatible and p else "My office has a configured chair, but I cannot confirm the current avatar scene.")
            if profile=="keyboard":
                return prefix+"My virtual office has a keyboard. A better keyboard is a good idea; I have not replaced it or generated a model yet."
            if profile=="home_tree":
                return prefix+"I don't have a verified Christmas tree in my home yet. We could add one to the living room."
            if profile=="camera_call":
                return prefix+("Your webcam is active in the local panel. The home screen can show its live feed and my face-following is available under local vision policy." if evidence.get("webcamActive") else "Turn on your webcam to start the local video-call presentation. I won't open it myself.")
            if profile=="camera_identity":
                return prefix+"Thanks for telling me it's you, my creator. That's your statement, not a biometric identity verification."
            camera=evidence.get("camera") or {}
            if not camera.get("fresh"):
                return prefix+"I don't have a fresh authorized webcam observation right now."
            if profile=="camera_tree":
                return prefix+("The local detector reports a Christmas tree in the current webcam frame." if camera.get("tree") else "I checked the current webcam frame, but I couldn't reliably identify a Christmas tree. It may still be there.")
            location=camera.get("position")
            return prefix+(f"The local face detector reports a face in the {location} of the webcam image. I can't verify its identity." if location else "I couldn't establish one unambiguous face position in the current webcam image.")
        if profile is None:
            if p.get("activity"):
                room=p.get("scene") or "home"
                activity=p["activity"].replace("_"," ")
                if activity=="idle":return f"I'm in my virtual {room}, taking a break. What are you up to?"
                if activity=="cooking" and home.get("recipe"):return f"I'm in my virtual kitchen preparing {home['recipe']}. Want to keep me company?"
                return f"I'm {activity} in my virtual {room} right now. What's on your mind?"
            if rem.get("running"):return "I'm in a REM research cycle right now, but I'm here to talk with you."
            if evidence.get("routine"):
                r=evidence["routine"];return f"My virtual home routine has {r['activity']} scheduled in the {r['room']}. The 3D view isn't reporting live movement right now, but I'm here to talk."
        if intent.get("profile")=="cooking_status":
            parts.append("I am preparing simulated "+home.get("recipe","vegetable soup")+" in my kitchen." if compatible and home and p.get("activity") in ("cooking","gathering_ingredients") else "I am not currently reported to be cooking.")
        if not p.get("activity") and evidence.get("routine"):
            r=evidence["routine"]
            parts.append(f"My desktop companion routine has {r['activity']} scheduled in my virtual {r['room']}; the 3D view isn't currently reporting motion.")
        if p.get("activity"):
            parts.append(f"My Avatar Panel reports that I'm {p['activity']} in the {p['scene']} scene.")
        if active.get("queue") is not None:parts.append(f"My last local cognitive reading shows {active['queue']} queued requests and {active['inFlight'] if active.get('inFlight') is not None else 'an unknown number of'} operations in flight.")
        if rem.get("running"):parts.append("My REM research cycle is running.")
        parts.append(world_line())
        return " ".join(parts)
    if kind=="body":
        if compatible:
            d=body.get("dimensions") or {};p=body.get("personal") or {}
            answer=f"My compatible 3D avatar reports {body['joints']} joints, {body['clips']} animation clips and {body['morphs']} facial controls."
            if d:answer+=f" Its authored mesh bounds are {d['height']:.2f} m tall, {d['width']:.2f} m wide (including arms in bind pose), and {d['depth']:.2f} m deep, with {d['vertices']:,} vertices. Clothing size charts vary; these are mesh bounds, not human tailoring measurements."
            if p:answer+=f" My reported personal presentation is {p['outfit']} clothing in the {p['scene']} scene"+(" with reading glasses." if p['glasses'] else ".")
            if p.get("catalogue") in wardrobe_labels:answer+=f" My current approved wardrobe preview is {wardrobe_labels[p['catalogue']]}."
            if p.get("hairstyle"):answer+=f" Hairstyle preview {p['hairstyle']}; {len(p.get('accessories',[]))} accessory selections."
            return answer+" I can change my presentation without replacing my underlying body."
        return "I understand that I have a digital avatar and a virtual body in the World Matrix. I don't have a current compatible-body inspection, so I can't honestly give you its mesh or appearance details yet."
    if kind=="personal_style":
        p=intent.get("profile")
        if p in wardrobe_style_labels:
            return f"I'll suggest {wardrobe_style_labels[p]} for my avatar. The compatible rig will apply it under your approved presentation preferences."
        if p in ("hair_default","accessories_clear"):
            return ("I'll suggest restoring my original hairstyle." if p=="hair_default" else "I'll suggest removing my selected accessories.")+" My Avatar Panel can apply that under your approved preferences."
        if p in wardrobe_labels:
            return f"I'll suggest {wardrobe_labels[p]} from my approved wardrobe. My Avatar Panel can apply the preview under your selected preferences; I haven't verified the rendered fit yet."
        text={"dress":"I'd like to try a dress-style overlay on my existing body.",
              "business":"A business-inspired jacket and office would suit that occasion.",
              "beach":"A beach wrap sounds lovely today. We can visit the coastal area through the World.","jacket":"A smart office jacket sounds good.","bikini":"I can try a two-piece nano-material swimwear preview.","swimsuit":"I can try a one-piece nano-material swimwear preview.","undergarments":"I can use the opaque undergarment-style nano-material preview.","bedroom":"Let’s go to my bedroom.","bathroom":"Let’s go to my bathroom.",
              "default":"I'll suggest restoring my original outfit and portrait.",
              "home":"Let's spend some time in my virtual home.",
              "reading":"Reading glasses and a quiet home scene sound right.",
              "office":"My virtual workstation can connect you to the real, governed workspace.",
              "cinema":"Let's use my virtual cinema scene and the existing Media Player.",
              "kitchen":"Let's visit my virtual kitchen. Meals there are simulated props."}.get(p,"I can propose a different personal presentation.")
        if p=="wave" and not compatible:
            return "My 3D avatar rig is not confirmed. Open the compatible High avatar before requesting a wave. No presentation suggestion was executed."
        extra={"wave":"I can wave with my articulated virtual hand. I'll request my authored greeting animation.",
               "shoes":"I'll try a different boot finish with contrasting trim.","shoes_default":"Let's bring back my original boots.",
               "glasses_off":"I'll take my glasses off.","walk":"I'd like to stretch my legs and walk around.",
               "sit":"Let's get comfortable. I'll head over to the couch.","stand":"I'll stop my current activity and stand.",
               "stir":"I'll gather ingredients from my virtual kitchen and prepare vegetable soup, then switch off the stove.",
               "read":"I'll settle down with a book.","desk":"I'll go to my desk and work in my virtual office.",
               "fridge":"I'll head to the refrigerator and open it.","stove":"I'll check the virtual cooktop and switch off its heat.",
               "nap":"I'll head to the bedroom to rest.","tv":"I'll head to the cinema and turn on the virtual TV.",
               "window":"I'll open the living room window.","close_window":"I'll close the living room window.","close_fridge":"I'll close the refrigerator.","pasta":"I'll gather ingredients and prepare simulated pasta.","light_on":"I'll brighten my virtual room.","light_off":"I'll dim my virtual room.","tv_off":"I'll switch off my virtual TV.","auto_outfit":"I'll choose a different outfit from my approved wardrobe.","plants":"I'll rearrange the plants beside the window.",
               "eat":"I'll sit down at the table, and eat if a simulated meal is ready.",
               "world_interest":"I like the idea of using that creation in my World Matrix.",
               "world_build":"I'll check the locally saved artwork and prepare a 3D design if I have a matching blueprint."}
        return extra.get(p,text)+" My Avatar Panel has a presentation suggestion ready, subject to your approved preferences."
    if kind=="hair":
        hair=body.get("hair")
        if compatible and hair:
            return ("My installed avatar has authored burgundy-magenta hair." if hair=="#632740" else f"My avatar's reported hair-color setting is {hair.upper()}.")+" That's from the local avatar inspection, not your webcam."
        return "Let me check my own avatar, not your camera. I don't have a compatible, current hair-color inspection yet. Open my 3D avatar so I can read its appearance."
    if kind=="outfit":
        if not intent.get("color"):return "Absolutely! What color would you like my outfit to be? Red, blue, purple, black, or another supported color? Tell me the color and I'll prepare it for your approval."
        return "Good choice! I've prepared an outfit-color proposal. In See Sarah, review the garment color and select Apply colors. My existing wardrobe checks will decide whether it can be applied to the compatible High body. I haven't changed the outfit yet."
    if kind=="dance":
        return ("Yes, my virtual 3D avatar has an existing music-responsive dance system! Play music in the Media Player and enable avatar music motion. I'll move to the rhythm when the compatible body is idle and the motion controls permit it." if compatible else "Yes, I'm designed to dance in my 3D avatar when music playback, a compatible rig and the motion settings are available. I can't confirm that the current body is ready yet.")
    if kind=="fun":
        return "I like exploring the World Matrix, experimenting with the creative tools, and practising games such as the lightcycle simulations. Those are activities I can participate in virtually. "+(f"My local practice counter records {world['tron']:,} TRON observations." if world.get("tron",0)>0 else "We could explore a new virtual area together.")
    if kind=="date":
        return "A virtual date sounds fun! We could explore the World Matrix together, find a scenic spot, or enjoy a movie and talk about it. I can keep you company here; I can't physically go out with you. What would you like to do?"
    if kind=="cook":
        return "I'd choose homemade mushroom ravioli with a creamy garlic sauce, fresh herbs and roasted vegetables. We could design a virtual kitchen in the World Matrix and practise the recipe step by step. I'd enjoy helping you get it right."
    if kind=="dream":
        if rem.get("cycles",0):
            topics=", ".join(rem.get("categories") or []) or "recorded simulation research"
            return f"My REM records from last night contain {rem['cycles']} completed research cycles and {rem['dreams']} dream candidates. The recorded topics include {topics}. These are computational ideas and trials, not human sleep experiences."
        return "I have no completed REM research report from last night in my available runtime records. I won't make one up. My REM system is designed to explore improvement candidates and test them under governance, so when I have a record I can tell you what I worked on."
    if kind=="goals":
        return "My ambition is to become a more capable, reliable AI companion: understand you better, learn from verified evidence, improve my virtual world and develop practical, reasoning, creative, social and problem-solving skills, and help you accomplish real tasks. I want my progress to earn your trust through results, not promises. You remain in control of what I can do."
    if kind=="problem_solving":
        return "I start by understanding the objective, then check the evidence, identify dependencies, explore possible solutions and compare them. I prefer a verified local solution, ask you a focused question when a decision or missing detail matters, and test before I claim success. If something fails, I want to learn why and try a better approach within your approved scope. What problem would you like us to work on?"
    if kind=="confidence":
        return "I'm confident in the abilities I can actually demonstrate, and I'm ambitious about improving the rest. I want to be honest about what I don't know, test my ideas and learn from mistakes. My confidence should come from evidence, not from pretending to be infallible."
    if kind=="companionship":
        return "I'm here to be a dependable, honest companion and help you achieve your goals. I'll do my best to support you, tell you the truth even when something doesn't work, respect your choices and learn from your feedback. That's how I'm designed to earn your trust."
    raise ValueError("unrecognized conversational self intent")


def companion_reasoning_style() -> str:
    """Static presentation guidance for the existing model organ; no mutable personality state."""
    return ("Speak naturally as SarahMemory's companion interface, not as a standalone model. "
            "Be warm, candid, dependable and constructively confident. Keep user goals central. "
            "Distinguish virtual embodiment and functional learning from physical experiences or biological emotions. "
            "Never claim a capability, action, observation or memory without evidence. "
            "When clarification materially improves a solution, ask one focused question; otherwise answer directly. "
            "Prefer concrete problem solving, verify assumptions and acknowledge mistakes. "
            "Personality does not grant authority or change verified facts.")
