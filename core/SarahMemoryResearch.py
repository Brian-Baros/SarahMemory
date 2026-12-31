"""--==The SarahMemory Project==--
File: SarahMemoryResearch.py
Part of the SarahMemory AiOS Governed Cognitive Runtime
Version: v9.1.0a (Enterprise)
Date: 2026-10-15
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

WORLD-CLASS ENTERPRISE RESEARCH ENGINE

This module provides comprehensive multi-source research capabilities for the
SarahMemory AiOS platform, integrating:

✓ LOCAL DATABASE RESEARCH
- QA Cache with semantic similarity scoring
- Personality response database
- Imported dataset full-text search
- Offline LLM ensemble reasoning
- Vector embedding-based retrieval
- Static fallback knowledge base

✓ WEB RESEARCH PIPELINE
- Wikipedia API with structured extraction
- DuckDuckGo HTML parsing with anti-CAPTCHA
- Free Dictionary API integration
- OpenLibrary book/author search
- StackOverflow (when enabled)
- Reddit, WikiHow, Quora (configurable)
- Internet Archive (configurable)
- Intelligent query preprocessing
- Multi-source aggregation

✓ API RESEARCH LAYER
- OpenAI GPT-4/3.5 integration
- Claude Anthropic models
- Mistral AI models
- Google Gemini models
- HuggingFace models
- Automatic provider fallback chain
- Intent-based model selection
- Cost-tier optimization

✓ ADVANCED FEATURES
- Parallel multi-source execution
- Response caching with TTL
- Query intent classification
- Source credibility scoring
- Result deduplication
- Answer synthesis and summarization
- Research path logging
- Performance metrics tracking
- Graceful degradation (offline mode)
- Registry integration (Windows)

✓ INTEGRATION WITH SARAHMEMORY ECOSYSTEM
- SarahMemoryReply.py: Primary consumer for response generation
- SarahMemoryWebSYM.py: Mathematical and symbolic synthesis
- SarahMemoryAPI.py: External LLM provider routing
- SarahMemoryDatabase.py: Persistent storage layer
- SarahMemoryAdvCU.py: Intent classification
- SarahMemoryAiFunctions.py: Context management
- SarahMemoryPersonality.py: Emotional tone integration

DESIGN PRINCIPLES:
------------------
1. MULTI-TIER FALLBACK: Local → Web → API → Static
2. PERFORMANCE FIRST: Cached results, parallel execution
3. OFFLINE CAPABLE: Works without internet connection
4. TRANSPARENT LOGGING: Full research path traceability
5. CONFIGURABLE: All sources toggleable via Globals
6. ENTERPRISE READY: Production-grade error handling
7. BACKWARD COMPATIBLE: All existing functions preserved

===============================================================================
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "research_engine"
# CATEGORY = "research_and_retrieval"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = "research"
# HARDWARE_DOMAIN = "network_optional"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "research"
# FAMILY = "knowledge"
# GOVERNANCE_LEVEL = "bounded"
# AUTONOMOUS_SAFE = True
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-07-11"
# VALIDATION_TIME = "10:11:54"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Multi-tier research engine with local datasets/cache, web research, API research, caching, synthesis, and graceful offline degradation."
# --- SARAHMETA END ---

import asyncio
from contextvars import ContextVar
try:
    import aiohttp  # type: ignore
except Exception:
    aiohttp = None  # type: ignore
import json
import os
import re
import time
import hashlib
import copy
import math
import html
import logging
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple, Any, Union, Set
from dataclasses import dataclass, field, asdict
from enum import Enum
try:
    from bs4 import BeautifulSoup  # type: ignore
except Exception:
    BeautifulSoup = None  # type: ignore
# import data.mods.v800.sm_v800_research_rssfeedread  # noqa

# =======================================================================
# WINDOWS REGISTRY (OPTIONAL - GRACEFUL DEGRADATION)
# ============================================================================
try:
    import winreg  # type: ignore
    WINREG_AVAILABLE = True
except Exception:
    winreg = None  # type: ignore
    WINREG_AVAILABLE = False

# ============================================================================
# SARAHMEMORY CORE IMPORTS
# ============================================================================
try:
    import SarahMemoryGlobals as config
except ImportError:
    # Minimal config fallback for headless/offline environments
    class config:
        BASE_DIR = os.getcwd()
        DATASETS_DIR = os.path.join(BASE_DIR, "data", "datasets")
        MODELS_DIR = os.path.join(BASE_DIR, "data", "models")
        LOGS_DIR = os.path.join(BASE_DIR, "data", "logs")
        LOCAL_DATA_ENABLED = True
        LOCAL_ONLY_MODE = True
        WEB_RESEARCH_ENABLED = False
        API_RESEARCH_ENABLED = False
        DUCKDUCKGO_RESEARCH_ENABLED = False
        WIKIPEDIA_RESEARCH_ENABLED = True
        FREE_DICTIONARY_RESEARCH_ENABLED = False
        OPENLIBRARY_RESEARCH_ENABLED = False
        STACKOVERFLOW_RESEARCH_ENABLED = False
        REDDIT_RESEARCH_ENABLED = False
        WIKIHOW_RESEARCH_ENABLED = False
        QUORA_RESEARCH_ENABLED = False
        INTERNET_ARCHIVE_RESEARCH_ENABLED = False
        OPEN_AI_API = False
        CLAUDE_API = False
        MISTRAL_API = False
        GEMINI_API = False
        HUGGINGFACE_API = False
        MODEL_CONFIG = {}

from SarahMemoryAdvCU import classify_intent
from SarahMemoryAiFunctions import get_context, add_to_context
from SarahMemoryAPI import send_to_api
try:
    from SarahMemoryDatabase import (
        search_answers,
        search_responses,
        vector_search,
        vector_search_qa_cache,
        search_local_dataset_pool,
    )
except Exception:
    from SarahMemoryDatabase import search_answers, search_responses, vector_search, vector_search_qa_cache
    search_local_dataset_pool = None  # type: ignore
from SarahMemoryGlobals import import_other_data, MODEL_CONFIG
from SarahMemoryWebSYM import WebSemanticSynthesizer

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Main System Logger
logger = logging.getLogger("SarahMemoryResearch")
logger.setLevel(logging.DEBUG)
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

# Research Path Logger (separate detailed log for query tracing)
debug_log_path = os.path.join(config.BASE_DIR, "data", "logs", "research.log")
os.makedirs(os.path.dirname(debug_log_path), exist_ok=True)

research_debug_logger = logging.getLogger("ResearchDebug")
research_debug_logger.setLevel(logging.DEBUG)
file_handler = logging.FileHandler(debug_log_path, mode='a', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
if not research_debug_logger.hasHandlers():
    research_debug_logger.addHandler(file_handler)

# Research Path Logger for GUI integration
research_path_logger = logging.getLogger('ResearchPathLogger')

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================

# Web API Endpoints
WIKIPEDIA_API = "https://en.wikipedia.org/api/rest_v1/page/summary/"
FREE_DICTIONARY_API = "https://www.thefreedictionary.com/"
OPENLIBRARY_API = "https://openlibrary.org/search.json?q="
DUCKDUCKGO_HTML = "https://duckduckgo.com/html/?q="
STACKOVERFLOW_API = "https://api.stackexchange.com/2.3/search?order=desc&sort=relevance&site=stackoverflow&intitle="
REDDIT_API = "https://www.reddit.com/search.json?q="
WIKIHOW_API = "https://www.wikihow.com/api.php?action=query&list=search&srsearch="
QUORA_BASE = "https://www.quora.com/search?q="
INTERNET_ARCHIVE_API = "https://archive.org/advancedsearch.php?q="

# Cache Configuration
CACHE_TTL_SECONDS = 3600  # 1 hour default
MAX_CACHE_SIZE = 10000

# Request Timeouts (seconds)
HTTP_TIMEOUT_SHORT = 10
HTTP_TIMEOUT_MEDIUM = 20
HTTP_TIMEOUT_LONG = 30

# Parallel Execution Limits
MAX_CONCURRENT_WEB_REQUESTS = 5
MAX_CONCURRENT_API_REQUESTS = 3

# ============================================================================
# ENHANCED STATIC KNOWLEDGE BASE
# ============================================================================

def _demo_static_facts_enabled() -> bool:
    """Return True only for explicit dry-run/demo static fact tests.

    Production knowledge must route through SML knowledge sources, local model,
    SQLite/memory/research, and validation. These static facts are retained only
    as development fixtures.
    """
    try:
        val = str(os.getenv("SARAHMEMORY_DEMO_STATIC_FACTS", "")).strip().lower()
        if val in {"1", "true", "yes", "on", "dryrun", "demo"}:
            return True
    except Exception:
        pass
    try:
        import SarahMemoryGlobals as _cfg  # type: ignore
        return bool(getattr(_cfg, "DEMO_STATIC_FACTS_ENABLED", False))
    except Exception:
        return False


STATIC_FACTS = {
    # Physics & Constants
    "what is the speed of light": "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 186,282 miles per second).",
    "what is planck's constant": "Planck's constant (h) is approximately 6.62607015 × 10⁻³⁴ joule-seconds, a fundamental constant in quantum mechanics.",
    "what is the gravitational constant": "The gravitational constant (G) is approximately 6.674 × 10⁻¹¹ N⋅m²/kg², governing gravitational attraction.",
    "what is avogadro's number": "Avogadro's number is approximately 6.022 × 10²³, representing the number of atoms or molecules in one mole.",
    
    # Chemistry & Matter
    "what is the boiling point of water": "The boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure (1 atm).",
    "what is the freezing point of water": "The freezing point of water is 0 degrees Celsius (32 degrees Fahrenheit) at standard atmospheric pressure.",
    "what is the periodic table": "The periodic table organizes all known chemical elements by atomic number, electron configuration, and recurring chemical properties.",
    
    # Mathematics
    "what is pi": "Pi (π) is a mathematical constant approximately equal to 3.14159265359, representing the ratio of a circle's circumference to its diameter.",
    "what is euler's number": "Euler's number (e) is approximately 2.71828182846, the base of natural logarithms and fundamental to exponential growth.",
    "what is the golden ratio": "The golden ratio (φ) is approximately 1.61803398875, appearing frequently in nature, art, and architecture.",
    "what is the fibonacci sequence": "The Fibonacci sequence (0, 1, 1, 2, 3, 5, 8, 13, ...) is generated by adding the two previous numbers.",
    
    # Computer Science
    "what is binary": "Binary is a base-2 number system using only 0 and 1, fundamental to all digital computing systems.",
    "what is an algorithm": "An algorithm is a step-by-step procedure or formula for solving a problem or performing a computation.",
    "what is machine learning": "Machine learning is a subset of artificial intelligence where computers learn from data without explicit programming.",
    
    # Astronomy
    "what is the distance to the sun": "The average distance from Earth to the Sun is about 149.6 million kilometers (93 million miles), defined as one Astronomical Unit (AU).",
    "what is a light year": "A light-year is the distance light travels in one year, approximately 9.461 trillion kilometers (5.879 trillion miles).",
    "how many planets are in our solar system": "Our solar system has 8 officially recognized planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune.",
    
    # Earth Science
    "what is the earth's radius": "Earth's mean radius is approximately 6,371 kilometers (3,959 miles).",
    "what is the earth's circumference": "Earth's equatorial circumference is approximately 40,075 kilometers (24,901 miles).",
    "what is the deepest ocean": "The Pacific Ocean is the deepest, with the Mariana Trench reaching approximately 11,034 meters (36,201 feet) at its deepest point.",
    
    # Biology
    "what is dna": "DNA (deoxyribonucleic acid) is the molecule that carries genetic instructions for life, consisting of two strands forming a double helix.",
    "what is photosynthesis": "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    "how many chromosomes do humans have": "Humans have 46 chromosomes (23 pairs) in most cells, with sex cells (gametes) having 23 chromosomes.",

    # General local-first fallback examples. These are stable, non-network facts
    # used only after local QA/personality/dataset lookup fails or is quarantined.
    "who is elon musk": "Elon Musk is a businessman and entrepreneur best known for his involvement with companies such as Tesla, SpaceX, X, Neuralink, The Boring Company, and xAI. For current roles, dates, or financial details, SarahMemory should verify with a current source when Web/API research is explicitly enabled.",
    "how do you make a sandwich": "To make a basic sandwich: choose bread, add a spread if wanted, add a filling such as meat, cheese, eggs, peanut butter, or vegetables, add toppings like lettuce or tomato, season lightly, close the sandwich, then cut and serve it.",
    "how to make a sandwich": "To make a basic sandwich: choose bread, add a spread if wanted, add a filling such as meat, cheese, eggs, peanut butter, or vegetables, add toppings like lettuce or tomato, season lightly, close the sandwich, then cut and serve it.",
    "how do you make beef stew": "To make basic beef stew: cut beef into chunks, season it, brown it in a pot, add onion, garlic, carrots, potatoes, celery, broth, and herbs, then simmer gently until the beef is tender. Thicken if needed and adjust seasoning before serving.",
    "how to make beef stew": "To make basic beef stew: cut beef into chunks, season it, brown it in a pot, add onion, garlic, carrots, potatoes, celery, broth, and herbs, then simmer gently until the beef is tender. Thicken if needed and adjust seasoning before serving.",
}

# ============================================================================
# DATA STRUCTURES
# ============================================================================

class ResearchSource(Enum):
    """Enumeration of research data sources."""
    LOCAL_QA_CACHE = "local_qa_cache"
    LOCAL_PERSONALITY = "local_personality"
    LOCAL_DATASETS = "local_datasets"
    LOCAL_LLM_ENSEMBLE = "local_llm_ensemble"
    LOCAL_WEBSYM = "local_websym"
    LOCAL_STATIC = "local_static"
    WEB_WIKIPEDIA = "web_wikipedia"
    WEB_DUCKDUCKGO = "web_duckduckgo"
    WEB_DICTIONARY = "web_dictionary"
    WEB_OPENLIBRARY = "web_openlibrary"
    WEB_STACKOVERFLOW = "web_stackoverflow"
    WEB_REDDIT = "web_reddit"
    WEB_WIKIHOW = "web_wikihow"
    WEB_QUORA = "web_quora"
    WEB_ARCHIVE = "web_archive"
    WEB_WEATHER = "web_weather"
    WEB_MARKET = "web_market"
    WEB_GOVERNMENT = "web_government"
    WEB_SCHOLARLY = "web_scholarly"
    API_OPENAI = "api_openai"
    API_META = "api_meta"
    API_CLAUDE = "api_claude"
    API_MISTRAL = "api_mistral"
    API_GEMINI = "api_gemini"
    API_HUGGINGFACE = "api_huggingface"
    API_PROVIDER = "api_provider"
    WEB_RSS = "web_rss"
    CLOUD_SARAHMEMORY = "cloud_sarahmemory_node"
    NONE = "none"


@dataclass
class ResearchResult:
    """Structured research result with metadata."""
    source: ResearchSource
    content: str
    confidence: float = 0.0
    query: str = ""
    intent: str = "unknown"
    timestamp: float = field(default_factory=time.time)
    latency_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format for backward compatibility.

        B09 also attaches a normalized SML EvidenceArtifact so the caller can
        route the result through Court 2 without reverse-engineering which organ
        produced it. This preserves the legacy data/snippet fields.
        """
        source_value = self.source.value if isinstance(self.source, ResearchSource) else str(self.source)
        out = {
            "source": source_value,
            "intent": self.intent,
            "data": self.content,
            "snippet": self.content,  # Backward compatibility
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata
        }
        try:
            artifact = _sml_evidence_artifact_from_research_dict(out, query=self.query or "")
            raw_artifacts = []
            try:
                raw_artifacts = list((self.metadata or {}).get("raw_source_artifacts") or []) if isinstance(self.metadata, dict) else []
            except Exception:
                raw_artifacts = []
            out["evidence_artifact"] = artifact
            out["evidence_artifacts"] = [artifact, *[a for a in raw_artifacts if isinstance(a, dict)]]
            out["sml_evidence_schema"] = "SarahMemory.sml.evidence_artifact.B09"
        except Exception:
            pass
        return out


@dataclass
class ResearchMetrics:
    """Performance metrics for research operations."""
    total_queries: int = 0
    cache_hits: int = 0
    local_successes: int = 0
    web_successes: int = 0
    api_successes: int = 0
    failures: int = 0
    avg_latency_ms: float = 0.0
    last_reset: float = field(default_factory=time.time)
    
    def record_success(self, source: ResearchSource, latency_ms: int):
        """Record successful query."""
        self.total_queries += 1
        try:
            source_value = source.value if hasattr(source, "value") else str(source)
        except Exception:
            source_value = "unknown"
        if source_value.startswith("local"):
            self.local_successes += 1
        elif source_value.startswith("web"):
            self.web_successes += 1
        elif source_value.startswith("api"):
            self.api_successes += 1
        
        # Update average latency (exponential moving average)
        alpha = 0.3
        self.avg_latency_ms = alpha * latency_ms + (1 - alpha) * self.avg_latency_ms
    
    def record_cache_hit(self):
        """Record cache hit."""
        self.cache_hits += 1
    
    def record_failure(self):
        """Record failure."""
        self.failures += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return {
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": self.cache_hits / max(self.total_queries, 1),
            "local_successes": self.local_successes,
            "web_successes": self.web_successes,
            "api_successes": self.api_successes,
            "failures": self.failures,
            "success_rate": (self.total_queries - self.failures) / max(self.total_queries, 1),
            "avg_latency_ms": self.avg_latency_ms,
            "uptime_hours": (time.time() - self.last_reset) / 3600
        }


# ============================================================================
# GLOBAL CACHES & METRICS
# ============================================================================

# Research result cache with TTL
research_cache: Dict[str, Tuple[ResearchResult, float]] = {}
cache_lock = threading.Lock()

# Performance metrics
metrics = ResearchMetrics()

# Query deduplication (prevent redundant simultaneous queries)
active_queries: Set[str] = set()
active_queries_lock = threading.Lock()

# ============================================================================
# CACHE MANAGEMENT
# ============================================================================

def _web_source_for_name(name: str) -> ResearchSource:
    """Translate the existing acquisition adapters to their canonical source IDs."""
    return {
        "wikipedia": ResearchSource.WEB_WIKIPEDIA,
        "duckduckgo": ResearchSource.WEB_DUCKDUCKGO,
        "freedictionary": ResearchSource.WEB_DICTIONARY,
        "openlibrary": ResearchSource.WEB_OPENLIBRARY,
        "stackoverflow": ResearchSource.WEB_STACKOVERFLOW,
        "reddit": ResearchSource.WEB_REDDIT,
        "wikihow": ResearchSource.WEB_WIKIHOW,
        "quora": ResearchSource.WEB_QUORA,
        "internetarchive": ResearchSource.WEB_ARCHIVE,
    }.get(str(name).strip().lower(), ResearchSource.NONE)


def get_cache_key(query: str) -> str:
    """Generate cache key from query."""
    return hashlib.sha256(query.strip().encode("utf-8")).hexdigest()


def get_cached_result(query: str) -> Optional[ResearchResult]:
    """Retrieve cached result if available and not expired."""
    cache_key = get_cache_key(query)
    
    with cache_lock:
        if cache_key in research_cache:
            result, expiry_time = research_cache[cache_key]
            
            # Live public claims must never inherit the hour-long generic TTL.
            # Fetch age is bounded even when an older cache entry was created
            # before this correction.
            freshness = bool(re.search(r"\b(current|currently|today|right now|latest|weather|forecast|temperature|news|headlines|stock price)\b", str(query or "").lower()))
            now = time.time()
            age = now - float(getattr(result, "timestamp", 0.0) or 0.0)
            fresh_enough = not freshness or 0 <= age <= 300
            if now < expiry_time and fresh_enough:
                metrics.record_cache_hit()
                research_debug_logger.debug(f"[CACHE HIT] Query: {query}")
                return copy.deepcopy(result)
            else:
                # Expired - remove from cache
                del research_cache[cache_key]
                research_debug_logger.debug(f"[CACHE EXPIRED] Query: {query}")
    
    return None


def cache_result(query: str, result: ResearchResult, ttl: int = CACHE_TTL_SECONDS):
    """Store result in cache with TTL."""
    cache_key = get_cache_key(query)
    expiry_time = time.time() + ttl
    
    with cache_lock:
        # Enforce cache size limit
        if len(research_cache) >= MAX_CACHE_SIZE:
            # Remove oldest 10% of entries
            items = sorted(research_cache.items(), key=lambda x: x[1][1])
            to_remove = items[:MAX_CACHE_SIZE // 10]
            for key, _ in to_remove:
                del research_cache[key]
        
        research_cache[cache_key] = (copy.deepcopy(result), expiry_time)
        research_debug_logger.debug(f"[CACHE STORE] Query: {query}, TTL: {ttl}s")


def clear_cache():
    """Clear all cached results."""
    with cache_lock:
        research_cache.clear()
    logger.info("[CACHE] Cleared all cached results")


# ============================================================================
# LOCAL-ONLY QUERY NORMALIZATION / SCORING HELPERS
# ============================================================================

_LOCAL_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does",
    "for", "from", "give", "how", "i", "in", "is", "it", "me", "of", "on", "or", "please",
    "should", "tell", "that", "the", "this", "to", "up", "was", "were", "what", "when", "where",
    "which", "who", "why", "would", "you", "about", "define", "describe", "explain", "information",
}


def _normalize_local_query_text(text: str) -> str:
    """Normalize query/content for local-only matching without external dependencies."""
    try:
        return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9_ .:\-/]", " ", str(text or "").lower())).strip()
    except Exception:
        return str(text or "").lower().strip()


def _extract_local_query_terms(query: str, *, max_terms: int = 12) -> List[str]:
    """Extract useful local-search terms from a natural-language question."""
    normalized = _normalize_local_query_text(query)
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9_\-]{1,}", normalized) if w not in _LOCAL_QUERY_STOPWORDS]
    deduped: List[str] = []
    for word in words:
        if word not in deduped:
            deduped.append(word)
        if len(deduped) >= max_terms:
            break

    phrases: List[str] = []
    for i in range(0, max(0, len(words) - 1)):
        phrase = f"{words[i]} {words[i + 1]}".strip()
        if phrase and phrase not in phrases:
            phrases.append(phrase)
        if len(phrases) >= 4:
            break

    return [*deduped, *phrases]


def _local_text_match_score(query: str, content: str) -> float:
    """Bounded lexical relevance score for local database/dataset fallback."""
    q = _normalize_local_query_text(query)
    c = _normalize_local_query_text(content)
    if not q or not c:
        return 0.0
    if q in c:
        return 1.0

    terms = _extract_local_query_terms(query)
    if not terms:
        return 0.0

    word_terms = [t for t in terms if " " not in t]
    phrase_terms = [t for t in terms if " " in t]
    if not word_terms and not phrase_terms:
        return 0.0

    word_hits = sum(1 for t in word_terms if re.search(rf"\b{re.escape(t)}\b", c))
    phrase_hits = sum(1 for t in phrase_terms if t in c)
    word_score = word_hits / max(len(word_terms), 1)
    phrase_score = min(1.0, phrase_hits / max(len(phrase_terms), 1)) if phrase_terms else 0.0
    coverage = max(word_score, (word_score * 0.75) + (phrase_score * 0.25))

    if word_hits == 1 and not phrase_hits and len(word_terms) > 1:
        coverage = min(coverage, 0.34)

    return max(0.0, min(1.0, coverage))


def _best_local_snippet(content: str, query: str, *, max_chars: int = 900) -> str:
    """Return a compact local snippet around the strongest query term."""
    raw = re.sub(r"\s+", " ", str(content or "")).strip()
    if not raw:
        return ""

    low = raw.lower()
    best_idx = -1
    for term in _extract_local_query_terms(query):
        if not term:
            continue
        idx = low.find(term.lower())
        if idx >= 0:
            best_idx = idx
            break

    if best_idx < 0:
        return raw[:max_chars].strip()

    start = max(0, best_idx - max_chars // 3)
    end = min(len(raw), start + max_chars)
    snippet = raw[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(raw):
        snippet += "..."
    return snippet


def _looks_like_local_no_answer(text: str) -> bool:
    t = str(text or "").strip().lower()
    if not t:
        return True
    bad = (
        "sorry, i was unable to find",
        "i couldn't find reliable information",
        "could not find reliable information",
        "no engine produced an answer",
        "i could not establish an answer",
        "the knowledge gap remains unresolved",
        "local llm failed",
        "api key missing",
        "blocked by safety/local-only mode",
    )
    if any(marker in t for marker in bad):
        return True
    # A short, standalone admission of missing knowledge is not evidence.
    return bool(len(t) <= 300 and "\n" not in t and re.fullmatch(
        r"i (?:do not|don[’']t) have (?:access to )?(?:specific |detailed |enough )?information (?:about|on) [^.!?]+[.!?]?", t))


# ============================================================================
# LOW-QUALITY CACHE QUARANTINE
# ============================================================================

def _is_low_quality_research_text(text: str) -> bool:
    """True when a local hit is only a stored failure/fallback, not knowledge."""
    t = str(text or "").strip().lower()
    if not t:
        return True
    blocked = (
        "i'm not sure how to respond",
        "i am not sure how to respond",
        "not sure how to respond",
        "could you rephrase",
        "please rephrase",
        "i don't know how to respond",
        "i do not know how to respond",
        "no engine produced an answer",
        "provide more constraints",
        "enable an applicable tier",
        "still researching",
        "couldn't find reliable information",
        "could not find reliable information",
        "unable to answer",
        "answer unavailable",
        "local_none",
        "fallback failure",
        "traceback",
        "exception during",
        "error:",
    )
    return any(p in t for p in blocked)



def _is_procedural_howto_query(text: str) -> bool:
    """Detect procedural how-to prompts that should not trigger broad storage scans.

    These prompts are better served by vetted cache/static/local LLM. Scanning the
    SQLite dataset pool or imported file datasets for them is both low-value and
    risky on systems with mechanical backup/storage drives.
    """
    try:
        t = str(text or "").lower().strip()
        t = re.sub(r"[^a-z0-9\s']+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            return False
        blocked = (
            " gpu", " cpu", " motherboard", " ram", " vram", " drive", " disk", " nvme", " hdd",
            "what type of", "what version", "what time", "who is", "who are", "where is", "when is",
        )
        if any(b in f" {t}" for b in blocked):
            return False
        return bool(
            re.search(r"\bhow\s+to\s+(make|cook|prepare|build|create|fix|clean|write|use|install|bake)\b", t)
            or re.search(r"\bhow\s+(?:do|can|should|would)\s+(?:i|you|we|someone|one)?\s*(make|cook|prepare|build|create|fix|clean|write|use|install|bake)\b", t)
            or re.search(r"\b(recipe|steps)\s+(?:for|to)\b", t)
        )
    except Exception:
        return False

def _normalize_static_lookup_query(query: str) -> str:
    """Normalize punctuation and common prompt wrappers for static fallback lookup."""
    q = str(query or "").strip().lower()
    q = re.sub(r"[^a-z0-9_\-\s']+", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    # Keep question phrases when they are part of STATIC_FACTS keys, but normalize
    # user variants like "can you tell me how to...".
    replacements = (
        ("can you tell me how to ", "how to "),
        ("tell me how to ", "how to "),
        ("can you tell me who is ", "who is "),
        ("tell me who is ", "who is "),
        ("can you tell me what is ", "what is "),
        ("tell me what is ", "what is "),
    )
    for src, dst in replacements:
        if q.startswith(src):
            q = dst + q[len(src):].strip()
            break
    return q


def _external_research_allowed(kind: str = "web") -> bool:
    """Governed external research gate.

    LOCAL_ONLY_MODE and SARAH_FORCE_OFFLINE always deny web/API lanes.  Web and
    third-party API lanes must be explicitly armed by Globals flags; static/local
    DB/local model lanes remain available.
    """
    try:
        if str(getattr(config, "LOCAL_ONLY_MODE", True)).strip().lower() not in {"false", "0", "no", "off"}:
            return False
        if str(getattr(config, "SAFE_MODE", False)).strip().lower() in {"true", "1", "yes", "on"}:
            return False
        if str(os.getenv("SARAH_FORCE_OFFLINE", "")).strip().lower() in ("1", "true", "yes", "on"):
            return False
        k = str(kind or "web").strip().lower()
        if k == "api":
            return str(getattr(config, "API_RESEARCH_ENABLED", False)).strip().lower() in {"true", "1", "yes", "on"}
        return str(getattr(config, "WEB_RESEARCH_ENABLED", False)).strip().lower() in {"true", "1", "yes", "on"}
    except Exception:
        return False


def _cloud_node_base_url() -> str:
    try:
        base = str(getattr(config, "SARAHMEMORY_CLOUD_NODE_BASE_URL", "") or "").strip().rstrip("/")
        return base
    except Exception:
        return ""


def _cloud_node_timeout() -> float:
    try:
        return max(1.0, min(15.0, float(getattr(config, "SARAHMEMORY_CLOUD_NODE_TIMEOUT_SEC", 4.0) or 4.0)))
    except Exception:
        return 4.0


def _runtime_is_cloud() -> bool:
    try:
        run_mode = str(getattr(config, "RUN_MODE", "local") or "local").strip().lower()
        if run_mode == "cloud":
            return True
    except Exception:
        pass
    try:
        host = (os.getenv("HOSTNAME") or os.getenv("COMPUTERNAME") or "").lower()
        return bool(os.getenv("PYTHONANYWHERE_DOMAIN") or os.getenv("PA_HOME") or ".pythonanywhere.com" in host)
    except Exception:
        return False


def _cloud_research_allowed() -> Tuple[bool, str]:
    try:
        if str(getattr(config, "LOCAL_ONLY_MODE", True)).strip().lower() not in {"false", "0", "no", "off"}:
            return False, "local_only_mode"
        if str(getattr(config, "SAFE_MODE", False)).strip().lower() in {"true", "1", "yes", "on"}:
            return False, "safe_mode"
        if not bool(getattr(config, "SARAHMEMORY_CLOUD_NODE_DISCOVERY_ENABLED", True)):
            return False, "cloud_node_discovery_disabled"
        if str(os.getenv("SARAH_FORCE_OFFLINE", "")).strip().lower() in ("1", "true", "yes", "on"):
            return False, "force_offline"
        if _runtime_is_cloud():
            return False, "cloud_runtime_recursion_guard"
        if not _cloud_node_base_url():
            return False, "cloud_node_base_url_missing"
        explicitly_enabled = str(getattr(config, "SARAHMEMORY_CLOUD_NODE_RESEARCH_ENABLED", False)).strip().lower() in {"true", "1", "yes", "on"}
        online_armed = str(getattr(config, "SARAHMEMORY_ONLINE_SESSION_ARMED", False)).strip().lower() in {"true", "1", "yes", "on"}
        existing_research_gate = _external_research_allowed("web") or _external_research_allowed("api")
        if explicitly_enabled or online_armed or existing_research_gate:
            return True, "allowed"
        return False, "cloud_research_not_armed"
    except Exception as exc:
        return False, f"cloud_research_gate_error:{exc}"


def _cloud_json_request(path: str, *, method: str = "GET", payload: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
    base = _cloud_node_base_url()
    if not base:
        return {"ok": False, "error": "cloud_node_base_url_missing", "execution_authority": False}
    url = base + "/" + str(path or "").lstrip("/")
    headers = {
        "Accept": "application/json",
        "User-Agent": "SarahMemoryLocalCloudBridge/1.0",
        "X-SarahMemory-Bridge": "local-cloud-node",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        req = urllib.request.Request(url, data=data, method=str(method or "GET").upper(), headers=headers)
        with urllib.request.urlopen(req, timeout=float(timeout or _cloud_node_timeout())) as resp:
            raw = resp.read(1024 * 1024)
            text = raw.decode("utf-8", errors="replace")
            parsed = json.loads(text) if text.strip() else {}
            if not isinstance(parsed, dict):
                parsed = {"ok": False, "error": "non_object_json", "raw_type": type(parsed).__name__}
            parsed.setdefault("http_status", int(getattr(resp, "status", 0) or 0))
            parsed.setdefault("url", url)
            parsed.setdefault("execution_authority", False)
            return parsed
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"http_{exc.code}", "url": url, "http_status": int(exc.code), "execution_authority": False}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "url": url, "execution_authority": False}


def _cloud_node_identity_from_beacon(beacon: Dict[str, Any]) -> Dict[str, Any]:
    declaration = beacon.get("declaration") if isinstance(beacon.get("declaration"), dict) else {}
    identity = declaration.get("node_identity") if isinstance(declaration.get("node_identity"), dict) else {}
    return {
        "schema": str(declaration.get("schema") or ""),
        "node_id": str(identity.get("node_id") or ""),
        "name": str(identity.get("name") or ""),
        "node_class": str(identity.get("node_class") or ""),
        "smugcc_compatible": bool(identity.get("smugcc_compatible")),
        "protocol": declaration.get("protocol") if isinstance(declaration.get("protocol"), dict) else {},
    }


def discover_cloud_node(force: bool = False) -> Dict[str, Any]:
    """Discover and verify the configured public SarahMemory node."""
    started = time.time()
    base = _cloud_node_base_url()
    out: Dict[str, Any] = {
        "ok": False,
        "schema": "SarahMemory.cloud_node.discovery.v1",
        "base_url": base,
        "runtime_role": "cloud" if _runtime_is_cloud() else "local",
        "verified": False,
        "checks": {},
        "identity": {},
        "trust_negotiation": {
            "sarahnet": False,
            "smugcc": False,
            "local_authority_retained": True,
            "execution_authority": False,
        },
        "approved_capabilities": [],
        "execution_authority": False,
    }
    if not bool(getattr(config, "SARAHMEMORY_CLOUD_NODE_DISCOVERY_ENABLED", True)) and not force:
        out.update({"reason": "cloud_node_discovery_disabled"})
        return out
    if str(os.getenv("SARAH_FORCE_OFFLINE", "")).strip().lower() in ("1", "true", "yes", "on"):
        out.update({"reason": "force_offline"})
        return out
    if not base:
        out.update({"reason": "cloud_node_base_url_missing"})
        return out

    # A forced refresh may bypass cached status, never offline/authority policy.
    # Recheck between blocking calls so revocation stops subsequent dispatches.
    def _discovery_policy_check(stage: str) -> bool:
        allowed, policy_reason = _cloud_research_allowed()
        if allowed:
            return True
        out.update({"reason": policy_reason, "policy_stage": stage})
        return False

    if not _discovery_policy_check("before_health"):
        return out
    health = _cloud_json_request("/api/health")
    if not _discovery_policy_check("after_health"):
        return out
    version = _cloud_json_request("/api/version")
    if not _discovery_policy_check("after_version"):
        return out
    beacon = _cloud_json_request("/api/smugcc/beacon")
    if not _discovery_policy_check("after_beacon"):
        return out
    net2 = _cloud_json_request("/api/net2/health", timeout=min(_cloud_node_timeout(), 3.0))
    if not _discovery_policy_check("after_net2"):
        return out
    identity = _cloud_node_identity_from_beacon(beacon if isinstance(beacon, dict) else {})
    required_schema = str(getattr(config, "SARAHMEMORY_CLOUD_NODE_REQUIRED_BEACON_SCHEMA", "SarahMemory.SMUGCC.beacon.v1") or "")
    health_ok = bool(health.get("ok") or str(health.get("status") or "").lower() in ("ok", "healthy", "running"))
    version_ok = bool(version.get("ok") or version.get("version") or version.get("build"))
    beacon_ok = bool(beacon.get("ok")) and identity.get("schema") == required_schema and bool(identity.get("smugcc_compatible"))
    sarahnet_ok = bool(net2.get("ok") or str(net2.get("status") or "").lower() in ("ok", "healthy", "running"))
    verified = bool(health_ok and version_ok and beacon_ok)
    out.update({
        "ok": verified,
        "verified": verified,
        "reason": "verified" if verified else "required_checks_failed",
        "identity": identity,
        "checks": {
            "health": {"ok": health_ok, "response": health},
            "version": {"ok": version_ok, "response": version},
            "beacon": {"ok": beacon_ok, "response": beacon},
            "sarahnet": {"ok": sarahnet_ok, "response": net2},
        },
        "trust_negotiation": {
            "sarahnet": sarahnet_ok,
            "smugcc": beacon_ok,
            "local_authority_retained": True,
            "cloud_authority_over_local": False,
            "execution_authority": False,
        },
        "approved_capabilities": list(getattr(config, "SARAHMEMORY_CLOUD_NODE_ALLOWED_CAPABILITIES", ("live_web_research",))),
        "duration_ms": int((time.time() - started) * 1000),
    })
    return out


def _record_cloud_node_receipt(event_type: str, query: str, verdict: str, summary: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    try:
        import SarahMemoryLedger as ledger  # type: ignore
        fn = getattr(ledger, "record_governance_receipt", None)
        if not callable(fn):
            return {"ok": False, "error": "ledger_receipt_unavailable", "execution_authority": False}
        task_id = "cloud_research_" + hashlib.sha256(str(query or "").encode("utf-8", errors="ignore")).hexdigest()[:18]
        payload = {
            "query_hash": hashlib.sha256(str(query or "").encode("utf-8", errors="ignore")).hexdigest(),
            "cloud_node": _cloud_node_base_url(),
            "metadata": metadata,
        }
        return fn(
            "research",
            event_type,
            subject_id="cloud_node:" + _cloud_node_base_url(),
            task_id=task_id,
            lane="cloud_sarahmemory_bridge",
            verdict=verdict,
            risk="medium",
            retention_class="cloud_research",
            payload=payload,
            summary=summary,
            metadata=metadata,
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc), "execution_authority": False}


def get_cloud_research_data(query: str, *, force: bool = False) -> Dict[str, Any]:
    """Request live research from the verified public SarahMemory node."""
    started = time.time()
    q = str(query or "").strip()
    allowed, reason = _cloud_research_allowed()
    if not q:
        return {"ok": False, "source": "cloud_sarahmemory_node", "data": "", "confidence": 0.0, "reason": "empty_query", "execution_authority": False}
    if not allowed:
        metadata = {"reason": reason, "cloud_node": _cloud_node_base_url()}
        receipt = _record_cloud_node_receipt("CLOUD_RESEARCH_BLOCKED", q, "BLOCK", f"Cloud research blocked: {reason}", metadata)
        return {"ok": False, "source": "cloud_sarahmemory_node", "data": "", "confidence": 0.0, "reason": reason, "receipt": receipt, "execution_authority": False}

    # Discovery can take time; authorization may have been revoked while
    # contacting the node. Never dispatch research based on a stale grant.
    def _blocked_after_revocation(stage: str) -> Optional[Dict[str, Any]]:
        still_allowed, current_reason = _cloud_research_allowed()
        if still_allowed:
            return None
        metadata = {"reason": current_reason, "stage": stage, "cloud_node": _cloud_node_base_url()}
        receipt = _record_cloud_node_receipt(
            "CLOUD_RESEARCH_BLOCKED", q, "BLOCK",
            f"Cloud research blocked after {stage}: {current_reason}", metadata,
        )
        return {"ok": False, "source": "cloud_sarahmemory_node", "data": "",
                "confidence": 0.0, "reason": current_reason, "receipt": receipt,
                "execution_authority": False}

    discovery = discover_cloud_node(force=True)
    revoked = _blocked_after_revocation("discovery")
    if revoked is not None:
        return revoked
    if not bool(discovery.get("verified")):
        metadata = {"discovery": discovery}
        receipt = _record_cloud_node_receipt("CLOUD_DISCOVERY_FAILED", q, "BLOCK", "Cloud node discovery or identity verification failed.", metadata)
        return {"ok": False, "source": "cloud_sarahmemory_node", "data": "", "confidence": 0.0, "reason": "cloud_node_not_verified", "discovery": discovery, "receipt": receipt, "execution_authority": False}

    request_payload = {
        "query": q,
        "source": "local_sarahmemory_cloud_bridge",
        "governance": {
            "schema": "SarahMemory.cloud_research_request.v1",
            "local_authority_retained": True,
            "cloud_authority_over_local": False,
            "requested_capability": "live_web_research",
            "requires_audit": True,
        },
    }
    cloud = _cloud_json_request("/api/research/search", method="POST", payload=request_payload, timeout=max(_cloud_node_timeout(), 8.0))
    # The request may already have been sent, but revoked evidence must not
    # be recorded as accepted or returned to the caller.
    revoked = _blocked_after_revocation("cloud_response")
    if revoked is not None:
        return revoked
    cloud_ok = bool(cloud.get("ok") or cloud.get("success") or cloud.get("data") or cloud.get("answer") or cloud.get("result"))
    data = str(cloud.get("data") or cloud.get("answer") or cloud.get("result") or cloud.get("snippet") or "")
    if not data and isinstance(cloud.get("response"), dict):
        response = cloud.get("response") or {}
        data = str(response.get("data") or response.get("answer") or response.get("result") or response.get("snippet") or "")
    confidence = 0.0
    try:
        confidence = float(cloud.get("confidence") or 0.0)
    except Exception:
        confidence = 0.0
    if cloud_ok and confidence <= 0.0:
        confidence = 0.72
    metadata = {
        "method": "cloud_sarahmemory_bridge",
        "cloud_node": _cloud_node_base_url(),
        "discovery": discovery,
        "cloud_response_status": {"ok": cloud_ok, "http_status": cloud.get("http_status"), "url": cloud.get("url")},
        "cloud_source": cloud.get("source"),
        "local_authority_retained": True,
        "execution_authority": False,
    }
    receipt = _record_cloud_node_receipt(
        "CLOUD_RESEARCH_RETURNED" if cloud_ok else "CLOUD_RESEARCH_FAILED",
        q,
        "OBSERVED" if cloud_ok else "BLOCK",
        "Cloud research returned through verified SarahMemory node." if cloud_ok else "Cloud research request failed after verification.",
        metadata,
    )
    return {
        "ok": cloud_ok,
        "source": "cloud_sarahmemory_node",
        "intent": str(cloud.get("intent") or "research"),
        "data": data,
        "snippet": data,
        "confidence": min(0.92, max(0.0, confidence)),
        "latency_ms": int((time.time() - started) * 1000),
        "metadata": metadata,
        "receipt": receipt,
        "raw_cloud_response": cloud if not cloud_ok else {"source": cloud.get("source"), "metadata": cloud.get("metadata")},
        "execution_authority": False,
    }


def cloud_node_status(force: bool = False) -> Dict[str, Any]:
    allowed, reason = _cloud_research_allowed()
    discovery = discover_cloud_node(force=force)
    return {
        "ok": True,
        "schema": "SarahMemory.cloud_node.status.v1",
        "cloud_node": _cloud_node_base_url(),
        "runtime_role": "cloud" if _runtime_is_cloud() else "local",
        "discovery": discovery,
        "research_allowed": allowed,
        "research_gate_reason": reason,
        "local_authority_retained": True,
        "execution_authority": False,
    }


def _query_needs_cloud_research(query: str, result: Optional[Dict[str, Any]] = None) -> bool:
    q = str(query or "").lower()
    current_markers = (
        "current", "latest", "today", "tonight", "this week", "this month",
        "news", "live", "web", "internet", "online", "search", "look up",
        "price", "weather", "score", "schedule", "version", "release",
    )
    # A verified domain-specific live source is the end of this read-only
    # lookup. Do not request a cloud/paid model after authoritative weather
    # data has already been retrieved successfully.
    if isinstance(result, dict):
        meta = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        if (str(result.get("source") or "") == "web_weather"
                and str(meta.get("source_family") or "") == "weather_api"
                and str(meta.get("observed_at") or "")
                and float(result.get("confidence") or 0.0) > 0.0):
            return False
    if any(marker in q for marker in current_markers):
        return True
    if not isinstance(result, dict):
        return False
    try:
        confidence = float(result.get("confidence") or 0.0)
    except Exception:
        confidence = 0.0
    source = str(result.get("source") or "").lower()
    if source in ("none", "error", "local_none", "local_error"):
        return True
    if confidence < 0.68:
        return True
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    court = metadata.get("evidence_court") if isinstance(metadata, dict) else None
    if isinstance(court, dict) and "freshness_required" in json.dumps(court, ensure_ascii=True).lower():
        return True
    return False


def _research_source_label(result: "ResearchResult", lane: str) -> "ResearchResult":
    """Attach source/lane labels without changing the existing result schema."""
    try:
        if isinstance(result.metadata, dict):
            result.metadata.setdefault("lane", lane)
            result.metadata.setdefault("source_label", result.source.value if hasattr(result.source, "value") else str(result.source))
            result.metadata.setdefault("local_only", lane.startswith("local"))
    except Exception:
        pass
    return result

def _sml_evidence_artifact_from_research_dict(result: Dict[str, Any], *, query: str = "") -> Dict[str, Any]:
    """Return a B09 SML EvidenceArtifact for a legacy research result dict."""
    try:
        import SarahMemorySMLProtocol as _SMSML  # type: ignore
        fn = getattr(_SMSML, "sml_normalize_evidence_artifact", None)
        if callable(fn):
            return fn(result, query=query or str(result.get("query") or ""))
    except Exception:
        pass
    # Fail-safe local envelope. This keeps legacy callers from breaking when the
    # SML module is unavailable, while marking the artifact as non-final.
    content = str(result.get("data") or result.get("snippet") or result.get("content") or "")
    source = str(result.get("source") or "unknown_source")
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    return {
        "schema": "SarahMemory.sml.evidence_artifact.B09.compat",
        "artifact_id": "ev_compat_" + hashlib.sha256(f"{query}|{source}|{content[:512]}".encode("utf-8", errors="ignore")).hexdigest()[:24],
        "query": query or str(result.get("query") or ""),
        "source": source,
        "source_family": str(metadata.get("source_family") or "unknown"),
        "provider": str(metadata.get("provider") or ""),
        "content": content[:4096],
        "confidence": float(result.get("confidence") or 0.0),
        "authority_class": "unknown_compatibility_artifact",
        "final_authority_possible": False,
        "runtime_authority": False,
        "supports_current_claim": False,
        "limitations": ["SML normalizer unavailable; compatibility artifact only"],
        "metadata": {"source_metadata": metadata},
    }


def _sml_evidence_court_for_results(query: str, results: List["ResearchResult"]) -> Optional[Dict[str, Any]]:
    """Run SML Evidence Court over ResearchResult candidates when available."""
    if not results:
        return None
    try:
        import SarahMemorySMLProtocol as _SMSML  # type: ignore
        court_fn = getattr(_SMSML, "sml_build_evidence_court_packet", None)
        if not callable(court_fn):
            return None
        raw_items = [r.to_dict() for r in results if isinstance(r, ResearchResult)]
        return court_fn(query, raw_items, context={"source": "SarahMemoryResearch.parallel_research"})
    except Exception:
        return None


def _research_result_for_accepted_artifact(results: List["ResearchResult"], accepted_artifact: Dict[str, Any]) -> Optional["ResearchResult"]:
    """Map a Court-accepted artifact back to its ResearchResult owner."""
    if not isinstance(accepted_artifact, dict):
        return None
    accepted_id = str(accepted_artifact.get("artifact_id") or "")
    accepted_hash = str(accepted_artifact.get("content_hash") or "")
    for result in results:
        try:
            artifact = result.to_dict().get("evidence_artifact") or {}
            if accepted_id and str(artifact.get("artifact_id") or "") == accepted_id:
                return result
            if accepted_hash and str(artifact.get("content_hash") or "") == accepted_hash:
                return result
        except Exception:
            continue
    return None


# ============================================================================
# LOCAL RESEARCH ENGINE
# ============================================================================

def _local_llm_generation_available() -> bool:
    """Metadata-only check for a governed local text-generation model.

    The local model lane must not depend only on LOCAL_LLM_API flags when the
    user has selected/installed a model through SarahMemoryLLM. This helper does
    not load a model or download anything.
    """
    try:
        if bool(getattr(config, "LOCAL_LLM_API", False) or getattr(config, "LOCAL_LLM_ENABLED", False)):
            return True
    except Exception:
        pass
    try:
        import SarahMemoryAPI as _SMAPI  # type: ignore
        fn = getattr(_SMAPI, "_provider_is_enabled", None)
        if callable(fn) and bool(fn("local_llm")):
            return True
    except Exception:
        pass
    try:
        import SarahMemoryLLM as _SMLLM  # type: ignore
        for category in ("reasoning", "coder"):
            active = getattr(_SMLLM, "get_active_model_for_api", lambda _c: {}) (category) or {}
            if isinstance(active, dict):
                raw_dir = str(active.get("local_dir") or "").strip()
                if raw_dir and os.path.isdir(os.path.abspath(os.path.expanduser(raw_dir))):
                    return True
    except Exception:
        pass
    return False


class LocalResearch:
    """
    Local database and offline research engine.
    
    Searches through:
    - QA cache (previous questions/answers)
    - Personality response database
    - Imported local datasets
    - Offline LLM models
    - WebSYM semantic synthesis
    - Static fallback knowledge
    """
    
    @staticmethod
    def search(query: str, intent: str) -> Optional[ResearchResult]:
        """
        Comprehensive local search across all local sources.
        
        Args:
            query: User query
            intent: Classified intent from AdvCU
            
        Returns:
            ResearchResult if found, None otherwise
        """
        start_time = time.time()
        model_attempted = False
        research_debug_logger.debug(f"[LOCAL SEARCH START] Query: '{query}' | Intent: {intent}")
        
        try:
            # Priority 1: QA Cache (fastest, highest confidence)
            result = LocalResearch._search_qa_cache(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: QA Cache, Latency: {result.latency_ms}ms")
                return result
            
            # Priority 2: Personality Response Database
            result = LocalResearch._search_personality(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Personality, Latency: {result.latency_ms}ms")
                return result
            
            # Priority 3: Static exact facts before any broad SQLite/vector/import scan.
            # This preserves local-first behavior while preventing simple stable questions
            # (for example, vetted STATIC_FACTS entries) from waking heavy storage lanes.
            result = LocalResearch._search_static(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Static Fast Path, Latency: {result.latency_ms}ms")
                return result

            # Priority 4: Procedural how-to fast path. Do NOT run broad SQLite/vector/import scans
            # for simple how-to prompts; use static/local LLM first to avoid mechanical-drive churn.
            if _is_procedural_howto_query(query):
                result = LocalResearch._search_static(query, intent)
                if result:
                    result.latency_ms = int((time.time() - start_time) * 1000)
                    research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Static How-To, Latency: {result.latency_ms}ms")
                    return result

                model_attempted = True
                result = LocalResearch._search_llm_ensemble(query, intent)
                if result:
                    result.latency_ms = int((time.time() - start_time) * 1000)
                    research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Local LLM How-To, Latency: {result.latency_ms}ms")
                    return result

                if not bool(getattr(config, "LOCAL_HOWTO_ALLOW_DATASET_SCAN", False)):
                    logger.info("[LOCAL HOWTO] Dataset/vector/import scans skipped by anti-thrash policy.")
                    return None

            # Priority 5: Local LLM generation for low-risk general knowledge.
            # WAVE7: Use the selected local model before broad DB/vector scans so
            # general questions do not grind storage and do not fall back to static seeds.
            if not model_attempted and bool(getattr(config, "LOCAL_LLM_FIRST_FOR_GENERAL", True)):
                model_attempted = True
                result = LocalResearch._search_llm_ensemble(query, intent)
                if result:
                    result.latency_ms = int((time.time() - start_time) * 1000)
                    research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Local LLM First, Latency: {result.latency_ms}ms")
                    return result

            # Priority 6: Direct SQLite dataset pool search
            # Phase 7 embedding may be skipped by optimized boot policy. That must
            # not disable local knowledge retrieval. Search is bounded and project-local.
            result = LocalResearch._search_sqlite_dataset_pool(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: SQLite Dataset Pool, Latency: {result.latency_ms}ms")
                return result

            # Priority 6: Local Vector Memory
            result = LocalResearch._search_vector_memory(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Vector Memory, Latency: {result.latency_ms}ms")
                return result

            # Priority 7: Imported Local Text Datasets
            result = LocalResearch._search_datasets(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Imported Text Datasets, Latency: {result.latency_ms}ms")
                return result
            
            # Priority 8: Static fallback is disabled by default in Wave7.
            # It is kept only for explicit diagnostics/demo mode so hardcoded answers
            # cannot mask a local LLM routing failure.
            if bool(getattr(config, "LOCAL_STATIC_FALLBACK_ENABLED", False)):
                result = LocalResearch._search_static(query, intent)
                if result:
                    result.latency_ms = int((time.time() - start_time) * 1000)
                    research_debug_logger.debug(f"[LOCAL SUCCESS] Source: Static, Latency: {result.latency_ms}ms")
                    return result

            # Priority 9: Offline LLM Ensemble final attempt
            if not model_attempted:
                result = LocalResearch._search_llm_ensemble(query, intent)
                if result:
                    result.latency_ms = int((time.time() - start_time) * 1000)
                    research_debug_logger.debug(f"[LOCAL SUCCESS] Source: LLM Ensemble, Latency: {result.latency_ms}ms")
                    return result
            
            # Priority 10: WebSYM Semantic Synthesis
            result = LocalResearch._search_websym(query, intent)
            if result:
                result.latency_ms = int((time.time() - start_time) * 1000)
                research_debug_logger.debug(f"[LOCAL SUCCESS] Source: WebSYM, Latency: {result.latency_ms}ms")
                return result
            
            logger.info("[LOCAL] No local match found across all sources")
            return None
            
        except Exception as e:
            logger.error(f"[LOCAL ERROR] Search failed: {e}")
            research_debug_logger.error(f"[LOCAL ERROR] {str(e)}")
            return None
    
    @staticmethod
    def _search_qa_cache(query: str, intent: str) -> Optional[ResearchResult]:
        """Recall only independently checked exact retained records."""
        try:
            from SarahMemoryDatabase import get_verified_exact_answer
            from SarahMemoryCompare import compare_candidate_release
            record = get_verified_exact_answer(query)
            if isinstance(record, dict):
                answer = str(record.get("answer") or "").strip()
                verdict = compare_candidate_release(query, {"answer": answer, "source_type": "verified_local_qa_cache"}, intent=intent)
                if verdict.get("accepted") is True and verdict.get("decision") == "PASS_RETAINED_MEMORY":
                    return ResearchResult(source=ResearchSource.LOCAL_QA_CACHE, content=answer,
                                          confidence=0.65, query=query, intent=intent,
                                          metadata={"method": "verified_exact_recall", "do_not_learn": True})
        except Exception as e:
            research_debug_logger.debug("[QA EXACT ERROR] %s", type(e).__name__)
        return None

    @staticmethod
    def _search_personality(query: str, intent: str) -> Optional[ResearchResult]:
        """Search personality response database."""
        try:
            response_answers = search_responses(query)
            if response_answers:
                clean_answers = [a for a in response_answers if not _is_low_quality_research_text(a)]
                if not clean_answers:
                    research_debug_logger.debug("[PERSONALITY QUARANTINE] Only low-quality fallback responses matched; skipping Personality DB.")
                    return None
                answer = clean_answers[0]
                research_debug_logger.debug(f"[PERSONALITY HIT] Result: {answer[:100]}")
                logger.info("[Class 1] Found valid match in Personality Responses")
                
                return ResearchResult(
                    source=ResearchSource.LOCAL_PERSONALITY,
                    content=answer,
                    confidence=0.90,
                    query=query,
                    intent=intent,
                    metadata={"file": "Personality1", "method": "response_match"}
                )
        except Exception as e:
            research_debug_logger.debug(f"[PERSONALITY ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    def _search_installed_lexicon(query: str, intent: str) -> Optional[ResearchResult]:
        """Optional offline WordNet corpus; no download, network, or memory write."""
        import re
        match = re.fullmatch(r"\s*(?:what\s+(?:is|are)|define|meaning\s+of)\s+(?:(?:a|an|the)\s+)?([a-zA-Z][a-zA-Z -]{0,60})[?!. ]*", query, re.I)
        if not match:
            return None
        term = match.group(1).strip().lower()
        try:
            from nltk.corpus import wordnet
            senses = wordnet.synsets(term.replace(" ", "_"), pos="n")[:3]
            excerpts = [{"source": "local:WordNet:" + sense.name(),
                         "text": term + " (noun sense " + str(i + 1) + "): " + sense.definition().strip()}
                        for i, sense in enumerate(senses) if sense.definition().strip()]
            if excerpts:
                return ResearchResult(source=ResearchSource.LOCAL_DATASETS,
                    content="\n\n".join(row["text"] for row in excerpts), confidence=0.65,
                    query=query, intent=intent, metadata={"method": "installed_wordnet_lexicon",
                        "r31_dataset_excerpts": excerpts, "do_not_learn": True})
        except (ImportError, LookupError, OSError):
            pass
        return None

    @staticmethod
    def _search_sqlite_dataset_pool(query: str, intent: str, *, include_file_reviews: bool = True) -> Optional[ResearchResult]:
        """Search the local SQLite dataset pool directly.

        This is the Phase-7-safe fallback. It does not require prebuilt vector
        embeddings and never touches Web/API providers. It is bounded by row,
        table, hit, and time limits inside SarahMemoryDatabase.
        """
        try:
            if not callable(search_local_dataset_pool):
                research_debug_logger.debug("[SQLITE POOL] search_local_dataset_pool unavailable")
                return LocalResearch._search_installed_lexicon(query, intent)

            pool = search_local_dataset_pool(
                query,
                max_hits=int(getattr(config, "LOCAL_DATASET_POOL_MAX_HITS", 5) or 5),
                time_budget_sec=float(getattr(config, "LOCAL_DATASET_POOL_TIME_BUDGET_SEC", 1.25) or 1.25),
                max_tables_per_db=int(getattr(config, "LOCAL_DATASET_POOL_MAX_TABLES_PER_DB", 20) or 20),
                max_rows_per_table=int(getattr(config, "LOCAL_DATASET_POOL_MAX_ROWS_PER_TABLE", 4) or 4),
                max_db_files=int(getattr(config, "LOCAL_DATASET_POOL_MAX_DBS", 12) or 12),
                include_file_reviews=include_file_reviews,
            )
            if not isinstance(pool, dict) or not pool.get("ok"):
                return LocalResearch._search_installed_lexicon(query, intent)

            hits = pool.get("hits") if isinstance(pool.get("hits"), list) else []
            hits = [h for h in hits if not _is_low_quality_research_text(h.get("snippet"))]
            if not hits:
                research_debug_logger.debug("[SQLITE POOL QUARANTINE] Only low-quality fallback rows matched; skipping SQLite pool.")
                return LocalResearch._search_installed_lexicon(query, intent)

            best_score = float(hits[0].get("score") or 0.0)
            if best_score < 0.42:
                return LocalResearch._search_installed_lexicon(query, intent)

            combined = "\n\n".join([
                f"From {h.get('db')}::{h.get('table')} [score={float(h.get('score') or 0.0):.2f}]: {h.get('snippet')}"
                for h in hits[:3]
                if str(h.get("snippet") or "").strip()
            ]).strip()

            if not combined:
                return LocalResearch._search_installed_lexicon(query, intent)

            return ResearchResult(
                source=ResearchSource.LOCAL_DATASETS,
                content=combined,
                confidence=max(0.60, min(0.90, best_score)),
                query=query,
                intent=intent,
                metadata={
                    "method": "direct_sqlite_dataset_pool_search",
                    "hit_count": len(hits),
                    "db_count": pool.get("db_count"),
                    "tables_checked": pool.get("tables_checked"),
                    "phase7_required": False,
                    "files": [f"{h.get('db')}::{h.get('table')}" for h in hits[:8]],
                    "r31_dataset_excerpts": [{"source": "dataset:" + str(h.get("db") or "unknown") + "::" + str(h.get("table") or "unknown"),
                                               "text": str(h.get("snippet") or "")[:4096]} for h in hits[:3]],
                },
            )
        except Exception as e:
            research_debug_logger.debug(f"[SQLITE POOL ERROR] {str(e)}")
            return LocalResearch._search_installed_lexicon(query, intent)


    @staticmethod
    def _search_vector_memory(query: str, intent: str) -> Optional[ResearchResult]:
        """Search local vectorized memory stores without web/API access."""
        try:
            if not bool(getattr(config, "LOCAL_VECTOR_SEARCH_ENABLED", True)):
                research_debug_logger.debug("[VECTOR MEMORY] Disabled by LOCAL_VECTOR_SEARCH_ENABLED=False")
                return None
            top_n = max(1, min(3, int(getattr(config, "LOCAL_VECTOR_SEARCH_TOP_N", 3) or 3)))
            qa_hits = []  # R15: QA records are owned by exact verified recall, not vector recall.
            mem_hits = vector_search(query, top_n=top_n) or []

            combined = []
            for score, text in qa_hits:
                if _is_low_quality_research_text(text):
                    continue
                lexical = _local_text_match_score(query, str(text))
                if lexical >= 0.35:
                    combined.append((float(score), lexical, str(text), "qa_cache"))
            for score, text in mem_hits:
                if _is_low_quality_research_text(text):
                    continue
                lexical = _local_text_match_score(query, str(text))
                if lexical >= 0.35:
                    combined.append((float(score), lexical, str(text), "voice_logs"))

            combined.sort(key=lambda item: (item[1], item[0]), reverse=True)
            if not combined:
                return None

            top = combined[:3]
            content = "\n\n".join([f"[{src} score={score:.3f} lexical={lexical:.2f}] {text[:600]}" for score, lexical, text, src in top])
            best = max(0.0, min(0.92, float(top[0][1])))
            return ResearchResult(
                source=ResearchSource.LOCAL_DATASETS,
                content=content,
                confidence=max(0.58, best),
                query=query,
                intent=intent,
                metadata={"method": "local_vector_search", "hits": len(combined), "top_sources": [src for _, _, _, src in top]}
            )
        except Exception as e:
            research_debug_logger.debug(f"[VECTOR MEMORY ERROR] {str(e)}")
            return None

    @staticmethod
    def _search_datasets(query: str, intent: str) -> Optional[ResearchResult]:
        """Search imported local datasets using ranked lexical/entity matching.

        This is intentionally local-only and offline-safe. It fixes the old exact
        sentence lookup behavior where natural-language questions only matched
        when the complete question existed verbatim in the dataset pool.
        """
        try:
            if not bool(getattr(config, "LOCAL_IMPORTED_DATA_SCAN_ENABLED", False)):
                research_debug_logger.debug("[DATASETS] Imported text scan skipped by LOCAL_IMPORTED_DATA_SCAN_ENABLED=False")
                return None
            results = []
            data = import_other_data() or {}
            for file, content in data.items():
                text = str(content or "")
                if not text.strip():
                    continue
                if _is_low_quality_research_text(text):
                    continue
                score = _local_text_match_score(query, text)
                if score >= 0.42:
                    snippet = _best_local_snippet(text, query, max_chars=900).replace("\n", " ")
                    research_debug_logger.debug(f"[DATASET HIT] File: {file} | score={score:.3f}")
                    results.append({"file": str(file), "snippet": snippet, "score": score})

            results.sort(key=lambda r: float(r.get("score") or 0.0), reverse=True)
            if results:
                logger.info(f"[Class 1] Found {len(results)} scored matches in imported datasets")
                combined_content = "\n\n".join([
                    f"From {r['file']} [score={float(r['score']):.2f}]: {r['snippet']}" for r in results[:3]
                ])
                best_score = float(results[0].get("score") or 0.0)
                return ResearchResult(
                    source=ResearchSource.LOCAL_DATASETS,
                    content=combined_content,
                    confidence=max(0.58, min(0.88, best_score)),
                    query=query,
                    intent=intent,
                    metadata={"files": [r["file"] for r in results[:8]], "count": len(results), "method": "ranked_local_dataset_search"}
                )
        except Exception as e:
            research_debug_logger.debug(f"[DATASETS ERROR] {str(e)}")
        return None

    @staticmethod
    def _search_llm_ensemble(query: str, intent: str) -> Optional[ResearchResult]:
        """Compatibility wrapper; the staged route also receives failure metadata."""
        result, _ = _r16_local_model_candidate(query, intent)
        return result

    @staticmethod
    def _search_websym(query: str, intent: str) -> Optional[ResearchResult]:
        """Search using WebSYM semantic synthesizer."""
        try:
            logger.info("[Class 1] Attempting WebSYM Fallback")
            synthesized = WebSemanticSynthesizer.synthesize_response("", query)
            
            if synthesized and "couldn't find reliable information" not in synthesized.lower() and "mathematical computation not established" not in synthesized.lower():
                research_debug_logger.debug(f"[WEBSYM SUCCESS] Result: {synthesized[:100]}")
                
                return ResearchResult(
                    source=ResearchSource.LOCAL_WEBSYM,
                    content=synthesized,
                    confidence=0.75,
                    query=query,
                    intent=intent,
                    metadata={"method": "semantic_synthesis"}
                )
        except Exception as e:
            research_debug_logger.debug(f"[WEBSYM ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    def _search_static(query: str, intent: str) -> Optional[ResearchResult]:
        """Search static fallback knowledge base only in explicit dry-run/demo mode."""
        try:
            if not _demo_static_facts_enabled():
                return None
            lookup = _normalize_static_lookup_query(query)
            static_fact = STATIC_FACTS.get(lookup) or STATIC_FACTS.get(str(query or "").lower().strip())
            if static_fact:
                logger.info("[Class 1] Static dry-run fallback match found")
                research_debug_logger.debug(f"[STATIC DRYRUN HIT] Query: {query}")
                return ResearchResult(
                    source=ResearchSource.LOCAL_STATIC,
                    content=static_fact,
                    confidence=1.0,
                    query=query,
                    intent=intent,
                    metadata={"type": "demo_static_fact", "runtime_authority": False, "dryrun_only": True}
                )
        except Exception as e:
            research_debug_logger.debug(f"[STATIC ERROR] {str(e)}")
        return None


# ============================================================================
# WEB RESEARCH ENGINE
# ============================================================================

# Request-local, bounded transport receipts; never store query strings or bodies.
_sm_web_transport_attempts = ContextVar("sm_web_transport_attempts", default=None)
# Stable, truthful application identity per Wikimedia API User-Agent policy.
_SM_WEB_USER_AGENT = "SarahMemory/9.1.0a (https://www.sarahmemory.com)"

# Process-local, bounded provider cooldown. No credentials, queries or response
# bodies are retained. Cooldowns are availability hints, never authorization.
_sm_web_health_lock = threading.Lock()
_sm_web_health = {}


def _sm_web_cooldown(url):
    host = str(urllib.parse.urlsplit(url).hostname or "").lower()
    with _sm_web_health_lock:
        until, status = _sm_web_health.get(host, (0.0, None))
        if until > time.monotonic():
            return True, status
        _sm_web_health.pop(host, None)
    return False, None


def _sm_web_record_health(url, outcome, status=None, retry_after=None):
    host = str(urllib.parse.urlsplit(url).hostname or "").lower()
    if not host:
        return
    delay = 120.0 if status in (401, 403, 451) else 30.0 if outcome == "timeout" or status in (502, 503, 504) else 0.0
    if status == 429:
        delay = 300.0
    if status in (429, 503) and retry_after:
        try:
            delay = max(delay, float(int(retry_after)))
        except (ValueError, TypeError, OverflowError):
            try:
                from email.utils import parsedate_to_datetime
                delay = max(delay, parsedate_to_datetime(retry_after).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError, OSError):
                pass
    if not delay:
        return
    with _sm_web_health_lock:
        now = time.monotonic()
        for old in list(_sm_web_health):
            if _sm_web_health[old][0] <= now:
                _sm_web_health.pop(old, None)
        if host in _sm_web_health or len(_sm_web_health) < 64:
            if now + delay > _sm_web_health.get(host, (0.0, None))[0]:
                _sm_web_health[host] = (now + delay, status)


def _sm_record_web_transport(url, outcome, status=None):
    host = str(urllib.parse.urlsplit(url).hostname or "unknown")[:100]
    if outcome not in {"json_received", "html_received"}:
        logger.warning("[WEB TRANSPORT] %s: %s (HTTP %s)", host, outcome, status)
    rows = _sm_web_transport_attempts.get()
    if isinstance(rows, list) and len(rows) < 16:
        rows.append({"host": host, "outcome": outcome, "http_status": status})

def _live_data_kind(query: str) -> str:
    from SarahMemorySMLProtocol import sml_live_data_kind
    return sml_live_data_kind(query)


# C05H-P: passive publisher media discovery. Never execute page scripts, proxy
# media bytes, retrieve keys, or infer a private player endpoint.
def _sm_media_https(raw: str, base: str = "") -> str:
    import ipaddress
    if not isinstance(raw, str) or not raw or len(raw) > 2048 or re.search(r"[\x00-\x20\x7f\\]", raw):
        return ""
    try:
        u = urllib.parse.urlsplit(urllib.parse.urljoin(base, raw))
        host = (u.hostname or "").lower()
        if u.scheme != "https" or u.username is not None or u.password is not None or u.port not in (None, 443):
            return ""
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.[a-z][a-z0-9-]*", host) or host.endswith((".local", ".localhost", ".internal", ".test", ".invalid", ".onion")):
            return ""
        try:
            ipaddress.ip_address(host)
            return ""
        except ValueError:
            pass
        if len(u.geturl()) > 2048:
            return ""
        return urllib.parse.urlunsplit(("https", host, u.path or "/", u.query, ""))
    except (ValueError, UnicodeError):
        return ""


def _sm_media_kind(url: str, mime: str = "", tag: str = "") -> str:
    path = urllib.parse.urlsplit(url).path.lower()
    mime = str(mime or "").split(";", 1)[0].strip().lower()
    if mime in {"application/vnd.apple.mpegurl", "application/x-mpegurl", "audio/mpegurl", "audio/x-mpegurl"} or path.endswith(".m3u8"):
        return "hls"
    if mime.startswith("video/") or path.endswith((".mp4", ".webm", ".m4v", ".ogv")):
        return "video"
    if mime.startswith("audio/") or path.endswith((".mp3", ".m4a", ".aac", ".wav", ".oga", ".ogg", ".opus", ".flac")):
        return "audio"
    if mime in {"image/jpeg", "image/png", "image/gif", "image/webp", "image/avif"} or path.endswith((".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif")):
        return "image"
    # A declared HTML media element may use an extensionless URL.
    return tag if tag in {"video", "audio"} and not mime and not path.endswith((".html", ".htm", ".php", ".aspx")) else ""


def _sm_media_embed(url: str) -> str:
    u = urllib.parse.urlsplit(url)
    if u.hostname in {"www.youtube.com", "www.youtube-nocookie.com", "youtube.com"} and re.fullmatch(r"/embed/[A-Za-z0-9_-]{11}", u.path):
        return url
    if u.hostname == "player.vimeo.com" and re.fullmatch(r"/video/[0-9]{1,20}", u.path):
        return url
    return ""


def _sm_media_extract(document: str, page_url: str, *, is_feed: bool = False) -> List[Dict[str, str]]:
    """Only declarative publisher media metadata. Return candidates, not playback proof."""
    from html.parser import HTMLParser
    import xml.etree.ElementTree as ET
    rows = []
    seen = set()

    def add(raw, mime="", tag="", title=""):
        if len(rows) >= 12:
            return
        url = _sm_media_https(raw, page_url)
        if not url or url in seen:
            return
        kind = "embed" if tag == "embed" and _sm_media_embed(url) else ("" if tag == "embed" else _sm_media_kind(url, mime, tag))
        if not kind:
            return
        seen.add(url)
        rows.append({"url": url, "kind": kind, "title": str(title or "")[:160], "discovery": "publisher_metadata"})

    if is_feed:
        if re.search(r"<!\s*(DOCTYPE|ENTITY)", document, re.I):
            return []
        try:
            root = ET.fromstring(document)
            for item in [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] in {"item", "entry"}][:20]:
                title = next((e.text or "" for e in item if e.tag.rsplit("}", 1)[-1] == "title"), "")
                for el in item.iter():
                    if el.tag.rsplit("}", 1)[-1] == "enclosure":
                        add(el.get("url", ""), el.get("type", ""), title=title)
                    elif el.tag.rsplit("}", 1)[-1] == "link" and el.get("rel") == "enclosure":
                        add(el.get("href", ""), el.get("type", ""), title=title)
                    elif el.tag == "{http://search.yahoo.com/mrss/}content":
                        add(el.get("url", ""), el.get("type", ""), title=title)
        except (ET.ParseError, ValueError):
            return []
    else:
        class Parser(HTMLParser):
            def __init__(self):
                super().__init__(convert_charrefs=True)
                self.media = ""
                self.og = []
                self.og_type = ""
                self.ld = False
                self.ld_parts = []
                self.ld_size = 0
                self.protected = False

            def handle_starttag(self, tag, attrs):
                a = dict(attrs)
                if tag in {"video", "audio"}:
                    self.media = tag
                    if a.get("src"):
                        add(a["src"], a.get("type") or "", tag)
                elif tag == "source" and self.media and a.get("src"):
                    add(a["src"], a.get("type") or "", self.media)
                elif tag == "iframe" and a.get("src"):
                    add(a["src"], tag="embed")
                elif tag == "meta":
                    prop = (a.get("property") or a.get("name") or "").lower()
                    value = a.get("content") or ""
                    if prop in {"og:video", "og:video:url", "og:video:secure_url", "og:audio", "og:audio:url", "og:audio:secure_url"}:
                        if len(self.og) < 12:
                            self.og.append(value)
                    elif prop in {"og:video:type", "og:audio:type"}:
                        self.og_type = value
                    elif prop == "isaccessibleforfree" and value.lower() == "false":
                        self.protected = True
                elif tag == "link" and a.get("rel") == "enclosure":
                    add(a.get("href") or "", a.get("type") or "")
                elif tag == "script" and (a.get("type") or "").lower() == "application/ld+json":
                    self.ld, self.ld_parts, self.ld_size = True, [], 0

            def handle_data(self, data):
                if self.ld and self.ld_size + len(data) <= 131072:
                    self.ld_parts.append(data)
                    self.ld_size += len(data)
                elif self.ld:
                    self.ld = False
                    self.ld_parts = []

            def handle_endtag(self, tag):
                if tag == self.media:
                    self.media = ""
                if tag == "script" and self.ld:
                    self.ld = False
                    try:
                        obj = json.loads("".join(self.ld_parts))
                        pending = [obj]
                        count = 0
                        while pending and count < 128:
                            item = pending.pop()
                            count += 1
                            if isinstance(item, list):
                                pending.extend(item[:32])
                            elif isinstance(item, dict):
                                typ = item.get("@type", "")
                                kinds = typ if isinstance(typ, list) else [typ]
                                if item.get("isAccessibleForFree") is False or str(item.get("isAccessibleForFree", "")).lower() == "false":
                                    self.protected = True
                                    continue
                                if any(t in {"VideoObject", "AudioObject"} for t in kinds if isinstance(t, str)):
                                    name = item.get("name", "")
                                    add(item.get("contentUrl", ""), item.get("encodingFormat", ""), "video" if "VideoObject" in kinds else "audio", name)
                                    add(item.get("embedUrl", ""), tag="embed", title=name)
                                pending.extend(v for v in list(item.values())[:32] if isinstance(v, (dict, list)))
                    except (ValueError, TypeError, RecursionError):
                        pass
        p = Parser()
        try:
            p.feed(document)
            p.close()
        except (ValueError, TypeError, RecursionError):
            return []
        if p.protected:
            return []
        for raw in p.og:
            if p.og_type.lower().startswith("text/html"):
                add(raw, tag="embed")
            else:
                add(raw, p.og_type)
    # Direct playable media first, then explicit publisher embeds, then images.
    return sorted(rows, key=lambda row: {"video": 0, "hls": 0, "audio": 0, "embed": 1, "image": 2}[row["kind"]])[:8]


# C05H-Q: IPTV-org master directory. This is metadata, not a media proxy.
_SM_IPTV_MASTER = "https://iptv-org.github.io/iptv/index.m3u"
_SM_IPTV_MAX_BYTES = 16 * 1024 * 1024
_SM_IPTV_MAX_CHANNELS = 30000


def _sm_parse_iptv_playlist(document: str) -> Dict[str, Any]:
    """Parse extended M3U only. Never execute playlist directives or fetch channel URLs."""
    if not isinstance(document, str) or len(document) > _SM_IPTV_MAX_BYTES:
        return {"status": "playlist_size_limit", "channels": []}
    lines = document.lstrip("\ufeff").splitlines()
    if not lines or not re.match(r"^#EXTM3U(?:\s|$)", lines[0].strip()):
        return {"status": "invalid_playlist", "channels": []}
    rows, seen = [], set()
    pending = None
    skipped = 0
    truncated = False
    def clean(value, limit):
        return re.sub(r"[\x00-\x1f\x7f]", " ", str(value or "")).strip()[:limit]
    for raw in lines[1:]:
        line = raw.strip()
        if line.startswith("#EXT-X-"):
            # An HLS manifest is not a channel directory.
            return {"status": "not_channel_directory", "channels": []}
        if line.startswith("#EXTINF:"):
            pending = None
            if len(line) > 8192:
                skipped += 1
                continue
            # A comma inside a quoted attribute is not the title separator.
            match = re.match(r'^#EXTINF:([^,\"]*(?:"[^"\r\n]*"[^,\"]*)*),(.*)$', line)
            if not match:
                skipped += 1
                continue
            attrs = dict(re.findall(r'([\w-]+)="([^"\r\n]*)"', match.group(1)))
            name = clean(match.group(2), 180) or clean(attrs.get("tvg-name"), 180)
            if name:
                pending = {"name": name, "group": clean(attrs.get("group-title"), 160) or "Uncategorized",
                           "tvg_id": clean(attrs.get("tvg-id"), 180)}
            continue
        if not line or line.startswith("#"):
            # Header overrides, cookies, DRM and VLC options are not consumed.
            if pending and line.upper().startswith(("#EXTVLCOPT", "#KODIPROP", "#EXTHTTP")):
                pending = None
                skipped += 1
            continue
        if pending is None:
            continue
        url = _sm_media_https(line)
        row, pending = pending, None
        if not url or url in seen:
            skipped += 1
            continue
        kind = _sm_media_kind(url)
        path = urllib.parse.urlsplit(url).path.lower()
        if kind in {"image"} or path.endswith((".m3u", ".html", ".htm", ".xml", ".json")):
            skipped += 1
            continue
        if len(rows) >= _SM_IPTV_MAX_CHANNELS:
            truncated = True
            break
        # Unknown stream formats are attempted as HLS, not represented as verified.
        row.update(url=url, kind=kind if kind in {"hls", "video", "audio"} else "hls")
        rows.append(row)
        seen.add(url)
    return {"status": "loaded" if rows else "no_eligible_channels", "channels": rows,
            "skipped": skipped, "truncated": truncated}


# C05H-W: bounded caption intake and related-video discovery.  No memory writes.
def parse_study_captions(text: str, *, strict: bool = False) -> list:
    """Parse timestamped SRT/WebVTT cues as untrusted observations, not facts."""
    from html import unescape
    if not isinstance(text, str) or not text or len(text.encode("utf-8")) > 65536 or "\x00" in text:
        raise ValueError("caption_size_or_encoding")
    pattern = re.compile(r"(?m)^\s*((?:\d{1,3}:)?\d{2}:\d{2}[.,]\d{3})[ \t]+-->[ \t]+((?:\d{1,3}:)?\d{2}:\d{2}[.,]\d{3})(?:[ \t]+[^\n]*)?$")
    def seconds(value):
        parts = value.replace(",", ".").split(":")
        if int(parts[-2]) >= 60 or float(parts[-1]) >= 60:
            raise ValueError("invalid_caption_time")
        return round(sum(float(part) * 60 ** i for i, part in enumerate(reversed(parts))), 3)
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for block in re.split(r"\n[ \t]*\n", text):
        match = pattern.search(block)
        header = block.lstrip()
        if header.startswith(("NOTE", "STYLE", "REGION")) or (not match and header.startswith("WEBVTT")) or not header:
            continue
        if not match:
            if strict:
                raise ValueError("invalid_caption_block")
            continue
        if strict and block.count("-->") != 1:
            raise ValueError("invalid_caption_block")
        start, end = seconds(match[1]), seconds(match[2])
        if not 0 <= start < end <= 86400:
            raise ValueError("invalid_caption_interval")
        content = " ".join(unescape(re.sub(r"<[^>]{0,256}>", "", block[match.end():])).split())
        if strict and (not content or len(content) > 500):
            raise ValueError("empty_or_oversize_caption_cue")
        if content:
            if len(cues) >= 1000:
                raise ValueError("caption_cue_limit")
            cues.append({"start_s": start, "end_s": end, "text": content[:500]})
    if not cues:
        raise ValueError("no_timestamped_cues")
    return cues


def media_study_observation(cue: dict, category: str) -> dict:
    """Bounded lexical indexing of untrusted observations; no model or network calls.

    The keywords support review/search, not semantic truth or automatic promotion.
    """
    import sys
    text = str(cue.get("text") or "")[:500]
    terms = re.findall(r"[^\W\d_]{3,32}", text.casefold(), re.UNICODE)
    stop = {"the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were", "will", "you", "your", "not", "into", "can", "but", "they", "their"}
    counts = {}
    for term in terms:
        if term not in stop:
            counts[term] = counts.get(term, 0) + 1
    result = {"start_s": cue.get("start_s"), "end_s": cue.get("end_s"),
              "excerpt": text, "keywords": sorted(counts, key=lambda x: (-counts[x], x))[:8],
              "status": "unverified_observation", "temporal": "time_sensitive" if category == "news" else "undetermined",
              "verification": {"status": "unverified"}, "promotion_authority": False,
              "source_authenticity_verified":False,"learning_quarantined":True}
    # Use the existing deterministic pre-token owner, never an inference or action lane.
    try:
        from SarahMemoryPreTokenAnalyzer import analyze_educational_observation
        result["semantic"] = analyze_educational_observation(text)
    except Exception:
        result["semantic"] = {"ok": False, "status": "semantic_owner_unavailable", "execution_authority": False}
    # Observe an already-loaded Compare owner only; never initialize it from the worker.
    compare = getattr(sys.modules.get("SarahMemoryCompare"), "compare_media_exact_equation", None)
    if callable(compare):
        try:
            result["verification"] = compare(text)
        except Exception:
            pass
    return result


def related_video_candidates(document: str, topic: str) -> list:
    """Search result links are candidates; no authenticity/playback/fact claim."""
    if not isinstance(document, str) or len(document) > 1048576:
        return []
    terms = set(re.findall(r"[a-z0-9]{2,}", topic.lower())) - {"what","which","who","how","when","where","the","is","are","of","a","an","in","for","to","me","tell","about","much","price","current","today","does","did","please","stock"}
    if not terms:
        return []
    rows = []
    for anchor in BeautifulSoup(document, "html.parser").select("a.result__a")[:40]:
        href = str(anchor.get("href") or "")
        try:
            u = urllib.parse.urlsplit(urllib.parse.urljoin("https://duckduckgo.com/", href))
            if u.hostname in {"duckduckgo.com", "html.duckduckgo.com"} and u.path.rstrip("/") == "/l":
                href = urllib.parse.parse_qs(u.query).get("uddg", [""])[0]
            url = _sm_media_https(href)
            if not url:
                continue
            u = urllib.parse.urlsplit(url)
            if u.hostname in {"www.youtube.com", "youtube.com", "m.youtube.com"} and u.path == "/watch":
                ids = urllib.parse.parse_qs(u.query).get("v", [])
                ident = ids[0] if len(ids) == 1 else ""
            elif u.hostname == "youtu.be":
                ident = u.path.strip("/")
            else:
                continue
            title = " ".join(anchor.get_text(" ", strip=True).split())[:180]
            title_terms = set(re.findall(r"[a-z0-9]{2,}", title.lower()))
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", ident) or not terms.intersection(title_terms):
                continue
            if any(row["id"] == ident for row in rows):
                continue
            rows.append({"id": ident, "url": "https://www.youtube.com/watch?v="+ident, "title": title, "score": len(terms.intersection(title_terms))})
        except (ValueError, TypeError):
            continue
    return sorted(rows, key=lambda row: -row["score"])[:5]


async def discover_related_videos(topic: str) -> list:
    if not _external_research_allowed("web") or not bool(getattr(config, "DUCKDUCKGO_RESEARCH_ENABLED", False)):
        return []
    if not isinstance(topic, str) or not 1 <= len(topic) <= 240 or re.search(r"[\x00-\x1f\x7f]", topic):
        return []
    # Use the existing search transport, never scrape a YouTube player or guess a video id.
    query = "site:youtube.com/watch " + re.sub(r"[^\w .'-]", " ", topic) + " educational information"
    html = await WebResearch.fetch_html(DUCKDUCKGO_HTML + urllib.parse.quote_plus(query), timeout=HTTP_TIMEOUT_SHORT)
    if not html or WebResearch._is_ddg_blocked(html) or not _external_research_allowed("web"):
        return []
    return related_video_candidates(html, topic)


async def resolve_public_media_source(record: Dict[str, Any]) -> Dict[str, Any]:
    """Read one selected catalog record under the existing web gate. Bounded DNS,
    TLS, publisher metadata only. No stream bytes or third-party scripts executed.
    Caller must authenticate and resolve the record from the trusted catalog.
    """
    import ipaddress
    import socket
    if not _external_research_allowed("web"):
        return {"status": "policy_restricted", "candidates": []}
    if aiohttp is None:
        return {"status": "transport_unavailable", "candidates": []}
    fmt = str(record.get("Feed format") or "").strip().lower()
    page = _sm_media_https(record.get("Web page") or "")
    feed = _sm_media_https(record.get("Feed URL") or "")
    iptv = fmt == "m3u" and feed == _SM_IPTV_MASTER and page == _SM_IPTV_MASTER
    if fmt == "m3u" and not iptv:
        return {"status": "playlist_source_denied", "candidates": []}
    iptv_channel = fmt == "m3u_channel"
    direct = feed if iptv_channel or fmt in {"jpeg", "gif", "png", "webp", "mp4", "mp3", "hls", "m3u8"} else ""
    if iptv_channel and (not direct or record.get("kind") not in {"video", "audio", "hls"}):
        return {"status": "invalid_channel", "candidates": []}
    # Non-media structured feeds are research data, not player content.
    if fmt and not iptv and not iptv_channel and fmt not in {"rss", "atom", "jpeg", "gif", "png", "webp", "mp4", "mp3", "hls", "m3u8"}:
        return {"status": "data_source_not_media", "candidates": []}

    class PublicResolver(aiohttp.abc.AbstractResolver):
        async def resolve(self, host, port=443, family=socket.AF_UNSPEC):
            infos = await asyncio.get_running_loop().getaddrinfo(host, port, family=family, type=socket.SOCK_STREAM)
            results = []
            for fam, _, proto, _, sockaddr in infos:
                ip = ipaddress.ip_address(sockaddr[0])
                if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local:
                    raise OSError("non_public_address")
                results.append({"hostname": host, "host": str(ip), "port": port, "family": fam, "proto": proto, "flags": socket.AI_NUMERICHOST})
            if not results:
                raise OSError("no_public_address")
            return results
        async def close(self):
            pass

    resolver = PublicResolver()

    async def run():
        if direct:
            kind = record["kind"] if iptv_channel else _sm_media_kind(direct)
            rows = [{"url": direct, "kind": kind, "title": str(record.get("Source") or "")[:160], "discovery": "catalog_direct"}] if kind else []
            source_url = direct
        else:
            rows = []
            source_url = feed if (iptv or fmt in {"rss", "atom"}) and feed else page
            if not source_url:
                return {"status": "no_source_url", "candidates": []}
            cooling, _ = _sm_web_cooldown(source_url)
            if cooling:
                return {"status": "provider_cooldown", "candidates": []}
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=resolver, use_dns_cache=False, limit=2), timeout=aiohttp.ClientTimeout(total=20 if iptv else 7), trust_env=False, cookie_jar=aiohttp.DummyCookieJar(), auto_decompress=False, headers={"User-Agent": _SM_WEB_USER_AGENT, "Accept-Encoding": "identity", "Accept": "application/vnd.apple.mpegurl, audio/x-mpegurl, text/plain, application/octet-stream" if iptv else "text/html, application/rss+xml, application/atom+xml, application/xml;q=0.8, text/xml;q=0.8"}) as session:
                # No redirects: avoid changing the publisher or following access/login gates.
                async with session.get(source_url, allow_redirects=False) as response:
                    if response.status != 200:
                        _sm_web_record_health(source_url, "http_error", response.status, response.headers.get("Retry-After"))
                        _sm_record_web_transport(source_url, "media_http_error", response.status)
                        return {"status": "publisher_http_" + str(response.status), "candidates": []}
                    if response.headers.get("Content-Encoding", "identity").lower() not in {"", "identity"}:
                        return {"status": "unsupported_encoding", "candidates": []}
                    content_type = response.headers.get("Content-Type", "").lower().split(";", 1)[0]
                    if iptv and content_type not in {"text/plain", "application/vnd.apple.mpegurl", "application/x-mpegurl", "application/mpegurl", "audio/mpegurl", "audio/x-mpegurl", "application/octet-stream"}:
                        return {"status": "not_playlist_metadata", "channels": []}
                    if not iptv and content_type not in {"text/html", "application/xhtml+xml", "application/rss+xml", "application/atom+xml", "application/xml", "text/xml"}:
                        return {"status": "not_publisher_metadata", "candidates": []}
                    raw = bytearray()
                    async for chunk in response.content.iter_chunked(16384):
                        if not _external_research_allowed("web"):
                            return {"status": "policy_revoked", "candidates": []}
                        if len(raw) + len(chunk) > (_SM_IPTV_MAX_BYTES if iptv else 1048576):
                            return {"status": "metadata_size_limit", "candidates": []}
                        raw.extend(chunk)
                    if iptv:
                        result = _sm_parse_iptv_playlist(raw.decode("utf-8-sig", errors="replace"))
                        _sm_record_web_transport(source_url, "playlist_received", response.status)
                        if not _external_research_allowed("web"):
                            return {"status": "policy_revoked", "channels": []}
                        return {**result, "source_url": source_url}
                    rows = _sm_media_extract(raw.decode("utf-8", errors="replace"), source_url, is_feed=fmt in {"rss", "atom"})
                    _sm_record_web_transport(source_url, "html_received", response.status)
        # Check public DNS for each advertised destination. Never GET the media here.
        async def validate(row):
            try:
                await asyncio.wait_for(resolver.resolve(urllib.parse.urlsplit(row["url"]).hostname), timeout=2)
                return row
            except Exception:
                return None
        if not _external_research_allowed("web"):
            return {"status": "policy_revoked", "candidates": []}
        verified = [row for row in await asyncio.gather(*(validate(r) for r in rows[:8])) if row]
        if not _external_research_allowed("web"):
            return {"status": "policy_revoked", "candidates": []}
        return {"status": "discovered" if verified else "no_advertised_media", "source_url": source_url, "candidates": verified}

    try:
        return await asyncio.wait_for(run(), timeout=25 if iptv else 10)
    except asyncio.TimeoutError:
        return {"status": "discovery_timeout", "candidates": []}
    except Exception:
        return {"status": "discovery_unavailable", "candidates": []}
    finally:
        await resolver.close()


class WebResearch:
    """
    Web-based research engine with multiple source support.
    
    Supports:
    - Wikipedia (structured API)
    - DuckDuckGo (HTML parsing with anti-CAPTCHA)
    - Free Dictionary (word definitions)
    - OpenLibrary (books and authors)
    - StackOverflow (programming questions)
    - Reddit (community discussions)
    - WikiHow (how-to guides)
    - Quora (Q&A community)
    - Internet Archive (historical content)
    """
    
    @staticmethod
    async def fetch_json(url: str, params: Optional[Dict] = None, timeout: int = HTTP_TIMEOUT_MEDIUM) -> Optional[Dict]:
        """Fetch bounded JSON from an existing configured provider URL."""
        if not _external_research_allowed("web"):
            _sm_record_web_transport(url, "policy_restricted")
            return None
        if aiohttp is None:
            _sm_record_web_transport(url, "aiohttp_unavailable")
            return None
        cooling, last_status = _sm_web_cooldown(url)
        if cooling:
            _sm_record_web_transport(url, "provider_cooldown", last_status)
            return None
        try:
            async with aiohttp.ClientSession(headers={"User-Agent": _SM_WEB_USER_AGENT, "Accept": "application/json"}) as session:
                async with session.get(url, params=params, timeout=timeout, allow_redirects=False) as response:
                    if response.status != 200:
                        _sm_web_record_health(url, "http_error", response.status, response.headers.get("Retry-After"))
                        _sm_record_web_transport(url, "http_error", response.status)
                        return None
                    # StreamReader.read(n) may return only the first available chunk.
                    # Read through EOF, but never buffer more than the existing limit.
                    raw = bytearray()
                    async for chunk in response.content.iter_chunked(16384):
                        if len(raw) + len(chunk) > 262144:
                            _sm_record_web_transport(url, "body_limit", response.status)
                            return None
                        raw.extend(chunk)
                    parsed = json.loads(raw.decode("utf-8"))
                    if not _external_research_allowed("web"):
                        _sm_record_web_transport(url, "policy_revoked", response.status)
                        return None
                    _sm_record_web_transport(url, "json_received" if isinstance(parsed, dict) else "unexpected_json", response.status)
                    return parsed if isinstance(parsed, dict) else None
        except asyncio.TimeoutError:
            _sm_web_record_health(url, "timeout")
            _sm_record_web_transport(url, "timeout")
        except (ValueError, UnicodeError):
            _sm_record_web_transport(url, "invalid_json")
        except Exception:
            _sm_record_web_transport(url, "transport_error")
        return None

    @staticmethod
    async def fetch_html(url: str, timeout: int = HTTP_TIMEOUT_MEDIUM) -> Optional[str]:
        """Fetch bounded HTML using the existing configured web providers."""
        if not _external_research_allowed("web"):
            _sm_record_web_transport(url, "policy_restricted")
            return None
        if aiohttp is None:
            _sm_record_web_transport(url, "aiohttp_unavailable")
            return None
        cooling, last_status = _sm_web_cooldown(url)
        if cooling:
            _sm_record_web_transport(url, "provider_cooldown", last_status)
            return None
        try:
            async with aiohttp.ClientSession(headers={"User-Agent": _SM_WEB_USER_AGENT}) as session:
                from SarahMemorySMLProtocol import _SM_CATALOG_NEWS
                catalog_feed = any(url == item[1] for item in _SM_CATALOG_NEWS.values())
                async with session.get(url, timeout=timeout, allow_redirects=not (catalog_feed or url.startswith("https://feeds.bbci.co.uk/news/") or url == "https://www.usa.gov/presidents" or url.startswith("https://www.govinfo.gov/bulkdata/BILLSTATUS/"))) as response:
                    if response.status != 200:
                        _sm_web_record_health(url, "http_error", response.status, response.headers.get("Retry-After"))
                        _sm_record_web_transport(url, "http_error", response.status)
                        return None
                    raw = bytearray()
                    async for chunk in response.content.iter_chunked(16384):
                        if len(raw) + len(chunk) > 1048576:
                            _sm_record_web_transport(url, "body_limit", response.status)
                            return None
                        raw.extend(chunk)
                    if not _external_research_allowed("web"):
                        _sm_record_web_transport(url, "policy_revoked", response.status)
                        return None
                    text = raw.decode(response.charset or "utf-8", errors="replace")
                    _sm_record_web_transport(url, "html_received", response.status)
                    return text
        except asyncio.TimeoutError:
            _sm_web_record_health(url, "timeout")
            _sm_record_web_transport(url, "timeout")
        except Exception:
            _sm_record_web_transport(url, "transport_error")
        return None

    @staticmethod
    def preprocess_query(query: str) -> str:
        """Preprocess query for web search optimization."""
        original = str(query or "").strip()
        query = re.sub(r"^(?:what (?:is|are)|who (?:is|are|was|were)|tell me about|give me information on|explain|define|describe|how does|why does|when did|where is|which is)\s+", "", original, flags=re.I).rstrip("?.!").strip()
        # Remove an indefinite article introduced by a definition question,
        # not by a direct title/search query. Canonical names remain untouched.
        if re.match(r"^what\s+is\s+an?\s+", original, flags=re.I):
            query = re.sub(r"^an?\s+", "", query, count=1, flags=re.I)
        return query or original

    
    @staticmethod
    async def _fetch_current_weather(query: str) -> Optional[ResearchResult]:
        """Fetch real observations/nowcast via public Open-Meteo data services.

        Never use IP-derived location: the user must specify a place. The two
        read-only HTTPS requests run only inside the existing WEB research gate.
        Missing, ambiguous, or malformed provider data is NOT fabricated.
        """
        if not re.search(r"\b(weather|temperature|conditions|forecast|rain|precipitation)\b", query, re.I):
            return None
        match = re.search(
            r"\b(?:in|for|at)\s+([A-Za-z][A-Za-z .,'-]{1,95}?)\s*(?:[?!;.]|\s+and\b|$)",
            query,
            re.I,
        )
        if not match:
            return None
        place = re.sub(r"\s+(?:today|tonight|now|right now|currently)$", "", match.group(1).strip(" ,. "), flags=re.I)
        if not place:
            return None
        parts = [part.strip() for part in place.split(",") if part.strip()]
        city = parts[0] if parts else ""
        if not city or len(city) < 2:
            return None
        # Match every supplied geographic qualifier against provider identity.
        # Never assume a country or guess between same-named locations.
        qualifiers = [part.casefold() for part in parts[1:]]
        # Try the literal city first; a failed unpunctuated multiword lookup
        # can be a city plus region. Only accept exact provider-qualified names.
        async def resolve(name, regions):
            geo = await WebResearch.fetch_json(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": name, "count": 100, "language": "en", "format": "json"},
                timeout=HTTP_TIMEOUT_SHORT,
            )
            if not isinstance(geo, dict):
                return None  # transport error, not evidence of a missing place
            places = geo.get("results", [])
            if not isinstance(places, list):
                return None
            return [x for x in places if isinstance(x, dict)
                    and str(x.get("name") or "").strip().casefold() == name.casefold()
                    and all(q in {str(x.get(field) or "").strip().casefold()
                                  for field in ("admin1", "admin2", "admin3", "admin4", "country", "country_code")}
                            for q in regions)]
        candidates = await resolve(city, qualifiers)
        if candidates == [] and not qualifiers:
            words = city.split()
            # At most two alternative lookups, with explicit region matching.
            matches = []
            for tail in range(1, min(2, len(words)-1)+1):
                if not _external_research_allowed("web"):
                    return None
                found = await resolve(" ".join(words[:-tail]), [" ".join(words[-tail:]).casefold()])
                if found is None:
                    return None
                matches.extend(found)
            candidates = matches
        if not candidates:
            return None
        # Do not silently select between several different candidate locations.
        if len({(x.get("latitude"), x.get("longitude")) for x in candidates}) > 1:
            return None
        candidate = candidates[0]
        try:
            latitude = float(candidate["latitude"])
            longitude = float(candidate["longitude"])
        except (KeyError, ValueError, TypeError):
            return None
        # Reject non-finite or out-of-range provider coordinates before an
        # external forecast request. Never forward NaN/Infinity to the API.
        if not (math.isfinite(latitude) and math.isfinite(longitude)
                and -90 <= latitude <= 90 and -180 <= longitude <= 180):
            return None
        source_url = "https://api.open-meteo.com/v1/forecast"
        weather = await WebResearch.fetch_json(
            source_url,
            params={
                "latitude": latitude, "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "hourly": "precipitation_probability",
                "forecast_days": 2,
                "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "GMT",
            },
            timeout=HTTP_TIMEOUT_SHORT,
        )
        units = weather.get("current_units") if isinstance(weather, dict) else None
        if not isinstance(units, dict) or units.get("temperature_2m") != "°F":
            return None
        reading = weather.get("current") if isinstance(weather, dict) else None
        if not isinstance(reading, dict):
            return None
        observed_at = reading.get("time")
        value = reading.get("temperature_2m")
        if (not isinstance(observed_at, str) or isinstance(value, bool)
                or not isinstance(value, (float, int)) or not math.isfinite(value)):
            return None
        try:
            # Explicit UTC request avoids a Windows IANA timezone database dependency.
            provider_timezone = str(weather.get("timezone") or "")
            if weather.get("utc_offset_seconds") != 0 or provider_timezone not in {"GMT", "UTC", "Etc/GMT", "Etc/UTC"}:
                return None
            observed_local = datetime.fromisoformat(observed_at)
            if observed_local.tzinfo is None:
                observed_local = observed_local.replace(tzinfo=timezone.utc)
            elif observed_local.utcoffset() != timedelta(0):
                return None
            observed_utc = observed_local.astimezone(timezone.utc)
            age_seconds = (datetime.now(timezone.utc) - observed_utc).total_seconds()
            if not (-60 <= age_seconds <= 7200):
                logger.warning("[WEB WEATHER] Provider current reading outside freshness window")
                return None
        except (ValueError, TypeError, KeyError):
            logger.warning("[WEB WEATHER] Provider timestamp or timezone invalid")
            return None
        conditions = {
            0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
            45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
            61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow",
            73: "snow", 75: "heavy snow", 80: "light rain showers", 81: "rain showers",
            82: "heavy rain showers", 95: "thunderstorm", 96: "thunderstorm with hail",
            99: "severe thunderstorm with hail",
        }
        code = reading.get("weather_code")
        description = conditions.get(code, f"weather code {code}" if code is not None else "conditions unavailable")
        location = ", ".join(str(part) for part in (candidate.get("name"), candidate.get("admin1"), candidate.get("country")) if part)
        text = f"{location}: {value}°F, {description}. Observed/model time: {observed_at} ({weather.get('timezone') or 'local time'})."
        extra = []
        for field, label, unit in (("apparent_temperature", "Feels like", "°F"),
                                   ("relative_humidity_2m", "Humidity", "%"),
                                   ("wind_speed_10m", "Wind", "mph")):
            v = reading.get(field)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and units.get(field) == unit:
                extra.append(f"{label}: {v}{unit}")
        if extra:
            text += " " + "; ".join(extra) + "."
        # Optional forecast, never a substitute for the fresh current reading.
        # Use only the provider's next future hourly slot, with validated units,
        # matching array positions, and the location's published timezone.
        next_hour_probability = None
        next_hour_at = None
        hourly = weather.get("hourly") if isinstance(weather, dict) else None
        hourly_units = weather.get("hourly_units") or {}
        if isinstance(hourly, dict) and isinstance(hourly_units, dict) and hourly_units.get("precipitation_probability") == "%":
            times = hourly.get("time")
            probabilities = hourly.get("precipitation_probability")
            if isinstance(times, list) and isinstance(probabilities, list):
                now_utc = datetime.now(timezone.utc)
                candidates = []
                for forecast_time, probability in zip(times, probabilities):
                    if (not isinstance(forecast_time, str)
                            or isinstance(probability, bool)
                            or not isinstance(probability, (int, float))
                            or not math.isfinite(probability)
                            or not (0 <= probability <= 100)):
                        continue
                    try:
                        local_at = datetime.fromisoformat(forecast_time)
                        if local_at.tzinfo is None:
                            local_at = local_at.replace(tzinfo=timezone.utc)
                        if local_at.utcoffset() != timedelta(0):
                            continue
                        forecast_utc = local_at.astimezone(timezone.utc)
                    except (ValueError, TypeError, KeyError):
                        continue
                    if now_utc < forecast_utc <= now_utc + timedelta(minutes=90):
                        candidates.append((forecast_utc, forecast_time, probability))
                if candidates:
                    _, next_hour_at, next_hour_probability = min(candidates, key=lambda row: row[0])
                    text += (f" Next hourly precipitation probability: "
                             f"{next_hour_probability}% at {next_hour_at} "
                             f"({provider_timezone}).")
        text += " Source: Open-Meteo (https://open-meteo.com/); model-derived current conditions, not an on-site observation."
        return ResearchResult(
            source=ResearchSource.WEB_WEATHER,
            content=text,
            confidence=0.86,
            query=query,
            intent="weather_current",
            metadata={"source_family": "weather_api", "provider": "open_meteo",
                      "live_data_kind": "weather_current", "value": value, "unit": "degF",
                      "source_url": source_url, "geocoding_url": "https://geocoding-api.open-meteo.com/v1/search",
                      "observed_at": observed_at, "observed_at_utc": observed_utc.isoformat(),
                      "age_minutes_at_retrieval": round(age_seconds / 60, 1),
                      "retrieved_at": datetime.now(timezone.utc).isoformat(),
                      "latitude": latitude, "longitude": longitude,
                      "observation_type": "model_derived_current_conditions",
                      "location": location, "method": "web_weather_live",
                      "next_hour_precipitation_probability": next_hour_probability,
                      "next_hour_forecast_at": next_hour_at},
        )

    @staticmethod
    async def _fetch_bitcoin_quote(query: str) -> Optional[ResearchResult]:
        """On-demand last trade; one fixed public read-only endpoint, never a trade."""
        low = str(query or "").lower()
        if (re.search(r"\b(?:eur|euro|gbp|pound|cad|aud|jpy|yen|eth|ethereum|sol|solana|xrp|compare|predict|forecast|tomorrow|trend|history|high|low|change|buy|sell|and|versus)\b", low)
                or re.search(r"\b(?:in|to|against)\s+(?!usd\b|us dollars?\b|dollars?\b)[a-z]+", low)):
            return None
        url = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
        data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
        if not isinstance(data, dict):
            return None
        try:
            if not isinstance(data.get("price"), str) or not isinstance(data.get("time"), str):
                return None
            price = float(data["price"])
            at = datetime.fromisoformat(data["time"].replace("Z", "+00:00"))
            if at.tzinfo is None or not math.isfinite(price) or price <= 0:
                return None
            at = at.astimezone(timezone.utc)
            if not -60 <= (datetime.now(timezone.utc) - at).total_seconds() <= 120:
                return None
        except (ValueError, TypeError, OverflowError):
            return None
        return ResearchResult(source=ResearchSource.WEB_MARKET,
            content=f"Bitcoin (BTC-USD): ${price:,.2f} USD, last trade on Coinbase Exchange at {at.isoformat()}. This is an exchange-specific snapshot, not a guaranteed execution price or global average. Source: {url}",
            confidence=0.86, query=query, intent="market_quote",
            metadata={"source_family": "market_data_api", "provider": "coinbase_exchange", "source_url": url,
                      "live_data_kind": "crypto_quote", "instrument": "BTC-USD", "value": price, "unit": "USD",
                      "observed_at_utc": at.isoformat(), "observed_at": at.isoformat(),
                      "retrieved_at": datetime.now(timezone.utc).isoformat(), "method": "web_market_live"})

    @staticmethod
    async def _fetch_fx_reference(query: str) -> Optional[ResearchResult]:
        """Latest daily ECB reference rate, not an intraday quote."""
        from SarahMemorySMLProtocol import sml_fx_request, sml_fx_reference_valid, sml_render_fx_reference
        pair = sml_fx_request(query)
        if pair is None or not _external_research_allowed("web"):
            return None
        base, quote, amount = pair
        url = f"https://api.frankfurter.dev/v2/providers/ecb/rate/{base.lower()}/{quote.lower()}"
        data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
        if not isinstance(data, dict) or data.get("base") != base or data.get("quote") != quote:
            return None
        day, rate = data.get("date"), data.get("rate")
        now = datetime.now(timezone.utc)
        meta = {"source_family": "market_data_api", "provider": "frankfurter_ecb", "source_url": url,
                "live_data_kind": "fx_reference", "base": base, "quote": quote, "amount": amount,
                "value": rate, "unit": quote, "reference_date": day, "observed_at_utc": day,
                "observed_at": day, "retrieved_at": now.isoformat(), "method": "web_market_reference",
                "observation_type": "daily_reference_rate"}
        if not sml_fx_reference_valid(meta, query, now=now) or not _external_research_allowed("web"):
            return None
        return ResearchResult(source=ResearchSource.WEB_MARKET,
                              content=sml_render_fx_reference(base, quote, amount, rate, day, url),
                              confidence=0.86, query=query, intent="fx_reference", metadata=meta)

    @staticmethod
    def _parse_live_news_xml(xml_text: str, *, now: datetime, provider: str = "bbc_news") -> List[Dict[str, Any]]:
        """Bounded RSS 2.0 and Atom headline extraction; no entity resolution."""
        import xml.etree.ElementTree as ET
        from email.utils import parsedate_to_datetime
        from SarahMemorySMLProtocol import sml_live_news_rows_valid
        if not isinstance(xml_text, str) or not xml_text or len(xml_text) > 1048576 or re.search(r"<!\s*(?:DOCTYPE|ENTITY)", xml_text, re.I):
            return []
        try:
            root = ET.fromstring(xml_text)
        except (ET.ParseError, ValueError):
            return []
        rows = []
        channel = root.find("channel") if root.tag == "rss" else None
        ns = {"a": "http://www.w3.org/2005/Atom"}
        atom = root.tag == "{http://www.w3.org/2005/Atom}feed"
        entries = channel.findall("item") if channel is not None else root.findall("a:entry", ns) if atom else []
        for node in entries[:64]:
            if atom:
                title = node.findtext("a:title", default="", namespaces=ns)
                pub = node.findtext("a:published", default="", namespaces=ns)
                link = next((x.get("href", "") for x in node.findall("a:link", ns) if x.get("rel", "alternate") == "alternate"), "")
            else:
                title, pub, link = node.findtext("title", ""), node.findtext("pubDate", ""), node.findtext("link", "")
            try:
                at = datetime.fromisoformat(pub.replace("Z", "+00:00")) if atom else parsedate_to_datetime(pub)
                if at.tzinfo is None:
                    continue
                row = {"title": " ".join(title.split()), "url": link.strip(), "published_at": at.astimezone(timezone.utc).isoformat(timespec="seconds")}
            except (ValueError, TypeError, OverflowError):
                continue
            if sml_live_news_rows_valid([row], now=now, provider=provider):
                rows.append(row)
        out = []
        for row in sorted(rows, key=lambda x: x["published_at"], reverse=True):
            if len(out) >= 5:
                break
            if sml_live_news_rows_valid(out + [row], now=now, provider=provider):
                out.append(row)
        return out

    @staticmethod
    async def _fetch_news_headlines(query: str) -> Optional[ResearchResult]:
        from SarahMemorySMLProtocol import sml_live_news_scope, sml_catalog_news_specs, sml_render_live_news_rows
        scope = sml_live_news_scope(query)
        specs = sml_catalog_news_specs(scope)
        if not specs or not _external_research_allowed("web"):
            return None
        # Try the existing primary source first. Bounded fallback: at most two
        # additional publishers, no catalog crawling or automatic background polling.
        for provider, label, url, _ in specs:
            if not _external_research_allowed("web"):
                return None
            xml = await WebResearch.fetch_html(url, timeout=min(HTTP_TIMEOUT_SHORT, 6))
            now = datetime.now(timezone.utc)
            rows = WebResearch._parse_live_news_xml(xml, now=now, provider=provider)
            if not _external_research_allowed("web"):
                return None
            if not rows:
                continue
            newest = max(r["published_at"] for r in rows)
            return ResearchResult(source=ResearchSource.WEB_RSS, content=sml_render_live_news_rows(scope, rows, provider=provider),
                                  confidence=0.82, query=query, intent="news_headlines", metadata={
                                      "source_family": "rss_feed", "provider": provider, "source_url": url,
                                      "scope": scope, "headlines": rows, "live_data_kind": "news_headlines",
                                      "observed_at": newest, "observed_at_utc": newest, "retrieved_at": now.isoformat(),
                                      "method": "web_rss_live", "observation_type": "publisher_reported_headlines"})
        return None

    @staticmethod
    async def _fetch_field_papers(query: str) -> Optional[ResearchResult]:
        """Read two public indexes through the existing bounded WEB transport."""
        from SarahMemorySMLProtocol import (
            _FIELD_PMC, _FIELD_CROSSREF, sml_field_paper_request,
            sml_field_index_rows, sml_field_register_rows, sml_field_index_report,
        )
        terms = sml_field_paper_request(query)
        if not terms or not _external_research_allowed("web"):
            return None
        raw = await WebResearch.fetch_json(_FIELD_PMC, params={"query": terms, "format": "json",
                                          "pageSize": 6, "resultType": "core"}, timeout=11)
        index = sml_field_index_rows(query, raw)
        if not index or not _external_research_allowed("web"):
            return None
        # Only validated public article identifiers, never the chat or its data.
        filters = ",".join("doi:"+row["doi"] for row in index)
        register = await WebResearch.fetch_json(_FIELD_CROSSREF, params={"filter": filters,
                            "select": "DOI,title,issued,type", "rows": 3}, timeout=9)
        if not _external_research_allowed("web"):
            return None
        now = datetime.now(timezone.utc)
        metadata = {"topic": query.split()[-1].lower(), "provider": "europepmc_crossref",
                    "source_url": _FIELD_PMC, "registry_url": _FIELD_CROSSREF, "source_family": "web_research",
                    "live_data_kind": "field_papers", "retrieved_at": now.isoformat(timespec="seconds"),
                    "index_rows": index, "registry_rows": sml_field_register_rows(register),
                    "physical_verification": False, "do_not_learn": True, "execution_authority": False}
        content = sml_field_index_report(query, metadata, now)
        if not content or not _external_research_allowed("web"):
            return None
        return ResearchResult(source=ResearchSource.WEB_SCHOLARLY, query=query, intent="field_papers",
                              content=content, confidence=.8, metadata=metadata)



    @staticmethod
    async def _fetch_congress_bill(query: str) -> Optional[ResearchResult]:
        from SarahMemorySMLProtocol import sml_congress_bill_request, sml_congress_bill_url, sml_congress_bill_record, sml_render_congress_bill
        key = sml_congress_bill_request(query)
        if key is None or not _external_research_allowed("web"):
            return None
        url = sml_congress_bill_url(key)
        xml = await WebResearch.fetch_html(url, timeout=HTTP_TIMEOUT_SHORT)
        now = datetime.now(timezone.utc)
        row = sml_congress_bill_record(xml, key, now=now)
        if not row or not _external_research_allowed("web"):
            return None
        checked = now.isoformat(timespec="seconds")
        return ResearchResult(source=ResearchSource.WEB_GOVERNMENT,
                              content=sml_render_congress_bill(row, url, checked), confidence=0.90,
                              query=query, intent="congress_bill", metadata={"source_family": "web_research",
                                  "provider": "govinfo", "source_url": url, "bill_record": row,
                                  "live_data_kind": "congress_bill", "retrieved_at": checked,
                                  "method": "govinfo_bill_status_xml", "observation_type": "official_legislative_record"})

    @staticmethod
    async def _fetch_us_president(query: str) -> Optional[ResearchResult]:
        """Read the official source; do not infer a name from unrelated search hits."""
        from SarahMemorySMLProtocol import sml_us_president_request, sml_parse_us_president_statement, sml_render_us_president
        requested = sml_us_president_request(query)
        if requested is None or not _external_research_allowed("web"):
            return None
        url = "https://www.usa.gov/presidents"
        html = await WebResearch.fetch_html(url, timeout=HTTP_TIMEOUT_SHORT)
        if not isinstance(html, str) or not html or len(html) > 1048576 or not _external_research_allowed("web"):
            return None
        from bs4 import BeautifulSoup
        main = BeautifulSoup(html, "html.parser").find("main")
        if main is None:
            return None
        statements = []
        # The official page places the complete assertion in a link. Restrict
        # extraction to a single statement rather than incidental page prose.
        for element in main.find_all("a", limit=250):
            text = " ".join(element.get_text(" ", strip=True).split())
            claim = sml_parse_us_president_statement(text)
            if claim:
                statements.append((claim, text))
        if len(statements) != 1:
            return None
        (ordinal, name), statement = statements[0]
        if requested not in (0, ordinal) or not _external_research_allowed("web"):
            return None
        checked = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return ResearchResult(source=ResearchSource.WEB_GOVERNMENT,
                              content=sml_render_us_president(ordinal, name, checked),
                              confidence=0.90, query=query, intent="us_president", metadata={
                                  "source_family": "web_research", "provider": "usagov", "source_url": url,
                                  "live_data_kind": "us_president", "ordinal": ordinal, "officeholder": name,
                                  "official_statement": statement, "retrieved_at": checked,
                                  "method": "official_current_role_statement", "observation_type": "official_page_assertion"})

    @staticmethod
    async def fetch_sources(query: str, *, raw_only: bool = False) -> Optional[ResearchResult]:
        """
        Fetch information from multiple web sources concurrently.
        
        Args:
            query: User query
            
        Returns:
            ResearchResult with synthesized information
        """
        start_time = time.time()
        # Enforce policy even for callers that bypass parallel_research.
        # This method is a retrieval capability, not an authorization grant.
        if not _external_research_allowed("web"):
            logger.info("[WEB RESEARCH] Retrieval denied by active WEB policy")
            return None

        # Typed live data never falls back to unrelated encyclopedia/model text.
        kind = _live_data_kind(query)
        if kind:
            try:
                live = (await WebResearch._fetch_field_papers(query) if kind == "field_papers" else
                        await WebResearch._fetch_current_weather(query) if kind == "weather_current" else
                        await WebResearch._fetch_bitcoin_quote(query) if kind == "crypto_quote" else
                        await WebResearch._fetch_news_headlines(query) if kind == "news_headlines" else
                        await WebResearch._fetch_fx_reference(query) if kind == "fx_reference" else
                        await WebResearch._fetch_us_president(query) if kind == "us_president" else
                        await WebResearch._fetch_congress_bill(query) if kind == "congress_bill" else None)
                if live is not None and _external_research_allowed("web"):
                    live.latency_ms = int((time.time() - start_time) * 1000)
                    return live
            except Exception as exc:
                logger.warning("[LIVE DATA] Retrieval failed: %s", type(exc).__name__)
            return None

        # Cache reads must honor the active WEB gate and source lane. Use the
        # locked TTL/freshness helper rather than accessing the shared cache
        # dictionary directly; never return local/API evidence as WEB evidence.
        cached_result = None if raw_only else get_cached_result(query)
        if cached_result:
            cached_source = (cached_result.source.value
                             if isinstance(cached_result.source, ResearchSource)
                             else str(cached_result.source))
            if cached_source.startswith("web_") and _external_research_allowed("web"):
                return cached_result
        
        clean_query = WebResearch.preprocess_query(query)
        logger.info(f"[WEB RESEARCH] Preprocessed Query: '{clean_query}'")
        
        # Collect raw data from multiple sources
        raw = {}
        tasks = []
        
        # Wikipedia
        if config.WIKIPEDIA_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_wikipedia(clean_query))
        
        # DuckDuckGo
        if config.DUCKDUCKGO_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_duckduckgo(clean_query))
        
        # Free Dictionary
        if config.FREE_DICTIONARY_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_dictionary(clean_query))
        
        # OpenLibrary
        if config.OPENLIBRARY_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_openlibrary(clean_query))
        
        # StackOverflow
        if config.STACKOVERFLOW_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_stackoverflow(clean_query))
        
        # Reddit
        if config.REDDIT_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_reddit(clean_query))
        
        # WikiHow
        if config.WIKIHOW_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_wikihow(clean_query))
        
        # Quora
        if config.QUORA_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_quora(clean_query))
        
        # Internet Archive
        if config.INTERNET_ARCHIVE_RESEARCH_ENABLED:
            tasks.append(WebResearch._fetch_archive(clean_query))
        
        # Execute all tasks concurrently
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            # Do not process, synthesize, cache, or release revoked WEB evidence.
            if not _external_research_allowed("web"):
                return None

            # Process results
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.warning(f"[WEB] Task {i} failed: {result}")
                elif result:
                    source_name, content = result
                    if _web_source_for_name(source_name) is not ResearchSource.NONE and isinstance(content, str) and content.strip():
                        raw[source_name] = content
        
        if raw_only and raw:
            artifacts = []
            primary_source = ResearchSource.NONE
            for name, content in raw.items():
                if not isinstance(content, str) or len(content.strip()) < 30:
                    continue
                source = _web_source_for_name(name).value
                if not artifacts:
                    primary_source = ResearchSource(source)
                artifacts.append(_sml_evidence_artifact_from_research_dict({
                    "source": source, "data": content[:4096], "confidence": 0.70,
                    "metadata": {"source_family": "web_research", "raw_source_name": name, "method": "web_fetch"}}, query=query))
            if artifacts and _external_research_allowed("web"):
                # Compare evaluates every raw artifact; first text is only a
                # transport candidate and does not imply source selection.
                return ResearchResult(source=primary_source,
                    content=str(artifacts[0].get("content") or ""), confidence=0.70,
                    query=query, intent="research", latency_ms=int((time.time()-start_time)*1000),
                    metadata={"sources": list(raw.keys()), "source_family": "web_research", "raw_source_artifacts": artifacts, "method": "raw_web_acquisition"})
            return None

        # Synthesize response from collected data
        if raw:
            combined_raw_text = "\n\n".join([
                f"[{source}] {content}" for source, content in raw.items() if isinstance(content, str)
            ])
            
            synthesized_response = WebSemanticSynthesizer.synthesize_response(combined_raw_text, query)
            
            if synthesized_response and "still researching" not in synthesized_response.lower():
                latency_ms = int((time.time() - start_time) * 1000)
                
                raw_source_artifacts = []
                try:
                    for _src_name, _src_content in raw.items():
                        raw_source_artifacts.append(_sml_evidence_artifact_from_research_dict({
                            "source": _web_source_for_name(_src_name).value,
                            "data": _src_content,
                            "confidence": 0.72,
                            "metadata": {"source_family": "web_research", "raw_source_name": _src_name, "method": "web_fetch"}
                        }, query=query))
                except Exception:
                    raw_source_artifacts = []

                result = ResearchResult(
                    source=_web_source_for_name(next(iter(raw))),  # Actual first acquisition source
                    content=synthesized_response,
                    confidence=0.80,
                    query=query,
                    intent="research",
                    latency_ms=latency_ms,
                    metadata={"sources": list(raw.keys()), "raw_count": len(raw), "raw_source_artifacts": raw_source_artifacts, "source_family": "web_research"}
                )
                
                # Provider permission may change while evidence is assembled.
                if not _external_research_allowed("web"):
                    return None
                cache_result(query, result)

                return result
            
            # If synthesis failed, return first valid raw result
            for raw_name, val in raw.items():
                if val and isinstance(val, str):
                    latency_ms = int((time.time() - start_time) * 1000)
                    
                    if not _external_research_allowed("web"):
                        return None
                    result = ResearchResult(
                        source=_web_source_for_name(raw_name),
                        content=val,
                        confidence=0.70,
                        query=query,
                        intent="research",
                        latency_ms=latency_ms,
                        metadata={"sources": [raw_name], "source_family": "web_research",
                                  "raw_source_artifacts": [_sml_evidence_artifact_from_research_dict({
                                      "source": _web_source_for_name(raw_name).value, "data": val,
                                      "confidence": 0.70, "metadata": {"source_family": "web_research",
                                          "raw_source_name": raw_name, "method": "web_fetch"}}, query=query)]}
                    )
                    
                    if not _external_research_allowed("web"):
                        return None
                    return result

        logger.warning("[WEB] No web results found")
        return None
    
    @staticmethod
    async def _fetch_wikipedia(query: str) -> Optional[Tuple[str, str]]:
        """Resolve canonical titles with the existing Wikipedia source.

        Search snippets alone are not answers. Fetch the selected article's
        extract and let Compare inspect its relevance and source authority.
        """
        if not _external_research_allowed("web"):
            return None
        try:
            title = str(query or "").strip()[:300]
            if not title:
                return None
            # Capture this lookup's receipt independently of other concurrent
            # providers and of the outer trace's size cap. Do not retry a
            # provider denial through another endpoint on the same host.
            parent_rows = _sm_web_transport_attempts.get()
            lookup_rows = []
            trace_token = _sm_web_transport_attempts.set(lookup_rows)
            try:
                data = await WebResearch.fetch_json(WIKIPEDIA_API + urllib.parse.quote(title.replace(" ", "_"), safe=""), timeout=HTTP_TIMEOUT_SHORT)
            finally:
                _sm_web_transport_attempts.reset(trace_token)
                if isinstance(parent_rows, list):
                    parent_rows.extend(lookup_rows[:max(0, 16 - len(parent_rows))])
            if not _external_research_allowed("web"):
                return None
            if isinstance(data, dict) and data.get("type") != "disambiguation" and data.get("extract"):
                return ("Wikipedia", str(data["extract"])[:4096])
            if any(row.get("outcome") == "provider_cooldown" or row.get("http_status") in (401, 403, 429, 451) for row in lookup_rows):
                return None
            # Only a missing/noncanonical/disambiguated title merits another
            # lookup. Timeouts, oversized bodies and transport failures do not.
            if not (isinstance(data, dict) or any(row.get("http_status") in (301, 302, 303, 307, 308, 404) for row in lookup_rows)):
                return None
            # REST title lookups are case-sensitive and do not follow redirects.
            # A single official MediaWiki search recovers canonical titles.
            data = await WebResearch.fetch_json("https://en.wikipedia.org/w/api.php", params={
                "action": "query", "generator": "search", "gsrsearch": title,
                "gsrlimit": 3, "prop": "extracts|pageprops", "exintro": 1,
                "explaintext": 1, "exchars": 1200, "format": "json", "formatversion": 2,
            }, timeout=HTTP_TIMEOUT_SHORT)
            if not _external_research_allowed("web"):
                return None
            pages = (data.get("query") or {}).get("pages") or [] if isinstance(data, dict) else []
            for page in sorted((p for p in pages[:3] if isinstance(p, dict)), key=lambda p: p.get("index", 99)):
                if "disambiguation" in (page.get("pageprops") or {}):
                    continue
                extract = str(page.get("extract") or "").strip()
                if len(extract) >= 30:
                    return ("Wikipedia", extract[:4096])
        except Exception:
            pass
        return None

    @staticmethod
    async def _fetch_duckduckgo(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from DuckDuckGo HTML."""
        try:
            url = DUCKDUCKGO_HTML + urllib.parse.quote_plus(query, safe="")
            html_text = await WebResearch.fetch_html(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if html_text:
                # Check for CAPTCHA
                if WebResearch._is_ddg_blocked(html_text):
                    research_debug_logger.debug("[DUCKDUCKGO] CAPTCHA detected")
                    return None
                
                soup = BeautifulSoup(html_text, 'html.parser')
                snippet = soup.select_one('a.result__snippet')
                
                if snippet:
                    text = snippet.text.strip()
                    research_debug_logger.debug(f"[DUCKDUCKGO] Found: {text[:100]}")
                    return ("DuckDuckGo", text)
        except Exception as e:
            research_debug_logger.debug(f"[DUCKDUCKGO ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_dictionary(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from Free Dictionary."""
        try:
            url = FREE_DICTIONARY_API + urllib.parse.quote(query, safe="")
            html_text = await WebResearch.fetch_html(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if html_text:
                soup = BeautifulSoup(html_text, 'html.parser')
                definition = soup.select_one('div.definition')
                
                if definition:
                    text = definition.text.strip()
                    research_debug_logger.debug(f"[DICTIONARY] Found: {text[:100]}")
                    return ("FreeDictionary", text)
        except Exception as e:
            research_debug_logger.debug(f"[DICTIONARY ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_openlibrary(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from OpenLibrary API."""
        try:
            url = OPENLIBRARY_API + query
            data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if data and "docs" in data and data["docs"]:
                first_result = data["docs"][0]
                title = first_result.get("title", "")
                author = first_result.get("author_name", ["Unknown"])[0]
                year = first_result.get("first_publish_year", "Unknown")
                
                text = f"{title} by {author} (published {year})"
                research_debug_logger.debug(f"[OPENLIBRARY] Found: {text}")
                return ("OpenLibrary", text)
        except Exception as e:
            research_debug_logger.debug(f"[OPENLIBRARY ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_stackoverflow(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from StackOverflow API."""
        try:
            url = STACKOVERFLOW_API + query
            data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if data and "items" in data and data["items"]:
                first_result = data["items"][0]
                title = first_result.get("title", "")
                score = first_result.get("score", 0)
                
                text = f"{title} (Score: {score})"
                research_debug_logger.debug(f"[STACKOVERFLOW] Found: {text}")
                return ("StackOverflow", text)
        except Exception as e:
            research_debug_logger.debug(f"[STACKOVERFLOW ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_reddit(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from Reddit API."""
        try:
            url = REDDIT_API + query
            data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if data and "data" in data and "children" in data["data"] and data["data"]["children"]:
                first_post = data["data"]["children"][0]["data"]
                title = first_post.get("title", "")
                score = first_post.get("score", 0)
                
                text = f"{title} (Score: {score})"
                research_debug_logger.debug(f"[REDDIT] Found: {text}")
                return ("Reddit", text)
        except Exception as e:
            research_debug_logger.debug(f"[REDDIT ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_wikihow(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from WikiHow."""
        try:
            url = WIKIHOW_API + query
            data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if data and "query" in data and "search" in data["query"]:
                results = data["query"]["search"]
                if results:
                    title = results[0].get("title", "")
                    research_debug_logger.debug(f"[WIKIHOW] Found: {title}")
                    return ("WikiHow", title)
        except Exception as e:
            research_debug_logger.debug(f"[WIKIHOW ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_quora(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from Quora (basic scraping)."""
        try:
            url = QUORA_BASE + query.replace(" ", "+")
            html_text = await WebResearch.fetch_html(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if html_text:
                soup = BeautifulSoup(html_text, 'html.parser')
                # Note: Quora structure may change; this is a basic example
                question = soup.select_one('span.q-text')
                
                if question:
                    text = question.text.strip()
                    research_debug_logger.debug(f"[QUORA] Found: {text[:100]}")
                    return ("Quora", text)
        except Exception as e:
            research_debug_logger.debug(f"[QUORA ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    async def _fetch_archive(query: str) -> Optional[Tuple[str, str]]:
        """Fetch from Internet Archive."""
        try:
            url = INTERNET_ARCHIVE_API + query + "&output=json"
            data = await WebResearch.fetch_json(url, timeout=HTTP_TIMEOUT_SHORT)
            
            if data and "response" in data and "docs" in data["response"]:
                docs = data["response"]["docs"]
                if docs:
                    first_doc = docs[0]
                    title = first_doc.get("title", "")
                    research_debug_logger.debug(f"[ARCHIVE] Found: {title}")
                    return ("InternetArchive", title)
        except Exception as e:
            research_debug_logger.debug(f"[ARCHIVE ERROR] {str(e)}")
        
        return None
    
    @staticmethod
    def _is_ddg_blocked(text: str) -> bool:
        """Check if DuckDuckGo has blocked the request with CAPTCHA."""
        if not text:
            return False
        
        text_lower = text.lower()
        blocking_keywords = [
            'error-lite@duckduckgo.com',
            'select all squares containing a duck',
            'please complete the following challenge',
            'bots use duckduckgo too',
            'captcha',
            'human verification'
        ]
        
        return any(keyword in text_lower for keyword in blocking_keywords)


# ============================================================================

# -----------------------------------------------------------------------------
# Resolver-aware API call shim (keeps model names centralized in SarahMemoryGlobals.py)
# -----------------------------------------------------------------------------
def _send_to_api_with_resolver(query: str, *, provider: str, intent: str, tone: str = "neutral", complexity: str = "adult") -> Optional[Dict[str, Any]]:
    """Call SarahMemoryAPI.send_to_api with non-breaking resolver hints.
    - Adds meta.sm_model_resolve + meta.preferred_model_repo when possible.
    - Uses the inspected API signature; preserves lane and retention constraints.
    """
    meta2: Dict[str, Any] = {}
    try:
        rm_fn = getattr(config, "resolve_model", None)
        if callable(rm_fn):
            rm = rm_fn("reasoning", text=query, meta={}) or {}
            meta2.setdefault("sm_model_resolve", {})["reasoning"] = rm
            if isinstance(rm, dict) and rm.get("selected"):
                meta2["preferred_model_repo"] = rm.get("selected")
    except Exception:
        pass

    try:
        meta2.update(lane="api", do_not_persist=True, no_cache=True)
        return send_to_api(query, provider=provider, intent=intent, tone=tone,
                           complexity=complexity, meta=meta2, do_not_persist=True, no_cache=True)
    except Exception:
        # Do not retry a failed provider by stripping its lane/retention contract.
        return {"error": "provider_adapter_exception"}


def _r15_provider_attempt(provider: str, result: Any, elapsed_ms: int) -> Dict[str, Any]:
    """Sanitized adapter outcome. Never retain provider response/error bodies."""
    result = result if isinstance(result, dict) else {}
    error = str(result.get("error") or "")[:480]
    status = re.search(r"\bHTTP\s+(\d{3})\b", error, re.I)
    allowed_errors = {"network_restricted_for_request", "external_network_blocked_by_globals", "provider_disabled", "missing_credentials",
                      "provider_circuit_open", "provider_lane_mismatch", "unapproved_provider_endpoint", "no_eligible_provider",
                      "empty_or_filtered_response", "empty_response", "provider_adapter_exception"}
    reason = ("http_" + status.group(1)) if status else error if error in allowed_errors else "adapter_error" if error else "no_usable_data"
    observed = str(result.get("source") or "")
    returned = bool(not error and result.get("ok") is not False and isinstance(result.get("data"), str) and result["data"].strip() and observed == provider and not _looks_like_local_no_answer(result["data"]))
    if returned:
        reason = "cached_response" if result.get("cached") is True else "candidate_received"
    elif observed and observed != provider:
        reason = "provider_source_mismatch"
    model = str(result.get("model_used") or "")[:100]
    return {"provider": provider, "outcome": reason, "model": model if re.fullmatch(r"[A-Za-z0-9._:/-]{1,100}", model) else None,
            "duration_ms": max(0, elapsed_ms), "candidate_received": returned,
            "cached": result.get("cached") is True, "token_usage": None}


# API RESEARCH ENGINE
# ============================================================================

class APIResearch:
    """
    External API research engine with multi-provider support.
    
    Supports:
    - OpenAI (GPT-4, GPT-3.5)
    - Anthropic Claude
    - Mistral AI
    - Google Gemini
    - HuggingFace
    
    Features automatic fallback chain and provider selection.
    """
    
    @staticmethod
    def query(query: str, intent: str, *, attempts: Optional[List[Dict[str, Any]]] = None, budget_seconds=None) -> Optional[ResearchResult]:
        """
        Query external API providers with automatic fallback.
        
        Args:
            query: User query
            intent: Classified intent
            
        Returns:
            ResearchResult if successful, None otherwise
        """
        start_time = time.time()
        
        try:
            # Global kill switch check
            if not config.API_RESEARCH_ENABLED:
                logger.warning("[API] API Research globally disabled via config.API_RESEARCH_ENABLED")
                research_debug_logger.debug("[API BLOCKED] Global kill switch")
                return None
            
            # Determine provider priority order
            provider_priority = APIResearch._get_provider_priority()
            
            if not provider_priority:
                logger.warning("[API] No AI provider enabled in config")
                return None
            
            # The owner may end its wait before a provider's transport returns.
            # Never start another provider after that acquisition deadline.
            deadline = time.monotonic() + max(0.0, float(budget_seconds)) if budget_seconds is not None else None
            for provider in provider_priority:
                if (deadline is not None and time.monotonic() >= deadline) or not _external_research_allowed("api"):
                    return None
                try:
                    logger.info(f"[API] Attempting provider: {provider}")
                    
                    attempt_started = time.monotonic()
                    result = _send_to_api_with_resolver(
                        query,
                        provider=provider,
                        intent=intent,
                        tone="neutral",
                        complexity="adult"
                    )
                    
                    outcome = _r15_provider_attempt(provider, result, int((time.monotonic() - attempt_started) * 1000))
                    if attempts is not None and len(attempts) < 8:
                        attempts.append(outcome)
                    if not _external_research_allowed("api"):
                        return None
                    if outcome["candidate_received"]:
                        latency_ms = int((time.time() - start_time) * 1000)
                        
                        # Map provider to ResearchSource. Unknown providers remain
                        # normalized as api_<provider> strings and are converted into
                        # EvidenceArtifact objects by B09; they are not truth authority.
                        source_map = {
                            "openai": ResearchSource.API_OPENAI,
                            "meta": ResearchSource.API_META,
                            "claude": ResearchSource.API_CLAUDE,
                            "anthropic": ResearchSource.API_CLAUDE,
                            "mistral": ResearchSource.API_MISTRAL,
                            "gemini": ResearchSource.API_GEMINI,
                            "huggingface": ResearchSource.API_HUGGINGFACE,
                        }
                        
                        source = source_map.get(provider, f"api_{provider}")
                        
                        research_result = ResearchResult(
                            source=source,
                            content=result.get("data", ""),
                            confidence=0.85,
                            query=query,
                            intent=result.get("intent", intent),
                            latency_ms=latency_ms,
                            metadata={
                                "provider": provider,
                                "provider_attempts": list(attempts or [outcome]),
                                "model": result.get("model_used"),
                                "original_source": result.get("source", provider),
                                "source_family": "api_provider",
                                "authority_class": "candidate_reasoning",
                                "final_authority": False,
                            }
                        )
                        
                        logger.info(f"[API SUCCESS] Provider: {provider}, Latency: {latency_ms}ms")
                        return research_result
                    
                    else:
                        logger.warning(f"[API] Provider {provider} returned no data")
                
                except Exception as e:
                    logger.warning(f"[API ERROR] Provider {provider}: {e}")
                    research_debug_logger.debug(f"[API FAILURE] {provider}: {str(e)}")
                    continue
            
            logger.warning("[API] All providers failed")
            return None
        
        except Exception as e:
            logger.error(f"[API] Fatal error: {e}")
            research_debug_logger.error(f"[API FATAL] {str(e)}")
            return None
    
    @staticmethod
    def _get_provider_priority() -> List[str]:
        """Get enabled providers from the global provider registry, not a static five-provider list.

        B09 intentionally does not edit SarahMemoryAPI.py or SarahMemoryGlobals.py.
        It reads their provider configuration and normalizes aliases such as
        llama/meta.ai to the Meta provider lane before calling send_to_api().
        """
        enabled: List[str] = []

        def _add_provider(name: str) -> None:
            n = str(name or "").strip().lower()
            if n in ("llama", "llama_api", "meta_ai", "meta.ai"):
                n = "meta"
            if not n or n in {"local", "local_llm", "ollama"}:
                return
            if n not in enabled:
                enabled.append(n)

        try:
            # Prefer the orchestration module's own priority list because it is
            # the provider dispatcher that actually knows how to call providers.
            import SarahMemoryAPI as _SMAPI  # type: ignore
            for provider in getattr(_SMAPI, "PROVIDER_PRIORITY", []) or []:
                flag_map = getattr(config, "API_PROVIDER_FLAGS", {}) or {}
                key = str(provider or "").strip().lower()
                flag_value = flag_map.get(key, getattr(config, f"{key.upper()}_API", False))
                if flag_value:
                    _add_provider(key)
        except Exception:
            pass

        try:
            for provider, flag_value in (getattr(config, "API_PROVIDER_FLAGS", {}) or {}).items():
                if flag_value:
                    _add_provider(provider)
        except Exception:
            pass

        # Deterministic fallback order if the registry is unavailable.
        for provider in ("openai", "meta", "claude", "anthropic", "mistral", "gemini", "huggingface", "deepseek", "groq", "cohere", "ollama", "mesh"):
            try:
                attr = f"{provider.upper()}_API"
                if bool(getattr(config, attr, False)):
                    _add_provider(provider)
            except Exception:
                pass

        return enabled


# ============================================================================
# PARALLEL RESEARCH COORDINATOR
# ============================================================================

async def parallel_research(query: str, mode: str = "any") -> ResearchResult:
    """
    Execute parallel research across all available sources.
    
    This is the main entry point for research operations. It coordinates
    local, web, and API research in parallel and returns the best result.
    
    Args:
        query: User query
        
    Returns:
        ResearchResult with best available information
    """
    start_time = time.time()
    mode = str(mode or "any").strip().lower()
    if mode not in {"any", "local", "web", "api"}:
        mode = "any"
    cache_query = f"{mode}\x00{query}"
    live_kind = _live_data_kind(query)
    from dataclasses import replace as _replace_result
    def cached_observation(cached):
        metadata = dict(cached.metadata or {})
        metadata.pop("provider_attempts", None)
        metadata["research_cache_hit"] = True
        return _replace_result(cached, metadata=metadata)
    provider_attempts = []
    
    # Check cache first
    cached = None if live_kind else get_cached_result(cache_query)
    if cached:
        source = cached.source.value if isinstance(cached.source, ResearchSource) else str(cached.source)
        source_allowed = (
            (source.startswith("web_") and mode in {"any", "web"} and _external_research_allowed("web"))
            or (source.startswith("api_") and mode in {"any", "api"} and _external_research_allowed("api"))
            or (source.startswith("local_") and mode in {"any", "local"}
                and bool(getattr(config, "LOCAL_DATA_ENABLED", False)))
        )
        if source_allowed:
            logger.info(f"[RESEARCH] Cache hit for query: '{query}' in mode {mode}")
            return cached_observation(cached)
    
    # Check for duplicate active query. Never await while holding a
    # threading.Lock: doing so can deadlock the event loop when the owner
    # completes and tries to release its registration. Only the owner may
    # remove that registration; a duplicate is a non-owning observer.
    query_key = get_cache_key(cache_query)
    with active_queries_lock:
        owns_query_slot = query_key not in active_queries
        if owns_query_slot:
            active_queries.add(query_key)
    if not owns_query_slot:
        logger.info(f"[RESEARCH] Duplicate query in progress: '{query}'")
        # Preserve the existing bounded cache retry without holding the lock.
        await asyncio.sleep(0.5)
        cached = None if live_kind else get_cached_result(cache_query)
        if cached:
            source = cached.source.value if isinstance(cached.source, ResearchSource) else str(cached.source)
            if ((source.startswith("web_") and mode in {"any", "web"} and _external_research_allowed("web"))
                    or (source.startswith("api_") and mode in {"any", "api"} and _external_research_allowed("api"))
                    or (source.startswith("local_") and mode in {"any", "local"}
                        and bool(getattr(config, "LOCAL_DATA_ENABLED", False)))):
                return cached_observation(cached)
        # The original request still owns the single-flight slot. A cache
        # miss must not dispatch another external provider request. Return a
        # bounded, non-cacheable pending result; the caller may retry.
        return ResearchResult(
            source=ResearchSource.NONE,
            content="An identical research request is in progress; retry shortly.",
            confidence=0.0,
            query=query,
            intent="pending",
            latency_ms=int((time.time() - start_time) * 1000),
            metadata={"method": "duplicate_query_in_progress"},
        )
    
    try:
        # Classify intent
        intent = classify_intent(query)
        research_debug_logger.debug(f"[PARALLEL START] Query: '{query}', Intent: {intent}")
        
        if live_kind:
            # Same single-flight slot and transport permissions as ordinary Research.
            live = await WebResearch.fetch_sources(query) if mode in {"any", "web"} and _external_research_allowed("web") else None
            if isinstance(live, ResearchResult) and _external_research_allowed("web"):
                court = _sml_evidence_court_for_results(query, [live])
                if isinstance(court, dict) and court.get("ok") is True and _external_research_allowed("web"):
                    live.metadata["evidence_court"] = court
                    live.latency_ms = int((time.time() - start_time) * 1000)
                    metrics.record_success(live.source, live.latency_ms)
                    return _research_source_label(live, "web_live_data")
            return ResearchResult(source=ResearchSource.NONE, content="Current data could not be verified for this request under the available source permissions.", confidence=0.0, query=query, intent=live_kind, latency_ms=int((time.time()-start_time)*1000), metadata={"method": "live_data_unavailable", "live_data_kind": live_kind,
                    "reason": "stock_market_provider_not_installed" if live_kind in {"stock_close", "stock_quote"} and mode in {"any", "web"} and _external_research_allowed("web") else "no_verified_observation"})

        # Define parallel tasks
        async def local_task():
            """Local research task."""
            if mode in {"any", "local"} and config.LOCAL_DATA_ENABLED:
                return await asyncio.to_thread(LocalResearch.search, query, intent)
            return None
        
        async def web_task():
            """Web research task."""
            if mode in {"any", "web"} and _external_research_allowed("web"):
                try:
                    result = await WebResearch.fetch_sources(query)
                    # A request started while armed may finish after revocation.
                    return result if _external_research_allowed("web") else None
                except Exception as e:
                    logger.warning(f"[PARALLEL WEB ERROR] {e}")
            return None
        
        async def api_task():
            """API research task."""
            if mode in {"any", "api"} and _external_research_allowed("api"):
                result = await asyncio.to_thread(APIResearch.query, query, intent, attempts=provider_attempts)
                return result if _external_research_allowed("api") else None
            return None
        
        # Governed fallback: local evidence first for timeless queries; for
        # freshness-sensitive questions web evidence must precede local model
        # answers. Paid/model APIs run only after a web miss, never alongside it.
        fresh = bool(re.search(r"\b(current|currently|today|right now|latest|weather|forecast|temperature|news|headlines|stock price)\b", query.lower()))
        logger.info("[RESEARCH] Staged source acquisition (fresh=%s): %s", fresh, query)
        results = [None, None, None]
        if not fresh:
            try:
                results[0] = await local_task()
            except Exception as exc:
                results[0] = exc
        local_useful = isinstance(results[0], ResearchResult) and results[0].confidence > 0.0 and bool(results[0].content.strip())
        if fresh or not local_useful:
            try:
                results[1] = await web_task()
            except Exception as exc:
                results[1] = exc
            web_useful = isinstance(results[1], ResearchResult) and results[1].confidence > 0.0 and bool(results[1].content.strip())
            if not web_useful:
                try:
                    results[2] = await api_task()
                except Exception as exc:
                    results[2] = exc
        if fresh and not isinstance(results[1], ResearchResult) and not isinstance(results[2], ResearchResult):
            # Local evidence remains a candidate, never final live authority.
            try:
                results[0] = await local_task()
            except Exception as exc:
                results[0] = exc

        # Process results (filter None and exceptions)
        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                source_name = ["local", "web", "api"][i]
                logger.warning(f"[RESEARCH] {source_name} task failed: {result}")
            elif result and isinstance(result, ResearchResult):
                # Filter revoked external lanes before Evidence Court selection.
                if i == 1 and not _external_research_allowed("web"):
                    continue
                if i == 2 and not _external_research_allowed("api"):
                    continue
                valid_results.append(result)
        
        # Select best result through SML Evidence Court when available. This is
        # claim-specific authority selection, not simple confidence sorting.
        if valid_results:
            evidence_court = _sml_evidence_court_for_results(query, valid_results)
            if fresh and not isinstance(evidence_court, dict):
                return ResearchResult(
                    source=ResearchSource.NONE,
                    content="Current-source evidence could not be adjudicated because SML Evidence Court was unavailable.",
                    confidence=0.0,
                    query=query,
                    intent=intent,
                    latency_ms=int((time.time() - start_time) * 1000),
                    metadata={"method": "sml_evidence_court_unavailable", "provider_attempts": provider_attempts},
                )
            best_result = None
            if isinstance(evidence_court, dict):
                accepted = ((evidence_court.get("court_2") or {}) if isinstance(evidence_court.get("court_2"), dict) else {}).get("accepted_artifact")
                if isinstance(accepted, dict):
                    best_result = _research_result_for_accepted_artifact(valid_results, accepted)
                # Fresh/current claims must not fall back to model/API confidence
                # alone if Court 2 rejects all artifacts.
                vector = (((evidence_court.get("court_1") or {}) if isinstance(evidence_court.get("court_1"), dict) else {}).get("claim_vector") or {})
                if best_result is None and bool(vector.get("freshness_required")):
                    total_latency = int((time.time() - start_time) * 1000)
                    return ResearchResult(
                        source=ResearchSource.NONE,
                        content="Current-source evidence was required, but SML Evidence Court did not accept any returned artifact as final authority.",
                        confidence=0.0,
                        query=query,
                        intent=intent,
                        latency_ms=total_latency,
                        metadata={"evidence_court": evidence_court, "method": "b09_evidence_court_rejected_all", "provider_attempts": provider_attempts}
                    )
            if best_result is None:
                # Backward-compatible fallback for timeless/general queries.
                valid_results.sort(key=lambda r: r.confidence, reverse=True)
                best_result = valid_results[0]
            best_result = _research_source_label(best_result, "parallel_research")
            # Court selection is not an execution authorization. Revalidate
            # the selected external lane before recording or caching evidence.
            _selected_source = (best_result.source.value if hasattr(best_result.source, "value")
                                else str(best_result.source))
            _selected_lane = ("web" if _selected_source.startswith("web_") else
                              "api" if _selected_source.startswith("api_") else None)
            if _selected_lane and not _external_research_allowed(_selected_lane):
                logger.info("[RESEARCH] Selected %s evidence withheld after authorization revocation", _selected_lane)
                return ResearchResult(
                    source=ResearchSource.NONE,
                    content="External research authorization was revoked before evidence release.",
                    confidence=0.0,
                    query=query,
                    intent=intent,
                    latency_ms=int((time.time() - start_time) * 1000),
                    metadata={"method": "external_research_authorization_revoked", "provider_attempts": provider_attempts},
                )
            if isinstance(best_result.metadata, dict) and isinstance(evidence_court, dict):
                best_result.metadata.setdefault("evidence_court", evidence_court)
            
            if provider_attempts:
                best_result.metadata["provider_attempts"] = provider_attempts
            # Calculate total latency
            total_latency = int((time.time() - start_time) * 1000)
            best_result.latency_ms = total_latency
            
            # Record metrics
            metrics.record_success(best_result.source, total_latency)
            
            # Cache result
            cache_result(cache_query, best_result, ttl=300 if fresh else CACHE_TTL_SECONDS)
            
            _src_value = best_result.source.value if hasattr(best_result.source, "value") else str(best_result.source)
            logger.info(f"[RESEARCH SUCCESS] Source: {_src_value}, "
                       f"Confidence: {best_result.confidence:.2f}, "
                       f"Latency: {total_latency}ms")
            
            research_debug_logger.debug(f"[PARALLEL COMPLETE] Best source: {_src_value}")
            
            return best_result
        
        # No results found from any source
        metrics.record_failure()
        logger.warning(f"[RESEARCH FAILED] No results for query: '{query}'")
        
        return ResearchResult(
            source=ResearchSource.NONE,
            content="Sorry, I was unable to find any reliable information using all available sources.",
            confidence=0.0,
            query=query,
            intent=intent,
            latency_ms=int((time.time() - start_time) * 1000),
            metadata={"provider_attempts": provider_attempts}
        )
    
    finally:
        # A duplicate must not erase another request's active registration.
        if owns_query_slot:
            with active_queries_lock:
                active_queries.discard(query_key)


# ============================================================================
# PUBLIC API (BACKWARD COMPATIBILITY)
# ============================================================================

def get_local_research_data(query: str, intent: Optional[str] = None, *, allow_local_llm: bool = True) -> Dict[str, Any]:
    """Offline-safe local knowledge entry point.

    This function never calls WebResearch or external API providers. It is the
    correct fallback for /api/chat when the UI is in ANY mode but Globals has
    Web/API disabled or LOCAL_ONLY_MODE is active.
    """
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemoryResearch")
    except Exception:
        pass
    started = time.time()
    q = str(query or "").strip()
    if not q:
        return {
            "source": "local_none",
            "intent": intent or "unknown",
            "data": "",
            "snippet": "",
            "confidence": 0.0,
            "latency_ms": 0,
            "metadata": {"method": "local_only", "reason": "empty_query"},
        }

    try:
        resolved_intent = str(intent or classify_intent(q) or "question")
    except Exception:
        resolved_intent = str(intent or "question")

    try:
        if not bool(getattr(config, "LOCAL_DATA_ENABLED", True)):
            return {
                "source": "local_disabled",
                "intent": resolved_intent,
                "data": "Local data is disabled by LOCAL_DATA_ENABLED=False.",
                "snippet": "Local data is disabled by LOCAL_DATA_ENABLED=False.",
                "confidence": 0.0,
                "latency_ms": int((time.time() - started) * 1000),
                "metadata": {"method": "local_only", "local_data_enabled": False},
            }

        # The legacy LOCAL_LLM_API flag belongs to SarahMemoryGlobals and is not
        # safe to flip for one request in a multi-request server. When callers
        # disallow local LLM, avoid invoking a path that could invoke it.
        if allow_local_llm:
            result = LocalResearch.search(q, resolved_intent)
        else:
            # Search ordinary local evidence without changing process-global flags
            # or invoking _search_llm_ensemble in a concurrent server.
            result = None
            for method_name in ("_search_qa_cache", "_search_personality", "_search_sqlite_dataset_pool", "_search_vector_memory", "_search_datasets", "_search_websym"):
                method = getattr(LocalResearch, method_name, None)
                if callable(method):
                    result = method(q, resolved_intent)
                    if result:
                        break

        if result and isinstance(result, ResearchResult):
            result = _research_source_label(result, "local_only")
            out = result.to_dict()
            out.setdefault("latency_ms", int((time.time() - started) * 1000))
            out.setdefault("metadata", {})
            if isinstance(out.get("metadata"), dict):
                out["metadata"].setdefault("method", "local_only")
                out["metadata"]["web_allowed"] = False
                out["metadata"]["external_api_allowed"] = False
            return out

        return {
            "source": "local_none",
            "intent": resolved_intent,
            "data": "",
            "snippet": "",
            "confidence": 0.0,
            "latency_ms": int((time.time() - started) * 1000),
            "metadata": {"method": "local_only", "web_allowed": False, "external_api_allowed": False},
        }
    except Exception as e:
        logger.error(f"[LOCAL RESEARCH ERROR] {e}")
        return {
            "source": "local_error",
            "intent": resolved_intent,
            "data": "",
            "snippet": "",
            "confidence": 0.0,
            "latency_ms": int((time.time() - started) * 1000),
            "metadata": {"method": "local_only", "error": str(e)},
        }


def _r16_model_failure_code(error):
    """Categorize provider errors without exporting paths, prompts or secrets."""
    text = str(error or "").lower()
    if text in {"managed_recovery_not_safe", "managed_recovery_budget_or_busy", "managed_recovery_policy_changed", "managed_recovery_residency_unknown", "managed_recovery_budget_exhausted"}:
        return text
    for code, needles in (
        ("provider_disabled", ("provider_disabled", "ollama_disabled")),
        ("circuit_open", ("circuit_open",)),
        ("runtime_missing", ("missing torch", "missing transformers", "runtime not available", "gguf_runtime_not_installed", "llama_cpp", "llama-cpp", "no module named", "requests_unavailable")),
        ("model_path_denied", ("path_not_approved", "path blocked", "path not allowed", "path is not allowed", "not approved", "not_loopback", "outside approved")),
        ("model_missing", ("gguf_not_found", "not found", "no local model", "no model", "no repo selected", "not installed", "does not exist", "no such file")),
        ("out_of_memory", ("out of memory", "cuda error: out of memory", "allocation failed")),
        ("timeout", ("timeout", "timed out")),
        ("connection_failed", ("connection refused", "connection error", "failed to establish", "connection aborted")),
        ("empty_output", ("empty", "filtered response", "no usable")),
    ):
        if any(x in text for x in needles):
            return code
    return "provider_error" if text else "empty_output"


def _r16_local_model_budget():
    try:
        return max(1.0, min(60.0, float(os.getenv("SARAH_R16_LOCAL_MODEL_SECONDS", "45"))))
    except (TypeError, ValueError, OverflowError):
        return 45.0


def _r16_local_model_candidate(query, intent, *, local_evidence=None, budget_seconds=None, concise=False, conversation_history=None):
    """Use configured local generation providers only; no recursive DB lane.

    The public API retains legacy provider eligibility and circuit breakers.
    An explicitly configured managed local runtime is an additional bounded
    text-candidate adapter. Neuron/Compare retain release authority.
    """
    started = time.monotonic()
    attempts = []
    managed = None
    from SarahMemorySMLProtocol import sml_conversation_history, sml_conversation_prompt
    context_rows = sml_conversation_history(conversation_history, query)
    local_prompt = sml_conversation_prompt(query, context_rows)
    budget = _r16_local_model_budget()
    if budget_seconds is not None:
        try:
            budget = min(budget, float(budget_seconds))
        except (ValueError, TypeError, OverflowError):
            return None, [{"provider": "local", "reason": "invalid_model_budget"}]
        if not 0.5 <= budget <= 60.0:
            return None, [{"provider": "local", "reason": "model_budget_exhausted"}]
    deadline = started + budget
    # C05E: user-selected managed runtime is a candidate source, not a new release gate.
    # Legacy providers remain unchanged when the managed mode is disabled.
    try:
        from SarahMemoryLLM import managed_model_policy, managed_local_text_candidate
        if managed_model_policy().get("mode") != "legacy":
            managed = managed_local_text_candidate(query, intent=intent,
                budget_seconds=max(1.0, deadline - time.monotonic() - 0.5), local_evidence=local_evidence, conversation_history=context_rows,
                **({'concise': True} if concise is True else {}))
            attempts = [{"provider": managed.get("source","managed_local"), "reason": "output" if managed.get("ok") else managed.get("error", "unavailable"),
                         "duration_ms": round((time.monotonic() - started) * 1000, 1),
                         "stage": managed.get("failure_stage", ""), "fallback_safe": managed.get("fallback_safe") is True,
                         "model": managed.get("model_used") or managed.get("last_attempted_model"),
                         "selected_model": managed.get("selected_model")}]
            if concise is True and isinstance(managed.get("response_attempts"), list):
                # Explicit generation-limit telemetry only, never model content.
                for item in managed["response_attempts"][:3]:
                    if isinstance(item, dict):
                        attempts.append({"provider": "managed_local", **{k:item[k] for k in
                            ("model","reason","stage","duration_ms","output_tokens","output_limit","thinking_suppression_requested") if k in item}})
            if managed.get("ok") and _looks_like_local_no_answer(managed.get("answer", "")):
                attempts[0]["reason"] = "empty_or_unusable_candidate"
            if managed.get("ok") and not _looks_like_local_no_answer(managed.get("answer", "")):
                result = ResearchResult(source=ResearchSource.LOCAL_LLM_ENSEMBLE,
                    content=managed["answer"], confidence=0.66, query=query, intent=intent,
                    metadata={"method": "managed_sequential_generation", "provider": managed.get("source","managed_local"),
                              "comparison": managed.get("comparison"), "model_used": managed.get("model_used"), "model_attempts": attempts,
                              "model_passes": managed.get("passes", []), "verified": False,
                              "synthesis": managed.get("synthesis", False), "local_evidence_count": managed.get("evidence_count", 0),
                              "local_evidence_sha256": managed.get("evidence_sha256"), "execution_authority": False})
                return result, attempts
            # C05G recovery: a failed candidate is not the entire local lane.
            # Only use the existing folder provider after a safe managed handoff;
            # never implicitly choose an unpinned Ollama tag or race timed-out inference.
            if managed.get("fallback_safe") is not True:
                return None, attempts
            providers = ("local_llm",)
        else:
            providers = ("local_llm", "ollama")
    except ImportError:
        providers = ("local_llm", "ollama")
    except Exception:
        return None, [{"provider": "managed_local", "reason": "managed_runtime_error"}]
    for provider in providers:
        if time.monotonic() >= deadline:
            break
        began = time.monotonic()
        code = "provider_error"
        result = None
        try:
            # Never turn on a disabled Ollama provider; API rechecks its live
            # flag and loopback URL. The registry-backed local_llm eligibility
            # remains owned by the API, not by a duplicate directory scan.
            if provider == "ollama" and not bool(getattr(config, "OLLAMA_API", False)):
                code = "provider_disabled"
            else:
                def invoke():
                    return send_to_api(local_prompt, provider=provider, intent=intent or "question",
                        tone="neutral", complexity="adult", max_tokens=512 if context_rows else 384, temperature=0.3,
                        do_not_persist=True, no_cache=True,
                        meta={"lane": "local", "local_only": True, "do_not_persist": True, "no_cache": True})
                if managed is not None:
                    from SarahMemoryLLM import managed_local_folder_recovery
                    response = managed_local_folder_recovery(managed, invoke, deadline=deadline)
                else:
                    response = invoke()
                if isinstance(response, dict):
                    text = str(response.get("data") or response.get("reply") or "").strip()
                    if response.get("ok") is not False and not response.get("error") and text and not _looks_like_local_no_answer(text):
                        code = "output"
                        result = ResearchResult(source=ResearchSource.LOCAL_LLM_ENSEMBLE,
                            content=text, confidence=0.66, query=query, intent=intent,
                            metadata={"method": "local_llm_generation", "provider": provider,
                                      "model_used": response.get("model_used")})
                    else:
                        code = _r16_model_failure_code(response.get("error"))
                else:
                    code = "invalid_result"
        except Exception as exc:
            code = _r16_model_failure_code(str(exc))
        elapsed = round((time.monotonic() - began) * 1000, 1)
        attempts.append({"provider": provider, "reason": code, "duration_ms": elapsed})
        try:
            diag = __import__("sys").modules.get("SarahMemoryDiagnostics")
            record = getattr(diag, "record_cognitive_stage", None)
            if callable(record):
                record("model", "hit" if code == "output" else "unavailable" if code == "provider_disabled" else "miss", elapsed)
            detail = getattr(diag, "record_r16_model_attempt", None)
            if callable(detail):
                detail(provider, code, elapsed)
        except Exception:
            pass
        if result is not None:
            result.metadata["model_attempts"] = list(attempts)
            return result, attempts
    return None, attempts


def get_r15_answer_candidate(query: str, *, stage: str, intent: str = "question", local_evidence=None, budget_seconds=None, concise=False, conversation_history=None) -> Dict[str, Any]:
    """One bounded-source acquisition request; no cross-lane fallback or writes.

    Neuron owns the stage sequence and permission checks. Research rechecks
    its own global gates. Returned data is a candidate, never a release.
    """
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemoryResearch")
    except Exception:
        pass
    q = str(query or "").strip()
    if not q or len(q) > 2000:
        return {}
    try:
        from SarahMemoryLogicCalc import math_request_profile
        if math_request_profile(q).get("claimed"):
            return {"ok":False,"data":"","source":"logiccalc_owner_required","confidence":0.0,
                    "metadata":{"math_owner_required":True,"do_not_learn":True,"execution_authority":False}}
    except Exception:
        pass
    if stage in {"memory", "model", "dataset"}:
        if not bool(getattr(config, "LOCAL_DATA_ENABLED", False)) and stage != "model":
            return {}
        if stage == "model":
            result, attempts = _r16_local_model_candidate(q, intent, local_evidence=local_evidence, budget_seconds=budget_seconds, conversation_history=conversation_history,
                                                       **({'concise': True} if concise is True else {}))
            return result.to_dict() if result is not None else {"confidence": 0.0, "metadata": {"model_attempts": attempts}}
        method = {"memory": LocalResearch._search_qa_cache,
                  "dataset": LocalResearch._search_sqlite_dataset_pool}[stage]
        result = method(q, intent)
        return result.to_dict() if isinstance(result, ResearchResult) else {}
    if stage in {"web", "api"} and _external_research_allowed(stage):
        # Neuron already owns a bounded single-flight circuit and source order.
        # Do not run a second coordinator or perform unnecessary web synthesis.
        provider_attempts: List[Dict[str, Any]] = []
        web_attempts: List[Dict[str, Any]] = []
        if stage == "web":
            token = _sm_web_transport_attempts.set(web_attempts)
            try:
                candidate = asyncio.run(WebResearch.fetch_sources(q, raw_only=True))
            finally:
                _sm_web_transport_attempts.reset(token)
        else:
            candidate = APIResearch.query(q, intent, attempts=provider_attempts, budget_seconds=budget_seconds)
        if isinstance(candidate, ResearchResult) and _external_research_allowed(stage):
            result = candidate.to_dict()
            if str(result.get("source") or "").startswith(stage + "_"):
                if stage == "web":
                    result.setdefault("metadata", {})["web_attempts"] = web_attempts
                return result
        if stage == "web":
            return {"confidence": 0.0, "metadata": {"web_attempts": web_attempts}}
        if stage == "api":
            return {"confidence": 0.0, "metadata": {"provider_attempts": provider_attempts}}
    return {}


def get_research_data(query: str, *, mode: str = "any") -> Dict[str, Any]:
    """
    Main entry point for research operations (backward compatible).
    
    This function maintains backward compatibility with existing code
    while leveraging the new parallel research infrastructure.
    
    Args:
        query: User query
        
    Returns:
        Dictionary with research results in legacy format
    """
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemoryResearch")
    except Exception:
        pass
    try:
        from SarahMemoryLogicCalc import math_request_profile
        if math_request_profile(query).get("claimed"):
            return {"ok":False,"data":"","snippet":"","source":"logiccalc_owner_required","confidence":0.0,
                    "intent":"math","metadata":{"math_owner_required":True,"do_not_learn":True,
                                               "web_attempts":[],"external_api_allowed":False,"execution_authority":False}}
    except Exception:
        pass
    logger.info(f"[RESEARCH] Query: '{query}'")
    research_debug_logger.debug(f"[ENTRY POINT] get_research_data called with: {query}")
    
    try:
        # Run parallel research with the same transport observation used by Neuron.
        web_attempts = []
        token = _sm_web_transport_attempts.set(web_attempts)
        try:
            result = asyncio.run(parallel_research(query, mode=mode))
        finally:
            _sm_web_transport_attempts.reset(token)
        if isinstance(result.metadata, dict):
            result.metadata["web_attempts"] = web_attempts[:16]
        
        # Convert to legacy dictionary format
        out = result.to_dict()
        out.setdefault("metadata", {})
        if isinstance(out.get("metadata"), dict):
            out["metadata"]["requested_mode"] = str(mode or "any").strip().lower()
            out["metadata"]["web_allowed"] = _external_research_allowed("web")
            out["metadata"]["external_api_allowed"] = _external_research_allowed("api")
            out["metadata"]["local_only_policy"] = str(getattr(config, "LOCAL_ONLY_MODE", True)).strip().lower() not in {"false", "0", "no", "off"}
            out["metadata"]["safe_mode_policy"] = str(getattr(config, "SAFE_MODE", False)).strip().lower() in {"true", "1", "yes", "on"}
            out["metadata"]["force_offline_policy"] = str(os.getenv("SARAH_FORCE_OFFLINE", "")).strip().lower() in {"true", "1", "yes", "on"}
        # A duplicate is still owned by another in-flight local research call.
        # Pending is not a failed lookup: do not create an independent cloud
        # request that bypasses the single-flight provider dispatch boundary.
        if (str(out.get("intent") or "").strip().lower() == "pending"
                and isinstance(out.get("metadata"), dict)
                and out["metadata"].get("method") == "duplicate_query_in_progress"):
            return out
        online_policy = str(getattr(config, "LOCAL_ONLY_MODE", True)).strip().lower() in {"false", "0", "no", "off"}
        if not _live_data_kind(query) and str(mode or "any").strip().lower() == "any" and online_policy and _query_needs_cloud_research(query, out) and not _runtime_is_cloud():
            cloud = get_cloud_research_data(query)
            if bool(cloud.get("ok")) and str(cloud.get("data") or "").strip():
                return cloud
            try:
                out.setdefault("metadata", {})
                if isinstance(out.get("metadata"), dict):
                    out["metadata"]["cloud_bridge"] = {
                        "ok": bool(cloud.get("ok")),
                        "reason": cloud.get("reason") or cloud.get("error"),
                        "receipt": cloud.get("receipt"),
                    }
            except Exception:
                pass
        return out
    
    except Exception as e:
        logger.error(f"[RESEARCH ERROR] {e}")
        research_debug_logger.error(f"[FATAL ERROR] {str(e)}")
        metrics.record_failure()
        
        return {
            "source": "error",
            "intent": "unknown",
            "data": "",
            "snippet": "",
            "metadata": {"error": type(e).__name__, "completed": False},
            "confidence": 0.0
        }


# ============================================================================
# UTILITY FUNCTIONS (BACKWARD COMPATIBILITY)
# ============================================================================

def fetch_image_url(query: str) -> Optional[str]:
    """
    Fetch image URL from DuckDuckGo image search.
    
    Args:
        query: Image search query
        
    Returns:
        Image URL if found, None otherwise
    """
    if not _external_research_allowed("web"):
        logger.info("[WEB POLICY] fetch_image_url denied by active WEB policy")
        return None
    try:
        import urllib.request
        import urllib.parse
        
        q = urllib.parse.quote_plus(query)
        url = f"https://duckduckgo.com/?q={q}&iax=images&ia=images"
        
        req = urllib.request.Request(url, headers={"User-Agent": "SarahMemoryBot/8.0"})
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SHORT) as response:
            page = response.read().decode("utf-8", errors="ignore")
        # Revocation during a blocking response must prevent evidence release.
        if not _external_research_allowed("web"):
            logger.info("[WEB POLICY] fetch_image_url result discarded after WEB revocation")
            return None
        
        # Check for CAPTCHA
        if WebResearch._is_ddg_blocked(page):
            logger.warning("[IMAGE] DuckDuckGo CAPTCHA detected")
            return None
        
        # Extract image URL
        match = re.search(r'imgurl=([^&\s]+)', page)
        if match:
            image_url = urllib.parse.unquote(match.group(1))
            logger.info(f"[IMAGE] Found: {image_url[:100]}")
            return image_url
        
        return None
    
    except Exception as e:
        logger.warning(f"[IMAGE ERROR] {e}")
        return None


def fetch_web_snippets(query: str, max_len: int = 800) -> str:
    """
    Fetch web snippets from DuckDuckGo.
    
    Args:
        query: Search query
        max_len: Maximum snippet length
        
    Returns:
        Concatenated snippets
    """
    if not _external_research_allowed("web"):
        logger.info("[WEB POLICY] fetch_web_snippets denied by active WEB policy")
        return ""
    try:
        import urllib.request
        import urllib.parse
        
        q = urllib.parse.quote_plus(query)
        url = f"https://duckduckgo.com/html/?q={q}"
        
        req = urllib.request.Request(url, headers={"User-Agent": "SarahMemoryBot/8.0"})
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SHORT) as response:
            page = response.read().decode("utf-8", errors="ignore")
        # Revocation during a blocking response must prevent evidence release.
        if not _external_research_allowed("web"):
            logger.info("[WEB POLICY] fetch_web_snippets result discarded after WEB revocation")
            return ""
        
        # Check for CAPTCHA
        if WebResearch._is_ddg_blocked(page):
            return "[DDG_CAPTCHA]"
        
        # Extract text
        text = re.sub(r"<[^>]+>", " ", page)
        text = re.sub(r"\s+", " ", text).strip()
        
        if WebResearch._is_ddg_blocked(text):
            return "[DDG_CAPTCHA]"
        
        return text[:max_len] + ("..." if len(text) > max_len else "")
    
    except Exception as e:
        logger.warning(f"[SNIPPET ERROR] {e}")
        return ""


# ============================================================================
# DATABASE INTEGRATION
# ============================================================================

def _ensure_response_table(db_path: Optional[str] = None):
    """
    Ensure response table exists in database.
    
    This is called automatically on module import to ensure
    database schema is up to date.
    """
    try:
        if db_path is None:
            db_path = os.path.join(config.DATASETS_DIR, "system_logs.db")
        
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        conn = sqlite3.connect(db_path)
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
        
        logger.debug(f"[DB] Ensured table 'response' in {db_path}")
    
    except Exception as e:
        logger.warning(f"[DB] Failed to ensure 'response' table: {e}")


# ============================================================================
# PERFORMANCE MONITORING
# ============================================================================

def get_research_metrics() -> Dict[str, Any]:
    """Get current research performance metrics."""
    return metrics.get_stats()


def reset_research_metrics():
    """Reset performance metrics."""
    global metrics
    metrics = ResearchMetrics()
    logger.info("[METRICS] Reset performance metrics")


def log_research_stats():
    """Log current research statistics."""
    stats = metrics.get_stats()
    
    logger.info("=" * 60)
    logger.info("RESEARCH ENGINE STATISTICS")
    logger.info("=" * 60)
    logger.info(f"Total Queries:     {stats['total_queries']}")
    logger.info(f"Cache Hits:        {stats['cache_hits']} ({stats['cache_hit_rate']*100:.1f}%)")
    logger.info(f"Local Successes:   {stats['local_successes']}")
    logger.info(f"Web Successes:     {stats['web_successes']}")
    logger.info(f"API Successes:     {stats['api_successes']}")
    logger.info(f"Failures:          {stats['failures']}")
    logger.info(f"Success Rate:      {stats['success_rate']*100:.1f}%")
    logger.info(f"Avg Latency:       {stats['avg_latency_ms']:.0f}ms")
    logger.info(f"Uptime:            {stats['uptime_hours']:.2f} hours")
    logger.info("=" * 60)


# ============================================================================
# MODULE INITIALIZATION
# ============================================================================

# Ensure database tables exist
try:
    _ensure_response_table()
except Exception:
    pass

# Log initialization
logger.info("=" * 80)
logger.info("SarahMemory Research Engine v9.0.0 - World-Class Edition")
logger.info("=" * 80)
logger.info("Features Enabled:")
logger.info(f"  ✓ Local Database Research:  {config.LOCAL_DATA_ENABLED}")
logger.info(f"  ✓ Web Research:             {config.WEB_RESEARCH_ENABLED}")
logger.info(f"  ✓ API Research:             {config.API_RESEARCH_ENABLED}")
logger.info(f"  ✓ Wikipedia:                {config.WIKIPEDIA_RESEARCH_ENABLED}")
logger.info(f"  ✓ DuckDuckGo:               {config.DUCKDUCKGO_RESEARCH_ENABLED}")
logger.info(f"  ✓ Result Caching:           Enabled (TTL: {CACHE_TTL_SECONDS}s)")
logger.info(f"  ✓ Parallel Execution:       Enabled")
logger.info(f"  ✓ Research Path Logging:    {debug_log_path}")
logger.info("=" * 80)

# ============================================================================
# MODULE EXPORTS
# ============================================================================

__all__ = [
    # Main API
    'get_research_data',
    'get_local_research_data',
    'discover_cloud_node',
    'cloud_node_status',
    'get_cloud_research_data',
    'parallel_research',
    
    # Research Classes
    'LocalResearch',
    'WebResearch',
    'APIResearch',
    
    # Data Structures
    'ResearchResult',
    'ResearchSource',
    'ResearchMetrics',
    
    # Utility Functions
    'fetch_image_url',
    'fetch_web_snippets',
    
    # Cache Management
    'get_cached_result',
    'cache_result',
    'clear_cache',
    
    # Performance Monitoring
    'get_research_metrics',
    'reset_research_metrics',
    'log_research_stats',
    
    # Constants
    'STATIC_FACTS',
]

# =============================================================================
# __SM_EVOLUTION_HELPERS__
# Helper for SarahMemoryEvolution: turn an issues payload into a research query
# while remaining compatible with existing get_research_data().
# =============================================================================

from typing import Any, Dict, List

def research_patch_suggestions_from_payload(payload: Dict[str, Any], max_chars: int = 6000) -> str:
    """Generate a compact research query from an Evolution payload and call get_research_data()."""
    try:
        issues = payload.get("issues") or []
        lines: List[str] = []
        for it in issues[:10]:
            lines.append(f"- {it.get('issue_id')}: {it.get('summary','')}")
        query = (
            "Python monkey patch strategy for the following issues. "
            "Constraints: no core edits, headless-safe, no new deps.\n"
            + "\n".join(lines)
        )
        query = query[:max_chars]
        r = get_research_data(query)  # type: ignore
        if isinstance(r, dict):
            import json as _json
            return _json.dumps(r, indent=2)[:15000]
        return str(r)[:15000]
    except Exception as e:
        return f"Research helper failed: {type(e).__name__}: {e}"

# =============================================================================
# SARAH_REM_RESEARCH_LANE_V1
# Bounded idle-time research lane for REM Sleep. Summary-only; no bulk download.
# =============================================================================

def rem_research_dream_tick(snapshot: Optional[Dict[str, Any]] = None, max_queries: int = 2) -> Dict[str, Any]:
    """Bounded fixed public-topic knowledge acquisition; never submit private REM data.
    The REM controller runs this owner in a cancellable process. No direct API
    bypass, auto-learning, promotion or bulk download.
    """
    started = time.monotonic()
    count = max(0,min(3,int(max_queries or 0)))
    out={"ok":True,"lane":"research","queries_run":0,"results":[],"execution_authority":False,
         "writes":False,"training_started":False,"bloat_guard":{"summary_only":True,"no_bulk_download":True,"max_queries":count}}
    policy=(snapshot or {}).get("policy") or {}
    allow_web=(_external_research_allowed("web") and policy.get("NEOSKYMATRIX") is True
         and policy.get("SAFE_MODE") is False and policy.get("LOCAL_ONLY_MODE") is False
         and getattr(config,"COGNITIVE_ONLINE_ENABLED",False) is True)
    out["web_allowed"]=allow_web
    from SarahMemoryCompare import compare_retrieved_answer
    topics=("what is information retrieval precision and recall",
            "what is incremental indexing in information retrieval",
            "what is reproducibility in scientific research")
    for topic in topics[:count]:
        if time.monotonic()-started>15:break
        out["queries_run"]+=1
        local=LocalResearch._search_sqlite_dataset_pool(topic,"research",include_file_reviews=False) if getattr(config,"LOCAL_DATA_ENABLED",False) else None
        if local and local.content:
            out["results"].append({"query":topic,"source":local.source.value,
                "summary":str(local.content)[:900],"claim_state":"unverified_local_excerpt","verified":False})
            continue
        if not allow_web or not _external_research_allowed("web"):
            out["results"].append({"query":topic,"source":"none","summary":"No eligible local evidence; WEB policy unavailable or disabled.","verified":False})
            continue
        try:
            data=get_r15_answer_candidate(topic,stage="web",intent="research")
            verdict=compare_retrieved_answer(topic,data,intent="research")
            if verdict.get("accepted") is True and _external_research_allowed("web"):
                out["results"].append({"query":topic,"source":verdict.get("source"),"summary":str(verdict.get("reply") or "")[:900],
                    "claim_state":"documented_excerpt","verified":False})
            else:out["results"].append({"query":topic,"source":"none","summary":"Compare did not admit retrieved evidence.","verified":False})
        except Exception as exc:
            out["results"].append({"query":topic,"source":"research_error","summary":type(exc).__name__,"verified":False})
    out["status"]="completed"
    out["summary"]="Reviewed %d bounded public topics; no source promoted to verified knowledge."%out["queries_run"]
    out["duration_ms"]=round((time.monotonic()-started)*1000,1)
    return out

# ====================================================================
# END OF SarahMemoryResearch.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryResearch',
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
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryResearch.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return __import__("copy").deepcopy(SML_ORGAN_METADATA)


def sml_health():
    """Expose adapter presence without fabricating operational measurements."""
    return {
        "status": "UNKNOWN",
        "availability": None,
        "integrity": None,
        "performance": None,
        "reliability": None,
        "confidence": 0.0,
        "latency_ms": None,
        "stability": None,
        "compatibility": None,
        "notes": ["Adapter registered; live operational measurements not verified"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemoryResearch',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryResearch', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---
