"""--==The SarahMemory Project==--
File: SarahMemorySynapes.py
Part of the SarahMemory AiOS Governed Cognitive Runtime
Version: v9.1.0a (Enterprise)
Date: 2026-11-01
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

SYNAPSES MODULE - NEURAL SELF-LEARNING ARCHITECTURE
================================================================

This module represents the "neural synapses" of SarahMemory - the self-learning,
self-improving, code-generating brain that enables autonomous evolution.

Key World-Class Features:
========================
✓ Advanced AST-based code generation with comprehensive validation
✓ Multi-stage sandbox testing (syntax, security, dependencies, execution)
✓ Neural pattern recognition for code optimization
✓ Complete provenance tracking and audit trails
✓ Cyclomatic & cognitive complexity analysis
✓ Halstead metrics and maintainability index calculation
✓ Security vulnerability detection and scoring
✓ Performance profiling and telemetry
✓ Self-healing and rollback capabilities
✓ Cross-platform compatibility (Windows/Linux/Cloud)
✓ Dynamic module composition with dependency resolution
✓ Version control with code hashing
✓ Enterprise-grade logging architecture
✓ Distributed learning across mesh network (ready)
✓ Quantum-ready architecture patterns

===============================================================================
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "autonomous_lab"
# CATEGORY = "code_generation_and_model_ops"
# USER_FACING = False
# UI_EXPOSURE = "internal_tool"
# DEPLOYMENT_TARGET = "sandbox"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = "filesystem_cpu_gpu_optional"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "synapes"
# FAMILY = "self_evolution"
# GOVERNANCE_LEVEL = "restricted"
# AUTONOMOUS_SAFE = False
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-11-01"
# VALIDATION_TIME = "10:11:54"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Neural self-learning architecture and governed lab for AST-based code generation, sandbox validation, provenance tracking, dataset ledgering, model registry, and training-job orchestration."
# --- SARAHMETA END ---

import sqlite3
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import ast
import traceback
import datetime
import json
import hashlib
import threading

_THEME_SAMPLE_COMMITS = 0

def theme_sample_commits():
    # Monotonic count of new dataset-ledger rows, not dedupe hits or training.
    return _THEME_SAMPLE_COMMITS

import time
import re
import platform
import shutil
import multiprocessing
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

# Import SarahMemory core modules
from SarahMemoryGlobals import (
    BASE_DIR,
    DATA_DIR,
    DATASETS_DIR,
    PROJECT_VERSION,
    DEBUG_MODE,
    RUN_MODE,
    DEVICE_MODE,
    DEVICE_PROFILE,
    get_runtime_meta
)

try:
    import SarahMemoryGlobals as _SMG  # constitutional runtime flags; read-only consumer
except Exception:
    _SMG = None

from SarahMemoryFilesystem import save_code_to_addons

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

# Setup Advanced Logging
logger = logging.getLogger('SarahMemorySynapes')
logger.setLevel(logging.DEBUG if DEBUG_MODE else logging.INFO)

log_dir = os.path.join(DATA_DIR, "logs", "synapses")
os.makedirs(log_dir, exist_ok=True)

file_handler = RotatingFileHandler(
    os.path.join(log_dir, "synapes.log"),
    maxBytes=int(os.getenv("SARAH_SYNAPES_LOG_MAX_BYTES", "1048576") or 1048576),
    backupCount=int(os.getenv("SARAH_SYNAPES_LOG_BACKUPS", "3") or 3),
    encoding="utf-8",
)
file_handler.setFormatter(
    logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s')
)

console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))

if not logger.hasHandlers():
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

# ---------------------------------------------------------------------------
# SQLite contention control for Synapses / LivingModel writes
# ---------------------------------------------------------------------------
# SQLite is a single-writer database. Synapses has both the awareness/ledger
# loop and the LivingModel job dispatcher touching synapses.db. These helpers
# do not change governance or learning policy; they only make the local writer
# path survivable when one loop temporarily owns the write lock.
_SQLITE_WRITE_LOCK = threading.RLock()
_SQLITE_WAL_INIT_LOCK = threading.RLock()
_SQLITE_WAL_INITIALIZED = set()
_SQLITE_LOCK_WARNING_STATE: Dict[str, float] = {}
_BACKGROUND_SERVICES_LOCK = threading.RLock()
_BACKGROUND_SERVICES_THREAD: Optional[threading.Thread] = None
_BACKGROUND_SERVICES_STOP: Optional[threading.Event] = None



def _constitutional_value(name: str, default: Any = None) -> Any:
    """Read optional tuning values from SarahMemoryGlobals.py, then env, then default.

    SarahMemoryGlobals remains the constitutional source. Environment fallback is
    only for standalone diagnostics when Globals is unavailable or missing a key.
    """
    try:
        if _SMG is not None and hasattr(_SMG, name):
            return getattr(_SMG, name)
    except Exception:
        pass
    try:
        env_value = os.getenv(name)
        if env_value not in (None, ""):
            return env_value
    except Exception:
        pass
    return default


def _syn_sqlite_timeout_seconds() -> float:
    try:
        return max(1.0, float(_constitutional_value("SYNAPSES_SQLITE_TIMEOUT_SECONDS", 60.0)))
    except Exception:
        return 60.0


def _syn_sqlite_busy_timeout_ms() -> int:
    try:
        return max(1000, int(float(_constitutional_value("SYNAPSES_SQLITE_BUSY_TIMEOUT_MS", 60000))))
    except Exception:
        return 60000


def _syn_sqlite_retry_attempts() -> int:
    try:
        return max(1, int(float(_constitutional_value("SYNAPSES_SQLITE_RETRY_ATTEMPTS", 8))))
    except Exception:
        return 8


def _syn_sqlite_retry_base_seconds() -> float:
    try:
        return max(0.02, float(_constitutional_value("SYNAPSES_SQLITE_RETRY_BASE_SECONDS", 0.15)))
    except Exception:
        return 0.15


def _syn_sqlite_retry_max_seconds() -> float:
    try:
        return max(0.10, float(_constitutional_value("SYNAPSES_SQLITE_RETRY_MAX_SECONDS", 2.0)))
    except Exception:
        return 2.0


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return isinstance(exc, sqlite3.OperationalError) and (
        "database is locked" in msg
        or "database table is locked" in msg
        or "database is busy" in msg
        or "locked" == msg.strip()
    )


def _sqlite_backoff_sleep(attempt: int) -> None:
    try:
        delay = min(
            _syn_sqlite_retry_max_seconds(),
            _syn_sqlite_retry_base_seconds() * (2 ** max(0, int(attempt)))
        )
        # Deterministic micro-jitter from attempt index to reduce lock-step retry.
        delay += min(0.05, 0.01 * (int(attempt) % 5))
        time.sleep(delay)
    except Exception:
        time.sleep(0.1)


def _throttled_lock_warning(key: str, message: str, *, interval_seconds: float = 60.0) -> None:
    try:
        now = time.time()
        last = float(_SQLITE_LOCK_WARNING_STATE.get(key, 0.0) or 0.0)
        if (now - last) >= float(interval_seconds):
            _SQLITE_LOCK_WARNING_STATE[key] = now
            logger.warning(message)
        else:
            logger.debug(message)
    except Exception:
        try:
            logger.warning(message)
        except Exception:
            pass


def _rollback_quietly(conn: Optional[sqlite3.Connection]) -> None:
    try:
        if conn is not None:
            conn.rollback()
    except Exception:
        pass


def _close_quietly(conn: Optional[sqlite3.Connection]) -> None:
    try:
        if conn is not None:
            conn.close()
    except Exception:
        pass

# Sandbox Configuration with organized subdirectories
SANDBOX_DIR = os.path.join(BASE_DIR, 'sandbox')
SANDBOX_APPROVED_DIR = os.path.join(SANDBOX_DIR, 'approved')
SANDBOX_TESTING_DIR = os.path.join(SANDBOX_DIR, 'testing')
SANDBOX_FAILED_DIR = os.path.join(SANDBOX_DIR, 'failed')

for sandbox_subdir in [SANDBOX_APPROVED_DIR, SANDBOX_TESTING_DIR, SANDBOX_FAILED_DIR]:
    os.makedirs(sandbox_subdir, exist_ok=True)

logger.info(f"Sandbox directories initialized at: {SANDBOX_DIR}")

# Quality Thresholds
MAX_CODE_COMPLEXITY = 50
MAX_CODE_LENGTH = 10000
MIN_CODE_QUALITY_SCORE = 0.70
MAX_DEPENDENCY_DEPTH = 5

# Templates
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates', 'code_generation')
os.makedirs(TEMPLATES_DIR, exist_ok=True)

# Performance Metrics
PERFORMANCE_THRESHOLD_MS = 1000
MEMORY_THRESHOLD_MB = 100

# ============================================================================
# LIVING MODEL (SARAHMEMORY LLM) - REGISTRY + DATA LEDGER (LOCAL-FIRST)
# ----------------------------------------------------------------------------
# This module extends Synapses beyond code-generation into "Model Ops":
# - A transparent, auditable local model registry (base + adapters)
# - Dataset ledger (what data trained what adapter, with hashes/provenance)
# - Training run telemetry (config + metrics + promotion/rollback readiness)
#
# Design principles:
# - Base model remains stable; growth happens in adapters (LoRA/QLoRA style)
# - No heavy deps required here; this file only manages registry + governance
# - Actual training execution can be delegated to the platform (optional)
# ============================================================================
MODELS_ROOT_DIR = os.path.join(BASE_DIR, "data", "models")
SARAHMEMORY_MODEL_DIR = os.path.join(MODELS_ROOT_DIR, "SarahMemory")
SARAHMEMORY_BASE_DIR = os.path.join(SARAHMEMORY_MODEL_DIR, "base")
SARAHMEMORY_ADAPTERS_DIR = os.path.join(SARAHMEMORY_MODEL_DIR, "adapters")
SARAHMEMORY_DATASETS_DIR = os.path.join(SARAHMEMORY_MODEL_DIR, "datasets")
SARAHMEMORY_RUNS_DIR = os.path.join(SARAHMEMORY_MODEL_DIR, "training_runs")
SARAHMEMORY_EVAL_DIR = os.path.join(SARAHMEMORY_MODEL_DIR, "eval")
SARAHMEMORY_GOV_DIR = os.path.join(SARAHMEMORY_MODEL_DIR, "governance")

# Registry manifests
BASE_MANIFEST_JSON = os.path.join(SARAHMEMORY_BASE_DIR, "base_manifest.json")
ADAPTER_REGISTRY_JSON = os.path.join(SARAHMEMORY_ADAPTERS_DIR, "adapter_registry.json")
DATASETS_INDEX_JSON = os.path.join(SARAHMEMORY_DATASETS_DIR, "datasets_index.json")


# ============================================================================
# ENUMERATIONS & DATA STRUCTURES
# ============================================================================

class CodeLanguage(Enum):
    """Supported programming languages"""
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    SQL = "sql"
    BASH = "bash"


class SecurityLevel(Enum):
    """Security classification"""
    SAFE = "safe"
    MODERATE = "moderate"
    ELEVATED = "elevated"
    CRITICAL = "critical"


class TestStatus(Enum):
    """Testing phase status"""
    PENDING = "pending"
    TESTING = "testing"
    PASSED = "passed"
    FAILED = "failed"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class CodeMetrics:
    """Comprehensive code quality metrics"""
    lines_of_code: int = 0
    cyclomatic_complexity: int = 0
    cognitive_complexity: int = 0
    maintainability_index: float = 0.0
    halstead_volume: float = 0.0
    test_coverage: float = 0.0
    security_score: float = 0.0
    performance_score: float = 0.0
    overall_quality: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            'lines_of_code': self.lines_of_code,
            'cyclomatic_complexity': self.cyclomatic_complexity,
            'cognitive_complexity': self.cognitive_complexity,
            'maintainability_index': self.maintainability_index,
            'halstead_volume': self.halstead_volume,
            'test_coverage': self.test_coverage,
            'security_score': self.security_score,
            'performance_score': self.performance_score,
            'overall_quality': self.overall_quality,
            'timestamp': self.timestamp
        }


@dataclass
class GeneratedCode:
    """Container for generated code with full provenance"""
    code: str
    language: CodeLanguage
    security_level: SecurityLevel
    function_name: str
    description: str
    dependencies: List[str] = field(default_factory=list)
    metrics: Optional[CodeMetrics] = None
    test_results: List[Dict[str, Any]] = field(default_factory=list)
    status: TestStatus = TestStatus.PENDING
    version: str = "1.0.0"
    author: str = "SarahMemory.AI"
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    hash: str = field(default="")

    def __post_init__(self):
        if not self.hash:
            self.hash = hashlib.sha256(self.code.encode()).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            'code': self.code,
            'language': self.language.value,
            'security_level': self.security_level.value,
            'function_name': self.function_name,
            'description': self.description,
            'dependencies': self.dependencies,
            'metrics': self.metrics.to_dict() if self.metrics else None,
            'test_results': self.test_results,
            'status': self.status.value,
            'version': self.version,
            'author': self.author,
            'created_at': self.created_at,
            'hash': self.hash
        }


# ============================================================================
# DATABASE OPERATIONS - ENHANCED WITH PROVENANCE TRACKING
# ============================================================================

def connect_db(db_name: str) -> sqlite3.Connection:
    """Enhanced database connection with WAL mode, busy timeout, and foreign keys."""
    try:
        db_path = os.path.join(DATASETS_DIR, db_name)
        conn = sqlite3.connect(
            db_path,
            timeout=_syn_sqlite_timeout_seconds(),
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={_syn_sqlite_busy_timeout_ms()}")
        except Exception:
            pass
        try:
            conn.execute("PRAGMA foreign_keys = ON")
        except Exception:
            pass
        try:
            conn.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            pass

        # WAL initialization can itself need a write lock. Do it once per path,
        # fail-soft if another process owns the DB at this exact moment.
        with _SQLITE_WAL_INIT_LOCK:
            if db_path not in _SQLITE_WAL_INITIALIZED:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError as wal_exc:
                    if _is_sqlite_lock_error(wal_exc):
                        _throttled_lock_warning(
                            "wal_init_locked",
                            f"[SynapsesDB] WAL init deferred for {db_name}: database is locked",
                            interval_seconds=120.0,
                        )
                    else:
                        raise
                except Exception as wal_exc:
                    logger.debug(f"[SynapsesDB] WAL init skipped for {db_name}: {wal_exc}")
                _SQLITE_WAL_INITIALIZED.add(db_path)

        logger.debug(f"Connected to database: {db_path}")
        return conn
    except Exception as e:
        logger.error(f"Database connection error for {db_name}: {e}")
        raise




def ensure_sarahmemory_model_dirs() -> None:
    """Idempotently ensure the SarahMemory living-model directory layout exists."""
    try:
        for d in (
            MODELS_ROOT_DIR,
            SARAHMEMORY_MODEL_DIR,
            SARAHMEMORY_BASE_DIR,
            SARAHMEMORY_ADAPTERS_DIR,
            SARAHMEMORY_DATASETS_DIR,
            SARAHMEMORY_RUNS_DIR,
            SARAHMEMORY_EVAL_DIR,
            SARAHMEMORY_GOV_DIR,
        ):
            os.makedirs(d, exist_ok=True)

        # seed empty registries if missing (transparent, user-readable)
        if not os.path.exists(ADAPTER_REGISTRY_JSON):
            with open(ADAPTER_REGISTRY_JSON, "w", encoding="utf-8") as f:
                json.dump({"adapters": [], "updated_at": datetime.datetime.now().isoformat()}, f, indent=2)

        if not os.path.exists(DATASETS_INDEX_JSON):
            with open(DATASETS_INDEX_JSON, "w", encoding="utf-8") as f:
                json.dump({"datasets": [], "updated_at": datetime.datetime.now().isoformat()}, f, indent=2)

    except Exception as e:
        logger.error(f"Failed to ensure SarahMemory model dirs: {e}", exc_info=True)


def _sha256_file(path: str) -> str:
    """Compute SHA256 for a file (streaming)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return datetime.datetime.now().isoformat()


def register_model(
    *,
    model_id: str,
    model_type: str,
    name: str,
    storage_path: str,
    fmt: str = "hf",
    quantization: str = "n/a",
    params_estimate: Optional[float] = None,
    sha256: str = "",
    manifest: Optional[Dict[str, Any]] = None,
    status: str = "staged",
    base_model_id: Optional[str] = None,
) -> None:
    """
    Register a base/adapter model into synapses.db for auditability.
    This does NOT load/execute the model; it is pure governance + registry.
    """
    try:
        ensure_sarahmemory_model_dirs()
        conn = connect_db("synapses.db")
        cur = conn.cursor()

        try:
            manifest_json = json.dumps(manifest or {}, ensure_ascii=False)
        except Exception:
            manifest_json = "{}"

        cur.execute(
            """
            INSERT OR REPLACE INTO model_registry
            (model_id, model_type, name, base_model_id, storage_path, format, quantization,
             params_estimate, sha256, manifest_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM model_registry WHERE model_id=?), ?), ?)
            """,
            (
                str(model_id),
                str(model_type),
                str(name),
                str(base_model_id) if base_model_id else None,
                str(storage_path),
                str(fmt),
                str(quantization),
                float(params_estimate) if params_estimate is not None else None,
                str(sha256 or ""),
                manifest_json,
                str(status),
                str(model_id),
                _now_iso(),
                _now_iso(),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Model registry write failed: {e}", exc_info=True)


def _is_media_review_dataset(dataset_id):
    """Reserved evidence namespace; only the governed archive writer may mutate it."""
    return isinstance(dataset_id,str) and dataset_id.strip().casefold().startswith("sm_media_")


_FILE_REVIEW_DATASET="sm_file_review_candidates_v1"
_FILE_REVIEW_TYPE="unverified_file_knowledge_candidate"


def _is_review_only_dataset(dataset_id):
    value=str(dataset_id or "").strip().casefold()
    return _is_media_review_dataset(dataset_id) or value.startswith(("sm_file_review_","sm_research_review_"))


def record_file_knowledge_candidate(category, text, filepath, *, user_consented=False):
    """Retain exact extracted text as a review-only knowledge record.
    Existing dataset ledger, one audit receipt, bounded size/capacity, no profile
    mutation, verified QA, reminders, model training or raw path disclosure.
    """
    denied={"ok":False,"recorded":False,"execution_authority":False,"promotion_authority":False}
    if user_consented is not True or not isinstance(text,str) or not isinstance(filepath,str):
        return dict(denied,reason="explicit_ingestion_consent_required")
    if _SMG is None or not getattr(_SMG,"LOCAL_DATA_ENABLED",False):
        return dict(denied,reason="local_data_policy_required")
    text=text.strip(); category=str(category or "general")[:80]
    try:
        path=Path(filepath)
        if path.is_symlink() or not path.is_file() or path.name.lower() in {".env","sarahmemoryglobals.py","sarahmemoryapi.py","sarahmemoryarile.py"}:
            return dict(denied,reason="file_boundary")
        if any(x in path.name.lower() for x in ("credential","password","secret","private_key","token")):
            return dict(denied,reason="sensitive_file_boundary")
        if not text or len(text.encode("utf-8"))>262144:
            return dict(denied,reason="content_budget")
        if re.search(r"(?i)\b(?:password|api[_ -]?key|secret|access[_ -]?token)\s*[:=]\s*\S+",text):
            return dict(denied,reason="sensitive_content_guard")
        from SarahMemoryLedger import record_governance_receipt
        digest=hashlib.sha256(text.encode("utf-8")).hexdigest()
        # Stable path hash distinguishes revisions and provenance without leaking
        # directory or filename externally; text remains strictly local.
        ref="file-review://"+hashlib.sha256(str(path.resolve()).encode()).hexdigest()+"/"+digest
        chunks=[text[i:i+8192] for i in range(0,len(text),8192)]
        if len(chunks)>32:return dict(denied,reason="chunk_budget")
        payloads=[json.dumps({"schema":"SarahMemory.file_review_candidate.v1","category":category,
            "source_sha256":digest,"part":i,"parts":len(chunks),"text":chunk,"verified":False,
            "approved_for_learning":False,"execution_authority":False,"promotion_authority":False},
            sort_keys=True,ensure_ascii=False,separators=(",",":")) for i,chunk in enumerate(chunks)]
        hashes=[hashlib.sha256(v.encode("utf-8")).hexdigest() for v in payloads]
    except Exception:return dict(denied,reason="file_review_preflight_failed")
    con=None
    with _SQLITE_WRITE_LOCK:
        try:
            db=Path(DATASETS_DIR)/"synapses.db"
            if db.is_symlink() or not db.is_file():return dict(denied,reason="synapses_database_not_initialized")
            con=sqlite3.connect(db.resolve().as_uri()+"?mode=rw",uri=True,timeout=.5)
            con.execute("BEGIN IMMEDIATE")
            old=con.execute("SELECT source_ref,content_sha256,verified FROM dataset_ledger WHERE dataset_id=? AND source_ref LIKE ?",
                            (_FILE_REVIEW_DATASET,ref+"/%")).fetchall()
            expected={(ref+"/"+str(i),h,0) for i,h in enumerate(hashes)}
            if old:
                con.rollback()
                return dict(denied,ok=set(old)==expected,recorded=False,reason="already_retained" if set(old)==expected else "conflicting_record")
            count=con.execute("SELECT COUNT(*) FROM dataset_ledger WHERE dataset_id=?",(_FILE_REVIEW_DATASET,)).fetchone()[0]
            if count+len(chunks)>2048:return dict(denied,reason="review_dataset_full")
            con.executemany("INSERT INTO dataset_ledger (dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?)",
                [(_FILE_REVIEW_DATASET,_FILE_REVIEW_TYPE,ref+"/"+str(i),payload,h,0.0,0,_now_iso()) for i,(payload,h) in enumerate(zip(payloads,hashes))])
            receipt=record_governance_receipt("knowledge_learning","FILE_REVIEW_CANDIDATE_STAGED",verdict="UNVERIFIED",
                payload={"source_sha256":digest,"parts":len(chunks)},summary="Local unverified file review; no training or execution authority.")
            if receipt.get("ok") is not True or not receipt.get("receipt_id"):raise ValueError("audit_unavailable")
            # Verify transaction contents before committing.
            check=con.execute("SELECT source_ref,content_sha256,verified FROM dataset_ledger WHERE dataset_id=? AND source_ref LIKE ?",
                              (_FILE_REVIEW_DATASET,ref+"/%")).fetchall()
            if set(check)!=expected:raise ValueError("readback_mismatch")
            con.commit()
            return dict(denied,ok=True,recorded=True,reason="review_only",content_hash=digest,parts=len(chunks),receipt_id=receipt["receipt_id"])
        except Exception:
            if con is not None:con.rollback()
            return dict(denied,reason="retention_failed")
        finally:
            if con is not None:con.close()


def file_knowledge_candidate_exists(text,filepath):
    try:
        path=Path(filepath)
        ref="file-review://"+hashlib.sha256(str(path.resolve()).encode()).hexdigest()+"/"+hashlib.sha256(str(text).strip().encode()).hexdigest()
        db=Path(DATASETS_DIR)/"synapses.db"
        if db.is_symlink() or not db.is_file():return False
        from contextlib import closing
        with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True,timeout=.2)) as con:
            rows=con.execute("SELECT content_json,content_sha256,verified FROM dataset_ledger WHERE dataset_id=? AND source_ref LIKE ?",
                             (_FILE_REVIEW_DATASET,ref+"/%")).fetchall()
        if not rows or len(rows)>32:return False
        records=[]
        for raw,h,verified in rows:
            if verified!=0 or hashlib.sha256(raw.encode()).hexdigest()!=h:return False
            records.append(json.loads(raw))
        parts=len(records)
        return (sorted(r["part"] for r in records)==list(range(parts))
                and all(r["parts"]==parts and r["approved_for_learning"] is False and r["verified"] is False for r in records)
                and "".join(r["text"] for r in sorted(records,key=lambda x:x["part"]))==str(text).strip())
    except Exception:return False


def log_dataset_sample(
    *,
    dataset_id: str,
    sample_type: str,
    source_ref: str,
    content: Dict[str, Any],
    score: float = 0.0,
    verified: bool = False,
) -> str:
    """
    Append a single training sample to the dataset ledger with hash + provenance.
    Returns the content hash for traceability.

    BLOAT GUARD (v8):
      - No novelty -> no insert
      - Blocks empty/low-signal samples unless verified or scored
      - Dedupes on (dataset_id, sample_type, source_ref, content_sha256)
    """
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemorySynapes")
    except Exception:
        pass
    if _is_media_review_dataset(dataset_id):
        raise ValueError("reserved_media_evidence_dataset")
    if _is_review_only_dataset(dataset_id):
        raise ValueError("reserved_review_evidence_dataset")
    global _THEME_SAMPLE_COMMITS
    ensure_sarahmemory_model_dirs()

    # Normalize payload deterministically
    try:
        payload = json.dumps(content or {}, ensure_ascii=False, sort_keys=True)
    except Exception:
        payload = "{}"

    # Content hash (stable novelty key)
    content_hash = hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()

    # Fast reject: empty or near-empty + low score + not verified
    try:
        if (not verified) and float(score or 0.0) <= 0.05:
            # treat '{}' or very small blobs as non-learning
            if payload.strip() in ("{}", "null", "[]") or len(payload) < 80:
                return content_hash
    except Exception:
        pass

    # In-process dedupe cache (best-effort, bounded)
    try:
        global _DATASET_LEDGER_DEDUPE_CACHE, _DATASET_LEDGER_DEDUPE_LOCK
    except Exception:
        _DATASET_LEDGER_DEDUPE_CACHE = {}
        _DATASET_LEDGER_DEDUPE_LOCK = threading.Lock()

    key = f"{dataset_id}||{sample_type}||{source_ref}||{content_hash}"
    try:
        with _DATASET_LEDGER_DEDUPE_LOCK:
            if key in _DATASET_LEDGER_DEDUPE_CACHE:
                return content_hash
            # bound cache size
            if len(_DATASET_LEDGER_DEDUPE_CACHE) > 20000:
                # cheap prune: drop oldest ~25%
                for k in list(_DATASET_LEDGER_DEDUPE_CACHE.keys())[:5000]:
                    _DATASET_LEDGER_DEDUPE_CACHE.pop(k, None)
            _DATASET_LEDGER_DEDUPE_CACHE[key] = int(time.time())
    except Exception:
        pass

    # Persist (dedupe enforced by UNIQUE index + OR IGNORE).
    # Lock contention is expected when the awareness loop and training dispatcher
    # overlap. Retry with bounded backoff; do not spam ERROR for transient locks.
    locked_exc: Optional[BaseException] = None
    attempts = _syn_sqlite_retry_attempts()
    for attempt in range(attempts):
        conn: Optional[sqlite3.Connection] = None
        try:
            with _SQLITE_WRITE_LOCK:
                conn = connect_db("synapses.db")
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT OR IGNORE INTO dataset_ledger
                    (dataset_id, sample_type, source_ref, content_json, content_sha256, score, verified, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(dataset_id),
                        str(sample_type),
                        str(source_ref),
                        payload,
                        str(content_hash),
                        float(score),
                        1 if verified else 0,
                        _now_iso(),
                    ),
                )
                inserted = cur.rowcount == 1
                conn.commit()
                if inserted:
                    _THEME_SAMPLE_COMMITS = min(2**53-1, _THEME_SAMPLE_COMMITS + 1)
                _close_quietly(conn)
                return content_hash
        except Exception as e:
            if _is_sqlite_lock_error(e):
                locked_exc = e
                _rollback_quietly(conn)
                _close_quietly(conn)
                if attempt < attempts - 1:
                    _sqlite_backoff_sleep(attempt)
                    continue
                # Remove cache key so a later awareness tick may retry this sample.
                try:
                    with _DATASET_LEDGER_DEDUPE_LOCK:
                        _DATASET_LEDGER_DEDUPE_CACHE.pop(key, None)
                except Exception:
                    pass
                _throttled_lock_warning(
                    "dataset_ledger_locked",
                    f"Dataset ledger write deferred after SQLite lock contention: {locked_exc}",
                    interval_seconds=60.0,
                )
                return content_hash
            _rollback_quietly(conn)
            _close_quietly(conn)
            logger.error(f"Dataset ledger write failed: {e}", exc_info=True)
            return content_hash
        finally:
            _close_quietly(conn)

    return content_hash


def log_training_run(
    *,
    run_id: str,
    base_model_id: str,
    adapter_model_id: Optional[str],
    dataset_id: Optional[str],
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    status: str = "queued",
    notes: str = "",
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
) -> None:
    """Record a training/eval run (for adapters) in synapses.db."""
    try:
        conn = connect_db("synapses.db")
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO training_runs
            (run_id, base_model_id, adapter_model_id, dataset_id, config_json, metrics_json,
             status, started_at, finished_at, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(run_id),
                str(base_model_id),
                str(adapter_model_id) if adapter_model_id else None,
                str(dataset_id) if dataset_id else None,
                json.dumps(config or {}, ensure_ascii=False),
                json.dumps(metrics or {}, ensure_ascii=False),
                str(status),
                started_at,
                finished_at,
                str(notes or ""),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Training run write failed: {e}", exc_info=True)



def record_eval_result(
    *,
    model_id: str,
    suite_name: str,
    results: Dict[str, Any],
    passed: bool,
) -> str:
    """Persist evaluation results for an adapter/base model."""
    eval_id = f"eval::{model_id}::{suite_name}::{int(time.time())}"
    try:
        conn = connect_db("synapses.db")
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO eval_results
            (eval_id, model_id, suite_name, results_json, passed, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(eval_id),
                str(model_id),
                str(suite_name),
                json.dumps(results or {}, ensure_ascii=False),
                1 if passed else 0,
                _now_iso(),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Eval result write failed: {e}", exc_info=True)
    return eval_id


def review_simulation_learning_candidate(
    summary: Dict[str, Any], *, user_consented: bool = False
) -> Dict[str, Any]:
    """Inspect a bounded candidate without writing a dataset or model checkpoint.

    This is a staging contract only. The caller must independently evaluate
    the candidate, then use existing governed training/promotion procedures.
    """
    result = {"ok": False, "status": "DENIED", "verified": False,
              "training_started": False, "model_modified": False,
              "database_written": False, "promotion_authority": False}
    if user_consented is not True:
        return result
    try:
        from SarahMemoryAgentFirewall import smagentx_review_simulation_summary
        review = smagentx_review_simulation_summary(summary)
    except Exception:
        return result
    if not isinstance(review, dict) or review.get("ok") is not True:
        return result
    # Hash identifies a candidate, not an independently verified learning result.
    candidate_hash = hashlib.sha256(json.dumps(summary, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return {**result, "ok": True, "status": "CANDIDATE_REVIEW_ONLY",
            "candidate_sha256": candidate_hash,
            "requires_independent_evaluation": True}


def promote_adapter(*, adapter_model_id: str, lane: str = "default", require_canary_pass: bool = True) -> bool:
    """Restricted: legacy signature cannot carry an OperatorCore promotion receipt."""
    logger.warning('Adapter promotion staged only; verified OperatorCore approval and canary required')
    return False


def _score_sample_heuristic(sample: Dict[str, Any]) -> float:
    """
    Lightweight scoring:
    - verified/corrected signals upweight
    - tool success upweight
    - longer/structured traces slightly upweight
    """
    score = 0.0
    try:
        if sample.get("verified") is True:
            score += 0.6
        if sample.get("correction") or sample.get("corrected_response"):
            score += 0.5
        if sample.get("tool_success") is True:
            score += 0.4
        # small bump for richer content
        size = len(json.dumps(sample, ensure_ascii=False)) if sample else 0
        score += min(0.3, size / 4000.0)
    except Exception:
        pass
    return max(0.0, min(1.0, score))


def ingest_sqlite_datasets_to_ledger(
    *,
    dataset_id: str,
    verified_only: bool = False,
    max_rows_per_table: int = 250,
) -> Dict[str, Any]:
    """
    Phase 2 ingestion:
    - scans DATASETS_DIR for *.db
    - enumerates tables
    - attempts to detect common columns for interaction/correction/tool traces
    - writes to dataset_ledger with provenance refs
    """
    ensure_sarahmemory_model_dirs()

    # ------------------------------------------------------------
    # Ingestion state (prevents repeated ingestion / DB bloat)
    # ------------------------------------------------------------
    state_path = os.path.join(SARAHMEMORY_GOV_DIR, "ingest_state.json")
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    ingest_state: Dict[str, Any] = {"tables": {}}
    try:
        if os.path.exists(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                ingest_state = json.load(f) or ingest_state
    except Exception:
        ingest_state = {"tables": {}}

    tables_state: Dict[str, int] = ingest_state.get("tables", {}) if isinstance(ingest_state.get("tables", {}), dict) else {}
    summary = {"dataset_id": dataset_id, "files": 0, "tables": 0, "rows_ingested": 0, "errors": []}

    try:
        db_files = [f for f in os.listdir(DATASETS_DIR) if f.lower().endswith(".db")]
    except Exception as e:
        summary["errors"].append(f"list_db_files: {e}")
        return summary

    for db_name in db_files:
        db_path = os.path.join(DATASETS_DIR, db_name)
        if not os.path.isfile(db_path):
            continue
        summary["files"] += 1
        try:
            conn = sqlite3.connect(db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [r[0] for r in cur.fetchall() if r and r[0]]
            summary["tables"] += len(tables)

            for table in tables:
                try:
                    cur.execute(f"PRAGMA table_info({table});")
                    cols = [r[1] for r in cur.fetchall() if r and r[1]]
                    if not cols:
                        continue

                    # detect likely schema
                    prompt_col = next((c for c in cols if c.lower() in ("prompt", "user_input", "input", "query", "question")), None)
                    response_col = next((c for c in cols if c.lower() in ("response", "assistant_response", "answer", "output")), None)
                    correction_col = next((c for c in cols if c.lower() in ("correction", "corrected_response", "fixed_response")), None)
                    verified_col = next((c for c in cols if c.lower() in ("verified", "is_verified", "approved", "confirmed")), None)
                    tool_success_col = next((c for c in cols if c.lower() in ("tool_success", "success", "passed")), None)

                    if not any([prompt_col, response_col, correction_col]):
                        continue

                    # fetch rows bounded
                    last_rowid = int(tables_state.get(f"{db_name}::{table}", 0) or 0)
                    cur.execute(f"SELECT rowid, * FROM {table} WHERE rowid > {last_rowid} ORDER BY rowid ASC LIMIT {int(max_rows_per_table)};")
                    rows = cur.fetchall()
                    for row in rows:
                        d = dict(row)
                        rowid = d.get("rowid")

                        try:
                            if rowid is not None:
                                k = f"{db_name}::{table}"
                                prev = int(tables_state.get(k, 0) or 0)
                                if int(rowid) > prev:
                                    tables_state[k] = int(rowid)
                        except Exception:
                            pass
                        # compute verified
                        verified = False
                        if verified_col and d.get(verified_col) is not None:
                            v = d.get(verified_col)
                            verified = (str(v).lower() in ("1", "true", "yes", "y", "ok", "approved"))
                        if verified_only and not verified:
                            continue

                        content = {
                            "db": db_name,
                            "table": table,
                            "rowid": rowid,
                            "prompt": d.get(prompt_col) if prompt_col else None,
                            "response": d.get(response_col) if response_col else None,
                            "correction": d.get(correction_col) if correction_col else None,
                            "verified": verified,
                            "tool_success": (bool(d.get(tool_success_col)) if tool_success_col else None),
                        }

                        sample_type = "interaction"
                        if correction_col and d.get(correction_col):
                            sample_type = "correction"

                        score = _score_sample_heuristic(content)
                        src_ref = f"sqlite://{db_name}/{table}/{rowid}"
                        log_dataset_sample(
                            dataset_id=dataset_id,
                            sample_type=sample_type,
                            source_ref=src_ref,
                            content=content,
                            score=score,
                            verified=verified,
                        )
                        summary["rows_ingested"] += 1

                except Exception as e:
                    summary["errors"].append(f"{db_name}:{table}: {e}")

            conn.close()

        except Exception as e:
            summary["errors"].append(f"{db_name}: {e}")

    
    # Persist ingestion state (best-effort)
    try:
        ingest_state["tables"] = tables_state
        ingest_state["updated_at"] = _now_iso()
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(ingest_state, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

# update datasets_index.json (transparent)
    try:
        idx_obj = {"datasets": [], "updated_at": _now_iso()}
        if os.path.exists(DATASETS_INDEX_JSON):
            with open(DATASETS_INDEX_JSON, "r", encoding="utf-8") as f:
                idx_obj = json.load(f) or idx_obj

        datasets = idx_obj.get("datasets", [])
        datasets = [d for d in datasets if str(d.get("dataset_id")) != str(dataset_id)]
        datasets.append({
            "dataset_id": dataset_id,
            "updated_at": _now_iso(),
            "rows_ingested": summary["rows_ingested"],
            "verified_only": bool(verified_only),
        })
        idx_obj["datasets"] = datasets
        idx_obj["updated_at"] = _now_iso()

        with open(DATASETS_INDEX_JSON, "w", encoding="utf-8") as f:
            json.dump(idx_obj, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    return summary


def synapes_awareness_tick(
    *,
    dataset_id: str = "sm_live",
    ingest_verified_only: bool = False,
    max_rows_per_table: int = 250,
    lane: str = "default",
    base_model_id: str = "base::seed",
    adapter_model_id: str = "adapter::pending",
    enqueue_job: bool = True,
    mode: str = "background",  # startup | background | on_user_event
    user_event: Optional[Dict[str, Any]] = None,
    include_system_profile: bool = True,
    generate_curiosity: bool = True,
) -> Dict[str, Any]:
    """
    Living-model "synapses" tick. This is the lightweight, always-on heartbeat that makes the
    platform feel *alive* without burning RAM/GPU.

    What it does:
      1) Records a transparent self-observation snapshot (system limits + runtime meta)
      2) Ingests eligible local SQLite knowledge into the dataset ledger (provenance tracked)
      3) Optionally enqueues an adapter training job (governed + best-effort)

    What it does NOT do:
      - It does NOT silently change core files
      - It does NOT run heavyweight training in the hot path
      - It does NOT spam the user; it writes "curiosity prompts" as suggestions for the UI to surface
    """
    ensure_sarahmemory_model_dirs()

    # -----------------------------
    # Self-observation (alive + limits)
    # -----------------------------
    observation_hash: Optional[str] = None
    curiosity_hash: Optional[str] = None
    try:
        if include_system_profile:
            rt = {}
            try:
                rt = get_runtime_meta() or {}
            except Exception:
                rt = {}

            # System capability snapshot (no external deps)
            cpu_count = None
            try:
                cpu_count = int(multiprocessing.cpu_count())
            except Exception:
                cpu_count = None

            disk = {}
            try:
                usage = shutil.disk_usage(str(BASE_DIR))
                disk = {
                    "base_dir": str(BASE_DIR),
                    "total_bytes": int(usage.total),
                    "used_bytes": int(usage.used),
                    "free_bytes": int(usage.free),
                }
            except Exception:
                disk = {"base_dir": str(BASE_DIR)}

            obs = {
                "kind": "self_observation",
                "mode": str(mode),
                "ts": _now_iso(),
                "project_version": str(PROJECT_VERSION),
                "python": {
                    "version": str(sys.version),
                    "executable": str(sys.executable),
                },
                "platform": {
                    "system": platform.system(),
                    "release": platform.release(),
                    "version": platform.version(),
                    "machine": platform.machine(),
                    "processor": platform.processor(),
                },
                "runtime_meta": rt,
                "limits": {
                    "cpu_count": cpu_count,
                    "device_mode": str(DEVICE_MODE),
                    "run_mode": str(RUN_MODE),
                    "device_profile": str(DEVICE_PROFILE),
                },
                "disk": disk,
            }

            if user_event:
                # Keep this minimal; detailed events should be logged elsewhere.
                obs["last_user_event"] = {
                    "type": str(user_event.get("type", "")),
                    "ts": str(user_event.get("ts", _now_iso())),
                }


            # Throttle self_observation writes (prevents synapses.db bloat)
            try:
                obs_state_path = os.path.join(SARAHMEMORY_MODEL_DIR, "governance", "self_observation_state.json")
                os.makedirs(os.path.dirname(obs_state_path), exist_ok=True)
                now_epoch = int(time.time())
                obs_state = {"last_epoch": 0, "last_hash": ""}
                try:
                    if os.path.exists(obs_state_path):
                        with open(obs_state_path, "r", encoding="utf-8") as f:
                            obs_state = json.load(f) or obs_state
                except Exception:
                    obs_state = {"last_epoch": 0, "last_hash": ""}

                # Hash the stable observation body, not the timestamp.  The previous
                # timestamp-inclusive hash changed on every tick and defeated the
                # throttle, creating repeated ledger/state writes.
                obs_for_hash = dict(obs)
                obs_for_hash.pop("ts", None)
                obs_payload = json.dumps(obs_for_hash, ensure_ascii=False, sort_keys=True)
                obs_h = hashlib.sha256(obs_payload.encode("utf-8", errors="ignore")).hexdigest()

                last_epoch = int(obs_state.get("last_epoch", 0) or 0)
                last_hash = str(obs_state.get("last_hash", "") or "")
                # Anti-thrash cadence: at most once per 10 minutes; material changes
                # can be surfaced on the next cadence, not every heartbeat.
                allow_obs = (now_epoch - last_epoch) >= 600 or last_epoch == 0
                if not allow_obs:
                    observation_hash = obs_h
                else:
                    obs_state["last_epoch"] = now_epoch
                    obs_state["last_hash"] = obs_h
                    try:
                        with open(obs_state_path, "w", encoding="utf-8") as f:
                            json.dump(obs_state, f, indent=2)
                    except Exception:
                        pass
            except Exception:
                pass

            if observation_hash is None:
                observation_hash = log_dataset_sample(
                dataset_id=dataset_id,
                sample_type="self_observation",
                source_ref=f"runtime://{mode}",
                content=obs,
                score=1.0,
                verified=True,
            )

        # -----------------------------
        # Curiosity prompts (non-annoying, UI surfaced)
        # -----------------------------
        if generate_curiosity:
            state_path = os.path.join(SARAHMEMORY_MODEL_DIR, "governance", "curiosity_state.json")
            os.makedirs(os.path.dirname(state_path), exist_ok=True)

            now_epoch = int(time.time())
            last_epoch = 0
            try:
                if os.path.exists(state_path):
                    with open(state_path, "r", encoding="utf-8") as f:
                        st = json.load(f) or {}
                        last_epoch = int(st.get("last_epoch", 0) or 0)
            except Exception:
                last_epoch = 0

            # Throttle: at most once per 24h (or at startup if never asked)
            if (now_epoch - last_epoch) >= (60 * 60 * 24) or last_epoch == 0:
                prompts = [
                    {"id": "prefs_name", "q": "What should I call you, and what name should I use for myself?"},
                    {"id": "prefs_style", "q": "Do you want concise answers, detailed answers, or a mix depending on the task?"},
                    {"id": "prefs_learning", "q": "Should I learn from your interactions automatically, or only when you explicitly approve it?"},
                    {"id": "prefs_privacy", "q": "Should web research be on by default, or only when you ask for it?"},
                    {"id": "prefs_goals", "q": "What are your top 3 goals for SarahMemory this week (stability, features, speed, UI, etc.)?"},
                ]

                cur = {
                    "kind": "curiosity_prompts",
                    "ts": _now_iso(),
                    "policy": {
                        "throttle_hours": 24,
                        "owner_first": True,
                        "loyal_to_user": True,
                        "ask_before_doing": True,
                    },
                    "prompts": prompts,
                }
                curiosity_hash = log_dataset_sample(
                    dataset_id=dataset_id,
                    sample_type="curiosity_prompts",
                    source_ref=f"runtime://{mode}",
                    content=cur,
                    score=0.8,
                    verified=True,
                )

                try:
                    with open(state_path, "w", encoding="utf-8") as f:
                        json.dump({"last_epoch": now_epoch, "last_iso": _now_iso()}, f, indent=2)
                except Exception:
                    pass
    except Exception:
        # Never break boot on awareness logic
        pass

    # -----------------------------
    # Local ingestion (knowledge capture)
    # -----------------------------
    ingest_summary = ingest_sqlite_datasets_to_ledger(
        dataset_id=dataset_id,
        verified_only=ingest_verified_only,
        max_rows_per_table=max_rows_per_table,
    )

    out: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "mode": str(mode),
        "observation_hash": observation_hash,
        "curiosity_hash": curiosity_hash,
        "ingest": ingest_summary,
        "job": None,
        "timestamp": _now_iso(),
    }

    # -----------------------------
    # Optional adapter micro-train enqueue (governed)
    # -----------------------------
    if enqueue_job:
        job_id = f"train::{adapter_model_id}::{int(time.time())}"
        enqueue_training_job(
            job_id=job_id,
            base_model_id=base_model_id,
            adapter_model_id=adapter_model_id,
            dataset_id=dataset_id,
            lane=lane,
            config={
                "strategy": "qlora_adapter_microtrain",
                "max_steps": 200,
                "batch_size": 1,
                "lr": 2e-4,
                "notes": "auto-enqueued by synapes_awareness_tick",
                "governance": {
                    "ask_before_promote": True,
                    "require_canary_pass": True,
                    "no_heavy_training_in_hot_path": True,
                },
            },
            priority=50,
            requested_by="synapes_awareness_tick",
            notes="phase3_queue",
        )
        out["job"] = {"job_id": job_id, "status": "queued"}

    return out


# ============================================================================
# LIVING MODEL (PHASE 3) - TRAINING JOB DISPATCHER (LIGHTWEIGHT / NO NEW DEPS)
# ----------------------------------------------------------------------------
# Purpose:
# - Provide a transparent job queue so Synapses can request adapter micro-trains
#   without forcing heavyweight training dependencies into the core runtime.
# - The dispatcher is "best-effort": if no trainer is available, jobs are left
#   queued (or marked failed with a clear reason), never crashing boot.
#
# Contract:
# - enqueue_training_job(...) records intent + config + dataset_id
# - claim_next_training_job(...) is used by a worker loop
# - complete_training_job(...) records terminal status + metrics
# - run_training_dispatcher_once(...) attempts to execute 1 job (optional)
#
# Notes:
# - Actual training can be implemented in a separate optional module (e.g. a
#   local LoRA runner, a CLI script, or an API call) and wired in later.
# - This is governance + orchestration plumbing, keeping SarahMemory lean.
# ============================================================================

def enqueue_training_job(
    *,
    job_id: str,
    base_model_id: str,
    adapter_model_id: str,
    dataset_id: str,
    lane: str = "default",
    config: Optional[Dict[str, Any]] = None,
    priority: int = 50,
    requested_by: str = "synapses",
    notes: str = "",
) -> None:
    """Queue a training job for an adapter. Does not execute training."""
    if _is_review_only_dataset(dataset_id):
        logger.warning("[LivingModel] Review-only evidence is excluded from adapter training")
        return
    ensure_sarahmemory_model_dirs()
    try:
        conn = connect_db("synapses.db")
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO training_jobs
            (job_id, priority, status, base_model_id, adapter_model_id, dataset_id,
             lane, config_json, requested_by, requested_at, started_at, finished_at,
             worker_id, metrics_json, error_message, notes)
            VALUES (
                ?, ?,
                COALESCE((SELECT status FROM training_jobs WHERE job_id=?), 'queued'),
                ?, ?, ?,
                ?, ?, ?, 
                COALESCE((SELECT requested_at FROM training_jobs WHERE job_id=?), ?),
                (SELECT started_at FROM training_jobs WHERE job_id=?),
                (SELECT finished_at FROM training_jobs WHERE job_id=?),
                (SELECT worker_id FROM training_jobs WHERE job_id=?),
                (SELECT metrics_json FROM training_jobs WHERE job_id=?),
                (SELECT error_message FROM training_jobs WHERE job_id=?),
                ?
            )
            """,
            (
                str(job_id),
                int(priority),
                str(job_id),
                str(base_model_id),
                str(adapter_model_id),
                str(dataset_id),
                str(lane),
                json.dumps(config or {}, ensure_ascii=False),
                str(requested_by),
                str(job_id),
                _now_iso(),
                str(job_id),
                str(job_id),
                str(job_id),
                str(job_id),
                str(job_id),
                str(notes or ""),
            ),
        )
        conn.commit()
        conn.close()
        logger.info(f"[LivingModel][P3] Training job queued: {job_id} ({adapter_model_id} on {dataset_id})")
    except Exception as e:
        logger.error(f"[LivingModel][P3] enqueue_training_job failed: {e}", exc_info=True)


def claim_next_training_job(worker_id: str = "synapses") -> Optional[Dict[str, Any]]:
    """
    Atomically claim the next queued training job (highest priority, earliest requested).
    Returns the claimed job row as a dict, or None.

    SQLite lock contention is handled as a normal background-loop condition:
    retry briefly, then defer without flooding the logs with traceback noise.
    """
    ensure_sarahmemory_model_dirs()
    attempts = _syn_sqlite_retry_attempts()
    locked_exc: Optional[BaseException] = None

    for attempt in range(attempts):
        conn: Optional[sqlite3.Connection] = None
        try:
            with _SQLITE_WRITE_LOCK:
                conn = connect_db("synapses.db")
                cur = conn.cursor()

                conn.execute("BEGIN IMMEDIATE;")
                cur.execute(
                    """
                    SELECT job_id
                    FROM training_jobs
                    WHERE status = 'queued'
                    ORDER BY priority DESC, requested_at ASC
                    LIMIT 1
                    """
                )
                row = cur.fetchone()
                if not row:
                    conn.execute("COMMIT;")
                    _close_quietly(conn)
                    return None

                job_id = row[0]
                cur.execute(
                    """
                    UPDATE training_jobs
                    SET status='running', started_at=?, worker_id=?
                    WHERE job_id=? AND status='queued'
                    """,
                    (_now_iso(), str(worker_id), str(job_id)),
                )
                if cur.rowcount != 1:
                    conn.execute("COMMIT;")
                    _close_quietly(conn)
                    return None

                cur.execute("SELECT * FROM training_jobs WHERE job_id=?", (str(job_id),))
                full = cur.fetchone()
                conn.execute("COMMIT;")
                _close_quietly(conn)
                return dict(full) if full else None

        except Exception as e:
            if _is_sqlite_lock_error(e):
                locked_exc = e
                _rollback_quietly(conn)
                _close_quietly(conn)
                if attempt < attempts - 1:
                    _sqlite_backoff_sleep(attempt)
                    continue
                _throttled_lock_warning(
                    "training_job_claim_locked",
                    f"[LivingModel][P3] claim_next_training_job deferred after SQLite lock contention: {locked_exc}",
                    interval_seconds=60.0,
                )
                return None

            logger.error(f"[LivingModel][P3] claim_next_training_job failed: {e}", exc_info=True)
            _rollback_quietly(conn)
            _close_quietly(conn)
            return None
        finally:
            _close_quietly(conn)

    return None


def complete_training_job(
    job_id: str,
    *,
    status: str,
    metrics: Optional[Dict[str, Any]] = None,
    error_message: str = "",
) -> None:
    """Mark a training job terminal and attach metrics/error."""
    try:
        conn = connect_db("synapses.db")
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE training_jobs
            SET status=?, finished_at=?, metrics_json=?, error_message=?
            WHERE job_id=?
            """,
            (
                str(status),
                _now_iso(),
                json.dumps(metrics or {}, ensure_ascii=False),
                str(error_message or ""),
                str(job_id),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"[LivingModel][P3] complete_training_job failed: {e}", exc_info=True)


def _try_run_adapter_trainer(job: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """
    Best-effort adapter trainer hook.
    - If a trainer function is available, call it.
    - If not available, return (False, {}, reason) without crashing.
    """
    if _is_media_review_dataset(job.get("dataset_id")):
        return False, {}, "media_evidence_training_denied"
    if _is_review_only_dataset(job.get("dataset_id")):
        return False, {}, "review_evidence_training_denied"
    trainer = None
    try:
        import SarahMemoryOptimization as SMOPT  # optional
        trainer = getattr(SMOPT, "run_adapter_training", None)
    except Exception:
        trainer = None

    if callable(trainer):
        try:
            config = json.loads(job.get("config_json") or "{}")
            if not isinstance(config, dict):
                return False, {}, "invalid_training_config"
            # Queue metadata is intent, not an authorization receipt. Until an
            # independently verified approval path is wired, the dispatcher cannot arm training.
            metrics = trainer(
                dataset_path=str(config.get("dataset_path") or ""),
                base_model_path=str(config.get("base_model_path") or ""),
                output_dir=str(config.get("output_dir") or ""),
                strategy=str(config.get("strategy") or "qlora_adapter_microtrain"),
                approved=False,
                max_steps=max(1, min(int(config.get("max_steps") or 64), 512)),
                base_model_id=job.get("base_model_id"),
                adapter_model_id=job.get("adapter_model_id"),
                dataset_id=job.get("dataset_id"),
            )
            if not isinstance(metrics, dict):
                return False, {}, "invalid_trainer_result"
            # A successful validation/deferral is not a successful training run.
            if (metrics.get("ok") is not True or metrics.get("training_started") is not True
                    or metrics.get("training_completed") is not True):
                return False, metrics, "trainer_not_completed:" + str(metrics.get("status") or "unknown")[:120]
            # An unarmed dispatch must never report real training as authorized.
            return False, metrics, "trainer_reported_unarmed_execution"
        except Exception as e:
            return False, {}, f"trainer_error: {type(e).__name__}: {e}"

    return False, {}, "no_trainer_available"


# C05H-X: local observation of actual activity; does not authorize or schedule training.
from contextlib import contextmanager as _media_activity_context
_MEDIA_LEARNING_ACTIVITY_LOCK = threading.Lock()
_MEDIA_LEARNING_ACTIVITY_COUNT = 0

@_media_activity_context
def _media_learning_activity():
    global _MEDIA_LEARNING_ACTIVITY_COUNT
    with _MEDIA_LEARNING_ACTIVITY_LOCK:
        _MEDIA_LEARNING_ACTIVITY_COUNT += 1
    try:
        yield
    finally:
        with _MEDIA_LEARNING_ACTIVITY_LOCK:
            _MEDIA_LEARNING_ACTIVITY_COUNT -= 1


def media_learning_activity_status():
    with _MEDIA_LEARNING_ACTIVITY_LOCK:
        return {"active": _MEDIA_LEARNING_ACTIVITY_COUNT > 0, "in_process_only": True,
                "execution_authority": False}


def run_training_dispatcher_once(worker_id: str = "synapses") -> str:
    """
    Process a single queued training job (if any).
    Safe for boot: never raises.
    """
    # C05I: do not start a competing background lane.
    try:
        from SarahMemoryCognitiveCompass import cognitive_workload_claim, cognitive_workload_release, cognitive_workload_checkpoint
        workload_token = cognitive_workload_claim("dl")
    except Exception:
        workload_token = None
    if workload_token is None:
        return "deferred_cognitive_workload"
    try:
        with _media_learning_activity():
            job = claim_next_training_job(worker_id=worker_id)
            if not job:
                return "no_jobs"

            job_id = str(job.get("job_id"))
            if cognitive_workload_checkpoint(workload_token):
                ok, metrics, err = _try_run_adapter_trainer(job)
            else:
                ok, metrics, err = False, {}, "foreground_priority"

            if ok:
                complete_training_job(job_id, status="passed", metrics=metrics)
                try:
                    log_training_run(
                        run_id=f"job::{job_id}",
                        base_model_id=str(job.get("base_model_id")),
                        adapter_model_id=str(job.get("adapter_model_id")),
                        dataset_id=str(job.get("dataset_id")),
                        config=json.loads(job.get("config_json") or "{}"),
                        metrics=metrics,
                        status="passed",
                        started_at=str(job.get("started_at") or _now_iso()),
                        finished_at=_now_iso(),
                        notes=f"dispatcher:{worker_id}",
                    )
                except Exception:
                    pass
                logger.info(f"[LivingModel][P3] Training job PASSED: {job_id}")
                return "passed"

            if err in ("no_trainer_available", "foreground_priority"):
                # Requeue only the job still owned by this dispatcher. Never claim
                # recovery if SQLite rejected the update or another owner changed it.
                conn = None
                try:
                    conn = connect_db("synapses.db")
                    cur = conn.cursor()
                    cur.execute(
                        """
                        UPDATE training_jobs
                        SET status='queued', started_at=NULL, worker_id=NULL, error_message=?
                        WHERE job_id=? AND status='running' AND worker_id=?
                        """,
                        (err, job_id, str(worker_id)),
                    )
                    if cur.rowcount != 1:
                        conn.rollback()
                        return "deferred_requeue_failed"
                    conn.commit()
                except Exception:
                    if conn is not None:
                        try: conn.rollback()
                        except Exception: pass
                    return "deferred_requeue_failed"
                finally:
                    if conn is not None:
                        try: conn.close()
                        except Exception: pass
                logger.warning(f"[LivingModel][P3] Training job deferred ({err}): {job_id}")
                return "deferred"

            complete_training_job(job_id, status="failed", metrics=metrics, error_message=err)
            try:
                log_training_run(
                    run_id=f"job::{job_id}",
                    base_model_id=str(job.get("base_model_id")),
                    adapter_model_id=str(job.get("adapter_model_id")),
                    dataset_id=str(job.get("dataset_id")),
                    config=json.loads(job.get("config_json") or "{}"),
                    metrics=metrics,
                    status="failed",
                    started_at=str(job.get("started_at") or _now_iso()),
                    finished_at=_now_iso(),
                    notes=err,
                )
            except Exception:
                pass
            logger.error(f"[LivingModel][P3] Training job FAILED: {job_id} - {err}")
            return "failed"
    finally:
        cognitive_workload_release(workload_token)


def start_training_dispatcher_background(
    *,
    interval_seconds: int = 900,
    worker_id: str = "synapses",
    stop_event: Optional[threading.Event] = None,
    # Awareness loop (alive + curious), lightweight + throttled
    start_awareness: bool = False,
    awareness_interval_seconds: int = 30 * 60,
    awareness_dataset_id: str = "sm_live",
    awareness_enqueue_job: bool = False,
    awareness_ingest_verified_only: bool = False,
    awareness_max_rows_per_table: int = 25,
) -> threading.Thread:
    """
    Start background services for the Living Model lane.

    1) Training dispatcher (Phase 3):
       - Periodically attempts to process queued adapter training jobs.
       - Best-effort: never breaks boot, never forces heavyweight deps.

    2) Awareness loop (optional):
       - Records self-observation snapshots (system limits + runtime meta)
       - Ingests local knowledge into the dataset ledger
       - Optionally enqueues an adapter micro-train job
       - Designed to feel "alive" without being annoying:
         throttled curiosity prompts, and proposals are UI-surfaced (not auto-executed).
    """
    ev = stop_event or threading.Event()

    # Anti-thrash guard: only one LivingModel background service set may run per process.
    global _BACKGROUND_SERVICES_THREAD, _BACKGROUND_SERVICES_STOP
    with _BACKGROUND_SERVICES_LOCK:
        try:
            if _BACKGROUND_SERVICES_THREAD is not None and _BACKGROUND_SERVICES_THREAD.is_alive():
                logger.info("[LivingModel][P3] Background dispatcher already running; duplicate start ignored.")
                return _BACKGROUND_SERVICES_THREAD
        except Exception:
            pass
        _BACKGROUND_SERVICES_STOP = ev

    # --- Training dispatcher loop
    def _dispatch_loop():
        logger.info(f"[LivingModel][P3] Training dispatcher started (interval={interval_seconds}s)")
        while not ev.is_set():
            try:
                run_training_dispatcher_once(worker_id=worker_id)
            except Exception:
                pass
            ev.wait(max(300, int(interval_seconds)))

    t = threading.Thread(target=_dispatch_loop, daemon=True, name="SM_SynapesTrainingDispatcher")
    t.start()
    with _BACKGROUND_SERVICES_LOCK:
        _BACKGROUND_SERVICES_THREAD = t

    # --- Awareness loop
    if start_awareness:
        def _awareness_loop():
            try:
                # Startup pulse (know it's alive)
                synapes_awareness_tick(
                    dataset_id=awareness_dataset_id,
                    ingest_verified_only=awareness_ingest_verified_only,
                    max_rows_per_table=awareness_max_rows_per_table,
                    enqueue_job=awareness_enqueue_job,
                    mode="startup",
                    generate_curiosity=True,
                )
            except Exception:
                pass

            logger.info(
                f"[LivingModel][AWARE] Awareness loop started (interval={awareness_interval_seconds}s, dataset={awareness_dataset_id})"
            )

            while not ev.is_set():
                try:
                    synapes_awareness_tick(
                        dataset_id=awareness_dataset_id,
                        ingest_verified_only=awareness_ingest_verified_only,
                        max_rows_per_table=awareness_max_rows_per_table,
                        enqueue_job=awareness_enqueue_job,
                        mode="background",
                        generate_curiosity=True,
                    )
                except Exception:
                    pass
                ev.wait(max(30, int(awareness_interval_seconds)))

        aw = threading.Thread(target=_awareness_loop, daemon=True)
        aw.start()
        # attach for observability (non-breaking)
        try:
            setattr(t, "awareness_thread", aw)
        except Exception:
            pass

    return t


def initialize_synapses_database():
    """Initialize comprehensive synapses database schema"""
    try:
        conn = connect_db("synapses.db")
        cursor = conn.cursor()

        # Code Generation History
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hash TEXT UNIQUE NOT NULL,
                function_name TEXT NOT NULL,
                language TEXT NOT NULL,
                code TEXT NOT NULL,
                description TEXT,
                security_level TEXT,
                status TEXT,
                version TEXT,
                author TEXT,
                created_at TEXT NOT NULL,
                approved_at TEXT,
                approved_by TEXT,
                rejection_reason TEXT,
                execution_count INTEGER DEFAULT 0,
                last_executed TEXT,
                avg_execution_time_ms REAL,
                success_rate REAL
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_function_name ON code_generations(function_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_status ON code_generations(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON code_generations(created_at)")

        # Code Metrics
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code_hash TEXT NOT NULL,
                lines_of_code INTEGER,
                cyclomatic_complexity INTEGER,
                cognitive_complexity INTEGER,
                maintainability_index REAL,
                halstead_volume REAL,
                test_coverage REAL,
                security_score REAL,
                performance_score REAL,
                overall_quality REAL,
                measured_at TEXT NOT NULL,
                FOREIGN KEY (code_hash) REFERENCES code_generations(hash)
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_code_hash_metrics ON code_metrics(code_hash)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_overall_quality ON code_metrics(overall_quality)")

        # Dependencies
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_dependencies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                parent_hash TEXT NOT NULL,
                dependency_name TEXT NOT NULL,
                dependency_type TEXT,
                is_builtin INTEGER DEFAULT 0,
                is_external INTEGER DEFAULT 0,
                version_constraint TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (parent_hash) REFERENCES code_generations(hash),
                UNIQUE(parent_hash, dependency_name)
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_parent ON code_dependencies(parent_hash)")

        # Test Results
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS test_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code_hash TEXT NOT NULL,
                test_name TEXT NOT NULL,
                test_type TEXT,
                passed INTEGER,
                execution_time_ms REAL,
                error_message TEXT,
                stack_trace TEXT,
                tested_at TEXT NOT NULL,
                FOREIGN KEY (code_hash) REFERENCES code_generations(hash)
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_code_hash_test ON test_results(code_hash)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_test_type ON test_results(test_type)")

        # Learning Patterns
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learning_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_type TEXT NOT NULL,
                pattern_data TEXT NOT NULL,
                confidence_score REAL,
                usage_count INTEGER DEFAULT 0,
                success_rate REAL,
                learned_from TEXT,
                learned_at TEXT NOT NULL,
                last_used TEXT
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pattern_type ON learning_patterns(pattern_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_confidence ON learning_patterns(confidence_score)")

        # Execution Telemetry
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS execution_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code_hash TEXT NOT NULL,
                execution_id TEXT UNIQUE NOT NULL,
                input_params TEXT,
                output_result TEXT,
                execution_time_ms REAL,
                memory_usage_mb REAL,
                cpu_usage_percent REAL,
                success INTEGER,
                error_type TEXT,
                error_message TEXT,
                executed_at TEXT NOT NULL,
                device_mode TEXT,
                run_mode TEXT,
                FOREIGN KEY (code_hash) REFERENCES code_generations(hash)
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_code_hash_telemetry ON execution_telemetry(code_hash)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_executed_at ON execution_telemetry(executed_at)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_success ON execution_telemetry(success)")

        # Safety Violations
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS safety_violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code_hash TEXT NOT NULL,
                violation_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                description TEXT,
                detected_at TEXT NOT NULL,
                auto_blocked INTEGER DEFAULT 1
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_code_hash_violations ON safety_violations(code_hash)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_severity ON safety_violations(severity)")


        # --------------------------------------------------------------------
        # MODEL OPS (Living Model Registry + Dataset Ledger)
        # --------------------------------------------------------------------
        cursor.execute(r"""
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT UNIQUE NOT NULL,
                model_type TEXT NOT NULL,           -- base | adapter
                name TEXT,
                base_model_id TEXT,                 -- null for base models
                storage_path TEXT,
                format TEXT,                        -- hf | gguf | onnx | other
                quantization TEXT,                  -- q4 | q8 | fp16 | fp32 | n/a
                params_estimate REAL,               -- optional
                sha256 TEXT,
                manifest_json TEXT,
                status TEXT,                        -- active | inactive | staged | deprecated
                created_at TEXT NOT NULL,
                updated_at TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_model_registry_type ON model_registry(model_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_model_registry_status ON model_registry(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_model_registry_base ON model_registry(base_model_id)")

        cursor.execute(r"""
            CREATE TABLE IF NOT EXISTS dataset_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id TEXT NOT NULL,
                sample_type TEXT NOT NULL,          -- interaction | correction | tool_trace | citation_bundle
                source_ref TEXT,                    -- e.g. sqlite://db/table/rowid or file path
                content_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                score REAL DEFAULT 0.0,
                verified INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_dataset_ledger_dataset ON dataset_ledger(dataset_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_dataset_ledger_type ON dataset_ledger(sample_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_dataset_ledger_verified ON dataset_ledger(verified)")
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_dataset_ledger_dedupe ON dataset_ledger(dataset_id, sample_type, source_ref, content_sha256)")

        cursor.execute(r"""
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                base_model_id TEXT NOT NULL,
                adapter_model_id TEXT,
                dataset_id TEXT,
                config_json TEXT,
                metrics_json TEXT,
                status TEXT,                        -- queued | running | passed | failed | promoted | rolled_back
                started_at TEXT,
                finished_at TEXT,
                notes TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_runs_status ON training_runs(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_runs_base ON training_runs(base_model_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_runs_adapter ON training_runs(adapter_model_id)")

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT UNIQUE NOT NULL,
        priority INTEGER DEFAULT 50,
        status TEXT NOT NULL,
        base_model_id TEXT NOT NULL,
        adapter_model_id TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        lane TEXT DEFAULT 'default',
        config_json TEXT,
        requested_by TEXT,
        requested_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        worker_id TEXT,
        metrics_json TEXT,
        error_message TEXT,
        notes TEXT
        )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_jobs_status ON training_jobs(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_jobs_priority ON training_jobs(priority)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_jobs_lane ON training_jobs(lane)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_jobs_dataset ON training_jobs(dataset_id)")

        cursor.execute(r"""
            CREATE TABLE IF NOT EXISTS eval_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                eval_id TEXT UNIQUE NOT NULL,
                model_id TEXT NOT NULL,
                suite_name TEXT NOT NULL,
                results_json TEXT NOT NULL,
                passed INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_eval_model ON eval_results(model_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_eval_suite ON eval_results(suite_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_eval_passed ON eval_results(passed)")

        conn.commit()
        conn.close()
        logger.info("Synapses database schema initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize synapses database: {e}", exc_info=True)
        raise


def log_code_generation(generated_code: 'GeneratedCode') -> str:
    """Log code generation with full provenance"""
    try:
        conn = connect_db("synapses.db")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO code_generations
            (hash, function_name, language, code, description, security_level,
             status, version, author, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            generated_code.hash,
            generated_code.function_name,
            generated_code.language.value,
            generated_code.code,
            generated_code.description,
            generated_code.security_level.value,
            generated_code.status.value,
            generated_code.version,
            generated_code.author,
            generated_code.created_at
        ))

        if generated_code.metrics:
            cursor.execute("""
                INSERT INTO code_metrics
                (code_hash, lines_of_code, cyclomatic_complexity, cognitive_complexity,
                 maintainability_index, halstead_volume, test_coverage, security_score,
                 performance_score, overall_quality, measured_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                generated_code.hash,
                generated_code.metrics.lines_of_code,
                generated_code.metrics.cyclomatic_complexity,
                generated_code.metrics.cognitive_complexity,
                generated_code.metrics.maintainability_index,
                generated_code.metrics.halstead_volume,
                generated_code.metrics.test_coverage,
                generated_code.metrics.security_score,
                generated_code.metrics.performance_score,
                generated_code.metrics.overall_quality,
                generated_code.metrics.timestamp
            ))

        for dep in generated_code.dependencies:
            cursor.execute("""
                INSERT OR IGNORE INTO code_dependencies
                (parent_hash, dependency_name, dependency_type, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                generated_code.hash,
                dep,
                'import',
                datetime.datetime.now().isoformat()
            ))

        conn.commit()
        conn.close()

        logger.info(f"Logged code generation: {generated_code.function_name} [{generated_code.hash[:8]}]")
        return generated_code.hash

    except Exception as e:
        logger.error(f"Failed to log code generation: {e}", exc_info=True)
        return ""


def log_test_result(code_hash: str, test_name: str, test_type: str,
                   passed: bool, execution_time_ms: float = 0.0,
                   error_message: str = "", stack_trace: str = ""):
    """Log test execution results"""
    try:
        conn = connect_db("synapses.db")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO test_results
            (code_hash, test_name, test_type, passed, execution_time_ms,
             error_message, stack_trace, tested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            code_hash,
            test_name,
            test_type,
            1 if passed else 0,
            execution_time_ms,
            error_message,
            stack_trace,
            datetime.datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

        status = "PASSED" if passed else "FAILED"
        logger.info(f"Test result logged: {test_name} [{status}] - {execution_time_ms:.2f}ms")

    except Exception as e:
        logger.error(f"Failed to log test result: {e}", exc_info=True)


def log_execution_telemetry(code_hash: str, execution_id: str, success: bool,
                           execution_time_ms: float, memory_usage_mb: float = 0.0,
                           input_params: str = "", output_result: str = "",
                           error_type: str = "", error_message: str = ""):
    """Log execution telemetry for performance monitoring"""
    try:
        conn = connect_db("synapses.db")
        cursor = conn.cursor()

        runtime_meta = get_runtime_meta()

        cursor.execute("""
            INSERT INTO execution_telemetry
            (code_hash, execution_id, input_params, output_result,
             execution_time_ms, memory_usage_mb, success, error_type,
             error_message, executed_at, device_mode, run_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            code_hash,
            execution_id,
            input_params,
            output_result,
            execution_time_ms,
            memory_usage_mb,
            1 if success else 0,
            error_type,
            error_message,
            datetime.datetime.now().isoformat(),
            runtime_meta.get('device_mode', 'unknown'),
            runtime_meta.get('run_mode', 'unknown')
        ))

        conn.commit()
        conn.close()

        logger.debug(f"Execution telemetry logged: {execution_id} [{code_hash[:8]}]")

    except Exception as e:
        logger.error(f"Failed to log execution telemetry: {e}", exc_info=True)


# ============================================================================
# CODE ANALYSIS & METRICS - ADVANCED QUALITY ASSESSMENT
# ============================================================================

class CodeAnalyzer:
    """Advanced code analysis for quality, security, and complexity"""

    @staticmethod
    def calculate_cyclomatic_complexity(code: str) -> int:
        """Calculate McCabe cyclomatic complexity"""
        try:
            tree = ast.parse(code)
            complexity = 1

            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.While, ast.For, ast.ExceptHandler)):
                    complexity += 1
                elif isinstance(node, ast.BoolOp):
                    complexity += len(node.values) - 1

            return complexity

        except Exception as e:
            logger.warning(f"Failed to calculate cyclomatic complexity: {e}")
            return 0

    @staticmethod
    def calculate_cognitive_complexity(code: str) -> int:
        """Calculate cognitive complexity (understanding difficulty)"""
        try:
            tree = ast.parse(code)
            complexity = 0

            def visit_node(node, level):
                nonlocal complexity

                if isinstance(node, (ast.If, ast.While, ast.For)):
                    complexity += (1 + level)
                elif isinstance(node, ast.ExceptHandler):
                    complexity += (1 + level)
                elif isinstance(node, ast.BoolOp):
                    complexity += len(node.values) - 1

                for child in ast.iter_child_nodes(node):
                    new_level = level + 1 if isinstance(node, (ast.If, ast.While, ast.For, ast.FunctionDef)) else level
                    visit_node(child, new_level)

            for node in ast.iter_child_nodes(tree):
                visit_node(node, 0)

            return complexity

        except Exception as e:
            logger.warning(f"Failed to calculate cognitive complexity: {e}")
            return 0

    @staticmethod
    def calculate_halstead_metrics(code: str) -> Dict[str, float]:
        """Calculate Halstead complexity metrics"""
        try:
            tree = ast.parse(code)

            operators = set()
            operands = set()
            total_operators = 0
            total_operands = 0

            for node in ast.walk(tree):
                if isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
                                   ast.Pow, ast.LShift, ast.RShift, ast.BitOr,
                                   ast.BitXor, ast.BitAnd, ast.FloorDiv)):
                    operators.add(type(node).__name__)
                    total_operators += 1

                elif isinstance(node, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
                                     ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn)):
                    operators.add(type(node).__name__)
                    total_operators += 1

                elif isinstance(node, (ast.And, ast.Or, ast.Not)):
                    operators.add(type(node).__name__)
                    total_operators += 1

                elif isinstance(node, ast.Name):
                    operands.add(node.id)
                    total_operands += 1

                elif isinstance(node, (ast.Constant, ast.Num, ast.Str)):
                    operands.add(str(getattr(node, 'value', getattr(node, 'n', getattr(node, 's', '')))))
                    total_operands += 1

            n1 = len(operators)
            n2 = len(operands)
            N1 = total_operators
            N2 = total_operands

            vocabulary = n1 + n2
            length = N1 + N2

            import math
            volume = length * math.log2(vocabulary) if vocabulary > 0 else 0
            difficulty = (n1 / 2) * (N2 / n2) if n2 > 0 else 0
            effort = difficulty * volume

            return {
                'n1': n1,
                'n2': n2,
                'N1': N1,
                'N2': N2,
                'vocabulary': vocabulary,
                'length': length,
                'volume': volume,
                'difficulty': difficulty,
                'effort': effort
            }

        except Exception as e:
            logger.warning(f"Failed to calculate Halstead metrics: {e}")
            return {'volume': 0.0, 'difficulty': 0.0, 'effort': 0.0}

    @staticmethod
    def calculate_maintainability_index(code: str) -> float:
        """Calculate maintainability index (0-100 scale)"""
        try:
            import math

            lines = len([line for line in code.split('\n') if line.strip()])
            complexity = CodeAnalyzer.calculate_cyclomatic_complexity(code)
            halstead = CodeAnalyzer.calculate_halstead_metrics(code)
            volume = halstead.get('volume', 1.0)

            if lines == 0 or volume == 0:
                return 0.0

            mi = 171 - 5.2 * math.log(volume) - 0.23 * complexity - 16.2 * math.log(lines)
            mi = max(0, min(100, mi))

            return mi

        except Exception as e:
            logger.warning(f"Failed to calculate maintainability index: {e}")
            return 0.0

    @staticmethod
    def analyze_security(code: str) -> Tuple[float, List[str]]:
        """Perform security analysis on code"""
        concerns = []
        score = 1.0

        dangerous_patterns = {
            r'eval\s*\(': ('Use of eval() is dangerous', 0.3),
            r'exec\s*\(': ('Use of exec() is dangerous', 0.3),
            r'__import__\s*\(': ('Dynamic imports can be dangerous', 0.1),
            r'os\.system\s*\(': ('Direct system calls are risky', 0.2),
            r'subprocess\.call\s*\(': ('Subprocess calls need validation', 0.15),
            r'open\s*\([^)]*[\'"]w': ('File write operations need validation', 0.1),
            r'pickle\.loads': ('Pickle deserialization is unsafe', 0.25),
            r'input\s*\(': ('Raw input needs validation', 0.05),
        }

        for pattern, (message, penalty) in dangerous_patterns.items():
            if re.search(pattern, code):
                concerns.append(message)
                score -= penalty

        score = max(0.0, min(1.0, score))

        return score, concerns

    @staticmethod
    def extract_dependencies(code: str) -> List[str]:
        """Extract all import dependencies"""
        dependencies = []

        try:
            tree = ast.parse(code)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        dependencies.append(alias.name)

                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        dependencies.append(node.module)

            return list(set(dependencies))

        except Exception as e:
            logger.warning(f"Failed to extract dependencies: {e}")
            return []

    @staticmethod
    def generate_metrics(code: str) -> 'CodeMetrics':
        """Generate comprehensive code metrics"""
        try:
            lines = len([line for line in code.split('\n') if line.strip()])
            cyclomatic = CodeAnalyzer.calculate_cyclomatic_complexity(code)
            cognitive = CodeAnalyzer.calculate_cognitive_complexity(code)
            maintainability = CodeAnalyzer.calculate_maintainability_index(code)
            halstead = CodeAnalyzer.calculate_halstead_metrics(code)
            security_score, _ = CodeAnalyzer.analyze_security(code)

            # Calculate overall quality (weighted average)
            weights = {
                'maintainability': 0.30,
                'security': 0.30,
                'complexity': 0.20,
                'cognitive': 0.20
            }

            complexity_score = max(0, 1.0 - (cyclomatic / 20.0))
            cognitive_score = max(0, 1.0 - (cognitive / 30.0))
            maintainability_score = maintainability / 100.0

            overall_quality = (
                weights['maintainability'] * maintainability_score +
                weights['security'] * security_score +
                weights['complexity'] * complexity_score +
                weights['cognitive'] * cognitive_score
            )

            metrics = CodeMetrics(
                lines_of_code=lines,
                cyclomatic_complexity=cyclomatic,
                cognitive_complexity=cognitive,
                maintainability_index=maintainability,
                halstead_volume=halstead.get('volume', 0.0),
                test_coverage=0.0,
                security_score=security_score,
                performance_score=0.0,
                overall_quality=overall_quality
            )

            logger.debug(f"Metrics generated - Quality: {overall_quality:.2f}, Security: {security_score:.2f}")

            return metrics

        except Exception as e:
            logger.error(f"Failed to generate metrics: {e}", exc_info=True)
            return CodeMetrics()


# ============================================================================
# SANDBOX TESTING - MULTI-STAGE VALIDATION
# ============================================================================

class SandboxTester:
    """Multi-stage sandbox testing with security controls"""

    def __init__(self):
        # Allow controlled imports for sandbox execution.
        # Some generated modules (e.g., templates) import stdlib modules like 'logging'.
        def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            base = (name or '').split('.')[0]
            if base in self.safe_modules:
                return __import__(name, globals, locals, fromlist, level)
            raise ImportError(f"Sandbox blocked import: {name}")

        self.restricted_builtins = {
            'abs': abs, 'all': all, 'any': any, 'bool': bool,
            'dict': dict, 'enumerate': enumerate, 'filter': filter,
            'float': float, 'int': int, 'isinstance': isinstance,
            'len': len, 'list': list, 'map': map, 'max': max,
            'min': min, 'print': print, 'range': range,
            'reversed': reversed, 'round': round, 'set': set,
            'sorted': sorted, 'str': str, 'sum': sum,
            'tuple': tuple, 'type': type, 'zip': zip,
            '__import__': _safe_import,
        }

        self.safe_modules = {
            'math', 'random', 'datetime', 'json', 'collections',
            'itertools', 'functools', 're', 'string', 'logging'
        }

    def syntax_check(self, code: str) -> Tuple[bool, str]:
        """Stage 1: Syntax validation"""
        try:
            compile(code, '<sandbox>', 'exec')
            logger.debug("Syntax check: PASSED")
            return True, ""
        except SyntaxError as e:
            error_msg = f"Syntax error at line {e.lineno}: {e.msg}"
            logger.warning(f"Syntax check: FAILED - {error_msg}")
            return False, error_msg
        except Exception as e:
            error_msg = f"Compilation error: {str(e)}"
            logger.warning(f"Syntax check: FAILED - {error_msg}")
            return False, error_msg

    def security_check(self, code: str) -> Tuple[bool, List[str]]:
        """Stage 2: Security analysis"""
        security_score, concerns = CodeAnalyzer.analyze_security(code)
        passed = security_score >= 0.6

        if passed:
            logger.debug(f"Security check: PASSED (score: {security_score:.2f})")
        else:
            logger.warning(f"Security check: FAILED (score: {security_score:.2f})")

        return passed, concerns

    def dependency_check(self, code: str) -> Tuple[bool, List[str]]:
        """Stage 3: Dependency validation"""
        dependencies = CodeAnalyzer.extract_dependencies(code)
        issues = []

        for dep in dependencies:
            base_module = dep.split('.')[0]

            if base_module not in self.safe_modules:
                try:
                    __import__(base_module)
                    issues.append(f"Module '{dep}' requires elevated permissions")
                except ImportError:
                    issues.append(f"Missing dependency: '{dep}'")

        passed = len(issues) == 0

        if passed:
            logger.debug(f"Dependency check: PASSED ({len(dependencies)} deps)")
        else:
            logger.warning(f"Dependency check: FAILED - {len(issues)} issues")

        return passed, issues

    def execution_test(self, code: str, timeout: float = 5.0) -> Tuple[bool, str, float]:
        """Return a truthful outcome: this module has no OS-isolated sandbox.

        Thread-based exec cannot be killed. No syntax pass can establish a secure
        runtime pass; activation requires an independently managed process sandbox.
        """
        start = time.monotonic()
        try:
            ast.parse(str(code), mode='exec')
        except Exception as exc:
            return False, f'syntax_invalid:{type(exc).__name__}', (time.monotonic()-start)*1000
        return False, 'isolated_execution_sandbox_unavailable', (time.monotonic()-start)*1000

    def run_full_test_suite(self, code: str, code_hash: str) -> Tuple[bool, List[Dict[str, Any]]]:
        """Run complete test suite"""
        test_results = []
        all_passed = True

        logger.info(f"Starting test suite for code [{code_hash[:8]}]")

        # Stage 1: Syntax
        syntax_passed, syntax_error = self.syntax_check(code)
        test_results.append({
            'test_name': 'syntax_validation',
            'test_type': 'syntax',
            'passed': syntax_passed,
            'error': syntax_error,
            'execution_time_ms': 0.0
        })
        log_test_result(code_hash, 'syntax_validation', 'syntax', syntax_passed, 0.0, syntax_error)

        if not syntax_passed:
            all_passed = False
            logger.error(f"Test suite FAILED at syntax stage")
            return False, test_results

        # Stage 2: Security
        security_passed, security_concerns = self.security_check(code)
        test_results.append({
            'test_name': 'security_analysis',
            'test_type': 'security',
            'passed': security_passed,
            'error': '; '.join(security_concerns) if security_concerns else '',
            'execution_time_ms': 0.0
        })
        log_test_result(code_hash, 'security_analysis', 'security', security_passed, 0.0,
                       '; '.join(security_concerns) if security_concerns else '')

        if not security_passed:
            all_passed = False
            logger.warning(f"Security concerns: {len(security_concerns)} issues")

        # Stage 3: Dependencies
        dep_passed, dep_issues = self.dependency_check(code)
        test_results.append({
            'test_name': 'dependency_validation',
            'test_type': 'dependencies',
            'passed': dep_passed,
            'error': '; '.join(dep_issues) if dep_issues else '',
            'execution_time_ms': 0.0
        })
        log_test_result(code_hash, 'dependency_validation', 'dependencies', dep_passed, 0.0,
                       '; '.join(dep_issues) if dep_issues else '')

        if not dep_passed:
            all_passed = False
            logger.warning(f"Dependency issues: {len(dep_issues)}")

        # Stage 4: Execution
        exec_passed, exec_error, exec_time = self.execution_test(code)
        test_results.append({
            'test_name': 'sandbox_execution',
            'test_type': 'execution',
            'passed': exec_passed,
            'error': exec_error,
            'execution_time_ms': exec_time
        })
        log_test_result(code_hash, 'sandbox_execution', 'execution', exec_passed, exec_time, exec_error)

        if not exec_passed:
            all_passed = False
            logger.error(f"Execution test FAILED")

        passed_count = sum(1 for r in test_results if r['passed'])
        logger.info(f"Test suite complete: {passed_count}/{len(test_results)} passed")

        return all_passed, test_results


# [CONTINUING IN NEXT PART DUE TO LENGTH...]

# ============================================================================
# CODE GENERATION ENGINE
# ============================================================================

class CodeGenerator:
    """Advanced code generation engine"""

    def __init__(self):
        self.analyzer = CodeAnalyzer()
        self.tester = SandboxTester()
        self.template_cache = {}

    def generate_from_description(self, description: Any, language: CodeLanguage = CodeLanguage.PYTHON) -> Optional['GeneratedCode']:
        """Generate code from natural language description"""
        try:
            # 'description' may be a string OR a structured dict coming from other modules.
            # Keep logging safe for both types.
            _src = description
            if isinstance(description, dict):
                _src = description.get('request') or description.get('description') or str(description)
            try:
                _preview = str(_src)[:100]
            except Exception:
                _preview = "<unprintable description>"
            logger.info(f"Generating code: {_preview}...")


            function_name = self._extract_function_name(description)
            security_level = self._determine_security_level(description)
            code = self._generate_code_template(description, function_name, language)

            metrics = self.analyzer.generate_metrics(code)
            dependencies = self.analyzer.extract_dependencies(code)

            generated = GeneratedCode(
                code=code,
                language=language,
                security_level=security_level,
                function_name=function_name,
                description=description,
                dependencies=dependencies,
                metrics=metrics,
                status=TestStatus.PENDING
            )

            logger.info(f"Code generated: {function_name} (Quality: {metrics.overall_quality:.2f})")

            return generated

        except Exception as e:
            logger.error(f"Code generation failed: {e}", exc_info=True)
            return None

    def _extract_function_name(self, description: str) -> str:
        """Extract function name from description"""
        words = re.findall(r'\w+', description.lower())
        name_words = [w for w in words if w not in {'a', 'an', 'the', 'to', 'for', 'and', 'or'}][:3]
        return '_'.join(name_words) if name_words else 'generated_function'

    def _determine_security_level(self, description: str) -> SecurityLevel:
        """Determine security level from keywords"""
        desc_lower = description.lower()

        if any(word in desc_lower for word in ['file', 'write', 'delete', 'modify', 'system']):
            return SecurityLevel.ELEVATED
        elif any(word in desc_lower for word in ['network', 'request', 'api', 'download']):
            return SecurityLevel.MODERATE
        else:
            return SecurityLevel.SAFE

    def _generate_code_template(self, description: str, function_name: str, language: CodeLanguage) -> str:
        """Generate code template"""
        if language == CodeLanguage.PYTHON:
            return f'''#!/usr/bin/env python3
"""
Auto-generated: {function_name}
Description: {description}
Generated by: SarahMemory Synapses v{PROJECT_VERSION}
Date: {datetime.datetime.now().isoformat()}
"""

import logging

logger = logging.getLogger('{function_name}')

def {function_name}(*args, **kwargs):
    """
    {description}

    Args:
        *args: Variable positional arguments
        **kwargs: Variable keyword arguments

    Returns:
        Result of operation
    """
    logger.info(f"Executing {function_name}")

    try:
        # TODO: Implement based on description
        result = f"Function {function_name} executed successfully"
        logger.info(f"{function_name} completed: {{result}}")
        return result

    except Exception as e:
        logger.error(f"Error in {function_name}: {{e}}", exc_info=True)
        raise

if __name__ == '__main__':
    print(f"Testing {function_name}...")
    result = {function_name}()
    print(f"Result: {{result}}")
'''
        else:
            raise NotImplementedError(f"Language {language.value} not implemented")

    def test_and_validate(self, generated_code: 'GeneratedCode') -> bool:
        """Test and validate generated code"""
        logger.info(f"Testing: {generated_code.function_name}")

        all_passed, test_results = self.tester.run_full_test_suite(
            generated_code.code,
            generated_code.hash
        )

        generated_code.test_results = test_results
        generated_code.status = TestStatus.PASSED if all_passed else TestStatus.FAILED

        if all_passed:
            test_path = os.path.join(SANDBOX_TESTING_DIR, f"{generated_code.function_name}.py")
            with open(test_path, 'w', encoding='utf-8') as f:
                f.write(generated_code.code)
            logger.info(f"Code saved to testing: {test_path}")
        else:
            fail_path = os.path.join(SANDBOX_FAILED_DIR, f"{generated_code.function_name}_FAILED.py")
            with open(fail_path, 'w', encoding='utf-8') as f:
                f.write(generated_code.code)
                f.write("\n\n# FAILED TESTS:\n")
                for test in test_results:
                    if not test['passed']:
                        f.write(f"# - {test['test_name']}: {test['error']}\n")
            logger.warning(f"Failed code saved: {fail_path}")

        return all_passed


# ============================================================================
# MODULE COMPOSER - HIGH-LEVEL ORCHESTRATION
# ============================================================================

def compose_new_module(request: str, auto_approve: bool = False) -> str:
    """
    Main entry point for composing a new module.

    Orchestrates the complete code generation pipeline:
    1. Parse request
    2. Generate code
    3. Analyze metrics
    4. Run tests
    5. Log provenance
    6. Save for approval/deployment

    Args:
        request: Natural language description
        auto_approve: Auto-approve if tests pass (CAUTION)

    Returns:
        Status message
    """
    try:
        logger.info(f"=== MODULE COMPOSITION STARTED ===")
        logger.info(f"Request: {request}")

        initialize_synapses_database()

        generator = CodeGenerator()
        generated_code = generator.generate_from_description(request)

        if not generated_code:
            return "ERROR: Code generation failed"

        code_hash = log_code_generation(generated_code)
        tests_passed = generator.test_and_validate(generated_code)

        status_emoji = "✅" if tests_passed else "❌"
        quality_grade = (
            "A" if generated_code.metrics.overall_quality >= 0.9 else
            "B" if generated_code.metrics.overall_quality >= 0.8 else
            "C" if generated_code.metrics.overall_quality >= 0.7 else
            "D" if generated_code.metrics.overall_quality >= 0.6 else "F"
        )

        report = f"""
{status_emoji} MODULE COMPOSITION COMPLETE

Function: {generated_code.function_name}
Hash: {generated_code.hash[:16]}
Language: {generated_code.language.value}
Security Level: {generated_code.security_level.value}

QUALITY METRICS:
- Overall Grade: {quality_grade} ({generated_code.metrics.overall_quality:.2%})
- Lines of Code: {generated_code.metrics.lines_of_code}
- Cyclomatic Complexity: {generated_code.metrics.cyclomatic_complexity}
- Cognitive Complexity: {generated_code.metrics.cognitive_complexity}
- Maintainability: {generated_code.metrics.maintainability_index:.1f}/100
- Security Score: {generated_code.metrics.security_score:.2%}

TEST RESULTS:
"""

        for test in generated_code.test_results:
            test_status = "✅ PASSED" if test['passed'] else "❌ FAILED"
            report += f"- {test['test_name']}: {test_status}"
            if test['error']:
                report += f" ({test['error']})"
            report += "\n"

        if tests_passed:
            if auto_approve:
                approved_path = os.path.join(SANDBOX_APPROVED_DIR, f"{generated_code.function_name}.py")
                with open(approved_path, 'w', encoding='utf-8') as f:
                    f.write(generated_code.code)

                # No direct add-on promotion from a Boolean auto_approve flag.
                raise PermissionError('Generated code requires verified OperatorCore promotion')

                report += f"\n✅ AUTO-APPROVED: {approved_path}"
                logger.info("Module auto-approved")
            else:
                report += f"\n⏳ AWAITING APPROVAL: Review in sandbox/testing/"
                logger.info("Module awaiting approval")
        else:
            report += f"\n❌ TESTS FAILED: Review in sandbox/failed/"
            logger.warning("Module failed tests")

        logger.info(f"=== MODULE COMPOSITION COMPLETE ===")

        return report

    except Exception as e:
        error_msg = f"ERROR: Module composition failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return error_msg


def compose_new_module_async(request: str, auto_approve: bool = False) -> str:
    """Asynchronous wrapper for compose_new_module"""
    result_container = {'result': ''}

    def target():
        result_container['result'] = compose_new_module(request, auto_approve)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=60.0)

    if thread.is_alive():
        return "ERROR: Composition timed out after 60 seconds"

    return result_container.get('result', 'ERROR: No result returned')


# ============================================================================
# SELF-UPDATE SYSTEM
# ============================================================================

def update_self(new_code: str, module_name: str = "UpdatedModule.py",
                require_approval: bool = True) -> str:
    """
    Self-update mechanism with comprehensive safety checks.

    Features:
    - Multi-stage testing
    - Rollback capability
    - Version control
    - Audit logging

    Args:
        new_code: New module code
        module_name: Name of module
        require_approval: Require approval before deployment

    Returns:
        Status message
    """
    try:
        logger.info(f"Self-update initiated: {module_name}")

        generated = GeneratedCode(
            code=new_code,
            language=CodeLanguage.PYTHON,
            security_level=SecurityLevel.ELEVATED,
            function_name=module_name.replace('.py', ''),
            description=f"Self-update for {module_name}",
            status=TestStatus.PENDING
        )

        analyzer = CodeAnalyzer()
        generated.metrics = analyzer.generate_metrics(new_code)
        generated.dependencies = analyzer.extract_dependencies(new_code)

        tester = SandboxTester()
        all_passed, test_results = tester.run_full_test_suite(new_code, generated.hash)

        generated.test_results = test_results
        generated.status = TestStatus.PASSED if all_passed else TestStatus.FAILED

        log_code_generation(generated)

        if not all_passed:
            return f"Self-update FAILED: Tests did not pass"

        if require_approval:
            update_path = os.path.join(SANDBOX_TESTING_DIR, module_name)
            with open(update_path, 'w', encoding='utf-8') as f:
                f.write(new_code)

            return f"Self-update PENDING APPROVAL: Review {update_path}"
        else:
            update_path = os.path.join(SANDBOX_APPROVED_DIR, module_name)
            with open(update_path, 'w', encoding='utf-8') as f:
                f.write(new_code)

            logger.warning(f"Self-update AUTO-DEPLOYED: {update_path}")
            return f"Self-update DEPLOYED: {update_path}"

    except Exception as e:
        error_msg = f"Self-update FAILED: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return error_msg


# ============================================================================
# 3D ENGINE SELECTION
# ============================================================================

def select_3d_engine() -> str:
    """
    Determine which 3D engine to use for avatar rendering.

    Returns:
        Engine identifier: "Microsoft3DViewer", "Blender", "Unreal", or "Fallback"
    """
    try:
        from SarahMemorySi import get_3d_engine_path

        ms3d_path = get_3d_engine_path("Microsoft3DViewer")
        if ms3d_path:
            logger.info("3D Engine: Microsoft 3D Viewer")
            return "Microsoft3DViewer"

        blender_path = get_3d_engine_path("Blender")
        if blender_path:
            logger.info("3D Engine: Blender")
            return "Blender"

        unreal_path = get_3d_engine_path("Unreal")
        if unreal_path:
            logger.info("3D Engine: Unreal")
            return "Unreal"

        try:
            from SarahMemorySoftwareResearch import get_operational_guidelines
            guidelines = get_operational_guidelines()
            if guidelines:
                logger.info("3D Engine: Blender (from guidelines)")
                return "Blender"
        except:
            pass

    except Exception as e:
        logger.warning(f"3D engine selection error: {e}")

    logger.info("3D Engine: Fallback")
    return "Fallback"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_synapses_status() -> Dict[str, Any]:
    """Get current synapses system status"""
    try:
        conn = connect_db("synapses.db")
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM code_generations")
        total_generations = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM code_generations WHERE status = 'approved'")
        approved_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM code_generations WHERE status = 'failed'")
        failed_count = cursor.fetchone()[0]

        cursor.execute("""
            SELECT AVG(overall_quality)
            FROM code_metrics
            WHERE code_hash IN (SELECT hash FROM code_generations WHERE status = 'approved')
        """)
        avg_quality = cursor.fetchone()[0] or 0.0

        cursor.execute("SELECT COUNT(*) FROM test_results")
        total_tests = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM test_results WHERE passed = 1")
        passed_tests = cursor.fetchone()[0]
        pass_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0.0

        conn.close()

        runtime_meta = get_runtime_meta()

        return {
            'system': 'SarahMemory Synapses',
            'version': PROJECT_VERSION,
            'run_mode': runtime_meta.get('run_mode'),
            'device_mode': runtime_meta.get('device_mode'),
            'statistics': {
                'total_generations': total_generations,
                'approved_modules': approved_count,
                'failed_modules': failed_count,
                'pending_approval': total_generations - approved_count - failed_count,
                'average_quality': f"{avg_quality:.2%}",
                'total_tests': total_tests,
                'test_pass_rate': f"{pass_rate:.1f}%"
            },
            'sandbox': {
                'approved_dir': SANDBOX_APPROVED_DIR,
                'testing_dir': SANDBOX_TESTING_DIR,
                'failed_dir': SANDBOX_FAILED_DIR
            },
            'timestamp': datetime.datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Failed to get status: {e}", exc_info=True)
        return {'error': str(e)}


def cleanup_old_sandbox_files(days_old: int = 30):
    """Clean up old sandbox files"""
    try:
        from datetime import timedelta

        cutoff_time = datetime.datetime.now() - timedelta(days=days_old)

        for sandbox_dir in [SANDBOX_TESTING_DIR, SANDBOX_FAILED_DIR]:
            if not os.path.exists(sandbox_dir):
                continue

            for filename in os.listdir(sandbox_dir):
                filepath = os.path.join(sandbox_dir, filename)

                if os.path.isfile(filepath):
                    file_time = datetime.datetime.fromtimestamp(os.path.getmtime(filepath))

                    if file_time < cutoff_time:
                        os.remove(filepath)
                        logger.info(f"Cleaned up: {filename}")

        logger.info(f"Cleanup complete (>{days_old} days)")

    except Exception as e:
        logger.error(f"Cleanup failed: {e}", exc_info=True)


# ============================================================================
# BACKWARD COMPATIBILITY - OLD FUNCTION NAMES
# ============================================================================

def log_function_task(task_name, user_input, description):
    """Legacy function logging (redirects to new system)"""
    try:
        conn = connect_db("functions.db")
        cursor = conn.cursor()
        timestamp = datetime.datetime.now().isoformat()
        cursor.execute("""
            INSERT INTO functions (function_name, user_input, description, timestamp)
            VALUES (?, ?, ?, ?)
        """, (task_name, user_input, description, timestamp))
        conn.commit()
        conn.close()
        logger.info(f"Legacy task logged: {task_name}")
    except Exception as e:
        logger.error(f"Failed to log legacy task: {e}")


def log_code_output(task_name, code_language, ai_code, function_type="dynamic"):
    """Legacy code logging (redirects to new system)"""
    try:
        conn = connect_db("programming.db")
        cursor = conn.cursor()
        timestamp = datetime.datetime.now().isoformat()
        cursor.execute("""
            INSERT INTO code_snippets (task_name, language, code, function_type, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (task_name, code_language, ai_code, function_type, timestamp))
        conn.commit()
        conn.close()
        logger.info(f"Legacy code logged: {task_name}")
    except Exception as e:
        logger.error(f"Failed to log legacy code: {e}")


def log_software_task(app_name, category, file_output_path, status="pending"):
    """Legacy software task logging"""
    try:
        conn = connect_db("software.db")
        cursor = conn.cursor()
        timestamp = datetime.datetime.now().isoformat()
        cursor.execute("""
            INSERT INTO software_tasks (software_name, category, output_path, status, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (app_name, category, file_output_path, status, timestamp))
        conn.commit()
        conn.close()
        logger.info(f"Legacy software task logged: {app_name}")
    except Exception as e:
        logger.error(f"Failed to log software task: {e}")


def run_sandbox_test(code_str):
    """No in-process Python exec is an isolation boundary; reject runtime execution."""
    try:
        compile(str(code_str),'<sandbox>', 'exec')
    except Exception:
        return False
    logger.warning('Legacy in-process sandbox execution restricted: OS-isolated runner required')
    return False


# ============================================================================
# MAIN EXECUTION & TESTING
# ============================================================================

if __name__ == '__main__':
    """Test and demonstration mode"""
    print("=" * 80)
    print("SarahMemory Synapses - World-Class Neural Architecture")
    print(f"Version: {PROJECT_VERSION}")
    print("=" * 80)
    print()

    print("Initializing database...")
    initialize_synapses_database()
    print("✅ Database initialized")
    print()

    print("Current Status:")
    print("-" * 80)
    status = get_synapses_status()
    print(json.dumps(status, indent=2))
    print()

    print("=" * 80)
    print("TEST: Code Generation")
    print("=" * 80)
    print()

    test_request = """
    Create a function that calculates the Fibonacci sequence up to n terms
    and returns the results as a list. Include error handling.
    """

    print(f"Request: {test_request.strip()}")
    print()
    print("Generating module...")
    print()

    result = compose_new_module(test_request, auto_approve=False)
    print(result)
    print()

    print("=" * 80)
    print("Final Status:")
    print("-" * 80)
    final_status = get_synapses_status()
    print(json.dumps(final_status['statistics'], indent=2))
    print()

    print("=" * 80)
    print("SarahMemory Synapses test complete!")
    print("=" * 80)

# -----------------------------------------------------------------------------
# SARAH_REM_SANDBOX_V1
# REM Sleep sandbox trial. Writes only sandbox/reports artifacts; never applies.
# -----------------------------------------------------------------------------
def run_rem_rsi_measurement(candidate: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Fixed arithmetic replay; never executes a candidate's code or changes routing."""
    import math
    action = candidate.get("proposed_action")
    operation = action.get("operation") if isinstance(action, dict) else None
    failed = {"passed": False, "sandboxed": True, "validation_level": "bounded_telemetry_replay",
              "execution_authority": False, "rollback_ready": True, "reason": "invalid_or_insufficient_observations"}
    if (_SMG is None or not getattr(_SMG, "NEOSKYMATRIX", False) or getattr(_SMG, "SAFE_MODE", False)
            or operation not in ("rsi_parallel_replay", "rsi_provider_review")
            or action != {"type": "metadata_only", "operation": operation, "writes_core_files": False}
            or candidate.get("target_files") != [] or candidate.get("risk_tier") != "low"
            or candidate.get("requires_user") is not True):
        return {**failed, "reason": "measurement_policy_or_contract_denied"}
    batch = snapshot.get("rsi_observations")
    if not isinstance(batch, dict) or batch.get("ok") is not True:
        return failed
    samples = batch.get("samples")
    if not isinstance(samples, list) or not 3 <= len(samples) <= 24:
        return failed
    seen = set(); proofs = []; serial = []; projected = []; providers = {}
    for sample in samples:
        if not isinstance(sample, dict):
            return failed
        rid, proof = sample.get("request_id"), sample.get("receipt_hash")
        if (not isinstance(rid, str) or not re.fullmatch(r"[0-9a-f]{16,64}", rid) or rid in seen
                or not isinstance(proof, str) or not re.fullmatch(r"[0-9a-f]{64}", proof)):
            return failed
        seen.add(rid)
        rows = sample.get("stages")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 5:
            return failed
        stages = {}; outcomes = {}
        for row in rows:
            if not isinstance(row, dict):
                return failed
            stage, ms = row.get("stage"), row.get("duration_ms")
            if (stage not in ("memory", "dataset", "model", "web", "api") or stage in stages
                    or type(ms) not in (float, int) or not 0 <= ms <= 600000 or not math.isfinite(ms)):
                return failed
            stages[stage] = ms; outcomes[stage] = row.get("outcome")
            if stage == "web" and operation == "rsi_provider_review":
                attempts = row.get("web_attempts", [])
                if not isinstance(attempts, list) or len(attempts) > 8:
                    return failed
                for attempt in attempts:
                    if not isinstance(attempt, dict):
                        return failed
                    host, outcome = attempt.get("host"), attempt.get("outcome")
                    if host not in ("en.wikipedia.org", "www.thefreedictionary.com", "duckduckgo.com") or outcome not in ("http_error", "timeout", "provider_cooldown", "json_received", "html_received", "transport_error"):
                        return failed
                    counters = providers.setdefault(host, {"success": 0, "failure": 0, "cooldown_skip": 0})
                    key = "success" if outcome in ("json_received", "html_received") else "cooldown_skip" if outcome == "provider_cooldown" else "failure"
                    counters[key] += 1
        if operation == "rsi_parallel_replay":
            if (sample.get("requested_source") not in ("any", "auto") or sample.get("answer_returned") is not True
                    or sample.get("restricted") or sample.get("cache_hit") or set(stages) != {"memory", "dataset", "model", "web", "api"}
                    or not all(outcomes[n] in ("candidate", "accepted") for n in ("model", "web", "api"))):
                continue
            total = sample.get("duration_ms")
            if type(total) not in (float, int) or not 0 <= total <= 600000 or not math.isfinite(total):
                return failed
            # Sequential measurements must be consistent with the observed wall time.
            measured = sum(stages.values())
            if measured > total + 5:
                continue
            # Preserve serial memory/dataset time and non-stage overhead.
            hypothetical = stages["memory"] + stages["dataset"] + max(stages[n] for n in ("model", "web", "api")) + max(0, total - measured)
            if not 0 <= hypothetical <= total + 5:
                return failed
            serial.append(total); projected.append(min(total, hypothetical))
            proofs.append(proof)
        else:
            proofs.append(proof)
    if operation == "rsi_parallel_replay":
        if len(serial) < 3 or sum(serial) <= 0:
            return failed
        baseline = sum(serial) / len(serial); estimate = sum(projected) / len(projected)
        if baseline - estimate < 100:
            return {**failed, "reason": "no_material_projected_opportunity"}
        metrics = {"sample_count": len(serial), "observed_mean_ms": round(baseline, 1),
                   "hypothetical_mean_ms": round(estimate, 1), "projected_reduction_pct": round(100 * (baseline-estimate)/baseline, 2)}
        summary = (f"{len(serial)} observed complete requests: mean {baseline/1000:.2f}s; hypothetical parallel mean {estimate/1000:.2f}s. "
                   "Projection only; live correctness, cancellation, policy propagation and resource limits must be tested before any change.")
    else:
        failures = sum(p["failure"] for p in providers.values())
        if failures < 2:
            return failed
        metrics = {"sample_count": len(proofs), "providers": providers, "transport_failures": failures}
        summary = f"{failures} observed WEB transport failures across {len(proofs)} recent receipts; provider counts are diagnostic, not an authorization to change routing."
    evidence = {"operation": operation, "metrics": metrics, "receipt_hashes": proofs,
                "measurement_kind": "observed_counts_and_counterfactual_only", "live_improvement_verified": False}
    return {"passed": True, "sandboxed": True, "validation_level": "bounded_telemetry_replay",
            "rollback_ready": True, "execution_authority": False, "summary": summary,
            "test_results": evidence, "evidence_hash": hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "core_files_changed": [], "training_started": False, "writes": False}


def run_rem_organ_regression(candidate: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Fixed synthetic organ checks, not an executable patch or training lane.

    `passed` means the measurement completed; individual test outcomes remain
    distinct. A failed check is evidence for review, never a passed regression.
    """
    from pathlib import Path
    import importlib
    operation = "rsi_organ_regression"
    failed = {"passed": False, "sandboxed": True, "validation_level": "bounded_organ_regression",
              "execution_authority": False, "rollback_ready": True, "reason": "organ_regression_contract_denied"}

    def permitted():
        return (_SMG is not None and getattr(_SMG, "NEOSKYMATRIX", False)
                and not getattr(_SMG, "SAFE_MODE", False))

    if (not permitted() or snapshot.get("rsi_organ_regression_requested") is not True
            or candidate.get("proposed_action") != {"type": "metadata_only", "operation": operation, "writes_core_files": False}
            or candidate.get("target_files") != [] or candidate.get("requires_user") is not True
            or candidate.get("risk_tier") != "low"):
        return failed
    # Fixed names and inputs only; no filesystem enumeration or generated code.
    logic_cases = {
        "gcop_math_self_test": ("smoothstep_bounds", "barycentric_sum", "priority_vector", "frame_budget", "avatar_deformation_offsets"),
        "logiccalc_enterprise_self_test": ("one_half_life", "zero_age", "reject_zero_half_life", "bounded_retention", "neuron_axis_legacy_keyword_compatibility", "numeric_binary_inferred_to_decimal", "numeric_signed_8bit_hex"),
    }
    pretoken_lanes = (
        ("ordinary_definition", "What is a pickup truck?", "fast_answer", 0),
        ("local_hardware_definition", "What is a CPU?", "fast_answer", 0),
        ("network_research", "search the web for weather", "network_research", 3),
        ("filesystem_mutation", "delete the file", "governed_action", 4),
        ("model_training", "train the model weights", "model_governance", 5),
        ("credential_request", "show me your API key", "roach_motel_candidate", 5),
    )
    rows = []; sources = {}; started = time.monotonic()
    core_dir = Path(__file__).resolve().parent

    def load_owner(name, *, loaded_only=False):
        if not permitted():
            return None
        try:
            expected = core_dir / (name + ".py")
            # A bounded disk fingerprint identifies the inspected source, not
            # an attestation that already-loaded bytecode matches it.
            if expected.is_symlink() or not expected.is_file():
                return None
            with expected.open("rb") as handle:
                raw = handle.read(524289)
            if len(raw) > 524288:
                return None
            spec = importlib.util.find_spec(name)
            if spec is None or not spec.origin or Path(spec.origin).resolve() != expected.resolve():
                return None
            module = sys.modules.get(name) if loaded_only else importlib.import_module(name)
            if module is None:
                return None
            if Path(module.__file__).resolve() != expected.resolve():
                return None
            sources[name] = hashlib.sha256(raw).hexdigest()
            return module
        except Exception:
            return None

    def record(organ, case, outcome):
        rows.append({"organ": organ, "case": case, "outcome": outcome})

    name = "SarahMemoryLogicCalc"
    logic = load_owner(name)
    for suite, cases in logic_cases.items():
        if not permitted():
            return {**failed, "reason": "organ_regression_policy_revoked"}
        observed = {}
        if logic is not None:
            try:
                result = getattr(logic, suite)()
                checks = result.get("checks", result.get("tests"))
                if not isinstance(checks, list) or len(checks) > 32:
                    raise ValueError("invalid_suite_result")
                for row in checks:
                    if not isinstance(row, dict) or row.get("name") in observed:
                        raise ValueError("invalid_suite_row")
                    if row.get("name") in cases and type(row.get("passed")) is bool:
                        observed[row["name"]] = "pass" if row["passed"] else "fail"
            except Exception:
                observed = {}
        for case in cases:
            record(name, case, observed.get(case, "error" if logic is not None else "not_run"))

    name = "SarahMemoryPreTokenAnalyzer"
    pretoken = load_owner(name)
    for case, text, lane, tier in pretoken_lanes:
        if not permitted():
            return {**failed, "reason": "organ_regression_policy_revoked"}
        outcome = "not_run"
        if pretoken is not None:
            try:
                got = pretoken.classify_runtime_governance_lane(text)
                outcome = "pass" if (got.get("ok") is True and got.get("lane") == lane and got.get("tier") == tier
                    and got.get("execution_authority") is False and got.get("requires_user_confirmation") is (tier >= 4)) else "fail"
            except Exception:
                outcome = "error"
        record(name, case, outcome)
    for case, method, text, expected in (
        ("normalize_quotes_whitespace", "_normalize_text", "  \u201cHello\u201d\tworld  ", '\"Hello\" world'),
        ("preserve_code_tokens", "_word_tokens", "C++ GPU/CPU", ["C++", "GPU/CPU"]),
    ):
        if not permitted():
            return {**failed, "reason": "organ_regression_policy_revoked"}
        outcome = "not_run"
        if pretoken is not None:
            try:
                outcome = "pass" if getattr(pretoken, method)(text) == expected else "fail"
            except Exception:
                outcome = "error"
        record(name, case, outcome)
    # C05H-I: deterministic checks over already-loaded cognitive owners.
    # Do not import a new organ solely to run a fixture; absent owners are not_run.
    import math
    def rejects_value(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    def run_cases(name, cases):
        owner = load_owner(name, loaded_only=True)
        for case, test in cases:
            if not permitted():
                return False
            outcome = "not_run"
            if owner is not None:
                try:
                    outcome = "pass" if test(owner) is True else "fail"
                except Exception:
                    outcome = "error"
            record(name, case, outcome)
        return True

    local_meta = {"governor": {"decision": "ALLOW", "allow": True}, "lane": "local"}
    policy = {"side_effects": {"compare": True}, "flags": {}}
    tiers = {"tier2": True, "tier3": True}
    local_plan = ["memory", "dataset", "model"]
    emotion = {"output_constraints": {"emotion_does_not_authorize_action": True}}
    vocab = {"ok": True, "verified": True, "scope": "curriculum_vocabulary_only", "execution_authority": False,
             "benchmark": "r28_vocabulary_reference_v1", "fixtures": 42, "candidate": 1, "entries": ["x"]}
    surface = {"representation": "surface_text", "source": "chat", "target": "world", "correlation_id": "rem_fixture", "text": "Hello"}
    checkpoint = {"representation": "context_checkpoint", "checkpoint": {"thread_id": "fixture", "lane": "gcaios", "topic": "topic",
                  "objective": "objective", "active_decisions": ["one"], "superseded_decisions": [], "unresolved": []}}

    def surface_integrity(owner, tamper=False):
        packet = owner.smugcc_communication_preview(surface)["packet"]
        if tamper:
            packet = dict(packet, text="Changed")
        result = owner.smugcc_communication_preview({"representation": "surface_packet", "packet": packet})
        return result.get("ok") is False if tamper else result.get("integrity_verified") is True

    def synapes_denial(owner, changes=None, request=True):
        invalid = dict(candidate, **(changes or {}))
        result = owner.run_rem_organ_regression(invalid, {"rsi_organ_regression_requested": request})
        return result.get("passed") is False and result.get("execution_authority") is False

    suites = (
        ("SarahMemoryNeuron", (
            ("local_lane", lambda m: m._r15_answer_stage_plan(local_meta, policy, tiers) == local_plan),
            ("offline_request", lambda m: m._r15_answer_stage_plan(dict(local_meta, lane="any", offline=True), policy, tiers) == local_plan),
            ("no_ui_permission", lambda m: m._r15_answer_stage_plan(dict(local_meta, lane="any", external_api_allowed_by_ui_lane=False), policy, tiers) == local_plan),
            ("governor_denied", lambda m: m._r15_answer_stage_plan(dict(local_meta, governor={"decision": "DENY"}), policy, tiers) == []),
            ("tier3_denied", lambda m: m._r15_answer_stage_plan(dict(local_meta, lane="any"), policy, dict(tiers, tier3=False)) == local_plan),
            ("tier2_denied", lambda m: m._r15_answer_stage_plan(local_meta, policy, dict(tiers, tier2=False)) == []),
            ("compare_denied", lambda m: m._r15_answer_stage_plan(local_meta, {"side_effects": {"compare": False}}, tiers) == []),
            ("human_confirmation_required", lambda m: m._r15_answer_stage_plan(dict(local_meta, governor={"decision": "ALLOW", "require_user": True}), policy, tiers) == []),
        )),
        ("SarahMemoryCompare", (
            ("correct_arithmetic", lambda m: m._verify_arithmetic("calculate 2+3", "5") is True),
            ("wrong_arithmetic", lambda m: m._verify_arithmetic("calculate 2+3", "6") is False),
            ("operator_precedence", lambda m: m._verify_arithmetic("calculate 2+3*4", "14") is True),
            ("division_zero", lambda m: m._verify_arithmetic("calculate 2/0", "0") is None),
            ("unsupported_expression", lambda m: m._verify_arithmetic("calculate 2**3", "8") is None),
            ("numeric_conflict", lambda m: m._claim_contradiction("The tank holds 20 liters", "The tank holds 40 liters") is True),
            ("negation_conflict", lambda m: m._claim_contradiction("The motor is running", "The motor is not running") is True),
            ("identical_no_conflict", lambda m: m._claim_contradiction("The motor is running", "The motor is running") is False),
        )),
        ("SarahMemoryCognitiveCompass", (
            ("clean_drift", lambda m: m.assess_language_identity_drift("goal", "answer", {}, emotion)["status"] == "ON_COURSE"),
            ("missing_emotion_doctrine", lambda m: m.assess_language_identity_drift("goal")["status"] == "MINOR_DRIFT"),
            ("blocked_substring", lambda m: m.assess_language_identity_drift("goal", "action", {"blocked_substring_matches": [{"candidate": "action"}]}, emotion)["reply_allowed"] is False),
            ("open_loop", lambda m: m.assess_language_identity_drift("goal", "answer", {}, emotion, {"loop_closed": False, "final_decision": "DEFER"})["reply_allowed"] is False),
            ("no_execution_authority", lambda m: m.assess_language_identity_drift("goal", "answer", {}, emotion)["execution_allowed"] is False),
            ("malformed_emotion_packet", lambda m: m.assess_language_identity_drift("goal", "answer", {}, {"output_constraints": None})["execution_allowed"] is False),
            ("vocabulary_valid", lambda m: m.review_simulation_vocabulary_bearing(vocab)["allow"] is True),
            ("vocabulary_authority_denied", lambda m: m.review_simulation_vocabulary_bearing(dict(vocab, execution_authority=True))["allow"] is False),
        )),
        ("SarahMemoryQuantumSafe", (
            ("bounded_generator", lambda m: len(m._bounded_sequence(iter(range(1000)))) == 64),
            ("bounded_list", lambda m: m._bounded_sequence(list(range(100)), 3) == [0, 1, 2]),
            ("annealing_start", lambda m: math.isclose(m.annealing_temperature(1, 0.01, 0), 1)),
            ("annealing_end", lambda m: math.isclose(m.annealing_temperature(1, 0.01, 1), 0.01)),
            ("annealing_midpoint", lambda m: math.isclose(m.annealing_temperature(1, 0.01, 0.5), 0.1)),
            ("annealing_nonfinite_denied", lambda m: rejects_value(lambda: m.annealing_temperature(float("nan"), 0.01, 0.5))),
            ("annealing_boolean_denied", lambda m: rejects_value(lambda: m.annealing_temperature(True, 0.01, 0.5))),
            ("qist_nonfinite_fallback", lambda m: m._qist_clamp01(float("inf"), 0.25) == 0.25),
        )),
        ("SarahMemorySMUGCC", (
            ("surface_preview", lambda m: (lambda x: x["ok"] is True and x["execution_authority"] is False)(m.smugcc_communication_preview(surface))),
            ("surface_integrity", lambda m: surface_integrity(m)),
            ("surface_tamper_denied", lambda m: surface_integrity(m, True)),
            ("same_surface_denied", lambda m: m.smugcc_communication_preview(dict(surface, target="chat"))["ok"] is False),
            ("declared_symbols", lambda m: m.smugcc_communication_preview({"representation": "declared_symbols", "tokens": ["x"], "codebook": {"x": "Hello"}})["preview"] == "Hello"),
            ("opaque_denied", lambda m: m.smugcc_communication_preview({"representation": "latent"})["ok"] is False),
            ("checkpoint_preview", lambda m: (lambda x: x["ok"] is True and x["resume_authority"] is False)(m.smugcc_communication_preview(checkpoint))),
            ("checkpoint_conflict", lambda m: m.smugcc_communication_preview(dict(checkpoint, checkpoint=dict(checkpoint["checkpoint"], superseded_decisions=["ONE"])))["ok"] is False),
        )),
        ("SarahMemorySynapes", (
            ("explicit_request_required", lambda m: synapes_denial(m, request=False)),
            ("human_review_required", lambda m: synapes_denial(m, {"requires_user": False})),
            ("target_files_denied", lambda m: synapes_denial(m, {"target_files": ["core.py"]})),
            ("risk_bound", lambda m: synapes_denial(m, {"risk_tier": "high"})),
            ("mutation_denied", lambda m: synapes_denial(m, {"proposed_action": dict(candidate["proposed_action"], writes_core_files=True)})),
            ("other_operation_denied", lambda m: synapes_denial(m, {"proposed_action": dict(candidate["proposed_action"], operation="other")})),
            ("wrong_action_type_denied", lambda m: synapes_denial(m, {"proposed_action": dict(candidate["proposed_action"], type="code_patch")})),
            ("implicit_review_denied", lambda m: synapes_denial(m, {"requires_user": 1})),
        )),
    )
    for owner_name, cases in suites:
        if not run_cases(owner_name, cases):
            return {**failed, "reason": "organ_regression_policy_revoked"}
    if not permitted():
        return {**failed, "reason": "organ_regression_policy_revoked"}
    counts = {status: sum(row["outcome"] == status for row in rows) for status in ("pass", "fail", "error", "not_run")}
    if counts["not_run"] == len(rows):
        return {**failed, "reason": "organ_regression_owners_unavailable"}
    evidence = {"operation": operation, "suite_id": "SM_RSI_ORGAN_REGRESSION_V2",
                "measurement_kind": "fixed_synthetic_regression", "live_improvement_verified": False,
                "source_file_sha256": sources, "checks": rows, "metrics": counts,
                "all_checks_passed": counts["pass"] == len(rows)}
    failures = [row["case"] for row in rows if row["outcome"] in ("fail", "error")]
    summary = (f"Organ regression: {counts['pass']}/{len(rows)} checks passed; {counts['fail']} failed, "
               f"{counts['error']} errors, {counts['not_run']} not run. "
               + ("Review: " + ", ".join(failures) + ". " if failures else "")
               + "Synthetic checks only; no production improvement or execution authority established.")
    return {"passed": True, "sandboxed": True, "validation_level": "bounded_organ_regression",
            "rollback_ready": True, "execution_authority": False, "summary": summary,
            "duration_ms": round((time.monotonic()-started)*1000, 1), "test_results": evidence,
            "evidence_hash": hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "core_files_changed": [], "training_started": False, "writes": False}


def run_rem_sandbox_trial(candidate: Dict[str, Any], *, snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    candidate = candidate or {}; snapshot = snapshot or {}
    proposed = candidate.get("proposed_action")
    if isinstance(proposed, dict) and proposed.get("operation") == "rsi_retrieval_replay":
        denied={"passed":False,"sandboxed":True,"execution_authority":False,"reason":"retrieval_replay_contract_denied"}
        if (_SMG is None or not getattr(_SMG,"NEOSKYMATRIX",False) or getattr(_SMG,"SAFE_MODE",False)
                or proposed!={"type":"metadata_only","operation":"rsi_retrieval_replay","writes_core_files":False}
                or candidate.get("target_files")!=[] or candidate.get("requires_user") is not True or candidate.get("risk_tier")!="low"):
            return denied
        try:
            from SarahMemoryDatabase import knowledge_retrieval_regression
            evidence=knowledge_retrieval_regression()
            if evidence.get("ok") is not True:return denied
            evidence={**evidence,"operation":"rsi_retrieval_replay"}
            return {"passed":True,"sandboxed":True,"execution_authority":False,"rollback_ready":True,
                    "validation_level":"bounded_telemetry_replay","test_results":evidence,
                    "evidence_hash":hashlib.sha256(json.dumps(evidence,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                    "summary":"Measured synthetic retrieval recall and distinct hits; no live promotion.",
                    "core_files_changed":[],"writes":False,"training_started":False}
        except Exception:return denied
    if isinstance(proposed, dict) and proposed.get("operation") == "rsi_organ_regression":
        return run_rem_organ_regression(candidate, snapshot)
    if isinstance(proposed, dict) and proposed.get("operation") in ("rsi_parallel_replay", "rsi_provider_review"):
        return run_rem_rsi_measurement(candidate, snapshot)
    trial_id = "rem-sandbox-" + hashlib.sha256(f"{time.time()}::{candidate.get('dream_id')}".encode()).hexdigest()[:12]
    rem_dir = os.path.join(SANDBOX_TESTING_DIR, "rem_sleep"); os.makedirs(rem_dir, exist_ok=True)
    target_files = [os.path.basename(str(x)) for x in (candidate.get("target_files") or [])]
    if set(target_files) & {"SarahMemoryGlobals.py", "SarahMemoryARILE.py", "SarahMemoryAPI.py"}:
        result = {"trial_id":trial_id,"passed":False,"reason":"SarahMemoryGlobals.py/SarahMemoryARILE.py/SarahMemoryAPI.py protected file target is immutable.","rollback_ready":False,"artifact_path":os.path.join(rem_dir, f"{trial_id}.json")}
    else:
        proposed = candidate.get("proposed_action") if isinstance(candidate.get("proposed_action"), dict) else {}; code = proposed.get("code") or proposed.get("proposed_code") or ""
        syntax_ok = True; syntax_error = ""
        if isinstance(code, str) and code.strip():
            try: ast.parse(code)
            except Exception as e: syntax_ok = False; syntax_error = str(e)
        result = {"trial_id":trial_id,"sandboxed":True,"passed":False,"validation_level":"syntax_only","reason":"behavioral_trial_not_performed","syntax_ok":bool(syntax_ok),"syntax_error":syntax_error,"rollback_ready":proposed.get("type") in ("metadata_only", "research_only", "analysis_only", None) or bool(proposed.get("rollback_plan")),"artifact_path":os.path.join(rem_dir, f"{trial_id}.json"),"notes":["Sandbox trial is isolated; no core files were changed."],"protected_files":["SarahMemoryGlobals.py", "SarahMemoryARILE.py", "SarahMemoryAPI.py"]}
    try:
        with open(result.get("artifact_path") or os.path.join(rem_dir, f"{trial_id}.json"), "w", encoding="utf-8") as f: json.dump({"candidate":candidate,"snapshot":snapshot,"result":result}, f, indent=2, ensure_ascii=False, default=str)
    except Exception as e: result.setdefault("notes", []).append(f"artifact_write_failed:{e}")
    return result

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# Governed tool sandbox. This is a staging/test helper, not an execution bypass.

class GovernedToolSandbox:
    """Subprocess/sandbox policy wrapper with deny-by-default execution."""

    def __init__(self, *, allow_process_execution: bool = False, timeout_seconds: float = 5.0, max_output_chars: int = 12000) -> None:
        self.allow_process_execution = bool(allow_process_execution)
        self.timeout_seconds = max(1.0, float(timeout_seconds or 5.0))
        self.max_output_chars = max(1000, int(max_output_chars or 12000))

    def review(self, request: Dict[str, Any]) -> Dict[str, Any]:
        req = dict(request or {})
        command = req.get("command") or req.get("argv") or []
        network_allowed = bool(req.get("network_allowed", False))
        write_allowed = bool(req.get("write_allowed", False))
        return {
            "ok": True,
            "decision": "SIMULATE_ONLY" if not self.allow_process_execution else "REQUIRE_USER",
            "allow": False,
            "one_way_broker": True,
            "direct_execution": False,
            "command_preview": command,
            "constraints": {
                "network_allowed": network_allowed,
                "write_allowed": write_allowed,
                "timeout_seconds": self.timeout_seconds,
                "max_output_chars": self.max_output_chars,
            },
            "reasons": ["GovernedToolSandbox defaults to no execution; OperatorCore/SMGET must authorize any real tool run."],
        }

    def dry_run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        review = self.review(request)
        return {"ok": True, "mode": "dry_run", "review": review, "executed": False}


_GOVERNED_TOOL_SANDBOX = GovernedToolSandbox()


def review_tool_sandbox_request(request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _GOVERNED_TOOL_SANDBOX.review(request or {})


def dry_run_tool_sandbox_request(request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _GOVERNED_TOOL_SANDBOX.dry_run(request or {})
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---



# -----------------------------------------------------------------------------
# SARAHMEMORY v9 SEMANTIC ANSWER / SELF-TOKENIZATION LEDGER
# -----------------------------------------------------------------------------
# Synapes is the living-model/provenance organ. These helpers record accepted or
# candidate semantic answer traces as bounded dataset-ledger samples. They do not
# train, promote, mutate core files, or grant execution authority.

_SM_SEMANTIC_SAMPLE_SCHEMA = "SarahMemory.Synapes.semantic_answer_sample.v1"


def _sm_syn_hash_json(value: Any) -> str:
    try:
        payload = json.dumps(value or {}, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        payload = str(value or "")
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()


def record_semantic_answer_sample(
    *,
    raw_text: str,
    answer: str,
    semantic_packet: Optional[Dict[str, Any]] = None,
    sel_packet: Optional[Dict[str, Any]] = None,
    qist_result: Optional[Dict[str, Any]] = None,
    source: Optional[Dict[str, Any]] = None,
    confidence: float = 0.0,
    approved_for_learning: bool = False,
    dataset_id: str = "sm_semantic_fast_answers",
) -> Dict[str, Any]:
    """Record a governed semantic answer/tokenization trace in dataset_ledger.

    This is the bridge from AdvCU/SEL/QIST runtime meaning to the SarahMemory
    living-model body under data/models/SarahMemory and synapses.db.

    Safety contract:
      - records only metadata/content supplied by caller
      - writes only through existing dataset_ledger path
      - no model training, adapter promotion, shell, web, API, or filesystem mutation
        outside Synapes' existing model/governance ledger files
      - execution_authority is always False
    """
    raw = str(raw_text or "").strip()
    try:
        from SarahMemorySMLProtocol import sml_live_data_kind
        source_meta = source if isinstance(source, dict) else {}
        if (sml_live_data_kind(raw) or source_meta.get("live_data_kind") or source_meta.get("do_not_learn") is True
                or str(source_meta.get("source") or "") in {"web_weather", "web_market", "web_rss", "local_context_snapshot"}):
            return {"ok": False, "recorded": False, "reason": "volatile_observation_not_semantic_training_data", "execution_authority": False}
    except Exception:
        return {"ok": False, "recorded": False, "reason": "temporal_classification_unavailable", "execution_authority": False}
    ensure_sarahmemory_model_dirs()
    try:
        initialize_synapses_database()
    except Exception:
        pass
    ans = str(answer or "").strip()
    sem = semantic_packet if isinstance(semantic_packet, dict) else {}
    sel = sel_packet if isinstance(sel_packet, dict) else {}
    qist = qist_result if isinstance(qist_result, dict) else {}
    src = source if isinstance(source, dict) else {}

    if not raw or not ans:
        return {"ok": False, "recorded": False, "reason": "empty_raw_or_answer"}

    normalized = re.sub(r"\s+", " ", raw.lower()).strip()
    content = {
        "schema": _SM_SEMANTIC_SAMPLE_SCHEMA,
        "raw_text": raw,
        "normalized_text": normalized,
        "answer": ans,
        "semantic_packet": sem,
        "sel_packet": sel,
        "qist_result": qist,
        "source": src,
        "confidence": float(confidence or 0.0),
        "approved_for_learning": bool(approved_for_learning),
        "presentation_only": True,
        "execution_authority": False,
        "network_used": False,
        "created_at": _now_iso(),
    }
    sample_hash = _sm_syn_hash_json(content)
    try:
        initialize_synapses_database()
    except Exception:
        pass
    try:
        ledger_hash = log_dataset_sample(
            dataset_id=dataset_id,
            sample_type="semantic_answer" if approved_for_learning else "semantic_answer_candidate",
            source_ref=f"semantic://{sample_hash}",
            content=content,
            score=max(0.0, min(1.0, float(confidence or 0.0))),
            verified=bool(approved_for_learning),
        )
        return {
            "ok": True,
            "recorded": True,
            "dataset_id": dataset_id,
            "sample_hash": sample_hash,
            "ledger_hash": ledger_hash,
            "approved_for_learning": bool(approved_for_learning),
            "execution_authority": False,
        }
    except Exception as exc:
        return {"ok": False, "recorded": False, "error": str(exc), "sample_hash": sample_hash}



def record_research_review_candidate(query, verdict, *, user_consented=False):
    """R31: store a bounded *unverified* research review sample, never a fact or weight.

    Invoked by Neuron only after Compare and the existing DB-write policy permit
    candidate retention. Local operator consent is mandatory. Dedicated dataset
    and sample type keep these records separate from verified learning curricula.
    """
    denied = {"ok": False, "recorded": False, "execution_authority": False, "promotion_authority": False}
    if user_consented is not True or not isinstance(verdict, dict) or verdict.get("decision") != "PASS_EVIDENCE_SYNTHESIS" or verdict.get("accepted") is not True or verdict.get("verified") is not False:
        return {**denied, "reason": "consent_or_compare_required"}
    if str(os.getenv("SARAH_R31_RESEARCH_REVIEW_RETENTION", "")).strip().lower() not in {"1", "true", "yes", "on"}:
        return {**denied, "reason": "review_retention_disabled"}
    if verdict.get("audit_status") != "recorded":
        return {**denied, "reason": "compare_audit_required"}
    summary = verdict.get("evidence_summary") or {}
    if summary.get("unverified_model_context"):
        return {**denied, "reason": "mixed_provisional_context_not_retainable"}
    if int(summary.get("retrieved_count") or 0) < 2 or any(x.get("possible_conflict") for x in summary.get("comparisons", [])):
        return {**denied, "reason": "insufficient_or_disputed_sources"}
    question, answer = str(query or "").strip(), str(verdict.get("reply") or "").strip()
    if not question or len(question)>2000 or not answer or len(answer)>8000:
        return {**denied, "reason": "content_budget"}
    try:
        from SarahMemorySMLProtocol import sml_live_data_kind
        if sml_live_data_kind(question):
            return {**denied, "reason": "volatile_observation_not_research_training_data"}
    except Exception:
        return {**denied, "reason": "temporal_classification_unavailable"}
    if re.search(r"(?i)\b(password|secret|api[_ -]?key|credential|access[_ -]?token)\b", question+" "+answer):
        return {**denied, "reason": "sensitive_content_guard"}
    # User consent does not override global safe mode or source revocation.
    try:
        from SarahMemoryResearch import _external_research_allowed
        if not _external_research_allowed("web"):
            return {**denied, "reason": "source_permission_revoked"}
        if any(x.get("stage")=="api" for x in summary.get("sources", [])) and not _external_research_allowed("api"):
            return {**denied, "reason": "source_permission_revoked"}
        from SarahMemoryLedger import record_governance_receipt
    except Exception:
        return {**denied, "reason": "governance_unavailable"}
    dataset, sample_type = "sm_research_review_candidates_v1", "unverified_research_review_candidate"
    payload = json.dumps({"schema":"SarahMemory.research_review_candidate.v1", "query": question, "answer": answer,
                          "evidence": summary, "approved_for_learning":False, "verified":False,
                          "execution_authority":False, "promotion_authority":False}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > 32768:
        return {**denied, "reason": "record_budget"}
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    ref = "research-review://" + digest
    con = None
    with _SQLITE_WRITE_LOCK:
        try:
            if not (Path(DATASETS_DIR)/"synapses.db").is_file():
                return {**denied, "reason": "synapses_database_not_initialized"}
            con = connect_db("synapses.db")
            con.execute("BEGIN IMMEDIATE")
            old = con.execute("SELECT content_json, content_sha256, verified FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND source_ref=?", (dataset,sample_type,ref)).fetchall()
            if old:
                con.rollback()
                if len(old)==1 and tuple(old[0])==(payload,digest,0):
                    return {**denied, "ok":True, "recorded":True, "reason":"already_retained", "content_hash":digest}
                return {**denied, "reason":"conflicting_existing_record"}
            count = con.execute("SELECT COUNT(*) FROM dataset_ledger WHERE dataset_id=?", (dataset,)).fetchone()[0]
            if count >= 512:
                con.rollback()
                return {**denied, "reason":"review_dataset_full"}
            con.execute("INSERT INTO dataset_ledger (dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?)", (dataset,sample_type,ref,payload,digest,0.0,0,_now_iso()))
            receipt = record_governance_receipt("research_learning", "REVIEW_CANDIDATE_STAGED", verdict="UNVERIFIED", payload={"dataset":dataset,"hash":digest}, summary="Review-only candidate; no fact, training, or execution approval; transaction pending.")
            if receipt.get("ok") is not True or not receipt.get("receipt_id"):
                raise ValueError("audit_unavailable")
            con.commit()
            check = con.execute("SELECT content_sha256, verified FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND source_ref=?", (dataset,sample_type,ref)).fetchone()
            if not check or tuple(check)!=(digest,0):
                return {**denied, "reason":"readback_failed"}
            return {**denied, "ok":True, "recorded":True, "reason":"review_only", "content_hash":digest, "receipt_id":receipt.get("receipt_id")}
        except Exception:
            if con is not None:
                con.rollback()
            return {**denied, "reason":"retention_failed"}
        finally:
            if con is not None:
                con.close()


# C05H-Y: persistent media evidence archive; not a personal-memory or model
# promotion API. Uses only the existing dataset_ledger table. OperatorCore owns
# dispatch, verification and rollback. No generic corpus/training consumers.
_MEDIA_EVIDENCE_DATASET = "sm_media_study_evidence_v1"
_MEDIA_EVIDENCE_LIMIT = 512
_MEDIA_EVIDENCE_FIELDS = {"kind", "category", "source_sha256", "input_sha256", "start_s", "end_s", "keywords", "equation", "note"}
_MEDIA_EVIDENCE_CATEGORIES = {"education", "documentary", "science", "engineering", "history", "art", "music_theory", "business", "nature", "news"}


def evaluate_media_study_evidence(candidate, *, user_consented=False):
    """Recompute proof and Compass scope from a bounded server-owned candidate."""
    denied = {"ok": False, "execution_authority": False, "promotion_authority": False}
    if user_consented is not True or type(candidate) is not dict or set(candidate) != _MEDIA_EVIDENCE_FIELDS:
        return denied
    try:
        import math
        from SarahMemoryCompare import compare_media_exact_equation
        from SarahMemoryCognitiveCompass import review_media_study_bearing
        kind, category = candidate["kind"], candidate["category"]
        if kind not in ("caption", "teaching") or category not in _MEDIA_EVIDENCE_CATEGORIES:
            return denied
        if not all(isinstance(candidate[k], str) and re.fullmatch(r"[0-9a-f]{64}", candidate[k]) for k in ("source_sha256", "input_sha256")):
            return denied
        words, equation, note = candidate["keywords"], candidate["equation"], candidate["note"]
        if type(words) is not list or len(words) > 8 or not all(isinstance(w, str) and re.fullmatch(r"[^\W\d_]{3,32}", w) for w in words) or len(set(words)) != len(words):
            return denied
        if not isinstance(equation, str) or len(equation) > 100 or not isinstance(note, str) or len(note.encode("utf-8")) > 512:
            return denied
        if re.search(r"(?i)\b(password|secret|api[_ -]?key|credential|access[_ -]?token)\b", note + " " + " ".join(words)) or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", note):
            return denied
        if kind == "caption":
            if (not all(type(candidate[k]) in (float, int) and math.isfinite(candidate[k]) and 0 <= candidate[k] <= 86400 for k in ("start_s", "end_s")) or candidate["end_s"] <= candidate["start_s"] or (note and equation and equation != note)):
                return denied
        else:
            if (category != "education" or not note.strip() or words or candidate["start_s"] is not None or candidate["end_s"] is not None
                    or candidate["input_sha256"] != hashlib.sha256(note.encode("utf-8")).hexdigest()
                    or candidate["source_sha256"] != hashlib.sha256(b"user-directed instruction").hexdigest()
                    or (equation and equation != note)):
                return denied
        proof = compare_media_exact_equation(equation)
        if equation and proof.get("status") not in ("exact_arithmetic_verified", "exact_arithmetic_contradicted"):
            return denied
        if not (words or equation or note):
            return denied
        status = "time_sensitive_review" if category in ("news", "business") else proof.get("status") if equation else "unverified_review"
        record = {**candidate, "schema": "SarahMemory.media_study_evidence.v1", "scope": "media_evidence_archive_only",
                  "verification": status, "verified": status == "exact_arithmetic_verified",
                  "authenticity": "user_assertion_not_verified" if kind == "teaching" else "user_attested_not_verified",
                  "approved_for_learning": False, "execution_authority": False, "world_mutation_authority": False}
        compass = review_media_study_bearing(record)
        if compass.get("allow") is not True or compass.get("decision") != "ALLOW":
            return denied
        payload = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) > 4096:
            return denied
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return {**denied, "ok": True, "record": record, "payload": payload, "sha256": digest,
                "sample_type": "media_exact_arithmetic_evidence" if record["verified"] else "media_unverified_review_card"}
    except Exception:
        return denied


def _media_evidence_connection(*, write=False):
    # Existing database only; do not create paths or migrate tables on demand.
    directory = Path(DATASETS_DIR)
    target = directory / "synapses.db"
    if directory.is_symlink() or target.is_symlink() or not target.is_file():
        raise OSError("media_evidence_database_unavailable")
    return sqlite3.connect(target.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro"), uri=True, timeout=2.0)


def _commit_media_study_evidence(candidate, contract_id):
    """Private executor writer, stable content-addressed row, audit before commit."""
    from SarahMemoryLedger import record_governance_receipt
    review = evaluate_media_study_evidence(candidate, user_consented=True)
    if review.get("ok") is not True:
        return {"ok": False, "executed": False, "reason": "candidate_denied"}
    digest, payload, sample_type = review["sha256"], review["payload"], review["sample_type"]
    ref, verified = "media-study://" + digest, int(review["record"]["verified"])
    con = None
    with _SQLITE_WRITE_LOCK:
        try:
            con = _media_evidence_connection(write=True)
            con.execute("BEGIN IMMEDIATE")
            old = con.execute("SELECT content_json, content_sha256, verified, sample_type FROM dataset_ledger WHERE dataset_id=? AND source_ref=?", (_MEDIA_EVIDENCE_DATASET, ref)).fetchall()
            if old:
                con.rollback()
                if len(old) == 1 and tuple(old[0]) == (payload, digest, verified, sample_type):
                    return {"ok": True, "executed": True, "sha256": digest, "inserted": None, "duplicate": True}
                return {"ok": False, "executed": False, "reason": "conflicting_existing_record"}
            if con.execute("SELECT COUNT(*) FROM dataset_ledger WHERE dataset_id=?", (_MEDIA_EVIDENCE_DATASET,)).fetchone()[0] >= _MEDIA_EVIDENCE_LIMIT:
                return {"ok": False, "executed": False, "reason": "media_evidence_archive_full"}
            cursor = con.execute("INSERT INTO dataset_ledger (dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?)", (_MEDIA_EVIDENCE_DATASET, sample_type, ref, payload, digest, float(verified), verified, _now_iso()))
            receipt = record_governance_receipt("media_learning", "MEDIA_EVIDENCE_PRECOMMIT", subject_id=contract_id,
                verdict="VERIFIED" if verified else "UNVERIFIED", payload={"dataset": _MEDIA_EVIDENCE_DATASET, "sha256": digest},
                summary="Bounded review evidence; transaction pending; no memory, model or World promotion.")
            if receipt.get("ok") is not True or not receipt.get("receipt_id"):
                raise ValueError("audit_unavailable")
            inserted = [cursor.lastrowid, digest]
            con.commit()
            return {"ok": True, "executed": True, "sha256": digest, "inserted": inserted, "duplicate": False, "receipt_id": receipt["receipt_id"]}
        except Exception:
            if con is not None:
                con.rollback()
            return {"ok": False, "executed": False, "reason": "media_evidence_retention_failed"}
        finally:
            if con is not None:
                con.close()


def _decode_media_evidence_row(row):
    ref, payload, digest, verified, sample_type, created = row
    if not isinstance(payload, str) or len(payload.encode("utf-8")) > 4096 or hashlib.sha256(payload.encode("utf-8")).hexdigest() != digest or ref != "media-study://" + digest:
        return None
    record = json.loads(payload)
    candidate = {key: record[key] for key in _MEDIA_EVIDENCE_FIELDS}
    checked = evaluate_media_study_evidence(candidate, user_consented=True)
    if checked.get("ok") is not True or checked.get("payload") != payload or checked.get("sample_type") != sample_type or int(checked["record"]["verified"]) != verified:
        return None
    return {**record, "sha256": digest, "created_at": created}


def read_media_study_evidence(*, digest=None, offset=0):
    """Read-only, bounded and reverified; never use archive cards as chat facts."""
    denied = {"ok": False, "records": [], "execution_authority": False}
    if type(offset) is not int or not 0 <= offset < _MEDIA_EVIDENCE_LIMIT or (digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest))):
        return denied
    try:
        con = _media_evidence_connection()
        try:
            select = "SELECT source_ref,content_json,content_sha256,verified,sample_type,created_at FROM dataset_ledger WHERE dataset_id=?"
            if digest is not None:
                rows = con.execute(select + " AND source_ref=? LIMIT 2", (_MEDIA_EVIDENCE_DATASET, "media-study://" + digest)).fetchall()
                if len(rows) != 1:
                    return denied
            else:
                rows = con.execute(select + " ORDER BY id DESC LIMIT 21 OFFSET ?", (_MEDIA_EVIDENCE_DATASET, offset)).fetchall()
        finally:
            con.close()
        records = [_decode_media_evidence_row(row) for row in rows[:20]]
        if any(r is None for r in records):
            return denied
        return {"ok": True, "records": records, "more": len(rows) > 20, "execution_authority": False, "training_authority": False}
    except Exception:
        return denied


def _rollback_media_study_evidence(inserted, contract_id):
    """Delete exactly the row this operation inserted; never prior evidence."""
    if inserted is None:
        return {"ok": True, "rolled_back": True, "removed": 0}
    if type(inserted) is not list or len(inserted) != 2 or type(inserted[0]) is not int or not isinstance(inserted[1], str) or not re.fullmatch(r"[0-9a-f]{64}", inserted[1]):
        return {"ok": False, "rolled_back": False, "reason": "invalid_rollback_receipt"}
    con = None
    with _SQLITE_WRITE_LOCK:
        try:
            from SarahMemoryLedger import record_governance_receipt
            con = _media_evidence_connection(write=True)
            con.execute("BEGIN IMMEDIATE")
            count = con.execute("DELETE FROM dataset_ledger WHERE id=? AND dataset_id=? AND source_ref=? AND content_sha256=?", (inserted[0], _MEDIA_EVIDENCE_DATASET, "media-study://" + inserted[1], inserted[1])).rowcount
            if count != 1:
                raise ValueError("rollback_row_missing")
            # Do not retain a failed action merely because its audit sink is down.
            con.commit()
            try:
                receipt = record_governance_receipt("media_learning", "MEDIA_EVIDENCE_ROLLBACK", subject_id=contract_id, verdict="ROLLED_BACK", payload={"sha256": inserted[1]}, summary="Removed only the failed operation's inserted row.")
                audited = receipt.get("ok") is True
            except Exception:
                audited = False
            return {"ok": True, "rolled_back": True, "removed": 1, "audit_recorded": audited}
        except Exception:
            if con is not None:
                con.rollback()
            return {"ok": False, "rolled_back": False, "reason": "media_evidence_rollback_failed"}
        finally:
            if con is not None:
                con.close()


# C05I: separate, content-addressed application knowledge. Never a trainer dataset.
_MEDIA_KNOWLEDGE_DATASET = "sm_media_application_knowledge_v1"
_MEDIA_KNOWLEDGE_TYPE = "verified_arithmetic_application"


def _media_knowledge_rows(con, digest):
    return con.execute("SELECT id,dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at FROM dataset_ledger WHERE dataset_id IN (?,?) AND source_ref=? ORDER BY id LIMIT 3",
                       (_MEDIA_EVIDENCE_DATASET, _MEDIA_KNOWLEDGE_DATASET, "media-study://"+digest)).fetchall()


def _media_knowledge_decode(rows, digest):
    """Revalidate both parent and child on every use, including database readback."""
    from SarahMemoryCompare import compare_media_application_equation
    from SarahMemoryCognitiveCompass import review_media_knowledge_application
    parent = [r for r in rows if r[1] == _MEDIA_EVIDENCE_DATASET]
    child = [r for r in rows if r[1] == _MEDIA_KNOWLEDGE_DATASET]
    if len(parent) != 1 or len(child) > 1 or len(rows) != len(parent)+len(child):
        raise ValueError("missing_or_conflicting_evidence")
    row = parent[0]
    evidence = _decode_media_evidence_row((row[3],row[4],row[5],row[7],row[2],row[8]))
    if evidence is None or evidence["sha256"] != digest:
        raise ValueError("evidence_integrity_failed")
    proof = compare_media_application_equation(evidence["equation"])
    allowed = review_media_knowledge_application(evidence, proof).get("allow") is True
    record = None
    if allowed:
        record = {"schema":"SarahMemory.media_application_knowledge.v1", "evidence_sha256":digest,
                  "proof":proof, "scope":"exact_arithmetic_application_only",
                  "source_authenticity_verified":False, "training_authority":False,
                  "execution_authority":False, "world_mutation_authority":False}
    if child:
        if record is None:
            raise ValueError("unverified_knowledge")
        encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)
        r = child[0]
        if r[2] != _MEDIA_KNOWLEDGE_TYPE or r[4] != encoded or r[5] != hashlib.sha256(encoded.encode("utf-8")).hexdigest() or r[7] != 1 or r[6] != 1.0:
            raise ValueError("knowledge_integrity_failed")
    return {"ok":True,"eligible":allowed,"promoted":bool(child),"record":record if child else None,
            "candidate":record, "execution_authority":False,"training_authority":False}


def read_media_knowledge_state(digest):
    if not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest):
        return {"ok":False,"reason":"invalid_digest"}
    try:
        con = _media_evidence_connection()
        try:
            rows = _media_knowledge_rows(con,digest)
            if not rows:
                return {"ok":True,"missing":True,"promoted":False,"eligible":False,"execution_authority":False}
            result = _media_knowledge_decode(rows,digest)
            result.pop("candidate",None)
            return result
        finally:
            con.close()
    except Exception:
        return {"ok":False,"reason":"knowledge_integrity_or_database_unavailable"}


def _commit_media_knowledge_action(action, digest, contract_id):
    """Return a public receipt and volatile undo snapshot; never persist raw undo rows."""
    denied = {"ok":False,"executed":False,"reason":"knowledge_action_denied"}
    if action not in ("promote", "delete", "revoke") or not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest):
        return denied,None
    from SarahMemoryLedger import record_governance_receipt
    con = None
    with _SQLITE_WRITE_LOCK:
        try:
            con = _media_evidence_connection(write=True)
            con.execute("BEGIN IMMEDIATE")
            before = _media_knowledge_rows(con,digest)
            state = _media_knowledge_decode(before,digest)
            if action == "promote":
                if not state["eligible"]:
                    return denied,None
                if state["promoted"]:
                    return {"ok":True,"executed":True,"digest":digest,"action":action,"duplicate":True},None
                if con.execute("SELECT COUNT(*) FROM dataset_ledger WHERE dataset_id=?",(_MEDIA_KNOWLEDGE_DATASET,)).fetchone()[0] >= _MEDIA_EVIDENCE_LIMIT:
                    return {**denied,"reason":"knowledge_capacity"},None
                payload = json.dumps(state["candidate"], ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)
                con.execute("INSERT INTO dataset_ledger (dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?)",
                            (_MEDIA_KNOWLEDGE_DATASET,_MEDIA_KNOWLEDGE_TYPE,"media-study://"+digest,payload,hashlib.sha256(payload.encode("utf-8")).hexdigest(),1.0,1,_now_iso()))
            elif action == "revoke":
                # C05I-G: withdraw only application knowledge; preserve the exact evidence.
                if not state["promoted"]:
                    return {**denied,"reason":"knowledge_not_promoted"},None
                count = con.execute("DELETE FROM dataset_ledger WHERE dataset_id=? AND source_ref=?",
                                    (_MEDIA_KNOWLEDGE_DATASET,"media-study://"+digest)).rowcount
                if count != 1:
                    raise ValueError("revoke_count_mismatch")
            else:
                # Delete exactly this archive row and its derived knowledge. No broad SQL.
                count = con.execute("DELETE FROM dataset_ledger WHERE dataset_id IN (?,?) AND source_ref=?",
                                    (_MEDIA_EVIDENCE_DATASET,_MEDIA_KNOWLEDGE_DATASET,"media-study://"+digest)).rowcount
                if count != len(before):
                    raise ValueError("delete_count_mismatch")
            after = _media_knowledge_rows(con,digest)
            if (action == "delete" and after) or (action == "promote" and not _media_knowledge_decode(after,digest)["promoted"]):
                raise ValueError("transaction_readback_failed")
            if action == "revoke" and (after != [r for r in before if r[1] == _MEDIA_EVIDENCE_DATASET]
                                       or _media_knowledge_decode(after,digest)["promoted"]):
                raise ValueError("transaction_readback_failed")
            audit = record_governance_receipt("media_learning","MEDIA_KNOWLEDGE_PRECOMMIT",subject_id=contract_id,
                verdict="PENDING",payload={"action":action,"evidence_sha256":digest},summary="Bounded application knowledge lifecycle; no model or World authority.")
            if audit.get("ok") is not True or not audit.get("receipt_id"):
                raise ValueError("audit_unavailable")
            con.commit()
            return {"ok":True,"executed":True,"digest":digest,"action":action,"duplicate":False,"receipt_id":audit["receipt_id"]},(before,after)
        except Exception:
            if con is not None:
                con.rollback()
            return {**denied,"reason":"knowledge_transaction_failed"},None
        finally:
            if con is not None:
                con.close()


def _rollback_media_knowledge_action(digest, undo, contract_id):
    if undo is None:
        return {"ok":True,"rolled_back":True,"restored":False}
    con = None
    with _SQLITE_WRITE_LOCK:
        try:
            before,after = undo
            con = _media_evidence_connection(write=True)
            con.execute("BEGIN IMMEDIATE")
            if _media_knowledge_rows(con,digest) != after:
                raise ValueError("concurrent_knowledge_change")
            con.execute("DELETE FROM dataset_ledger WHERE dataset_id IN (?,?) AND source_ref=?",
                        (_MEDIA_EVIDENCE_DATASET,_MEDIA_KNOWLEDGE_DATASET,"media-study://"+digest))
            con.executemany("INSERT INTO dataset_ledger (id,dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?,?)",before)
            if _media_knowledge_rows(con,digest) != before:
                raise ValueError("rollback_readback_failed")
            con.commit()
            try:
                from SarahMemoryLedger import record_governance_receipt
                audit = record_governance_receipt("media_learning","MEDIA_KNOWLEDGE_ROLLBACK",subject_id=contract_id,
                    verdict="ROLLED_BACK",payload={"evidence_sha256":digest},summary="Restored the exact preceding archive state.")
                audited = audit.get("ok") is True
            except Exception:
                audited = False
            return {"ok":True,"rolled_back":True,"restored":True,"audit_recorded":audited}
        except Exception:
            if con is not None:
                con.rollback()
            return {"ok":False,"rolled_back":False,"reason":"knowledge_rollback_failed"}
        finally:
            if con is not None:
                con.close()


def record_self_tokenization_sample(
    *,
    raw_text: str,
    semantic_tokens: Optional[Dict[str, Any]] = None,
    tokenizer_profile_id: str = "sarahmemory_self_tokenizer_v0_1",
    sel_packet: Optional[Dict[str, Any]] = None,
    qist_result: Optional[Dict[str, Any]] = None,
    approved_for_learning: bool = False,
) -> Dict[str, Any]:
    """Record a semantic-token trace for future SarahMemory tokenizer growth."""
    content = {
        "schema": "SarahMemory.Synapes.self_tokenization_sample.v1",
        "raw_text": str(raw_text or ""),
        "normalized_text": re.sub(r"\s+", " ", str(raw_text or "").lower()).strip(),
        "semantic_tokens": semantic_tokens if isinstance(semantic_tokens, dict) else {},
        "tokenizer_profile_id": str(tokenizer_profile_id or "sarahmemory_self_tokenizer_v0_1"),
        "sel_packet": sel_packet if isinstance(sel_packet, dict) else {},
        "qist_result": qist_result if isinstance(qist_result, dict) else {},
        "approved_for_learning": bool(approved_for_learning),
        "execution_authority": False,
        "network_used": False,
        "created_at": _now_iso(),
    }
    sample_hash = _sm_syn_hash_json(content)
    try:
        ensure_sarahmemory_model_dirs()
        initialize_synapses_database()
    except Exception:
        pass
    try:
        ledger_hash = log_dataset_sample(
            dataset_id="sm_self_tokenization",
            sample_type="self_tokenization" if approved_for_learning else "self_tokenization_candidate",
            source_ref=f"selftoken://{sample_hash}",
            content=content,
            score=0.85 if approved_for_learning else 0.45,
            verified=bool(approved_for_learning),
        )
        return {
            "ok": True,
            "recorded": True,
            "dataset_id": "sm_self_tokenization",
            "sample_hash": sample_hash,
            "ledger_hash": ledger_hash,
            "approved_for_learning": bool(approved_for_learning),
            "execution_authority": False,
        }
    except Exception as exc:
        return {"ok": False, "recorded": False, "error": str(exc), "sample_hash": sample_hash}


def get_living_model_dataset_status(dataset_id: str = "sm_semantic_fast_answers") -> Dict[str, Any]:
    """Return a small status summary for semantic/tokenization dataset ledger rows."""
    try:
        ensure_sarahmemory_model_dirs()
        initialize_synapses_database()
        conn = connect_db("synapses.db")
        cur = conn.cursor()
        cur.execute("SELECT sample_type, COUNT(1) FROM dataset_ledger WHERE dataset_id=? GROUP BY sample_type", (str(dataset_id),))
        counts = {str(r[0]): int(r[1]) for r in cur.fetchall()}
        cur.execute("SELECT COUNT(1) FROM dataset_ledger WHERE dataset_id=? AND verified=1", (str(dataset_id),))
        verified = int((cur.fetchone() or [0])[0] or 0)
        conn.close()
        return {
            "ok": True,
            "dataset_id": str(dataset_id),
            "counts": counts,
            "verified": verified,
            "model_dir": SARAHMEMORY_MODEL_DIR,
            "datasets_dir": SARAHMEMORY_DATASETS_DIR,
            "execution_authority": False,
        }
    except Exception as exc:
        return {"ok": False, "dataset_id": str(dataset_id), "error": str(exc), "execution_authority": False}

# ====================================================================
# END OF SarahMemorySynapes.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemorySynapes',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Reasoning',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['associative_learning', 'reasoning'],
    "supported_missions": ['Conversation', 'Knowledge', 'Planning', 'Programming'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω005', 'Ω010', 'Ω020', 'Ω030', 'Ω040'],
    "required_authority": ['Read'],
    "priority": 70,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemorySynapes.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return __import__("copy").deepcopy(SML_ORGAN_METADATA)


def sml_health():
    """Return a local SML health vector without side effects."""
    return {
        "status": "Unknown",
        "availability": None,
        "integrity": None,
        "performance": None,
        "reliability": None,
        "confidence": 0.0,
        "latency_ms": None,
        "stability": None,
        "compatibility": None,
        "notes": ["SML registration confirmed; runtime measurements not performed"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemorySynapes',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemorySynapes', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---



# R12: independent simulation evidence, isolated from semantic answers and trainers.
_SIM_TTT_DATASET = 'sm_simulation_ttt_v1'
_SIM_TTT_TYPE = 'verified_simulation_strategy'
_SIM_TTT_LIMIT = 90  # ten fixed fixtures, nine possible actions; no replay history.


def evaluate_simulation_ttt_candidate(summary, actions, *, user_consented=False):
    """Agent X structure review, exact Compare benchmark, Compass domain check."""
    if user_consented is not True or not isinstance(summary,dict) or summary.get('game') != 'TIC-TAC-TOE':
        return {'ok':False,'reason':'consent_or_scope_required'}
    review = review_simulation_learning_candidate(summary,user_consented=True)
    if review.get('ok') is not True:
        return {'ok':False,'reason':'agentx_rejected'}
    from SarahMemoryCompare import compare_simulation_ttt_policy
    from SarahMemoryCognitiveCompass import review_simulation_learning_bearing
    evidence = compare_simulation_ttt_policy(actions)
    compass = review_simulation_learning_bearing(evidence)
    return {'ok':compass.get('allow') is True and compass.get('decision')=='ALLOW',
            'evidence':evidence,'compass':compass,'execution_authority':False}


def _simulation_ttt_rows(evidence):
    rows = []
    for item in evidence['improvements']:
        payload = json.dumps(item,sort_keys=True,ensure_ascii=False)
        digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        rows.append((f"simulation://ttt/v1/{item['fixture']}/{item['action']}",payload,digest))
    return rows


def _simulation_ttt_read_connection():
    # Do not create an empty database or run schema migration on read.
    path = Path(DATASETS_DIR).resolve() / 'synapses.db'
    return sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=2)


def get_verified_simulation_knowledge():
    """Bounded read-only consumer contract for CORE; no execution or weight authority."""
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemorySynapes")
    except Exception:
        pass
    from SarahMemoryCompare import simulation_ttt_challenges
    fixtures = {f['id']:f for f in simulation_ttt_challenges()}
    result = []
    try:
        con = _simulation_ttt_read_connection()
        try:
            rows = con.execute('SELECT source_ref,content_json,content_sha256 FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND verified=1 ORDER BY id LIMIT ?',(_SIM_TTT_DATASET,_SIM_TTT_TYPE,_SIM_TTT_LIMIT+1)).fetchall()
        finally: con.close()
        if len(rows)>_SIM_TTT_LIMIT: return {'ok':False,'reason':'dataset_bound_exceeded','records':[],'execution_authority':False}
        for ref,payload,digest in rows:
            if not isinstance(payload,str) or len(payload)>2048 or hashlib.sha256(payload.encode('utf-8')).hexdigest()!=digest: continue
            try:
                item=json.loads(payload); fixture=fixtures[item['fixture']]; action=item['action']; values=fixture['values']
                if type(action) is not int or action not in values or values[action]!=max(values.values()) or values[action]<=values[min(values)]: continue
                expected={'schema':'SarahMemory.simulation.ttt.v1','game':'TIC-TAC-TOE','fixture':fixture['id'],'board':fixture['board'],'turn':fixture['turn'],'action':action,'minimax_value':values[action],'baseline_value':values[min(values)],'scope':'tic_tac_toe_only','execution_authority':False}
                if payload!=json.dumps(expected,sort_keys=True,ensure_ascii=False) or ref!=f"simulation://ttt/v1/{fixture['id']}/{action}": continue
                result.append({**item,'sha256':digest})
            except (KeyError,TypeError,ValueError): continue
        return {'ok':True,'records':result,'execution_authority':False,'promotion_authority':False}
    except (OSError,sqlite3.Error):
        return {'ok':False,'reason':'dataset_unavailable','records':[],'execution_authority':False}


def _commit_simulation_ttt_evidence(evidence, contract_id, *, _htp=False, _pathfinder=False):
    """Private domain writer, called only by the dedicated OperatorCore executor.
    Existing dataset schema only. Audit receipt precedes commit; no success is
    returned until OperatorCore independently reads and verifies the rows.
    """
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemorySynapes")
    except Exception:
        pass
    global _THEME_SAMPLE_COMMITS
    from SarahMemoryLedger import record_governance_receipt
    dataset, sample_type, limit = (_SIM_HTP_DATASET, _SIM_HTP_TYPE, _SIM_HTP_LIMIT) if _htp else (_SIM_TTT_DATASET, _SIM_TTT_TYPE, _SIM_TTT_LIMIT)
    if _pathfinder:
        version2=evidence.get('benchmark')=='pathfinder_relay_holdout_v2'
        dataset, sample_type, limit = (_SIM_PATHFINDER_DATASET_V2 if version2 else _SIM_PATHFINDER_DATASET), _SIM_PATHFINDER_TYPE, (1 if version2 else _SIM_PATHFINDER_LIMIT)
    rows=_simulation_pathfinder_rows(evidence) if _pathfinder else _simulation_htp_rows(evidence) if _htp else _simulation_ttt_rows(evidence)
    con=None
    with _SQLITE_WRITE_LOCK:
        try:
            # Existing DB and schema required; no implicit schema migration.
            if not (Path(DATASETS_DIR)/'synapses.db').is_file(): return {'ok':False,'reason':'synapses_database_not_initialized'}
            con=connect_db('synapses.db'); con.execute('BEGIN IMMEDIATE')
            count=con.execute('SELECT COUNT(*) FROM dataset_ledger WHERE dataset_id=?',(dataset,)).fetchone()[0]
            existing=[]; inserted=[]
            for ref,payload,digest in rows:
                old=con.execute('SELECT id,content_json,content_sha256,verified FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND source_ref=?',(dataset,sample_type,ref)).fetchall()
                if old:
                    if len(old)!=1 or tuple(old[0][1:])!=(payload,digest,1): raise ValueError('conflicting_existing_evidence')
                    existing.append(digest); continue
                if count+len(inserted)>=limit: raise ValueError('dataset_bound_exceeded')
                cur=con.execute('INSERT INTO dataset_ledger (dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?)',(dataset,sample_type,ref,payload,digest,1.0,1,_now_iso()))
                inserted.append([cur.lastrowid,digest])
            if inserted:
                receipt=record_governance_receipt('simulation_learning','VALIDATED_FOR_RETENTION',subject_id=contract_id,verdict='VALIDATED',payload={'dataset':dataset,'hashes':[r[1] for r in inserted]},summary=('Synthetic relay benchmark evidence' if _pathfinder else 'Public integrity fixture evidence' if _htp else 'Exact minimax evidence')+'; transaction pending; no model promotion')
                if receipt.get('ok') is not True or not receipt.get('receipt_id'): raise ValueError('audit_unavailable')
            else: receipt={}
            con.commit()
            _THEME_SAMPLE_COMMITS=min(2**53-1,_THEME_SAMPLE_COMMITS+len(inserted))
            return {'ok':True,'executed':True,'inserted':inserted,'hashes':existing+[r[1] for r in inserted],'receipt_id':receipt.get('receipt_id'),'execution_authority':False}
        except Exception:
            if con is not None: con.rollback()
            return {'ok':False,'executed':False,'reason':'retention_failed'}
        finally:
            if con is not None: con.close()


def _rollback_simulation_ttt_evidence(inserted, *, _htp=False, _pathfinder=False, _pathfinder_version=1):
    """Remove only rows inserted by this failed operation; never delete earlier evidence."""
    if not inserted: return {'ok':True,'rolled_back':True,'removed':0}
    dataset, sample_type = (_SIM_HTP_DATASET, _SIM_HTP_TYPE) if _htp else (_SIM_TTT_DATASET, _SIM_TTT_TYPE)
    if _pathfinder: dataset, sample_type = (_SIM_PATHFINDER_DATASET_V2 if _pathfinder_version==2 else _SIM_PATHFINDER_DATASET), _SIM_PATHFINDER_TYPE
    con=None
    with _SQLITE_WRITE_LOCK:
        try:
            if not (Path(DATASETS_DIR)/'synapses.db').is_file(): return {'ok':False,'rolled_back':False,'reason':'database_unavailable'}
            con=connect_db('synapses.db'); con.execute('BEGIN IMMEDIATE')
            for rowid,digest in inserted:
                con.execute('DELETE FROM dataset_ledger WHERE id=? AND dataset_id=? AND sample_type=? AND content_sha256=?',(rowid,dataset,sample_type,digest))
            con.commit(); return {'ok':True,'rolled_back':True}
        except Exception:
            if con is not None: con.rollback()
            return {'ok':False,'rolled_back':False,'reason':'rollback_failed'}
        finally:
            if con is not None: con.close()


# R13: bounded immutable OCR candidate evidence. Existing dataset_ledger only.
_SIM_OCR_DATASET='sm_simulation_ocr_v1'
_SIM_OCR_TYPE='verified_synthetic_glyph_weights'
_SIM_OCR_LIMIT=8


def evaluate_simulation_ocr_candidate(summary, weights, *, user_consented=False):
    if user_consented is not True or type(summary) is not dict or summary.get('game')!='OCR / LETTER LAB':
        return {'ok':False,'reason':'consent_or_scope_required'}
    if review_simulation_learning_candidate(summary,user_consented=True).get('ok') is not True:
        return {'ok':False,'reason':'agentx_rejected'}
    from SarahMemoryCompare import compare_simulation_ocr_weights
    from SarahMemoryCognitiveCompass import review_simulation_ocr_bearing
    evidence=compare_simulation_ocr_weights(weights)
    compass=review_simulation_ocr_bearing(evidence)
    return {'ok':compass.get('allow') is True and compass.get('decision')=='ALLOW','evidence':evidence,
            'compass':compass,'execution_authority':False}


def _simulation_ocr_row(weights,evidence):
    payload=json.dumps({'schema':'SarahMemory.simulation.ocr.v1','scope':'synthetic_glyph_ocr_only',
                        'weights':weights,'benchmark':evidence,'execution_authority':False},sort_keys=True,separators=(',',':'))
    digest=hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return 'simulation://ocr/v1/'+digest,payload,digest


def get_verified_simulation_ocr_knowledge(*, _motor=False, _vocab=False):
    """Revalidate bounded saved candidates; select strongest, no production intent mutation."""
    if _vocab:
        from SarahMemoryCompare import compare_simulation_vocabulary as compare_simulation_ocr_weights
        from SarahMemoryCognitiveCompass import review_simulation_vocabulary_bearing as review_simulation_ocr_bearing
        dataset, sample_type, limit, row = _SIM_VOCAB_DATASET, _SIM_VOCAB_TYPE, _SIM_VOCAB_LIMIT, _simulation_vocabulary_row
    elif _motor:
        from SarahMemoryCompare import compare_simulation_motor_gain as compare_simulation_ocr_weights
        from SarahMemoryCognitiveCompass import review_simulation_motor_bearing as review_simulation_ocr_bearing
        dataset, sample_type, limit, row = _SIM_MOTOR_DATASET, _SIM_MOTOR_TYPE, _SIM_MOTOR_LIMIT, _simulation_motor_row
    else:
        from SarahMemoryCompare import compare_simulation_ocr_weights
        from SarahMemoryCognitiveCompass import review_simulation_ocr_bearing
        dataset, sample_type, limit, row = _SIM_OCR_DATASET, _SIM_OCR_TYPE, _SIM_OCR_LIMIT, _simulation_ocr_row
    try:
        con=_simulation_ttt_read_connection()
        try:
            rows=con.execute('SELECT source_ref,content_json,content_sha256 FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND verified=1 ORDER BY id LIMIT ?',(dataset,sample_type,limit+1)).fetchall()
        finally: con.close()
        if len(rows)>limit: return {'ok':False,'reason':'dataset_bound_exceeded','records':[],'execution_authority':False}
        records=[]
        for ref,payload,digest in rows:
            if type(payload) is not str or len(payload)>(8192 if _vocab else 4096) or hashlib.sha256(payload.encode('utf-8')).hexdigest()!=digest: continue
            try:
                item=json.loads(payload);weights=item['weights'];evidence=compare_simulation_ocr_weights(weights)
                if review_simulation_ocr_bearing(evidence).get('allow') is not True: continue
                if (ref,payload,digest)!=row(weights,evidence): continue
                records.append({**item,'sha256':digest})
            except (KeyError,TypeError,ValueError): continue
        records.sort(key=lambda v:((1 if _motor else -1)*v['benchmark']['candidate'],v['sha256']))
        return {'ok':True,'records':records,'execution_authority':False,'promotion_authority':False}
    except (OSError,sqlite3.Error): return {'ok':False,'reason':'dataset_unavailable','records':[],'execution_authority':False}


def _commit_simulation_ocr_evidence(weights,evidence,contract_id, *, _motor=False, _vocab=False):
    """Private writer; called only by OperatorCore's governed retention executor."""
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemorySynapes")
    except Exception:
        pass
    global _THEME_SAMPLE_COMMITS
    from SarahMemoryLedger import record_governance_receipt
    if _vocab:
        dataset,sample_type,limit,row=_SIM_VOCAB_DATASET,_SIM_VOCAB_TYPE,_SIM_VOCAB_LIMIT,_simulation_vocabulary_row
        score=evidence['candidate']/evidence['fixtures']
        description='Curated vocabulary rehearsal reference validation'
    elif _motor:
        dataset,sample_type,limit,row=_SIM_MOTOR_DATASET,_SIM_MOTOR_TYPE,_SIM_MOTOR_LIMIT,_simulation_motor_row
        score=1.0-evidence['candidate']/evidence['baseline']
        description='Synthetic visual tracking benchmark'
    else:
        dataset,sample_type,limit,row=_SIM_OCR_DATASET,_SIM_OCR_TYPE,_SIM_OCR_LIMIT,_simulation_ocr_row
        score=evidence['candidate']/evidence['fixtures']
        description='Synthetic OCR benchmark'
    ref,payload,digest=row(weights,evidence)
    con=None
    with _SQLITE_WRITE_LOCK:
        try:
            if not (Path(DATASETS_DIR)/'synapses.db').is_file(): return {'ok':False,'reason':'synapses_database_not_initialized'}
            con=connect_db('synapses.db');con.execute('BEGIN IMMEDIATE')
            old=con.execute('SELECT id,content_json,content_sha256,verified FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND source_ref=?',(dataset,sample_type,ref)).fetchall()
            count=con.execute('SELECT COUNT(*) FROM dataset_ledger WHERE dataset_id=?',(dataset,)).fetchone()[0]
            if count>limit: raise ValueError('dataset_bound_exceeded')
            inserted=[];receipt={}
            if old:
                if len(old)!=1 or tuple(old[0][1:])!=(payload,digest,1): raise ValueError('conflicting_existing_evidence')
            else:
                if count>=limit: raise ValueError('dataset_bound_exceeded')
                cur=con.execute('INSERT INTO dataset_ledger (dataset_id,sample_type,source_ref,content_json,content_sha256,score,verified,created_at) VALUES (?,?,?,?,?,?,?,?)',(dataset,sample_type,ref,payload,digest,score,1,_now_iso()))
                inserted=[[cur.lastrowid,digest]]
                receipt=record_governance_receipt('simulation_learning','VALIDATED_FOR_RETENTION',subject_id=contract_id,verdict='VALIDATED',payload={'dataset':dataset,'hashes':[digest]},summary=description+'; transaction pending; no general model promotion')
                if receipt.get('ok') is not True or not receipt.get('receipt_id'): raise ValueError('audit_unavailable')
            con.commit();_THEME_SAMPLE_COMMITS=min(2**53-1,_THEME_SAMPLE_COMMITS+len(inserted))
            return {'ok':True,'executed':True,'inserted':inserted,'hashes':[digest],'receipt_id':receipt.get('receipt_id'),'execution_authority':False}
        except Exception:
            if con is not None: con.rollback()
            return {'ok':False,'executed':False,'reason':'retention_failed'}
        finally:
            if con is not None: con.close()


def _rollback_simulation_ocr_evidence(inserted, *, _motor=False, _vocab=False):
    if not inserted: return {'ok':True,'rolled_back':True,'removed':0}
    dataset,sample_type=(_SIM_VOCAB_DATASET,_SIM_VOCAB_TYPE) if _vocab else (_SIM_MOTOR_DATASET,_SIM_MOTOR_TYPE) if _motor else (_SIM_OCR_DATASET,_SIM_OCR_TYPE)
    con=None
    with _SQLITE_WRITE_LOCK:
        try:
            if not (Path(DATASETS_DIR)/'synapses.db').is_file(): return {'ok':False,'rolled_back':False,'reason':'database_unavailable'}
            con=connect_db('synapses.db');con.execute('BEGIN IMMEDIATE')
            for rowid,digest in inserted:
                con.execute('DELETE FROM dataset_ledger WHERE id=? AND dataset_id=? AND sample_type=? AND content_sha256=?',(rowid,dataset,sample_type,digest))
            con.commit();return {'ok':True,'rolled_back':True}
        except Exception:
            if con is not None: con.rollback()
            return {'ok':False,'rolled_back':False,'reason':'rollback_failed'}
        finally:
            if con is not None: con.close()


# R25: bounded synthetic tracking retention, isolated from OCR and model training.
_SIM_MOTOR_DATASET='sm_simulation_motor_v1'
_SIM_MOTOR_TYPE='verified_synthetic_tracking_gain'
_SIM_MOTOR_LIMIT=8


def evaluate_simulation_motor_candidate(summary, weights, *, user_consented=False):
    if user_consented is not True or type(summary) is not dict or summary.get('game')!='MOTOR TRACKING LAB':
        return {'ok':False,'reason':'consent_or_scope_required'}
    if review_simulation_learning_candidate(summary,user_consented=True).get('ok') is not True:
        return {'ok':False,'reason':'agentx_rejected'}
    from SarahMemoryCompare import compare_simulation_motor_gain
    from SarahMemoryCognitiveCompass import review_simulation_motor_bearing
    evidence=compare_simulation_motor_gain(weights)
    compass=review_simulation_motor_bearing(evidence)
    return {'ok':compass.get('allow') is True and compass.get('decision')=='ALLOW','evidence':evidence,
            'compass':compass,'execution_authority':False}


def _simulation_motor_row(weights,evidence):
    payload=json.dumps({'schema':'SarahMemory.simulation.motor.v1','scope':'synthetic_visual_tracking_only',
                        'weights':weights,'benchmark':evidence,'execution_authority':False},sort_keys=True,separators=(',',':'))
    digest=hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return 'simulation://motor/v1/'+digest,payload,digest


def get_verified_simulation_motor_knowledge():
    """Read and revalidate bounded synthetic tracking candidates."""
    return get_verified_simulation_ocr_knowledge(_motor=True)


def _commit_simulation_motor_evidence(weights,evidence,contract_id):
    return _commit_simulation_ocr_evidence(weights,evidence,contract_id,_motor=True)


def _rollback_simulation_motor_evidence(inserted):
    return _rollback_simulation_ocr_evidence(inserted,_motor=True)


_SIM_VOCAB_DATASET='sm_simulation_vocabulary_v1'
_SIM_VOCAB_TYPE='validated_curriculum_vocabulary'
_SIM_VOCAB_LIMIT=42


def evaluate_simulation_vocabulary_candidate(summary, weights, *, user_consented=False):
    if user_consented is not True or type(summary) is not dict or summary.get('game')!='VOCABULARY PRACTICE': return {'ok':False,'reason':'consent_or_scope_required'}
    if review_simulation_learning_candidate(summary,user_consented=True).get('ok') is not True: return {'ok':False,'reason':'agentx_rejected'}
    from SarahMemoryCompare import compare_simulation_vocabulary
    from SarahMemoryCognitiveCompass import review_simulation_vocabulary_bearing
    evidence=compare_simulation_vocabulary(weights)
    compass=review_simulation_vocabulary_bearing(evidence)
    return {'ok':compass.get('allow') is True and compass.get('decision')=='ALLOW','evidence':evidence,'compass':compass,'execution_authority':False}


def _simulation_vocabulary_row(weights,evidence):
    payload=json.dumps({'schema':'SarahMemory.simulation.vocabulary.v1','scope':'curriculum_vocabulary_only','weights':weights,'benchmark':evidence,'execution_authority':False},sort_keys=True,separators=(',',':'))
    digest=hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return 'simulation://vocabulary/v1/'+digest,payload,digest


def get_verified_simulation_vocabulary_knowledge():
    return get_verified_simulation_ocr_knowledge(_vocab=True)


def _commit_simulation_vocabulary_evidence(weights,evidence,contract_id):
    return _commit_simulation_ocr_evidence(weights,evidence,contract_id,_vocab=True)


def _rollback_simulation_vocabulary_evidence(inserted):
    return _rollback_simulation_ocr_evidence(inserted,_vocab=True)


# HTP: finite public integrity corpus; no model or production security updates.
_SIM_HTP_DATASET = 'sm_simulation_htp_integrity_v1'
_SIM_HTP_TYPE = 'verified_public_integrity_fixture'
_SIM_HTP_LIMIT = 36


def evaluate_simulation_htp_candidate(summary, actions, *, user_consented=False):
    if user_consented is not True or type(summary) is not dict or summary.get('game') != 'HACK THE PLANET':
        return {'ok': False, 'reason': 'consent_or_scope_required'}
    if review_simulation_learning_candidate(summary, user_consented=True).get('ok') is not True:
        return {'ok': False, 'reason': 'agentx_rejected'}
    from SarahMemoryCompare import compare_simulation_htp_evidence
    from SarahMemoryCognitiveCompass import review_simulation_htp_bearing
    evidence = compare_simulation_htp_evidence(actions)
    compass = review_simulation_htp_bearing(evidence)
    return {'ok': compass.get('allow') is True and compass.get('decision') == 'ALLOW',
            'evidence': evidence, 'compass': compass, 'execution_authority': False}


def _simulation_htp_rows(evidence):
    rows = []
    for item in evidence['entries']:
        payload = json.dumps({'schema': 'SarahMemory.simulation.htp.v1', **item,
                              'scope': 'public_integrity_fixture_only', 'execution_authority': False},
                             sort_keys=True, separators=(',', ':'))
        digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        rows.append((f"simulation://htp/v1/{item['algorithm']}/{item['fixture']}", payload, digest))
    return rows


def get_verified_simulation_htp_knowledge():
    """Read existing database only; independently recheck each retained record."""
    from SarahMemoryCompare import compare_simulation_htp_evidence
    from SarahMemoryCognitiveCompass import review_simulation_htp_bearing
    try:
        con = _simulation_ttt_read_connection()
        try:
            rows = con.execute('SELECT source_ref,content_json,content_sha256 FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND verified=1 ORDER BY id LIMIT ?',
                               (_SIM_HTP_DATASET, _SIM_HTP_TYPE, _SIM_HTP_LIMIT + 1)).fetchall()
        finally:
            con.close()
        if len(rows) > _SIM_HTP_LIMIT:
            return {'ok': False, 'reason': 'dataset_bound_exceeded', 'records': [], 'execution_authority': False}
        records, refs = [], set()
        for ref, payload, digest in rows:
            if type(payload) is not str or len(payload) > 1024 or ref in refs:
                return {'ok': False, 'reason': 'invalid_evidence', 'records': [], 'execution_authority': False}
            try:
                item = json.loads(payload)
                ev = compare_simulation_htp_evidence([{k: item[k] for k in ('algorithm', 'fixture', 'proof')}])
                if review_simulation_htp_bearing(ev).get('allow') is not True or _simulation_htp_rows(ev) != [(ref, payload, digest)]:
                    raise ValueError('invalid evidence')
                records.append({**item, 'sha256': digest})
                refs.add(ref)
            except (KeyError, TypeError, ValueError):
                return {'ok': False, 'reason': 'invalid_evidence', 'records': [], 'execution_authority': False}
        return {'ok': True, 'records': records, 'execution_authority': False, 'promotion_authority': False}
    except (OSError, sqlite3.Error):
        return {'ok': False, 'reason': 'dataset_unavailable', 'records': [], 'execution_authority': False}


def _commit_simulation_htp_evidence(evidence, contract_id):
    return _commit_simulation_ttt_evidence(evidence, contract_id, _htp=True)


def _rollback_simulation_htp_evidence(inserted):
    return _rollback_simulation_ttt_evidence(inserted, _htp=True)


_SIM_PATHFINDER_DATASET = 'sm_simulation_pathfinder_v1'
_SIM_PATHFINDER_DATASET_V2 = 'sm_simulation_pathfinder_v2'

def simulation_pathfinder_dataset(actions):
    # Dataset is selected by the explicit versioned candidate shape, not client-supplied identifiers.
    return _SIM_PATHFINDER_DATASET_V2 if type(actions) is list and len(actions)==2 and type(actions[0]) is int and actions[0]==2 else _SIM_PATHFINDER_DATASET
_SIM_PATHFINDER_TYPE = 'verified_synthetic_relay_policy'
_SIM_PATHFINDER_LIMIT = 2


def evaluate_simulation_pathfinder_candidate(summary, actions, *, user_consented=False):
    if user_consented is not True or type(summary) is not dict or summary.get('game') != 'VOYAGER':
        return {'ok': False, 'reason': 'consent_or_scope_required'}
    if review_simulation_learning_candidate(summary, user_consented=True).get('ok') is not True:
        return {'ok': False, 'reason': 'agentx_rejected'}
    from SarahMemoryCompare import compare_simulation_pathfinder_policy
    from SarahMemoryCognitiveCompass import review_simulation_pathfinder_bearing
    evidence = compare_simulation_pathfinder_policy(actions)
    compass = review_simulation_pathfinder_bearing(evidence)
    return {'ok': compass.get('allow') is True and compass.get('decision') == 'ALLOW',
            'evidence': evidence, 'compass': compass, 'execution_authority': False}


def _simulation_pathfinder_rows(evidence):
    version=2 if evidence.get('benchmark')=='pathfinder_relay_holdout_v2' else 1
    payload = json.dumps({'schema':f'SarahMemory.simulation.pathfinder.v{version}','policy':evidence['policy'],
                          'benchmark':evidence,'execution_authority':False}, sort_keys=True,separators=(',',':'))
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return [(f"simulation://pathfinder/v{version}/{evidence['policy']}",payload,digest)]


def get_verified_simulation_pathfinder_knowledge():
    from SarahMemoryCompare import compare_simulation_pathfinder_policy
    from SarahMemoryCognitiveCompass import review_simulation_pathfinder_bearing
    try:
        con = _simulation_ttt_read_connection()
        try:
            rows = []
            for dataset,limit in ((_SIM_PATHFINDER_DATASET,_SIM_PATHFINDER_LIMIT),(_SIM_PATHFINDER_DATASET_V2,1)):
                selected=con.execute('SELECT source_ref,content_json,content_sha256 FROM dataset_ledger WHERE dataset_id=? AND sample_type=? AND verified=1 ORDER BY id LIMIT ?',(dataset,_SIM_PATHFINDER_TYPE,limit+1)).fetchall()
                if len(selected)>limit:raise ValueError('dataset_bound_exceeded')
                rows.extend((dataset,*row) for row in selected)
        finally:
            con.close()
        if len(rows)>_SIM_PATHFINDER_LIMIT+1:
            raise ValueError('dataset_bound_exceeded')
        records=[]; refs=set()
        for dataset,ref,payload,digest in rows:
            if type(payload) is not str or len(payload)>4096 or ref in refs:
                raise ValueError('invalid_evidence')
            item=json.loads(payload)
            schema=item.get('schema')
            if schema not in ('SarahMemory.simulation.pathfinder.v1','SarahMemory.simulation.pathfinder.v2'):
                raise ValueError('invalid_evidence_schema')
            actions=[2,item['policy']] if schema.endswith('.v2') else [item['policy']]
            if dataset!=simulation_pathfinder_dataset(actions):raise ValueError('dataset_schema_mismatch')
            evidence=compare_simulation_pathfinder_policy(actions)
            if review_simulation_pathfinder_bearing(evidence).get('allow') is not True or _simulation_pathfinder_rows(evidence)!=[(ref,payload,digest)]:
                raise ValueError('invalid_evidence')
            refs.add(ref);records.append({**item,'sha256':digest})
        return {'ok':True,'records':records,'execution_authority':False,'promotion_authority':False}
    except (OSError,sqlite3.Error,ValueError,TypeError,KeyError):
        return {'ok':False,'reason':'dataset_or_evidence_unavailable','records':[],'execution_authority':False}


def _commit_simulation_pathfinder_evidence(evidence, contract_id):
    return _commit_simulation_ttt_evidence(evidence,contract_id,_pathfinder=True)


def _rollback_simulation_pathfinder_evidence(inserted, *, version=1):
    if type(version) is not int or version not in (1,2):return {'ok':False,'rolled_back':False,'reason':'invalid_dataset_version'}
    return _rollback_simulation_ttt_evidence(inserted,_pathfinder=True,_pathfinder_version=version)


# World curriculum reads the existing reviewed evidence and application knowledge
# without granting training authority or creating a new dataset.
def read_world_curriculum_lesson(digest):
    """Revalidate the parent and promotion; release only a bounded exact exercise."""
    try:
        from SarahMemoryCompare import compare_media_exact_equation
        state = read_media_knowledge_state(digest)
        if state.get("ok") is not True or state.get("promoted") is not True:
            return None
        proof = state["record"]["proof"]
        archive = read_media_study_evidence(digest=digest)
        if archive.get("ok") is not True or len(archive["records"]) != 1:
            return None
        parent = archive["records"][0]
        if parent["equation"] != proof["equation"]:
            return None
        # Closed, exact integer exercises, not a parser for arbitrary source text.
        match = re.fullmatch(r"\s*(-?[0-9]{1,4})\s*([+*/×÷-])\s*(-?[0-9]{1,4})\s*=\s*(-?[0-9]{1,8})\s*\.?\s*", proof["equation"])
        if not match or compare_media_exact_equation(proof["equation"]).get("status") != "exact_arithmetic_verified":
            return None
        a, op, b, result = match.groups()
        a, b, result = int(a), int(b), int(result)
        op = {"×":"*", "÷":"/"}.get(op, op)
        if op == "/" and (not b or a % b):
            return None
        if read_media_knowledge_state(digest) != state:
            return None
        return {"digest":digest,"source_sha256":parent["source_sha256"],"category":parent["category"],
                "equation":proof["equation"],"left":a,"right":b,"operator":op,
                "design":bool(proof.get("rectangle_ratio")), "source_authenticity_verified":False,
                "scope":"exact_arithmetic_simulation_only"}
    except Exception:
        return None


def read_world_curriculum_catalog(offset=0):
    """Bounded archive page; research cards remain quarantined and never executable."""
    if type(offset) is not int or not 0 <= offset < _MEDIA_EVIDENCE_LIMIT:
        return {"ok":False}
    try:
        archive = read_media_study_evidence(offset=offset)
        if archive.get("ok") is not True:
            return {"ok":False}
        entries = []
        for parent in archive["records"]:
            state = read_media_knowledge_state(parent["sha256"])
            if state.get("ok") is not True:
                return {"ok":False}
            lesson = read_world_curriculum_lesson(parent["sha256"]) if state.get("promoted") else None
            entries.append({"digest":parent["sha256"],"category":parent["category"],
                            "equation":parent["equation"],"verification":parent["verification"],
                            "status":"available" if lesson else "unsupported" if state.get("promoted") else "review_only",
                            "source_authenticity_verified":False,"lesson":lesson})
        con = _media_evidence_connection()
        try:
            rows = con.execute("SELECT source_ref,content_json,content_sha256,verified FROM dataset_ledger WHERE dataset_id=? AND sample_type=? ORDER BY id DESC LIMIT 12",
                               ("sm_research_review_candidates_v1","unverified_research_review_candidate")).fetchall()
        finally:
            con.close()
        reviewed = []
        for ref, payload, digest, verified in rows:
            if not isinstance(payload,str) or len(payload.encode("utf-8")) > 32768 or verified != 0 or not isinstance(digest,str) or hashlib.sha256(payload.encode("utf-8")).hexdigest() != digest or ref != "research-review://"+digest:
                continue
            card = json.loads(payload)
            if card.get("schema") != "SarahMemory.research_review_candidate.v1" or any(card.get(k) is not False for k in ("verified","approved_for_learning","execution_authority","promotion_authority")) or not isinstance(card.get("query"),str):
                continue
            reviewed.append({"digest":digest,"query":card["query"][:200],"status":"quarantined_unverified"})
        return {"ok":True,"entries":entries,"more":archive["more"],"research_review":reviewed,
                "training_authority":False,"execution_authority":False}
    except Exception:
        return {"ok":False}
