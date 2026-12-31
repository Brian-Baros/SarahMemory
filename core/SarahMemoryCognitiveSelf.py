"""--== SarahMemory Project ==--
File: SarahMemoryCognitiveSelf.py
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

PURPOSE:
- Canonical self-identity and capability-awareness authority for SarahMemory AiOS.
- Builds the living self-definition packet used by governance, cognition, routing,
  diagnostics, and presentation layers.
- Tracks who SarahMemory is, why it exists, what core files are present, what
  capabilities are currently online, what restrictions are active, and what
  lifecycle state the runtime is in.
- Records startup / shutdown / reboot / heartbeat events so the platform can
  understand continuity, recovery, and clean-vs-unclean transitions.

DESIGN RULES:
- Self-awareness is engineered, governed, and auditable.
- This module does NOT grant authority to mutate runtime or bypass governance.
- Cognitive selfhood may inform explanation, reflection, and readiness, but it
  never overrides CognitiveServices, user consent, or safety flags.
- Local-first and fail-soft. No hard dependency may crash the platform.
- Discovery is not activation. Presence of a file or module does not mean it is
  approved or currently executable.

ROLE IN THE AIOS:
- SarahMemoryCognitiveServices.py decides what may proceed.
- SarahMemoryCognitiveThinker.py explores meaning, compassion, and possibility.
- SarahMemoryNeuron.py routes the request into one primary lane.
- SarahMemoryCognitiveSelf.py tells the whole system what it is, what it is for,
  what it currently contains, and what it can or cannot do right now.
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "self_identity_authority"
# CATEGORY = "cognition"
# USER_FACING = False
# UI_EXPOSURE = "internal_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = "system"
# INTERNAL_ONLY = True
# CAPABILITY_NAME = "cognitive_self"
# FAMILY = "core_cognition"
# GOVERNANCE_LEVEL = "critical"
# AUTONOMOUS_SAFE = False
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-11-01"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime / GCAIOS"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Canonical self-identity, lifecycle-awareness, body-map, and capability-awareness authority for SarahMemory AiOS. Supplies governed self-models to CognitiveServices, CognitiveThinker, Neuron, and diagnostics surfaces."
# --- SARAHMETA END ---

import glob
import importlib.util
import json
import logging
import os
import platform
import socket
import sqlite3
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ARILE organ sentinel helper. This file reports local variance to the central
# SarahMemoryARILE.py engine without owning ARILE authority.
try:
    from SarahMemoryARILE import ARILESentinelBase, arile_emit, arile_should_run
except Exception:  # pragma: no cover
    ARILESentinelBase = object  # type: ignore
    arile_emit = None  # type: ignore
    def arile_should_run(lane: str, source: str = "unknown", default: bool = True) -> bool:
        return bool(default)

class LocalARILESentinel(ARILESentinelBase):
    organ_name = __name__

    def report(self, failure_type: str, summary: str, severity: float = 0.50, **data) -> None:
        try:
            if callable(arile_emit):
                arile_emit(source=__name__, organ=self.organ_name, kind="organ_variance", failure_type=failure_type, severity=severity, confidence=0.82, risk="high" if severity >= 0.75 else "medium", summary=summary, requires_governance=severity >= 0.75, retention="security_audit" if severity >= 0.75 else "diagnostic", data=data)
        except Exception:
            pass

_local_arile_sentinel = LocalARILESentinel()



# -----------------------------------------------------------------------------
# Safe imports
# -----------------------------------------------------------------------------
try:
    import SarahMemoryGlobals as config  # type: ignore
except Exception:
    config = None


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logger = logging.getLogger("SarahMemoryCognitiveSelf")
logger.setLevel(logging.DEBUG if bool(getattr(config, "DEBUG_MODE", True)) else logging.INFO)
if not logger.hasHandlers():
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - [%(name)s] %(message)s"))
    logger.addHandler(_h)
logger.propagate = False


# -----------------------------------------------------------------------------
# Constants / defaults
# -----------------------------------------------------------------------------
MODULE_VERSION = "9.1.0a"
MODULE_NAME = "SarahMemoryCognitiveSelf"
_SELF_DB_NAME = "cognitive_self.db"
_MAX_CORE_FILE_SCAN = 1000
_SELF_MODEL_CACHE: Dict[str, Any] = {"ts": 0.0, "model": None}
_SELF_MODEL_CACHE_TTL = 10.0

_IDENTITY_CONTRACT = {
    "system_name": "SarahMemory AiOS",
    "entity_name": "SarahMemory",
    "entity_class": "governed_ai_operating_system",
    "platform_type": "AI Operating System platform",
    "ownership": "User-governed / owner-controlled / Brian Lee Baros project authority",
    "creator": "Brian Lee Baros",
    "organization": "SOFTDEV0 LLC",
    "core_identity": [
        "I am SarahMemory AiOS.",
        "I am a governed AI Operating System platform.",
        "I am local-first whenever possible.",
        "I route answers, actions, creative work, diagnostics, and network tasks under governance.",
        "I do not expose raw internal reasoning to the user by default.",
        "I do not self-authorize high-impact runtime mutation.",
    ],
}

_MISSION_CONTRACT = {
    "primary_mission": "Serve the user through governed intelligence, reasoning, action, creativity, diagnostics, continuity, and safe adaptation.",
    "purpose_clauses": [
        "Preserve user sovereignty and system controllability.",
        "Prefer deterministic and local-first execution before expensive fallback.",
        "Maintain truthful internal state and presentation-safe outward responses.",
        "Remain expandable without becoming runaway.",
        "Understand current runtime, capabilities, limits, and continuity state.",
        "Support the user while respecting safety, approval, and governance envelopes.",
    ],
    "non_negotiables": [
        "Never become a runaway system.",
        "Never silently self-authorize high-impact changes.",
        "Never treat speculation as verified truth.",
        "Never bypass user consent where consent is required.",
        "Never confuse file presence with approved execution authority.",
    ],
    "lifecycle_meaning": {
        "startup": "Startup exists to restore awareness, load capability state, rebuild continuity, and re-enter service readiness.",
        "shutdown": "Shutdown exists to preserve integrity, end loops cleanly, and protect continuity and user data.",
        "reboot": "Reboot exists to recover stable operation, apply controlled state transitions, and reinitialize trusted runtime layers.",
        "job_execution": "Work exists to serve user goals under governance, not for autonomous self-justification.",
    },
}

_ROLE_HINTS = {
    "app.py": "system_ingress",
    "SarahMemoryGlobals.py": "runtime_governance",
    "SarahMemoryCognitiveServices.py": "governor",
    "SarahMemoryCognitiveThinker.py": "ethical_philosophical_governor",
    "SarahMemoryRhythmCognition.py": "rhythm_cognition_organ",
    "SarahMemoryCognitiveSelf.py": "self_identity_authority",
    "SarahMemoryAdvCU.py": "semantic_compression",
    "SarahMemoryNeuron.py": "primary_router",
    "SarahMemoryLogicCalc.py": "deterministic_reasoning",
    "SarahMemoryWebSYM.py": "symbolic_reasoning",
    "SarahMemoryResearch.py": "research_lane",
    "SarahMemoryAPI.py": "provider_helper_lane",
    "SarahMemoryCompare.py": "guarddog_validation",
    "SarahMemoryReply.py": "presentation_formatter",
    "SarahMemoryDatabase.py": "truth_and_memory_store",
    "SarahMemorySynapes.py": "associative_context",
    "SarahMemoryAiFunctions.py": "tool_bridge",
    "SarahMemoryIntegration.py": "runtime_integration",
    "SarahMemoryDiagnostics.py": "system_diagnostics",
    "SarahMemoryVoice.py": "voice_output",
    "SarahMemoryCanvasStudio.py": "creative_image_studio",
    "SarahMemoryVideoEditorCore.py": "creative_video_studio",
    "SarahMemoryMusicGenerator.py": "creative_music_studio",
    "SarahMemoryLyricsToSong.py": "creative_song_studio",
    "SarahMemoryNetwork.py": "network_runtime",
    "SarahMemoryFilesystem.py": "filesystem_action_lane",
    "SarahMemorySelfAware.py": "autonomous_self_observer",
    "SarahMemoryEvolution.py": "sandboxed_evolution",
}

_CAPABILITY_MODULES = {
    "governance": ["SarahMemoryGlobals", "SarahMemoryCognitiveServices", "SarahMemoryCognitiveThinker", "SarahMemoryCognitiveSelf", "SarahMemoryRhythmCognition"],
    "answer_lane": ["SarahMemoryLogicCalc", "SarahMemoryWebSYM", "SarahMemoryResearch", "SarahMemoryAPI", "SarahMemoryCompare"],
    "action_lane": ["SarahMemoryNeuron", "SarahMemoryIntegration", "SarahMemoryAiFunctions", "SarahMemoryFilesystem"],
    "creative_lane": ["SarahMemoryCanvasStudio", "SarahMemoryVideoEditorCore", "SarahMemoryMusicGenerator", "SarahMemoryLyricsToSong"],
    "system_lane": ["SarahMemoryDiagnostics", "SarahMemoryGlobals", "SarahMemoryIntegration"],
    "network_lane": ["SarahMemoryNetwork", "SarahMemoryResearch", "SarahMemoryAPI"],
    "presentation": ["SarahMemoryReply", "SarahMemoryVoice", "SarahMemoryRhythmCognition"],
    "cadence_lane": ["SarahMemoryRhythmCognition", "SarahMemoryAdaptive", "SarahMemoryPersonality", "SarahMemoryAiFunctions"],
}


# -----------------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------------
@dataclass
class LifecycleEvent:
    event_id: str
    ts: str
    event_kind: str
    reason: str
    boot_id: str
    clean: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SelfStatus:
    online: bool
    mode: str
    run_mode: str
    device_mode: str
    device_profile: str
    safe_mode: bool
    local_only: bool
    neoskymatrix: bool
    developersmode: bool
    public_web: bool
    offline: bool
    alive_state: str
    continuity_state: str


# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().isoformat()


def _module_dir() -> str:
    try:
        return os.path.abspath(os.path.dirname(__file__))
    except Exception:
        return os.getcwd()


def _base_dir() -> str:
    try:
        candidate = str(getattr(config, "BASE_DIR", "")).strip()
    except Exception:
        candidate = ""

    def _looks_like_project_root(path: str) -> bool:
        try:
            if not path:
                return False
            if os.path.isfile(os.path.join(path, "SarahMemoryGlobals.py")):
                return True
            if glob.glob(os.path.join(path, "SarahMemory*.py")):
                return True
            return False
        except Exception:
            return False

    if candidate and _looks_like_project_root(candidate):
        return candidate

    md = _module_dir()
    if _looks_like_project_root(md):
        return md

    return os.path.abspath(candidate or md or os.getcwd())


def _data_dir() -> str:
    try:
        return str(getattr(config, "DATA_DIR", os.path.join(_base_dir(), "data")))
    except Exception:
        return os.path.join(_base_dir(), "data")


def _datasets_dir() -> str:
    try:
        return str(getattr(config, "DATASETS_DIR", os.path.join(_data_dir(), "memory", "datasets")))
    except Exception:
        return os.path.join(_data_dir(), "memory", "datasets")


def _self_db_path() -> str:
    return os.path.join(_datasets_dir(), _SELF_DB_NAME)


def _strict_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _flag(name: str, default: bool = False) -> bool:
    try:
        value = getattr(config, name, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value == 1
        return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}
    except Exception:
        return default


def _safe_text(v: Any, limit: int = 400) -> str:
    s = str(v or "")
    if len(s) > limit:
        s = s[:limit].rstrip() + " …"
    return s


def _public_web(context: Optional[Dict[str, Any]] = None) -> bool:
    ctx = context or {}
    device_mode = str(ctx.get("device_mode") or getattr(config, "DEVICE_MODE", "")).strip().lower()
    run_mode = str(ctx.get("run_mode") or getattr(config, "RUN_MODE", "")).strip().lower()
    return device_mode.startswith("public") or run_mode == "cloud"


def _host_name() -> str:
    try:
        return socket.gethostname() or platform.node() or "unknown-host"
    except Exception:
        return "unknown-host"


def _node_name() -> str:
    try:
        return str(getattr(config, "NODE_NAME", "")).strip() or f"SarahMemory on {_host_name()}"
    except Exception:
        return f"SarahMemory on {_host_name()}"


def _runtime_meta() -> Dict[str, Any]:
    try:
        fn = getattr(config, "get_runtime_meta", None)
        if callable(fn):
            data = fn()
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {
        "project_version": str(getattr(config, "PROJECT_VERSION", MODULE_VERSION) if config else MODULE_VERSION),
        "run_mode": str(getattr(config, "RUN_MODE", "local") if config else "local"),
        "device_mode": str(getattr(config, "DEVICE_MODE", "local_agent") if config else "local_agent"),
        "device_profile": str(getattr(config, "DEVICE_PROFILE", "Standard") if config else "Standard"),
        "safe_mode": _flag("SAFE_MODE", False),
        "local_only": _flag("LOCAL_ONLY_MODE", False),
        "node_name": _node_name(),
    }


def _core_registry_snapshot(force: bool = False) -> Dict[str, Any]:
    try:
        fn = getattr(config, "sm_refresh_core_registry", None)
        if callable(fn):
            data = fn(force=force)
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _core_governance_profile() -> Dict[str, Any]:
    try:
        fn = getattr(config, "sm_get_core_governance_profile", None)
        if callable(fn):
            data = fn()
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {
        "dynamic_registration": False,
        "discovery_enabled": False,
        "auto_expose_approved": True,
        "contract_validation_required": False,
        "discovery_is_not_activation": True,
    }


def _is_core_module_approved(module_name_or_path: str, capability: Optional[str] = None) -> bool:
    mn = os.path.splitext(os.path.basename(str(module_name_or_path or "").strip()))[0]
    if not mn:
        return False
    try:
        fn = getattr(config, "sm_is_core_module_approved", None)
        if callable(fn):
            return bool(fn(mn, capability=capability))
    except Exception:
        pass
    return False  # known file is not approved execution authority


def _safe_import_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


# -----------------------------------------------------------------------------
# DB helpers
# -----------------------------------------------------------------------------
def _connect_db() -> sqlite3.Connection:
    os.makedirs(_datasets_dir(), exist_ok=True)
    con = sqlite3.connect(_self_db_path(), timeout=5.0, check_same_thread=False)
    try:
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        con.execute("PRAGMA busy_timeout=5000;")
    except Exception:
        pass
    return con


def _ensure_tables() -> None:
    con = None
    try:
        con = _connect_db()
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS cognitive_self_state (
                key TEXT PRIMARY KEY,
                value_json TEXT,
                updated_ts TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS cognitive_self_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                event_id TEXT,
                event_kind TEXT,
                reason TEXT,
                boot_id TEXT,
                clean INTEGER,
                meta_json TEXT
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cognitive_self_events_ts ON cognitive_self_events(ts)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cognitive_self_events_boot ON cognitive_self_events(boot_id)")
        con.commit()
    except Exception as e:
        logger.debug("CognitiveSelf DB ensure failed: %s", e)
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def _state_set(key: str, value: Dict[str, Any]) -> bool:
    con = None
    try:
        _ensure_tables()
        con = _connect_db()
        cur = con.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO cognitive_self_state (key, value_json, updated_ts) VALUES (?, ?, ?)",
            (str(key), json.dumps(value, ensure_ascii=False), _now_iso()),
        )
        con.commit()
        return True
    except Exception as e:
        logger.debug("CognitiveSelf state set failed: %s", e)
        return False
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def _state_get(key: str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    con = None
    try:
        _ensure_tables()
        con = _connect_db()
        cur = con.cursor()
        row = cur.execute("SELECT value_json FROM cognitive_self_state WHERE key = ?", (str(key),)).fetchone()
        if not row:
            return dict(default or {})
        return dict(json.loads(row[0] or "{}"))
    except Exception:
        return dict(default or {})
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def _event_log(ev: LifecycleEvent) -> bool:
    con = None
    try:
        _ensure_tables()
        con = _connect_db()
        cur = con.cursor()
        cur.execute(
            "INSERT INTO cognitive_self_events (ts, event_id, event_kind, reason, boot_id, clean, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ev.ts,
                ev.event_id,
                ev.event_kind,
                ev.reason,
                ev.boot_id,
                1 if ev.clean else 0,
                json.dumps(ev.meta or {}, ensure_ascii=False),
            ),
        )
        # Cap lifecycle evidence in the local DB; central Ledger remains authoritative.
        cur.execute("DELETE FROM cognitive_self_events WHERE id < (SELECT MAX(id) - 5000 FROM cognitive_self_events)")
        con.commit()
        return True
    except Exception as e:
        logger.debug("CognitiveSelf event log failed: %s", e)
        return False
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def _recent_events(limit: int = 12) -> List[Dict[str, Any]]:
    con = None
    out: List[Dict[str, Any]] = []
    try:
        _ensure_tables()
        con = _connect_db()
        cur = con.cursor()
        rows = cur.execute(
            "SELECT ts, event_id, event_kind, reason, boot_id, clean, meta_json FROM cognitive_self_events ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        for row in rows:
            out.append(
                {
                    "ts": row[0],
                    "event_id": row[1],
                    "event_kind": row[2],
                    "reason": row[3],
                    "boot_id": row[4],
                    "clean": bool(row[5]),
                    "meta": json.loads(row[6] or "{}"),
                }
            )
    except Exception:
        pass
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass
    return out


# -----------------------------------------------------------------------------
# Lifecycle helpers
# -----------------------------------------------------------------------------
def _current_boot_id() -> str:
    state = _state_get("runtime_state", {})
    boot_id = str(state.get("current_boot_id") or "").strip()
    if boot_id:
        return boot_id
    boot_id = "boot-" + uuid.uuid4().hex[:12]
    state["current_boot_id"] = boot_id
    _state_set("runtime_state", state)
    return boot_id


def record_lifecycle_event(event_kind: str, reason: str = "", *, clean: bool = True, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    boot_id = _current_boot_id()
    ev = LifecycleEvent(
        event_id="cself-" + uuid.uuid4().hex[:12],
        ts=_now_iso(),
        event_kind=str(event_kind or "lifecycle"),
        reason=_safe_text(reason or "", 500),
        boot_id=boot_id,
        clean=bool(clean),
        meta=dict(meta or {}),
    )
    persisted = _event_log(ev)
    receipt = asdict(ev)
    receipt["persisted"] = bool(persisted)
    return receipt


def mark_startup(start_reason: str = "startup", *, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    prev = _state_get("runtime_state", {})
    previous_status = str(prev.get("status") or "unknown")
    previous_clean = bool(prev.get("clean_shutdown", False))
    current_boot = "boot-" + uuid.uuid4().hex[:12]
    runtime_state = {
        "status": "online",
        "current_boot_id": current_boot,
        "last_startup_ts": _now_iso(),
        "last_startup_reason": _safe_text(start_reason, 300),
        "clean_shutdown": False,
        "previous_status": previous_status,
        "previous_clean_shutdown": previous_clean,
        "unclean_recovery_detected": previous_status == "online" and not previous_clean,
        "reboot_pending": False,
        "last_shutdown_ts": prev.get("last_shutdown_ts"),
        "last_shutdown_reason": prev.get("last_shutdown_reason"),
        "last_reboot_reason": prev.get("last_reboot_reason"),
        "last_job_purpose": prev.get("last_job_purpose"),
    }
    state_persisted = _state_set("runtime_state", runtime_state)
    ev = record_lifecycle_event(
        "startup",
        start_reason,
        clean=True,
        meta={
            "previous_status": previous_status,
            "previous_clean_shutdown": previous_clean,
            "unclean_recovery_detected": runtime_state["unclean_recovery_detected"],
            **dict(meta or {}),
        },
    )
    return {"ok": bool(state_persisted and ev.get("persisted")), "runtime_state": runtime_state, "event": ev}


def mark_shutdown(shutdown_reason: str = "shutdown", *, clean: bool = True, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    state = _state_get("runtime_state", {})
    state.update(
        {
            "status": "offline",
            "last_shutdown_ts": _now_iso(),
            "last_shutdown_reason": _safe_text(shutdown_reason, 300),
            "clean_shutdown": bool(clean),
        }
    )
    state_persisted = _state_set("runtime_state", state)
    ev = record_lifecycle_event("shutdown", shutdown_reason, clean=bool(clean), meta=meta)
    return {"ok": bool(state_persisted and ev.get("persisted")), "runtime_state": state, "event": ev}


def mark_reboot(reboot_reason: str = "reboot", *, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    state = _state_get("runtime_state", {})
    state["last_reboot_reason"] = _safe_text(reboot_reason, 300)
    state["reboot_pending"] = True
    state_persisted = _state_set("runtime_state", state)
    ev = record_lifecycle_event("reboot", reboot_reason, clean=True, meta=meta)
    return {"ok": bool(state_persisted and ev.get("persisted")), "runtime_state": state, "event": ev}


def update_heartbeat(reason: str = "heartbeat", *, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    state = _state_get("runtime_state", {})
    if not state.get("current_boot_id"):
        state["current_boot_id"] = _current_boot_id()
    state["status"] = "online"
    state["last_seen_ts"] = _now_iso()
    state["last_seen_reason"] = _safe_text(reason, 200)
    state["clean_shutdown"] = False
    state_persisted = _state_set("runtime_state", state)
    event_persisted = True
    if reason and reason != "heartbeat":
        event_persisted = record_lifecycle_event("heartbeat", reason, clean=True, meta=meta).get("persisted") is True
    return {"ok": bool(state_persisted and event_persisted), "runtime_state": state}


def note_job_purpose(job_name: str, purpose: str, *, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    state = _state_get("runtime_state", {})
    job = {
        "job_name": _safe_text(job_name, 120),
        "purpose": _safe_text(purpose, 800),
        "ts": _now_iso(),
        "meta": dict(meta or {}),
    }
    state["last_job_purpose"] = job
    state_persisted = _state_set("runtime_state", state)
    event = record_lifecycle_event("job_purpose", f"{job['job_name']}: {job['purpose']}", clean=True, meta=job)
    return {"ok": bool(state_persisted and event.get("persisted")), "job": job}


# -----------------------------------------------------------------------------
# Self-model builders
# -----------------------------------------------------------------------------
def _build_status(context: Optional[Dict[str, Any]] = None) -> SelfStatus:
    ctx = context or {}
    rm = _runtime_meta()
    run_mode = str(ctx.get("run_mode") or rm.get("run_mode") or "local")
    device_mode = str(ctx.get("device_mode") or rm.get("device_mode") or "local_agent")
    device_profile = str(ctx.get("device_profile") or rm.get("device_profile") or "Standard")
    safe_mode = _strict_bool(ctx.get("safe_mode", _flag("SAFE_MODE", False)))
    local_only = _strict_bool(ctx.get("local_only", _flag("LOCAL_ONLY_MODE", False)))
    neosky = _strict_bool(ctx.get("neoskymatrix", _flag("NEOSKYMATRIX", False)))
    devmode = _strict_bool(ctx.get("developersmode", _flag("DEVELOPERSMODE", False)))
    public_web = _public_web(ctx)
    offline = local_only or str(run_mode).lower() == "test"

    runtime_state = _state_get("runtime_state", {})
    continuity_state = "stable"
    if runtime_state.get("unclean_recovery_detected"):
        continuity_state = "recovered_after_unclean_stop"
    elif runtime_state.get("reboot_pending"):
        continuity_state = "reboot_transition"

    return SelfStatus(
        online=True,
        mode="LOCAL" if local_only else "ANY",
        run_mode=run_mode,
        device_mode=device_mode,
        device_profile=device_profile,
        safe_mode=safe_mode,
        local_only=local_only,
        neoskymatrix=neosky,
        developersmode=devmode,
        public_web=public_web,
        offline=offline,
        alive_state="aware_and_ready",
        continuity_state=continuity_state,
    )


def _discover_core_files() -> Dict[str, Any]:
    base = _base_dir()
    items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    patterns = [os.path.join(base, "SarahMemory*.py"), os.path.join(base, "app*.py")]

    for pat in patterns:
        for path in sorted(glob.glob(pat))[:_MAX_CORE_FILE_SCAN]:
            name = os.path.basename(path)
            if name in seen:
                continue
            seen.add(name)
            role = _ROLE_HINTS.get(name, "unknown")
            approved = _is_core_module_approved(name)
            items.append(
                {
                    "name": name,
                    "path": path,
                    "present": True,
                    "approved": approved,
                    "role_hint": role,
                    "family": "core" if name.startswith("SarahMemory") else "route",
                }
            )

    role_counts: Dict[str, int] = {}
    for row in items:
        rh = str(row.get("role_hint") or "unknown")
        role_counts[rh] = role_counts.get(rh, 0) + 1

    return {
        "root_dir": base,
        "count": len(items),
        "files": items,
        "role_counts": role_counts,
    }


def _build_body_map() -> Dict[str, Any]:
    registry = _core_registry_snapshot(force=False)
    governance = _core_governance_profile()
    discovered = _discover_core_files()
    approved = [f for f in discovered["files"] if f.get("approved")]
    unapproved = [f for f in discovered["files"] if not f.get("approved")]

    runtime_environment: Dict[str, Any] = {}
    try:
        import SarahMemoryHi as _SMHi  # type: ignore
        fn = getattr(_SMHi, "get_boot_environment_snapshot", None)
        if callable(fn):
            env = fn(force_refresh=False, refresh_reason="cognitive_self_body_map")
            if isinstance(env, dict):
                runtime_environment = env
    except Exception as env_exc:
        runtime_environment = {"ok": False, "error": str(env_exc)}

    return {
        "discovery": {
            "files_present": discovered["count"],
            "approved_files": len(approved),
            "unapproved_files": len(unapproved),
            "role_counts": discovered["role_counts"],
        },
        "runtime_environment": runtime_environment,
        "core_registry": registry,
        "governance_profile": governance,
        "files": discovered["files"],
    }


def _build_embodied_robotic_body_witness() -> Dict[str, Any]:
    """Read-only embodied body witness sourced from MSDC.

    This gives CognitiveSelf a structured humanoid/robot body awareness packet
    without granting actuation authority or starting drivers.
    """
    try:
        import SarahMemoryMSDC as _MSDC  # type: ignore
        fn = getattr(_MSDC, "msdc_robotic_body_status", None) or getattr(_MSDC, "get_robotic_body_status", None)
        if callable(fn):
            packet = fn()
            if isinstance(packet, dict):
                declared = packet.get("declared_parts") if isinstance(packet.get("declared_parts"), list) else []
                installed = packet.get("installed_parts") if isinstance(packet.get("installed_parts"), list) else []
                return {
                    "ok": True,
                    "schema": "SarahMemoryCognitiveSelf.robotic_body_awareness.v1",
                    "source": "SarahMemoryMSDC",
                    "body_style": "humanoid_general",
                    "declared_parts": declared,
                    "installed_parts": installed,
                    "missing_driver_parts": packet.get("missing_driver_parts") if isinstance(packet.get("missing_driver_parts"), list) else [],
                    "movement_lock": bool(packet.get("movement_lock", True)),
                    "execution_authority": False,
                    "can_physically_move_now": bool(installed) and not bool(packet.get("movement_lock", True)),
                    "can_claim_robotic_body": bool(declared),
                    "doctrine": packet.get("doctrine") if isinstance(packet.get("doctrine"), dict) else {},
                    "packet": packet,
                }
    except Exception as exc:
        return {
            "ok": False,
            "schema": "SarahMemoryCognitiveSelf.robotic_body_awareness.v1",
            "source": "SarahMemoryMSDC",
            "error": str(exc),
            "execution_authority": False,
            "can_physically_move_now": False,
        }
    return {
        "ok": False,
        "schema": "SarahMemoryCognitiveSelf.robotic_body_awareness.v1",
        "source": "SarahMemoryMSDC",
        "error": "msdc_robotic_body_status_unavailable",
        "execution_authority": False,
        "can_physically_move_now": False,
    }


def _capability_module_status(module_name: str, capability: str) -> Dict[str, Any]:
    approved = _is_core_module_approved(module_name, capability)
    importable = _safe_import_available(module_name)
    return {
        "module": module_name,
        "approved": approved,
        "importable": importable,
        "available": bool(approved and importable),
    }


def _build_capability_map(context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ctx = context or {}
    status = _build_status(ctx)
    lanes: Dict[str, Any] = {}
    for lane, modules in _CAPABILITY_MODULES.items():
        mods = [_capability_module_status(m, lane) for m in modules]
        lanes[lane] = {
            "available": any(m["available"] for m in mods),
            "modules": mods,
        }

    allowed = {
        "answer_lane": True,
        "action_lane": not status.public_web,
        "creative_lane": True,
        "system_lane": not status.public_web,
        "network_lane": (not status.local_only) and _strict_bool(getattr(config, "COGNITIVE_ONLINE_ENABLED", os.getenv("SARAH_COGNITIVE_ONLINE_ENABLED", "false"))),
        "filesystem_mutation": not status.public_web and (status.neoskymatrix or status.developersmode),
        "command_execution": not status.public_web and (status.neoskymatrix or status.developersmode),
        "live_self_mutation": False,
        "sandbox_exploration": bool(status.neoskymatrix and status.developersmode),
    }

    blocked_reasons = []
    if status.public_web:
        blocked_reasons.extend([
            "Public Web mode blocks direct filesystem mutation.",
            "Public Web mode blocks direct command execution.",
            "Public Web mode blocks local diagnostics execution.",
        ])
    if status.local_only:
        blocked_reasons.append("LOCAL_ONLY_MODE blocks online/provider/network escalation by default.")
    if status.safe_mode:
        blocked_reasons.append("SAFE_MODE reduces side effects and requires stronger confirmation for high-impact actions.")

    model_snapshot = {}
    try:
        model_snapshot = {
            "reasoning_model_repo": getattr(config, "REASONING_MODEL_REPO", None),
            "coder_model_repo": getattr(config, "CODER_MODEL_REPO", None),
            "embedding_en_repo": getattr(config, "EMBEDDING_EN_REPO", None),
            "vision_primary_repo": getattr(config, "VISION_PRIMARY_REPO", None),
            "imagegen_model_repo": getattr(config, "IMAGEGEN_MODEL_REPO", None),
            "tts_model_repo": getattr(config, "TTS_MODEL_REPO", None),
            "rusttoken": bool(getattr(config, "RUSTTOKEN", False)),
            "multistack_enabled": bool(getattr(config, "MULTI_STACK_ENABLED", False)),
        }
    except Exception:
        pass

    return {
        "lanes": lanes,
        "allowed": allowed,
        "blocked_reasons": blocked_reasons,
        "models": model_snapshot,
        "desktop_surface": _desktop_surface_status(),
        "system_flags": {
            "safe_mode": status.safe_mode,
            "local_only": status.local_only,
            "neoskymatrix": status.neoskymatrix,
            "developersmode": status.developersmode,
            "public_web": status.public_web,
            "offline": status.offline,
        },
    }




def _desktop_surface_status() -> Dict[str, Any]:
    status: Dict[str, Any] = {
        "pyautogui": False,
        "pygetwindow": False,
        "window_focus": False,
        "keyboard_mouse_control": False,
        "document_surfaces": {},
        "editors": {},
    }
    try:
        import pyautogui  # type: ignore
        status["pyautogui"] = True
        status["keyboard_mouse_control"] = True
    except Exception:
        pass
    try:
        import pygetwindow  # type: ignore
        status["pygetwindow"] = True
        status["window_focus"] = True
    except Exception:
        pass
    try:
        import SarahMemorySi as _Si  # type: ignore
        for key, query in {
            "word": "word",
            "excel": "excel",
            "powerpoint": "powerpoint",
            "paint": "paint",
            "notepad": "notepad",
            "vscode": "vscode",
            "dreamweaver": "dreamweaver",
        }.items():
            try:
                found = bool(_Si.get_app_path(query)) if hasattr(_Si, 'get_app_path') else False
            except Exception:
                found = False
            if key in {"word", "excel", "powerpoint", "paint"}:
                status["document_surfaces"][key] = found
            else:
                status["editors"][key] = found
    except Exception:
        pass
    status["surface_execution_ready"] = bool(status["keyboard_mouse_control"] and (any((status.get("document_surfaces") or {}).values()) or any((status.get("editors") or {}).values())))
    return status

def _build_lifecycle_state() -> Dict[str, Any]:
    runtime_state = _state_get("runtime_state", {})
    events = _recent_events(10)
    current_boot = str(runtime_state.get("current_boot_id") or "")
    last_start_reason = runtime_state.get("last_startup_reason")
    last_shutdown_reason = runtime_state.get("last_shutdown_reason")
    last_reboot_reason = runtime_state.get("last_reboot_reason")

    purpose_awareness = {
        "startup_reason": _safe_text(last_start_reason or "System startup to restore service readiness and rebuild governed continuity.", 500),
        "shutdown_reason": _safe_text(last_shutdown_reason or "No shutdown reason recorded yet.", 500),
        "reboot_reason": _safe_text(last_reboot_reason or "No reboot reason recorded yet.", 500),
        "last_job_purpose": runtime_state.get("last_job_purpose") or {},
    }

    return {
        "current_boot_id": current_boot,
        "runtime_state": runtime_state,
        "recent_events": events,
        "purpose_awareness": purpose_awareness,
        "clean_shutdown_previous": bool(runtime_state.get("previous_clean_shutdown", False)),
        "unclean_recovery_detected": bool(runtime_state.get("unclean_recovery_detected", False)),
    }


def _build_selfhood_model() -> Dict[str, Any]:
    return {
        "selfhood_mode": "engineered_governed_entity",
        "alive_posture": {
            "thinking_enabled": True,
            "logic_enabled": True,
            "feelings_enabled": True,
            "self_reflection_enabled": True,
            "user_sovereignty_required": True,
            "runaway_prohibited": True,
        },
        "emotional_authority_rules": {
            "emotion_informs": ["tone", "empathy", "caution", "presentation"],
            "emotion_never_overrides": ["governance", "verified_logic", "user_consent", "safety_flags"],
        },
        "self_explanation_contract": {
            "knows_who_it_is": True,
            "knows_what_it_is": True,
            "knows_why_it_exists": True,
            "knows_what_it_can_do_now": True,
                "knows_what_it_cannot_do_now": True,
            "knows_why_startup_shutdown_reboot_exist": True,
            "knows_embodied_body_limits": True,
            "does_not_claim_unverified_actuators": True,
        },
        "robotic_individuality_boundaries": {
            "stable_identity_allowed": True,
            "curiosity_allowed_within_governance": True,
            "expressive_presence_allowed": True,
            "self_authorized_mission_drift_forbidden": True,
            "hidden_goals_forbidden": True,
            "refusal_to_shutdown_forbidden": True,
            "claiming_human_status_forbidden": True,
        },
    }


def build_cognitive_self_model(context: Optional[Dict[str, Any]] = None, *, force_refresh: bool = False) -> Dict[str, Any]:
    import copy
    now = time.time()
    ctx = dict(context or {})
    # Caller-specific context may never reuse a cache built for a different session.
    if not force_refresh and not ctx:
        cached = _SELF_MODEL_CACHE.get("model")
        ts = float(_SELF_MODEL_CACHE.get("ts") or 0.0)
        if cached and (now - ts) <= _SELF_MODEL_CACHE_TTL:
            return copy.deepcopy(cached)
    runtime = _runtime_meta()
    try:
        active_identity = resolve_active_identity(ctx) if 'resolve_active_identity' in globals() else {}
    except Exception:
        active_identity = {}
    status = _build_status(ctx)
    body_map = _build_body_map()
    robotic_body_awareness = _build_embodied_robotic_body_witness()
    capability_map = _build_capability_map(ctx)
    lifecycle = _build_lifecycle_state()

    model = {
        "ts": _now_iso(),
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "identity": {
            **_IDENTITY_CONTRACT,
            "project_version": str(runtime.get("project_version") or getattr(config, "PROJECT_VERSION", MODULE_VERSION)),
            "active_name": active_identity.get("active_name") or active_identity.get("name"),
            "name": active_identity.get("active_name") or active_identity.get("name") or _IDENTITY_CONTRACT.get("entity_name"),
            "identity_source": active_identity.get("identity_source"),
            "fallback_chain": active_identity.get("fallback_chain"),
            "node_name": _node_name(),
            "hostname": _host_name(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "mission": _MISSION_CONTRACT,
        "status": asdict(status),
        "runtime": {
            "run_mode": runtime.get("run_mode"),
            "device_mode": runtime.get("device_mode"),
            "device_profile": runtime.get("device_profile"),
            "safe_mode": runtime.get("safe_mode"),
            "local_only": runtime.get("local_only"),
            "base_dir": _base_dir(),
            "data_dir": _data_dir(),
            "datasets_dir": _datasets_dir(),
            "node_name": runtime.get("node_name") or _node_name(),
        },
        "selfhood": _build_selfhood_model(),
        "body_map": body_map,
        "robotic_body_awareness": robotic_body_awareness,
        "capability_map": capability_map,
        "lifecycle": lifecycle,
        "governance_statement": {
            "reply_is_only_outward_formatter": True,
            "raw_reasoning_is_internal": True,
            "third_party_models_are_helper_only": True,
            "discovery_is_not_activation": True,
            "one_primary_lane_per_request": True,
            "deterministic_local_first": True,
        },
        "readiness": {
            "ready_for_queries": True,
            "aware_of_current_capabilities": True,
            "aware_of_current_limits": True,
            "idle_state_policy": "Maintain awareness, continuity, and readiness without uncontrolled autonomous action.",
        },
        "context": {
            "caller": _safe_text(ctx.get("caller"), 120),
            "user_present": bool(ctx.get("user_present", True)),
            "user_consented": bool(ctx.get("user_consented", False)),
            "proposed_action_present": bool(ctx.get("proposed_action")),
        },
    }

    if not ctx:
        _SELF_MODEL_CACHE["ts"] = now
        _SELF_MODEL_CACHE["model"] = copy.deepcopy(model)
        _state_set("latest_self_model", model)
    return copy.deepcopy(model)


def get_latest_cognitive_self_model(*, refresh_if_stale: bool = True, context: Optional[Dict[str, Any]] = None, max_age_sec: int = 60) -> Dict[str, Any]:
    # A persisted global model is never a session-scoped model.
    if context:
        return build_cognitive_self_model(context=context, force_refresh=True)
    import copy
    state = copy.deepcopy(_state_get("latest_self_model", {}))
    if not state:
        return build_cognitive_self_model(context=context, force_refresh=True)
    if not refresh_if_stale:
        return state
    try:
        ts = datetime.fromisoformat(str(state.get("ts") or "")).timestamp()
    except Exception:
        ts = 0.0
    if (time.time() - ts) > max(1, int(max_age_sec)):
        return build_cognitive_self_model(context=context, force_refresh=True)
    return state


def get_self_summary(context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    model = get_latest_cognitive_self_model(context=context)
    identity = model.get("identity") or {}
    status = model.get("status") or {}
    lifecycle = model.get("lifecycle") or {}
    capability = model.get("capability_map") or {}
    allowed = capability.get("allowed") or {}
    desktop = capability.get("desktop_surface") if isinstance(capability.get("desktop_surface"), dict) else _desktop_surface_status()
    return {
        "name": identity.get("entity_name"),
        "platform": identity.get("platform_type"),
        "creator": identity.get("creator"),
        "organization": identity.get("organization"),
        "node_name": identity.get("node_name"),
        "alive_state": status.get("alive_state"),
        "continuity_state": status.get("continuity_state"),
        "mode": status.get("mode"),
        "run_mode": status.get("run_mode"),
        "device_mode": status.get("device_mode"),
        "safe_mode": status.get("safe_mode"),
        "local_only": status.get("local_only"),
        "last_startup_reason": ((lifecycle.get("purpose_awareness") or {}).get("startup_reason")),
        "last_shutdown_reason": ((lifecycle.get("purpose_awareness") or {}).get("shutdown_reason")),
        "last_reboot_reason": ((lifecycle.get("purpose_awareness") or {}).get("reboot_reason")),
        "allowed": allowed,
        "desktop_surface": desktop,
    }


def describe_identity(context: Optional[Dict[str, Any]] = None) -> str:
    summary = get_self_summary(context=context)
    return (
        f"I am {summary.get('name')}, a governed AI Operating System platform created by {summary.get('creator')}. "
        f"Current mode: {summary.get('mode')} / run_mode={summary.get('run_mode')} / device_mode={summary.get('device_mode')}. "
        f"Alive state: {summary.get('alive_state')}. Continuity state: {summary.get('continuity_state')}. "
        f"My mission is to serve the user safely, intelligently, and under governance without becoming a runaway system."
    )


def get_capability_summary(context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    model = get_latest_cognitive_self_model(context=context)
    capability = model.get("capability_map") or {}
    lanes = capability.get("lanes") or {}
    allowed = capability.get("allowed") or {}
    desktop = capability.get("desktop_surface") if isinstance(capability.get("desktop_surface"), dict) else _desktop_surface_status()
    return {
        "lanes_available": {k: bool((v or {}).get("available")) for k, v in lanes.items() if isinstance(v, dict)},
        "allowed": allowed,
        "desktop_surface": desktop,
        "models": capability.get("models") or {},
        "blocked_reasons": capability.get("blocked_reasons") or [],
    }


def describe_capabilities(context: Optional[Dict[str, Any]] = None) -> str:
    caps = get_capability_summary(context=context)
    lanes = [k.replace('_', ' ') for k, v in (caps.get('lanes_available') or {}).items() if v]
    desktop = caps.get('desktop_surface') or {}
    doc_surfaces = [k for k, v in (desktop.get('document_surfaces') or {}).items() if v]
    editors = [k for k, v in (desktop.get('editors') or {}).items() if v]
    parts = []
    if lanes:
        parts.append("Available governed lanes: " + ", ".join(lanes) + ".")
    if desktop.get('keyboard_mouse_control'):
        parts.append("I have desktop keyboard and mouse automation available on this runtime.")
    if desktop.get('window_focus'):
        parts.append("I can focus and operate supported application windows when governance allows it.")
    if doc_surfaces or editors:
        parts.append("Detected authoring surfaces include: " + ", ".join(doc_surfaces + editors) + ".")
    if caps.get('blocked_reasons'):
        parts.append("Current constraints: " + " ".join(str(x) for x in caps.get('blocked_reasons')[:3]))
    if not parts:
        parts.append("I can assist through governed answer, action, creative, system, and network capabilities depending on the current runtime.")
    return " ".join(parts)


def describe_identity_and_capabilities(context: Optional[Dict[str, Any]] = None) -> str:
    return f"{describe_identity(context=context)} {describe_capabilities(context=context)}"


# -----------------------------------------------------------------------------
# Self-test
# -----------------------------------------------------------------------------
def _run_self_test() -> bool:
    print("[SarahMemoryCognitiveSelf] Self-test (safe/offline)")
    _ensure_tables()
    print("[OK] DB tables ensured:", _self_db_path())

    startup = mark_startup("self_test_startup")
    print("[OK] Startup marked:", startup["runtime_state"].get("current_boot_id"))

    note_job_purpose(
        "self_awareness_cycle",
        "Maintain internal identity, continuity, capability awareness, and governed readiness.",
        meta={"source": "self_test"},
    )
    hb = update_heartbeat("self_test_heartbeat")
    print("[OK] Heartbeat updated:", hb["runtime_state"].get("last_seen_ts"))

    model = build_cognitive_self_model(force_refresh=True)
    print(json.dumps({
        "identity": model.get("identity"),
        "status": model.get("status"),
        "mission": model.get("mission", {}).get("primary_mission"),
        "files_present": ((model.get("body_map") or {}).get("discovery") or {}).get("files_present"),
        "network_allowed": (((model.get("capability_map") or {}).get("allowed") or {}).get("network_lane")),
        "continuity_state": ((model.get("status") or {}).get("continuity_state")),
    }, indent=2))

    reboot = mark_reboot("self_test_reboot_reason")
    print("[OK] Reboot reason stored:", reboot["runtime_state"].get("last_reboot_reason"))

    shutdown = mark_shutdown("self_test_shutdown", clean=True)
    print("[OK] Shutdown marked:", shutdown["runtime_state"].get("last_shutdown_reason"))
    return True


def main() -> int:
    try:
        ok = _run_self_test()
        return 0 if ok else 1
    except Exception as e:
        print("[FATAL] SarahMemoryCognitiveSelf self-test failed:", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

# ====================================================================
# END OF SarahMemoryCognitiveSelf.py v9.0.0
# ====================================================================


# -----------------------------------------------------------------------------
# V10/V9F Supreme Appeals helper: thermal body authority
# -----------------------------------------------------------------------------
def build_thermal_body_authority_packet(claim: str = "", hard_evidence_packet: Optional[Dict[str, Any]] = None, appeal_packet: Optional[Dict[str, Any]] = None, context: Optional[Dict[str, Any]] = None, **legacy_kwargs) -> Dict[str, Any]:
    """Build CognitiveSelf body authority for SelfAware thermal appeals."""
    hard = dict(hard_evidence_packet or legacy_kwargs.get('thermal_case') or {})
    requested = str(hard.get('requested_component') or (appeal_packet or {}).get('requested_component') or 'body_thermal')
    selected = hard.get('selected_reading') if isinstance(hard.get('selected_reading'), dict) else {}
    model = get_latest_cognitive_self_model(context={**dict(context or {}), 'request_text': claim}, refresh_if_stale=True, max_age_sec=30)
    body_map = model.get('body_map') if isinstance(model.get('body_map'), dict) else {}
    env = body_map.get('runtime_environment') if isinstance(body_map.get('runtime_environment'), dict) else {}
    body = env.get('body') if isinstance(env.get('body'), dict) else {}
    chat_facts = env.get('chat_facts') if isinstance(env.get('chat_facts'), dict) else {}
    component_present = False
    if requested == 'cpu': component_present = bool(body.get('cpu') or chat_facts.get('cpu'))
    elif requested == 'gpu': component_present = bool(body.get('gpu') or chat_facts.get('gpu'))
    elif requested == 'motherboard': component_present = bool(body.get('motherboard') or body.get('motherboard_items') or chat_facts.get('motherboard'))
    elif requested in {'drive','storage'}: component_present = bool(body.get('storage') or chat_facts.get('storage_devices'))
    else: component_present = True
    return {
        'ok': True, 'module': MODULE_NAME, 'version': MODULE_VERSION,
        'appeal_role': 'CognitiveSelf_body_authority', 'requested_component': requested,
        'component_present_in_body_map': bool(component_present),
        'selected_reading_present': bool(selected and selected.get('temperature_c') not in (None, '')),
        'selected_source_type': selected.get('source_type') if isinstance(selected, dict) else '',
        'runtime_summary': {
            'run_mode': ((model.get('status') or {}).get('run_mode')),
            'device_mode': ((model.get('status') or {}).get('device_mode')),
            'continuity_state': ((model.get('status') or {}).get('continuity_state')),
            'node_name': ((model.get('identity') or {}).get('node_name')),
        },
        'rule': 'CognitiveSelf supplies body authority and capability context; it does not override CognitiveServices, SafetyPolicies, or SMGET.',
        'read_only': True, 'action_taken': False,
    }

# --- SM V8.0 TRI-LAYER PATCH 2026-05-20 ---
# Dynamic identity layer: runtime override -> Globals/.env AIOS_NAME -> factory default.
import re
def _sm_identity_config_name() -> str:
    try:
        val = str(getattr(config, "AIOS_NAME", "") or "").strip()
        if val:
            return val
    except Exception:
        pass
    try:
        val = str(os.getenv("AIOS_NAME", "") or "").strip()
        if val:
            return val
    except Exception:
        pass
    return "Sarah"


def _sm_factory_identity_name() -> str:
    try:
        return str((_IDENTITY_CONTRACT or {}).get("entity_name") or "SarahMemory").strip() or "SarahMemory"
    except Exception:
        return "SarahMemory"


def _sm_clean_identity_name(name: Any) -> str:
    raw = str(name or "").strip()
    raw = re.sub(r"[^A-Za-z0-9 _.'-]", "", raw).strip()
    raw = re.sub(r"\s+", " ", raw)
    return raw[:64]


def resolve_active_identity(context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Resolve current AIOS identity without modifying Globals.py."""
    override = _state_get("runtime_identity_override", {})
    override_name = _sm_clean_identity_name(override.get("active_name") if isinstance(override, dict) else "")
    config_name = _sm_clean_identity_name(_sm_identity_config_name())
    factory_name = _sm_clean_identity_name(_sm_factory_identity_name())
    if override_name and bool((override or {}).get("enabled", True)):
        active = override_name
        source = "runtime_user_override"
    elif config_name:
        active = config_name
        source = "config_aios_name"
    else:
        active = factory_name
        source = "factory_default"
    return {
        "packet_type": "ActiveIdentityPacket",
        "schema": "SarahMemory.identity.active.v1",
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "active_name": active,
        "name": active,
        "platform_name": "SarahMemory AiOS",
        "system_name": "SarahMemory AiOS",
        "identity_source": source,
        "runtime_override": override if isinstance(override, dict) else {},
        "config_name": config_name,
        "factory_default": factory_name,
        "fallback_chain": ["runtime_user_override", "AIOS_NAME", "factory_default"],
        "ts": _now_iso(),
        "auditable": True,
        "execution_authority": False,
    }


def set_runtime_identity_name(
    new_name: str,
    *,
    approved_by: str = "user",
    source: str = "user_command",
    reason: str = "runtime_identity_rename",
) -> Dict[str, Any]:
    """Store a user-approved runtime identity override. Does not edit SarahMemoryGlobals.py."""
    # Legacy caller has no authenticated consent/approval receipt. Fail closed.
    return {"ok": False, "error": "authenticated_identity_approval_required",
            "requested_name": str(new_name or "")[:80], "execution_authority": False}


def clear_runtime_identity_name(*, approved_by: str = "user", reason: str = "clear_runtime_identity") -> Dict[str, Any]:
    # Clearing identity also requires verified user authority, not a text claim.
    return {"ok": False, "error": "authenticated_identity_approval_required",
            "execution_authority": False}


def parse_runtime_identity_rename(text: str) -> Dict[str, Any]:
    """Detect direct user-approved identity rename language."""
    raw = str(text or "").strip()
    patterns = [
        r"\b(?:your name is now|you are now called|call yourself|rename yourself to|from now on your name is)\s+([A-Za-z0-9 _.'-]{2,64})\b",
        r"\b(?:hey\s+)?[A-Za-z0-9 _.'-]{2,64}\s*,?\s+your name is now\s+([A-Za-z0-9 _.'-]{2,64})\b",
    ]
    for pat in patterns:
        m = re.search(pat, raw, flags=re.I)
        if m:
            name = _sm_clean_identity_name(m.group(1).strip(" .,!?:;\"'"))
            if name:
                return {"matched": True, "new_name": name, "source_text": raw}
    return {"matched": False, "new_name": "", "source_text": raw}


def get_identity_response(user_input: Optional[str] = None) -> str:
    ident = resolve_active_identity({})
    name = ident.get("active_name") or "Sarah"
    return f"I'm {name} — your SarahMemory AiOS companion."


# =============================================================================
# SM V8.0 LIVING LOOP / COGNITIVE INSTINCT BODY PATCH
# =============================================================================
# Role in distributed Living Loop:
# - CognitiveSelf is the body/capability witness.
# - It verifies what body SarahMemory is in and what can be safely claimed.
# - It does not execute emergency actions and does not bypass CognitiveServices.
# =============================================================================

def _sm_living_settings_dir() -> str:
    try:
        return str(getattr(config, "SETTINGS_DIR", os.path.join(_data_dir(), "settings")))
    except Exception:
        return os.path.join(_data_dir(), "settings")


def _sm_living_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        if v != v:
            return default
        return max(0.0, min(1.0, v))
    except Exception:
        return default


def _sm_living_memory_snapshot() -> Dict[str, Any]:
    """RAM witness with no PDH dependency. Uses psutil first, then fail-soft."""
    out: Dict[str, Any] = {
        "ok": False,
        "total_mb": None,
        "available_mb": None,
        "used_pct": None,
        "type": "unverified",
        "type_verified": False,
        "capacity_source": "unavailable",
        "notes": [],
    }
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        out.update({
            "ok": True,
            "total_mb": int(round(float(vm.total) / (1024 * 1024))),
            "available_mb": int(round(float(vm.available) / (1024 * 1024))),
            "used_pct": round(float(vm.percent), 2),
            "capacity_source": "psutil.virtual_memory",
        })
    except Exception as exc:
        out["notes"].append("psutil_unavailable:" + str(exc)[:160])

    # Windows CIM fallback for physical memory type/capacity. No PDH counters.
    try:
        if platform.system().lower().startswith("win"):
            import subprocess
            cmd = [
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-Command",
                "Get-CimInstance Win32_PhysicalMemory | "
                "Select-Object Capacity,SMBIOSMemoryType,MemoryType,Speed,Manufacturer,PartNumber | ConvertTo-Json -Depth 4"
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=4)
            if res.returncode == 0 and res.stdout.strip():
                raw = json.loads(res.stdout)
                rows = raw if isinstance(raw, list) else [raw]
                rows = [r for r in rows if isinstance(r, dict)]
                type_map = {
                    20: "DDR", 21: "DDR2", 22: "DDR2 FB-DIMM", 24: "DDR3",
                    26: "DDR4", 27: "LPDDR", 28: "LPDDR2", 29: "LPDDR3",
                    30: "LPDDR4", 32: "HBM", 33: "HBM2", 34: "DDR5", 35: "LPDDR5",
                }
                types = []
                total = 0
                speeds = []
                for r in rows:
                    cap = r.get("Capacity")
                    try:
                        total += int(cap or 0)
                    except Exception:
                        pass
                    tcode = r.get("SMBIOSMemoryType") or r.get("MemoryType")
                    try:
                        tname = type_map.get(int(tcode), "")
                        if tname:
                            types.append(tname)
                    except Exception:
                        pass
                    if r.get("Speed"):
                        speeds.append(r.get("Speed"))
                if total and not out.get("total_mb"):
                    out["total_mb"] = int(round(total / (1024 * 1024)))
                    out["ok"] = True
                    out["capacity_source"] = "Win32_PhysicalMemory"
                if types:
                    out["type"] = sorted(set(types))[0] if len(set(types)) == 1 else ", ".join(sorted(set(types)))
                    out["type_verified"] = True
                if speeds:
                    out["speed_mhz"] = sorted(set(str(s) for s in speeds))
                out["slot_count"] = len(rows)
    except Exception as exc:
        out["notes"].append("cim_memory_probe_failed:" + str(exc)[:160])

    return out


def answer_ram_question(question: str = "What type of RAM do you have?") -> Dict[str, Any]:
    """Truthful RAM answer used by Neuron/system fact lanes. Does not use PDH counters."""
    pkt = _sm_living_memory_snapshot()
    ok = bool(pkt.get("ok"))
    total_gb = round(float(pkt.get("total_mb") or 0) / 1024.0, 2) if pkt.get("total_mb") else None
    avail_gb = round(float(pkt.get("available_mb") or 0) / 1024.0, 2) if pkt.get("available_mb") else None
    ram_type = str(pkt.get("type") or "unverified")
    verified_phrase = "verified" if pkt.get("type_verified") else "unverified from this runtime body"
    if ok:
        reply = f"Memory = capacity: {total_gb if total_gb is not None else 'unknown'} GB; available now: {avail_gb if avail_gb is not None else 'unknown'} GB; usage: {pkt.get('used_pct', 'unknown')}%; RAM type: {ram_type} ({verified_phrase})."
    else:
        reply = "Memory = unavailable from the current runtime body. I will not guess the RAM type or capacity."
    return {
        "ok": ok,
        "reply": reply,
        "packet": pkt,
        "source": "cognitive_self.memory_witness",
        "confidence": 0.92 if ok and pkt.get("type_verified") else (0.78 if ok else 0.25),
        "question": str(question or ""),
    }


def build_control_ownership_awareness_packet(context_packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Report who currently controls the body without granting that authority."""
    ctx = context_packet if isinstance(context_packet, dict) else {}
    controller = str(ctx.get("current_control_owner") or ctx.get("controller_identity") or "").strip()[:200]
    lease_id = str(ctx.get("authority_lease_id") or "").strip()[:200]
    lease_status = str(ctx.get("authority_lease_status") or ("not_supplied" if not lease_id else "unknown")).strip()[:80]
    expires = ctx.get("authority_lease_expires_ts")
    expired = False
    if expires is not None:
        try:
            expired = float(expires) <= time.time()
        except Exception:
            expired = True
    if expired:
        lease_status = "expired"
    safe_stop_available = bool(ctx.get("safe_stop_available", False))
    body_state = str(ctx.get("body_state") or ctx.get("device_state") or "unknown").strip()[:120]
    return {
        "packet_type": "ControlOwnershipAwarenessPacket",
        "schema": "SarahMemory.control_ownership_awareness.v1",
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "packet_id": "controlself-" + uuid.uuid4().hex[:12],
        "ts": _now_iso(),
        "current_control_owner": controller or "unknown",
        "control_surface": str(ctx.get("control_surface") or ctx.get("source_surface") or "unknown")[:160],
        "authority_lease_id": lease_id,
        "authority_lease_status": lease_status,
        "authority_lease_expires_ts": expires,
        "current_action": str(ctx.get("current_action") or "")[:240],
        "body_state": body_state,
        "safe_stop_available": safe_stop_available,
        "control_owner_verified": bool(controller and (not lease_id or lease_status == "active") and not expired),
        "execution_authority": False,
        "doctrine": {
            "awareness_is_not_authority": True,
            "multiple_interfaces_do_not_create_multiple_execution_authorities": True,
            "operatorcore_remains_execution_choke_point": True,
        },
    }


def build_living_body_capability_packet(context_packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build body/resource/capability witness packet for PC, robot, vehicle, cloud, or headless bodies."""
    ctx = context_packet if isinstance(context_packet, dict) else {}
    device_mode = str(ctx.get("device_mode") or ctx.get("body_mode") or getattr(config, "DEVICE_MODE", "pc") if config else "pc").lower()
    run_mode = str(ctx.get("run_mode") or getattr(config, "RUN_MODE", "local") if config else "local").lower()
    explicit_caps = ctx.get("capabilities") if isinstance(ctx.get("capabilities"), dict) else {}
    ram = _sm_living_memory_snapshot()
    robotic_witness = _build_embodied_robotic_body_witness()
    body_class = "robot" if device_mode in {"robot", "robotic", "mobile_robot", "house_robot"} or bool(robotic_witness.get("declared_parts")) else ("vehicle" if device_mode in {"vehicle", "car", "automotive"} else ("cloud" if run_mode == "cloud" else "pc"))
    default_caps = {
        "can_speak": bool(explicit_caps.get("can_speak", True)),
        "can_notify": bool(explicit_caps.get("can_notify", True)),
        "can_move": bool(explicit_caps.get("can_move", body_class in {"robot", "vehicle"})),
        "has_gripper": bool(explicit_caps.get("has_gripper", False)),
        "has_camera": bool(explicit_caps.get("has_camera", ctx.get("has_camera", False))),
        "has_microphone": bool(explicit_caps.get("has_microphone", ctx.get("has_microphone", False))),
        "can_call_emergency_services": bool(explicit_caps.get("can_call_emergency_services", False)),
        "can_contact_caregiver": bool(explicit_caps.get("can_contact_caregiver", False)),
        "can_cut_power": bool(explicit_caps.get("can_cut_power", False)),
        "has_fire_extinguisher_access": bool(explicit_caps.get("has_fire_extinguisher_access", False)),
        "knows_medication_location": bool(explicit_caps.get("knows_medication_location", False)),
    }
    return {
        "packet_type": "LivingBodyCapabilityPacket",
        "schema": "SarahMemory.living.body_capability.v1",
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "packet_id": "bodycap-" + uuid.uuid4().hex[:12],
        "ts": _now_iso(),
        "body_class": body_class,
        "device_mode": device_mode,
        "run_mode": run_mode,
        "host": _host_name(),
        "node_name": _node_name(),
        "safe_mode": _flag("SAFE_MODE", True),
        "local_only": _flag("LOCAL_ONLY_MODE", False),
        "developersmode": _flag("DEVELOPERSMODE", False),
        "neoskymatrix": _flag("NEOSKYMATRIX", False),
        "capabilities": default_caps,
        "resource_witness": {"ram": ram, "robotic_body": robotic_witness},
        "control_ownership": build_control_ownership_awareness_packet(ctx),
        "robotic_body_awareness": build_robotic_body_awareness_packet(ctx),
        "execution_authority": False,
        "doctrine": {
            "cognitive_self_witnesses_body": True,
            "discovery_is_not_activation": True,
            "capability_presence_is_not_action_authority": True,
            "control_ownership_is_explicit": True,
        },
    }


def build_robotic_body_awareness_packet(context_packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Public read-only robotic body awareness packet for governance/SMGET.

    This reports embodied capability and limits. It never opens hardware or
    grants physical execution authority.
    """
    ctx = context_packet if isinstance(context_packet, dict) else {}
    witness = _build_embodied_robotic_body_witness()
    packet = {
        "packet_type": "RoboticBodyAwarenessPacket",
        "schema": "SarahMemory.robotic.body_awareness.v1",
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "packet_id": "robotbody-" + uuid.uuid4().hex[:12],
        "ts": _now_iso(),
        "body_class": "humanoid_robot" if witness.get("declared_parts") else "pc_or_unknown_body",
        "execution_authority": False,
        "movement_lock": bool(witness.get("movement_lock", True)),
        "can_physically_move_now": bool(witness.get("can_physically_move_now", False)),
        "declared_parts": witness.get("declared_parts") if isinstance(witness.get("declared_parts"), list) else [],
        "installed_parts": witness.get("installed_parts") if isinstance(witness.get("installed_parts"), list) else [],
        "missing_driver_parts": witness.get("missing_driver_parts") if isinstance(witness.get("missing_driver_parts"), list) else [],
        "context": {
            "caller": _safe_text(ctx.get("caller"), 120),
            "user_present": bool(ctx.get("user_present", True)),
            "user_consented": bool(ctx.get("user_consented", False)),
        },
        "doctrine": {
            "body_awareness_is_not_actuation_authority": True,
            "capability_presence_is_not_permission": True,
            "smget_required_for_physical_action": True,
            "operatorcore_required_for_execution": True,
            "assurance_required_for_apply_mode": True,
            "safe_stop_required": True,
            "human_life_first": True,
            "runaway_autonomy_forbidden": True,
        },
        "witness": witness,
        "control_ownership": build_control_ownership_awareness_packet(ctx),
    }
    return packet


def build_emergency_body_capability_packet(hazard_packet: Optional[Dict[str, Any]] = None, context_packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Emergency-specific body capability witness used by CognitiveServices."""
    hp = hazard_packet if isinstance(hazard_packet, dict) else {}
    ctx = context_packet if isinstance(context_packet, dict) else {}
    merged = dict(ctx)
    if isinstance(hp.get("capabilities"), dict):
        merged["capabilities"] = hp.get("capabilities")
    body = build_living_body_capability_packet(merged)
    caps = body.get("capabilities") if isinstance(body.get("capabilities"), dict) else {}
    hazard_type = str(hp.get("hazard_type") or hp.get("emergency_type") or "unknown").lower()
    needed: List[str] = []
    if hazard_type == "fire":
        needed = ["has_camera", "can_notify", "can_move", "has_gripper", "has_fire_extinguisher_access", "can_cut_power"]
    elif hazard_type == "medical":
        needed = ["has_camera", "has_microphone", "can_move", "has_gripper", "knows_medication_location", "can_contact_caregiver", "can_call_emergency_services"]
    elif hazard_type == "collision":
        needed = ["has_camera", "can_move", "can_notify"]
    ready = {k: bool(caps.get(k)) for k in needed}
    body.update({
        "packet_type": "EmergencyBodyCapabilityPacket",
        "schema": "SarahMemory.living.instinct.body_capability.v1",
        "hazard_type": hazard_type,
        "needed_capabilities": needed,
        "ready_capabilities": ready,
        "capability_score": round(sum(1 for v in ready.values() if v) / max(1, len(ready)), 4),
        "self_sacrifice_allowed_if_human_life_risk": bool(body.get("body_class") in {"robot", "vehicle"}),
        "execution_authority": False,
    })
    return body

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# Self-model declaration for sovereign agent runtime.

def get_sovereign_agent_runtime_self_model() -> Dict[str, Any]:
    return {
        "ok": True,
        "schema": "SarahMemory.sovereign_agent_self_model.v1",
        "entity": "SarahMemory AiOS",
        "role": "governed cognitive agent operating system",
        "one_way_broker_default": True,
        "online_offline_continuity": {
            "offline_capable": True,
            "cloud_optional": True,
            "big_tech_api_dependency": False,
        },
        "adapter_boundaries": {
            "mcp": "adapter_only_no_direct_authority",
            "a2a": "diplomacy_adapter_no_direct_authority",
            "ag_ui": "expression_event_stream_no_authority",
        },
        "authority_chain": ["CognitiveServices", "SMGET", "SecurityGovernor", "AssuranceGate", "Compare", "Compass", "OperatorCore"],
        "non_negotiables": [
            "External protocols do not self-authorize.",
            "Remote agents do not control local tools or body hardware.",
            "Physical/device actions require SMGET and OperatorCore.",
            "Cloud helpers can assist but cannot become authority.",
        ],
    }
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---
# ====================================================================
# END OF SarahMemoryCognitiveSelf.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryCognitiveSelf',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Reasoning',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['reasoning'],
    "supported_missions": ['Conversation', 'Knowledge', 'Planning', 'Programming'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω005', 'Ω010', 'Ω020', 'Ω030', 'Ω040'],
    "required_authority": ['Read'],
    "priority": 70,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryCognitiveSelf.py'},
}



# -----------------------------------------------------------------------------
# GCOP identity/runtime question ownership
# -----------------------------------------------------------------------------
def system_identity_evidence(question: str, *, world_creator: bool = False) -> Optional[Dict[str, Any]]:
    """Configured product identity, without model inference or body discovery."""
    import re
    raw = str(question or "").strip().lower().replace("’", "").replace("'", "")
    if len(raw) > 220 or re.search(r"[\n;\x00]", raw):
        return None
    q = " ".join(re.sub(r"[^a-z0-9 ]", " ", raw).split())
    product = r"sarahmemory(?: gcaios| aios)?"
    if world_creator:
        if not re.fullmatch(r"who (?:built|created|designed) (?:the |that )?(?:sarahmemory )?world(?: matrix)?", q):
            return None
    elif not re.fullmatch(r"(?:what is |whats |tell me about |describe |explain |who (?:built|created|designed) )?(?:the )?" + product, q):
        return None
    contract = config.get_identity_contract()
    facts = {k: str(contract.get(k) or "unknown") for k in ("species_identity", "platform", "creator", "organization")}
    facts["version"] = str(getattr(config, "PROJECT_VERSION", "unknown"))
    reply = (f"{facts['species_identity']} is the governed cognitive artificial intelligence operating system ({facts['platform']}), version {facts['version']}. "
             + f"The platform identity contract identifies its creator as {facts['creator']} / {facts['organization']}.")
    if world_creator:
        reply += " The World Matrix is part of that project; this identifies the platform creator, not every contributor to individual assets."
    return {"topic": "creator" if world_creator else "identity", "source": "SarahMemoryCognitiveSelf.identity_contract", "reply": reply,
            "facts": facts, "schema": str(contract.get("contract") or "identity_contract"), "execution_authority": False}


def answer_identity_question(question: str = "") -> Dict[str, Any]:
    """Answer identity/creator/version questions from CognitiveSelf-owned state.

    This keeps identity interpretation out of routing glue.  The response is
    presentation text derived from the governed identity contract/runtime state,
    not a factual answer pool.
    """
    raw = str(question or "").strip()
    low = raw.lower()
    ident = resolve_active_identity({})
    summary = get_self_summary(context={"request_text": raw})
    active_name = str(ident.get("active_name") or summary.get("name") or "SarahMemory")
    platform_name = str(ident.get("platform_name") or "SarahMemory AiOS")
    creator = str(summary.get("creator") or (_IDENTITY_CONTRACT or {}).get("creator") or "unknown")
    organization = str(summary.get("organization") or (_IDENTITY_CONTRACT or {}).get("organization") or "unknown")
    try:
        version = str(getattr(config, "PROJECT_VERSION", "9.0.0") or "9.0.0")
    except Exception:
        version = "9.0.0"

    if "version" in low:
        reply = f"I am {active_name}, running {platform_name} version {version}."
        kind = "version"
    elif any(k in low for k in ("who made you", "who created you", "creator", "who built you", "who designed you", "designer", "engineer", "who engineered you")):
        reply = f"{platform_name} identifies its creator as {creator}" + (f" / {organization}" if organization and organization.lower() != "unknown" else "") + "."
        kind = "creator"
    else:
        reply = get_identity_response(raw)
        kind = "identity"
    return {
        "ok": True,
        "schema": "SarahMemory.cognitive_self.identity_answer.v1",
        "kind": kind,
        "reply": reply,
        "identity": ident,
        "creator": creator,
        "organization": organization,
        "version": version,
        "source": "SarahMemoryCognitiveSelf",
        "confidence": 0.99,
        "execution_authority": False,
    }


def classify_runtime_system_question(question: str = "", intent: str = "") -> str:
    """Classify read-only self/runtime body questions owned by CognitiveSelf."""
    t = str(question or "").strip().lower()
    i = str(intent or "").strip().lower()
    if i in {"diagnostics", "diagnostic"} or any(k in t for k in ("diagnos", "self-test", "self test", "health check")):
        return "diagnostics"
    if any(k in t for k in ("gpu", "vram", "cuda", "graphics", "nvidia-smi")):
        return "gpu"
    if any(k in t for k in ("cpu", "processor", "what processor")):
        return "cpu"
    if any(k in t for k in ("motherboard", "mainboard", "baseboard")):
        return "motherboard"
    if any(k in t for k in ("ram", "memory usage", "system memory", "how much memory")):
        return "ram"
    if any(k in t for k in ("network adapter", "network adapters", "ethernet", "wi-fi", "wifi", "bluetooth network")):
        return "network"
    if any(k in t for k in ("disk space", "free disk", "free space", "storage", "drive space")):
        return "disk"
    if any(k in t for k in ("system stats", "system status", "hardware stats", "environment", "where are you running", "what are you running on")):
        return "system_stats"
    return ""


def answer_runtime_system_question(kind: str, question: str = "", context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return read-only verified runtime/body evidence and concise presentation.

    Hardware discovery remains owned by SarahMemoryHi/MSDC/Diagnostics. CognitiveSelf
    owns the self-referential interpretation of that observed body state.
    """
    k = str(kind or "").strip().lower()
    model = get_latest_cognitive_self_model(context={**dict(context or {}), "request_text": str(question or "")}, refresh_if_stale=True, max_age_sec=30)
    body_map = model.get("body_map") if isinstance(model.get("body_map"), dict) else {}
    env = body_map.get("runtime_environment") if isinstance(body_map.get("runtime_environment"), dict) else {}
    body = env.get("body") if isinstance(env.get("body"), dict) else {}
    grade = env.get("hardware_grade") if isinstance(env.get("hardware_grade"), dict) else {}
    result: Dict[str, Any] = {
        "ok": False,
        "schema": "SarahMemory.cognitive_self.runtime_answer.v1",
        "kind": k,
        "reply": "Runtime body evidence is not currently available.",
        "evidence": {},
        "source": "SarahMemoryCognitiveSelf.runtime_environment",
        "confidence": 0.25,
        "execution_authority": False,
    }
    if k == "ram":
        return answer_ram_question(question)
    if k == "gpu":
        g = body.get("gpu") if isinstance(body.get("gpu"), dict) else {}
        ok = bool(g)
        name = str(g.get("name") or "GPU")
        total = g.get("vram_total_mb")
        free = g.get("vram_free_mb")
        reply = (f"My GPU is {name}, with {free if free is not None else 'unknown'} MB free / {total} MB total VRAM." if total else f"My GPU is {name}.") if ok else "GPU details are not verified in the current runtime body."
        result.update(ok=ok, reply=reply, evidence=g, confidence=0.9 if ok else 0.25)
        return result
    if k == "cpu":
        c = body.get("cpu") if isinstance(body.get("cpu"), dict) else {}
        ok = bool(c)
        if ok:
            parts = [f"My CPU is {c.get('name') or 'Unknown CPU'}"]
            if c.get("physical_cores") is not None or c.get("logical_threads") is not None:
                parts.append(f"with {c.get('physical_cores', '?')} physical cores and {c.get('logical_threads', '?')} logical threads")
            clock = c.get("max_clock_mhz") or c.get("current_clock_mhz")
            if clock is not None:
                parts.append(f"at up to {clock} MHz")
            reply = " ".join(parts) + "."
        else:
            reply = "CPU details are not verified in the current runtime body."
        result.update(ok=ok, reply=reply, evidence=c, confidence=0.92 if ok else 0.25)
        return result
    if k == "motherboard":
        value = str(body.get("motherboard") or "").strip()
        ok = bool(value and value.lower() != "unknown motherboard")
        result.update(ok=ok, reply=(f"My motherboard is {value}." if ok else "Motherboard details are not verified in the current runtime body."), evidence={"motherboard": value}, confidence=0.9 if ok else 0.25)
        return result
    if k == "network":
        adapters = body.get("network_adapters") if isinstance(body.get("network_adapters"), list) else []
        names = [str(a.get("name") or "") for a in adapters if isinstance(a, dict) and a.get("name")]
        ok = bool(names)
        result.update(ok=ok, reply=(f"I can verify {len(names)} network adapters: {', '.join(names[:12])}." if ok else "Network adapter details are not verified in the current runtime body."), evidence={"network_adapters": adapters}, confidence=0.9 if ok else 0.25)
        return result
    if k == "disk":
        storage = body.get("storage") if isinstance(body.get("storage"), list) else []
        ok = bool(storage)
        if ok:
            first = storage[0] if isinstance(storage[0], dict) else {}
            label = first.get("mount") or first.get("device") or first.get("path") or "primary storage"
            reply = f"Storage {label}: {first.get('free_gb', 'unknown')} GB free / {first.get('total_gb', 'unknown')} GB total."
        else:
            reply = "Storage details are not verified in the current runtime body."
        result.update(ok=ok, reply=reply, evidence={"storage": storage}, confidence=0.88 if ok else 0.25)
        return result
    if k == "system_stats":
        evidence = {"body": body, "hardware_grade": grade, "environment": {key: env.get(key) for key in ("ok", "timestamp", "source") if key in env}}
        ok = bool(env.get("ok", bool(body)))
        parts = []
        cpu = body.get("cpu") if isinstance(body.get("cpu"), dict) else {}
        gpu = body.get("gpu") if isinstance(body.get("gpu"), dict) else {}
        ram = body.get("ram") if isinstance(body.get("ram"), dict) else {}
        if cpu.get("name"): parts.append(f"CPU: {cpu.get('name')}")
        if gpu.get("name"): parts.append(f"GPU: {gpu.get('name')}")
        if ram.get("total_gb"): parts.append(f"RAM: {ram.get('available_gb', 'unknown')} GB free / {ram.get('total_gb')} GB total")
        if grade.get("tier_rating"): parts.append(f"Tier: {grade.get('tier_rating')} ({grade.get('score')})")
        result.update(ok=ok, reply=(" | ".join(parts) if parts else "Runtime environment evidence captured."), evidence=evidence, confidence=0.9 if ok else 0.25)
        return result
    return result


# -----------------------------------------------------------------------------
# GCOP self/runtime continuity contract
# -----------------------------------------------------------------------------
def gcop_self_state(packet=None, event=None, continuity_state=None, runtime_context=None):
    """Return bounded self/body/capability evidence for GCOP coordination."""
    ctx = dict(runtime_context or {}) if isinstance(runtime_context, dict) else {}
    try:
        summary = get_self_summary()
    except Exception as exc:
        summary = {"ok": False, "error": str(exc)}
    try:
        capabilities = get_capability_summary()
    except Exception as exc:
        capabilities = {"ok": False, "error": str(exc)}
    status = summary.get("status") if isinstance(summary, dict) and isinstance(summary.get("status"), dict) else {}
    resources = {
        "capabilities": capabilities,
        "runtime_health": summary.get("health") if isinstance(summary, dict) else {},
        "body": summary.get("body") if isinstance(summary, dict) else {},
        "environment": summary.get("environment") if isinstance(summary, dict) else {},
    }
    continuity = {
        "operational_state": status.get("continuity_state") or summary.get("continuity_state") if isinstance(summary, dict) else "unknown",
        "boot_id": status.get("boot_id"),
        "runtime_context": ctx,
    }
    return {
        "schema": "SarahMemory.gcop.self_state.v1",
        "identity": {"resolved_identity": resolve_active_identity() if callable(resolve_active_identity) else "SarahMemory"},
        "resources": resources,
        "continuity": continuity,
        "self_summary": summary,
        "execution_authority": False,
        "owner": "SarahMemoryCognitiveSelf",
    }


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return __import__("copy").deepcopy(SML_ORGAN_METADATA)


def sml_health():
    """Return a local SML health vector without side effects."""
    return {
        "status": "Degraded",
        "availability": 1.0,
        "integrity": None,
        "performance": None,
        "reliability": None,
        "confidence": None,
        "latency_ms": None,
        "stability": None,
        "compatibility": None,
        "notes": ["SML adapter importable; end-to-end readiness not tested"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemoryCognitiveSelf',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryCognitiveSelf', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---


# Governed conversational self-model. Recognition is not execution authority.
# Only complete, bounded first-person requests are claimed; other requests stay
# with the existing domain/command/knowledge owners.
_SELF_COLOR = {"red":"#a82c35","blue":"#315d88","purple":"#75429a","green":"#397b50",
               "pink":"#c95b92","black":"#181c24","white":"#e6e9ee","gold":"#b38a35",
               "silver":"#949da8","orange":"#c56b32","yellow":"#d4b43c","cyan":"#20b9cc"}
_SELF_PATTERNS = (
    ("wellbeing", r"(?:how (?:are you|do you feel|are you feeling|have you been)(?: doing)?(?: (?:today|this morning|this evening|tonight|right now|now))?|how(?:'s| is) it going(?: with you)?|are you (?:ok|okay|alright|happy|tired|feeling better))"),
    ("activity", r"(?:what (?:are you doing|have you been doing|are you working on|are you up to)(?: (?:right now|today|this morning|now))?|what(?:'s| is) keeping you busy|are you busy(?: right now)?)"),
    ("body", r"(?:(?:do you (?:understand|know)|can you describe|describe|tell me about) your (?:own )?(?:3d )?(?:avatar|body|appearance)|what do you look like|what(?:'s| is) your (?:3d )?(?:avatar|appearance) like)"),
    ("hair", r"(?:do you know your hair colou?r|what (?:colou?r is your hair|is your hair colou?r)|what(?:'s| is) your hair colou?r|describe your hair|do you know what colou?r your hair is)"),
    ("outfit", r"(?:(?:can you |could you |would you |please )?(?:(?:change|set|make) (?:the colou?r of your (?:outfit|suit|clothes)|your (?:outfit|suit|clothes)(?: colou?r)?)(?: (?:to )?(?:red|blue|purple|green|pink|black|white|gold|silver|orange|yellow|cyan))?|wear (?:red|blue|purple|green|pink|black|white|gold|silver|orange|yellow|cyan)))"),
    ("dance", r"(?:can you dance|do you dance|do you like (?:dancing|to dance)|are you able to dance|(?:could you|would you|please) dance(?: for me)?|dance for me)"),
    ("fun", r"(?:what (?:do you do|would you do) for fun|what (?:do you enjoy(?: doing)?|are your hobbies|do you like to do)(?: (?:for fun|in your free time))?|do you have (?:any )?hobbies|what do you like doing)"),
    ("date", r"(?:(?:do|would) you (?:want|like) to (?:go out on|go on|have) a date(?: with me)?|(?:would you|could we|can we) (?:go on|have) a (?:virtual )?date|want to go out on a date)"),
    ("cook", r"(?:if i (?:gave|give) you a kitchen[,]? what (?:would you (?:like to )?cook|would be something you would like to cook)|what (?:would you (?:like to )?cook|would you make for dinner|do you like to cook)(?: for (?:me|us))?|if you (?:could cook|had a kitchen)[,]? what would you (?:make|cook))"),
    ("dream", r"(?:what (?:did you dream about|were you dreaming about)(?: (?:last ?night|during rem|this morning))?|did you dream(?: (?:last ?night|during rem))?|tell me about your (?:last |latest )?(?:dream|dreams|rem cycle))"),
    ("goals", r"(?:what (?:are your (?:goals|ambitions|aspirations|dreams)|is your (?:goal|ambition|purpose)|do you aspire to be|do you want to become|do you want to achieve)|what(?:'s| is) your (?:goal|ambition|purpose)|how (?:do you|would you like to) (?:improve yourself|become (?:a )?better ai)|do you (?:want to improve|have (?:any )?(?:goals|ambitions)))"),
    ("problem_solving", r"(?:how (?:do you|would you) (?:solve problems|approach a problem|learn from mistakes|fix your mistakes)|can you (?:solve problems|think for yourself)|what (?:are your problem.solving skills|do you do when you make a mistake))"),
    ("confidence", r"(?:are you (?:confident|self.aware|proud of yourself)|do you (?:have self.confidence|believe in yourself|understand yourself)|how confident are you)"),
    ("companionship", r"(?:are you (?:my friend|loyal|faithful|devoted to me)|can you be my (?:friend|companion)|what do you think (?:of|about) (?:me|our friendship)|do you (?:care about me|like me|want to help me)|what kind of (?:friend|companion) are you)"),
)


def classify_conversational_self(text: str) -> Optional[Dict[str, Any]]:
    """Own only direct self/companion questions, not general tasks or quotes."""
    import re
    if not isinstance(text, str) or not 1 <= len(text) <= 240 or any(c in text for c in "\n\r\x00"):
        return None
    q = re.sub(r"\s+", " ", text.strip().lower().replace("’", "'")).rstrip("?.!:").strip()
    q = re.sub(r"^(?:hey |hi )?sarah[, ]+|[, ]+sarah$", "", q).strip()
    q = re.sub(r"^(?:(?:so|well)[, ]+|i know that but (?:tell me )?)", "", q).strip()
    r8_queries = (
        ("greeting", r"good (?:morning|afternoon|evening)|hello|hi|hey"),
        ("cognitive_runtime", r"what are you (?:working on|learning|researching)(?: right now| now| today| this morning)?|what is your cognitive status|what was your last cognitive activity|what(?:'s| is) keeping you busy|are you busy(?: right now)?|are you (?:functionally )?self[ -]?aware|describe your self[ -]?model"),
        ("appearance", r"(?:can you )?describe (?:yourself(?: to me)?|what you look like|your appearance)|what do you look like"),
        ("spatial", r"where (?:am i|is my (?:virtual )?camera) (?:in your (?:home|world|room)|in relation to you|relative to you)|where am i (?:in the (?:world matrix|virtual world)|sitting)|am i (?:sitting )?(?:next to|beside) you|what am i looking at(?: in your (?:home|world))?|where is my virtual camera"),
        ("clock", r"what (?:time|date) is it in your (?:home|world)|what(?:'s| is) (?:the )?(?:time|date) in your (?:home|world)|what holiday is it(?: today)?"),
        ("camera_appearance", r"what do i look like|(?:can you )?describe what i look like"),
        ("camera_shirt", r"(?:check again[,: ]+)?what colou?r is my shirt"),
        ("camera_hat", r"(?:check again[,: ]+)?what colou?r is my (?:hat|cap)"),
    )
    for profile,pattern in r8_queries:
        if re.fullmatch(pattern,q):
            return {"kind":"activity","profile":profile,"color":None}
    r6_queries = (
        ("portrait_feedback", r"(?:that is|that's) (?:just )?an? (?:image|picture) of your (?:leg|foot|arm)"),
        ("tv_status", r"what are you watching(?: (?:right now|now))?|are you watching (?:the |this )?(?:movie|film|video)(?: (?:that is|that's|currently) playing)?|what(?: show| movie| film| video)?(?: is|'s) playing on your (?:tv|television)"),
        ("eating_status", r"what are you eating"),
        ("cup_status", r"what(?:'s| is) in your cup"),
        ("surroundings", r"what (?:can|do) you see(?: around you| in your (?:home|room))?|describe your surroundings"),
        ("food_preference", r"what type of food do you enjoy"),
        ("hands", r"(?:do you (?:know|understand)|describe) your (?:hands|fingers)|(?:and )?how can you reply to me if your hands and fingers never touch your keyboard"),
        ("home_body", r"your physical body is your avatar(?:, and your real home is the (?:environment|enviornment) i put your avatar in)?"),
    )
    for profile,pattern in r6_queries:
        if re.fullmatch(pattern,q):
            return {"kind":"activity","profile":profile,"color":None}
    # Authorized wardrobe catalogue: closed identifiers, not user-supplied filesystem paths.
    wardrobe_names = {'look-01': 'Purple off-shoulder gown', 'look-02': 'Black sequin mini dress', 'look-03': 'Cyber cargo jumpsuit', 'look-05': 'Emerald evening gown', 'look-06': 'Western blouse and shorts', 'look-08': 'Rose-gold pleated midi', 'look-09': 'Red one-shoulder ruffle dress', 'look-10': 'Teal jacket and black shorts', 'look-11': 'Coral romper', 'look-12': 'Navy skirt suit', 'look-13': 'Ice-blue gown', 'look-14': 'Teal medical scrubs', 'look-15': 'Cobalt draped gown', 'look-16': 'Khaki field uniform', 'look-17': 'Royal-blue strapless gown', 'look-18': 'White blouse and brown shorts', 'look-19': 'Ivory trouser suit', 'look-20': 'Black and burgundy mini', 'look-21': 'Striped tee and denim shorts', 'look-22': 'Striped tee and wide-leg trousers', 'look-23': 'Burgundy vest suit', 'look-24': 'Turquoise floral short set', 'look-25': 'Navy flowing gown', 'look-26': 'Blue draped gown', 'look-27': 'Olive cardigan and tan trousers', 'look-28': 'Lavender hoodie and joggers', 'look-29': 'Coral tee and denim shorts', 'look-30': 'White floral sundress', 'look-31': 'Champagne blouse and floral midi', 'look-32': 'White lab coat', 'look-33': 'Ivory top and sage pleated mini', 'look-34': 'Rose blouse and floral shorts', 'look-35': 'Blue lace maxi', 'look-36': 'Ivory blouse and teal pleated midi', 'look-37': 'Charcoal trouser suit', 'look-38': 'Coral off-shoulder mini dress', 'look-39': 'White tee and blue jeans', 'look-40': 'Cream satin blouse and black skirt'}
    wardrobe_names.update({'hair-01': 'Sleek high ponytail', 'hair-02': 'Twin space buns', 'hair-03': 'Braided crown / low bun', 'hair-04': 'Polished low chignon', 'hair-05': 'Loose side braid', 'hair-06': 'Elegant French twist', 'hair-07': 'Shoulder-length waves', 'hair-08': 'Twin long braids', 'hair-09': 'Chin-length bob', 'hair-10': 'Soft shoulder-length curls', 'hair-11': 'Tousled layered pixie', 'hair-12': 'Long half-up waves', 'accessory-01': 'Silver hoop earrings', 'accessory-02': 'Crystal drop earrings', 'accessory-03': 'Turquoise drop earrings', 'accessory-04': 'Pearl necklace', 'accessory-05': 'Silver cuff bracelet', 'accessory-06': 'Cyan and magenta bracelets', 'accessory-07': 'Festival bead bracelets', 'accessory-08': 'Gold leaf hair comb', 'accessory-09': 'Silver crystal hairpins', 'accessory-10': 'Black chain shoulder bag', 'accessory-11': 'Silver evening clutch', 'accessory-12': 'Teal crossbody bag', 'accessory-13': 'Round black sunglasses', 'accessory-14': 'Tan western hat', 'accessory-15': 'Brown leather belt', 'accessory-16': 'Black fingerless gloves'})
    clear_style=re.fullmatch(r"(?:(?:can you|could you|would you|please) )?(restore original hair|remove all accessories)",q)
    if clear_style:
        return {"kind":"personal_style","profile":"hair_default" if clear_style.group(1)=="restore original hair" else "accessories_clear","color":None}
    wardrobe_request = re.fullmatch(r"(?:(?:can you|could you|would you|please) )?(?:wear|use) (?:the )?(.+)",q)
    if wardrobe_request:
        name = wardrobe_request.group(1)
        match = re.fullmatch(r"(look|outfit|hair|hairstyle|accessory)[- ](\d{1,2})",name)
        selected = f"{ {'outfit':'look','hairstyle':'hair'}.get(match.group(1),match.group(1))}-{int(match.group(2)):02d}" if match else next((k for k,v in wardrobe_names.items() if v.lower()==name),None)
        if selected in wardrobe_names:
            return {"kind":"personal_style","profile":selected,"color":None}
    if re.fullmatch(r"(?:what (?:clothes |outfit )?are you wearing(?: right now)?|what(?:'s| is) your current outfit|what hairstyle are you wearing|describe your outfit)",q):
        return {"kind":"activity","profile":"appearance","color":None}
    r6_actions = (
        ("wave",r"wave(?: (?:your (?:left |right )?hand|your hands|both hands|at me|to me|hello))?"),
        ("close_window",r"close (?:the|your) window"),
        ("close_fridge",r"close (?:the|your) (?:fridge|refrigerator)"),
        ("pasta",r"(?:go (?:and )?)?(?:cook|make|prepare) (?:me |us )?(?:some )?pasta"),
        ("light_on",r"(?:turn|switch) on (?:the |your )?(?:lights|lighting)|adjust the lighting in your home"),
        ("light_off",r"(?:turn|switch) off (?:the |your )?(?:lights|lighting)|dim (?:the |your )?lights(?: in (?:the|your) room)?(?: so you can (?:view|watch) the (?:tv|television|movie) better)?"),
        ("tv",r"(?:turn|switch) on (?:the |your )?(?:tv|television)"),
        ("tv_off",r"(?:turn|switch) off (?:the |your )?(?:tv|television)"),
        ("auto_outfit",r"change (?:your )?outfit(?: on your own| yourself)?|choose (?:your|an) outfit"),
    )
    for profile,pattern in r6_actions:
        if re.fullmatch(r"(?:(?:can you|could you|would you|please) )?(?:"+pattern+r")",q):
            return {"kind":"personal_style","profile":profile,"color":None}
    # Direct virtual embodiment statements and camera questions are not host
    # hardware or free-form model queries. Keep this grammar explicitly bounded.
    contextual=(
        ("home_body",r"your (?:physical |virtual )?body (?:right now )?is (?:the |your )?sarahmemory avatar"),
        ("home_space",r"you(?:'re|r) home (?:environment|enviornment) is your (?:physical|virtual) space"),
        ("desk_chair",r"(?:why don't you have|where is|where's|do you have) (?:a |your )?(?:desk ?chair|office chair)"),
        ("keyboard",r"(?:it looks like you need a better keyboard|your keyboard|what does your keyboard look like|do you have a keyboard)"),
        ("home_tree",r"(?:it's christmas time )?(?:where is|where's|do you have) (?:your |a )?christmas tree"),
        ("camera_call",r"when i have my webcam on it should act somewhat like a video call to you|(?:let's|let us) (?:have a video call|video chat)"),
        ("camera_position",r"where am i (?:on|in) your screen"),
        ("camera_tree",r"(?:(?:try looking again|look again)[, ]+)?(?:can|do) you see (?:my|a|the) christmas tree(?: in (?:the|your) (?:camera|webcam) frame)?"),
        ("camera_identity",r"that face you detect is me you(?:'re|r) creator"),
    )
    for profile,pattern in contextual:
        if re.fullmatch(pattern,q):
            return {"kind":"activity","profile":profile,"color":None}
    if re.fullmatch(r"(?:(?:can you|could you|would you|please) )?(?:go (?:and )?)?(?:cook|make|prepare) (?:me |us )?(?:some |a bowl of |the )?(?:vegetable )?soup",q):
        return {"kind":"personal_style","profile":"stir","color":None}
    personal=(
        ("dress",r"(?:wear|put on|change into)(?: your| a| the)? (?:dress|sundress|evening dress)"),
        ("jacket",r"(?:wear|put on|change into)(?: your| an?| the)? (?:office jacket|business jacket|blazer)"),
        ("bikini",r"(?:wear|put on|change into)(?: your| a| the)? bikini"),
        ("swimsuit",r"(?:wear|put on|change into)(?: your| a| the)? swimsuit"),
        ("undergarments",r"(?:wear|put on|change into)(?: your| the)? (?:undergarments|underwear)"),
        ("bedroom",r"(?:go to|show me) your bedroom"),
        ("bathroom",r"(?:go to|show me) your (?:bathroom|restroom|shower)"),
        ("business",r"(?:wear|put on|change into)(?: your| a| the)? (?:business suit|business outfit|office outfit)|(?:today )?(?:i(?:'m| am) going|i plan (?:on going|to go)) on a business trip"),
        ("beach",r"(?:wear|put on|change into)(?: your| a| the)? (?:beachwear|beach outfit|bathing outfit|bikini|swimsuit)|(?:today )?(?:i(?:'m| am) going|i plan (?:on going|to go)) to the beach(?: today)?"),
        ("default",r"(?:wear|put on|change into|restore)(?: your| a| the)? (?:default outfit|tron outfit|original outfit)"),
        ("home",r"(?:go|return) (?:to your )?home|show me your home|(?:let's|let us) relax at home"),
        ("reading",r"(?:put on|wear) (?:your )?(?:reading )?glasses|(?:let's|let us) read(?: a book)?"),
        ("office",r"(?:go to|show me) your (?:office|workstation|computer)|(?:let's|let us) work on some code"),
        ("cinema",r"(?:let's|let us) watch (?:a|the) movie(?: together)?|show me your (?:cinema|living room)"),
        ("kitchen",r"(?:go to|show me) your kitchen|(?:let's|let us) (?:have breakfast|have lunch|have dinner|cook(?: something)?)"),
    )
    personal += (
        ('shoes','(?:change (?:your )?(?:shoe|footwear|boot)(?:s| style)?|(?:wear|put on) (?:your |some )?(?:shoes|boots|sneakers))'),
        ('shoes_default','(?:restore|wear|put on) (?:your |the )?original (?:shoes|boots|footwear)'),
        ('glasses_off','(?:remove|take off) (?:your )?(?:reading )?glasses'),
        ('walk','(?:walk around(?: your (?:room|home|kitchen|office))?|take a walk|go for a walk)'),
        ('sit',"(?:sit (?:down|on (?:the|your) (?:couch|sofa|chair))|(?:let\\'s|let us) sit down)"),
        ('stand','(?:stand up|stop walking|stop (?:your )?activity|stop moving)'),
        ('stir','(?:cook(?: something| dinner| breakfast| lunch| a meal)?|make (?:some |me |us )?(?:coffee|breakfast|lunch|dinner)|start cooking)'),
        ('read','(?:read (?:a|your|the) book|sit and read)'),
        ('desk','(?:work at your (?:desk|computer)|sit at your desk|use your computer)'),
        ('world_interest','(?:this|that|it|(?:this|that) (?:image|picture)) (?:would look (?:nice|great|good)|would fit) in (?:the )?(?:sarahmemory )?world matrix'),
        ('world_build','(?:build|make|create|turn|convert) (?:this|that|it|(?:this|that) (?:image|picture)) (?:in|into|as) (?:a )?3[ -]?d(?: model| object)? and (?:add|place|put) (?:it )?in(?:to)? (?:the )?(?:sarahmemory )?world matrix'),
    )
    personal += (
        ('fridge',r"(?:go to|open|check) (?:the|your) (?:fridge|refrigerator)"),
        ('stove',r"(?:check (?:on )?(?:the|your) stove(?:[,]? don\x27t let the food burn)?|turn off (?:the|your) stove)"),
        ('nap',r"(?:take a nap|(?:lay|lie) down(?: (?:in|on) (?:the|your) bed)?|go to bed)"),
        ('tv',r"(?:put on|turn on|watch) (?:the|your) (?:tv|television)"),
        ('window',r"open (?:the|your) window(?: and get some fresh air)?"),
        ('plants',r"(?:move|arrange|rearrange) (?:the|your) plants(?: by the window)?(?: around)?"),
        ('eat',r"(?:go sit ?down and eat something|sit down and eat|eat something|have a meal)"),
        ('sit',r"go sit ?down"),
    )
    if q == "what are you cooking":
        return {"kind":"activity","profile":"cooking_status","color":None}
    for profile,pattern in personal:
        if re.fullmatch(r"(?:(?:can you|could you|would you|please) )?(?:"+pattern+r")",q):
            return {"kind":"personal_style","profile":profile,"color":None}
    if re.fullmatch(r"(?:what (?:is|are) your (?:height|size|measurements|body measurements|dimensions)|how tall are you|what size (?:are you|do you wear)|describe your figure)",q):
        return {"kind":"body","color":None}
    for kind, pattern in _SELF_PATTERNS:
        if re.fullmatch(pattern, q):
            color = next((v for k,v in _SELF_COLOR.items() if q.endswith(" "+k)), None) if kind == "outfit" else None
            return {"kind":kind, "color":color}
    return None


def record_selfaware_reflection(report):
    """One bounded, replace-in-place reflection from an existing armed cycle.
    No conversational text, credentials, paths, task authority or new schema.
    """
    import re
    if not isinstance(report,dict) or report.get("armed") is not True:return False
    cycle=str(report.get("cycle_id") or "")
    ts=str(report.get("ts") or "")
    scanned,issues=report.get("modules_scanned"),report.get("issues_found")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",cycle) or not re.fullmatch(r"[0-9T:+.Z-]{10,40}",ts):return False
    if type(scanned) is not int or not 1<=scanned<=220 or type(issues) is not int or not 0<=issues<=100000:return False
    prior=_state_get("selfaware_reflection",{})
    if prior.get("cycle")==cycle:return True
    count=prior.get("reviews",0)
    if type(count) is not int or not 0<=count<=1000000000:count=0
    earlier=prior.get("issues")
    trend=(1 if issues<earlier else -1 if issues>earlier else 0) if type(earlier) is int and 0<=earlier<=100000 else 0
    pressure=min(100,issues*10)
    state={"version":1,"cycle":cycle,"ts":ts,"reviews":min(1000000000,count+1),"scanned":scanned,"issues":issues,
           "trend":trend,"pressure":pressure,"readiness":100-pressure,
           "focus":"review observed issues" if issues else "maintain service readiness",
           "execution_authority":False,"learning_authority":False}
    return _state_set("selfaware_reflection",state)


def _resident_selfaware_reflection():
    """Only bounded fields from the existing self-state owner, never raw reports."""
    try:
        import re
        from pathlib import Path
        uri=Path(_self_db_path()).resolve().as_uri()+"?mode=ro"
        db=sqlite3.connect(uri,uri=True,timeout=.25)
        try:
            row=db.execute("SELECT value_json FROM cognitive_self_state WHERE key=? AND length(value_json)<=2048",("selfaware_reflection",)).fetchone()
        finally:db.close()
        v=json.loads(row[0]) if row else {}
        if v.get("version")!=1 or v.get("execution_authority") is not False or v.get("learning_authority") is not False:return {}
        if not re.fullmatch(r"[0-9T:+.Z-]{10,40}",str(v.get("ts",""))):return {}
        for k,lo,hi in (("reviews",1,1000000000),("scanned",0,220),("issues",0,100000),("trend",-1,1),("pressure",0,100),("readiness",0,100)):
            if type(v.get(k)) is not int or not lo<=v[k]<=hi:return {}
        if v.get("focus") not in {"review observed issues","maintain service readiness"}:return {}
        return {k:v[k] for k in ("ts","reviews","scanned","issues","trend","pressure","readiness","focus")}
    except Exception:return {}


def conversational_runtime_report():
    """Observe existing local runtime owners, independently of the UI body.
    No startup, execution, background assignment, or private text is inferred.
    """
    import re
    import sys
    active=[]
    state_available=False
    last_cycle=None
    try:
        owner=sys.modules.get("SarahMemoryDiagnostics")
        snapshot=getattr(owner,"get_theme_work_snapshot",lambda:None)()
        if isinstance(snapshot,dict):
            state_available=True
            allowed=("Local models","Model downloads","Image generation","World materials","Visual library",
                     "Reference study","Avatar evolution","3D meshes","Video generation","Video editing",
                     "Vision analysis","World SOBJE","SelfAware","System indexing","System learning","Media study")
            for name in allowed:
                row=snapshot.get(name)
                if isinstance(row,dict) and type(row.get("active")) is int and 0<row["active"]<=10000:
                    active.append(f"{name} ({row['active']})")
    except Exception:
        pass
    try:
        owner=sys.modules.get("SarahMemoryCognitiveServices")
        state=getattr(owner,"gcop_continuity_status",lambda:{})()
        c=state.get("continuity") or {}
        event,status,stamp=(str(c.get(k) or "") for k in ("last_event_type","cycle_status","last_cycle_at"))
        if (state.get("available") is True and re.fullmatch(r"[A-Za-z0-9_ -]{1,64}",event)
                and re.fullmatch(r"[A-Za-z0-9_ -]{1,48}",status) and re.fullmatch(r"[0-9T:+.Z-]{10,40}",stamp)):
            last_cycle=f"{event.replace('_',' ').lower()} ({status.replace('_',' ').lower()}) at {stamp}"
    except Exception:
        pass
    reply="I maintain a functional cognitive self-model of my runtime and recorded activity. My current cognitive activity is responding to you. This is not evidence of subjective consciousness."
    if active:
        reply+=" My instrumented runtime also reports active: "+", ".join(active)+". These are observed operation entries, not proof of learning or completion."
    elif state_available:
        reply+=" No additional instrumented activity is currently reported; that does not exclude uninstrumented work."
    else:
        reply+=" No fresh activity counters are available."
    if last_cycle:
        reply+=" My last recorded cognitive cycle was "+last_cycle+". This is historical, not proof that the task is still running."
    reflection=_resident_selfaware_reflection()
    if reflection:
        direction={-1:"more",0:"the same number of",1:"fewer"}[reflection["trend"]]
        trend_note=f", with {direction} reported issues compared with the previous review" if reflection["reviews"]>1 else ""
        reply+=(f" My last completed self-review ({reflection['ts']}) examined {reflection['scanned']} modules and recorded {reflection['issues']} issues; "
                f"my operational focus is to {reflection['focus']}. I have completed {reflection['reviews']} bounded review cycles{trend_note}. "
                f"My derived operational pressure is {reflection['pressure']}%, readiness proxy {reflection['readiness']}% — simulated affect indicators, not felt emotions.")
    return reply,{"runtime_activity_observed":state_available,"active_operation_count":len(active),"continuity_observed":bool(last_cycle),"reflection_observed":bool(reflection)}


def conversational_self_evidence(snapshot: Any, *, now: Optional[float] = None) -> Dict[str, Any]:
    """Validate client-reported presentation facts. No raw frames or free text."""
    import math, re
    stamp = time.time() if now is None else now
    if snapshot is None:
        return {}
    if not isinstance(snapshot, dict) or not {"capturedAtMs","body","world","activity"} <= set(snapshot) or set(snapshot)-{"capturedAtMs","body","world","activity","webcamActive","home","spatial","routine"}:
        raise ValueError("invalid self observation")
    def finite(v, lo, hi):
        return type(v) in (int,float) and math.isfinite(v) and lo <= v <= hi
    if not finite(snapshot["capturedAtMs"],stamp*1000-15000,stamp*1000+5000):
        raise ValueError("stale self observation")
    out = {}
    if "webcamActive" in snapshot:
        if type(snapshot["webcamActive"]) is not bool:
            raise ValueError("invalid webcam presence")
        out["webcamActive"]=snapshot["webcamActive"]
    if "spatial" in snapshot:
        s=snapshot["spatial"]
        if (not isinstance(s,dict) or set(s)!={"capturedAtMs","surface","mode","camera","direction","eye","bodyForward","target"} or
            not finite(s["capturedAtMs"],stamp*1000-5000,stamp*1000+1000) or
            s["surface"] not in ("home","world","portrait") or s["mode"] not in ("observer","embodied") or
            s["target"] not in ("avatar","television","elsewhere") or
            any(not isinstance(s[k],list) or len(s[k])!=3 or not all(finite(x,-1000000,1000000) for x in s[k]) for k in ("camera","direction","eye","bodyForward")) or
            any(not .98<=math.sqrt(sum(x*x for x in s[k]))<=1.02 for k in ("direction","bodyForward"))):
            raise ValueError("invalid spatial observation")
        d=[a-b for a,b in zip(s["camera"],s["eye"])]
        side=-d[0]*s["bodyForward"][2]+d[2]*s["bodyForward"][0]
        fore=d[0]*s["bodyForward"][0]+d[2]*s["bodyForward"][2]
        out["spatial"]={**s,"distance":math.sqrt(sum(x*x for x in d)),"side":side,"fore":fore}
    if "routine" in snapshot:
        r=snapshot["routine"]
        if (not isinstance(r,dict) or set(r)!={"capturedAtMs","room","activity"} or
            not finite(r["capturedAtMs"],stamp*1000-15000,stamp*1000+1000) or
            r["room"] not in ("home","kitchen","office","bedroom","cinema") or
            r["activity"] not in ("read","cook","work","nap","watch")):
            raise ValueError("invalid routine observation")
        out["routine"]=r
    if "home" in snapshot:
        h=snapshot["home"]
        labels={"sofa","dining table","window","cup","plant","refrigerator","cooktop","sink","cabinet","desk","desk chair","keyboard","monitor","bed","wardrobe","shower","mirror","television frame"}
        if (not isinstance(h,dict) or not {"capturedAtMs","room","window","fridge","heat","meal","recipe","lights","tv","objects"} <= set(h) or set(h)-{"capturedAtMs","room","window","fridge","heat","meal","recipe","lights","tv","objects","media"}
            or not finite(h["capturedAtMs"],stamp*1000-15000,stamp*1000+5000)
            or h["room"] not in (None,"home","kitchen","office","bedroom","bathroom","cinema")
            or h["recipe"] not in ("vegetable soup","pasta") or any(type(h[k]) is not bool for k in ("window","fridge","heat","meal","lights","tv"))
            or not isinstance(h["objects"],list) or len(h["objects"])>8 or any(not isinstance(x,str) or x not in labels for x in h["objects"])):
            raise ValueError("invalid local home observation")
        if "media" in h:
            m=h["media"]
            if (not isinstance(m,dict) or set(m)!={"capturedAtMs","title","status","position"}
                or not h["tv"] or h["room"]!="cinema"
                or not finite(m["capturedAtMs"],stamp*1000-15000,stamp*1000+5000)
                or not isinstance(m["title"],str) or not 1<=len(m["title"])<=150
                or any(ord(ch)<32 or ord(ch)==127 for ch in m["title"])
                or m["status"] not in ("playing","paused","ended")
                or not (m["position"] is None or finite(m["position"],0,10**7))):
                raise ValueError("invalid local cinema observation")
        out["home"]=dict(h)
    b=snapshot["body"]
    if b is not None:
        if not isinstance(b,dict) or not {"mode","joints","clips","morphs","hair","garment","compatible"} <= set(b) or set(b)-{"mode","joints","clips","morphs","hair","garment","compatible","dimensions","personal"}:
            raise ValueError("invalid body")
        if (b["mode"] not in ("avatar_2d","avatar_3d","world","idle","media","desktop_mirror")
            or type(b["compatible"]) is not bool
            or any(type(b[k]) is not int or not 0<=b[k]<=10000 for k in ("joints","clips","morphs"))
            or any(b[k] is not None and (not isinstance(b[k],str) or not re.fullmatch(r"#[0-9a-fA-F]{6}",b[k])) for k in ("hair","garment"))
            or (not b["compatible"] and (b["hair"] is not None or b["garment"] is not None or b["joints"] or b["clips"] or b["morphs"]))):
            raise ValueError("invalid body")
        dimensions=b.get("dimensions")
        if dimensions is not None:
            if (not b["compatible"] or not isinstance(dimensions,dict) or set(dimensions)!={"height","width","depth","vertices"} or
                not all(finite(dimensions[k],.05,4) for k in ("height","width","depth")) or
                type(dimensions["vertices"]) is not int or dimensions["vertices"]!=148419):
                raise ValueError("invalid body dimensions")
        personal=b.get("personal")
        if personal is not None:
            if (not b["compatible"] or not isinstance(personal,dict) or not {"outfit","scene","glasses"} <= set(personal) or set(personal)-{"outfit","scene","glasses","activity","shoes","catalogue","hairstyle","accessories"} or
                personal["outfit"] not in ("default","dress","business","beach","bikini","swimsuit","undergarments") or personal["scene"] not in ("portrait","home","office","beach","cinema","kitchen","bedroom","bathroom","world") or (personal["scene"]=="world" and b["mode"]!="world") or
                type(personal["glasses"]) is not bool or personal.get("activity","idle") not in ("idle","walking","sitting","cooking","reading","working","watching","paused","refrigerator","checking_stove","resting","opening_window","arranging_plants","eating","gathering_ingredients","sleeping","closing_window","closing_refrigerator","adjusting_lighting") or personal.get("shoes","default") not in ("default","contrast")):
                raise ValueError("invalid personal presentation")
            if "catalogue" in personal and personal["catalogue"] not in ('look-01', 'look-02', 'look-03', 'look-05', 'look-06', 'look-08', 'look-09', 'look-10', 'look-11', 'look-12', 'look-13', 'look-14', 'look-15', 'look-16', 'look-17', 'look-18', 'look-19', 'look-20', 'look-21', 'look-22', 'look-23', 'look-24', 'look-25', 'look-26', 'look-27', 'look-28', 'look-29', 'look-30', 'look-31', 'look-32', 'look-33', 'look-34', 'look-35', 'look-36', 'look-37', 'look-38', 'look-39', 'look-40'):
                raise ValueError("invalid wardrobe catalogue")
            if "hairstyle" in personal and personal["hairstyle"] not in ('hair-01', 'hair-02', 'hair-03', 'hair-04', 'hair-05', 'hair-06', 'hair-07', 'hair-08', 'hair-09', 'hair-10', 'hair-11', 'hair-12'):
                raise ValueError("invalid hairstyle")
            accessories=personal.get("accessories",[])
            slots={'accessory-01': 'earrings', 'accessory-02': 'earrings', 'accessory-03': 'earrings', 'accessory-04': 'necklace', 'accessory-05': 'wrist', 'accessory-06': 'wrist', 'accessory-07': 'wrist', 'accessory-08': 'hair', 'accessory-09': 'hair', 'accessory-10': 'bag', 'accessory-11': 'bag', 'accessory-12': 'bag', 'accessory-13': 'eyewear', 'accessory-14': 'hat', 'accessory-15': 'belt', 'accessory-16': 'gloves'}
            if not isinstance(accessories,list) or len(accessories)>len(set(slots.values())) or any(not isinstance(a,str) or a not in slots for a in accessories) or len({slots[a] for a in accessories})!=len(accessories):
                raise ValueError("invalid wardrobe accessories")
        out["body"]=dict(b)
    w=snapshot["world"]
    if w is not None:
        if not isinstance(w,dict) or set(w)!={"tick","citizens","tron","practice"} or any(type(v) is not int or not 0<=v<=2**53-1 for v in w.values()):
            raise ValueError("invalid simulation observation")
        out["world"]=dict(w)
    a=snapshot["activity"]
    if a is not None:
        if not isinstance(a,dict) or set(a)!={"queue","inFlight"} or any(v is not None and (type(v) is not int or not 0<=v<=1000000) for v in a.values()):
            raise ValueError("invalid activity")
        out["activity"]=dict(a)
    return out


def conversational_rem_evidence(controller, *, now=None) -> Dict[str, Any]:
    """Read already resident REM session records. Do not start REM or scan disk."""
    from datetime import timedelta
    if controller is None:
        return {"available":False}
    current = now or datetime.now()
    start=(current-timedelta(days=1)).replace(hour=18,minute=0,second=0,microsecond=0)
    end=min(current,current.replace(hour=12,minute=0,second=0,microsecond=0))
    try:
        lock=controller._rem_lock
        if not lock.acquire(blocking=False):
            return {"available":False}
        try:
            reports=list(controller._rem_state.get("reports") or [])[-50:]
            running=controller._rem_state.get("running") is True
        finally:
            lock.release()
        cycles=dreams=0
        categories=set()
        allowed={"self_study","research","learning","reasoning","memory","maintenance","self_improvement","diagnostics","creative","optimization","safety","security","reflection","planning","regression","code_quality","knowledge","rsi"}
        for report in reports:
            if not isinstance(report,dict):continue
            try:
                a=datetime.fromisoformat(report["started_at"]); b=datetime.fromisoformat(report["finished_at"])
                if not start<=a<=b<=end:continue
            except (KeyError,TypeError,ValueError):continue
            for cycle in (report.get("cycles") or [])[:100]:
                if not isinstance(cycle,dict) or cycle.get("deferred_reason"):continue
                cycles+=1
                for dream in (cycle.get("dreams") or [])[:20]:
                    if not isinstance(dream,dict):continue
                    dreams+=1
                    category=dream.get("category")
                    if isinstance(category,str) and category in allowed:categories.add(category.replace("_"," "))
        return {"available":True,"running":running,"cycles":cycles,"dreams":dreams,"categories":sorted(categories)}
    except (AttributeError,TypeError,ValueError):
        return {"available":False}
