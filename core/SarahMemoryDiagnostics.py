"""--==The SarahMemory Project==--
File: SarahMemoryDiagnostics.py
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
"""

from __future__ import annotations
# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "diagnostics_engine"
# CATEGORY = "system_diagnostics"
# USER_FACING = False
# UI_EXPOSURE = "internal_tool"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = "system_network_filesystem"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "diagnostics"
# FAMILY = "core_maintenance"
# GOVERNANCE_LEVEL = "critical"
# AUTONOMOUS_SAFE = True
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# NOTES = "System diagnostics and health-check engine for required files, governed core status, response-memory schema, network/API reachability, WebUI bridge checks, and module self-tests."
# --- SARAHMETA END ---
import os
import logging
import platform
from datetime import datetime
import json
import subprocess
import shutil
import SarahMemoryGlobals as config
import sqlite3
import sys
import socket
import ssl
import time
import stat
import re
import threading
from collections import deque

# Optional: access DB paths + cloud connector without duplicating logic
try:
    import SarahMemoryDatabase as SMDB
except Exception:
    SMDB = None

# Setup logger
logger = logging.getLogger("SarahMemoryDiagnostics")
logger.setLevel(logging.DEBUG)
handler = logging.NullHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
if not logger.hasHandlers():
    logger.addHandler(handler)

_DIAGNOSTICS_TIMING_LOCK = threading.RLock()
_DIAGNOSTICS_TIMING_RING = deque(maxlen=512)


def record_diagnostics_timing(
    name: str,
    elapsed_ms,
    *,
    ok: bool = True,
    detail: str = "",
    meta: dict | None = None,
) -> dict:
    """Record bounded in-memory timing data for hot runtime paths.

    This does not write files, call networks, execute commands, or mutate any
    durable SarahMemory state. It is intentionally process-local telemetry.
    """
    try:
        metric = str(name or "unknown").strip()[:96] or "unknown"
        value = round(float(elapsed_ms or 0.0), 3)
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "monotonic": round(time.monotonic(), 6),
            "name": metric,
            "elapsed_ms": value,
            "ok": bool(ok),
            "detail": str(detail or "")[:160],
        }
        if isinstance(meta, dict) and meta:
            entry["meta"] = {
                str(k)[:48]: v
                for k, v in meta.items()
                if isinstance(k, str) and isinstance(v, (str, int, float, bool, type(None)))
            }
        with _DIAGNOSTICS_TIMING_LOCK:
            _DIAGNOSTICS_TIMING_RING.append(entry)
        return dict(entry)
    except Exception:
        return {}


def get_diagnostics_timing_snapshot(prefix: str | None = None, limit: int = 100) -> dict:
    """Return a bounded snapshot of recent in-memory timing entries."""
    try:
        max_items = max(1, min(int(limit or 100), 512))
    except Exception:
        max_items = 100
    wanted = str(prefix or "").strip().lower()
    with _DIAGNOSTICS_TIMING_LOCK:
        rows = list(_DIAGNOSTICS_TIMING_RING)
    if wanted:
        rows = [row for row in rows if str(row.get("name") or "").lower().startswith(wanted)]
    rows = rows[-max_items:]
    return {
        "ok": True,
        "count": len(rows),
        "maxlen": 512,
        "scope": "process_local_in_memory",
        "entries": rows,
    }

# R14: shared cognitive diagnostics; no prompts, answers, model paths or credentials.
_COGNITIVE_STAGES = {
    "chat": {"answered", "gap", "held", "error", "unknown"},
    "model": {"hit", "miss", "error", "unavailable", "bad_result"},
    "research": {"hit", "miss", "timeout", "error", "cached", "unavailable"},
    "recovery": {"accepted", "rejected", "skipped", "miss", "error"},
    "compare": {"accepted", "rejected", "unavailable"},
}


def record_cognitive_stage(stage: str, outcome: str, elapsed_ms=0.0) -> dict:
    if not isinstance(stage, str) or not isinstance(outcome, str) or stage not in _COGNITIVE_STAGES or outcome not in _COGNITIVE_STAGES[stage]:
        return {}
    try:
        import math
        elapsed = float(elapsed_ms)
        if not math.isfinite(elapsed) or elapsed < 0:
            return {}
    except (ValueError, TypeError, OverflowError):
        return {}
    return record_diagnostics_timing("cognitive." + stage, min(elapsed, 3600000),
                                     ok=outcome in {"answered", "hit", "cached", "accepted"},
                                     detail=outcome)


# R15: fixed-size module entry telemetry, not disk IO or a global Python profiler.
_CORE_ENTRY_NAMES = frozenset(('SarahMemoryAdvCU', 'SarahMemoryAgentFirewall', 'SarahMemoryCognitiveThinker', 'SarahMemoryCompare', 'SarahMemoryDatabase', 'SarahMemoryNeuron', 'SarahMemoryResearch', 'SarahMemorySynapes'))
_CORE_ENTRY_METRICS = {}


def record_core_entry(module):
    if not isinstance(module, str) or module not in _CORE_ENTRY_NAMES:
        return
    with _DIAGNOSTICS_TIMING_LOCK:
        previous = _CORE_ENTRY_METRICS.get(module, (0, 0.0))
        _CORE_ENTRY_METRICS[module] = (min(previous[0] + 1, 9007199254740991), time.time())


def get_core_entry_snapshot():
    with _DIAGNOSTICS_TIMING_LOCK:
        return {name + '.py': {'calls': count, 'lastAt': stamp * 1000}
                for name, (count, stamp) in _CORE_ENTRY_METRICS.items()}


# SKYNET activity witnesses. A call means entry into an instrumented operation,
# not success, GPU utilization, model learning, or verified factual output.
from contextlib import contextmanager as _theme_contextmanager
_THEME_WORK_LABELS = ("Local models", "Model downloads", "Image generation", "World materials",
                      "Visual library", "Reference study", "Avatar evolution", "3D meshes",
                      "Video generation", "Video editing", "Vision analysis", "World SOBJE",
                      "SelfAware", "System indexing", "System learning", "Media study")
_THEME_WORK_LOCK = threading.Lock()
_THEME_WORK = {name: {"calls": 0, "active": 0, "finished": 0} for name in _THEME_WORK_LABELS}
_THEME_COUNTER_MAX = 2**53-1

@_theme_contextmanager
def theme_work_scope(label):
    """Observe an already-admitted operation; never grant or influence authority."""
    if not isinstance(label, str) or label not in _THEME_WORK:
        yield
        return
    with _THEME_WORK_LOCK:
        row = _THEME_WORK[label]
        row["calls"] = min(_THEME_COUNTER_MAX, row["calls"] + 1)
        row["active"] += 1
    try:
        yield
    finally:
        with _THEME_WORK_LOCK:
            row = _THEME_WORK[label]
            row["active"] = max(0, row["active"] - 1)
            row["finished"] = min(_THEME_COUNTER_MAX, row["finished"] + 1)

def get_theme_work_snapshot():
    """Fixed-size nonblocking observation; null if a concurrent update owns it."""
    if not _THEME_WORK_LOCK.acquire(blocking=False):
        return None
    try:
        return {name: dict(row) for name, row in _THEME_WORK.items()}
    finally:
        _THEME_WORK_LOCK.release()


def record_r16_model_attempt(provider, reason, elapsed_ms):
    if not isinstance(provider, str) or not isinstance(reason, str) or provider not in {"local_llm", "ollama"} or reason not in {"output", "provider_disabled", "circuit_open", "runtime_missing", "model_missing", "model_path_denied", "out_of_memory", "timeout", "connection_failed", "empty_output", "provider_error", "invalid_result"}:
        return
    try:
        import math
        elapsed = float(elapsed_ms)
        if not math.isfinite(elapsed) or not 0 <= elapsed <= 3600000:
            return
    except (TypeError, ValueError, OverflowError):
        return
    record_diagnostics_timing("cognitive.model_detail." + provider, elapsed, ok=reason == "output", detail=reason)


def get_cognitive_diagnostics_snapshot() -> dict:
    """Read-only process-local rolling window, never launches probes or scans."""
    rows = get_diagnostics_timing_snapshot("cognitive.", 512)["entries"]
    now = time.monotonic()
    rows = [row for row in rows if 0 <= now - row["monotonic"] <= 900]
    def stage(name):
        selected = [row for row in rows if row["name"] == "cognitive." + name
                    and row.get("detail") in _COGNITIVE_STAGES[name]]
        counts = {key: sum(row["detail"] == key for row in selected)
                  for key in sorted(_COGNITIVE_STAGES[name])}
        return {"count": len(selected), "outcomes": counts,
                "last": selected[-1]["detail"] if selected else None,
                "lastMs": selected[-1]["elapsed_ms"] if selected else None,
                "meanMs": round(sum(row["elapsed_ms"] for row in selected) / len(selected), 2) if selected else None}
    mcp = None
    try:
        fn = getattr(sys.modules.get("SarahNetMCP_Diagnostics"), "get_mcp_diagnostics_snapshot", None)
        if callable(fn):
            mcp = fn()
    except Exception:
        pass
    model_details = {}
    for row in rows:
        if row["name"] in {"cognitive.model_detail.local_llm", "cognitive.model_detail.ollama"}:
            model_details[row["name"].rsplit(".", 1)[-1]] = {"reason": row.get("detail"), "elapsedMs": row.get("elapsed_ms")}
    return {"scope": "process_local", "windowSeconds": 900, "maxEvents": 512,
            "modelDetails": model_details, "stages": {name: stage(name) for name in _COGNITIVE_STAGES},
            "mcp": mcp, "execution_authority": False}


# Core functional files that must be present in the V9 root/core layout
# SARAHMEMORY_PATCH_NOTE: v9 diagnostics file manifest uses CORE_DIR, not BASE_DIR.
# BASE_DIR is the project root; SarahMemory*.py organs live under BASE_DIR/core.
# This fixes false missing-file errors when launching from root, core, a shortcut, or another drive letter.
_CORE_DIR = getattr(config, "CORE_DIR", os.path.join(getattr(config, "BASE_DIR", os.getcwd()), "core"))
def _core_file(name: str) -> str:
    return os.path.join(_CORE_DIR, name)

def _api_file(name: str) -> str:
    return os.path.join(config.API_DIR, "server", name)

REQUIRED_FILES = [
    _api_file("app.py"),
    _api_file("appnet.py"),
    _api_file("appnet2.py"),
    _api_file("appsys.py"),
    _api_file("appdrivers.py"),
    _api_file("appcomm.py"),
    _api_file("appmedia.py"),
    _core_file("SarahMemoryADDONLCHR.py"),
    _core_file("SarahMemoryAPI.py"),
    _core_file("SarahMemoryARILE.py"),
    _core_file("SarahMemoryAdaptive.py"),
    _core_file("SarahMemoryAdvCU.py"),
    _core_file("SarahMemoryAiFunctions.py"),
    _core_file("SarahMemoryAssuranceGate.py"),
    _core_file("SarahMemoryAudit.py"),
    _core_file("SarahMemoryAvatar.py"),
    _core_file("SarahMemoryAvatarPanel.py"),
    _core_file("SarahMemoryBrowser.py"),
    _core_file("SarahMemoryCanvasStudio.py"),
    _core_file("SarahMemoryCleanup.py"),
    _core_file("SarahMemoryCleanupDaily.py"),
    _core_file("SarahMemoryCognitiveCompass.py"),
    _core_file("SarahMemoryCognitiveIdentityLayer.py"),
    _core_file("SarahMemoryCognitiveSelf.py"),
    _core_file("SarahMemoryCognitiveServices.py"),
    _core_file("SarahMemoryCognitiveThinker.py"),
    _core_file("SarahMemoryCompare.py"),
    _core_file("SarahMemoryCryptoGenesis.py"),
    _core_file("SarahMemoryDBCreate.py"),
    _core_file("SarahMemoryDL.py"),
    _core_file("SarahMemoryDataAuditor.py"),
    _core_file("SarahMemoryDatabase.py"),
    _core_file("SarahMemoryDesktop.py"),
    _core_file("SarahMemoryDiagnostics.py"),
    _core_file("SarahMemoryEmail.py"),
    _core_file("SarahMemoryEncryption.py"),
    _core_file("SarahMemoryEnergetics.py"),
    _core_file("SarahMemoryEvolution.py"),
    _core_file("SarahMemoryExpressOut.py"),
    _core_file("SarahMemoryFacialRecognition.py"),
    _core_file("SarahMemoryFilesystem.py"),
    _core_file("SarahMemoryGITtalk.py"),
    _core_file("SarahMemoryGUI.py"),
    _core_file("SarahMemoryGUI2.py"),
    _core_file("SarahMemoryGlobals.py"),
    _core_file("SarahMemoryHi.py"),
    _core_file("SarahMemoryInitialization.py"),
    _core_file("SarahMemoryIntegration.py"),
    _core_file("SarahMemoryLLM.py"),
    _core_file("SarahMemoryLedger.py"),
    _core_file("SarahMemoryLogicCalc.py"),
    _core_file("SarahMemoryLyricsToSong.py"),
    _core_file("SarahMemoryMSDC.py"),
    _core_file("SarahMemoryMain.py"),
    _core_file("SarahMemoryMigrations.py"),
    _core_file("SarahMemoryMusicGenerator.py"),
    _core_file("SarahMemoryNetwork.py"),
    _core_file("SarahMemoryNeuron.py"),
    _core_file("SarahMemoryOperatorCore.py"),
    _core_file("SarahMemoryOptimization.py"),
    _core_file("SarahMemoryPersonality.py"),
    _core_file("SarahMemoryPreTokenAnalyzer.py"),
    _core_file("SarahMemoryQuantumSafe.py"),
    _core_file("SarahMemoryRankingupdater.py"),
    _core_file("SarahMemoryReminder.py"),
    _core_file("SarahMemoryReply.py"),
    _core_file("SarahMemoryResearch.py"),
    _core_file("SarahMemoryRhythmCognition.py"),
    _core_file("SarahMemorySMAPI.py"),
    _core_file("SarahMemorySOBJE.py"),
    _core_file("SarahMemorySafetyPolicies.py"),
    _core_file("SarahMemorySecurityGovernor.py"),
    _core_file("SarahMemorySelfAware.py"),
    _core_file("SarahMemorySi.py"),
    _core_file("SarahMemorySoftwareResearch.py"),
    _core_file("SarahMemorySMLProtocol.py"),
    _core_file("SarahMemorySynapes.py"),
    _core_file("SarahMemorySync.py"),
    _core_file("SarahMemorySystemIndexer.py"),
    _core_file("SarahMemorySystemLearn.py"),
    _core_file("SarahMemoryTerminal.py"),
    _core_file("SarahMemoryTree.py"),
    _core_file("SarahMemoryTrustRegistry.py"),
    _core_file("SarahMemoryUISelfAware.py"),
    _core_file("SarahMemoryUIupdater.py"),
    _core_file("SarahMemoryUpdater.py"),
    _core_file("SarahMemoryVRHudRenderer.py"),
    _core_file("SarahMemoryVault.py"),
    _core_file("SarahMemoryVideoEditorCore.py"),
    _core_file("SarahMemoryVoice.py"),
    _core_file("SarahMemoryWebSYM.py"),
    _core_file("SarahNetMCP_Diagnostics.py"),
    _core_file("UnifiedAvatarController.py"),
]


def _sm_globals_helper(name: str, default=None):
    """Best-effort access to governed core helpers exposed by SarahMemoryGlobals."""
    try:
        return getattr(config, name, default)
    except Exception:
        return default


def _derive_module_name(file_path: str) -> str | None:
    """Convert a Python file path into a likely module name."""
    try:
        base = os.path.basename(file_path or "")
        if not base.endswith('.py'):
            return None
        return os.path.splitext(base)[0]
    except Exception:
        return None


def _get_core_registry_snapshot(force_refresh: bool = False) -> dict:
    """
    Best-effort governed core registry snapshot.

    Presence in BASE_DIR is NOT activation. This helper exposes the governed
    discover -> classify -> validate -> register view when SarahMemoryGlobals
    provides the registry helpers; otherwise it returns a safe fallback view.
    """
    snapshot = {"available": False, "modules": {}, "count": 0}
    try:
        refresh = _sm_globals_helper('sm_refresh_core_registry')
        get_registered = _sm_globals_helper('sm_get_registered_core_modules')
        if callable(refresh) and force_refresh:
            try:
                refresh()
            except Exception:
                pass
        if callable(get_registered):
            modules = get_registered() or {}
            if isinstance(modules, dict):
                snapshot['available'] = True
                snapshot['modules'] = modules
                snapshot['count'] = len(modules)
                return snapshot
    except Exception:
        pass

    cache = _sm_globals_helper('CORE_REGISTRY_CACHE', None)
    if isinstance(cache, dict):
        snapshot['available'] = True
        snapshot['modules'] = cache
        snapshot['count'] = len(cache)
    return snapshot


def _get_core_module_status(module_name: str) -> dict:
    """Best-effort governed status for a discovered SarahMemory core module."""
    status = {
        'module': module_name,
        'is_candidate': False,
        'registered': False,
        'approved': False,
        'capability': None,
        'contract_valid': None,
        'quarantined': False,
        'reason': None,
    }
    if not module_name:
        return status

    registry = _get_core_registry_snapshot(force_refresh=False)
    entry = None
    if registry.get('available'):
        entry = (registry.get('modules') or {}).get(module_name)
    is_candidate = module_name.startswith('SarahMemory') or module_name.startswith('app') or module_name.startswith('Unified')
    status['is_candidate'] = is_candidate

    if isinstance(entry, dict):
        status['registered'] = True
        status['approved'] = bool(entry.get('approved') or entry.get('is_approved') or entry.get('status') in ('approved', 'active', 'registered'))
        status['capability'] = entry.get('capability') or entry.get('category')
        status['contract_valid'] = entry.get('contract_valid') if 'contract_valid' in entry else entry.get('valid')
        status['quarantined'] = bool(entry.get('quarantined') or entry.get('status') == 'quarantined')
        status['reason'] = entry.get('reason') or entry.get('detail')
        return status

    approve_fn = _sm_globals_helper('sm_is_core_module_approved')
    if callable(approve_fn):
        try:
            status['approved'] = bool(approve_fn(module_name))
            status['registered'] = status['approved']
        except Exception as e:
            status['reason'] = str(e)

    class_fn = _sm_globals_helper('sm_classify_core_file')
    if callable(class_fn):
        try:
            fake_path = os.path.join(getattr(config, 'BASE_DIR', os.getcwd()), f'{module_name}.py')
            classification = class_fn(fake_path)
            if isinstance(classification, dict):
                status['capability'] = classification.get('capability') or classification.get('category')
                if 'contract_valid' in classification:
                    status['contract_valid'] = classification.get('contract_valid')
        except Exception:
            pass

    return status


def _pragma_columns(db_path: str, table_name: str) -> set[str]:
    cols: set[str] = set()
    if not db_path or not os.path.exists(db_path):
        return cols
    try:
        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        try:
            cur = conn.cursor()
            cur.execute(f"PRAGMA table_info(`{table_name}`)")
            rows = cur.fetchall()
            for row in rows or []:
                if len(row) >= 2 and row[1]:
                    cols.add(str(row[1]))
        finally:
            try:
                conn.close()
            except Exception:
                pass
    except Exception:
        return cols
    return cols


def _get_response_layer_schema_report() -> dict:
    """
    Best-effort schema report for the canonical/raw + presentation storage split.
    This tracks the SM_FULL_IO contract without writing to any DB.
    """
    report = {
        'available': False,
        'conversations_dual_layer': False,
        'response_layers_table': False,
        'response_history_dual_layer': False,
        'details': {}
    }
    try:
        datasets_dir = getattr(config, 'DATASETS_DIR', None)
        ai_path = getattr(SMDB, 'DB_PATH', None) if SMDB is not None else None
        if not ai_path and datasets_dir:
            ai_path = os.path.join(datasets_dir, 'ai_learning.db')
        sys_path = None
        if datasets_dir:
            sys_path = os.path.join(datasets_dir, 'system_logs.db')

        conv_cols = _pragma_columns(ai_path, 'conversations')
        layers_cols = _pragma_columns(ai_path, 'response_layers')
        hist_cols = _pragma_columns(sys_path, 'response_history')

        report['details']['conversations_columns'] = sorted(conv_cols)
        report['details']['response_layers_columns'] = sorted(layers_cols)
        report['details']['response_history_columns'] = sorted(hist_cols)
        report['conversations_dual_layer'] = {'canonical_answer', 'presented_answer'} <= conv_cols
        report['response_layers_table'] = {'canonical_answer', 'presented_answer'} <= layers_cols
        report['response_history_dual_layer'] = {'canonical_answer', 'presented_answer'} <= hist_cols
        report['available'] = any([conv_cols, layers_cols, hist_cols])
    except Exception as e:
        report['details']['error'] = str(e)
    return report



# ---------------------------------------------------------------------------
# RHYTHM COGNITION DIAGNOSTICS - v9.0.0
# ---------------------------------------------------------------------------
def get_rhythm_cognition_health() -> dict:
    """Best-effort health packet for the RhythmCognition core organ."""
    report = {
        "available": False,
        "module": "SarahMemoryRhythmCognition",
        "status": "missing_or_unavailable",
        "packet": {},
        "doctrine": {
            "cadence_only": True,
            "no_execution_authority": True,
            "smget_required_for_actions": True,
        },
    }
    try:
        import SarahMemoryRhythmCognition as _Rhythm  # type: ignore
        fn = getattr(_Rhythm, "get_rhythm_diagnostics", None)
        if callable(fn):
            data = fn({"caller": "SarahMemoryDiagnostics.get_rhythm_cognition_health"})
            if isinstance(data, dict):
                report.update(data)
                report["available"] = True
                report["status"] = "ok" if data.get("ok", True) else "degraded"
                return report
        fn2 = getattr(_Rhythm, "get_rhythm_cognition_packet", None)
        if callable(fn2):
            pkt = fn2({"caller": "SarahMemoryDiagnostics.get_rhythm_cognition_health"}, force_refresh=False)
            report["available"] = True
            report["status"] = "ok"
            report["packet"] = pkt if isinstance(pkt, dict) else {"value": repr(pkt)}
            return report
    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)
    return report
# ============================
# PHASE A: Identity & Device Awareness (v7.7.5–8)
# ============================
def _mask_secret(value: str) -> str:
    """
    Masks API keys or secrets safely.
    Shows first 4 and last 4 characters only.
    """
    if not value:
        return "NOT_SET"
    if len(value) <= 8:
        return "*" * len(value)
    return '*' * len(value)

def _mask_sensitive_values(text: str) -> str:
    """
    Masks API keys, tokens, and secrets while preserving formatting.
    """
    if not isinstance(text, str):
        return text

    patterns = [
        r"(sk-[A-Za-z0-9]{10,})",
        r"(ghp_[A-Za-z0-9]{10,})",
        r"(AIza[A-Za-z0-9_\-]{10,})",
        r"(Bearer\s+[A-Za-z0-9\._\-]{10,})",
        r"(SM_AGI_\d+\s*=\s*[^\n]+)",
        r"(JWT_SECRET\s*=\s*[^\n]+)",
        r"(GITHUB_TOKEN\s*=\s*[^\n]+)",
    ]

    for pattern in patterns:
        text = re.sub(pattern, lambda m: m.group(0)[:4] + "****MASKED****", text)

    return text

def _ensure_canvas_dirs():
    """Ensure Canvas Studio workspace directories exist (non-fatal)."""
    try:
        from SarahMemoryGlobals import (
            CANVAS_DIR, CANVAS_BRUSHES_DIR, CANVAS_CACHE_DIR, CANVAS_EXPORTS_DIR,
            CANVAS_LYRICS_DIR, CANVAS_MUSIC_DIR, CANVAS_PROJECTS_DIR, CANVAS_TEMPLATES_DIR,
            CANVAS_VIDEO_DIR, CANVAS_VIDEO_OUTPUTS_DIR
        )
        for _d in [
            CANVAS_DIR, CANVAS_BRUSHES_DIR, CANVAS_CACHE_DIR, CANVAS_EXPORTS_DIR,
            CANVAS_LYRICS_DIR, CANVAS_MUSIC_DIR, CANVAS_PROJECTS_DIR, CANVAS_TEMPLATES_DIR,
            CANVAS_VIDEO_DIR, CANVAS_VIDEO_OUTPUTS_DIR
        ]:
            os.makedirs(_d, exist_ok=True)
        return True
    except Exception as e:
        logging.getLogger(__name__).warning(f"[v9.0][DIAG] Canvas dirs check failed (non-critical): {e}")
        return False



def get_storage_health_summary():
    """Best-effort storage health report integrating SMART/NVMe probe tooling."""
    summary = {"smartctl": shutil.which("smartctl") if "shutil" in globals() else None, "nvme": shutil.which("nvme") if "shutil" in globals() else None, "devices": [], "status": "unknown"}
    try:
        import shutil as _shutil
        import json as _json
        if _shutil.which("lsblk"):
            res = subprocess.run(["lsblk", "-J", "-o", "NAME,KNAME,TYPE,PATH,MODEL,MOUNTPOINT"], capture_output=True, text=True, timeout=10)
            if res.returncode == 0:
                data = _json.loads(res.stdout or "{}")
                for dev in data.get("blockdevices", []) or []:
                    if dev.get("type") == "disk":
                        summary["devices"].append({"path": dev.get("path") or ("/dev/" + str(dev.get("kname") or dev.get("name") or "")), "model": dev.get("model"), "mountpoint": dev.get("mountpoint")})
        if summary["devices"]:
            summary["status"] = "detected"
    except Exception as e:
        summary["status"] = "error"
        summary["error"] = str(e)
    return summary

def get_driver_registry_health():
    """Best-effort driver registry trust summary for appdrivers-based hardware packages."""
    report = {"available": False, "drivers": {}, "counts": {"trusted": 0, "untrusted": 0}}
    try:
        drivers_root = os.path.join(getattr(config, "DATA_DIR", os.path.join(getattr(config, "BASE_DIR", os.getcwd()), "data")), "drivers")
        registry_path = os.path.join(getattr(config, "DATA_DIR", os.path.join(getattr(config, "BASE_DIR", os.getcwd()), "data")), "registry", "drivers.json")
        reg = {}
        if os.path.exists(registry_path):
            with open(registry_path, "r", encoding="utf-8") as f:
                reg = json.load(f) or {}
        if os.path.isdir(drivers_root):
            for name in sorted(os.listdir(drivers_root)):
                manifest_path = os.path.join(drivers_root, name, "manifest.json")
                if not os.path.isfile(manifest_path):
                    continue
                manifest = {}
                try:
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f) or {}
                except Exception:
                    manifest = {}
                entry = reg.get(name) if isinstance(reg, dict) else {}
                if not isinstance(entry, dict):
                    entry = {}
                trusted = bool(entry.get("trusted", False))
                report["drivers"][name] = {
                    "manufacturer": entry.get("manufacturer") or manifest.get("manufacturer") or manifest.get("vendor"),
                    "driver_signature": entry.get("driver_signature"),
                    "signature_type": entry.get("signature_type") or manifest.get("signature_type"),
                    "trust_level": entry.get("trust_level") or manifest.get("trust_level"),
                    "trusted": trusted,
                }
                report["counts"]["trusted" if trusted else "untrusted"] += 1
            report["available"] = True
    except Exception as e:
        report["error"] = str(e)
    return report

def get_db_health_summary():
    """
    Phase B: Database / Mesh health summary helper.

    Returns a lightweight summary dictionary that callers can use to
    decide whether local SQLite DBs and (optionally) the cloud MySQL
    are healthy enough for normal operation.

    NOTE:
      * This MUST remain fast and side‑effect free (no writes).
      * It is safe to call at boot time.
    """
    summary = {
        "local_sqlite_size_mb": 0.0,
        "cloud_db_size_mb": None,
        "status": "unknown",
        "local_dbs": {},
        "cloud": {},
    }

    # --- Local SQLite sizes --------------------------------------------------
    try:
        datasets_dir = getattr(config, "DATASETS_DIR", None)
        # Prefer canonical paths from SarahMemoryDatabase if available
        ai_path = getattr(SMDB, "DB_PATH", None) if SMDB is not None else None
        user_path = getattr(SMDB, "USER_DB_PATH", None) if SMDB is not None else None
        chat_path = getattr(SMDB, "CHAT_DB", None) if SMDB is not None else None

        if datasets_dir:
            if not ai_path:
                ai_path = os.path.join(datasets_dir, "ai_learning.db")
            if not user_path:
                user_path = os.path.join(datasets_dir, "user_profile.db")
            if not chat_path:
                chat_path = os.path.join(datasets_dir, "context_history.db")
            logs_path = os.path.join(datasets_dir, "system_logs.db")
        else:
            logs_path = None

        local_paths = {
            "ai_learning.db": ai_path,
            "user_profile.db": user_path,
            "context_history.db": chat_path,
            "system_logs.db": logs_path,
        }

        total_bytes = 0
        for label, p in local_paths.items():
            if not p:
                continue
            try:
                if os.path.exists(p):
                    size_b = os.path.getsize(p)
                    total_bytes += size_b
                    summary["local_dbs"][label] = {
                        "path": p,
                        "size_mb": round(size_b / (1024 * 1024), 3),
                        "exists": True,
                    }
                else:
                    summary["local_dbs"][label] = {
                        "path": p,
                        "size_mb": 0.0,
                        "exists": False,
                    }
            except Exception as e:
                summary["local_dbs"][label] = {
                    "path": p,
                    "size_mb": None,
                    "exists": False,
                    "error": str(e),
                }
        summary["local_sqlite_size_mb"] = round(total_bytes / (1024 * 1024), 3)
    except Exception as e:
        summary.setdefault("errors", []).append(f"local_db_scan: {e}")

    # --- Cloud MySQL (size / basic health) -----------------------------------
    cloud_ok = False
    try:
        if SMDB is not None:
            get_conn = getattr(SMDB, "_get_cloud_conn", None)
        else:
            get_conn = None

        if callable(get_conn):
            conn = get_conn()
        else:
            conn = None

        if conn is not None:
            try:
                cur = conn.cursor()
                # Attempt a lightweight information_schema query if available
                cloud_db_name = getattr(config, "CLOUD_DB_NAME", None)
                cloud_size_mb = None
                if cloud_db_name:
                    try:
                        cur.execute(
                            """
                            SELECT SUM(data_length + index_length) / (1024*1024) AS size_mb
                            FROM information_schema.tables
                            WHERE table_schema = %s
                            """,
                            (cloud_db_name,),
                        )
                        row = cur.fetchone()
                        if row and row[0] is not None:
                            cloud_size_mb = float(row[0])
                    except Exception:
                        cloud_size_mb = None  # information_schema may not be available

                # Fallback: count tables
                tables = []
                try:
                    cur.execute("SHOW TABLES")
                    rows = cur.fetchall()
                    tables = [r[0] for r in rows] if rows else []
                except Exception:
                    tables = []

                summary["cloud"] = {
                    "db_host": getattr(config, "CLOUD_DB_HOST", None),
                    "db_name": getattr(config, "CLOUD_DB_NAME", None),
                    "tables_count": len(tables),
                }
                if cloud_size_mb is not None:
                    summary["cloud_db_size_mb"] = round(cloud_size_mb, 3)

                cloud_ok = True
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
    except Exception as e:
        summary.setdefault("errors", []).append(f"cloud_db_scan: {e}")

    # --- Overall status ------------------------------------------------------
    if cloud_ok:
        summary["status"] = "ok"
    elif summary["local_sqlite_size_mb"] > 0:
        summary["status"] = "local_only"
    else:
        summary["status"] = "degraded"

    return summary
# =====================================
#insert all of PHASE A: ABOVE THIS LINE
# =====================================


def log_diagnostics_event(event, details):
    """
    Logs a diagnostics event to the system_logs.db database.
    """
    try:
        db_path = os.path.join(config.DATASETS_DIR, "system_logs.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS diagnostics_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            event TEXT,
            details TEXT
        )
        """)
        timestamp = datetime.now().isoformat()
        cursor.execute("INSERT INTO diagnostics_events (timestamp, event, details) VALUES (?, ?, ?)",
                       (timestamp, event, details))
        conn.commit()
        conn.close()
        logger.info("Logged diagnostics event to system_logs.db successfully.")
    except Exception as e:
        logger.error(f"Error logging diagnostics event to system_logs.db: {e}")

def append_diag_log(section: str, message: str) -> None:
    """
    Append a single-line human-readable diagnostics summary
    to LOGS_DIR/diag_report.log.
    """
    try:
        log_dir = getattr(config, "LOGS_DIR", None)
        if not log_dir:
            # Fallback: put logs under BASE_DIR/logs if LOGS_DIR is missing
            base_dir = getattr(config, "BASE_DIR", os.getcwd())
            log_dir = os.path.join(base_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "diag_report.log")
        ts = datetime.now().isoformat(timespec="seconds")
        line = f"[{ts}] [{section}] {message}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)
        logger.info(f"Diagnostics summary appended to {log_path}")
    except Exception as e:
        logger.error(f"Error writing diagnostics log file: {e}")



# ---------------------------------------------------------------------------
# Energetics preflight bridge (v9.0.0 survival/metabolic organ)
# ---------------------------------------------------------------------------
def _energetics_phase_preflight(phase: str, requested_power_mode: str = "ACTIVE", *, active_task: dict | None = None) -> dict:
    """Ask SarahMemoryEnergetics whether a diagnostics phase may run.

    Diagnostics remains mostly observational, but full/network/sync/hardware phases can wake
    devices, consume bandwidth, poll sensors, and write logs. Scheduled phases
    are proposals, not commands. The hazardous-energy constitution is checked
    before Energetics is trusted; missing/failed Energetics is not allowed to
    fail-open for high-risk diagnostics.
    """
    phase_key = str(phase or "diagnostics").strip().lower()
    context = {"phase": phase_key, "active_task": active_task or {}, "source": "SarahMemoryDiagnostics"}

    # Constitution-first gate. Full/hardware/network/sync diagnostics are hazardous-energy-sensitive because
    # they may wake devices, poll buses, write logs, or touch network state. Lightweight self_check is allowed
    # to proceed in reduced mode so the operator can see why the system is locked down.
    try:
        if phase_key not in {"self_check", "lightweight", "lightweight_self_check"}:
            blocker_fn = getattr(config, "sm_hazardous_energy_blocks_action", None)
            status_fn = getattr(config, "sm_hazardous_energy_status", None)
            if callable(blocker_fn) and blocker_fn("diagnostics_full", context):
                status = status_fn(context) if callable(status_fn) else {}
                return {
                    "ok": False,
                    "decision": "DEFER",
                    "reason": "Hazardous-energy constitution restricts diagnostics to lightweight/read-only mode until Energetics preflight clears.",
                    "allowed_power_mode": "LOW_POWER",
                    "diagnostics_mode": "LIGHTWEIGHT_ONLY",
                    "constitution": status,
                    "source": "SarahMemoryDiagnostics._energetics_phase_preflight",
                }
    except Exception as exc:
        return {
            "ok": False,
            "decision": "DEFER",
            "reason": f"Diagnostics hazardous-energy constitution check failed closed: {exc}",
            "allowed_power_mode": "LOW_POWER",
            "diagnostics_mode": "LIGHTWEIGHT_ONLY",
            "source": "SarahMemoryDiagnostics._energetics_phase_preflight",
        }

    # Lightweight self-check is allowed as a read-only witness during lockout. It must not escalate into
    # hardware/network/sync/full diagnostics, but it can report that the constitution is locked down.
    if phase_key in {"self_check", "lightweight", "lightweight_self_check"}:
        try:
            status_fn = getattr(config, "sm_hazardous_energy_status", None)
            status = status_fn(context) if callable(status_fn) else {}
            if isinstance(status, dict) and bool(status.get("lockout_active", True)):
                return {
                    "ok": True,
                    "decision": "REDUCE_MODE",
                    "reason": "Hazardous-energy constitution permits lightweight/read-only self-check only.",
                    "allowed_power_mode": "LOW_POWER",
                    "diagnostics_mode": "LIGHTWEIGHT_ONLY",
                    "constitution": status,
                    "source": "SarahMemoryDiagnostics._energetics_phase_preflight",
                }
        except Exception:
            pass

    try:
        import SarahMemoryEnergetics as _Energetics  # type: ignore
        fn = getattr(_Energetics, "preflight_diagnostics_phase", None)
        if callable(fn):
            return fn(phase=phase, requested_power_mode=requested_power_mode, active_task=active_task or {}, context=context)
    except Exception as exc:
        return {
            "ok": False,
            "decision": "DEFER",
            "reason": f"Energetics diagnostics bridge failed closed: {exc}",
            "allowed_power_mode": "LOW_POWER",
            "diagnostics_mode": "LIGHTWEIGHT_ONLY",
            "source": "SarahMemoryDiagnostics._energetics_phase_preflight",
        }
    return {
        "ok": False,
        "decision": "DEFER",
        "reason": "Energetics diagnostics bridge unavailable; hazardous-energy policy fails closed for non-lightweight diagnostics.",
        "allowed_power_mode": "LOW_POWER",
        "diagnostics_mode": "LIGHTWEIGHT_ONLY",
        "source": "SarahMemoryDiagnostics._energetics_phase_preflight",
    }


def _energetics_deferred_report(phase: str, verdict: dict) -> dict:
    return {
        "ok": False,
        "deferred": True,
        "phase": phase,
        "reason": str(verdict.get("reason") or "energetics_deferred"),
        "energetics": verdict,
        "checks": [{
            "component": "energetics",
            "kind": phase,
            "status": "DEFER",
            "detail": str(verdict.get("reason") or verdict.get("decision") or "deferred"),
        }],
    }

def run_self_check():
    """
    Perform system diagnostics to validate dependencies, configurations, and external connectivity.
    ENHANCED (v6.4): Now checks Python version, required packages, environment variables, and simulates connectivity.
    NEW: Generates a JSON summary diagnostic report.
    """
    _energy_verdict = _energetics_phase_preflight("self_check", "ACTIVE")
    if str(_energy_verdict.get("decision") or "ALLOW").upper() in {"DENY", "DEFER"}:
        return _energetics_deferred_report("self_check", _energy_verdict)
    logger.info("Running system diagnostics...")
    log_diagnostics_event("Self Check Start", "Beginning system diagnostics.")
    diagnostics_report = {}

    missing_files = []
    core_presence = {}
    governed_core = {}
    governance_summary = {"approved": 0, "registered": 0, "quarantined": 0, "unapproved": 0}
    for file_path in REQUIRED_FILES:
        file_name = os.path.basename(file_path)
        module_name = _derive_module_name(file_path)
        exists = os.path.exists(file_path)
        core_presence[file_name] = exists
        if not exists:
            warning_msg = f"Missing required file: {file_path}"
            logger.warning(warning_msg)
            log_diagnostics_event("Missing File", warning_msg)
            missing_files.append(file_path)
        else:
            info_msg = f"Verified file presence: {file_name}"
            logger.info(info_msg)
            log_diagnostics_event("Verified File", info_msg)

        if module_name:
            st = _get_core_module_status(module_name)
            governed_core[module_name] = st
            if st.get('quarantined'):
                governance_summary['quarantined'] += 1
            elif st.get('approved'):
                governance_summary['approved'] += 1
            elif st.get('registered'):
                governance_summary['registered'] += 1
            elif st.get('is_candidate'):
                governance_summary['unapproved'] += 1

    diagnostics_report["missing_files"] = missing_files
    diagnostics_report["core_presence"] = core_presence
    diagnostics_report["governed_core"] = governed_core
    diagnostics_report["governance_summary"] = governance_summary
    diagnostics_report["response_memory_schema"] = _get_response_layer_schema_report()
    diagnostics_report["storage_health"] = get_storage_health_summary()
    diagnostics_report["driver_registry_health"] = get_driver_registry_health()

    # Check Python version
    py_version = platform.python_version()
    diagnostics_report["python_version"] = py_version
    logger.info(f"Python version: {py_version}")
    log_diagnostics_event("Python Version", f"Python version: {py_version}")

    
    # -----------------------------
    # Check required environment variables (SECURE)
    # -----------------------------
    raw_openai = os.getenv("OPENAI_API_KEY")
    raw_azure = os.getenv("AZURE_OPENAI_KEY")

    diagnostics_report["environment_variables"] = {
        "OPENAI_API_KEY": _mask_secret(raw_openai),
        "AZURE_OPENAI_KEY": _mask_secret(raw_azure)
    }

    for var_name, raw_value in {
        "OPENAI_API_KEY": raw_openai,
        "AZURE_OPENAI_KEY": raw_azure
    }.items():
        if not raw_value:
            logger.warning(f"{var_name} not set in environment.")
            log_diagnostics_event("Env Var Warning", f"{var_name} not set.")
        else:
            logger.info(f"{var_name} is set.")
            log_diagnostics_event("Env Var Check", f"{var_name} is set.")

    # Check connectivity to external services (e.g., SarahMemory API)
    try:
        import requests
        api_url = getattr(config, "DEFAULT_API_URL", "https://api.sarahmemory.com/api/health")
        logger.info(f"Checking connectivity to {api_url}...")
        response = requests.get(api_url, timeout=5)
        if response.status_code == 200:
            diagnostics_report["api_connectivity"] = "Online"
            logger.info("API connectivity: Online")
            log_diagnostics_event("API Connectivity", "Successfully connected to SarahMemory API.")
        else:
            diagnostics_report["api_connectivity"] = f"Unstable (Status: {response.status_code})"
            logger.warning(f"API connectivity: Unstable (Status: {response.status_code})")
            log_diagnostics_event("API Connectivity", f"Unstable (Status: {response.status_code})")
    except Exception as e:
        diagnostics_report["api_connectivity"] = f"Offline ({e})"
        logger.warning(f"API connectivity: Offline ({e})")
        log_diagnostics_event("API Connectivity", f"Offline ({e})")

    # Check network connectivity (basic ping)
    try:
        if platform.system().lower() == "windows":
            ping_cmd = ["ping", "-n", "1", "8.8.8.8"]
        else:
            ping_cmd = ["ping", "-c", "1", "8.8.8.8"]
        subprocess.run(ping_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        diagnostics_report["network_status"] = "Online"
        logger.info("Network connectivity: Online")
        log_diagnostics_event("Network Check", "Network connectivity verified.")
    except Exception:
        diagnostics_report["network_status"] = "Offline"
        logger.warning("Network connectivity: Offline")
        log_diagnostics_event("Network Check", "Network connectivity failed.")

    # NEW: Check system resource summary
    diagnostics_report["system"] = {
        "platform": platform.system(),
        "release": platform.release(),
        "processor": platform.processor()
    }
    logger.info(f"System info: {diagnostics_report['system']}")
    log_diagnostics_event("System Info", json.dumps(diagnostics_report["system"]))

    logger.info("Diagnostics complete.")
    log_diagnostics_event("Self Check Complete", "System diagnostics finished.")
    # NEW: Output JSON diagnostic report
    report_json = json.dumps(diagnostics_report, indent=2)
    logger.debug("Diagnostic Report:\n%s", report_json)
    return diagnostics_report

# NEW: Asynchronous wrapper to run diagnostics in background
def run_diagnostics_async():
    """
    Run the self-check diagnostics in a background thread.
    NEW: Uses run_async for non-blocking execution.
    """
    from SarahMemoryGlobals import run_async
    run_async(run_self_check)

def run_personality_core_diagnostics():
    """
    Validate all Core-Brain modules: Personality, Adaptive Memory, Emotion, DL, and Intent.
    ENHANCED (v6.4): Adds simulated deep learning module checks and detailed health metrics.
    ENHANCED (v7.1.1): Prevents Dataset bloating upon system startup.
    """
    logger.info("=== Running Personality Core-Brain Diagnostics ===")
    log_diagnostics_event("Personality Diagnostics Start", "Starting diagnostics for Core-Brain modules.")

    # Skip personality diagnostics in SAFE_MODE to avoid heavy DB checks and DL calls
    try:
        from SarahMemoryGlobals import SAFE_MODE  # noqa: F401
        if SAFE_MODE:
            logger.info("SAFE_MODE active; skipping Personality Core-Brain Diagnostics.")
            log_diagnostics_event("Personality Diagnostics Skipped", "SAFE_MODE active.")
            return
    except Exception:
        pass

    # Personality module check
    try:
        from SarahMemoryPersonality import integrate_with_personality
        db_path = os.path.join(config.DATASETS_DIR, "personality1.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM responses
            WHERE intent = ?
        """, ("greeting",))
        exists = cursor.fetchone()[0]
        if exists == 0:
            result = integrate_with_personality("Hello there!")
            assert isinstance(result, str)
            msg = "Personality module responded: OK"
            logger.info("✅ " + msg)
            log_diagnostics_event("Personality Module", msg)
        else:
            logger.info("🟡 Personality test already exists in memory. Skipping reinsert.")
        conn.close()
    except Exception as e:
        error_msg = f"Personality module failed: {e}"
        logger.error("❌ " + error_msg)
        log_diagnostics_event("Personality Module Error", error_msg)

    # Adaptive memory module check
    try:
        from SarahMemoryAdaptive import update_personality
        db_path = os.path.join(config.DATASETS_DIR, "personality1.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM interactions
            WHERE intent = ?
        """, ("test_adaptive",))
        exists = cursor.fetchone()[0]
        if exists == 0:
            metrics = update_personality("I love working with you", "Thanks, I appreciate that!")
            assert isinstance(metrics, dict) and "engagement" in metrics
            msg = "Adaptive memory module responded: OK"
            logger.info("✅ " + msg)
            log_diagnostics_event("Adaptive Memory Module", msg)
        else:
            logger.info("🟡 Adaptive personality test already exists in memory. Skipping reinsert.")
        conn.close()
    except Exception as e:
        error_msg = f"Adaptive memory module failed: {e}"
        logger.error("❌ " + error_msg)
        log_diagnostics_event("Adaptive Memory Module Error", error_msg)

    # Deep Learning evaluator check (optional, lightweight)
    try:
        from SarahMemoryDL import evaluate_conversation_patterns
        db_path = os.path.join(config.DATASETS_DIR, "functions.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM dl_cache
            WHERE pattern_type = ?
        """, ("diagnostic",))
        exists = cursor.fetchone()[0]
        if exists == 0:
            patterns = evaluate_conversation_patterns()
            assert isinstance(patterns, dict)
            msg = "Deep learning analyzer responded: OK"
            logger.info("✅ " + msg)
            log_diagnostics_event("Deep Learning Analyzer", msg)
        else:
            logger.info("🟡 DL diagnostics pattern already recorded. Skipping.")
        conn.close()
    except Exception as e:
        error_msg = f"Deep learning analyzer module failed: {e}"
        logger.error("❌ " + error_msg)
        log_diagnostics_event("Deep Learning Analyzer Error", error_msg)

    # Intent classifier check
    try:
        from SarahMemoryAdvCU import classify_intent
        sample_intent = classify_intent("Hello, how are you?")
        msg = f"Intent classifier responded with: {sample_intent}"
        logger.info("✅ " + msg)
        log_diagnostics_event("Intent Classifier", msg)
    except Exception as e:
        error_msg = f"Intent classifier module failed: {e}"
        logger.error("❌ " + error_msg)
        log_diagnostics_event("Intent Classifier Error", error_msg)

    logger.info("=== Personality Core-Brain Diagnostics Complete ===")
    log_diagnostics_event("Personality Diagnostics Complete", "Core-Brain diagnostics finished.")

def run_webui_bridge_diagnostics(app_path=None, js_path=None):
    """
    SuperTask (v7.7.5): Web UI bridge diagnostics for app.py + app.js.

    This is a static, non-destructive checker that:
      * Verifies that app.py and app.js exist in expected locations under BASE_DIR.
      * Inspects app.py for Flask routes /api/health and /api/chat.
      * Inspects app.js for SM_pollHealth() and SM_getApi('/chat') usage.

    It is designed to be:
      * Runnable from console:
            python SarahMemoryDiagnostics.py webui
      * Callable from other Python modules:
            from SarahMemoryDiagnostics import run_webui_bridge_diagnostics
            report = run_webui_bridge_diagnostics()

    It never runs automatically at normal SarahMemory boot; it is only triggered
    when explicitly called.
    """
    report = {"ok": False, "checks": []}

    def _add_check(file_name, target, kind, line, passed, detail):
        status = "PASS" if passed else "FAIL"
        entry = {
            "file": file_name,
            "target": target,
            "kind": kind,
            "line": int(line) if isinstance(line, int) else None,
            "status": status,
            "detail": detail,
        }
        report["checks"].append(entry)
        try:
            msg = f"{file_name} :: {target} ({kind}) @ line {entry['line'] or '?'} => {status} — {detail}"
            log_diagnostics_event("WebUI SuperTask", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    def _first_existing(paths):
        for p in paths:
            if p and os.path.exists(p):
                return p
        return None

    base_dir = getattr(config, "BASE_DIR", os.getcwd())

    # -------------------------------------------------------------------------
    # app.py checks
    # -------------------------------------------------------------------------
    if app_path is None:
        candidate_app_paths = [
            os.path.join(base_dir, "app.py"),
            os.path.join(base_dir, "server", "app.py"),
            os.path.join(base_dir, "api", "server", "app.py"),
            os.path.join(base_dir, "api", "app.py"),
        ]
        app_path = _first_existing(candidate_app_paths)

    if not app_path or not os.path.exists(app_path):
        _add_check("app.py", "file", "presence", None, False,
                   f"app.py not found under BASE_DIR={base_dir}")
    else:
        _add_check(os.path.basename(app_path), "file", "presence", 1, True,
                   f"Found app.py at {app_path}")

        try:
            with open(app_path, "r", encoding="utf-8") as f:
                app_src = f.read()
        except Exception as e:
            _add_check(os.path.basename(app_path), "file", "read", None, False,
                       f"Could not read app.py: {e}")
            app_src = ""

        if app_src:
            import re as _re

            def _idx_to_line(txt, idx):
                return txt.count("\n", 0, idx) + 1

            # Detect Blueprint url_prefix="/api"
            blueprint_prefix_detected = False
            if _re.search(r"url_prefix\s*=\s*['\"]\/api['\"]", app_src):
                blueprint_prefix_detected = True

            for route in ("/api/health", "/api/chat"):

                found = False
                detected_line = None

                # -------------------------------------------------------------
                # 1) Direct decorator: @app.route("/api/health")
                # -------------------------------------------------------------
                decorator_pattern = (
                    r"@[\w_]+\s*\.\s*route\s*\(\s*"
                    r"['\"]" + _re.escape(route) + r"['\"]"
                )

                m = _re.search(decorator_pattern, app_src, _re.MULTILINE | _re.DOTALL)
                if m:
                    found = True
                    detected_line = _idx_to_line(app_src, m.start())

                # -------------------------------------------------------------
                # 2) add_url_rule("/api/health")
                # -------------------------------------------------------------
                if not found:
                    add_rule_pattern = (
                        r"\.add_url_rule\s*\(\s*"
                        r"['\"]" + _re.escape(route) + r"['\"]"
                    )
                    m2 = _re.search(add_rule_pattern, app_src, _re.MULTILINE)
                    if m2:
                        found = True
                        detected_line = _idx_to_line(app_src, m2.start())

                # -------------------------------------------------------------
                # 3) Blueprint split route:
                #     url_prefix="/api"
                #     @bp.route("/health")
                # -------------------------------------------------------------
                if not found and blueprint_prefix_detected and route.startswith("/api/"):
                    short_route = route.replace("/api", "", 1)
                    blueprint_pattern = (
                        r"@[\w_]+\s*\.\s*route\s*\(\s*"
                        r"['\"]" + _re.escape(short_route) + r"['\"]"
                    )
                    m3 = _re.search(blueprint_pattern, app_src, _re.MULTILINE | _re.DOTALL)
                    if m3:
                        found = True
                        detected_line = _idx_to_line(app_src, m3.start())

                # -------------------------------------------------------------
                # 4) Fallback: literal string presence anywhere
                # -------------------------------------------------------------
                if not found and route in app_src:
                    found = True
                    detected_line = None

                # -------------------------------------------------------------
                # Final reporting
                # -------------------------------------------------------------
                if found:
                    _add_check(
                        os.path.basename(app_path),
                        route,
                        "route",
                        detected_line,
                        True,
                        f"Route {route} detected via structured analysis.",
                    )
                else:
                    _add_check(
                        os.path.basename(app_path),
                        route,
                        "route",
                        None,
                        False,
                        f"Route {route} not detected in app.py.",
                    )
    if js_path is None:
        candidate_js_paths = [
            os.path.join(base_dir, "data", "ui", "app.js"),
            os.path.join(base_dir, "api", "data", "ui", "app.js"),
            os.path.join(base_dir, "server", "static", "app.js"),
            os.path.join(base_dir, "app.js"),
        ]
        js_path = _first_existing(candidate_js_paths)

    if not js_path or not os.path.exists(js_path):
        _add_check("app.js", "file", "presence", None, False,
                   f"app.js not found under BASE_DIR={base_dir}")
    else:
        _add_check(os.path.basename(js_path), "file", "presence", 1, True,
                   f"Found app.js at {js_path}")
        try:
            with open(js_path, "r", encoding="utf-8") as f:
                js_src = f.read()
        except Exception as e:
            _add_check(os.path.basename(js_path), "file", "read", None, False,
                       f"Could not read app.js: {e}")
            js_src = ""

        if js_src:
            def _idx_to_line_js(txt, idx):
                return txt.count("\n", 0, idx) + 1

            import re as _re

            # SM_pollHealth
            m_ph = _re.search(r"function\s+SM_pollHealth\s*\(", js_src)
            if m_ph:
                line = _idx_to_line_js(js_src, m_ph.start())
                _add_check(os.path.basename(js_path), "SM_pollHealth", "function",
                           line, True, "SM_pollHealth() helper is defined.")
            else:
                _add_check(os.path.basename(js_path), "SM_pollHealth", "function",
                           None, False, "SM_pollHealth() helper not found.")

            # Chat bridge detection (robust)
            m_chat = _re.search(
                r"SM_getApi\(\s*['\"]\/chat['\"]\s*\)",
                js_src
            )
            if m_chat:
                line = _idx_to_line_js(js_src, m_chat.start())
                _add_check(os.path.basename(js_path), "/chat", "bridge",
                           line, True,
                           "Chat submit uses SM_getApi('/chat') for API base resolution.")
            else:
                _add_check(os.path.basename(js_path), "/chat", "bridge",
                           None, False,
                           "SM_getApi('/chat') not found; chat bridge wiring may be incorrect.")

    report["ok"] = bool(report["checks"]) and all(
        c.get("status") == "PASS" for c in report["checks"]
    )

    return report

def _print_webui_bridge_report(report):
    """
    Pretty-print the Web UI bridge diagnostics report as a compact PASS/FAIL table.
    """
    checks = report.get("checks") or []
    if not checks:
        print("No checks were run.")
        return

    # Determine column widths
    file_w = max(len("FILE"), max(len(c["file"]) for c in checks))
    target_w = max(len("TARGET"), max(len(str(c["target"])) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    line_w = max(len("LINE"), 4)
    status_w = max(len("STATUS"), 4)

    header = f"{'FILE'.ljust(file_w)}  {'TARGET'.ljust(target_w)}  {'KIND'.ljust(kind_w)}  {'LINE'.ljust(line_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for c in checks:
        line_s = str(c["line"]) if c["line"] is not None else "-"
        row = (
            f"{c['file'].ljust(file_w)}  "
            f"{str(c['target']).ljust(target_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{line_s.ljust(line_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# [PATCH v7.7.5 Phase 2] WebUI HTTPS / CORS / Network diagnostics
def run_webui_network_diagnostics(ui_url=None, api_base=None):
    """
    SuperTask Phase 2 (v7.7.5): Web UI network, HTTPS, and CORS diagnostics.

    This is a non-destructive external connectivity checker that:
      * Verifies the public UI (e.g., https://ai.sarahmemory.com) is reachable and using HTTPS.
      * Verifies the public API health endpoint is reachable and using HTTPS.
      * Performs a CORS preflight OPTIONS request against /api/chat using the UI as Origin.

    It is designed to be:
      * Runnable from console:
            python SarahMemoryDiagnostics.py webui2
      * Callable from other Python modules:
            from SarahMemoryDiagnostics import run_webui_network_diagnostics
            report = run_webui_network_diagnostics()

    It never runs automatically at normal SarahMemory boot; it is only triggered
    when explicitly called.
    """
    report = {"ok": False, "checks": []}

    def _add(component, target, kind, passed, detail):
        status = "PASS" if passed else "FAIL"
        entry = {
            "component": component,
            "target": target,
            "kind": kind,
            "status": status,
            "detail": detail,
        }
        report["checks"].append(entry)
        try:
            msg = f"{component} :: {target} ({kind}) => {status} — {detail}"
            log_diagnostics_event("WebUI SuperTask Phase 2", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            # Logging should never break diagnostics
            pass

    # Ensure requests is available
    try:
        import requests  # type: ignore
        from urllib.parse import urlparse, urlunparse
    except Exception as e:
        _add("network", "requests", "import", False, f"'requests' not available: {e}")
        report["ok"] = False
        return report

    # Determine public UI URL
    ui_origin = (
        ui_url
        or getattr(config, "PUBLIC_UI_URL", None)
        or getattr(config, "UI_BASE_URL", None)
        or "https://ai.sarahmemory.com"
    )

    # Determine API base and health/chat endpoints
    api_hint = (
        api_base
        or getattr(config, "PUBLIC_API_BASE", None)
        or getattr(config, "PUBLIC_API_URL", None)
        or getattr(config, "DEFAULT_API_URL", None)
        or "https://api.sarahmemory.com/api/health"
    )

    parsed = urlparse(api_hint)
    path = parsed.path or ""

    # Derive API health and chat URLs in a robust way
    if path.endswith("/api/health"):
        api_health = urlunparse(parsed._replace(query="", fragment=""))
        api_base_derived = urlunparse(parsed._replace(path="/", query="", fragment="")).rstrip("/")
        api_chat = api_health.rsplit("/health", 1)[0] + "chat"
    elif path.endswith("/api") or path.endswith("/api/"):
        api_base_derived = urlunparse(parsed._replace(query="", fragment="")).rstrip("/")
        api_health = api_base_derived.rstrip("/") + "/health"
        api_chat = api_base_derived.rstrip("/") + "/chat"
    else:
        api_base_derived = urlunparse(parsed._replace(query="", fragment="")).rstrip("/")
        api_health = api_base_derived.rstrip("/") + "/api/health"
        api_chat = api_base_derived.rstrip("/") + "/api/chat"

    # -------------------------------------------------------------------------
    # UI reachability + HTTPS scheme + SSL
    # -------------------------------------------------------------------------
    try:
        r = requests.get(ui_origin, timeout=8)
        _add("ui", ui_origin, "reachability", r.ok, f"HTTP {r.status_code}")
    except requests.exceptions.SSLError as e:
        _add("ui", ui_origin, "ssl", False, f"SSL error when connecting to UI: {e}")
    except Exception as e:
        _add("ui", ui_origin, "reachability", False, f"UI not reachable: {e}")
    else:
        if ui_origin.lower().startswith("https://"):
            _add("ui", ui_origin, "scheme", True, "UI is using HTTPS.")
        else:
            _add(
                "ui",
                ui_origin,
                "scheme",
                False,
                "UI is not using HTTPS; some browsers may block or warn about mixed content.",
            )

    # -------------------------------------------------------------------------
    # API health reachability + HTTPS scheme + SSL
    # -------------------------------------------------------------------------
    try:
        r = requests.get(api_health, timeout=8)
        _add("api", api_health, "health", r.ok, f"HTTP {r.status_code}")
    except requests.exceptions.SSLError as e:
        _add("api", api_health, "ssl", False, f"SSL error when connecting to API: {e}")
    except Exception as e:
        _add("api", api_health, "health", False, f"API health not reachable: {e}")
    else:
        if api_health.lower().startswith("https://"):
            _add("api", api_health, "scheme", True, "API health endpoint is using HTTPS.")
        else:
            _add(
                "api",
                api_health,
                "scheme",
                False,
                "API health endpoint is not using HTTPS; modern browsers may block cross-origin calls.",
            )

    # -------------------------------------------------------------------------
    # CORS preflight for /api/chat using the UI as Origin
    # -------------------------------------------------------------------------
    cors_headers = {
        "Origin": ui_origin.rstrip("/"),
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    }
    try:
        r = requests.options(api_chat, headers=cors_headers, timeout=8)
        ok_status = 200 <= r.status_code < 400
        _add("api", api_chat, "cors_preflight", ok_status, f"OPTIONS HTTP {r.status_code}")
        acao = r.headers.get("Access-Control-Allow-Origin", "")
        acam = r.headers.get("Access-Control-Allow-Methods", "")
        if acao in ("*", ui_origin.rstrip("/")):
            _add("api", api_chat, "cors_origin", True, f"Access-Control-Allow-Origin={acao!r}")
        else:
            _add(
                "api",
                api_chat,
                "cors_origin",
                False,
                f"Access-Control-Allow-Origin={acao!r} (expected '*' or {ui_origin!r})",
            )
        if "POST" in acam.upper():
            _add("api", api_chat, "cors_methods", True, f"Access-Control-Allow-Methods={acam!r}")
        else:
            _add(
                "api",
                api_chat,
                "cors_methods",
                False,
                f"Access-Control-Allow-Methods={acam!r} (POST not listed)",
            )
    except requests.exceptions.SSLError as e:
        _add("api", api_chat, "cors_ssl", False, f"SSL error during CORS preflight: {e}")
    except Exception as e:
        _add("api", api_chat, "cors_preflight", False, f"CORS preflight failed: {e}")

    # Overall status: only consider non-import checks
    checks = report["checks"]
    if checks:
        report["ok"] = all(c["status"] == "PASS" for c in checks if c["kind"] not in ("import",))
    else:
        report["ok"] = False

    return report


def _print_webui_network_report(report):
    """
    Pretty-print the Web UI network diagnostics report as a compact PASS/FAIL table.
    """
    checks = report.get("checks") or []
    if not checks:
        print("No network checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    target_w = max(len("TARGET"), max(len(str(c["target"])) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'TARGET'.ljust(target_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['target']).ljust(target_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


class DatabaseDiagnosticsSuperTask:
    """
    SuperTask Phase 3 (v7.7.5): Database connectivity + health diagnostics.

    This is a non-destructive checker that:

      * Verifies local SQLite databases exist and are readable in read-only mode.
        - ai_learning.db
        - user_profile.db
        - system_logs.db

      * Verifies the configured cloud MySQL (CLOUD_DB_*) can be connected to and
        that it has tables and (optionally) data rows.

    It is designed to be:

      * Runnable from console:

            python SarahMemoryDiagnostics.py database

      * Callable from other Python modules:

            from SarahMemoryDiagnostics import DatabaseDiagnosticsSuperTask
            report = DatabaseDiagnosticsSuperTask().run()

    It NEVER writes or inserts anything, and is only triggered when explicitly
    requested (it does not run during normal SarahMemory boot).
    """

    def __init__(self):
        self.report = {"ok": False, "checks": []}

    def _add(self, backend, target, kind, passed, detail):
        status = "PASS" if passed else "FAIL"
        entry = {
            "backend": backend,
            "target": target,
            "kind": kind,
            "status": status,
            "detail": detail,
        }
        self.report["checks"].append(entry)
        try:
            msg = f"{backend} :: {target} ({kind}) => {status} — {detail}"
            log_diagnostics_event("Database SuperTask", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            # Logging must never break diagnostics
            pass

    # --- Local SQLite checks -------------------------------------------------

    def _check_sqlite_db(self, label, path):
        """
        Read-only check for a local SQLite DB:
          * file presence
          * readable in mode=ro
          * has at least one table
          * (optional) first table has >=0 rows (verifies SELECT works)
        """
        target = path or "<unknown>"
        if not path or not os.path.exists(path):
            self._add(label, target, "file", False, "Database file not found.")
            return

        # Try read-only connection via URI to avoid accidental writes
        uri = f"file:{path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
            self._add(label, target, "connect", True, "Opened SQLite DB in read-only mode.")
        except Exception as e:
            self._add(label, target, "connect", False, f"Failed to open SQLite DB (read-only): {e}")
            return

        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 1")
            row = cursor.fetchone()
            if not row:
                self._add(label, target, "tables", False, "No tables found in sqlite_master.")
                return
            table_name = row[0]
            self._add(label, target, "tables", True, f"Found at least one table: '{table_name}'.")

            # Light-weight row-count check for that table (read-only)
            try:
                cursor.execute(f"SELECT COUNT(*) FROM `{table_name}`")
                count = cursor.fetchone()[0]
                if count > 0:
                    self._add(
                        label,
                        target,
                        "data",
                        True,
                        f"Table '{table_name}' has {count} rows (data exists).",
                    )
                else:
                    self._add(
                        label,
                        target,
                        "data",
                        False,
                        f"Table '{table_name}' has 0 rows; DB appears empty.",
                    )
            except Exception as e:
                self._add(
                    label,
                    target,
                    "data",
                    False,
                    f"Row-count check on table '{table_name}' failed (SELECT only): {e}",
                )
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _check_response_memory_schema(self, ai_path, system_logs_path):
        """Check canonical/raw vs presentation storage schema expected by SM_FULL_IO."""
        conv_cols = _pragma_columns(ai_path, 'conversations')
        if conv_cols:
            dual = {'canonical_answer', 'presented_answer'} <= conv_cols
            self._add('sqlite-ai_learning', ai_path or '<unknown>', 'response_layers_conversations', dual,
                      'conversations has canonical_answer + presented_answer.' if dual
                      else f"conversations columns missing dual-layer fields: {sorted(conv_cols)}")
        else:
            self._add('sqlite-ai_learning', ai_path or '<unknown>', 'response_layers_conversations', False,
                      'conversations table not found or unreadable.')

        layers_cols = _pragma_columns(ai_path, 'response_layers')
        if layers_cols:
            dual_layers = {'canonical_answer', 'presented_answer'} <= layers_cols
            self._add('sqlite-ai_learning', ai_path or '<unknown>', 'response_layers_table', dual_layers,
                      'response_layers table present with canonical/presented split.' if dual_layers
                      else f"response_layers table incomplete: {sorted(layers_cols)}")
        else:
            self._add('sqlite-ai_learning', ai_path or '<unknown>', 'response_layers_table', False,
                      'response_layers table not found.')

        hist_cols = _pragma_columns(system_logs_path, 'response_history')
        if hist_cols:
            dual_hist = {'canonical_answer', 'presented_answer'} <= hist_cols
            self._add('sqlite-system_logs', system_logs_path or '<unknown>', 'response_history_layers', dual_hist,
                      'response_history records canonical/presented answers.' if dual_hist
                      else f"response_history missing dual-layer columns: {sorted(hist_cols)}")
        else:
            self._add('sqlite-system_logs', system_logs_path or '<unknown>', 'response_history_layers', False,
                      'response_history table not found or unreadable.')

    # --- Cloud MySQL (PythonAnywhere / GoogieHost) ---------------------------

    def _determine_cloud_env_label(self):
        """Helper: determine cloud environment label based on host/name."""
        host = getattr(config, "CLOUD_DB_HOST", None)
        name = getattr(config, "CLOUD_DB_NAME", None)
        label_env = "cloud-mysql"
        host_l = (host or "").lower()
        name_l = (name or "").lower()
        if "pythonanywhere" in host_l:
            label_env = "pythonanywhere-mysql"
        elif "googiehost" in host_l or "softdevc" in name_l:
            label_env = "googiehost-mysql"
        return label_env, host, name

    def _check_cloud_tables_and_data(self, cursor, target):
        """Helper: check SHOW TABLES and COUNT(*) on first table."""
        try:
            cursor.execute("SHOW TABLES")
            rows = cursor.fetchall()
            tables = [r[0] for r in rows] if rows else []
            if not tables:
                self._add("cloud-mysql", target, "tables", False,
                          "SHOW TABLES returned 0 tables; schema may not be initialized.")
                return
            preview = ", ".join(str(t) for t in tables[:3])
            self._add("cloud-mysql", target, "tables", True,
                      f"{len(tables)} tables present (e.g., {preview}).")
            self._check_first_table_data(cursor, target, tables[0])
        except Exception as e:
            self._add("cloud-mysql", target, "tables", False, f"SHOW TABLES failed: {e}")

    def _check_first_table_data(self, cursor, target, first_table):
        """Helper: COUNT(*) on first table."""
        try:
            cursor.execute(f"SELECT COUNT(*) FROM `{first_table}`")
            count = cursor.fetchone()[0]
            if count > 0:
                self._add("cloud-mysql", target, "data", True,
                          f"Table '{first_table}' has {count} rows (data present).")
            else:
                self._add("cloud-mysql", target, "data", False,
                          f"Table '{first_table}' has 0 rows; data may not be written yet.")
        except Exception as e:
            self._add("cloud-mysql", target, "data", False,
                      f"Row-count check on '{first_table}' failed (SELECT only): {e}")

    def _check_cloud_mysql(self):
        """
        Check the configured cloud MySQL database (CLOUD_DB_* in SarahMemoryGlobals).

        This uses the existing SarahMemoryDatabase._get_cloud_conn() helper if available,
        so we don't duplicate connection logic.

        It reports PASS/FAIL for:
          * connection
          * tables presence
          * data presence in at least one table (COUNT(*) only)
        """
        if SMDB is None:
            self._add("cloud-mysql", "CLOUD_DB_*", "import", False,
                      "SarahMemoryDatabase module is not available; cannot test cloud DB.")
            return

        label_env, host, name = self._determine_cloud_env_label()
        target = f"{label_env}@{host or 'unknown_host'}/{name or '?'}"

        get_conn = getattr(SMDB, "_get_cloud_conn", None)
        if not callable(get_conn):
            self._add("cloud-mysql", target, "config", False,
                      "SarahMemoryDatabase._get_cloud_conn() not found; cannot open cloud DB.")
            return

        conn = None
        try:
            conn = get_conn()
            if conn is None:
                self._add("cloud-mysql", target, "connect", False,
                          "Cloud DB disabled or connection failed (CLOUD_DB_ENABLED or credentials).")
                return
            self._add("cloud-mysql", target, "connect", True,
                      "Cloud MySQL connection established successfully.")
            cursor = conn.cursor()
            self._check_cloud_tables_and_data(cursor, target)
        except Exception as e:
            self._add("cloud-mysql", target, "connect", False, f"Cloud MySQL connection error: {e}")
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass

    # --- Orchestrator --------------------------------------------------------

    def run(self):
        """
        Run all database diagnostics and return a report dict:

            {
              "ok": bool,
              "checks": [
                {"backend": ..., "target": ..., "kind": ..., "status": "PASS"/"FAIL", "detail": ...},
                ...
              ]
            }
        """
        # Local SQLite DBs
        ai_path = None
        user_path = None

        if SMDB is not None:
            ai_path = getattr(SMDB, "DB_PATH", None)
            user_path = getattr(SMDB, "USER_DB_PATH", None)

        if not ai_path:
            ai_path = os.path.join(config.DATASETS_DIR, "ai_learning.db")
        if not user_path:
            user_path = os.path.join(config.DATASETS_DIR, "user_profile.db")

        system_logs_path = os.path.join(config.DATASETS_DIR, "system_logs.db")

        self._check_sqlite_db("sqlite-ai_learning", ai_path)
        self._check_sqlite_db("sqlite-user_profile", user_path)
        self._check_sqlite_db("sqlite-system_logs", system_logs_path)
        self._check_response_memory_schema(ai_path, system_logs_path)

        # Cloud MySQL (PythonAnywhere / GoogieHost depending on CLOUD_DB_HOST)
        self._check_cloud_mysql()

        checks = self.report["checks"]
        if checks:
            self.report["ok"] = all(c["status"] == "PASS" for c in checks)
        else:
            self.report["ok"] = False

        return self.report


def _print_database_report(report):
    """
    Pretty-print the Database SuperTask report as a compact PASS/FAIL table.
    """
    checks = report.get("checks") or []
    if not checks:
        print("No database checks were run.")
        return

    backend_w = max(len("BACKEND"), max(len(c["backend"]) for c in checks))
    target_w = max(len("TARGET"), max(len(str(c["target"])) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'BACKEND'.ljust(backend_w)}  {'TARGET'.ljust(target_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for c in checks:
        row = (
            f"{c['backend'].ljust(backend_w)}  "
            f"{str(c['target']).ljust(target_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)



# ---------------------------------------------------------------------------
# Phase B — Context / Mesh / Agent Diagnostics
# ---------------------------------------------------------------------------

def run_context_mesh_agent_diagnostics() -> dict:
    """
    Phase B SuperTask: Context / Mesh / Agent health diagnostics.

    Console usage:
        python SarahMemoryDiagnostics.py phase-b

    This is a read-only, non-destructive check that verifies:

      * Context DB schema is present and can be read.
      * Mesh / hub / sync flags are coherent.
      * Agent permissions are wired correctly.
      * Intent + planner pipeline can be invoked without executing tools.
    """
    report: dict = {"ok": False, "checks": []}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {"component": component, "kind": kind, "status": status, "detail": detail}
        report["checks"].append(entry)
        msg = f"{component} ({kind}) => {status} — {detail}"
        try:
            log_diagnostics_event("PhaseB Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    # --- Phase B helpers from Globals ---------------------------------------
    ctx_cfg = None
    mesh_cfg = None
    agent_cfg = None

    try:
        from SarahMemoryGlobals import get_context_config, get_mesh_sync_config, agent_permissions_summary
        try:
            ctx_cfg = get_context_config()
            _add("context", "config", True, f"Context config loaded: {ctx_cfg}")
        except Exception as e:
            _add("context", "config", False, f"get_context_config() failed: {e}")

        try:
            mesh_cfg = get_mesh_sync_config()
            _add("mesh", "config", True, f"Mesh config loaded: {mesh_cfg}")
        except Exception as e:
            _add("mesh", "config", False, f"get_mesh_sync_config() failed: {e}")

        try:
            agent_cfg = agent_permissions_summary()
            _add("agent", "permissions", True, f"Agent permissions: {agent_cfg}")
        except Exception as e:
            _add("agent", "permissions", False, f"agent_permissions_summary() failed: {e}")
    except Exception as e:
        _add("globals", "phase_b_helpers", False, f"Phase B helpers import failed: {e}")

    # --- Context DB schema + load check -------------------------------------
    if SMDB is not None:
        try:
            ensure_schema = getattr(SMDB, "ensure_context_turn_schema", None)
            load_recent = getattr(SMDB, "load_recent_context_turns", None)
            if callable(ensure_schema):
                ensure_schema()
                _add("context_db", "schema", True, "context_turns table ensured.")
            else:
                _add("context_db", "schema", False, "ensure_context_turn_schema() not available.")

            if callable(load_recent):
                try:
                    rows = load_recent(max_turns=3)
                    n = len(rows or [])
                    _add("context_db", "load_recent", True, f"Loaded {n} recent context turns.")
                except Exception as e:
                    _add("context_db", "load_recent", False, f"load_recent_context_turns() failed: {e}")
            else:
                _add("context_db", "load_recent", False, "load_recent_context_turns() not available.")

            if not callable(ensure_schema) and not callable(load_recent):
                _add("context_db", "availability", False, "No Phase B context DB helpers available.")
        except Exception as e:
            _add("context_db", "schema", False, f"Context DB diagnostics failed: {e}")
    else:
        _add("context_db", "availability", False, "SarahMemoryDatabase module not available.")

    # --- Intent + planner pipeline smoke test (no tool execution) -----------
    try:
        from SarahMemoryAdvCU import classify_intent
        from SarahMemoryAiFunctions import plan_actions
        sample_texts = [
            "What time is it in New York?",
            "Open calculator and add 2 + 2",
            "Search the web for SarahMemory project",
        ]
        for txt in sample_texts:
            try:
                intent = classify_intent(txt)
                actions = plan_actions(intent, entities=None, user_context={"raw_text": txt}, device_context=None)
                detail = f"intent={intent!r}, planned_actions={actions!r}"
                _add("intent_planner", "pipeline", True, f"{txt!r} -> {detail}")
            except Exception as e:
                _add("intent_planner", "pipeline", False, f"Pipeline failed for {txt!r}: {e}")
    except Exception as e:
        _add("intent_planner", "import", False, f"Import failed for intent/planner modules: {e}")

    # --- Mesh sync + QA cache sync smoke (optional) -------------------------
    try:
        if SMDB is not None:
            sync_qa = getattr(SMDB, "sync_qa_cache_from_cloud", None)
            if callable(sync_qa):
                # Do a very small pull to verify call-path; this is still non-destructive
                pulled = sync_qa(limit=5)
                _add("mesh_sync", "qa_cache", True, f"sync_qa_cache_from_cloud(limit=5) pulled {pulled} entries.")
            else:
                _add("mesh_sync", "qa_cache", False, "sync_qa_cache_from_cloud() not available.")
        else:
            _add("mesh_sync", "qa_cache", False, "SarahMemoryDatabase not available for QA sync.")
    except Exception as e:
        _add("mesh_sync", "qa_cache", False, f"QA sync smoke test failed: {e}")

    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)
    return report


def _print_context_mesh_agent_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No Phase B checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 4 — API Diagnostics
# ---------------------------------------------------------------------------

def run_api_diagnostics(api_base=None) -> dict:
    """
    SuperTask Phase 4: API Diagnostics

    Validates:
      - /api/health returns HTTP 200 + JSON
      - Optional routing metadata (non-blocking)
      - /api/chat accepts POST JSON with {"text": "..."} and returns a reply payload

    NOTE:
      - routing_meta is treated as OPTIONAL because /api/health may not publish provider/model info.
    """
    report = {"ok": False, "checks": []}

    def _add(target: str, kind: str, passed: bool, detail: str, lat_ms: float | None = None):
        status = "PASS" if passed else "FAIL"
        entry = {
            "target": target,
            "kind": kind,
            "status": status,
            "detail": detail,
            "lat_ms": float(lat_ms) if isinstance(lat_ms, (int, float)) else None,
        }
        report["checks"].append(entry)
        try:
            msg = f"{target} ({kind}) => {status} — {detail}"
            log_diagnostics_event("API Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    # requests import
    try:
        import requests  # type: ignore
        import time
    except Exception as e:
        _add("requests", "import", False, f"'requests' not available: {e}")
        report["ok"] = False
        return report

    # Resolve base
    base = (
        api_base
        or getattr(config, "PUBLIC_API_BASE", None)
        or getattr(config, "PUBLIC_API_URL", None)
        or getattr(config, "DEFAULT_API_URL", None)
        or "https://api.sarahmemory.com"
    ).rstrip("/")

    health_url = f"{base}/api/health"
    chat_url = f"{base}/api/chat"

    # ---------------------------------------------------------------------
    # Health check
    # ---------------------------------------------------------------------
    try:
        t0 = time.time()
        r = requests.get(health_url, timeout=10)
        lat = (time.time() - t0) * 1000.0
        _add(health_url, "health_http", r.ok, f"HTTP {r.status_code}", lat_ms=lat)
    except Exception as e:
        _add(health_url, "health_http", False, f"Request failed: {e}")
        report["ok"] = False
        return report

    health_json = None
    try:
        health_json = r.json()
        if isinstance(health_json, dict):
            keys = list(health_json.keys())
            _add(health_url, "health_json", True, f"JSON keys: {keys}")
        else:
            _add(health_url, "health_json", False, f"Unexpected JSON type: {type(health_json)}")
    except Exception as e:
        _add(health_url, "health_json", False, f"JSON decode failed: {e}")

    # ---------------------------------------------------------------------
    # Optional routing metadata (NON-BLOCKING)
    # ---------------------------------------------------------------------
    # Accept any of these signals if present:
    #   health_json["meta"]["provider"|"model"|"engine"|"source"]
    #   health_json["provider"|"model"|"engine"|"source"]
    if isinstance(health_json, dict):
        meta = health_json.get("meta") if isinstance(health_json.get("meta"), dict) else {}
        provider = meta.get("provider") or health_json.get("provider")
        model = meta.get("model") or health_json.get("model")
        engine = meta.get("engine") or health_json.get("engine")
        source = meta.get("source") or health_json.get("source")

        if any([provider, model, engine, source]):
            _add(health_url, "routing_meta", True, f"meta={{provider:{provider!r}, model:{model!r}, engine:{engine!r}, source:{source!r}}}")
        else:
            # PASS on purpose: health endpoint is not required to disclose routing/provider details
            _add(health_url, "routing_meta", True, "No explicit model/provider info (optional for /api/health).")

    # ---------------------------------------------------------------------
    # Chat check (POST with correct schema: {'text': ...})
    # ---------------------------------------------------------------------
    try:
        t0 = time.time()
        payload = {
            "text": "diagnostics ping",
            "intent": "diagnostics",
            "tone": "neutral",
            "complexity": "low",
        }
        r2 = requests.post(chat_url, json=payload, timeout=15)
        lat2 = (time.time() - t0) * 1000.0
        ok_http = 200 <= r2.status_code < 300
        _add(chat_url, "chat_http", ok_http, f"HTTP {r2.status_code}", lat_ms=lat2)
    except Exception as e:
        _add(chat_url, "chat_http", False, f"Request failed: {e}")
        report["ok"] = False
        return report

    # Chat JSON validation (non-destructive)
    try:
        chat_json = r2.json()
        if not isinstance(chat_json, dict):
            _add(chat_url, "chat_json", False, f"Unexpected JSON type: {type(chat_json)}")
        else:
            # Minimum expected contract
            ok_flag = bool(chat_json.get("ok"))
            reply = (chat_json.get("reply") or "").strip()
            meta = chat_json.get("meta") if isinstance(chat_json.get("meta"), dict) else {}

            _add(chat_url, "chat_contract_ok", ok_flag, f"ok={ok_flag}")
            _add(chat_url, "chat_reply", bool(reply), f"reply_len={len(reply)}")

            # routing info should be in meta for chat responses
            if meta:
                src = meta.get("source")
                ver = meta.get("version")
                _add(chat_url, "chat_meta", True, f"meta={{source:{src!r}, version:{ver!r}}}")
            else:
                # PASS: meta is recommended but don’t break diagnostics if it’s omitted
                _add(chat_url, "chat_meta", True, "meta not present (recommended but not required).")
    except Exception as e:
        _add(chat_url, "chat_json", False, f"JSON decode failed: {e}")

    # Overall status = only FAIL if any hard checks failed
    report["ok"] = all(c["status"] == "PASS" for c in report["checks"])
    return report

def _print_api_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No API checks were run.")
        return

    target_w = max(len("TARGET"), max(len(str(c["target"])) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)
    lat_w = len("LAT(ms)")

    header = f"{'TARGET'.ljust(target_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  {'LAT(ms)'.ljust(lat_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        lat = c.get("latency_ms")
        lat_s = f"{lat:.1f}" if isinstance(lat, (int, float)) else "-"
        row = (
            f"{str(c['target']).ljust(target_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{lat_s.ljust(lat_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 5 — Hardware Diagnostics
# ---------------------------------------------------------------------------

def run_hardware_diagnostics() -> dict:
    """
    SuperTask Phase 5: Hardware Diagnostics

    Console usage:
        python SarahMemoryDiagnostics.py hardware
    """
    _energy_verdict = _energetics_phase_preflight("hardware_diagnostics", "ACTIVE")
    if str(_energy_verdict.get("decision") or "ALLOW").upper() in {"DENY", "DEFER"}:
        return _energetics_deferred_report("hardware_diagnostics", _energy_verdict)
    report: dict = {"ok": False, "checks": []}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {"component": component, "kind": kind, "status": status, "detail": detail}
        report["checks"].append(entry)
        msg = f"{component} ({kind}) => {status} — {detail}"
        try:
            log_diagnostics_event("Hardware Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    # Audio devices via sounddevice / PyAudio
    try:
        try:
            import sounddevice as sd  # type: ignore
            devices = sd.query_devices()
            inputs = [d for d in devices if d.get("max_input_channels", 0) > 0]
            outputs = [d for d in devices if d.get("max_output_channels", 0) > 0]
            _add("audio", "microphones", bool(inputs), f"Input devices: {len(inputs)}")
            _add("audio", "speakers", bool(outputs), f"Output devices: {len(outputs)}")
        except Exception as e:
            import pyaudio  # type: ignore
            pa = pyaudio.PyAudio()
            ins = outs = 0
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) > 0:
                    ins += 1
                if info.get("maxOutputChannels", 0) > 0:
                    outs += 1
            pa.terminate()
            _add("audio", "microphones", ins > 0, f"Input devices: {ins}")
            _add("audio", "speakers", outs > 0, f"Output devices: {outs}")
    except Exception as e:
        _add("audio", "devices", False, f"Audio enumeration failed: {e}")

    # Webcam via OpenCV
    try:
        import cv2  # type: ignore
        _add("opencv", "import", True, f"OpenCV {cv2.__version__}")
        try:
            cap = cv2.VideoCapture(0)
            opened = bool(cap and cap.isOpened())
            _add("webcam", "default", opened, "Opened default camera (0)." if opened else "Failed to open camera 0.")
            if cap:
                cap.release()
        except Exception as e:
            _add("webcam", "default", False, f"Camera error: {e}")
    except Exception as e:
        _add("opencv", "import", False, f"OpenCV not available: {e}")

    # USB enumeration (best-effort)
    try:
        sysname = platform.system().lower()
        if sysname == "windows":
            cmd = ["wmic", "path", "Win32_PnPEntity", "where", "PNPClass='USB'", "get", "Name"]
        elif sysname in ("linux", "darwin"):
            cmd = ["lsusb"]
        else:
            cmd = None
        if cmd:
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10)
            lines = [ln for ln in out.splitlines() if ln.strip()]
            _add("usb", "enumeration", bool(lines), f"USB devices lines: {len(lines)}")
        else:
            _add("usb", "enumeration", False, f"Unsupported platform: {sysname}")
    except Exception as e:
        _add("usb", "enumeration", False, f"USB enumeration failed: {e}")

    # GPU (Torch / GPUtil if available)
    gpu_ok = False
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            _add("gpu", "cuda", True, f"CUDA GPU: {name} ({total:.1f} GB VRAM)")
            gpu_ok = True
        else:
            _add("gpu", "cuda", False, "CUDA not available.")
    except Exception as e:
        _add("gpu", "cuda", False, f"Torch not available or CUDA check failed: {e}")

    if not gpu_ok:
        try:
            import GPUtil  # type: ignore
            gpus = GPUtil.getGPUs()
            if gpus:
                g = gpus[0]
                _add("gpu", "gputil", True, f"GPU via GPUtil: {g.name} ({g.memoryTotal} MB)")
            else:
                _add("gpu", "gputil", False, "No GPUs detected via GPUtil.")
        except Exception as e:
            _add("gpu", "gputil", False, f"GPUtil not available or failed: {e}")

    # CPU info
    try:
        # Best-effort, cross-platform CPU details (never break diagnostics)
        cpu_name = platform.processor() or ""
        arch = platform.machine() or ""

        physical = None
        logical = None
        freq_cur = None
        freq_max = None
        cache_desc = None
        extra = {}

        # psutil provides the most portable core/frequency data
        try:
            import psutil  # type: ignore
            try:
                physical = psutil.cpu_count(logical=False)
                logical = psutil.cpu_count(logical=True)
            except Exception:
                pass
            try:
                f = psutil.cpu_freq()
                if f:
                    freq_cur = getattr(f, "current", None)
                    freq_max = getattr(f, "max", None)
            except Exception:
                pass
        except Exception:
            pass

        # cpuinfo (if installed) gives the best brand/model string
        try:
            import cpuinfo  # type: ignore
            info = cpuinfo.get_cpu_info() or {}
            brand = info.get("brand_raw") or info.get("brand")
            if brand:
                cpu_name = str(brand)
            hz_advertised = info.get("hz_advertised_friendly")
            if hz_advertised:
                extra["hz_advertised"] = hz_advertised
            # Some platforms expose cache sizes
            cache_l3 = info.get("l3_cache_size")
            cache_l2 = info.get("l2_cache_size")
            cache_l1d = info.get("l1_data_cache_size")
            cache_l1i = info.get("l1_instruction_cache_size")
            parts = []
            if cache_l1d:
                parts.append(f"L1d={cache_l1d}")
            if cache_l1i:
                parts.append(f"L1i={cache_l1i}")
            if cache_l2:
                parts.append(f"L2={cache_l2}")
            if cache_l3:
                parts.append(f"L3={cache_l3}")
            if parts:
                cache_desc = ", ".join(parts)
        except Exception:
            pass

        # Windows: get detailed CPU name / cache / sockets via wmic if available
        try:
            if (platform.system() or "").lower() == "windows":
                try:
                    out = subprocess.check_output(
                        ["wmic", "cpu", "get", "Name,NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize,MaxClockSpeed", "/format:list"],
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=8,
                    )
                    kv = {}
                    for ln in out.splitlines():
                        ln = ln.strip()
                        if not ln or "=" not in ln:
                            continue
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                    if kv.get("Name"):
                        cpu_name = kv.get("Name")
                    if kv.get("NumberOfCores") and physical is None:
                        try:
                            physical = int(kv.get("NumberOfCores"))
                        except Exception:
                            pass
                    if kv.get("NumberOfLogicalProcessors") and logical is None:
                        try:
                            logical = int(kv.get("NumberOfLogicalProcessors"))
                        except Exception:
                            pass
                    l2 = kv.get("L2CacheSize")
                    l3 = kv.get("L3CacheSize")
                    if (l2 or l3) and not cache_desc:
                        parts = []
                        if l2:
                            parts.append(f"L2={l2}KB")
                        if l3:
                            parts.append(f"L3={l3}KB")
                        cache_desc = ", ".join(parts)
                    max_mhz = kv.get("MaxClockSpeed")
                    if max_mhz and freq_max is None:
                        try:
                            freq_max = float(max_mhz)
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            pass

        name_out = cpu_name if cpu_name else "<unknown>"
        detail_parts = [f"{name_out}", f"arch={arch or '<unknown>'}"]
        if physical is not None:
            detail_parts.append(f"cores={physical}")
        if logical is not None:
            detail_parts.append(f"threads={logical}")
        if freq_cur is not None:
            detail_parts.append(f"freq_cur={freq_cur:.0f}MHz")
        if freq_max is not None:
            detail_parts.append(f"freq_max={freq_max:.0f}MHz")
        if cache_desc:
            detail_parts.append(f"cache={cache_desc}")
        if extra:
            detail_parts.append(f"extra={extra}")

        _add("cpu", "info", True, "; ".join(detail_parts))
    except Exception as e:
        _add("cpu", "info", False, f"CPU info failed: {e}")

    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)
    return report


def _print_hardware_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No hardware checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 6 — OS / System Diagnostics
# ---------------------------------------------------------------------------

def run_system_diagnostics() -> dict:
    """
    SuperTask Phase 6: OS / System Diagnostics

    Console usage:
        python SarahMemoryDiagnostics.py system
    """
    base_report = run_self_check() or {}
    report: dict = {"ok": False, "checks": [], "self_check": base_report}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {"component": component, "kind": kind, "status": status, "detail": detail}
        report["checks"].append(entry)
        msg = f"{component} ({kind}) => {status} — {detail}"
        try:
            log_diagnostics_event("System Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    try:
        os_info = {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        }
        py_info = {
            "python_version": sys.version.replace("\n", " "),
            "executable": sys.executable,
        }
        _add("os", "version", True, f"{os_info}")
        _add("python", "version", True, f"{py_info}")
    except Exception as e:
        _add("system", "basic", False, f"OS/Python info failed: {e}")

    # Directories from config
    for attr in ("BASE_DIR", "DATA_DIR", "DATASETS_DIR", "MODELS_DIR", "WEB_DIR"):
        if hasattr(config, attr):
            path = getattr(config, attr)
            try:
                if not path:
                    _add("dir", attr, False, "Path is empty or None.")
                elif not os.path.isdir(path):
                    _add("dir", attr, False, f"{path!r} is not a directory.")
                else:
                    # Read-only directory-health probe: never write/delete canary files.
                    _add('dir', attr, True, f'{path!r} exists; writeability not tested (read_only).')
            except Exception as e:
                _add("dir", attr, False, f"Directory check failed: {e}")

    # RAM / CPU load (psutil)
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=0.5)

        # Best-effort RAM module details (type/speed) without hard dependencies.
        ram_extra = {}
        try:
            sysname = (platform.system() or "").lower()
            if sysname == "windows":
                # WMIC is available on many Windows systems (legacy but useful). Keep it best-effort.
                try:
                    out = subprocess.check_output(
                        ["wmic", "memorychip", "get", "SMBIOSMemoryType,Speed,Manufacturer,PartNumber", "/format:csv"],
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=8,
                    )
                    # Parse CSV lines, collect unique values.
                    types = set()
                    speeds = set()
                    mans = set()
                    parts = set()
                    for ln in out.splitlines():
                        ln = ln.strip()
                        if not ln or ln.lower().startswith("node,"):
                            continue
                        cols = [c.strip() for c in ln.split(",")]
                        if len(cols) < 5:
                            continue
                        # Node,Manufacturer,PartNumber,SMBIOSMemoryType,Speed (ordering can vary across OS)
                        # Try to locate by header heuristics
                        # Many exports are: Node,Manufacturer,PartNumber,SMBIOSMemoryType,Speed
                        manufacturer = cols[1] if len(cols) > 1 else ""
                        part = cols[2] if len(cols) > 2 else ""
                        mem_type = cols[3] if len(cols) > 3 else ""
                        speed = cols[4] if len(cols) > 4 else ""
                        if manufacturer:
                            mans.add(manufacturer)
                        if part:
                            parts.add(part)
                        if mem_type:
                            types.add(mem_type)
                        if speed:
                            speeds.add(speed)
                    if types:
                        ram_extra["smbios_type"] = sorted(types)
                    if speeds:
                        ram_extra["speed_mhz"] = sorted(speeds)
                    if mans:
                        ram_extra["manufacturer"] = sorted(mans)[:3]
                    if parts:
                        ram_extra["part_numbers"] = sorted(parts)[:3]
                except Exception:
                    pass
            elif sysname in ("linux", "darwin"):
                # Try dmidecode on Linux (often requires sudo; best-effort only)
                if sysname == "linux":
                    try:
                        out = subprocess.check_output(["dmidecode", "-t", "memory"], stderr=subprocess.STDOUT, text=True, timeout=8)
                        # Pull a few useful fields if present
                        speed = None
                        mtype = None
                        for ln in out.splitlines():
                            s = ln.strip()
                            if s.lower().startswith("type:") and not mtype:
                                mtype = s.split(":", 1)[1].strip()
                            if s.lower().startswith("speed:") and not speed:
                                speed = s.split(":", 1)[1].strip()
                        if mtype:
                            ram_extra["type"] = mtype
                        if speed:
                            ram_extra["speed"] = speed
                    except Exception:
                        pass
        except Exception:
            pass

        ram_detail = f"Total: {vm.total / (1024**3):.1f} GB, Available: {vm.available / (1024**3):.1f} GB, Used: {vm.percent}%"
        if ram_extra:
            ram_detail += f", Details: {ram_extra}"

        _add("resources", "ram", True, ram_detail)
        _add("resources", "cpu", True, f"CPU load: {cpu}%")
    except Exception as e:
        _add("resources", "psutil", False, f"psutil not available or failed: {e}")

    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)
    return report


def _print_system_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No system checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 7 — Network Environment Diagnostics
# ---------------------------------------------------------------------------

def run_network_diagnostics() -> dict:
    """
    SuperTask Phase 7: Network Environment Diagnostics

    Console usage:
        python SarahMemoryDiagnostics.py network
    """
    _energy_verdict = _energetics_phase_preflight("network_diagnostics", "ACTIVE")
    if str(_energy_verdict.get("decision") or "ALLOW").upper() in {"DENY", "DEFER"}:
        return _energetics_deferred_report("network_diagnostics", _energy_verdict)
    report: dict = {"ok": False, "checks": []}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {"component": component, "kind": kind, "status": status, "detail": detail}
        report["checks"].append(entry)
        msg = f"{component} ({kind}) => {status} — {detail}"
        try:
            log_diagnostics_event("Network Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    # DNS resolution
    for host in ("ai.sarahmemory.com", "api.sarahmemory.com"):
        try:
            ip = socket.gethostbyname(host)
            _add("dns", host, True, f"Resolved to {ip}")
        except Exception as e:
            _add("dns", host, False, f"DNS failed: {e}")

    # Internet connectivity + latency
    try:
        import requests  # type: ignore
        t0 = time.perf_counter()
        r = requests.get("https://www.google.com/generate_204", timeout=10)
        lat = (time.perf_counter() - t0) * 1000.0
        ok = r.status_code in (204, 200)
        _add("internet", "https", ok, f"Status {r.status_code}, latency ~{lat:.1f} ms")
    except Exception as e:
        _add("internet", "https", False, f"Connectivity check failed: {e}")

    # SSL cert info for api.sarahmemory.com
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection(("api.sarahmemory.com", 443), timeout=10) as sock:
            with ctx.wrap_socket(sock, server_hostname="api.sarahmemory.com") as ssock:
                cert = ssock.getpeercert()
        nb = cert.get("notBefore")
        na = cert.get("notAfter")
        _add("ssl", "api.sarahmemory.com", True, f"notBefore={nb}, notAfter={na}")
    except Exception as e:
        _add("ssl", "api.sarahmemory.com", False, f"SSL cert retrieval failed: {e}")

    # Ports 80/443
    for port in (80, 443):
        try:
            with socket.create_connection(("api.sarahmemory.com", port), timeout=5):
                _add("tcp", f"api.sarahmemory.com:{port}", True, "TCP connect OK")
        except Exception as e:
            _add("tcp", f"api.sarahmemory.com:{port}", False, f"TCP connect failed: {e}")

    # Cloud API reachability
    try:
        import requests  # type: ignore
        api_url = getattr(config, "DEFAULT_API_URL", "https://api.sarahmemory.com/api/health")
        r = requests.get(api_url, timeout=15)
        ok = r.status_code == 200
        _add("cloud_api", api_url, ok, f"HTTP {r.status_code}")
    except Exception as e:
        _add("cloud_api", "DEFAULT_API_URL", False, f"Health check failed: {e}")

    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)
    return report


def _print_network_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No network checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 8 — Cloud Sync Diagnostics
# ---------------------------------------------------------------------------

def run_sync_diagnostics() -> dict:
    """
    SuperTask Phase 8: Cloud Sync Diagnostics

    Console usage:
        python SarahMemoryDiagnostics.py sync
    """
    _energy_verdict = _energetics_phase_preflight("sync_diagnostics", "FULL_POWER")
    if str(_energy_verdict.get("decision") or "ALLOW").upper() in {"DENY", "DEFER"}:
        return _energetics_deferred_report("sync_diagnostics", _energy_verdict)
    report: dict = {"ok": False, "checks": []}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {"component": component, "kind": kind, "status": status, "detail": detail}
        report["checks"].append(entry)
        msg = f"{component} ({kind}) => {status} — {detail}"
        try:
            log_diagnostics_event("Sync Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    # MySQL reachability via DatabaseDiagnosticsSuperTask, if available
    try:
        diag = DatabaseDiagnosticsSuperTask()
        db_report = diag.run()
        ok = bool(db_report.get("mysql"))
        _add("mysql", "connect", ok, "Cloud MySQL connectivity tested via DatabaseDiagnosticsSuperTask.")
    except Exception as e:
        _add("mysql", "connect", False, f"MySQL diagnostics failed: {e}")

    # SFTP credentials presence (non-destructive)
    host = os.environ.get("UPLOAD_SFTP_HOST") or getattr(config, "UPLOAD_SFTP_HOST", None)
    user = os.environ.get("UPLOAD_SFTP_USER") or getattr(config, "UPLOAD_SFTP_USER", None)
    base_dir = os.environ.get("UPLOAD_BASE_DIR") or getattr(config, "UPLOAD_BASE_DIR", None)
    if host and user and base_dir:
        _add("sftp", "config", True, f"Host={host}, User={user}, BaseDir={base_dir}")
    else:
        _add("sftp", "config", False, "Missing SFTP env/config values (UPLOAD_SFTP_HOST/USER/BASE_DIR).")

    # CDN / static asset fetch
    try:
        import requests  # type: ignore
        cdn_url = getattr(config, "PUBLIC_UI_URL", "https://ai.sarahmemory.com/")
        r = requests.get(cdn_url, timeout=15)
        ok = r.status_code == 200
        _add("cdn", cdn_url, ok, f"HTTP {r.status_code}")
    except Exception as e:
        _add("cdn", "PUBLIC_UI_URL", False, f"CDN fetch failed: {e}")

    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)
    return report


def _print_sync_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No sync checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 9 — Security Diagnostics
# ---------------------------------------------------------------------------

def collect_enterprise_security_evidence(*, static_scan=True,secret_scan=True,sbom=True,manifest=True):
    """Bounded, local, evidence-first enterprise control mapping. Never certification.
    Explicit diagnostic/report invocation only. No vulnerability feeds, packages,
    file mutations, credential file reads, recursive disk scans or private data.
    """
    import ast, hashlib, importlib.metadata as md, re, stat, time
    from pathlib import Path
    started=time.monotonic(); deadline=started+8
    root=Path(getattr(config,"BASE_DIR",Path(__file__).resolve().parent.parent)).resolve()
    checks={}; files=[]; errors=[]; findings=[]; static_findings=[]; inventory=[]; total=0
    for directory,prefix,pattern in ((root/"core","core","*.py"),(root/"api"/"server","api/server","*.py")):
        if directory.is_symlink() or not directory.is_dir():
            errors.append(prefix+":source_directory_unavailable");continue
        entries=[]
        with os.scandir(directory) as it:
            for i,item in enumerate(it):
                if i>=512:errors.append(prefix+":listing_budget");break
                if item.name.endswith(".py") and not item.is_symlink() and item.is_file(follow_symlinks=False):
                    entries.append(Path(item.path))
        for f in sorted(entries):
            if len(files)>=180 or time.monotonic()>=deadline:errors.append("scan_budget");break
            try:
                st=f.stat()
                if st.st_size>4*1024*1024 or total+st.st_size>48*1024*1024:errors.append(prefix+"/"+f.name+":size_budget");continue
                with f.open("rb") as handle:
                    raw=handle.read(st.st_size+1)
                if len(raw)!=st.st_size or f.stat().st_mtime_ns!=st.st_mtime_ns:errors.append(prefix+"/"+f.name+":source_changed");continue
                total+=len(raw); rel=prefix+"/"+f.name
                files.append({"path":rel,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)})
                if static_scan:
                    try:
                        tree=ast.parse(raw,filename=rel)
                        for node in ast.walk(tree):
                            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ("eval","exec"):
                                if len(static_findings)<160:static_findings.append({"file":rel,"line":node.lineno,"rule":"dynamic_execution_review"})
                    except (SyntaxError,ValueError):errors.append(rel+":syntax_invalid")
                if secret_scan:
                    # High-specificity literal indicators only; never include values or source snippets.
                    text=raw.decode("utf-8",errors="replace")
                    for match in re.finditer(r"(?m)(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|(?<![A-Za-z0-9])(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{80,100}|AKIA[A-Z0-9]{16}|sk-proj-[A-Za-z0-9_-]{40,}))",text):
                        if len(findings)<100:findings.append({"file":rel,"line":text.count("\n",0,match.start())+1,"rule":"potential_credential_literal"})
            except (OSError,ValueError,MemoryError):errors.append(prefix+"/"+f.name+":read_failed")
    complete=bool(files) and not errors
    checks["static_source_scan"]={"status":"PASS" if static_scan and complete else "FAIL" if static_scan and any("syntax_invalid" in e for e in errors) else "NOT_VERIFIED","reason":"syntax and bounded source review; dynamic calls require review, not proof of exploit"}
    checks["secret_literal_scan"]={"status":"FAIL" if secret_scan and findings else "PASS" if secret_scan and complete else "NOT_VERIFIED","reason":"limited high-specificity source indicators; not full secret scanning"}
    checks["release_hash_inventory"]={"status":"PASS" if manifest and complete else "NOT_VERIFIED","reason":"observed SHA-256 inventory, not signed release provenance"}
    sbom_errors=[]; declared=[]; observed=[]
    if sbom:
        try:
            for i,dist in enumerate(md.distributions()):
                if i>=1024 or time.monotonic()>=deadline:sbom_errors.append("distribution_budget");break
                name=dist.metadata.get("Name");version=dist.version
                if isinstance(name,str) and isinstance(version,str):
                    observed.append({"name":name[:150],"version":version[:100],"ecosystem":"pypi"})
            package=root/"data"/"ui"/"V9_ui_src"/"package.json"
            if package.is_file() and not package.is_symlink() and package.stat().st_size<=256*1024:
                data=json.loads(package.read_text(encoding="utf-8"))
                for kind in ("dependencies","devDependencies"):
                    if isinstance(data.get(kind),dict):
                        declared.extend({"name":str(k)[:150],"requested":str(v)[:150],"ecosystem":"npm","kind":kind} for k,v in list(data[kind].items())[:512])
            else:sbom_errors.append("ui_manifest_unavailable")
        except Exception as exc:sbom_errors.append(type(exc).__name__)
    checks["dependency_inventory"]={"status":"PASS" if sbom and observed and declared and not sbom_errors else "NOT_VERIFIED","reason":"installed Python and declared UI dependencies; not a complete transitive signed SBOM"}
    # Ledger may create tables on initialization; only inspect an already initialized
    # ledger via existing read-only connection. Verification performed separately.
    checks["vulnerability_intelligence"]={"status":"NOT_VERIFIED","reason":"no verified advisory feed or full dependency vulnerability scan"}
    checks["external_audit"]={"status":"NOT_VERIFIED","reason":"independent auditor and organizational control evidence required"}
    mappings={
      "SOC 2 Type II":{"owners":["SarahMemoryAudit","SarahMemoryLedger","SarahMemorySecurityGovernor","SarahMemoryAgentFirewall"],"evidence":["static_source_scan","secret_literal_scan","release_hash_inventory"],"status":"MAPPED_NOT_AUDITED"},
      "ISO/IEC 27001":{"owners":["SarahMemorySecurityGovernor","SarahMemoryTrustRegistry","SarahMemoryAudit"],"evidence":["static_source_scan","secret_literal_scan"],"status":"MAPPED_NOT_CERTIFIED"},
      "ISO/IEC 42001":{"owners":["SarahMemoryCognitiveCompass","SarahMemoryCognitiveServices","SarahMemoryAssuranceGate","SarahMemoryLedger"],"evidence":["release_hash_inventory"],"status":"MAPPED_NOT_CERTIFIED"},
      "ISO/IEC 23894":{"owners":["SarahMemoryAssuranceGate","SarahMemorySecurityGovernor","SarahMemoryDiagnostics"],"evidence":["static_source_scan"],"status":"MAPPED_NOT_ASSESSED"},
      "ISO/IEC 27017":{"owners":["SarahMemorySecurityGovernor","SarahMemoryAgentFirewall"],"evidence":["dependency_inventory"],"status":"APPLICABILITY_AND_ASSESSMENT_REQUIRED"},
      "ISO/IEC 27018":{"owners":["SarahMemoryAudit","SarahMemorySecurityGovernor"],"evidence":["secret_literal_scan"],"status":"APPLICABILITY_AND_ASSESSMENT_REQUIRED"},
      "NIST AI RMF":{"owners":["SarahMemoryCognitiveCompass","SarahMemoryAssuranceGate","SarahMemoryLedger","SarahMemoryDiagnostics"],"evidence":["static_source_scan","release_hash_inventory"],"status":"MAPPED_NOT_ASSESSED"},
      "NIST SP 800-53":{"owners":["SarahMemoryTrustRegistry","SarahMemorySecurityGovernor","SarahMemoryAgentFirewall","SarahMemoryLedger"],"evidence":["static_source_scan","secret_literal_scan","dependency_inventory"],"status":"MAPPED_NOT_ASSESSED"},
      "Software supply chain":{"owners":["SarahMemoryUpdater","SarahMemoryDiagnostics","SarahMemoryLedger"],"evidence":["release_hash_inventory","dependency_inventory","vulnerability_intelligence"],"status":"INVENTORY_ONLY"}}
    return {"ok":complete,"schema":"SarahMemory.enterprise_security_evidence.v1","checks":checks,"framework_map":mappings,
            "source_file_count":len(files),"source_bytes":total,"release_manifest":files if manifest else [],
            "static_review_findings":static_findings,"secret_findings":findings,"scan_errors":errors[:100],
            "sbom":{"installed_python":sorted(observed,key=lambda x:(x["name"].casefold(),x["version"])),
                    "declared_ui":declared,"errors":sbom_errors,"transitive_ui_verified":False},
            "execution_authority":False,"certification":False,"duration_ms":round((time.monotonic()-started)*1000,1)}


def run_security_diagnostics() -> dict:
    """
    SuperTask Phase 9: Security Diagnostics

    Console usage:
        python SarahMemoryDiagnostics.py security
    """
    report: dict = {"ok": False, "checks": []}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {"component": component, "kind": kind, "status": status, "detail": detail}
        report["checks"].append(entry)
        msg = f"{component} ({kind}) => {status} — {detail}"
        try:
            log_diagnostics_event("Security Diagnostics", msg)
            if passed:
                logger.info("✅ " + msg)
            else:
                logger.error("❌ " + msg)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # API keys present (MASKED + SAFE)
    # ------------------------------------------------------------------
    key_names = [
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "GOOGLE_API_KEY",
    ]

    for name in key_names:
        raw_val = os.environ.get(name) or getattr(config, name, None)

        if raw_val:
            masked = _mask_secret(raw_val)
            detail = "Configured; validity and remote service not tested."
            _add("apikey", name, True, detail)
        else:
            report["checks"].append({"component":"apikey","kind":name,"status":"NOT_VERIFIED","detail":"Not configured; optional cloud provider, not a local security failure."})

    # ------------------------------------------------------------------
    # .env permissions (POSIX only)
    # ------------------------------------------------------------------
    env_path = getattr(config, "BASE_DIR", ".")
    env_file = os.path.join(env_path, ".env")
    if os.path.exists(env_file):
        try:
            st = os.stat(env_file)
            if hasattr(st, "st_mode"):
                mode = st.st_mode & 0o777
                world = mode & 0o007
                group = mode & 0o070
                if world or group:
                    _add("env", "permissions", False, f".env mode is {oct(mode)} (should be 0o600 or stricter).")
                else:
                    _add("env", "permissions", True, f".env mode is {oct(mode)}")
            else:
                _add("env", "permissions", False, "No st_mode on stat result.")
        except Exception as e:
            _add("env", "permissions", False, f"Stat failed: {e}")
    else:
        _add("env", "permissions", False, ".env file not found.")

    # ------------------------------------------------------------------
    # Unsafe localhost exposure
    # ------------------------------------------------------------------
    host = getattr(config, "DEFAULT_FLASK_HOST", None) or getattr(config, "API_HOST", None)
    if host in ("0.0.0.0", None, ""):
        _add("network", "bind_host", False,
             f"Flask API binding host is {host!r}; recommended to use 127.0.0.1 behind a reverse proxy.")
    else:
        _add("network", "bind_host", True, f"Binding host is {host!r}")

    # ------------------------------------------------------------------
    # Encryption key integrity
    # ------------------------------------------------------------------
    for name in ("SARAH_VAULT_PASSWORD", "ENCRYPTION_KEY", "FERNET_SECRET", "DB_ENCRYPTION_KEY"):
        val = os.environ.get(name) or getattr(config, name, None)
        if not val:
            _add("crypto", name, False, "Missing.")
        elif isinstance(val, str) and (len(val) < 16 or val.lower() in ("changeme", "password", "secret")):
            _add("crypto", name, False, "Too short or using an insecure default value.")
        else:
            report["checks"].append({"component":"crypto","kind":name,"status":"NOT_VERIFIED","detail":"Configured; key strength, storage, rotation and cryptographic operation not verified."})

    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)

    return report


def _print_security_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No security checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Phase 10 — UI / JS Diagnostics
# ---------------------------------------------------------------------------

def run_ui_diagnostics() -> dict:
    """
    SuperTask Phase 10: UI / JS Diagnostics

    Console usage:
        python SarahMemoryDiagnostics.py ui
    """
    report: dict = {"ok": False, "checks": []}

    def _add(component: str, kind: str, passed: bool, detail: str):
        status = "PASS" if passed else "FAIL"
        entry = {
            "component": component,
            "kind": kind,
            "status": status,
            "detail": detail,
        }
        report["checks"].append(entry)

        icon = "✅" if passed else "❌"
        msg = f"{component} ({kind}) => {status} — {detail}"

        try:
            log_diagnostics_event("UI Diagnostics", msg)
            if passed:
                logger.info(f"{icon} {msg}")
            else:
                logger.error(f"{icon} {msg}")
        except Exception:
            pass

    # ---------------------------------------------------------------------
    # Detect Active UI Mode
    # ---------------------------------------------------------------------
    ui_mode = getattr(config, "UI_MODE", "classic")
    use_classic = getattr(config, "USE_CLASSIC_GUI", False)
    use_legacy = getattr(config, "USE_LEGACY_WEBUI", False)
    use_custom = getattr(config, "USE_CUSTOM_WEBUI", False)

    _add("ui", "mode", True, f"Active UI mode: {ui_mode}")

    base_dir = getattr(config, "BASE_DIR", ".")
    legacy_ui_dir = os.path.join(base_dir, "data", "ui")
    custom_dist_dir = getattr(config, "CUSTOM_UI_DIST_DIR", None)

    # ---------------------------------------------------------------------
    # LEGACY WEB UI CHECKS (only if active)
    # ---------------------------------------------------------------------
    if use_legacy:

        index_path = os.path.join(legacy_ui_dir, "index.html")
        js_path = os.path.join(legacy_ui_dir, "app.js")
        css_path = os.path.join(legacy_ui_dir, "styles.css")

        _add("ui", "legacy_root", os.path.isdir(legacy_ui_dir),
             f"Legacy UI dir: {legacy_ui_dir}")

        # index.html
        _add("ui", "index.html",
             os.path.isfile(index_path),
             f"Found at {index_path}" if os.path.isfile(index_path)
             else f"Missing at {index_path}")

        # app.js
        if os.path.isfile(js_path):
            _add("ui", "app.js", True, f"Found at {js_path}")
            try:
                with open(js_path, "r", encoding="utf-8", errors="ignore") as f:
                    js = f.read()

                _add("ui", "SM_getApi",
                     "SM_getApi" in js,
                     "SM_getApi() found." if "SM_getApi" in js else "SM_getApi() missing.")

                _add("ui", "SM_pollHealth",
                     "SM_pollHealth" in js,
                     "SM_pollHealth() found." if "SM_pollHealth" in js else "SM_pollHealth() missing.")

                _add("ui", "bridge_autodetect",
                     "SM_BRIDGE_BASE_AUTODETECT_V1" in js,
                     "Bridge marker found."
                     if "SM_BRIDGE_BASE_AUTODETECT_V1" in js
                     else "Bridge marker missing.")

                _add("ui", "mobile_detection",
                     ("navigator.userAgent" in js or "window.innerWidth" in js),
                     "Viewport / device detection present."
                     if ("navigator.userAgent" in js or "window.innerWidth" in js)
                     else "No viewport detection logic detected.")

            except Exception as e:
                _add("ui", "app.js_read", False, f"Read failure: {e}")
        else:
            _add("ui", "app.js", False, f"Missing at {js_path}")

        # styles.css
        if os.path.isfile(css_path):
            _add("ui", "styles.css", True, f"Found at {css_path}")
            try:
                with open(css_path, "r", encoding="utf-8", errors="ignore") as f:
                    css = f.read()

                _add("ui", "responsive_css",
                     "@media" in css,
                     "Responsive @media rules detected."
                     if "@media" in css
                     else "No @media rules detected.")

            except Exception as e:
                _add("ui", "styles.css_read", False, f"Read failure: {e}")
        else:
            _add("ui", "styles.css", False, f"Missing at {css_path}")

    else:
        _add("ui", "legacy_stack", True,
             "Legacy WebUI not active — validation skipped.")

    # ---------------------------------------------------------------------
    # CUSTOM (Vite / React) UI CHECKS
    # ---------------------------------------------------------------------
    if use_custom:
        _add("ui", "custom_dist",
             custom_dist_dir and os.path.isdir(custom_dist_dir),
             f"Custom dist folder: {custom_dist_dir}"
             if custom_dist_dir and os.path.isdir(custom_dist_dir)
             else "Custom dist folder missing.")

        custom_index = os.path.join(custom_dist_dir, "index.html") if custom_dist_dir else None
        if custom_index:
            _add("ui", "custom_index",
                 os.path.isfile(custom_index),
                 f"Found at {custom_index}"
                 if os.path.isfile(custom_index)
                 else f"Missing at {custom_index}")
    else:
        _add("ui", "custom_stack", True,
             "Custom WebUI not active — validation skipped.")

    # ---------------------------------------------------------------------
    # Final Status
    # ---------------------------------------------------------------------
    checks = [c for c in report["checks"] if c.get("kind") != "import"]
    report["ok"] = bool(checks) and all(c["status"] == "PASS" for c in checks)

    return report


def _print_ui_report(report: dict) -> None:
    checks = report.get("checks") or []
    if not checks:
        print("No UI checks were run.")
        return

    comp_w = max(len("COMP"), max(len(c["component"]) for c in checks))
    kind_w = max(len("KIND"), max(len(str(c["kind"])) for c in checks))
    status_w = max(len("STATUS"), 4)

    header = f"{'COMP'.ljust(comp_w)}  {'KIND'.ljust(kind_w)}  {'STATUS'.ljust(status_w)}  DETAIL"
    print(header)
    print("-" * len(header))
    for c in checks:
        row = (
            f"{c['component'].ljust(comp_w)}  "
            f"{str(c['kind']).ljust(kind_w)}  "
            f"{c['status'].ljust(status_w)}  "
            f"{c['detail']}"
        )
        print(row)


# ---------------------------------------------------------------------------
# Console Menu (Bonus)
# ---------------------------------------------------------------------------

def _log_full_diagnostics_summary(reports: dict) -> None:
    """
    Aggregate a full diagnostics run into a single summary line
    for diag_report.log and system_logs.db.
    """
    try:
        total_checks = 0
        total_pass = 0
        total_fail = 0
        total_other = 0
        section_bits: list[str] = []

        for name, rep in (reports or {}).items():
            checks = rep.get("checks") or []
            total_checks += len(checks)
            s_pass = sum(1 for c in checks if c.get("status") == "PASS")
            s_fail = sum(1 for c in checks if c.get("status") == "FAIL")
            s_other = len(checks) - s_pass - s_fail
            total_pass += s_pass
            total_fail += s_fail
            total_other += s_other
            section_bits.append(f"{name}: {s_pass} pass, {s_fail} fail, {s_other} other")

        overall_ok = bool(total_checks) and total_fail == 0
        summary = (
            f"Full diagnostics run — overall_ok={overall_ok} ; "
            f"checks={total_checks} ; pass={total_pass} ; fail={total_fail} ; other={total_other} ; "
            + " | ".join(section_bits)
        )
        append_diag_log("FULL", summary)
        log_diagnostics_event("Full Diagnostics Summary", summary)
    except Exception as e:
        logger.error(f"Failed to summarize full diagnostics: {e}")


def run_cognitive_fault_regressions() -> dict:
    """Bounded synthetic production-fault reproduction; no providers or devices.

    Use only already-loaded organs; unavailable checks are NOT_RUN, not PASS.
    Fixtures are not retained, trained on, or sent to a provider.
    """
    cases = []
    def check(organ, function, name, args, predicate):
        fn = getattr(sys.modules.get(organ), function, None)
        if not callable(fn):
            cases.append({"name": name, "status": "NOT_RUN", "reason": "organ_unavailable"})
            return
        try:
            cases.append({"name": name, "status": "PASS" if predicate(fn(*args)) else "FAIL"})
        except Exception as exc:
            cases.append({"name": name, "status": "FAIL", "reason": type(exc).__name__})
    check("SarahMemorySMLProtocol", "sml_live_data_kind", "weather_intent", ("What is the current weather in Nacogdoches, Texas?",), lambda x: x == "weather_current")
    check("SarahMemorySMLProtocol", "sml_live_data_kind", "bitcoin_intent", ("What is the current price of Bitcoin?",), lambda x: x == "crypto_quote")
    check("SarahMemoryCompare", "_height_claim_comparison", "equivalent_height_units", ("How tall is the BellSouth Building?", "BellSouth Building is 617 feet tall.", "BellSouth Building is 188 m tall."), lambda x: isinstance(x, dict) and x.get("possible_conflict") is False)
    check("SarahMemoryReply", "_sm_render_vision_reply", "nested_face_count", ({"vision_findings": {"vision_request": {"query_type": "detect_faces"}, "faces": {"count": 1, "detector_available": True}}},), lambda x: x == "I can see one face.")
    check("SarahMemoryReply", "_sm_render_vision_reply", "nested_scene_labels", ({"vision_findings": {"vision_request": {"query_type": "scene_summary"}, "faces": {"count": 1}, "observed_subjects": ["chair"]}},), lambda x: "chair" in x and "face" in x)
    check("SarahMemoryAgentFirewall", "smagentx_review_simulation_summary", "simulation_authority_denied", ({"game": "CHESS", "rounds": 1, "clears": 1, "best": 1, "level": 1, "execution_authority": True},), lambda x: x.get("ok") is False and x.get("execution_authority") is False)
    counts = {key: sum(c["status"] == key for c in cases) for key in ("PASS", "FAIL", "NOT_RUN")}
    return {"schema": "SM_COGNITIVE_FAULT_REGRESSION_V1", "status": "FAIL" if counts["FAIL"] else "NOT_RUN" if counts["NOT_RUN"] else "PASS", "counts": counts, "cases": cases, "synthetic": True, "execution_authority": False, "production_learning_authority": False}


def run_full_diagnostics_suite(write_aggregate_log: bool = False) -> dict:
    """
    Run the FULL diagnostics suite (Phases 1–10).
    When write_aggregate_log is True, also write an aggregate
    summary line to diag_report.log and system_logs.db.
    """
    _energy_verdict = _energetics_phase_preflight("full_diagnostics_suite", "FULL_POWER")
    if str(_energy_verdict.get("decision") or "ALLOW").upper() in {"DENY", "DEFER"}:
        return _energetics_deferred_report("full_diagnostics_suite", _energy_verdict)
    logger.info("Running FULL diagnostics suite (Phases 1–10)...")
    print("=== FULL SarahMemory Diagnostics (Phases 1–10) ===")

    reports: dict = {}

    # Phase 1 + 2 + 3: WebUI bridge + WebUI network + base self-check + DB
    w_report = run_webui_bridge_diagnostics()
    _print_webui_bridge_report(w_report)
    reports["webui_bridge"] = w_report

    wn_report = run_webui_network_diagnostics()
    _print_webui_network_report(wn_report)
    reports["webui_network"] = wn_report

    base = run_self_check()
    reports["self_check"] = base

    diag = DatabaseDiagnosticsSuperTask()
    db_report = diag.run()
    _print_database_report(db_report)
    reports["database"] = db_report

    # Phase 4: API
    api_report = run_api_diagnostics()
    _print_api_report(api_report)
    reports["api"] = api_report

    # Phase 5: Hardware
    hw_report = run_hardware_diagnostics()
    _print_hardware_report(hw_report)
    reports["hardware"] = hw_report

    # Phase 6: System/OS
    sys_report = run_system_diagnostics()
    _print_system_report(sys_report)
    reports["system"] = sys_report

    # Phase 7: Network
    net_report = run_network_diagnostics()
    _print_network_report(net_report)
    reports["network"] = net_report

    # Phase 8: Cloud Sync
    sync_report = run_sync_diagnostics()
    _print_sync_report(sync_report)
    reports["sync"] = sync_report

    # Phase 9: Security
    sec_report = run_security_diagnostics()
    _print_security_report(sec_report)
    reports["security"] = sec_report

    # Phase 10: UI
    ui_report = run_ui_diagnostics()
    _print_ui_report(ui_report)
    reports["ui"] = ui_report

    reports["cognitive_runtime"] = get_cognitive_diagnostics_snapshot()
    reports["cognitive_fault_regressions"] = run_cognitive_fault_regressions()
    logger.info("Full diagnostics suite completed.")

    if write_aggregate_log:
        _log_full_diagnostics_summary(reports)

    return reports


# ============================
# PHASE X: SarahNet / MCP Diagnostics + Self-Repair (v9.0.0)
# ============================

def run_sarahnet_mcp_diagnostics(
    base_url: str | None = None,
    from_node: str | None = None,
    to_node: str | None = None,
    send_file: str | None = None,
    timeout_s: float = 15.0,
) -> dict:
    """
    Run the unified SarahNet diagnostics suite (ping/rendezvous/message/file/signal/telecom-signaling).
    This is *signaling only* for telecom. Real media is P2P (WebRTC), broker relays envelopes.

    Returns a report dict.
    """
    report: dict = {"ok": False, "steps": [], "errors": []}

    try:
        import SarahMemoryGlobals as config  # source of truth
        default_base = getattr(config, "NETWORK_HUB_BASE", "https://api.sarahmemory.com")
        default_from = getattr(config, "NODE_ID", getattr(config, "LOCAL_NODE_ID", "LocalNode"))
    except Exception:
        default_base = "https://api.sarahmemory.com"
        default_from = "LocalNode"

    base = (base_url or default_base).strip().rstrip("/")
    a = (from_node or default_from).strip()
    b = (to_node or "CloudServerNode").strip()

    try:
        import SarahNetMCP_Diagnostics as SND  # unified test module
        report = SND.run_all(base=base, a=a, b=b, send_file=send_file, timeout=timeout_s)
        return report
    except Exception as e:
        report["ok"] = False
        report["errors"].append(f"import_or_run_failed:{e}")
        try:
            logger.exception("SarahNet MCP diagnostics failed")
        except Exception:
            pass
        return report


def run_sarahnet_api_self_repair() -> dict:
    """
    Lightweight SarahNet / API self-repair:

    - Ensures key directories exist under DATA_DIR (reports, network)
    - Writes a timestamped self-repair report for later harvesting
    - Attempts a safe import of api/server/app.py to surface tracebacks early
    """
    report: dict = {"ok": True, "ts": time.time(), "steps": [], "errors": []}

    try:
        import SarahMemoryGlobals as config
        base_dir = Path(getattr(config, "BASE_DIR", Path.cwd()))
        data_dir = Path(getattr(config, "DATA_DIR", base_dir / "data"))
        api_dir = Path(getattr(config, "API_DIR", base_dir / "api"))
        report["base_dir"] = os.fspath(base_dir)
        report["data_dir"] = os.fspath(data_dir)
        report["api_dir"] = os.fspath(api_dir)
    except Exception as e:
        report["ok"] = False
        report["errors"].append(f"globals_import_failed:{e}")
        return report

    # Ensure directories
    try:
        (data_dir / "network").mkdir(parents=True, exist_ok=True)
        (data_dir / "reports" / "v800").mkdir(parents=True, exist_ok=True)
        report["steps"].append("dirs_ok")
    except Exception as e:
        report["ok"] = False
        report["errors"].append(f"mkdir_failed:{e}")

    # Verify appnet privacy tables exist (best-effort hint only; broker owns schema)
    try:
        meta_db = Path(getattr(config, "META_DB_PATH", data_dir / "memory" / "datasets" / "meta.db"))
        if meta_db.exists():
            con = sqlite3.connect(os.fspath(meta_db))
            cur = con.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {r[0] for r in cur.fetchall()}
            needed = {"net_privacy", "net_blocks"}
            missing = sorted(list(needed - tables))
            con.close()
            if missing:
                report["steps"].append(f"missing_tables:{','.join(missing)}")
            else:
                report["steps"].append("privacy_tables_ok")
        else:
            report["steps"].append("meta_db_missing")
    except Exception as e:
        report["steps"].append("privacy_tables_check_failed")
        report["errors"].append(str(e))

    # Read and parse API source without executing its import-time code.
    try:
        import ast
        app_py = api_dir / 'server' / 'app.py'
        if app_py.is_file() and not app_py.is_symlink() and app_py.stat().st_size <= 4 * 1024 * 1024:
            with app_py.open('r', encoding='utf-8') as handle:
                source = handle.read(4 * 1024 * 1024 + 1)
            ast.parse(source, filename=str(app_py))
            report['steps'].append('app_py_ast_parse_ok_no_execution')
        else:
            report['ok'] = False
            report['errors'].append('app_py_missing_or_untrusted')
    except Exception as exc:
        report['ok'] = False
        report['errors'].append('app_py_parse_failed:' + str(exc)[:160])


    # Persist report
    try:
        out = data_dir / "reports" / "v800" / "selfrepair_last.json"
        if out.is_symlink():
            raise RuntimeError('self_repair_report_symlink_denied')
        with out.open('w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        report["steps"].append(f"wrote_report:{out}")
    except Exception:
        pass

    return report


def diagnostics_menu() -> None:
    """
    Text-based diagnostics UI.

    Invoked when running:
        python SarahMemoryDiagnostics.py
    with no arguments.
    """
    while True:
        print("\n===========================")
        print(" SarahMemory Diagnostics")
        print("===========================")
        print("1) Run Full System Diagnostics")
        print("2) Database Diagnostics")
        print("3) UI Diagnostics")
        print("4) API Diagnostics")
        print("5) Network Diagnostics")
        print("6) Hardware Diagnostics")
        print("7) Cloud Sync Diagnostics")
        print("8) Security Diagnostics")
        print("9) Run & Log FULL Diagnostics")
        print("10) SarahNet / API Self-Repair (paths + broker sanity)")
        print("11) SarahNet MCP Diagnostics (IM + file + signaling + telecom stub)")
        print("0) Exit")
        choice = input("Select option: ").strip()
        if choice == "0":
            print("Exiting diagnostics.")
            break
        elif choice == "1":
            print("\n[Full] Running core self-check + system + network + API...")
            base = run_self_check()
            _ = base  # unused variable in this summary
            sys_report = run_system_diagnostics()
            net_report = run_network_diagnostics()
            api_report = run_api_diagnostics()
            _print_system_report(sys_report)
            _print_network_report(net_report)
            _print_api_report(api_report)
        elif choice == "2":
            print("\n[DB] Running database diagnostics...")
            diag = DatabaseDiagnosticsSuperTask()
            db_report = diag.run()
            _print_database_report(db_report)
        elif choice == "3":
            print("\n[UI] Running WebUI bridge + UI/JS diagnostics...")
            w_report = run_webui_bridge_diagnostics()
            _print_webui_bridge_report(w_report)
            ui_report = run_ui_diagnostics()
            _print_ui_report(ui_report)
        elif choice == "4":
            print("\n[API] Running API diagnostics...")
            api_report = run_api_diagnostics()
            _print_api_report(api_report)
        elif choice == "5":
            print("\n[NET] Running network diagnostics...")
            net_report = run_network_diagnostics()
            _print_network_report(net_report)
        elif choice == "6":
            print("\n[HW] Running hardware diagnostics...")
            hw_report = run_hardware_diagnostics()
            _print_hardware_report(hw_report)
        elif choice == "7":
            print("\n[SYNC] Running cloud sync diagnostics...")
            sync_report = run_sync_diagnostics()
            _print_sync_report(sync_report)
        elif choice == "8":
            print("\n[SEC] Running security diagnostics...")
            sec_report = run_security_diagnostics()
            _print_security_report(sec_report)
        elif choice == "10":
            print("\n[SarahNet] Running SarahNet / API self-repair...")
            rep = run_sarahnet_api_self_repair()
            print(json.dumps(rep, indent=2))
        elif choice == "11":
            print("\n[SarahNet] Running unified SarahNet MCP diagnostics...")
            try:
                import SarahMemoryGlobals as config
                default_base = getattr(config, "NETWORK_HUB_BASE", "https://api.sarahmemory.com")
                default_from = getattr(config, "NODE_ID", getattr(config, "LOCAL_NODE_ID", "LocalNode"))
            except Exception:
                default_base = "https://api.sarahmemory.com"
                default_from = "LocalNode"

            base = input(f"Broker base URL [{default_base}]: ").strip() or default_base
            a = input(f"FROM node_id [{default_from}]: ").strip() or default_from
            b = input("TO node_id [CloudServerNode]: ").strip() or "CloudServerNode"
            fpath = input("Optional file path to send (blank=none): ").strip() or None
            rep = run_sarahnet_mcp_diagnostics(base_url=base, from_node=a, to_node=b, send_file=fpath)
            print(json.dumps(rep, indent=2))

        elif choice == "9":
            print("\n[FULL+LOG] Running full diagnostics and logging summary...")
            _ = run_full_diagnostics_suite(write_aggregate_log=True)
        else:
            print("Invalid choice, please select 0-11.")

# [PATCH v7.7.2] Embedding pipeline diagnostic
def run_embedding_pipeline_check(sample_text: str = "What is your name?") -> dict:
    report = {"ok": False, "steps": []}
    try:
        from SarahMemoryDatabase import embed_and_store_dataset_sentences, vector_search
        report["steps"].append("Loaded DB embedding/search functions.")
        try:
            embed_and_store_dataset_sentences()
            report["steps"].append("Called embed_and_store_dataset_sentences()")
        except Exception as e:
            report["steps"].append(f"Embedding call failed or skipped: {e}")
        try:
            results = vector_search(sample_text, top_n=3) or []
            report["steps"].append(f"vector_search returned {len(results)} candidates.")
            report["ok"] = bool(results)
        except Exception as e:
            report["steps"].append(f"vector_search failed: {e}")
    except Exception as e:
        report["steps"].append(f"DB import failed: {e}")
    logger.info("[EMBED DIAG] " + " | ".join(map(str, report["steps"])))
    return report



if __name__ == '__main__':
    args = sys.argv[1:]
    if args:
        cmd = (args[0] or "").lower()

        if cmd in ("webui", "webui-diag", "webui-diagnostics"):
            logger.info("Running WebUI bridge diagnostics (SuperTask Phase 1)...")
            print("=== Web UI Bridge Diagnostics (app.py + app.js) ===")
            report = run_webui_bridge_diagnostics()
            _print_webui_bridge_report(report)
            if report.get("ok"):
                logger.info("WebUI bridge diagnostics completed: OK")
            else:
                logger.warning("WebUI bridge diagnostics completed with issues.")

        elif cmd in ("webui2", "webui-net", "webui-network"):
            logger.info("Running WebUI network/HTTPS diagnostics (SuperTask Phase 2)...")
            print("=== Web UI Network Diagnostics (browser → GoogieHost → PythonAnywhere) ===")
            report = run_webui_network_diagnostics()
            _print_webui_network_report(report)
            if report.get("ok"):
                logger.info("WebUI network diagnostics completed: OK")
            else:
                logger.warning("WebUI network diagnostics completed with issues.")

        elif cmd in ("database", "db", "db-diag", "db-diagnostics"):
            logger.info("Running Database connectivity diagnostics (SuperTask Phase 3)...")
            print("=== Database Connectivity Diagnostics (SQLite + Cloud MySQL) ===")
            diag = DatabaseDiagnosticsSuperTask()
            report = diag.run()
            _print_database_report(report)
            if report.get("ok"):
                logger.info("Database diagnostics completed: OK")
            else:
                logger.warning("Database diagnostics completed with issues.")

        elif cmd in ("api", "api-diag", "api-diagnostics"):
            logger.info("Running API diagnostics (SuperTask Phase 4)...")
            print("=== API Diagnostics (/api/health + /api/chat) ===")
            report = run_api_diagnostics()
            _print_api_report(report)
            if report.get("ok"):
                logger.info("API diagnostics completed: OK")
            else:
                logger.warning("API diagnostics completed with issues.")

        elif cmd in ("hardware", "hw", "hardware-diag", "hardware-diagnostics"):
            logger.info("Running hardware diagnostics (SuperTask Phase 5)...")
            print("=== Hardware Diagnostics (audio, webcam, GPU, USB) ===")
            report = run_hardware_diagnostics()
            _print_hardware_report(report)
            if report.get("ok"):
                logger.info("Hardware diagnostics completed: OK")
            else:
                logger.warning("Hardware diagnostics completed with issues.")

        elif cmd in ("system", "sys", "os", "system-diag", "system-diagnostics"):
            logger.info("Running system diagnostics (SuperTask Phase 6)...")
            print("=== System Diagnostics (OS/Python/resources) ===")
            report = run_system_diagnostics()
            _print_system_report(report)
            if report.get("ok"):
                logger.info("System diagnostics completed: OK")
            else:
                logger.warning("System diagnostics completed with issues.")

        elif cmd in ("network", "net", "network-diag", "network-diagnostics"):
            logger.info("Running network environment diagnostics (SuperTask Phase 7)...")
            print("=== Network Diagnostics (DNS, connectivity, SSL, ports) ===")
            report = run_network_diagnostics()
            _print_network_report(report)
            if report.get("ok"):
                logger.info("Network diagnostics completed: OK")
            else:
                logger.warning("Network diagnostics completed with issues.")

        elif cmd in ("sync", "cloud", "cloud-sync", "sync-diag", "sync-diagnostics"):
            logger.info("Running cloud sync diagnostics (SuperTask Phase 8)...")
            print("=== Cloud Sync Diagnostics (MySQL, SFTP config, CDN) ===")
            report = run_sync_diagnostics()
            _print_sync_report(report)
            if report.get("ok"):
                logger.info("Sync diagnostics completed: OK")
            else:
                logger.warning("Sync diagnostics completed with issues.")

        elif cmd in ("security", "sec", "security-diag", "security-diagnostics"):
            logger.info("Running security diagnostics (SuperTask Phase 9)...")
            print("=== Security Diagnostics (API keys, .env, bind host, crypto keys) ===")
            report = run_security_diagnostics()
            _print_security_report(report)
            if report.get("ok"):
                logger.info("Security diagnostics completed: OK")
            else:
                logger.warning("Security diagnostics completed with issues.")

        elif cmd in ("ui", "ui-diag", "ui-diagnostics"):
            logger.info("Running UI/JS diagnostics (SuperTask Phase 10)...")
            print("=== UI / JS Diagnostics (index.html, app.js, CSS) ===")
            w_report = run_webui_bridge_diagnostics()
            _print_webui_bridge_report(w_report)
            ui_report = run_ui_diagnostics()
            _print_ui_report(ui_report)
            if w_report.get("ok") and ui_report.get("ok"):
                logger.info("UI diagnostics completed: OK")
            else:
                logger.warning("UI diagnostics completed with issues.")

        elif cmd in ("full", "all", "full-diag", "full-diagnostics"):
            _ = run_full_diagnostics_suite(write_aggregate_log=True)

        elif cmd in ("phase-b", "phaseb", "context-mesh", "core-b"):
            logger.info("Running Phase B context/mesh/agent diagnostics...")
            print("=== Phase B Diagnostics (Context / Mesh / Agent) ===")
            report = run_context_mesh_agent_diagnostics()
            _print_context_mesh_agent_report(report)
            if report.get("ok"):
                logger.info("Phase B diagnostics completed: OK")
            else:
                logger.warning("Phase B diagnostics completed with issues.")

        else:
            print(f"Unknown diagnostics command: {cmd!r}")
            print("Run without arguments to open the interactive diagnostics menu.")
    else:
        # No arguments => show interactive diagnostics menu
        diagnostics_menu()

# =============================================================================
# SARAH_REM_DIAGNOSTICS_LANE_V1
# Lightweight diagnostics for REM Sleep gating. Does not run network pings or
# full heavy diagnostics unless explicitly requested elsewhere.
# =============================================================================

def rem_diagnostics_snapshot(snapshot: dict | None = None) -> dict:
    """Return a fast, non-destructive health snapshot for REM Sleep."""
    started = time.time()
    report = {
        "ok": True,
        "lane": "diagnostics",
        "ts": datetime.now().isoformat(),
        "heavy_checks": False,
        "network_probe": False,
        "system": {
            "platform": platform.system(),
            "release": platform.release(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "duration_ms": 0,
    }
    try:
        report["db_health"] = get_db_health_summary()
    except Exception as exc:
        report["db_health"] = {"status": "error", "error": str(exc)}
    try:
        report["driver_registry_health"] = get_driver_registry_health()
    except Exception as exc:
        report["driver_registry_health"] = {"available": False, "error": str(exc)}
    try:
        report["response_memory_schema"] = _get_response_layer_schema_report()
    except Exception as exc:
        report["response_memory_schema"] = {"available": False, "error": str(exc)}
    try:
        if snapshot:
            report["rem_policy"] = (snapshot.get("policy") or {}) if isinstance(snapshot, dict) else {}
    except Exception:
        pass
    report["duration_ms"] = int((time.time() - started) * 1000)
    return report


# ---------------------------------------------------------------------------
# V10/V9F SelfAware hard-evidence thermal witness
# ---------------------------------------------------------------------------
def _sm_v9f_diag_safe_float(value):
    try:
        if value in (None, "", [], {}, "N/A", "n/a"):
            return None
        if isinstance(value, str):
            m = re.search(r"-?\d+(?:\.\d+)?", value.replace("°", ""))
            if not m:
                return None
            f = float(m.group(0))
            if "f" in value.lower() and "c" not in value.lower():
                f = (f - 32.0) * 5.0 / 9.0
        else:
            f = float(value)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        # ACPI often reports tenths Kelvin.
        if f > 1000.0:
            f = (f / 10.0) - 273.15
        if f < -100.0 or f > 250.0:
            return None
        return round(f, 2)
    except Exception:
        return None


def _sm_v9f_diag_component(name="", label="", requested=""):
    text = f"{name} {label}".lower()
    if any(x in text for x in ("gpu", "nvidia", "radeon", "amdgpu", "graphics", "video")):
        return "gpu", "direct_gpu_sensor", "HIGH", True
    if any(x in text for x in ("cpu package", "package id", "coretemp", "k10temp", "zenpower", "tctl", "tdie", "cpu core", "core #", "core 0", "core 1", "core 2", "core 3", "core 4", "core 5", "core 6", "core 7")):
        return "cpu", "direct_cpu_sensor", "HIGH", True
    if any(x in text for x in ("cpu", "processor", "socket", "cputin")):
        return "cpu", "motherboard_cpu_sensor", "MEDIUM_HIGH", False
    if any(x in text for x in ("motherboard", "mainboard", "baseboard", "asus", "sabertooth", "nct", "it87", "systin", "vrm", "chipset", "pch", "acpi", "acpitz", "thermalzone", "thermal zone")):
        return "motherboard", "motherboard_thermal_sensor", "MEDIUM", False
    if any(x in text for x in ("nvme", "ssd", "hdd", "disk", "drive", "smart")):
        return "drive", "drive_thermal_sensor", "MEDIUM_HIGH", True
    if "battery" in text:
        return "battery", "battery_thermal_sensor", "MEDIUM", True
    if any(x in text for x in ("motor", "servo", "actuator", "controller")):
        return "motor_controller", "motor_controller_sensor", "MEDIUM", True
    if any(x in text for x in ("ambient", "room", "inlet", "exhaust", "environment")):
        return "ambient", "ambient_sensor", "MEDIUM", True
    return "unknown", "unmapped_thermal_zone", "LOW", False


def _sm_v9f_diag_candidate(component, temp_c, *, label, source_type, source_family, confidence="MEDIUM", direct=False, raw=None):
    return {
        "component": str(component or "unknown"),
        "temperature_c": _sm_v9f_diag_safe_float(temp_c),
        "label": str(label or "")[:240],
        "source_type": str(source_type or "thermal_sensor"),
        "source_family": str(source_family or "SarahMemoryDiagnostics"),
        "confidence": str(confidence or "MEDIUM"),
        "direct": bool(direct),
        "raw": raw if raw is not None else None,
    }


def _sm_v9f_diag_item_temp(item):
    if not isinstance(item, dict):
        return item
    for key in ("temperature_c", "temp_c", "current", "Current", "value", "Value", "SensorValue", "CurrentTemperature"):
        if key in item and item.get(key) not in (None, "", [], {}):
            return item.get(key)
    return None


def _sm_v9f_diag_candidates_from_any(raw, *, source_family="diagnostics", source_name="", requested=""):
    out = []
    try:
        if isinstance(raw, dict):
            for key, comp, stype, conf, direct in (
                ("cpu_temp_c", "cpu", "direct_cpu_sensor", "HIGH", True),
                ("gpu_temp_c", "gpu", "direct_gpu_sensor", "HIGH", True),
                ("motherboard_temp_c", "motherboard", "motherboard_thermal_sensor", "MEDIUM", False),
                ("board_temp_c", "motherboard", "motherboard_thermal_sensor", "MEDIUM", False),
            ):
                if raw.get(key) not in (None, "", [], {}):
                    out.append(_sm_v9f_diag_candidate(comp, raw.get(key), label=key, source_type=stype, source_family=source_family, confidence=conf, direct=direct, raw=raw))
            # Single sensor object.
            if any(k in raw for k in ("CurrentTemperature", "InstanceName", "SensorType", "Name", "Identifier", "Value")):
                st = str(raw.get("SensorType") or raw.get("sensor_type") or "").lower()
                if not st or "temp" in st or "temperature" in st:
                    label = str(raw.get("Name") or raw.get("Identifier") or raw.get("InstanceName") or raw.get("label") or source_name or "sensor")
                    comp, source_type, conf, direct = _sm_v9f_diag_component(source_name, label, requested)
                    temp = _sm_v9f_diag_item_temp(raw)
                    if temp not in (None, "", [], {}):
                        out.append(_sm_v9f_diag_candidate(comp, temp, label=label, source_type=source_type, source_family=source_family, confidence=conf, direct=direct, raw=raw))
            for group, entries in raw.items():
                if isinstance(entries, list):
                    for idx, item in enumerate(entries):
                        if isinstance(item, dict):
                            label = str(item.get("label") or item.get("name") or item.get("Name") or item.get("Identifier") or f"sensor_{idx}")
                            comp, source_type, conf, direct = _sm_v9f_diag_component(str(group), label, requested)
                            temp = _sm_v9f_diag_item_temp(item)
                            if temp not in (None, "", [], {}):
                                out.append(_sm_v9f_diag_candidate(comp, temp, label=f"{group}:{label}", source_type=source_type, source_family=source_family, confidence=conf, direct=direct, raw=item))
                        else:
                            temp = _sm_v9f_diag_safe_float(item)
                            if temp is not None:
                                comp, source_type, conf, direct = _sm_v9f_diag_component(str(group), "", requested)
                                out.append(_sm_v9f_diag_candidate(comp, temp, label=str(group), source_type=source_type, source_family=source_family, confidence=conf, direct=direct, raw=item))
                elif isinstance(entries, dict):
                    out.extend(_sm_v9f_diag_candidates_from_any(entries, source_family=f"{source_family}.{group}", source_name=str(group), requested=requested))
        elif isinstance(raw, list):
            for idx, item in enumerate(raw):
                out.extend(_sm_v9f_diag_candidates_from_any(item, source_family=f"{source_family}[{idx}]", source_name=source_name, requested=requested))
    except Exception:
        pass
    clean=[]; seen=set()
    for c in out:
        if c.get("temperature_c") is None:
            continue
        key=(c.get("component"), c.get("temperature_c"), c.get("source_type"), c.get("label"), c.get("source_family"))
        if key in seen:
            continue
        seen.add(key); clean.append(c)
    return clean


def _sm_v9f_diag_run_json_command(cmd, timeout=8):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0 and (res.stdout or "").strip():
            return json.loads(res.stdout)
    except Exception:
        pass
    return None


def _sm_v9f_diag_powershell_json(script, timeout=8):
    try:
        if platform.system().lower() != "windows":
            return None
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            return None
        return _sm_v9f_diag_run_json_command([ps, "-NoProfile", "-Command", script], timeout=timeout)
    except Exception:
        return None


def _sm_v9f_diag_requested_component(claim="", requested_component=""):
    low = str(requested_component or claim or "").lower()
    if "cpu" in low or "processor" in low:
        return "cpu"
    if "gpu" in low or "graphics" in low or "video card" in low:
        return "gpu"
    if "motherboard" in low or "mainboard" in low or "board" in low or "chipset" in low or "vrm" in low:
        return "motherboard"
    if "drive" in low or "disk" in low or "ssd" in low or "hdd" in low or "nvme" in low:
        return "drive"
    if "battery" in low:
        return "battery"
    if "motor" in low or "servo" in low or "controller" in low:
        return "motor_controller"
    if "ambient" in low or "room" in low or "environment" in low:
        return "ambient"
    return "body_thermal"


def _sm_v9f_diag_select(candidates, requested):
    def score(c):
        comp=str(c.get("component") or "").lower(); st=str(c.get("source_type") or "").lower(); conf=str(c.get("confidence") or "").upper(); s=0
        if comp == requested: s += 120
        if requested == "cpu" and st == "direct_cpu_sensor": s += 90
        if requested == "cpu" and st == "motherboard_cpu_sensor": s += 75
        if requested == "gpu" and st == "direct_gpu_sensor": s += 90
        if requested == "body_thermal" and comp != "unknown": s += 40
        if c.get("direct"): s += 25
        if conf == "HIGH": s += 20
        elif conf == "MEDIUM_HIGH": s += 15
        elif conf == "MEDIUM": s += 8
        return s
    valid=[c for c in candidates if c.get("temperature_c") not in (None, "")]
    if not valid:
        return None
    best=sorted(valid,key=score,reverse=True)[0]
    if score(best) <= 0:
        return None
    if requested != "body_thermal" and str(best.get("component") or "").lower() != requested:
        if not (requested == "cpu" and str(best.get("source_type") or "") == "motherboard_cpu_sensor"):
            return None
    return best


def collect_thermal_hard_evidence(requested_component="body_thermal", claim="", include_raw=False):
    """Read-only hard-evidence thermal witness for SelfAware Supreme Appeals.

    Cross-platform and fail-soft. This function never changes system state; it only
    gathers sensor candidates from available telemetry providers and labels their
    confidence/source so appself/CognitiveTriforce/SMGET can decide what may be claimed.
    """
    requested = _sm_v9f_diag_requested_component(claim, requested_component)
    candidates=[]; sources_checked=[]; errors=[]
    try:
        import SarahMemoryHi as _Hi
        fn=getattr(_Hi,"get_boot_environment_snapshot",None)
        if callable(fn):
            try:
                snap=fn(force_refresh=False, refresh_reason="diagnostics_thermal_hard_evidence", persist=True) or {}
            except TypeError:
                snap=fn(force_refresh=False, refresh_reason="diagnostics_thermal_hard_evidence") or {}
            sources_checked.append("SarahMemoryHi.get_boot_environment_snapshot")
            candidates.extend(_sm_v9f_diag_candidates_from_any(snap, source_family="SarahMemoryHi.boot_environment", requested=requested))
        fn=getattr(_Hi,"get_thermal_info",None)
        if callable(fn):
            val=fn()
            sources_checked.append("SarahMemoryHi.get_thermal_info")
            candidates.extend(_sm_v9f_diag_candidates_from_any(val, source_family="SarahMemoryHi.get_thermal_info", requested=requested))
    except Exception as exc:
        errors.append(f"SarahMemoryHi:{type(exc).__name__}:{exc}")
    try:
        import psutil
        temps=psutil.sensors_temperatures(fahrenheit=False) or {}
        sources_checked.append("psutil.sensors_temperatures")
        candidates.extend(_sm_v9f_diag_candidates_from_any(temps, source_family="psutil.sensors_temperatures", requested=requested))
    except Exception as exc:
        errors.append(f"psutil:{type(exc).__name__}:{exc}")
    if platform.system().lower() == "windows":
        for ns in ("root/LibreHardwareMonitor", "root/OpenHardwareMonitor"):
            data = _sm_v9f_diag_powershell_json(f"Get-CimInstance -Namespace {ns} -ClassName Sensor | Where-Object {{$_.SensorType -eq 'Temperature'}} | Select-Object Name,Identifier,SensorType,Value | ConvertTo-Json -Depth 6", timeout=8)
            sources_checked.append(f"windows.{ns}.Sensor")
            if data not in (None, {}, []):
                candidates.extend(_sm_v9f_diag_candidates_from_any(data, source_family=f"windows.{ns}.Sensor", requested=requested))
        data = _sm_v9f_diag_powershell_json("Get-CimInstance -Namespace root/wmi MSAcpi_ThermalZoneTemperature | Select-Object CurrentTemperature,InstanceName | ConvertTo-Json -Depth 4", timeout=8)
        sources_checked.append("windows.MSAcpi_ThermalZoneTemperature")
        if data not in (None, {}, []):
            candidates.extend(_sm_v9f_diag_candidates_from_any(data, source_family="windows.MSAcpi_ThermalZoneTemperature", requested=requested))
    if platform.system().lower() == "linux":
        if shutil.which("sensors"):
            data=_sm_v9f_diag_run_json_command(["sensors","-j"], timeout=8)
            sources_checked.append("linux.sensors -j")
            if data not in (None, {}, []):
                candidates.extend(_sm_v9f_diag_candidates_from_any(data, source_family="linux.sensors_json", requested=requested))
        try:
            from pathlib import Path as _Path
            zones=[]
            for z in sorted(_Path('/sys/class/thermal').glob('thermal_zone*'))[:80]:
                try:
                    label=(z/'type').read_text(errors='ignore').strip()
                    temp=(z/'temp').read_text(errors='ignore').strip()
                    zones.append({'Name':label,'Value':float(temp)/1000.0,'SensorType':'Temperature','Identifier':str(z)})
                except Exception:
                    pass
            sources_checked.append("linux.sysfs_thermal_zones")
            candidates.extend(_sm_v9f_diag_candidates_from_any(zones, source_family="linux.sysfs_thermal_zones", requested=requested))
        except Exception as exc:
            errors.append(f"linux_sysfs:{type(exc).__name__}:{exc}")
    selected=_sm_v9f_diag_select(candidates, requested)
    direct=[]; indirect=[]; related=[]
    for c in candidates:
        comp=str(c.get('component') or '').lower()
        row={k:v for k,v in c.items() if include_raw or k!='raw'}
        if comp == requested or (requested=='cpu' and str(c.get('source_type'))=='motherboard_cpu_sensor'):
            if c.get('direct'): direct.append(row)
            else: indirect.append(row)
        else:
            related.append(row)
    missing=[]
    if requested=='cpu' and not direct: missing.append('direct_cpu_thermal_probe_or_package_sensor')
    if requested=='cpu' and not selected: missing.append('mapped_motherboard_cpu_related_sensor')
    return {
        'packet_type':'SelfAwareHardEvidencePacket',
        'version':'V10_V9F',
        'witness':'SarahMemoryDiagnostics.collect_thermal_hard_evidence',
        'evidence_domain':'thermal',
        'requested_component':requested,
        'requested_metric':'temperature',
        'selected_reading': ({k:v for k,v in selected.items() if include_raw or k!='raw'} if isinstance(selected, dict) else {}),
        'direct_evidence':direct[:16],
        'indirect_evidence':indirect[:16],
        'related_evidence':related[:16],
        'missing_evidence':missing,
        'sensor_candidates':[({k:v for k,v in c.items() if include_raw or k!='raw'}) for c in candidates[:36]],
        'sources_checked':sources_checked,
        'errors':errors[:12],
        'sensor_binding_status':('direct_confirmed' if selected and selected.get('direct') else ('indirect_candidate' if selected else 'unmapped_or_unavailable')),
        'confidence': (selected.get('confidence') if isinstance(selected, dict) else 'NONE'),
        'null_is_evidence':True,
        'read_only':True,
        'action_taken':False,
    }


# ---------------------------------------------------------------------------
# Semantic Memory Hygiene Diagnostics - v9.0.0
# ---------------------------------------------------------------------------
def run_database_poison_diagnostics(max_rows: int = 5000) -> dict:
    """Read-only QA cache poison report.

    This does not delete, quarantine, vacuum, reindex, or write. It is intended
    to tell the operator whether fast-answer cache rows contain policy/failure
    text, paper blobs, or wrong-topic answers before cleanup is approved.
    """
    report = {
        "ok": True,
        "mode": "read_only",
        "component": "semantic_memory_hygiene",
        "checked_rows": 0,
        "poison_count": 0,
        "poisoned": [],
        "errors": [],
        "timestamp": datetime.now().isoformat(),
    }
    try:
        import SarahMemoryCleanup as _SMCleanup  # type: ignore
        scan = _SMCleanup.scan_poisoned_qa_cache(max_rows=max_rows)
        if isinstance(scan, dict):
            report.update({
                "checked_rows": scan.get("checked_rows", 0),
                "poison_count": scan.get("poison_count", 0),
                "poisoned": scan.get("poisoned", []),
                "errors": scan.get("errors", []),
                "source": "SarahMemoryCleanup.scan_poisoned_qa_cache",
            })
            return report
        report["ok"] = False
        report["errors"].append("scan_poisoned_qa_cache returned non-dict result")
    except Exception as exc:
        report["ok"] = False
        report["errors"].append(str(exc))
    return report


# ====================================================================
# END OF SarahMemoryDiagnostics.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryDiagnostics',
    "version": "v9.1.0a-alpha-sml-0.2",
    "category": 'Diagnostics',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['diagnostics'],
    "supported_missions": ['Conversation', 'Diagnostics', 'Repair'],
    "supported_omega": ['Ω001', 'Ω050', 'Ω090', 'Ω110'],
    "required_authority": ['Diagnostics', 'Read'],
    "priority": 85,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryDiagnostics.py'},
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
        "notes": ["SML adapter present; runtime health not independently measured"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemoryDiagnostics',
        "cognitive_runtime": get_cognitive_diagnostics_snapshot(),
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryDiagnostics', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

# --- SML DIAGNOSTICS SPECIALIZATION START ---
def sml_protocol_diagnostics(core_path=None):
    """Run SML protocol diagnostics and optional bounded organ discovery."""
    from SarahMemorySMLProtocol import get_protocol
    proto = get_protocol()
    if core_path:
        proto.discover_organs(core_path, import_modules=False, max_files=250)
    return proto.diagnostics()
# --- SML DIAGNOSTICS SPECIALIZATION END ---
