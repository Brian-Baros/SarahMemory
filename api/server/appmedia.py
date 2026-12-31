"""--==The SarahMemory Project==--
File: api/server/appmedia.py
Part of the SarahMemory AiOS Governed Cognitive Runtime
Version: v9.0.0
Date: 2026-06-06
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

Purpose: Creative Studio "media broker" endpoints (images/music/video + hybrid outputs)
==============================================================================================

Enterprise intent
- Stand up a stable, cloud-safe API surface for Creative Studio outputs.
- Standardize packaging: job folder + manifest.json + downloadable artifacts.
- Fail-soft: if an optional engine is missing, endpoints remain online.

API contract (high level)
- POST /api/media/job/create
- POST /api/media/job/render
- POST /api/media/job/cancel
- GET  /api/media/job/status?job_id=...
- GET  /api/media/job/download?job_id=...&filename=...
- GET  /api/media/job/manifest?job_id=...
- GET  /api/media/capabilities

Notes
- This module does NOT expose any filesystem outside the export root.
- All job IDs are sanitized to prevent path traversal.
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "api_bridge"
# CATEGORY = "creative_media_operations"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "api_server"
# API_DOMAIN = "media"
# HARDWARE_DOMAIN = "filesystem_audio_video_gpu_optional"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "media_broker_api"
# FAMILY = "creative_studios"
# GOVERNANCE_LEVEL = "bounded"
# AUTONOMOUS_SAFE = False
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-06-06"
# VALIDATION_TIME = "10:11:54"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Creative Studio media broker API under /api/media/* and /api/creative/* for job packaging, render orchestration, manifest/download handling, and fail-soft engine exposure."
# --- SARAHMETA END ---

import base64
import sqlite3
import hashlib
import json
import tempfile
import os
import re
import math
import time
import uuid
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, List

from flask import Blueprint, jsonify, request, send_file


# Read-only, fail-open telemetry adapter: no new runtime import or execution gate.
from contextlib import nullcontext as _theme_nullcontext
import sys as _theme_sys

def _theme_scope(label):
    observe = getattr(_theme_sys.modules.get("SarahMemoryDiagnostics"), "theme_work_scope", None)
    return observe(label) if callable(observe) else _theme_nullcontext()

# ARILE boundary helper. API files emit compact variance signals only; the central
# backend engine remains SarahMemoryARILE.py.
try:
    from SarahMemoryARILE import arile_emit, arile_endpoint_guard
except Exception:  # pragma: no cover
    arile_emit = None  # type: ignore
    arile_endpoint_guard = None  # type: ignore

def _arile_api_emit(failure_type: str, summary: str, severity: float = 0.55, **data):
    try:
        if callable(arile_emit):
            arile_emit(source=f"api.server.{__name__}", kind="api_boundary_variance", failure_type=failure_type, severity=severity, confidence=0.85, risk="high" if severity >= 0.75 else "medium", summary=summary, requires_governance=severity >= 0.75, retention="security_audit" if severity >= 0.75 else "diagnostic", data=data)
    except Exception:
        pass

def _arile_check_request(endpoint_name: str, risk: str = "low") -> str:
    try:
        if callable(arile_endpoint_guard):
            return arile_endpoint_guard(endpoint_name, {"method": getattr(request, "method", ""), "content_length": getattr(request, "content_length", 0) or 0, "remote_addr": getattr(request, "remote_addr", "")}, risk=risk)
    except Exception:
        pass
    return "allow"


# Stable blueprint name (prevents register collisions across reloads)
bp = Blueprint("appmedia_v800", __name__)

# ---------------------------
# Injected by app.py at boot
# ---------------------------
_CONNECT_SQLITE: Optional[Callable[..., Any]] = None
_META_DB: Optional[str] = None
_API_KEY_AUTH_OK: Optional[Callable[[], bool]] = None
_SIGN_OK: Optional[Callable[[bytes, str], bool]] = None

# ---------------------------
# Config / Limits
# ---------------------------
PROJECT_VERSION = os.environ.get("PROJECT_VERSION", "9.0.0")

MAX_PROMPT_CHARS = int(os.environ.get("MEDIA_MAX_PROMPT_CHARS", "12000"))
MAX_INLINE_B64_BYTES = int(os.environ.get("MEDIA_MAX_INLINE_B64_BYTES", str(8 * 1024 * 1024)))  # 8 MB
MAX_EXPORT_BYTES_HINT = int(os.environ.get("MEDIA_MAX_EXPORT_BYTES_HINT", str(256 * 1024 * 1024)))  # 256 MB (hint)

# Export root preference:
# 1) SarahMemoryGlobals.CANVAS_EXPORTS_DIR
# 2) <DATA_DIR>/canvas/exports if SarahMemoryGlobals available
# 3) alongside meta.db as fallback
DEFAULT_EXPORT_SUBDIR = os.environ.get("MEDIA_EXPORT_SUBDIR", "canvas/exports").strip()

# Optional “download token” mechanism (lightweight). If empty, download is open (dev).
DOWNLOAD_TOKEN = (os.environ.get("MEDIA_DOWNLOAD_TOKEN") or "").strip()

# Persistent live-avatar API bridge state.  The bridge presents frames only;
# cognition/state ownership stays in Avatar/Rhythm/UnifiedAvatarController and
# pixel ownership stays in CanvasStudio.
_LIVE_AVATAR_LOCK = threading.RLock()
_LIVE_AVATAR_CONTROLLER: Any = None
_LIVE_AVATAR_CANVAS: Any = None
_AVATAR_EVENT_LOCK = threading.RLock()
_WORLD_SCORE_LOCK = threading.Lock()
_AVATAR_EVENT_STREAM: Any = deque(maxlen=240)

def _live_avatar_runtime() -> Tuple[Any, Any]:
    global _LIVE_AVATAR_CONTROLLER, _LIVE_AVATAR_CANVAS
    with _LIVE_AVATAR_LOCK:
        if _LIVE_AVATAR_CONTROLLER is None:
            from UnifiedAvatarController import UnifiedAvatarController  # type: ignore
            _LIVE_AVATAR_CONTROLLER = UnifiedAvatarController()
        if _LIVE_AVATAR_CANVAS is None:
            from SarahMemoryCanvasStudio import CanvasStudio  # type: ignore
            _LIVE_AVATAR_CANVAS = CanvasStudio()
        return _LIVE_AVATAR_CONTROLLER, _LIVE_AVATAR_CANVAS


def _media_clean_text(value: Any, default: str = "") -> str:
    text = str(value if value is not None else default).strip().replace("\x00", "")
    return text[:500]


def run_avatar_event_packet(
    event: Dict[str, Any],
    *,
    source: str = "api.media.avatar.event",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and apply a governed avatar event packet.

    appmedia owns API presentation/embodiment transport.  It does not decide
    mission truth and does not execute apps, trades, devices, shell, or installs.
    """
    raw_event = dict(event or {})
    meta = dict(meta or {})
    raw_event.setdefault("source", source)
    try:
        from SarahMemorySMLProtocol import sml_build_avatar_event_packet  # type: ignore
        packet = sml_build_avatar_event_packet(raw_event, context={"source": source, **meta})
    except Exception as exc:
        return {"ok": False, "schema": "SarahMemory.api.media.avatar_event.B08", "error": f"sml_avatar_event_packet_failed:{exc}", "execution_authority": False}
    try:
        from SarahMemoryAvatar import apply_sml_avatar_event_packet  # type: ignore
        applied = apply_sml_avatar_event_packet(packet, source=source)
    except Exception as exc:
        applied = {"ok": False, "schema": "SarahMemory.avatar.event_apply.B08", "error": f"avatar_apply_failed:{exc}", "execution_authority": False}
    record = {
        "ok": bool(applied.get("ok")) if isinstance(applied, dict) else False,
        "schema": "SarahMemory.api.media.avatar_event.B08",
        "event_id": f"avevt_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}",
        "ts": _iso(),
        "source": _media_clean_text(source, "unknown"),
        "packet": packet,
        "applied": applied,
        "execution_authority": False,
    }
    with _AVATAR_EVENT_LOCK:
        _AVATAR_EVENT_STREAM.append(record)
    return record


# ---------------------------
# Utilities
# ---------------------------

def _now() -> float:
    return time.time()

def _iso(ts: Optional[float] = None) -> str:
    return datetime.utcfromtimestamp(ts or _now()).isoformat() + "Z"

def _j() -> Dict[str, Any]:
    if getattr(request,"mimetype","")=="multipart/form-data":
        return request.environ.get("sarah.file_payload", {})
    return request.get_json(silent=True) or {}

def _ok(**kw) -> Tuple[Any, int]:
    return jsonify({"ok": True, **kw}), 200

def _err(msg: str, code: int = 400, **kw) -> Tuple[Any, int]:
    return jsonify({"ok": False, "error": msg, **kw}), code

def _body_bytes() -> bytes:
    if getattr(request,"mimetype","")=="multipart/form-data":
        return b""  # Never buffer a file form or treat it as a signed empty body.
    try:
        return request.get_data(cache=True) or b""
    except Exception:
        return b""

def _require_injected() -> bool:
    return bool(_CONNECT_SQLITE and _META_DB)

def _sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def _safe_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"

def _sanitize_job_id(job_id: str) -> str:
    """Hard containment: force job_id into a safe, filename-like token."""
    j = (job_id or "").strip()
    if not j:
        return _safe_id("mediajob")
    j = j.replace("\\", "/")
    j = j.split("/")[-1]
    j = re.sub(r"[^a-zA-Z0-9._-]+", "_", j)
    j = j.replace("..", "_")
    if not j:
        return _safe_id("mediajob")
    return j[:128]

def _sanitize_filename(name: str, default: str) -> str:
    n = (name or "").strip()
    if not n:
        n = default
    n = n.replace("\\", "/").split("/")[-1]
    n = re.sub(r"[^a-zA-Z0-9._-]+", "_", n)
    n = n.replace("..", "_")
    if not n:
        n = default
    return n[:255]

def _ensure_dir(p: str) -> None:
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass

def _get_export_root() -> str:
    # Best-effort: prefer SarahMemoryGlobals if present
    try:
        import SarahMemoryGlobals as SMG  # type: ignore

        d = getattr(SMG, "CANVAS_EXPORTS_DIR", None)
        if d:
            d = os.fspath(d)
            _ensure_dir(d)
            return d

        # fallback to DATA_DIR/canvas/exports
        base_dir = getattr(SMG, "DATA_DIR", None)
        if base_dir:
            root = os.path.join(os.fspath(base_dir), "canvas", "exports")
            _ensure_dir(root)
            return root
    except Exception:
        pass

    # fallback to meta.db directory
    if _META_DB:
        root = os.path.join(os.path.dirname(_META_DB), DEFAULT_EXPORT_SUBDIR)
        _ensure_dir(root)
        return root

    # last-resort: derive from api/server path instead of process cwd
    try:
        here = Path(__file__).resolve()
        root_base = here.parents[2]
    except Exception:
        root_base = Path(os.getcwd()).resolve()
    root = os.path.join(os.fspath(root_base), "data", DEFAULT_EXPORT_SUBDIR)
    _ensure_dir(root)
    return root

def _job_dir(job_id: str) -> str:
    root = _get_export_root()
    jid = _sanitize_job_id(job_id)
    d = os.path.join(root, "jobs", jid)
    _ensure_dir(d)
    return d

def _manifest_path(job_id: str) -> str:
    return os.path.join(_job_dir(job_id), "manifest.json")

def _cancel_path(job_id: str) -> str:
    return os.path.join(_job_dir(job_id), "cancel.requested.json")

def _write_json(path: str, obj: Dict[str, Any]) -> None:
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path), prefix=".media-", delete=False) as f:
            tmp = f.name
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)

def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
            return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}

def _job_cancel_requested(job_id: str) -> bool:
    return os.path.isfile(_cancel_path(job_id))

def _mark_job_cancel_requested(job_id: str, kind: str, req: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    """Persist a governed stop request for a media job.

    The UI may ask for a stop, but this API broker owns the auditable job state.
    Long-running CORE engines are not force-killed here; they see a durable cancel
    marker at safe checkpoints and the manifest/DB stop reporting completion.
    """
    job_id = _sanitize_job_id(job_id)
    marker = {
        "job_id": job_id,
        "kind": kind or "unknown",
        "status": "cancel_requested",
        "reason": (reason or "user_requested_stop")[:500],
        "requested_at": _iso(),
        "execution_authority": False,
        "owner": "appmedia",
    }
    _write_json(_cancel_path(job_id), marker)

    manifest = _read_json(_manifest_path(job_id)) or {
        "job_id": job_id,
        "kind": kind or "unknown",
        "created_at": _iso(),
        "export_root": _get_export_root(),
        "job_dir": _job_dir(job_id),
        "request": req or {},
        "artifacts": [],
        "errors": [],
        "notes": [],
        "version": PROJECT_VERSION,
    }
    manifest["kind"] = manifest.get("kind") or kind or "unknown"
    manifest["status"] = "cancel_requested"
    manifest["updated_at"] = _iso()
    manifest["cancel"] = marker
    notes = list(manifest.get("notes") or [])
    if "cancel_requested" not in notes:
        notes.append("cancel_requested")
    manifest["notes"] = notes
    _write_json(_manifest_path(job_id), manifest)
    _db_upsert_job(job_id, "cancel_requested", manifest.get("kind") or kind or "unknown", req or manifest.get("request") or {}, result={"manifest": "manifest.json", "cancel": marker})
    return marker

def _cancelled_result(job_id: str, kind: str, payload: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest["status"] = "cancelled"
    manifest["updated_at"] = _iso()
    notes = list(manifest.get("notes") or [])
    if "cancelled_before_completion" not in notes:
        notes.append("cancelled_before_completion")
    manifest["notes"] = notes
    _write_json(_manifest_path(job_id), manifest)
    _db_upsert_job(job_id, "cancelled", kind or manifest.get("kind") or "unknown", payload or {}, result={"manifest": "manifest.json", "cancelled": True})
    return {
        "ok": False,
        "success": False,
        "status": "cancelled",
        "error": "job_cancelled",
        "job_id": job_id,
        "manifest": manifest,
        "execution_authority": False,
    }

def _b64d(s: str) -> bytes:
    value = s or ""
    if len(value) > ((MAX_INLINE_B64_BYTES + 2) // 3) * 4:
        raise ValueError("inline_b64_too_large")
    data = base64.b64decode(value.encode("ascii"), validate=True)
    if len(data) > MAX_INLINE_B64_BYTES:
        raise ValueError("inline_b64_too_large")
    return data

def _verify_auth(body: bytes) -> bool:
    """Authentication model (fail-soft for dev)

    Accept either:
      - X-Sarah-Signature verified by injected _SIGN_OK(body, sig)
      - API key verified by injected _API_KEY_AUTH_OK()

    If nothing injected, allow (dev mode).
    """
    sig = (request.headers.get("X-Sarah-Signature") or "").strip()
    if getattr(request,"mimetype","")=="multipart/form-data":
        if sig or "sarah.file_payload" not in request.environ:
            return False
    if sig and _SIGN_OK:
        try:
            return bool(_SIGN_OK(body or b"", sig))
        except Exception:
            return False

    if _API_KEY_AUTH_OK:
        try:
            return bool(_API_KEY_AUTH_OK())
        except Exception:
            return False

    # loopback fallback when no auth verifier is injected
    try:
        remote = str(getattr(request, "remote_addr", "") or "").strip().lower()
        return remote in ("", "127.0.0.1", "::1", "localhost")
    except Exception:
        return False

def _download_allowed() -> bool:
    if not DOWNLOAD_TOKEN:
        return True
    tok = (request.args.get("token") or request.headers.get("X-Sarah-Download-Token") or "").strip()
    return tok == DOWNLOAD_TOKEN

def _send_file_compat(path: str, *, as_attachment: bool, download_name: str, mimetype: str):
    """Compatibility shim for Flask < 2.0 (download_name not supported)."""
    try:
        return send_file(path, as_attachment=as_attachment, download_name=download_name, mimetype=mimetype)
    except TypeError:
        return send_file(path, as_attachment=as_attachment, mimetype=mimetype)

# ---------------------------
# DB: media_jobs
# ---------------------------

def _ensure_tables() -> None:
    if not _require_injected():
        return
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS media_jobs (
                job_id TEXT PRIMARY KEY,
                created_ts REAL,
                updated_ts REAL,
                status TEXT,
                kind TEXT,
                request_json TEXT,
                result_json TEXT,
                error_text TEXT
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_media_jobs_ts ON media_jobs(created_ts)")
        con.commit()
    except Exception:
        try:
            if con:
                con.rollback()
        except Exception:
            pass
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass

def _db_upsert_job(
    job_id: str,
    status: str,
    kind: str,
    req: Dict[str, Any],
    result: Optional[Dict[str, Any]] = None,
    error: str = "",
) -> None:
    if not _require_injected():
        return
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        now = _now()
        cur.execute(
            """
            INSERT INTO media_jobs(job_id, created_ts, updated_ts, status, kind, request_json, result_json, error_text)
            VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(job_id) DO UPDATE SET
                updated_ts=excluded.updated_ts,
                status=excluded.status,
                kind=excluded.kind,
                request_json=excluded.request_json,
                result_json=excluded.result_json,
                error_text=excluded.error_text
            """,
            (
                job_id,
                now,
                now,
                status,
                kind,
                json.dumps(req or {}, ensure_ascii=False),
                json.dumps(result or {}, ensure_ascii=False),
                (error or "")[:20000],
            ),
        )
        con.commit()
    except Exception:
        try:
            if con:
                con.rollback()
        except Exception:
            pass
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass

def _db_get_job(job_id: str) -> Dict[str, Any]:
    job_id = _sanitize_job_id(job_id)

    if not _require_injected():
        m = _read_json(_manifest_path(job_id))
        if m:
            return {"job_id": job_id, "status": m.get("status", "unknown"), "kind": m.get("kind"), "manifest": m}
        return {}

    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "SELECT job_id, created_ts, updated_ts, status, kind, request_json, result_json, error_text FROM media_jobs WHERE job_id=? LIMIT 1",
            (job_id,),
        )
        row = cur.fetchone()
        if not row:
            return {}

        def _get(i, k):
            try:
                return row[k]
            except Exception:
                return row[i]

        out = {
            "job_id": _get(0, "job_id"),
            "created_ts": _get(1, "created_ts"),
            "updated_ts": _get(2, "updated_ts"),
            "status": _get(3, "status"),
            "kind": _get(4, "kind"),
            "request": json.loads(_get(5, "request_json") or "{}"),
            "result": json.loads(_get(6, "result_json") or "{}"),
            "error": _get(7, "error_text") or "",
        }
        return out
    except Exception:
        return {}
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass

# ---------------------------
# Engine adapters (fail-soft)
# ---------------------------

@dataclass
class RenderArtifact:
    role: str
    filename: str
    path: str
    mime: str
    size_bytes: int
    sha256: str

def _probe_engines() -> Dict[str, bool]:
    caps: Dict[str, bool] = {}

    try:
        import SarahMemoryCanvasStudio as _cs  # noqa: F401
        caps["canvas_studio"] = True
    except Exception:
        caps["canvas_studio"] = False

    try:
        import SarahMemoryMusicGenerator as _mg  # noqa: F401
        caps["music_generator"] = True
    except Exception:
        caps["music_generator"] = False

    try:
        import SarahMemoryLyricsToSong as _lts  # noqa: F401
        caps["lyrics_to_song"] = True
    except Exception:
        caps["lyrics_to_song"] = False

    try:
        import SarahMemoryVideoEditorCore as _ve  # noqa: F401
        caps["video_editor_core"] = True
    except Exception:
        caps["video_editor_core"] = False

    return caps

def _write_bytes(path: str, blob: bytes) -> None:
    _ensure_dir(os.path.dirname(path))
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=os.path.dirname(path), prefix=".media-", delete=False) as f:
            tmp = f.name
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)

def _artifact_from_path(role: str, path: str, mime: str) -> RenderArtifact:
    p = os.path.abspath(path)
    try:
        st = os.stat(p)
        size = int(st.st_size)
    except Exception:
        size = 0

    sha = ""
    try:
        with open(p, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
    except Exception:
        sha = ""

    return RenderArtifact(role=role, filename=os.path.basename(p), path=p, mime=mime, size_bytes=size, sha256=sha)


def _artifact_to_dict(artifact: Any) -> Dict[str, Any]:
    if isinstance(artifact, dict):
        return dict(artifact)
    return {
        "role": getattr(artifact, "role", ""),
        "filename": getattr(artifact, "filename", ""),
        "path": getattr(artifact, "path", ""),
        "mime": getattr(artifact, "mime", ""),
        "size_bytes": int(getattr(artifact, "size_bytes", 0) or 0),
        "sha256": getattr(artifact, "sha256", ""),
    }

def _mime_from_ext(filename: str) -> str:
    ext = (filename.rsplit(".", 1)[-1] or "").lower()
    if ext in ("png",):
        return "image/png"
    if ext in ("jpg", "jpeg"):
        return "image/jpeg"
    if ext in ("webp",):
        return "image/webp"
    if ext in ("wav",):
        return "audio/wav"
    if ext in ("mp3",):
        return "audio/mpeg"
    if ext in ("flac",):
        return "audio/flac"
    if ext in ("mp4",):
        return "video/mp4"
    if ext in ("webm",):
        return "video/webm"
    if ext in ("json",):
        return "application/json"
    return "application/octet-stream"

# ---------------------------
# Routes
# ---------------------------

@bp.get("/api/media/ping")
def media_ping():
    return _ok(pong=True, ts=_now(), version=PROJECT_VERSION, service="media-broker")

def _probe_local_vlc() -> Dict[str, Any]:
    """Only expose presence on the local media capability surface; no launch grant."""
    if getattr(request, "remote_addr", "") not in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}:
        return {"available": None, "source": "local_probe_not_available"}
    try:
        from SarahMemorySi import discover_vlc_player
        result = discover_vlc_player()
        return {"available": result.get("available") is True, "source": result.get("source", "unknown")}
    except Exception:
        return {"available": None, "source": "probe_unavailable"}


# C05H-P: exact C05H-O catalog identity. No arbitrary user URL fetch/proxy.
_MEDIA_CATALOG_SHA256 = "73734d7c0314919ea2b9446cf7a829b9b4f2ef4173928c11365b4bd56fd1d83b"
_MEDIA_DISCOVERY_SLOTS = threading.BoundedSemaphore(2)


def _media_catalog_record(index: int, catalog_sha256: str) -> Optional[Dict[str, Any]]:
    if type(index) is not int or not 0 <= index < 3049 or catalog_sha256 != _MEDIA_CATALOG_SHA256:
        return None
    catalog_path = Path(__file__).resolve().parents[2] / "data" / "ui" / "V9_ui_src" / "src" / "components" / "screens" / "media" / "Public_Sources.json"
    try:
        with catalog_path.open("rb") as fh:
            raw = fh.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != _MEDIA_CATALOG_SHA256:
            return None
        records = json.loads(raw)
        if not isinstance(records, list) or len(records) != 3049 or not isinstance(records[index], dict):
            return None
        return records[index]
    except (OSError, ValueError, TypeError):
        return None


def _media_discovery_receipt(index: int, source: str, status: str, count: int, task_id: str) -> Dict[str, Any]:
    try:
        from SarahMemoryLedger import record_governance_receipt
        result = record_governance_receipt(
            "media", "PUBLIC_MEDIA_DISCOVERY", subject_id="catalog:" + str(index),
            task_id=task_id, lane="web", verdict="OBSERVED" if status == "discovered" else "BLOCK",
            risk="low", retention_class="diagnostic",
            payload={"catalog_sha256": _MEDIA_CATALOG_SHA256, "index": index, "status": status, "candidate_count": count},
            summary="Selected public publisher metadata discovery; not a playback or execution grant.",
            metadata={"publisher": source[:160], "status": status, "candidate_count": count, "execution_authority": False},
        )
        return {"recorded": result.get("ok") is True, "receipt_id": result.get("receipt_id", "")}
    except Exception:
        return {"recorded": False, "receipt_id": ""}


@bp.post("/api/media/source/resolve")
def media_source_resolve():
    """Authenticate an explicit source selection, never a general URL fetch."""
    import asyncio
    # Refuse cross-origin browser calls; authenticated clients without Origin use
    # the same injected authentication boundary as other appmedia operations.
    origin = request.headers.get("Origin")
    if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
        return _err("cross_origin_discovery_denied", 403)
    if request.content_length is None or not 1 <= request.content_length <= 512 or not request.is_json:
        return _err("invalid_discovery_request", 400)
    body = _body_bytes()
    if len(body) > 512 or not _verify_auth(body):
        return _err("discovery_not_authorized", 403)
    if _arile_check_request("/api/media/source/resolve", risk="low") != "allow":
        return _err("discovery_guard_denied", 403)
    payload = _j()
    if not isinstance(payload, dict) or set(payload) != {"catalog_index", "catalog_sha256"}:
        return _err("invalid_catalog_selection", 400)
    index = payload.get("catalog_index")
    record = _media_catalog_record(index, payload.get("catalog_sha256"))
    if record is None:
        return _err("catalog_missing_or_mismatch", 409)
    try:
        from SarahMemoryResearch import _external_research_allowed, resolve_public_media_source
        if not _external_research_allowed("web"):
            return _err("external_source_policy_denied", 403)
    except Exception:
        return _err("research_policy_unavailable", 503)
    if not _MEDIA_DISCOVERY_SLOTS.acquire(blocking=False):
        return _err("media_discovery_busy", 429)
    task_id = "media_discovery_" + uuid.uuid4().hex
    try:
        result = asyncio.run(resolve_public_media_source(record))
        if not _external_research_allowed("web"):
            result = {"status": "policy_revoked", "candidates": []}
        status = str(result.get("status") or "discovery_unavailable")
        candidates = result.get("candidates") or []
        receipt = _media_discovery_receipt(index, str(record.get("Source") or ""), status, len(candidates), task_id)
        # The browser must revalidate its policy before attaching any media.
        if not _external_research_allowed("web"):
            return _err("external_source_policy_revoked", 403)
        if candidates and not receipt.get("recorded"):
            return _err("media_discovery_audit_unavailable", 503)
        return _ok(catalog_index=index, catalog_sha256=_MEDIA_CATALOG_SHA256, status=status,
                   publisher=str(record.get("Source") or "")[:160], candidates=candidates,
                   source_url=result.get("source_url", ""), audit=receipt, execution_authority=False,
                   playback_verified=False)
    except Exception:
        return _err("media_discovery_unavailable", 503)
    finally:
        _MEDIA_DISCOVERY_SLOTS.release()


# At most two short-lived in-memory snapshots; the server never accepts a
# client-supplied destination URL or polls channels in the background.
_IPTV_SNAPSHOT_LOCK = threading.Lock()
_IPTV_SNAPSHOTS = deque(maxlen=2)
_IPTV_SNAPSHOT_TTL = 3600


def _iptv_snapshot_store(channels):
    playlist_id = uuid.uuid4().hex
    with _IPTV_SNAPSHOT_LOCK:
        _IPTV_SNAPSHOTS.append((playlist_id, time.monotonic(), channels))
    return playlist_id


def _iptv_snapshot_lookup(playlist_id, index):
    if not isinstance(playlist_id, str) or not re.fullmatch(r"[a-f0-9]{32}", playlist_id) or type(index) is not int or index < 0:
        return None
    with _IPTV_SNAPSHOT_LOCK:
        for key, created, channels in _IPTV_SNAPSHOTS:
            if key == playlist_id and time.monotonic() - created <= _IPTV_SNAPSHOT_TTL and index < len(channels):
                return dict(channels[index])
    return None


def _iptv_request_guard(path):
    origin = request.headers.get("Origin")
    if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
        return _err("cross_origin_discovery_denied", 403)
    if request.content_length is None or not 1 <= request.content_length <= 256 or not request.is_json:
        return _err("invalid_playlist_request", 400)
    body = _body_bytes()
    if len(body) > 256 or not _verify_auth(body):
        return _err("discovery_not_authorized", 403)
    if _arile_check_request(path, risk="low") != "allow":
        return _err("discovery_guard_denied", 403)
    return None


@bp.post("/api/media/iptv/playlist")
def media_iptv_playlist():
    """Explicit load/refresh of a single fixed public M3U catalog; no stream proxy."""
    import asyncio
    denied = _iptv_request_guard("/api/media/iptv/playlist")
    if denied is not None:
        return denied
    if request.get_json(silent=True) != {}:
        return _err("fixed_playlist_only", 400)
    try:
        from SarahMemoryResearch import _external_research_allowed, resolve_public_media_source, _SM_IPTV_MASTER
        if not _external_research_allowed("web"):
            return _err("external_source_policy_denied", 403)
    except Exception:
        return _err("research_policy_unavailable", 503)
    if not _MEDIA_DISCOVERY_SLOTS.acquire(blocking=False):
        return _err("media_discovery_busy", 429)
    try:
        result = asyncio.run(resolve_public_media_source({"Source": "IPTV-org", "Web page": _SM_IPTV_MASTER,
                                                           "Feed URL": _SM_IPTV_MASTER, "Feed format": "m3u"}))
        if not _external_research_allowed("web"):
            return _err("external_source_policy_revoked", 403)
        status = str(result.get("status") or "playlist_unavailable")
        channels = result.get("channels") or []
        if not isinstance(channels, list) or len(channels) > 30000:
            return _err("invalid_playlist_result", 503)
        from SarahMemoryLedger import record_governance_receipt
        receipt = record_governance_receipt(
            "media", "PUBLIC_IPTV_DIRECTORY", subject_id="iptv-org:index.m3u",
            task_id="iptv_directory_" + uuid.uuid4().hex, lane="web",
            verdict="OBSERVED" if status == "loaded" else "BLOCK", risk="low", retention_class="diagnostic",
            payload={"source_url": _SM_IPTV_MASTER, "status": status, "channel_count": len(channels)},
            summary="Public playlist directory only; playback and reuse rights not verified.",
            metadata={"execution_authority": False})
        if not _external_research_allowed("web"):
            return _err("external_source_policy_revoked", 403)
        if not isinstance(receipt, dict) or receipt.get("ok") is not True:
            return _err("media_discovery_audit_unavailable", 503)
        playlist_id = _iptv_snapshot_store(channels) if status == "loaded" and channels else ""
        return _ok(source_url=_SM_IPTV_MASTER, playlist_id=playlist_id, status=status, channels=channels,
                   skipped=result.get("skipped", 0), truncated=result.get("truncated", False),
                   loaded_at=_iso(), audit={"recorded": True, "receipt_id": receipt.get("receipt_id", "")},
                   playback_verified=False, execution_authority=False)
    except Exception:
        return _err("playlist_unavailable", 503)
    finally:
        _MEDIA_DISCOVERY_SLOTS.release()


@bp.post("/api/media/iptv/channel")
def media_iptv_channel():
    """Authorize one selected entry from a recent server-owned playlist snapshot."""
    import asyncio
    denied = _iptv_request_guard("/api/media/iptv/channel")
    if denied is not None:
        return denied
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or set(payload) != {"playlist_id", "index"}:
        return _err("invalid_channel_selection", 400)
    row = _iptv_snapshot_lookup(payload["playlist_id"], payload["index"])
    if not row:
        return _err("playlist_expired_or_channel_missing", 409)
    try:
        from SarahMemoryResearch import _external_research_allowed, resolve_public_media_source
        if not _external_research_allowed("web"):
            return _err("external_source_policy_denied", 403)
    except Exception:
        return _err("research_policy_unavailable", 503)
    if not _MEDIA_DISCOVERY_SLOTS.acquire(blocking=False):
        return _err("media_discovery_busy", 429)
    try:
        result = asyncio.run(resolve_public_media_source({"Source": row["name"], "Feed URL": row["url"],
                                                           "Feed format": "m3u_channel", "kind": row["kind"]}))
        if not _external_research_allowed("web"):
            return _err("external_source_policy_revoked", 403)
        candidates = result.get("candidates") or []
        status = str(result.get("status") or "channel_unavailable")
        from SarahMemoryLedger import record_governance_receipt
        receipt = record_governance_receipt(
            "media", "PUBLIC_IPTV_CHANNEL", subject_id="iptv-org:" + payload["playlist_id"] + ":" + str(payload["index"]),
            task_id="iptv_channel_" + uuid.uuid4().hex, lane="web",
            verdict="OBSERVED" if status == "discovered" and candidates else "BLOCK", risk="low", retention_class="diagnostic",
            payload={"status": status, "channel": row["name"], "candidate_count": len(candidates)},
            summary="Selected playlist entry passed public destination resolution; actual playback not verified.",
            metadata={"execution_authority": False})
        if not _external_research_allowed("web"):
            return _err("external_source_policy_revoked", 403)
        if not isinstance(receipt, dict) or receipt.get("ok") is not True:
            return _err("media_discovery_audit_unavailable", 503)
        return _ok(playlist_id=payload["playlist_id"], index=payload["index"], status=status,
                   candidates=candidates, audit={"recorded": True, "receipt_id": receipt.get("receipt_id", "")},
                   playback_verified=False, execution_authority=False)
    except Exception:
        return _err("channel_unavailable", 503)
    finally:
        _MEDIA_DISCOVERY_SLOTS.release()


# HLS network access is confined to this unprivileged document. No media is
# proxied by CORE; the parent retains its original connect-src policy.
@bp.get("/api/media/hls/player")
def media_hls_player():
    from flask import Response
    try:
        from SarahMemoryResearch import _external_research_allowed
        if not _external_research_allowed("web"):
            return _err("external_source_policy_denied", 403)
    except Exception:
        return _err("research_policy_unavailable", 503)
    # Same-origin navigation only. Opaque sandbox prevents access to UI storage.
    if request.headers.get("Sec-Fetch-Site", "same-origin") not in {"same-origin", "none"}:
        return _err("cross_origin_player_denied", 403)
    if _arile_check_request("/api/media/hls/player", risk="low") != "allow":
        return _err("discovery_guard_denied", 403)
    nonce = uuid.uuid4().hex
    document = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SarahMemory stream player</title><style>html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#000}video{display:block;width:100%;height:100%;object-fit:contain}</style></head><body><video id="player" controls playsinline muted crossorigin="anonymous" preload="none"></video><script nonce="__NONCE__">
(() => {
  "use strict";
  const nonce = document.currentScript.nonce;
  const video = document.getElementById("player");
  const ownerOrigin = location.origin;
  let revision = null, hls = null, closed = false, recovered = false;
  const notify = (status,detail="") => { if (revision !== null) parent.postMessage({type:"sarah-hls-status",revision,status,detail,volume:video.volume,muted:video.muted},ownerOrigin); };
  let rhythmEnabled=false, rhythmTimer=null, rhythmContext=null, rhythmStream=null, rhythmSource=null, rhythmAnalyser=null, rhythmSink=null;
  const rhythmStop=()=>{if(rhythmTimer!==null){clearInterval(rhythmTimer);rhythmTimer=null;}try{rhythmSource?.disconnect();rhythmAnalyser?.disconnect();rhythmSink?.disconnect();rhythmStream?.getTracks().forEach(t=>t.stop());if(rhythmContext)rhythmContext.close().catch(()=>{});}catch{} rhythmContext=rhythmStream=rhythmSource=rhythmAnalyser=rhythmSink=null;};
  const rhythmStart=()=>{
    if(!rhythmEnabled||closed||video.paused||document.hidden||rhythmTimer!==null)return;
    if(typeof video.captureStream!=="function"||typeof AudioContext==="undefined"){notify("rhythm_unavailable");return;}
    try{
      rhythmStream=video.captureStream();if(!rhythmStream.getAudioTracks().length){rhythmStop();notify("rhythm_unavailable");return;}
      rhythmContext=new AudioContext();rhythmSource=rhythmContext.createMediaStreamSource(rhythmStream);rhythmAnalyser=rhythmContext.createAnalyser();rhythmAnalyser.fftSize=1024;rhythmAnalyser.smoothingTimeConstant=.25;
      rhythmSink=rhythmContext.createGain();rhythmSink.gain.value=0;rhythmSource.connect(rhythmAnalyser);rhythmAnalyser.connect(rhythmSink);rhythmSink.connect(rhythmContext.destination);
      rhythmContext.resume().catch(()=>{});
      const bins=new Uint8Array(rhythmAnalyser.frequencyBinCount), gaps=[];let average=0,previous=0,last=0,report=0;
      rhythmTimer=setInterval(()=>{
        if(!rhythmEnabled||closed||video.paused||document.hidden){rhythmStop();return;}
        if(rhythmContext.state!=="running"){if(performance.now()-report>=1500){report=performance.now();notify("rhythm_unavailable");}return;}
        rhythmAnalyser.getByteFrequencyData(bins);const count=Math.max(1,Math.min(bins.length,Math.ceil(180*rhythmAnalyser.fftSize/rhythmContext.sampleRate)));
        let energy=0;for(let i=0;i<count;i++)energy+=bins[i]/255;energy/=count;
        const now=performance.now();average=average*.94+energy*.06;const threshold=Math.max(.10,average*1.25);
        if(energy>threshold&&previous<=threshold&&now-last>=270){const gap=now-last;if(last&&gap>=300&&gap<=1200){gaps.push(Math.round(gap));if(gaps.length>8)gaps.shift();}else gaps.length=0;last=now;}previous=energy;
        if(now-report>=1000){report=now;parent.postMessage({type:"sarah-hls-rhythm",revision,gaps_ms:gaps.slice(),beat_age_ms:last?Math.min(5000,Math.round(now-last)):5000,energy:Math.round(average*1000)/1000},ownerOrigin);}
      },50);
    }catch{rhythmStop();notify("rhythm_unavailable");}
  };
  const valid = raw => {
    if (typeof raw !== "string" || raw.length > 2048 || /[\x00-\x20\x7f\\]/.test(raw)) return false;
    try {const u=new URL(raw); return u.protocol === "https:" && !u.username && !u.password && !u.port && /^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.[a-z][a-z0-9-]*$/i.test(u.hostname) && !/\.(local|localhost|internal|test|invalid|onion)$/i.test(u.hostname);} catch {return false;}
  };
  const shutdown = () => {closed=true;rhythmStop(); if(hls){hls.destroy();hls=null;} video.pause();video.removeAttribute("src");video.load();};
  const play = () => { if(!closed) video.play().catch(() => notify("autoplay_blocked")); };
  video.addEventListener("playing",()=>{notify("playing");rhythmStart();});
  video.addEventListener("pause",()=>{rhythmStop();if(!closed)notify("paused");});
  video.addEventListener("ended",()=>{rhythmStop();notify("paused");});
  video.addEventListener("error",()=>{rhythmStop();if(!closed) notify("playback_error");});
  const resumeRhythm=()=>{if(rhythmEnabled){if(rhythmContext?.state!=="running")rhythmContext?.resume().catch(()=>{});rhythmStart();}};
  video.addEventListener("volumechange",()=>{resumeRhythm();notify("volume_changed");});
  video.addEventListener("pointerdown",resumeRhythm);
  video.addEventListener("keydown",resumeRhythm);
  video.addEventListener("waiting",()=>{rhythmStop();notify("buffering");});
  addEventListener("visibilitychange",()=>{if(document.hidden)rhythmStop();else rhythmStart();});
  addEventListener("pagehide",shutdown,{once:true});
  addEventListener("message",event=>{
    if(event.source!==parent || event.origin!==ownerOrigin || closed) return;
    const msg=event.data;
    if(revision!==null){
      if(!msg||msg.revision!==revision)return;
      if(msg.type==="sarah-hls-rhythm-control"&&typeof msg.enabled==="boolean"){rhythmEnabled=msg.enabled;if(rhythmEnabled)rhythmStart();else rhythmStop();}
      // One bounded display-only frame per request; the opaque sandbox and
      // browser origin-clean rules remain authoritative. No audio or DRM capture.
      if(msg.type==="sarah-hls-display-frame" && Number.isSafeInteger(msg.requestId) && !document.hidden && video.readyState>=2 && video.videoWidth>0 && video.videoHeight>0){
        const now=performance.now();
        if(now-(video._lastMirrorFrame||-1000)>=200){
          video._lastMirrorFrame=now;
          try{
            const canvas=document.createElement("canvas"), scale=Math.min(1,384/video.videoWidth,216/video.videoHeight);
            canvas.width=Math.max(1,Math.floor(video.videoWidth*scale)); canvas.height=Math.max(1,Math.floor(video.videoHeight*scale));
            const ctx=canvas.getContext("2d",{willReadFrequently:true}); ctx.drawImage(video,0,0,canvas.width,canvas.height);
            // getImageData rejects tainted/protected video. Never bypass this.
            const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data;
            parent.postMessage({type:"sarah-hls-display-frame",revision,requestId:msg.requestId,width:canvas.width,height:canvas.height,pixels:pixels.buffer},ownerOrigin,[pixels.buffer]);
            canvas.width=0; canvas.height=0;
          }catch{parent.postMessage({type:"sarah-hls-display-unavailable",revision,requestId:msg.requestId},ownerOrigin);}
        }
      }
      // Presentation controls only. No additional URL or script is accepted.
      if(msg.type==="sarah-hls-control"){
        if(msg.action==="play")play();
        else if(msg.action==="pause")video.pause();
        else if(msg.action==="volume"&&typeof msg.value==="number"&&Number.isFinite(msg.value)&&msg.value>=0&&msg.value<=1)video.volume=msg.value;
        else if(msg.action==="mute"&&typeof msg.value==="boolean")video.muted=msg.value;
      }
      return;
    }
    if(!msg || msg.type!=="sarah-hls-play" || !Number.isSafeInteger(msg.revision) || !valid(msg.url)) return;
    revision=msg.revision;
    notify("buffering");
    // Browser-native HLS first; otherwise use the local Vite asset from the pinned package.
    if(video.canPlayType("application/vnd.apple.mpegurl")){video.src=msg.url;play();return;}
    let asset;
    try { asset = new URL(msg.engine,ownerOrigin); } catch {notify("engine_unavailable");return;}
    if(asset.origin!==ownerOrigin || asset.search || asset.hash || !/^\/assets\/hls(?:\.min)?[-.][A-Za-z0-9_-]+\.js$/.test(asset.pathname)) {notify("engine_unavailable");return;}
    const script=document.createElement("script");script.nonce=nonce;script.src=asset.href;
    script.onerror=()=>notify("engine_unavailable");
    script.onload=()=>{
      if(closed)return;
      const Hls=window.Hls;
      if(!Hls || !Hls.isSupported()){notify("unsupported");return;}
      try {
        hls=new Hls({enableWorker:false,maxBufferLength:20,maxMaxBufferLength:60,backBufferLength:10,emeEnabled:false,
          xhrSetup:(xhr,url)=>{if(closed || !valid(url))throw Error("Stream destination rejected");xhr.withCredentials=false;}});
        hls.on(Hls.Events.MEDIA_ATTACHED,()=>{if(!closed&&hls)hls.loadSource(msg.url);});
        hls.on(Hls.Events.MANIFEST_PARSED,play);
        hls.on(Hls.Events.ERROR,(_event,data)=>{
          if(closed||!data.fatal)return;
          const status=Number(data.response?.code??0);
          const transientNetwork=data.type===Hls.ErrorTypes.NETWORK_ERROR&&((status>=500&&status<=599)||/timeout/i.test(String(data.details||"")));
          const mediaFailure=data.type===Hls.ErrorTypes.MEDIA_ERROR;
          if(!recovered&&(mediaFailure||transientNetwork)){
            recovered=true;notify("buffering","bounded_recovery");
            try{if(mediaFailure)hls.recoverMediaError();else hls.startLoad();return;}catch{/* report failure */}
          }
          notify("playback_error",String(data.details||data.type||"unknown").slice(0,80));shutdown();
        });
        hls.attachMedia(video);
      } catch {notify("playback_error");shutdown();}
    };
    document.head.appendChild(script);
  });
})();
</script></body></html>""".replace("__NONCE__", nonce)
    response = Response(document, mimetype="text/html")
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; sandbox allow-scripts; frame-ancestors 'self'; base-uri 'none'; form-action 'none'; "
        "script-src 'nonce-" + nonce + "'; style-src 'unsafe-inline'; connect-src https:; media-src https: blob:; "
        "object-src 'none'; frame-src 'none'; worker-src 'none'; img-src 'none'"
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Sarah-Media-Sandbox"] = "hls-v1"
    return response


# C05H-R: local VLC decode/transcode sessions. No arbitrary command, path or URL API.
_VLC_LOCK = threading.RLock()
_VLC_START = threading.Lock()
_VLC_SESSION: Optional[Dict[str, Any]] = None
_VLC_MAX_SECONDS = 7200
_VLC_IDLE_SECONDS = 35
# C05H-U: one short-lived, path-free failure receipt for the local player.
_VLC_LAST_FAILURE = {}
_VLC_LOCAL_EXTENSIONS = {'.avi', '.mkv', '.webm', '.mp4', '.m4v', '.mov', '.mp3', '.flac', '.wav', '.ogg', '.opus', '.m4a', '.aac'}


def _vlc_guard(*, write=False):
    from urllib.parse import urlsplit
    try:
        host = urlsplit(request.host_url).hostname
        if request.remote_addr not in {'127.0.0.1', '::1', '::ffff:127.0.0.1'} or host not in {'127.0.0.1', 'localhost', '::1'}:
            return _err('vlc_local_desktop_only', 403)
        if any(request.headers.get(k) for k in ('Forwarded','X-Forwarded-For','X-Forwarded-Host','X-Forwarded-Proto','X-SarahMemory-Agent-Id','X-SarahMemory-Agent-Signature','X-SarahMemory-Passport-Id','X-SarahMemory-Return-Nonce')):
            return _err('vlc_forwarded_or_agent_denied', 403)
        if request.headers.get('Sec-Fetch-Site', 'none') not in {'same-origin','none'}:
            return _err('vlc_cross_origin_denied', 403)
        if write:
            # Some WebView/Chromium same-origin fetches omit Origin. Require an
            # equivalent browser-bound origin witness only when it is absent:
            # exact loopback Referer origin plus same-origin Fetch Metadata.
            # A present mismatched or "null" Origin is always rejected.
            supplied_origin = request.headers.get('Origin')
            origin_ok = supplied_origin is not None and supplied_origin.rstrip('/') == request.host_url.rstrip('/')
            if supplied_origin is None:
                referer = urlsplit(request.headers.get('Referer', ''))
                referer_origin = referer.scheme + '://' + referer.netloc
                origin_ok = (
                    request.headers.get('Sec-Fetch-Site') == 'same-origin'
                    and request.headers.get('Sec-Fetch-Mode') in {'cors', 'same-origin'}
                    and request.headers.get('Sec-Fetch-Dest') == 'empty'
                    and not referer.username and not referer.password
                    and referer_origin == request.host_url.rstrip('/')
                )
            if not origin_ok or not request.is_json or not 1 <= (request.content_length or 0) <= 512:
                return _err('vlc_invalid_local_request', 403)
            if not _verify_auth(_body_bytes()):
                return _err('vlc_auth_denied', 403)
        if not callable(arile_endpoint_guard) or _arile_check_request(request.path, risk='medium' if write else 'low') != 'allow':
            return _err('vlc_guard_denied', 403)
        return None
    except Exception:
        return _err('vlc_guard_unavailable', 503)


def _vlc_choose_local_file():
    # A native desktop picker avoids uploading multi-GB media or accepting browser-supplied paths.
    if os.name != 'nt':
        raise RuntimeError('native_picker_windows_only')
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes('-topmost', True)
        selected = filedialog.askopenfilename(parent=root, title='SarahMemory — choose media for VLC', filetypes=[('Video and audio',' '.join('*'+x for x in sorted(_VLC_LOCAL_EXTENSIONS)))])
        return selected or ''
    finally:
        root.destroy()


def _vlc_local_input(raw):
    # Only the native selection is accepted. No playlists, UNC, devices, URL or user options.
    import ctypes
    original = Path(raw)
    if os.name == 'nt' and (str(original).startswith('\\\\') or ctypes.windll.kernel32.GetDriveTypeW(original.anchor) not in (2,3)):
        raise ValueError('nonlocal_media_denied')
    p = original.resolve(strict=True)
    if not p.is_file() or p.suffix.lower() not in _VLC_LOCAL_EXTENSIONS:
        raise ValueError('unsupported_local_media')
    if os.name == 'nt' and (str(p).startswith('\\\\') or ctypes.windll.kernel32.GetDriveTypeW(p.anchor) not in (2, 3)):
        raise ValueError('nonlocal_media_denied')
    with p.open('rb') as fh:
        h = fh.read(64)
    # Reject renamed playlist/text inputs and force a container demux where possible.
    ext = p.suffix.lower()
    if ext == '.avi' and h[:4] == b'RIFF' and h[8:12] == b'AVI ':
        demux = 'avi'
    elif ext in {'.mkv','.webm'} and h.startswith(b'\x1a\x45\xdf\xa3'):
        demux = 'mkv'
    elif ext in {'.mp4','.m4v','.mov','.m4a'} and h[4:8] == b'ftyp':
        demux = 'mp4'
    elif ext == '.wav' and h[:4] == b'RIFF' and h[8:12] == b'WAVE':
        demux = 'wav'
    elif ext == '.flac' and h.startswith(b'fLaC'):
        demux = 'flac'
    elif ext in {'.ogg','.opus'} and h.startswith(b'OggS'):
        demux = 'ogg'
    elif ext in {'.mp3','.aac'} and (h.startswith(b'ID3') or (len(h)>1 and h[0]==255 and h[1]&224==224)):
        demux = 'mpga' if ext=='.mp3' else 'aac'
    else:
        raise ValueError('unrecognized_media_container')
    return str(p), demux, p.name


def _vlc_web_allowed():
    try:
        from SarahMemoryResearch import _external_research_allowed
        return _external_research_allowed('web') is True
    except Exception:
        return False


def _vlc_authorize(remote):
    from SarahMemoryOperatorCore import authorize_external_domain_action
    return authorize_external_domain_action('Play selected media using the installed VLC decoder in SarahMemory', origin='api.server.appmedia',
        proposed_action={'action_type':'open_app','capability_name':'software_interaction','target':'VLC media player','target_ref':'VLC media player',
            'required_permissions':['app.control.local'] + (['network.request.controlled'] if remote else []),
            'risk_level':'TIER_2_BOUNDED_LOCAL_OPERATION','reason':'User-selected local decoder session; fixed transcode profile.',
            'rollback_plan':'Terminate the single VLC child and release its loopback stream.',
            'tests':['local_peer','fixed_decoder_arguments','loopback_output','session_expiry'],'dry_run':False},
        meta={'api_domain':'media','operation':'vlc_decode'}, user_consented=True)


def _vlc_audit(event, sid, mode, verdict='OBSERVED'):
    from SarahMemoryLedger import record_governance_receipt
    result = record_governance_receipt('media', event, subject_id=sid, task_id=sid, lane='web' if mode=='iptv' else 'local', verdict=verdict,
        risk='low', retention_class='diagnostic', payload={'mode':mode}, summary='Bounded VLC decoder session; playback is verified separately by the browser.', metadata={'execution_authority':False})
    return isinstance(result,dict) and result.get('ok') is True


def _vlc_args(executable, source, demux, port, token):
    # VideoLAN's VP8/Vorbis WebM HTTP profile; no shell or client options.
    sout = '#transcode{vcodec=VP80,vb=1800,acodec=vorb,ab=128,channels=2,width=960}:std{access=http{mime=video/webm},mux=webm,dst=127.0.0.1:'+str(port)+'/'+token+'}'
    # VLC 3.x has no m3u-extvlcopt configuration option. The strict relay
    # rejects EXTVLCOPT and every non-admitted directive; local input uses a
    # signature-validated forced demux, never an M3U playlist.
    flags = ['--ignore-config','--no-one-instance','--intf','dummy',
             '--no-media-library','--no-metadata-network-access','--no-auto-preparse',
             '--no-video-title-show','--play-and-exit','--verbose=1']
    if demux == 'avi':
        # Never show the interactive AVI index repair prompt. No file mutation.
        flags.extend(('--avi-index=2', '--video', '--sout-video', '--sout-audio'))
    return [executable, *flags, '--sout='+sout, '--demux='+demux, source]



# C05H-S: VLC 3.x local media metadata, automatic hardware decode preference,
# and one pre-output software retry. The WebM encoder remains unchanged.
_VLC_TRACK_PROBE = r"""
import ctypes as c, json, os, sys, time
from pathlib import Path
root=Path(sys.argv[1]); source=sys.argv[2]; demux=sys.argv[3]
# Load only the DLL and plugins belonging to the already-discovered VLC installation.
os.environ['VLC_PLUGIN_PATH']=str(root/'plugins')
with os.add_dll_directory(str(root)):
    lib=c.CDLL(str(root/'libvlc.dll'))
    def fn(name, result, *args):
        f=getattr(lib,'libvlc_'+name); f.restype=result; f.argtypes=list(args); return f
    P=c.c_void_p; I=c.c_int; S=c.c_char_p; U=c.c_uint
    if not (fn('get_version',S)() or b'').startswith(b'3.'):
        raise RuntimeError('unsupported_libvlc_abi')
    class Track(c.Structure):
        _fields_=[('codec',c.c_uint32),('original',c.c_uint32),('id',I),('kind',I),('profile',I),('level',I),('specific',P),('bitrate',U),('language',S),('description',S)]
    Tracks=c.POINTER(c.POINTER(Track))
    argv=[b'--ignore-config',b'--no-media-library',b'--no-metadata-network-access',b'--no-auto-preparse',b'--demux='+demux.encode('ascii')]
    inst=fn('new',P,I,c.POINTER(S))(len(argv),(S*len(argv))(*argv))
    if not inst: raise RuntimeError('libvlc_init_failed')
    media=None; tracks=Tracks(); count=0
    def text(x): return (x or b'').decode('utf-8','replace')[:96]
    try:
        media=fn('media_new_path',P,P,S)(inst,source.encode('utf-8'))
        if not media: raise RuntimeError('media_open_failed')
        if fn('media_parse_with_options',I,P,I,I)(media,0,2500)!=0: raise RuntimeError('parse_failed')
        status=fn('media_get_parsed_status',I,P); deadline=time.monotonic()+3.0
        while status(media)==0 and time.monotonic()<deadline: time.sleep(.05)
        if status(media)!=4: raise RuntimeError('parse_not_complete')
        count=fn('media_tracks_get',U,P,c.POINTER(Tracks))(media,c.byref(tracks))
        if count>256: raise RuntimeError('track_limit')
        result=[]
        for i in range(count):
            t=tracks[i].contents
            if t.kind==0 and 0<=t.id<=2147483647 and len(result)<32:
                result.append({'id':t.id,'language':text(t.language),'description':text(t.description),'codec':int(t.codec).to_bytes(4,'little').decode('ascii','replace')})
        print(json.dumps(result,ensure_ascii=True))
    finally:
        if count and tracks: fn('media_tracks_release',None,Tracks,U)(tracks,count)
        if media: fn('media_release',None,P)(media)
        fn('release',None,P)(inst)
"""


def _vlc_clean_label(value):
    return ''.join(c for c in value if c.isprintable())[:96] if isinstance(value,str) else ''


def _vlc_normalize_tracks(rows):
    if not isinstance(rows,list) or len(rows)>32: return []
    result=[]; seen=set()
    for row in rows:
        if not isinstance(row,dict): continue
        ident=row.get('id')
        if type(ident) is not int or not 0<=ident<=2147483647: continue
        if ident in seen: return []  # ambiguous IDs cannot be selected safely
        seen.add(ident)
        label=' / '.join(x for x in (_vlc_clean_label(row.get('language')), _vlc_clean_label(row.get('description')), _vlc_clean_label(row.get('codec'))) if x)
        result.append({'key':'id:'+str(ident),'label':'Track '+str(len(result)+1)+((' — '+label) if label else '')})
    return result


def _vlc_probe_tracks(executable, source, demux):
    """Local-only optional VLC 3.x ABI probe, in a bounded child (never API process)."""
    import subprocess, sys
    try:
        root=Path(executable).parent
        if os.name!='nt' or not (root/'libvlc.dll').is_file() or not (root/'plugins').is_dir(): return []
        proc=subprocess.run([sys.executable,'-I','-c',_VLC_TRACK_PROBE,str(root),source,demux],
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=7,
            shell=False,cwd=str(root),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode or len(proc.stdout)>32768: return []
        return _vlc_normalize_tracks(json.loads(proc.stdout))
    except Exception:
        return []


def _vlc_hls_audio_tracks(document):
    # Only language preferences are selectable for IPTV, not arbitrary stream URLs.
    result=[]; seen=set()
    for line in document.splitlines():
        if not line.startswith('#EXT-X-MEDIA:'): continue
        attrs={}
        for m in re.finditer(r'(?:^|,)([A-Z0-9-]+)=("[^"]*"|[^,]*)',line.split(':',1)[1]):
            if m.group(1) in attrs: break
            attrs[m.group(1)]=m.group(2).strip('"')
        else:
            lang=attrs.get('LANGUAGE','').lower()
            if attrs.get('TYPE')!='AUDIO' or not re.fullmatch(r'[a-z]{2,3}',lang) or lang in seen: continue
            seen.add(lang)
            result.append({'key':'lang:'+lang,'label':_vlc_clean_label(attrs.get('NAME'))+' ('+lang+')'})
            if len(result)>=32: break
    return result


def _vlc_session_args(session):
    args=_vlc_args(session['executable'],session['source'],session['demux'],session['port'],session['token'])
    # VLC 3 defaults to automatic hardware decoding; keep the C05H-R
    # startup argv for default tracks instead of forcing a redundant option.
    flags=['--avcodec-hw=none'] if session.get('decode_mode')=='software_retry' else []
    if session.get('decode_mode') == 'software_retry' and session.get('mode') == 'local' and session.get('demux') == 'avi':
        # VLC 3: repair an incomplete AVI index in memory only when necessary.
        # Existing startup/termination budget still bounds this retry.
        args[args.index('--avi-index=2')] = '--avi-index=3'
        flags.append('--sout-mux-caching=3000')
    choice=session.get('audio_choice','default')
    if re.fullmatch(r'id:[0-9]{1,10}',choice): flags.append('--audio-track-id='+choice[3:])
    elif re.fullmatch(r'lang:[a-z]{2,3}',choice): flags.append('--audio-language='+choice[5:]+',any')
    return args[:-1]+flags+args[-1:]


def _vlc_diagnostic_code(text):
    """Classify known startup/decoder failures; never expose paths, tokens or raw logs."""
    text = text.lower()
    if any(x in text for x in ('unknown option', 'unrecognized option', 'unrecognised option', 'invalid option', 'unknown command line option', 'option does not exist')):
        return 'invalid_decoder_option'
    if any(x in text for x in ('no plugins found', 'no plugins were found', 'cannot load module', 'cannot load plugin', 'failed to load plugin', 'no suitable interface module')):
        return 'decoder_plugin_unavailable'
    if any(x in text for x in ('cannot find video encoder', 'cannot find audio encoder', 'cannot open encoder', 'no suitable encoder', 'cannot add this stream', 'cannot create mux', 'no suitable sout mux')):
        return 'decoder_encoder_or_mux_failed'
    if any(x in text for x in ('no suitable decoder', 'could not open codec', 'cannot open codec', 'codec not supported', 'unsupported codec')):
        return 'decoder_codec_unavailable'
    if any(x in text for x in ('cannot open input', 'cannot open mrl', "your input can't be opened", 'no suitable demux', 'avi demux error')):
        return 'decoder_input_unavailable'
    if any(x in text for x in ('address already in use', 'cannot bind', 'cannot start http server', 'cannot create http')):
        return 'decoder_output_bind_failed'
    return ''


def _vlc_drain_diagnostics(pipe, result):
    # Drain continuously to prevent stderr pipe backpressure; retain only a
    # bounded classification and a 256-byte transient overlap, never a log.
    tail = b''
    try:
        while True:
            chunk = (getattr(pipe, 'read1', None) or pipe.read)(1024)
            if not chunk: break
            code = _vlc_diagnostic_code((tail + chunk).decode('utf-8', 'replace'))
            if code and (not result.get('code') or code == 'invalid_decoder_option'):
                result['code'] = code
            tail = (tail + chunk)[-256:]
    except Exception:
        pass
    finally:
        try: pipe.close()
        except Exception: pass


def _vlc_failure_details(session):
    proc = session.get('process')
    try: exit_code = proc.poll() if proc is not None else None
    except Exception: exit_code = None
    code = session.get('avi_video_diagnostic') or session.get('diagnostic', {}).get('code') or session.get('prior_diagnostic')
    if code not in {'invalid_decoder_option','decoder_plugin_unavailable','decoder_encoder_or_mux_failed','decoder_codec_unavailable','decoder_input_unavailable','decoder_output_bind_failed','decoder_output_audit_unavailable','decoder_session_revoked','decoder_avi_video_track_missing','decoder_avi_video_track_unverified'}:
        code = 'decoder_exited_before_output' if type(exit_code) is int else 'decoder_no_webm_output'
    return {'diagnostic_code':code,'exit_code':exit_code if type(exit_code) is int else None}


def _vlc_remember_failure(session):
    # Only a single expired-on-read, session-bound receipt. No raw stderr or source path.
    detail = _vlc_failure_details(session)
    with _VLC_LOCK:
        _VLC_LAST_FAILURE.clear()
        _VLC_LAST_FAILURE.update({'id':session['id'],'expires':time.monotonic()+90,**detail})
    return detail


def _vlc_spawn(session):
    import subprocess
    root=Path(session['executable']).parent
    # Use only the installed decoder's own plugin directory, when present.
    # Do not inherit a conflicting plugin override from a different VLC install.
    env=os.environ.copy()
    if (root/'plugins').is_dir(): env['VLC_PLUGIN_PATH']=str(root/'plugins')
    else: env.pop('VLC_PLUGIN_PATH',None)
    result = {}
    session['diagnostic'] = result
    proc = subprocess.Popen(_vlc_session_args(session),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,shell=False,cwd=str(root),env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    pipe = getattr(proc, 'stderr', None)
    if pipe is not None:
        try: threading.Thread(target=_vlc_drain_diagnostics,args=(pipe,result),daemon=True).start()
        except Exception:
            # Let the existing session cleanup terminate the owned child.
            session['process'] = proc
            raise
    return proc


def _vlc_file_identity(source):
    try:
        st=Path(source).stat()
        return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    except OSError: return None


def _vlc_session_response(session):
    return _ok(status='starting',session_id=session['id'],title=session['title'],stream='/api/media/vlc/stream/'+session['id'],playback_verified=False,
        audio_tracks=session.get('audio_tracks',[]),audio_choice=session.get('audio_choice','default'),decode_mode=session.get('decode_mode','auto'),hardware_verified=False,audio_selection_verified=False)


def _vlc_retry_software(session):
    """Retry at most once, before the browser receives any output. Reuse no external authority."""
    if session.get('decode_mode')!='auto' or session.get('closed') or session.get('output_ready'): return False
    if session['mode']=='iptv' and not _vlc_web_allowed(): return False
    if session['mode']=='local' and (session.get('file_identity') is None or _vlc_file_identity(session['source'])!=session['file_identity']): return False
    try:
        auth=_vlc_authorize(session['mode']=='iptv')
        if not isinstance(auth,dict) or not all(auth.get(k) is True for k in ('ok','allow','domain_execution_authorized')): return False
        if not _vlc_audit('VLC_SOFTWARE_RETRY',session['id'],session['mode']): return False
        with _VLC_LOCK:
            if session.get('closed') or session.get('decode_mode')!='auto' or session.get('output_ready'): return False
            old=session['process']
            if old.poll() is None:
                old.terminate()
                try: old.wait(timeout=3)
                except Exception: old.kill(); old.wait(timeout=3)
            if old.poll() is None or (session['mode']=='iptv' and not _vlc_web_allowed()): return False
            session['prior_diagnostic']=session.get('avi_video_diagnostic') or session.get('diagnostic',{}).get('code')
            session['decode_mode']='software_retry'
            session['last']=time.monotonic()
            session['process']=_vlc_spawn(session)
            return True
    except Exception:
        return False


def _vlc_avi_video_header(data):
    """Inspect bounded EBML Tracks; True=VP8 video, False=no compatible video,
    None=need more bytes. Reject invalid structure rather than scanning payloads.
    This confirms a declared track, not decoded pictures.
    """
    def element(offset, limit):
        def vint(at, is_id):
            if at >= limit:
                raise EOFError
            first = data[at]
            if not first:
                raise ValueError('invalid_ebml_vint')
            width = 9 - first.bit_length()
            if width > (4 if is_id else 8):
                raise ValueError('invalid_ebml_width')
            if at + width > limit:
                raise EOFError
            value = int.from_bytes(data[at:at + width], 'big')
            if not is_id:
                value &= (1 << (7 * width)) - 1
                if value == (1 << (7 * width)) - 1:
                    value = None
            return value, at + width
        ident, pos = vint(offset, True)
        size, pos = vint(pos, False)
        return ident, pos, None if size is None else pos + size

    def children(start, end):
        while start < end:
            ident, pos, stop = element(start, end)
            if stop is None or stop > end:
                raise ValueError('invalid_ebml_child')
            yield ident, pos, stop
            start = stop

    limit = len(data)
    try:
        ident, _, end = element(0, limit)
        if ident != 0x1A45DFA3 or end is None:
            raise ValueError('invalid_ebml_header')
        if end > limit:
            return None
        # A muxer may put a finite Void between EBML and Segment.
        while True:
            ident, start, stop = element(end, limit)
            if ident == 0x18538067:
                break
            if ident != 0xEC or stop is None:
                raise ValueError('invalid_webm_segment')
            if stop > limit:
                return None
            end = stop
        segment_end = stop
        while start < limit and (segment_end is None or start < segment_end):
            ident, pos, stop = element(start, limit)
            if stop is None or (segment_end is not None and stop > segment_end):
                raise ValueError('invalid_webm_element')
            if stop > limit:
                return None
            if ident == 0x1654AE6B:
                for entry, epos, estop in children(pos, stop):
                    if entry != 0xAE:
                        continue
                    kind, codec = None, None
                    for field, fpos, fstop in children(epos, estop):
                        if field == 0x83 and 1 <= fstop-fpos <= 8:
                            kind = int.from_bytes(data[fpos:fstop], 'big')
                        elif field == 0x86 and fstop-fpos <= 32:
                            codec = bytes(data[fpos:fstop])
                    if kind == 1 and codec == b'V_VP8':
                        return True
                return False
            if ident == 0x1F43B675:  # clusters without prior Tracks cannot prove video
                return False
            start = stop
        return False if segment_end is not None and start >= segment_end else None
    except EOFError:
        return None


def _vlc_read_avi_prefix(upstream, deadline):
    """Read at most 128 KiB before response commitment, preserve every byte."""
    prefix = bytearray(b'\x1a\x45\xdf\xa3')
    while len(prefix) < 131072 and time.monotonic() < deadline:
        status = _vlc_avi_video_header(prefix)
        if status is True:
            return bytes(prefix)
        if status is False:
            raise RuntimeError('decoder_avi_video_track_missing')
        chunk = upstream.read1(min(4096, 131072-len(prefix)))
        if not chunk:
            break
        prefix.extend(chunk)
    status = _vlc_avi_video_header(prefix)
    if status is True:
        return bytes(prefix)
    if status is False:
        raise RuntimeError('decoder_avi_video_track_missing')
    raise RuntimeError('decoder_avi_video_track_unverified')


def _vlc_open_output(session, seconds):
    import http.client
    deadline=time.monotonic()+seconds
    session.pop('output_prefix', None)
    session.pop('avi_video_state', None)
    session.pop('avi_video_diagnostic', None)
    while time.monotonic()<deadline and not session.get('closed') and session.get('process') and session['process'].poll() is None:
        if session['mode']=='iptv' and not _vlc_web_allowed(): break
        conn=None
        try:
            conn=http.client.HTTPConnection('127.0.0.1',session['port'],timeout=min(5,max(.25,deadline-time.monotonic())))
            conn.request('GET','/'+session['token']); upstream=conn.getresponse()
            if upstream.status==200 and upstream.read(4)==b'\x1a\x45\xdf\xa3':
                if session.get('demux') == 'avi' and session.get('mode') == 'local':
                    try:
                        session['output_prefix'] = _vlc_read_avi_prefix(upstream, deadline)
                        session['avi_video_state'] = 'declared'
                    except (RuntimeError, ValueError, OSError, http.client.HTTPException) as exc:
                        conn.close()
                        code = 'decoder_avi_video_track_missing' if str(exc) == 'decoder_avi_video_track_missing' else 'decoder_avi_video_track_unverified'
                        session['avi_video_state'] = 'missing' if code.endswith('_missing') else 'unverified'
                        session['avi_video_diagnostic'] = code
                        raise RuntimeError(code) from exc
                return conn,upstream
        except (OSError,http.client.HTTPException): pass
        if conn: conn.close()
        time.sleep(.25)
    raise RuntimeError('vlc_output_unavailable')


def _vlc_close(session):
    global _VLC_SESSION
    with _VLC_LOCK:
        if session.get('stopping'):
            return False
        if session.get('stopped'):
            return True
        session['stopping'] = True
        session['closed'] = True
    p = session.get('process')
    stopped = p is None
    try:
        if p is not None:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=3)
                except Exception: p.kill(); p.wait(timeout=3)
            stopped = p.poll() is not None
    except Exception:
        try:
            p.kill(); p.wait(timeout=3)
            stopped = p.poll() is not None
        except Exception:
            stopped = False
    with _VLC_LOCK:
        session['stopping'] = False
        session['stopped'] = stopped
        if stopped and _VLC_SESSION is session:
            _VLC_SESSION = None
    try: _vlc_audit('VLC_SESSION_STOP' if stopped else 'VLC_SESSION_STOP_FAILED',session['id'],session['mode'],'OBSERVED' if stopped else 'BLOCK')
    except Exception: pass
    return stopped


def _vlc_watch(session):
    while not session.get('closed'):
        time.sleep(2)
        now = time.monotonic()
        if (now-session['created'] > _VLC_MAX_SECONDS or now-session['last'] > _VLC_IDLE_SECONDS or
            (session['mode']=='iptv' and not _vlc_web_allowed()) or (session.get('output_ready') and session['process'].poll() is not None)):
            _vlc_close(session); return


def _vlc_lookup(sid):
    with _VLC_LOCK:
        s = _VLC_SESSION
        return s if s and s['id']==sid and not s.get('closed') else None


def _vlc_rewrite_hls(document, base, register):
    """Strict clear HLS subset. All URI references become session-owned relay paths."""
    from SarahMemoryResearch import _sm_media_https
    if not document.startswith('#EXTM3U') or len(document)>262144:
        raise ValueError('invalid_hls_manifest')
    # Unsupported or encryption-bearing directives fail closed. No VLC directives.
    plain = {'#EXTM3U','#EXT-X-VERSION','#EXT-X-TARGETDURATION','#EXT-X-MEDIA-SEQUENCE','#EXT-X-DISCONTINUITY-SEQUENCE','#EXT-X-DISCONTINUITY','#EXT-X-ENDLIST','#EXT-X-PLAYLIST-TYPE','#EXT-X-INDEPENDENT-SEGMENTS','#EXTINF','#EXT-X-PROGRAM-DATE-TIME','#EXT-X-STREAM-INF','#EXT-X-START','#EXT-X-GAP'}
    uritags = {'#EXT-X-MEDIA','#EXT-X-MAP'}
    output = []
    variant = False
    def rewrite(raw, kind):
        if '{$' in raw or '\x00' in raw: raise ValueError('unsupported_hls_reference')
        u = _sm_media_https(raw,base)
        if not u: raise ValueError('unsafe_hls_reference')
        return register(u,kind)
    for raw in document.splitlines():
        line = raw.strip()
        if not line: continue
        if len(line)>8192 or any(ord(c)<32 for c in line): raise ValueError('invalid_hls_line')
        if not line.startswith('#'):
            output.append(rewrite(line,'manifest' if variant else 'segment')); variant=False; continue
        tag = line.split(':',1)[0]
        if tag == '#EXT-X-KEY' and line == '#EXT-X-KEY:METHOD=NONE': continue
        if tag in uritags:
            if '{$' in line or 'BYTERANGE=' in line.upper(): raise ValueError('unsupported_hls_reference')
            matches = list(re.finditer(r'(?<![\w-])URI="([^"\r\n]+)"',line))
            if len(matches)==1 and len(re.findall(r'(?<![\w-])URI\s*=',line,re.I))==1:
                m=matches[0]; line=line[:m.start(1)]+rewrite(m.group(1),'manifest' if tag=='#EXT-X-MEDIA' else 'segment')+line[m.end(1):]
            elif tag=='#EXT-X-MAP' or re.search(r'(?<![\w-])URI\s*=',line,re.I): raise ValueError('invalid_hls_uri')
            output.append(line); continue
        if tag not in plain:
            if tag.startswith(('#EXT','#KODI')): raise ValueError('unsupported_hls_directive')
            continue
        if tag=='#EXT-X-STREAM-INF': variant=True
        if re.search(r'(?<![\w-])URI\s*=',line,re.I) or '{$' in line: raise ValueError('unsupported_hls_reference')
        output.append(line)
    return '\n'.join(output)+'\n'


async def _vlc_fetch_public(url, kind):
    """Pinned public DNS/TLS, no redirects, credentials, proxy or decompression."""
    import asyncio, socket, ipaddress
    import aiohttp
    from SarahMemoryResearch import _sm_media_https
    if _sm_media_https(url)!=url or not _vlc_web_allowed(): raise ValueError('network_denied')
    class Resolver(aiohttp.abc.AbstractResolver):
        async def resolve(self,host,port=443,family=socket.AF_UNSPEC):
            infos=await asyncio.get_running_loop().getaddrinfo(host,port,family=family,type=socket.SOCK_STREAM)
            out=[]
            for fam,_,proto,_,addr in infos:
                ip=ipaddress.ip_address(addr[0])
                if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local: raise OSError('nonpublic_destination')
                out.append({'hostname':host,'host':str(ip),'port':port,'family':fam,'proto':proto,'flags':socket.AI_NUMERICHOST})
            if not out: raise OSError('no_public_destination')
            return out
        async def close(self): pass
    cap=262144 if kind=='manifest' else 16*1024*1024
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=Resolver(),use_dns_cache=False,limit=1), timeout=aiohttp.ClientTimeout(total=12),trust_env=False,cookie_jar=aiohttp.DummyCookieJar(),auto_decompress=False,headers={'Accept-Encoding':'identity','User-Agent':'SarahMemory media relay'}) as client:
        async with client.get(url,allow_redirects=False) as resp:
            if resp.status!=200 or resp.headers.get('Content-Encoding','identity').lower() not in {'','identity'}: raise ValueError('publisher_response_denied')
            if resp.content_length is not None and resp.content_length>cap: raise ValueError('media_size_limit')
            data=bytearray()
            async for part in resp.content.iter_chunked(65536):
                if not _vlc_web_allowed() or len(data)+len(part)>cap: raise ValueError('media_policy_or_size_limit')
                data.extend(part)
            if not _vlc_web_allowed(): raise ValueError('network_revoked')
    return bytes(data)


@bp.get('/api/media/vlc/input/<sid>/<rid>')
def media_vlc_input(sid,rid):
    # Private relay for the local VLC child, not a client-selected URL proxy.
    import asyncio
    from flask import Response
    denied=_vlc_guard()
    if denied is not None: return denied
    if not _vlc_web_allowed(): return _err('relay_denied',403)
    s=_vlc_lookup(sid)
    if not s or s['mode']!='iptv' or request.headers.get('Origin'): return _err('relay_missing',404)
    with _VLC_LOCK: item=s['refs'].get(rid)
    if not item or not s['relay_slots'].acquire(False): return _err('relay_unavailable',429)
    try:
        url,kind=item
        data=asyncio.run(_vlc_fetch_public(url,kind))
        if s.get('closed') or not _vlc_web_allowed(): return _err('relay_revoked',403)
        if kind=='manifest':
            def register(u,k):
                key=hashlib.sha256((k+'\0'+u).encode()).hexdigest()[:32]+('.m3u8' if k=='manifest' else '.bin')
                with _VLC_LOCK:
                    if key not in s['refs'] and len(s['refs'])>=4096: raise ValueError('relay_reference_limit')
                    s['refs'][key]=(u,k)
                return s['base']+'/api/media/vlc/input/'+sid+'/'+key
            document=data.decode('utf-8-sig')
            content=_vlc_rewrite_hls(document,url,register)
            if rid=='master.m3u8':
                tracks=_vlc_hls_audio_tracks(document)
                with _VLC_LOCK:
                    if not s.get('closed'): s['audio_tracks']=tracks
            return Response(content,mimetype='application/vnd.apple.mpegurl',headers={'Cache-Control':'no-store'})
        # Only MPEG-TS, ISO BMFF or raw AAC segment signatures. Never pass text/playlist directives.
        if not (data[:1]==b'G' and len(data)>188 and data[188:189]==b'G' or len(data)>8 and data[4:8] in {b'ftyp',b'styp',b'moof',b'mdat',b'sidx'} or len(data)>2 and data[0]==255 and data[1]&246==240):
            return _err('unsupported_segment_container',415)
        return Response(data,mimetype='application/octet-stream',headers={'Cache-Control':'no-store'})
    except Exception:
        return _err('relay_source_unavailable',502)
    finally: s['relay_slots'].release()


@bp.post('/api/media/vlc/start')
def media_vlc_start():
    global _VLC_SESSION
    import subprocess, socket
    from SarahMemorySi import discover_vlc_player
    denied=_vlc_guard(write=True)
    if denied is not None: return denied
    body=_j()
    if not isinstance(body,dict) or body.get('confirmed') is not True: return _err('vlc_confirmation_required',403)
    mode=body.get('mode')
    if mode=='local' and set(body)!={'mode','confirmed'} or mode=='iptv' and set(body)!={'mode','confirmed','playlist_id','index'} or mode not in {'local','iptv'}: return _err('invalid_vlc_selection',400)
    if not _VLC_START.acquire(False): return _err('vlc_start_busy',429)
    s=None
    try:
        with _VLC_LOCK:
            if _VLC_SESSION is not None: return _err('stop_previous_vlc_session_first',409)
        probe=discover_vlc_player()
        if probe.get('available') is not True: return _err('vlc_not_installed',503)
        executable=str(Path(probe['path']).resolve(strict=True))
        if mode=='iptv':
            row=_iptv_snapshot_lookup(body['playlist_id'],body['index'])
            if not row or row.get('kind')!='hls' or not _vlc_web_allowed(): return _err('vlc_requires_approved_hls_channel',403)
        else:
            picker_started=time.monotonic()
            raw=_vlc_choose_local_file()
            if time.monotonic()-picker_started>165: return _err('vlc_file_selection_expired',408)
            if not raw: return _ok(status='cancelled')
            source,demux,title=_vlc_local_input(raw)
        auth=_vlc_authorize(mode=='iptv')
        if not isinstance(auth,dict) or not all(auth.get(k) is True for k in ('ok','allow','domain_execution_authorized')): return _err('vlc_operator_authorization_denied',403)
        sid=uuid.uuid4().hex; token=uuid.uuid4().hex
        if not _vlc_audit('VLC_SESSION_START',sid,mode): return _err('vlc_audit_unavailable',503)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
        base=request.host_url.rstrip('/')
        s={'id':sid,'mode':mode,'token':token,'port':port,'created':time.monotonic(),'last':time.monotonic(),'closed':False,'refs':{},'relay_slots':threading.BoundedSemaphore(2),'base':base,'consumer':False}
        if mode=='iptv':
            if not _vlc_web_allowed(): return _err('vlc_network_revoked',403)
            s['refs']['master.m3u8']=(row['url'],'manifest'); source=base+'/api/media/vlc/input/'+sid+'/master.m3u8'; demux='adaptive'; title=row['name']
        identity=_vlc_file_identity(source) if mode=='local' else None
        tracks=_vlc_probe_tracks(executable,source,demux) if mode=='local' else []
        if mode=='local' and _vlc_file_identity(source)!=identity: return _err('local_media_changed',409)
        s.update(executable=executable,source=source,demux=demux,title=title,decode_mode='auto',output_ready=False,audio_choice='default',
            audio_tracks=tracks,file_identity=identity)
        s['last']=time.monotonic()
        with _VLC_LOCK:
            _VLC_SESSION=s
            # Child owns decoder only; no shell, no external listener, no user arguments.
            s['process']=_vlc_spawn(s)
        threading.Thread(target=_vlc_watch,args=(s,),daemon=True).start()
        return _vlc_session_response(s)
    except Exception:
        if s: _vlc_close(s)
        return _err('vlc_start_failed',503)
    finally: _VLC_START.release()


@bp.get('/api/media/vlc/stream/<sid>')
def media_vlc_stream(sid):
    import http.client
    from flask import Response
    denied=_vlc_guard()
    if denied is not None: return denied
    s=_vlc_lookup(sid)
    if not s: return _err('vlc_session_missing',404)
    if request.method=='HEAD':
        return Response(status=200,mimetype='video/webm',headers={'Cache-Control':'no-store','Accept-Ranges':'none'})
    with _VLC_LOCK:
        if s['consumer']: return _err('vlc_consumer_busy',409)
        s['consumer']=True
    conn=None
    try:
        try:
            conn,upstream=_vlc_open_output(s,16)
        except RuntimeError:
            if not _vlc_retry_software(s): raise
            conn,upstream=_vlc_open_output(s,16)
        if s.get('closed') or (s['mode']=='iptv' and not _vlc_web_allowed()): raise RuntimeError('vlc_session_revoked')
        first=s.pop('output_prefix', b'\x1a\x45\xdf\xa3')
        if not _vlc_audit('VLC_CONTAINER_HEADER_OBSERVED',sid,s['mode']): raise RuntimeError('vlc_output_audit_unavailable')
        s['output_ready']=True
        s['last']=time.monotonic()
    except Exception as exc:
        if conn: conn.close()
        try: _vlc_audit('VLC_OUTPUT_FAILED',sid,s['mode'],'BLOCK')
        except Exception: pass
        if str(exc) == 'vlc_output_audit_unavailable':
            s.pop('avi_video_diagnostic', None)
            s['diagnostic']={'code':'decoder_output_audit_unavailable'}
        elif s.get('closed') or (s['mode']=='iptv' and not _vlc_web_allowed()):
            s.pop('avi_video_diagnostic', None)
            s['diagnostic']={'code':'decoder_session_revoked'}
        detail=_vlc_remember_failure(s)
        _vlc_close(s); return _err('vlc_output_unavailable',502,**detail)
    def generate():
        try:
            yield first
            while not s.get('closed') and (s['mode']!='iptv' or _vlc_web_allowed()):
                data=upstream.read1(65536)
                if not data: break
                s['last']=time.monotonic(); yield data
        finally:
            conn.close(); _vlc_close(s)
    response=Response(generate(),mimetype='video/webm',headers={'Cache-Control':'no-store','Accept-Ranges':'none','X-Accel-Buffering':'no'})
    response.call_on_close(lambda: (conn.close(),_vlc_close(s)))
    return response


@bp.get('/api/media/vlc/status/<sid>')
def media_vlc_status(sid):
    denied=_vlc_guard()
    if denied is not None: return denied
    s=_vlc_lookup(sid)
    if not s:
        with _VLC_LOCK:
            if _VLC_LAST_FAILURE.get('expires',0)<=time.monotonic(): _VLC_LAST_FAILURE.clear()
            if _VLC_LAST_FAILURE.get('id')==sid:
                return _ok(session_id=sid,status='failed',diagnostic_code=_VLC_LAST_FAILURE['diagnostic_code'],exit_code=_VLC_LAST_FAILURE['exit_code'],output_ready=False)
        return _err('vlc_session_missing',404)
    if s['mode']=='iptv' and not _vlc_web_allowed(): return _err('vlc_network_revoked',403)
    with _VLC_LOCK:
        return _ok(session_id=sid,decode_mode=s.get('decode_mode','auto'),hardware_verified=False,
            audio_tracks=s.get('audio_tracks',[]),audio_choice=s.get('audio_choice','default'),audio_selection_verified=False,output_ready=bool(s.get('output_ready')),avi_video_state=s.get('avi_video_state'))


@bp.post('/api/media/vlc/audio')
def media_vlc_audio():
    """Select only an advertised track of the current session. No paths or URLs from UI."""
    global _VLC_SESSION
    import socket
    denied=_vlc_guard(write=True)
    if denied is not None: return denied
    data=_j()
    if not isinstance(data,dict) or set(data)!={'session_id','audio_choice'} or not isinstance(data['session_id'],str) or not isinstance(data['audio_choice'],str): return _err('invalid_audio_selection',400)
    choice=data['audio_choice']
    if not _VLC_START.acquire(False): return _err('vlc_start_busy',429)
    new=None
    try:
        old=_vlc_lookup(data['session_id'])
        if not old: return _err('vlc_session_missing',404)
        if choice!='default' and choice not in {x['key'] for x in old.get('audio_tracks',[])}: return _err('audio_track_not_advertised',400)
        if old['mode']=='iptv' and not _vlc_web_allowed(): return _err('vlc_network_revoked',403)
        if old['mode']=='local':
            source,demux,title=_vlc_local_input(old['source'])
            if not old.get('file_identity') or _vlc_file_identity(source)!=old['file_identity'] or source!=old['source'] or demux!=old['demux']: return _err('local_media_changed',409)
        auth=_vlc_authorize(old['mode']=='iptv')
        if not isinstance(auth,dict) or not all(auth.get(k) is True for k in ('ok','allow','domain_execution_authorized')): return _err('vlc_operator_authorization_denied',403)
        sid=uuid.uuid4().hex
        if not _vlc_audit('VLC_AUDIO_SWITCH',sid,old['mode']): return _err('vlc_audit_unavailable',503)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
        now=time.monotonic()
        new={'id':sid,'mode':old['mode'],'token':uuid.uuid4().hex,'port':port,'created':old['created'],'last':now,'closed':False,'refs':{},'relay_slots':threading.BoundedSemaphore(2),'base':old['base'],'consumer':False,
            'executable':old['executable'],'source':old['source'],'demux':old['demux'],'title':old['title'],'decode_mode':old['decode_mode'],'output_ready':False,'audio_choice':choice,'audio_tracks':list(old.get('audio_tracks',[])),'file_identity':old.get('file_identity')}
        if now-old['created']>_VLC_MAX_SECONDS: return _err('vlc_session_expired',409)
        if old['mode']=='iptv':
            new['refs']['master.m3u8']=old['refs']['master.m3u8']
            new['source']=new['base']+'/api/media/vlc/input/'+sid+'/master.m3u8'
        if not _vlc_close(old): return _err('vlc_stop_not_verified',503)
        if new['mode']=='iptv' and not _vlc_web_allowed(): return _err('vlc_network_revoked',403)
        with _VLC_LOCK:
            if _VLC_SESSION is not None: return _err('vlc_start_busy',409)
            _VLC_SESSION=new
            new['process']=_vlc_spawn(new)
        threading.Thread(target=_vlc_watch,args=(new,),daemon=True).start()
        return _vlc_session_response(new)
    except Exception:
        if new and _VLC_SESSION is new: _vlc_close(new)
        return _err('vlc_audio_switch_failed',503)
    finally: _VLC_START.release()


@bp.post('/api/media/vlc/stop')
def media_vlc_stop():
    denied=_vlc_guard(write=True)
    if denied is not None: return denied
    data=_j()
    if not isinstance(data,dict) or set(data)!={'session_id'}: return _err('invalid_vlc_session',400)
    with _VLC_LOCK:
        s=_VLC_SESSION if _VLC_SESSION and _VLC_SESSION['id']==data['session_id'] else None
    if s and not _vlc_close(s): return _err('vlc_stop_not_verified',503)
    return _ok(status='stopped')


def _vlc_shutdown_on_exit():
    with _VLC_LOCK: s=_VLC_SESSION
    if s: _vlc_close(s)


import atexit as _vlc_atexit
_vlc_atexit.register(_vlc_shutdown_on_exit)


# C05H-W: session-only, explicitly admitted caption study.  No model calls or
# corpus promotion.  A single low-duty-cycle worker yields to foreground/REM.
_STUDY_LOCK = threading.RLock()
_STUDY_JOB = None
_STUDY_THREAD = None
_STUDY_ACTIVE_CHAT = 0
_STUDY_CHAT_AT = 0.0
_STUDY_STOP = threading.Event()
_STUDY_DL_CACHE = (0.0, "unknown")
_STUDY_ALLOWED = {"education", "documentary", "science", "engineering", "history", "art", "music_theory", "business", "nature", "news"}


def _study_foreground_begin():
    global _STUDY_ACTIVE_CHAT, _STUDY_CHAT_AT
    with _STUDY_LOCK:
        _STUDY_ACTIVE_CHAT += 1
        _STUDY_CHAT_AT = time.monotonic()
        try:
            from SarahMemoryCognitiveCompass import cognitive_workload_foreground
            cognitive_workload_foreground(True)
        except Exception:
            pass


def _study_foreground_end():
    global _STUDY_ACTIVE_CHAT, _STUDY_CHAT_AT
    with _STUDY_LOCK:
        _STUDY_ACTIVE_CHAT = max(0, _STUDY_ACTIVE_CHAT - 1)
        _STUDY_CHAT_AT = time.monotonic()
        try:
            from SarahMemoryCognitiveCompass import cognitive_workload_foreground
            cognitive_workload_foreground(False)
        except Exception:
            pass


def _study_dl_mode(now):
    """Observe owner control mode, not model activity. No migration or scan."""
    global _STUDY_DL_CACHE
    checked, mode = _STUDY_DL_CACHE
    if now - checked < 15 and checked > 0:
        return mode
    import sys
    dl = sys.modules.get("SarahMemoryDL")
    mode = "unknown"
    try:
        if dl is not None:
            primary = Path(dl.DL_ENGINE_STATE_PATH)
            legacy = Path(dl.DL_ENGINE_LEGACY_STATE_PATH)
            target = primary if primary.exists() else legacy
            if target.exists():
                if not target.is_symlink() and target.is_file():
                    with target.open("rb") as handle:
                        raw = handle.read(262145)
                    if len(raw) <= 262144:
                        value = json.loads(raw).get("mode")
                        if value in {"auto", "manual", "paused"}:
                            mode = value
            else:
                mode = "auto"  # existing DL owner default, not measured training state
    except Exception:
        pass
    _STUDY_DL_CACHE = (now, mode)
    return mode


def _study_hold_reason(now):
    if _STUDY_ACTIVE_CHAT or now - _STUDY_CHAT_AT < 10:
        return "foreground_chat"
    # Observe an already initialized controller only. Never launch REM or DL.
    import sys
    ctrl = getattr(sys.modules.get("UnifiedAvatarController"), "_UNIFIED_AVATAR_CONTROLLER_SINGLETON", None)
    if ctrl is None:
        return "rem_status_unknown"
    try:
        if ctrl._rem_state.get("running") or (ctrl._rem_thread and ctrl._rem_thread.is_alive()):
            return "rem_active"
        cfg = sys.modules.get("SarahMemoryGlobals")
        if cfg is None or str(getattr(cfg, "SAFE_MODE", True)).strip().lower() not in {"false","0","no","off"}:
            return "safe_mode_or_unknown"
        # Observe actual activity from already initialized owners.  This does not
        # claim visibility of external trainers or make a new scheduling grant.
        for name in ("SarahMemoryDL", "SarahMemorySynapes"):
            probe = getattr(sys.modules.get(name), "media_learning_activity_status", None)
            if callable(probe) and probe().get("active") is True:
                return "dl_activity"
        mode = _study_dl_mode(now)
        if mode not in {"auto", "paused"}:
            return "dl_manual_priority_or_unknown"
        ps = sys.modules.get("psutil")
        if ps is None or ps.cpu_percent(interval=None) >= 75 or ps.virtual_memory().percent >= 85:
            return "resource_pressure_or_unknown"
    except Exception:
        return "resource_status_unknown"
    return ""


def _study_receipt(job, event):
    try:
        from SarahMemoryLedger import record_governance_receipt
        result = record_governance_receipt("media", event, subject_id=job["id"], task_id=job["id"], lane="local", verdict="OBSERVED", risk="low", retention_class="diagnostic",
            payload={"caption_sha256": job["sha256"], "source_sha256": job["source_sha256"], "category": job["category"], "processed": job["processed"], "total":job["total"], "authenticity":job.get("authenticity","user_attested_not_verified"), "review_sha256":hashlib.sha256(json.dumps(job.get("review",{}),sort_keys=True,allow_nan=False).encode()).hexdigest() if event == "MEDIA_STUDY_REVIEW_READY" else None, "observation_sha256":hashlib.sha256(json.dumps(job.get("observations",[]),sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest() if event == "MEDIA_STUDY_REVIEW_READY" else None, "execution_authority":False},
            summary="Caption study preview; no factual admission or training.")
        return result.get("ok") is True
    except Exception:
        return False


def _study_tick(now):
    global _STUDY_JOB
    with _STUDY_LOCK:
        job = _STUDY_JOB
        if job is None:
            return False
        if (not job.get("detached") and now - job["lease"] > 90) or now - job["created"] > 1800:
            _STUDY_JOB = None
            return False
        if job.get("sealed", True) is False:
            return True
        if job["state"] in {"review_ready", "audit_unavailable"}:
            return True
        reason = "user_paused" if job["paused"] else _study_hold_reason(now)
        if reason:
            job.update(state="paused", reason=reason)
            return True
        # Four short cues per wake, no model, network, disk or GPU operations.
        job.update(state="studying", reason="")
        end = min(job["total"], job["processed"] + 4)
        for cue in job["cues"][job["processed"]:end]:
            if job.get("detached"):
                from SarahMemoryResearch import media_study_observation
                job["observations"].append(media_study_observation(cue, job["category"]))
            elif len(job["observations"]) < 24:
                job["observations"].append({"start_s":cue["start_s"], "end_s":cue["end_s"], "excerpt":cue["text"][:240], "status":"unverified_observation"})
        job["processed"] = end
        if end == job["total"]:
            job["cues"] = []
            job.update(state="review_ready", reason="independent_verification_required")
            # Detached work completes without a mounted UI; audit before disclosure.
            if job.get("detached"):
                from SarahMemoryCompare import compare_educational_observations
                job["review"] = compare_educational_observations(job["observations"])
                if job["review"].get("ok") is not True:
                    job.update(state="audit_unavailable",reason="independent_review_unavailable",observations=[])
                    return True
                job["completion_audited"] = _study_receipt(job, "MEDIA_STUDY_REVIEW_READY")
                if not job["completion_audited"]:
                    job.update(state="audit_unavailable", reason="completion_audit_failed", observations=[])
                return True
            # Legacy sessions retain their original status-driven audit behavior.
        return True


def _study_worker():
    global _STUDY_THREAD
    while True:
        with _STUDY_LOCK:
            job = _STUDY_JOB
            delay = 2.0 if job and job.get("sealed", True) and job.get("state") not in {"review_ready", "audit_unavailable"} else 15.0
        if _STUDY_STOP.wait(delay):
            break
        with _STUDY_LOCK:
            try:
                job = _STUDY_JOB
                # Cleanup/expiry still runs even if another owner is busy. Only
                # productive ticks require an admission lease.
                if job and job.get("sealed", True) and job.get("state") not in {"review_ready", "audit_unavailable"} and not _study_expired(job) and (job.get("detached") or time.monotonic()-job["lease"] <= 90):
                    from SarahMemoryCognitiveCompass import cognitive_workload_claim, cognitive_workload_release
                    token = cognitive_workload_claim("study")
                    if token is None:
                        job.update(state="paused", reason="cognitive_workload_busy")
                        continue
                    try:
                        with _theme_scope("Media study"):
                            if _study_tick(time.monotonic()):
                                continue
                    finally:
                        cognitive_workload_release(token)
                elif _study_tick(time.monotonic()):
                    continue
            except Exception:
                if _STUDY_JOB is not None:
                    _STUDY_JOB.update(state="audit_unavailable", reason="study_worker_error", cues=[], observations=[])
            _STUDY_THREAD = None
            return
    with _STUDY_LOCK:
        _STUDY_THREAD = None


_vlc_atexit.register(_STUDY_STOP.set)


def _study_guard(limit):
    if _vlc_guard(write=False) is not None:
        return False
    if request.headers.get("Origin", "").rstrip("/") != request.host_url.rstrip("/") or not request.is_json or not 1 <= (request.content_length or 0) <= limit:
        return False
    try:
        if not _verify_auth(_body_bytes()) or not callable(arile_endpoint_guard) or arile_endpoint_guard(request.path, {"method":request.method,"content_length":request.content_length,"remote_addr":request.remote_addr}, risk="low") != "allow":
            return False
        from SarahMemoryAgentFirewall import inspect_payload
        verdict = inspect_payload({"path":request.path,"method":request.method,"json":_j()}, source="appmedia.study_boundary", remote_addr=request.remote_addr)
        return isinstance(verdict,dict) and verdict.get("verdict") == "ALLOW"
    except Exception:
        return False


# C05H-Z: read-only numerical presentation endpoint. No audio, URLs, text,
# identity, learning dataset or physical motion authority crosses this boundary.
_MEDIA_RHYTHM_LOCK = threading.Lock()
_MEDIA_RHYTHM_LAST = 0.0


@bp.post("/api/media/rhythm")
def media_rhythm():
    global _MEDIA_RHYTHM_LAST
    if not _study_guard(512):
        return _err("rhythm_request_denied", 403)
    if not _MEDIA_RHYTHM_LOCK.acquire(blocking=False):
        return _err("rhythm_busy", 429)
    try:
        now = time.monotonic()
        if _MEDIA_RHYTHM_LAST and now - _MEDIA_RHYTHM_LAST < 1.0:
            return _err("rhythm_rate_limited", 429)
        _MEDIA_RHYTHM_LAST = now
        from SarahMemoryRhythmCognition import interpret_media_rhythm
        try:
            packet = interpret_media_rhythm(request.get_json(silent=True))
        except (ValueError, TypeError, OverflowError):
            return _err("invalid_rhythm_observation", 400)
        return jsonify(packet), 200
    except Exception:
        return _err("rhythm_cognition_unavailable", 503)
    finally:
        _MEDIA_RHYTHM_LOCK.release()


def _study_expired(job):
    return time.monotonic() - job["created"] > 1800


_STUDY_RETAIN_LOCK = threading.Lock()


def _retain_selected_study_item(data):
    if (set(data) != {"action", "session_id", "kind", "index", "consent"} or data.get("consent") is not True
            or data.get("kind") not in ("caption", "teaching") or type(data.get("index")) is not int or data["index"] < 0):
        return _err("invalid_retention_selection", 400)
    if not _STUDY_RETAIN_LOCK.acquire(blocking=False):
        return _err("study_retention_busy", 409)
    job = None
    try:
        from SarahMemoryCompare import compare_media_exact_equation
        from SarahMemoryOperatorCore import retain_media_study_evidence
        from SarahMemoryAgentFirewall import inspect_payload
        with _STUDY_LOCK:
            job = _STUDY_JOB
            if not job or job["id"] != data.get("session_id") or _study_expired(job) or not job.get("detached") or job.get("retaining"):
                return _err("study_session_missing", 404)
            kind = data["kind"]
            if kind == "caption" and (job["state"] != "review_ready" or not job.get("completion_audited")):
                return _err("study_review_required", 409)
            items = job.get("observations" if kind == "caption" else "teaching", [])
            if data["index"] >= len(items):
                return _err("study_item_missing", 404)
            item = items[data["index"]]
            excerpt = item["excerpt"]
            proof = compare_media_exact_equation(excerpt)
            equation = excerpt if proof.get("status") in ("exact_arithmetic_verified", "exact_arithmetic_contradicted") else ""
            candidate = {"kind": kind, "category": job["category"] if kind == "caption" else "education",
                "source_sha256": job["source_sha256"] if kind == "caption" else hashlib.sha256(b"user-directed instruction").hexdigest(),
                "input_sha256": job["sha256"] if kind == "caption" else item["sha256"],
                "start_s": item["start_s"] if kind == "caption" else None, "end_s": item["end_s"] if kind == "caption" else None,
                "keywords": list(item.get("keywords", [])) if kind == "caption" else [], "equation": equation, "note": excerpt}
            if len(excerpt.encode("utf-8")) > 512:
                return _err("study_archive_note_exceeds_512_bytes", 400)
            job["retaining"] = True
        # Reinspect only the selected server-owned payload, not caller-provided claims.
        verdict = inspect_payload({"media_evidence": candidate}, source="appmedia.study_retention", remote_addr=request.remote_addr)
        if verdict.get("verdict") != "ALLOW":
            return _err("study_retention_firewall_denied", 403)
        result = retain_media_study_evidence(candidate, user_consented=True)
        if result.get("ok") is not True:
            return _err("study_retention_denied", 409, detail=str(result.get("reason") or "retention_failed")[:180], decision=str(result.get("decision") or "DENY")[:80], rollback=result.get("rollback"))
        return _ok(retained=True, audit_id=result.get("audit_id"), verification=result.get("verification"), execution_authority=False, training_authority=False)
    except Exception:
        return _err("study_retention_unavailable", 503)
    finally:
        with _STUDY_LOCK:
            if job is not None:
                job.pop("retaining", None)
        _STUDY_RETAIN_LOCK.release()


def _media_knowledge_operation(data):
    action = data.get("action")
    fields = {"action","digest"} if action == "knowledge_status" else {"action","digest","consent"}
    if set(data) != fields or not isinstance(data.get("digest"),str) or not re.fullmatch(r"[0-9a-f]{64}",data["digest"]) or ("consent" in fields and data.get("consent") is not True):
        return _err("knowledge_invalid_selection",400)
    digest = data["digest"]
    try:
        from SarahMemorySynapes import read_media_knowledge_state
        if action == "knowledge_status":
            state = read_media_knowledge_state(digest)
            return _ok(knowledge=state) if state.get("ok") is True else _err("knowledge_unavailable",503)
        if action in ("knowledge_promote","knowledge_delete","knowledge_revoke"):
            from SarahMemoryOperatorCore import manage_media_knowledge
            # Serializes against evidence retention in this process.
            if not _STUDY_RETAIN_LOCK.acquire(blocking=False):
                return _err("study_retention_busy",409)
            try:
                if action in ("knowledge_delete","knowledge_revoke"):
                    # Require the existing write guard as well as the study guard;
                    # the independent native confirmation belongs to SecurityGovernor.
                    if _vlc_guard(write=True) is not None:
                        return _err("knowledge_delete_write_guard_denied",403)
                    from SarahMemorySecurityGovernor import _begin_local_media_delete_request, _end_local_media_delete_request
                    opened = (_begin_local_media_delete_request(digest) if action == "knowledge_delete"
                              else _begin_local_media_delete_request(digest,action="revoke"))
                    if not opened:
                        return _err("knowledge_delete_scope_denied",403)
                    try:
                        result = manage_media_knowledge(action.removeprefix("knowledge_"),digest,user_consented=True)
                    finally:
                        _end_local_media_delete_request()
                else:
                    result = manage_media_knowledge("promote",digest,user_consented=True)
                if result.get("ok") is not True:
                    return _err("knowledge_action_denied",403,detail=result.get("reason"),decision=result.get("decision"),rollback=result.get("rollback"))
                state = read_media_knowledge_state(digest)
                if state.get("ok") is not True or (action == "knowledge_delete" and state.get("missing") is not True) or (action == "knowledge_promote" and state.get("promoted") is not True) or (action == "knowledge_revoke" and (state.get("missing") is True or state.get("promoted") is not False)):
                    return _err("knowledge_final_readback_unavailable",503)
                return _ok(knowledge=state,audit_id=result.get("audit_id"),verification=result.get("verification"))
            finally:
                _STUDY_RETAIN_LOCK.release()
        if action == "knowledge_experiment":
            from SarahMemoryCognitiveCompass import cognitive_workload_claim,cognitive_workload_release,cognitive_workload_checkpoint
            from SarahMemoryLedger import record_governance_receipt
            import sys
            cfg = sys.modules.get("SarahMemoryGlobals")
            if cfg is None or str(getattr(cfg,"SAFE_MODE",True)).strip().lower() not in {"false","0","no","off"}:
                return _err("knowledge_safe_mode",403)
            if _study_hold_reason(time.monotonic()):
                return _err("knowledge_workload_deferred",409)
            token = cognitive_workload_claim("application")
            if token is None:
                return _err("knowledge_workload_busy",409)
            if not _STUDY_RETAIN_LOCK.acquire(blocking=False):
                cognitive_workload_release(token)
                return _err("study_retention_busy",409)
            try:
                state = read_media_knowledge_state(digest)
                if state.get("ok") is not True or state.get("promoted") is not True:
                    return _err("knowledge_promotion_required",409)
                from SarahMemoryWorld import experiment_media_scene_design
                trial = experiment_media_scene_design(state["record"]["proof"])
                if trial.get("ok") is not True:
                    return _err("knowledge_scene_unavailable",409,detail=trial.get("reason"))
                if not cognitive_workload_checkpoint(token):
                    return _err("knowledge_workload_deferred",409)
                # Revocation during preview must prevent releasing stale evidence.
                if read_media_knowledge_state(digest) != state:
                    return _err("knowledge_changed",409)
                # Persist measured experiment evidence, not a live-world mutation.
                # Store bounded numeric summaries alongside content hashes in Ledger.
                meta = {"evidence_sha256":digest,"scope":"isolated_scene_experiment_only",
                        "artifact_sha256":trial["artifact"]["sha256"],"selected_agent":trial["selected"]["agent"],
                        "design":trial["selected"]["design"],"measurement":trial["artifact_measurement"],
                        "trials":[{"agent":t["agent"],"scale":t["scale"],"area":t["area"]} for t in trial["trials"]]}
                receipt = record_governance_receipt("media_learning","MEDIA_KNOWLEDGE_SCENE_EXPERIMENT",subject_id=digest,
                    verdict="SIMULATED",payload={"evidence_sha256":digest,"result_sha256":hashlib.sha256(json.dumps(trial,sort_keys=True,allow_nan=False).encode()).hexdigest()},
                    metadata=meta,summary="Original measured scene mesh; no live World mutation or real-world proof.")
                if receipt.get("ok") is not True or not receipt.get("receipt_id"):
                    return _err("knowledge_audit_unavailable",503)
                if receipt.get("metadata") != meta or read_media_knowledge_state(digest) != state:
                    return _err("knowledge_experiment_readback_failed",503)
                return _ok(experiment=trial,audit_id=receipt["receipt_id"],execution_authority=False)
            finally:
                _STUDY_RETAIN_LOCK.release()
                cognitive_workload_release(token)
    except Exception:
        return _err("knowledge_operation_unavailable",503)
    return _err("knowledge_invalid_action",400)


def _world_curriculum_operation(data):
    """Existing authenticated media-study lane. No new network or execution authority."""
    action = data.get("action")
    try:
        import sys
        from SarahMemorySynapes import read_world_curriculum_catalog, read_world_curriculum_lesson
        from SarahMemoryCompare import validate_sovereign_agent_packet, compare_media_exact_equation
        from SarahMemoryLedger import record_governance_receipt, get_governance_receipts
        if validate_sovereign_agent_packet({"message_type":"observation","bidirectional":False}).get("passed") is not True:
            return _err("curriculum_compare_denied",403)
        if action == "world_curriculum_catalog":
            if set(data) != {"action","offset"} or type(data["offset"]) is not int or not 0 <= data["offset"] < 512:
                return _err("curriculum_invalid_page",400)
            result = read_world_curriculum_catalog(data["offset"])
            return _ok(catalog=result) if result.get("ok") is True else _err("curriculum_unavailable",503)
        cfg = sys.modules.get("SarahMemoryGlobals")
        if cfg is None or str(getattr(cfg,"SAFE_MODE",True)).strip().lower() not in {"false","0","no","off"}:
            return _err("curriculum_safe_mode",403)
        if data.get("consent") is not True:
            return _err("curriculum_consent_required",403)
        if not _STUDY_RETAIN_LOCK.acquire(blocking=False):
            return _err("study_retention_busy",409)
        try:
            if action in ("world_curriculum_activate","world_curriculum_refresh"):
                digests = data.get("digests")
                if set(data) != {"action","consent","digests"} or type(digests) is not list or not 1 <= len(digests) <= 8 or not all(isinstance(d,str) and re.fullmatch(r"[0-9a-f]{64}",d) for d in digests) or len(set(digests)) != len(digests):
                    return _err("curriculum_invalid_selection",400)
                lessons = [lesson for d in digests if (lesson := read_world_curriculum_lesson(d)) is not None]
                if action == "world_curriculum_activate":
                    meta = {"digests":[x["digest"] for x in lessons],"scope":"exact_arithmetic_simulation_only","training_authority":False}
                    receipt = record_governance_receipt("media_learning","WORLD_CURRICULUM_IMPORT",verdict="SIMULATED",metadata=meta,payload=meta,summary="User-selected promoted lessons; no real-world or training authority.")
                    if receipt.get("ok") is not True or not receipt.get("receipt_id") or receipt.get("metadata") != meta or not any(r.get("receipt_id")==receipt["receipt_id"] and r.get("metadata")==meta and r.get("verdict")=="SIMULATED" for r in get_governance_receipts(domain="media_learning",event_type=receipt.get("event_type",""),limit=8)):
                        return _err("curriculum_audit_unavailable",503)
                    return _ok(lessons=lessons,lease_seconds=75,audit_id=receipt["receipt_id"],execution_authority=False)
                # Renewal is passive readback; no write storm or retained authority.
                return _ok(lessons=lessons,lease_seconds=75,execution_authority=False)
            if action == "world_curriculum_feedback":
                if set(data) != {"action","consent","digest","citizen","generation","tick","variant","answer"} or not isinstance(data["digest"],str) or not re.fullmatch(r"[0-9a-f]{64}",data["digest"]) or not all(type(data[k]) is int and 0 <= data[k] <= 10**9 for k in ("citizen","generation","tick")) or type(data["variant"]) is not int or not 1 <= data["variant"] <= 4 or type(data["answer"]) is not int or abs(data["answer"]) > 10**9:
                    return _err("curriculum_invalid_feedback",400)
                lesson = read_world_curriculum_lesson(data["digest"])
                if not lesson:
                    return _err("curriculum_promotion_required",409)
                a,b,op = lesson["left"],lesson["right"],lesson["operator"]
                # Practice changes one operand for products and sums; division
                # scales the numerator, preserving integer answers. No eval.
                exercise = f"{a*data['variant']}{op}{b}={data['answer']}"
                proof = compare_media_exact_equation(exercise).get("status")
                if proof not in ("exact_arithmetic_verified","exact_arithmetic_contradicted"):
                    return _err("curriculum_unverifiable_feedback",400)
                meta = {"digest":data["digest"],"citizen":data["citizen"],"generation":data["generation"],
                        "tick":data["tick"],"exercise":exercise,"correct":proof=="exact_arithmetic_verified",
                        "identity_and_tick":"client_reported","scope":"simulation_observation_only"}
                # Suppress accidental repeated submission of a recent event.
                recent = get_governance_receipts(domain="media_learning",event_type="WORLD_CURRICULUM_FEEDBACK",subject_id=data["digest"],limit=16)
                duplicate = next((r for r in recent if r.get("metadata")==meta and r.get("verdict")=="SIMULATED"),None)
                if duplicate:
                    return _ok(feedback=meta,audit_id=duplicate["receipt_id"],duplicate=True,training_authority=False,execution_authority=False)
                receipt = record_governance_receipt("media_learning","WORLD_CURRICULUM_FEEDBACK",subject_id=data["digest"],verdict="SIMULATED",metadata=meta,payload=meta,summary="Arithmetic independently rechecked; virtual identity and event not independently authenticated.")
                if receipt.get("ok") is not True or not receipt.get("receipt_id") or receipt.get("metadata") != meta or not any(r.get("receipt_id")==receipt["receipt_id"] and r.get("metadata")==meta and r.get("verdict")=="SIMULATED" for r in get_governance_receipts(domain="media_learning",event_type=receipt.get("event_type",""),limit=8)):
                    return _err("curriculum_audit_unavailable",503)
                return _ok(feedback=meta,audit_id=receipt["receipt_id"],training_authority=False,execution_authority=False)
        finally:
            _STUDY_RETAIN_LOCK.release()
    except Exception:
        return _err("curriculum_unavailable",503)
    return _err("curriculum_invalid_action",400)


@bp.post("/api/media/study")
def media_study():
    global _STUDY_JOB, _STUDY_THREAD
    if not _study_guard(12000):
        return _err("study_not_authorized", 403)
    data = _j()
    if not isinstance(data, dict):
        return _err("invalid_study_request", 400)
    action = data.get("action")
    if action in ("world_curriculum_catalog","world_curriculum_activate","world_curriculum_refresh","world_curriculum_feedback"):
        return _world_curriculum_operation(data)
    if action == "retain":
        return _retain_selected_study_item(data)
    if action in ("knowledge_status","knowledge_promote","knowledge_delete","knowledge_experiment","knowledge_revoke"):
        return _media_knowledge_operation(data)
    if action == "archive" and set(data) == {"action", "offset"}:
        if type(data["offset"]) is not int or not 0 <= data["offset"] < 512:
            return _err("invalid_archive_offset", 400)
        try:
            from SarahMemorySynapes import read_media_study_evidence
            archive = read_media_study_evidence(offset=data["offset"])
            if archive.get("ok") is not True:
                return _err("study_archive_unavailable", 503)
            return _ok(records=archive["records"], more=archive["more"], execution_authority=False, training_authority=False)
        except Exception:
            return _err("study_archive_unavailable", 503)
    if action == "start":
        fields = {"action","category","authenticity","rights_confirmed","captions","source"}
        detached = data.get("detached") is True
        if (set(data) not in (fields, fields | {"detached"}) or ("detached" in data and not detached)
                or not isinstance(data.get("category"), str) or data["category"] not in _STUDY_ALLOWED
                or data.get("authenticity") != "human_documented" or data.get("rights_confirmed") is not True
                or not isinstance(data.get("source"), str) or not 1 <= len(data["source"].strip()) <= 240
                or re.search(r"[\x00-\x1f\x7f]", data["source"])):
            return _err("study_admission_rejected", 400)
        try:
            from SarahMemoryResearch import parse_study_captions
            if not isinstance(data["captions"], str) or len(data["captions"].encode("utf-8")) > 8192:
                raise ValueError("study_caption_limit")
            data["source"].encode("utf-8")
            cues = parse_study_captions(data["captions"], strict=True) if detached else parse_study_captions(data["captions"])
        except (ValueError, TypeError):
            return _err("invalid_or_oversize_captions", 400)
        except Exception:
            return _err("caption_parser_unavailable", 503)
        now = time.monotonic()
        job = {"id":uuid.uuid4().hex,"category":data["category"],"sha256":hashlib.sha256(data["captions"].encode("utf-8")).hexdigest(),"source_sha256":hashlib.sha256(data["source"].encode("utf-8")).hexdigest(),"source":data["source"],"cues":cues,"total":len(cues),"processed":0,"observations":[],"paused":False,"state":"queued","reason":"","created":now,"lease":now,"completion_audited":False}
        if detached and any(a["start_s"] > b["start_s"] for a,b in zip(cues,cues[1:])):
            return _err("caption_sections_out_of_order",400)
        if detached:
            job.update(detached=True, sealed=False, input_bytes=len(data["captions"].encode("utf-8")),
                       section_hashes=[job["sha256"]], teaching=[], state="uploading", reason="awaiting_seal")
        with _STUDY_LOCK:
            if _STUDY_JOB is not None:
                if now - _STUDY_JOB["created"] > 1800:
                    _STUDY_JOB = None
                else:
                    return _err("clear_previous_study_first", 409)
            if not _study_receipt(job,"MEDIA_STUDY_ADMITTED"):
                return _err("study_audit_unavailable", 503)
            _STUDY_JOB = job
            if _STUDY_THREAD is None or not _STUDY_THREAD.is_alive():
                _STUDY_THREAD = threading.Thread(target=_study_worker, name="SarahMemory-caption-preview",daemon=True)
                _STUDY_THREAD.start()
            return _ok(session_id=job["id"], total=job["total"], state=job["state"], execution_authority=False)
    # Existing local authenticated endpoint; no caller-supplied paths or new routes.
    if action == "current" and set(data) == {"action"}:
        with _STUDY_LOCK:
            if _STUDY_JOB and time.monotonic() - _STUDY_JOB["created"] > 1800:
                _STUDY_JOB = None
            job = _STUDY_JOB
            if not job or not job.get("detached"):
                return _ok(state="idle", execution_authority=False)
            return _ok(session_id=job["id"], source=job["source"], state=job["state"], reason=job["reason"],
                       total=job["total"], processed=job["processed"], paused=job["paused"], execution_authority=False)
    if action == "teach" and set(data) == {"action", "session_id", "note", "rights_confirmed"}:
        note = data.get("note")
        if data.get("rights_confirmed") is not True or not isinstance(note,str) or not note.strip() or len(note.encode("utf-8", errors="replace")) > 2048 or re.search(r"[\ud800-\udfff]", note):
            return _err("invalid_teaching_note",400)
        if re.search(r"(?i)\b(password|secret|api[_ -]?key|credential|access[_ -]?token)\b", note):
            return _err("sensitive_teaching_note",400)
        with _STUDY_LOCK:
            job = _STUDY_JOB
            if job and time.monotonic() - job["created"] > 1800:
                _STUDY_JOB = job = None
            if job and (data.get("session_id") != job["id"] or not job.get("detached")):
                return _err("study_session_missing",404)
            if not job and data.get("session_id") not in (None, ""):
                return _err("study_session_missing",404)
            if job and len(job.get("teaching",[])) >= 8:
                return _err("teaching_note_limit",409)
            now = time.monotonic()
            digest = hashlib.sha256(note.strip().encode("utf-8")).hexdigest()
            if job and any(item["sha256"] == digest for item in job.get("teaching",[])):
                return _err("duplicate_teaching_note",409)
            if job is None:
                job = {"id":uuid.uuid4().hex,"category":"education","sha256":digest,"source_sha256":hashlib.sha256(b"user-directed instruction").hexdigest(),"source":"User-directed instruction","cues":[],"total":0,"processed":0,"observations":[],"paused":True,"state":"review_ready","reason":"user_teaching_review","created":now,"lease":now,"completion_audited":False,"detached":True,"sealed":True,"teaching":[]}
            event_job = dict(job, sha256=digest, source_sha256=hashlib.sha256(b"user-directed instruction").hexdigest(), authenticity="user_assertion_not_verified")
            if not _study_receipt(event_job,"MEDIA_USER_TEACHING_REVIEW"):
                return _err("study_audit_unavailable",503)
            job["teaching"].append({"excerpt":note.strip(),"sha256":digest,"status":"user_assertion_unverified"})
            job["paused"] = True
            if job["state"] not in {"review_ready","audit_unavailable","uploading"}:
                job.update(state="paused",reason="user_teaching_priority")
            _STUDY_JOB = job
            if _STUDY_THREAD is None or not _STUDY_THREAD.is_alive():
                _STUDY_THREAD = threading.Thread(target=_study_worker, name="SarahMemory-caption-preview", daemon=True)
                _STUDY_THREAD.start()
            return _ok(session_id=job["id"],state=job["state"],paused=True,total=job["total"],processed=job["processed"],teaching=job["teaching"],execution_authority=False)
    if action == "append" and set(data) == {"action","session_id","captions"}:
        section = data.get("captions")
        try:
            from SarahMemoryResearch import parse_study_captions
            if not isinstance(section,str) or not 1 <= len(section.encode("utf-8")) <= 8192:
                raise ValueError("section_budget")
            cues = parse_study_captions(section, strict=True)
        except Exception:
            return _err("invalid_or_oversize_captions",400)
        with _STUDY_LOCK:
            job = _STUDY_JOB
            if not job or job["id"] != data.get("session_id") or not job.get("detached") or job.get("sealed") or _study_expired(job):
                return _err("study_session_missing_or_sealed",409)
            digest = hashlib.sha256(section.encode("utf-8")).hexdigest()
            if digest in job["section_hashes"]:
                return _err("duplicate_caption_section",409)
            if job["input_bytes"]+len(section.encode("utf-8")) > 65536 or job["total"]+len(cues) > 1000 or len(job["section_hashes"]) >= 32:
                return _err("study_total_budget",400)
            if cues[0]["start_s"] < job["cues"][-1]["start_s"] or any(a["start_s"] > b["start_s"] for a,b in zip(cues,cues[1:])):
                return _err("caption_sections_out_of_order",400)
            chain = hashlib.sha256((job["sha256"]+digest).encode("ascii")).hexdigest()
            if not _study_receipt(dict(job,sha256=chain,total=job["total"]+len(cues)),"MEDIA_STUDY_SECTION_ADMITTED"):
                return _err("study_audit_unavailable",503)
            job["section_hashes"].append(digest);job["sha256"]=chain
            job["input_bytes"]+=len(section.encode("utf-8"));job["cues"].extend(cues);job["total"]+=len(cues)
            return _ok(session_id=job["id"],state=job["state"],total=job["total"],execution_authority=False)
    if set(data) != {"action", "session_id"} or not isinstance(action,str) or action not in {"status", "pause", "resume", "clear", "seal"}:
        return _err("invalid_study_action", 400)
    with _STUDY_LOCK:
        job = _STUDY_JOB
        if not job or data.get("session_id") != job["id"]:
            return _err("study_session_missing",404)
        if action == "seal":
            if not job.get("detached") or job.get("sealed") or _study_expired(job):
                return _err("study_session_missing_or_sealed",409)
            if not _study_receipt(job,"MEDIA_STUDY_SEALED"):
                return _err("study_audit_unavailable",503)
            job.update(sealed=True,state="queued",reason="")
            if _STUDY_THREAD is None or not _STUDY_THREAD.is_alive():
                _STUDY_THREAD=threading.Thread(target=_study_worker,name="SarahMemory-caption-preview",daemon=True)
                _STUDY_THREAD.start()
            return _ok(session_id=job["id"],state=job["state"],total=job["total"],execution_authority=False)
        if action == "clear":
            if job.get("retaining"):
                return _err("study_retention_busy", 409)
            _STUDY_JOB = None
            return _ok(state="cleared")
        now = time.monotonic()
        if (not job.get("detached") and now - job["lease"] > 90) or now - job["created"] > 1800:
            _STUDY_JOB = None
            return _err("study_session_expired",404)
        job["lease"] = now
        if action == "pause":
            job["paused"] = True
            if job["state"] not in {"review_ready","audit_unavailable"}:
                job.update(state="paused", reason="user_paused")
        elif action == "resume":
            job["paused"] = False
        if job["state"] == "review_ready" and not job["completion_audited"]:
            job["completion_audited"] = _study_receipt(job,"MEDIA_STUDY_REVIEW_READY")
            if not job["completion_audited"]:
                job.update(state="audit_unavailable",reason="completion_audit_failed",observations=[])
        return _ok(session_id=job["id"], source=job["source"], state=job["state"], reason=job["reason"], total=job["total"], processed=job["processed"], paused=job["paused"], observations=job["observations"] if job["completion_audited"] else [], review=job.get("review") if job["completion_audited"] else None, teaching=job.get("teaching",[]), execution_authority=False, training_authority=False, world_mutation_authority=False)


@bp.post("/api/media/related-videos")
def media_related_videos():
    import asyncio
    if not _study_guard(2048):
        return _err("media_search_not_authorized",403)
    data = _j()
    if not isinstance(data,dict) or set(data) != {"topic"} or not isinstance(data["topic"],str) or not 1 <= len(data["topic"]) <= 240:
        return _err("invalid_media_topic",400)
    try:
        from SarahMemoryResearch import discover_related_videos, _external_research_allowed
        if not _external_research_allowed("web"):
            return _err("external_source_policy_denied",403)
        if not _MEDIA_DISCOVERY_SLOTS.acquire(blocking=False):
            return _err("media_discovery_busy",429)
        try:
            rows = asyncio.run(discover_related_videos(data["topic"]))
            if not _external_research_allowed("web"):
                return _err("external_source_policy_revoked",403)
            receipt = _media_discovery_receipt(-1, "related_video_search", "discovered" if rows else "no_candidates", len(rows), "media_related_"+uuid.uuid4().hex)
            if rows and not receipt.get("recorded"):
                return _err("media_discovery_audit_unavailable",503)
            return _ok(candidates=rows,audit=receipt,playback_verified=False,execution_authority=False)
        finally:
            _MEDIA_DISCOVERY_SLOTS.release()
    except Exception:
        return _err("media_search_unavailable",503)


@bp.get("/api/media/capabilities")
def media_capabilities():
    return _ok(
        ts=_now(),
        version=PROJECT_VERSION,
        export_root=_get_export_root(),
        limits={
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_inline_b64_bytes": MAX_INLINE_B64_BYTES,
            "max_export_bytes_hint": MAX_EXPORT_BYTES_HINT,
        },
        engines=_probe_engines(),
        image_generation=_image_capability_preflight(),
        playback={"vlc": _probe_local_vlc(), "vlc_decoder_session": True, "related_video_search": True, "caption_study_preview": True, "caption_study_detached": True, "user_instruction_review": True, "media_evidence_archive_registered": True, "media_evidence_verified_scope": "exact_arithmetic_only", "media_evidence_requires_consent": True, "media_knowledge_lifecycle_registered": True, "media_knowledge_scope": "exact_arithmetic_application_only", "media_world_experiment_scope": "isolated_scene_experiment_only", "caption_study_training": False, "media_rhythm_registered": True, "media_rhythm_scope": "presentation_only", "execution_authority": False},
    )


# ---------------------------------------------------------------------------
# WebUI Convenience Endpoints (v9.0.0)
# These match the frontend contract used by CreativeToolsPanel.tsx:
#   POST /api/creative/image | /api/creative/music | /api/creative/video
# They are thin wrappers over the job system, returning a direct downloadable URL.
# ---------------------------------------------------------------------------

_IMAGE_JOB_SLOT = threading.Lock()
_IMAGE_JOB_STATE = threading.RLock()

def _image_error(code, *, detail="", diagnostics=None, job_id=None):
    return {"ok":False,"success":False,"status":"error","error":code,"detail":detail or code,
            "diagnostics":diagnostics or {}, "job_id":job_id,"execution_authority":False}

def _image_capability_preflight():
    try:
        from SarahMemoryLLM import get_generation_selection_status
        return get_generation_selection_status().get("image_generation", {"status":"unavailable"})
    except Exception:
        return {"status":"image_registry_unavailable", "inference_verified":False}

def _completed_image_artifact(job_id: str, filename=None, *, read_bytes=False):
    """Resolve one manifest-owned artifact, without creating folders or following links."""
    if (not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id)
            or ".." in job_id or job_id.endswith(".")):
        raise ValueError("invalid_image_job_id")
    root = Path(_get_export_root()).resolve() / "jobs"
    jd = root / job_id
    mp = jd / "manifest.json"
    if (root.is_symlink() or jd.is_symlink() or mp.is_symlink() or not mp.is_file()
            or mp.stat().st_size > 2*1024*1024 or jd.resolve().parent != root):
        raise ValueError("image_manifest_unavailable")
    manifest = _read_json(str(mp))
    if (manifest.get("job_id") != job_id or manifest.get("kind") != "image"
            or manifest.get("status") != "completed" or manifest.get("artifact_type") not in
            {"generated_unverified","verified_generated_image"}):
        raise ValueError("image_artifact_not_complete")
    arts = manifest.get("artifacts")
    if not isinstance(arts, list) or len(arts) > 16:
        raise ValueError("image_manifest_invalid")
    matches = [a for a in arts if isinstance(a,dict) and a.get("role")=="image"
               and (filename is None or a.get("filename")==filename)]
    if len(matches)!=1:
        raise ValueError("image_artifact_reference_ambiguous")
    art = matches[0]
    name = art.get("filename")
    if (not isinstance(name,str) or not name or name.startswith(".")
            or _sanitize_filename(name,"") != name or not re.fullmatch(r"[A-Za-z0-9._-]{1,255}",name)
            or Path(name).suffix.lower() not in {".png",".jpg",".jpeg",".webp"}
            or art.get("mime") not in {"image/png","image/jpeg","image/webp"}
            or type(art.get("size_bytes")) is not int or not 0<art["size_bytes"]<=32*1024*1024
            or not re.fullmatch(r"[a-fA-F0-9]{64}",str(art.get("sha256") or ""))):
        raise ValueError("image_artifact_reference_invalid")
    file = jd/name
    if (file.is_symlink() or not file.is_file() or file.resolve().parent != jd.resolve()
            or file.stat().st_size != art["size_bytes"]):
        raise ValueError("image_artifact_integrity_failed")
    raw = None
    if read_bytes:
        with file.open("rb") as stream:
            raw = stream.read(art["size_bytes"]+1)
        if len(raw)!=art["size_bytes"] or hashlib.sha256(raw).hexdigest()!=art["sha256"]:
            raise ValueError("image_artifact_integrity_failed")
    return manifest,art,file,raw


def _local_image_library_access(*, write=False):
    """The local output catalog and visual study are operator-only."""
    remote = str(getattr(request,"remote_addr","") or "")
    if remote not in {"127.0.0.1","::1"}:
        return False
    if any(request.headers.get(k) for k in ("Forwarded","X-Forwarded-For","X-Forwarded-Host","X-Forwarded-Proto",
            "X-SarahMemory-Agent-Id","X-SarahMemory-Agent-Signature","X-SarahMemory-Agent-Passport-Id","X-SarahMemory-Passport-Id","X-SarahMemory-Return-Nonce")):
        return False
    if write:
        from urllib.parse import urlsplit
        host=str(getattr(request,"host_url","") or "")
        origin=str(request.headers.get("Origin") or "")
        if (not origin or origin.rstrip("/") != host.rstrip("/") or
                urlsplit(host).hostname not in {"localhost","127.0.0.1","::1"}
                or request.headers.get("Sec-Fetch-Site","") not in {"","same-origin"}):
            return False
    return _verify_auth(_body_bytes() if write else b"") and _download_allowed()


def _local_image_checker_mode():
    """Choose the optional image classifier policy from the private request boundary.

    The caller cannot supply this authority in a JSON payload. Missing request
    context, unknown settings, nonlocal/forwarded requests, or failed authorization
    keep the installed model's native behavior.
    """
    if os.environ.get("SARAHMEMORY_LOCAL_IMAGE_CHECKER", "off").strip().lower() != "off":
        return "model_default"
    try:
        if _local_image_library_access(write=True):
            return "owner_local_optional_off"
    except Exception:
        pass
    return "model_default"


# A fixed-size, versioned material palette. It has no geometry or World write
# authority. Each recipe is a surface swatch, never a scene or model mesh.
_WORLD_MATERIALS = {
    "grass": ("short dense meadow grass, fine interwoven blades, patches of soil", ("grass","field","meadow")),
    "asphalt": ("fine road asphalt aggregate and small stones, no road markings", ("road","asphalt")),
    "stone": ("weathered granite and basalt stone grain, fine mineral flecks", ("rock","stone")),
    "sand": ("fine windblown sand grains and subtle ripples", ("sand","beach")),
    "snow": ("compact granular snow and ice crystals, fine surface detail", ("snow","ice")),
    "masonry": ("close-up neutral masonry with fine sandstone and concrete grain", ("wall","building","brick")),
    "roof": ("weathered neutral slate roofing surface, fine layered texture", ("roof","slate")),
    "bark": ("rough tree bark, small vertical ridges and natural fissures", ("tree","bark")),
    "foliage": ("dense overlapping small leaf surface details, fine veins", ("leaf","plant","tree")),
    "fabric": ("woven cotton and linen textile fibers, subtle uniform weave", ("fabric","clothing","shirt")),
    "fur": ("short animal coat with fine hair strands and subtle tonal variation", ("dog","sheep","horse","deer","cat")),
    "metal": ("matte weathered painted steel microtexture, fine brushed grain", ("metal","car","truck"))
}
_WORLD_MATERIAL_ATTEMPTS = 8
_WORLD_MATERIAL_ID_PATTERN = r"worldmat_v1_([a-z]+)_([1-8])"

def _world_material_id(key, attempt):
    return f"worldmat_v1_{key}_{attempt}"

def _world_material_manifest(key, attempt):
    root=Path(_get_export_root()).resolve()/"jobs"
    jd=root/_world_material_id(key,attempt)
    path=jd/"manifest.json"
    if root.is_symlink() or jd.is_symlink() or path.is_symlink():
        return {"status":"invalid"}
    if not path.exists():
        return {"status":"invalid"} if jd.exists() and (not jd.is_dir() or any(os.scandir(jd))) else {}
    try:
        if not path.is_file() or path.stat().st_size>2*1024*1024:return {"status":"invalid"}
        m=_read_json(str(path))
        if m.get("job_id")!=_world_material_id(key,attempt) or (m.get("request") or {}).get("world_material",{}).get("key")!=key:
            return {"status":"invalid"}
        return m
    except Exception:
        return {"status":"invalid"}

def _world_material_score(audit):
    """A comparable surface-readability score, never a semantic realism score."""
    import math
    try:
        if audit.get("passed") is not True:return -1.0
        detail=float(audit["local_detail"]); seam=float(audit["source_seam_error"])
        variation=float(audit["large_scale_variation"]); clip=float(audit["clipped_fraction"])
        if not all(math.isfinite(v) and v>=0 for v in (detail,seam,variation,clip)) or clip>1:return -1.0
        # Reward distributed texture detail, discourage clipping, directional seams
        # and excessive broad illumination changes. Saturate the detail term.
        return round(.45*min(detail/18,1)+.25*(1-min(seam/45,1))+
                     .20*(1-min(variation/40,1))+.10*(1-clip),4)
    except (ValueError,TypeError,KeyError,AttributeError):return -1.0


def _world_material_age(manifest):
    try:return max(0.,time.time()-datetime.fromisoformat(str(manifest.get("updated_at")).replace("Z","+00:00")).timestamp())
    except (ValueError,TypeError,OverflowError):return 0.


def _world_material_catalog():
    """Keep the best measured, hash-checked prior tile while reviewing revisions."""
    rows=[]
    for key in _WORLD_MATERIALS:
        row={"key":key,"status":"pending","next_attempt":None,"revision_state":"waiting",
             "attempts":0,"capacity":_WORLD_MATERIAL_ATTEMPTS}
        best=None;best_score=-1.;last=None
        for attempt in range(1,_WORLD_MATERIAL_ATTEMPTS+1):
            m=_world_material_manifest(key,attempt)
            if not m:
                # A fresh proposal only after the first palette is prioritized.
                # Runtime failures cool down longer, successful/quality reviews
                # wait two minutes. Old receipts remain immutable.
                age=_world_material_age(last) if last else float("inf")
                runtime_error=bool(last and last.get("status")=="error" and
                    (last.get("errors") or [""])[0]!="world_texture_quality_rejected")
                delay=600 if runtime_error else (120 if best else 15)
                if last and age<delay:
                    row.update(revision_state="cooldown",retry_after_s=max(1,int(delay-age)+1))
                else:
                    row.update(revision_state="pending",next_attempt=attempt)
                break
            row["attempts"]=attempt
            status=m.get("status","invalid")
            if status=="completed":
                try:
                    audit=m.get("world_material_quality") or {}
                    score=_world_material_score(audit)
                    if score<0:raise ValueError("missing_quality")
                    # Avoid visual churn from near-ties.
                    if best is None or score>best_score+.015:
                        _,a,_,_=_completed_image_artifact(_world_material_id(key,attempt),"material.png",read_bytes=True)
                        best_score=score
                        best={"job_id":m["job_id"],"sha256":a["sha256"],
                              "preview":f"/api/media/job/download?job_id={m['job_id']}&filename=material.png&inline=1",
                              "quality":audit,"score":score,"accepted_attempt":attempt,
                              "research":(m.get("request") or {}).get("world_material",{}).get("research"),
                              "knowledge":(m.get("request") or {}).get("world_material",{}).get("knowledge")}
                except (ValueError,OSError,TypeError,KeyError,AttributeError):
                    row.update(revision_state="invalid_review",reason="artifact_or_quality_invalid")
                    break
            elif status in {"running","cancel_requested"}:
                if _IMAGE_JOB_SLOT.locked() or _world_material_age(m)<=1800:
                    row.update(revision_state="running")
                    break
                row["reason"]="interrupted_previous_job"
            elif status=="invalid":
                row.update(revision_state="invalid_review",reason="receipt_invalid")
                break
            elif status in {"error","cancelled"}:
                row["reason"]=str((m.get("errors") or [status])[0])[:120]
            else:
                row.update(revision_state="invalid_review",reason="unknown_receipt_state")
                break
            last=m
        else:row["revision_state"]="reviewed"
        if best:row.update(best,status="ready")
        elif row["revision_state"]=="running":row["status"]="running"
        elif row["revision_state"]=="invalid_review":row["status"]="invalid"
        elif row["next_attempt"] is None:row["status"]="retained_fallback"
        rows.append(row)
    return rows

def _world_material_reference(terms):
    try:
        from SarahMemorySystemIndexer import search_visual_library
        approved=search_visual_library(terms)
        if approved:return approved
    except Exception:pass
    # Read only a small prefix of explicitly studied reference receipts. No
    # webcam recording, recursive file walk, external query or OCR instruction.
    from itertools import islice
    root=Path(_get_export_root()).resolve()/"references"
    if root.is_symlink() or not root.is_dir():return None
    try:
        with os.scandir(root) as entries:
            names=sorted(e.name for e in islice(entries,24) if re.fullmatch(r"[a-f0-9]{64}",e.name) and e.is_dir(follow_symlinks=False))
        for sha in names:
            try:
                rec,_=_stored_visual_reference(sha)
                if (rec.get("source") or {}).get("kind")=="generated_artifact":continue
                obs=rec.get("observations") or {}
                matched=sorted(set(terms)&{str(t).lower() for t in obs.get("subjects",[])[:32]})
                if not matched:continue
                return {"sha256":sha,"observed_subjects":matched,"source":"approved_local_reference_observation"}
            except Exception:continue
    except OSError:pass
    return None

def _world_material_quality(image):
    """Bounded pixel checks; not semantic recognition or physical height truth."""
    import numpy as np
    from PIL import Image
    pixels=np.asarray(image.convert("L").resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32)
    std=float(pixels.std())
    clipped=float(((pixels<5)|(pixels>250)).mean())
    # Reject nearly uniform, blown-out, and large isolated foreground structures.
    blocks=pixels.reshape(4,64,4,64).transpose(0,2,1,3).reshape(16,4096)
    detail=float(np.median(blocks.std(axis=1)))
    variation=float(blocks.mean(axis=1).std())
    seam=float((np.abs(pixels[0]-pixels[-1]).mean()+np.abs(pixels[:,0]-pixels[:,-1]).mean())/2)
    passed=bool(std>=3 and detail>=2 and clipped<.65 and variation<=max(34,detail*3.5))
    return {"passed":passed,"contrast":round(std,2),"local_detail":round(detail,2),
            "large_scale_variation":round(variation,2),"clipped_fraction":round(clipped,3),
            "source_seam_error":round(seam,2),"semantic_verified":False,"height_verified":False}

def _world_material_neutral_tile(image):
    # Preserve local texture variation; neutralize illumination/color for
    # existing climate and citizen colors. Feather opposite edges to match.
    import numpy as np
    from PIL import Image
    a=np.asarray(image.convert("L"),dtype=np.float32)
    a=np.clip(222+(a-a.mean())*(22/max(5,float(a.std()))),145,255)
    n=min(24,a.shape[0]//4,a.shape[1]//4)
    for i in range(n):
        w=(1-i/n)*.5
        left=a[:,i].copy();right=a[:,-i-1].copy()
        a[:,i]=left*(1-w)+right*w;a[:,-i-1]=right*(1-w)+left*w
    for i in range(n):
        w=(1-i/n)*.5
        top=a[i,:].copy();bottom=a[-i-1,:].copy()
        a[i,:]=top*(1-w)+bottom*w;a[-i-1,:]=bottom*(1-w)+top*w
    return Image.fromarray(np.rint(a).astype("uint8")).convert("RGB")

def _world_material_research(key, terms):
    """Retrieve local knowledge and recent synthetic observations as review evidence.
    Retrieved text is never executed or copied verbatim into a generation prompt.
    """
    query=f"Physically based rendering {key} material surface roughness shading texture detail"
    out={"query":query,"source":"local_none","status":"no_local_evidence","network_used":False,
         "scene_observation":None,"recognized_concepts":[]}
    try:
        from SarahMemoryResearch import get_local_research_data
        data=get_local_research_data(query,intent="question",allow_local_llm=False)
        raw=data.get("snippet") or data.get("data")
        if isinstance(raw,str) and raw.strip() and str(data.get("source") or "").startswith("local") and data.get("source") not in {"local_none","local_disabled","local_error"}:
            sample=raw[:12000].lower()
            concepts=[x for x in ("roughness","normal map","bump map","albedo","diffuse","specular","occlusion","seamless","texture") if x in sample]
            out.update(source=str(data.get("source"))[:100],status="local_evidence_retrieved",
                       evidence_sha256=hashlib.sha256(raw[:12000].encode("utf-8","replace")).hexdigest(),
                       recognized_concepts=concepts)
    except Exception:out["status"]="local_research_unavailable"
    try:
        import hmac
        from SarahMemoryLedger import get_governance_receipts,_tx_proof
        for r in get_governance_receipts(domain="world_vision",event_type="WORLD_VIRTUAL_FRAME_OBSERVATION",limit=8):
            m=r.get("metadata") or {}
            proof=r.get("receipt_hash")
            if (r.get("verdict")!="SIMULATED" or m.get("learning_allowed") is not False or
                    m.get("source")!="synthetic_browser_frame" or not isinstance(proof,str) or
                    not hmac.compare_digest(_tx_proof({k:v for k,v in r.items() if k!="receipt_hash"}),proof)):
                continue
            labels={str(v).lower().split(" (",1)[0] for v in m.get("visual_classes",[])[:8] if isinstance(v,str)}
            matched=sorted(set(terms)&labels) if m.get("method")=="model" else []
            out["scene_observation"]={"receipt_id":r.get("receipt_id"),"method":m.get("method"),
              "knowledge_gap":"object_identity_unresolved" if m.get("method")!="model" else ("material_subject_not_detected" if not matched else None),
              "matched_subjects":matched,"target_count":m.get("target_count"),"unclassified_regions":m.get("target_count") if m.get("method")!="model" else None,"synthetic_only":True}
            break
    except Exception:pass
    return out


def _run_world_material(payload):
    if not _local_image_library_access(write=True):
        return _image_error("world_material_unauthorized")
    if set(payload)!={"world_material","attempt"} or not isinstance(payload.get("world_material"),str):
        return _image_error("invalid_world_material_request")
    key=payload["world_material"];attempt=payload["attempt"]
    if key not in _WORLD_MATERIALS or type(attempt) is not int or not 1 <= attempt <= _WORLD_MATERIAL_ATTEMPTS:
        return _image_error("invalid_world_material_request")
    row=next(r for r in _world_material_catalog() if r["key"]==key)
    if row.get("next_attempt")!=attempt:return _image_error("world_material_not_pending")
    if _IMAGE_JOB_SLOT.locked():
        return _image_error("local_image_model_busy")
    preflight=_image_capability_preflight()
    if preflight.get("status")!="metadata_present":
        return _image_error("world_material_model_unavailable",diagnostics=preflight)
    try:
        from SarahMemoryCognitiveCompass import cognitive_workload_claim,cognitive_workload_checkpoint,cognitive_workload_release
        token=cognitive_workload_claim("study")
    except Exception:return _image_error("world_material_workload_unavailable")
    if not token:return _image_error("world_material_workload_busy")
    with _theme_scope('World materials'):
        try:
            description,terms=_WORLD_MATERIALS[key]
            local_reference=_world_material_reference(terms)
            knowledge=_world_material_research(key,terms)
            prompt=f"Seamless neutral material texture swatch, {description}, macro orthographic surface scan, edge to edge repeating texture, diffuse even light, no perspective, no objects or text"
            feedback=[]
            if attempt>1:
                previous=_world_material_manifest(key,attempt-1).get("world_material_quality") or {}
                def measured(name,default):
                    value=previous.get(name,default)
                    return value if type(value) in (float,int) else default
                if measured("local_detail",0)<12:feedback.append("sharper evenly distributed fine surface detail")
                if measured("source_seam_error",99)>12:feedback.append("continuous matching opposite edges, no dark borders")
                if measured("large_scale_variation",99)>18:feedback.append("uniform illumination and scale throughout")
                if measured("clipped_fraction",1)>.12:feedback.append("preserve highlight and shadow detail, no clipping")
                feedback.append(("micro surface relief under diffuse light","fine irregular natural texture","consistent orthographic material scan")[(attempt-2)%3])
                prompt+=", "+", ".join(feedback)
            concepts=knowledge.get("recognized_concepts",[])
            if "roughness" in concepts or "normal map" in concepts or "bump map" in concepts:
                prompt+=", physically plausible micro surface texture"
            matched=(knowledge.get("scene_observation") or {}).get("matched_subjects") or []
            if matched:prompt+=", surface characteristic of "+", ".join(matched)
            if local_reference:
                ref_terms=sorted(set(terms)&set(local_reference.get("observed_subjects",[])+local_reference.get("caption_candidates",[])))
                if ref_terms:prompt+=", natural surface characteristic of "+", ".join(ref_terms)
                detail=(local_reference.get("visual_features") or {}).get("detail")
                if type(detail) in (int,float):
                    prompt+=", fine visible surface variation" if detail>=18 else ", subtle continuous low-frequency surface detail"
            resolution=512 if attempt<=2 else 1024
            request={"prompt":prompt,"width":resolution,"height":resolution,"quality":"high" if attempt>2 else "standard","style":"default","format":"png",
                     "filename":"material.png","job_id":_world_material_id(key,attempt),
                     "seed":int(hashlib.sha256(f"worldmat-v1:{key}:{attempt}".encode()).hexdigest()[:8],16),
                     "generation_mode":"single"}
            evidence={"key":key,"version":1,"attempt":attempt,"research":local_reference or {"source":"local_surface_recipe","reference_match":False},
                      "knowledge":knowledge,"revision_feedback":feedback,"evaluation":"pixel_detail_seam_variation_not_semantic",
                      "prior_accepted_job":row.get("job_id"),"prior_score":row.get("score"),
                      "execution_authority":False}
            if not cognitive_workload_checkpoint(token):return _image_error("world_material_workload_busy")
            return run_creative_image_job(request,world_material=evidence)
        finally:cognitive_workload_release(token)


@bp.get("/api/media/job/images")
def media_job_images():
    """Page the existing media_jobs index; do not recursively inspect the disk."""
    if not _local_image_library_access():
        return _err("image_library_unauthorized",401)
    if request.args.get("world_materials")=="1":
        return _ok(items=_world_material_catalog(),version=1,capacity=len(_WORLD_MATERIALS),execution_authority=False)
    try:
        limit=int(request.args.get("limit","12"))
        offset=int(request.args.get("offset","0"))
        if not 1<=limit<=24 or not 0<=offset<=10000:
            raise ValueError()
    except (TypeError,ValueError):
        return _err("invalid_image_library_page",400)
    if not _require_injected():
        return _err("image_library_index_unavailable",503,export_root=str(Path(_get_export_root()).resolve()))
    con=None
    try:
        con=_CONNECT_SQLITE(_META_DB)
        rows=con.execute("SELECT job_id FROM media_jobs WHERE kind=? AND status=? ORDER BY created_ts DESC,job_id DESC LIMIT ? OFFSET ?",
                         ("image","completed",limit+1,offset)).fetchall()
        items=[]
        skipped=0
        for row in rows[:limit]:
            try:
                job=str(row[0])
                m,a,path,_=_completed_image_artifact(job)
                gen=m.get("generation") or {}
                req=m.get("request") or {}
                url=f"/api/media/job/download?job_id={job}&filename={a['filename']}"
                items.append({"id":job,"type":"image","status":"complete","job_id":job,"filename":a["filename"],
                              "url":url,"preview":url+"&inline=1","thumbnail":url+"&inline=1&thumbnail=1","sha256":a["sha256"],"size_bytes":a["size_bytes"],
                              "relative_path":str(Path("jobs")/job/a["filename"]),"created_at":m.get("created_at"),
                              "prompt":str(req.get("prompt") or "")[:4000],"artifact_type":m.get("artifact_type"),
                              "generation":{k:gen[k] for k in ("model","pipeline","seed","width","height","quality","cooperation") if k in gen}})
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
                skipped+=1
        return _ok(items=items,export_root=str(Path(_get_export_root()).resolve()),
                   offset=offset,next_offset=offset+limit if len(rows)>limit and offset+limit<=10000 else None,
                   skipped=skipped,integrity="verified_on_download",execution_authority=False)
    except Exception:
        return _err("image_library_index_unavailable",503,export_root=str(Path(_get_export_root()).resolve()))
    finally:
        if con is not None:
            con.close()


def _image_reference_bytes(ref):
    if not isinstance(ref,dict) or set(ref)!={"job_id","filename"}:
        raise ValueError("invalid_image_reference")
    if not _download_allowed():
        raise ValueError("image_source_download_unauthorized")
    return _completed_image_artifact(ref["job_id"],ref["filename"],read_bytes=True)


def _copy_verified_upload(stream, target, length, expected_digest=None):
    """Publish no partial part. Exclusive create protects prior artifacts."""
    digest=hashlib.sha256()
    created=False
    target=Path(target)
    try:
        stream.seek(0)
        with target.open("xb") as handle:
            created=True
            for block in iter(lambda:stream.read(1024*1024),b""):
                if handle.write(block)!=len(block):
                    raise OSError("short write")
                digest.update(block)
            handle.flush()
            os.fsync(handle.fileno())
        if target.stat().st_size!=length or (expected_digest and expected_digest!=digest.hexdigest()):
            raise ValueError("uploaded_source_mismatch")
        with target.open("rb") as check:
            if hashlib.file_digest(check,"sha256").digest()!=digest.digest():
                raise ValueError("uploaded_source_mismatch")
        return digest.hexdigest()
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise


def _creative_upload_pixels(raw):
    """Use the inspected bytes locally. Keep the reference master separate from working pixels."""
    import warnings
    from PIL import Image, ImageOps
    from io import BytesIO
    formats={"image/png":"PNG","image/jpeg":"JPEG","image/webp":"WEBP"}
    if isinstance(raw,str):
        # Compatibility for older JSON clients. Form uploads never use the inline decoder.
        header,sep,token=raw.partition(",")
        if not sep or header not in {"data:"+m+";base64" for m in formats}:
            raise ValueError("invalid_seed_image")
        mime=header[5:-7]
        stream=BytesIO(_b64d(token))
        expected=None
    else:
        if (getattr(request,"mimetype","")!="multipart/form-data"
                or request.environ.get("sarah.file_payload",{}).get("seed_image") is not raw):
            raise ValueError("uninspected_reference_part")
        expected=request.environ.get("sarah.seed_evidence")
        if not isinstance(expected,dict):
            raise ValueError("uninspected_reference_part")
        stream=raw.stream
        mime=raw.mimetype
    stream.seek(0)
    sha=hashlib.file_digest(stream,"sha256").hexdigest()
    length=stream.seek(0,2)
    stream.seek(0)
    if not length or mime not in formats:
        raise ValueError("invalid_seed_image")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(stream,formats=[formats[mime]]) as im:
            evidence={"sha256":sha,"bytes":length,"width":im.width,"height":im.height,"mime":mime}
            if expected is not None and expected!=evidence:
                raise ValueError("uploaded_source_mismatch")
            if im.format!=formats[mime] or min(im.size)<1 or getattr(im,"is_animated",False):
                raise ValueError("invalid_reference_dimensions")
            # JPEG draft reduces decoder memory. Orientation is applied once.
            im.thumbnail((2048,2048), Image.Resampling.LANCZOS)
            im.load()
            raster=ImageOps.exif_transpose(im).convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB")
            raster.info.clear()
    stream.seek(0)
    return stream,evidence,raster


def run_creative_reference_study(payload):
    """Analyze only explicitly chosen pixels; save a bounded, deduplicated observation receipt."""
    from io import BytesIO
    import shutil
    try:
        from PIL import Image
    except ImportError:
        return {"ok":False,"error":"local_image_pillow_missing"}
    if not isinstance(payload,dict) or set(payload)-{"prompt","seed_image","source_image","capture_current_view"}:
        return {"ok":False,"error":"invalid_reference_request"}
    if sum(k in payload for k in ("seed_image","source_image","capture_current_view"))!=1:
        return {"ok":False,"error":"select_exactly_one_reference"}
    if not _IMAGE_JOB_SLOT.acquire(blocking=False):
        return {"ok":False,"error":"local_image_model_busy"}
    with _theme_scope("Reference study"):
        stage=None
        try:
            upload=None
            if "seed_image" in payload:
                upload,proof,working=_creative_upload_pixels(payload["seed_image"])
                sha=proof["sha256"]
                original_bytes=proof["bytes"]
                fmt={"image/png":"PNG","image/jpeg":"JPEG","image/webp":"WEBP"}[proof["mime"]]
                dims=list(working.size)
                source={"kind":"user_selected_upload","original_dimensions":[proof["width"],proof["height"]]}
            elif "source_image" in payload:
                prior,art,_,blob=_image_reference_bytes(payload["source_image"])
                source={"kind":"generated_artifact","job_id":prior["job_id"],"filename":art["filename"]}
            else:
                # Camera frames already follow the distinct bounded camera transport.
                snapshot=None
                if "capture_current_view" in payload:
                    if payload["capture_current_view"] is not True:
                        raise ValueError("invalid_reference_capture_request")
                    try:
                        from .appvision import get_latest_cached_frame_for_chat
                    except ImportError:
                        from appvision import get_latest_cached_frame_for_chat
                    snapshot=get_latest_cached_frame_for_chat()
                    if (not snapshot.get("ok") or snapshot.get("source") not in
                            {"webcam_overlay","hal_theme_observation","vision_screen_live_submit","vision_screen_analyze","local_camera"}
                            or not snapshot.get("frame_id")):
                        raise ValueError("no_fresh_approved_camera_frame")
                    raw=snapshot.get("data_url")
                if not isinstance(raw,str) or len(raw)>2800000:
                    raise ValueError("invalid_reference_image")
                hdr,sep,token=raw.partition(",")
                formats={"data:image/png;base64":"PNG","data:image/jpeg;base64":"JPEG","data:image/webp;base64":"WEBP"}
                if not sep or hdr not in formats:
                    raise ValueError("invalid_reference_encoding")
                blob=_b64d(token)
                if not 0<len(blob)<=2*1024*1024:
                    raise ValueError("reference_size_exceeded")
                source={"kind":"user_selected_camera_snapshot","frame_id":str(snapshot["frame_id"])[:128],
                        "capture_source":snapshot["source"],"captured_at":snapshot.get("image_cached_ts")}
            if upload is None:
                with Image.open(BytesIO(blob)) as im:
                    fmt=im.format
                    if (fmt not in {"PNG","JPEG","WEBP"} or ("source_image" not in payload and fmt!=formats[hdr])
                            or min(im.size)<1 or max(im.size)>2048 or im.width*im.height>4194304 or getattr(im,"is_animated",False)):
                        raise ValueError("invalid_reference_dimensions")
                    dims=list(im.size)
                    im.verify()
                sha=hashlib.sha256(blob).hexdigest()
                original_bytes=len(blob)
            base=Path(_get_export_root()).resolve()
            root=base/"references"
            if root.is_symlink():
                raise ValueError("invalid_reference_directory")
            root.mkdir(exist_ok=True)
            if root.resolve().parent!=base:
                raise ValueError("invalid_reference_directory")
            dest=root/sha
            if dest.exists():
                current,_=_stored_visual_reference(sha,read_bytes=True)
                if current["bytes"]!=original_bytes:
                    raise ValueError("reference_receipt_invalid")
                return {"ok":True,"duplicate":True,"reference":current,"relative_path":str(Path("references")/sha/"manifest.json")}
            stage=Path(tempfile.mkdtemp(prefix=".reference-",dir=str(root)))
            image_path=stage/("source."+{"PNG":"png","JPEG":"jpg","WEBP":"webp"}[fmt])
            analysis_path=image_path
            if upload is not None:
                _copy_verified_upload(upload,image_path,original_bytes,sha)
                analysis_path=stage/"working.png"
                working.save(analysis_path,"PNG")
                with analysis_path.open("rb") as preview:
                    source["working_sha256"]=hashlib.file_digest(preview,"sha256").hexdigest()
                source["working_bytes"]=analysis_path.stat().st_size
                with Image.open(analysis_path) as preview:
                    if list(preview.size)!=dims:
                        raise ValueError("invalid_working_dimensions")
                    preview.verify()
            else:
                _write_bytes(str(image_path),blob)
            from SarahMemoryCanvasStudio import CanvasStudio
            analysis=CanvasStudio().read_and_understand_existing(str(analysis_path))
            if not analysis.get("ok"):
                raise ValueError("reference_analysis_unavailable")
            obs=analysis.get("analysis") or {}
            summary=obs.get("summary") or {}
            colors=obs.get("color") or {}
            comp=obs.get("composition") or {}
            if colors.get("error") or comp.get("error") or not colors.get("dominant_palette") or not comp.get("resolution"):
                raise ValueError("reference_measurements_unavailable")
            # Keep measured visual features and observation status. OCR text and
            # detector free-form output are not executable instructions or prompts.
            subjects=list(dict.fromkeys(str(x)[:80] for x in (summary.get("observed_subjects") or [])[:32] if isinstance(x,str)))
            spatial=[]
            for d in ((obs.get("objects") or {}).get("detections") or [])[:64]:
                if not isinstance(d,dict):continue
                bbox=d.get("bbox");conf=d.get("confidence")
                if (not isinstance(bbox,(list,tuple)) or len(bbox)!=4 or any(type(x) is not int for x in bbox)
                        or type(conf) not in (float,int) or not 0<=conf<=1
                        or not (0<=bbox[0]<bbox[2]<=dims[0] and 0<=bbox[1]<bbox[3]<=dims[1])):continue
                spatial.append({"label":str(d.get("label") or "")[:80],"bbox":list(bbox),"confidence":conf,
                                "models":[str(x)[:120] for x in (d.get("corroborating_models") or [d.get("model")])[:12] if isinstance(x,str)],
                                "confidence_basis":"detector_report_not_verified_fact"})
            if source["kind"]=="generated_artifact":
                image_path.unlink()
            else:
                source["filename"]=image_path.name
            receipt={"schema":"sarahmemory.canvas.reference_observation.v1","source_sha256":sha,"source":source,
                     "dimensions":dims,"bytes":original_bytes,"created_at":_iso(),
                      "observations":{"subjects":subjects,"spatial_detections":spatial,"objects_available":bool(summary.get("object_detection_available")),
                        "ocr_available":bool(summary.get("ocr_available")),"text_block_count":int(summary.get("text_block_count") or 0),
                        "color":{k:colors[k] for k in ("dominant_palette","mean_saturation","mean_brightness","contrast") if k in colors},
                        "composition":{k:comp[k] for k in ("resolution","aspect_ratio","detail_density","center_of_detail_normalized","rule_of_thirds_proximity","left_right_balance") if k in comp}},
                     "pixel_evidence":str((obs.get("evidence") or {}).get("source_sha256") or ""),
                     "execution_authority":False,"training_authority":False,"learning_authority":False,
                     "status":"observed_reference_not_promoted"}
            _write_json(str(stage/"manifest.json"),receipt)
            stage.rename(dest)
            stage=None
            return {"ok":True,"duplicate":False,"reference":receipt,"relative_path":str(Path("references")/sha/"manifest.json")}
        except (ValueError,OSError,ImportError,TypeError,KeyError,AttributeError) as exc:
            return {"ok":False,"error":str(exc) if isinstance(exc,ValueError) and re.fullmatch(r"[a-z0-9_]{1,100}",str(exc)) else "reference_analysis_failed"}
        except Exception:
            return {"ok":False,"error":"reference_analysis_failed"}
        finally:
            if stage is not None:
                shutil.rmtree(stage,ignore_errors=True)
            _IMAGE_JOB_SLOT.release()


def _stored_visual_reference(sha, *, read_bytes=False):
    """Only an exact prior, local, observation-only receipt; no arbitrary paths."""
    if not isinstance(sha,str) or not re.fullmatch(r"[a-f0-9]{64}",sha):
        raise ValueError("invalid_reference_sha256")
    root=Path(_get_export_root()).resolve()/"references"
    dest=root/sha
    mp=dest/"manifest.json"
    if (root.is_symlink() or dest.is_symlink() or mp.is_symlink() or not mp.is_file()
            or dest.resolve().parent!=root or mp.stat().st_size>256*1024):
        raise ValueError("reference_receipt_unavailable")
    rec=_read_json(str(mp))
    if (rec.get("schema")!="sarahmemory.canvas.reference_observation.v1" or rec.get("source_sha256")!=sha
            or rec.get("status")!="observed_reference_not_promoted"
            or any(rec.get(k) is not False for k in ("execution_authority","training_authority","learning_authority"))
            or type(rec.get("bytes")) is not int or rec["bytes"]<=0):
        raise ValueError("reference_receipt_invalid")
    src=rec.get("source")
    if not isinstance(src,dict):
        raise ValueError("reference_receipt_invalid")
    blob=None
    expected_size,expected_hash=rec["bytes"],sha
    if src.get("kind")=="generated_artifact":
        _,art,_,blob=_completed_image_artifact(src.get("job_id"),src.get("filename"),read_bytes=read_bytes)
        if art["sha256"]!=sha or art["size_bytes"]!=rec["bytes"]:
            raise ValueError("reference_integrity_failed")
    elif src.get("kind") in {"user_selected_upload","user_selected_camera_snapshot"}:
        name=src.get("filename")
        if name not in {"source.png","source.jpg","source.webp"}:
            raise ValueError("reference_receipt_invalid")
        f=dest/name
        if f.is_symlink() or not f.is_file() or f.resolve().parent!=dest.resolve() or f.stat().st_size!=rec["bytes"]:
            raise ValueError("reference_integrity_failed")
        if "working_sha256" in src:
            expected_hash=src["working_sha256"]
            expected_size=src.get("working_bytes")
            if (src.get("kind")!="user_selected_upload" or type(expected_size) is not int
                    or not isinstance(expected_hash,str) or not re.fullmatch(r"[a-f0-9]{64}",expected_hash)):
                raise ValueError("reference_receipt_invalid")
            if read_bytes:
                with f.open("rb") as original:
                    if hashlib.file_digest(original,"sha256").hexdigest()!=sha:
                        raise ValueError("reference_integrity_failed")
            f=dest/"working.png"
            if f.is_symlink() or not f.is_file() or f.resolve().parent!=dest.resolve() or f.stat().st_size!=expected_size:
                raise ValueError("reference_integrity_failed")
        # Bounds only the decoded derivative (or legacy small v1 snapshot).
        if not 0<expected_size<=32*1024*1024:
            raise ValueError("reference_receipt_invalid")
        if read_bytes:
            with f.open("rb") as stream:
                blob=stream.read(expected_size+1)
    else:
        raise ValueError("reference_receipt_invalid")
    if read_bytes and (not blob or len(blob)!=expected_size or hashlib.sha256(blob).hexdigest()!=expected_hash):
        raise ValueError("reference_integrity_failed")
    return rec,blob


# Background directory study is opt-in and uses the same local operator
# boundary and image execution slot as the interactive reference pipeline.
_VISUAL_DIRECTORY_LOCK=threading.Lock()
_VISUAL_DIRECTORY_STOP=threading.Event()
_VISUAL_DIRECTORY_THREAD=None
_VISUAL_DIRECTORY_STATE={"status":"idle","root":None}
_VISUAL_DIRECTORY_COUNTS={"at":-1.0,"value":None}

def _directory_study_status():
    from SarahMemorySystemIndexer import visual_library_status
    import time
    from sqlite3 import Error as DatabaseError
    with _VISUAL_DIRECTORY_LOCK:
        state=dict(_VISUAL_DIRECTORY_STATE)
        cached=_VISUAL_DIRECTORY_COUNTS["value"]
        age=time.monotonic()-_VISUAL_DIRECTORY_COUNTS["at"]
        if cached is None or age>=15:
            try:
                cached=visual_library_status()
            except (DatabaseError,OSError,ValueError):
                return {"ok":False,"error":"visual_catalog_unavailable","execution_authority":False}
            _VISUAL_DIRECTORY_COUNTS.update(at=time.monotonic(),value=cached)
    diagnostics={}
    try:
        from SarahMemorySOBJE import visual_library_detector_status
        from SarahMemorySystemLearn import visual_caption_model_status
        diagnostics={"detector":visual_library_detector_status(),"captioner":visual_caption_model_status()}
    except Exception:diagnostics={"state":"diagnostics_unavailable"}
    return {"ok":True,**state,**cached,"diagnostics":diagnostics,"execution_authority":False,"training_authority":False}

_VISUAL_PICKER_LOCK=threading.Lock()
def _visual_native_browse():
    if os.name!="nt":raise RuntimeError("native_directory_picker_windows_only")
    if not _VISUAL_PICKER_LOCK.acquire(blocking=False):raise RuntimeError("directory_picker_already_open")
    root=None
    try:
        import tkinter as tk
        from tkinter import filedialog
        from SarahMemorySystemIndexer import approved_visual_root
        root=tk.Tk();root.withdraw();root.attributes("-topmost",True)
        chosen=filedialog.askdirectory(parent=root,title="SarahMemory — select visual and 3D asset library",mustexist=True)
        return {"ok":True,"root":approved_visual_root(chosen) if chosen else None,"execution_authority":False}
    finally:
        try:
            if root is not None:root.destroy()
        finally:_VISUAL_PICKER_LOCK.release()

def _directory_study_operation(payload):
    global _VISUAL_DIRECTORY_THREAD
    if not isinstance(payload,dict) or set(payload)-{"library_action","root","consent","semantic"}:
        return {"ok":False,"error":"invalid_directory_request"}
    action=payload.get("library_action")
    if action=="browse":
        if set(payload)!={"library_action"}:return {"ok":False,"error":"invalid_directory_picker_request"}
        return _visual_native_browse()
    if action=="pause":
        _VISUAL_DIRECTORY_STOP.set()
        return {"ok":True,"status":"pause_requested"}
    if action not in ("start","rescan") or payload.get("consent") is not True or type(payload.get("semantic",True)) is not bool:
        return {"ok":False,"error":"explicit_directory_approval_required"}
    from SarahMemorySystemIndexer import prepare_visual_library,run_visual_library
    with _VISUAL_DIRECTORY_LOCK:
        if _VISUAL_DIRECTORY_THREAD and _VISUAL_DIRECTORY_THREAD.is_alive():
            return {"ok":False,"error":"visual_directory_study_busy"}
        root=prepare_visual_library(payload.get("root"),rescan=action=="rescan")
        semantic=payload.get("semantic",True)
        _VISUAL_DIRECTORY_STOP.clear()
        _VISUAL_DIRECTORY_STATE.update(status="running",root=root,semantic=semantic)
        _VISUAL_DIRECTORY_COUNTS["at"]=-1.0
        def worker():
            studio=None;captioner=None
            def admit():
                # Avoid continuous scanning while the foreground or another
                # cognitive owner needs resources.
                try:
                    import psutil
                    if psutil.cpu_percent(interval=None)>=75:return None
                except ImportError:pass
                token=cognitive_workload_claim("study")
                if token is None:return None
                if not _IMAGE_JOB_SLOT.acquire(blocking=False):
                    cognitive_workload_release(token);return None
                if not cognitive_workload_checkpoint(token):
                    _IMAGE_JOB_SLOT.release();cognitive_workload_release(token);return None
                return token
            def release(token):
                _IMAGE_JOB_SLOT.release()
                cognitive_workload_release(token)
            def observe(path):
                nonlocal studio,captioner
                with _theme_scope('Visual library'):
                    from SarahMemorySystemLearn import VISUAL_RASTER_EXTENSIONS
                    if semantic and studio is None and Path(path).suffix.lower() in VISUAL_RASTER_EXTENSIONS:
                        from SarahMemoryCanvasStudio import CanvasStudio
                        from SarahMemorySystemLearn import VisualLibraryCaptioner
                        studio=CanvasStudio();captioner=VisualLibraryCaptioner()
                    return study_graphics_asset(path,studio.read_and_understand_existing if studio else None,captioner)
            final="failed"
            try:
                from SarahMemorySystemLearn import study_graphics_asset
                from SarahMemoryCognitiveCompass import cognitive_workload_claim,cognitive_workload_release,cognitive_workload_checkpoint
                final=run_visual_library(root,_VISUAL_DIRECTORY_STOP,observe,admit,release,pause_seconds=.35,retry_unclassified=action=="rescan" and semantic)
            except Exception:
                final="worker_error"
            finally:
                with _VISUAL_DIRECTORY_LOCK:
                    _VISUAL_DIRECTORY_STATE["status"]=final
                    _VISUAL_DIRECTORY_COUNTS["at"]=-1.0
        _VISUAL_DIRECTORY_THREAD=threading.Thread(target=worker,name="SarahMemoryVisualLibrary",daemon=True)
        _VISUAL_DIRECTORY_THREAD.start()
    return {"ok":True,"status":"running","root":root}

# --- Avatar visual evolution: explicit local owner, fixed assets, same image slot ---
_AVATAR_EVOLUTION_LOCK=threading.RLock()
_AVATAR_EVOLUTION_THREAD=None
_AVATAR_EVOLUTION_STOP=threading.Event()
_AVATAR_EVOLUTION_ACTIVE=None
_AVATAR_EVOLUTION_MODEL="high/SarahMemory_AvatarBootstrap.glb"
_AVATAR_EVOLUTION_ID=re.compile(r"avevo_[a-f0-9]{32}\Z")
_AVATAR_EVOLUTION_ARTIFACTS={"avatar.glb":"model/gltf-binary","comparison.png":"image/png","albedo.png":"image/png","metallic_roughness.png":"image/png","emission.png":"image/png","reference_detail.png":"image/png"}

def _avatar_evolution_safe_file(path,root,max_bytes):
    path=Path(path);root=Path(root).resolve()
    # Reject symlink/reparse components within the trusted resource tree,
    # including Windows junctions. The client never supplies a path.
    resolved=path.resolve(strict=True)
    if not resolved.is_relative_to(root):raise ValueError("avatar_asset_outside_root")
    for part in (path,*path.parents):
        if part==root:break
        st=part.lstat()
        if part.is_symlink() or getattr(st,"st_file_attributes",0)&0x400:
            raise ValueError("avatar_asset_reparse")
    if not path.is_file() or not 0<path.stat().st_size<=max_bytes:
        raise ValueError("avatar_asset_size")
    return resolved

def _avatar_evolution_inputs():
    from SarahMemoryGlobals import AVATAR_DIR
    root=Path(AVATAR_DIR).resolve(strict=True)
    glb=_avatar_evolution_safe_file(root/"3D"/_AVATAR_EVOLUTION_MODEL,root,128*1024*1024)
    ref=_avatar_evolution_safe_file(root/"2D"/"default"/"19_neutral_forward.webp",root,8*1024*1024)
    return glb,ref

def _avatar_evolution_root():
    export=Path(_get_export_root()).resolve()
    root=export/"avatar_evolution"
    if root.exists() and (root.is_symlink() or getattr(root.lstat(),"st_file_attributes",0)&0x400 or not root.is_dir() or root.resolve().parent!=export):
        raise ValueError("avatar_evolution_root_invalid")
    return root

def _avatar_evolution_manifest(job_id):
    if not isinstance(job_id,str) or not _AVATAR_EVOLUTION_ID.fullmatch(job_id):raise ValueError("avatar_evolution_id")
    root=_avatar_evolution_root()
    path=root/job_id/"manifest.json"
    if not path.exists():return None
    checked=_avatar_evolution_safe_file(path,root,256*1024)
    record=_read_json(str(checked))
    if record.get("job_id")!=job_id or record.get("schema")!="SarahMemory.avatar_visual_evolution.v1":
        raise ValueError("avatar_evolution_manifest_invalid")
    return record

def _avatar_evolution_public(record):
    # Only artifact names, hashes, sizes and metrics are returned; no private paths.
    result=dict(record)
    if result.get("status")=="running" and result.get("job_id")!=_AVATAR_EVOLUTION_ACTIVE:
        result.update(status="interrupted",phase="bridge_restarted")
    return result

def _avatar_evolution_status():
    root=_avatar_evolution_root();rows=[]
    try:
        glb,ref=_avatar_evolution_inputs()
        available=True
    except (OSError,ValueError,ImportError):available=False
    if root.is_dir():
        from itertools import islice
        with os.scandir(root) as entries:
            names=sorted(e.name for e in islice(entries,64) if e.is_dir(follow_symlinks=False) and _AVATAR_EVOLUTION_ID.fullmatch(e.name))
        for n in names:
            try:
                record=_avatar_evolution_manifest(n)
                if record:rows.append(_avatar_evolution_public(record))
            except (OSError,ValueError,TypeError):continue
    rows.sort(key=lambda r:r.get("created_at",""),reverse=True)
    return {"ok":True,"source_model":_AVATAR_EVOLUTION_MODEL,"source_available":available,"active_job":_AVATAR_EVOLUTION_ACTIVE,
            "candidates":rows[:12],"capacity":12,"execution_authority":False,"learning_authority":False}

def _avatar_evolution_download(job_id,filename,apply=False):
    from io import BytesIO
    if filename not in _AVATAR_EVOLUTION_ARTIFACTS:raise ValueError("avatar_artifact_name")
    record=_avatar_evolution_manifest(job_id)
    if not record or record.get("status")!="completed":raise ValueError("avatar_candidate_not_complete")
    art=next((a for a in record.get("artifacts",[]) if a.get("filename")==filename),None)
    if not art or type(art.get("size_bytes")) is not int or not re.fullmatch(r"[a-f0-9]{64}",str(art.get("sha256",""))):
        raise ValueError("avatar_artifact_manifest")
    if apply:
        if filename!="avatar.glb":raise ValueError("avatar_apply_artifact")
        glb,ref=_avatar_evolution_inputs()
        with glb.open("rb") as stream:source_hash=hashlib.file_digest(stream,"sha256").hexdigest()
        with ref.open("rb") as stream:reference_hash=hashlib.file_digest(stream,"sha256").hexdigest()
        if source_hash!=record.get("source_glb_sha256") or reference_hash!=record.get("reference_sha256"):
            raise ValueError("avatar_candidate_source_changed")
        if record.get("evidence",{}).get("rig_preserved") is not True:
            raise ValueError("avatar_candidate_structure_missing")
    limit=128*1024*1024 if filename=="avatar.glb" else 32*1024*1024
    path=_avatar_evolution_safe_file(_avatar_evolution_root()/job_id/filename,_avatar_evolution_root(),limit)
    # Serve the exact verified bytes, not a second unchecked filesystem read.
    with path.open("rb") as stream:raw=stream.read(limit+1)
    if len(raw)!=art["size_bytes"] or len(raw)>limit or hashlib.sha256(raw).hexdigest()!=art["sha256"]:
        raise ValueError("avatar_artifact_integrity")
    response=_send_file_compat(BytesIO(raw),as_attachment=not apply and filename=="avatar.glb",download_name=filename,mimetype=_AVATAR_EVOLUTION_ARTIFACTS[filename])
    if hasattr(response,"headers"):response.headers["Cache-Control"]="no-store"
    return response

def _avatar_evolution_operation(payload):
    global _AVATAR_EVOLUTION_THREAD,_AVATAR_EVOLUTION_ACTIVE
    if not isinstance(payload,dict) or set(payload)-{"avatar_action","consent","model","job_id"}:
        return {"ok":False,"error":"invalid_avatar_evolution_request"}
    action=payload.get("avatar_action")
    if action=="cancel":
        with _AVATAR_EVOLUTION_LOCK:
            if set(payload)!={"avatar_action","job_id"} or payload.get("job_id")!=_AVATAR_EVOLUTION_ACTIVE or not _AVATAR_EVOLUTION_ACTIVE:
                return {"ok":False,"error":"avatar_evolution_not_running"}
            _AVATAR_EVOLUTION_STOP.set()
        return {"ok":True,"status":"cancel_requested"}
    if action!="start" or set(payload)!={"avatar_action","consent","model"} or payload.get("consent") is not True or payload.get("model")!=_AVATAR_EVOLUTION_MODEL:
        return {"ok":False,"error":"avatar_evolution_explicit_approval_required"}
    with _AVATAR_EVOLUTION_LOCK:
        if _AVATAR_EVOLUTION_THREAD and _AVATAR_EVOLUTION_THREAD.is_alive():
            return {"ok":False,"error":"avatar_evolution_busy"}
        glb,ref=_avatar_evolution_inputs()
        root=_avatar_evolution_root()
        root.mkdir(parents=True,exist_ok=True)
        with os.scandir(root) as entries:
            from itertools import islice
            if sum(e.is_dir(follow_symlinks=False) or e.is_symlink() for e in islice(entries,64))>=12:
                return {"ok":False,"error":"avatar_evolution_capacity"}
        if not _IMAGE_JOB_SLOT.acquire(blocking=False):
            return {"ok":False,"error":"local_image_model_busy"}
        jid="avevo_"+uuid.uuid4().hex
        directory=root/jid
        try:
            directory.mkdir()
            manifest_path=directory/"manifest.json"
            record={"schema":"SarahMemory.avatar_visual_evolution.v1","job_id":jid,"status":"running","phase":"preflight","created_at":_iso(),
                    "updated_at":_iso(),"source_model":_AVATAR_EVOLUTION_MODEL,"reference_file":"19_neutral_forward.webp","artifacts":[],
                    "execution_authority":False,"learning_authority":False,"identity_verified":False}
            _write_json(str(manifest_path),record)
            _AVATAR_EVOLUTION_STOP.clear();_AVATAR_EVOLUTION_ACTIVE=jid
            def worker():
                global _AVATAR_EVOLUTION_ACTIVE
                with _theme_scope('Avatar evolution'):
                    foreground=None;last=[0.,None]
                    def publish(phase,steps=None,total=None):
                        if _AVATAR_EVOLUTION_STOP.is_set():raise InterruptedError("avatar_cancelled")
                        now=time.monotonic()
                        if phase==last[1] and now-last[0]<3 and steps!=total:return
                        record.update(phase=phase,updated_at=_iso())
                        if steps is not None:record["progress"]={"steps":int(steps),"total":int(total or 0)}
                        _write_json(str(manifest_path),record);last[:]=[now,phase]
                    try:
                        # Same process-local foreground coordination used by
                        # existing media inference; the image slot excludes World
                        # texture generation and background photo analysis.
                        try:
                            from SarahMemoryCognitiveCompass import cognitive_workload_foreground
                            cognitive_workload_foreground(True);foreground=cognitive_workload_foreground
                        except ImportError:pass
                        import SarahMemoryCanvasStudio as CS
                        from io import BytesIO
                        from PIL import Image
                        from SarahMemoryLLM import resolve_image_generation_model
                        with glb.open("rb") as stream:raw=stream.read(128*1024*1024+1)
                        with ref.open("rb") as stream:reference_bytes=stream.read(8*1024*1024+1)
                        record.update(source_glb_sha256=hashlib.sha256(raw).hexdigest(),reference_sha256=hashlib.sha256(reference_bytes).hexdigest())
                        # Verify calibration before spending GPU time.
                        CS._avatar_evolution_read_glb(raw)
                        approved=CS._avatar_evolution_reference(reference_bytes)
                        selected,diag=resolve_image_generation_model()
                        if not selected:raise ValueError("avatar_image_model_unavailable")
                        dims=diag.get("recommended_dimensions")
                        if tuple(dims or ()) not in ((512,512),(1024,1024)):raise ValueError("avatar_image_profile_unavailable")
                        size=int(dims[0]);seed=CS._avatar_evolution_seed(approved,size)
                        seed_value=int(hashlib.sha256(jid.encode()).hexdigest()[:8],16)
                        prompt="Photorealistic refinement of this exact original digital woman's portrait: preserve her facial anatomy and expression, brown eyes, pink-magenta layered hair, natural realistic skin texture, subtle pores, fine hair strands, natural photographic light, identical frontal framing and features. No redesign."
                        publish("local_diffusion")
                        studio=CS.CanvasStudio()
                        result=studio.generate_for_display(prompt,size,size,"default","high",seed=seed_value,seed_image=seed,strength=.25,
                                cancel_check=_AVATAR_EVOLUTION_STOP.is_set,progress=publish,generation_mode="single",local_image_checker_mode="model_default")
                        if _AVATAR_EVOLUTION_STOP.is_set() or result.get("status")=="job_cancelled":raise InterruptedError("avatar_cancelled")
                        data=result.get("image_bytes")
                        if result.get("ok") is not True or result.get("artifact_type") not in ("generated_unverified","verified_generated_image") or not isinstance(data,bytes) or not 0<len(data)<=16*1024*1024 or hashlib.sha256(data).hexdigest()!=result.get("image_sha256"):
                            reason=str(result.get("status") or "avatar_diffusion_failed")
                            # Preserve short existing status codes, not untrusted exception text.
                            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}",reason):reason="avatar_diffusion_failed"
                            raise ValueError(reason)
                        with Image.open(BytesIO(data)) as image:
                            if image.size!=(size,size) or getattr(image,"is_animated",False):raise ValueError("avatar_diffusion_dimensions")
                            generated=image.convert("RGB")
                        outputs,evidence=CS.build_avatar_visual_candidate(raw,approved,generated,seed,cancel=_AVATAR_EVOLUTION_STOP.is_set,progress=publish)
                        outputs["reference_detail.png"]=CS._avatar_evolution_png(generated)
                        publish("saving_candidate")
                        artifacts=[]
                        for name,blob in outputs.items():
                            if name not in _AVATAR_EVOLUTION_ARTIFACTS:raise ValueError("avatar_artifact_name")
                            if _AVATAR_EVOLUTION_STOP.is_set():raise InterruptedError("avatar_cancelled")
                            path=directory/name;_write_bytes(str(path),blob)
                            with path.open("rb") as stream:digest=hashlib.file_digest(stream,"sha256").hexdigest()
                            if digest!=hashlib.sha256(blob).hexdigest() or path.stat().st_size!=len(blob):raise ValueError("avatar_candidate_integrity")
                            artifacts.append({"filename":name,"size_bytes":len(blob),"sha256":digest,"mime":_AVATAR_EVOLUTION_ARTIFACTS[name]})
                        # A changed source cannot be silently applied later.
                        if _AVATAR_EVOLUTION_STOP.is_set():raise InterruptedError("avatar_cancelled")
                        model_evidence={k:result[k] for k in ("provider","model","model_id","pipeline","strategy","seed","steps","image_checker_mode","safety_checker_reported") if k in result}
                        record.update(status="completed",phase="ready_for_operator_review",artifacts=artifacts,evidence=evidence,
                                      generation=model_evidence,seed=seed_value,portrait_sha256=result["image_sha256"],updated_at=_iso())
                    except InterruptedError:
                        record.update(status="cancelled",phase="cancelled",artifacts=[],updated_at=_iso())
                    except Exception as exc:
                        reason=str(exc) if isinstance(exc,ValueError) and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}",str(exc)) else type(exc).__name__
                        record.update(status="error",phase="retained_original",error=reason,artifacts=[],updated_at=_iso())
                    finally:
                        try:
                            if record["status"]!="completed":
                                for name in _AVATAR_EVOLUTION_ARTIFACTS:
                                    p=directory/name
                                    if p.is_file() and not p.is_symlink():p.unlink()
                            _write_json(str(manifest_path),record)
                        finally:
                            try:
                                if foreground:foreground(False)
                            finally:
                                _IMAGE_JOB_SLOT.release()
                                with _AVATAR_EVOLUTION_LOCK:_AVATAR_EVOLUTION_ACTIVE=None
            _AVATAR_EVOLUTION_THREAD=threading.Thread(target=worker,name="SarahMemoryAvatarEvolution",daemon=True)
            _AVATAR_EVOLUTION_THREAD.start()
        except Exception:
            _AVATAR_EVOLUTION_ACTIVE=None;_IMAGE_JOB_SLOT.release();raise
        return {"ok":True,"status":"running","job_id":jid,"execution_authority":False}


@bp.get("/api/creative/image/reference")
def creative_image_reference_library():
    if not _local_image_library_access():
        return _err("image_reference_unauthorized",401)
    try:
        mesh=request.args.get("mesh")
        if mesh is not None:
            if mesh=="list":return jsonify(_studio_mesh_status())
            return _studio_mesh_download(mesh,request.args.get("artifact"))
        if request.args.get("assets")=="1":
            from SarahMemorySystemIndexer import list_visual_asset_observations
            return _ok(**list_visual_asset_observations(int(request.args.get("offset","0"))))
        avatar=request.args.get("avatar_evolution")
        if avatar is not None:
            if avatar=="1":return jsonify(_avatar_evolution_status())
            return _avatar_evolution_download(avatar,request.args.get("artifact"),apply=request.args.get("apply")=="1")
        if request.args.get("background")=="1":
            return jsonify(_directory_study_status())
        sha=request.args.get("sha256")
        if sha is not None:
            from io import BytesIO
            from PIL import Image
            rec,blob=_stored_visual_reference(sha,read_bytes=True)
            with Image.open(BytesIO(blob)) as im:
                fmt=im.format
                if fmt not in {"PNG","JPEG","WEBP"}:raise ValueError("invalid_reference_encoding")
                im.verify()
            response=_send_file_compat(BytesIO(blob),as_attachment=False,download_name="reference."+{"PNG":"png","JPEG":"jpg","WEBP":"webp"}[fmt],mimetype={"PNG":"image/png","JPEG":"image/jpeg","WEBP":"image/webp"}[fmt])
            if hasattr(response,"headers"):response.headers["Cache-Control"]="no-store"
            return response
        offset=int(request.args.get("offset","0"));limit=int(request.args.get("limit","12"))
        if offset<0 or not 1<=limit<=24:raise ValueError("invalid_reference_page")
        root=Path(_get_export_root()).resolve()/"references"
        if root.is_symlink():raise ValueError("invalid_reference_directory")
        if not root.exists():return _ok(items=[],next_offset=None,capacity=None,execution_authority=False)
        from itertools import islice
        with os.scandir(root) as entries:
            valid=(e.name for e in entries if re.fullmatch(r"[a-f0-9]{64}",e.name) and e.is_dir(follow_symlinks=False))
            names=list(islice(valid,offset,offset+limit+1))
        items=[];skipped=0
        for sha in names[:limit]:
            try:
                rec,_=_stored_visual_reference(sha)
                items.append({**rec,"preview":"/api/creative/image/reference?sha256="+sha})
            except (ValueError,OSError,TypeError,KeyError,AttributeError):skipped+=1
        return _ok(items=items,next_offset=offset+limit if limit<len(names) else None,capacity=None,skipped=skipped,execution_authority=False)
    except (ValueError,OSError,TypeError,ImportError,KeyError,AttributeError):
        return _err("invalid_or_unavailable_visual_reference",409)


@bp.post("/api/creative/image/reference")
def creative_image_reference():
    if not _local_image_library_access(write=True):
        return _err("image_reference_unauthorized",401)
    data=_j()
    if isinstance(data,dict) and "mesh_action" in data:
        try:result=_studio_mesh_operation(data)
        except (OSError,ValueError,RuntimeError,ImportError,TypeError,KeyError) as exc:
            result={"ok":False,"error":"mesh_operation_unavailable","detail":str(exc)[:160]}
        return jsonify(result),200 if result.get("ok") else 409
    if isinstance(data,dict) and "avatar_action" in data:
        try:result=_avatar_evolution_operation(data)
        except (OSError,ValueError,RuntimeError,ImportError) as exc:
            result={"ok":False,"error":"avatar_evolution_unavailable","detail":str(exc)[:160]}
        return jsonify(result),200 if result.get("ok") else 409
    if isinstance(data,dict) and "library_action" in data:
        from sqlite3 import Error as DatabaseError
        try:result=_directory_study_operation(data)
        except (OSError,ValueError,RuntimeError,ImportError,DatabaseError) as exc:
            result={"ok":False,"error":"directory_study_unavailable","detail":str(exc)[:200]}
        return jsonify(result),200 if result.get("ok") else 409
    result=run_creative_reference_study(data)
    return jsonify(result),200 if result.get("ok") else 409


def _generated_image_observation(studio, path, sha):
    """Retain measured observations instead of treating the generation prompt as sight."""
    try:
        read=studio.read_and_understand_existing(str(path))
        analysis=read.get("analysis") or {}
        summary=analysis.get("summary") or {}
        color=analysis.get("color") or {}
        comp=analysis.get("composition") or {}
        if read.get("ok") is not True or color.get("error") or not color.get("dominant_palette"):
            raise ValueError("image_analysis_unavailable")
        labels=list(dict.fromkeys(t for t in summary.get("observed_subjects",[])[:32]
                         if isinstance(t,str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,79}",t)))
        return {"status":"observed","source_sha256":sha,"subjects":labels,
                "objects_available":bool(summary.get("object_detection_available")),
                "ocr_available":bool(summary.get("ocr_available")),
                "text_block_count":int(summary.get("text_block_count") or 0),
                "color":{k:color[k] for k in ("dominant_palette","mean_saturation","mean_brightness","contrast") if k in color},
                "composition":{k:comp[k] for k in ("resolution","detail_density","left_right_balance") if k in comp},
                "semantic_verified":False,"execution_authority":False}
    except Exception:
        return {"status":"analysis_unavailable","source_sha256":sha,"semantic_verified":False,"execution_authority":False}


def describe_thread_generated_image(thread_id):
    """Read a completed image in the exact local conversation, with verified bytes."""
    if not _local_image_library_access(write=True):
        return {"ok":False,"error":"image_reference_unauthorized"}
    ref=_latest_thread_image_reference(thread_id)
    if not ref:return {"ok":False,"error":"no_completed_image_in_this_conversation"}
    if not _IMAGE_JOB_SLOT.acquire(blocking=False):
        return {"ok":False,"error":"local_image_model_busy"}
    try:
        m,a,path,_=_completed_image_artifact(ref["job_id"],ref["filename"],read_bytes=True)
        if (m.get("request") or {}).get("thread_id")!=thread_id:
            return {"ok":False,"error":"image_reference_thread_mismatch"}
        obs=m.get("visual_observation") or {}
        if obs.get("source_sha256")!=a["sha256"] or obs.get("status")!="observed":
            from SarahMemoryCanvasStudio import CanvasStudio
            obs=_generated_image_observation(CanvasStudio(),path,a["sha256"])
        return {"ok":obs.get("status")=="observed","observation":obs,"job_id":m["job_id"],
                "prompt":str((m.get("request") or {}).get("prompt") or "")[:4000],
                "generation":m.get("generation") or {},
                "error":None if obs.get("status")=="observed" else "image_analysis_unavailable",
                "execution_authority":False}
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ImportError):
        return {"ok":False,"error":"image_artifact_unavailable"}
    finally:_IMAGE_JOB_SLOT.release()


def _latest_thread_image_reference(thread_id):
    """Only a recent completed job belonging to the exact conversation, never global latest."""
    if not isinstance(thread_id,str) or not thread_id or thread_id=="default_thread" or not _require_injected():
        return None
    con=None
    try:
        con=_CONNECT_SQLITE(_META_DB)
        try:
            rows=con.execute("SELECT job_id FROM media_jobs WHERE kind=? AND status=? AND CASE WHEN json_valid(request_json) THEN json_extract(request_json,'$.thread_id') END=? ORDER BY created_ts DESC,job_id DESC LIMIT 100",
                             ("image","completed",thread_id)).fetchall()
        except sqlite3.OperationalError:
            rows=con.execute("SELECT job_id FROM media_jobs WHERE kind=? AND status=? ORDER BY created_ts DESC,job_id DESC LIMIT 100",
                             ("image","completed")).fetchall()
        for row in rows:
            try:
                m,a,_,_=_completed_image_artifact(str(row[0]))
                if (m.get("request") or {}).get("thread_id")==thread_id:
                    return {"job_id":m["job_id"],"filename":a["filename"]}
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
                continue
    except Exception:
        pass
    finally:
        if con is not None: con.close()
    return None


def _creative_edit_region(instruction, size, detections):
    """Resolve an explicit spatial region or unique high-confidence observed object.
    No speculative face-relative anatomy, no full-frame fallback.
    """
    w,h=size
    q=str(instruction or "").lower()
    if re.search(r"\b(?:entire|whole|overall|full)\s+(?:image|picture|scene|composition)\b|\b(?:overall|global)\s+(?:lighting|color|style|contrast|brightness)\b",q):
        return {"kind":"global"}
    for label,box in (("upper left",(0,0,w//2,h//2)),("upper right",(w//2,0,w,h//2)),("lower left",(0,h//2,w//2,h)),("lower right",(w//2,h//2,w,h)),("left half",(0,0,w//2,h)),("right half",(w//2,0,w,h)),("top half",(0,0,w,h//2)),("bottom half",(0,h//2,w,h))):
        if re.search(r"\b"+label+r"\b",q):return {"kind":"box","box":list(box),"evidence":"explicit_region"}
    matches=[]
    for d in detections[:64]:
        if not isinstance(d,dict):continue
        label=str(d.get("label") or "").lower().strip()
        if not re.fullmatch(r"[a-z][a-z -]{1,40}",label) or not re.search(r"\b"+re.escape(label)+r"\b",q):continue
        # A detection of a person is not evidence of a hand/hair/face region.
        if label in {"person","human","woman","man"} and re.search(r"\b(?:hair|hand|face|finger|eye|arm|leg|foot|feet|mouth|nose|shirt|blouse|jacket|top|coat|dress|clothing)s?\b",q):continue
        box=d.get("bbox")
        try:
            if float(d.get("confidence",0))<.65 or not isinstance(box,(list,tuple)) or len(box)!=4:continue
            x1,y1,x2,y2=map(int,box)
            if not (0<=x1<x2<=w and 0<=y1<y2<=h) or (x2-x1)*(y2-y1)>.85*w*h:continue
            matches.append((label,[x1,y1,x2,y2]))
        except (ValueError,TypeError,OverflowError):continue
    if len(matches)==1:return {"kind":"box","box":matches[0][1],"evidence":"unique_local_detector","label":matches[0][0]}
    return None


def _creative_garment_color(instruction):
    """Narrow supported intent: local upper garment color modification."""
    q=str(instruction).lower().replace("’","'")
    m=re.search(r"\b(?:change|make|recolor|recolour|color|colour|turn)\b[^.\n]{0,110}\b(?:shirt|blouse|top|t-shirt)\b\s+(?:colou?r\s+)?(?:(?:to|into|be)\s+)?(blue|red|green|yellow|orange|purple|pink|cyan|navy|black|white|gray|grey)\b",q)
    return m.group(1) if m else None


def _creative_garment_recolor(image, color, detections, faces, torso=None):
    """Find a coherent bounded garment patch from actual garment or single-face
    measurements. Geometry is a hypothesis; never claim semantic segmentation.
    Preserve the exact source outside the measured connected color component.
    """
    import numpy as np
    from PIL import Image, ImageDraw
    palette={"blue":(45,99,225),"red":(207,40,45),"green":(42,155,78),"yellow":(232,195,39),
             "orange":(235,121,37),"purple":(125,65,192),"pink":(226,100,156),"cyan":(50,183,211),
             "navy":(29,48,105),"black":(29,29,29),"white":(235,235,235),"gray":(132,132,132),"grey":(132,132,132)}
    if color not in palette:return None
    w,h=image.size
    garments=[]
    for d in detections[:64]:
        try:
            if str(d.get("label","")).lower() not in {"shirt","blouse","top","t-shirt","t shirt"} or float(d["confidence"])<.65:continue
            x1,y1,x2,y2=map(int,d["bbox"])
            if 0<=x1<x2<=w and 0<=y1<y2<=h and (x2-x1)*(y2-y1)<=w*h*.45:garments.append((x1,y1,x2,y2))
        except (KeyError,ValueError,TypeError,OverflowError):continue
    if len(garments)>1:return None
    if garments:
        box=garments[0];basis="unique_garment_detector_color_component"
    elif torso:
        if len(torso)!=4:return None
        # Search slightly outside the observed shoulder/hip extent to capture
        # sleeves and garment edges, but never extend through the face.
        xs,ys=zip(*torso);tw,th=max(xs)-min(xs),max(ys)-min(ys)
        if min(tw,th)<20:return None
        box=(max(0,min(xs)-tw//2),max(0,min(ys)-th//10),min(w,max(xs)+tw//2),min(h,max(ys)+th//4))
        basis="unique_pose_anchored_torso_color_component"
    else:
        if len(faces)!=1:return None
        try:x,y,fw,fh=map(int,faces[0])
        except (TypeError,ValueError,OverflowError):return None
        if not (0<=x<x+fw<=w and 0<=y<y+fh<=h and min(fw,fh)>=24):return None
        # Close-to-body torso search only, below the observed face. This is a
        # conservative approximation, not an inferred full body/garment mask.
        box=(max(0,x-int(1.45*fw)),y+int(1.05*fh),min(w,x+int(2.45*fw)),min(h,y+int(4.45*fh)))
        basis="single_face_anchored_torso_color_component"
    x1,y1,x2,y2=box
    if min(x2-x1,y2-y1)<16:return None
    rgb=np.asarray(image.convert("RGB")).copy()
    region=rgb[y1:y2,x1:x2]
    hsv=np.asarray(Image.fromarray(region).convert("HSV")).astype(np.int16)
    rh,rw=region.shape[:2]
    # Use the middle of the observed garment/torso. Require consistency nearby.
    cy,cx=rh//2,rw//2
    seed=hsv[cy,cx];center=region[cy,cx].astype(np.int16)
    hue=np.minimum(abs(hsv[:,:,0]-seed[0]),256-abs(hsv[:,:,0]-seed[0]))
    sat=abs(hsv[:,:,1]-seed[1]);val=abs(hsv[:,:,2]-seed[2])
    if seed[1]<35: eligible=(hsv[:,:,1]<55)&(val<=60)
    else: eligible=(hue<=13)&(sat<=75)&(val<=85)&(hsv[:,:,1]>=35)
    # Reject skin-colored center on uncertain face-only grounding.
    if not garments and center[0]>center[1]>center[2] and 4<=seed[0]<=32 and center[0]-center[1]>12:return None
    half=max(2,min(rh,rw)//15)
    if eligible[cy-half:cy+half+1,cx-half:cx+half+1].mean()<.75:return None
    binary=Image.fromarray((eligible*255).astype(np.uint8)).copy()
    ImageDraw.floodfill(binary,(cx,cy),128)
    component=np.asarray(binary)==128
    count=int(component.sum())
    if count<max(100,int(rh*rw*.06)) or count>int(w*h*.35):return None
    # Unlabeled torso fallback must not extend beyond the measured search
    # boundary: that would be potentially background or adjacent body pixels.
    if not garments and (component[0].any() or component[-1].any() or component[:,0].any() or component[:,-1].any()):return None
    target=np.asarray(palette[color],dtype=np.float32)
    # Maintain source luminance detail, map to target chroma and shade.
    lum=np.dot(region.astype(np.float32),[.2126,.7152,.0722])
    shade=np.clip((lum-np.median(lum[component]))*.74,-105,105)
    changed=np.clip(target[None,None,:]+shade[:,:,None],0,255).astype(np.uint8)
    roi=rgb[y1:y2,x1:x2];roi[component]=changed[component]
    mask=np.zeros((h,w),dtype=bool);mask[y1:y2,x1:x2]=component
    old=np.asarray(image.convert("RGB"))
    if np.any(rgb[~mask]!=old[~mask]) or np.array_equal(rgb,old):return None
    ys,xs=np.where(mask)
    evidence={"kind":"mask","box":[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
              "evidence":basis,"color":color,"pixel_count":count,"mask_sha256":hashlib.sha256(mask.tobytes()).hexdigest()}
    return Image.fromarray(rgb),mask,evidence


def _creative_protected_composite(original, generated, box):
    from PIL import Image, ImageFilter, ImageChops
    if original.size!=generated.size:raise ValueError("regional_edit_dimension_mismatch")
    x1,y1,x2,y2=box
    # Feather only IN the requested rectangle, then paste exactly. Pixels
    # outside the box can never be touched by the diffusion candidate.
    w,h=x2-x1,y2-y1
    if min(w,h)<2:raise ValueError("regional_edit_region_too_small")
    radius=min(8,max(0,min(w,h)//12))
    mask=Image.new("L",(w,h),255)
    if radius:
        from PIL import ImageDraw
        mask=Image.new("L",(w,h),0)
        ImageDraw.Draw(mask).rectangle((radius,radius,w-radius-1,h-radius-1),fill=255)
        mask=mask.filter(ImageFilter.GaussianBlur(radius/2))
    result=original.copy()
    result.paste(generated.crop(tuple(box)),(x1,y1),mask)
    difference=ImageChops.difference(result,original).getbbox()
    if not difference:raise ValueError("regional_edit_no_visible_change")
    if not (x1<=difference[0]<difference[2]<=x2 and y1<=difference[1]<difference[3]<=y2):raise ValueError("regional_edit_outside_change")
    return result


def _creative_visual_prompt(prompt,reference):
    """Use measured relevant features without importing paths, captions or commands."""
    if not isinstance(reference,dict):return prompt
    rows=reference.get("related_observations") or [reference]
    if not isinstance(rows,list):return prompt
    if re.search(r"\b(?:texture|lighting|contrast|smooth|rough|soft|sharp|matte|glossy|shadow|style)\b",prompt,re.I):
        return prompt
    observations=[]
    for row in rows[:1]:
        if not isinstance(row,dict):continue
        f=row.get("visual_features") or {}
        if not isinstance(f,dict):continue
        detail=f.get("detail"); contrast=f.get("contrast_red_channel")
        if isinstance(detail,(int,float)) and math.isfinite(detail):observations.append(("fine surface texture" if detail>=18 else "smooth surface transitions"))
        if isinstance(contrast,(int,float)) and math.isfinite(contrast):observations.append("defined tonal separation" if contrast>=45 else "soft tonal transitions")
    # Preserve explicit color/style user direction; retrieval supplies optional visual cues only.
    cues=list(dict.fromkeys(observations))
    return (prompt+", "+", ".join(cues))[:4000] if cues and len(prompt)<3800 else prompt


def run_creative_image_job(payload: Dict[str, Any], *, world_material=None) -> Dict[str, Any]:
    """Canonical local inference, verified artifact publication, no placeholder success."""
    from io import BytesIO
    if not isinstance(payload, dict):
        return _image_error("invalid_image_request")
    prompt = payload.get("prompt")
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4000:
        return _image_error("invalid_prompt")
    prompt = prompt.strip()
    try:
        auto_dimensions = "width" not in payload and "height" not in payload
        width, height = (None,None) if auto_dimensions else (payload.get("width",512),payload.get("height",512))
        if not auto_dimensions and any(type(v) is not int or not 256<=v<=1024 or v%16 for v in (width,height)):
            return _image_error("invalid_image_dimensions")
        generation_mode=payload.get("generation_mode","single")
        if generation_mode not in ("single","cooperative"):
            return _image_error("invalid_generation_mode")
        negative_prompt=payload.get("negative_prompt","")
        if not isinstance(negative_prompt,str) or len(negative_prompt)>1000:
            return _image_error("invalid_negative_prompt")
        negative_prompt=negative_prompt.strip()
        seed = payload.get("seed")
        if seed is not None and (type(seed) is not int or not 0<=seed<=0xffffffff):
            return _image_error("invalid_image_seed")
        strength = payload.get("strength",.65)
        if type(strength) not in (int,float) or not math.isfinite(strength) or not .25<=strength<=1:
            return _image_error("invalid_image_strength")
        style,quality = payload.get("style","default"),payload.get("quality","standard")
        if not isinstance(style,str) or len(style)>100 or quality not in ("draft","standard","high"):
            return _image_error("invalid_image_style_quality")
        fmt = payload.get("format","png")
        if not isinstance(fmt,str) or fmt.lower() not in ("png","jpg","jpeg","webp"):
            return _image_error("invalid_image_format")
        fmt=fmt.lower()
        image_quality=payload.get("image_quality",90)
        if type(image_quality) is not int or not 1<=image_quality<=100:
            return _image_error("invalid_image_quality")
        job_id=payload.get("job_id") or _safe_id("imgjob")
        if not isinstance(job_id,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",job_id) or ".." in job_id or job_id.endswith("."):
            return _image_error("invalid_image_job_id")
        if job_id.lower().startswith("worldmat_") and (not world_material or
                job_id!=_world_material_id(world_material["key"],world_material["attempt"])):
            return _image_error("invalid_reserved_world_material_id")
        raw_filename=payload.get("filename") or f"image.{fmt}"
        if not isinstance(raw_filename,str):
            return _image_error("invalid_image_filename")
        filename=_sanitize_filename(raw_filename,f"image.{fmt}")
        if filename.rsplit(".",1)[-1].lower() != fmt or filename.startswith("."):
            return _image_error("invalid_image_filename")
        from PIL import Image, ImageOps
        seed_image=None
        seed_evidence=None
        raw_seed=payload.get("seed_image")
        source_ref=payload.get("source_image")
        stored_ref=payload.get("reference_sha256")
        if sum(v is not None for v in (raw_seed,source_ref,stored_ref))>1:
            return _image_error("invalid_multiple_image_sources")
        if stored_ref is not None:
            try:
                if not _download_allowed():raise ValueError("image_source_download_unauthorized")
                rec,blob=_stored_visual_reference(stored_ref,read_bytes=True)
                with Image.open(BytesIO(blob)) as im:
                    if im.format not in {"PNG","JPEG","WEBP"} or max(im.size)>2048 or min(im.size)<1 or getattr(im,"is_animated",False):raise ValueError("invalid_reference_dimensions")
                    im.load()
                    seed_image=ImageOps.exif_transpose(im).convert("RGB")
                seed_evidence={"sha256":stored_ref,"bytes":rec["bytes"],"reference_sha256":stored_ref,
                               "working_sha256":hashlib.sha256(blob).hexdigest(),"working_dimensions":list(seed_image.size)}
            except (ValueError,OSError,TypeError,KeyError,AttributeError):
                return _image_error("invalid_or_unavailable_image_reference")
        if source_ref is not None:
            try:
                prior,art,_,blob=_image_reference_bytes(source_ref)
                with Image.open(BytesIO(blob)) as im:
                    if im.format not in {"PNG","JPEG","WEBP"} or max(im.size)>2048 or min(im.size)<1 or getattr(im,"is_animated",False):
                        raise ValueError("invalid_reference_dimensions")
                    im.load()
                    seed_image=ImageOps.exif_transpose(im).convert("RGB")
                seed_evidence={"sha256":art["sha256"],"bytes":len(blob),"source_job_id":prior["job_id"],"source_filename":art["filename"]}
            except (ValueError,OSError,TypeError,KeyError,AttributeError):
                return _image_error("invalid_or_unavailable_image_reference")
    except ImportError:
        return _image_error("local_image_pillow_missing")
    except Exception:
        return _image_error("invalid_image_request")
    if not _IMAGE_JOB_SLOT.acquire(blocking=False):
        return _image_error("local_image_model_busy",job_id=job_id)
    manifest=None
    out_path=None
    try:
        if raw_seed is not None:
            try:
                _,seed_evidence,raster=_creative_upload_pixels(raw_seed)
                seed_image=raster.convert("RGB")
                seed_evidence["working_dimensions"]=list(seed_image.size)
            except Exception:
                return _image_error("invalid_seed_image")
        # Reject replays/collisions before opening a new output. The only
        # allowed preexisting state is a stop marker for this exact new job.
        jd=_job_dir(job_id);mp=_manifest_path(job_id)
        job_root=(Path(_get_export_root())/"jobs").resolve()
        if Path(jd).resolve().parent!=job_root or Path(jd).is_symlink():
            return _image_error("invalid_image_job_directory",job_id=job_id)
        checker_mode="model_default" if world_material else _local_image_checker_mode()
        req={"prompt":prompt,"width":width,"height":height,"style":style,"quality":quality,
             "resolution_mode":"model_native" if auto_dimensions else "explicit","negative_prompt":negative_prompt,
             "generation_mode":generation_mode,"local_image_checker_mode":checker_mode,
             "format":fmt,"filename":filename,"seed":seed,"strength":strength,"seed_evidence":seed_evidence,
             "thread_id":str(payload.get("thread_id") or "")[:180]}
        if world_material:
            req["world_material"]=world_material
        if (source_ref is not None or stored_ref is not None) and isinstance(payload.get("edit_context"),dict):
            edit=payload["edit_context"]
            if edit.get("kind") in {"contextual_edit","variation"} and isinstance(edit.get("instruction"),str):
                req["edit_context"]={"kind":edit["kind"],"instruction":edit["instruction"][:1400]}
        with _IMAGE_JOB_STATE:
            if _job_cancel_requested(job_id):
                existing=_read_json(mp)
                return _cancelled_result(job_id,"image",req,existing or {"job_id":job_id,"kind":"image","artifacts":[],"notes":[]})
            if os.path.exists(mp) or any(os.scandir(jd)):
                return _image_error("image_job_id_exists",job_id=job_id)
            manifest={"job_id":job_id,"kind":"image","status":"running","created_at":_iso(),"updated_at":_iso(),
                      "request":req,"artifacts":[],"errors":[],"notes":[],"version":PROJECT_VERSION,
                      "execution_authority":False,"learning_authority":False}
            _ensure_tables();_write_json(mp,manifest);_db_upsert_job(job_id,"running","image",req)
        latest=[0.0,""]
        def progress(phase,completed,total):
            now=time.monotonic()
            if phase==latest[1] and now-latest[0]<3 and completed!=total:
                return
            with _IMAGE_JOB_STATE:
                if _job_cancel_requested(job_id):
                    return
                manifest["progress"]={"phase":phase,"completed_steps":int(completed),"total_steps":int(total)}
                manifest["updated_at"]=_iso();_write_json(mp,manifest)
                latest[:]=[now,phase]
        import SarahMemoryCanvasStudio as CS
        studio=CS.CanvasStudio()
        edit_region=None
        recolor=None
        if req.get("edit_context",{}).get("kind")=="contextual_edit":
            if seed_image is None:raise ValueError("regional_edit_source_missing")
            instruction=req["edit_context"]["instruction"]
            color=_creative_garment_color(instruction)
            edit_region=_creative_edit_region(instruction,seed_image.size,[])
            if edit_region is None or color:
                detections=[]
                faces=[]
                try:
                    import numpy as np
                    from SarahMemorySOBJE import answer_visual_question, _detect_face_boxes
                    rgb=np.asarray(seed_image)
                    frame=rgb[:,:,::-1].copy()
                    observed=answer_visual_question({"query_type":"detect_objects","requested_attributes":["objects"],"action_expectation":"answer_only","module_hints":["SarahMemoryCanvasStudio"]},frame)
                    detections=(observed.get("details") or {}).get("detections") or []
                except Exception:pass
                if color:
                    try:
                        from SarahMemorySOBJE import _detect_face_boxes
                        import numpy as np
                        faces=_detect_face_boxes(np.asarray(seed_image)[:,:,::-1].copy())
                    except Exception:pass
                    torso=None
                    if len(faces)<=1:
                        try:
                            from SarahMemorySOBJE import observe_garment_torso
                            torso=observe_garment_torso(np.asarray(seed_image)[:,:,::-1].copy())
                        except Exception:pass
                    try:recolor=_creative_garment_recolor(seed_image,color,detections,faces,torso)
                    except Exception:recolor=None
                    if recolor is None:raise ValueError("regional_garment_unresolved")
                    edit_region=recolor[2]
                else:edit_region=_creative_edit_region(instruction,seed_image.size,detections)
            if edit_region is None:
                raise ValueError("regional_edit_region_unresolved")
            if edit_region["kind"] in {"box","mask"}:
                # Preserve native dimensions and lossless PNG. No resizing the original.
                width,height=seed_image.size
                if fmt!="png" or not all(256<=v<=1024 and v%16==0 for v in (width,height)):
                    raise ValueError("regional_edit_requires_native_png_dimensions")
                auto_dimensions=False
                req.update(width=width,height=height,resolution_mode="explicit",regional_edit=edit_region)
                generation_mode="single"
        effective_prompt=prompt
        # Directory observations are only used when their relevant concept is
        # explicitly present in the user's prompt; do not transfer source pixels.
        if not world_material and seed_image is None and _local_image_library_access(write=True):
            try:
                from SarahMemorySystemLearn import _visual_caption_terms
                from SarahMemorySystemIndexer import search_visual_library
                reference=search_visual_library(_visual_caption_terms(prompt))
                if reference:
                    manifest["directory_reference_evidence"]=reference
                    effective_prompt=_creative_visual_prompt(prompt,reference)
                    manifest["effective_prompt"]=effective_prompt
            except Exception:pass
        with _theme_scope("Image generation" if not world_material else None):
            if recolor is not None:
                out=BytesIO();recolor[0].save(out,format="PNG");pixels=out.getvalue()
                result={"ok":True,"artifact_type":"generated_unverified","provider":"local_pixel_processing",
                        "strategy":"bounded_color_component","image_bytes":pixels,"image_sha256":hashlib.sha256(pixels).hexdigest(),
                        "verification":{"semantic_verified":False,"scope":"color_component_only"}}
            else:result=studio.generate_for_display(effective_prompt,width,height,style,quality,seed=seed,seed_image=seed_image,
                                               strength=strength,cancel_check=lambda:_job_cancel_requested(job_id),progress=progress,
                                               negative_prompt=negative_prompt,generation_mode=generation_mode,
                                               local_image_checker_mode=checker_mode)
        with _IMAGE_JOB_STATE:
            if _job_cancel_requested(job_id) or result.get("status")=="job_cancelled":
                return _cancelled_result(job_id,"image",req,manifest)
        if (result.get("ok") is not True or result.get("artifact_type") not in {"generated_unverified","verified_generated_image"}
                or not isinstance(result.get("image_bytes"),bytes)):
            reason=str(result.get("status") or "image_generation_failed")[:120]
            with _IMAGE_JOB_STATE:
                if _job_cancel_requested(job_id):return _cancelled_result(job_id,"image",req,manifest)
                manifest.update(status="error",updated_at=_iso(),errors=[reason],diagnostics=result.get("diagnostics") or {},cooperation=result.get("cooperation") or {})
                _write_json(mp,manifest);_db_upsert_job(job_id,"error","image",req,error=reason)
            return _image_error(reason,job_id=job_id,diagnostics=result.get("diagnostics"))
        if auto_dimensions:
            generated_manifest=result.get("manifest") or {}
            width,height=generated_manifest.get("width"),generated_manifest.get("height")
            if (width,height) not in ((512,512),(1024,1024)) or generated_manifest.get("resolution_mode")!="model_native":
                raise ValueError("image_profile_mismatch")
            # Keep the requested automatic mode and record actual planned dimensions.
            req.update(effective_width=width,effective_height=height)
        progress("saving",0,0)
        data=result["image_bytes"]
        if hashlib.sha256(data).hexdigest()!=result.get("image_sha256"):
            raise ValueError("image_source_hash_mismatch")
        encoded=BytesIO()
        with Image.open(BytesIO(data)) as im:
            im.load()
            if im.size!=(width,height):
                raise ValueError("image_dimension_mismatch")
            image=im.convert("RGB")
            if edit_region and edit_region["kind"]=="box":
                image=_creative_protected_composite(seed_image,image,edit_region["box"])
                result["artifact_type"]="generated_unverified"
                result["verification"]={"semantic_verified":False,"scope":"source_before_protected_composite"}
            if recolor is not None:
                import numpy as np
                if np.any(np.asarray(image)[~recolor[1]]!=np.asarray(seed_image)[~recolor[1]]):
                    raise ValueError("regional_edit_outside_change")
            if world_material:
                audit=_world_material_quality(image)
                manifest["world_material_quality"]=audit
                if not audit["passed"]:
                    with _IMAGE_JOB_STATE:
                        if _job_cancel_requested(job_id):return _cancelled_result(job_id,"image",req,manifest)
                        manifest.update(status="error",updated_at=_iso(),errors=["world_texture_quality_rejected"])
                        _write_json(mp,manifest);_db_upsert_job(job_id,"error","image",req,error="world_texture_quality_rejected")
                    return _image_error("world_texture_quality_rejected",job_id=job_id,diagnostics=audit)
                image=_world_material_neutral_tile(image)
                audit["derived_tile"]="neutral_luminance_feathered_edges"
                audit["derived_measurements"]=_world_material_quality(image)
                audit["dimensions"]=[image.width,image.height]
                result["artifact_type"]="generated_unverified"
            image.save(encoded,format={"png":"PNG","jpg":"JPEG","jpeg":"JPEG","webp":"WEBP"}[fmt],quality=image_quality)
        blob=encoded.getvalue()
        if not 0<len(blob)<=32*1024*1024:
            raise ValueError("image_output_size_exceeded")
        # Read back encoded bytes before publishing. No arbitrary/latest-file fallback.
        with Image.open(BytesIO(blob)) as check:
            check.load()
            if check.size!=(width,height):
                raise ValueError("invalid_image_export")
            if recolor is not None:
                import numpy as np
                if np.any(np.asarray(check.convert("RGB"))[~recolor[1]]!=np.asarray(seed_image)[~recolor[1]]):
                    raise ValueError("regional_edit_outside_change")
        with _IMAGE_JOB_STATE:
            if _job_cancel_requested(job_id):
                return _cancelled_result(job_id,"image",req,manifest)
            out_path=os.path.join(jd,filename)
            _write_bytes(out_path,blob)
            art=_artifact_to_dict(_artifact_from_path("image",out_path,_mime_from_ext(out_path)))
            if art["sha256"]!=hashlib.sha256(blob).hexdigest() or art["size_bytes"]!=len(blob):
                raise ValueError("image_export_hash_mismatch")
            evidence={k:result[k] for k in ("provider","model","model_id","selection_mode","pipeline","strategy","seed","steps","guidance_scale","image_checker_mode","safety_checker_reported","verification","image_sha256","cooperation") if k in result}
            evidence.update(width=width,height=height,quality=quality,resolution_mode=req["resolution_mode"])
            enrichment=(result.get("manifest") or {}).get("prompt_enrichment")
            if isinstance(enrichment,dict):evidence["prompt_enrichment"]=enrichment
            if edit_region and edit_region["kind"] in {"box","mask"}:
                evidence["regional_edit"]={**edit_region,"outside_pixels_preserved":True,"semantic_verified":False}
                evidence["verification_scope"]="bounded_color_component" if recolor is not None else "source_before_protected_composite"
            if world_material:evidence["verification_scope"]="source_before_neutral_tile_derivation"
        # Decoding and local detection can take time. Do not hold the job-state
        # lock during this inspection; the job slot remains reserved.
        observation=_generated_image_observation(studio,out_path,art["sha256"])
        with _IMAGE_JOB_STATE:
            if _job_cancel_requested(job_id):
                os.unlink(out_path)
                return _cancelled_result(job_id,"image",req,manifest)
            with open(out_path,"rb") as checked:
                if hashlib.file_digest(checked,"sha256").hexdigest()!=art["sha256"]:
                    raise ValueError("image_export_changed_during_observation")
            manifest["visual_observation"]=observation
            manifest.update(status="completed",updated_at=_iso(),artifacts=[art],artifact_type=result["artifact_type"],
                            generation=evidence,progress={"phase":"complete","completed_steps":result.get("steps",0),"total_steps":result.get("steps",0)})
            _write_json(mp,manifest);_db_upsert_job(job_id,"completed","image",req,result={"artifacts":[art],"artifact_type":result["artifact_type"]})
        url=f"/api/media/job/download?job_id={job_id}&filename={filename}"
        return {"ok":True,"success":True,"status":"completed","job_id":job_id,"url":url,"preview":url+"&inline=1",
                "artifact":art,"artifact_type":result["artifact_type"],"generation":evidence,"visual_observation":observation,
                "execution_authority":False,"learning_authority":False}
    except Exception as exc:
        if out_path and os.path.isfile(out_path):
            try:os.unlink(out_path)
            except OSError:pass
        if manifest is not None:
            with _IMAGE_JOB_STATE:
                if _job_cancel_requested(job_id):
                    return _cancelled_result(job_id,"image",req,manifest)
                manifest.update(status="error",updated_at=_iso(),artifacts=[],errors=[type(exc).__name__])
                _write_json(mp,manifest);_db_upsert_job(job_id,"error","image",req,error=type(exc).__name__)
        regional_errors={"regional_garment_unresolved":"I could not establish a reliable shirt color region from the local image. The original is unchanged. Try a closer image with one visible shirt, or specify a region for a general edit.", "regional_edit_region_unresolved":"I could not identify a unique edit region. Specify the image area (for example, upper left), or explicitly request a whole-image variation. The original is unchanged.",
                         "regional_edit_requires_native_png_dimensions":"A protected regional edit requires a supported native-size PNG. The original is unchanged.",
                         "regional_edit_no_visible_change":"The candidate did not make a visible change inside the requested region. The original is unchanged.",
                         "regional_edit_dimension_mismatch":"The candidate dimensions did not match the original. The original is unchanged.",
                         "regional_edit_outside_change":"The candidate failed the protected-region check. The original is unchanged.",
                         "regional_edit_source_missing":"The original image is unavailable for this edit."}
        if isinstance(exc,ValueError) and str(exc) in regional_errors:
            return _image_error(str(exc),detail=regional_errors[str(exc)],job_id=job_id)
        return _image_error("image_generation_failed",detail=type(exc).__name__,job_id=job_id)
    finally:
        _IMAGE_JOB_SLOT.release()


@bp.post("/api/creative/image")
def creative_image():
    body=_body_bytes()
    if not _verify_auth(body):
        return _err("unauthorized",401)
    payload=_j()
    if isinstance(payload,dict) and any(payload.get(k) is not None for k in ("source_image","reference_sha256")) and not _local_image_library_access(write=True):
        return _err("image_reference_unauthorized",401)
    result=_run_world_material(payload) if isinstance(payload,dict) and "world_material" in payload else run_creative_image_job(payload)
    if not result.get("ok"):
        code=401 if result.get("error")=="world_material_unauthorized" else 400 if str(result.get("error","")).startswith("invalid_") else 409 if result.get("error") in ("local_image_model_busy","image_job_id_exists","job_cancelled") else 503
        return _err(str(result.get("error") or "image_generation_failed"),code,**{k:v for k,v in result.items() if k not in {"ok","success","error"}})
    return _ok(**{k:v for k,v in result.items() if k not in {"ok","success"}})


@bp.post("/api/media/job/cancel")
def media_job_cancel():
    """Governed stop request for a Creative Studio job."""
    body = _body_bytes()
    if not _verify_auth(body):
        return _err("unauthorized", 401)

    payload = _j()
    raw_job_id = str(payload.get("job_id") or "").strip()
    if not raw_job_id:
        return _err("missing_job_id", 400)
    job_id = _sanitize_job_id(raw_job_id)
    kind = (payload.get("kind") or "").strip().lower()
    reason = (payload.get("reason") or "user_requested_stop").strip()
    _ensure_tables()
    with _IMAGE_JOB_STATE:
        if job_id.lower().startswith("worldmat_"):
            if not _local_image_library_access(write=True):
                return _err("world_material_unauthorized",401)
            match=re.fullmatch(_WORLD_MATERIAL_ID_PATTERN,job_id)
            if not match or match[1] not in _WORLD_MATERIALS or _world_material_manifest(match[1],int(match[2])).get("status")!="running":
                return _err("world_material_not_running",409)
        current = _read_json(_manifest_path(job_id))
        if current.get("kind") == "image" and current.get("status") in {"completed","complete","error","cancelled"}:
            return _err("image_job_already_terminal",409,job_id=job_id,status=current.get("status"))
        marker = _mark_job_cancel_requested(job_id, kind, payload, reason=reason)
    return _ok(job_id=job_id, status="cancel_requested", cancel=marker, execution_authority=False)

@bp.post("/api/media/voice/stop")
@bp.post("/api/voice/stop")
def media_voice_stop():
    """Thin API bridge to the CORE-owned SarahMemoryVoice stop function."""
    body = _body_bytes()
    if not _verify_auth(body):
        return _err("unauthorized", 401)

    payload = _j()
    clear_queue = payload.get("clear_queue", True) is not False
    try:
        import SarahMemoryVoice as SV  # type: ignore
        stop_fn = getattr(SV, "stop_speaking", None)
        if not callable(stop_fn):
            return _err("voice_stop_unavailable", 501, execution_authority=False)
        stop_fn(clear_queue=clear_queue)
        return _ok(status="stopped", clear_queue=clear_queue, owner="SarahMemoryVoice", execution_authority=False)
    except Exception as exc:
        return _err("voice_stop_failed", 500, detail=str(exc), execution_authority=False)

@bp.post("/api/media/job/create")
def media_job_create():
    body = _body_bytes()
    if not _verify_auth(body):
        return _err("unauthorized", 401)

    payload = _j()
    kind = (payload.get("kind") or "generic").strip().lower()
    job_id = _sanitize_job_id(payload.get("job_id") or _safe_id("mediajob"))
    if job_id.lower().startswith("worldmat_"):
        return _err("invalid_reserved_world_material_id",400)


    jd = _job_dir(job_id)
    manifest = {
        "job_id": job_id,
        "kind": kind,
        "status": "created",
        "created_at": _iso(),
        "updated_at": _iso(),
        "export_root": _get_export_root(),
        "job_dir": jd,
        "request": payload,
        "artifacts": [],
        "errors": [],
        "notes": [],
        "version": PROJECT_VERSION,
    }

    _write_json(_manifest_path(job_id), manifest)
    _ensure_tables()
    _db_upsert_job(job_id, "created", kind, payload, result={"manifest": "manifest.json"})

    return _ok(job_id=job_id, manifest=manifest)

@bp.get("/api/media/job/status")
def media_job_status():
    job_id = _sanitize_job_id(request.args.get("job_id") or "")
    if not job_id:
        return _err("missing_job_id", 400)
    if job_id.lower().startswith("worldmat_"):
        match=re.fullmatch(_WORLD_MATERIAL_ID_PATTERN,job_id)
        if not _local_image_library_access():return _err("world_material_unauthorized",401)
        if not match or match[1] not in _WORLD_MATERIALS or not _world_material_manifest(match[1],int(match[2])).get("job_id"):
            return _err("job_not_found",404)
    job = _db_get_job(job_id)
    if job:
        m = _read_json(_manifest_path(job_id))
        if m:
            job["manifest"] = m
        return _ok(job=job)

    m = _read_json(_manifest_path(job_id))
    if not m:
        return _err("job_not_found", 404, job_id=job_id)
    return _ok(job={"job_id": job_id, "status": m.get("status", "unknown"), "kind": m.get("kind"), "manifest": m})

def _valid_world_score_context(context):
    if not isinstance(context, dict):
        return False
    required = {"seed", "season", "daylight", "motion"}
    extended = required | {"weather", "style", "pace"}
    if set(context) not in (required, extended):
        return False
    if not (type(context["seed"]) is int and 0 <= context["seed"] <= 0xffffffff
            and type(context["season"]) is int and 0 <= context["season"] <= 3
            and type(context["daylight"]) is int and 0 <= context["daylight"] <= 100
            and type(context["motion"]) is bool):
        return False
    return set(context) == required or (context["weather"] in ("clear", "cloudy", "rain", "storm")
        and context["style"] in ("adaptive","ambient","energetic","cinematic","electronic","retro","gothic","industrial","percussive","orchestral","hybrid","random")
        and context["pace"] in ("auto", "slow", "medium", "fast"))


def _video_selected_sources(rows, job_dir: str):
    """Resolve only current cache blobs or exact verified prior-job artifacts."""
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError("video_source_count_invalid")
    images, audios = [], []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("video_source_requires_artifact_or_blob")
        kind = str(row.get("type") or "")
        image = kind == "image"
        if not image and kind not in {"music", "voice"}:
            raise ValueError("video_source_type_invalid")
        allowed = {".png", ".jpg", ".jpeg", ".webp", ".bmp"} if image else {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aiff"}
        if "upload_field" in row:
            field="source_"+str(i)
            if (row["upload_field"]!=field or getattr(request,"mimetype","")!="multipart/form-data"
                    or request.environ.get("sarah.file_payload",{}).get("source_items") is not rows):
                raise ValueError("uninspected_video_part")
            part=request.files[field]
            suffix=str(row.get("suffix") or "").lower()
            mimes={"image/png":".png","image/jpeg":".jpg","image/webp":".webp","audio/wav":".wav",
                   "audio/x-wav":".wav","audio/mpeg":".mp3","audio/ogg":".ogg","audio/flac":".flac","audio/mp4":".m4a"}
            if suffix not in allowed or mimes.get(part.mimetype)!=suffix:
                raise ValueError("video_source_format_unsupported")
            size=part.stream.seek(0,2)
            part.stream.seek(0)
            if size<=0:
                raise ValueError("video_source_empty")
            if image:
                from PIL import Image
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(part.stream,formats=[{".png":"PNG",".jpg":"JPEG",".webp":"WEBP"}[suffix]]) as pic:
                        pic.verify()
            else:
                header=part.stream.read(16)
                if not {".wav":header.startswith(b"RIFF") and header[8:12]==b"WAVE",
                        ".mp3":header.startswith(b"ID3") or (len(header)>=2 and header[0]==255 and header[1]&224==224),
                        ".ogg":header.startswith(b"OggS"),".flac":header.startswith(b"fLaC"),
                        ".m4a":header[4:8]==b"ftyp"}.get(suffix):
                    raise ValueError("video_audio_signature_invalid")
            path=os.path.join(job_dir,f"source_{i}{suffix}")
            _copy_verified_upload(part.stream,path,size)
        elif row.get("inline_b64"):
            suffix = str(row.get("suffix") or "").lower()
            if suffix not in allowed:
                raise ValueError("video_source_format_unsupported")
            raw = _b64d(row["inline_b64"])
            if not raw:
                raise ValueError("video_source_empty")
            path = os.path.join(job_dir, f"source_{i}{suffix}")
            _write_bytes(path, raw)
            size = len(raw)
        else:
            job = str(row.get("job_id") or "")
            filename = str(row.get("filename") or "")
            if not job or not filename or _sanitize_job_id(job) != job or _sanitize_filename(filename, "") != filename:
                raise ValueError("video_source_reference_invalid")
            suffix = Path(filename).suffix.lower()
            if suffix not in allowed:
                raise ValueError("video_source_format_unsupported")
            if not _download_allowed():
                raise ValueError("video_source_download_unauthorized")
            prior = _read_json(_manifest_path(job))
            artifact = next((a for a in prior.get("artifacts", []) if isinstance(a, dict) and a.get("filename") == filename), None)
            path = os.path.join(_job_dir(job), filename)
            if (prior.get("status") != "complete" and prior.get("status") != "completed" and prior.get("status") != "done") or not artifact or not os.path.isfile(path) or os.path.islink(path):
                raise ValueError("video_source_artifact_unavailable")
            size = os.path.getsize(path)
            if size <= 0 or size != int(artifact.get("size_bytes") or 0):
                raise ValueError("video_source_size_mismatch")
            with open(path, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != artifact.get("sha256"):
                    raise ValueError("video_source_hash_mismatch")
        (images if image else audios).append(path)
    return images, audios


@bp.post("/api/media/job/render")
def media_job_render():
    """Render entrypoint for Creative Studio.

    Engine modes
    - If inline_b64 is provided, the server packages it.
    - If inline_b64 is missing, the server attempts a best-effort call into the relevant engine.
    """
    body = _body_bytes()
    if not _verify_auth(body):
        return _err("unauthorized", 401)

    payload = _j()
    kind = (payload.get("kind") or "generic").strip().lower()
    wan_options=payload.get("video")
    wan_mode=kind in ("video","vid") and isinstance(wan_options,dict) and wan_options.get("engine")=="wan_vace"
    if wan_mode:
        if not _local_image_library_access(write=True):
            return _err("wan_local_operator_required",403)
        rows=payload.get("source_items",[])
        if (set(payload)-{"job_id","kind","prompt","video","source_items"} or
                set(wan_options)!={"engine","quality"} or wan_options.get("quality") not in ("preview","standard")
                or not isinstance(payload.get("prompt"),str) or not payload["prompt"].strip()
                or not isinstance(rows,list) or len(rows)>1
                or any(not isinstance(r,dict) or r.get("type")!="image" or set(r) not in ({"type","job_id","filename"},{"type","upload_field","suffix"}) for r in rows)):
            return _err("invalid_wan_options",400)
        from SarahMemoryLLM import resolve_video_generation_model
        wan_row,wan_probe=resolve_video_generation_model()
        if not wan_probe.get("ok"):
            return _err(wan_probe.get("status","video_model_unavailable"),503,diagnostics=wan_probe)
    if kind in ("image","img","canvas") and not payload.get("inline_b64"):
        output=payload.get("output") or {}
        if not isinstance(output,dict):
            return _err("invalid_image_output",400)
        result=run_creative_image_job({**payload, **{k:output[k] for k in ("format","filename") if k in output}})
        if not result.get("ok"):
            return _err(result.get("error") or "image_generation_failed",503,job_id=result.get("job_id"),detail=result.get("detail"))
        return _ok(result={"job_id":result["job_id"],"kind":"image","status":"complete","artifacts":[result["artifact"]],
                          "artifact_type":result["artifact_type"],"generation":result["generation"]},status="complete",job_id=result["job_id"])

    music_request = payload.get("music")
    if isinstance(music_request, dict) and "world_score" in music_request:
        # Refuse invalid or remote World requests before creating any job files.
        context = music_request["world_score"]
        if request.remote_addr not in ("127.0.0.1", "::1", "localhost"):
            return _err("world_score_local_only", 403, execution_authority=False)
        output = payload.get("output") or {}
        if (kind != "music" or not isinstance(output, dict) or output.get("format", "wav") != "wav"
                or payload.get("lyrics") or payload.get("inline_b64") or not _valid_world_score_context(context)):
            return _err("invalid_world_score_context", 400, execution_authority=False)

    for k in ("prompt", "lyrics"):
        if k in payload and isinstance(payload[k], str) and len(payload[k]) > MAX_PROMPT_CHARS:
            payload[k] = payload[k][:MAX_PROMPT_CHARS]

    job_id = _sanitize_job_id(payload.get("job_id") or _safe_id("mediajob"))
    if wan_mode and (Path(_get_export_root())/"jobs"/job_id).exists():
        return _err("wan_job_exists",409)
    if job_id.lower().startswith("worldmat_"):
        return _err("invalid_reserved_world_material_id",400)

    jd = _job_dir(job_id)
    mp = _manifest_path(job_id)
    if getattr(request,"mimetype","")=="multipart/form-data":
        job_path=Path(jd)
        if (job_path.is_symlink() or job_path.resolve().parent!=(Path(_get_export_root())/"jobs").resolve()
                or any(job_path.iterdir())):
            return _err("media_job_id_exists_or_invalid",409)

    _ensure_tables()
    _db_upsert_job(job_id, "running", kind, payload)

    manifest = _read_json(mp) or {
        "job_id": job_id,
        "kind": kind,
        "status": "running",
        "created_at": _iso(),
        "updated_at": _iso(),
        "export_root": _get_export_root(),
        "job_dir": jd,
        "request": payload,
        "artifacts": [],
        "errors": [],
        "notes": [],
        "version": PROJECT_VERSION,
    }

    manifest["kind"] = kind
    manifest["status"] = "running"
    manifest["updated_at"] = _iso()
    manifest["request"] = payload

    artifacts: List[RenderArtifact] = []

    if _job_cancel_requested(job_id):
        result = _cancelled_result(job_id, kind, payload, manifest)
        return _ok(result={k: v for k, v in result.items() if k != "ok"}, status="cancelled", job_id=job_id, execution_authority=False)

    try:
        if kind in ("image", "img", "canvas"):
            out = payload.get("output") or {}
            fmt = (out.get("format") or "png").strip().lower()
            if fmt not in ("png", "jpg", "jpeg", "webp"):
                fmt = "png"

            filename = _sanitize_filename(out.get("filename") or f"image.{fmt}", f"image.{fmt}")
            out_path = os.path.join(jd, filename)

            inline_b64 = (payload.get("inline_b64") or "").strip()
            if not inline_b64:
                raise ValueError("missing_inline_image")
            from PIL import Image
            from io import BytesIO
            blob=_b64d(inline_b64)
            with Image.open(BytesIO(blob)) as image:
                if image.format not in {"PNG","JPEG","WEBP"} or image.width*image.height>8388608 or getattr(image,"is_animated",False):
                    raise ValueError("invalid_inline_image")
                image.load()
                buffer=BytesIO()
                image.convert("RGB").save(buffer,format={"png":"PNG","jpg":"JPEG","jpeg":"JPEG","webp":"WEBP"}[fmt])
            _write_bytes(out_path,buffer.getvalue())
            artifacts.append(_artifact_from_path("image", out_path, _mime_from_ext(out_path)))

        elif kind in ("music", "audio"):
            out = payload.get("output") or {}
            fmt = (out.get("format") or "wav").strip().lower()
            if fmt not in ("wav", "mp3", "flac"):
                fmt = "wav"

            filename = _sanitize_filename(out.get("filename") or f"music.{fmt}", f"music.{fmt}")
            out_path = os.path.join(jd, filename)

            inline_b64 = (payload.get("inline_b64") or "").strip()
            if inline_b64:
                blob = _b64d(inline_b64)
                if len(blob) > MAX_INLINE_B64_BYTES:
                    raise ValueError("inline_b64_too_large")
                _write_bytes(out_path, blob)
            else:
                try:
                    import SarahMemoryMusicGenerator as MG  # type: ignore

                    studio_cls = getattr(MG, "MusicStudio", None)
                    if studio_cls is None:
                        raise RuntimeError("MusicStudio_class_missing")
                    studio = studio_cls()

                    m = payload.get("music") or {}
                    if "world_score" in m:
                        # Explicit local creative request; keep the existing authenticated job,
                        # export root, manifest, download and cancellation contracts.
                        if request.remote_addr not in ("127.0.0.1", "::1", "localhost"):
                            raise PermissionError("world_score_local_only")
                        if fmt != "wav" or payload.get("lyrics"):
                            raise ValueError("world_score_wav_instrumental_only")
                        context = m["world_score"]
                        if not _valid_world_score_context(context):
                            raise ValueError("invalid_world_score_context")
                        if not _WORLD_SCORE_LOCK.acquire(blocking=False):
                            raise RuntimeError("world_score_busy")
                        try:
                            project, evidence = studio.compose_world_score(**context)
                            if not studio.export_project(project, out_path, format="WAV", quality="high"):
                                raise RuntimeError("world_score_export_declined")
                            if not os.path.isfile(out_path) or os.path.getsize(out_path) <= 44:
                                raise RuntimeError("world_score_export_missing")
                            manifest["music_render"] = evidence
                            manifest.setdefault("notes", []).append("original_local_world_score_not_trained_diffusion")
                        finally:
                            _WORLD_SCORE_LOCK.release()
                    else:
                        duration = float(m.get("duration") or payload.get("duration") or 15.0)
                        style = (m.get("style") or payload.get("style") or "default").strip()
                        tempo = int(m.get("tempo") or payload.get("tempo") or 120)

                        # The CORE music engine owns composition and PCM export.  Its
                        # legacy module-level generate_song(filename) is not a
                        # duration/style/tempo API; calling it that way fails before
                        # generating a single playable artifact.
                        if payload.get("lyrics"):
                            raise ValueError("lyrics_to_song_render_not_yet_integrated")
                        if fmt != "wav":
                            raise ValueError("music_engine_supports_wav_only")
                        if not math.isfinite(duration) or not (0.25 <= duration <= 60.0):
                            raise ValueError("music_duration_out_of_bounds")
                        if not (40 <= tempo <= 240):
                            raise ValueError("music_tempo_out_of_bounds")

                        supported_styles = getattr(MG, "CHORD_PROGRESSIONS", {})
                        if not isinstance(supported_styles, dict) or not supported_styles:
                            raise RuntimeError("music_styles_unavailable")
                        requested_style = str(m.get("style") or payload.get("style") or "").strip().lower()
                        prompt = str(payload.get("prompt") or "")
                        if not requested_style:
                            for token in re.findall(r"[a-z]+", prompt.lower()):
                                if token in supported_styles:
                                    requested_style = token
                                    break
                        if requested_style not in supported_styles:
                            # No claim that an unrelated fixed tune fulfills an
                            # arbitrary natural-language composition request.
                            raise ValueError("unsupported_freeform_music_prompt")

                        key = str(m.get("key") or "C")
                        get_scale = getattr(getattr(MG, "MusicTheory", None), "get_scale_notes", None)
                        if not callable(get_scale) or not get_scale(key, "major"):
                            raise ValueError("unsupported_music_key")
                        project = studio.create_project(
                            f"Job {job_id}", tempo=tempo, key=key,
                            time_signature=(4, 4),
                        )
                        project.duration = duration
                        chord_track = project.add_track("chords", instrument_type="synth")
                        chord_track.add_midi_pattern(
                            studio.generate_chord_progression(key, requested_style, bars=4), loop=True,
                        )
                        melody_track = project.add_track("melody", instrument_type="synth")
                        melody_track.add_midi_pattern(
                            studio.generate_melody(key, "major", length=16), loop=True,
                        )
                        drum_track = project.add_track("percussion", instrument_type="synth")
                        drum_track.add_midi_pattern(
                            studio.generate_drum_pattern(requested_style, bars=4), loop=True,
                        )
                        if not studio.export_project(project, out_path, format="WAV", quality="high"):
                            raise RuntimeError("music_export_declined_by_core")
                        if not os.path.isfile(out_path) or os.path.getsize(out_path) <= 44:
                            raise RuntimeError("music_export_missing_or_empty")
                        # Identify the limited, score-based composition honestly;
                        # this is not full free-form text-to-music synthesis.
                        manifest.setdefault("notes", []).append(
                            "music_rendered_using_local_score_engine_style_only"
                        )
                        manifest["music_render"] = {
                            "style": requested_style,
                            "tempo": tempo,
                            "duration_seconds": duration,
                            "prompt_semantics": "genre_token_only",
                            "vocals_synthesized": False,
                        }

                    if _job_cancel_requested(job_id):
                        result = _cancelled_result(job_id, kind, payload, manifest)
                        return _ok(result={k: v for k, v in result.items() if k != "ok"}, status="cancelled", job_id=job_id, execution_authority=False)

                except Exception as e:
                    raise RuntimeError(f"music_render_failed:{e}")

            artifacts.append(_artifact_from_path("audio", out_path, _mime_from_ext(out_path)))

        elif wan_mode:
            from SarahMemoryLLM import _LOCAL_ACCELERATOR
            from SarahMemoryLedger import record_governance_receipt
            from SarahMemoryVideoEditorCore import generate_wan_video
            if not _IMAGE_JOB_SLOT.acquire(blocking=False):
                raise ValueError("local_graphics_busy")
            claimed=False
            try:
                claimed=_LOCAL_ACCELERATOR.acquire(blocking=False)
                if not claimed:raise ValueError("local_accelerator_busy")
                _study_foreground_begin()
                images,audios=_video_selected_sources(payload.get("source_items") or [],jd)
                if audios or len(images)>1:raise ValueError("invalid_wan_reference")
                approval=record_governance_receipt("media","WAN_VIDEO_REQUEST",subject_id=job_id,task_id=job_id,lane="local",
                    verdict="OBSERVED",risk="medium",retention_class="diagnostic",
                    payload={"model":wan_row["id"],"quality":wan_options["quality"],"execution_authority":False},
                    summary="Operator requested local video diffusion.")
                if not approval.get("ok"):raise ValueError("video_audit_unavailable")
                out_path=os.path.join(jd,"generated.mp4")
                def progress(done,total):
                    manifest["progress"]={"phase":"wan_denoise","completed_steps":done,"total_steps":total}
                    manifest["updated_at"]=_iso();_write_json(mp,manifest)
                with _theme_scope('Video generation'):
                    manifest["generation"]=generate_wan_video(wan_row["path"],payload["prompt"],out_path,
                        quality=wan_options["quality"],reference=images[0] if images else None,
                        cancel_check=lambda:_job_cancel_requested(job_id),progress=progress)
                artifact=_artifact_from_path("video",out_path,"video/mp4")
                receipt=record_governance_receipt("media","WAN_VIDEO_RESULT",subject_id=job_id,task_id=job_id,lane="local",
                    verdict="OBSERVED",risk="low",retention_class="diagnostic",payload={**manifest["generation"],
                    "sha256":artifact.sha256,"execution_authority":False},summary="Decoded video artifact generated locally.")
                if not receipt.get("ok"):
                    Path(out_path).unlink(missing_ok=True)
                    raise ValueError("video_audit_unavailable")
                manifest["result_receipt"]=receipt.get("receipt_id")
                artifacts.append(artifact)
            except InterruptedError:
                result=_cancelled_result(job_id,kind,payload,manifest)
                return _ok(result={k:v for k,v in result.items() if k!="ok"},status="cancelled",job_id=job_id,execution_authority=False)
            finally:
                if claimed:
                    _study_foreground_end();_LOCAL_ACCELERATOR.release()
                _IMAGE_JOB_SLOT.release()
        elif kind in ("video", "vid"):
            out = payload.get("output") or {}
            fmt = (out.get("format") or "mp4").strip().lower()
            if fmt not in ("mp4", "webm"):
                fmt = "mp4"

            filename = _sanitize_filename(out.get("filename") or f"video.{fmt}", f"video.{fmt}")
            out_path = os.path.join(jd, filename)

            inline_b64 = (payload.get("inline_b64") or "").strip()
            if inline_b64:
                blob = _b64d(inline_b64)
                if len(blob) > MAX_INLINE_B64_BYTES:
                    raise ValueError("inline_b64_too_large")
                _write_bytes(out_path, blob)
            else:
                try:
                    import SarahMemoryVideoEditorCore as VE  # type: ignore

                    editor_cls = getattr(VE, "VideoEditorCore", None)
                    if editor_cls is None:
                        raise RuntimeError("VideoEditorCore_class_missing")
                    editor = editor_cls()

                    v = payload.get("video") or {}
                    inputs = v.get("inputs") or []
                    if not isinstance(inputs, list) or len(inputs) > 8:
                        raise ValueError("invalid_video_inputs")
                    # Existing local file inputs retain their local operator authority.
                    if inputs and request.remote_addr not in ("127.0.0.1", "::1", "localhost"):
                        raise ValueError("video_file_inputs_local_only")
                    selected_images, selected_audio = _video_selected_sources(payload.get("source_items") or [], jd)
                    inputs = list(inputs) + selected_images
                    image_b64 = (v.get("image_b64") or "").strip()
                    audio_b64 = (v.get("audio_b64") or "").strip()

                    if image_b64:
                        img_path = os.path.join(jd, "input_image.png")
                        _write_bytes(img_path, _b64d(image_b64))
                        inputs = list(inputs) + [img_path]

                    aud_path = os.path.join(jd, "input_audio.wav")
                    if audio_b64:
                        _write_bytes(aud_path, _b64d(audio_b64))

                    create_project = getattr(editor, "create_project", None)
                    export_project = getattr(editor, "export_project", None)

                    if callable(create_project) and callable(export_project):
                        res = v.get("resolution") or [1920, 1080]
                        fps = int(v.get("fps") or 30)
                        width, height = int(res[0]), int(res[1])
                        if not 16 <= width <= 3840 or not 16 <= height <= 2160 or not 1 <= fps <= 60:
                            raise ValueError("video_dimensions_or_fps_invalid")
                        proj = create_project(f"Job {job_id}", resolution=(width, height), fps=fps, duration=0.0)
                        proj.render_format = fmt
                        still_seconds = float(v.get("still_seconds") or 3.0)
                        if not math.isfinite(still_seconds) or not 0.5 <= still_seconds <= 30:
                            raise ValueError("still_duration_invalid")
                        if not inputs:
                            # A text title card is a real composition, not a claim
                            # of prompt-to-video synthesis. User wording is displayed.
                            from PIL import Image, ImageDraw, ImageFont
                            import textwrap
                            text = str(payload.get("prompt") or "SarahMemory audio composition").strip()
                            if not text:
                                raise ValueError("video_prompt_or_sources_required")
                            card = Image.new("RGB", (width, height), (16, 21, 37))
                            draw = ImageDraw.Draw(card)
                            try:
                                font = ImageFont.load_default(size=max(12, min(72, width // 30)))
                            except TypeError:
                                font = ImageFont.load_default()
                            lines = textwrap.wrap(text[:500], width=36)[:8]
                            draw.multiline_text((width//2, height//2), "\n".join(lines), fill=(235, 242, 255), font=font, anchor="mm", align="center")
                            card_path = os.path.join(jd, "title_card.png")
                            card.save(card_path)
                            inputs = [card_path]
                            manifest.setdefault("notes", []).append("text_title_card_composition_not_generative_video")
                        spacing = float(v.get("clip_spacing") or 0.0)
                        if not math.isfinite(spacing) or not 0 <= spacing <= 30:
                            raise ValueError("video_clip_spacing_invalid")
                        t = 0.0
                        for source in inputs:
                            if not isinstance(source, str) or not os.path.isfile(source):
                                raise ValueError("video_input_missing")
                            clip = proj.add_clip(source, start_time=t, duration=still_seconds if Path(source).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} else None)
                            if not clip.duration or not math.isfinite(float(clip.duration)):
                                raise ValueError("video_clip_duration_unavailable")
                            t += float(clip.duration) + spacing
                        if audio_b64:
                            selected_audio.append(aud_path)
                        for source in selected_audio:
                            proj.add_audio_track(source, volume=float(v.get("audio_volume", 0.8)))
                        if selected_audio:
                            manifest.setdefault("notes", []).append("audio_tracks_mixed_to_video_timeline_duration")
                        with _theme_scope("Video editing"):
                            exported=export_project(proj, out_path, quality=(v.get("quality") or "high"), resolution=v.get("export_resolution"))
                        if not exported:
                            raise RuntimeError("video_export_declined_by_core")
                        if not os.path.isfile(out_path) or os.path.getsize(out_path) < 128:
                            raise RuntimeError("video_export_missing_or_empty")
                    else:
                        raise RuntimeError("video_editor_missing_entrypoints")

                    if _job_cancel_requested(job_id):
                        result = _cancelled_result(job_id, kind, payload, manifest)
                        return _ok(result={k: v for k, v in result.items() if k != "ok"}, status="cancelled", job_id=job_id, execution_authority=False)

                except Exception as e:
                    raise RuntimeError(f"video_render_failed:{e}")

            artifacts.append(_artifact_from_path("video", out_path, _mime_from_ext(out_path)))

        elif kind in ("hybrid", "compose", "multimodal"):
            comp = payload.get("compose") or {}
            parts = comp.get("parts") or []

            if not isinstance(parts, list) or not parts:
                raise ValueError("missing_compose_parts")

            for i, part in enumerate(parts):
                if not isinstance(part, dict):
                    continue
                role = (part.get("role") or f"part_{i}").strip().lower()
                b64 = (part.get("b64") or "").strip()
                filename = _sanitize_filename(part.get("filename") or f"{role}_{i}", f"{role}_{i}")
                if not b64:
                    continue
                blob = _b64d(b64)
                if len(blob) > MAX_INLINE_B64_BYTES:
                    raise ValueError("inline_b64_too_large")
                path = os.path.join(jd, filename)
                _write_bytes(path, blob)
                artifacts.append(_artifact_from_path(role, path, _mime_from_ext(path)))

        else:
            raise ValueError(f"unsupported_kind:{kind}")

        if _job_cancel_requested(job_id):
            result = _cancelled_result(job_id, kind, payload, manifest)
            return _ok(result={k: v for k, v in result.items() if k != "ok"}, status="cancelled", job_id=job_id, execution_authority=False)

        artifact_list = [
            {
                "role": a.role,
                "filename": a.filename,
                "path": a.path,
                "mime": a.mime,
                "size_bytes": a.size_bytes,
                "sha256": a.sha256,
            }
            for a in artifacts
        ]

        if not artifact_list or any(not a["sha256"] or a["size_bytes"] <= 0 for a in artifact_list):
            raise ValueError("render_artifact_missing_or_empty")
        manifest["artifacts"] = artifact_list
        manifest["status"] = "complete"
        manifest["updated_at"] = _iso()
        _write_json(mp, manifest)

        result = {"job_id": job_id, "status": "complete", "kind": kind, "job_dir": jd, "manifest": "manifest.json", "artifacts": artifact_list}
        _db_upsert_job(job_id, "complete", kind, payload, result=result)
        return _ok(result=result)

    except Exception as e:
        msg = str(e)
        manifest["status"] = "failed"
        manifest["updated_at"] = _iso()
        manifest.setdefault("errors", []).append({"ts": _iso(), "error": msg})
        _write_json(mp, manifest)
        _db_upsert_job(job_id, "failed", kind, payload, result={"manifest": "manifest.json"}, error=msg)
        return _err("render_failed", 500, job_id=job_id, detail=msg)

@bp.get("/api/media/job/download")
def media_job_download():
    if not _download_allowed():
        return _err("download_unauthorized", 401)

    job_id = _sanitize_job_id(request.args.get("job_id") or "")
    filename = (request.args.get("filename") or "").strip()
    if not job_id or not filename:
        return _err("missing_job_id_or_filename", 400)

    filename = _sanitize_filename(filename, "file.bin")
    if job_id.lower().startswith("worldmat_"):
        match=re.fullmatch(_WORLD_MATERIAL_ID_PATTERN,job_id)
        if not _local_image_library_access():return _err("world_material_unauthorized",401)
        if not match or match[1] not in _WORLD_MATERIALS or filename!="material.png":
            return _err("file_not_found",404)
        try:_completed_image_artifact(job_id,filename)
        except (ValueError,OSError,TypeError,KeyError):return _err("file_not_found",404)
    path = os.path.join(_job_dir(job_id), filename)
    if not os.path.isfile(path):
        return _err("file_not_found", 404, path=path)

    manifest = _read_json(_manifest_path(job_id))
    is_image = manifest.get("kind") == "image" and manifest.get("learning_authority") is False
    generated_image = manifest.get("artifact_type") in {"generated_unverified", "verified_generated_image"}
    if is_image or generated_image:
        if manifest.get("status") != "completed" or not generated_image:
            return _err("image_artifact_not_complete", 409)
        art = next((a for a in manifest.get("artifacts", []) if a.get("filename") == filename), None)
        root = (Path(_get_export_root()) / "jobs").resolve()
        if (not art or art.get("role") != "image" or Path(path).is_symlink()
                or Path(path).parent.is_symlink() or Path(path).resolve().parent.parent != root
                or os.path.getsize(path) != art.get("size_bytes")):
            return _err("image_artifact_integrity_failed", 409)
        thumbnail = request.args.get("thumbnail") == "1"
        with open(path, "rb") as stream:
            if thumbnail:
                raw = stream.read(32*1024*1024+1)
                valid = len(raw)==art.get("size_bytes") and len(raw)<=32*1024*1024 and hashlib.sha256(raw).hexdigest()==art.get("sha256")
            else:
                valid = hashlib.file_digest(stream, "sha256").hexdigest()==art.get("sha256")
            if not valid:
                return _err("image_artifact_integrity_failed", 409)
        if thumbnail:
            # Return a real small raster derived from the exact checked bytes.
            # Never overwrite the source, expose paths, or create thumbnail files.
            try:
                from io import BytesIO
                from PIL import Image, ImageOps
                with Image.open(BytesIO(raw)) as im:
                    if im.format not in {"PNG","JPEG","WEBP"} or min(im.size)<1 or max(im.size)>2048 or im.width*im.height>4194304:
                        raise ValueError("thumbnail_dimensions")
                    im.load()
                    small=ImageOps.exif_transpose(im).convert("RGB")
                    small.thumbnail((320,320),Image.Resampling.LANCZOS)
                    out=BytesIO()
                    small.save(out,format="JPEG",quality=82,optimize=True)
                    out.seek(0)
                return _send_file_compat(out,as_attachment=False,download_name="thumbnail.jpg",mimetype="image/jpeg")
            except Exception:
                return _err("thumbnail_unavailable",503)

    inline = generated_image and request.args.get("inline") == "1"
    return _send_file_compat(path, as_attachment=not inline, download_name=filename, mimetype=_mime_from_ext(filename))

@bp.get("/api/media/job/manifest")
def media_job_manifest():
    job_id = _sanitize_job_id(request.args.get("job_id") or "")
    if job_id.lower().startswith("worldmat_"):
        match=re.fullmatch(_WORLD_MATERIAL_ID_PATTERN,job_id)
        if not _local_image_library_access():return _err("world_material_unauthorized",401)
        if not match or match[1] not in _WORLD_MATERIALS or not _world_material_manifest(match[1],int(match[2])).get("job_id"):
            return _err("manifest_not_found",404)

    if not job_id:
        return _err("missing_job_id", 400)

    mp = _manifest_path(job_id)
    if not os.path.isfile(mp):
        return _err("manifest_not_found", 404, job_id=job_id)

    if not _download_allowed():
        return _err("manifest_unauthorized", 401)

    return _send_file_compat(mp, as_attachment=False, download_name="manifest.json", mimetype="application/json")


@bp.route("/api/media/avatar/event", methods=["POST"])
def media_avatar_event():
    """Accept a verified/runtime event and embody it through the avatar.

    The endpoint is presentation-only.  It records/apply avatar state changes but
    grants no execution, trade, install, hardware, or model authority.
    """
    payload = _j()
    if not isinstance(payload, dict) or not payload:
        return _err("missing_event_payload", 400, execution_authority=False)
    event = payload.get("event") if isinstance(payload.get("event"), dict) else payload
    if not isinstance(event, dict):
        return _err("event_must_be_object", 400, execution_authority=False)
    source = _media_clean_text(payload.get("source") or event.get("source") or "api.media.avatar.event", "api.media.avatar.event")
    out = run_avatar_event_packet(event, source=source, meta={"route": "/api/media/avatar/event"})
    if not bool(out.get("ok")):
        return _err("avatar_event_not_applied", 409, avatar_event=out, execution_authority=False)
    return _ok(avatar_event=out, execution_authority=False)


@bp.get("/api/media/avatar/events")
def media_avatar_events():
    """Return recent avatar embodiment events for UI/diagnostics."""
    try:
        limit = max(1, min(240, int(request.args.get("limit") or 40)))
    except Exception:
        limit = 40
    with _AVATAR_EVENT_LOCK:
        events = list(_AVATAR_EVENT_STREAM)[-limit:]
    return _ok(schema="SarahMemory.api.media.avatar_events.B08", count=len(events), events=events, execution_authority=False)


@bp.get("/api/media/avatar/event/status")
def media_avatar_event_status():
    """Read-only status for the B08 avatar event stream."""
    with _AVATAR_EVENT_LOCK:
        count = len(_AVATAR_EVENT_STREAM)
        last_event = list(_AVATAR_EVENT_STREAM)[-1] if count else None
    return _ok(schema="SarahMemory.api.media.avatar_event_status.B08", event_count=count, last_event=last_event, execution_authority=False)


@bp.get("/api/media/avatar/live/status")
def media_avatar_live_status():
    """Read-only status for the persistent embodied-state renderer."""
    try:
        controller, canvas = _live_avatar_runtime()
        packet = controller.build_live_avatar_state_packet(now_monotonic=time.monotonic())
        health = dict(getattr(canvas, "_live_avatar_last_health", {}) or {})
        return _ok(
            schema="SarahMemory.avatar.live_status.v1",
            persistent_avatar_state=bool(isinstance(packet, dict) and packet.get("ok")),
            parameter_packet={k: v for k, v in (packet or {}).items() if k not in {"avatar_state", "rhythm"}},
            render_health=health,
            execution_authority=False,
        )
    except Exception as exc:
        return _err("live_avatar_unavailable", 503, detail=str(exc), execution_authority=False)


@bp.route("/api/media/avatar/live/frame", methods=["GET", "POST"])
def media_avatar_live_frame():
    """Render and return one persistent live-avatar PNG frame.

    This endpoint is presentation-only and never grants model/device execution authority.
    """
    payload = request.get_json(silent=True) if request.method == "POST" else {}
    payload = payload if isinstance(payload, dict) else {}
    try:
        width = max(64, min(1024, int(payload.get("width") or request.args.get("width") or 512)))
        height = max(64, min(1024, int(payload.get("height") or request.args.get("height") or 512)))
    except Exception:
        width = height = 512
    reference_path = str(payload.get("reference_path") or request.args.get("reference_path") or "").strip() or None
    try:
        controller, canvas = _live_avatar_runtime()
        parameter_packet = controller.build_live_avatar_state_packet(now_monotonic=time.monotonic())
        if not isinstance(parameter_packet, dict) or not parameter_packet.get("ok"):
            return _err("live_avatar_state_unavailable", 503, details=parameter_packet, execution_authority=False)
        rendered = canvas.render_live_avatar_frame(
            parameter_packet, width=width, height=height, reference_path=reference_path, use_temporal_history=True
        )
        if not isinstance(rendered, dict) or not rendered.get("ok"):
            return _err("live_avatar_render_failed", 503, details=rendered, execution_authority=False)
        rgba = rendered.get("frame_rgba")
        if rgba is None:
            return _err("live_avatar_frame_missing", 503, execution_authority=False)
        from PIL import Image  # type: ignore
        from io import BytesIO
        bio = BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(bio, format="PNG")
        png = bio.getvalue()
        return _ok(
            schema="SarahMemory.avatar.live_frame.api.v1",
            frame_id=int(rendered.get("frame_id") or 0),
            width=width,
            height=height,
            mime="image/png",
            frame_b64=base64.b64encode(png).decode("ascii"),
            render_health=rendered.get("render_health") or {},
            execution_authority=False,
        )
    except Exception as exc:
        _arile_api_emit("live_avatar_frame_error", "Persistent live avatar API render failed.", severity=0.45, error=str(exc))
        return _err("live_avatar_render_exception", 503, detail=str(exc), execution_authority=False)


@bp.get("/api/media/governance")
def media_governance():
    """Read-only Creative Studio media broker governance status."""
    export_root = _get_export_root()
    return _ok(
        api_domain="media",
        route_base="/api/media",
        export_root=export_root,
        governance={
            "path_contained": True,
            "download_requires_auth_or_local": True,
            "optional_engines_fail_soft": True,
            "job_manifest_required": True,
            "artifacts_must_reside_under_export_root": True,
            "safety_notes": [
                "Media jobs write manifests and artifacts under the configured export root.",
                "Download/manifest routes sanitize job_id and filename and do not expose arbitrary filesystem paths.",
            ],
        },
    )

# ---------------------------
# Initialization / Injection
# ---------------------------

def init_appmedia(
    connect_sqlite: Callable[..., Any],
    meta_db_path: str,
    api_key_auth_ok: Optional[Callable[[], bool]] = None,
    sign_ok: Optional[Callable[[bytes, str], bool]] = None,
) -> Blueprint:
    """Inject storage/auth helpers and return blueprint."""
    global _CONNECT_SQLITE, _META_DB, _API_KEY_AUTH_OK, _SIGN_OK
    _CONNECT_SQLITE = connect_sqlite
    _META_DB = meta_db_path
    _API_KEY_AUTH_OK = api_key_auth_ok
    _SIGN_OK = sign_ok

    _ensure_tables()
    return bp

def init_app(
    app,
    connect_sqlite: Callable[..., Any],
    meta_db_path: str,
    api_key_auth_ok: Optional[Callable[[], bool]] = None,
    sign_ok: Optional[Callable[[bytes, str], bool]] = None,
) -> None:
    """Preferred: inject + register blueprint into Flask app (single-call)."""
    if "appmedia_v800" in getattr(app, "blueprints", {}):
        return

    init_appmedia(connect_sqlite, meta_db_path, api_key_auth_ok=api_key_auth_ok, sign_ok=sign_ok)
    _ensure_tables()
    app.register_blueprint(bp)
    # Existing chat endpoints own the foreground priority lease, including errors.
    from flask import g
    @app.before_request
    def _media_study_chat_enter():
        if request.method == "POST" and request.path in {"/api/chat", "/api/v1/chat", "/chat", "/api/chat/command"}:
            _study_foreground_begin()
            g.media_study_foreground = True
            # Update an already-running REM controller, never instantiate one here.
            try:
                import sys
                ctrl = getattr(sys.modules.get("UnifiedAvatarController"), "_UNIFIED_AVATAR_CONTROLLER_SINGLETON", None)
                if ctrl is not None:
                    ctrl.mark_user_activity(source="api_chat")
            except Exception:
                pass
    @app.teardown_request
    def _media_study_chat_exit(error):
        if getattr(g, "media_study_foreground", False):
            g.media_study_foreground = False
            _study_foreground_end()
            try:
                import sys
                ctrl = getattr(sys.modules.get("UnifiedAvatarController"), "_UNIFIED_AVATAR_CONTROLLER_SINGLETON", None)
                if ctrl is not None:
                    ctrl.mark_user_activity(source="api_chat_complete")
            except Exception:
                pass


# ====================================================================
# END OF appmedia.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing API bridge adapter.
SML_ORGAN_METADATA = {
    "name": 'appmedia',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": "Input",
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['api_bridge', 'transport', 'avatar_event_stream', 'sml_bridge_candidate'],
    "supported_missions": ['Conversation', 'Execution', 'Knowledge', 'Diagnostics'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω004', 'Ω020'],
    "required_authority": ['Read'],
    "priority": 58,
    "trust_level": "api_bridge_integrated",
    "internal_only": False,
    "metadata": {"sml_adapter": "api_bridge_non_executing", "source_file": 'appmedia.py'},
}

def sml_get_metadata():
    return dict(SML_ORGAN_METADATA)

def sml_health():
    return {"status": "Healthy", "availability": 1.0, "integrity": 1.0, "performance": 1.0, "reliability": 1.0, "confidence": 0.75, "latency_ms": 0.0, "stability": 1.0, "compatibility": 1.0, "notes": ["SML API adapter present"]}

def sml_diagnostics():
    return {"status": "OK", "component": 'appmedia', "sml_adapter": True, "metadata": dict(SML_ORGAN_METADATA), "health": sml_health()}
# --- SML ORGAN ADAPTER END ---

# --- Local Creative Studios mesh jobs (existing visual reference boundary) ---
_STUDIO_MESH_LOCK=threading.RLock()
_STUDIO_MESH_ACTIVE=None
_STUDIO_MESH_CANCEL=threading.Event()
_STUDIO_MESH_ID=re.compile(r"mesh_[a-f0-9]{32}\Z")

def _studio_mesh_root():
    base=Path(_get_export_root()).resolve()
    root=base/"meshes"
    if root.is_symlink():raise ValueError("untrusted_mesh_directory")
    root.mkdir(exist_ok=True)
    if root.resolve().parent!=base:raise ValueError("untrusted_mesh_directory")
    return root

def _studio_mesh_library_path(digest, *, create=False):
    """Verified content-addressed geometry, separate from model weights.
    Only the already approved Studio mesh worker can create assets here.
    No arbitrary paths, recursive enumeration or network access.
    """
    if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest):
        raise ValueError("invalid_mesh_digest")
    import SarahMemoryGlobals as cfg
    base=Path(cfg.MODELS_DIR).resolve()
    root=base/"SarahMemory"/"generated3d"
    shard=root/digest[:2]
    for child in (base/"SarahMemory",root,shard):
        if child.is_symlink() or (child.exists() and not child.is_dir()):
            raise ValueError("untrusted_mesh_library")
        if create:child.mkdir(exist_ok=True)
    if shard.resolve()!=shard or not shard.is_relative_to(base):
        raise ValueError("untrusted_mesh_library")
    return shard/(digest+".glb")

def _studio_mesh_retain(raw,digest):
    if hashlib.sha256(raw).hexdigest()!=digest or not 1<=len(raw)<=128*1024*1024:
        raise ValueError("invalid_mesh_library_asset")
    path=_studio_mesh_library_path(digest,create=True)
    if path.is_symlink():raise ValueError("untrusted_mesh_library_asset")
    if path.exists():
        with path.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=digest or path.stat().st_size!=len(raw):raise ValueError("mesh_library_integrity_failed")
        return "reused"
    # Exclusive creation: never overwrite existing models. The worker is single-slot.
    try:
        with path.open("xb") as stream:stream.write(raw)
        with path.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=digest or path.stat().st_size!=len(raw):raise ValueError("mesh_library_integrity_failed")
    except FileExistsError:
        raise ValueError("mesh_library_conflict")
    except Exception:
        path.unlink(missing_ok=True);raise
    return "saved"

def _studio_mesh_manifest(jid):
    if not isinstance(jid,str) or not _STUDIO_MESH_ID.fullmatch(jid):raise ValueError("invalid_mesh_job")
    root=_studio_mesh_root()
    path=_avatar_evolution_safe_file(root/jid/"manifest.json",root,256*1024)
    record=_read_json(str(path))
    if record.get("job_id")!=jid or record.get("schema")!="SarahMemory.studio.mesh.v1":raise ValueError("invalid_mesh_manifest")
    if record.get("status")=="running" and jid!=_STUDIO_MESH_ACTIVE:record.update(status="interrupted")
    return record

def _triposr_paths():
    import SarahMemoryGlobals as cfg
    root=Path(cfg.BASE_DIR)/"tools"/"TripoSR"
    weights=Path(cfg.MODELS_DIR)/"stabilityai_TripoSR"
    python=root/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    return root,weights,python

def _triposr_status():
    root,weights,python=_triposr_paths()
    files=[root/"run.py",weights/"config.yaml",weights/"model.ckpt",python]
    missing=[f.name for f in files if not f.is_file()]
    approved=all(re.fullmatch(r"[a-fA-F0-9]{64}",os.getenv(k,"")) for k in
                 ("SARAHMEMORY_TRIPOSR_SOURCE_SHA256","SARAHMEMORY_TRIPOSR_CONFIG_SHA256","SARAHMEMORY_TRIPOSR_WEIGHTS_SHA256"))
    return {"engine":"TripoSR","status":"missing_runtime_or_weights" if missing else "approval_missing" if not approved else "configured_not_inference_verified","missing":missing,
            "runtime":str(root),"model":str(weights),"requires_operator_install":True}

def _triposr_source_hash(root):
    # Hash installed Python source in the fixed provider tree, not executable
    # code supplied in a request. The operator separately trusts its venv.
    files=[root/"run.py"]+sorted((root/"tsr").rglob("*.py"))
    if not 1<len(files)<=1000:raise ValueError("triposr_source_inventory_invalid")
    h=hashlib.sha256()
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or p.stat().st_size>4*1024*1024:raise ValueError("triposr_untrusted_source")
        h.update(p.relative_to(root).as_posix().encode()+b"\0"+hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()

def _studio_run_triposr(blob, directory):
    import subprocess,sys
    from PIL import Image,ImageOps
    from io import BytesIO
    if _triposr_status()["status"]!="configured_not_inference_verified":raise ValueError("triposr_not_configured")
    root,weights,python=_triposr_paths()
    for p in (root,root/"tsr",weights,weights/"config.yaml",weights/"model.ckpt",python):
        if p.is_symlink() or any(getattr(os.lstat(x),"st_file_attributes",0)&0x400 for x in (p,)):raise ValueError("triposr_untrusted_path")
    for p,key in ((weights/"config.yaml","SARAHMEMORY_TRIPOSR_CONFIG_SHA256"),(weights/"model.ckpt","SARAHMEMORY_TRIPOSR_WEIGHTS_SHA256")):
        with p.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=os.environ[key].lower():raise ValueError("triposr_model_digest_mismatch")
    if _triposr_source_hash(root)!=os.environ["SARAHMEMORY_TRIPOSR_SOURCE_SHA256"].lower():raise ValueError("triposr_source_digest_mismatch")
    with Image.open(BytesIO(blob)) as img:
        img=ImageOps.exif_transpose(img).convert("RGBA");img.thumbnail((1024,1024))
        canvas=Image.new("RGBA",img.size,(128,128,128,255));canvas.alpha_composite(img)
        canvas.convert("RGB").save(directory/"input.png")
    env=os.environ.copy();env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH",None)
    output=directory/"inference"
    args=[str(python),str(root/"run.py"),str(directory/"input.png"),"--pretrained-model-name-or-path",str(weights),
          "--no-remove-bg","--model-save-format","glb","--output-dir",str(output),"--chunk-size","4096","--mc-resolution","256"]
    # Fixed argv, no shell, finite time, logs not exposed as trusted prompts.
    with (directory/"runtime.log").open("wb") as log:
        proc=subprocess.Popen(args,cwd=str(root),env=env,stdout=log,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0) if os.name=="nt" else 0)
        deadline=time.monotonic()+1200
        try:
            while proc.poll() is None:
                if _STUDIO_MESH_CANCEL.wait(.5):raise InterruptedError("mesh_cancelled")
                if time.monotonic()>deadline:raise ValueError("triposr_timeout")
                if log.tell()>8*1024*1024:raise ValueError("triposr_log_budget")
            if proc.returncode:raise ValueError("triposr_inference_failed")
        finally:
            if proc.poll() is None:proc.kill();proc.wait(timeout=10)
    candidate=_avatar_evolution_safe_file(output/"0"/"mesh.glb",directory,128*1024*1024)
    return candidate.read_bytes()

def _studio_mesh_status():
    from SarahMemoryCanvasStudio import STUDIO_MESH_KINDS
    import heapq
    def jobs():
        # Metadata only; enumerate direct jobs with bounded retained rows.
        with os.scandir(_studio_mesh_root()) as entries:
            for e in entries:
                if not e.is_dir(follow_symlinks=False) or not _STUDIO_MESH_ID.fullmatch(e.name):continue
                try:yield _studio_mesh_manifest(e.name)
                except (OSError,ValueError,TypeError):continue
    rows=heapq.nlargest(24,jobs(),key=lambda x:x["created_at"])
    return {"ok":True,"active_job":_STUDIO_MESH_ACTIVE,"procedural_kinds":STUDIO_MESH_KINDS,
            "neural":_triposr_status(),"jobs":sorted(rows,key=lambda x:x["created_at"],reverse=True)[:24],
            "export_root":str(_studio_mesh_root()),"execution_authority":False}

def _studio_mesh_download(jid,artifact):
    from io import BytesIO
    if artifact not in {"model.glb","blueprint.svg","blueprint.json"}:raise ValueError("invalid_mesh_artifact")
    rec=_studio_mesh_manifest(jid)
    if rec.get("status")!="completed":raise ValueError("mesh_not_completed")
    art=(rec.get("artifact") if artifact=="model.glb" else (rec.get("blueprints") or {}).get(artifact)) or {}
    path=_avatar_evolution_safe_file(_studio_mesh_root()/jid/artifact,_studio_mesh_root(),128*1024*1024)
    if artifact=="model.glb" and rec.get("asset_library",{}).get("status") in ("saved","reused"):
        try:
            candidate=_studio_mesh_library_path(art.get("sha256"))
            if candidate.is_file() and not candidate.is_symlink() and candidate.stat().st_size==art.get("size_bytes"):
                with candidate.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
                if actual==art["sha256"]:path=candidate
        except (ValueError,OSError,AttributeError):pass # original verified job artifact stays authoritative
    raw=path.read_bytes()
    if len(raw)!=art.get("size_bytes") or hashlib.sha256(raw).hexdigest()!=art.get("sha256"):
        raise ValueError("mesh_artifact_integrity_failed")
    reply=_send_file_compat(BytesIO(raw),as_attachment=True,download_name=jid+"."+artifact.rsplit(".",1)[1],mimetype={"model.glb":"model/gltf-binary","blueprint.svg":"image/svg+xml","blueprint.json":"application/json"}[artifact])
    reply.headers["Cache-Control"]="no-store";return reply

def _studio_mesh_operation(payload):
    global _STUDIO_MESH_ACTIVE
    if not isinstance(payload,dict):raise ValueError("invalid_mesh_request")
    if payload.get("mesh_action")=="cancel":
        with _STUDIO_MESH_LOCK:
            if set(payload)!={"mesh_action","job_id"} or not _STUDIO_MESH_ACTIVE or payload.get("job_id")!=_STUDIO_MESH_ACTIVE:raise ValueError("invalid_mesh_cancellation")
            _STUDIO_MESH_CANCEL.set()
        return {"ok":True,"status":"cancel_requested"}
    from SarahMemoryCanvasStudio import STUDIO_MESH_KINDS,build_studio_mesh,verify_studio_glb,studio_mesh_blueprint
    if payload.get("mesh_action")!="start" or payload.get("consent") is not True:raise ValueError("explicit_mesh_approval_required")
    mode=payload.get("mode")
    blob=None;source=None
    if mode=="procedural":
        if set(payload)!={"mesh_action","consent","mode","kind"} or payload.get("kind") not in STUDIO_MESH_KINDS:raise ValueError("unsupported_mesh_kind")
    elif mode=="neural":
        if set(payload)!={"mesh_action","consent","mode","source_image"}:raise ValueError("exact_mesh_image_required")
        if _triposr_status()["status"]!="configured_not_inference_verified":return {"ok":False,"error":"triposr_not_configured","diagnostics":_triposr_status()}
        prior,art,_,blob=_image_reference_bytes(payload["source_image"])
        source={"job_id":prior["job_id"],"filename":art["filename"],"sha256":art["sha256"]}
    else:raise ValueError("invalid_mesh_mode")
    with _STUDIO_MESH_LOCK:
        if _STUDIO_MESH_ACTIVE or not _IMAGE_JOB_SLOT.acquire(blocking=False):return {"ok":False,"error":"local_graphics_busy"}
        jid="mesh_"+uuid.uuid4().hex
        try:
            from SarahMemoryLedger import record_governance_receipt
            approval=record_governance_receipt("media","STUDIO_MESH_REQUEST",subject_id=jid,task_id=jid,lane="local",verdict="OBSERVED",
                risk="medium",retention_class="diagnostic",payload={"mode":mode,"kind":payload.get("kind"),"source":source,"execution_authority":False},
                summary="Operator requested an original virtual mesh candidate.")
            if not approval.get("ok"):raise ValueError("mesh_audit_unavailable")
            directory=_studio_mesh_root()/jid;directory.mkdir(exist_ok=False)
            record={"schema":"SarahMemory.studio.mesh.v1","job_id":jid,"status":"running","created_at":_iso(),"mode":mode,
                    "kind":payload.get("kind"),"source":source,"request_receipt":approval.get("receipt_id"),"execution_authority":False}
            manifest=directory/"manifest.json";_write_json(str(manifest),record)
            _STUDIO_MESH_ACTIVE=jid;_STUDIO_MESH_CANCEL.clear()
            def worker():
                global _STUDIO_MESH_ACTIVE
                with _theme_scope('3D meshes'):
                    from SarahMemoryCognitiveCompass import cognitive_workload_foreground
                    foreground=False
                    try:
                        cognitive_workload_foreground(True);foreground=True
                        raw=build_studio_mesh(payload["kind"]) if mode=="procedural" else _studio_run_triposr(blob,directory)
                        if _STUDIO_MESH_CANCEL.is_set():raise InterruptedError()
                        stats=verify_studio_glb(raw)
                        path=directory/"model.glb"
                        _write_bytes(str(path),raw)
                        with path.open("rb") as f:verified_hash=hashlib.file_digest(f,"sha256").hexdigest()
                        if path.stat().st_size!=len(raw) or verified_hash!=hashlib.sha256(raw).hexdigest():raise ValueError("mesh_write_mismatch")
                        if mode=="procedural":
                            blueprints={}
                            for name,content in studio_mesh_blueprint(raw).items():
                                target=directory/name;_write_bytes(str(target),content)
                                if target.read_bytes()!=content:raise ValueError("blueprint_write_mismatch")
                                blueprints[name]={"filename":name,"sha256":hashlib.sha256(content).hexdigest(),"size_bytes":len(content)}
                            record["blueprints"]=blueprints
                        receipt=record_governance_receipt("media","STUDIO_MESH_CANDIDATE",subject_id=jid,task_id=jid,lane="local",verdict="OBSERVED",
                            risk="low",retention_class="diagnostic",payload={"sha256":verified_hash,"mode":mode,"metrics":stats,"execution_authority":False},
                            summary="Structurally checked virtual mesh; semantic match and World placement not verified.")
                        if not receipt.get("ok"):raise ValueError("mesh_audit_unavailable")
                        record.update(status="completed",metrics=stats,artifact={"filename":"model.glb","size_bytes":len(raw),"sha256":verified_hash},result_receipt=receipt.get("receipt_id"))
                        # Retain only verified meshes from consented jobs. Library failure
                        # must not discard the original verified Creative Studios export.
                        try:
                            disposition=_studio_mesh_retain(raw,verified_hash)
                            record["asset_library"]={"status":disposition,"sha256":verified_hash,"relative_path":"SarahMemory/generated3d/"+verified_hash[:2]+"/"+verified_hash+".glb"}
                        except (ValueError,OSError) as e:
                            record["asset_library"]={"status":"unavailable","error":str(e)[:100] if isinstance(e,ValueError) else type(e).__name__}

                    except InterruptedError:record.update(status="cancelled")
                    except Exception as e:record.update(status="error",error=str(e)[:150] if isinstance(e,ValueError) else type(e).__name__)
                    finally:
                        try:
                            if record["status"]!="completed":
                                for name in ("model.glb","blueprint.svg","blueprint.json"):(directory/name).unlink(missing_ok=True)
                            record["updated_at"]=_iso();_write_json(str(manifest),record)
                        finally:
                            try:
                                if foreground:cognitive_workload_foreground(False)
                            finally:
                                _IMAGE_JOB_SLOT.release()
                                with _STUDIO_MESH_LOCK:_STUDIO_MESH_ACTIVE=None
            threading.Thread(target=worker,daemon=True,name="SarahMemoryStudioMesh").start()
        except Exception:
            _STUDIO_MESH_ACTIVE=None;_IMAGE_JOB_SLOT.release();raise
    return {"ok":True,"job_id":jid,"status":"running","execution_authority":False}
