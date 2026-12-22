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
import hashlib
import json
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
    return request.get_json(silent=True) or {}

def _ok(**kw) -> Tuple[Any, int]:
    return jsonify({"ok": True, **kw}), 200

def _err(msg: str, code: int = 400, **kw) -> Tuple[Any, int]:
    return jsonify({"ok": False, "error": msg, **kw}), code

def _body_bytes() -> bytes:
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
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)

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
    return base64.b64decode((s or "").encode("ascii"), validate=False)

def _verify_auth(body: bytes) -> bool:
    """Authentication model (fail-soft for dev)

    Accept either:
      - X-Sarah-Signature verified by injected _SIGN_OK(body, sig)
      - API key verified by injected _API_KEY_AUTH_OK()

    If nothing injected, allow (dev mode).
    """
    sig = (request.headers.get("X-Sarah-Signature") or "").strip()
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
    with open(path, "wb") as f:
        f.write(blob)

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
            sha = _sha256_hex(f.read())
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
  let revision = null, hls = null, closed = false;
  const notify = (status,detail="") => { if (revision !== null) parent.postMessage({type:"sarah-hls-status",revision,status,detail},ownerOrigin); };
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
  video.addEventListener("pause",()=>{rhythmStop();notify("paused");});
  video.addEventListener("ended",()=>{rhythmStop();notify("paused");});
  video.addEventListener("error",()=>{rhythmStop();if(!closed) notify("playback_error");});
  const resumeRhythm=()=>{if(rhythmEnabled){if(rhythmContext?.state!=="running")rhythmContext?.resume().catch(()=>{});rhythmStart();}};
  video.addEventListener("volumechange",resumeRhythm);
  video.addEventListener("pointerdown",resumeRhythm);
  video.addEventListener("keydown",resumeRhythm);
  video.addEventListener("waiting",()=>{rhythmStop();notify("paused");});
  addEventListener("visibilitychange",()=>{if(document.hidden)rhythmStop();else rhythmStart();});
  addEventListener("pagehide",shutdown,{once:true});
  addEventListener("message",event=>{
    if(event.source!==parent || event.origin!==ownerOrigin || closed) return;
    const msg=event.data;
    if(revision!==null){if(msg?.type==="sarah-hls-rhythm-control"&&msg.revision===revision&&typeof msg.enabled==="boolean"){rhythmEnabled=msg.enabled;if(rhythmEnabled)rhythmStart();else rhythmStop();}return;}
    if(!msg || msg.type!=="sarah-hls-play" || !Number.isSafeInteger(msg.revision) || !valid(msg.url)) return;
    revision=msg.revision;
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
        hls.on(Hls.Events.ERROR,(_event,data)=>{if(!closed&&data.fatal){notify("playback_error",String(data.details||data.type||"unknown").slice(0,80));shutdown();}});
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
            if request.headers.get('Origin','').rstrip('/') != request.host_url.rstrip('/') or not request.is_json or not 1 <= (request.content_length or 0) <= 512:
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
        playback={"vlc": _probe_local_vlc(), "vlc_decoder_session": True, "related_video_search": True, "caption_study_preview": True, "caption_study_detached": True, "user_instruction_review": True, "media_evidence_archive_registered": True, "media_evidence_verified_scope": "exact_arithmetic_only", "media_evidence_requires_consent": True, "media_knowledge_lifecycle_registered": True, "media_knowledge_scope": "exact_arithmetic_application_only", "media_world_experiment_scope": "isolated_scene_experiment_only", "caption_study_training": False, "media_rhythm_registered": True, "media_rhythm_scope": "presentation_only", "execution_authority": False},
    )


# ---------------------------------------------------------------------------
# WebUI Convenience Endpoints (v9.0.0)
# These match the frontend contract used by CreativeToolsPanel.tsx:
#   POST /api/creative/image | /api/creative/music | /api/creative/video
# They are thin wrappers over the job system, returning a direct downloadable URL.
# ---------------------------------------------------------------------------

def run_creative_image_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run the bounded Creative Studios image path for API and Chat UI callers."""
    payload = dict(payload or {})
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "missing_prompt", "status": "error"}

    job_id = _sanitize_job_id(payload.get("job_id") or _safe_id("imgjob"))
    jd = _job_dir(job_id)

    width = int(payload.get("width") or 1024)
    height = int(payload.get("height") or 1024)
    style = (payload.get("style") or "default")
    quality = (payload.get("quality") or "standard")

    fmt = (payload.get("format") or "png").strip().lower()
    if fmt not in ("png", "jpg", "jpeg", "webp"):
        fmt = "png"
    filename = _sanitize_filename(payload.get("filename") or f"image.{fmt}", f"image.{fmt}")
    out_path = os.path.join(jd, filename)

    _ensure_tables()
    _db_upsert_job(job_id, "running", "image", payload)

    manifest = _read_json(_manifest_path(job_id)) or {
        "job_id": job_id,
        "kind": "image",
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
    manifest["status"] = "running"
    manifest["updated_at"] = _iso()
    manifest["request"] = payload

    if _job_cancel_requested(job_id):
        return _cancelled_result(job_id, "image", payload, manifest)

    try:
        import SarahMemoryCanvasStudio as CS  # type: ignore
        studio_cls = getattr(CS, "CanvasStudio", None)
        if studio_cls is None:
            raise RuntimeError("CanvasStudio_class_missing")
        studio = studio_cls()

        canvas = studio.generate_from_prompt(
            prompt,
            width=width,
            height=height,
            style=style,
            quality=quality,
        )
        if canvas is None:
            raise RuntimeError("canvas_generation_returned_none")

        ok = studio.export_canvas(canvas, out_path, format=fmt.upper(), quality=int(payload.get("image_quality") or 90), flatten=True)
        if not ok:
            raise RuntimeError("canvas_export_failed")

        if _job_cancel_requested(job_id):
            return _cancelled_result(job_id, "image", payload, manifest)

        # Normalize out_path if export_canvas appends extension
        if not os.path.isfile(out_path):
            guess = f"{out_path}.{fmt}"
            if os.path.isfile(guess):
                out_path = guess

        art = _artifact_to_dict(_artifact_from_path("image", out_path, _mime_from_ext(out_path)))
        manifest["artifacts"] = [art]
        manifest["status"] = "completed"
        manifest["updated_at"] = _iso()
        _write_json(_manifest_path(job_id), manifest)

        _db_upsert_job(job_id, "completed", "image", payload, result={"artifacts": manifest["artifacts"]})

        url = f"/api/media/job/download?job_id={job_id}&filename={os.path.basename(out_path)}"
        return {
            "ok": True,
            "success": True,
            "status": "completed",
            "job_id": job_id,
            "url": url,
            "preview": url,
            "artifact": art,
            "manifest": manifest,
        }

    except Exception as e:
        err = str(e)
        try:
            if _job_cancel_requested(job_id):
                return _cancelled_result(job_id, "image", payload, manifest)

            from PIL import Image, ImageDraw, ImageFont  # type: ignore

            seed = hashlib.sha256(prompt.encode("utf-8", "ignore")).digest()
            width = max(512, min(width, 1536))
            height = max(512, min(height, 1536))
            bg = (24 + seed[0] % 70, 28 + seed[1] % 70, 42 + seed[2] % 80)
            accent = (125 + seed[3] % 90, 120 + seed[4] % 100, 165 + seed[5] % 70)
            image = Image.new("RGB", (width, height), bg)
            draw = ImageDraw.Draw(image)
            for y in range(0, height, 10):
                blend = y / max(1, height - 1)
                color = tuple(int(bg[i] * (1 - blend) + accent[i] * blend) for i in range(3))
                draw.rectangle((0, y, width, min(height, y + 10)), fill=color)
            for idx in range(20):
                x = int(seed[idx % len(seed)] / 255 * width)
                y = int(seed[(idx + 9) % len(seed)] / 255 * height)
                r = 20 + seed[(idx + 15) % len(seed)] % 95
                draw.ellipse((x - r, y - r, x + r, y + r), outline=(230, 236, 255), width=2)
            try:
                font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", max(30, width // 24))
                font_body = ImageFont.truetype("DejaVuSans.ttf", max(20, width // 42))
            except Exception:
                font_title = ImageFont.load_default()
                font_body = ImageFont.load_default()
            margin = max(34, width // 18)
            draw.rounded_rectangle((margin, margin, width - margin, height - margin), radius=24, fill=(10, 12, 20), outline=(238, 242, 255), width=2)
            draw.text((margin + 28, margin + 28), "Creative Studios", font=font_title, fill=(247, 249, 255))
            words = prompt.split()
            lines: List[str] = []
            line = ""
            max_chars = max(24, width // 24)
            for word in words:
                candidate = f"{line} {word}".strip()
                if len(candidate) > max_chars and line:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            if line:
                lines.append(line)
            y = margin + 104
            for line in lines[:12]:
                draw.text((margin + 32, y), line, font=font_body, fill=(232, 237, 246))
                y += max(26, height // 32)
            draw.text((margin + 32, height - margin - 56), "Local prompt-render fallback. CanvasStudio engine reported: " + err[:80], font=font_body, fill=(190, 200, 220))
            image.save(out_path, "PNG")

            if _job_cancel_requested(job_id):
                return _cancelled_result(job_id, "image", payload, manifest)

            art = _artifact_to_dict(_artifact_from_path("image", out_path, _mime_from_ext(out_path)))
            manifest["artifacts"] = [art]
            manifest["status"] = "error"
            manifest["updated_at"] = _iso()
            manifest["artifact_type"] = "placeholder_preview"
            manifest["notes"] = list(manifest.get("notes") or []) + ["prompt_renderer_fallback_used", "not_generated_art"]
            manifest["errors"] = list(manifest.get("errors") or []) + [err]
            _write_json(_manifest_path(job_id), manifest)
            _db_upsert_job(job_id, "error", "image", payload, result={"artifacts": manifest["artifacts"], "fallback_used": True, "artifact_type": "placeholder_preview"})

            url = f"/api/media/job/download?job_id={job_id}&filename={os.path.basename(out_path)}"
            return {
                "ok": False,
                "success": False,
                "status": "error",
                "error": "image_generation_failed_placeholder_only",
                "artifact_type": "placeholder_preview",
                "placeholder_preview": True,
                "job_id": job_id,
                "preview": url,
                "artifact": art,
                "manifest": manifest,
                "fallback_used": True,
                "primary_error": err,
            }
        except Exception as fallback_exc:
            manifest["status"] = "error"
            manifest["updated_at"] = _iso()
            manifest["errors"] = list(manifest.get("errors") or []) + [err, f"prompt_renderer_fallback_failed:{fallback_exc}"]
            _write_json(_manifest_path(job_id), manifest)
            _db_upsert_job(job_id, "error", "image", payload, result={"error": err, "fallback_error": str(fallback_exc)})
            return {
                "ok": False,
                "success": False,
                "status": "error",
                "error": "image_generation_failed",
                "detail": err,
                "fallback_detail": str(fallback_exc),
                "job_id": job_id,
                "manifest": manifest,
            }


@bp.post("/api/creative/image")
def creative_image():
    body = _body_bytes()
    if not _verify_auth(body):
        return _err("unauthorized", 401)

    result = run_creative_image_job(_j())
    if not result.get("ok"):
        code = 400 if result.get("error") == "missing_prompt" else 500
        return _err(str(result.get("error") or "image_generation_failed"), code, **{k: v for k, v in result.items() if k not in {"ok", "success", "error"}})
    return _ok(**{k: v for k, v in result.items() if k not in {"ok", "success"}})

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
    jd = _job_dir(job_id)
    mp = _manifest_path(job_id)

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
            if inline_b64:
                blob = _b64d(inline_b64)
                if len(blob) > MAX_INLINE_B64_BYTES:
                    raise ValueError("inline_b64_too_large")
                _write_bytes(out_path, blob)
            else:
                prompt = (payload.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("missing_prompt_or_inline_b64")

                try:
                    import SarahMemoryCanvasStudio as CS  # type: ignore

                    studio_cls = getattr(CS, "CanvasStudio", None)
                    if studio_cls is None:
                        raise RuntimeError("CanvasStudio_class_missing")
                    studio = studio_cls()

                    gen = getattr(studio, "generate_from_prompt", None)
                    exp = getattr(studio, "export_canvas", None)
                    if not callable(gen) or not callable(exp):
                        raise RuntimeError("CanvasStudio_missing_entrypoints")

                    canvas = gen(
                        prompt,
                        width=int((payload.get("width") or 1024)),
                        height=int((payload.get("height") or 1024)),
                        style=(payload.get("style") or "default"),
                        quality=(payload.get("quality") or "standard"),
                    )

                    if canvas is None:
                        raise RuntimeError("canvas_generation_returned_none")

                    ok = exp(canvas, out_path, format=fmt.upper(), quality=int(payload.get("image_quality") or 90), flatten=True)
                    if not ok:
                        raise RuntimeError("canvas_export_failed")

                    if _job_cancel_requested(job_id):
                        result = _cancelled_result(job_id, kind, payload, manifest)
                        return _ok(result={k: v for k, v in result.items() if k != "ok"}, status="cancelled", job_id=job_id, execution_authority=False)

                    if not os.path.isfile(out_path):
                        guess = f"{out_path}.{fmt}"
                        if os.path.isfile(guess):
                            out_path = guess
                        else:
                            newest = None
                            newest_ts = 0.0
                            for fn in os.listdir(jd):
                                fp = os.path.join(jd, fn)
                                if os.path.isfile(fp):
                                    ts = os.path.getmtime(fp)
                                    if ts >= newest_ts:
                                        newest_ts = ts
                                        newest = fp
                            if newest:
                                out_path = newest

                except Exception as e:
                    raise RuntimeError(f"canvas_render_failed:{e}")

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
                        proj = create_project(f"Job {job_id}", resolution=(int(res[0]), int(res[1])), fps=fps)

                        add_clip = getattr(proj, "add_clip", None)
                        if callable(add_clip):
                            t = 0.0
                            for p in inputs:
                                if isinstance(p, str) and os.path.isfile(p):
                                    add_clip(p, start_time=t)
                                    t += float(v.get("clip_spacing") or 0.0)

                        if audio_b64 and os.path.isfile(aud_path):
                            add_audio = getattr(proj, "add_audio_track", None)
                            if callable(add_audio):
                                add_audio(aud_path, volume=float(v.get("audio_volume") or 0.8))

                        export_project(proj, out_path, quality=(v.get("quality") or "high"), resolution=(v.get("export_resolution") or "1080p"))

                        if not os.path.isfile(out_path):
                            guess = f"{out_path}.{fmt}"
                            if os.path.isfile(guess):
                                out_path = guess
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
    path = os.path.join(_job_dir(job_id), filename)
    if not os.path.isfile(path):
        return _err("file_not_found", 404, path=path)

    return _send_file_compat(path, as_attachment=True, download_name=filename, mimetype=_mime_from_ext(filename))

@bp.get("/api/media/job/manifest")
def media_job_manifest():
    job_id = _sanitize_job_id(request.args.get("job_id") or "")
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
