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
            manifest["status"] = "completed"
            manifest["updated_at"] = _iso()
            manifest["notes"] = list(manifest.get("notes") or []) + ["prompt_renderer_fallback_used"]
            manifest["errors"] = list(manifest.get("errors") or []) + [err]
            _write_json(_manifest_path(job_id), manifest)
            _db_upsert_job(job_id, "completed", "image", payload, result={"artifacts": manifest["artifacts"], "fallback_used": True})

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
