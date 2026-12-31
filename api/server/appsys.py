"""--==The SarahMemory Project==--
File: api/server/appsys.py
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

System endpoints module for SarahMemory (v9.0.0)
==============================================================================================
Purpose: System endpoints for local-only features (Files / OS utilities)
Notes:
- MUST NOT expose PythonAnywhere server filesystem on ai.sarahmemory.com
- Local browsing is enabled ONLY for localhost requests by default
- app.py mounts this via appsys.init_app(app)

v9.0.0 hardening:
- Path traversal protection (canonicalize + enforce under BASE_DIR)
- /api/files/upload (multipart + base64 JSON fallback) -> BASE_DIR/downloads
- Trash workflow (BASE_DIR/dumpster/items + index.json)
- Append-only activity log (DATA_DIR/logs/api_events.log)
- Browser proxy fetch endpoints (Reader Mode) + native open hooks
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "api_bridge"
# CATEGORY = "system_local_operations"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "api_server"
# API_DOMAIN = "system"
# HARDWARE_DOMAIN = ""
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "system_api"
# FAMILY = "system_ops"
# GOVERNANCE_LEVEL = "restricted"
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
# NOTES = "System/local-operations API bridge for files, local OS utilities, guarded ingestion, browser reader-mode helpers, and cloud-safe local-only controls."
# --- SARAHMETA END ---

import base64
import hashlib
import json
import logging
import os
import platform
import shutil
import time
import uuid
import smtplib
import imaplib
from email import message_from_bytes
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import ipaddress
import re as _re
import html as _html
from urllib.parse import urlparse, urljoin

try:
    import requests  # type: ignore
except Exception:
    requests = None  # type: ignore
try:
    from bs4 import BeautifulSoup  # type: ignore
except Exception:
    BeautifulSoup = None  # type: ignore
try:
    import bleach  # type: ignore
except Exception:
    bleach = None  # type: ignore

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


bp = Blueprint("appsys_v800", __name__)
logger = logging.getLogger(__name__)

# In-memory download tokens (simple + effective for local mode)
# token -> (abs_path, expires_ts)
_DOWNLOAD_TOKENS: Dict[str, Tuple[str, float]] = {}

# ---------------------------------------------------------------------
# Paths (prefer SarahMemoryGlobals)
# ---------------------------------------------------------------------

def _get_base_dir() -> Path:
    """Return SarahMemoryGlobals.BASE_DIR if available; otherwise resolve from api/server."""
    try:
        import SarahMemoryGlobals as config  # type: ignore
        base = getattr(config, "BASE_DIR", None)
        if base:
            return Path(str(base)).expanduser().resolve()
    except Exception:
        pass
    try:
        here = Path(__file__).resolve()
        for parent in here.parents:
            if (parent / "core" / "SarahMemoryGlobals.py").exists() or (parent / "SarahMemoryGlobals.py").exists():
                return parent.resolve()
    except Exception:
        pass
    return Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else Path.cwd().resolve()


def _get_data_dir() -> Path:
    """Return SarahMemoryGlobals.DATA_DIR if available; else BASE_DIR/data."""
    try:
        import SarahMemoryGlobals as config  # type: ignore
        dd = getattr(config, "DATA_DIR", None)
        if dd:
            return Path(str(dd)).expanduser().resolve()
    except Exception:
        pass
    return (_get_base_dir() / "data").resolve()


def _downloads_dir() -> Path:
    try:
        import SarahMemoryGlobals as config  # type: ignore
        d = getattr(config, "DOWNLOADS_DIR", None)
        if d:
            return Path(str(d)).expanduser().resolve()
    except Exception:
        pass
    return (_get_base_dir() / "downloads").resolve()

def _get_settings_dir() -> Path:
    """Return SarahMemoryGlobals.SETTINGS_DIR if available; else DATA_DIR/settings."""
    try:
        import SarahMemoryGlobals as config  # type: ignore
        sd = getattr(config, "SETTINGS_DIR", None)
        if sd:
            return Path(str(sd)).expanduser().resolve()
    except Exception:
        pass
    return (_get_data_dir() / "settings").resolve()




def _dumpster_dir() -> Path:
    return (_get_base_dir() / "dumpster").resolve()


def _dumpster_items_dir() -> Path:
    return (_dumpster_dir() / "items").resolve()


def _dumpster_index_path() -> Path:
    return (_dumpster_dir() / "index.json").resolve()


def _ensure_core_dirs() -> None:
    try:
        _downloads_dir().mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    try:
        _dumpster_items_dir().mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    try:
        (_get_data_dir() / "logs").mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


# ---------------------------------------------------------------------
# Local-only gate
# ---------------------------------------------------------------------

def _is_local_request() -> bool:
    """True if request appears to originate from localhost."""
    try:
        ra = (request.remote_addr or "").strip()
        if ra in ("127.0.0.1", "::1"):
            return True
    except Exception:
        pass
    return False


def _files_enabled() -> bool:
    """Enable file ops when localhost OR explicit override."""
    if _is_local_request():
        return True
    return os.environ.get("SARAHMEMORY_ALLOW_SERVER_FILES", "0").strip().lower() in ("1", "true", "yes", "on")


def _user_confirmed_file_action(data: Optional[Dict[str, Any]] = None) -> bool:
    data = data if isinstance(data, dict) else {}
    for key in ("confirm", "confirmed", "user_confirmed", "user_authorized", "approved", "explicit_user_approval"):
        value = data.get(key)
        if value is True:
            return True
        if isinstance(value, str) and value.strip().lower() in ("1", "true", "yes", "on", "approved", "confirm", "confirmed", "user_approved"):
            return True
    return str(data.get("confirm_phrase") or "").strip().upper() in {"DELETE PERMANENTLY", "EMPTY TRASH", "I APPROVE", "USER APPROVED"}


def _operator_authorize_filesystem(
    operation: str,
    paths: list[str],
    data: Optional[Dict[str, Any]] = None,
    *,
    risk_level: str = "TIER_2_BOUNDED_LOCAL_OPERATION",
    rollback_plan: str = "Use the operation-specific reversible path when available; otherwise stop and report verification failure.",
    reason: str = "User-requested filesystem/domain mutation through appsys.",
    force_explicit_confirmation: bool = False,
    upload_parts=None,
) -> Dict[str, Any]:
    """Authorize a domain-owned filesystem mutation through OperatorCore."""
    payload = data if isinstance(data, dict) else {}
    explicit = _user_confirmed_file_action(payload)
    # A direct localhost call to a concrete mutation endpoint is the user's active
    # operation request; destructive/irreversible calls still require an explicit flag.
    consented = explicit if force_explicit_confirmation else bool(explicit or _is_local_request())
    try:
        import SarahMemoryOperatorCore as _OperatorCore  # type: ignore
        fn = getattr(_OperatorCore, "authorize_external_domain_action", None)
        if not callable(fn):
            raise RuntimeError("OperatorCore authorization surface unavailable")
        clean_paths = [str(x) for x in paths if str(x).strip()]
        proposed = {
            "action_type": "filesystem_write",
            "capability_name": "filesystem",
            "target": clean_paths[0] if clean_paths else "filesystem",
            "target_ref": clean_paths[0] if clean_paths else "filesystem",
            "paths": clean_paths,
            "mode": str(operation),
            "required_permissions": ["FilesystemWrite"],
            "risk_level": str(risk_level),
            "reason": str(reason),
            "rollback_plan": str(rollback_plan),
            "tests": ["path_scope_validation", "post_mutation_state_verification"],
            "dry_run": False,
            "touches_filesystem": True,
            "apply": True,
        }
        if upload_parts is not None and operation in ("upload","ingest_learning"):
            import SarahMemoryGlobals as settings
            downloads=Path(settings.DOWNLOADS_DIR)
            target=downloads/("ingest" if operation=="ingest_learning" else ".")
            if (downloads.is_symlink() or target.is_symlink() or target.resolve()==_get_base_dir()
                    or not target.resolve().is_relative_to(_get_base_dir()) or clean_paths!=[str(target.resolve())]):
                raise PermissionError("Invalid upload directory")
            parts=[]
            for part in upload_parts:
                part.stream.seek(0)
                digest=hashlib.sha256()
                for block in iter(lambda:part.stream.read(1024*1024),b""):
                    digest.update(block)
                parts.append({"size":part.stream.tell(),"sha256":digest.hexdigest()})
                part.stream.seek(0)
            proposed["expected_witness"]={"parts":parts}
        return fn(
            f"Filesystem operation {operation}: {', '.join(clean_paths)[:1200]}",
            origin="api.server.appsys",
            proposed_action=proposed,
            meta={"api_domain": "system_files", "operation": str(operation)},
            user_consented=consented,
        )
    except Exception as exc:
        return {"ok": False, "allow": False, "decision": "DEFER", "domain_execution_authorized": False, "reason": f"operatorcore_unavailable:{exc}", "execution_authority": False}


def _operator_record_filesystem_result(auth: Dict[str, Any], result: Dict[str, Any], *, verified: bool) -> Dict[str, Any]:
    try:
        import SarahMemoryOperatorCore as _OperatorCore  # type: ignore
        fn = getattr(_OperatorCore, "record_external_domain_action_result", None)
        if callable(fn):
            return fn(auth, result, verified=bool(verified), origin="api.server.appsys")
    except Exception:
        pass
    return {"ok": False, "verified": False, "execution_authority": False}


def _operator_block_response(auth: Dict[str, Any], operation: str):
    return _err(
        f"{operation} blocked by OperatorCore governance/security/assurance gates",
        409,
        detail=str(auth.get("reason") or "governance_block"),
        decision=str(auth.get("decision") or "DEFER"),
        operator=auth,
    )


def _local_ingest_enabled(*, require_local_only_mode: bool = False) -> bool:
    """Enable local ingestion endpoints under governance.

    Governance contract:
      - MUST be a localhost request
      - MUST have SarahMemoryGlobals.NEOSKYMATRIX=True (master kill switch)

    Optional stricter requirement (for high-risk ops like manual file ingestion):
      - require_local_only_mode=True -> requires SarahMemoryGlobals.LOCAL_ONLY_MODE=True
    """
    if not _is_local_request():
        return False
    try:
        import SarahMemoryGlobals as _G  # type: ignore
        if not bool(getattr(_G, "NEOSKYMATRIX", False)):
            return False
        if require_local_only_mode and (not bool(getattr(_G, "LOCAL_ONLY_MODE", False))):
            return False
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------

def _ok(**payload):
    out = {"ok": True}
    out.update(payload)
    resp = jsonify(out)
    # CORS-friendly defaults (safe; app.py may also set these)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return resp, 200


def _err(msg: str, code: int = 400, **payload):
    out = {"ok": False, "error": msg}
    out.update(payload)
    resp = jsonify(out)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return resp, code


# ---------------------------------------------------------------------
# Activity log helper
# ---------------------------------------------------------------------

def log_file_event(action: str, path: str, user: str = "system", details: Optional[dict] = None) -> None:
    """Append-only event log for file operations."""
    try:
        log_dir = _get_data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "api_events.log"

        event = {
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "action": action,
            "path": path,
            "user": user,
            "details": details or {},
        }
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning(f"Failed to log event: {e}")


# ---------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------

def _sanitize_filename(name: str) -> str:
    name = (name or "").replace("\\", "/").split("/")[-1]
    name = name.strip().replace("..", "_")
    if not name:
        return "file.bin"
    name = "".join(ch for ch in name if ch.isprintable())
    return name[:255]




# Sensitive directories/files that must NEVER be reachable via API file operations
# (prevents policy/mod tampering and server-side leakage).
_PROTECTED_REL_PREFIXES = (
    "data/mods",          # includes ./data/mods/v800 policies
    "data/memory",        # memory datasets/logs
    "data/vault",         # any future secure vault
)
_PROTECTED_REL_FILES = (
    ".env",
    "SarahMemoryGlobals.py",
)

def _is_protected_path(candidate: Path, base: Path) -> bool:
    """Return True if candidate is within a protected subtree or is a protected file."""
    try:
        rel = candidate.relative_to(base)
    except Exception:
        return True
    rel_norm = str(rel).replace("\\", "/").lstrip("/").lower()
    if rel_norm in (f.lower() for f in _PROTECTED_REL_FILES):
        return True
    for pref in _PROTECTED_REL_PREFIXES:
        pref_norm = str(pref).replace("\\", "/").lstrip("/").lower().rstrip("/")
        if rel_norm == pref_norm or rel_norm.startswith(pref_norm + "/"):
            return True
    return False

def _norm_path(p: str) -> str:
    """Normalize and validate path (prevent traversal). Returns ABS path under BASE_DIR or empty."""
    p = (p or "").strip()
    if not p:
        return ""

    base = _get_base_dir()

    try:
        candidate = (base / p).resolve() if not Path(p).is_absolute() else Path(p).expanduser().resolve()
        try:
            candidate.relative_to(base)
            # Block protected areas (policies/mods/memory) from API access by default.
            if _is_protected_path(candidate, base):
                if _is_local_request() and os.environ.get("SARAHMEMORY_ALLOW_PROTECTED_PATHS", "0").strip().lower() in ("1", "true", "yes", "on"):
                    return str(candidate)
                logger.warning(f"Protected path blocked: {p}")
                return ""
            return str(candidate)
        except ValueError:
            logger.warning(f"Path traversal attempt blocked: {p}")
            return ""
    except Exception as e:
        logger.error(f"Path normalization error: {e}")
        return ""


def _safe_stat(path: str) -> Dict[str, Any]:
    try:
        st = os.stat(path)
        return {"size": int(st.st_size), "mtime": float(st.st_mtime)}
    except Exception:
        return {"size": 0, "mtime": 0}


def _list_dir(abs_path: str) -> Tuple[bool, Any]:
    try:
        p = Path(abs_path)
        if not p.exists():
            return False, f"Path not found: {abs_path}"
        if not p.is_dir():
            return False, f"Not a directory: {abs_path}"

        items = []
        for child in p.iterdir():
            st = _safe_stat(str(child))
            items.append({
                "name": child.name,
                "path": str(child.relative_to(_get_base_dir())),
                "type": "folder" if child.is_dir() else "file",
                "size": 0 if child.is_dir() else int(st.get("size", 0) or 0),
                "modified": float(st.get("mtime", 0) or 0),
            })

        items.sort(key=lambda x: (0 if x["type"] == "folder" else 1, (x["name"] or "").lower()))
        return True, items
    except Exception as e:
        return False, str(e)


def _virtual_drives() -> list:
    base = _get_base_dir()
    return [
        {"name": "SarahMemory Root", "path": ".", "kind": "drive"},
        {"name": "Downloads", "path": "downloads", "kind": "folder"},
        {"name": "Dumpster", "path": "dumpster", "kind": "folder"},
        {"name": "Data", "path": "data", "kind": "folder"},
    ]


def _unique_path_in_dir(dir_path: Path, filename: str) -> Path:
    filename = _sanitize_filename(filename)
    dst = dir_path / filename
    if not dst.exists():
        return dst
    stem = dst.stem
    suffix = dst.suffix
    for i in range(1, 10_000):
        cand = dir_path / f"{stem} ({i}){suffix}"
        if not cand.exists():
            return cand
    return dir_path / f"{stem} ({uuid.uuid4().hex}){suffix}"


def _load_dumpster_index() -> Dict[str, Any]:
    p = _dumpster_index_path()
    try:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8") or "{}")
    except Exception:
        pass
    return {}


def _save_dumpster_index(idx: Dict[str, Any]) -> None:
    p = _dumpster_index_path()
    try:
        _dumpster_dir().mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        logger.warning(f"Failed to save dumpster index: {e}")


# ---------------------------------------------------------------------
# Routes: Files
# ---------------------------------------------------------------------

@bp.get("/api/files/capabilities")
def files_capabilities():
    enabled = _files_enabled()
    os_name = platform.system().lower()
    provider = "local_agent" if enabled else "browser_sandbox"

    caps = {
        "provider": provider,
        "os": os_name,
        "canBrowse": bool(enabled),
        "canListDrives": bool(enabled),
        "canMkdir": bool(enabled),
        "canRename": bool(enabled),
        "canDelete": bool(enabled),
        "canMove": bool(enabled),
        "canCopy": bool(enabled),
        "canDownload": bool(enabled),
        "canTrash": bool(enabled),
        "canUpload": bool(enabled),
        "canUnmount": False,
        "canFormat": False,
    }

    note = ""
    if not enabled:
        note = "File browsing disabled (cloud-safe mode). Run locally or enable SARAHMEMORY_ALLOW_SERVER_FILES=1 explicitly."

    return _ok(capabilities=caps, note=note, base=(str(_get_base_dir()) if enabled else ""))


@bp.get("/api/files/drives")
def files_drives():
    if not _files_enabled():
        return _err("Drive listing not available (cloud-safe mode).", 403)
    _ensure_core_dirs()
    return _ok(drives=_virtual_drives())


@bp.post("/api/files/list")
def files_list():
    if not _files_enabled():
        return _err("File browsing not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    rel = (data.get("path") or "").strip() or "."

    if rel in ("/", "\\", ""):
        rel = "."

    abs_path = _norm_path(rel)
    if not abs_path:
        return _err("Invalid path", 400)

    if Path(abs_path).resolve() == _get_base_dir().resolve():
        drives = _virtual_drives()
        items = [{
            "name": d["name"],
            "path": d["path"],
            "type": "folder",
            "size": 0,
            "modified": 0,
        } for d in drives]
        return _ok(path=".", items=items)

    ok, items_or_err = _list_dir(abs_path)
    if not ok:
        return _err(str(items_or_err), 404)
    return _ok(path=str(Path(abs_path).relative_to(_get_base_dir())), items=items_or_err)


@bp.post("/api/files/mkdir")
def files_mkdir():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    parent_rel = (data.get("path") or "").strip()
    name = (data.get("name") or "").strip()
    if not parent_rel or not name:
        return _err("Missing path or name")

    parent_abs = _norm_path(parent_rel)
    if not parent_abs:
        return _err("Invalid path")

    target = Path(parent_abs) / _sanitize_filename(name)
    auth = _operator_authorize_filesystem("mkdir", [str(target)], data, rollback_plan="Remove the newly created empty directory if verification fails.")
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "mkdir")
    try:
        target.mkdir(parents=True, exist_ok=False)
        verified = target.is_dir()
        audit = _operator_record_filesystem_result(auth, {"created": verified, "path": str(target)}, verified=verified)
        log_file_event("mkdir", str(target), details={"rel": str(target.relative_to(_get_base_dir())), "operator_audit": audit})
        return _ok(created=verified, path=str(target.relative_to(_get_base_dir())), operator_audit=audit)
    except FileExistsError:
        return _err("Folder already exists", 409)
    except Exception as e:
        return _err("Failed to create folder", 500, detail=str(e))


@bp.post("/api/files/rename")
def files_rename():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    src_rel = (data.get("path") or "").strip()
    new_name = (data.get("new_name") or "").strip()
    if not src_rel or not new_name:
        return _err("Missing path or new_name")

    src_abs = _norm_path(src_rel)
    if not src_abs:
        return _err("Invalid path")

    try:
        sp = Path(src_abs)
        if not sp.exists():
            return _err("Source not found", 404)
        dst = sp.parent / _sanitize_filename(new_name)
        auth = _operator_authorize_filesystem("rename", [str(sp), str(dst)], data, rollback_plan=f"Rename {dst} back to {sp} if verification fails.")
        if not auth.get("domain_execution_authorized"):
            return _operator_block_response(auth, "rename")
        sp.rename(dst)
        verified = dst.exists() and not sp.exists()
        if not verified and dst.exists() and not sp.exists():
            try:
                dst.rename(sp)
            except Exception:
                pass
        audit = _operator_record_filesystem_result(auth, {"renamed": verified, "from": src_rel, "to": str(dst)}, verified=verified)
        log_file_event("rename", str(dst), details={"from": src_rel, "to": str(dst.relative_to(_get_base_dir())), "operator_audit": audit})
        return _ok(renamed=verified, path=str(dst.relative_to(_get_base_dir())), operator_audit=audit)
    except Exception as e:
        return _err("Rename failed", 500, detail=str(e))


def _save_upload_part(part, folder: Path, witness):
    """Stage and compare with the authorized input. OperatorCore reads back the final file."""
    import tempfile
    name = _sanitize_filename(part.filename or "file.bin")
    if (not name or name in {".", ".."} or ":" in name or name.rstrip(". ")!=name
            or _re.match(r"(?i)^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)",name)):
        raise ValueError("Invalid upload filename")
    local_form = request.environ.get("sarah.file_boundary") is True
    if local_form and "sarah.file_payload" not in request.environ:
        raise PermissionError("Missing upload inspection")
    # Existing remote and legacy controls still apply. Zero means no local default ceiling.
    policy = os.environ.get("SARAHMEMORY_MAX_UPLOAD_BYTES")
    limit = int(policy or (0 if local_form else 200 * 1024 * 1024))
    if limit < 0:
        raise ValueError("Invalid SARAHMEMORY_MAX_UPLOAD_BYTES")
    expected = part.stream.seek(0,2)
    part.stream.seek(0)
    if limit and expected > limit:
        raise OverflowError("Upload exceeds configured byte policy")
    digest = hashlib.sha256()
    written = 0
    stage = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".sm-upload-", suffix=".part",
                                         dir=str(folder), delete=False) as out:
            stage = Path(out.name)
            for block in iter(lambda: part.stream.read(1024*1024), b""):
                written += len(block)
                if written > expected or out.write(block) != len(block):
                    raise OSError("Incomplete upload write")
                digest.update(block)
            out.flush()
            os.fsync(out.fileno())
        if written != expected or stage.stat().st_size != expected:
            raise OSError("Upload length verification failed")
        if witness!={"size":written,"sha256":digest.hexdigest()}:
            raise OSError("Upload digest verification failed")
        while True:
            destination=_unique_path_in_dir(folder,name)
            if destination.is_symlink():
                raise PermissionError("Invalid upload destination")
            relative=str(destination.relative_to(_get_base_dir()))
            stamp=stage.stat().st_mtime
            try:
                if os.name=="nt":
                    # On Windows rename fails when the destination already exists.
                    os.rename(stage,destination)
                else:
                    os.link(stage,destination)
                break
            except FileExistsError:
                continue
        return destination, {"name":destination.name,"path":relative,"size":written,
                             "sha256":digest.hexdigest(),"modified":float(stamp)}
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


def _save_authorized_uploads(parts, folder, auth, event):
    saved=[]
    paths=[]
    for index,part in enumerate(parts):
        try:
            witness=auth["contract"]["expected_witness"]["parts"][index]
            destination, receipt=_save_upload_part(part, folder, witness)
            saved.append(receipt)
            paths.append(str(destination))
            log_file_event(event,str(destination),details={"size":receipt["size"],"sha256":receipt["sha256"]})
        except Exception as exc:
            code=413 if isinstance(exc,OverflowError) else 403 if isinstance(exc,PermissionError) else (
                400 if isinstance(exc,ValueError) else 507 if getattr(exc,"errno",0)==28 else 500)
            reason=str(exc) if code in (400,413) else "Insufficient upload storage" if code==507 else "Upload failed verification or storage"
            logger.exception("Upload failed after %d verified files",len(saved))
            audit=_operator_record_filesystem_result(auth,{"saved":saved,"error":reason},verified=False)
            return paths,saved,_err(reason,code,saved=saved,count=len(saved),operator_audit=audit)
    return paths,saved,None


@bp.post("/api/files/upload")
def files_upload():
    """Multipart + JSON base64 fallback upload. Saves to BASE_DIR/downloads with SHA256."""
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    dl_dir = _downloads_dir()

    files = []
    try:
        if request.files:
            files = request.files.getlist("files") or request.files.getlist("file")
            files = [f for f in files if f and getattr(f, "filename", "")]
    except Exception:
        files = []

    if not files:
        body = request.get_json(silent=True) or {}
        b64_data = body.get("data") or body.get("data_b64")
        filename = body.get("filename") or "upload.bin"
        if b64_data:
            try:
                raw = base64.b64decode(str(b64_data).encode("utf-8"))
            except Exception as e:
                return _err(f"Invalid base64: {e}", 400)

            from io import BytesIO

            class FakeFile:
                def __init__(self, data: bytes, name: str):
                    self.stream = BytesIO(data)
                    self.filename = name

            files = [FakeFile(raw, str(filename))]

    if not files:
        return _err("No files uploaded", 400)

    auth = _operator_authorize_filesystem("upload", [str(dl_dir)], request.get_json(silent=True) or {}, rollback_plan="Delete only partially/newly uploaded files if verification fails.", upload_parts=files)
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "upload")
    _,saved,error=_save_authorized_uploads(files,dl_dir,auth,"upload")
    if error is not None:
        return error

    verified = bool(saved) and all(Path(_get_base_dir(), str(item.get("path") or "")).exists() for item in saved)
    audit = _operator_record_filesystem_result(auth, {"ok":verified, "executed":bool(saved), "saved":saved, "count":len(saved)}, verified=verified)
    if not audit.get("verified"):
        return _err("Uploaded file verification failed. Review the saved paths before retrying.",409,saved=saved,operator_audit=audit)
    return _ok(saved=saved, count=len(saved), operator_audit=audit)


@bp.post("/api/ingest/eat_this")
def ingest_eat_this():
    """
    Local-only manual ingestion endpoint.

    Trigger contract:
      - Only active for localhost requests AND SarahMemoryGlobals.LOCAL_ONLY_MODE=True AND NEOSKYMATRIX=True
      - Only runs when command text equals 'EAT THIS' (case-insensitive)
      - Accepts multipart form-data with one or more files under 'files' (or 'file')
      - NEVER forwards data to any external API; this is a local learn op.
    """
    if request.method == "OPTIONS":
        return _ok()

    if not _local_ingest_enabled(require_local_only_mode=True):
        return _err("Not available (local-only ingestion disabled).", 403)

    _ensure_core_dirs()

    # command gating
    cmd = ""
    try:
        cmd = (request.form.get("text") or request.form.get("command") or request.form.get("cmd") or "").strip()
    except Exception:
        cmd = ""
    if cmd.lower() != "eat this":
        return _err("Ingestion requires explicit 'EAT THIS' command.", 400)

    # gather files
    files = []
    try:
        if request.files:
            files = request.files.getlist("files") or request.files.getlist("file")
            files = [f for f in files if f and getattr(f, "filename", "")]
    except Exception:
        files = []
    if not files:
        return _err("No files uploaded", 400)

    auth = _operator_authorize_filesystem(
        "ingest_learning", [str((_downloads_dir() / "ingest").resolve())], {"confirm": True},
        risk_level="TIER_2_BOUNDED_LOCAL_OPERATION",
        rollback_plan="Uploaded ingest artifacts may be removed; learned rows remain subject to governed dataset provenance/cleanup rules.",
        reason="Explicit local EAT THIS command requests bounded durable learning from supplied files.", upload_parts=files,
    )
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "ingest_learning")

    # save into downloads/ingest for traceability
    ingest_dir = (_downloads_dir() / "ingest").resolve()
    ingest_dir.mkdir(parents=True, exist_ok=True)

    saved_paths,saved_meta,error=_save_authorized_uploads(files,ingest_dir,auth,"eat_this_upload")
    if error is not None:
        return error

    # Learn from files immediately (no indexing required)
    learned = 0
    errors = []
    try:
        import SarahMemorySystemLearn as SML  # type: ignore
        tuples = []
        for p in saved_paths:
            ext = os.path.splitext(p)[1].lower()
            tuples.append((p, ext))
        # process_files returns the number of durable records actually accepted.
        learned = int(SML.process_files(tuples, learn_registry=False) or 0)
    except Exception as e:
        errors.append(f"{type(e).__name__}: {e}")
        logger.exception("EatThis learning failed")

    verified = not errors and all(bool(item.get("sha256")) for item in saved_meta)
    audit = _operator_record_filesystem_result(auth, {"ok":verified,"executed":bool(saved_meta),"ingested": True, "learned": learned, "files": saved_meta, "errors": errors,
        "knowledge_verified":False,"review_only":True}, verified=verified)
    if not audit.get("verified"):
        return _err("Ingest or saved file verification failed. Review the saved paths before retrying.",409,
                    saved=saved_meta,errors=errors,operator_audit=audit)
    return _ok(
        ingested=True,
        learned=learned,
        knowledge_verified=False,
        review_only=True,
        files=saved_meta,
        errors=errors,
        operator_audit=audit,
    )



@bp.post("/api/index/push")
def index_push():
    """
    Local-only "push-to-index" endpoint for Frontend automation.

    Purpose:
      - Accepts lightweight hints and payloads from UI (ResearchScreen / FilesScreen)
      - Converts them into indexed artifacts inside system_index.db WITHOUT editing SarahMemorySystemIndexer.py
      - Enables SarahMemorySelfAware auto-learn loop to detect new rows in system_index.db and trigger learning.

    Security / Governance:
      - localhost only
      - requires NEOSKYMATRIX=True
      - NO extra kill-switch required (NEOSKYMATRIX is the master gate)

    Payload (JSON):
      { "kind": "web_text", "url": "...", "title": "...", "text": "...", "content_type": "...", "source": "research_screen" }
      { "kind": "file_event", "op": "upload|rename|move|copy|mkdir|delete", "path": "relative/or/abs", "paths": ["..."], "mime": "...", "size": 123 }
      { "items": [ ... any of the above ... ] }

    Notes:
      - For web_text: stores a local .txt artifact under downloads/index_push/web/ then indexes that file.
      - For file_event: indexes any existing files referenced (dirs are ignored).
    """
    if request.method == "OPTIONS":
        return _ok()

    # Master governance gate: localhost + NEOSKYMATRIX (LOCAL_ONLY_MODE is NOT required for index push)
    if not _local_ingest_enabled(require_local_only_mode=False):
        return _err("Not available (local-only indexing disabled).", 403)

    payload = request.get_json(silent=True) or {}
    auth = _operator_authorize_filesystem(
        "index_push", [str((_downloads_dir() / "index_push").resolve())], payload,
        rollback_plan="Index additions retain source/provenance and can be invalidated or rebuilt from source artifacts.",
        reason="Explicit UI/index event requests bounded local dataset/index mutation.",
    )
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "index_push")

    items = payload.get("items")
    if not items:
        items = [payload]
    if not isinstance(items, list):
        items = [payload]

    try:
        import SarahMemorySystemIndexer as SI  # type: ignore
        SI.init_db()
    except Exception as e:
        logger.exception("Index push failed (indexer init)")
        return _err(f"Indexer init failed: {type(e).__name__}: {e}", 500)

    stored = []
    indexed = 0
    errors = []

    # Where we store "web_text" artifacts
    base_dir = _downloads_dir().resolve()
    push_dir = (base_dir / "index_push").resolve()
    web_dir = (push_dir / "web").resolve()
    try:
        web_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    def _index_file(abs_path: str, file_type: str = "") -> bool:
        nonlocal indexed
        try:
            if not abs_path:
                return False
            if not os.path.isfile(abs_path):
                return False
            ext = os.path.splitext(abs_path)[1].lower()
            ft = file_type or ext or "file"
            st = os.stat(abs_path)
            modified_iso = datetime.utcfromtimestamp(st.st_mtime).isoformat()
            sha = SI.compute_sha256(abs_path)
            SI.insert_file_record(abs_path, ft, int(st.st_size), modified_iso, sha)
            indexed += 1
            return True
        except Exception as e:
            errors.append(f"index_file {abs_path}: {type(e).__name__}: {e}")
            return False

    for it in items:
        try:
            if not isinstance(it, dict):
                continue
            kind = str(it.get("kind") or "").strip().lower()

            # -----------------------------
            # Research screen web text
            # -----------------------------
            if kind == "web_text":
                url = str(it.get("url") or "").strip()
                title = str(it.get("title") or "").strip()
                text = str(it.get("text") or "").strip()
                content_type = str(it.get("content_type") or "text/plain").strip()
                source = str(it.get("source") or "ui").strip()

                if not text:
                    continue

                # create stable-ish filename from url+title hash
                h = hashlib.sha256()
                h.update((url + "\n" + title + "\n" + source).encode("utf-8", errors="ignore"))
                digest = h.hexdigest()[:16]
                fname = f"web_{digest}_{int(time.time())}.txt"
                dst = (web_dir / fname).resolve()

                # write artifact
                header = []
                if title:
                    header.append(f"TITLE: {title}")
                if url:
                    header.append(f"URL: {url}")
                if content_type:
                    header.append(f"CONTENT_TYPE: {content_type}")
                if source:
                    header.append(f"SOURCE: {source}")
                header.append("----")
                blob = "\n".join(header) + "\n" + text + "\n"

                with open(dst, "w", encoding="utf-8", errors="ignore") as f:
                    f.write(blob)

                stored.append({"kind": "web_text", "path": str(dst), "url": url, "title": title})
                _index_file(str(dst), file_type="web_text")
                continue

            # -----------------------------
            # Files screen events (path hints)
            # -----------------------------
            if kind == "file_event":
                paths = []
                if it.get("paths") and isinstance(it.get("paths"), list):
                    paths = [str(p) for p in it.get("paths") if p]
                elif it.get("path"):
                    paths = [str(it.get("path"))]

                for p in paths:
                    abs_p = _norm_path(p)
                    if not abs_p:
                        continue
                    if os.path.isfile(abs_p):
                        stored.append({"kind": "file_event", "path": abs_p, "op": it.get("op")})
                        _index_file(abs_p)
                continue

            # -----------------------------
            # Unknown kinds are ignored (forward compatible)
            # -----------------------------
        except Exception as e:
            errors.append(f"item: {type(e).__name__}: {e}")

    verified = not errors
    audit = _operator_record_filesystem_result(auth, {"pushed": True, "stored": stored, "indexed": indexed, "errors": errors}, verified=verified)
    return _ok(pushed=True, stored=stored, indexed=indexed, errors=errors, operator_audit=audit)

@bp.post("/api/files/delete")
def files_delete():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    src_rel = (data.get("path") or "").strip()
    mode = (data.get("mode") or "trash").strip().lower()

    src_abs = _norm_path(src_rel)
    if not src_abs:
        return _err("Missing or invalid path")

    sp = Path(src_abs)
    if not sp.exists():
        return _err("Not found", 404)

    try:
        if mode == "trash":
            did = uuid.uuid4().hex
            items_dir = _dumpster_items_dir()
            items_dir.mkdir(parents=True, exist_ok=True)

            safe_name = _sanitize_filename(sp.name)
            stored = items_dir / f"{did}__{safe_name}"
            if stored.exists():
                stored = items_dir / f"{did}__{safe_name}__{uuid.uuid4().hex}"

            auth = _operator_authorize_filesystem("trash", [str(sp), str(stored)], data, rollback_plan=f"Move {stored} back to {sp} using the dumpster restore record.")
            if not auth.get("domain_execution_authorized"):
                return _operator_block_response(auth, "trash")
            shutil.move(str(sp), str(stored))

            idx = _load_dumpster_index()
            idx[did] = {
                "id": did,
                "orig_rel": src_rel,
                "orig_abs": str(sp),
                "name": safe_name,
                "kind": "folder" if stored.is_dir() else "file",
                "trashed_ts": float(time.time()),
                "stored_rel": str(stored.relative_to(_get_base_dir())),
                "stored_abs": str(stored),
            }
            _save_dumpster_index(idx)

            verified = stored.exists() and not sp.exists()
            audit = _operator_record_filesystem_result(auth, {"trashed": verified, "dumpster_id": did, "stored": str(stored)}, verified=verified)
            log_file_event("trash", str(sp), details={"dumpster_id": did, "stored": str(stored), "operator_audit": audit})
            return _ok(trashed=verified, id=did, stored_path=str(stored.relative_to(_get_base_dir())), operator_audit=audit)

        if not _user_confirmed_file_action(data):
            return _err("Permanent delete requires explicit user confirmation. Use mode=trash for reversible delete.", 403, decision="REQUIRE_USER", source="appsys.files_delete")
        auth = _operator_authorize_filesystem(
            "delete_permanent", [str(sp)], data, risk_level="TIER_4_NETWORK_REMOTE_OR_DESTRUCTIVE",
            rollback_plan="No automatic rollback after permanent deletion; user confirmation and verified backup are required by policy.",
            reason="Explicit user-requested permanent deletion.", force_explicit_confirmation=True,
        )
        if not auth.get("domain_execution_authorized"):
            return _operator_block_response(auth, "delete_permanent")
        if sp.is_dir():
            shutil.rmtree(str(sp))
        else:
            sp.unlink()
        verified = not sp.exists()
        audit = _operator_record_filesystem_result(auth, {"deleted": verified, "path": str(sp)}, verified=verified)
        log_file_event("delete_permanent", str(sp), details={"rel": src_rel, "operator_audit": audit})
        return _ok(deleted=verified, operator_audit=audit)
    except Exception as e:
        logger.exception("Delete failed")
        return _err(f"Delete failed: {e}", 500)


@bp.get("/api/files/trash/list")
def trash_list():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)
    _ensure_core_dirs()

    idx = _load_dumpster_index()
    items = list(idx.values())
    try:
        items.sort(key=lambda x: float(x.get("trashed_ts", 0)), reverse=True)
    except Exception:
        pass
    return _ok(items=items, count=len(items))


@bp.get("/api/files/dumpster/list")
@bp.get("/api/files/list_trash")
def trash_list_compat():
    return trash_list()


@bp.post("/api/files/trash/restore")
def trash_restore():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)
    _ensure_core_dirs()

    data = request.get_json(silent=True) or {}
    did = (data.get("id") or "").strip()
    if not did:
        return _err("Missing id")

    idx = _load_dumpster_index()
    rec = idx.get(did)
    if not rec:
        return _err("Not found", 404)

    stored_abs = Path(str(rec.get("stored_abs") or ""))
    orig_rel = str(rec.get("orig_rel") or "")
    orig_abs = _norm_path(orig_rel)
    if not stored_abs.exists():
        idx.pop(did, None)
        _save_dumpster_index(idx)
        return _err("Stored item missing", 410)
    if not orig_abs:
        return _err("Invalid original path", 400)

    auth = _operator_authorize_filesystem("trash_restore", [str(stored_abs), str(orig_abs)], data, rollback_plan="Move the restored item back to its dumpster storage path if verification fails.")
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "trash_restore")
    try:
        dest = Path(orig_abs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest = _unique_path_in_dir(dest.parent, dest.name)
        shutil.move(str(stored_abs), str(dest))

        idx.pop(did, None)
        _save_dumpster_index(idx)

        verified = dest.exists() and not stored_abs.exists()
        audit = _operator_record_filesystem_result(auth, {"restored": verified, "path": str(dest), "dumpster_id": did}, verified=verified)
        log_file_event("restore", str(dest), details={"dumpster_id": did, "operator_audit": audit})
        return _ok(restored=verified, path=str(dest.relative_to(_get_base_dir())), operator_audit=audit)
    except Exception as e:
        logger.exception("Restore failed")
        return _err(f"Restore failed: {e}", 500)


@bp.post("/api/files/trash/empty")
def trash_empty():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)
    _ensure_core_dirs()

    data = request.get_json(silent=True) or {}
    if not _user_confirmed_file_action(data):
        return _err("Empty trash requires explicit user confirmation.", 403, decision="REQUIRE_USER", source="appsys.trash_empty")
    auth = _operator_authorize_filesystem(
        "trash_empty", [str(_dumpster_dir())], data, risk_level="TIER_4_NETWORK_REMOTE_OR_DESTRUCTIVE",
        rollback_plan="No automatic rollback after dumpster purge; explicit confirmation is mandatory.",
        reason="Explicit user request to permanently purge reversible-trash storage.", force_explicit_confirmation=True,
    )
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "trash_empty")

    idx = _load_dumpster_index()
    removed = 0
    errors = 0
    for did, rec in list(idx.items()):
        try:
            stored_abs = Path(str(rec.get("stored_abs") or ""))
            if stored_abs.exists():
                if stored_abs.is_dir():
                    shutil.rmtree(str(stored_abs))
                else:
                    stored_abs.unlink()
            idx.pop(did, None)
            removed += 1
        except Exception:
            errors += 1

    _save_dumpster_index(idx)
    verified = errors == 0
    audit = _operator_record_filesystem_result(auth, {"emptied": verified, "removed": removed, "errors": errors}, verified=verified)
    log_file_event("trash_empty", str(_dumpster_dir()), details={"removed": removed, "errors": errors, "operator_audit": audit})
    return _ok(emptied=verified, removed=removed, errors=errors, operator_audit=audit)


@bp.post("/api/files/move")
def files_move():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    src_rel = (data.get("src") or "").strip()
    dst_rel = (data.get("dst") or "").strip()
    if not src_rel or not dst_rel:
        return _err("Missing src or dst")

    src_abs = _norm_path(src_rel)
    dst_abs = _norm_path(dst_rel)
    if not src_abs or not dst_abs:
        return _err("Invalid src or dst")

    auth = _operator_authorize_filesystem("move", [src_abs, dst_abs], data, rollback_plan=f"Move {dst_abs} back to {src_abs} if verification fails.")
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "move")
    try:
        Path(dst_abs).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src_abs, dst_abs)
        verified = Path(dst_abs).exists() and not Path(src_abs).exists()
        audit = _operator_record_filesystem_result(auth, {"moved": verified, "from": src_rel, "to": dst_rel}, verified=verified)
        log_file_event("move", dst_abs, details={"from": src_rel, "to": dst_rel, "operator_audit": audit})
        return _ok(moved=verified, operator_audit=audit)
    except Exception as e:
        return _err("Move failed", 500, detail=str(e))


@bp.post("/api/files/copy")
def files_copy():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    src_rel = (data.get("src") or "").strip()
    dst_rel = (data.get("dst") or "").strip()
    if not src_rel or not dst_rel:
        return _err("Missing src or dst")

    src_abs = _norm_path(src_rel)
    dst_abs = _norm_path(dst_rel)
    if not src_abs or not dst_abs:
        return _err("Invalid src or dst")

    auth = _operator_authorize_filesystem("copy", [src_abs, dst_abs], data, rollback_plan=f"Remove copied destination {dst_abs} if verification fails.")
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "copy")
    try:
        sp = Path(src_abs)
        if not sp.exists():
            audit = _operator_record_filesystem_result(auth, {"copied": False, "error": "source_not_found"}, verified=False)
            return _err("Source not found", 404, operator_audit=audit)
        dp = Path(dst_abs)
        dp.parent.mkdir(parents=True, exist_ok=True)
        if sp.is_dir():
            shutil.copytree(src_abs, dst_abs)
        else:
            shutil.copy2(src_abs, dst_abs)
        verified = Path(dst_abs).exists()
        audit = _operator_record_filesystem_result(auth, {"copied": verified, "from": src_rel, "to": dst_rel}, verified=verified)
        log_file_event("copy", dst_abs, details={"from": src_rel, "to": dst_rel, "operator_audit": audit})
        return _ok(copied=verified, operator_audit=audit)
    except FileExistsError:
        return _err("Destination already exists", 409)
    except Exception as e:
        return _err("Copy failed", 500, detail=str(e))


@bp.post("/api/files/download")
def files_download():
    if not _files_enabled():
        return _err("Not available (cloud-safe mode).", 403)

    _ensure_core_dirs()
    data = request.get_json(silent=True) or {}
    src_rel = (data.get("path") or "").strip()
    if not src_rel:
        return _err("Missing path")

    src_abs = _norm_path(src_rel)
    if not src_abs:
        return _err("Invalid path")

    try:
        sp = Path(src_abs)
        if not sp.exists() or not sp.is_file():
            return _err("File not found", 404)

        token = uuid.uuid4().hex
        expires = time.time() + 60.0
        _DOWNLOAD_TOKENS[token] = (str(sp), expires)
        return _ok(url=f"/api/files/raw/{token}", expires_in=60)
    except Exception as e:
        return _err("Download prep failed", 500, detail=str(e))


@bp.get("/api/files/raw/<token>")
def files_raw(token: str):
    try:
        rec = _DOWNLOAD_TOKENS.get(token)
        if not rec:
            return _err("Invalid token", 404)
        path, expires = rec
        if time.time() > expires:
            _DOWNLOAD_TOKENS.pop(token, None)
            return _err("Token expired", 410)
        p = Path(path)
        if not p.exists() or not p.is_file():
            return _err("File not found", 404)
        return send_file(str(p), as_attachment=True)
    except Exception as e:
        return _err("Download failed", 500, detail=str(e))


# ---------------------------------------------------------------------
# Communications domain ownership
# ---------------------------------------------------------------------
# Email routes were moved to appcomm.py and now live under:
#   /api/comm/email/*
# appsys.py remains the system/files/browser lane only.

# ---------------------------------------------------------------------
# Browser fetch/open endpoints (AI Reader + Native Browser hooks)
# ---------------------------------------------------------------------

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)

def _is_private_or_local_host(hostname: str) -> bool:
    h = (hostname or "").strip().lower()
    if not h:
        return True
    if h in ("localhost",):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    except Exception:
        if h.endswith(".local") or h.endswith(".lan"):
            return True
        return False

def _validate_fetch_url(raw_url: str) -> Tuple[bool, str, str]:
    """Return (ok, normalized_url, error_message)."""
    u = (raw_url or "").strip()
    if not u:
        return False, "", "Missing url"
    if not (u.startswith("http://") or u.startswith("https://")):
        if _re.match(r"^[a-z0-9.-]+\.[a-z]{2,}([/:].*)?$", u, _re.I):
            u = "https://" + u
        else:
            return False, "", "Invalid url"
    try:
        parsed = urlparse(u)
    except Exception:
        return False, "", "Invalid url"

    if parsed.scheme not in ("http", "https"):
        return False, "", "Unsupported scheme"
    if not parsed.netloc:
        return False, "", "Invalid host"

    host = parsed.hostname or ""
    if not _is_local_request() and _is_private_or_local_host(host):
        return False, "", "Blocked host"

    return True, u, ""


def _browser_fetch_firewall_preflight(url: str, data: dict | None = None) -> dict:
    """Apply AgentFirewall protection before Research Browser fetches a page."""
    payload = data if isinstance(data, dict) else {}
    agent_fetch = bool(payload.get("agent_request") or payload.get("passport_id") or payload.get("task_id") or payload.get("mission_task_id"))
    if agent_fetch:
        try:
            import SarahMemoryTerminal as _terminal  # type: ignore
            guard = getattr(_terminal, "terminal_browser_agent_fetch_guard", None)
            if callable(guard):
                return guard(url, payload, caller="appsys:/api/browser/fetch")
        except Exception as exc:
            return {
                "ok": False,
                "verdict": "DENY",
                "reason": "terminal_browser_agent_guard_error:" + str(exc)[:180],
                "execution_authority": False,
            }
        return {
            "ok": False,
            "verdict": "DENY",
            "reason": "terminal_browser_agent_guard_unavailable",
            "execution_authority": False,
        }

    try:
        import SarahMemoryAgentFirewall as _agent_firewall  # type: ignore
        inspect = getattr(_agent_firewall, "inspect_payload", None)
        if callable(inspect):
            verdict = inspect(
                {
                    "method": "GET",
                    "url": url,
                    "surface": "research_browser",
                    "source": str(payload.get("source") or "research_browser"),
                    "execution_authority": False,
                },
                source="appsys:/api/browser/fetch",
                remote_addr=str(getattr(request, "remote_addr", "") or ""),
            )
            if isinstance(verdict, dict):
                return {
                    "ok": str(verdict.get("verdict") or "ALLOW").upper() != "DENY",
                    "verdict": str(verdict.get("verdict") or "ALLOW"),
                    "reason": str(verdict.get("reason") or "manual_browser_read_observed"),
                    "firewall": verdict,
                    "execution_authority": False,
                }
    except Exception as exc:
        return {
            "ok": False,
            "verdict": "DENY",
            "reason": "agent_firewall_observation_error:" + str(exc)[:180],
            "execution_authority": False,
        }
    return {"ok": True, "verdict": "OBSERVED", "reason": "agent_firewall_observation_unavailable", "execution_authority": False}

def _extract_readable_html_and_text(html_doc: str, base_url: str) -> Tuple[str, str, str, list]:
    """Return (title, clean_html, plain_text, links)."""
    if BeautifulSoup is None or bleach is None:
        plain_text = _re.sub(r"<[^>]+>", " ", html_doc or "")
        plain_text = _re.sub(r"\s+", " ", plain_text).strip()
        clean_html = "<pre>" + _html.escape(plain_text[:200000]) + "</pre>"
        return base_url, clean_html, plain_text[:200000], []

    soup = BeautifulSoup(html_doc or "", "html.parser")

    for tag in soup(["script", "style", "noscript", "iframe", "object", "embed", "link", "meta"]):
        try:
            tag.decompose()
        except Exception:
            pass

    title = ""
    try:
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
    except Exception:
        title = ""

    links = []
    for a in soup.find_all("a"):
        try:
            href = (a.get("href") or "").strip()
            if not href:
                continue
            abs_href = urljoin(base_url, href)
            a["href"] = abs_href
            if len(links) < 200:
                text = (a.get_text(" ", strip=True) or "")[:200]
                links.append({"text": text, "url": abs_href})
        except Exception:
            continue

    main = soup.find("main") or soup.find("article") or soup.body or soup
    raw_html = str(main)

    allowed_tags = [
        "a", "p", "br", "hr",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "strong", "em", "b", "i", "u",
        "ul", "ol", "li",
        "blockquote", "code", "pre",
        "table", "thead", "tbody", "tr", "th", "td",
        "img", "span", "div",
    ]
    allowed_attrs = {
        "a": ["href", "title", "target", "rel"],
        "img": ["src", "alt", "title"],
        "*": ["class"],
    }

    clean_html = bleach.clean(
        raw_html,
        tags=allowed_tags,
        attributes=allowed_attrs,
        protocols=["http", "https", "mailto"],
        strip=True,
    )

    text_soup = BeautifulSoup(clean_html, "html.parser")
    plain_text = text_soup.get_text("\n", strip=True)

    return title, clean_html, plain_text, links


def _browser_state_path() -> Path:
    return (_get_settings_dir() / "browser_state.json").resolve()

def _read_browser_state() -> Dict[str, Any]:
    try:
        path = _browser_state_path()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}

def _write_browser_state(data: Dict[str, Any]) -> None:
    try:
        path = _browser_state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(path))
    except Exception as exc:
        logger.warning(f"Failed to write browser state: {exc}")



# ---------------------------------------------------------------------
# Clock / Locality Court (read-only source authority)
# ---------------------------------------------------------------------

def _clock_config_value(*names: str) -> str:
    try:
        import SarahMemoryGlobals as config  # type: ignore
        for name in names:
            value = getattr(config, name, None)
            if value not in (None, "", [], {}):
                return str(value).strip()
    except Exception:
        pass
    for name in names:
        value = os.environ.get(str(name), "")
        if value.strip():
            return value.strip()
    return ""


def _clock_offset_text(dt: datetime) -> str:
    try:
        off = dt.utcoffset()
        if off is None:
            return ""
        total = int(off.total_seconds() // 60)
        sign = "+" if total >= 0 else "-"
        total = abs(total)
        return f"{sign}{total // 60:02d}:{total % 60:02d}"
    except Exception:
        return ""


def _clock_claim_type(claim: str = "") -> str:
    text = str(claim or "").strip().lower().replace("what's", "what is")
    if any(x in text for x in ("timezone", "time zone", "utc offset", "offset")):
        return "LOCAL_TIMEZONE"
    if any(x in text for x in ("what year", "current year", "year is it", "which year")):
        return "LOCAL_YEAR"
    if any(x in text for x in ("what date", "today's date", "todays date", "current date", "date is it", "what day")):
        return "LOCAL_DATE"
    if any(x in text for x in ("what time", "current time", "time is it", "local time")):
        return "LOCAL_TIME"
    if any(x in text for x in ("where are you", "where am i", "location", "locality")):
        return "LOCATION_CONTEXT"
    return "TEMPORAL_CONTEXT"


def build_clock_court_packet(claim: str = "", *, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a claim-specific Clock/Locality Court packet.

    This function is read-only. It does not use model memory, IP geolocation,
    GPS, network scanning, or external web calls. Network/IP/satellite location
    may be attached by another evidence organ later, but it is not authoritative
    for local clock/year/timezone here.
    """
    context = context if isinstance(context, dict) else {}
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    claim_type = _clock_claim_type(claim)
    configured_tz = _clock_config_value("SARAHMEMORY_TIMEZONE", "LOCAL_TIMEZONE", "USER_TIMEZONE", "TZ")
    configured_locality = _clock_config_value("SARAHMEMORY_LOCALITY", "USER_LOCALITY", "LOCALITY", "PHYSICAL_LOCATION")
    os_tz_name = str(now_local.tzinfo or "")
    offset = _clock_offset_text(now_local)

    accepted_value: Any = None
    verdict = "ACCEPT_SYSTEM_CLOCK"
    confidence = 0.97
    if claim_type == "LOCAL_YEAR":
        accepted_value = now_local.strftime("%Y")
    elif claim_type == "LOCAL_DATE":
        accepted_value = now_local.date().isoformat()
    elif claim_type == "LOCAL_TIME":
        accepted_value = now_local.strftime("%I:%M %p").lstrip("0")
    elif claim_type == "LOCAL_TIMEZONE":
        accepted_value = configured_tz or os_tz_name or offset
        verdict = "ACCEPT_CONFIGURED_OR_OS_TIMEZONE"
        confidence = 0.94 if configured_tz else 0.86
    elif claim_type == "LOCATION_CONTEXT":
        accepted_value = configured_locality or "unknown_physical_location"
        verdict = "ACCEPT_USER_CONFIGURED_LOCALITY_ONLY" if configured_locality else "PHYSICAL_LOCATION_NOT_VERIFIED"
        confidence = 0.92 if configured_locality else 0.0
    else:
        accepted_value = {
            "local_iso": now_local.isoformat(timespec="seconds"),
            "utc_iso": now_utc.isoformat(timespec="seconds"),
            "timezone": configured_tz or os_tz_name or offset,
            "utc_offset": offset,
        }

    artifacts = [
        {
            "source": "system_clock",
            "source_type": "os_runtime_clock",
            "claim": now_local.isoformat(timespec="seconds"),
            "authority": "high",
            "trusted_for": ["LOCAL_TIME", "LOCAL_DATE", "LOCAL_YEAR"],
            "observed_at_utc": now_utc.isoformat(timespec="seconds"),
        },
        {
            "source": "utc_clock",
            "source_type": "os_utc_clock",
            "claim": now_utc.isoformat(timespec="seconds"),
            "authority": "high",
            "trusted_for": ["UTC_TIME"],
            "observed_at_utc": now_utc.isoformat(timespec="seconds"),
        },
        {
            "source": "configured_timezone",
            "source_type": "config_or_environment",
            "claim": configured_tz,
            "authority": "high" if configured_tz else "none",
            "trusted_for": ["LOCAL_TIMEZONE"] if configured_tz else [],
        },
        {
            "source": "os_timezone",
            "source_type": "runtime_timezone",
            "claim": {"tzinfo": os_tz_name, "utc_offset": offset, "tzname": time.tzname},
            "authority": "medium_high",
            "trusted_for": ["LOCAL_TIMEZONE", "LOCAL_TIME", "LOCAL_DATE", "LOCAL_YEAR"],
        },
        {
            "source": "local_model_memory",
            "source_type": "model_candidate",
            "claim": "not_consulted",
            "authority": "none",
            "trusted_for": [],
            "rejection_reason": "Model memory is not authoritative for live temporal/locality facts.",
        },
    ]
    if configured_locality:
        artifacts.append({
            "source": "configured_locality",
            "source_type": "user_or_system_configured_context",
            "claim": configured_locality,
            "authority": "high",
            "trusted_for": ["PHYSICAL_LOCATION", "LOCALITY_CONTEXT"],
        })

    packet = {
        "ok": True,
        "court": "SML_CLOCK_LOCALITY_COURT",
        "version": "2026-08-22.B05",
        "claim": str(claim or ""),
        "claim_type": claim_type,
        "accepted_value": accepted_value,
        "confidence": confidence,
        "authority_basis": ["system_clock", "utc_clock", "configured_timezone_or_os_timezone"],
        "artifacts": artifacts,
        "rejected_sources": ["local_model_memory_for_live_time", "ip_geolocation_for_physical_location_without_user_or_gps_confirmation"],
        "verdict": verdict,
        "limits": {
            "model_memory_authority": False,
            "ip_geolocation_used": False,
            "network_scan_performed": False,
            "external_web_call_performed": False,
            "state_changed": False,
            "read_only": True,
        },
        "context": context,
        "ts": time.time(),
    }
    packet["presentation_text"] = _clock_presentation_text(packet)
    return packet


def _clock_presentation_text(packet: Dict[str, Any]) -> str:
    claim_type = str(packet.get("claim_type") or "TEMPORAL_CONTEXT")
    val = packet.get("accepted_value")
    if claim_type == "LOCAL_YEAR":
        return f"The current local year is {val}."
    if claim_type == "LOCAL_DATE":
        return f"The current local date is {val}."
    if claim_type == "LOCAL_TIME":
        return f"The current local time is {val}."
    if claim_type == "LOCAL_TIMEZONE":
        return f"The active local timezone context is {val}."
    if claim_type == "LOCATION_CONTEXT":
        if val == "unknown_physical_location":
            return "I do not have verified physical-location authority in this route. I can report system clock/timezone context, but I will not treat IP or model memory as physical-location truth."
        return f"The configured local context is {val}. Network/IP location is not treated as physical-location truth by this court."
    if isinstance(val, dict):
        return f"Clock context: local {val.get('local_iso')}; UTC {val.get('utc_iso')}; timezone {val.get('timezone')} ({val.get('utc_offset')})."
    return str(val or "Clock context unavailable.")


def run_clock_court_query(*, claim: str = "", source: str = "api", meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    packet = build_clock_court_packet(claim, context={"source": source, "meta": meta or {}})
    packet["source"] = source
    return packet


@bp.route("/api/system/clock-court", methods=["GET", "POST", "OPTIONS"])
def api_system_clock_court():
    if request.method == "OPTIONS":
        return _ok()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        claim = str(data.get("claim") or data.get("text") or data.get("question") or "")
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    else:
        claim = str(request.args.get("claim") or request.args.get("q") or "")
        meta = {}
    return _ok(clock_court=run_clock_court_query(claim=claim, source="api.system.clock_court", meta=meta))


@bp.route("/api/system/time-authority", methods=["GET", "OPTIONS"])
def api_system_time_authority():
    if request.method == "OPTIONS":
        return _ok()
    claim = str(request.args.get("claim") or "what time is it")
    return _ok(time_authority=run_clock_court_query(claim=claim, source="api.system.time_authority"))


@bp.route("/api/system/location-context", methods=["GET", "OPTIONS"])
def api_system_location_context():
    if request.method == "OPTIONS":
        return _ok()
    claim = str(request.args.get("claim") or "where are you")
    return _ok(location_context=run_clock_court_query(claim=claim, source="api.system.location_context"))


@bp.route("/api/browser/governance", methods=["GET", "OPTIONS"])
def browser_governance():
    if request.method == "OPTIONS":
        return _ok(preflight=True)
    return _ok(
        api_domain="browser",
        route_base="/api/browser",
        governance={
            "research_browser_state_file": str(_get_settings_dir() / "browser_state.json"),
            "fetch_url_validation_required": True,
            "local_request_required_for_sensitive_ops": True,
            "rem_dl_observation_contract": "browser_state + reader packet + explicit frontend sync",
            "manual_app_route_additions_required": False,
            "safety_notes": [
                "Browser state synchronization is data capture, not autonomous OS command execution.",
                "REM/DL can consume browser observations only through governed state packets/routes.",
            ],
        },
    )

@bp.route("/api/browser/state", methods=["GET", "POST", "OPTIONS"])
def browser_state():
    """Store/read the Research Browser page state for Chat, REM, and DL lanes."""
    if request.method == "OPTIONS":
        return _ok()

    if request.method == "GET":
        state = _read_browser_state()
        return _ok(state=state, has_page=bool(state.get("url")))

    data = request.get_json(silent=True) or {}
    now = time.time()
    links = data.get("links") if isinstance(data.get("links"), list) else []
    text = str(data.get("text") or "")
    clean_html = str(data.get("clean_html") or "")

    state = {
        "ok": bool(data.get("ok", True)),
        "url": str(data.get("url") or "").strip(),
        "title": str(data.get("title") or data.get("url") or "").strip(),
        "text": text[:250000],
        "clean_html": clean_html[:250000],
        "links": links[:100],
        "content_type": str(data.get("content_type") or ""),
        "surface": str(data.get("surface") or "research_panel"),
        "source": str(data.get("source") or "research_panel"),
        "updated_ts": now,
        "updated_iso": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    auth = _operator_authorize_filesystem(
        "browser_state_write", [str(_browser_state_path())], data,
        rollback_plan="Restore previous browser observation state if the write cannot be verified.",
        reason="Research Browser synchronizes bounded local observation state for cognitive consumers.",
    )
    if not auth.get("domain_execution_authorized"):
        return _operator_block_response(auth, "browser_state_write")
    previous = _read_browser_state()
    _write_browser_state(state)
    observed = _read_browser_state()
    verified = str(observed.get("updated_iso") or "") == str(state.get("updated_iso") or "")
    if not verified:
        _write_browser_state(previous)
    audit = _operator_record_filesystem_result(auth, {"saved": verified, "state_meta": {k: v for k, v in state.items() if k not in ("clean_html", "text")}}, verified=verified)
    return _ok(saved=verified, state={k: v for k, v in state.items() if k not in ("clean_html", "text")}, text_chars=len(state.get("text") or ""), operator_audit=audit)

@bp.route("/api/browser/fetch", methods=["GET", "POST", "OPTIONS"])
def browser_fetch():
    """
    Fetch a URL server-side and return a sanitized HTML + plaintext bundle.

    Accepts:
      - GET  /api/browser/fetch?url=https://example.com
      - POST /api/browser/fetch { "url": "https://example.com" }

    Cloud-safe:
      - Blocks private/loopback hosts unless request is local
      - Limits payload size and timeouts
    """
    if request.method == "OPTIONS":
        # Preflight-safe
        resp = jsonify({"ok": True})
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return resp, 204

    raw_url = ""
    data = {}
    if request.method == "GET":
        raw_url = (request.args.get("url") or request.args.get("href") or "").strip()
    else:
        data = request.get_json(silent=True) or {}
        raw_url = (data.get("url") or data.get("href") or "").strip()

    ok, url, err = _validate_fetch_url(raw_url)
    if not ok:
        return _err(err or "Invalid url", 400)

    firewall = _browser_fetch_firewall_preflight(url, data)
    if not bool(firewall.get("ok", False)):
        return _err("Research Browser fetch blocked by AgentFirewall", 403, detail=str(firewall.get("reason") or "firewall_blocked"))

    timeout = 12
    max_bytes = 2_000_000  # 2MB cap

    if requests is None:
        return _err("requests package unavailable; browser fetch disabled", 503)
    if bleach is None:
        return _err("bleach package unavailable; browser fetch sanitization disabled", 503)

    try:
        headers = {
            "User-Agent": _BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        }

        resp = requests.get(url, headers=headers, timeout=timeout, stream=True, allow_redirects=True)
        ctype = (resp.headers.get("content-type") or "").lower()

        if "text/html" not in ctype and "application/xhtml+xml" not in ctype:
            raw = resp.raw.read(max_bytes, decode_content=True)
            snippet = raw[:4000].decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)[:4000]
            return _ok(
                url=resp.url,
                title=resp.url,
                clean_html=f"<pre>{bleach.clean(snippet)}</pre>",
            text=snippet,
            links=[],
            content_type=ctype,
            agent_firewall=firewall,
            execution_authority=False,
        )

        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                break
            chunks.append(chunk)

        raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="ignore")

        title, clean_html, plain_text, links = _extract_readable_html_and_text(raw_html, resp.url)

        if len(plain_text) > 200_000:
            plain_text = plain_text[:200_000] + "\n\n[Truncated]"

        return _ok(
            url=resp.url,
            title=title or resp.url,
            clean_html=clean_html,
            text=plain_text,
            links=links,
            content_type=ctype,
            agent_firewall=firewall,
            execution_authority=False,
        )
    except Exception as _fetch_exc:
        if requests is not None and hasattr(requests, "exceptions") and isinstance(_fetch_exc, requests.exceptions.Timeout):
            return _err("Fetch timeout", 504)
        return _err("Fetch failed", 500, detail=str(_fetch_exc))



@bp.post("/api/browser/open")
@bp.post("/api/browser/open_native")
def browser_open_external():
    """Local-only: open URL in the system default browser."""
    if not _is_local_request():
        return _err("Not available (cloud-safe mode).", 403)

    data = request.get_json(silent=True) or {}
    raw_url = (data.get("url") or "").strip()
    ok, url, err = _validate_fetch_url(raw_url)
    if not ok:
        return _err(err or "Invalid url", 400)

    try:
        import webbrowser as _wb
        _wb.open(url)
        return _ok(opened=True, url=url)
    except Exception as e:
        return _err("Open failed", 500, detail=str(e))


# ---------------------------------------------------------------------
# init_app (called by app.py ONCE)
# ---------------------------------------------------------------------

def init_app(app) -> None:
    if "appsys_v800" in getattr(app, "blueprints", {}):
        return
    app.register_blueprint(bp)

# ====================================================================
# END OF appsys.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing API bridge adapter.
SML_ORGAN_METADATA = {
    "name": 'appsys',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": "Input",
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['api_bridge', 'transport', 'sml_bridge_candidate'],
    "supported_missions": ['Conversation', 'Execution', 'Knowledge', 'Diagnostics'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω004', 'Ω020'],
    "required_authority": ['Read'],
    "priority": 58,
    "trust_level": "api_bridge_integrated",
    "internal_only": False,
    "metadata": {"sml_adapter": "api_bridge_non_executing", "source_file": 'appsys.py'},
}

def sml_get_metadata():
    return dict(SML_ORGAN_METADATA)

def sml_health():
    return {"status": "Healthy", "availability": 1.0, "integrity": 1.0, "performance": 1.0, "reliability": 1.0, "confidence": 0.75, "latency_ms": 0.0, "stability": 1.0, "compatibility": 1.0, "notes": ["SML API adapter present"]}

def sml_diagnostics():
    return {"status": "OK", "component": 'appsys', "sml_adapter": True, "metadata": dict(SML_ORGAN_METADATA), "health": sml_health()}
# --- SML ORGAN ADAPTER END ---
