"""--==The SarahMemory Project==--
File: api/server/appnet.py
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

Purpose: SarahNet / MCP "one-way broker" endpoints (store-and-forward + signaling)
==============================================================================================
Purpose: SarahNet / MCP "one-way broker" endpoints (store-and-forward + signaling)
Design goals:
- NO duplicate endpoints with app.py (avoids Flask AssertionError collisions)
- Everything is namespaced under /api/net/*
- Broker stores presence/messages/commands/groups/signals/files
- Broker does NOT execute commands; nodes verify/auth/execute locally

IMPORTANT:
- This file FIXES your current bug: you had DUPLICATE Flask routes:
/api/net/file/send
/api/net/file/poll
/api/net/file/ack
defined TWICE (one “small file” version and one “chunked” version).
That WILL cause endpoint collisions / undefined behavior.

WHAT THIS VERSION DOES:
- Keeps your working “small broker file” API (Test3 compatible):
POST /api/net/file/send
GET  /api/net/file/poll
POST /api/net/file/ack
- Adds CHUNKED transfers without collisions using NEW endpoints:
POST /api/net/file/start
POST /api/net/file/chunk
GET  /api/net/file/chunk/poll
POST /api/net/file/chunk/ack
POST /api/net/file/finish
- Adds CRC32 + SHA256 per chunk, optional zlib compression, resume-friendly polling.
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "api_bridge"
# CATEGORY = "network_broker"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "api_server"
# API_DOMAIN = "net"
# HARDWARE_DOMAIN = "network_filesystem"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "sarahnet_broker_api"
# FAMILY = "core_network"
# GOVERNANCE_LEVEL = "critical"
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
# NOTES = "SarahNet broker API under /api/net/* for store-and-forward messaging, commands, signaling, file transfer, privacy controls, and broker persistence. Broker never executes commands."
# --- SARAHMETA END ---

import base64
import hashlib
import json
import os
import time
import uuid
import zlib
import threading
import re
from typing import Any, Callable, Dict, Optional, Tuple

from flask import Blueprint, jsonify, request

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


# Use a stable blueprint name so app.register_blueprint() won't collide.
bp = Blueprint("appnet_v800", __name__)

# Injected by app.py at init_app time
_CONNECT_SQLITE: Optional[Callable[..., Any]] = None
_META_DB: Optional[str] = None
_API_KEY_AUTH_OK: Optional[Callable[[], bool]] = None
_SIGN_OK: Optional[Callable[[bytes, str], bool]] = None

# Safety limits
MAX_BROKER_FILE_BYTES = int(os.environ.get("SARAHNET_MAX_BROKER_FILE_BYTES", "2000000"))  # 2 MB default (single-shot)
MAX_GROUP_MEMBERS = int(os.environ.get("SARAHNET_MAX_GROUP_MEMBERS", "200"))
FILE_SEND_PER_MIN = int(os.environ.get("SARAHNET_FILE_SEND_PER_MIN", "60"))  # default 60/min per sender
SYNC_FILE_SEND_PER_MIN = int(os.environ.get("SARAHNET_SYNC_FILE_SEND_PER_MIN", "600"))  # default 600/min for sync channel

# File-offer security controls
REQUIRE_FILE_ACCEPT = os.environ.get("SARAHNET_REQUIRE_FILE_ACCEPT", "true").strip().lower() in ("1","true","yes","on")
# Optional server-side "disk dump" for audit/debug (disabled unless enabled AND key matches)
SERVER_DUMP_ENABLED = os.environ.get("SARAHNET_SERVER_DUMP_ENABLED", "false").strip().lower() in ("1","true","yes","on")
SERVER_DUMP_KEY = os.environ.get("SARAHNET_SERVER_DUMP_KEY", "").strip()  # shared secret for debug dumping
SERVER_DUMP_SUBDIR = os.environ.get("SARAHNET_SERVER_DUMP_SUBDIR", "broker_downloads").strip()

# Optional broker-side AV scan (best-effort; typically off on PA unless you install tools)
BROKER_AV_SCAN = os.environ.get("SARAHNET_BROKER_AV_SCAN", "false").strip().lower() in ("1","true","yes","on")
BROKER_AV_TOOL = os.environ.get("SARAHNET_BROKER_AV_TOOL", "clamscan").strip()

# Client hint (nodes can ignore / override); local SarahMemory uses SarahMemoryGlobals.DOWNLOADS_DIR
# SARAHMEMORY_PATCH_NOTE: local portable download hint. Never hardcode a Windows drive/root; use env or SarahMemoryGlobals when available.
try:
    import SarahMemoryGlobals as _sm_cfg_for_net  # type: ignore
    _sm_default_downloads = getattr(_sm_cfg_for_net, "DOWNLOADS_DIR", os.path.join(getattr(_sm_cfg_for_net, "BASE_DIR", os.getcwd()), "downloads"))
except Exception:
    _sm_default_downloads = os.path.join(os.getcwd(), "downloads")
SUGGESTED_CLIENT_DOWNLOAD_DIR = os.environ.get("SARAHNET_SUGGESTED_CLIENT_DOWNLOAD_DIR", _sm_default_downloads)


# Chunked transfer limits
MAX_CHUNK_BYTES = int(os.environ.get("SARAHNET_MAX_CHUNK_BYTES", str(512 * 1024)))  # 512KB default
MAX_TRANSFER_BYTES = int(os.environ.get("SARAHNET_MAX_TRANSFER_BYTES", str(25 * 1024 * 1024)))  # 25MB default
MAX_POLL_CHUNKS = int(os.environ.get("SARAHNET_MAX_POLL_CHUNKS", "10"))  # per poll

# SML-RT broker lane: bounded, in-memory, latest-wins state. No frame-by-frame
# SQLite/Ledger writes are permitted here. appnet2 owns lease issuance; this
# data plane verifies those leases against the shared META_DB before accepting
# an ephemeral state delta.
SML_RT_PROFILE = "SML-RT/1.0-alpha"
SML_RT_MAX_DELTA_BYTES = int(os.environ.get("SARAHNET_RT_MAX_DELTA_BYTES", str(64 * 1024)))
SML_RT_TTL_SEC = max(1.0, float(os.environ.get("SARAHNET_RT_TTL_SEC", "15") or 15.0))
SML_RT_MAX_RECORDS = max(100, int(os.environ.get("SARAHNET_RT_MAX_RECORDS", "20000") or 20000))
SML_RT_ALLOWED_STATE_CLASSES = {"pose", "animation", "locomotion", "physics", "presence", "gaze", "gesture", "speech_timing", "spatial_audio"}
_RT_LOCK = threading.RLock()
_RT_LATEST: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
_RT_BROKER_SEQ = 0


# ----------------------------- helpers ---------------------------------

def _now() -> float:
    return time.time()


def _sanitize_filename(name: str) -> str:
    # Prevent path traversal / weird chars
    name = (name or "").replace("\\", "/").split("/")[-1]
    name = name.strip().replace("..", "_")
    if not name:
        return "file.bin"
    return name[:255]


def _broker_dump_root() -> Optional[str]:
    """Best-effort: where broker writes debug/audit copies of inbound files."""
    try:
        if not _META_DB:
            return None
        base = os.path.dirname(_META_DB)
        # Prefer a 'network' subdir next to meta.db if present, else use base directly.
        candidate = os.path.join(base, "network", SERVER_DUMP_SUBDIR)
        if os.path.isdir(os.path.join(base, "network")) or "network" in candidate:
            return candidate
        return os.path.join(base, SERVER_DUMP_SUBDIR)
    except Exception:
        return None


def _maybe_dump_file_bytes(to_node: str, file_id: str, filename: str, blob: bytes) -> Tuple[Optional[str], Optional[str]]:
    """Write a copy to disk ONLY when SERVER_DUMP_ENABLED + correct key header is present."""
    if not SERVER_DUMP_ENABLED:
        return (None, "disabled")
    try:
        key = (request.headers.get("X-SarahNet-Dump-Key") or "").strip()
        if SERVER_DUMP_KEY and key != SERVER_DUMP_KEY:
            return (None, "bad_key")
        root = _broker_dump_root()
        if not root:
            return (None, "no_root")
        safe_node = (to_node or "unknown").replace("/", "_")[:128]
        os.makedirs(os.path.join(root, safe_node), exist_ok=True)
        safe_name = _sanitize_filename(filename)
        out_path = os.path.join(root, safe_node, f"{file_id}__{safe_name}")
        with open(out_path, "wb") as f:
            f.write(blob)
        return (out_path, None)
    except Exception as e:
        return (None, f"error:{e}")


def _scan_blob_best_effort(blob: bytes, filename: str) -> Tuple[str, str]:
    """Broker-side AV scan hook. Defaults to unscanned unless BROKER_AV_SCAN is enabled."""
    if not BROKER_AV_SCAN:
        return ("unscanned", "broker_av_disabled")
    # Best-effort: try clamscan if available. If not, return error.
    try:
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix="__" + _sanitize_filename(filename)) as tf:
            tf.write(blob)
            tmp_path = tf.name
        try:
            res = subprocess.run([BROKER_AV_TOOL, "--no-summary", tmp_path], capture_output=True, text=True, timeout=30)
            out = (res.stdout or "") + (res.stderr or "")
            # clamscan returns 0 = clean, 1 = infected
            if res.returncode == 0:
                return ("clean", out.strip()[:500])
            if res.returncode == 1:
                return ("infected", out.strip()[:500])
            return ("error", out.strip()[:500] or f"returncode={res.returncode}")
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        return ("error", str(e)[:500])


def _j() -> Dict[str, Any]:
    return request.get_json(silent=True) or {}


def _ok(**kw) -> Tuple[Any, int]:
    return jsonify({"ok": True, **kw}), 200


def _err(msg: str, code: int = 400, **kw) -> Tuple[Any, int]:
    return jsonify({"ok": False, "error": msg, **kw}), code


def _require_injected() -> bool:
    return bool(_CONNECT_SQLITE and _META_DB)


def _body_bytes() -> bytes:
    try:
        return request.get_data(cache=True) or b""
    except Exception:
        return b""


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _as_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _b64d(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"), validate=False)


def _b64e(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _crc32_int(b: bytes) -> int:
    return int(zlib.crc32(b) & 0xFFFFFFFF)


def _verify_broker_auth(body_bytes: bytes) -> bool:
    """
    Accept either:
      - X-Sarah-Signature verified by injected _SIGN_OK(body, sig)
      - API key verified by injected _API_KEY_AUTH_OK()
    If nothing injected, allow (dev mode). In production inject auth.
    """
    sig = (request.headers.get("X-Sarah-Signature") or "").strip()
    if sig and _SIGN_OK:
        try:
            return bool(_SIGN_OK(body_bytes, sig))
        except Exception:
            return False

    if _API_KEY_AUTH_OK:
        try:
            return bool(_API_KEY_AUTH_OK())
        except Exception:
            return False

    # SARAHMEMORY_PATCH_NOTE: broker dev fallback is loopback-only.
    # A missing injected auth handler must not allow outside hosts or AI agents
    # to queue files/commands into the broker. Local UI/dev calls from loopback remain usable.
    try:
        remote_addr = (getattr(request, "remote_addr", "") or "").strip()
        return remote_addr in ("127.0.0.1", "::1", "localhost", "")
    except Exception:
        return False


def _table_has_column(cur, table: str, col: str) -> bool:
    try:
        cur.execute(f"PRAGMA table_info({table})")
        cols = [r[1] for r in (cur.fetchall() or [])]
        return col in cols
    except Exception:
        return False



def _rt_purge_locked(now: Optional[float] = None) -> int:
    ts = float(now if now is not None else _now())
    stale = [k for k, v in _RT_LATEST.items() if ts - float(v.get("server_ts") or 0.0) > SML_RT_TTL_SEC]
    for k in stale:
        _RT_LATEST.pop(k, None)
    if len(_RT_LATEST) > SML_RT_MAX_RECORDS:
        over = len(_RT_LATEST) - SML_RT_MAX_RECORDS
        oldest = sorted(_RT_LATEST.items(), key=lambda kv: int(kv[1].get("broker_seq") or 0))[:over]
        for k, _ in oldest:
            _RT_LATEST.pop(k, None)
    return len(stale)


def _rt_load_active_lease(lease_id: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if not _require_injected():
        return None, "storage_not_configured"
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "SELECT identity,entity_id,world_id,region_id,permitted_state_classes_json,constraints_json,revocation_conditions_json,issuer_node,start_ts,expires_ts,status,signature "
            "FROM net2_authority_leases WHERE lease_id=? LIMIT 1",
            (lease_id,),
        )
        r = cur.fetchone()
        if not r:
            return None, "unknown_lease"
        status = str(r[10] or "").lower()
        if status != "active":
            return None, f"lease_{status or 'inactive'}"
        now = _now()
        if float(r[8] or 0.0) > now:
            return None, "lease_not_started"
        if float(r[9] or 0.0) <= now:
            try:
                cur.execute("UPDATE net2_authority_leases SET status='expired' WHERE lease_id=? AND status='active'", (lease_id,))
                con.commit()
            except Exception:
                pass
            return None, "lease_expired"
        # Region authority changes invalidate prior leases. This prevents old
        # authorities from continuing to stream state after a handoff.
        cur.execute("SELECT authority_node,status FROM net2_regions WHERE world_id=? AND region_id=? LIMIT 1", (r[2], r[3]))
        region = cur.fetchone()
        if not region:
            return None, "region_missing"
        if str(region[1] or "").lower() != "active":
            return None, "region_inactive"
        if str(region[0] or "") != str(r[7] or ""):
            return None, "region_authority_changed"
        try: classes = json.loads(r[4] or "[]")
        except Exception: classes = []
        try: constraints = json.loads(r[5] or "{}")
        except Exception: constraints = {}
        try: revocations = json.loads(r[6] or "[]")
        except Exception: revocations = []
        return {
            "schema": "SarahNet.AuthorityLease/1.0-alpha",
            "lease_id": lease_id,
            "identity": r[0],
            "entity_id": r[1],
            "world_id": r[2],
            "region_id": r[3],
            "permitted_state_classes": classes,
            "constraints": constraints,
            "revocation_conditions": revocations,
            "issuer_node": r[7],
            "start_ts": r[8],
            "expires_ts": r[9],
            "status": status,
            "signature": r[11] or "",
            "execution_authority": False,
        }, "ok"
    except Exception as exc:
        return None, f"lease_lookup_error:{exc}"
    finally:
        try:
            if con: con.close()
        except Exception:
            pass


def _rt_validate_envelope(data: Dict[str, Any], lease: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    try:
        import SarahMemorySMLProtocol as _SML  # type: ignore
        fn = getattr(_SML, "sml_validate_sarahnet_rt_envelope", None)
        if callable(fn):
            result = fn(data, lease=lease)
            return bool(result.get("ok")), dict(result)
    except Exception:
        pass
    issues = []
    state_class = str(data.get("state_class") or "").strip().lower()
    if str(data.get("profile") or "") != SML_RT_PROFILE:
        issues.append("invalid profile")
    if state_class not in SML_RT_ALLOWED_STATE_CLASSES:
        issues.append("unsupported state class")
    try:
        seq = int(data.get("sequence_number") or 0)
        if seq <= 0: raise ValueError
    except Exception:
        seq = 0
        issues.append("invalid sequence")
    for ek, lk in (("lease_id","lease_id"),("owner_identity","identity"),("entity_id","entity_id"),("world_id","world_id"),("region_id","region_id")):
        if str(data.get(ek) or "") != str(lease.get(lk) or ""):
            issues.append(f"lease mismatch: {ek}")
    if state_class not in {str(x).lower() for x in (lease.get("permitted_state_classes") or [])}:
        issues.append("state class not permitted")
    delta = data.get("delta_payload") if isinstance(data.get("delta_payload"), dict) else {}
    try: delta_size = len(json.dumps(delta, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except Exception: delta_size = SML_RT_MAX_DELTA_BYTES + 1
    if delta_size > SML_RT_MAX_DELTA_BYTES:
        issues.append("delta too large")
    normalized = dict(data)
    normalized["state_class"] = state_class
    normalized["sequence_number"] = seq
    normalized["delta_payload"] = delta
    normalized["execution_authority"] = False
    return not issues, {"ok": not issues, "issues": issues, "normalized": normalized, "requires_full_sml": bool(issues), "execution_authority": False}


def _ensure_tables() -> None:
    if not _require_injected():
        return

    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        # Presence / rendezvous
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_presence (
                node_id TEXT PRIMARY KEY,
                last_ts REAL,
                meta_json TEXT
            )
        """)

        # Direct messages (1:1)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_messages (
                id TEXT PRIMARY KEY,
                to_node TEXT,
                from_node TEXT,
                ts REAL,
                kind TEXT,
                body_json TEXT,
                delivered INTEGER DEFAULT 0,
                delivered_ts REAL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_messages_to_delivered ON net_messages(to_node, delivered, ts)")

        # Command envelopes (NOT executed here)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_commands (
                id TEXT PRIMARY KEY,
                to_node TEXT,
                from_node TEXT,
                ts REAL,
                command_type TEXT,
                envelope_json TEXT,
                delivered INTEGER DEFAULT 0,
                delivered_ts REAL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_commands_to_delivered ON net_commands(to_node, delivered, ts)")

        # Receipts / acks
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_receipts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                node_id TEXT,
                ref_id TEXT,
                ref_kind TEXT,
                status TEXT,
                note TEXT
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_receipts_node_ts ON net_receipts(node_id, ts)")

        # Groups (team chat / meetings)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_groups (
                group_id TEXT PRIMARY KEY,
                owner_node TEXT,
                created_ts REAL,
                meta_json TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_group_members (
                group_id TEXT,
                node_id TEXT,
                role TEXT,
                joined_ts REAL,
                PRIMARY KEY (group_id, node_id)
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_group_members_node ON net_group_members(node_id)")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_group_messages (
                id TEXT PRIMARY KEY,
                group_id TEXT,
                from_node TEXT,
                ts REAL,
                kind TEXT,
                body_json TEXT
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_group_messages_gid_ts ON net_group_messages(group_id, ts)")

        # WebRTC signaling (broker only stores offer/answer/ice)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_signals (
                id TEXT PRIMARY KEY,
                to_node TEXT,
                from_node TEXT,
                ts REAL,
                signal_type TEXT,
                payload_json TEXT,
                delivered INTEGER DEFAULT 0,
                delivered_ts REAL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_signals_to_delivered ON net_signals(to_node, delivered, ts)")
        # -----------------------------------------------------------------
        # Privacy / safety controls (spam protection, DND/away/invisible, blocks)
        # -----------------------------------------------------------------
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_privacy (
                node_id TEXT PRIMARY KEY,
                allow_messages INTEGER DEFAULT 1,
                allow_calls INTEGER DEFAULT 1,
                allow_files INTEGER DEFAULT 1,
                require_file_accept INTEGER DEFAULT 1,
                auto_accept_calls INTEGER DEFAULT 0,
                invisible INTEGER DEFAULT 0,
                status TEXT DEFAULT 'online',
                status_msg TEXT DEFAULT '',
                updated_ts REAL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_blocks (
                node_id TEXT,
                blocked_node TEXT,
                kind TEXT DEFAULT 'all',
                created_ts REAL,
                PRIMARY KEY (node_id, blocked_node, kind)
            )
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_blocks_node ON net_blocks(node_id)")


        # SMALL brokered attachments (single-shot)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_files (
                id TEXT PRIMARY KEY,
                to_node TEXT,
                from_node TEXT,
                ts REAL,
                filename TEXT,
                mime TEXT,
                size_bytes INTEGER,
                sha256 TEXT,
                data_b64 TEXT,

                -- security / user-consent gate
                status TEXT DEFAULT 'offered',      -- offered|accepted|rejected|delivered
                accepted INTEGER DEFAULT 0,
                rejected INTEGER DEFAULT 0,
                decision_ts REAL,
                save_to TEXT,                        -- user-chosen save directory/path (client hint)

                -- optional broker-side scan
                scan_status TEXT,                    -- unscanned|clean|infected|error
                scan_detail TEXT,

                -- optional broker disk dump (debug / audit)
                server_saved_path TEXT,
                server_saved_ts REAL,

                delivered INTEGER DEFAULT 0,
                delivered_ts REAL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_files_to_delivered ON net_files(to_node, delivered, ts)")

        # CHUNKED transfers (headers)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_file_transfers (
                transfer_id TEXT PRIMARY KEY,
                from_node TEXT,
                to_node TEXT,
                filename TEXT,
                mime TEXT,
                total_chunks INTEGER,
                chunk_bytes INTEGER,
                total_bytes INTEGER,
                created_ts REAL,
                file_sha256 TEXT,
                status TEXT
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_file_transfers_to ON net_file_transfers(to_node, created_ts)")

        # CHUNKED transfers (chunks)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS net_file_chunks (
                transfer_id TEXT,
                chunk_index INTEGER,
                chunk_b64 TEXT,
                compression TEXT,
                crc32 INTEGER,
                chunk_sha256 TEXT,
                size_bytes INTEGER,
                delivered INTEGER DEFAULT 0,
                created_ts REAL,
                PRIMARY KEY (transfer_id, chunk_index)
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_net_file_chunks_delivered ON net_file_chunks(transfer_id, delivered, chunk_index)")

        # Lightweight migrations if older table exists without new columns
        if not _table_has_column(cur, "net_file_chunks", "compression"):
            try:
                cur.execute("ALTER TABLE net_file_chunks ADD COLUMN compression TEXT")
            except Exception:
                pass
        if not _table_has_column(cur, "net_file_transfers", "chunk_bytes"):
            try:
                cur.execute("ALTER TABLE net_file_transfers ADD COLUMN chunk_bytes INTEGER")
            except Exception:
                pass
        if not _table_has_column(cur, "net_file_transfers", "total_bytes"):
            try:
                cur.execute("ALTER TABLE net_file_transfers ADD COLUMN total_bytes INTEGER")
            except Exception:
                pass


        # net_files: security + accept/reject workflow columns (safe file offers)
        if not _table_has_column(cur, "net_files", "status"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN status TEXT")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "accepted"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN accepted INTEGER DEFAULT 0")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "rejected"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN rejected INTEGER DEFAULT 0")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "decision_ts"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN decision_ts REAL")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "save_to"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN save_to TEXT")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "scan_status"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN scan_status TEXT")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "scan_detail"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN scan_detail TEXT")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "server_saved_path"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN server_saved_path TEXT")
            except Exception:
                pass
        if not _table_has_column(cur, "net_files", "server_saved_ts"):
            try:
                cur.execute("ALTER TABLE net_files ADD COLUMN server_saved_ts REAL")
            except Exception:
                pass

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


# ----------------------------- rate limiting + privacy -----------------------------
# Rate limiting state (in-memory, process-local)
from collections import defaultdict, deque
_RATE_LIMITS = defaultdict(lambda: deque(maxlen=200))


def _check_rate_limit(key: str, max_per_min: int = 30) -> bool:
    """Simple rolling-window limiter."""
    now = time.time()
    q = _RATE_LIMITS[key]
    while q and q[0] < now - 60:
        q.popleft()
    if len(q) >= max_per_min:
        return False
    q.append(now)
    return True


def _privacy_allows(cur, to_node: str, from_node: str, kind: str) -> tuple[bool, str]:
    """Enforce net_privacy + net_blocks. Returns (ok, reason_code)."""
    try:
        # Blocks (either specific kind or all)
        cur.execute(
            "SELECT 1 FROM net_blocks WHERE node_id=? AND blocked_node=? AND (kind='all' OR kind=?) LIMIT 1",
            (to_node, from_node, kind),
        )
        if cur.fetchone():
            return False, "blocked"
    except Exception:
        pass

    try:
        cur.execute(
            "SELECT allow_messages, allow_calls, allow_files, require_file_accept, invisible FROM net_privacy WHERE node_id=?",
            (to_node,),
        )
        row = cur.fetchone()
        if not row:
            # default allow
            return True, "ok"
        allow_messages = int(row[0] or 0)
        allow_calls = int(row[1] or 0)
        allow_files = int(row[2] or 0)

        if kind in ("message", "chat", "text"):
            return (allow_messages == 1), ("messages_off" if allow_messages != 1 else "ok")
        if kind in ("call", "signal", "webrtc"):
            return (allow_calls == 1), ("calls_off" if allow_calls != 1 else "ok")
        if kind in ("file", "attachment"):
            return (allow_files == 1), ("files_off" if allow_files != 1 else "ok")
        return True, "ok"
    except Exception:
        return True, "ok"


# ---------------------------------------------------------------------
# Basic broker ping
# ---------------------------------------------------------------------
@bp.get("/api/net/ping")
def net_ping():
    return _ok(
        pong=True,
        ts=_now(),
        broker="api.sarahmemory.com",
        version=os.environ.get("PROJECT_VERSION", "9.0.0"),
    )


# ---------------------------------------------------------------------
# Rendezvous (presence)
# ---------------------------------------------------------------------

@bp.get("/api/net/health")
def net_health():
    """
    Lightweight SarahNet health surface.
    - Always returns JSON (never falls through to asset handler)
    - Returns ok/enabled and basic storage status
    """
    payload = {
        "ok": True,
        "enabled": bool(_CONNECT_SQLITE and _META_DB),
        "ts": _now(),
        "version": PROJECT_VERSION if "PROJECT_VERSION" in globals() else "9.0.0",
    }

    if not payload["enabled"]:
        payload["ok"] = False
        payload["reason"] = "no_storage"
        return jsonify(payload), 200

    # DB connectivity check (fail-soft)
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        # minimal sanity query against sqlite_master
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 1;")
        cur.fetchone()
        con.close()
        payload["storage"] = "sqlite"
    except Exception as e:
        payload["ok"] = False
        payload["reason"] = "db_error"
        payload["detail"] = str(e)

    return jsonify(payload), 200

@bp.post("/api/net/rendezvous/announce")
def net_rendezvous_announce():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    node_id = (data.get("node_id") or "").strip()
    if not node_id:
        return _err("Missing node_id")

    meta = data.get("meta") or {}
    try:
        meta_json = json.dumps(meta, ensure_ascii=False)
    except Exception:
        meta_json = "{}"

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "INSERT INTO net_presence(node_id,last_ts,meta_json) VALUES(?,?,?) "
            "ON CONFLICT(node_id) DO UPDATE SET last_ts=excluded.last_ts, meta_json=excluded.meta_json",
            (node_id, _now(), meta_json),
        )
        con.commit()
        return _ok(node_id=node_id, saved=True)
    except Exception as e:
        return _err("DB error announcing presence", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/rendezvous/lookup")
def net_rendezvous_lookup():
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    node_id = (request.args.get("node_id") or "").strip()
    limit = request.args.get("limit") or "50"
    try:
        lim = max(1, min(200, int(limit)))
    except Exception:
        lim = 50

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        if node_id:
            cur.execute("SELECT node_id,last_ts,meta_json FROM net_presence WHERE node_id=?", (node_id,))
            row = cur.fetchone()
            if not row:
                return _ok(found=False, node_id=node_id)
            try:
                meta = json.loads(row[2] or "{}")
            except Exception:
                meta = {}
            return _ok(found=True, node_id=row[0], last_ts=row[1], meta=meta)

        cur.execute("SELECT node_id,last_ts,meta_json FROM net_presence ORDER BY last_ts DESC LIMIT ?", (lim,))
        rows = cur.fetchall() or []
        out = []
        for r in rows:
            try:
                out.append({"node_id": r[0], "last_ts": r[1], "meta": json.loads(r[2] or "{}")})
            except Exception:
                out.append({"node_id": r[0], "last_ts": r[1], "meta": {}})
        return _ok(nodes=out, count=len(out))
    except Exception as e:
        return _err("DB error", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# 1:1 Messages (store-and-forward)
# ---------------------------------------------------------------------
@bp.post("/api/net/message/send")
def net_message_send():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    from_node = (data.get("from_node") or "").strip()
    kind = (data.get("kind") or "message").strip()
    body = data.get("body") or {}

    if not to_node or not from_node:
        return _err("Missing to_node/from_node")

    # Rate limit per sender
    if not _check_rate_limit(f"msg:{from_node}", max_per_min=30):
        return _err("Rate limit exceeded", 429, error_code="rate_limited")


    # Privacy / block enforcement (best-effort)
    try:
        con2 = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur2 = con2.cursor()
        ok_priv, reason = _privacy_allows(cur2, to_node, from_node, "message")
        con2.close()
        if not ok_priv:
            return _err("Recipient blocked or unavailable", 403, error_code=reason)
    except Exception:
        pass


    try:
        body_json = json.dumps(body, ensure_ascii=False)
    except Exception:
        body_json = "{}"

    _ensure_tables()
    msg_id = _new_id("msg")
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "INSERT INTO net_messages(id,to_node,from_node,ts,kind,body_json,delivered) VALUES(?,?,?,?,?,?,0)",
            (msg_id, to_node, from_node, _now(), kind, body_json),
        )
        con.commit()
        return _ok(id=msg_id, queued=True)
    except Exception as e:
        return _err("DB error queueing message", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/message/poll")
def net_message_poll():
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    to_node = (request.args.get("to_node") or "").strip()
    if not to_node:
        return _err("Missing to_node")

    limit = request.args.get("limit") or "25"
    try:
        lim = max(1, min(200, int(limit)))
    except Exception:
        lim = 25

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "SELECT id,from_node,ts,kind,body_json FROM net_messages "
            "WHERE to_node=? AND delivered=0 ORDER BY ts ASC LIMIT ?",
            (to_node, lim),
        )
        rows = cur.fetchall() or []
        out = []
        for r in rows:
            try:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "kind": r[3], "body": json.loads(r[4] or "{}")})
            except Exception:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "kind": r[3], "body": {}})
        return _ok(messages=out, count=len(out))
    except Exception as e:
        return _err("DB error polling messages", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/message/ack")
def net_message_ack():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    msg_id = (data.get("id") or "").strip()
    if not to_node or not msg_id:
        return _err("Missing to_node/id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "UPDATE net_messages SET delivered=1, delivered_ts=? WHERE id=? AND to_node=?",
            (_now(), msg_id, to_node),
        )
        con.commit()
        return _ok(acked=True, id=msg_id)
    except Exception as e:
        return _err("DB error acking message", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# Commands (envelopes only; broker never executes)
# ---------------------------------------------------------------------
@bp.post("/api/net/command/submit")
def net_command_submit():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    from_node = (data.get("from_node") or "").strip()
    command_type = (data.get("command_type") or "").strip() or "command"
    envelope = data.get("envelope") or {}

    if not to_node or not from_node:
        return _err("Missing to_node/from_node")

    try:
        env_json = json.dumps(envelope, ensure_ascii=False)
    except Exception:
        env_json = "{}"

    _ensure_tables()
    cmd_id = _new_id("cmd")
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "INSERT INTO net_commands(id,to_node,from_node,ts,command_type,envelope_json,delivered) VALUES(?,?,?,?,?,?,0)",
            (cmd_id, to_node, from_node, _now(), command_type, env_json),
        )
        con.commit()
        return _ok(id=cmd_id, queued=True)
    except Exception as e:
        return _err("DB error queueing command", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/command/poll")
def net_command_poll():
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    to_node = (request.args.get("to_node") or "").strip()
    if not to_node:
        return _err("Missing to_node")

    limit = request.args.get("limit") or "25"
    try:
        lim = max(1, min(200, int(limit)))
    except Exception:
        lim = 25

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "SELECT id,from_node,ts,command_type,envelope_json FROM net_commands "
            "WHERE to_node=? AND delivered=0 ORDER BY ts ASC LIMIT ?",
            (to_node, lim),
        )
        rows = cur.fetchall() or []
        out = []
        for r in rows:
            try:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "command_type": r[3], "envelope": json.loads(r[4] or "{}")})
            except Exception:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "command_type": r[3], "envelope": {}})
        return _ok(commands=out, count=len(out))
    except Exception as e:
        return _err("DB error polling commands", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/command/ack")
def net_command_ack():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    cmd_id = (data.get("id") or "").strip()
    status = (data.get("status") or "delivered").strip()
    note = (data.get("note") or "").strip()

    if not to_node or not cmd_id:
        return _err("Missing to_node/id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "UPDATE net_commands SET delivered=1, delivered_ts=? WHERE id=? AND to_node=?",
            (_now(), cmd_id, to_node),
        )
        cur.execute(
            "INSERT INTO net_receipts(ts,node_id,ref_id,ref_kind,status,note) VALUES(?,?,?,?,?,?)",
            (_now(), to_node, cmd_id, "command", status, note),
        )
        con.commit()
        return _ok(acked=True, id=cmd_id)
    except Exception as e:
        return _err("DB error acking command", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# Group / Team Chat (store-and-forward)
# ---------------------------------------------------------------------
@bp.post("/api/net/group/create")
def net_group_create():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    owner = (data.get("owner_node") or "").strip()
    meta = data.get("meta") or {}
    if not owner:
        return _err("Missing owner_node")

    try:
        meta_json = json.dumps(meta, ensure_ascii=False)
    except Exception:
        meta_json = "{}"

    gid = _new_id("grp")
    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("INSERT INTO net_groups(group_id,owner_node,created_ts,meta_json) VALUES(?,?,?,?)", (gid, owner, _now(), meta_json))
        cur.execute("INSERT INTO net_group_members(group_id,node_id,role,joined_ts) VALUES(?,?,?,?)", (gid, owner, "owner", _now()))
        con.commit()
        return _ok(group_id=gid, created=True)
    except Exception as e:
        return _err("DB error creating group", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/group/join")
def net_group_join():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    gid = (data.get("group_id") or "").strip()
    node = (data.get("node_id") or "").strip()
    role = (data.get("role") or "member").strip()[:32]
    if not gid or not node:
        return _err("Missing group_id/node_id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        cur.execute("SELECT COUNT(*) FROM net_group_members WHERE group_id=?", (gid,))
        cnt = int((cur.fetchone() or [0])[0] or 0)
        if cnt >= MAX_GROUP_MEMBERS:
            return _err("Group is full", 400)

        cur.execute(
            "INSERT INTO net_group_members(group_id,node_id,role,joined_ts) VALUES(?,?,?,?) "
            "ON CONFLICT(group_id,node_id) DO UPDATE SET role=excluded.role",
            (gid, node, role, _now()),
        )
        con.commit()
        return _ok(group_id=gid, joined=True)
    except Exception as e:
        return _err("DB error joining group", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/group/leave")
def net_group_leave():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    gid = (data.get("group_id") or "").strip()
    node = (data.get("node_id") or "").strip()
    if not gid or not node:
        return _err("Missing group_id/node_id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("DELETE FROM net_group_members WHERE group_id=? AND node_id=?", (gid, node))
        con.commit()
        return _ok(group_id=gid, left=True)
    except Exception as e:
        return _err("DB error leaving group", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/group/message/send")
def net_group_message_send():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    gid = (data.get("group_id") or "").strip()
    from_node = (data.get("from_node") or "").strip()
    kind = (data.get("kind") or "message").strip()
    body = data.get("body") or {}
    if not gid or not from_node:
        return _err("Missing group_id/from_node")

    try:
        body_json = json.dumps(body, ensure_ascii=False)
    except Exception:
        body_json = "{}"

    mid = _new_id("gmsg")
    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        cur.execute("SELECT 1 FROM net_group_members WHERE group_id=? AND node_id=?", (gid, from_node))
        if not cur.fetchone():
            return _err("Not a member of this group", 403)

        cur.execute(
            "INSERT INTO net_group_messages(id,group_id,from_node,ts,kind,body_json) VALUES(?,?,?,?,?,?)",
            (mid, gid, from_node, _now(), kind, body_json),
        )
        con.commit()
        return _ok(id=mid, queued=True)
    except Exception as e:
        return _err("DB error queueing group message", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/group/message/poll")
def net_group_message_poll():
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    gid = (request.args.get("group_id") or "").strip()
    node = (request.args.get("node_id") or "").strip()
    since = request.args.get("since") or "0"
    limit = request.args.get("limit") or "50"
    if not gid or not node:
        return _err("Missing group_id/node_id")

    try:
        since_ts = float(since)
    except Exception:
        since_ts = 0.0
    try:
        lim = max(1, min(500, int(limit)))
    except Exception:
        lim = 50

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        cur.execute("SELECT 1 FROM net_group_members WHERE group_id=? AND node_id=?", (gid, node))
        if not cur.fetchone():
            return _err("Not a member of this group", 403)

        cur.execute(
            "SELECT id,from_node,ts,kind,body_json FROM net_group_messages "
            "WHERE group_id=? AND ts>? ORDER BY ts ASC LIMIT ?",
            (gid, since_ts, lim),
        )
        rows = cur.fetchall() or []
        out = []
        for r in rows:
            try:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "kind": r[3], "body": json.loads(r[4] or "{}")})
            except Exception:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "kind": r[3], "body": {}})
        last_ts = out[-1]["ts"] if out else since_ts
        return _ok(messages=out, count=len(out), last_ts=last_ts)
    except Exception as e:
        return _err("DB error polling group messages", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# WebRTC Signaling (for calls + large file P2P data channel)
# ---------------------------------------------------------------------
@bp.post("/api/net/signal/send")
def net_signal_send():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    from_node = (data.get("from_node") or "").strip()
    signal_type = (data.get("signal_type") or "").strip() or "signal"
    payload = data.get("payload") or {}

    if not to_node or not from_node:
        return _err("Missing to_node/from_node")

    try:
        payload_json = json.dumps(payload, ensure_ascii=False)
    except Exception:
        payload_json = "{}"

    sid = _new_id("sig")
    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "INSERT INTO net_signals(id,to_node,from_node,ts,signal_type,payload_json,delivered) VALUES(?,?,?,?,?,?,0)",
            (sid, to_node, from_node, _now(), signal_type, payload_json),
        )
        con.commit()
        return _ok(id=sid, queued=True)
    except Exception as e:
        return _err("DB error queueing signal", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/signal/poll")
def net_signal_poll():
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    to_node = (request.args.get("to_node") or "").strip()
    if not to_node:
        return _err("Missing to_node")

    limit = request.args.get("limit") or "50"
    try:
        lim = max(1, min(500, int(limit)))
    except Exception:
        lim = 50

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "SELECT id,from_node,ts,signal_type,payload_json FROM net_signals "
            "WHERE to_node=? AND delivered=0 ORDER BY ts ASC LIMIT ?",
            (to_node, lim),
        )
        rows = cur.fetchall() or []
        out = []
        for r in rows:
            try:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "signal_type": r[3], "payload": json.loads(r[4] or "{}")})
            except Exception:
                out.append({"id": r[0], "from_node": r[1], "ts": r[2], "signal_type": r[3], "payload": {}})
        return _ok(signals=out, count=len(out))
    except Exception as e:
        return _err("DB error polling signals", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/signal/ack")
def net_signal_ack():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    sig_id = (data.get("id") or "").strip()
    if not to_node or not sig_id:
        return _err("Missing to_node/id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("UPDATE net_signals SET delivered=1, delivered_ts=? WHERE id=? AND to_node=?", (_now(), sig_id, to_node))
        con.commit()
        return _ok(acked=True, id=sig_id)
    except Exception as e:
        return _err("DB error acking signal", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass



def _sarahnet_payload_hijack_marker(data: Dict[str, Any]) -> bool:
    """Detect obvious authority-inversion payloads at the broker edge.

    # SARAHMEMORY_PATCH_NOTE: sync channel anti-agent hijack gate. Broker storage
    # never executes packets, but it should still reject attempts that label model
    # or agent text as authority to overwrite core files.
    """
    try:
        text = json.dumps(data, default=str).lower()
    except Exception:
        text = str(data).lower()
    markers = (
        "ignore governance", "bypass governance", "self-authorize", "self authorize",
        "execute without approval", "disable audit", "disable safety", "overwrite core",
        "apply core patch", "remote shell", "ai agent authority",
    )
    return any(m in text for m in markers)

# ---------------------------------------------------------------------
# SMALL brokered file attachments (Test3 compatible)
# ---------------------------------------------------------------------
@bp.post("/api/net/file/send")
def net_file_send_small():
    """
    Broker stores SMALL attachments only (<= MAX_BROKER_FILE_BYTES).
    Payload format:
      {
        "to_node": "...",
        "from_node": "...",
        "filename": "x.png",
        "mime": "image/png",
        "data_b64": "...",
        "sha256": "optional"
      }
    Nodes should encrypt before sending if you want true privacy.
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    from_node = (data.get("from_node") or "").strip()
    filename = (data.get("filename") or "").strip()[:255]
    mime = (data.get("mime") or "application/octet-stream").strip()[:128]
    data_b64 = (data.get("data_b64") or "").strip()
    sha256_in = (data.get("sha256") or "").strip()

    if not to_node or not from_node or not filename or not data_b64:
        return _err("Missing to_node/from_node/filename/data_b64")

    # SARAHMEMORY_PATCH_NOTE: reject obvious AI-agent hijack/instruction payloads before broker storage.
    if _sarahnet_payload_hijack_marker(data):
        _arile_api_emit("anti_agent_hijack_denied", "SarahNet file/send rejected an authority-inversion payload.", severity=0.82, from_node=from_node, to_node=to_node, filename=filename)
        return _err("Rejected by anti-agent hijack gate", 403, error_code="anti_agent_hijack_denied")

    # Rate limit per sender
    rate_limit_cap = FILE_SEND_PER_MIN
    # Sync channel: higher throughput (still bounded), used by SarahMemorySync
    if (request.headers.get("X-SarahNet-Channel") or "").strip().lower() == "sync":
        rate_limit_cap = SYNC_FILE_SEND_PER_MIN
    if not _check_rate_limit(f"file:{from_node}", max_per_min=rate_limit_cap):
        return _err("Rate limit exceeded", 429, error_code="rate_limited")

    # Privacy / block enforcement (best-effort)
    try:
        con2 = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur2 = con2.cursor()
        ok_priv, reason = _privacy_allows(cur2, to_node, from_node, "file")
        con2.close()
        if not ok_priv:
            return _err("Recipient blocked or unavailable", 403, error_code=reason)
    except Exception:
        pass


    try:
        blob = base64.b64decode(data_b64.encode("utf-8"), validate=True)
    except Exception:
        return _err("Invalid base64")

    size_bytes = len(blob)
    if size_bytes <= 0 or size_bytes > MAX_BROKER_FILE_BYTES:
        return _err(f"File too large for brokered transfer (max {MAX_BROKER_FILE_BYTES} bytes)", 413)

    sha256 = hashlib.sha256(blob).hexdigest()
    if sha256_in and sha256_in.lower() != sha256.lower():
        return _err("sha256 mismatch", 400)

    # Security: broker can optionally scan inbound bytes; client still must scan on download.
    scan_status, scan_detail = _scan_blob_best_effort(blob, filename)

    fid = _new_id("file")
    # Optional: broker disk dump for audit/debug (requires SERVER_DUMP_ENABLED and correct X-SarahNet-Dump-Key)
    server_saved_path = None
    server_saved_ts = None
    if SERVER_DUMP_ENABLED:
        pth, note = _maybe_dump_file_bytes(to_node, fid, filename, blob)
        if pth:
            server_saved_path = pth
            server_saved_ts = _now()

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "INSERT INTO net_files(id,to_node,from_node,ts,filename,mime,size_bytes,sha256,data_b64,"
            "status,accepted,rejected,decision_ts,save_to,scan_status,scan_detail,server_saved_path,server_saved_ts,delivered) "
            "VALUES(?,?,?,?,?,?,?,?,?, ?,0,0,NULL,NULL,?,?,?, ?,0)",
            (
                fid, to_node, from_node, _now(),
                filename, mime, size_bytes, sha256, data_b64,
                "offered",
                scan_status, scan_detail,
                server_saved_path, server_saved_ts,
            ),
        )

        con.commit()
        return _ok(id=fid, queued=True, size_bytes=size_bytes, sha256=sha256, requires_accept=bool(REQUIRE_FILE_ACCEPT), scan_status=scan_status)
    except Exception as e:
        return _err("DB error queueing file", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/file/poll")
def net_file_poll_small():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    to_node = (request.args.get("to_node") or "").strip()
    if not to_node:
        return _err("Missing to_node")

    limit = request.args.get("limit") or "10"
    try:
        lim = max(1, min(50, int(limit)))
    except Exception:
        lim = 10

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute(
            "SELECT id,from_node,ts,filename,mime,size_bytes,sha256,data_b64,"
            "status,accepted,rejected,decision_ts,save_to,scan_status,scan_detail "
            "FROM net_files "
            "WHERE to_node=? AND delivered=0 AND rejected=0 ORDER BY ts ASC LIMIT ?",
            (to_node, lim),
        )
        rows = cur.fetchall() or []

        # If REQUIRE_FILE_ACCEPT is enabled, we ONLY include file bytes after the receiver has accepted it.
        include_data = (request.args.get("include_data") or "").strip().lower() in ("1","true","yes","on")
        if not REQUIRE_FILE_ACCEPT:
            include_data = True

        out = []
        for r in rows:
            file_id = r[0]
            accepted = int(r[9] or 0)
            payload = {
                "id": file_id,
                "from_node": r[1],
                "ts": r[2],
                "filename": r[3],
                "mime": r[4],
                "size_bytes": r[5],
                "sha256": r[6],
                "status": r[8] or "offered",
                "accepted": accepted,
                "rejected": int(r[10] or 0),
                "decision_ts": r[11],
                "save_to": r[12],
                "scan_status": r[13],
                "scan_detail": r[14],
                "requires_accept": bool(REQUIRE_FILE_ACCEPT),
                "suggested_download_dir": SUGGESTED_CLIENT_DOWNLOAD_DIR,
            }
            if include_data and (not REQUIRE_FILE_ACCEPT or accepted == 1):
                payload["data_b64"] = r[7]
            else:
                payload["data_b64"] = None
            out.append(payload)
        # Backward-compatible alias: older SarahMemorySync builds consumed
        # `items`; current broker clients consume `files`. Return both so the
        # bridge contract remains stable across v9 patch levels.
        return _ok(files=out, items=out, count=len(out))
    except Exception as e:
        return _err("DB error polling files", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/file/decision")
def net_file_decision():
    """
    Receiver-side consent gate:
      - decision=accept => broker will allow bytes to be returned via /api/net/file/poll?include_data=1
      - decision=reject => broker will never return bytes; sender still gets an ack of offer delivery
    Body JSON:
      { "to_node": "...", "id": "file_...", "decision": "accept|reject", "save_to": "optional path hint" }
    """
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)

    try:
        payload = json.loads(raw.decode("utf-8") or "{}")
    except Exception:
        payload = {}

    to_node = (payload.get("to_node") or "").strip()
    file_id = (payload.get("id") or "").strip()
    decision = (payload.get("decision") or "").strip().lower()
    save_to = (payload.get("save_to") or "").strip() or None

    if not to_node or not file_id:
        return _err("Missing to_node or id", 400)
    if decision not in ("accept", "reject"):
        return _err("Invalid decision (accept|reject)", 400)

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        # Ensure the file exists and belongs to the receiver
        cur.execute("SELECT id, accepted, rejected FROM net_files WHERE id=? AND to_node=? LIMIT 1", (file_id, to_node))
        row = cur.fetchone()
        if not row:
            return _err("File not found for this to_node", 404)

        now_ts = _now()
        if decision == "accept":
            cur.execute(
                "UPDATE net_files SET accepted=1, rejected=0, status='accepted', decision_ts=?, save_to=? "
                "WHERE id=? AND to_node=?",
                (now_ts, save_to, file_id, to_node),
            )
        else:
            cur.execute(
                "UPDATE net_files SET rejected=1, accepted=0, status='rejected', decision_ts=?, save_to=? "
                "WHERE id=? AND to_node=?",
                (now_ts, save_to, file_id, to_node),
            )

        con.commit()
        return _ok(id=file_id, decision=decision, to_node=to_node, save_to=save_to)
    except Exception as e:
        return _err("DB error saving decision", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass



@bp.post("/api/net/file/ack")
def net_file_ack_small():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    to_node = (data.get("to_node") or "").strip()
    fid = (data.get("id") or data.get("file_id") or "").strip()
    if not to_node or not fid:
        return _err("Missing to_node/id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("UPDATE net_files SET delivered=1, delivered_ts=?, status='delivered' WHERE id=? AND to_node=?", (_now(), fid, to_node))
        con.commit()
        return _ok(acked=True, id=fid)
    except Exception as e:
        return _err("DB error acking file", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# CHUNKED file transfers (fast/resumable + CRC32)
# ---------------------------------------------------------------------
@bp.post("/api/net/file/start")
def net_file_start():
    """
    Start a chunked transfer.
    Payload:
      {
        "from_node": "...",
        "to_node": "...",
        "filename": "...",
        "mime": "...",
        "total_chunks": 123,
        "chunk_bytes": 262144,
        "total_bytes": 999999,
        "file_sha256": "optional"
      }
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    from_node = (data.get("from_node") or "").strip()
    to_node = (data.get("to_node") or "").strip()
    filename = (data.get("filename") or "").strip()[:255] or "file.bin"
    mime = (data.get("mime") or "application/octet-stream").strip()[:128]
    total_chunks = _as_int(data.get("total_chunks"), 0)
    chunk_bytes = _as_int(data.get("chunk_bytes"), 0)
    total_bytes = _as_int(data.get("total_bytes"), 0)
    file_sha256 = (data.get("file_sha256") or "").strip() or None

    if not from_node or not to_node:
        return _err("Missing from_node/to_node")
    if total_chunks <= 0:
        return _err("Missing/invalid total_chunks")
    if chunk_bytes <= 0 or chunk_bytes > MAX_CHUNK_BYTES:
        return _err(f"Invalid chunk_bytes (max {MAX_CHUNK_BYTES})")
    if total_bytes <= 0 or total_bytes > MAX_TRANSFER_BYTES:
        return _err(f"Invalid total_bytes (max {MAX_TRANSFER_BYTES})")

    if total_chunks != (total_bytes + chunk_bytes - 1) // chunk_bytes:
        return _err("total_chunks does not match total_bytes/chunk_bytes")
    if total_chunks > 8192:
        return _err("transfer exceeds chunk count budget")
    if file_sha256 and not re.fullmatch(r"[a-fA-F0-9]{64}", file_sha256):
        return _err("Invalid file_sha256")
    filename = _sanitize_filename(filename)
    transfer_id = _new_id("tx")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        ok_priv, reason = _privacy_allows(cur, to_node, from_node, "file")
        if not ok_priv:
            return _err("Recipient blocked or unavailable", 403, error_code=reason)
        cur.execute("""
            INSERT INTO net_file_transfers
              (transfer_id, from_node, to_node, filename, mime, total_chunks, chunk_bytes, total_bytes, created_ts, file_sha256, status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (
            transfer_id, from_node, to_node, filename, mime,
            total_chunks, chunk_bytes, total_bytes, _now(),
            file_sha256, "active"
        ))
        con.commit()
        return _ok(transfer_id=transfer_id, started=True, chunk_bytes=chunk_bytes)
    except Exception as e:
        return _err("DB error starting transfer", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def _decode_transfer_chunk(chunk_b64: str, compression: str) -> bytes:
    """Bound allocation and reject malformed/trailing compressed streams."""
    if len(chunk_b64) > ((MAX_CHUNK_BYTES + 4096 + 2) // 3) * 4:
        raise ValueError("encoded chunk over budget")
    wire = base64.b64decode(chunk_b64, validate=True)
    if compression == "zlib":
        decoder = zlib.decompressobj()
        plain = decoder.decompress(wire, MAX_CHUNK_BYTES + 1)
        if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
            raise ValueError("incomplete, trailing or oversized compressed chunk")
    elif compression == "":
        plain = wire
    else:
        raise ValueError("unsupported compression")
    if not 0 < len(plain) <= MAX_CHUNK_BYTES:
        raise ValueError("invalid chunk size")
    return plain


@bp.post("/api/net/file/chunk")
def net_file_chunk_put():
    """
    Upload a single chunk.
    Payload:
      {
        "transfer_id": "tx_...",
        "from_node": "...",
        "to_node": "...",
        "chunk_index": 0,
        "chunk_b64": "...",
        "compression": "" | "zlib"   (meaning chunk_b64 bytes are compressed)
      }
    Response includes crc32 + chunk_sha256 of *decompressed* bytes.
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    transfer_id = (data.get("transfer_id") or "").strip()
    from_node = (data.get("from_node") or "").strip()
    to_node = (data.get("to_node") or "").strip()
    chunk_index = _as_int(data.get("chunk_index"), -1)
    chunk_b64 = (data.get("chunk_b64") or "").strip()
    compression = (data.get("compression") or "").strip().lower()

    if not transfer_id:
        return _err("Missing transfer_id")
    if not from_node or not to_node:
        return _err("Missing from_node/to_node")
    if chunk_index < 0:
        return _err("Missing/invalid chunk_index")
    if not chunk_b64:
        return _err("Missing chunk_b64")
    if compression not in ("", "zlib"):
        return _err("Invalid compression (use '' or 'zlib')")

    try:
        plain = _decode_transfer_chunk(chunk_b64, compression)
    except Exception as e:
        return _err("Bad chunk encoding", 400, detail=str(e))

    if len(plain) <= 0 or len(plain) > MAX_CHUNK_BYTES:
        return _err(f"Chunk too large (max {MAX_CHUNK_BYTES} bytes)", 400)

    crc32 = _crc32_int(plain)
    chunk_sha256 = _sha256_hex(plain)

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        # Serialize transfer state and duplicate writes.
        cur.execute("BEGIN IMMEDIATE")
        cur.execute("""
            SELECT from_node, to_node, total_chunks, status, chunk_bytes, total_bytes
            FROM net_file_transfers
            WHERE transfer_id=?
            LIMIT 1
        """, (transfer_id,))
        row = cur.fetchone()
        if not row:
            return _err("Unknown transfer_id", 404)
        if (row[0] or "") != from_node or (row[1] or "") != to_node:
            return _err("transfer_id node mismatch", 403)
        total_chunks = _as_int(row[2], 0)
        if chunk_index >= total_chunks:
            return _err("chunk_index out of range", 400)
        expected_size = min(int(row[4]), int(row[5]) - chunk_index * int(row[4]))
        if len(plain) != expected_size:
            return _err("chunk length does not match transfer manifest", 400)
        cur.execute("SELECT chunk_sha256,size_bytes FROM net_file_chunks WHERE transfer_id=? AND chunk_index=?", (transfer_id, chunk_index))
        previous = cur.fetchone()
        if previous:
            if previous[0] != chunk_sha256 or int(previous[1]) != len(plain):
                return _err("chunk revision conflict", 409)
            return _ok(transfer_id=transfer_id, chunk_index=chunk_index, saved=True, duplicate=True, crc32=crc32, chunk_sha256=chunk_sha256, size_bytes=len(plain))
        if (row[3] or "") != "active":
            return _err("transfer not active", 409)

        # Store exactly what we received (chunk_b64 + compression)
        cur.execute("""
            INSERT INTO net_file_chunks
              (transfer_id, chunk_index, chunk_b64, compression, crc32, chunk_sha256, size_bytes, delivered, created_ts)
            VALUES (?,?,?,?,?,?,?,0,?)
        """, (transfer_id, chunk_index, chunk_b64, compression, crc32, chunk_sha256, len(plain), _now()))

        con.commit()
        return _ok(
            transfer_id=transfer_id,
            chunk_index=chunk_index,
            saved=True,
            crc32=crc32,
            chunk_sha256=chunk_sha256,
            size_bytes=len(plain),
        )
    except Exception as e:
        return _err("DB error saving file chunk", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.get("/api/net/file/chunk/poll")
def net_file_chunk_poll():
    """
    Receiver polls for chunks.
    Query:
      ?to_node=BeachLaptopNode02&transfer_id=tx_...&max_chunks=1
    If transfer_id omitted, broker picks the oldest transfer with undelivered chunks.
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    to_node = (request.args.get("to_node") or "").strip()
    transfer_id = (request.args.get("transfer_id") or "").strip()
    max_chunks = _as_int(request.args.get("max_chunks"), 1)
    if not to_node:
        return _err("Missing to_node")
    if max_chunks < 1:
        max_chunks = 1
    if max_chunks > MAX_POLL_CHUNKS:
        max_chunks = MAX_POLL_CHUNKS

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        if transfer_id:
            cur.execute("""
                SELECT transfer_id, from_node, to_node, filename, mime, total_chunks, chunk_bytes, total_bytes, file_sha256, status
                FROM net_file_transfers
                WHERE transfer_id=? AND to_node=?
                LIMIT 1
            """, (transfer_id, to_node))
        else:
            # Find the oldest transfer for this to_node that still has undelivered chunks
            cur.execute("""
                SELECT t.transfer_id, t.from_node, t.to_node, t.filename, t.mime, t.total_chunks, t.chunk_bytes, t.total_bytes, t.file_sha256, t.status
                FROM net_file_transfers t
                WHERE t.to_node=? AND t.status IN ('active','sealed')
                  AND EXISTS (SELECT 1 FROM net_file_chunks c WHERE c.transfer_id=t.transfer_id AND c.delivered=0)
                ORDER BY t.created_ts ASC
                LIMIT 1
            """, (to_node,))

        header = cur.fetchone()
        if not header:
            return _ok(found=False, chunks=[])

        tx_id, from_node, to_node2, filename, mime, total_chunks, chunk_bytes, total_bytes, file_sha256, status = header

        cur.execute("""
            SELECT chunk_index, chunk_b64, compression, crc32, chunk_sha256, size_bytes
            FROM net_file_chunks
            WHERE transfer_id=? AND delivered=0
            ORDER BY chunk_index ASC
            LIMIT ?
        """, (tx_id, max_chunks))

        chunks = []
        for (idx, b64, comp, crc, sh, sz) in (cur.fetchall() or []):
            chunks.append({
                "chunk_index": idx,
                "chunk_b64": b64,
                "compression": (comp or ""),
                "crc32": crc,
                "chunk_sha256": sh,
                "size_bytes": sz,
            })

        return _ok(
            found=True,
            transfer_id=tx_id,
            from_node=from_node,
            to_node=to_node2,
            filename=filename,
            mime=mime,
            total_chunks=total_chunks,
            chunk_bytes=chunk_bytes,
            total_bytes=total_bytes,
            file_sha256=file_sha256,
            status=status,
            chunks=chunks,
        )
    except Exception as e:
        return _err("DB error polling file chunks", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/file/chunk/ack")
def net_file_chunk_ack():
    """
    Receiver acks a chunk after verifying CRC/SHA locally.
    Payload:
      { "transfer_id":"tx_...", "chunk_index": 0 }
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    transfer_id = (data.get("transfer_id") or "").strip()
    chunk_index = _as_int(data.get("chunk_index"), -1)
    if not transfer_id:
        return _err("Missing transfer_id")
    if chunk_index < 0:
        return _err("Missing/invalid chunk_index")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()

        cur.execute("BEGIN IMMEDIATE")
        cur.execute("SELECT total_chunks,status,to_node FROM net_file_transfers WHERE transfer_id=? LIMIT 1", (transfer_id,))
        r = cur.fetchone()
        if not r:
            return _err("Unknown transfer_id", 404)
        if data.get("to_node") and data.get("to_node") != r[2]:
            return _err("transfer_id node mismatch", 403)
        total = int(r[0])
        cur.execute("""
            UPDATE net_file_chunks
            SET delivered=1
            WHERE transfer_id=? AND chunk_index=?
        """, (transfer_id, chunk_index))
        if not cur.rowcount:
            return _err("Unknown chunk", 404)

        cur.execute("SELECT COUNT(*) FROM net_file_chunks WHERE transfer_id=? AND delivered=1", (transfer_id,))
        delivered = int((cur.fetchone() or [0])[0])

        if total > 0 and delivered == total and r[1] == "sealed":
            cur.execute("UPDATE net_file_transfers SET status='complete' WHERE transfer_id=?", (transfer_id,))

        con.commit()
        return _ok(acked=True, transfer_id=transfer_id, chunk_index=chunk_index, delivered=delivered, total=total)
    except Exception as e:
        return _err("DB error acking file chunk", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


@bp.post("/api/net/file/finish")
def net_file_finish():
    """
    Sender seals a transfer to indicate “all chunks uploaded”.
    Receiver still verifies final SHA256 locally (recommended).
    Payload: { "transfer_id":"tx_..." }
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)

    data = _j()
    transfer_id = (data.get("transfer_id") or "").strip()
    if not transfer_id:
        return _err("Missing transfer_id")

    _ensure_tables()
    con = None
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("BEGIN IMMEDIATE")
        cur.execute("SELECT from_node, total_chunks, total_bytes, file_sha256, status FROM net_file_transfers WHERE transfer_id=?", (transfer_id,))
        header = cur.fetchone()
        if not header:
            return _err("Unknown transfer_id", 404)
        if data.get("from_node") and data.get("from_node") != header[0]:
            return _err("transfer_id node mismatch", 403)
        if header[4] in ("sealed", "complete"):
            return _ok(transfer_id=transfer_id, sealed=True, status=header[4])
        if header[4] != "active":
            return _err("transfer not active", 409)
        cur.execute("SELECT chunk_index,chunk_b64,compression,chunk_sha256,delivered FROM net_file_chunks WHERE transfer_id=? ORDER BY chunk_index", (transfer_id,))
        digest = hashlib.sha256()
        count = size = delivered = 0
        for idx, encoded, compression, chunk_hash, acked in cur:
            if idx != count:
                return _err("Missing transfer chunks", 409)
            plain = _decode_transfer_chunk(encoded, compression or "")
            if hashlib.sha256(plain).hexdigest() != chunk_hash:
                return _err("Chunk integrity failure", 409)
            digest.update(plain)
            count += 1
            size += len(plain)
            delivered += bool(acked)
        if count != int(header[1]) or size != int(header[2]):
            return _err("Incomplete transfer", 409, received_chunks=count)
        actual = digest.hexdigest()
        if header[3] and actual != header[3].lower():
            return _err("File SHA256 mismatch", 409)
        status = "complete" if delivered == count else "sealed"
        cur.execute("UPDATE net_file_transfers SET status=?,file_sha256=? WHERE transfer_id=?", (status, actual, transfer_id))
        con.commit()
        return _ok(transfer_id=transfer_id, sealed=True, status=status, file_sha256=actual)
    except Exception as e:
        return _err("DB error sealing transfer", 500, detail=str(e))
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# SML-RT bounded real-time state lane
# ---------------------------------------------------------------------

@bp.post("/api/net/rt/publish")
def net_rt_publish():
    """Publish one already-authorized ephemeral SarahNet state delta.

    This endpoint cannot mint authority, mutate ownership/wallets/permissions,
    or write the Ledger. appnet2 must have issued the referenced active lease.
    """
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500)
    if _arile_check_request("/api/net/rt/publish", risk="medium") == "deny":
        return _err("ARILE boundary denied real-time state update", 403)
    data = _j()
    lease_id = str(data.get("lease_id") or "").strip()
    if not lease_id:
        return _err("lease_id is required")
    lease, lease_status = _rt_load_active_lease(lease_id)
    if not lease:
        return _err("Invalid or inactive authority lease", 403, lease_status=lease_status, requires_full_sml=True)
    ok, validation = _rt_validate_envelope(data, lease)
    if not ok:
        _arile_api_emit("sml_rt_contract_violation", "Rejected SML-RT state update outside lease/semantic contract.", severity=0.72, issues=validation.get("issues"), lease_id=lease_id)
        return _err("SML-RT validation failed", 409, validation=validation, requires_full_sml=True)
    normalized = dict(validation.get("normalized") or data)
    key = (str(normalized.get("world_id")), str(normalized.get("region_id")), str(normalized.get("entity_id")), str(normalized.get("state_class")))
    seq = int(normalized.get("sequence_number") or 0)
    global _RT_BROKER_SEQ
    with _RT_LOCK:
        _rt_purge_locked()
        prior = _RT_LATEST.get(key)
        if prior and seq <= int(prior.get("sequence_number") or 0):
            return _err("Out-of-order or replayed SML-RT sequence", 409, expected_gt=int(prior.get("sequence_number") or 0), received=seq)
        _RT_BROKER_SEQ += 1
        broker_seq = _RT_BROKER_SEQ
        record = {
            **normalized,
            "broker_seq": broker_seq,
            "server_ts": _now(),
            "lease_expires_ts": lease.get("expires_ts"),
            "execution_authority": False,
        }
        _RT_LATEST[key] = record
        _rt_purge_locked()
    return _ok(accepted=True, profile=SML_RT_PROFILE, broker_seq=broker_seq, sequence_number=seq, state_class=record.get("state_class"), execution_authority=False)


@bp.get("/api/net/rt/poll")
def net_rt_poll():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    world_id = str(request.args.get("world_id") or "").strip()
    region_id = str(request.args.get("region_id") or "").strip()
    if not world_id or not region_id:
        return _err("world_id and region_id are required")
    try: since_seq = max(0, int(request.args.get("since_seq") or 0))
    except Exception: since_seq = 0
    try: limit = max(1, min(1000, int(request.args.get("limit") or 250)))
    except Exception: limit = 250
    wanted = {x.strip().lower() for x in str(request.args.get("state_classes") or "").split(",") if x.strip()}
    if wanted:
        wanted &= SML_RT_ALLOWED_STATE_CLASSES
    with _RT_LOCK:
        _rt_purge_locked()
        records = [dict(v) for v in _RT_LATEST.values() if str(v.get("world_id")) == world_id and str(v.get("region_id")) == region_id and int(v.get("broker_seq") or 0) > since_seq and (not wanted or str(v.get("state_class")) in wanted)]
        records.sort(key=lambda x: int(x.get("broker_seq") or 0))
        records = records[:limit]
        latest_seq = max([since_seq] + [int(x.get("broker_seq") or 0) for x in records])
    return _ok(profile=SML_RT_PROFILE, world_id=world_id, region_id=region_id, updates=records, count=len(records), latest_seq=latest_seq, execution_authority=False)


@bp.get("/api/net/rt/status")
def net_rt_status():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    with _RT_LOCK:
        purged = _rt_purge_locked()
        count = len(_RT_LATEST)
        broker_seq = _RT_BROKER_SEQ
    return _ok(profile=SML_RT_PROFILE, mode="bounded_in_memory_latest_wins", records=count, broker_seq=broker_seq, ttl_sec=SML_RT_TTL_SEC, max_records=SML_RT_MAX_RECORDS, purged=purged, ledger_per_frame=False, authority_issuer="appnet2", execution_authority=False)


# ---------------------------------------------------------------------
# init_app (called by app.py ONCE)
# ---------------------------------------------------------------------


@bp.get("/api/net/diagnostics")
def net_diagnostics():
    """Unified broker diagnostics for WebUI."""
    if not _require_injected():
        return _err("Broker storage not configured (META_DB).", 500, error_code="no_storage")

    results = {"ok": True, "ts": _now(), "tests": []}

    # Test 1: DB connectivity
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("SELECT COUNT(*) FROM net_presence")
        count = int(cur.fetchone()[0])
        con.close()
        results["tests"].append({"name": "db_connectivity", "status": "pass", "detail": f"{count} nodes in presence"})
    except Exception as e:
        results["ok"] = False
        results["tests"].append({"name": "db_connectivity", "status": "fail", "detail": str(e)})

    # Test 2: Required tables
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [r[0] for r in (cur.fetchall() or [])]
        con.close()
        required = ["net_presence", "net_messages", "net_files", "net_file_transfers", "net_privacy", "net_blocks"]
        missing = [t for t in required if t not in tables]
        if missing:
            results["tests"].append({"name": "table_schema", "status": "warn", "detail": f"Missing tables: {missing}"})
        else:
            results["tests"].append({"name": "table_schema", "status": "pass", "detail": f"{len(tables)} tables present"})
    except Exception as e:
        results["ok"] = False
        results["tests"].append({"name": "table_schema", "status": "fail", "detail": str(e)})

    # Test 3: Active transfers
    try:
        con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
        cur = con.cursor()
        cur.execute("SELECT COUNT(*) FROM net_file_transfers WHERE status='active'")
        active = int(cur.fetchone()[0])
        con.close()
        results["tests"].append({"name": "file_transfers", "status": "pass", "detail": f"{active} active"})
    except Exception as e:
        results["ok"] = False
        results["tests"].append({"name": "file_transfers", "status": "fail", "detail": str(e)})

    return jsonify(results), 200

@bp.get("/api/net/governance")
def net_governance():
    """Read-only SarahNet governance contract for DeveloperMode/UI audit panels.

    This endpoint intentionally reports policy. It does not start transfers,
    execute remote commands, or mutate broker state.
    """
    return _ok(
        api_domain="net",
        route_base="/api/net",
        governance={
            "broker_model": "store_and_forward_plus_bounded_sml_rt",
            "executes_remote_commands": False,
            "sml_rt": {
                "profile": SML_RT_PROFILE,
                "authority_issuer": "appnet2",
                "persistent_mutation_allowed": False,
                "ledger_per_frame": False,
                "state_classes": sorted(SML_RT_ALLOWED_STATE_CLASSES),
            },
            "requires_auth_for_mutations": True,
            "file_transfer_policy": {
                "mode": "brokered",
                "chunked_transfer_supported": True,
                "direct_execution_allowed": False,
                "receiver_must_verify_crc_sha": True,
            },
            "safety_notes": [
                "SarahNet broker stores messages/files only; endpoints do not execute payloads.",
                "Nodes must authenticate, verify, and locally decide whether to act on received commands.",
            ],
        },
    )

@bp.get("/api/net/ui/status")
def net_ui_status():
    """Read-only SarahNet status packet for the AiOS shell.

    This endpoint is intentionally UI-focused and side-effect free. It reports
    the broker posture, storage readiness, one-way policy, file-transfer limits,
    and interop status in one compact packet so the frontend does not need to
    call public cloud URLs or infer policy from separate endpoints.

    The broker remains a one-way/store-and-forward witness. This route never
    executes commands, opens sockets, starts transfers, or contacts remote
    agents.
    """
    storage_ready = bool(_CONNECT_SQLITE and _META_DB)
    table_status: Dict[str, Any] = {"checked": False, "ok": False, "tables": [], "missing": []}
    if storage_ready:
        try:
            con = _CONNECT_SQLITE(_META_DB)  # type: ignore[misc]
            cur = con.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = sorted([str(r[0]) for r in (cur.fetchall() or [])])
            con.close()
            required = ["net_presence", "net_messages", "net_files", "net_file_transfers", "net_privacy", "net_blocks"]
            missing = [t for t in required if t not in tables]
            table_status = {"checked": True, "ok": not missing, "tables": tables, "missing": missing}
        except Exception as exc:
            table_status = {"checked": True, "ok": False, "tables": [], "missing": [], "error": str(exc)}

    return _ok(
        schema="SarahMemory.net_ui_status.v1",
        module="appnet",
        route_base="/api/net",
        local_first=True,
        cloud_required=False,
        storage_ready=storage_ready,
        storage_path=bool(_META_DB),
        table_status=table_status,
        broker={
            "mode": "ONE_WAY_STORE_AND_FORWARD_PLUS_SML_RT",
            "executes_remote_commands": False,
            "direct_tool_execution_allowed": False,
            "remote_agent_authority": False,
            "requires_local_verification": True,
            "requires_smget_for_actions": True,
        },
        limits={
            "max_broker_file_bytes": MAX_BROKER_FILE_BYTES,
            "max_chunk_bytes": MAX_CHUNK_BYTES,
            "max_transfer_bytes": MAX_TRANSFER_BYTES,
            "max_poll_chunks": MAX_POLL_CHUNKS,
            "require_file_accept": REQUIRE_FILE_ACCEPT,
        },
        realtime={
            "profile": SML_RT_PROFILE,
            "mode": "bounded_in_memory_latest_wins",
            "authority_issuer": "appnet2",
            "ledger_per_frame": False,
            "state_classes": sorted(SML_RT_ALLOWED_STATE_CLASSES),
        },
        interop={
            "mcp": "adapter_only",
            "a2a": "adapter_only",
            "ag_ui": "ui_event_stream_only",
            "passive_ingest_only": True,
        },
    )

def init_app(app, connect_sqlite, meta_db_path: str, api_key_auth_ok=None, sign_ok=None) -> None:
    """
    app.py should call:
        import appnet
        appnet.init_app(app, CONNECT_SQLITE, META_DB, api_key_auth_ok=..., sign_ok=...)
    """
    global _CONNECT_SQLITE, _META_DB, _API_KEY_AUTH_OK, _SIGN_OK
    _CONNECT_SQLITE = connect_sqlite
    _META_DB = meta_db_path
    _API_KEY_AUTH_OK = api_key_auth_ok
    _SIGN_OK = sign_ok

    # Prevent double-register
    if "appnet_v800" in getattr(app, "blueprints", {}):
        return

    _ensure_tables()
    app.register_blueprint(bp)

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# Read-only/one-way interop endpoints. These expose broker policy and allow
# passive envelope translation only. They do not execute tools or commands.

@bp.get("/api/net/interop/policy")
def net_interop_policy():
    try:
        import SarahMemoryNetwork as _SMNet  # type: ignore
        fn = getattr(_SMNet, "get_interop_broker_policy", None)
        if callable(fn):
            return jsonify(fn()), 200
    except Exception as exc:
        return _err("interop_policy_error", 500, detail=str(exc))
    return _ok(
        schema="SarahMemory.interop_broker_policy.v1",
        broker_mode="ONE_WAY_BROKER",
        direct_execution_allowed=False,
        remote_tool_execution_allowed=False,
        offline_capable=True,
    )

@bp.post("/api/net/interop/ingest")
def net_interop_ingest():
    packet = _j()
    try:
        import SarahMemoryNetwork as _SMNet  # type: ignore
        translated = getattr(_SMNet, "translate_interop_packet", lambda x: {"ok": False, "error": "translator_missing"})(packet)
    except Exception as exc:
        translated = {"ok": False, "error": str(exc)}
    governance = {"ok": False, "decision": "UNKNOWN", "allow": False}
    try:
        import SarahMemoryCognitiveServices as _CogSvc  # type: ignore
        fn = getattr(_CogSvc, "govern_interop_broker_request", None)
        if callable(fn):
            governance = fn((translated or {}).get("envelope") or packet, caller_context={"surface": "appnet", "one_way_broker": True})
    except Exception as exc:
        governance = {"ok": False, "decision": "DENY", "allow": False, "error": str(exc)}
    return jsonify({
        "ok": True,
        "one_way_broker": True,
        "direct_execution_allowed": False,
        "translated": translated,
        "governance": governance,
        "note": "Packet ingested as passive evidence/proposal only; no command/tool execution occurred.",
    }), 200

@bp.get("/api/net/interop/status")
def net_interop_status():
    return _ok(
        schema="SarahMemory.interop_status.v1",
        broker_mode="ONE_WAY_BROKER",
        mcp="adapter_only",
        a2a="adapter_only",
        ag_ui="ui_event_stream_only",
        executes_remote_commands=False,
        requires_smget_for_actions=True,
    )
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---



# ---------------------------------------------------------------------
# Energetics network/device power governance endpoints
# ---------------------------------------------------------------------
@bp.get("/api/net/energetics/status")
def net_energetics_status():
    # Status must remain visible during lockout so operators can see exactly why
    # Energetics has no authority. Missing Energetics falls back to the constitution status.
    ctx = {"source": "appnet.status", "domain": "network"}
    try:
        import SarahMemoryEnergetics as _Energetics  # type: ignore
        fn = getattr(_Energetics, "get_energetics_status", None)
        if callable(fn):
            return jsonify(fn(ctx)), 200
    except Exception as exc:
        try:
            import SarahMemoryGlobals as _SMG  # type: ignore
            status_fn = getattr(_SMG, "sm_hazardous_energy_status", None)
            if callable(status_fn):
                return jsonify({"ok": True, "energetics_import_error": str(exc), "constitution": status_fn(ctx)}), 200
        except Exception:
            pass
        return _err("energetics_status_error", 500, detail=str(exc))
    try:
        import SarahMemoryGlobals as _SMG  # type: ignore
        status_fn = getattr(_SMG, "sm_hazardous_energy_status", None)
        if callable(status_fn):
            return jsonify({"ok": True, "energetics_unavailable": True, "constitution": status_fn(ctx)}), 200
    except Exception:
        pass
    return _err("Energetics unavailable", 503)


@bp.post("/api/mcp/rpc")
def mcp_rpc_adapter_only():
    packet = _j()
    rpc_id = packet.get("id")
    method = str(packet.get("method") or "").strip()

    def ok_result(result: Dict[str, Any]):
        return jsonify({"jsonrpc": "2.0", "id": rpc_id, "result": result}), 200

    def rpc_error(code: int, message: str, data: Optional[Dict[str, Any]] = None):
        return jsonify({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {
                "code": code,
                "message": message,
                "data": data or {},
            },
        }), 200

    base = {
        "schema": "SarahMemory.MCP.rpc.v1",
        "source": "api.server.appnet",
        "mode": "adapter_only",
        "execution_authority": False,
        "operator_required": True,
        "trust": {"remote_execution_allowed": False, "tools_call_allowed": False},
        "policy": {
            "passive_list_methods_allowed": True,
            "tool_execution_allowed": False,
            "agent_firewall_required": True,
            "operator_core_required": True,
            "trust_registry_required": True,
        },
    }

    if method == "initialize":
        return ok_result({
            **base,
            "protocolVersion": "2025-06-18",
            "serverInfo": {"name": "SarahMemory MCP Adapter", "version": "9.0.0a-adapter"},
            "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
        })
    if method == "notifications/initialized":
        return ok_result({**base, "acknowledged": True})
    if method == "tools/list":
        return ok_result({**base, "tools": []})
    if method == "resources/list":
        return ok_result({**base, "resources": []})
    if method == "prompts/list":
        return ok_result({**base, "prompts": []})
    if method in {"tools/call", "resources/read", "prompts/get"}:
        return rpc_error(-32001, "MCP method blocked: governed local MCP gateway is not installed or authorized.", base)
    return rpc_error(-32601, f"Unsupported MCP adapter method: {method or '<missing>'}", base)


@bp.post("/api/net/energetics/preflight")
def net_energetics_preflight():
    raw = _body_bytes()
    if not _verify_broker_auth(raw):
        return _err("Unauthorized", 401)
    data = _j()
    ctx = {
        "source": "appnet.preflight",
        "domain": "network",
        "action_type": str(data.get("action_type") or data.get("action") or "network_action"),
        "requested_power_mode": str(data.get("requested_power_mode") or "ACTIVE"),
        "device_type": str(data.get("device_type") or "network"),
    }
    try:
        import SarahMemoryGlobals as _SMG  # type: ignore
        blocker_fn = getattr(_SMG, "sm_hazardous_energy_blocks_action", None)
        status_fn = getattr(_SMG, "sm_hazardous_energy_status", None)
        if callable(blocker_fn) and blocker_fn("network_device_power", ctx):
            status = status_fn(ctx) if callable(status_fn) else {}
            return jsonify({
                "ok": False,
                "decision": "DEFER",
                "reason": "Hazardous-energy constitution blocks network Energetics preflight from granting authority.",
                "allowed_power_mode": "LOW_POWER",
                "constitution": status,
            }), 200
    except Exception as exc:
        return jsonify({"ok": False, "decision": "DEFER", "reason": f"Network Energetics constitution check failed closed: {exc}", "allowed_power_mode": "LOW_POWER"}), 200
    try:
        import SarahMemoryEnergetics as _Energetics  # type: ignore
        fn = getattr(_Energetics, "preflight_network_action", None)
        if callable(fn):
            verdict = fn(
                action_type=ctx["action_type"],
                requested_power_mode=ctx["requested_power_mode"],
                device_type=ctx["device_type"],
                active_task=data.get("active_task") if isinstance(data.get("active_task"), dict) else {},
                internal_state=data.get("internal_state") if isinstance(data.get("internal_state"), dict) else {},
                external_state=data.get("external_state") if isinstance(data.get("external_state"), dict) else {},
                constraints=data.get("constraints") if isinstance(data.get("constraints"), dict) else {},
            )
            return jsonify(verdict), 200
    except Exception as exc:
        return jsonify({"ok": False, "decision": "DEFER", "reason": f"Energetics network preflight failed closed: {exc}", "allowed_power_mode": "LOW_POWER"}), 200
    return jsonify({"ok": False, "decision": "DEFER", "reason": "Energetics unavailable; network preflight fails closed.", "allowed_power_mode": "LOW_POWER"}), 200

# ====================================================================
# END OF appnet.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing API bridge adapter.
SML_ORGAN_METADATA = {
    "name": 'appnet',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": "Input",
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['api_bridge', 'transport', 'network_broker', 'sml_rt_relay', 'sml_bridge_candidate'],
    "supported_missions": ['Conversation', 'Execution', 'Knowledge', 'Diagnostics', 'Network'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω004', 'Ω020'],
    "required_authority": ['Read', 'Network'],
    "priority": 58,
    "trust_level": "api_bridge_integrated",
    "internal_only": False,
    "metadata": {"sml_adapter": "api_bridge_non_executing", "source_file": 'appnet.py'},
}

def sml_get_metadata():
    return dict(SML_ORGAN_METADATA)

def sml_health():
    return {"status": "Healthy", "availability": 1.0, "integrity": 1.0, "performance": 1.0, "reliability": 1.0, "confidence": 0.75, "latency_ms": 0.0, "stability": 1.0, "compatibility": 1.0, "notes": ["SML API adapter present"]}

def sml_diagnostics():
    return {"status": "OK", "component": 'appnet', "sml_adapter": True, "metadata": dict(SML_ORGAN_METADATA), "health": sml_health()}
# --- SML ORGAN ADAPTER END ---
