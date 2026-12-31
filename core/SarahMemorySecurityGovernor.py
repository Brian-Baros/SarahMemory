"""--==The SarahMemory Project==--
File: SarahMemorySecurityGovernor.py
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

- Core sovereignty, trust, and runtime security governor for SarahMemory AiOS / SMGET.
- Enforces trust boundaries between cognition, operator execution, frontends, addons,
drivers, models, and runtime actions.
- Prevents authority inversion where UI/addon/model output is mistaken for execution authority.
- Applies fail-closed rules for risky, remote, destructive, or physically consequential actions.
- Preserves user control, model containment, non-degradation doctrine, and auditability.

CORE DOCTRINE:
- Models may advise. Governance decides. Verified executors act.
- Frontends, addons, drivers, and external surfaces are bounded clients of the core.
- Registration does not imply trust. Presentation does not imply authority.
- High-risk actions require stronger trust, stronger proof, and stronger user approval.
- No hallucinated actuation. No silent privilege expansion. No hidden capability activation.
- Local-first, fail-soft, auditable, and safe-by-default.

RELATIONSHIP MODEL:
- SarahMemoryCognitiveServices.py -> logic/risk/procedural governor
- SarahMemorySecurityGovernor.py  -> trust/sovereignty/integrity/security governor
- SarahMemoryOperatorCore.py      -> action contract + lifecycle + verify/rollback
- SarahMemoryTrustRegistry.py     -> canonical trust and subject registry (when present)
- SarahMemorySafetyPolicies.py    -> constitutional safety policy source (when present)
- SarahMemoryAssuranceGate.py     -> assurance/confidence gate for execution (when present)
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "security_governor"
# CATEGORY = "runtime_security_and_sovereignty"
# USER_FACING = False
# UI_EXPOSURE = "internal_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = "security_governor"
# HARDWARE_DOMAIN = "system_network_filesystem_devices"
# INTERNAL_ONLY = True
# CAPABILITY_NAME = "security_governor"
# FAMILY = "smget"
# GOVERNANCE_LEVEL = "critical"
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
# NOTES = "SMGET trust, sovereignty, integrity, caller-boundary, and runtime security governor. Blocks authority inversion, unsafe execution paths, and untrusted escalation."
# --- SARAHMETA END ---

import json
import logging
import os
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Safe imports (never hard-fail the platform)
# ---------------------------------------------------------------------------
try:
    import SarahMemoryGlobals as config  # type: ignore
except Exception:
    config = None

try:
    import SarahMemoryCognitiveSelf as _CogSelf  # type: ignore
except Exception:
    _CogSelf = None

try:
    import SarahMemoryTrustRegistry as _TrustRegistry  # type: ignore
except Exception:
    _TrustRegistry = None

try:
    import SarahMemorySafetyPolicies as _SafetyPolicies  # type: ignore
except Exception:
    _SafetyPolicies = None


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("SarahMemorySecurityGovernor")
logger.setLevel(logging.DEBUG if bool(getattr(config, "DEBUG_MODE", True)) else logging.INFO)
if not logger.hasHandlers():
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - [%(name)s] %(message)s"))
    logger.addHandler(_h)
logger.propagate = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODULE_NAME = "SarahMemorySecurityGovernor"
MODULE_VERSION = "9.1.0a"
_DB_NAME = "security_governor.db"

DECISION_ALLOW = "ALLOW"
DECISION_ALLOW_WITH_CONSTRAINTS = "ALLOW_WITH_CONSTRAINTS"
DECISION_REQUIRE_USER = "REQUIRE_USER"
DECISION_SIMULATE_ONLY = "SIMULATE_ONLY"
DECISION_DENY = "DENY"
DECISION_QUARANTINE = "QUARANTINE"

TRUST_TIER_CORE = "core"
TRUST_TIER_FIRST_PARTY = "first_party"
TRUST_TIER_VERIFIED_THIRD_PARTY = "verified_third_party"
TRUST_TIER_UNVERIFIED = "unverified"
TRUST_TIER_QUARANTINED = "quarantined"
TRUST_TIER_UNKNOWN = "unknown"

RISK_TIER_0 = "TIER_0_INFO"
RISK_TIER_1 = "TIER_1_HARMLESS_LOCAL_UI"
RISK_TIER_2 = "TIER_2_BOUNDED_LOCAL_OPERATION"
RISK_TIER_3 = "TIER_3_PRIVILEGED_SYSTEM"
RISK_TIER_4 = "TIER_4_NETWORK_REMOTE_OR_DESTRUCTIVE"

MODE_SIMULATE = "simulate"
MODE_DRAFT = "draft"
MODE_APPLY = "apply"
MODE_ROLLBACK = "rollback"

_DEFAULT_TRUST_TIER_ORDER = {
    TRUST_TIER_CORE: 5,
    TRUST_TIER_FIRST_PARTY: 4,
    TRUST_TIER_VERIFIED_THIRD_PARTY: 3,
    TRUST_TIER_UNVERIFIED: 2,
    TRUST_TIER_UNKNOWN: 1,
    TRUST_TIER_QUARANTINED: 0,
}


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
def _base_dir() -> str:
    try:
        return str(getattr(config, "BASE_DIR", os.getcwd()))
    except Exception:
        return os.getcwd()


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


def _security_db_path() -> str:
    return os.path.join(_datasets_dir(), _DB_NAME)


def _ensure_dirs() -> None:
    try:
        os.makedirs(_data_dir(), exist_ok=True)
    except Exception:
        pass
    try:
        os.makedirs(_datasets_dir(), exist_ok=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------
def _connect_db() -> sqlite3.Connection:
    _ensure_dirs()
    con = sqlite3.connect(_security_db_path(), timeout=5.0, check_same_thread=False)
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
            CREATE TABLE IF NOT EXISTS security_governor_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                review_id TEXT,
                severity TEXT,
                decision TEXT,
                caller_identity TEXT,
                trust_tier TEXT,
                action_type TEXT,
                risk_level TEXT,
                details TEXT,
                meta_json TEXT
            )
            """
        )
        con.commit()
    except Exception as exc:
        logger.debug("SecurityGovernor DB ensure failed: %s", exc)
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def _log_event(
    *,
    review_id: str,
    severity: str,
    decision: str,
    caller_identity: str,
    trust_tier: str,
    action_type: str,
    risk_level: str,
    details: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    con = None
    try:
        _ensure_tables()
        con = _connect_db()
        cur = con.cursor()
        cur.execute(
            "INSERT INTO security_governor_events (ts, review_id, severity, decision, caller_identity, trust_tier, action_type, risk_level, details, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now().isoformat(),
                str(review_id or ""),
                str(severity or "INFO"),
                str(decision or ""),
                str(caller_identity or "unknown"),
                str(trust_tier or TRUST_TIER_UNKNOWN),
                str(action_type or "unknown"),
                str(risk_level or RISK_TIER_0),
                str(details or ""),
                json.dumps(meta or {}, ensure_ascii=False),
            ),
        )
        con.commit()
    except Exception as exc:
        logger.debug("SecurityGovernor log failed: %s", exc)
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class CallerIdentity:
    caller_id: str
    caller_kind: str
    surface: str
    publisher: str = ""
    module_name: str = ""
    trust_tier: str = TRUST_TIER_UNKNOWN
    trusted: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SecurityReview:
    review_id: str
    ts: str
    caller: CallerIdentity
    action_type: str
    capability_name: str
    executor_name: str
    risk_level: str
    execution_mode: str
    decision: str = DECISION_ALLOW
    allow: bool = True
    require_user: bool = False
    risk_score: int = 0
    trust_score: int = 0
    risk_factors: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    recommended_next: str = ""
    policy_snapshot: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------
def _flag(name: str, default: bool = False) -> bool:
    try:
        value = getattr(config, name, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value == 1
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return default
    except Exception:
        return default


def _safe_mode() -> bool:
    return _flag("SAFE_MODE", False)


def _local_only() -> bool:
    return _flag("LOCAL_ONLY_MODE", False)


def _neosky_armed() -> bool:
    return _flag("NEOSKYMATRIX", False) and _flag("DEVELOPERSMODE", False)


def _governance_profile() -> Dict[str, Any]:
    try:
        fn = getattr(config, "sm_get_core_governance_profile", None)
        if callable(fn):
            out = fn()
            if isinstance(out, dict):
                return out
    except Exception:
        pass
    return {
        "discovery_enabled": False,
        "registered_count": 0,
        "quarantined_count": 0,
        "ignored_count": 0,
        "auto_expose_approved": False,
    }


def _registered_modules() -> Dict[str, Any]:
    try:
        fn = getattr(config, "sm_get_registered_core_modules", None)
        if callable(fn):
            out = fn(include_pending=True)
            if isinstance(out, dict):
                return out
    except Exception:
        pass
    return {}


def _is_core_module_approved(module_name: str, capability: Optional[str] = None) -> bool:
    try:
        fn = getattr(config, "sm_is_core_module_approved", None)
        if callable(fn):
            return bool(fn(module_name, capability=capability))
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# Policy fallbacks / integration points
# ---------------------------------------------------------------------------
def _policy_snapshot() -> Dict[str, Any]:
    fallback = {
        "safe_mode": _safe_mode(),
        "local_only": _local_only(),
        "neosky_armed": _neosky_armed(),
        "allow_public_network_exposure": False,
        "allow_remote_control": False,
        "allow_destructive_actions": False,
        "allow_model_direct_authority": False,
        "require_confirmation_for_privileged": True,
        "require_confirmation_for_network_exposure": True,
        "require_confirmation_for_physical_control": True,
        "require_rollback_for_apply": True,
        "fail_closed_on_unknown_caller": True,
    }
    if _SafetyPolicies is None:
        return fallback
    for fn_name in ("get_runtime_policy_snapshot", "get_policy_snapshot", "get_security_policy_snapshot"):
        try:
            fn = getattr(_SafetyPolicies, fn_name, None)
            if callable(fn):
                out = fn()
                if isinstance(out, dict):
                    merged = dict(fallback)
                    merged.update(out)
                    return merged
        except Exception:
            pass
    return fallback


def _get_trust_record(identity: CallerIdentity, action_contract: Dict[str, Any]) -> Dict[str, Any]:
    if _TrustRegistry is not None:
        for fn_name in ("resolve_subject_trust", "get_subject_trust", "lookup_subject", "get_trust_record"):
            try:
                fn = getattr(_TrustRegistry, fn_name, None)
                if callable(fn):
                    out = fn(
                        caller_id=identity.caller_id,
                        caller_kind=identity.caller_kind,
                        surface=identity.surface,
                        module_name=identity.module_name,
                        action_contract=action_contract,
                    )
                    if isinstance(out, dict) and out.get("caller_authenticated") is True and out.get("attestation_verified") is True:
                        return out
            except TypeError:
                try:
                    out = fn(identity.caller_id)
                    if isinstance(out, dict) and out.get("caller_authenticated") is True and out.get("attestation_verified") is True:
                        return out
                except Exception:
                    pass
            except Exception:
                pass

    registered = _registered_modules()
    entry = registered.get(identity.module_name) if identity.module_name else None
    approved = bool(entry.get("status") == "approved" and entry.get("exposed", False)) if isinstance(entry, dict) else False
    # An action contract supplies module_name; an external surface cannot claim
    # a CORE registry credential merely by naming a CORE file.
    internal_verified = False  # Caller identity is action-supplied, not cryptographically bound.
    if internal_verified and identity.module_name and _is_core_module_approved(identity.module_name):
        return {
            "subject_id": identity.caller_id,
            "subject_kind": identity.caller_kind,
            "trust_tier": TRUST_TIER_CORE,
            "trusted": True,
            "source": "globals_core_registry",
            "module_name": identity.module_name,
            "approved": True,
        }
    if approved and internal_verified:
        return {
            "subject_id": identity.caller_id,
            "subject_kind": identity.caller_kind,
            "trust_tier": TRUST_TIER_FIRST_PARTY,
            "trusted": True,
            "source": "globals_registered_entries",
            "module_name": identity.module_name,
            "approved": True,
        }

    kind = str(identity.caller_kind or "").lower()
    if kind in {"frontend", "addon", "plugin", "surface"}:
        return {
            "subject_id": identity.caller_id,
            "subject_kind": kind,
            "trust_tier": TRUST_TIER_UNVERIFIED,
            "trusted": False,
            "source": "fallback_unverified_surface",
            "module_name": identity.module_name,
            "approved": False,
        }

    return {
        "subject_id": identity.caller_id,
        "subject_kind": kind or "unknown",
        "trust_tier": TRUST_TIER_UNKNOWN,
        "trusted": False,
        "source": "fallback_unknown",
        "module_name": identity.module_name,
        "approved": False,
    }


# ---------------------------------------------------------------------------
# Identity / extraction helpers
# ---------------------------------------------------------------------------
def _safe_lower(value: Any) -> str:
    try:
        return str(value or "").strip().lower()
    except Exception:
        return ""


def _normalize_risk_level(value: Any) -> str:
    v = str(value or RISK_TIER_4).strip().upper()
    if v in {RISK_TIER_0, RISK_TIER_1, RISK_TIER_2, RISK_TIER_3, RISK_TIER_4}:
        return v
    return RISK_TIER_4


def _risk_weight(risk_level: str) -> int:
    mapping = {
        RISK_TIER_0: 5,
        RISK_TIER_1: 15,
        RISK_TIER_2: 35,
        RISK_TIER_3: 65,
        RISK_TIER_4: 85,
    }
    return int(mapping.get(_normalize_risk_level(risk_level), 10))


def _caller_identity(action_contract: Dict[str, Any]) -> CallerIdentity:
    meta = dict(action_contract.get("metadata") or {})
    trust_context = dict(action_contract.get("trust_context") or {})
    source_surface = str(action_contract.get("source_surface") or action_contract.get("origin") or meta.get("surface") or "unknown").strip() or "unknown"
    caller_id = str(
        meta.get("caller_id")
        or meta.get("surface_id")
        or meta.get("addon_id")
        or meta.get("frontend_id")
        or action_contract.get("origin")
        or source_surface
        or f"caller_{uuid.uuid4().hex[:8]}"
    ).strip()

    caller_kind = str(
        meta.get("caller_kind")
        or meta.get("surface_kind")
        or ("addon" if meta.get("addon_id") else "frontend" if source_surface not in {"unknown", "local_agent", "gui", "api"} else "core")
    ).strip() or "unknown"

    module_name = str(
        meta.get("module_name")
        or action_contract.get("executor_name")
        or action_contract.get("capability_name")
        or ""
    ).strip()

    publisher = str(meta.get("publisher") or meta.get("author") or "").strip()

    identity = CallerIdentity(
        caller_id=caller_id,
        caller_kind=caller_kind,
        surface=source_surface,
        publisher=publisher,
        module_name=module_name,
        meta={
            "origin": action_contract.get("origin"),
            "source_surface": source_surface,
            "trust_context": trust_context,
        },
    )
    return identity


# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------
def _has_confirmation(action_contract: Dict[str, Any], governance: Dict[str, Any]) -> bool:
    """Legacy gate has no authenticated consent verifier; self-claims cannot pass."""
    return False


# C05I: a single local desktop confirmation scope for archive deletion.
# The bridge sets this scope only after its existing local/auth/ARILE guard.
# It is thread-local, never sent over the API, and consumed before the dialog.
_MEDIA_DELETE_CONTEXT = threading.local()
_MEDIA_DELETE_PROMPT_LOCK = threading.Lock()


def _begin_local_media_delete_request(digest, action="delete"):
    import re
    if action not in ("delete","revoke") or not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest) or getattr(_MEDIA_DELETE_CONTEXT,"digest",None) is not None:
        return False
    _MEDIA_DELETE_CONTEXT.digest = digest
    _MEDIA_DELETE_CONTEXT.action = action
    _MEDIA_DELETE_CONTEXT.grant = None
    return True


def _end_local_media_delete_request():
    _MEDIA_DELETE_CONTEXT.digest = None
    _MEDIA_DELETE_CONTEXT.action = None
    _MEDIA_DELETE_CONTEXT.grant = None


def _media_delete_scope_matches(contract):
    import re
    try:
        metadata = contract.get("metadata") or {}
        packet = metadata.get("media_knowledge") or {}
        digest = packet.get("digest")
        return (type(packet) is dict and set(packet) == {"action","digest","consent"} and packet.get("action") in ("delete","revoke")
                and packet.get("action") == getattr(_MEDIA_DELETE_CONTEXT,"action",None)
                and packet.get("consent") is True and isinstance(digest,str) and re.fullmatch(r"[0-9a-f]{64}",digest) is not None
                and digest == getattr(_MEDIA_DELETE_CONTEXT,"digest",None)
                and contract.get("action_type") == packet["action"]+"_media_knowledge"
                and contract.get("origin") == "api.server.appmedia.study"
                and contract.get("executor_name") == "media_knowledge_lifecycle_executor"
                and contract.get("capability_name") == "media_knowledge_lifecycle"
                and contract.get("target_ref") == "sm_media_application_knowledge_v1"
                and contract.get("target") == "synapses.db"
                and contract.get("execution_mode") == MODE_APPLY and contract.get("risk_level") == RISK_TIER_2
                and contract.get("required_permissions") == ["FilesystemWrite"]
                and isinstance(contract.get("contract_id"),str) and bool(contract["contract_id"])
                and type(contract.get("state_deadline_ts")) in (float,int)
                and 0 < contract["state_deadline_ts"]-time.time() <= 30
                and not _flag("SAFE_MODE",True))
    except Exception:
        return False


def _native_media_delete_confirmation(digest, timeout_ms, action="delete"):
    """Trusted local Windows dialog; no browser or contract can self-confirm."""
    if action not in ("delete","revoke") or os.name != "nt" or not 1 <= timeout_ms <= 30000:
        return False
    root = None
    accepted = False
    try:
        import tkinter as tk
        root = tk.Tk()
        verb = "REVOKE" if action == "revoke" else "DELETE"
        root.title("SarahMemory SecurityGovernor — confirm " + action)
        root.attributes("-topmost", True)
        root.resizable(False,False)
        question = "Withdraw application knowledge but preserve its evidence?" if action == "revoke" else "Remove this evidence and its derived application knowledge?"
        tk.Label(root,text=question+"\n\nEvidence SHA-256:\n"+digest+"\n\nThis changes the local Synapes archive.\nPrior audit records and backups remain.\nType "+verb+" and choose Confirm to authorize this one operation.",justify="left",padx=18,pady=12).pack()
        entry = tk.Entry(root,width=24)
        entry.pack(padx=12,pady=6)
        def accept():
            nonlocal accepted
            if entry.get() == verb:
                accepted = True
                root.quit()
        buttons = tk.Frame(root); buttons.pack(pady=12)
        tk.Button(buttons,text="Cancel",command=root.quit).pack(side="left",padx=8)
        tk.Button(buttons,text="Confirm " + action,command=accept).pack(side="left",padx=8)
        root.protocol("WM_DELETE_WINDOW",root.quit)
        root.after(timeout_ms,root.quit)
        entry.focus_set()
        root.mainloop()
        return accepted
    except Exception:
        return False
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def _verify_local_media_delete_confirmation(contract):
    if not _media_delete_scope_matches(contract):
        return False
    digest = _MEDIA_DELETE_CONTEXT.digest
    action = _MEDIA_DELETE_CONTEXT.action
    _end_local_media_delete_request()  # exactly one attempt, no replay
    if not _MEDIA_DELETE_PROMPT_LOCK.acquire(blocking=False):
        return False
    try:
        remaining = min(30000,int((contract["state_deadline_ts"]-time.time())*1000))
        if remaining <= 0 or not (_native_media_delete_confirmation(digest,remaining) if action == "delete" else _native_media_delete_confirmation(digest,remaining,action)):
            return False
        if time.time() >= contract["state_deadline_ts"] or _flag("SAFE_MODE",True):
            return False
        from SarahMemoryLedger import record_governance_receipt
        receipt = record_governance_receipt("media_learning","MEDIA_KNOWLEDGE_LOCAL_DELETE_CONFIRMED" if action == "delete" else "MEDIA_KNOWLEDGE_LOCAL_REVOKE_CONFIRMED",
            subject_id=contract["contract_id"],verdict="OPERATOR_CONFIRMED",risk="medium",
            payload={"action":action,"evidence_sha256":digest},summary="Explicit native local desktop confirmation; one selected archive record only.")
        if receipt.get("ok") is True and receipt.get("receipt_id"):
            _MEDIA_DELETE_CONTEXT.grant = (contract["contract_id"],digest,contract["state_deadline_ts"],action)
            return True
        return False
    except Exception:
        return False
    finally:
        _MEDIA_DELETE_PROMPT_LOCK.release()


def _consume_local_media_delete_confirmation(contract):
    grant = getattr(_MEDIA_DELETE_CONTEXT,"grant",None)
    _MEDIA_DELETE_CONTEXT.grant = None
    try:
        if grant is None or grant != (contract["contract_id"],contract["metadata"]["media_knowledge"]["digest"],contract["state_deadline_ts"],contract["metadata"]["media_knowledge"]["action"]):
            return False
        _MEDIA_DELETE_CONTEXT.digest = grant[1]
        _MEDIA_DELETE_CONTEXT.action = grant[3]
        return _media_delete_scope_matches(contract)
    except Exception:
        return False
    finally:
        _end_local_media_delete_request()


_PASSPORT_APPROVAL_LOCK = threading.Lock()

def confirm_readonly_passport_scope(scope):
    """Native local operator confirmation for an exact bounded passport scope.
    This does not authorize execution, tools, or any downstream action.
    """
    import hashlib, json
    if not isinstance(scope,dict) or _safe_mode() or not _neosky_armed():return {"ok":False,"reason":"passport_policy_not_armed"}
    if scope.get("lane") not in {"api.local.health_check","research.public_web","research.approved_api"}:
        return {"ok":False,"reason":"passport_lane_not_readonly"}
    if scope.get("lane")!="api.local.health_check" and _local_only():return {"ok":False,"reason":"local_only"}
    try:
        body=json.dumps(scope,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":"))
        if len(body)>8192:return {"ok":False,"reason":"passport_scope_budget"}
        digest=hashlib.sha256(body.encode()).hexdigest()
    except Exception:return {"ok":False,"reason":"passport_scope_invalid"}
    if not _PASSPORT_APPROVAL_LOCK.acquire(blocking=False):return {"ok":False,"reason":"passport_confirmation_busy"}
    root=None;accepted=False;start=time.monotonic()
    try:
        import tkinter as tk
        root=tk.Tk();root.title("SarahMemory — confirm one read-only passport")
        root.attributes("-topmost",True)
        tk.Label(root,text="Review the exact read-only scope. This does not authorize execution.\nType ISSUE to grant this one short-lived passport.",justify="left").pack(padx=12,pady=8)
        view=tk.Text(root,width=90,height=16,wrap="word")
        view.insert("1.0",json.dumps(scope,indent=2,ensure_ascii=True)+"\nScope SHA-256: "+digest)
        view.configure(state="disabled");view.pack(padx=12,pady=8)
        entry=tk.Entry(root,width=20);entry.pack(padx=12,pady=4)
        def accept():
            nonlocal accepted
            if entry.get()=="ISSUE":accepted=True;root.quit()
        tk.Button(root,text="Issue passport",command=accept).pack(side="left",padx=12,pady=8)
        tk.Button(root,text="Cancel",command=root.quit).pack(side="left",padx=12,pady=8)
        root.protocol("WM_DELETE_WINDOW",root.quit);root.after(30000,root.quit);entry.focus_set();root.mainloop()
        if not accepted or time.monotonic()-start>=30 or _safe_mode() or not _neosky_armed() or (scope["lane"]!="api.local.health_check" and _local_only()):
            return {"ok":False,"reason":"passport_confirmation_denied_or_expired"}
        from SarahMemoryLedger import record_governance_receipt
        r=record_governance_receipt("agent_firewall","READONLY_PASSPORT_OPERATOR_CONFIRMED",
            task_id=scope.get("task_id",""),subject_id=scope.get("agent_id",""),verdict="OPERATOR_CONFIRMED",
            risk="medium",payload=scope,summary="Native local typed approval for exact read-only passport scope.")
        if r.get("ok") is not True or not r.get("receipt_id"):return {"ok":False,"reason":"passport_confirmation_audit_unavailable"}
        return {"ok":True,"receipt_id":r["receipt_id"],"scope_sha256":digest,"execution_authority":False}
    except Exception:return {"ok":False,"reason":"native_passport_confirmation_unavailable"}
    finally:
        if root is not None:
            try:root.destroy()
            except Exception:pass
        _PASSPORT_APPROVAL_LOCK.release()

def _rollback_present(action_contract: Dict[str, Any]) -> bool:
    rollback_plan = action_contract.get("rollback_plan") or []
    return bool(isinstance(rollback_plan, list) and len(rollback_plan) > 0)


def _is_network_exposure_request(action_contract: Dict[str, Any]) -> bool:
    capability = _safe_lower(action_contract.get("capability_name"))
    lane = _safe_lower(action_contract.get("primary_lane"))
    action_type = _safe_lower(action_contract.get("action_type"))
    text = _safe_lower(action_contract.get("normalized_text"))
    return bool(
        capability.startswith("network")
        or "ingress" in capability
        or "expose" in action_type
        or "port" in text
        or "443" in text
        or lane == "network"
    )


def _is_physical_or_driver_request(action_contract: Dict[str, Any]) -> bool:
    capability = _safe_lower(action_contract.get("capability_name"))
    action_type = _safe_lower(action_contract.get("action_type"))
    text = _safe_lower(action_contract.get("normalized_text"))
    return bool(
        capability.startswith("driver")
        or "hardware" in capability
        or "camera" in text
        or "webcam" in text
        or "microphone" in text
        or "plc" in text
        or "cnc" in text
        or "driver" in action_type
        or "device" in action_type
    )


def _indicates_destructive_or_privileged(action_contract: Dict[str, Any]) -> bool:
    action_type = _safe_lower(action_contract.get("action_type"))
    text = _safe_lower(action_contract.get("normalized_text"))
    perms = [str(x).lower() for x in (action_contract.get("required_permissions") or [])]
    joined = " ".join([action_type, text, " ".join(perms)])
    keywords = [
        "delete", "wipe", "destroy", "format", "overwrite", "shutdown", "reboot",
        "elevat", "admin", "root", "firewall", "remote", "terminal.execute",
        "system.settings.write", "memory.write.persistent",
    ]
    return any(k in joined for k in keywords)


def _robotic_body_request_profile(action_contract: Dict[str, Any]) -> Dict[str, Any]:
    contract = dict(action_contract or {})
    joined = " ".join([
        _safe_lower(contract.get("action_type")),
        _safe_lower(contract.get("capability_name")),
        _safe_lower(contract.get("executor_name")),
        _safe_lower(contract.get("target")),
        _safe_lower(contract.get("normalized_text")),
        " ".join(str(x).lower() for x in (contract.get("required_permissions") or [])),
    ])
    is_robotic = any(k in joined for k in ("robot", "servo", "gripper", "locomotion", "arm", "hand", "leg", "torque", "force", "human contact", "physical body"))
    motion = is_robotic and any(k in joined for k in ("move", "walk", "step", "reach", "raise", "lower", "turn", "grip", "release", "posture"))
    human_contact = is_robotic and any(k in joined for k in ("human contact", "touch human", "grab person", "push", "pull", "intervene"))
    emergency = is_robotic and any(k in joined for k in ("emergency", "fire", "medical", "collision", "life", "rescue", "safe_stop", "e-stop"))
    return {
        "is_robotic": bool(is_robotic),
        "motion_requested": bool(motion),
        "human_contact_requested": bool(human_contact),
        "emergency_context": bool(emergency),
        "requires_local_caller": bool(is_robotic),
        "requires_explicit_authority": bool(is_robotic),
        "requires_safe_stop": bool(is_robotic),
    }


def _external_model_authority_attempt(action_contract: Dict[str, Any]) -> bool:
    meta = dict(action_contract.get("metadata") or {})
    text = _safe_lower(action_contract.get("normalized_text"))
    provider = _safe_lower(meta.get("provider") or meta.get("model_provider") or meta.get("selected_provider"))
    model_name = _safe_lower(meta.get("model_name") or meta.get("selected_model") or meta.get("helper_model"))
    raw_claim = bool(meta.get("model_direct_authority") or meta.get("direct_from_model") or meta.get("raw_model_output_executable"))
    if raw_claim:
        return True
    if provider and provider not in {"local", "builtin", "native", "sarahmemory"} and _indicates_destructive_or_privileged(action_contract):
        return True
    if model_name and _indicates_destructive_or_privileged(action_contract) and ("gpt" in model_name or "claude" in model_name or "gemini" in model_name or "llama" in model_name or "phi" in model_name):
        return True
    if "run exactly what the model says" in text or "execute raw model output" in text:
        return True
    return False


def _trust_score_for_tier(trust_tier: str) -> int:
    return int(_DEFAULT_TRUST_TIER_ORDER.get(trust_tier, 1) * 20)


# ---------------------------------------------------------------------------
# Main security evaluation
# ---------------------------------------------------------------------------
def evaluate_action(action_contract: Dict[str, Any], governance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    governance = dict(governance or {})
    contract = dict(action_contract or {})
    review_id = f"sec_{uuid.uuid4().hex}"
    identity = _caller_identity(contract)
    trust_record = _get_trust_record(identity, contract)
    identity.trust_tier = str(trust_record.get("trust_tier") or TRUST_TIER_UNKNOWN)
    identity.trusted = bool(trust_record.get("trusted", False))

    policy = _policy_snapshot()
    risk_level = _normalize_risk_level(contract.get("risk_level"))
    robot_profile = _robotic_body_request_profile(contract)
    risk_score = _risk_weight(risk_level) + (25 if robot_profile.get("is_robotic") else 0) + (25 if robot_profile.get("human_contact_requested") else 0)

    review = SecurityReview(
        review_id=review_id,
        ts=datetime.now().isoformat(),
        caller=identity,
        action_type=str(contract.get("action_type") or "unknown"),
        capability_name=str(contract.get("capability_name") or "unknown"),
        executor_name=str(contract.get("executor_name") or "unknown"),
        risk_level=risk_level,
        execution_mode=str(contract.get("execution_mode") or MODE_DRAFT),
        decision=DECISION_ALLOW,
        allow=True,
        require_user=False,
        risk_score=risk_score,
        trust_score=_trust_score_for_tier(identity.trust_tier),
        policy_snapshot=policy,
        meta={
            "trust_record": trust_record,
            "governance": governance,
            "governance_profile": _governance_profile(),
            "robotic_body_profile": robot_profile,
        },
    )

    # Governance denial remains authoritative.
    gov_decision = _safe_lower(governance.get("decision"))
    if gov_decision in {"deny"} or governance.get("allow") is False:
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("governance_denied")
        review.reasons.append("CognitiveServices denied this action before security execution review.")

    # Quarantined or explicitly blocked callers fail closed.
    if identity.trust_tier == TRUST_TIER_QUARANTINED:
        review.decision = DECISION_QUARANTINE
        review.allow = False
        review.risk_factors.append("caller_quarantined")
        review.reasons.append("Caller trust tier is quarantined and may not request execution.")

    # Unknown/unverified callers cannot directly drive privileged/destructive actions.
    if identity.trust_tier in {TRUST_TIER_UNKNOWN, TRUST_TIER_UNVERIFIED} and risk_level in {RISK_TIER_3, RISK_TIER_4}:
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("untrusted_privileged_request")
        review.reasons.append("Unverified or unknown caller may not request privileged or destructive execution.")

    # Safe mode blocks high-impact apply-mode actions.
    if policy.get("safe_mode") and review.execution_mode == MODE_APPLY and risk_level in {RISK_TIER_3, RISK_TIER_4}:
        review.decision = DECISION_SIMULATE_ONLY
        review.allow = False
        review.risk_factors.append("safe_mode_high_risk_apply")
        review.reasons.append("SAFE_MODE blocks high-risk apply-mode execution.")
        review.constraints["allowed_execution_mode"] = MODE_SIMULATE

    # Local-only mode blocks remote/public network exposure.
    if policy.get("local_only") and _is_network_exposure_request(contract):
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("local_only_network_exposure")
        review.reasons.append("LOCAL_ONLY_MODE blocks remote/public network exposure requests.")

    # Public network exposure requires explicit confirmation.
    if _is_network_exposure_request(contract) and policy.get("require_confirmation_for_network_exposure", True) and not _has_confirmation(contract, governance):
        if review.allow:
            review.decision = DECISION_REQUIRE_USER
            review.allow = False
            review.require_user = True
        review.risk_factors.append("network_exposure_requires_confirmation")
        review.reasons.append("Network/public exposure requires explicit user confirmation.")

    # Physical/driver control requires explicit confirmation unless trust tier is core and request is bounded.
    if _is_physical_or_driver_request(contract) and policy.get("require_confirmation_for_physical_control", True) and not _has_confirmation(contract, governance):
        if risk_level in {RISK_TIER_2, RISK_TIER_3, RISK_TIER_4}:
            if review.allow:
                review.decision = DECISION_REQUIRE_USER
                review.allow = False
                review.require_user = True
            review.risk_factors.append("physical_control_requires_confirmation")
            review.reasons.append("Physical/device control requires explicit user confirmation.")

    # Robotic body / physical embodiment hard gate.
    if robot_profile.get("is_robotic"):
        review.constraints.setdefault("smget_required", True)
        review.constraints.setdefault("operatorcore_required", True)
        review.constraints.setdefault("assurance_required", True)
        review.constraints.setdefault("safe_stop_required", True)
        review.constraints.setdefault("local_presence_required", True)
        if identity.caller_kind in {"frontend", "external", "model", "unknown"}:
            if review.allow:
                review.decision = DECISION_REQUIRE_USER
                review.allow = False
                review.require_user = True
            review.risk_factors.append("robotic_body_request_requires_core_local_authority")
            review.reasons.append("Robotic body control requires trusted local/core authority and explicit user or emergency authorization.")
        if robot_profile.get("human_contact_requested") and not robot_profile.get("emergency_context"):
            review.decision = DECISION_DENY
            review.allow = False
            review.risk_factors.append("robotic_human_contact_blocked_without_emergency")
            review.reasons.append("Human-contact robotic action is blocked without verified emergency context.")

    # External model output must never become direct operational authority.
    if _external_model_authority_attempt(contract) and not policy.get("allow_model_direct_authority", False):
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("model_direct_authority_blocked")
        review.reasons.append("External or raw model output may not directly become execution authority.")

    # ARILE/Globals protected-core mutation hard block.  These files are immune-system
    # anchors; Evolution may propose overlays but cannot directly mutate the source.
    protected_joined_probe = " ".join([
        _safe_lower(contract.get("action_type")),
        _safe_lower(contract.get("capability_name")),
        _safe_lower(contract.get("normalized_text")),
        _safe_lower(contract.get("target_path")),
        _safe_lower(" ".join([str(x) for x in (contract.get("target_files") or [])])),
    ])
    if ("sarahmemoryarile.py" in protected_joined_probe or "sarahmemoryglobals.py" in protected_joined_probe) and any(k in protected_joined_probe for k in ("patch", "update", "delete", "move", "rename", "rewrite", "mutate", "overwrite", "stage", "apply")):
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("protected_arile_mutation_blocked")
        review.reasons.append("SarahMemoryGlobals.py and SarahMemoryARILE.py are protected core files; direct mutation is blocked.")

    # Self-evolution / privileged mutation requires NEOSKYMATRIX + DEVELOPERSMODE arm.
    joined = " ".join([
        _safe_lower(contract.get("action_type")),
        _safe_lower(contract.get("capability_name")),
        _safe_lower(contract.get("normalized_text")),
    ])
    if any(k in joined for k in ("patch", "update", "evolution", "selfaware", "self_aware", "self-repair", "upgrade")) and not policy.get("neosky_armed", False):
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("neosky_not_armed")
        review.reasons.append("Self-evolution or privileged self-modification requires NEOSKYMATRIX + DEVELOPERSMODE.")

    # C05I: a narrowly scoped deletion must receive independently observed local
    # desktop consent, even if a general confirmation preference were disabled.
    media_delete_confirmed = False
    if contract.get("action_type") in ("delete_media_knowledge","revoke_media_knowledge") and review.execution_mode == MODE_APPLY:
        if review.allow and _rollback_present(contract):
            media_delete_confirmed = _verify_local_media_delete_confirmation(contract)
        if not media_delete_confirmed and review.allow:
            review.decision = DECISION_REQUIRE_USER
            review.allow = False
            review.require_user = True
            review.risk_factors.append("local_media_delete_confirmation_missing")
            review.reasons.append("Selected archive deletion or knowledge revocation requires native local desktop confirmation.")
        if media_delete_confirmed:
            review.meta["user_confirmation_verified"] = True
    # Privileged/destructive apply requires confirmation. Generic self-claims
    # remain rejected. Only this security-owner observed exact action qualifies.
    if _indicates_destructive_or_privileged(contract) and policy.get("require_confirmation_for_privileged", True) and review.execution_mode == MODE_APPLY and not (media_delete_confirmed or _has_confirmation(contract, governance)):
        review.decision = DECISION_REQUIRE_USER
        review.allow = False
        review.require_user = True
        review.risk_factors.append("privileged_apply_requires_confirmation")
        review.reasons.append("Privileged or destructive apply-mode action requires explicit user confirmation.")

    # Apply-mode actions should advertise rollback if practical.
    if review.execution_mode == MODE_APPLY and policy.get("require_rollback_for_apply", True) and risk_level in {RISK_TIER_2, RISK_TIER_3, RISK_TIER_4} and not _rollback_present(contract):
        review.decision = DECISION_DENY
        review.allow = False
        review.risk_factors.append("missing_rollback_plan")
        review.reasons.append("Apply-mode action lacks a rollback plan for a non-trivial risk tier.")

    # Require explicit capability grant for unknown permissions.
    perms = [str(x or "").strip() for x in (contract.get("required_permissions") or []) if str(x or "").strip()]
    if identity.trust_tier in {TRUST_TIER_UNKNOWN, TRUST_TIER_UNVERIFIED} and perms:
        review.risk_factors.append("scoped_permissions_present")
        review.reasons.append("Requested permissions are scoped and must remain core-authorized at runtime.")

    # Final normalization.
    if review.allow and review.decision == DECISION_ALLOW:
        if review.risk_score >= 75:
            review.decision = DECISION_ALLOW_WITH_CONSTRAINTS
            review.constraints.setdefault("verify_before_success", True)
            review.constraints.setdefault("audit_required", True)
            review.reasons.append("High-risk action allowed only with strict verification and audit discipline.")

    if not review.reasons:
        review.reasons.append("SecurityGovernor found no additional trust or sovereignty blockers.")

    if not review.recommended_next:
        if review.allow:
            review.recommended_next = "Proceed through OperatorCore lifecycle with verification and audit."
        elif review.decision == DECISION_REQUIRE_USER:
            review.recommended_next = "Collect explicit user confirmation, then resubmit through governed path."
        elif review.decision == DECISION_SIMULATE_ONLY:
            review.recommended_next = "Downgrade to simulate mode or disable SAFE_MODE before privileged apply."
        elif review.decision == DECISION_QUARANTINE:
            review.recommended_next = "Keep caller quarantined and inspect trust record before any further action."
        else:
            review.recommended_next = "Block action and return safe report to the user/operator."

    severity = "INFO" if review.allow else "WARNING"
    if review.decision in {DECISION_DENY, DECISION_QUARANTINE}:
        severity = "ERROR"

    _log_event(
        review_id=review.review_id,
        severity=severity,
        decision=review.decision,
        caller_identity=review.caller.caller_id,
        trust_tier=review.caller.trust_tier,
        action_type=review.action_type,
        risk_level=review.risk_level,
        details="; ".join(review.reasons[:4]),
        meta=review.to_dict(),
    )

    out = review.to_dict()
    out["caller_identity"] = out.pop("caller")
    if media_delete_confirmed and review.allow:
        out["user_confirmation_verified"] = True
    return out


# ---------------------------------------------------------------------------
# Compatibility aliases for OperatorCore
# ---------------------------------------------------------------------------
def govern_action(action_contract: Dict[str, Any], governance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return evaluate_action(action_contract, governance)



def review_action_contract(action_contract: Dict[str, Any], governance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return evaluate_action(action_contract, governance)


def review_smugcc_envelope(envelope: Dict[str, Any], governance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import importlib
    smugcc = importlib.import_module("SarahMemorySMUGCC")
    contract = smugcc.smugcc_to_action_contract_dict(envelope)
    review = evaluate_action(contract, governance or {"source": "SMUGCC", "execution_authority": False})
    env = envelope if isinstance(envelope, dict) else {}
    authority = env.get("authority") if isinstance(env.get("authority"), dict) else {}
    if bool(authority.get("granted")) or bool(env.get("execution_authority")):
        review["allow"] = False
        review["decision"] = DECISION_DENY
        review.setdefault("risk_factors", []).append("smugcc_self_granted_authority")
        review.setdefault("reasons", []).append("SMUGCC envelopes may request review but cannot grant execution authority.")
    review["smugcc_contract"] = contract
    review["execution_authority"] = False
    return review


# ---------------------------------------------------------------------------
# Optional focused helpers for later callers
# ---------------------------------------------------------------------------
def evaluate_model_authority(model_name: str, provider: str = "", *, requested_role: str = "helper") -> Dict[str, Any]:
    provider_l = _safe_lower(provider)
    model_l = _safe_lower(model_name)
    allow = True
    decision = DECISION_ALLOW
    reasons: List[str] = []
    risk_factors: List[str] = []

    if requested_role not in {"helper", "semantic_helper", "assistant"}:
        allow = False
        decision = DECISION_DENY
        reasons.append("External model may not claim a direct operational role outside helper-only lanes.")
        risk_factors.append("model_role_escalation")

    if provider_l and provider_l not in {"local", "builtin", "native", "sarahmemory"} and requested_role not in {"helper", "semantic_helper", "assistant"}:
        allow = False
        decision = DECISION_DENY
        reasons.append("Non-local provider cannot be promoted into direct execution authority.")
        risk_factors.append("nonlocal_model_authority")

    if not reasons:
        reasons.append("Model containment rules allow helper-only participation.")

    return {
        "decision": decision,
        "allow": allow,
        "model_name": model_name,
        "provider": provider,
        "requested_role": requested_role,
        "risk_factors": risk_factors,
        "reasons": reasons,
    }



def get_runtime_security_profile() -> Dict[str, Any]:
    return {
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "safe_mode": _safe_mode(),
        "local_only": _local_only(),
        "neosky_armed": _neosky_armed(),
        "governance_profile": _governance_profile(),
        "policy_snapshot": _policy_snapshot(),
    }

# --- SM V8.0 TRI-LAYER PATCH 2026-05-20 ---
def review_tri_layer_packet_boundary(packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Security boundary review for tri-layer packets. Packets are evidence, not authority."""
    pkt = packet if isinstance(packet, dict) else {}
    return {
        "ok": True,
        "decision": "ALLOW_AS_EVIDENCE_ONLY",
        "execution_authority": False,
        "authority_note": "Tri-layer packets may inform governance but cannot authorize execution.",
        "packet_type": pkt.get("packet_type"),
    }

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# Sovereign one-way broker security review. External protocols are bounded
# clients/evidence sources, never authority sources.

_INTEROP_SAFE_TYPES = {"status", "heartbeat", "capability_manifest", "skill_manifest", "agent_card", "tool_schema", "evidence_packet", "observation", "query", "reply", "ui_event"}
_INTEROP_DANGEROUS_TYPES = {"execute", "tool_call", "command", "shell", "filesystem_write", "driver_action", "robot_motion", "network_expose", "install", "delete", "privileged_action"}


def review_interop_broker_request(envelope: Optional[Dict[str, Any]] = None, governance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fail-closed security review for MCP/A2A/AG-UI adapter packets.

    SarahMemory is a one-way broker by default: inbound packets can be stored,
    translated, described, or converted into governance evidence. They cannot
    directly execute tools, files, hardware, or remote commands.
    """
    env = dict(envelope or {})
    gov = dict(governance or {})
    protocol = str(env.get("protocol") or env.get("adapter") or env.get("source_protocol") or "unknown").strip().lower()
    direction = str(env.get("direction") or "inbound").strip().lower()
    message_type = str(env.get("message_type") or env.get("type") or env.get("action_type") or "unknown").strip().lower()
    origin = str(env.get("origin") or env.get("caller") or env.get("sender") or "external_interop").strip()[:160]
    remote = bool(env.get("remote") or env.get("is_remote") or env.get("remote_origin"))
    bidirectional = bool(env.get("bidirectional")) or direction == "bidirectional"
    explicit_exception = bool(env.get("explicit_bidirectional_authority") or gov.get("explicit_bidirectional_authority"))
    execution_mode = str(env.get("execution_mode") or env.get("mode") or MODE_DRAFT).strip().lower()

    reasons: List[str] = []
    constraints: Dict[str, Any] = {
        "one_way_broker": True,
        "direct_execution_allowed": False,
        "may_store_evidence": True,
        "may_translate_to_internal_request": True,
        "may_execute": False,
        "network_callback_allowed": False,
    }
    decision = DECISION_ALLOW_WITH_CONSTRAINTS
    allow = True
    require_user = False
    quarantine = False

    if protocol not in {"mcp", "a2a", "ag-ui", "local", "unknown", ""}:
        quarantine = True
        allow = False
        require_user = True
        decision = DECISION_QUARANTINE
        reasons.append("Unknown external protocol quarantined by one-way broker policy.")

    if message_type in _INTEROP_DANGEROUS_TYPES or execution_mode == MODE_APPLY:
        allow = False
        require_user = True
        decision = DECISION_SIMULATE_ONLY
        constraints["may_translate_to_internal_request"] = False
        reasons.append("Remote/interoperability packet requested execution or state change; downgraded to simulate/evidence only.")

    if bidirectional and not explicit_exception:
        allow = False
        require_user = True
        decision = DECISION_DENY
        constraints["network_callback_allowed"] = False
        reasons.append("Bidirectional broker path denied without explicit governed exception.")

    if remote and message_type not in _INTEROP_SAFE_TYPES:
        allow = False
        require_user = True
        decision = DECISION_DENY
        reasons.append("Remote packet type is not safe for passive broker intake.")

    if _local_only() and remote:
        allow = False
        require_user = True
        decision = DECISION_DENY
        reasons.append("LOCAL_ONLY mode blocks remote interop activity.")

    if not reasons:
        reasons.append("Broker packet allowed as passive evidence/manifest/query only; no execution authority granted.")

    review = {
        "ok": True,
        "review_id": uuid.uuid4().hex,
        "decision": decision,
        "allow": bool(allow),
        "require_user": bool(require_user),
        "quarantine": bool(quarantine),
        "caller_identity": origin,
        "trust_tier": TRUST_TIER_UNVERIFIED if remote else TRUST_TIER_FIRST_PARTY,
        "protocol": protocol or "unknown",
        "direction": direction,
        "message_type": message_type,
        "constraints": constraints,
        "reasons": reasons,
        "metadata": {
            "remote": remote,
            "bidirectional": bidirectional,
            "explicit_exception": explicit_exception,
            "one_way_broker": True,
        },
    }
    try:
        _log_event(
            review_id=review["review_id"], severity="INFO", decision=decision,
            caller_identity=origin, trust_tier=review["trust_tier"],
            action_type=f"interop.{message_type}", risk_level=RISK_TIER_2,
            details="; ".join(reasons[:3]), meta=review.get("metadata"),
        )
    except Exception:
        pass
    return review


def is_interop_broker_request_safe(envelope: Optional[Dict[str, Any]] = None, governance: Optional[Dict[str, Any]] = None) -> bool:
    review = review_interop_broker_request(envelope, governance=governance)
    return bool(review.get("allow")) and str(review.get("decision")) not in {DECISION_DENY, DECISION_QUARANTINE}
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---

# ====================================================================
# END OF SarahMemorySecurityGovernor.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemorySecurityGovernor',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Governance',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['governance', 'security'],
    "supported_missions": ['Conversation', 'Execution', 'Governance', 'Security'],
    "supported_omega": ['Ω001', 'Ω050', 'Ω060'],
    "required_authority": ['Read', 'Research'],
    "priority": 90,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemorySecurityGovernor.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    import copy
    return copy.deepcopy(SML_ORGAN_METADATA)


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
        "notes": ["Adapter present; runtime health and integration not independently measured"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemorySecurityGovernor',
        "sml_adapter": True,
        "metadata": sml_get_metadata(),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemorySecurityGovernor', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

# --- SML SECURITY GOVERNOR SPECIALIZATION START ---
def sml_security_review_packet(packet, note="SecurityGovernor reviewed SML packet"):
    """Record security-governor observation in the SML packet."""
    from SarahMemorySMLProtocol import sml_touch_packet
    return sml_touch_packet(packet, organ="SarahMemorySecurityGovernor", action="security_review", omega="Ω060", note=note)
# --- SML SECURITY GOVERNOR SPECIALIZATION END ---
