"""--==The SarahMemory Project==--
File: SarahMemoryOperatorCore.py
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

- Governed local operator control plane for SarahMemory AiOS / SMGET.
- Converts user intent into a normalized ActionContract before real execution.
- Owns the execution lifecycle state machine, verification discipline, rollback coordination,
and auditable result packaging.
- Provides the hard execution choke-point between cognition/governance and domain executors.
- Keeps raw natural-language requests from directly touching OS / driver / service actions.

CORE DOCTRINE:
- No direct execution from raw AI output.
- All non-trivial actions require an ActionContract.
- Every state-changing action must be verified before success is reported.
- Rollback must exist wherever practical, and irreversibility must be explicit.
- Discovery is not activation. Registered capability and approval checks remain authoritative.
- Local-first, fail-soft, auditable, and safe-by-default.

RELATIONSHIP MODEL:
- SarahMemoryCognitiveCompass.py   -> orientation / anti-drift / goal re-anchor
- SarahMemoryCognitiveThinker.py   -> optional deeper planning / ethical possibility guidance
- SarahMemoryCognitiveServices.py  -> what may proceed right now
- SarahMemorySecurityGovernor.py   -> trust / sovereignty / integrity gate (when present)
- SarahMemoryOperatorCore.py       -> action contract + lifecycle + verify/rollback
- SarahMemoryNeuron.py             -> lane routing / dispatch selection
- Executors / Drivers              -> perform bounded domain work
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "operator_core"
# CATEGORY = "governed_execution"
# USER_FACING = False
# UI_EXPOSURE = "internal_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = "operator_core"
# HARDWARE_DOMAIN = "system_network_filesystem_devices"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "operator_core"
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
# NOTES = "SMGET execution choke-point. Builds ActionContracts, enforces lifecycle state transitions, runs verification and rollback, and emits auditable outcomes."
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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



# ---------------------------------------------------------------------------
# Safe imports (never hard-fail the platform)
# ---------------------------------------------------------------------------
try:
    import SarahMemoryGlobals as config  # type: ignore
except Exception:
    config = None

try:
    import SarahMemoryAdvCU as _AdvCU  # type: ignore
except Exception:
    _AdvCU = None

try:
    import SarahMemoryCognitiveServices as _CogServices  # type: ignore
except Exception:
    _CogServices = None

try:
    import SarahMemoryNeuron as _Neuron  # type: ignore
except Exception:
    _Neuron = None

try:
    import SarahMemorySi as _Si  # type: ignore
except Exception:
    _Si = None

try:
    import SarahMemoryDiagnostics as _Diagnostics  # type: ignore
except Exception:
    _Diagnostics = None

try:
    import SarahMemoryCompare as _Compare  # type: ignore
except Exception:
    _Compare = None

try:
    import SarahMemorySecurityGovernor as _SecurityGovernor  # type: ignore
except Exception:
    _SecurityGovernor = None

try:
    import SarahMemoryAssuranceGate as _AssuranceGate  # type: ignore
except Exception:
    _AssuranceGate = None

try:
    import SarahMemoryTrustRegistry as _TrustRegistry  # type: ignore
except Exception:
    _TrustRegistry = None

try:
    import SarahMemorySafetyPolicies as _SafetyPolicies  # type: ignore
except Exception:
    _SafetyPolicies = None

try:
    import SarahMemoryMSDC as _MSDC  # type: ignore
except Exception:
    _MSDC = None


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("SarahMemoryOperatorCore")
logger.setLevel(logging.DEBUG if bool(getattr(config, "DEBUG_MODE", True)) else logging.INFO)
if not logger.hasHandlers():
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - [%(name)s] %(message)s"))
    logger.addHandler(_h)
logger.propagate = False


# ---------------------------------------------------------------------------
# Constants / lifecycle
# ---------------------------------------------------------------------------
MODULE_NAME = "SarahMemoryOperatorCore"
MODULE_VERSION = "9.1.0a"
_OPERATOR_DB_NAME = "operator_core.db"

STATE_RECEIVED = "RECEIVED"
STATE_CLASSIFIED = "CLASSIFIED"
STATE_AUTHORIZED = "AUTHORIZED"
STATE_PLANNED = "PLANNED"
STATE_PREFLIGHT = "PREFLIGHT"
STATE_READY = "READY"
STATE_ARMED = "ARMED"
STATE_DISPATCHED = "DISPATCHED"
STATE_EXECUTING = "EXECUTING"
STATE_ACTIVE = "ACTIVE"
STATE_FINALIZING = "FINALIZING"
STATE_VERIFYING = "VERIFYING"
STATE_HOLD = "HOLD"
STATE_SAFE_STOP = "SAFE_STOP"
STATE_VERIFIED = "VERIFIED"
STATE_SUCCEEDED = "SUCCEEDED"
STATE_FAILED = "FAILED"
STATE_ROLLED_BACK = "ROLLED_BACK"
STATE_REPORTED = "REPORTED"

RISK_TIER_0 = "TIER_0_INFO"
RISK_TIER_1 = "TIER_1_HARMLESS_LOCAL_UI"
RISK_TIER_2 = "TIER_2_BOUNDED_LOCAL_OPERATION"
RISK_TIER_3 = "TIER_3_PRIVILEGED_SYSTEM"
RISK_TIER_4 = "TIER_4_NETWORK_REMOTE_OR_DESTRUCTIVE"

MODE_SIMULATE = "simulate"
MODE_DRAFT = "draft"
MODE_APPLY = "apply"
MODE_ROLLBACK = "rollback"
_ALLOWED_EXECUTION_MODES = {MODE_SIMULATE, MODE_DRAFT, MODE_APPLY, MODE_ROLLBACK}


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


def _settings_dir() -> str:
    try:
        return str(getattr(config, "SETTINGS_DIR", os.path.join(_data_dir(), "settings")))
    except Exception:
        return os.path.join(_data_dir(), "settings")


def _operator_db_path() -> str:
    return os.path.join(_datasets_dir(), _OPERATOR_DB_NAME)


def _ensure_dirs() -> None:
    try:
        os.makedirs(_data_dir(), exist_ok=True)
    except Exception:
        pass
    try:
        os.makedirs(_datasets_dir(), exist_ok=True)
    except Exception:
        pass
    try:
        os.makedirs(_settings_dir(), exist_ok=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------
def _connect_db() -> sqlite3.Connection:
    _ensure_dirs()
    con = sqlite3.connect(_operator_db_path(), timeout=5.0, check_same_thread=False)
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
            CREATE TABLE IF NOT EXISTS operator_actions (
                contract_id TEXT PRIMARY KEY,
                ts TEXT,
                state TEXT,
                execution_mode TEXT,
                primary_lane TEXT,
                action_type TEXT,
                target TEXT,
                executor_name TEXT,
                risk_level TEXT,
                success INTEGER,
                audit_id TEXT,
                contract_json TEXT,
                result_json TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS operator_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                contract_id TEXT,
                state TEXT,
                event_kind TEXT,
                details TEXT,
                meta_json TEXT
            )
            """
        )
        con.commit()
    except Exception as exc:
        logger.debug("OperatorCore DB ensure failed: %s", exc)
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


def log_operator_event(
    contract_id: str,
    state: str,
    event_kind: str,
    details: str,
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    con = None
    try:
        _ensure_tables()
        con = _connect_db()
        cur = con.cursor()
        cur.execute(
            "INSERT INTO operator_events (ts, contract_id, state, event_kind, details, meta_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now().isoformat(),
                str(contract_id or ""),
                str(state or ""),
                str(event_kind or ""),
                str(details or ""),
                json.dumps(meta or {}, ensure_ascii=False),
            ),
        )
        con.commit()
    except Exception as exc:
        logger.debug("OperatorCore event log failed: %s", exc)
    finally:
        try:
            if con:
                con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Dataclasses / contracts
# ---------------------------------------------------------------------------
@dataclass
class VerificationCheck:
    name: str
    description: str
    required: bool = True
    evidence_key: Optional[str] = None
    expected: Any = None


@dataclass
class RollbackStep:
    name: str
    description: str
    required: bool = False
    action_ref: Optional[str] = None


@dataclass
class ActionTransition:
    state: str
    ts: str
    reason: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionContract:
    contract_id: str
    intent_id: str
    session_id: str
    user_goal: str
    normalized_text: str
    primary_lane: str
    action_type: str
    target: str
    target_ref: str
    capability_name: str
    executor_name: str
    required_permissions: List[str] = field(default_factory=list)
    risk_level: str = RISK_TIER_0
    execution_mode: str = MODE_DRAFT
    requires_confirmation: bool = False
    preconditions: List[str] = field(default_factory=list)
    expected_result: str = ""
    verification_checks: List[VerificationCheck] = field(default_factory=list)
    rollback_plan: List[RollbackStep] = field(default_factory=list)
    expected_witness: Dict[str, Any] = field(default_factory=dict)
    state_entered_ts: str = field(default_factory=lambda: datetime.now().isoformat())
    state_deadline_ts: Optional[float] = None
    timeout_action: str = "fail_and_rollback"
    timeout_risk: str = "medium"
    controller_identity: str = ""
    current_control_owner: str = ""
    authority_lease_id: str = ""
    authority_lease_status: str = ""
    authority_lease_expires_ts: Optional[float] = None
    requires_fresh_evidence: bool = False
    evidence_timestamp: Optional[float] = None
    evidence_useful_lifetime_seconds: Optional[float] = None
    minimum_freshness: float = 0.50
    safe_stop_required: bool = False
    safe_stop_available: bool = False
    origin: str = "unknown"
    source_surface: str = "unknown"
    trust_context: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_ts: str = field(default_factory=lambda: datetime.now().isoformat())
    current_state: str = STATE_RECEIVED
    state_history: List[ActionTransition] = field(default_factory=list)

    def add_transition(self, state: str, reason: str, *, meta: Optional[Dict[str, Any]] = None) -> None:
        self.current_state = str(state or self.current_state)
        self.state_entered_ts = datetime.now().isoformat()
        self.state_history.append(
            ActionTransition(
                state=self.current_state,
                ts=datetime.now().isoformat(),
                reason=str(reason or ""),
                meta=dict(meta or {}),
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data

    def deadline_status(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = time.time() if now_ts is None else float(now_ts)
        if self.state_deadline_ts is None:
            return {"bounded": False, "expired": False, "remaining_seconds": None, "execution_authority": False}
        remaining = float(self.state_deadline_ts) - now
        return {
            "bounded": True,
            "deadline_timestamp": float(self.state_deadline_ts),
            "observed_timestamp": now,
            "remaining_seconds": max(0.0, remaining),
            "expired": bool(remaining <= 0.0),
            "timeout_action": self.timeout_action,
            "timeout_risk": self.timeout_risk,
            "execution_authority": False,
        }


@dataclass
class ActionResult:
    contract_id: str
    audit_id: str
    state: str
    success: bool
    execution_mode: str
    executor_name: str
    summary: str
    decision: str = "UNKNOWN"
    execution_result: Dict[str, Any] = field(default_factory=dict)
    verification_result: Dict[str, Any] = field(default_factory=dict)
    rollback_result: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    started_ts: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_ts: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Executor base / registry
# ---------------------------------------------------------------------------
class BaseExecutor:
    name = "base_executor"
    capability = "generic"

    def prepare(self, contract: ActionContract) -> Dict[str, Any]:
        return {"ok": True, "prepared": True}

    def preflight_check(self, contract: ActionContract) -> Tuple[bool, Dict[str, Any]]:
        return True, {"ok": True, "preflight": "noop"}

    def execute(self, contract: ActionContract) -> Dict[str, Any]:
        return {"ok": False, "executed": False, "reason": "BaseExecutor cannot execute actions directly."}

    def verify(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        return False, {"ok": False, "verification": "independent_witness_required"}

    def rollback(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": False, "rolled_back": False, "reason": "No rollback implemented."}

    def summarize_result(self, contract: ActionContract, result: ActionResult) -> str:
        if result.success:
            return f"Action '{contract.action_type}' completed successfully."
        return f"Action '{contract.action_type}' failed."


class NoOpExecutor(BaseExecutor):
    name = "noop_executor"
    capability = "noop"

    def preflight_check(self, contract: ActionContract) -> Tuple[bool, Dict[str, Any]]:
        # A missing real executor must never enter OperatorCore's apply lifecycle.
        if contract.execution_mode == MODE_APPLY:
            return False, {"ok": False, "reason": "no_registered_apply_executor_for_action"}
        return True, {"ok": True, "reason": "non_apply_staging_only"}

    def execute(self, contract: ActionContract) -> Dict[str, Any]:
        if contract.execution_mode == MODE_APPLY:
            return {"ok": False, "executed": False, "reason": "no_registered_apply_executor_for_action"}
        return {
            "ok": True,
            "executed": False,
            "simulated": True,
            "reason": "NoOpExecutor handled a non-apply contract safely.",
        }

    def rollback(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "rolled_back": False, "reason": "Nothing to rollback for noop execution."}


class SoftwareControlExecutor(BaseExecutor):
    name = "software_control_executor"
    capability = "software_interaction"

    def preflight_check(self, contract: ActionContract) -> Tuple[bool, Dict[str, Any]]:
        if _Si is None:
            return False, {"ok": False, "reason": "SarahMemorySi is unavailable."}
        if contract.action_type not in {"open_app", "close_app", "maximize_window", "minimize_window", "focus_window"}:
            return False, {"ok": False, "reason": f"Unsupported action type for software control: {contract.action_type}"}
        if not contract.target:
            return False, {"ok": False, "reason": "Missing target application."}
        return True, {"ok": True, "reason": "software_control_ready"}

    def execute(self, contract: ActionContract) -> Dict[str, Any]:
        if _Si is None:
            return {"ok": False, "executed": False, "reason": "SarahMemorySi is unavailable."}

        if contract.execution_mode != MODE_APPLY:
            return {
                "ok": True,
                "executed": False,
                "simulated": True,
                "command": f"{contract.metadata.get('surface_action', 'open')} {contract.target}",
                "reason": "Non-apply execution mode; command staged only.",
            }

        surface_action = str(contract.metadata.get("surface_action") or "open").strip().lower()
        command = f"{surface_action} {contract.target}".strip()
        try:
            fn_structured = getattr(_Si, 'execute_software_action', None)
            if callable(fn_structured):
                out = fn_structured(contract.action_type, contract.target, contract.execution_mode, metadata={**dict(contract.metadata or {}), 'surface_action': surface_action})
                if isinstance(out, dict):
                    out.setdefault('command', command)
                    return out
            fn = getattr(_Si, "manage_application_request", None)
            ok = bool(fn(command)) if callable(fn) else False
            return {"ok": ok, "executed": ok, "command": command, "reason": "software_control_executed" if ok else "software_control_failed"}
        except Exception as exc:
            return {"ok": False, "executed": False, "command": command, "reason": str(exc)}

    def verify(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        if _Si is None:
            return False, {"ok": False, "reason": "SarahMemorySi is unavailable."}

        if execution_result.get("simulated"):
            return True, {"ok": True, "verification": "simulated_only"}

        target = str(contract.target or "").strip()
        info: Dict[str, Any] = {}
        try:
            fn = getattr(_Si, 'get_application_info', None)
            if callable(fn):
                data = fn(target)
                if isinstance(data, dict):
                    info = data
        except Exception:
            info = {}

        running = bool(info.get('running') or info.get('is_running'))
        focused = bool(info.get('focused') or info.get('is_focused'))
        minimized = bool(info.get('minimized'))
        maximized = bool(info.get('maximized'))

        if contract.action_type == 'open_app':
            ok = bool(running)
            return ok, {'ok': ok, 'verification': 'application_running_check', 'reason': 'application_not_running_after_launch' if not ok else 'application_running_verified', 'info': info}
        if contract.action_type == 'close_app':
            ok = not bool(running)
            return ok, {'ok': ok, 'verification': 'application_closed_check', 'reason': 'application_still_running_after_close' if not ok else 'application_closed_verified', 'info': info}
        if contract.action_type == 'focus_window':
            ok = bool(focused)
            return ok, {'ok': ok, 'verification': 'window_focus_check', 'reason': 'window_not_focused' if not ok else 'window_focus_verified', 'info': info}
        if contract.action_type == 'minimize_window':
            ok = bool(minimized)
            return ok, {'ok': ok, 'verification': 'window_minimize_check', 'reason': 'window_not_minimized' if not ok else 'window_minimized_verified', 'info': info}
        if contract.action_type == 'maximize_window':
            ok = bool(maximized)
            return ok, {'ok': ok, 'verification': 'window_maximize_check', 'reason': 'window_not_maximized' if not ok else 'window_maximized_verified', 'info': info}

        return bool(execution_result.get('ok')), {'ok': bool(execution_result.get('ok')), 'verification': 'fallback_execution_status', 'info': info}

    def rollback(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Dict[str, Any]:
        if _Si is None:
            return {"ok": False, "rolled_back": False, "reason": "SarahMemorySi is unavailable."}

        target = str(contract.target or "").strip()
        if not target or contract.action_type != "open_app":
            return {"ok": True, "rolled_back": False, "reason": "No rollback needed for this action type."}

        try:
            fn = getattr(_Si, "manage_application_request", None)
            ok = bool(fn(f"close {target}")) if callable(fn) else False
            return {"ok": ok, "rolled_back": ok, "reason": "software_close_rollback" if ok else "software_close_rollback_failed"}
        except Exception as exc:
            return {"ok": False, "rolled_back": False, "reason": str(exc)}

    def summarize_result(self, contract: ActionContract, result: ActionResult) -> str:
        info = dict(result.verification_result.get('info') or {}) if isinstance(result.verification_result, dict) else {}
        simulated = bool((result.execution_result or {}).get('simulated'))
        if result.success and (simulated or str(result.execution_mode or '').strip().lower() != MODE_APPLY):
            return f"SMGET staged application action '{contract.action_type}' for target '{contract.target}' in {result.execution_mode} mode. No real application launch was performed."
        if result.success:
            if contract.action_type == 'open_app':
                return f"Verified application open for target '{contract.target}'."
            if contract.action_type == 'close_app':
                return f"Verified application close for target '{contract.target}'."
            if contract.action_type == 'focus_window':
                return f"Verified window focus for target '{contract.target}'."
            if contract.action_type == 'minimize_window':
                return f"Verified window minimize for target '{contract.target}'."
            if contract.action_type == 'maximize_window':
                return f"Verified window maximize for target '{contract.target}'."
            return f"Verified application action '{contract.action_type}' for target '{contract.target}'."
        if result.rollback_result.get("rolled_back"):
            return f"Application action '{contract.action_type}' failed verification and rollback was attempted for '{contract.target}'."
        reason = str((result.verification_result or {}).get('reason') or (result.execution_result or {}).get('reason') or 'verification_failed')
        if contract.action_type == 'open_app' and not bool(info.get('running') or info.get('is_running')):
            return f"Launch was requested for '{contract.target}', but SMGET could not verify that the application actually opened ({reason})."
        return f"Application action '{contract.action_type}' failed for target '{contract.target}' ({reason})."


class EmergencyInstinctExecutor(BaseExecutor):
    """Bounded executor for EmergencyInstinctActionContract packets.

    This executor makes the emergency path operational without granting raw physical
    authority. By default it stages/verifies the contract in simulate mode. Physical
    body/device dispatch only occurs when the contract explicitly carries
    allow_physical_dispatch=True and MSDC exposes a compatible dispatcher.
    """

    name = "emergency_instinct_executor"
    capability = "emergency_instinct"

    def preflight_check(self, contract: ActionContract) -> Tuple[bool, Dict[str, Any]]:
        meta = dict(contract.metadata or {})
        em_contract = meta.get("emergency_action_contract") if isinstance(meta.get("emergency_action_contract"), dict) else {}
        selected = em_contract.get("selected_action") if isinstance(em_contract.get("selected_action"), dict) else meta.get("selected_action")
        selected = selected if isinstance(selected, dict) else {}
        action_id = str(selected.get("action_id") or em_contract.get("selected_action_id") or contract.target or "").strip()
        if not action_id:
            return False, {"ok": False, "reason": "missing_emergency_selected_action"}
        if str(em_contract.get("schema") or "") != "SarahMemory.smget.emergency_action_contract.v1":
            return False, {"ok": False, "reason": "invalid_or_missing_emergency_contract_schema"}
        return True, {
            "ok": True,
            "reason": "emergency_contract_preflight_ready",
            "action_id": action_id,
            "allow_physical_dispatch": bool(em_contract.get("allow_physical_dispatch")),
        }

    def execute(self, contract: ActionContract) -> Dict[str, Any]:
        meta = dict(contract.metadata or {})
        em_contract = meta.get("emergency_action_contract") if isinstance(meta.get("emergency_action_contract"), dict) else {}
        selected = em_contract.get("selected_action") if isinstance(em_contract.get("selected_action"), dict) else {}
        action_id = str(selected.get("action_id") or em_contract.get("selected_action_id") or contract.target or "").strip()
        allow_physical = bool(em_contract.get("allow_physical_dispatch") or meta.get("allow_physical_dispatch"))

        # Default operational behavior: contract is accepted/staged, no physical actuation.
        if contract.execution_mode != MODE_APPLY or not allow_physical:
            return {
                "ok": True,
                "executed": False,
                "staged": True,
                "simulated": True,
                "action_id": action_id,
                "reason": "emergency_contract_staged; physical dispatch requires explicit allow_physical_dispatch and apply mode",
                "operator_core_active": True,
                "msdc_required_for_physical_action": True,
            }

        if _MSDC is None:
            return {
                "ok": True,
                "executed": False,
                "staged": True,
                "action_id": action_id,
                "reason": "MSDC unavailable; emergency contract retained as staged evidence",
            }

        try:
            fn = getattr(_MSDC, "msdc_dispatch_emergency_contract", None)
            if callable(fn):
                out = fn(em_contract, context={"operator_contract": contract.to_dict(), "caller": MODULE_NAME})
                return out if isinstance(out, dict) else {"ok": bool(out), "executed": bool(out), "raw_result": str(out)}
        except Exception as exc:
            return {"ok": False, "executed": False, "reason": "msdc_emergency_dispatch_exception", "error": str(exc)}

        return {
            "ok": True,
            "executed": False,
            "staged": True,
            "action_id": action_id,
            "reason": "MSDC emergency dispatcher not exposed; emergency contract retained as staged evidence",
        }

    def verify(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        ok = bool(execution_result.get("ok"))
        if execution_result.get("staged") or execution_result.get("simulated"):
            return ok, {"ok": ok, "verification": "emergency_contract_staged_and_auditable", "physical_action_verified": False}
        return ok, {"ok": ok, "verification": "emergency_dispatch_result_status", "physical_action_verified": bool(execution_result.get("executed"))}

    def rollback(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Dict[str, Any]:
        if execution_result.get("staged") or execution_result.get("simulated"):
            return {"ok": True, "rolled_back": False, "reason": "No physical action occurred; rollback not required."}
        return {"ok": False, "rolled_back": False, "reason": "Physical rollback must be handled by the owning MSDC driver."}

    def summarize_result(self, contract: ActionContract, result: ActionResult) -> str:
        action_id = str(contract.target or contract.action_type or "emergency_action")
        if result.success and (result.execution_result or {}).get("staged"):
            return f"Emergency instinct action '{action_id}' was accepted by OperatorCore and staged safely. No physical actuation was performed."
        if result.success and (result.execution_result or {}).get("executed"):
            return f"Emergency instinct action '{action_id}' was dispatched through MSDC and verified by OperatorCore result status."
        reason = str((result.execution_result or {}).get("reason") or (result.verification_result or {}).get("reason") or "verification_failed")
        return f"Emergency instinct action '{action_id}' did not complete ({reason})."


class RoboticBodyStagingExecutor(BaseExecutor):
    """Structured robotic body executor placeholder.

    This executor deliberately stages/simulates embodied actions only. Real
    actuation remains behind MSDC driver verification, SMGET authority,
    SecurityGovernor, AssuranceGate, and current perception evidence.
    """
    name = "robotic_body_staging_executor"
    capability = "robotic_body_control_staged"

    def preflight_check(self, contract: ActionContract) -> Tuple[bool, Dict[str, Any]]:
        meta = dict(contract.metadata or {})
        safety = meta.get("safety_envelope") if isinstance(meta.get("safety_envelope"), dict) else {}
        if contract.execution_mode == MODE_APPLY:
            return False, {
                "ok": False,
                "reason": "RoboticBodyStagingExecutor cannot perform apply-mode physical actuation.",
                "required_path": "verified MSDC robot driver + physical executor + SMGET apply authorization",
            }
        return True, {
            "ok": True,
            "reason": "robotic_body_staging_only",
            "safety_envelope": safety,
            "execution_authority": False,
        }

    def execute(self, contract: ActionContract) -> Dict[str, Any]:
        return {
            "ok": True,
            "executed": False,
            "simulated": True,
            "staged": True,
            "execution_authority": False,
            "reason": "Robotic body action staged only. No physical actuation occurred.",
            "body_target": contract.target,
            "safety_envelope": (contract.metadata or {}).get("safety_envelope") if isinstance((contract.metadata or {}).get("safety_envelope"), dict) else {},
            "required_before_apply": [
                "verified_body_part_driver",
                "fresh_perception_evidence",
                "safe_stop_available",
                "force_speed_torque_limits",
                "security_review",
                "assurance_review",
                "operator_audit",
            ],
        }

    def rollback(self, contract: ActionContract, execution_result: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "rolled_back": False, "reason": "No physical actuation occurred; rollback not required."}


_EXECUTOR_LOCK = threading.RLock()
class SimulationLearningExecutor(BaseExecutor):
    name = 'simulation_learning_executor'
    capability = 'simulation_learning_retention'

    def preflight_check(self, contract):
        try:
            from SarahMemorySynapes import evaluate_simulation_ttt_candidate
            p=contract.metadata.get('simulation_candidate',{})
            if (contract.execution_mode!=MODE_APPLY or contract.action_type!='retain_simulation_evidence'
                    or contract.origin!='api.server.appself.simulation_learning' or contract.requires_confirmation
                    or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only() or p.get('consent') is not True):
                return False, {'ok':False,'reason':'scope_or_consent_denied'}
            if p.get('domain')=='pathfinder':
                from SarahMemorySynapes import evaluate_simulation_pathfinder_candidate, simulation_pathfinder_dataset
                if contract.target_ref!=simulation_pathfinder_dataset(p.get('actions')): return False, {'ok':False,'reason':'wrong_dataset'}
                review=evaluate_simulation_pathfinder_candidate(p.get('summary'),p.get('actions'),user_consented=True)
            elif p.get('domain')=='htp':
                from SarahMemorySynapes import evaluate_simulation_htp_candidate
                if contract.target_ref!='sm_simulation_htp_integrity_v1': return False, {'ok':False,'reason':'wrong_dataset'}
                review=evaluate_simulation_htp_candidate(p.get('summary'),p.get('actions'),user_consented=True)
            elif p.get('domain')=='motor':
                from SarahMemorySynapes import evaluate_simulation_motor_candidate
                if contract.target_ref!='sm_simulation_motor_v1': return False, {'ok':False,'reason':'wrong_dataset'}
                review=evaluate_simulation_motor_candidate(p.get('summary'),p.get('weights'),user_consented=True)
            elif p.get('domain')=='vocabulary':
                from SarahMemorySynapes import evaluate_simulation_vocabulary_candidate
                if contract.target_ref!='sm_simulation_vocabulary_v1': return False, {'ok':False,'reason':'wrong_dataset'}
                review=evaluate_simulation_vocabulary_candidate(p.get('summary'),p.get('weights'),user_consented=True)
            elif p.get('domain')=='ocr':
                from SarahMemorySynapes import evaluate_simulation_ocr_candidate
                if contract.target_ref!='sm_simulation_ocr_v1': return False, {'ok':False,'reason':'wrong_dataset'}
                review=evaluate_simulation_ocr_candidate(p.get('summary'),p.get('weights'),user_consented=True)
            else:
                if contract.target_ref!='sm_simulation_ttt_v1': return False, {'ok':False,'reason':'wrong_dataset'}
                review=evaluate_simulation_ttt_candidate(p.get('summary'),p.get('actions'),user_consented=True)
            return review.get('ok') is True, {'ok':review.get('ok') is True,'reason':'independent_comparison_and_scope'}
        except Exception:
            return False, {'ok':False,'reason':'verification_unavailable'}

    def execute(self, contract):
        from SarahMemorySynapes import evaluate_simulation_ttt_candidate, _commit_simulation_ttt_evidence
        p=contract.metadata['simulation_candidate']
        if p.get('domain')=='pathfinder':
            from SarahMemorySynapes import evaluate_simulation_pathfinder_candidate, _commit_simulation_pathfinder_evidence, simulation_pathfinder_dataset
            review=evaluate_simulation_pathfinder_candidate(p['summary'],p['actions'],user_consented=p['consent'])
            if not review.get('ok') or contract.target_ref!=simulation_pathfinder_dataset(p['actions']) or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'executed':False,'reason':'candidate_denied'}
            return _commit_simulation_pathfinder_evidence(review['evidence'],contract.contract_id)
        if p.get('domain')=='htp':
            from SarahMemorySynapes import evaluate_simulation_htp_candidate, _commit_simulation_htp_evidence
            review=evaluate_simulation_htp_candidate(p['summary'],p['actions'],user_consented=p['consent'])
            if not review.get('ok') or contract.target_ref!='sm_simulation_htp_integrity_v1' or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'executed':False,'reason':'candidate_denied'}
            return _commit_simulation_htp_evidence(review['evidence'],contract.contract_id)
        if p.get('domain')=='motor':
            from SarahMemorySynapes import evaluate_simulation_motor_candidate, _commit_simulation_motor_evidence
            review=evaluate_simulation_motor_candidate(p['summary'],p['weights'],user_consented=p['consent'])
            if not review.get('ok') or contract.target_ref!='sm_simulation_motor_v1' or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'executed':False,'reason':'candidate_denied'}
            return _commit_simulation_motor_evidence(p['weights'],review['evidence'],contract.contract_id)
        if p.get('domain')=='vocabulary':
            from SarahMemorySynapes import evaluate_simulation_vocabulary_candidate, _commit_simulation_vocabulary_evidence
            review=evaluate_simulation_vocabulary_candidate(p['summary'],p['weights'],user_consented=p['consent'])
            if not review.get('ok') or contract.target_ref!='sm_simulation_vocabulary_v1' or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'executed':False,'reason':'candidate_denied'}
            return _commit_simulation_vocabulary_evidence(p['weights'],review['evidence'],contract.contract_id)
        if p.get('domain')=='ocr':
            from SarahMemorySynapes import evaluate_simulation_ocr_candidate, _commit_simulation_ocr_evidence
            review=evaluate_simulation_ocr_candidate(p['summary'],p['weights'],user_consented=p['consent'])
            if not review.get('ok') or contract.target_ref!='sm_simulation_ocr_v1' or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'executed':False,'reason':'candidate_denied'}
            return _commit_simulation_ocr_evidence(p['weights'],review['evidence'],contract.contract_id)
        review=evaluate_simulation_ttt_candidate(p['summary'],p['actions'],user_consented=p['consent'])
        if not review.get('ok') or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'executed':False,'reason':'candidate_denied'}
        return _commit_simulation_ttt_evidence(review['evidence'],contract.contract_id)

    def verify(self, contract, execution_result):
        try:
            from SarahMemorySynapes import get_verified_simulation_knowledge, evaluate_simulation_ttt_candidate, _simulation_ttt_rows
            from SarahMemoryLedger import record_governance_receipt
            p=contract.metadata['simulation_candidate']
            if p.get('domain')=='pathfinder':
                from SarahMemorySynapes import evaluate_simulation_pathfinder_candidate, _simulation_pathfinder_rows, get_verified_simulation_pathfinder_knowledge, simulation_pathfinder_dataset
                if contract.target_ref!=simulation_pathfinder_dataset(p.get('actions')):return False, {'reason':'wrong_dataset'}
                review=evaluate_simulation_pathfinder_candidate(p['summary'],p['actions'],user_consented=p['consent'])
                if not review.get('ok') or execution_result.get('ok') is not True: return False, {'reason':'retention_failed'}
                expected=_simulation_pathfinder_rows(review['evidence'])[0][2]
                read=get_verified_simulation_pathfinder_knowledge()
                if not read.get('ok') or execution_result.get('hashes')!=[expected] or expected not in {r['sha256'] for r in read['records']}: return False, {'reason':'readback_failed'}
                if execution_result.get('inserted'):
                    receipt=record_governance_receipt('simulation_learning','RETENTION_VERIFIED',subject_id=contract.contract_id,verdict='VERIFIED',payload={'hashes':[expected],'precommit_receipt':execution_result.get('receipt_id')},summary='Synthetic relay policy; no production routing promotion')
                    if receipt.get('ok') is not True or not receipt.get('receipt_id'): return False, {'reason':'audit_failed'}
                return True, {'ok':True,'verified':True,'records':1,'new_records':len(execution_result.get('inserted',[])),'execution_authority':False}
            if p.get('domain')=='htp':
                from SarahMemorySynapes import evaluate_simulation_htp_candidate, _simulation_htp_rows, get_verified_simulation_htp_knowledge
                review=evaluate_simulation_htp_candidate(p['summary'],p['actions'],user_consented=p['consent'])
                if not review.get('ok') or execution_result.get('ok') is not True: return False, {'reason':'retention_failed'}
                expected={r[2] for r in _simulation_htp_rows(review['evidence'])}
                read=get_verified_simulation_htp_knowledge()
                if not read.get('ok') or set(execution_result.get('hashes',[]))!=expected or not expected.issubset({r['sha256'] for r in read['records']}): return False, {'reason':'readback_failed'}
                if execution_result.get('inserted'):
                    receipt=record_governance_receipt('simulation_learning','RETENTION_VERIFIED',subject_id=contract.contract_id,verdict='VERIFIED',payload={'hashes':sorted(expected),'precommit_receipt':execution_result.get('receipt_id')},summary='Public integrity fixture replay; no production policy promotion')
                    if receipt.get('ok') is not True or not receipt.get('receipt_id'): return False, {'reason':'audit_failed'}
                return True, {'ok':True,'verified':True,'records':len(expected),'new_records':len(execution_result.get('inserted',[])),'execution_authority':False}
            if p.get('domain')=='motor':
                from SarahMemorySynapes import evaluate_simulation_motor_candidate, _simulation_motor_row, get_verified_simulation_motor_knowledge
                review=evaluate_simulation_motor_candidate(p['summary'],p['weights'],user_consented=p['consent'])
                if not review.get('ok') or execution_result.get('ok') is not True: return False, {'reason':'retention_failed'}
                expected=_simulation_motor_row(p['weights'],review['evidence'])[2]
                read=get_verified_simulation_motor_knowledge()
                if not read.get('ok') or execution_result.get('hashes')!=[expected] or expected not in {r['sha256'] for r in read['records']}: return False, {'reason':'readback_failed'}
                if execution_result.get('inserted'):
                    receipt=record_governance_receipt('simulation_learning','RETENTION_VERIFIED',subject_id=contract.contract_id,verdict='VERIFIED',payload={'hashes':[expected],'precommit_receipt':execution_result.get('receipt_id')},summary='Synthetic tracking benchmark and readback; no general model promotion')
                    if receipt.get('ok') is not True or not receipt.get('receipt_id'): return False, {'reason':'audit_failed'}
                return True, {'ok':True,'verified':True,'records':1,'new_records':len(execution_result.get('inserted',[])),'execution_authority':False}
            if p.get('domain')=='vocabulary':
                from SarahMemorySynapes import evaluate_simulation_vocabulary_candidate, _simulation_vocabulary_row, get_verified_simulation_vocabulary_knowledge
                review=evaluate_simulation_vocabulary_candidate(p['summary'],p['weights'],user_consented=p['consent'])
                if not review.get('ok') or execution_result.get('ok') is not True: return False, {'reason':'retention_failed'}
                expected=_simulation_vocabulary_row(p['weights'],review['evidence'])[2]
                read=get_verified_simulation_vocabulary_knowledge()
                if not read.get('ok') or execution_result.get('hashes')!=[expected] or expected not in {r['sha256'] for r in read['records']}: return False, {'reason':'readback_failed'}
                if execution_result.get('inserted'):
                    receipt=record_governance_receipt('simulation_learning','RETENTION_VERIFIED',subject_id=contract.contract_id,verdict='VERIFIED',payload={'hashes':[expected],'precommit_receipt':execution_result.get('receipt_id')},summary='Curated vocabulary reference and readback; no general model promotion')
                    if receipt.get('ok') is not True or not receipt.get('receipt_id'): return False, {'reason':'audit_failed'}
                return True, {'ok':True,'verified':True,'records':1,'new_records':len(execution_result.get('inserted',[])),'execution_authority':False}
            if p.get('domain')=='ocr':
                from SarahMemorySynapes import evaluate_simulation_ocr_candidate, _simulation_ocr_row, get_verified_simulation_ocr_knowledge
                review=evaluate_simulation_ocr_candidate(p['summary'],p['weights'],user_consented=p['consent'])
                if not review.get('ok') or execution_result.get('ok') is not True: return False, {'reason':'retention_failed'}
                expected=_simulation_ocr_row(p['weights'],review['evidence'])[2]
                read=get_verified_simulation_ocr_knowledge()
                if not read.get('ok') or execution_result.get('hashes')!=[expected] or expected not in {r['sha256'] for r in read['records']}: return False, {'reason':'readback_failed'}
                if execution_result.get('inserted'):
                    receipt=record_governance_receipt('simulation_learning','RETENTION_VERIFIED',subject_id=contract.contract_id,verdict='VERIFIED',payload={'hashes':[expected],'precommit_receipt':execution_result.get('receipt_id')},summary='Synthetic glyph benchmark and readback; no general model promotion')
                    if receipt.get('ok') is not True or not receipt.get('receipt_id'): return False, {'reason':'audit_failed'}
                return True, {'ok':True,'verified':True,'records':1,'new_records':len(execution_result.get('inserted',[])),'execution_authority':False}
            review=evaluate_simulation_ttt_candidate(p['summary'],p['actions'],user_consented=p['consent'])
            if not review.get('ok') or execution_result.get('ok') is not True: return False, {'reason':'retention_failed'}
            expected={r[2] for r in _simulation_ttt_rows(review['evidence'])}
            read=get_verified_simulation_knowledge()
            if not read.get('ok') or set(execution_result.get('hashes',[]))!=expected or not expected.issubset({r['sha256'] for r in read['records']}):
                return False, {'reason':'readback_failed'}
            if execution_result.get('inserted'):
                receipt=record_governance_receipt('simulation_learning','RETENTION_VERIFIED',subject_id=contract.contract_id,verdict='VERIFIED',payload={'hashes':sorted(expected),'precommit_receipt':execution_result.get('receipt_id')},summary='Readback and exact minimax verification; simulation scope only')
                if receipt.get('ok') is not True or not receipt.get('receipt_id'): return False, {'reason':'audit_failed'}
            return True, {'ok':True,'verified':True,'records':len(expected),'new_records':len(execution_result.get('inserted',[])),'execution_authority':False}
        except Exception:
            return False, {'reason':'verification_unavailable'}

    def rollback(self, contract, execution_result):
        if contract.metadata.get('simulation_candidate',{}).get('domain')=='pathfinder':
            from SarahMemorySynapes import _rollback_simulation_pathfinder_evidence, simulation_pathfinder_dataset
            dataset=simulation_pathfinder_dataset(contract.metadata['simulation_candidate'].get('actions'))
            if contract.target_ref!=dataset:return {'ok':False,'rolled_back':False,'reason':'wrong_dataset'}
            return _rollback_simulation_pathfinder_evidence(execution_result.get('inserted',[]),version=2 if dataset=='sm_simulation_pathfinder_v2' else 1)
        if contract.metadata.get('simulation_candidate',{}).get('domain')=='htp':
            from SarahMemorySynapes import _rollback_simulation_htp_evidence
            return _rollback_simulation_htp_evidence(execution_result.get('inserted',[]))
        if contract.metadata.get('simulation_candidate',{}).get('domain')=='motor':
            from SarahMemorySynapes import _rollback_simulation_motor_evidence
            return _rollback_simulation_motor_evidence(execution_result.get('inserted',[]))
        if contract.metadata.get('simulation_candidate',{}).get('domain')=='vocabulary':
            from SarahMemorySynapes import _rollback_simulation_vocabulary_evidence
            return _rollback_simulation_vocabulary_evidence(execution_result.get('inserted',[]))
        if contract.metadata.get('simulation_candidate',{}).get('domain')=='ocr':
            from SarahMemorySynapes import _rollback_simulation_ocr_evidence
            return _rollback_simulation_ocr_evidence(execution_result.get('inserted',[]))
        from SarahMemorySynapes import _rollback_simulation_ttt_evidence
        return _rollback_simulation_ttt_evidence(execution_result.get('inserted',[]))


# C05H-Y: the evidence archive has a dedicated, non-generic executor. No
# external-domain success claim, unrestricted SQL, model or World mutation.
class MediaStudyEvidenceExecutor(BaseExecutor):
    name = "media_study_evidence_executor"
    capability = "media_study_evidence_retention"

    def preflight_check(self, contract):
        try:
            from SarahMemorySynapes import evaluate_media_study_evidence
            packet = contract.metadata.get("media_evidence_candidate", {})
            if (contract.execution_mode != MODE_APPLY or contract.action_type != "retain_media_study_evidence"
                    or contract.origin != "api.server.appmedia.study" or contract.target_ref != "sm_media_study_evidence_v1"
                    or contract.requires_confirmation or _flag("SAFE_MODE", True) or packet.get("consent") is not True):
                return False, {"ok": False, "reason": "scope_or_consent_denied"}
            checked = evaluate_media_study_evidence(packet.get("candidate"), user_consented=True)
            return checked.get("ok") is True, {"ok": checked.get("ok") is True, "reason": "compare_and_compass_scope"}
        except Exception:
            return False, {"ok": False, "reason": "verification_unavailable"}

    def execute(self, contract):
        from SarahMemorySynapes import _commit_media_study_evidence
        ok, _ = self.preflight_check(contract)
        if not ok or contract.deadline_status().get("expired"):
            return {"ok": False, "executed": False, "reason": "candidate_denied"}
        return _commit_media_study_evidence(contract.metadata["media_evidence_candidate"]["candidate"], contract.contract_id)

    def verify(self, contract, execution_result):
        try:
            from SarahMemorySynapes import evaluate_media_study_evidence, read_media_study_evidence
            from SarahMemoryLedger import record_governance_receipt
            packet = contract.metadata["media_evidence_candidate"]
            checked = evaluate_media_study_evidence(packet["candidate"], user_consented=packet["consent"])
            if checked.get("ok") is not True or execution_result.get("ok") is not True or execution_result.get("sha256") != checked.get("sha256"):
                return False, {"reason": "retention_failed"}
            read = read_media_study_evidence(digest=checked["sha256"])
            if read.get("ok") is not True or len(read.get("records", [])) != 1:
                return False, {"reason": "readback_failed"}
            row = read["records"][0]
            if row.get("sha256") != checked["sha256"] or any(row.get(key) != value for key, value in checked["record"].items()):
                return False, {"reason": "readback_mismatch"}
            if execution_result.get("inserted"):
                receipt = record_governance_receipt("media_learning", "MEDIA_EVIDENCE_READBACK_VERIFIED", subject_id=contract.contract_id,
                    verdict="VERIFIED", payload={"sha256": checked["sha256"], "precommit_receipt": execution_result.get("receipt_id"), "claim_verified": row["verified"]},
                    summary="Verified archive integrity, not source authenticity or general factual truth.")
                if receipt.get("ok") is not True or not receipt.get("receipt_id"):
                    return False, {"reason": "audit_failed"}
            return True, {"ok": True, "verified": True, "sha256": checked["sha256"], "claim_verified": row["verified"], "execution_authority": False}
        except Exception:
            return False, {"reason": "verification_unavailable"}

    def rollback(self, contract, execution_result):
        from SarahMemorySynapes import _rollback_media_study_evidence
        return _rollback_media_study_evidence(execution_result.get("inserted"), contract.contract_id)


class MediaKnowledgeLifecycleExecutor(BaseExecutor):
    name = "media_knowledge_lifecycle_executor"
    capability = "media_knowledge_lifecycle"

    def __init__(self):
        self._undo = {}
        self._lock = threading.Lock()

    def preflight_check(self, contract):
        try:
            import re
            from SarahMemorySynapes import read_media_knowledge_state
            from SarahMemoryAgentFirewall import inspect_payload
            packet = contract.metadata.get("media_knowledge", {})
            action, digest = packet.get("action"), packet.get("digest")
            if (set(packet) != {"action","digest","consent"} or packet["consent"] is not True
                    or action not in ("promote","delete","revoke") or not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest)
                    or contract.execution_mode != MODE_APPLY or contract.action_type != action+"_media_knowledge"
                    or contract.origin != "api.server.appmedia.study" or contract.target_ref != "sm_media_application_knowledge_v1"
                    or contract.target != "synapses.db" or contract.capability_name != self.capability or contract.executor_name != self.name
                    or contract.required_permissions != ["FilesystemWrite"] or contract.risk_level != RISK_TIER_2
                    or contract.requires_confirmation or _flag("SAFE_MODE",True)):
                return False,{"reason":"scope_or_consent_denied"}
            firewall = inspect_payload({"media_knowledge":packet},source="operator.media_knowledge",remote_addr="127.0.0.1")
            if firewall.get("verdict") != "ALLOW":
                return False,{"reason":"firewall_denied"}
            state = read_media_knowledge_state(digest)
            ok = state.get("ok") is True and not state.get("missing") and (action == "delete" or (action == "revoke" and state.get("promoted") is True) or (action == "promote" and state.get("eligible") is True))
            return ok,{"ok":ok,"reason":"revalidated_knowledge_scope"}
        except Exception:
            return False,{"reason":"knowledge_preflight_unavailable"}

    def execute(self, contract):
        from SarahMemorySynapes import _commit_media_knowledge_action
        ok,_ = self.preflight_check(contract)
        if not ok or contract.deadline_status().get("expired"):
            return {"ok":False,"executed":False,"reason":"knowledge_denied"}
        packet = contract.metadata["media_knowledge"]
        if packet["action"] in ("delete","revoke"):
            from SarahMemorySecurityGovernor import _consume_local_media_delete_confirmation
            if not _consume_local_media_delete_confirmation(contract.to_dict()):
                return {"ok":False,"executed":False,"reason":"independent_confirmation_required"}
        result,undo = _commit_media_knowledge_action(packet["action"],packet["digest"],contract.contract_id)
        if undo is not None:
            self._undo[contract.contract_id] = undo
        return result

    def verify(self, contract, execution_result):
        try:
            from SarahMemorySynapes import read_media_knowledge_state
            from SarahMemoryLedger import record_governance_receipt
            packet = contract.metadata["media_knowledge"]
            action,digest = packet["action"],packet["digest"]
            if execution_result.get("ok") is not True or execution_result.get("digest") != digest or execution_result.get("action") != action:
                return False,{"reason":"knowledge_execution_failed"}
            state = read_media_knowledge_state(digest)
            if state.get("ok") is not True or (action == "delete" and state.get("missing") is not True) or (action == "promote" and state.get("promoted") is not True) or (action == "revoke" and (state.get("missing") is True or state.get("promoted") is not False)):
                return False,{"reason":"knowledge_readback_failed"}
            receipt = record_governance_receipt("media_learning","MEDIA_KNOWLEDGE_READBACK_VERIFIED",subject_id=contract.contract_id,
                verdict="VERIFIED",payload={"action":action,"evidence_sha256":digest},
                metadata={"action":action,"evidence_sha256":digest,"scope":"archive_lifecycle_only"},
                summary="Archive lifecycle readback; not source identity verification.")
            if receipt.get("ok") is not True or not receipt.get("receipt_id"):
                return False,{"reason":"knowledge_audit_failed"}
            return True,{"ok":True,"verified":True,"action":action,"digest":digest,"execution_authority":False}
        except Exception:
            return False,{"reason":"knowledge_verification_unavailable"}

    def rollback(self, contract, execution_result):
        from SarahMemorySynapes import _rollback_media_knowledge_action
        return _rollback_media_knowledge_action(contract.metadata["media_knowledge"]["digest"],self._undo.get(contract.contract_id),contract.contract_id)


_EXECUTORS: Dict[str, BaseExecutor] = {
    NoOpExecutor.name: NoOpExecutor(),
    SimulationLearningExecutor.name: SimulationLearningExecutor(),
    MediaStudyEvidenceExecutor.name: MediaStudyEvidenceExecutor(),
    MediaKnowledgeLifecycleExecutor.name: MediaKnowledgeLifecycleExecutor(),
    SoftwareControlExecutor.name: SoftwareControlExecutor(),
    EmergencyInstinctExecutor.name: EmergencyInstinctExecutor(),
    RoboticBodyStagingExecutor.name: RoboticBodyStagingExecutor(),
}


def register_executor(name: str, executor: BaseExecutor) -> bool:
    if not name or executor is None:
        return False
    with _EXECUTOR_LOCK:
        _EXECUTORS[str(name).strip()] = executor
    return True


def get_executor(name: str) -> Optional[BaseExecutor]:
    with _EXECUTOR_LOCK:
        return _EXECUTORS.get(str(name or "").strip())


def executor_registry_snapshot() -> Dict[str, Dict[str, Any]]:
    with _EXECUTOR_LOCK:
        return {
            k: {
                "name": getattr(v, "name", k),
                "capability": getattr(v, "capability", "unknown"),
                "type": v.__class__.__name__,
            }
            for k, v in _EXECUTORS.items()
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _positive_gate(out: Any) -> bool:
    """A governance/security/assurance response must positively and consistently allow."""
    return (isinstance(out, dict) and out.get("allow") is True and out.get("ok") is not False and
            str(out.get("decision") or "").strip().upper() in {"ALLOW", "ALLOW_WITH_CONSTRAINTS"})


def _flag(name: str, default: bool = False) -> bool:
    try:
        v = getattr(config, name, default)
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        return default


def _safe_mode() -> bool:
    return _flag("SAFE_MODE", False)


def _local_only() -> bool:
    return _flag("LOCAL_ONLY_MODE", False)


def _neosky_armed() -> bool:
    return _flag("NEOSKYMATRIX", False) and _flag("DEVELOPERSMODE", False)


def _registered_core_modules(capability: Optional[str] = None) -> Dict[str, Any]:
    try:
        fn = getattr(config, "sm_get_registered_core_modules", None)
        if callable(fn):
            data = fn(capability=capability) if capability is not None else fn()
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _core_module_approved(module_name: str, capability: Optional[str] = None, import_obj: Any = None) -> bool:
    key = os.path.splitext(os.path.basename(str(module_name or "").strip()))[0]
    try:
        fn = getattr(config, "sm_is_core_module_approved", None)
        if callable(fn):
            return bool(fn(key, capability=capability))
    except Exception:
        pass
    return False  # An imported module is not proof of registry approval.


def _governance_profile() -> Dict[str, Any]:
    try:
        fn = getattr(config, "sm_get_core_governance_profile", None)
        if callable(fn):
            data = fn()
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _session_id_from_meta(meta: Optional[Dict[str, Any]]) -> str:
    meta = dict(meta or {})
    for key in ("session_id", "sessionId", "sid", "chat_id", "chatId", "client_id", "clientId"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return uuid.uuid4().hex


def _infer_primary_lane(intent_label: str, output_type: str = "") -> str:
    t = str(intent_label or "").strip().lower()
    if t in {"creative", "creative_request", "build_request"}:
        return "creative"
    if t in {"diagnostics", "device_query", "system_control"}:
        return "system"
    if t in {"network_request", "network_access"}:
        return "network"
    if t in {"open_app", "close_quit", "window_mgmt", "play_media", "command"}:
        return "action"
    if output_type in {"action", "command"}:
        return "action"
    return "answer"


def _infer_action_type(intent_label: str, parsed_command: Optional[Dict[str, Any]], user_goal: str) -> str:
    t = str(intent_label or "").strip().lower()
    cmd = parsed_command or {}
    action = str(cmd.get("action") or "").strip().lower()
    if action in {"open", "launch", "start", "run"}:
        return "open_app"
    if action in {"close", "terminate", "quit", "exit", "kill"}:
        return "close_app"
    if action == "maximize":
        return "maximize_window"
    if action == "minimize":
        return "minimize_window"
    if action in {"focus", "bring"}:
        return "focus_window"
    if t in {"open_app"}:
        return "open_app"
    if t in {"window_mgmt"}:
        return "focus_window"
    if t in {"play_media"}:
        return "play_media"
    if t in {"diagnostics"}:
        return "run_diagnostics"
    if t in {"network_request", "network_access"}:
        return "network_operation"
    if t in {"creative", "creative_request", "build_request"}:
        return "create_artifact"
    if any(k in (user_goal or "").lower() for k in ("open ", "launch ", "start ")):
        return "open_app"
    return t or "general_action"


def _infer_target(parsed_command: Optional[Dict[str, Any]], proposed_action: Optional[Dict[str, Any]], user_goal: str) -> Tuple[str, str]:
    cmd = parsed_command or {}
    pa = proposed_action or {}
    entities = dict(pa.get('entities') or {}) if isinstance(pa.get('entities'), dict) else {}
    subject = str(pa.get('target') or entities.get('target_app_exec') or entities.get('target_app') or cmd.get("subject") or cmd.get("app_name") or cmd.get("target") or "").strip()
    if subject:
        return subject, subject
    text = str(user_goal or "").strip()
    return text[:120], text[:120]


def _looks_like_robotic_action(action_type: str, primary_lane: str, target: str) -> bool:
    joined = " ".join([str(action_type or "").lower(), str(primary_lane or "").lower(), str(target or "").lower()])
    return any(k in joined for k in ("robot", "servo", "gripper", "arm", "hand", "leg", "locomotion", "walk", "move", "posture", "balance", "torque", "force"))


def _infer_capability_and_executor(action_type: str, primary_lane: str, target: str, execution_mode: str) -> Tuple[str, str, List[str]]:
    permissions: List[str] = []
    if _looks_like_robotic_action(action_type, primary_lane, target):
        permissions = ["robotic.body.stage", "msdc.body_map.read", "safe_stop.required"]
        return "robotic_body_control_staged", RoboticBodyStagingExecutor.name, permissions
    if action_type in {"open_app", "close_app", "maximize_window", "minimize_window", "focus_window"}:
        permissions = ["app.control.local"]
        return "software_interaction", SoftwareControlExecutor.name, permissions
    if action_type == "run_diagnostics":
        permissions = ["system.diagnostics.read"]
        return "diagnostics", NoOpExecutor.name, permissions
    if primary_lane == "creative":
        permissions = ["creative.generate"]
        return "creative_lane", NoOpExecutor.name, permissions
    if primary_lane == "network":
        permissions = ["network.request.local" if _local_only() else "network.request.controlled"]
        return "network_lane", NoOpExecutor.name, permissions
    if execution_mode in {MODE_SIMULATE, MODE_DRAFT}:
        permissions = ["simulate.only"]
    return "generic_action", NoOpExecutor.name, permissions


def _infer_risk_level(action_type: str, primary_lane: str, execution_mode: str) -> str:
    if _looks_like_robotic_action(action_type, primary_lane, ""):
        return "TIER_ROBOT_OBSERVE_ONLY" if execution_mode in {MODE_SIMULATE, MODE_DRAFT} else "TIER_ROBOT_LOCOMOTION"
    if execution_mode in {MODE_SIMULATE, MODE_DRAFT}:
        return RISK_TIER_0
    if action_type in {"open_app", "close_app", "maximize_window", "minimize_window", "focus_window", "play_media"}:
        return RISK_TIER_1
    if action_type in {"run_diagnostics", "create_artifact"}:
        return RISK_TIER_2
    if primary_lane == "network":
        return RISK_TIER_4
    return RISK_TIER_2


def _default_preconditions(action_type: str, target: str, primary_lane: str) -> List[str]:
    checks: List[str] = []
    if target:
        checks.append("target_present")
    if action_type in {"open_app", "close_app", "maximize_window", "minimize_window", "focus_window"}:
        checks.append("executor_registered")
        checks.append("app_surface_allowed")
    if primary_lane == "network":
        checks.append("network_policy_allows")
    if _looks_like_robotic_action(action_type, primary_lane, target):
        checks.extend(["msdc_body_map_present", "smget_authority_required", "safe_stop_path_declared", "fresh_perception_required_before_apply"])
    if _safe_mode():
        checks.append("safe_mode_considered")
    return checks


def _default_verification_checks(action_type: str, target: str, execution_mode: str) -> List[VerificationCheck]:
    if execution_mode in {MODE_SIMULATE, MODE_DRAFT}:
        return [VerificationCheck(name="staged_only", description="Execution remained in a non-apply mode.", expected=True)]
    if _looks_like_robotic_action(action_type, "", target):
        return [
            VerificationCheck(name="safe_stop_available", description="Confirm a safe-stop path exists before physical robot execution.", evidence_key="safe_stop_available", expected=True),
            VerificationCheck(name="fresh_perception", description="Confirm current perception evidence is fresh before robot motion.", evidence_key="current_perception_fresh", expected=True),
            VerificationCheck(name="body_driver_verified", description="Confirm target robot body-part driver is verified.", evidence_key="body_part_driver_verified", expected=True),
        ]
    if action_type == "open_app":
        return [
            VerificationCheck(name="target_launched", description=f"Confirm that '{target}' is running or reachable.", evidence_key="running", expected=True),
        ]
    if action_type == "close_app":
        return [
            VerificationCheck(name="target_closed", description=f"Confirm that '{target}' is no longer running.", evidence_key="running", expected=False),
        ]
    return [VerificationCheck(name="executor_reported_success", description="Executor must report success.", evidence_key="ok", expected=True)]


def _default_rollback_plan(action_type: str, target: str, execution_mode: str) -> List[RollbackStep]:
    if execution_mode in {MODE_SIMULATE, MODE_DRAFT}:
        return [RollbackStep(name="noop", description="No rollback required for staged-only execution.")]
    if _looks_like_robotic_action(action_type, "", target):
        return [RollbackStep(name="safe_stop", description="Execute physical safe-stop through MSDC if robot actuation begins.", required=True, action_ref="safe_stop")]
    if action_type == "open_app":
        return [RollbackStep(name="close_target", description=f"Attempt to close '{target}' if launch succeeds but verification fails.", required=False, action_ref="close_app")]
    return [RollbackStep(name="report_only", description="No structured rollback available; report bounded failure.", required=False)]


def _safe_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return "{}"


# ---------------------------------------------------------------------------
# Operator core
# ---------------------------------------------------------------------------
class SarahMemoryOperatorCore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        _ensure_tables()

    def _transition(self, contract: ActionContract, state: str, reason: str, *, meta: Optional[Dict[str, Any]] = None) -> None:
        contract.add_transition(state, reason, meta=meta)
        log_operator_event(contract.contract_id, state, "state_transition", reason, meta=meta)

    def build_action_contract(
        self,
        user_goal: str,
        *,
        origin: str = "unknown",
        meta: Optional[Dict[str, Any]] = None,
        proposed_action: Optional[Dict[str, Any]] = None,
        execution_mode: str = MODE_DRAFT,
    ) -> ActionContract:
        meta = dict(meta or {})
        proposed_action = dict(proposed_action or {})
        mode = str(execution_mode or meta.get("execution_mode") or MODE_DRAFT).strip().lower()
        if mode not in _ALLOWED_EXECUTION_MODES:
            mode = MODE_DRAFT

        parsed_command: Dict[str, Any] = {}
        intent_label = "general"
        output_type = ""
        surface_action = "open"

        if _AdvCU is not None:
            try:
                fn_intent = getattr(_AdvCU, "classify_intent", None)
                if callable(fn_intent):
                    intent_label = str(fn_intent(user_goal) or intent_label)
            except Exception:
                pass
            try:
                fn_parse = getattr(_AdvCU, "parse_command", None)
                if callable(fn_parse):
                    parsed = fn_parse(user_goal)
                    if hasattr(parsed, "__dict__"):
                        parsed_command = {k: v for k, v in vars(parsed).items() if not k.startswith("_")}
                    elif isinstance(parsed, dict):
                        parsed_command = dict(parsed)
            except Exception:
                parsed_command = {}
            try:
                fn_packet = getattr(_AdvCU, "build_semantic_packet", None)
                if callable(fn_packet):
                    pkt = fn_packet(user_goal)
                    if isinstance(pkt, dict):
                        output_type = str(pkt.get("output_type") or output_type)
                        meta.setdefault("semantic_packet", pkt)
            except Exception:
                pass

        surface_action = str(parsed_command.get("action") or proposed_action.get("action") or surface_action).strip().lower() or "open"
        primary_lane = _infer_primary_lane(intent_label, output_type)
        action_type = str(proposed_action.get('action_type') or _infer_action_type(intent_label, parsed_command, user_goal) or 'general_action').strip().lower()
        target, target_ref = _infer_target(parsed_command, proposed_action, user_goal)
        if action_type in {'open_app', 'close_app', 'maximize_window', 'minimize_window', 'focus_window'} and _Si is not None:
            try:
                norm_fn = getattr(_Si, '_normalize_app_alias', None)
                if callable(norm_fn):
                    normalized_target = str(norm_fn(target) or target).strip()
                    if normalized_target:
                        target = normalized_target
                        target_ref = normalized_target
            except Exception:
                pass
        capability_name, executor_name, permissions = _infer_capability_and_executor(action_type, primary_lane, target, mode)
        risk_level = _infer_risk_level(action_type, primary_lane, mode)

        deadline_seconds_raw = proposed_action.get("deadline_seconds", meta.get("deadline_seconds"))
        state_deadline_ts: Optional[float] = None
        if deadline_seconds_raw is not None:
            try:
                deadline_seconds = max(0.05, min(86400.0, float(deadline_seconds_raw)))
                state_deadline_ts = time.time() + deadline_seconds
            except Exception:
                state_deadline_ts = time.time()
        controller_identity = str(proposed_action.get("controller_identity") or meta.get("controller_identity") or "").strip()[:200]
        current_control_owner = str(proposed_action.get("current_control_owner") or meta.get("current_control_owner") or controller_identity).strip()[:200]
        evidence_timestamp_raw = proposed_action.get("evidence_timestamp", meta.get("evidence_timestamp", meta.get("current_perception_timestamp")))
        evidence_timestamp: Optional[float] = None
        if evidence_timestamp_raw is not None:
            try:
                evidence_timestamp = float(evidence_timestamp_raw)
            except Exception:
                evidence_timestamp = None
        evidence_lifetime_raw = proposed_action.get("evidence_useful_lifetime_seconds", meta.get("evidence_useful_lifetime_seconds", meta.get("freshness_tau_seconds")))
        evidence_lifetime: Optional[float] = None
        if evidence_lifetime_raw is not None:
            try:
                evidence_lifetime = max(0.001, float(evidence_lifetime_raw))
            except Exception:
                evidence_lifetime = None
        try:
            minimum_freshness = max(0.0, min(1.0, float(proposed_action.get("minimum_freshness", meta.get("minimum_freshness", 0.50)) or 0.50)))
        except Exception:
            minimum_freshness = 0.50
        safe_stop_required = bool(proposed_action.get("safe_stop_required", meta.get("safe_stop_required", False)))
        safe_stop_available = bool(proposed_action.get("safe_stop_available", meta.get("safe_stop_available", False)))
        expected_witness = proposed_action.get("expected_witness") if isinstance(proposed_action.get("expected_witness"), dict) else {}

        contract = ActionContract(
            contract_id=f"act_{uuid.uuid4().hex}",
            intent_id=f"intent_{uuid.uuid4().hex}",
            session_id=_session_id_from_meta(meta),
            user_goal=str(user_goal or "").strip(),
            normalized_text=str(user_goal or "").strip(),
            primary_lane=primary_lane,
            action_type=action_type,
            target=target,
            target_ref=target_ref,
            capability_name=capability_name,
            executor_name=executor_name,
            required_permissions=permissions,
            risk_level=risk_level,
            execution_mode=mode,
            requires_confirmation=bool(risk_level in {RISK_TIER_3, RISK_TIER_4}),
            preconditions=_default_preconditions(action_type, target, primary_lane),
            expected_result=f"Action '{action_type}' should complete for target '{target}'.",
            verification_checks=_default_verification_checks(action_type, target, mode),
            rollback_plan=_default_rollback_plan(action_type, target, mode),
            expected_witness=dict(expected_witness),
            state_deadline_ts=state_deadline_ts,
            timeout_action=str(proposed_action.get("timeout_action") or meta.get("timeout_action") or "fail_and_rollback")[:120],
            timeout_risk=str(proposed_action.get("timeout_risk") or meta.get("timeout_risk") or risk_level)[:80],
            controller_identity=controller_identity,
            current_control_owner=current_control_owner,
            authority_lease_id=str(proposed_action.get("authority_lease_id") or meta.get("authority_lease_id") or "")[:200],
            authority_lease_status=str(proposed_action.get("authority_lease_status") or meta.get("authority_lease_status") or "")[:80],
            authority_lease_expires_ts=proposed_action.get("authority_lease_expires_ts", meta.get("authority_lease_expires_ts")),
            requires_fresh_evidence=bool(proposed_action.get("requires_fresh_evidence", meta.get("requires_fresh_evidence", False))),
            evidence_timestamp=evidence_timestamp,
            evidence_useful_lifetime_seconds=evidence_lifetime,
            minimum_freshness=minimum_freshness,
            safe_stop_required=safe_stop_required,
            safe_stop_available=safe_stop_available,
            origin=str(origin or meta.get("source") or "unknown"),
            source_surface=str(meta.get("source_surface") or meta.get("surface") or origin or "unknown"),
            trust_context={
                "safe_mode": _safe_mode(),
                "local_only": _local_only(),
                "neosky_armed": _neosky_armed(),
                "governance_profile": _governance_profile(),
                "registered_modules": list(_registered_core_modules().keys())[:128],
            },
            metadata={
                "intent_label": intent_label,
                "parsed_command": parsed_command,
                "proposed_action": proposed_action,
                "surface_action": surface_action,
                "operator_family": "SMGET",
                "user_confirmed": False,  # User claims cannot mint verified approval.
                "authority_lease_required": bool(proposed_action.get("authority_lease_required", meta.get("authority_lease_required", False))),
            },
        )
        self._transition(contract, STATE_CLASSIFIED, "ActionContract built from user goal.", meta={"intent": intent_label, "lane": primary_lane})
        return contract

    def _govern_contract(self, contract: ActionContract) -> Dict[str, Any]:
        if _CogServices is None:
            return {
                "decision": "DEFER",
                "allow": False,
                "require_user": True,
                "risk_score": 100,
                "risk_factors": ["governance_unavailable"],
                "reasons": ["CognitiveServices unavailable; state-changing execution fails closed."],
                "recommended_next": "Restore governance before execution.",
            }

        try:
            # Pass the domain owner's actual target to the logical governor.
            # These two upload contracts already carry a server-owned destination.
            # No client-supplied alternate paths or action metadata are forwarded.
            upload_scope={}
            action=contract.metadata.get("proposed_action") or {}
            external=contract.metadata.get("external_domain") or {}
            if (contract.action_type=="filesystem_write" and contract.executor_name=="external_domain_owned"
                    and contract.capability_name=="filesystem" and external.get("origin")=="api.server.appsys"
                    and action.get("mode") in ("upload","ingest_learning")
                    and contract.target and action.get("paths")==[contract.target]):
                upload_scope={"mode":action["mode"],"paths":[contract.target],"touches_filesystem":True,"touches_network":False}
            fn = getattr(_CogServices, "govern_request", None)
            if callable(fn):
                return fn(
                    contract.user_goal,
                    caller=MODULE_NAME,
                    caller_context={
                        "run_mode": getattr(config, "RUN_MODE", "local") if config else "local",
                        "device_mode": getattr(config, "DEVICE_MODE", "headless") if config else "headless",
                        "safe_mode": _safe_mode(),
                        "local_only": _local_only(),
                        "session_id": contract.session_id,
                        "source_surface": contract.source_surface,
                        "mode_flags": {
                            "SAFE_MODE": _safe_mode(),
                            "LOCAL_ONLY_MODE": _local_only(),
                            "NEOSKYMATRIX": _flag("NEOSKYMATRIX", False),
                            "DEVELOPERSMODE": _flag("DEVELOPERSMODE", False),
                            "RUN_MODE": getattr(config, "RUN_MODE", "local") if config else "local",
                            "DEVICE_MODE": getattr(config, "DEVICE_MODE", "headless") if config else "headless",
                        },
                    },
                    user_present=True,
                    user_consented=not contract.requires_confirmation,
                    proposed_action={
                        "action_type": contract.action_type,
                        "executor_name": contract.executor_name,
                        "capability_name": contract.capability_name,
                        "risk_level": contract.risk_level,
                        "required_permissions": contract.required_permissions,
                        "target": contract.target,
                        "execution_mode": contract.execution_mode,
                        **upload_scope,
                        **({"paths": [os.path.join(str(config.DATASETS_DIR), "synapses.db")],
                            "mode": "delete" if contract.action_type in ("delete_media_knowledge","revoke_media_knowledge") else "ingest_learning", "touches_filesystem": True,
                            "touches_network": False}
                           if (contract.action_type, contract.executor_name) in {
                               ("retain_simulation_evidence", "simulation_learning_executor"),
                               ("retain_media_study_evidence", "media_study_evidence_executor"),
                               ("promote_media_knowledge", "media_knowledge_lifecycle_executor"),
                               ("delete_media_knowledge", "media_knowledge_lifecycle_executor"),
                               ("revoke_media_knowledge", "media_knowledge_lifecycle_executor")} else {}),
                    },
                )
        except Exception as exc:
            logger.debug("Govern request failed: %s", exc)

        return {
            "decision": "DEFER",
            "allow": False,
            "require_user": True,
            "risk_score": 50,
            "risk_factors": ["governance_unavailable"],
            "reasons": ["Governance response unavailable."],
            "recommended_next": "Request clarification or retry through governed path.",
        }

    def _security_gate(self, contract: ActionContract, governance: Dict[str, Any]) -> Dict[str, Any]:
        if _SecurityGovernor is None:
            return {
                "decision": "DENY",
                "allow": False,
                "reasons": ["SecurityGovernor unavailable; execution fails closed."],
                "risk_score": max(100, int(governance.get("risk_score", 0) or 0)),
            }
        for fn_name in ("evaluate_action", "govern_action", "review_action_contract"):
            try:
                fn = getattr(_SecurityGovernor, fn_name, None)
                if callable(fn):
                    out = fn(contract.to_dict(), governance)
                    if isinstance(out, dict):
                        return out
            except Exception as exc:
                logger.debug("SecurityGovernor.%s failed: %s", fn_name, exc)
        return {
            "decision": "DENY",
            "allow": False,
            "reasons": ["SecurityGovernor present but no compatible callable exposed; execution fails closed."],
            "risk_score": max(100, int(governance.get("risk_score", 0) or 0)),
        }

    def _assurance_gate(self, contract: ActionContract, governance: Dict[str, Any], security: Dict[str, Any]) -> Dict[str, Any]:
        if _AssuranceGate is None:
            return {
                "allow": False,
                "confidence": 0.0,
                "decision": "DENY",
                "reasons": ["AssuranceGate unavailable; state-changing execution fails closed."],
            }
        for fn_name in ("evaluate_action_assurance", "review_action_assurance", "assure_action"):
            try:
                fn = getattr(_AssuranceGate, fn_name, None)
                if callable(fn):
                    out = fn(contract.to_dict(), governance, security)
                    if isinstance(out, dict):
                        return out
            except Exception as exc:
                logger.debug("AssuranceGate.%s failed: %s", fn_name, exc)
        return {
            "allow": False,
            "confidence": 0.0,
            "decision": "DENY",
            "reasons": ["AssuranceGate present but no compatible callable exposed; execution fails closed."],
        }

    def _persist_action(self, contract: ActionContract, result: ActionResult) -> None:
        con = None
        try:
            _ensure_tables()
            con = _connect_db()
            cur = con.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO operator_actions (
                    contract_id, ts, state, execution_mode, primary_lane, action_type, target,
                    executor_name, risk_level, success, audit_id, contract_json, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    contract.contract_id,
                    datetime.now().isoformat(),
                    contract.current_state,
                    contract.execution_mode,
                    contract.primary_lane,
                    contract.action_type,
                    contract.target,
                    contract.executor_name,
                    contract.risk_level,
                    1 if result.success else 0,
                    result.audit_id,
                    _safe_json(contract.to_dict()),
                    _safe_json(result.to_dict()),
                ),
            )
            con.commit()
        except Exception as exc:
            logger.debug("OperatorCore persist failed: %s", exc)
        finally:
            try:
                if con:
                    con.close()
            except Exception:
                pass

    def _energetics_preflight(self, contract: ActionContract) -> Dict[str, Any]:
        """Ask Energetics whether the organism can afford this action before dispatch.

        OperatorCore is a controlled motor/action layer. It must not fail open when
        Energetics is missing or corrupted for hazardous-energy-sensitive actions.
        SarahMemoryGlobals is checked first so ENERGETICS=True alone cannot arm
        execution without body-awareness, integrity, power, and operator verdicts.
        """
        ctx = {
            "action_type": contract.action_type,
            "phase": contract.primary_lane,
            "risk_level": contract.risk_level,
            "capability_name": contract.capability_name,
            "execution_mode": contract.execution_mode,
            "scheduled": contract.action_type in {"diagnostics", "evolution", "network_scan", "sync", "device_scan"},
        }
        try:
            blocker_fn = getattr(config, "sm_hazardous_energy_blocks_action", None)
            status_fn = getattr(config, "sm_hazardous_energy_status", None)
            if callable(blocker_fn) and blocker_fn(contract.action_type, ctx):
                status = status_fn(ctx) if callable(status_fn) else {}
                return {
                    "ok": False,
                    "decision": "DENY",
                    "reason": "OperatorCore blocked hazardous-energy-sensitive action by constitution preflight.",
                    "allowed_power_mode": "LOW_POWER",
                    "constitution": status,
                    "source": "SarahMemoryOperatorCore._energetics_preflight",
                }
            # When the constitution is in lockout but this contract is not classified as hazardous-energy-sensitive,
            # do not consult Energetics. Consulting the locked-out organ would return DENY and accidentally block
            # ordinary non-power/non-actuation workflows. Normal SafetyPolicies still review the action below.
            if callable(status_fn):
                status = status_fn(ctx)
                if isinstance(status, dict) and bool(status.get("lockout_active", True)):
                    return {
                        "ok": True,
                        "decision": "ALLOW",
                        "reason": "Energetics locked out; non-hazardous action bypasses Energetics and remains under normal governance.",
                        "allowed_power_mode": "LOW_POWER",
                        "constitution": status,
                        "source": "SarahMemoryOperatorCore._energetics_preflight",
                    }
        except Exception as exc:
            return {
                "ok": False,
                "decision": "DENY",
                "reason": f"OperatorCore hazardous-energy constitution check failed closed: {exc}",
                "allowed_power_mode": "LOW_POWER",
                "source": "SarahMemoryOperatorCore._energetics_preflight",
            }

        try:
            # Load only after the existing constitutional check. Never silently
            # approve a write after a failed import or unavailable preflight.
            import SarahMemoryEnergetics as _Energetics
            fn = _Energetics.preflight_action
            if callable(fn):
                return fn(
                    contract.action_type,
                    phase=contract.primary_lane,
                    requested_power_mode="FULL_POWER" if contract.execution_mode == MODE_APPLY else "ACTIVE",
                    active_task=(contract.metadata or {}).get("active_task") if isinstance((contract.metadata or {}).get("active_task"), dict) else {},
                    internal_state=(contract.metadata or {}).get("internal_state") if isinstance((contract.metadata or {}).get("internal_state"), dict) else {},
                    external_state=(contract.metadata or {}).get("external_state") if isinstance((contract.metadata or {}).get("external_state"), dict) else {},
                    constraints={
                        "risk_level": contract.risk_level,
                        "execution_mode": contract.execution_mode,
                        "capability_name": contract.capability_name,
                        "operator_core_contract": True,
                    },
                    context=ctx,
                )
        except Exception as exc:
            return {"ok": False, "decision": "DENY", "reason": f"Energetics preflight failed closed for governed OperatorCore path: {exc}", "allowed_power_mode": "LOW_POWER"}
        return {"ok": False, "decision": "DENY", "reason": "Energetics preflight unavailable.", "allowed_power_mode": "LOW_POWER"}

    def process_contract(self, contract: ActionContract) -> ActionResult:
        audit_id = f"audit_{uuid.uuid4().hex}"
        started_ts = datetime.now().isoformat()
        errors: List[str] = []
        warnings: List[str] = []
        trace: Dict[str, Any] = {
            "governance_profile": _governance_profile(),
            "executor_registry": executor_registry_snapshot(),
        }

        energetics = self._energetics_preflight(contract)
        trace["energetics"] = energetics
        energy_decision = str(energetics.get("decision") or "ALLOW").upper()
        energy_blocks_apply = energy_decision == "REDUCE_MODE" and contract.execution_mode == MODE_APPLY
        if energy_decision in {"DENY", "DEFER"} or energy_blocks_apply:
            self._transition(contract, STATE_FAILED, "Energetics reserve/power preflight blocked or deferred action.", meta=energetics)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Energetics reserve/power preflight blocked action execution.",
                decision=energy_decision or "ENERGETICS_DEFER",
                errors=[str(energetics.get("reason") or "energetics_preflight_failed")],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        if energy_decision == "REDUCE_MODE":
            warnings.append("Energetics requested a reduced compute mode; draft/simulation may continue, but apply execution remains blocked.")

        governance = self._govern_contract(contract)
        trace["governance"] = governance
        if not _positive_gate(governance):
            self._transition(contract, STATE_FAILED, "Governance denied or deferred action.", meta=governance)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Governance blocked action execution.",
                decision=str(governance.get("decision") or "DENY"),
                errors=[str(x) for x in (governance.get("reasons") or [])],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result
        self._transition(contract, STATE_AUTHORIZED, "Governance authorized action.", meta=governance)

        security = self._security_gate(contract, governance)
        trace["security"] = security
        if not _positive_gate(security):
            self._transition(contract, STATE_FAILED, "SecurityGovernor blocked action.", meta=security)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Security gate blocked action execution.",
                decision=str(security.get("decision") or "DENY"),
                errors=[str(x) for x in (security.get("reasons") or [])],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        assurance = self._assurance_gate(contract, governance, security)
        trace["assurance"] = assurance
        if not _positive_gate(assurance):
            self._transition(contract, STATE_FAILED, "Assurance gate blocked action.", meta=assurance)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Assurance gate blocked action execution.",
                decision="ASSURANCE_DENY",
                errors=[str(x) for x in (assurance.get("reasons") or [])],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        executor = get_executor(contract.executor_name)
        if executor is None:
            self._transition(contract, STATE_FAILED, "No executor registered for contract.", meta={"executor_name": contract.executor_name})
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="No executor available for requested action.",
                decision="NO_EXECUTOR",
                errors=[f"Executor not registered: {contract.executor_name}"],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        self._transition(contract, STATE_PLANNED, "Executor selected and plan prepared.", meta={"executor_name": contract.executor_name})
        self._transition(contract, STATE_PREFLIGHT, "Executor preparation and preflight checks started.")
        try:
            prep = executor.prepare(contract)
        except Exception as exc:
            prep = {"ok": False, "reason": str(exc)}
        trace["prepare"] = prep
        if isinstance(prep, dict) and prep.get("ok") is False:
            self._transition(contract, STATE_FAILED, "Executor preparation failed.", meta=prep)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Executor preparation failed.",
                decision="PREPARE_FAIL",
                errors=[str(prep.get("reason") or "prepare_failed")],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        ok_preflight, preflight = executor.preflight_check(contract)
        trace["preflight"] = preflight
        if not ok_preflight:
            self._transition(contract, STATE_FAILED, "Preflight check failed.", meta=preflight)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Preflight check failed.",
                decision="PREFLIGHT_FAIL",
                errors=[str(preflight.get("reason") or "preflight_failed")],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        self._transition(contract, STATE_READY, "Preflight checks passed; contract is ready for dispatch.", meta=preflight)
        if contract.execution_mode == MODE_APPLY:
            self._transition(
                contract,
                STATE_ARMED,
                "Apply-mode contract armed after governance, security, assurance, and preflight.",
                meta={
                    "controller_identity": contract.controller_identity,
                    "authority_lease_id": contract.authority_lease_id,
                    "safe_stop_required": contract.safe_stop_required,
                    "safe_stop_available": contract.safe_stop_available,
                },
            )

        deadline_before_dispatch = contract.deadline_status()
        trace["deadline_before_dispatch"] = deadline_before_dispatch
        if deadline_before_dispatch.get("expired"):
            self._transition(contract, STATE_HOLD, "Contract deadline expired before dispatch.", meta=deadline_before_dispatch)
            self._transition(contract, STATE_FAILED, "Expired contract was not dispatched.", meta=deadline_before_dispatch)
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=False,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="Action deadline expired before dispatch.",
                decision="DEADLINE_EXPIRED",
                errors=["state_deadline_expired_before_dispatch"],
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            self._persist_action(contract, result)
            return result

        self._transition(contract, STATE_DISPATCHED, "Action dispatched to executor.", meta={"executor_name": contract.executor_name})
        self._transition(contract, STATE_EXECUTING, "Executor started bounded execution.")
        self._transition(contract, STATE_ACTIVE, "Executor reports active contract execution.")
        execution_result: Dict[str, Any]
        try:
            execution_result = executor.execute(contract)
        except Exception as exc:
            execution_result = {"ok": False, "executed": False, "reason": str(exc)}
        trace["execution"] = execution_result
        self._transition(contract, STATE_FINALIZING, "Executor returned; observed result is being finalized.")

        deadline_after_execution = contract.deadline_status()
        trace["deadline_after_execution"] = deadline_after_execution
        self._transition(contract, STATE_VERIFYING, "Witness verification started.", meta={"expected_witness": contract.expected_witness})
        if deadline_after_execution.get("expired"):
            verified = False
            verification_result = {
                "ok": False,
                "verified": False,
                "reason": "state_deadline_expired_during_execution",
                "deadline": deadline_after_execution,
                "safe_stop_required": bool(contract.safe_stop_required),
            }
            if contract.safe_stop_required:
                self._transition(contract, STATE_SAFE_STOP, "Deadline expired; safe-stop/rollback path required.", meta=verification_result)
        else:
            verified, verification_result = executor.verify(contract, execution_result)
        trace["verification"] = verification_result

        if verified:
            self._transition(contract, STATE_VERIFIED, "Verification passed.", meta=verification_result)
            self._transition(contract, STATE_SUCCEEDED, "Action completed successfully.")
            result = ActionResult(
                contract_id=contract.contract_id,
                audit_id=audit_id,
                state=contract.current_state,
                success=True,
                execution_mode=contract.execution_mode,
                executor_name=contract.executor_name,
                summary="",
                decision="ALLOW",
                execution_result=execution_result,
                verification_result=verification_result,
                warnings=warnings,
                trace=trace,
                started_ts=started_ts,
                completed_ts=datetime.now().isoformat(),
            )
            result.summary = executor.summarize_result(contract, result)
            self._persist_action(contract, result)
            return result

        errors.append(str(verification_result.get("reason") or verification_result.get("verification") or "verification_failed"))
        self._transition(contract, STATE_FAILED, "Verification failed.", meta=verification_result)

        rollback_result = {"ok": False, "rolled_back": False, "reason": "rollback_not_attempted"}
        if contract.rollback_plan:
            try:
                rollback_result = executor.rollback(contract, execution_result)
            except Exception as exc:
                rollback_result = {"ok": False, "rolled_back": False, "reason": str(exc)}
            trace["rollback"] = rollback_result
            if rollback_result.get("rolled_back"):
                self._transition(contract, STATE_ROLLED_BACK, "Rollback completed.", meta=rollback_result)
            else:
                warnings.append(str(rollback_result.get("reason") or "rollback_failed"))

        result = ActionResult(
            contract_id=contract.contract_id,
            audit_id=audit_id,
            state=contract.current_state,
            success=False,
            execution_mode=contract.execution_mode,
            executor_name=contract.executor_name,
            summary="",
            decision="VERIFY_FAIL",
            execution_result=execution_result,
            verification_result=verification_result,
            rollback_result=rollback_result,
            errors=errors,
            warnings=warnings,
            trace=trace,
            started_ts=started_ts,
            completed_ts=datetime.now().isoformat(),
        )
        result.summary = executor.summarize_result(contract, result)
        self._persist_action(contract, result)
        return result

    def process_action_request(
        self,
        user_goal: str,
        *,
        origin: str = "unknown",
        meta: Optional[Dict[str, Any]] = None,
        proposed_action: Optional[Dict[str, Any]] = None,
        execution_mode: str = MODE_DRAFT,
    ) -> Dict[str, Any]:
        contract = self.build_action_contract(
            user_goal,
            origin=origin,
            meta=meta,
            proposed_action=proposed_action,
            execution_mode=execution_mode,
        )
        result = self.process_contract(contract)
        self._transition(contract, STATE_REPORTED, "Result packaged for caller.", meta={"success": result.success, "audit_id": result.audit_id})
        self._persist_action(contract, result)
        return {
            "ok": result.success,
            "contract": contract.to_dict(),
            "result": result.to_dict(),
        }


# ---------------------------------------------------------------------------
# Module-level convenience helpers
# ---------------------------------------------------------------------------
_CORE_SINGLETON: Optional[SarahMemoryOperatorCore] = None
_CORE_LOCK = threading.RLock()


def get_operator_core() -> SarahMemoryOperatorCore:
    global _CORE_SINGLETON
    with _CORE_LOCK:
        if _CORE_SINGLETON is None:
            _CORE_SINGLETON = SarahMemoryOperatorCore()
        return _CORE_SINGLETON


def build_action_contract(
    user_goal: str,
    *,
    origin: str = "unknown",
    meta: Optional[Dict[str, Any]] = None,
    proposed_action: Optional[Dict[str, Any]] = None,
    execution_mode: str = MODE_DRAFT,
) -> ActionContract:
    return get_operator_core().build_action_contract(
        user_goal,
        origin=origin,
        meta=meta,
        proposed_action=proposed_action,
        execution_mode=execution_mode,
    )


def process_action_request(
    user_goal: str,
    *,
    origin: str = "unknown",
    meta: Optional[Dict[str, Any]] = None,
    proposed_action: Optional[Dict[str, Any]] = None,
    execution_mode: str = MODE_DRAFT,
) -> Dict[str, Any]:
    return get_operator_core().process_action_request(
        user_goal,
        origin=origin,
        meta=meta,
        proposed_action=proposed_action,
        execution_mode=execution_mode,
    )


def authorize_external_domain_action(
    user_goal: str,
    *,
    origin: str,
    proposed_action: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
    user_consented: bool = False,
) -> Dict[str, Any]:
    """Authorize a domain-owned state-changing action through OperatorCore gates.

    Some execution domains (for example API driver adapters) must retain ownership
    of their actual device/API call.  This function makes OperatorCore the common
    authorization choke point without importing API modules into CORE or pretending
    that a NoOp executor performed the external action.
    """
    core = get_operator_core()
    pa = dict(proposed_action or {})
    md = dict(meta or {})
    md["user_consented"] = bool(user_consented)
    contract = core.build_action_contract(
        user_goal,
        origin=origin,
        meta=md,
        proposed_action=pa,
        execution_mode=MODE_APPLY,
    )
    # Domain contract metadata is authoritative for this bounded external action.
    contract.action_type = str(pa.get("action_type") or contract.action_type or "external_domain_action")
    contract.target = str(pa.get("target") or contract.target or "external_domain")
    contract.target_ref = str(pa.get("target_ref") or contract.target_ref or contract.target)
    contract.capability_name = str(pa.get("capability_name") or contract.capability_name or "external_domain")
    contract.executor_name = "external_domain_owned"
    perms = pa.get("required_permissions")
    if isinstance(perms, list):
        contract.required_permissions = [str(x) for x in perms if str(x).strip()]
    if pa.get("risk_level"):
        contract.risk_level = str(pa.get("risk_level"))
    contract.requires_confirmation = not bool(user_consented)
    contract.metadata.setdefault("external_domain", {})
    contract.metadata["external_domain"].update({
        "origin": str(origin),
        "domain_execution_owned_externally": True,
        "user_consented": bool(user_consented),
    })

    trace: Dict[str, Any] = {}
    if not user_consented:
        core._transition(contract, STATE_FAILED, "External domain action requires explicit user confirmation.")
        return {
            "ok": False,
            "decision": "REQUIRE_USER",
            "allow": False,
            "domain_execution_authorized": False,
            "execution_authority": False,
            "contract": contract.to_dict(),
            "trace": trace,
            "reason": "explicit_user_confirmation_required",
        }

    energetics = core._energetics_preflight(contract)
    trace["energetics"] = energetics
    if str(energetics.get("decision") or "DEFER").upper() in {"DENY", "DEFER", "REDUCE_MODE"} or not bool(energetics.get("ok", True)):
        core._transition(contract, STATE_FAILED, "Energetics blocked external domain action.", meta=energetics)
        return {"ok": False, "decision": str(energetics.get("decision") or "DENY"), "allow": False, "domain_execution_authorized": False, "execution_authority": False, "contract": contract.to_dict(), "trace": trace, "reason": str(energetics.get("reason") or "energetics_block")}

    governance = core._govern_contract(contract)
    trace["governance"] = governance
    if not _positive_gate(governance):
        core._transition(contract, STATE_FAILED, "Governance blocked external domain action.", meta=governance)
        return {"ok": False, "decision": str(governance.get("decision") or "DENY"), "allow": False, "domain_execution_authorized": False, "execution_authority": False, "contract": contract.to_dict(), "trace": trace, "reason": "; ".join(str(x) for x in (governance.get("reasons") or [])) or "governance_block"}
    core._transition(contract, STATE_AUTHORIZED, "Governance authorized external domain action.", meta=governance)

    security = core._security_gate(contract, governance)
    trace["security"] = security
    if not _positive_gate(security):
        core._transition(contract, STATE_FAILED, "SecurityGovernor blocked external domain action.", meta=security)
        return {"ok": False, "decision": str(security.get("decision") or "DENY"), "allow": False, "domain_execution_authorized": False, "execution_authority": False, "contract": contract.to_dict(), "trace": trace, "reason": "; ".join(str(x) for x in (security.get("reasons") or [])) or "security_block"}

    assurance = core._assurance_gate(contract, governance, security)
    trace["assurance"] = assurance
    if not _positive_gate(assurance):
        core._transition(contract, STATE_FAILED, "AssuranceGate blocked external domain action.", meta=assurance)
        return {"ok": False, "decision": str(assurance.get("decision") or "DENY"), "allow": False, "domain_execution_authorized": False, "execution_authority": False, "contract": contract.to_dict(), "trace": trace, "reason": "; ".join(str(x) for x in (assurance.get("reasons") or [])) or "assurance_block"}

    core._transition(contract, STATE_PLANNED, "External domain owns bounded dispatch after OperatorCore authorization.", meta={"origin": origin})
    log_operator_event(contract.contract_id, contract.current_state, "external_domain_authorized", "External domain action passed OperatorCore governance/security/assurance gates.", meta={"origin": origin, "action_type": contract.action_type, "target": contract.target})
    return {
        "ok": True,
        "decision": "ALLOW",
        "allow": True,
        "domain_execution_authorized": True,
        "execution_authority": False,
        "contract": contract.to_dict(),
        "trace": trace,
        "authorization_owner": MODULE_NAME,
    }


def _verify_appsys_saved_parts(contract, result, origin):
    """Independently read the files authorized by the existing upload contract.
    No status from the writer can substitute for the on-disk length and digest.
    This attests only to file transfer, never the truth of learned content.
    """
    import hashlib
    try:
        meta=contract["metadata"]
        action=meta["proposed_action"]
        mode=action["mode"]
        external=meta["external_domain"]
        if (origin!="api.server.appsys" or external["origin"]!=origin or external["user_consented"] is not True
                or contract["action_type"]!="filesystem_write" or contract["capability_name"]!="filesystem"
                or contract["executor_name"]!="external_domain_owned" or mode not in ("upload","ingest_learning")
                or contract.get("requires_confirmation") is not False):
            return False
        base=Path(config.BASE_DIR).resolve()
        folder=Path(config.DOWNLOADS_DIR)
        if mode=="ingest_learning":
            folder=folder/"ingest"
        if (folder.is_symlink() or Path(config.DOWNLOADS_DIR).is_symlink() or folder.resolve().is_relative_to(base) is False
                or str(folder.resolve())!=contract["target"] or action["paths"]!=[contract["target"]]):
            return False
        expected=contract["expected_witness"]["parts"]
        rows=result.get("saved" if mode=="upload" else "files")
        if (not isinstance(rows,list) or not rows or not isinstance(expected,list) or len(rows)!=len(expected)
                or (mode=="ingest_learning" and (result.get("review_only") is not True or result.get("errors")))):
            return False
        seen=set()
        for item,part in zip(rows,expected):
            rel=Path(item["path"])
            path=base/rel
            if (rel.is_absolute() or ".." in rel.parts or path.is_symlink() or not path.is_file()
                    or path.resolve().parent!=folder.resolve() or item["name"]!=path.name or path in seen
                    or part!={"size":item["size"],"sha256":item["sha256"]}):
                return False
            seen.add(path)
            with path.open("rb") as check:
                before=os.fstat(check.fileno())
                digest=hashlib.sha256()
                for block in iter(lambda:check.read(1024*1024),b""):
                    digest.update(block)
                after=path.stat()
                if (not os.path.samestat(before,after) or before.st_mtime_ns!=after.st_mtime_ns
                        or before.st_size!=part["size"] or after.st_size!=part["size"]
                        or digest.hexdigest()!=part["sha256"]):
                    return False
        return True
    except (KeyError,ValueError,OSError,TypeError,AttributeError,RuntimeError):
        return False


def record_external_domain_action_result(
    authorization: Dict[str, Any],
    execution_result: Dict[str, Any],
    *,
    verified: bool,
    origin: str,
) -> Dict[str, Any]:
    """Record the observed result of a domain-owned action in OperatorCore audit events."""
    auth = dict(authorization or {})
    contract = auth.get("contract") if isinstance(auth.get("contract"), dict) else {}
    contract_id = str(contract.get("contract_id") or "external_" + uuid.uuid4().hex)
    audit_id = "audit_" + uuid.uuid4().hex
    deadline_expired = False
    if contract.get("state_deadline_ts") is not None:
        try:
            deadline_expired = float(contract.get("state_deadline_ts")) <= time.time()
        except Exception:
            deadline_expired = True
    execution_ok = (isinstance(execution_result, dict) and
                    execution_result.get("ok") is True and
                    execution_result.get("executed") is True)
    authorized = (auth.get("ok") is True and auth.get("allow") is True and
                  auth.get("domain_execution_authorized") is True and
                  str(auth.get("authorization_owner") or "") == MODULE_NAME)
    # All other legacy actions still lack an independent witness.
    verified = bool(verified is True and execution_ok and authorized and not deadline_expired
                    and _verify_appsys_saved_parts(contract,execution_result,origin))
    state = STATE_VERIFIED if verified else STATE_FAILED
    summary = "External domain action verified." if verified else ("External domain action exceeded its deadline and failed verification." if deadline_expired else "External domain action failed verification.")
    if not verified and bool(contract.get("safe_stop_required")):
        log_operator_event(
            contract_id,
            STATE_SAFE_STOP,
            "external_domain_safe_stop_required",
            "External domain result failed verification; domain safe-stop path is required.",
            meta={"audit_id": audit_id, "origin": str(origin), "deadline_expired": deadline_expired},
        )
    log_operator_event(
        contract_id,
        state,
        "external_domain_result",
        summary,
        meta={
            "audit_id": audit_id,
            "origin": str(origin),
            "verified": bool(verified),
            "deadline_expired": deadline_expired,
            "execution_result": execution_result if isinstance(execution_result, dict) else {"result": str(execution_result)},
        },
    )
    return {
        "ok": bool(verified),
        "audit_id": audit_id,
        "contract_id": contract_id,
        "state": state,
        "verified": bool(verified),
        "deadline_expired": deadline_expired,
        "execution_authority": False,
    }


def _coerce_emergency_contract_to_action_contract(contract: Dict[str, Any]) -> ActionContract:
    c = dict(contract or {})
    selected = c.get("selected_action") if isinstance(c.get("selected_action"), dict) else {}
    action_id = str(selected.get("action_id") or c.get("selected_action_id") or c.get("target") or c.get("hazard_type") or "emergency_action").strip()
    mode = MODE_APPLY if bool(c.get("allow_physical_dispatch")) else MODE_SIMULATE
    risk = str(c.get("risk_level") or RISK_TIER_2)
    return ActionContract(
        contract_id=str(c.get("contract_id") or "emcontract-" + uuid.uuid4().hex[:12]),
        intent_id=str(c.get("incident_id") or uuid.uuid4().hex),
        session_id=str(c.get("incident_id") or uuid.uuid4().hex),
        user_goal=str(selected.get("title") or f"Emergency instinct action: {action_id}"),
        normalized_text=str(selected.get("title") or action_id).strip().lower(),
        primary_lane="action",
        action_type="emergency_instinct",
        target=action_id,
        target_ref=str(c.get("hazard_type") or action_id),
        capability_name="emergency_instinct",
        executor_name=EmergencyInstinctExecutor.name,
        required_permissions=["emergency.instinct.stage"] + (["msdc.physical.dispatch"] if mode == MODE_APPLY else []),
        risk_level=risk,
        execution_mode=mode,
        requires_confirmation=bool(c.get("requires_user") and not c.get("user_delay_override")),
        preconditions=["emergency_contract_schema_valid", "selected_action_present", "operator_core_choke_point"],
        expected_result="Emergency action contract is staged or dispatched through MSDC when explicitly allowed.",
        verification_checks=[VerificationCheck(name="emergency_contract_auditable", description="Emergency contract must remain auditable and bounded.", expected=True)],
        rollback_plan=[RollbackStep(name="emergency_safe_stop_or_report", description=str(c.get("rollback_plan") or "Stop/report/escalate; no silent rollback."), required=False)],
        origin="CognitiveServices.EmergencyInstinct",
        source_surface="living_loop",
        trust_context={"source": "CognitiveServices", "contract_schema": c.get("schema"), "decision": c.get("decision")},
        metadata={
            "emergency_action_contract": c,
            "selected_action": selected,
            "allow_physical_dispatch": bool(c.get("allow_physical_dispatch")),
            "bounded_action_allowed": bool(c.get("bounded_action_allowed")),
            "execution_authority": False,
        },
    )


def process_action_contract(contract: Dict[str, Any]) -> Dict[str, Any]:
    """Process a prebuilt governed action contract through OperatorCore.

    Currently supports EmergencyInstinctActionContract packets from the Cognitive
    Living Loop. This gives CognitiveServices a stable SMGET entry point without
    bypassing the OperatorCore lifecycle, verification, or audit database.
    """
    c = dict(contract or {}) if isinstance(contract, dict) else {}
    if str(c.get("schema") or "") == "SarahMemory.smget.emergency_action_contract.v1" or str(c.get("contract_type") or "") == "EmergencyInstinctActionContract":
        core = get_operator_core()
        action_contract = _coerce_emergency_contract_to_action_contract(c)
        result = core.process_contract(action_contract)
        core._transition(action_contract, STATE_REPORTED, "Emergency contract result packaged for caller.", meta={"success": result.success, "audit_id": result.audit_id})
        core._persist_action(action_contract, result)
        result_dict = result.to_dict()
        execution_result = result_dict.get("execution_result") if isinstance(result_dict.get("execution_result"), dict) else {}
        return {
            "ok": bool(result.success),
            "executed": bool(execution_result.get("executed")),
            "attempted": True,
            "function": "process_action_contract",
            "contract": action_contract.to_dict(),
            "result": result_dict,
            "reason": execution_result.get("reason") or result.summary,
        }
    return {
        "ok": False,
        "executed": False,
        "attempted": False,
        "reason": "unsupported_action_contract_schema",
        "schema": c.get("schema"),
        "contract_type": c.get("contract_type"),
    }


# Backward-compatible aliases for contract-oriented callers.
process_emergency_action_contract = process_action_contract
execute_action_contract = process_action_contract
operator_execute_contract = process_action_contract
dispatch_action_contract = process_action_contract


def _smugcc_contract_dict(envelope: Dict[str, Any]) -> Dict[str, Any]:
    import importlib
    smugcc = importlib.import_module("SarahMemorySMUGCC")
    return smugcc.smugcc_to_action_contract_dict(envelope)


def build_action_contract_from_smugcc(envelope: Dict[str, Any]) -> Dict[str, Any]:
    import SarahMemorySMUGCC as smugcc
    validation = smugcc.validate_smugcc_envelope(envelope)
    if not validation.get("ok"):
        return {"ok": False, "decision": "INVALID_CONTRACT", "validation": validation, "execution_authority": False}
    contract_dict = _smugcc_contract_dict(envelope)
    core = get_operator_core()
    action = core.build_action_contract(
        str(contract_dict.get("user_goal") or "SMUGCC contract stage"),
        origin="SMUGCC",
        meta=dict(contract_dict.get("metadata") or {}),
        proposed_action=contract_dict,
        execution_mode=str(contract_dict.get("execution_mode") or MODE_DRAFT),
    )
    out = action.to_dict()
    out.setdefault("metadata", {}).setdefault("smugcc_contract", contract_dict)
    out["execution_authority"] = False
    return {"ok": True, "schema": "SarahMemory.OperatorCore.SMUGCC.action_contract.v1", "contract": out, "execution_authority": False}


def review_smugcc_operator_gate(envelope: Dict[str, Any]) -> Dict[str, Any]:
    built = build_action_contract_from_smugcc(envelope)
    if not built.get("ok"):
        return {**built, "requires_approval": True, "staged": False}
    contract = built.get("contract") if isinstance(built.get("contract"), dict) else {}
    mode = str(contract.get("execution_mode") or MODE_DRAFT).lower()
    mutating = mode == MODE_APPLY or bool(contract.get("requires_confirmation"))
    return {
        "ok": True,
        "schema": "SarahMemory.OperatorCore.SMUGCC.gate.v1",
        "decision": "PENDING_APPROVAL" if mutating else "STAGED_DRAFT",
        "requires_approval": bool(mutating),
        "contract": contract,
        "rules": {
            "draft_can_stage": True,
            "simulate_can_stage": True,
            "apply_requires_approval": True,
            "mutating_requires_verification_and_rollback": True,
        },
        "execution_authority": False,
    }


def stage_smugcc_action(envelope: Dict[str, Any], mode: str = MODE_DRAFT) -> Dict[str, Any]:
    env = dict(envelope or {}) if isinstance(envelope, dict) else {}
    if str(mode or MODE_DRAFT).lower() not in {MODE_DRAFT, MODE_SIMULATE, MODE_APPLY}:
        return {"ok": False, "staged": False, "decision": "INVALID_MODE", "execution_authority": False}
    if isinstance(env.get("governance"), dict):
        env["governance"] = dict(env["governance"])
        env["governance"]["execution_mode"] = str(mode or MODE_DRAFT).lower()
    gate = review_smugcc_operator_gate(env)
    gate["staged"] = bool(gate.get("ok"))
    gate["mode"] = str(mode or MODE_DRAFT).lower()
    gate["executed"] = False
    gate["execution_authority"] = False
    return gate


# ---------------------------------------------------------------------------
# Self-test / smoke check
# ---------------------------------------------------------------------------
def _run_self_test() -> bool:
    try:
        core = get_operator_core()
        out = core.process_action_request(
            "open notepad",
            origin="self_test",
            meta={"surface": "diagnostics", "session_id": "self_test_session"},
            execution_mode=MODE_SIMULATE,
        )
        return bool(out.get("ok") and isinstance(out.get("contract"), dict) and isinstance(out.get("result"), dict))
    except Exception as exc:
        logger.error("OperatorCore self-test failed: %s", exc)
        return False


def main() -> int:
    ok = _run_self_test()
    print(json.dumps({"ok": ok, "module": MODULE_NAME, "version": MODULE_VERSION}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


# -----------------------------------------------------------------------------
# V10/V9F SMGET read-only evidence contract review
# -----------------------------------------------------------------------------
def review_read_only_evidence_contract(contract: Dict[str, Any]) -> Dict[str, Any]:
    """Validate read-only evidence/claim contracts without executing actions."""
    c = dict(contract or {})
    read_only = bool(c.get('read_only', True)); state_change = bool(c.get('state_change', False))
    mode = str(c.get('execution_mode') or MODE_SIMULATE).lower(); risk = str(c.get('risk_level') or RISK_TIER_0)
    reasons = []; allow = True; decision = 'ALLOW'
    if not read_only or state_change:
        allow = False; decision = 'DENY'; reasons.append('SMGET read-only evidence contract cannot change state.')
    if mode not in {MODE_SIMULATE, MODE_DRAFT}:
        allow = False; decision = 'DENY'; reasons.append('Read-only evidence contract must use simulate or draft mode.')
    if risk not in {RISK_TIER_0, RISK_TIER_1}:
        allow = False; decision = 'REQUIRE_USER'; reasons.append('Read-only evidence claim used non-trivial risk tier.')
    hard = c.get('hard_evidence_packet') if isinstance(c.get('hard_evidence_packet'), dict) else {}
    if not hard:
        allow = False; decision = 'SIMULATE_ONLY'; reasons.append('No hard evidence packet supplied.')
    if allow:
        reasons.append('SMGET validated read-only evidence contract; no actuator, file, network, driver, or OS mutation authorized.')
    review = {'ok': True, 'module': MODULE_NAME, 'decision': decision, 'allow': bool(allow), 'execution_mode': mode, 'risk_level': risk, 'read_only': read_only, 'state_change': state_change, 'contract': c, 'reasons': reasons}
    try:
        log_operator_event(str(c.get('contract_id') or 'readonly-evidence'), STATE_VERIFIED if allow else STATE_FAILED, 'ReadOnlyEvidenceReview', '; '.join(reasons), meta=review)
    except Exception:
        pass
    return review

# --- SM V8.0 TRI-LAYER PATCH 2026-05-20 ---
def attach_tri_layer_packets_to_meta(meta: Optional[Dict[str, Any]], tri_layer_packet: Optional[Dict[str, Any]] = None, six_question_packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Attach packet evidence to ActionContract metadata without granting execution authority."""
    out = dict(meta or {})
    if isinstance(tri_layer_packet, dict):
        out["tri_layer_input_packet"] = tri_layer_packet
    if isinstance(six_question_packet, dict):
        out["six_question_governance_packet"] = six_question_packet
    out["packet_metadata_is_evidence_only"] = True
    return out

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# Durable workflow/checkpoint helpers. These extend OperatorCore's lifecycle but
# do not start background workers or execute tasks.

WORKFLOW_PROPOSED = "PROPOSED"
WORKFLOW_PLANNED = "PLANNED"
WORKFLOW_WAITING_USER = "WAITING_USER"
WORKFLOW_APPROVED = "APPROVED"
WORKFLOW_EXECUTING = "EXECUTING"
WORKFLOW_VERIFYING = "VERIFYING"
WORKFLOW_COMPLETED = "COMPLETED"
WORKFLOW_FAILED = "FAILED"
WORKFLOW_ROLLED_BACK = "ROLLED_BACK"
WORKFLOW_CANCELLED = "CANCELLED"

_ALLOWED_WORKFLOW_TRANSITIONS = {
    WORKFLOW_PROPOSED: {WORKFLOW_PLANNED, WORKFLOW_WAITING_USER, WORKFLOW_CANCELLED},
    WORKFLOW_PLANNED: {WORKFLOW_WAITING_USER, WORKFLOW_APPROVED, WORKFLOW_CANCELLED},
    WORKFLOW_WAITING_USER: {WORKFLOW_APPROVED, WORKFLOW_CANCELLED},
    WORKFLOW_APPROVED: {WORKFLOW_EXECUTING, WORKFLOW_CANCELLED},
    WORKFLOW_EXECUTING: {WORKFLOW_VERIFYING, WORKFLOW_FAILED, WORKFLOW_ROLLED_BACK},
    WORKFLOW_VERIFYING: {WORKFLOW_COMPLETED, WORKFLOW_FAILED, WORKFLOW_ROLLED_BACK},
    WORKFLOW_FAILED: {WORKFLOW_ROLLED_BACK, WORKFLOW_CANCELLED},
    WORKFLOW_ROLLED_BACK: {WORKFLOW_REPORTED if 'WORKFLOW_REPORTED' in globals() else WORKFLOW_CANCELLED},
}

@dataclass
class DurableWorkflowCheckpoint:
    workflow_id: str
    state: str
    goal: str = ""
    task_id: str = ""
    checkpoint_ts: str = field(default_factory=lambda: datetime.now().isoformat())
    compact_state: Dict[str, Any] = field(default_factory=dict)
    write_policy: Dict[str, Any] = field(default_factory=lambda: {"ram_first": True, "write_on_state_boundary_only": True})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class WorkflowStateMachine:
    def __init__(self, workflow_id: str, initial_state: str = WORKFLOW_PROPOSED) -> None:
        self.workflow_id = str(workflow_id or uuid.uuid4().hex)
        self.state = str(initial_state or WORKFLOW_PROPOSED)
        self.history: List[Dict[str, Any]] = []

    def can_transition(self, new_state: str) -> bool:
        if self.state == new_state:
            return True
        allowed = _ALLOWED_WORKFLOW_TRANSITIONS.get(self.state, set())
        return new_state in allowed

    def transition(self, new_state: str, reason: str = "") -> Dict[str, Any]:
        ns = str(new_state or "")
        ok = self.can_transition(ns)
        rec = {"ts": datetime.now().isoformat(), "from": self.state, "to": ns, "ok": ok, "reason": reason}
        if ok:
            self.state = ns
        self.history.append(rec)
        return {"ok": ok, "workflow_id": self.workflow_id, "state": self.state, "transition": rec, "history": list(self.history)}


def create_durable_workflow_checkpoint(workflow_id: str, state: str, *, goal: str = "", task_id: str = "", compact_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cp = DurableWorkflowCheckpoint(
        workflow_id=str(workflow_id or uuid.uuid4().hex),
        state=str(state or WORKFLOW_PROPOSED),
        goal=str(goal or "")[:500],
        task_id=str(task_id or ""),
        compact_state=dict(compact_state or {}),
    )
    return {"ok": True, "checkpoint": cp.to_dict(), "persisted": False, "note": "Checkpoint object built; persistence must be explicit/batched."}


def review_workflow_transition(workflow_id: str, current_state: str, requested_state: str, reason: str = "") -> Dict[str, Any]:
    sm = WorkflowStateMachine(workflow_id, initial_state=current_state)
    return sm.transition(requested_state, reason=reason)
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---

# ====================================================================
# END OF SarahMemoryOperatorCore.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryOperatorCore',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Execution',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['execution', 'execution_choke_point'],
    "supported_missions": ['Conversation', 'Execution'],
    "supported_omega": ['Ω001', 'Ω070', 'Ω100'],
    "required_authority": ['Execute', 'Read'],
    "priority": 50,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryOperatorCore.py'},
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
        "component": 'SarahMemoryOperatorCore',
        "sml_adapter": True,
        "metadata": sml_get_metadata(),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryOperatorCore', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

# --- SML OPERATORCORE SPECIALIZATION START ---
def sml_execution_gate(packet):
    """Return whether an SML packet is approved for OperatorCore execution."""
    from SarahMemorySMLProtocol import SMLPacket, GovernanceDecision, Authority
    pkt = packet if isinstance(packet, SMLPacket) else SMLPacket.from_dict(packet)
    decision = str((pkt.governance or {}).get("decision") or "")
    granted = set((pkt.authority or {}).get("granted") or [])
    required = set((pkt.authority or {}).get("required") or [])
    allowed = decision == GovernanceDecision.APPROVED.value and required.issubset(granted | {Authority.READ.value})
    return {"ok": bool(allowed), "decision": decision, "required": sorted(required), "granted": sorted(granted), "packet_id": pkt.packet_id}
# --- SML OPERATORCORE SPECIALIZATION END ---


def retain_media_study_evidence(candidate, *, user_consented=False):
    """Explicit operator selection; governance/security/assurance remain owners."""
    from SarahMemorySynapes import evaluate_media_study_evidence
    denied = {"ok": False, "execution_authority": False, "training_authority": False, "world_mutation_authority": False}
    if user_consented is not True or _flag("SAFE_MODE", True):
        return {**denied, "reason": "consent_or_safe_mode"}
    checked = evaluate_media_study_evidence(candidate, user_consented=True)
    if checked.get("ok") is not True:
        return {**denied, "reason": "compare_or_compass_denied"}
    core = get_operator_core()
    contract = core.build_action_contract("Retain selected media study evidence for review", origin="api.server.appmedia.study", execution_mode=MODE_APPLY,
        proposed_action={"action_type": "retain_media_study_evidence", "target": "synapses.db media evidence archive", "deadline_seconds": 30})
    contract.action_type = "retain_media_study_evidence"
    contract.target = "synapses.db"
    contract.target_ref = "sm_media_study_evidence_v1"
    contract.capability_name = MediaStudyEvidenceExecutor.capability
    contract.executor_name = MediaStudyEvidenceExecutor.name
    contract.risk_level = RISK_TIER_2
    # Existing Synapes domain-evidence permission, not general memory or model writes.
    contract.required_permissions = ["FilesystemWrite"]
    contract.requires_confirmation = False
    contract.preconditions = ["Explicit local selection", "Compare exact arithmetic or unverified classification", "Compass evidence-only scope", "Existing Synapes database"]
    contract.expected_result = "Selected evidence row committed and independently read back without model promotion"
    contract.verification_checks = [VerificationCheck("media_evidence_readback", "Canonical payload, SHA-256 and proof readback")]
    contract.rollback_plan = [RollbackStep("media_evidence_rollback", "Remove only this operation's newly inserted row", True)]
    # Candidate is bounded; raw caption transcripts are never part of the contract.
    contract.metadata["media_evidence_candidate"] = {"candidate": dict(candidate), "consent": True}
    # Deterministic schema/hash/proof validation of the archive operation only.
    # This supplemental confidence signal cannot establish factual truth or grant approval.
    contract.metadata["verification_confidence"] = 1.0
    result = core.process_contract(contract)
    return {**denied, "ok": result.success, "reason": result.summary, "decision": result.decision,
            "audit_id": result.audit_id, "verification": result.verification_result, "rollback": result.rollback_result}


def manage_media_knowledge(action, digest, *, user_consented=False):
    """Explicit local application knowledge promotion, revocation or deletion through every gate."""
    import re
    denied = {"ok":False,"execution_authority":False,"training_authority":False,"world_mutation_authority":False}
    if user_consented is not True or _flag("SAFE_MODE",True) or action not in ("promote","delete","revoke") or not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest):
        return {**denied,"reason":"consent_or_scope_denied"}
    executor = get_executor(MediaKnowledgeLifecycleExecutor.name)
    if not isinstance(executor,MediaKnowledgeLifecycleExecutor) or not executor._lock.acquire(blocking=False):
        return {**denied,"reason":"knowledge_executor_busy_or_unavailable"}
    contract = None
    try:
        core = get_operator_core()
        name = action+"_media_knowledge"
        contract = core.build_action_contract("Manage selected media application knowledge",origin="api.server.appmedia.study",execution_mode=MODE_APPLY,
            proposed_action={"action_type":name,"target":"synapses.db media application knowledge","deadline_seconds":30})
        contract.action_type = name
        contract.target = "synapses.db"
        contract.target_ref = "sm_media_application_knowledge_v1"
        contract.capability_name = executor.capability
        contract.executor_name = executor.name
        contract.risk_level = RISK_TIER_2
        contract.required_permissions = ["FilesystemWrite"]
        contract.requires_confirmation = False
        contract.preconditions = ["Explicit local consent", "Revalidated evidence and Compare/Compass scope", "Existing Synapes database"]
        contract.expected_result = "Exact selected record state independently verified"
        contract.verification_checks = [VerificationCheck("media_knowledge_readback","Parent and child integrity or confirmed absence")]
        contract.rollback_plan = [RollbackStep("media_knowledge_rollback","Restore exact preceding selected record state",True)]
        contract.metadata["media_knowledge"] = {"action":action,"digest":digest,"consent":True}
        contract.metadata["verification_confidence"] = 1.0  # exact operation scope, not general factual confidence
        result = core.process_contract(contract)
        return {**denied,"ok":result.success,"reason":result.summary,"decision":result.decision,"audit_id":result.audit_id,
                "verification":result.verification_result,"rollback":result.rollback_result}
    except Exception:
        # Unexpected failure after dispatch must not strand a private undo record.
        rollback = None
        if contract is not None and contract.contract_id in executor._undo:
            rollback = executor.rollback(contract,{})
        return {**denied,"reason":"knowledge_lifecycle_failed","rollback":rollback}
    finally:
        if contract is not None:
            executor._undo.pop(contract.contract_id,None)
        executor._lock.release()


def retain_verified_simulation_ttt(summary, actions, *, user_consented=False):
    """Narrow local UI entry; all apply operations use the normal OperatorCore gates."""
    from SarahMemorySynapes import evaluate_simulation_ttt_candidate
    if user_consented is not True or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'reason':'consent_or_safe_mode','execution_authority':False}
    review=evaluate_simulation_ttt_candidate(summary,actions,user_consented=True)
    if review.get('ok') is not True: return {'ok':False,'reason':'no_independent_improvement','benchmark':review.get('evidence'),'execution_authority':False}
    core=get_operator_core()
    contract=core.build_action_contract('Retain independently verified simulation evidence',origin='api.server.appself.simulation_learning',execution_mode=MODE_APPLY,proposed_action={'action_type':'retain_simulation_evidence','target':'synapses.db simulation evidence','deadline_seconds':45})
    contract.action_type='retain_simulation_evidence'; contract.target='synapses.db'; contract.target_ref='sm_simulation_ttt_v1'; contract.capability_name=SimulationLearningExecutor.capability; contract.executor_name=SimulationLearningExecutor.name
    contract.risk_level=RISK_TIER_2; contract.required_permissions=['FilesystemWrite']; contract.requires_confirmation=False
    contract.preconditions=['Explicit user consent; independent Compare benchmark; Compass scope; existing dataset schema']
    contract.expected_result='Verified simulation rows committed and independently read back'
    contract.verification_checks=[VerificationCheck('simulation_readback','Exact minimax replay and hash readback')]
    contract.rollback_plan=[RollbackStep('simulation_rollback','Delete only newly inserted simulation evidence rows',True)]
    contract.metadata['simulation_candidate']={'summary':summary,'actions':actions,'consent':True}
    contract.metadata['verification_confidence']=1.0  # from exact proof of retained individual decisions, not overall agent intelligence
    result=core.process_contract(contract)
    return {'ok':result.success,'reason':result.summary,'decision':result.decision,'audit_id':result.audit_id,'benchmark':review['evidence'],'verification':result.verification_result,'rollback':result.rollback_result,'execution_authority':False,'model_modified':False}


def retain_verified_simulation_ocr(summary, weights, *, user_consented=False):
    """Explicit local retention; all apply operations use existing OperatorCore gates."""
    from SarahMemorySynapes import evaluate_simulation_ocr_candidate
    if user_consented is not True or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'reason':'consent_or_safe_mode','execution_authority':False}
    review=evaluate_simulation_ocr_candidate(summary,weights,user_consented=True)
    if review.get('ok') is not True: return {'ok':False,'reason':'independent_ocr_benchmark_failed','benchmark':review.get('evidence'),'execution_authority':False}
    core=get_operator_core()
    contract=core.build_action_contract('Retain independently benchmarked synthetic glyph weights',origin='api.server.appself.simulation_learning',execution_mode=MODE_APPLY,proposed_action={'action_type':'retain_simulation_evidence','target':'synapses.db simulation evidence','deadline_seconds':45})
    contract.action_type='retain_simulation_evidence';contract.target='synapses.db';contract.target_ref='sm_simulation_ocr_v1';contract.capability_name=SimulationLearningExecutor.capability;contract.executor_name=SimulationLearningExecutor.name
    contract.risk_level=RISK_TIER_2;contract.required_permissions=['FilesystemWrite'];contract.requires_confirmation=False
    contract.preconditions=['Explicit user consent; independent Compare benchmark; Compass scope; existing dataset schema']
    contract.expected_result='Verified synthetic glyph weights committed and independently read back'
    contract.verification_checks=[VerificationCheck('simulation_readback','Repeat synthetic benchmark and hash readback')]
    contract.rollback_plan=[RollbackStep('simulation_rollback','Delete only newly inserted simulation evidence rows',True)]
    contract.metadata['simulation_candidate']={'domain':'ocr','summary':summary,'weights':weights,'consent':True}
    contract.metadata['verification_confidence']=review['evidence']['candidate']/review['evidence']['fixtures']
    result=core.process_contract(contract)
    return {'ok':result.success,'reason':result.summary,'decision':result.decision,'audit_id':result.audit_id,'benchmark':review['evidence'],'verification':result.verification_result,'rollback':result.rollback_result,'execution_authority':False,'model_modified':False}


def retain_verified_simulation_motor(summary, weights, *, user_consented=False):
    """Explicit local retention; all apply operations use existing OperatorCore gates."""
    from SarahMemorySynapes import evaluate_simulation_motor_candidate
    if user_consented is not True or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'reason':'consent_or_safe_mode','execution_authority':False}
    review=evaluate_simulation_motor_candidate(summary,weights,user_consented=True)
    if review.get('ok') is not True: return {'ok':False,'reason':'independent_motor_benchmark_failed','benchmark':review.get('evidence'),'execution_authority':False}
    core=get_operator_core()
    contract=core.build_action_contract('Retain independently benchmarked synthetic visual tracking gain',origin='api.server.appself.simulation_learning',execution_mode=MODE_APPLY,proposed_action={'action_type':'retain_simulation_evidence','target':'synapses.db simulation evidence','deadline_seconds':45})
    contract.action_type='retain_simulation_evidence';contract.target='synapses.db';contract.target_ref='sm_simulation_motor_v1';contract.capability_name=SimulationLearningExecutor.capability;contract.executor_name=SimulationLearningExecutor.name
    contract.risk_level=RISK_TIER_2;contract.required_permissions=['FilesystemWrite'];contract.requires_confirmation=False
    contract.preconditions=['Explicit user consent; independent Compare benchmark; Compass scope; existing dataset schema']
    contract.expected_result='Verified synthetic visual tracking gain committed and independently read back'
    contract.verification_checks=[VerificationCheck('simulation_readback','Repeat synthetic tracking benchmark and hash readback')]
    contract.rollback_plan=[RollbackStep('simulation_rollback','Delete only newly inserted simulation evidence rows',True)]
    contract.metadata['simulation_candidate']={'domain':'motor','summary':summary,'weights':weights,'consent':True}
    contract.metadata['verification_confidence']=1.0
    result=core.process_contract(contract)
    return {'ok':result.success,'reason':result.summary,'decision':result.decision,'audit_id':result.audit_id,'benchmark':review['evidence'],'verification':result.verification_result,'rollback':result.rollback_result,'execution_authority':False,'model_modified':False}


def retain_verified_simulation_vocabulary(summary, weights, *, user_consented=False):
    """Explicit local retention; all apply operations use existing OperatorCore gates."""
    from SarahMemorySynapes import evaluate_simulation_vocabulary_candidate
    if user_consented is not True or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only(): return {'ok':False,'reason':'consent_or_safe_mode','execution_authority':False}
    review=evaluate_simulation_vocabulary_candidate(summary,weights,user_consented=True)
    if review.get('ok') is not True: return {'ok':False,'reason':'independent_vocabulary_benchmark_failed','benchmark':review.get('evidence'),'execution_authority':False}
    core=get_operator_core()
    contract=core.build_action_contract('Retain independently benchmarked curated vocabulary reference',origin='api.server.appself.simulation_learning',execution_mode=MODE_APPLY,proposed_action={'action_type':'retain_simulation_evidence','target':'synapses.db simulation evidence','deadline_seconds':45})
    contract.action_type='retain_simulation_evidence';contract.target='synapses.db';contract.target_ref='sm_simulation_vocabulary_v1';contract.capability_name=SimulationLearningExecutor.capability;contract.executor_name=SimulationLearningExecutor.name
    contract.risk_level=RISK_TIER_2;contract.required_permissions=['FilesystemWrite'];contract.requires_confirmation=False
    contract.preconditions=['Explicit user consent; independent Compare benchmark; Compass scope; existing dataset schema']
    contract.expected_result='Verified curated vocabulary reference committed and independently read back'
    contract.verification_checks=[VerificationCheck('simulation_readback','Repeat curated vocabulary reference and hash readback')]
    contract.rollback_plan=[RollbackStep('simulation_rollback','Delete only newly inserted simulation evidence rows',True)]
    contract.metadata['simulation_candidate']={'domain':'vocabulary','summary':summary,'weights':weights,'consent':True}
    contract.metadata['verification_confidence']=1.0
    result=core.process_contract(contract)
    return {'ok':result.success,'reason':result.summary,'decision':result.decision,'audit_id':result.audit_id,'benchmark':review['evidence'],'verification':result.verification_result,'rollback':result.rollback_result,'execution_authority':False,'model_modified':False}


def retain_verified_simulation_htp(summary, actions, *, user_consented=False):
    """Use existing consent, SecurityGovernor, AssuranceGate and OperatorCore path."""
    from SarahMemorySynapes import evaluate_simulation_htp_candidate
    if user_consented is not True or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only():
        return {'ok':False,'reason':'consent_or_safe_mode','execution_authority':False}
    review=evaluate_simulation_htp_candidate(summary,actions,user_consented=True)
    if review.get('ok') is not True: return {'ok':False,'reason':'independent_integrity_replay_failed','execution_authority':False}
    core=get_operator_core()
    contract=core.build_action_contract('Retain independently verified public integrity fixtures',origin='api.server.appself.simulation_learning',execution_mode=MODE_APPLY,proposed_action={'action_type':'retain_simulation_evidence','target':'synapses.db simulation evidence','deadline_seconds':45})
    contract.action_type='retain_simulation_evidence'; contract.target='synapses.db'; contract.target_ref='sm_simulation_htp_integrity_v1'; contract.capability_name=SimulationLearningExecutor.capability; contract.executor_name=SimulationLearningExecutor.name
    contract.risk_level=RISK_TIER_2; contract.required_permissions=['FilesystemWrite']; contract.requires_confirmation=False
    contract.preconditions=['Explicit user consent; public fixture replay; Compass scope; existing dataset schema']
    contract.expected_result='Verified public integrity evidence committed and read back'
    contract.verification_checks=[VerificationCheck('simulation_readback','Repeat integrity fixture and hash readback')]
    contract.rollback_plan=[RollbackStep('simulation_rollback','Delete only newly inserted simulation evidence rows',True)]
    contract.metadata['simulation_candidate']={'domain':'htp','summary':summary,'actions':actions,'consent':True}
    contract.metadata['verification_confidence']=1.0
    result=core.process_contract(contract)
    return {'ok':result.success,'reason':result.summary,'decision':result.decision,'audit_id':result.audit_id,'verification':result.verification_result,'rollback':result.rollback_result,'execution_authority':False,'model_modified':False}


def retain_verified_simulation_pathfinder(summary, actions, *, user_consented=False):
    """Use existing consent, SecurityGovernor, AssuranceGate and OperatorCore path."""
    from SarahMemorySynapes import evaluate_simulation_pathfinder_candidate, simulation_pathfinder_dataset
    if user_consented is not True or _safe_mode() or not _flag('NEOSKYMATRIX') or not _local_only():
        return {'ok':False,'reason':'consent_or_safe_mode','execution_authority':False}
    review=evaluate_simulation_pathfinder_candidate(summary,actions,user_consented=True)
    if review.get('ok') is not True: return {'ok':False,'reason':'independent_relay_benchmark_failed','execution_authority':False}
    core=get_operator_core()
    contract=core.build_action_contract('Retain independently verified synthetic relay policy',origin='api.server.appself.simulation_learning',execution_mode=MODE_APPLY,proposed_action={'action_type':'retain_simulation_evidence','target':'synapses.db simulation evidence','deadline_seconds':45})
    contract.action_type='retain_simulation_evidence'; contract.target='synapses.db'; contract.target_ref=simulation_pathfinder_dataset(actions); contract.capability_name=SimulationLearningExecutor.capability; contract.executor_name=SimulationLearningExecutor.name
    contract.risk_level=RISK_TIER_2; contract.required_permissions=['FilesystemWrite']; contract.requires_confirmation=False
    contract.preconditions=['Explicit user consent; matched synthetic relay benchmark; Compass scope; existing dataset schema']
    contract.expected_result='Verified synthetic relay evidence committed and read back'
    contract.verification_checks=[VerificationCheck('simulation_readback','Repeat relay benchmark and hash readback')]
    contract.rollback_plan=[RollbackStep('simulation_rollback','Delete only newly inserted simulation evidence rows',True)]
    contract.metadata['simulation_candidate']={'domain':'pathfinder','summary':summary,'actions':actions,'consent':True}
    contract.metadata['verification_confidence']=1.0
    result=core.process_contract(contract)
    return {'ok':result.success,'reason':result.summary,'decision':result.decision,'audit_id':result.audit_id,'benchmark':review['evidence'],'verification':result.verification_result,'rollback':result.rollback_result,'execution_authority':False,'model_modified':False}
