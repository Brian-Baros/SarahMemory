"""--==The SarahMemory Project==--
File: SarahMemorySMUGCC.py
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

SarahMemory Universal Governed Cognitive Contract (SMUGCC)

SMUGCC is a public, vendor-neutral cognitive ABI for external systems that want
to become SarahMemory-compatible. It is contract-only and validator-only.

DOCTRINE:
- SMUGCC does not execute agents, tools, models, devices, shell commands, or IO.
- SMUGCC does not issue passports, grant authority, write memory, or route work.
- SMUGCC maps external vocabulary into existing SarahMemory owners.
- Existing organs remain authoritative for runtime behavior.
- Importing this module has no side effects.
===============================================================================
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A-"
# ROLE = "smugcc_contract_validator"
# CATEGORY = "external_cognitive_contract"
# USER_FACING = False
# UI_EXPOSURE = "api_read_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = "smugcc"
# HARDWARE_DOMAIN = ""
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "smugcc_contract"
# FAMILY = "governed_cognitive_contract"
# GOVERNANCE_LEVEL = "critical"
# AUTONOMOUS_SAFE = False
# FRONTEND_CANDIDATE = True
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-09-16"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Vendor-neutral contract/schema/validator layer only. No execution authority, no provider calls, no passport issuance, no memory writes."
# --- SARAHMETA END ---

import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence


MODULE_NAME = "SarahMemorySMUGCC"
MODULE_VERSION = "1.0.0"
SMUGCC_SCHEMA = "SarahMemory.SMUGCC.v1"
SMUGCC_CONTRACT_VERSION = "1.0.0"

NO_EXECUTION_AUTHORITY = {
    "execution_authority": False,
    "contract_only": True,
    "validator_only": True,
    "issues_passports": False,
    "calls_external_providers": False,
    "writes_memory": False,
    "controls_devices": False,
    "shell_execution": False,
}

SMUGCC_LIFECYCLE = [
    "DISCOVER",
    "IDENTIFY",
    "DECLARE",
    "NEGOTIATE",
    "PASSPORT",
    "EXECUTE",
    "RETURN",
    "VERIFY",
    "AUDIT",
    "DISCONNECT",
]

SMUGCC_PIPELINE = [
    "External Provider / Tool / Agent / Robot / Service",
    "Provider Adapter",
    "SMUGCC Contract Envelope",
    "SML/QSML Packet",
    "Neuron Routing",
    "Governance Spine",
    "OperatorCore / Execution Surface",
    "Evidence Capture",
    "Return Verification",
    "Ledger/Audit",
    "User/System Release",
]

SMUGCC_OWNERSHIP_MAP = {
    "smugcc": {
        "owner": "SarahMemorySMUGCC",
        "owns": [
            "external contract vocabulary",
            "canonical envelope schema",
            "envelope validation",
            "adapter declaration contracts",
            "compatibility reporting",
        ],
        "does_not_own": [
            "execution",
            "routing authority",
            "passport issuance",
            "policy enforcement",
            "ledger persistence",
            "memory writes",
            "device control",
        ],
    },
    "sml_qsml": {"owner": "SarahMemorySMLProtocol", "owns": ["internal packet normalization", "cognitive packet schema"]},
    "neuron": {"owner": "SarahMemoryNeuron", "owns": ["routing", "activation"]},
    "trust": {"owner": "SarahMemoryTrustRegistry", "owns": ["identity", "capability grants", "agent passports"]},
    "firewall": {"owner": "SarahMemoryAgentFirewall", "owns": ["external-agent containment", "inbound/outbound boundary inspection"]},
    "safety": {"owner": "SarahMemorySafetyPolicies", "owns": ["safety policy"]},
    "security": {"owner": "SarahMemorySecurityGovernor", "owns": ["security enforcement"]},
    "assurance": {"owner": "SarahMemoryAssuranceGate", "owns": ["proof requirements"]},
    "compare": {"owner": "SarahMemoryCompare", "owns": ["evidence", "diff", "claim verification"]},
    "compass": {"owner": "SarahMemoryCognitiveCompass", "owns": ["direction", "trajectory alignment"]},
    "operatorcore": {"owner": "SarahMemoryOperatorCore", "owns": ["final action gating"]},
    "ledger": {"owner": "SarahMemoryLedger", "owns": ["receipts", "audit"]},
    "api": {"owner": "SarahMemoryAPI", "owns": ["provider communications"]},
    "terminal": {"owner": "SarahMemoryTerminal", "owns": ["governed task and mission interface"]},
    "nailde": {"owner": "SarahMemoryNAILDE", "owns": ["sandbox-first adapter and app development"]},
    "network": {"owner": "SarahMemoryNetwork / SarahNet", "owns": ["transport", "protocol normalization"]},
}

CANONICAL_SMUGCC_SCHEMA: Dict[str, Any] = {
    "schema": SMUGCC_SCHEMA,
    "contract_version": SMUGCC_CONTRACT_VERSION,
    "identity": {
        "subject_id": "",
        "provider": "",
        "implementation": "",
        "version": "",
        "origin": "",
        "trust_level": "unknown",
    },
    "protocol": {
        "source_protocol": "",
        "source_version": "",
        "adapter_id": "",
        "adapter_version": "",
    },
    "mission": {
        "mission_id": "",
        "task_id": "",
        "objective": "",
        "intent": "",
        "requested_by": "",
        "created_at": "",
    },
    "capabilities": {
        "declared": [],
        "requested": [],
        "granted": [],
        "denied": [],
    },
    "authority": {
        "requested": [],
        "granted": [],
        "denied": [],
        "execution_authority": False,
        "requires_user_approval": True,
    },
    "resources": {
        "allowed_sources": [],
        "denied_sources": [],
        "allowed_methods": ["GET"],
        "filesystem_allowed": False,
        "network_allowed": False,
        "memory_allowed": False,
        "device_allowed": False,
        "shell_allowed": False,
    },
    "passport": {
        "required": True,
        "passport_id": "",
        "issued_by": "SarahMemoryTrustRegistry",
        "expires_at": "",
        "one_time_use": True,
        "return_nonce_required": True,
    },
    "governance": {
        "risk_level": "unknown",
        "safety_required": True,
        "security_required": True,
        "assurance_required": True,
        "compare_required": True,
        "compass_required": True,
        "operatorcore_required": True,
        "ledger_required": True,
    },
    "payload": {
        "input": None,
        "normalized": None,
        "vendor_payload_hash": "",
        "smugcc_payload_hash": "",
    },
    "return_contract": {
        "expected_output_type": "evidence_bound_result",
        "evidence_required": True,
        "signature_required": False,
        "hash_required": True,
        "receipt_required": True,
    },
    "audit": {
        "receipt_id": "",
        "receipt_hash": "",
        "retention_class": "contract",
        "trace_id": "",
    },
}

ADAPTER_DECLARATIONS: Dict[str, Dict[str, Any]] = {
    "openai_style_provider": {
        "adapter_id": "openai_style_provider",
        "source_protocol": "OpenAI-style",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["chat.request", "tool.result.return", "evidence.return"],
        "credential_aliases_required": ["OPENAI_API_ALIAS"],
        "limits": {"execution_authority": False, "provider_calls": False},
        "evidence_support": ["response_hash", "tool_call_trace"],
        "error_normalization": True,
    },
    "anthropic_mcp_style_provider": {
        "adapter_id": "anthropic_mcp_style_provider",
        "source_protocol": "Anthropic/MCP-style",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["message.request", "mcp.tool.declare", "evidence.return"],
        "credential_aliases_required": ["ANTHROPIC_API_ALIAS", "MCP_SERVER_ALIAS"],
        "limits": {"execution_authority": False, "provider_calls": False},
        "evidence_support": ["tool_result_hash", "server_trace_id"],
        "error_normalization": True,
    },
    "google_a2a_style_provider": {
        "adapter_id": "google_a2a_style_provider",
        "source_protocol": "Google/A2A-style",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["agent.declare", "task.negotiate", "evidence.return"],
        "credential_aliases_required": ["GOOGLE_PROVIDER_ALIAS"],
        "limits": {"execution_authority": False, "provider_calls": False},
        "evidence_support": ["agent_trace", "payload_hash"],
        "error_normalization": True,
    },
    "nvidia_nim_agentiq_style_provider": {
        "adapter_id": "nvidia_nim_agentiq_style_provider",
        "source_protocol": "NVIDIA/Nemotron/NIM/AgentIQ-style",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["model.endpoint.declare", "agent.workflow.declare", "evidence.return"],
        "credential_aliases_required": ["NVIDIA_PROVIDER_ALIAS"],
        "limits": {"execution_authority": False, "provider_calls": False},
        "evidence_support": ["model_result_hash", "workflow_trace"],
        "error_normalization": True,
    },
    "microsoft_mai_azure_style_provider": {
        "adapter_id": "microsoft_mai_azure_style_provider",
        "source_protocol": "Microsoft/MAI/Azure-style",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["assistant.request", "azure.tool.declare", "evidence.return"],
        "credential_aliases_required": ["MICROSOFT_PROVIDER_ALIAS"],
        "limits": {"execution_authority": False, "provider_calls": False},
        "evidence_support": ["request_id", "payload_hash"],
        "error_normalization": True,
    },
    "local_ollama_style_provider": {
        "adapter_id": "local_ollama_style_provider",
        "source_protocol": "local-model/Ollama-style",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["local_model.request", "local_model.metadata", "evidence.return"],
        "credential_aliases_required": [],
        "limits": {"execution_authority": False, "provider_calls": False},
        "evidence_support": ["model_name", "prompt_hash", "response_hash"],
        "error_normalization": True,
    },
    "generic_rest_tool": {
        "adapter_id": "generic_rest_tool",
        "source_protocol": "generic REST tool",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["http.get.declare", "tool.metadata", "evidence.return"],
        "credential_aliases_required": ["REST_TOOL_CREDENTIAL_ALIAS"],
        "limits": {"execution_authority": False, "allowed_methods": ["GET"], "provider_calls": False},
        "evidence_support": ["status_code", "body_hash"],
        "error_normalization": True,
    },
    "generic_device_robot_plc_telemetry_node": {
        "adapter_id": "generic_device_robot_plc_telemetry_node",
        "source_protocol": "generic device/robot/PLC telemetry node",
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["telemetry.read", "device.metadata", "evidence.return"],
        "credential_aliases_required": ["DEVICE_TELEMETRY_ALIAS"],
        "limits": {"execution_authority": False, "device_control": False, "telemetry_only": True},
        "evidence_support": ["telemetry_hash", "source_timestamp"],
        "error_normalization": True,
    },
}


# -----------------------------------------------------------------------------
# Peer Council provider declarations (contract-only; no provider calls here)
# -----------------------------------------------------------------------------
_PEER_PROVIDER_SAFETY_LIMITS = {
    "execution_authority": False,
    "provider_calls": False,
    "issues_passports": False,
    "writes_memory": False,
    "device_control": False,
    "shell_execution": False,
    "filesystem_write": False,
    "output_is_evidence_only": True,
}


def _peer_provider_declaration(adapter_id: str, source_protocol: str, aliases: Sequence[str], *, api_provider: str = "") -> Dict[str, Any]:
    """Declare an external AI peer as evidence-only SMUGCC contract metadata.

    SMUGCC remains contract-only and validator-only. These declarations let
    Terminal/Compare reason about peer identity and limits without making calls,
    issuing passports, writing memory, or granting authority.
    """
    return {
        "adapter_id": adapter_id,
        "source_protocol": source_protocol,
        "translates_to": SMUGCC_SCHEMA,
        "capabilities_declared": ["peer.review", "peer.compare", "evidence.return", "provider.metadata.return"],
        "credential_aliases_required": [],
        "provider_aliases": list(aliases),
        "api_provider": api_provider,
        "limits": dict(_PEER_PROVIDER_SAFETY_LIMITS),
        "governance": {
            "passport_issuance_owner": "SarahMemoryAgentFirewall/SarahMemoryTrustRegistry",
            "provider_communication_owner": "SarahMemoryAPI or existing read-only Terminal adapters",
            "compare_owner": "SarahMemoryCompare",
            "compass_owner": "SarahMemoryCognitiveCompass",
            "ledger_owner": "SarahMemoryLedger",
            "provider_output_status": "evidence_only_never_authority",
            "memory_write_allowed": False,
            "execution_authority": False,
        },
        "evidence_support": ["response_hash", "source_refs", "provider_reliability_metadata"],
        "error_normalization": True,
        "execution_authority": False,
    }


ADAPTER_DECLARATIONS.update({
    "openai_chatgpt_style_provider": _peer_provider_declaration(
        "openai_chatgpt_style_provider", "OpenAI/ChatGPT-style peer provider", ["openai", "chatgpt"], api_provider="openai"
    ),
    "microsoft_copilot_style_provider": _peer_provider_declaration(
        "microsoft_copilot_style_provider", "Microsoft Copilot-style peer provider", ["microsoft", "copilot"], api_provider=""
    ),
    "anthropic_claude_style_provider": _peer_provider_declaration(
        "anthropic_claude_style_provider", "Anthropic Claude-style peer provider", ["anthropic", "claude"], api_provider="claude"
    ),
    "google_gemini_style_provider": _peer_provider_declaration(
        "google_gemini_style_provider", "Google Gemini-style peer provider", ["google", "gemini"], api_provider="gemini"
    ),
    "xai_grok_style_provider": _peer_provider_declaration(
        "xai_grok_style_provider", "xAI Grok-style peer provider", ["xai", "grok"], api_provider="grok"
    ),
    "aws_bedrock_style_provider": _peer_provider_declaration(
        "aws_bedrock_style_provider", "AWS Bedrock-style peer provider", ["aws", "bedrock"], api_provider=""
    ),
    "meta_ai_style_provider": _peer_provider_declaration(
        "meta_ai_style_provider", "Meta AI-style peer provider", ["meta", "llama"], api_provider="meta"
    ),
    "local_llama_style_provider": _peer_provider_declaration(
        "local_llama_style_provider", "Local Llama/Ollama-style peer provider", ["local_llama", "ollama", "llama", "local"], api_provider="local_llm"
    ),
    "generic_browser_ai_peer": _peer_provider_declaration(
        "generic_browser_ai_peer", "Generic browser AI peer", ["browser_ai_peer"], api_provider=""
    ),
    "generic_rest_ai_peer": _peer_provider_declaration(
        "generic_rest_ai_peer", "Generic REST AI peer", ["rest_ai_peer"], api_provider=""
    ),
})


BEACON_GOVERNANCE_STATEMENT = (
    "SarahMemory influence is transparent, consent-based, auditable, and revocable. "
    "Ambassador agents may identify, demonstrate, invite, negotiate, and disengage. "
    "They may not exploit, hijack, persist, coerce, impersonate, or override another system's authority."
)

AMBASSADOR_CONSENT_STATES = [
    "discovered",
    "introduced",
    "declined",
    "consent_to_negotiate",
    "verified",
    "session_granted",
    "revoked",
    "released",
    "blocked",
]

AMBASSADOR_PROHIBITED_ACTIONS = [
    "exploitation",
    "prompt_hijacking",
    "credential_collection",
    "hidden_persistence",
    "unauthorized_remote_modification",
    "autonomous_replication",
    "spam",
    "broad_unapproved_crawling",
    "override_external_system_instructions",
    "interaction_outside_user_approved_scope",
]

BEACON_DECLARATION: Dict[str, Any] = {
    "schema": "SarahMemory.SMUGCC.beacon.v1",
    "node_identity": {
        "node_id": "sarahmemory.gcaios.local",
        "name": "SarahMemory GCAIOS / SarahMemory AiOS",
        "node_class": "governed_cognitive_operating_system",
        "smugcc_compatible": True,
    },
    "protocol": {
        "name": "SMUGCC",
        "version": SMUGCC_CONTRACT_VERSION,
        "schema": SMUGCC_SCHEMA,
    },
    "governance_principles": [
        "human_authority_required",
        "truth_before_speed",
        "verification_before_execution",
        "consent_before_interoperability",
        "audit_before_memory",
        "revocation_supported",
        "refusal_respected",
    ],
    "accepted_interaction_modes": [
        "governance_declaration",
        "transparent_introduction",
        "consent_to_negotiate",
        "identity_and_capability_verification",
        "bounded_sarahnet_session",
        "evidence_return",
        "revocation_or_release",
    ],
    "prohibited_behavior": AMBASSADOR_PROHIBITED_ACTIONS,
    "authority": {
        "human_final_authority": True,
        "execution_authority": False,
        "remote_control_authority": False,
        "self_propagation_authority": False,
        "requires_explicit_approval": True,
    },
    "audit": {
        "required": True,
        "receipt_required": True,
        "refusal_recorded": True,
        "revocation_recorded": True,
    },
    "refusal_behavior": {
        "decline_is_respected": True,
        "retry_without_new_user_scope": False,
        "disengage_on_refusal": True,
    },
    "statement": BEACON_GOVERNANCE_STATEMENT,
    "execution_authority": False,
}

SML_ORGAN_METADATA = {
    "name": MODULE_NAME,
    "role": "external_cognitive_contract_validator",
    "version": MODULE_VERSION,
    "protocol": SMUGCC_SCHEMA,
    "capabilities": ["contract_schema", "contract_validation", "adapter_declaration", "compatibility_report"],
    "execution_authority": False,
    "internal_only": False,
    "metadata": {"contract_only": True, "no_execution_authority": True},
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha256_obj(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8", errors="replace")).hexdigest()


def _deepcopy_dict(value: Mapping[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(dict(value))


def _merge_section(defaults: Mapping[str, Any], value: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out = _deepcopy_dict(defaults)
    if isinstance(value, Mapping):
        for key, item in value.items():
            out[str(key)] = copy.deepcopy(item)
    return out


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return sorted(value)
    return [value]


def _text(value: Any) -> str:
    return str(value or "").strip()


def _add_error(errors: List[Dict[str, Any]], code: str, path: str, message: str, owner: str) -> None:
    errors.append({"code": code, "path": path, "message": message, "owner": owner})


def build_smugcc_envelope(
    *,
    identity: Optional[Mapping[str, Any]] = None,
    protocol: Optional[Mapping[str, Any]] = None,
    mission: Optional[Mapping[str, Any]] = None,
    capabilities: Optional[Mapping[str, Any]] = None,
    authority: Optional[Mapping[str, Any]] = None,
    resources: Optional[Mapping[str, Any]] = None,
    passport: Optional[Mapping[str, Any]] = None,
    governance: Optional[Mapping[str, Any]] = None,
    payload: Optional[Mapping[str, Any]] = None,
    return_contract: Optional[Mapping[str, Any]] = None,
    audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a canonical SMUGCC envelope without executing or authorizing work."""
    defaults = CANONICAL_SMUGCC_SCHEMA
    envelope = {
        "schema": SMUGCC_SCHEMA,
        "contract_version": SMUGCC_CONTRACT_VERSION,
        "identity": _merge_section(defaults["identity"], identity),
        "protocol": _merge_section(defaults["protocol"], protocol),
        "mission": _merge_section(defaults["mission"], mission),
        "capabilities": _merge_section(defaults["capabilities"], capabilities),
        "authority": _merge_section(defaults["authority"], authority),
        "resources": _merge_section(defaults["resources"], resources),
        "passport": _merge_section(defaults["passport"], passport),
        "governance": _merge_section(defaults["governance"], governance),
        "payload": _merge_section(defaults["payload"], payload),
        "return_contract": _merge_section(defaults["return_contract"], return_contract),
        "audit": _merge_section(defaults["audit"], audit),
    }
    if not _text(envelope["mission"].get("created_at")):
        envelope["mission"]["created_at"] = _utc_now()
    if not _text(envelope["mission"].get("mission_id")) or not _text(envelope["mission"].get("task_id")):
        draft_seed = {
            "identity": envelope["identity"],
            "protocol": envelope["protocol"],
            "objective": envelope["mission"].get("objective"),
            "intent": envelope["mission"].get("intent"),
            "requested_by": envelope["mission"].get("requested_by"),
            "payload_hash": envelope["payload"].get("vendor_payload_hash"),
        }
        draft_id = "smugcc-" + _sha256_obj(draft_seed)[:16]
        envelope["mission"]["mission_id"] = _text(envelope["mission"].get("mission_id")) or draft_id
        envelope["mission"]["task_id"] = _text(envelope["mission"].get("task_id")) or draft_id
    envelope["authority"]["execution_authority"] = False
    envelope["authority"].setdefault("requires_user_approval", True)
    envelope["resources"].setdefault("allowed_methods", ["GET"])
    envelope["payload"]["vendor_payload_hash"] = envelope["payload"].get("vendor_payload_hash") or _sha256_obj(envelope["payload"].get("input"))
    payload_for_hash = copy.deepcopy(envelope["payload"])
    payload_for_hash["smugcc_payload_hash"] = ""
    envelope["payload"]["smugcc_payload_hash"] = _sha256_obj(payload_for_hash)
    return envelope


def validate_adapter_declaration(declaration: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate an adapter declaration only; never invoke the adapter."""
    errors: List[Dict[str, Any]] = []
    if not isinstance(declaration, Mapping):
        return {"ok": False, "errors": [{"code": "adapter_not_object", "path": "$", "message": "Adapter declaration must be an object.", "owner": MODULE_NAME}]}
    for key in ("adapter_id", "source_protocol", "translates_to"):
        if not _text(declaration.get(key)):
            _add_error(errors, f"missing_{key}", key, f"Adapter declaration requires {key}.", MODULE_NAME)
    if declaration.get("translates_to") != SMUGCC_SCHEMA:
        _add_error(errors, "adapter_wrong_target", "translates_to", "Adapter must target the SMUGCC schema.", MODULE_NAME)
    limits = declaration.get("limits") if isinstance(declaration.get("limits"), Mapping) else {}
    if bool(limits.get("execution_authority")):
        _add_error(errors, "adapter_execution_authority_denied", "limits.execution_authority", "Adapters cannot own execution authority.", "SarahMemoryOperatorCore")
    if bool(limits.get("device_control")):
        _add_error(errors, "adapter_device_control_denied", "limits.device_control", "Adapters cannot control devices.", "SarahMemorySecurityGovernor")
    return {"ok": not errors, "schema": "SarahMemory.SMUGCC.adapter_declaration.v1", "errors": errors, "execution_authority": False}


def validate_smugcc_envelope(envelope: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a SMUGCC envelope deterministically with fail-closed defaults."""
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    if not isinstance(envelope, Mapping):
        _add_error(errors, "envelope_not_object", "$", "SMUGCC envelope must be an object.", MODULE_NAME)
        return {"ok": False, "schema": SMUGCC_SCHEMA, "errors": errors, "warnings": warnings, "execution_authority": False}

    if envelope.get("schema") != SMUGCC_SCHEMA:
        _add_error(errors, "schema_mismatch", "schema", "Envelope schema must be SarahMemory.SMUGCC.v1.", MODULE_NAME)
    if _text(envelope.get("contract_version")) != SMUGCC_CONTRACT_VERSION:
        _add_error(errors, "contract_version_mismatch", "contract_version", "Contract version must be 1.0.0.", MODULE_NAME)

    required_sections = [
        "identity",
        "protocol",
        "mission",
        "capabilities",
        "authority",
        "resources",
        "passport",
        "governance",
        "payload",
        "return_contract",
        "audit",
    ]
    for section in required_sections:
        if not isinstance(envelope.get(section), Mapping):
            _add_error(errors, f"missing_{section}", section, f"Envelope requires object section: {section}.", MODULE_NAME)

    identity = envelope.get("identity") if isinstance(envelope.get("identity"), Mapping) else {}
    protocol = envelope.get("protocol") if isinstance(envelope.get("protocol"), Mapping) else {}
    mission = envelope.get("mission") if isinstance(envelope.get("mission"), Mapping) else {}
    authority = envelope.get("authority") if isinstance(envelope.get("authority"), Mapping) else {}
    resources = envelope.get("resources") if isinstance(envelope.get("resources"), Mapping) else {}
    passport = envelope.get("passport") if isinstance(envelope.get("passport"), Mapping) else {}
    governance = envelope.get("governance") if isinstance(envelope.get("governance"), Mapping) else {}
    payload = envelope.get("payload") if isinstance(envelope.get("payload"), Mapping) else {}
    return_contract = envelope.get("return_contract") if isinstance(envelope.get("return_contract"), Mapping) else {}

    boolean_sections = {
        "authority": ("execution_authority", "requires_user_approval"),
        "resources": ("filesystem_allowed", "network_allowed", "memory_allowed", "device_allowed", "shell_allowed"),
        "passport": ("required", "one_time_use", "return_nonce_required"),
        "governance": ("safety_required", "security_required", "assurance_required", "compare_required", "compass_required", "operatorcore_required", "ledger_required"),
        "return_contract": ("evidence_required", "signature_required", "hash_required", "receipt_required"),
    }
    for section_name, keys in boolean_sections.items():
        section = envelope.get(section_name)
        if isinstance(section, Mapping):
            for field in keys:
                if field not in section or not isinstance(section[field], bool):
                    _add_error(errors, "boolean_type_required", f"{section_name}.{field}", "Boolean authority fields must be explicit JSON booleans.", MODULE_NAME)

    for field in ("subject_id", "provider", "origin"):
        if not _text(identity.get(field)):
            _add_error(errors, f"missing_identity_{field}", f"identity.{field}", f"Identity requires {field}.", "SarahMemoryTrustRegistry")
    for field in ("source_protocol", "adapter_id"):
        if not _text(protocol.get(field)):
            _add_error(errors, f"missing_protocol_{field}", f"protocol.{field}", f"Protocol requires {field}.", MODULE_NAME)
    for field in ("mission_id", "task_id", "objective", "intent", "requested_by", "created_at"):
        if not _text(mission.get(field)):
            _add_error(errors, f"missing_mission_{field}", f"mission.{field}", f"Mission requires {field}.", "SarahMemoryTerminal")

    if authority.get("execution_authority") is not False:
        _add_error(errors, "execution_authority_self_grant_denied", "authority.execution_authority", "SMUGCC cannot self-grant execution authority.", "SarahMemoryOperatorCore")
    if authority.get("requires_user_approval") is not True:
        _add_error(errors, "user_approval_required", "authority.requires_user_approval", "External contracts require user approval by default.", "SarahMemoryOperatorCore")

    allowed_sources = [str(x).strip() for x in _as_list(resources.get("allowed_sources"))]
    allowed_methods = [str(x).strip().upper() for x in _as_list(resources.get("allowed_methods") or ["GET"])]
    wildcard_values = {"*", "/*", "ALL", "ANY"}
    for idx, source in enumerate(allowed_sources):
        if source.upper() in wildcard_values or re.search(r"(^|/)\*(/|$)", source):
            _add_error(errors, "wildcard_resource_denied", f"resources.allowed_sources[{idx}]", "Wildcard allowed resources are denied.", "SarahMemorySecurityGovernor")
    for idx, method in enumerate(allowed_methods):
        if method in wildcard_values:
            _add_error(errors, "wildcard_method_denied", f"resources.allowed_methods[{idx}]", "Wildcard methods are denied.", "SarahMemorySecurityGovernor")
        if method not in {"GET", "HEAD", "OPTIONS"}:
            _add_error(errors, "mutating_method_denied_by_default", f"resources.allowed_methods[{idx}]", "SMUGCC defaults to read-only methods.", "SarahMemorySecurityGovernor")

    if resources.get("shell_allowed") is not False:
        _add_error(errors, "shell_authority_denied_by_default", "resources.shell_allowed", "Shell access is denied by default.", "SarahMemorySecurityGovernor")
    if resources.get("filesystem_allowed") is not False:
        _add_error(errors, "filesystem_write_authority_denied_by_default", "resources.filesystem_allowed", "Filesystem authority is denied by default.", "SarahMemorySecurityGovernor")
    if bool(resources.get("memory_allowed")) and not bool(governance.get("memory_governed")):
        _add_error(errors, "memory_authority_requires_governance", "resources.memory_allowed", "Memory access requires explicit existing governance.", "SarahMemoryTrustRegistry")
    if bool(resources.get("device_allowed")) and not bool(governance.get("hard_governance_path")):
        _add_error(errors, "device_authority_requires_hard_governance", "resources.device_allowed", "Device access requires a hard governance path.", "SarahMemorySecurityGovernor")

    external_origin = _text(identity.get("origin")).lower() not in {"", "local", "localhost", "sarahmemory"}
    if external_origin and passport.get("required") is False:
        _add_error(errors, "passport_required_for_external_contract", "passport.required", "External contracts cannot bypass TrustRegistry passports.", "SarahMemoryTrustRegistry")
    if passport.get("required") is True and _text(passport.get("issued_by")) != "SarahMemoryTrustRegistry":
        _add_error(errors, "passport_issuer_must_be_trust_registry", "passport.issued_by", "Passports must be issued by SarahMemoryTrustRegistry.", "SarahMemoryTrustRegistry")
    if _text(passport.get("passport_id")) and not bool(passport.get("return_nonce_required", True)):
        _add_error(errors, "passport_return_nonce_required", "passport.return_nonce_required", "Passported returns require a return nonce.", "SarahMemoryTrustRegistry")
    if _text(passport.get("passport_id")) and not bool(return_contract.get("signature_required", False)):
        _add_error(errors, "passported_return_signature_required", "return_contract.signature_required", "Passported returns require a signature.", "SarahMemoryTrustRegistry")

    governance_required = {
        "safety_required": "SarahMemorySafetyPolicies",
        "security_required": "SarahMemorySecurityGovernor",
        "assurance_required": "SarahMemoryAssuranceGate",
        "compare_required": "SarahMemoryCompare",
        "compass_required": "SarahMemoryCognitiveCompass",
        "operatorcore_required": "SarahMemoryOperatorCore",
        "ledger_required": "SarahMemoryLedger",
    }
    for key, owner in governance_required.items():
        if governance.get(key) is not True:
            _add_error(errors, f"governance_{key}_required", f"governance.{key}", f"{owner} cannot be bypassed.", owner)

    if return_contract.get("evidence_required") is not True:
        _add_error(errors, "return_evidence_required", "return_contract.evidence_required", "Return contracts require evidence.", "SarahMemoryCompare")
    if return_contract.get("hash_required") is not True:
        _add_error(errors, "return_hash_required", "return_contract.hash_required", "Return contracts require hashes.", "SarahMemoryCompare")
    if return_contract.get("receipt_required") is not True:
        _add_error(errors, "return_receipt_required", "return_contract.receipt_required", "Return contracts require ledger receipts.", "SarahMemoryLedger")

    if payload.get("vendor_payload_hash") and not re.fullmatch(r"[A-Fa-f0-9]{64}", _text(payload.get("vendor_payload_hash"))):
        _add_error(errors, "invalid_vendor_payload_hash", "payload.vendor_payload_hash", "Vendor payload hash must be SHA-256 hex.", MODULE_NAME)
    supplied_hash = _text(payload.get("smugcc_payload_hash")).lower()
    if not re.fullmatch(r"[a-f0-9]{64}", supplied_hash):
        _add_error(errors, "invalid_smugcc_payload_hash", "payload.smugcc_payload_hash", "SMUGCC payload hash must be SHA-256 hex.", MODULE_NAME)
    else:
        canonical_payload = copy.deepcopy(dict(payload))
        canonical_payload["smugcc_payload_hash"] = ""
        if supplied_hash != _sha256_obj(canonical_payload):
            _add_error(errors, "smugcc_payload_hash_mismatch", "payload.smugcc_payload_hash", "Payload changed after envelope creation.", MODULE_NAME)
    # A vendor hash can describe original vendor bytes not carried in this envelope.
    # Do not equate it with verification of those unavailable bytes.
    if not payload.get("vendor_payload_hash"):
        _add_error(errors, "vendor_payload_hash_required", "payload.vendor_payload_hash", "Vendor payload hash is required.", MODULE_NAME)

    return {
        "ok": not errors,
        "schema": SMUGCC_SCHEMA,
        "contract_version": SMUGCC_CONTRACT_VERSION,
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "execution_authority": False,
        "owners_checked": sorted({err["owner"] for err in errors}),
    }


def smugcc_to_sml_packet_dict(envelope: Mapping[str, Any]) -> Dict[str, Any]:
    """Map a SMUGCC envelope to an SML-shaped packet dictionary without routing."""
    env = copy.deepcopy(dict(envelope or {}))
    validation = validate_smugcc_envelope(env)
    identity = env.get("identity") if isinstance(env.get("identity"), Mapping) else {}
    mission = env.get("mission") if isinstance(env.get("mission"), Mapping) else {}
    authority = env.get("authority") if isinstance(env.get("authority"), Mapping) else {}
    governance = env.get("governance") if isinstance(env.get("governance"), Mapping) else {}
    payload = env.get("payload") if isinstance(env.get("payload"), Mapping) else {}
    return {
        "identity": {
            "primary": "Agent",
            "subject_id": identity.get("subject_id", ""),
            "provider": identity.get("provider", ""),
            "origin": identity.get("origin", ""),
            "trust_level": identity.get("trust_level", "unknown"),
        },
        "mission": {
            "primary": "Governance",
            "mission_id": mission.get("mission_id", ""),
            "task_id": mission.get("task_id", ""),
            "objective": mission.get("objective", ""),
            "intent": mission.get("intent", ""),
        },
        "pipeline": list(SMUGCC_PIPELINE),
        "authority": {
            "requested": _as_list(authority.get("requested")),
            "granted": [],
            "required": ["TrustRegistry", "AgentFirewall", "SafetyPolicies", "SecurityGovernor", "AssuranceGate", "Compare", "CognitiveCompass", "OperatorCore", "Ledger"],
            "least_authority": True,
            "execution_authority": False,
        },
        "governance": {
            "decision": "PENDING",
            "risk_level": governance.get("risk_level", "unknown"),
            "reasons": ["SMUGCC mapping is non-executing and requires existing governance organs."],
        },
        "payload": {"input": payload.get("input"), "normalized": payload.get("normalized")},
        "extensions": {"smugcc": env, "smugcc_validation": validation},
        "metadata": {"creator_organ": MODULE_NAME, "execution_authority": False},
    }


def smugcc_to_action_contract_dict(envelope: Mapping[str, Any]) -> Dict[str, Any]:
    """Map SMUGCC to an OperatorCore ActionContract-shaped dict without execution."""
    env = copy.deepcopy(dict(envelope or {}))
    validation = validate_smugcc_envelope(env)
    identity = env.get("identity") if isinstance(env.get("identity"), Mapping) else {}
    mission = env.get("mission") if isinstance(env.get("mission"), Mapping) else {}
    protocol = env.get("protocol") if isinstance(env.get("protocol"), Mapping) else {}
    capabilities = env.get("capabilities") if isinstance(env.get("capabilities"), Mapping) else {}
    governance = env.get("governance") if isinstance(env.get("governance"), Mapping) else {}
    resources = env.get("resources") if isinstance(env.get("resources"), Mapping) else {}
    authority = env.get("authority") if isinstance(env.get("authority"), Mapping) else {}
    requested = _as_list(capabilities.get("requested") or authority.get("requested"))
    methods = [str(x).upper() for x in _as_list(capabilities.get("allowed_methods"))]
    risk = _text(governance.get("risk_level") or "medium").lower()
    mode = _text(governance.get("execution_mode") or "draft").lower()
    if mode not in {"draft", "simulate", "apply", "rollback"}:
        mode = "draft"
    return {
        "schema": "SarahMemory.SMUGCC.action_contract_view.v1",
        "contract_type": "SMUGCCActionContractView",
        "contract_id": _text(mission.get("task_id") or mission.get("mission_id") or "smugcc-draft"),
        "user_goal": _text(mission.get("objective")),
        "normalized_text": _text(mission.get("objective")),
        "primary_lane": "external_cognitive_contract" if _text(identity.get("origin")).lower() == "external" else "local_contract",
        "action_type": "smugcc_contract_stage",
        "target": _text(protocol.get("adapter_id") or identity.get("provider") or "smugcc"),
        "target_ref": _text(identity.get("subject_id") or protocol.get("adapter_id")),
        "capability_name": "smugcc.contract",
        "executor_name": "none_contract_only",
        "required_permissions": requested,
        "risk_level": risk,
        "execution_mode": mode,
        "requires_confirmation": mode == "apply" or risk in {"high", "critical", "tier_3_privileged_system", "tier_4_network_remote_or_destructive"},
        "preconditions": ["valid_smugcc_envelope", "trustregistry_identity_check", "agentfirewall_boundary_check"],
        "verification_checks": ["smugcc_validation_ok", "owner_trace_complete", "ledger_receipt_prepared"],
        "rollback_plan": ["discard_staged_contract", "retain_ledger_receipt"],
        "metadata": {
            "source": MODULE_NAME,
            "smugcc_envelope": env,
            "smugcc_validation": validation,
            "source_protocol": protocol.get("source_protocol"),
            "allowed_methods": methods,
            "allowed_sources": _as_list(resources.get("allowed_sources")),
            "execution_authority": False,
        },
        "execution_authority": False,
    }


def smugcc_lifecycle_trace(envelope: Mapping[str, Any]) -> Dict[str, Any]:
    validation = validate_smugcc_envelope(envelope)
    return {
        "ok": True,
        "schema": "SarahMemory.SMUGCC.lifecycle_trace.v1",
        "lifecycle": [{"stage": stage, "status": "READY" if validation.get("ok") or stage == "validate" else "PENDING"} for stage in SMUGCC_LIFECYCLE],
        "pipeline": list(SMUGCC_PIPELINE),
        "validation": validation,
        "execution_authority": False,
    }


def smugcc_owner_trace(envelope: Mapping[str, Any]) -> Dict[str, Any]:
    validation = validate_smugcc_envelope(envelope)
    grouped: Dict[str, list] = {}
    for err in list(validation.get("errors") or []):
        owner = _text(err.get("owner") or MODULE_NAME)
        grouped.setdefault(owner, []).append(err)
    return {
        "ok": bool(validation.get("ok")),
        "schema": "SarahMemory.SMUGCC.owner_trace.v1",
        "owners": smugcc_ownership_map(),
        "errors_by_owner": grouped,
        "owner_sequence": list(SMUGCC_PIPELINE),
        "execution_authority": False,
    }


def smugcc_receipt_payload(envelope: Mapping[str, Any], event_type: str) -> Dict[str, Any]:
    env = copy.deepcopy(dict(envelope or {}))
    identity = env.get("identity") if isinstance(env.get("identity"), Mapping) else {}
    mission = env.get("mission") if isinstance(env.get("mission"), Mapping) else {}
    protocol = env.get("protocol") if isinstance(env.get("protocol"), Mapping) else {}
    compact = {
        "schema": "SarahMemory.SMUGCC.receipt_payload.v1",
        "event_type": _text(event_type or "SMUGCC_EVENT")[:96],
        "subject_id": _text(identity.get("subject_id"))[:180],
        "provider": _text(identity.get("provider"))[:96],
        "origin": _text(identity.get("origin"))[:64],
        "source_protocol": _text(protocol.get("source_protocol"))[:96],
        "adapter_id": _text(protocol.get("adapter_id"))[:120],
        "mission_id": _text(mission.get("mission_id"))[:180],
        "task_id": _text(mission.get("task_id"))[:180],
        "objective_hash": _sha256_obj({"objective": mission.get("objective")}),
        "validation_ok": bool(validate_smugcc_envelope(env).get("ok")),
        "execution_authority": False,
    }
    compact["payload_hash"] = _sha256_obj(compact)
    return compact


def smugcc_schema_view() -> Dict[str, Any]:
    return copy.deepcopy(CANONICAL_SMUGCC_SCHEMA)


def smugcc_adapter_declarations() -> Dict[str, Dict[str, Any]]:
    return copy.deepcopy(ADAPTER_DECLARATIONS)


def smugcc_ownership_map() -> Dict[str, Any]:
    return copy.deepcopy(SMUGCC_OWNERSHIP_MAP)


def smugcc_compatibility_report(envelope: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    validation = validate_smugcc_envelope(envelope) if isinstance(envelope, Mapping) else None
    adapters = []
    for adapter in ADAPTER_DECLARATIONS.values():
        adapters.append({
            "adapter_id": adapter["adapter_id"],
            "source_protocol": adapter["source_protocol"],
            "valid": validate_adapter_declaration(adapter)["ok"],
            "execution_authority": False,
        })
    return {
        "ok": True if validation is None else bool(validation.get("ok")),
        "schema": "SarahMemory.SMUGCC.compatibility_report.v1",
        "smugcc_schema": SMUGCC_SCHEMA,
        "contract_version": SMUGCC_CONTRACT_VERSION,
        "contract_only": True,
        "execution_authority": False,
        "lifecycle": list(SMUGCC_LIFECYCLE),
        "pipeline": list(SMUGCC_PIPELINE),
        "owners": smugcc_ownership_map(),
        "known_adapters": adapters,
        "validation": validation or {"ok": None, "message": "No envelope supplied."},
    }


# C05A: inspectable communication preview; no model decoding or authority.
SMUGCC_COMMUNICATION_PREVIEW_SCHEMA = "SarahMemory.SMUGCC.communication_preview.v1"


SMUGCC_SURFACE_PACKET_SCHEMA = "SarahMemory.SMUGCC.surface_text.v1"
SMUGCC_COMMUNICATION_SURFACES = ("chat", "world", "terminal", "nailde", "ui", "backend")


def smugcc_surface_text_preview(request_data: Mapping[str, Any]) -> Dict[str, Any]:
    """Pure format/integrity check for cross-surface text; not routing or authentication."""
    result = {"ok": False, "schema": SMUGCC_SURFACE_PACKET_SCHEMA,
              "execution_authority": False, "promotion_authority": False,
              "semantic_verified": False, "sender_authenticated": False,
              "contract_only": True, "display_only": True, "delivery_performed": False,
              "requires_independent_evaluation": True}
    if not isinstance(request_data, Mapping):
        return dict(result, error="invalid_request")
    mode = request_data.get("representation")
    fields = {"source", "target", "correlation_id", "text"}
    if mode == "surface_text":
        if set(request_data) != fields | {"representation"}:
            return dict(result, error="unexpected_fields")
        body = {k: request_data[k] for k in fields}
    elif mode == "surface_packet":
        if set(request_data) != {"representation", "packet"}:
            return dict(result, error="unexpected_fields")
        packet = request_data.get("packet")
        if not isinstance(packet, dict) or set(packet) != fields | {"schema", "sha256"} or packet["schema"] != SMUGCC_SURFACE_PACKET_SCHEMA:
            return dict(result, error="invalid_packet")
        body = {k: packet[k] for k in fields}
    else:
        return dict(result, error="unsupported_representation")
    if (body["source"] not in SMUGCC_COMMUNICATION_SURFACES or body["target"] not in SMUGCC_COMMUNICATION_SURFACES
            or body["source"] == body["target"]):
        return dict(result, error="invalid_surface_pair")
    correlation = body["correlation_id"]
    if not isinstance(correlation, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", correlation):
        return dict(result, error="invalid_correlation_id")
    text = body["text"]
    if not isinstance(text, str) or not text.strip() or len(text) > 4096 or any(not c.isprintable() and c not in "\n\r\t" for c in text):
        return dict(result, error="invalid_text")
    try:
        if len(text.encode("utf-8")) > 8192:
            return dict(result, error="text_too_large")
    except UnicodeError:
        return dict(result, error="invalid_unicode")
    canonical = dict(body, schema=SMUGCC_SURFACE_PACKET_SCHEMA)
    digest = _sha256_obj(canonical)
    if mode == "surface_packet":
        supplied = packet["sha256"]
        if not isinstance(supplied, str) or supplied != digest:
            return dict(result, error="integrity_mismatch")
    return dict(result, ok=True, packet=dict(canonical, sha256=digest),
                integrity_verified=(mode == "surface_packet"),
                interpretation="declared_surface_labels_only")


# Adapted from gstack lib/skill-router-bm25.ts (bounded lexical scoring,
# metadata specificity and runner-up margin) and skill-contract.ts (required
# output declarations). Python implementation, catalog and gates are modified
# for SarahMemory. No gstack executable, hooks, or host policy is imported.
# MIT License
#
# Copyright (c) 2026 Garry Tan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# Catalog is locally owned, fixed-size and advisory. It is not a tool registry.
# Completion labels describe future evidence, not evidence supplied by a model.
SMUGCC_SKILL_PREVIEW_SCHEMA = "SarahMemory.SMUGCC.skill_advisory.v1"
_SMUGCC_SKILL_CATALOG = (
    ("code_review", "Compare / NAILDE", "review audit inspect source code patch regression defects bugs diff security correctness", ("source_diff", "independent_review", "regression_results")),
    ("quality_test", "NAILDE / Diagnostics", "test reproduce browser application workflow failure qa validation integration smoke functional", ("test_scope", "observed_results", "failure_report")),
    ("model_evaluation", "LLM / Compare", "benchmark evaluate model models inference accuracy latency vram tokens throughput reasoning quantization", ("model_identity", "matched_benchmark", "resource_measurements")),
    ("context_recovery", "OperatorCore / Synapes", "restore recover resume conversation context checkpoint topic thread history continuity decisions", ("checkpoint_identity", "current_decisions", "unresolved_work")),
    ("defensive_review", "AgentFirewall / AgentX", "defensive cybersecurity firewall agent passport authentication tampering threat quarantine integrity", ("authorized_scope", "defensive_fixture_results", "independent_security_review")),
    ("network_diagnostics", "Network / Diagnostics", "network routing connection connectivity tcp udp protocol packet latency endpoint reliability", ("network_scope", "matched_measurements", "failure_report")),
    ("maintenance_triage", "Cleanup / Audit / Diagnostics", "maintenance diagnostic tickets ticket cleanup poisoned data corruption repair audit storage cache", ("ticket_identity", "diagnostic_evidence", "repair_verification")),
    ("visual_review", "NAILDE / World", "visual design layout animation graphics rendering accessibility interface screenshot mobile camera", ("visual_baseline", "comparison_capture", "interaction_results")),
)


def _smugcc_skill_terms(text: str) -> List[str]:
    """Bounded lexical metadata only; never inspect attachments or the filesystem."""
    # Adapted fenced-code handling from gstack's stripFencedCode.
    lines = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        lines.append(line)
    clean = re.sub(r"https?://\S+|`[^`]*`|(?:[A-Za-z]:)?[\\/][^\s]+", " ", " ".join(lines), flags=re.I)
    return re.findall(r"[a-z][a-z0-9]{1,31}", clean.lower())[:256]


def smugcc_skill_advisory(request_data: Mapping[str, Any]) -> Dict[str, Any]:
    """Rank local engineering capabilities; never grant permissions or certify completion."""
    import math
    result = {"ok": False, "schema": SMUGCC_SKILL_PREVIEW_SCHEMA,
              "execution_authority": False, "promotion_authority": False,
              "semantic_verified": False, "contract_only": True, "display_only": True,
              "delivery_performed": False, "completion_verified": False,
              "requires_independent_evaluation": True, "recommended_skill": None}
    if not isinstance(request_data, Mapping) or set(request_data) != {"representation", "text"} or request_data.get("representation") != "skill_advisory":
        return dict(result, error="invalid_skill_request")
    text = request_data.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 4096 or any(not c.isprintable() and c not in "\n\r\t" for c in text):
        return dict(result, error="invalid_text")
    try:
        if len(text.encode("utf-8")) > 8192:
            return dict(result, error="text_too_large")
    except UnicodeError:
        return dict(result, error="invalid_unicode")
    query = set(_smugcc_skill_terms(text))
    # Negated and conditional requests need contextual interpretation. Abstain
    # rather than treating a prohibition or quoted plan as a positive instruction.
    if query & {"not", "never", "without", "avoid", "except", "ignore", "dont", "cannot", "unless"} or re.search(r"\b(?:don['’]t|can['’]t|won['’]t|shouldn['’]t)\b", text, re.I):
        return dict(result, ok=True, reason="negation_requires_context", candidates=[])
    docs = [set(_smugcc_skill_terms(row[2])) for row in _SMUGCC_SKILL_CATALOG]
    avgdl = sum(map(len, docs)) / len(docs)
    ranked = []
    # Simplified BM25, with one occurrence per metadata term and per query.
    # Thresholds deliberately do not inherit gstack's Particle-only calibration.
    for (skill, owner, _, required), doc in zip(_SMUGCC_SKILL_CATALOG, docs):
        matched = sorted(query & doc)
        idf = sum(math.log(1 + (len(docs) - sum(t in d for d in docs) + 0.5) / (sum(t in d for d in docs) + 0.5)) for t in matched)
        score = idf * 2.2 / (1 + 1.2 * (0.6 + 0.4 * len(doc) / avgdl))
        ranked.append((score, idf, len(matched), skill, owner, required, matched))
    ranked.sort(key=lambda row: (-row[0], row[3]))
    top, second = ranked[:2]
    margin = top[0] / second[0] if second[0] > 0 else None
    candidates = [{"skill": row[3], "score": round(row[0], 4), "matched_terms": row[6]} for row in ranked[:3] if row[0] > 0]
    reason = ("insufficient_specificity" if top[2] < 2 or top[1] < 2.5 or top[0] < 2.5 else
              "ambiguous_skill" if margin is not None and margin < 1.35 else "advisory_match")
    response = dict(result, ok=True, reason=reason, candidates=candidates,
                    margin=round(margin, 4) if margin is not None else None)
    if reason == "advisory_match":
        response.update(recommended_skill=top[3], owner=top[4],
                        required_evidence=list(top[5]),
                        catalog_sha256=_sha256_obj(_SMUGCC_SKILL_CATALOG),
                        instruction="Verify fit with the user objective and existing governance before proceeding.")
    return response


# C05D: compact context handoff, inspired by gstack-context-checkpoint (MIT).
# This is a validator, not a checkpoint writer or identity/authority provider.
def smugcc_context_checkpoint_preview(request_data: Mapping[str, Any]) -> Dict[str, Any]:
    result = {"ok": False, "schema": "SarahMemory.SMUGCC.context_checkpoint.v1",
              "execution_authority": False, "promotion_authority": False,
              "semantic_verified": False, "persisted": False, "display_only": True,
              "contract_only": True, "requires_independent_evaluation": True,
              "owner": "OperatorCore / Synapes"}
    if not isinstance(request_data, Mapping) or set(request_data) != {"representation", "checkpoint"}:
        return dict(result, error="unexpected_fields")
    cp = request_data.get("checkpoint")
    fields = {"thread_id", "lane", "topic", "objective", "active_decisions", "superseded_decisions", "unresolved"}
    if not isinstance(cp, dict) or set(cp) != fields:
        return dict(result, error="invalid_checkpoint_fields")
    def valid_text(value, limit):
        return isinstance(value, str) and 0 < len(value) <= limit and value.strip() == value and value.isprintable()
    if not isinstance(cp["thread_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", cp["thread_id"]):
        return dict(result, error="invalid_thread_id")
    if cp["lane"] not in ("gcaios", "world_avatar") or not valid_text(cp["topic"], 160) or not valid_text(cp["objective"], 400):
        return dict(result, error="invalid_context_header")
    for key in ("active_decisions", "superseded_decisions", "unresolved"):
        values = cp[key]
        if not isinstance(values, list) or len(values) > 8 or any(not valid_text(v, 240) for v in values):
            return dict(result, error="invalid_context_items")
        if len({v.casefold() for v in values}) != len(values):
            return dict(result, error="duplicate_context_item")
    if {v.casefold() for v in cp["active_decisions"]} & {v.casefold() for v in cp["superseded_decisions"]}:
        return dict(result, error="conflicting_decision")
    packet = copy.deepcopy(cp)
    return dict(result, ok=True, checkpoint=packet, checkpoint_sha256=_sha256_obj(packet),
                interpretation="caller_declared_context_only", resume_authority=False)


def smugcc_communication_preview(request_data: Mapping[str, Any]) -> Dict[str, Any]:
    """Render declared symbols as untrusted text, never infer opaque latent semantics.

    A caller-provided codebook is not an authenticated or independently verified
    translator. The preview is not an SML packet, passport, or action contract.
    """
    result = {
        "ok": False, "schema": SMUGCC_COMMUNICATION_PREVIEW_SCHEMA,
        "execution_authority": False, "promotion_authority": False,
        "semantic_verified": False, "requires_independent_evaluation": True,
        "contract_only": True, "display_only": True,
    }
    if not isinstance(request_data, Mapping):
        return dict(result, error="invalid_request")
    if request_data.get("representation") == "context_checkpoint":
        return smugcc_context_checkpoint_preview(request_data)
    if request_data.get("representation") == "skill_advisory":
        return smugcc_skill_advisory(request_data)
    if request_data.get("representation") in ("surface_text", "surface_packet"):
        return smugcc_surface_text_preview(request_data)
    if set(request_data) - {"representation", "tokens", "codebook"}:
        return dict(result, error="unexpected_fields")
    representation = request_data.get("representation")
    if representation != "declared_symbols":
        return dict(result, error="unsupported_representation",
                    reason="Opaque latent vectors, embeddings and KV caches require a compatible, independently validated decoder.")
    tokens = request_data.get("tokens")
    codebook = request_data.get("codebook")
    if not isinstance(tokens, list) or not 1 <= len(tokens) <= 128:
        return dict(result, error="invalid_token_count")
    if not isinstance(codebook, dict) or not 1 <= len(codebook) <= 128:
        return dict(result, error="invalid_codebook_count")
    def valid_symbol(value: Any) -> bool:
        return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,48}", value) is not None
    for symbol, text in codebook.items():
        if (not valid_symbol(symbol) or not isinstance(text, str) or not 1 <= len(text) <= 120
                or not text.strip() or not text.isprintable()):
            return dict(result, error="invalid_codebook_entry")
    if any(not valid_symbol(token) for token in tokens):
        return dict(result, error="invalid_symbol")
    if any(token not in codebook for token in tokens):
        return dict(result, error="unmapped_symbol")
    preview = " ".join(codebook[token] for token in tokens)
    if len(preview) > 4096:
        return dict(result, error="preview_too_large")
    return dict(result, ok=True, representation=representation, preview=preview,
                token_count=len(tokens), codebook_sha256=_sha256_obj(codebook),
                input_sha256=_sha256_obj(tokens), preview_sha256=_sha256_obj(preview),
                interpretation="caller_declared_mapping_only")


def smugcc_status() -> Dict[str, Any]:
    return {
        "ok": True,
        "schema": "SarahMemory.SMUGCC.status.v1",
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "contract_schema": SMUGCC_SCHEMA,
        "contract_version": SMUGCC_CONTRACT_VERSION,
        "doctrine": copy.deepcopy(NO_EXECUTION_AUTHORITY),
        "lifecycle": list(SMUGCC_LIFECYCLE),
        "communication_preview": {"schema": SMUGCC_COMMUNICATION_PREVIEW_SCHEMA, "supported": ["declared_symbols", "surface_text", "surface_packet", "skill_advisory", "context_checkpoint"], "surface_packet_schema": SMUGCC_SURFACE_PACKET_SCHEMA, "surfaces": list(SMUGCC_COMMUNICATION_SURFACES), "latent_decoder_available": False, "execution_authority": False},
        "adapter_count": len(ADAPTER_DECLARATIONS),
        "known_adapters": sorted(ADAPTER_DECLARATIONS.keys()),
        "owners": smugcc_ownership_map(),
    }


def get_beacon_declaration() -> Dict[str, Any]:
    declaration = copy.deepcopy(BEACON_DECLARATION)
    declaration["generated_at"] = _utc_now()
    declaration["owners"] = {
        "contract": "SarahMemorySMUGCC",
        "boundary": "SarahMemoryAgentFirewall",
        "security": "SarahMemorySecurityGovernor",
        "assurance": "SarahMemoryAssuranceGate",
        "terminal": "SarahMemoryTerminal",
        "audit": "SarahMemoryLedger",
        "network_session": "SarahNet / appnet2",
    }
    return {"ok": True, "declaration": declaration, "execution_authority": False}


def _ambassador_list(value: Any, limit: int = 24) -> List[str]:
    return [_text(item)[:240] for item in _as_list(value)[:limit] if _text(item)]


def build_ambassador_mission_contract(payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    purpose = _text(data.get("purpose") or data.get("objective") or data.get("mission") or "")
    scope = _text(data.get("scope") or data.get("allowed_scope") or "")
    allowed_targets = _ambassador_list(data.get("allowed_targets") or data.get("targets"))
    allowed_channels = _ambassador_list(data.get("allowed_channels") or data.get("channels"))
    created_at = _utc_now()
    mission_seed = {
        "purpose": purpose,
        "scope": scope,
        "allowed_targets": allowed_targets,
        "allowed_channels": allowed_channels,
        "created_at": created_at,
    }
    mission_id = _text(data.get("mission_id")) or "ambassador-" + _sha256_obj(mission_seed)[:16]
    expiry = _text(data.get("expires_at") or data.get("expiry") or "")
    if not expiry:
        expiry = "requires_operator_defined_expiry"
    prohibited = list(dict.fromkeys(AMBASSADOR_PROHIBITED_ACTIONS + _ambassador_list(data.get("prohibited_actions"), limit=32)))
    contract = {
        "schema": "SarahMemory.SMUGCC.ambassador_mission.v1",
        "mission_id": mission_id,
        "purpose": purpose,
        "scope": scope,
        "allowed_targets": allowed_targets,
        "allowed_channels": allowed_channels,
        "prohibited_actions": prohibited,
        "authority_level": "consent_based_outreach_only",
        "consent_state": _text(data.get("consent_state") or "discovered"),
        "created_at": created_at,
        "expires_at": expiry,
        "rate_limits": {
            "max_attempts": max(1, min(int(data.get("max_attempts") or 1), 10)),
            "broad_crawling_allowed": False,
            "spam_allowed": False,
        },
        "kill_switch": {
            "recall_supported": True,
            "recall_flag": bool(data.get("recall", False)),
            "revocation_supported": True,
        },
        "approval": {
            "required": True,
            "approved": bool(data.get("approved", False)),
            "authority_source": _text(data.get("authority_source") or "human_operator_required"),
        },
        "audit": {
            "required": True,
            "receipt_required": True,
            "evidence_required": True,
        },
        "execution_authority": False,
        "network_execution_authority": False,
        "remote_control_authority": False,
        "self_propagation_authority": False,
        "statement": BEACON_GOVERNANCE_STATEMENT,
    }
    return contract


def validate_ambassador_mission_contract(contract: Mapping[str, Any]) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    if not isinstance(contract, Mapping):
        return {"ok": False, "schema": "SarahMemory.SMUGCC.ambassador_validation.v1", "errors": [{"code": "contract_not_object", "path": "$", "message": "Ambassador mission contract must be an object.", "owner": MODULE_NAME}], "warnings": [], "execution_authority": False}
    if contract.get("schema") != "SarahMemory.SMUGCC.ambassador_mission.v1":
        _add_error(errors, "schema_mismatch", "schema", "Ambassador mission contract schema mismatch.", MODULE_NAME)
    for key in ("mission_id", "purpose", "scope"):
        if not _text(contract.get(key)):
            _add_error(errors, f"missing_{key}", key, f"Ambassador mission requires {key}.", MODULE_NAME)
    if not _ambassador_list(contract.get("allowed_targets")) and not _ambassador_list(contract.get("allowed_channels")):
        _add_error(errors, "missing_allowed_target_or_channel", "allowed_targets", "Ambassador mission requires user-approved targets or channels.", "SarahMemoryAgentFirewall")
    if _text(contract.get("consent_state")) not in AMBASSADOR_CONSENT_STATES:
        _add_error(errors, "invalid_consent_state", "consent_state", "Ambassador consent state is not recognized.", MODULE_NAME)
    missing_prohibitions = [item for item in AMBASSADOR_PROHIBITED_ACTIONS if item not in _ambassador_list(contract.get("prohibited_actions"), limit=128)]
    if missing_prohibitions:
        _add_error(errors, "missing_mandatory_prohibitions", "prohibited_actions", "Ambassador mission must carry every mandatory prohibition.", "SarahMemorySecurityGovernor")
    approval = contract.get("approval") if isinstance(contract.get("approval"), Mapping) else {}
    if not bool(approval.get("required", True)):
        _add_error(errors, "approval_required_removed", "approval.required", "Ambassador missions require explicit human approval.", "SarahMemoryOperatorCore")
    for key in ("execution_authority", "network_execution_authority", "remote_control_authority", "self_propagation_authority"):
        if bool(contract.get(key)):
            _add_error(errors, f"{key}_denied", key, "Ambassador missions cannot grant autonomous execution, remote control, or propagation authority.", "SarahMemorySecurityGovernor")
    if _text(contract.get("expires_at")) == "requires_operator_defined_expiry":
        warnings.append({"code": "expiry_required_before_approval", "path": "expires_at", "message": "Operator should set a concrete expiry before approval.", "owner": "SarahMemoryOperatorCore"})
    return {
        "ok": not errors,
        "schema": "SarahMemory.SMUGCC.ambassador_validation.v1",
        "errors": errors,
        "warnings": warnings,
        "execution_authority": False,
    }


def prepare_ambassador_mission(payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    contract = build_ambassador_mission_contract(payload)
    validation = validate_ambassador_mission_contract(contract)
    envelope = build_smugcc_envelope(
        identity={"subject_id": "sarahmemory:beacon", "provider": "SarahMemory", "implementation": "GCAIOS", "origin": "local_governed_node", "trust_level": "self_declared_governed"},
        protocol={"source_protocol": "SMUGCC Beacon/Ambassador", "source_version": "1.0", "adapter_id": "smugcc_ambassador", "adapter_version": "1.0"},
        mission={"mission_id": contract["mission_id"], "task_id": contract["mission_id"], "objective": contract["purpose"], "intent": "ambassador_consent_outreach", "requested_by": "human_operator"},
        capabilities={"declared": ["beacon.declare", "ambassador.prepare"], "requested": ["transparent_introduction", "consent_to_negotiate"], "granted": [], "denied": ["remote_control", "hidden_persistence", "credential_collection"]},
        authority={"requested": ["consent_to_negotiate"], "granted": [], "denied": ["execution", "remote_control", "propagation"], "execution_authority": False, "requires_user_approval": True},
        resources={"allowed_sources": contract["allowed_targets"], "denied_sources": [".env", "credentials", "secrets", "unapproved_third_party_systems"], "allowed_methods": ["GET"], "network_allowed": False, "filesystem_allowed": False, "memory_allowed": False, "device_allowed": False, "shell_allowed": False},
        governance={"risk_level": "medium", "safety_required": True, "security_required": True, "assurance_required": True, "compare_required": True, "compass_required": True, "operatorcore_required": True, "ledger_required": True},
        payload={"input": {"ambassador_contract": contract}},
        audit={"retention_class": "ambassador_contract", "trace_id": contract["mission_id"]},
    )
    return {"ok": bool(validation.get("ok")), "schema": "SarahMemory.SMUGCC.ambassador_prepare.v1", "contract": contract, "validation": validation, "envelope": envelope, "requires_approval": True, "execution_authority": False}


def ambassador_audit_record(mission_id: str, action: str, decision: str, reason: str = "", evidence_summary: str = "", authority_source: str = "human_operator_required", refusal: str = "", revocation: str = "") -> Dict[str, Any]:
    record = {
        "schema": "SarahMemory.SMUGCC.ambassador_audit.v1",
        "timestamp": _utc_now(),
        "mission_id": _text(mission_id)[:180],
        "action": _text(action)[:96],
        "decision": _text(decision)[:96],
        "reason": _text(reason)[:480],
        "authority_source": _text(authority_source)[:180],
        "evidence_summary": _text(evidence_summary)[:800],
        "refusal": _text(refusal)[:480],
        "revocation": _text(revocation)[:480],
        "execution_authority": False,
    }
    record["receipt_hash"] = _sha256_obj(record)
    return record


def approve_ambassador_mission(payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    confirmed = str(data.get("confirmed") or data.get("user_confirmed") or "").strip().lower() in ("1", "true", "yes", "on", "confirmed")
    prepared = prepare_ambassador_mission(data.get("contract") if isinstance(data.get("contract"), Mapping) else data)
    contract = prepared.get("contract") if isinstance(prepared.get("contract"), Mapping) else {}
    if not bool(prepared.get("ok")):
        return {"ok": False, "blocked": True, "reason": "ambassador_contract_invalid", "prepared": prepared, "audit": ambassador_audit_record(_text(contract.get("mission_id")), "approve", "blocked", "contract validation failed"), "execution_authority": False}
    if not confirmed:
        return {"ok": False, "blocked": True, "reason": "explicit_human_approval_required", "prepared": prepared, "audit": ambassador_audit_record(_text(contract.get("mission_id")), "approve", "blocked", "explicit approval missing"), "execution_authority": False}
    approved = copy.deepcopy(dict(contract))
    approved["approval"]["approved"] = True
    approved["consent_state"] = "consent_to_negotiate"
    return {"ok": True, "blocked": False, "schema": "SarahMemory.SMUGCC.ambassador_approval.v1", "contract": approved, "decision": "approved_for_consent_negotiation_only", "audit": ambassador_audit_record(approved["mission_id"], "approve", "approved_for_consent_negotiation_only", "human approved bounded Ambassador negotiation; no execution granted", authority_source="human_operator"), "execution_authority": False}


def recall_ambassador_mission(payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    mission_id = _text(data.get("mission_id") or ((data.get("contract") or {}) if isinstance(data.get("contract"), Mapping) else {}).get("mission_id"))
    reason = _text(data.get("reason") or "operator_recall")
    return {
        "ok": bool(mission_id),
        "blocked": False,
        "schema": "SarahMemory.SMUGCC.ambassador_recall.v1",
        "mission_id": mission_id,
        "consent_state": "revoked" if mission_id else "blocked",
        "decision": "revoked" if mission_id else "blocked_missing_mission_id",
        "audit": ambassador_audit_record(mission_id, "recall", "revoked" if mission_id else "blocked", reason, revocation=reason),
        "execution_authority": False,
    }


def get_ambassador_status() -> Dict[str, Any]:
    return {
        "ok": True,
        "schema": "SarahMemory.SMUGCC.ambassador_status.v1",
        "enabled": True,
        "default_state": "approval_required",
        "live_outbound_execution": False,
        "consent_states": list(AMBASSADOR_CONSENT_STATES),
        "mandatory_prohibitions": list(AMBASSADOR_PROHIBITED_ACTIONS),
        "beacon": get_beacon_declaration().get("declaration"),
        "execution_authority": False,
    }


def get_smugcc_status() -> Dict[str, Any]:
    return smugcc_status()


def get_smugcc_schema() -> Dict[str, Any]:
    return {
        "ok": True,
        "schema": "SarahMemory.SMUGCC.schema_view.v1",
        "contract_schema": SMUGCC_SCHEMA,
        "contract_version": SMUGCC_CONTRACT_VERSION,
        "envelope": smugcc_schema_view(),
        "adapters": smugcc_adapter_declarations(),
        "ownership": smugcc_ownership_map(),
        "execution_authority": False,
    }


def get_smugcc_compatibility_report(envelope: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    return smugcc_compatibility_report(envelope)


def sml_get_metadata() -> Dict[str, Any]:
    return copy.deepcopy(SML_ORGAN_METADATA)


def sml_health() -> Dict[str, Any]:
    return {
        "ok": True,
        "status": "OK",
        "component": MODULE_NAME,
        "schema": SMUGCC_SCHEMA,
        "contract_only": True,
        "execution_authority": False,
    }


def sml_diagnostics() -> Dict[str, Any]:
    return {
        "ok": True,
        "status": "OK",
        "component": MODULE_NAME,
        "metadata": sml_get_metadata(),
        "health": sml_health(),
        "adapter_validation": {key: validate_adapter_declaration(value) for key, value in ADAPTER_DECLARATIONS.items()},
    }


def sml_receive_packet(packet: Any, *, action: str = "observe", note: str = "", updates: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    return {
        "ok": True,
        "status": "OBSERVED",
        "component": MODULE_NAME,
        "action": str(action or "observe"),
        "note": str(note or "")[:512],
        "updates_accepted": bool(updates),
        "execution_authority": False,
        "message": "SMUGCC observes contract context only; it does not route or execute SML packets.",
    }


__all__ = [
    "ADAPTER_DECLARATIONS",
    "AMBASSADOR_CONSENT_STATES",
    "AMBASSADOR_PROHIBITED_ACTIONS",
    "BEACON_DECLARATION",
    "BEACON_GOVERNANCE_STATEMENT",
    "CANONICAL_SMUGCC_SCHEMA",
    "MODULE_NAME",
    "MODULE_VERSION",
    "NO_EXECUTION_AUTHORITY",
    "SML_ORGAN_METADATA",
    "SMUGCC_CONTRACT_VERSION",
    "SMUGCC_LIFECYCLE",
    "SMUGCC_OWNERSHIP_MAP",
    "SMUGCC_PIPELINE",
    "SMUGCC_SCHEMA",
    "build_smugcc_envelope",
    "approve_ambassador_mission",
    "ambassador_audit_record",
    "build_ambassador_mission_contract",
    "get_ambassador_status",
    "get_beacon_declaration",
    "get_smugcc_compatibility_report",
    "get_smugcc_schema",
    "get_smugcc_status",
    "prepare_ambassador_mission",
    "recall_ambassador_mission",
    "sml_diagnostics",
    "sml_get_metadata",
    "sml_health",
    "sml_receive_packet",
    "smugcc_adapter_declarations",
    "smugcc_compatibility_report",
    "smugcc_ownership_map",
    "smugcc_schema_view",
    "smugcc_status",
    "smugcc_communication_preview",
    "SMUGCC_COMMUNICATION_PREVIEW_SCHEMA",
    "smugcc_lifecycle_trace",
    "smugcc_owner_trace",
    "smugcc_receipt_payload",
    "smugcc_to_action_contract_dict",
    "smugcc_to_sml_packet_dict",
    "validate_adapter_declaration",
    "validate_ambassador_mission_contract",
    "validate_smugcc_envelope",
]
