#!/usr/bin/env python3
"""--==The SarahMemory Project==--
File: SarahNetMCP_Diagnostics.py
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

Unified SarahNet / MCP broker diagnostics test suite.

Combines prior standalone tests:
- Test1: Ping + rendezvous announce + lookup
- Test2: Message send/poll/ack
- Test3: Message + optional file send/poll/ack + signal send/poll/ack
- Test4: "Telecom-like" messaging + WebRTC-style signaling envelopes (offer/answer/ICE/hangup)

IMPORTANT:
- This is signaling + store-and-forward only.
- Real duplex voice/video should be done P2P (e.g., WebRTC). The broker relays signaling envelopes privately.

Usage:
python SarahNetMCP_Diagnostics.py --base https://api.sarahmemory.com --a BrianLaptopNode01 --b BeachLaptopNode02 --send-file .\test.png
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "D"
# ROLE = "diagnostic_tool"
# CATEGORY = "network_diagnostics"
# USER_FACING = False
# UI_EXPOSURE = "internal_tool"
# DEPLOYMENT_TARGET = "standalone_tool"
# API_DOMAIN = "sarahnet"
# HARDWARE_DOMAIN = "network"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "sarahnet_mcp_diagnostics"
# FAMILY = "diagnostics"
# GOVERNANCE_LEVEL = "bounded"
# AUTONOMOUS_SAFE = True
# FRONTEND_CANDIDATE = False
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-11-01"
# VALIDATION_TIME = "10:11:54"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Standalone SarahNet/MCP broker diagnostics suite for ping, rendezvous, message, file, and signaling round-trip tests."
# --- SARAHMETA END ---

import argparse
import base64
import hashlib
import json
import os
import socket
import sys
import time
from urllib.parse import urljoin

import requests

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



def _ms(t0: float) -> float:
    return (time.time() - t0) * 1000.0


def _req(session: requests.Session, method: str, base: str, path: str, timeout: float = 15.0, **kw):
    from urllib.parse import urlparse
    from ipaddress import ip_address
    endpoint = urlparse(base)
    host = (endpoint.hostname or '').lower()
    try:
        local = ip_address(host).is_loopback
    except ValueError:
        local = host == 'localhost'
    if endpoint.scheme not in ('http','https') or not local:
        raise PermissionError('Network diagnostics require a verified remote-session grant; local loopback only')
    if method.upper() != 'GET':
        raise PermissionError('Diagnostic mutation requires governed network authorization')
    url = urljoin(base.rstrip("/") + "/", path.lstrip("/"))
    t0 = time.time()
    r = session.request(method, url, timeout=timeout, **kw)
    dt = _ms(t0)
    return r, dt


def _banner(base: str, a: str, b: str, send_file: str | None):
    print("\n" + "=" * 60)
    print(" SarahNet MCP Diagnostics (Unified Test1-4)")
    print("=" * 60)
    print(f"Base     : {base}")
    print(f"From node: {a}")
    print(f"To node  : {b}")
    if send_file:
        print(f"Send file: {send_file}")
    print("-" * 60)


def _announce(s: requests.Session, base: str, node_id: str, meta: dict, timeout: float):
    r, dt = _req(s, "POST", base, "/api/net/rendezvous/announce", timeout=timeout, json={"node_id": node_id, "meta": meta})
    print(f"ANNOUNCE node={node_id:<22} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()


def _ping(s: requests.Session, base: str, timeout: float):
    r, dt = _req(s, "GET", base, "/api/net/ping", timeout=timeout)
    print(f"PING                       => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()


def _lookup(s: requests.Session, base: str, node_id: str, timeout: float):
    r, dt = _req(s, "GET", base, "/api/net/rendezvous/lookup", timeout=timeout, params={"node_id": node_id})
    print(f"LOOKUP node={node_id:<20}  => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()
    return r.json()


def _send_message(s: requests.Session, base: str, from_node: str, to_node: str, payload: dict, timeout: float):
    r, dt = _req(s, "POST", base, "/api/net/message/send", timeout=timeout, json={
        "from_node": from_node,
        "to_node": to_node,
        "message": payload,
    })
    print(f"SEND  MSG to={to_node:<22} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()
    j = r.json()
    return j.get("id")


def _poll_messages(s: requests.Session, base: str, node_id: str, limit: int, timeout: float):
    r, dt = _req(s, "GET", base, "/api/net/message/poll", timeout=timeout, params={"node_id": node_id, "limit": limit})
    print(f"POLL  MSG node={node_id:<20} => {r.status_code} ({dt:.1f}ms)")
    r.raise_for_status()
    j = r.json()
    msgs = j.get("messages") or []
    print(f"    received_count={len(msgs)}")
    return msgs


def _ack_message(s: requests.Session, base: str, node_id: str, msg_id: str, timeout: float):
    r, dt = _req(s, "POST", base, "/api/net/message/ack", timeout=timeout, json={"to_node": node_id, "id": msg_id})
    print(f"ACK  MSG node={node_id:<20} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()


def _sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _send_file_small(s: requests.Session, base: str, from_node: str, to_node: str, file_path: str, timeout: float):
    if os.path.getsize(file_path) > 1024 * 1024:
        raise ValueError('Diagnostic file exceeds 1 MiB bound')
    with open(file_path, 'rb') as inp:
        data = inp.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError('Diagnostic file exceeds 1 MiB bound')
    b64 = base64.b64encode(data).decode("utf-8")
    payload = {
        "filename": os.path.basename(file_path),
        "content_b64": b64,
        "size_bytes": len(data),
        "sha256": _sha256_hex(data),
        "ts": time.time(),
    }
    r, dt = _req(s, "POST", base, "/api/net/file/send", timeout=timeout, json={
        "from_node": from_node,
        "to_node": to_node,
        "file": payload,
    })
    print(f"SEND  FILE to={to_node:<21} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()
    j = r.json()
    return j.get("id")


def _poll_files(s: requests.Session, base: str, node_id: str, limit: int, timeout: float):
    r, dt = _req(s, "GET", base, "/api/net/file/poll", timeout=timeout, params={"node_id": node_id, "limit": limit})
    print(f"POLL  FILE node={node_id:<19} => {r.status_code} ({dt:.1f}ms)")
    r.raise_for_status()
    j = r.json()
    files = j.get("files") or []
    print(f"    files_count={len(files)}")
    return files


def _ack_file(s: requests.Session, base: str, node_id: str, file_id: str, timeout: float):
    r, dt = _req(s, "POST", base, "/api/net/file/ack", timeout=timeout, json={"to_node": node_id, "id": file_id})
    print(f"ACK  FILE node={node_id:<19} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()


def _send_signal(s: requests.Session, base: str, from_node: str, to_node: str, sig_type: str, payload: dict, timeout: float):
    r, dt = _req(s, "POST", base, "/api/net/signal/send", timeout=timeout, json={
        "from_node": from_node,
        "to_node": to_node,
        "type": sig_type,
        "payload": payload,
    })
    print(f"SEND  SIG type={sig_type:<12} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()
    j = r.json()
    return j.get("id")


def _poll_signals(s: requests.Session, base: str, node_id: str, limit: int, timeout: float):
    r, dt = _req(s, "GET", base, "/api/net/signal/poll", timeout=timeout, params={"node_id": node_id, "limit": limit})
    print(f"POLL  SIG node={node_id:<19} => {r.status_code} ({dt:.1f}ms)")
    r.raise_for_status()
    j = r.json()
    sigs = j.get("signals") or []
    print(f"    signals_count={len(sigs)}")
    return sigs


def _ack_signal(s: requests.Session, base: str, node_id: str, sig_id: str, timeout: float):
    r, dt = _req(s, "POST", base, "/api/net/signal/ack", timeout=timeout, json={"to_node": node_id, "id": sig_id})
    print(f"ACK  SIG node={node_id:<19} => {r.status_code} ({dt:.1f}ms) {r.text}")
    r.raise_for_status()


_MCP_LAST_DIAGNOSTICS = None


def get_mcp_diagnostics_snapshot():
    """Last completed explicit MCP suite in this process; no network calls."""
    return dict(_MCP_LAST_DIAGNOSTICS) if _MCP_LAST_DIAGNOSTICS is not None else None


def run_all(base: str, a: str, b: str, send_file: str | None = None, timeout: float = 15.0, api_key: str | None = None) -> dict:
    """
    Programmatic entry point (used by SarahMemoryDiagnostics menu).
    Returns a dict report with ok + per-step results.
    """
    global _MCP_LAST_DIAGNOSTICS
    started = time.monotonic()
    report = {"ok": True, "steps": [], "errors": []}
    base = base.rstrip("/")

    s = requests.Session()
    s.headers.update({
        "User-Agent": "SarahNetMCP_Diagnostics/9.0.0",
        "Accept": "application/json",
    })
    if api_key:
        s.headers["X-API-Key"] = api_key

    meta = {
        "host": socket.gethostname(),
        "platform": sys.platform,
        "ts": time.time(),
        "client": "SarahNetMCP_Diagnostics",
        "version": "9.0.0",
    }

    try:
        _banner(base, a, b, send_file)

        # Test1: ping + announce both + lookup
        _ping(s, base, timeout); report["steps"].append("ping_ok")
        _announce(s, base, a, meta, timeout); report["steps"].append("announce_a_ok")
        _announce(s, base, b, meta, timeout); report["steps"].append("announce_b_ok")
        _lookup(s, base, a, timeout); report["steps"].append("lookup_a_ok")
        _lookup(s, base, b, timeout); report["steps"].append("lookup_b_ok")

        # Test2: message A->B roundtrip
        msg_id = _send_message(s, base, a, b, {"text": f"Hello from {a} @ {time.time()}", "kind": "im"}, timeout)
        report["steps"].append("message_send_ok")
        msgs_b = _poll_messages(s, base, b, limit=10, timeout=timeout); report["steps"].append("message_poll_b_ok")
        if msg_id:
            _ack_message(s, base, b, msg_id, timeout); report["steps"].append("message_ack_b_ok")

        # Test3: optional file + signal
        file_id = None
        if send_file:
            file_id = _send_file_small(s, base, a, b, send_file, timeout); report["steps"].append("file_send_ok")
            _poll_files(s, base, b, limit=10, timeout=timeout); report["steps"].append("file_poll_b_ok")
            if file_id:
                _ack_file(s, base, b, file_id, timeout); report["steps"].append("file_ack_b_ok")

        sig_id = _send_signal(s, base, a, b, "poke", {"ts": time.time(), "note": "diagnostics_signal"}, timeout)
        report["steps"].append("signal_send_ok")
        _poll_signals(s, base, b, limit=10, timeout=timeout); report["steps"].append("signal_poll_b_ok")
        if sig_id:
            _ack_signal(s, base, b, sig_id, timeout); report["steps"].append("signal_ack_b_ok")

        # Test4: telecom-like signaling envelopes
        call_id = f"call_{hashlib.sha1(f'{a}->{b}:{time.time()}'.encode()).hexdigest()[:12]}"
        offer_id = _send_signal(s, base, a, b, "webrtc_offer", {"call_id": call_id, "sdp": "v=0 (stub)", "ts": time.time()}, timeout)
        report["steps"].append("webrtc_offer_sent")
        sigs_b = _poll_signals(s, base, b, limit=10, timeout=timeout); report["steps"].append("webrtc_offer_polled")
        if offer_id:
            _ack_signal(s, base, b, offer_id, timeout); report["steps"].append("webrtc_offer_acked")

        answer_id = _send_signal(s, base, b, a, "webrtc_answer", {"call_id": call_id, "sdp": "v=0 (stub)", "ts": time.time()}, timeout)
        report["steps"].append("webrtc_answer_sent")
        sigs_a = _poll_signals(s, base, a, limit=10, timeout=timeout); report["steps"].append("webrtc_answer_polled")
        if answer_id:
            _ack_signal(s, base, a, answer_id, timeout); report["steps"].append("webrtc_answer_acked")

        ice_a = _send_signal(s, base, a, b, "webrtc_ice", {"call_id": call_id, "candidate": "candidate:1 (stub)", "ts": time.time()}, timeout)
        report["steps"].append("webrtc_ice_a_sent")
        _poll_signals(s, base, b, limit=10, timeout=timeout); report["steps"].append("webrtc_ice_a_polled")
        if ice_a:
            _ack_signal(s, base, b, ice_a, timeout); report["steps"].append("webrtc_ice_a_acked")

        ice_b = _send_signal(s, base, b, a, "webrtc_ice", {"call_id": call_id, "candidate": "candidate:2 (stub)", "ts": time.time()}, timeout)
        report["steps"].append("webrtc_ice_b_sent")
        _poll_signals(s, base, a, limit=10, timeout=timeout); report["steps"].append("webrtc_ice_b_polled")
        if ice_b:
            _ack_signal(s, base, a, ice_b, timeout); report["steps"].append("webrtc_ice_b_acked")

        hang_id = _send_signal(s, base, a, b, "webrtc_hangup", {"call_id": call_id, "ts": time.time()}, timeout)
        report["steps"].append("webrtc_hangup_sent")
        _poll_signals(s, base, b, limit=10, timeout=timeout); report["steps"].append("webrtc_hangup_polled")
        if hang_id:
            _ack_signal(s, base, b, hang_id, timeout); report["steps"].append("webrtc_hangup_acked")

        print("\n✅ Unified SarahNet diagnostics complete.")
        return report

    except Exception as e:
        report["ok"] = False
        report["errors"].append(str(e))
        print("\n❌ Unified SarahNet diagnostics FAILED:", e)
        return report
    finally:
        _MCP_LAST_DIAGNOSTICS = {"ok": report.get("ok") is True,
                                 "steps": len(report.get("steps", [])),
                                 "errors": len(report.get("errors", [])),
                                 "elapsedMs": round((time.monotonic() - started) * 1000, 2),
                                 "completedAt": time.time()}



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://api.sarahmemory.com", help="Broker base URL")
    ap.add_argument("--a", required=True, help="User A node_id (caller)")
    ap.add_argument("--b", required=True, help="User B node_id (callee)")
    ap.add_argument("--send-file", default=None, help="Optional file path to send as small broker payload")
    ap.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout seconds")
    ap.add_argument("--api-key", default=None, help="Optional X-API-Key header")
    args = ap.parse_args()

    run_all(
        base=args.base,
        a=args.a.strip(),
        b=args.b.strip(),
        send_file=args.send_file,
        timeout=float(args.timeout),
        api_key=args.api_key.strip() if args.api_key else None,
    )


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# V10/V9F SarahNet hard-evidence witness packet
# ---------------------------------------------------------------------------
def build_sarahnet_hard_evidence_packet(base: str = "", node_id: str = "", requested_fact: str = "", timeout: float = 8.0) -> dict:
    """Read-only SarahNet/MCP hard-evidence packet for Supreme Appeals."""
    base = (base or os.environ.get("SARAHNET_BASE") or "https://api.sarahmemory.com").strip()
    node_id = (node_id or "").strip()
    out = {
        "packet_type": "SarahNetMCPHardEvidencePacket", "version": "V10_V9F",
        "evidence_domain": "sarahnet_remote_node", "requested_fact": requested_fact or "network_status",
        "base": base, "node_id": node_id, "read_only": True, "action_taken": False,
        "direct_evidence": [], "indirect_evidence": [], "related_evidence": [], "errors": [], "confidence": "NONE",
    }
    try:
        s = requests.Session()
        r, dt = _req(s, "GET", base, "/api/net/ping", timeout=timeout)
        ok = 200 <= int(r.status_code) < 300
        out["direct_evidence"].append({"source": "SarahNetMCP.ping", "ok": ok, "status_code": r.status_code, "latency_ms": round(dt, 2)})
        if node_id:
            r2, dt2 = _req(s, "GET", base, "/api/net/rendezvous/lookup", timeout=timeout, params={"node_id": node_id})
            ok2 = 200 <= int(r2.status_code) < 300
            try: payload = r2.json()
            except Exception: payload = {"text": r2.text[:500]}
            out["direct_evidence"].append({"source": "SarahNetMCP.rendezvous.lookup", "ok": ok2, "status_code": r2.status_code, "latency_ms": round(dt2, 2), "payload": payload})
        out["confidence"] = "HIGH" if all(bool(x.get("ok")) for x in out["direct_evidence"]) and out["direct_evidence"] else "LOW"
    except Exception as exc:
        out["errors"].append(f"{type(exc).__name__}:{exc}")
    return out

# ====================================================================
# END OF SarahNetMCP_Diagnostics.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahNetMCP_Diagnostics',
    "version": "v9.0.0-alpha-sml-0.2",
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
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahNetMCP_Diagnostics.py'},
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
        "notes": ["SML registration confirmed; runtime measurements not performed"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahNetMCP_Diagnostics',
        "last_run": get_mcp_diagnostics_snapshot(),
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahNetMCP_Diagnostics', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

