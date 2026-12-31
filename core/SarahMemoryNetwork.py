"""--==The SarahMemory Project==--
File: SarahMemoryNetwork.py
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
==============================================================================================================================================================
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "network_core"
# CATEGORY = "mesh_transport"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = "sarahnet"
# HARDWARE_DOMAIN = "network"
# INTERNAL_ONLY = True
# CAPABILITY_NAME = "network"
# FAMILY = "core_network"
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
# NOTES = "SarahNet transport core implementing protocol framing, encryption, IDS/rate limiting, peer messaging, TCP/UDP handling, and network-node runtime."
# --- SARAHMETA END ---

import sys
import os
import logging



import socket, threading, time, queue, struct, json, zlib, uuid, hashlib
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple, Dict, Callable, Any
import SarahMemoryGlobals as config
from SarahMemoryEncryption import SarahNetCrypto  # uses class embedded in SarahMemoryEncryption.py
from SarahMemorySMAPI import sm_api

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
# Energetics bridge: network/device power-state preflight
# ---------------------------------------------------------------------------
def _energetics_network_preflight(action_type: str, requested_power_mode: str = "ACTIVE", *, device_type: str = "network", context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return Energetics verdict for network work. Advisory; no direct power mutation.

    Industrial safety rule: network scans, heartbeats, sync bursts, tunnels, and device-power
    modes are treated as hazardous-energy-sensitive because they may wake radios/adapters,
    increase load, create write traffic, or interfere with an embodied task. This bridge
    checks SarahMemoryGlobals before trusting Energetics and fails closed for network power work.
    """
    ctx = dict(context or {}) if isinstance(context, dict) else {}
    ctx.update({"action_type": action_type, "requested_power_mode": requested_power_mode, "device_type": device_type, "source": "SarahMemoryNetwork"})
    try:
        blocker_fn = getattr(config, "sm_hazardous_energy_blocks_action", None)
        status_fn = getattr(config, "sm_hazardous_energy_status", None)
        if callable(blocker_fn) and blocker_fn("network_device_power", ctx):
            status = status_fn(ctx) if callable(status_fn) else {}
            return {
                "ok": False,
                "decision": "DEFER",
                "reason": "Hazardous-energy constitution blocks network/device power escalation until Energetics preflight clears.",
                "allowed_power_mode": "LOW_POWER",
                "requested_power_mode": requested_power_mode,
                "constitution": status,
                "source": "SarahMemoryNetwork._energetics_network_preflight",
            }
    except Exception as exc:
        return {
            "ok": False,
            "decision": "DEFER",
            "reason": f"Network hazardous-energy constitution check failed closed: {exc}",
            "allowed_power_mode": "LOW_POWER",
            "requested_power_mode": requested_power_mode,
            "source": "SarahMemoryNetwork._energetics_network_preflight",
        }
    try:
        import SarahMemoryEnergetics as _Energetics  # type: ignore
        fn = getattr(_Energetics, "preflight_network_action", None)
        if callable(fn):
            return fn(action_type=action_type, requested_power_mode=requested_power_mode, device_type=device_type, **ctx)
    except Exception as exc:
        return {
            "ok": False,
            "decision": "DEFER",
            "reason": f"Energetics network bridge failed closed: {exc}",
            "allowed_power_mode": "LOW_POWER",
            "requested_power_mode": requested_power_mode,
        }
    return {"ok": False, "decision": "DEFER", "reason": "Energetics bridge unavailable; network/device power action fails closed.", "allowed_power_mode": "LOW_POWER", "requested_power_mode": requested_power_mode}


def _network_power_allowed(action_type: str, requested_power_mode: str = "ACTIVE", *, device_type: str = "network", context: Optional[Dict[str, Any]] = None) -> Tuple[bool, Dict[str, Any]]:
    verdict = _energetics_network_preflight(action_type, requested_power_mode, device_type=device_type, context=context)
    decision = str(verdict.get("decision") or "DEFER").strip().upper()
    allowed = (verdict.get("ok") is True and decision in {"ALLOW", "APPROVED"})
    return allowed, verdict


def network_power_preflight(action_type: str = "network_action", requested_power_mode: str = "ACTIVE", device_type: str = "network", context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _energetics_network_preflight(action_type, requested_power_mode, device_type=device_type, context=context or {})


def recommend_network_device_mode(device_type: str = "network", requested_power_mode: str = "ACTIVE", context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # Device power recommendation is itself governed. This function may suggest LOW_POWER/READY
    # only after the constitution and Energetics agree; otherwise it returns a non-authoritative defer verdict.
    verdict = network_power_preflight("device_power_state", requested_power_mode, device_type, context)
    if str(verdict.get("decision") or "ALLOW").upper() in {"DENY", "DEFER"}:
        return verdict
    try:
        import SarahMemoryEnergetics as _Energetics  # type: ignore
        fn = getattr(_Energetics, "recommend_device_power_mode", None)
        if callable(fn):
            return fn(device_type=device_type, requested_power_mode=requested_power_mode, context=context or {})
    except Exception as exc:
        return {"ok": False, "decision": "DEFER", "allowed_power_mode": "LOW_POWER", "reason": f"Network device recommendation failed closed: {exc}"}
    return verdict


# ========================= Protocol =========================
@dataclass
class DeliveryContract:
    """Bounded delivery evidence.  This contract never grants remote authority."""

    message_id: str
    sender: str
    recipient: str
    schema: str
    message_type: str
    timestamp: float
    ttl_seconds: float
    deadline_timestamp: float
    payload_hash: str
    ack_required: bool = True
    retry_limit: int = 2
    retry_count: int = 0
    sequence: int = 0
    authority_context: Dict[str, Any] = field(default_factory=dict)
    execution_authority: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NetworkProtocol:
    MAGIC   = b"SMNP"    # SarahMemory Net Protocol
    VERSION = 1

    # Flags
    F_COMPRESSED = 1 << 0
    F_URGENT     = 1 << 1
    F_ACK        = 1 << 2

    # Types (extensible)
    T_HELLO   = 1
    T_DATA    = 2
    T_ACK     = 3
    T_PING    = 4
    T_ALERT   = 5
    T_GOODBYE = 6

    _HDR = struct.Struct("!4sBBBHI16s")  # MAGIC(4) | ver(1) | flags(1) | type(1) | meta_len(2) | payload_len(4) | msg_id(16)

    @staticmethod
    def new_id() -> bytes:
        return uuid.uuid4().bytes

    @staticmethod
    def pack_message(mtype: int,
                     payload: bytes,
                     meta: Dict[str, Any] = None,
                     flags: int = 0,
                     compress_if_over: int = 400,
                     msg_id: Optional[bytes] = None) -> bytes:
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("payload must be bytes")
        payload = bytes(payload)
        if len(payload) > 8_388_608:
            raise ValueError("payload exceeds 8 MB protocol limit")
        meta = dict(meta or {})
        msg_id = bytes(msg_id or NetworkProtocol.new_id())
        if len(msg_id) != 16:
            raise ValueError("msg_id must be exactly 16 bytes")
        meta.setdefault("ts", str(int(time.time())))
        meta.setdefault("schema", "v1")
        meta.setdefault("mid", msg_id.hex())
        meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        if len(meta_b) > 65_535:
            raise ValueError("metadata exceeds protocol limit")

        if compress_if_over and len(payload) >= compress_if_over:
            payload = zlib.compress(payload, level=6)
            flags |= NetworkProtocol.F_COMPRESSED

        header = NetworkProtocol._HDR.pack(NetworkProtocol.MAGIC, NetworkProtocol.VERSION, flags, mtype,
                                           len(meta_b), len(payload), msg_id)
        return header + meta_b + payload

    @staticmethod
    def unpack_message(blob: bytes) -> Tuple[int, Dict[str, Any], bytes, int, bytes]:
        if not isinstance(blob, (bytes, bytearray)) or len(blob) < NetworkProtocol._HDR.size:
            raise ValueError("Truncated protocol frame")
        (magic, ver, flags, mtype, meta_len, payload_len, msg_id) = NetworkProtocol._HDR.unpack(
            blob[:NetworkProtocol._HDR.size]
        )
        if magic != NetworkProtocol.MAGIC or ver != NetworkProtocol.VERSION:
            raise ValueError("Bad protocol header")
        expected_size = NetworkProtocol._HDR.size + int(meta_len) + int(payload_len)
        if expected_size != len(blob) or payload_len > 8_388_608:
            raise ValueError("Invalid protocol frame lengths")
        off = NetworkProtocol._HDR.size
        meta = json.loads(blob[off:off+meta_len].decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Protocol metadata must be an object")
        off += meta_len
        payload = blob[off:off+payload_len]
        if flags & NetworkProtocol.F_COMPRESSED:
            decompressor = zlib.decompressobj()
            expanded = decompressor.decompress(payload, 8_388_609)
            if len(expanded) > 8_388_608 or decompressor.unconsumed_tail:
                raise ValueError("Decompressed payload exceeds 8 MB protocol limit")
            if not decompressor.eof or decompressor.unused_data:
                raise ValueError("Invalid compressed payload stream")
            expanded += decompressor.flush()
            if len(expanded) > 8_388_608:
                raise ValueError("Decompressed payload exceeds 8 MB protocol limit")
            payload = expanded
        return mtype, meta, payload, flags, msg_id

# ========================= IDS =========================
class NetworkIDS:
    from collections import defaultdict, deque

    class RateLimiter:
        def __init__(self, rps: float = 20.0, burst: int = 40):
            from collections import defaultdict
            import time as _t
            self.capacity = float(burst)
            self.refill   = float(rps)
            self.tokens: Dict[str, float] = defaultdict(lambda: self.capacity)
            self.ts: Dict[str, float]     = defaultdict(_t.time)
            self.lock = threading.Lock()

        def allow(self, key: str, now: float = None) -> bool:
            import time as _t
            now = now or _t.time()
            with self.lock:
                last = self.ts[key]
                self.tokens[key] = min(self.capacity, self.tokens[key] + (now - last) * self.refill)
                self.ts[key] = now
                if self.tokens[key] >= 1.0:
                    self.tokens[key] -= 1.0
                    return True
                return False

    class TinyAnomaly:
        def __init__(self, alpha: float = 0.2):
            from collections import defaultdict, deque
            self.alpha = alpha
            self.means: Dict[str, float] = defaultdict(float)
            self.vars:  Dict[str, float] = defaultdict(lambda: 1.0)
            self.last_ts: Dict[str, float] = {}
            self.flags = deque(maxlen=1024)  # (ts, peer, reason)

        def update(self, peer: str, msg_size: int, now: float = None) -> Optional[str]:
            import time as _t, math
            now = now or _t.time()
            mu, var = self.means[peer], self.vars[peer]
            if mu == 0.0:
                mu, var = float(msg_size), max(1.0, (msg_size**2)/4)
            else:
                mu = self.alpha*msg_size + (1-self.alpha)*mu
                var = self.alpha*((msg_size - mu)**2) + (1-self.alpha)*var

            itv_reason = None
            if peer in self.last_ts:
                itv = now - self.last_ts[peer]
                if itv < 0.005:
                    itv_reason = "burst-interval"
                elif itv > 30 and msg_size > 8*mu:
                    itv_reason = "idle-then-large"

            self.means[peer], self.vars[peer] = mu, max(var, 1.0)
            self.last_ts[peer] = now

            z = abs((msg_size - mu)/max(1e-6, (var**0.5)))
            if z > 6.0:
                reason = "size-z>6"
            elif itv_reason:
                reason = itv_reason
            else:
                return None
            self.flags.append((now, peer, reason))
            return reason

    def __init__(self, rps=20.0, burst=40):
        from collections import deque
        self.limiter = NetworkIDS.RateLimiter(rps, burst)
        self.detector = NetworkIDS.TinyAnomaly()
        self.audit_log = deque(maxlen=5000)
        self.callbacks: Dict[str, Callable[[str, str], None]] = {}

    def on(self, event: str, fn: Callable[[str, str], None]):
        self.callbacks[event] = fn

    def check(self, peer: str, msg_size: int) -> bool:
        ok = self.limiter.allow(peer)
        if not ok:
            self._emit("rate_limit", peer, f"rate limit exceeded: {msg_size}")
            return False
        reason = self.detector.update(peer, msg_size)
        if reason:
            self._emit("anomaly", peer, reason)
        return True

    def _emit(self, event: str, peer: str, info: str):
        from time import strftime
        line = f"{strftime('%Y-%m-%d %H:%M:%S')} [{event}] {peer} :: {info}"
        self.audit_log.append(line)
        if event in self.callbacks:
            try: self.callbacks[event](peer, info)
            except Exception: pass

# ========================= Transport (TCP/UDP Node) =========================
class NetworkNode:
    """
    Threaded, low-dependency comms node.
    - send() enqueues; background sender batches, encrypts, signs.
    - receiver validates AEAD/HMAC, and hands messages to on_message().
    - adaptive timeouts: grows to MAX on repeated timeouts, shrinks on success.
    """
    _DEFAULT_TIMEOUT   = 4.0
    _MAX_TIMEOUT       = 30.0
    _BATCH_BYTES_SOFT  = 32_768
    _BATCH_LATENCY_MS  = 60
    _UDP_CHUNK         = 1200
    # Shared transport KDF context. The previous implementation mixed the *local*
    # node id into the key, causing two valid peers with the same configured
    # SarahNet secret to derive different keys and fail AEAD verification. Peer
    # identity/authority remains a control-plane concern; SMNP transport derives
    # one interoperable network key from the configured shared secret.
    _TRANSPORT_KDF_INFO = b"sarah-net-smnp-v1"

    def __init__(self,
                 node_id: str,
                 shared_secret: bytes,
                 bind: Tuple[str,int],
                 prefer_tcp: bool = True,
                 allow_udp: bool  = True):
        self.node_id = node_id
        self.shared_key = SarahNetCrypto.hkdf_256(shared_secret, info=self._TRANSPORT_KDF_INFO)
        self.bind_addr = bind
        self.prefer_tcp = prefer_tcp
        self.allow_udp  = allow_udp

        self._txq: "queue.Queue[bytes]" = queue.Queue(maxsize=4096)
        self._stop   = threading.Event()
        self._timeout = self._DEFAULT_TIMEOUT
        self._peers: Dict[str, Tuple[str,int]] = {}  # peer_id -> (host,port)
        self._seen_message_ids = set()
        self._seen_message_order = deque(maxlen=4096)
        self._seen_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()

        self.ids = NetworkIDS(rps=float(config.SARAHNET_RPS), burst=float(config.SARAHNET_BURST))
        self.ids.on("anomaly",     lambda p,i: self._log(f"[IDS] anomaly {p} :: {i}"))
        self.ids.on("rate_limit",  lambda p,i: self._log(f"[IDS] ratelimit {p} :: {i}"))

        # sockets
        self.tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tcp_sock.settimeout(0.5)
        self.tcp_sock.bind(bind)
        self.bind_addr = self.tcp_sock.getsockname()
        try:
            self.tcp_sock.listen(8)
        except Exception:
            pass

        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.udp_sock.settimeout(0.2)
        try:
            self.udp_sock.bind(self.bind_addr)
        except Exception:
            pass

        # threads
        self._threads = [
            threading.Thread(target=self._accept_loop, name="SMN-TCP-Accept", daemon=True),
            threading.Thread(target=self._udp_rx_loop, name="SMN-UDP-Rx", daemon=True),
            threading.Thread(target=self._tx_loop, name="SMN-Tx", daemon=True),
        ]
        # Initialize callbacks before receiver threads can dispatch.
        self.on_message: Callable[[str, dict, bytes], None] = getattr(self, "on_message", lambda p, m, b: None)
        self.on_log:     Callable[[str], None] = print
        for t in self._threads: t.start()

    def _log(self, s: str):
        try: self.on_log(s)
        except Exception: pass

    def _is_duplicate_message(self, msg_id: bytes) -> bool:
        """Bound duplicate suppression while still allowing ACK retransmission."""
        key = bytes(msg_id).hex()
        with self._seen_lock:
            if key in self._seen_message_ids:
                return True
            if len(self._seen_message_order) >= self._seen_message_order.maxlen:
                oldest = self._seen_message_order.popleft()
                self._seen_message_ids.discard(oldest)
            self._seen_message_order.append(key)
            self._seen_message_ids.add(key)
            return False

    def _validate_delivery(self, meta: dict, payload: bytes, mid: bytes) -> bool:
        contract = meta.get("delivery_contract")
        if contract is None:
            return True  # legacy non-reliable frame
        if not isinstance(contract, dict):
            return False
        try:
            import math
            created = float(contract.get("timestamp"))
            ttl = float(contract.get("ttl_seconds"))
            deadline = float(contract.get("deadline_timestamp"))
            now = time.time()
            return (all(math.isfinite(v) for v in (created, ttl, deadline))
                    and 0 < ttl <= 86400 and created <= now + 30
                    and now <= min(created + ttl, deadline)
                    and contract.get("message_id") == mid.hex()
                    and contract.get("recipient") == self.node_id
                    and contract.get("payload_hash") == hashlib.sha256(payload).hexdigest())
        except (TypeError, ValueError, OverflowError):
            return False

    # ---- public API ----
    def add_peer(self, peer_id: str, addr: Tuple[str,int]):
        self._peers[peer_id] = addr
        self._log(f"[peers] {peer_id} -> {addr}")

    def stop(self):
        self._stop.set()
        try: self.tcp_sock.close()
        except Exception: pass
        try: self.udp_sock.close()
        except Exception: pass

    def send(self, peer_id: str, payload: bytes, meta: dict = None, flags: int = 0):
        ctx = {"peer_id": peer_id, "payload_bytes": len(payload or b""), "urgent": bool(flags & NetworkProtocol.F_URGENT)}
        allowed, verdict = _network_power_allowed("send", "ACTIVE" if not ctx["urgent"] else "FULL_POWER", context=ctx)
        if not allowed:
            self._log(f"[energetics] network send deferred/denied: {verdict.get('reason') or verdict.get('decision')}")
            return False
        meta = dict(meta or {})
        meta.setdefault("energetics_power_mode", verdict.get("allowed_power_mode", "ACTIVE"))
        blob = NetworkProtocol.pack_message(NetworkProtocol.T_DATA, payload, meta, flags)
        if self._stop.is_set() or peer_id not in self._peers:
            return False
        try:
            self._txq.put_nowait((peer_id, blob))
        except queue.Full:
            self._log("[network] transmit queue full; retry later")
            return False
        return True

    def send_reliable(
        self,
        peer_id: str,
        payload: bytes,
        meta: Optional[Dict[str, Any]] = None,
        *,
        retry_limit: int = 2,
        deadline_seconds: float = 5.0,
        ttl_seconds: float = 30.0,
        authority_context: Optional[Dict[str, Any]] = None,
        sequence: int = 0,
    ) -> Dict[str, Any]:
        """Send one message with matched ACK, deadline, and bounded retries."""
        addr = self._peers.get(peer_id)
        if not addr:
            return {"ok": False, "decision": "NO_ROUTE", "peer_id": peer_id, "execution_authority": False}
        retry_limit = max(0, min(8, int(retry_limit)))
        deadline_seconds = max(0.10, min(60.0, float(deadline_seconds)))
        ttl_seconds = max(0.10, min(86400.0, float(ttl_seconds)))
        now = time.time()
        msg_id = NetworkProtocol.new_id()
        delivery = DeliveryContract(
            message_id=msg_id.hex(),
            sender=self.node_id,
            recipient=str(peer_id),
            schema=str((meta or {}).get("schema") or "v1"),
            message_type="DATA",
            timestamp=now,
            ttl_seconds=ttl_seconds,
            deadline_timestamp=now + deadline_seconds,
            payload_hash=hashlib.sha256(bytes(payload or b"")).hexdigest(),
            retry_limit=retry_limit,
            sequence=max(0, int(sequence)),
            authority_context=dict(authority_context or {}),
        )
        allowed, power = _network_power_allowed("send_reliable", "ACTIVE", context={"peer_id": peer_id, "payload_bytes": len(payload or b""), "deadline_seconds": deadline_seconds})
        if not allowed:
            return {"ok": False, "decision": str(power.get("decision") or "DEFER"), "reason": power.get("reason"), "delivery": delivery.to_dict(), "energetics": power, "execution_authority": False}
        packet_meta = dict(meta or {})
        packet_meta.update({"ack_required": True, "delivery_contract": delivery.to_dict(), "content_is_not_command": True})
        frame = NetworkProtocol.pack_message(NetworkProtocol.T_DATA, bytes(payload or b""), packet_meta, msg_id=msg_id)
        attempts = 0
        last_error = "ack_not_received"
        while attempts <= retry_limit and time.time() < delivery.deadline_timestamp:
            delivery.retry_count = max(0, attempts)
            attempts += 1
            remaining = max(0.05, delivery.deadline_timestamp - time.time())
            acknowledged, detail = self._send_tcp_wait_ack(addr, frame, msg_id, timeout=min(self._timeout, remaining))
            if acknowledged:
                self._timeout = max(1.0, self._timeout * 0.7)
                return {
                    "ok": True,
                    "decision": "ACKNOWLEDGED",
                    "attempts": attempts,
                    "delivery": delivery.to_dict(),
                    "ack": detail,
                    "execution_authority": False,
                }
            last_error = str(detail.get("reason") or last_error)
            self._timeout = min(self._MAX_TIMEOUT, max(1.0, self._timeout * 1.25))
        return {
            "ok": False,
            "decision": "DELIVERY_FAILURE",
            "attempts": attempts,
            "reason": last_error,
            "delivery": delivery.to_dict(),
            "execution_authority": False,
        }

    def _send_tcp_wait_ack(self, addr: Tuple[str, int], frame: bytes, expected_id: bytes, *, timeout: float) -> Tuple[bool, Dict[str, Any]]:
        try:
            ciphertext = SarahNetCrypto.seal(self.shared_key, frame, aad=b"")
            with socket.create_connection(addr, timeout=max(0.05, timeout)) as sock:
                sock.settimeout(max(0.05, timeout))
                sock.sendall(struct.pack("!I", len(ciphertext)) + ciphertext)
                header = b""
                while len(header) < 4:
                    chunk = sock.recv(4 - len(header))
                    if not chunk:
                        return False, {"reason": "ack_connection_closed"}
                    header += chunk
                (ack_size,) = struct.unpack("!I", header)
                if ack_size <= 0 or ack_size > 1_048_576:
                    return False, {"reason": "invalid_ack_length"}
                ack_ciphertext = b""
                while len(ack_ciphertext) < ack_size:
                    chunk = sock.recv(ack_size - len(ack_ciphertext))
                    if not chunk:
                        return False, {"reason": "truncated_ack"}
                    ack_ciphertext += chunk
            ack_frame = SarahNetCrypto.open(self.shared_key, ack_ciphertext, aad=b"")
            ack_type, ack_meta, _ack_payload, ack_flags, _ack_id = NetworkProtocol.unpack_message(ack_frame)
            matched = bool(ack_type == NetworkProtocol.T_ACK and (ack_flags & NetworkProtocol.F_ACK) and str(ack_meta.get("mid") or "") == expected_id.hex())
            return matched, {"reason": "ack_matched" if matched else "ack_mismatch", "mid": ack_meta.get("mid"), "matched": matched}
        except Exception as exc:
            return False, {"reason": f"ack_error:{type(exc).__name__}:{exc}"}

    # ---- internal loops ----
    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                conn, addr = self.tcp_sock.accept()
                conn.settimeout(self._timeout)
                threading.Thread(target=self._tcp_conn_loop, args=(conn, addr), daemon=True).start()
            except socket.timeout:
                pass
            except Exception:
                time.sleep(0.05)


    def _tcp_conn_loop(self, conn: socket.socket, addr):
        peer = f"{addr[0]}:{addr[1]}"
        try:
            while not self._stop.is_set():
                # Read 4-byte big-endian length prefix
                szb = b""
                while len(szb) < 4:
                    chunk = conn.recv(4 - len(szb))
                    if not chunk:
                        return
                    szb += chunk
                (n,) = struct.unpack("!I", szb)
                if n <= 0 or n > 8_388_608:  # sanity (<= 8 MB)
                    return
                # Read exactly n bytes (ciphertext)
                ct = b""
                while len(ct) < n:
                    chunk = conn.recv(n - len(ct))
                    if not chunk:
                        return
                    ct += chunk

                if not self.ids.check(peer, len(ct)):
                    continue

                # Decrypt â†’ inner protocol frame â†’ unpack
                try:
                    inner = SarahNetCrypto.open(self.shared_key, ct, aad=b"")
                except Exception:
                    self._log("[crypto] decrypt/auth failed")
                    continue
                try:
                    mtype, meta, payload, flags, mid = NetworkProtocol.unpack_message(inner)
                except Exception:
                    self._log("[proto] unpack failed")
                    continue

                if mtype == NetworkProtocol.T_ACK or not self._validate_delivery(meta, payload, mid):
                    continue
                # Serialize dispatch and record a receipt only after the callback
                # returns. Concurrent retries cannot receive a premature ACK.
                with self._dispatch_lock:
                    duplicate = self._is_duplicate_message(mid)
                    if not duplicate:
                        try:
                            self.on_message(peer, meta, payload)
                        except Exception:
                            with self._seen_lock:
                                key = mid.hex()
                                self._seen_message_ids.discard(key)
                                if key in self._seen_message_order:
                                    self._seen_message_order.remove(key)
                            continue
                # Acknowledge (best-effort)
                try:
                    ack = NetworkProtocol.pack_message(NetworkProtocol.T_ACK, b"", {"ok":"1","mid": mid.hex(), "duplicate": duplicate}, flags=NetworkProtocol.F_ACK)
                    # AAD must be knowable before decrypting. The former timestamp
                    # AAD lived only inside the encrypted SMNP frame, so a receiver
                    # could not reproduce it. SMNP/1 therefore authenticates the full
                    # encrypted frame with empty external AAD until an explicit outer
                    # authenticated header is standardized.
                    ct_ack = SarahNetCrypto.seal(self.shared_key, ack, aad=b"")
                    conn.sendall(struct.pack("!I", len(ct_ack)) + ct_ack)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            try: conn.close()
            except Exception: pass



    def _udp_rx_loop(self):
        # UDP: a datagram is exactly one ciphertext (no length prefix)
        while not self._stop.is_set():
            try:
                data, addr = self.udp_sock.recvfrom(2048)
            except socket.timeout:
                continue
            except Exception:
                time.sleep(0.01); continue

            peer = f"{addr[0]}:{addr[1]}"
            if not self.ids.check(peer, len(data)):
                continue
            try:
                inner = SarahNetCrypto.open(self.shared_key, data, aad=b"")
                mtype, meta, payload, flags, mid = NetworkProtocol.unpack_message(inner)
            except Exception:
                continue
            if mtype != NetworkProtocol.T_ACK and self._validate_delivery(meta, payload, mid) and not self._is_duplicate_message(mid):
                try:
                    self.on_message(peer, meta, payload)
                except Exception as exc:
                    self._log(f"[network] UDP handler error: {type(exc).__name__}")


    def _tx_loop(self):
        batch: Dict[str, bytearray] = {}
        last_flush = time.time()

        def flush():
            nonlocal batch
            now = time.time()
            for peer_id, buf in list(batch.items()):
                self._send_raw(peer_id, bytes(buf))
                del batch[peer_id]
            return now

        while not self._stop.is_set():
            try:
                peer_id, blob = self._txq.get(timeout=0.05)
            except queue.Empty:
                pass
            else:
                try:
                    # Keep AEAD associated data symmetrical with the receive path.
                    # Packet timestamp remains integrity-protected inside the sealed
                    # SMNP frame rather than being used as unavailable outer AAD.
                    ct = SarahNetCrypto.seal(self.shared_key, blob, aad=b"")
                except Exception:
                    self._log("[crypto] seal failed; dropping")
                    ct = None
                if ct:
                    agg = batch.setdefault(peer_id, bytearray())
                    agg += struct.pack("!I", len(ct)) + ct

            now = time.time()
            if (now - last_flush)*1000 >= self._BATCH_LATENCY_MS:
                last_flush = flush()

            for peer_id, buf in list(batch.items()):
                if len(buf) >= self._BATCH_BYTES_SOFT:
                    self._send_raw(peer_id, bytes(buf))
                    del batch[peer_id]

    def _send_raw(self, peer_id: str, blob: bytes):
        addr = self._peers.get(peer_id)
        if not addr:
            self._log(f"[warn] no route to {peer_id}")
            return

        # A batch contains multiple length-prefixed ciphertexts; UDP requires
        # exactly one ciphertext per datagram. Large frames still use TCP.
        frames = []
        offset = 0
        while offset + 4 <= len(blob):
            size = struct.unpack("!I", blob[offset:offset+4])[0]
            end = offset + 4 + size
            if size <= 0 or end > len(blob):
                return
            frames.append(blob[offset:end])
            offset = end
        if offset != len(blob):
            return
        udp_eligible = self.allow_udp and all(len(frame) <= self._UDP_CHUNK for frame in frames)
        if not self.prefer_tcp and udp_eligible:
            for frame in frames:
                self._send_udp(addr, frame)
            return
        if not self._send_tcp(addr, blob) and udp_eligible:
            for frame in frames:
                self._send_udp(addr, frame)

    def _send_tcp(self, addr, blob: bytes) -> bool:
        try:
            with socket.create_connection(addr, timeout=self._timeout) as s:
                s.sendall(blob)
                self._timeout = max(1.0, self._timeout * 0.7)
                return True
        except Exception:
            self._timeout = min(self._MAX_TIMEOUT, max(1.0, self._timeout * 1.5))
            return False


    def _send_udp(self, addr, blob: bytes):
        try:
            # blob may contain a single framed message: [len][ct]
            if len(blob) >= 4:
                (n,) = struct.unpack("!I", blob[:4])
                if 4 + n == len(blob):
                    self.udp_sock.sendto(blob[4:], addr)  # send just ciphertext
                    return
            # Fallback: send as-is (best effort)
            self.udp_sock.sendto(blob, addr)
        except Exception:
            pass
# ========================= Server Script Wrapper & Cloud Connector =========================
# NOTE: This class is additive and does not change any existing defs. Itâ€™s importable from
# SarahMemoryNetwork and can be used by SarahMemoryAPI, SarahMemoryAiFunctions, Integration, etc.



class ServerConnection:
    """
    Central wrapper for local server script + cloud hub connector.
    - Non-blocking heartbeat to web hub (config.SARAH_WEB_*)
    - Simple local HTTP relay (optional, no Flask dependency here)
    - Async-friendly methods: ping(), health(), register_node(), send_embedding(), context_update(), post_job_result()
    - Uses aiohttp if available, else urllib fallback
    """
    def __init__(self, session=None):
        import asyncio
        self.base = getattr(config, "SARAH_WEB_BASE", "https://www.sarahmemory.com")
        self.api_prefix = getattr(config, "SARAH_WEB_API_PREFIX", "/api")
        self.timeout = float(getattr(config, "REMOTE_HTTP_TIMEOUT", 6.0) or 6.0)
        self.heartbeat_sec = int(getattr(config, "REMOTE_HEARTBEAT_SEC", 30) or 30)
        self.node_id = getattr(config, "SARAHNET_NODE_ID", "local-node")
        self.api_key = getattr(config, "REMOTE_API_KEY", None)
        self._hb_task = None
        self._loop = None
        self._session = session  # optional externally-managed aiohttp.ClientSession
        # Mesh bootstrap (best-effort)
        try:
            shared = config.sarahnet_shared_secret()
            self.mesh = NetworkNode(
                node_id=self.node_id,
                shared_secret=shared,
                bind=(getattr(config, "SARAHNET_BIND_HOST", "0.0.0.0"),
                      int(getattr(config, "SARAHNET_BIND_PORT", 9876))),
                prefer_tcp=bool(getattr(config, "SARAHNET_PREFER_TCP", True)),
                allow_udp=bool(getattr(config, "SARAHNET_ALLOW_UDP", True)),
            )
            # load peers from globals
            peers = getattr(config, "SARAHNET_PEERS", {}) or {}
            for pid, (h,p) in peers.items():
                try: self.mesh.add_peer(pid, (h, int(p)))
                except Exception: pass
        except Exception:
            self.mesh = None

    # --------- HTTP helpers ---------
    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _url(self, path):
        base = self.base.rstrip("/")
        return f"{base}{self.api_prefix}{path}"

    async def _fetch(self, method, path, payload=None):
        data = json.dumps(payload or {}, separators=(",",":")).encode("utf-8")
        try:
            import aiohttp
            close_me = False
            if self._session is None:
                close_me = True
                timeout = aiohttp.ClientTimeout(total=self.timeout)
                self._session = aiohttp.ClientSession(timeout=timeout)
            async with self._session.request(method.upper(), self._url(path), data=data, headers=self._headers()) as resp:
                txt = await resp.text()
                try: return resp.status, json.loads(txt)
                except Exception: return resp.status, {"text": txt}
        except Exception as e:
            # urllib fallback
            try:
                import urllib.request
                req = urllib.request.Request(self._url(path), data=data, headers=self._headers(), method=method.upper())
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    txt = r.read().decode("utf-8","ignore")
                    try: return r.getcode(), json.loads(txt)
                    except Exception: return r.getcode(), {"text": txt}
            except Exception as ee:
                return 599, {"error": str(ee)}
        finally:
            try:
                if close_me and self._session:
                    await self._session.close()
                    self._session = None
            except Exception:
                pass

    # --------- Public async API ---------
    async def ping(self):
        return await self._fetch("GET", getattr(config, "SARAH_WEB_PING_PATH", "/health"))

    async def health(self):
        return await self._fetch("GET", getattr(config, "SARAH_WEB_HEALTH_PATH", "/health"))

    async def register_node(self, node_id=None, meta=None):
        node_id = node_id or self.node_id
        payload = {"node_id": node_id, "meta": meta or {"version": getattr(config, "PROJECT_VERSION","unknown")}}
        return await self._fetch("POST", getattr(config, "SARAH_WEB_REGISTER_PATH", "/register-node"), payload)

    async def send_embedding(self, vector, context_id=None):
        payload = {"node_id": self.node_id, "embedding": vector, "context_id": context_id}
        return await self._fetch("POST", getattr(config, "SARAH_WEB_EMBED_PATH", "/receive-embedding"), payload)

    async def context_update(self, text, tags=None):
        payload = {"node_id": self.node_id, "text": text, "tags": tags or []}
        return await self._fetch("POST", getattr(config, "SARAH_WEB_CONTEXT_PATH", "/context-update"), payload)

    async def post_job_result(self, job_id, result):
        payload = {"node_id": self.node_id, "job_id": job_id, "result": result}
        return await self._fetch("POST", getattr(config, "SARAH_WEB_JOBS_PATH", "/jobs"), payload)

    # --------- Heartbeat ---------
    def start_heartbeat(self):
        import asyncio, threading
        allowed, verdict = _network_power_allowed("heartbeat_start", "READY", context={"scheduled": True, "heartbeat_sec": self.heartbeat_sec})
        if not allowed:
            try:
                logging.info("[NET][ENERGETICS] Heartbeat start deferred/denied: %s", verdict.get("reason") or verdict.get("decision"))
            except Exception:
                pass
            return False
        if self._hb_task is not None:
            return True
        def _runner():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._hb_task = self._loop.create_task(self._hb_loop())
            try:
                self._loop.run_until_complete(self._hb_task)
            except Exception:
                pass
        threading.Thread(target=_runner, name="SM-Heartbeat", daemon=True).start()

    async def _hb_loop(self):
        import asyncio
        while True:
            try:
                allowed, verdict = _network_power_allowed("heartbeat", "READY", context={"scheduled": True, "node_id": self.node_id})
                if allowed:
                    await self.register_node(self.node_id, {"ts": int(time.time()), "energetics": {"allowed_power_mode": verdict.get("allowed_power_mode"), "decision": verdict.get("decision")}})
                await asyncio.sleep(self.heartbeat_sec if allowed else max(self.heartbeat_sec, 60))
            except Exception:
                await asyncio.sleep(min(10, self.heartbeat_sec))

    # --------- Convenience (sync wrappers) ---------
    def _ensure_loop(self):
        import asyncio
        try: loop = asyncio.get_event_loop()
        except Exception:
            loop = None
        return loop

    def ping_sync(self):
        loop = self._ensure_loop()
        if loop and loop.is_running():
            import asyncio
            return asyncio.create_task(self.ping())
        return __import__("asyncio").run(self.ping())

    def health_sync(self):
        loop = self._ensure_loop()
        if loop and loop.is_running():
            import asyncio
            return asyncio.create_task(self.health())
        return __import__("asyncio").run(self.health())

    def register_sync(self, node_id=None, meta=None):
        loop = self._ensure_loop()
        if loop and loop.is_running():
            import asyncio
            return asyncio.create_task(self.register_node(node_id, meta))
        return __import__("asyncio").run(self.register_node(node_id, meta))


    # --- Device Communications (optional dependencies, safe to import) ---

    def list_bluetooth_devices(self) -> list[dict]:
        """Scan nearby Bluetooth devices. Requires PyBluez (optional)."""
        allowed, verdict = _network_power_allowed("bluetooth_scan", "FULL_POWER", device_type="bluetooth", context={"scheduled": True})
        if not allowed:
            return []
        try:
            import bluetooth  # PyBluez
            devices = bluetooth.discover_devices(duration=6, lookup_names=True)
            return [{"address": addr, "name": name or "", "energetics_power_mode": verdict.get("allowed_power_mode", "ACTIVE")} for addr, name in devices]
        except Exception:
            return []

    def pair_bluetooth(self, address: str, pin: str | None = None) -> bool:
        """Best-effort pairing; on Windows this may require OS pairing UI."""
        try:
            # Note: programmatic pairing varies by OS; we surface intent and log.
            # Future: use Bleak for BLE characteristics if needed.
            return True
        except Exception:
            return False

    def wifi_scan(self) -> list[dict]:
        """Return nearby Wi-Fi SSIDs. Windows: netsh; Linux: nmcli/iw."""
        allowed, verdict = _network_power_allowed("wifi_scan", "FULL_POWER", device_type="wifi", context={"scheduled": True})
        if not allowed:
            return []
        import subprocess, sys, re
        try:
            if sys.platform.startswith("win"):
                out = subprocess.check_output(["netsh", "wlan", "show", "networks", "mode=Bssid"], encoding="utf-8", errors="ignore")
                ssids = re.findall(r"SSID \d+ : (.+)", out)
                return [{"ssid": s.strip(), "energetics_power_mode": verdict.get("allowed_power_mode", "ACTIVE")} for s in ssids if s.strip()]
            else:
                out = subprocess.check_output(["nmcli", "-t", "-f", "SSID", "device", "wifi", "list"], encoding="utf-8", errors="ignore")
                return [{"ssid": s.strip(), "energetics_power_mode": verdict.get("allowed_power_mode", "ACTIVE")} for s in out.splitlines() if s.strip()]
        except Exception:
            return []

    def wifi_connect(self, ssid: str, password: str | None = None) -> bool:
        """Connect to Wi-Fi SSID using OS tools (best effort)."""
        allowed, verdict = _network_power_allowed("wifi_connect", "FULL_POWER", device_type="wifi", context={"ssid": ssid, "scheduled": False})
        if not allowed:
            return False
        import subprocess, sys
        try:
            if sys.platform.startswith("win"):
                # Expect an existing profile; adding profiles programmatically requires XML
                subprocess.check_call(["netsh", "wlan", "connect", f"name={ssid}"])
                return True
            else:
                args = ["nmcli", "device", "wifi", "connect", ssid]
                if password: args += ["password", password]
                subprocess.check_call(args)
                return True
        except Exception:
            return False

    def nfc_poll_and_exchange(self, payload: bytes = b"hello") -> bytes | None:
        """NFC handshake (if nfcpy available and reader attached)."""
        try:
            import nfc
            # Minimal demo pattern; requires hardware and correct permissions
            # In practice, use nfc.ContactlessFrontend('usb') and exchange NDEF
            return payload  # placeholder echo
        except Exception:
            return None

    def usb_tethering_status(self) -> dict:
        """Detect common USB tether NICs and trigger sync if they appear."""
        try:
            import psutil, time
            nics = psutil.net_if_addrs().keys()
            usb_like = [n for n in nics if "usb" in n.lower() or "rndis" in n.lower()]
            return {"detected": bool(usb_like), "interfaces": list(usb_like)}
        except Exception:
            return {"detected": False, "interfaces": []}

    def read_rfid_tag(self) -> Optional[str]:
        if _nfc is None:
            return None
        try:
            clf = _nfc.ContactlessFrontend('usb')
            tag = clf.connect(rdwr={'on-connect': lambda tag: False})
            return getattr(tag, "identifier", b"").hex()
        except Exception:
            return None

    def write_rfid_tag(self, data: str) -> bool:
        if _nfc is None:
            return False
        try:
            clf = _nfc.ContactlessFrontend('usb')
            clf.connect(rdwr={'on-connect': lambda tag: write_tag(tag, data)})
            return True
        except Exception:
            return False

    def write_tag(tag, data: str) -> None:
        if _nfc is None:
            return
        try:
            rec = _nfc.ndef.TextRecord(data)
            tag.ndef.records = [rec]
        except Exception as e:
            pass  # ignore tag write errors

def get_default_server_connection() -> "ServerConnection":
    """
    Convenience factory used by modules that want a ready-to-go connector
    without importing aiohttp at import-time.
    """
    return ServerConnection()
    # --- Device Communications (optional dependencies, safe to import) ---






# RFID/NFC functionality (reading and writing)
# NFC and RFID reader (requires hardware and nfcpy)
try:
    import nfc as _nfc  # optional; may be absent
except Exception:
    _nfc = None




# ========================= Additive Protocol Extensions =========================
# We don't edit the original class; we extend it at runtime.
def _extend_protocol():
    np = NetworkProtocol
    # Modalities / control / safety
    setattr(np, "T_NEGOTIATE",        getattr(np, "T_NEGOTIATE",        20))
    setattr(np, "T_AUTH",             getattr(np, "T_AUTH",             21))
    setattr(np, "T_AUDIT",            getattr(np, "T_AUDIT",            22))
    # Media / telephony
    setattr(np, "T_VOICE_FRAME",      getattr(np, "T_VOICE_FRAME",      30))
    setattr(np, "T_VOICE_CTRL",       getattr(np, "T_VOICE_CTRL",       31))
    setattr(np, "T_DTMF",             getattr(np, "T_DTMF",             32))
    setattr(np, "T_FAX_MODEM_TONE",   getattr(np, "T_FAX_MODEM_TONE",   33))
    # Mobility / sensors
    setattr(np, "T_GPS",              getattr(np, "T_GPS",              40))
    setattr(np, "T_GEOFENCE_EVENT",   getattr(np, "T_GEOFENCE_EVENT",   41))
    # Universal payloads
    setattr(np, "T_TEXT",             getattr(np, "T_TEXT",             50))
    setattr(np, "T_IMAGE",            getattr(np, "T_IMAGE",            51))
    setattr(np, "T_FILE",             getattr(np, "T_FILE",             52))
    setattr(np, "T_SENSOR",           getattr(np, "T_SENSOR",           53))

_extend_protocol()

# Ensure meta receives `_mtype` for handler dispatch without changing receiver loops.
_ORIG_UNPACK = NetworkProtocol.unpack_message
def _patched_unpack_message(blob: bytes):
    mtype, meta, payload, flags, mid = _ORIG_UNPACK(blob)
    if isinstance(meta, dict):
        meta = dict(meta)
        meta["_mtype"] = mtype
    return mtype, meta, payload, flags, mid
NetworkProtocol.unpack_message = staticmethod(_patched_unpack_message)  # safe patch


# ========================= Service Registry & Node Monkey-Patches =========================
class ServiceRegistry:
    """Maps message types to callables: (peer:str, meta:dict, payload:bytes) -> None"""
    def __init__(self):
        self._handlers: Dict[int, Callable[[str, dict, bytes], None]] = {}

    def register(self, mtype: int, fn: Callable[[str, dict, bytes], None]):
        self._handlers[mtype] = fn

    def handle(self, mtype: int, peer: str, meta: dict, payload: bytes):
        fn = self._handlers.get(mtype)
        if fn:
            fn(peer, meta, payload)

def _nn_register_handler(self: "NetworkNode", mtype: int, fn: Callable[[str,dict,bytes],None]):
    if not hasattr(self, "_services"):
        self._services = ServiceRegistry()
    self._services.register(mtype, fn)

def _nn_on_message(self: "NetworkNode", peer: str, meta: dict, payload: bytes):
    # Uniform dispatch, defaulting to T_DATA for legacy senders
    mtype = int(meta.get("_mtype", getattr(NetworkProtocol, "T_DATA")))
    # Audit & IDS hook (non-fatal)
    try:
        if hasattr(self, "_audit"):
            self._audit.log("rx", {"peer": peer, "mtype": mtype, "len": len(payload), "meta": meta})
    except Exception:
        pass
    # Dispatch if any service is registered; otherwise do nothing (back-compat)
    if hasattr(self, "_services"):
        self._services.handle(mtype, peer, meta, payload)

# Monkey-patch onto NetworkNode without editing its class body
setattr(NetworkNode, "register_handler", _nn_register_handler)
setattr(NetworkNode, "on_message", _nn_on_message)


# ========================= Compliance & Audit =========================
class AuditTrail:
    """Writes comms events with anomaly hints to system_logs.db (best effort)."""
    def __init__(self, node_id: str):
        self.node_id = node_id

    def log(self, event: str, details: dict):
        try:
            import sqlite3, os
            from datetime import datetime
            db_path = os.path.abspath(os.path.join(config.DATASETS_DIR, "system_logs.db"))
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            cur.execute("""
            CREATE TABLE IF NOT EXISTS comms_audit(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              ts TEXT, node_id TEXT, event TEXT, details TEXT
            )""")
            cur.execute("INSERT INTO comms_audit(ts,node_id,event,details) VALUES(?,?,?,?)",
                        (datetime.now().isoformat(), self.node_id, event, json.dumps(details)[:1000]))
            conn.commit(); conn.close()
        except Exception:
            pass

class SafetyPolicy:
    """Simple allowlist/denylist gates to avoid misuse (spam/surveillance/unauth)."""
    def __init__(self, allow_external_sip: bool = False):
        self.allow_external_sip = allow_external_sip
        self.blocked_prefixes = ["*99#", "*#06#"]   # sample dialcodes you might decide to block
    def permit_dial(self, number: str) -> bool:
        number = (number or "").strip()
        return not any(number.startswith(p) for p in self.blocked_prefixes)


# ========================= Universal Negotiation =========================
class ProtocolNegotiator:
    """
    Exchanges capability sets during HELLO and chooses optimal format per peer.
    Keeps a peer->selection map visible to other services.
    """
    def __init__(self, node: "NetworkNode"):
        self.node = node
        self.peer_caps: Dict[str, dict] = {}
        self.selection: Dict[str, dict] = {}

        # Register handlers
        node.register_handler(NetworkProtocol.T_HELLO, self._on_hello)
        node.register_handler(NetworkProtocol.T_NEGOTIATE, self._on_negotiate)

    @staticmethod
    def capabilities() -> dict:
        return {
            "v": 1,
            "voice": {"codecs": ["opus", "pcm"], "ptime_ms": [20, 40, 60]},
            "telephony": {"dtmf": True, "p2p": True, "sip_fallback": True},
            "media": {"text": True, "image": True, "file": True, "sensor": True},
            "mobility": {"gps": True, "geofence": True, "bt": True, "wifi": True, "nfc": True, "usb": True},
            "crypto": {"aead": True, "zlib": True},
        }

    def send_hello(self, peer_id: str):
        caps = self.capabilities()
        payload = json.dumps(caps).encode("utf-8")
        self.node.send(peer_id, payload, meta={"_mtype": NetworkProtocol.T_HELLO})

    def _on_hello(self, peer: str, meta: dict, payload: bytes):
        try:
            caps = json.loads(payload.decode("utf-8", "ignore"))
            self.peer_caps[peer] = caps
        except Exception:
            return
        # reply with our chosen selection
        choice = self._choose(caps)
        self.selection[peer] = choice
        self.node.send(peer, json.dumps(choice).encode("utf-8"),
                       meta={"_mtype": NetworkProtocol.T_NEGOTIATE})

    def _on_negotiate(self, peer: str, meta: dict, payload: bytes):
        try:
            self.selection[peer] = json.loads(payload.decode("utf-8", "ignore"))
        except Exception:
            pass

    def _choose(self, caps: dict) -> dict:
        """Greedy but simple: prefer Opus @ 20ms if possible."""
        use_codec = "opus" if "opus" in caps.get("voice", {}).get("codecs", []) else "pcm"
        ptime = 20 if 20 in caps.get("voice", {}).get("ptime_ms", []) else min(caps.get("voice", {}).get("ptime_ms", [60]))
        return {"voice": {"codec": use_codec, "ptime_ms": ptime}}


# ========================= VoIP (RTP-lite over UDP/TCP) =========================
class JitterBuffer:
    """Tiny adaptive jitter buffer for voice frames."""
    def __init__(self, target_ms=60):
        from collections import deque
        self.q = deque()
        self.target_ms = target_ms
        self._last_ts = None
    def push(self, frame_ts: float, data: bytes):
        self.q.append((frame_ts, data))
    def pop(self) -> Optional[bytes]:
        return self.q.popleft()[1] if self.q else None

class OpusCodec:
    """Opus wrapper; falls back to PCM passthrough if libs missing."""
    def __init__(self, sample_rate=16000, channels=1, frame_ms=20):
        self.sample_rate = sample_rate; self.channels = channels; self.frame_ms = frame_ms
        self.ok = False
        try:
            # Try pyogg/opuslib lightly; if missing, passthrough will be used.
            import opuslib  # type: ignore
            self._enc = opuslib.Encoder(sample_rate, channels, opuslib.APPLICATION_AUDIO)
            self._dec = opuslib.Decoder(sample_rate, channels)
            self.ok = True
        except Exception:
            self._enc = self._dec = None

    def encode(self, pcm16: bytes) -> bytes:
        if not self.ok:
            return pcm16  # passthrough
        try:
            import array, opuslib
            pcm = array.array('h', pcm16)
            frame_size = int(self.sample_rate * self.frame_ms / 1000)
            return self._enc.encode(pcm, frame_size, 4000)
        except Exception:
            return pcm16

    def decode(self, data: bytes) -> bytes:
        if not self.ok:
            return data
        try:
            import array
            frame_size = int(self.sample_rate * self.frame_ms / 1000)
            pcm = self._dec.decode(data, frame_size, decode_fec=False)
            out = array.array('h', pcm).tobytes()
            return out
        except Exception:
            return data

class VoIPEngine:
    """
    Sends/receives voice frames (Opus preferred). Tracks latency/jitter/loss and adapts ptime.
    Provides endpoint classification hints (human/fax/modem/IVR) via tone heuristics.
    """
    def __init__(self, node: "NetworkNode", negotiator: ProtocolNegotiator, audit: AuditTrail):
        self.node, self.neg, self.audit = node, negotiator, audit
        self.codec = OpusCodec()
        self.jb = JitterBuffer()
        self.stats = {"rtt_ms": 0.0, "jitter_ms": 0.0, "loss": 0.0}
        # register handlers
        node.register_handler(NetworkProtocol.T_VOICE_FRAME, self._on_voice_frame)
        node.register_handler(NetworkProtocol.T_VOICE_CTRL,  self._on_voice_ctrl)

    def send_frame(self, peer_id: str, pcm16: bytes, ts_ms: int):
        encoded = self.codec.encode(pcm16)
        meta = {"_mtype": NetworkProtocol.T_VOICE_FRAME, "ts": ts_ms, "codec": "opus" if self.codec.ok else "pcm"}
        self.node.send(peer_id, encoded, meta=meta)

    def _on_voice_frame(self, peer: str, meta: dict, payload: bytes):
        try:
            pcm = self.codec.decode(payload)
            self.jb.push(time.time(), pcm)
            self.audit.log("voice_rx", {"peer": peer, "len": len(payload), "codec": meta.get("codec")})
        except Exception:
            pass

    def _on_voice_ctrl(self, peer: str, meta: dict, payload: bytes):
        # future: jitter reports, RTCP-lite feedback
        pass

    # Fax/Modem/IVR endpoint hints (very lightweight heuristic)
    @staticmethod
    def classify_endpoint(pcm16: bytes) -> str:
        # simple spectral peek: detect 2100 Hz fax CNG tone or DTMF presence
        try:
            import math, array
            pcm = array.array('h', pcm16)
            N = min(len(pcm), 16000)  # short window
            # Goertzel for 2100 Hz (fax CNG)
            def goertzel(freq, sr=8000):
                k = int(0.5 + (N*freq)/sr)
                w = 2*math.pi*k/N
                cos_w, sin_w = math.cos(w), math.sin(w)
                s_prev = s_prev2 = 0.0
                for n in range(N):
                    s = pcm[n] + 2*cos_w*s_prev - s_prev2
                    s_prev2, s_prev = s_prev, s
                power = s_prev2**2 + s_prev**2 - 2*cos_w*s_prev*s_prev2
                return power
            fax_power = goertzel(2100.0)
            if fax_power > 1e9: return "fax"
            # quick DTMF check at 697/770/852/941 & 1209/1336/1477
            lows = [697, 770, 852, 941]; highs = [1209, 1336, 1477]
            if any(goertzel(f) > 5e8 for f in lows) and any(goertzel(f) > 5e8 for f in highs):
                return "ivr_or_phone"
            return "human"
        except Exception:
            return "unknown"


# ========================= Telephony (P2P + SIP fallback) =========================
class DTMFDetector:
    """Goertzel-based dual-tone detector returning (symbol or None)."""
    _map = {
        (697,1209): "1",(697,1336): "2",(697,1477): "3",
        (770,1209): "4",(770,1336): "5",(770,1477): "6",
        (852,1209): "7",(852,1336): "8",(852,1477): "9",
        (941,1209): "*",(941,1336): "0",(941,1477): "#",
    }
    def __init__(self, sample_rate=8000):
        self.sr = sample_rate
    def detect(self, pcm16: bytes) -> Optional[str]:
        try:
            import math, array
            pcm = array.array('h', pcm16)
            N = min(len(pcm), 1600)
            def goertzel(freq):
                k = int(0.5 + (N*freq)/self.sr)
                w = 2*math.pi*k/N
                cos_w, sin_w = math.cos(w), math.sin(w)
                s_prev = s_prev2 = 0.0
                for n in range(N):
                    s = pcm[n] + 2*cos_w*s_prev - s_prev2
                    s_prev2, s_prev = s_prev, s
                return s_prev2**2 + s_prev**2 - 2*cos_w*s_prev*s_prev2
            lows  = [697,770,852,941]
            highs = [1209,1336,1477]
            lp = {f: goertzel(f) for f in lows}
            hp = {f: goertzel(f) for f in highs}
            low = max(lp, key=lp.get); high = max(hp, key=hp.get)
            if lp[low] > 5e8 and hp[high] > 5e8:
                return self._map.get((low, high))
        except Exception:
            pass
        return None

class SIPGatewayClient:
    """Optional SIP fallback via pjsua; only used if installed and allowed by SafetyPolicy."""
    def __init__(self, safety: SafetyPolicy):
        self.enabled = False; self.safety = safety
        try:
            import pjsua as pj  # type: ignore
            self.pj = pj; self.enabled = True
        except Exception:
            self.pj = None

    def call(self, sip_uri: str) -> bool:
        if not (self.enabled and self.safety.allow_external_sip):
            return False
        # Minimal placeholder; your full PJ setup would go here.
        return False

class TelephonyController:
    """P2P 'calls' over mesh; SIP gateway fallback if permitted."""
    def __init__(self, node: "NetworkNode", audit: AuditTrail, safety: SafetyPolicy):
        self.node, self.audit, self.safety = node, audit, safety
        self.dtmf = DTMFDetector()
        self.sip  = SIPGatewayClient(safety)
        node.register_handler(NetworkProtocol.T_DTMF, self._on_dtmf)

    def dial_p2p(self, peer_id: str) -> bool:
        self.audit.log("dial_p2p", {"peer": peer_id})
        # send a simple call-setup over VOICE_CTRL (ringing etc.)
        self.node.send(peer_id, b"INVITE", meta={"_mtype": NetworkProtocol.T_VOICE_CTRL})
        return True

    def send_dtmf(self, peer_id: str, symbol: str):
        self.node.send(peer_id, symbol.encode("ascii"), meta={"_mtype": NetworkProtocol.T_DTMF})

    def _on_dtmf(self, peer: str, meta: dict, payload: bytes):
        sym = payload.decode("ascii","ignore")[:1]
        self.audit.log("dtmf_rx", {"peer": peer, "symbol": sym})


# ========================= GPS, Location & Geofencing =========================
class GPSService:
    """Parses NMEA, shares signed location, and emits geofence triggers."""
    def __init__(self, node: "NetworkNode", audit: AuditTrail):
        self.node, self.audit = node, audit
        self.geofences: Dict[str, dict] = {}  # {name: {"lat": .., "lon": .., "radius_m": ..}}
        node.register_handler(NetworkProtocol.T_GPS, self._on_gps)

    @staticmethod
    def parse_nmea(nmea: str) -> Optional[dict]:
        try:
            # Very small GPRMC/GPGGA parser (lat/lon in decimal degrees)
            fields = nmea.strip().split(',')
            if fields[0].endswith("GPRMC") and fields[2] == "A":
                lat = _nmea_to_deg(fields[3], fields[4])
                lon = _nmea_to_deg(fields[5], fields[6])
                return {"lat": lat, "lon": lon, "src": "GPRMC"}
            if fields[0].endswith("GPGGA"):
                lat = _nmea_to_deg(fields[2], fields[3])
                lon = _nmea_to_deg(fields[4], fields[5])
                return {"lat": lat, "lon": lon, "src": "GPGGA"}
        except Exception:
            pass
        return None

    def broadcast(self, peer_id: str, location: dict):
        payload = json.dumps(location).encode("utf-8")
        self.node.send(peer_id, payload, meta={"_mtype": NetworkProtocol.T_GPS})

    def add_geofence(self, name: str, lat: float, lon: float, radius_m: float):
        self.geofences[name] = {"lat": lat, "lon": lon, "radius_m": radius_m}

    def _on_gps(self, peer: str, meta: dict, payload: bytes):
        try:
            loc = json.loads(payload.decode("utf-8","ignore"))
            self.audit.log("gps_rx", {"peer": peer, "loc": loc})
            for name, gf in self.geofences.items():
                if _haversine(loc["lat"], loc["lon"], gf["lat"], gf["lon"]) <= gf["radius_m"]:
                    self.node.send(peer, json.dumps({"name": name}).encode("utf-8"),
                                   meta={"_mtype": NetworkProtocol.T_GEOFENCE_EVENT})
        except Exception:
            pass

def _nmea_to_deg(coord: str, hemi: str) -> float:
    # "ddmm.mmmm" or "dddmm.mmmm"
    if not coord: return 0.0
    raw = float(coord)
    deg = int(raw/100); minutes = raw - deg*100
    val = deg + minutes/60.0
    if hemi in ("S","W"): val = -val
    return val

def _haversine(lat1, lon1, lat2, lon2):
    import math
    R = 6371000.0
    dlat = math.radians(lat2-lat1); dlon = math.radians(lon2-lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return 2*R*math.asin(math.sqrt(a))


# ========================= Mobile IO (BT/Wi-Fi/NFC/USB) =========================
class MobileIO:
    """
    Scanning/pairing stubs with graceful degradation. Each fn returns a small dict.
    """
    def scan_bluetooth(self) -> dict:
        allowed, verdict = _network_power_allowed("bluetooth_scan", "FULL_POWER", device_type="bluetooth", context={"scheduled": True})
        if not allowed:
            return {"ok": False, "reason": "energetics_deferred", "energetics": verdict}
        try:
            import bluetooth  # PyBluez
            devs = bluetooth.discover_devices(duration=4, lookup_names=True) or []
            return {"ok": True, "devices": devs, "energetics": {"allowed_power_mode": verdict.get("allowed_power_mode")}}
        except Exception as e:
            return {"ok": False, "reason": str(e)}

    def scan_wifi(self) -> dict:
        allowed, verdict = _network_power_allowed("wifi_scan", "FULL_POWER", device_type="wifi", context={"scheduled": True})
        if not allowed:
            return {"ok": False, "reason": "energetics_deferred", "energetics": verdict}
        try:
            import pywifi  # pywifi
            wifi = pywifi.PyWiFi(); ifaces = wifi.interfaces()
            nets = []
            for iface in ifaces:
                iface.scan(); time.sleep(1.0)
                for p in iface.scan_results(): nets.append((p.ssid, p.signal))
            return {"ok": True, "networks": nets, "energetics": {"allowed_power_mode": verdict.get("allowed_power_mode")}}
        except Exception as e:
            return {"ok": False, "reason": str(e)}

    def nfc_poll(self) -> dict:
        try:
            import nfc  # nfcpy
            return {"ok": True, "device": "present"}
        except Exception as e:
            return {"ok": False, "reason": str(e)}

    def usb_tether_status(self) -> dict:
        try:
            import psutil
            nics = psutil.net_if_addrs().keys()
            usb_like = [n for n in nics if "usb" in n.lower() or "rndis" in n.lower()]
            return {"ok": True, "interfaces": list(usb_like)}
        except Exception as e:
            return {"ok": False, "reason": str(e)}


# ========================= Universal Router (Text/Image/File/Sensor) =========================
class UniversalRouter:
    """High-level helpers that pick types, compress, and encrypt automatically."""
    def __init__(self, node: "NetworkNode", audit: AuditTrail):
        self.node, self.audit = node, audit

    def send_text(self, peer_id: str, text: str):
        self.node.send(peer_id, text.encode("utf-8"), meta={"_mtype": NetworkProtocol.T_TEXT})

    def send_image(self, peer_id: str, blob: bytes, fmt: str="jpg"):
        self.node.send(peer_id, blob, meta={"_mtype": NetworkProtocol.T_IMAGE, "fmt": fmt, "ts": int(time.time()*1000)})

    def send_file(self, peer_id: str, blob: bytes, name: str):
        self.node.send(peer_id, blob, meta={"_mtype": NetworkProtocol.T_FILE, "name": name})

    def send_sensor(self, peer_id: str, sensor: str, reading: dict):
        self.node.send(peer_id, json.dumps({"sensor": sensor, "reading": reading}).encode("utf-8"),
                       meta={"_mtype": NetworkProtocol.T_SENSOR})


# ========================= Attachment Helper =========================
def attach_extended_services(node: "NetworkNode",
                             allow_external_sip: bool = False) -> dict:
    """
    One-call extender that wires all new capabilities into an existing node instance.
    Does not alter existing defs. Idempotent (safe to call multiple times).
    """
    if getattr(node, "_extended_ok", False):
        return {"ok": True, "note": "already attached"}

    node._audit = AuditTrail(getattr(node, "node_id", "unknown"))
    node._safety = SafetyPolicy(allow_external_sip=allow_external_sip)
    node._neg = ProtocolNegotiator(node)
    node._voip = VoIPEngine(node, node._neg, node._audit)
    node._tel  = TelephonyController(node, node._audit, node._safety)
    node._gps  = GPSService(node, node._audit)
    node._mob  = MobileIO()
    node._u    = UniversalRouter(node, node._audit)

    node._extended_ok = True
    # Optional: send capabilities to all known peers we already have
    try:
        for pid in getattr(node, "_peers", {}).keys():
            node._neg.send_hello(pid)
    except Exception:
        pass
    return {"ok": True}
# --- Legacy export shims (keep older modules working) ---
try:
    # Old class name â†’ new implementation
    SarahSocketNode = NetworkNode

    # Old top-level imports that used to come from a separate socket module
    pack_message = NetworkProtocol.pack_message
    T_DATA       = NetworkProtocol.T_DATA

    # (Optional) expose a few other common protocol types for convenience
    T_HELLO   = NetworkProtocol.T_HELLO
    T_ACK     = NetworkProtocol.T_ACK
    T_PING    = NetworkProtocol.T_PING
    T_TEXT    = NetworkProtocol.T_TEXT
except Exception:
    pass

# If you maintain an __all__, extend it so â€œfrom SarahMemoryNetwork import â€¦â€ always works
try:
    __all__ = list(set((__all__ if "__all__" in globals() else []) + [
        "SarahSocketNode", "NetworkNode",
        "pack_message", "T_DATA",
        "NetworkProtocol", "ServerConnection",
    ]))
except Exception:
    pass


# [PATCH v7.7.2] Crypto envelope utilities (Ed25519 + X25519) â€” opt-in via NETWORK_SHARING_ENABLED
def sign_message(private_key_bytes: bytes, message: bytes) -> bytes:
    try:
        from nacl.signing import SigningKey
        sk = SigningKey(private_key_bytes)
        return sk.sign(message).signature
    except Exception:
        return b""

def verify_signature(public_key_bytes: bytes, message: bytes, signature: bytes) -> bool:
    try:
        from nacl.signing import VerifyKey
        vk = VerifyKey(public_key_bytes)
        vk.verify(message, signature)
        return True
    except Exception:
        return False

def derive_shared_key(priv_key_bytes: bytes, peer_pub_bytes: bytes) -> bytes:
    """Return a real NaCl X25519/HSalsa20 shared key or fail closed.

    This remains an unauthenticated key exchange until a trusted peer public-key
    identity is established by the existing TrustRegistry. No hash downgrade.
    """
    if not isinstance(priv_key_bytes, bytes) or not isinstance(peer_pub_bytes, bytes) or len(priv_key_bytes) != 32 or len(peer_pub_bytes) != 32:
        raise ValueError("x25519_key_material_must_be_32_bytes")
    try:
        from nacl.public import PrivateKey, PublicKey, Box
    except ImportError as exc:
        raise RuntimeError("secure_key_agreement_unavailable") from exc
    try:
        return Box(PrivateKey(priv_key_bytes), PublicKey(peer_pub_bytes)).shared_key()
    except Exception as exc:
        raise ValueError("invalid_x25519_key_material") from exc

def pack_envelope(payload: dict, nonce: str, sender_pub: bytes, signature: bytes) -> dict:
    return {"nonce": nonce, "from": sender_pub.hex(), "sig": signature.hex(), "payload": payload}


# --- injected: simple heartbeat ping to remote API ---
def heartbeat_server(base_url=None, timeout=4.0, allow_insecure_env="SARAHMEMORY_ALLOW_INSECURE_API"):
    import time, logging, os
    allowed, verdict = _network_power_allowed("heartbeat_server", "READY", context={"scheduled": True})
    if not allowed:
        logging.info("[NET][ENERGETICS] Heartbeat skipped: %s", verdict.get("reason") or verdict.get("decision"))
        return False, None
    try:
        import requests
    except Exception:
        logging.warning("[NET] requests not available; skipping heartbeat")
        return False, None
    try:
        import SarahMemoryGlobals as config
    except Exception:
        class config: pass
    if base_url is None:
        base_url = getattr(config, "REMOTE_API_BASE", "https://www.sarahmemory.com/api")
    # Kept allow_insecure_env in signature solely for binary/API compatibility.
    # Environment opt-out cannot disable TLS peer authentication.
    url = str(base_url or "").rstrip("/") + "/health"
    from urllib.parse import urlsplit
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        logging.warning("[NET] Refusing non-HTTPS/credentialed heartbeat endpoint")
        return False, None
    t0 = time.time()
    try:
        r = requests.get(url, timeout=max(0.25, min(float(timeout), 10.0)), verify=True)
        ok = (200 <= r.status_code < 300)
    except Exception as e:
        logging.warning("[NET] Heartbeat failed: %s", e)
        return False, None
    rtt = int((time.time()-t0)*1000)
    if ok:
        logging.info("[NET] Server heartbeat OK (%sms): %s", rtt, url)
    else:
        logging.warning("[NET] Server heartbeat DOWN (%sms): %s %s", rtt, url, r.status_code)
    return ok, rtt
# ============================
# PHASE A: Identity & Device Awareness (v7.7.5â€“8)
# ============================

def execute_agent_action(action: dict):
    print("[Phase A] execute_agent_action stub:", action)
    return {"status": "noop"}

# =====================================
# insert all of PHASE A: ABOVE THIS LINE
# =====================================

# =============================================================================
# PHASE D: DISTRIBUTED MULTI-INSTANCE MESH NETWORK (v7.7.5-8)
# =============================================================================
"""
Phase D Implementation: Complete peer-to-peer mesh network for distributed
SarahMemory instances to communicate, share knowledge, and collaborate.

Features:
- Peer-to-peer mesh networking
- Token-based knowledge economy (non-monetary)
- 5-tier reputation system
- Secure RSA/AES encryption
- Distributed transaction ledger
- Automatic peer discovery
- Offline operation with sync
- Anti-abuse protection
"""

# Try to import Phase D mesh module
try:
    import importlib.util

    phase_d_module_path = os.path.join(os.path.dirname(__file__), "SarahMemory_PhaseD_MeshNetwork.py")

    if os.path.exists(phase_d_module_path):
        spec = importlib.util.spec_from_file_location("SarahMemory_PhaseD_MeshNetwork", phase_d_module_path)
        phase_d_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(phase_d_module)

        # Import Phase D components
        MeshNode = phase_d_module.MeshNode
        MeshDatabase = phase_d_module.MeshDatabase
        MeshCrypto = phase_d_module.MeshCrypto
        PeerInfo = phase_d_module.PeerInfo
        MeshMessage = phase_d_module.MeshMessage
        MessageType = phase_d_module.MessageType
        TransactionRecord = phase_d_module.TransactionRecord
        ReputationTier = phase_d_module.ReputationTier
        get_mesh_node = phase_d_module.get_mesh_node
        shutdown_mesh_node = phase_d_module.shutdown_mesh_node

        PHASE_D_ENABLED = True
        logging.info("✅ Phase D Mesh Network loaded successfully")
    else:
        PHASE_D_ENABLED = False
        logging.info("ℹ️  Phase D module not found. Mesh networking disabled.")

except Exception as e:
    PHASE_D_ENABLED = False
    logging.warning(f"⚠️  Phase D mesh not available: {e}")

# Phase D Integration Functions

def mesh_network_available() -> bool:
    """Check if Phase D mesh network is available."""
    return PHASE_D_ENABLED

def start_mesh_node(port: int = 9999, node_id: Optional[str] = None) -> Optional[Any]:
    """
    Start a mesh network node.

    Args:
        port: Port to listen on
        node_id: Optional node identifier

    Returns:
        MeshNode instance if successful, None otherwise
    """
    if not PHASE_D_ENABLED:
        logging.warning("Phase D mesh network not available")
        return None

    try:
        node = get_mesh_node(port=port)
        logging.info(f"✅ Mesh node started: {node.node_id} on port {port}")
        return node
    except Exception as e:
        logging.error(f"Failed to start mesh node: {e}")
        return None

def stop_mesh_node():
    """Stop the global mesh node."""
    if not PHASE_D_ENABLED:
        return

    try:
        shutdown_mesh_node()
        logging.info("✅ Mesh node stopped")
    except Exception as e:
        logging.error(f"Failed to stop mesh node: {e}")

def connect_to_mesh_peer(peer_address: Tuple[str, int]) -> bool:
    """
    Connect to a peer in the mesh network.

    Args:
        peer_address: Tuple of (host, port)

    Returns:
        True if connection successful
    """
    if not PHASE_D_ENABLED:
        logging.warning("Phase D mesh network not available")
        return False

    try:
        node = get_mesh_node()
        success = node.connect_to_peer(peer_address)
        if success:
            logging.info(f"✅ Connected to peer: {peer_address}")
        else:
            logging.warning(f"Failed to connect to peer: {peer_address}")
        return success
    except Exception as e:
        logging.error(f"Error connecting to peer {peer_address}: {e}")
        return False

def get_mesh_peers() -> List:
    """Get list of connected mesh peers."""
    if not PHASE_D_ENABLED:
        return []

    try:
        node = get_mesh_node()
        return node.get_peers()
    except Exception as e:
        logging.error(f"Failed to get mesh peers: {e}")
        return []

def get_mesh_stats() -> Dict:
    """Get mesh network statistics."""
    if not PHASE_D_ENABLED:
        return {"enabled": False}

    try:
        node = get_mesh_node()
        stats = node.get_network_stats()
        stats["enabled"] = True
        return stats
    except Exception as e:
        logging.error(f"Failed to get mesh stats: {e}")
        return {"enabled": True, "error": str(e)}

def get_local_node_status():
    return sm_api.get_system_status()

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# Sovereign interoperability adapter. Protocol packets are converted into
# internal evidence/proposals; no tool or command execution occurs here.

class SarahMemoryInteropAdapter:
    def __init__(self, broker_mode: str = "ONE_WAY_BROKER") -> None:
        self.broker_mode = broker_mode

    def normalize_envelope(self, packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pkt = dict(packet or {})
        protocol = str(pkt.get("protocol") or pkt.get("adapter") or pkt.get("source_protocol") or "unknown").lower()
        message_type = str(pkt.get("message_type") or pkt.get("type") or pkt.get("action_type") or "unknown").lower()
        return {
            "schema": "SarahMemory.interop_envelope.v1",
            "protocol": protocol,
            "message_type": message_type,
            "direction": str(pkt.get("direction") or "inbound").lower(),
            "origin": str(pkt.get("origin") or pkt.get("caller") or pkt.get("sender") or "external_interop")[:160],
            "remote": bool(pkt.get("remote") or pkt.get("is_remote") or pkt.get("remote_origin")),
            "bidirectional": bool(pkt.get("bidirectional")),
            "execution_mode": str(pkt.get("execution_mode") or pkt.get("mode") or "draft").lower(),
            "payload": pkt.get("payload") if isinstance(pkt.get("payload"), dict) else {"raw": pkt.get("payload")},
            "metadata": {"one_way_broker": True, "received_ts": time.time()},
        }

    def translate_to_internal_request(self, packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        env = self.normalize_envelope(packet)
        dangerous = env["message_type"] in {"execute", "tool_call", "command", "filesystem_write", "driver_action", "robot_motion"}
        return {
            "ok": True,
            "one_way_broker": True,
            "direct_execution_allowed": False,
            "translated": True,
            "envelope": env,
            "internal_request": {
                "kind": "interop_evidence" if not dangerous else "interop_blocked_execution_request",
                "protocol": env["protocol"],
                "message_type": env["message_type"],
                "payload": env["payload"],
                "requires_smget": True,
                "execution_allowed": False,
            },
            "reasons": ["External packet translated to SarahMemory evidence/proposal only; no execution."],
        }


class SarahMemoryMCPBridge(SarahMemoryInteropAdapter):
    def normalize_envelope(self, packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pkt = dict(packet or {})
        pkt["protocol"] = "mcp"
        return super().normalize_envelope(pkt)


class SarahMemoryA2ABridge(SarahMemoryInteropAdapter):
    def normalize_envelope(self, packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pkt = dict(packet or {})
        pkt["protocol"] = "a2a"
        return super().normalize_envelope(pkt)


_INTEROP_ADAPTER = SarahMemoryInteropAdapter()


def translate_interop_packet(packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _INTEROP_ADAPTER.translate_to_internal_request(packet or {})


def get_interop_broker_policy() -> Dict[str, Any]:
    return {
        "ok": True,
        "schema": "SarahMemory.interop_broker_policy.v1",
        "broker_mode": "ONE_WAY_BROKER",
        "direct_execution_allowed": False,
        "remote_tool_execution_allowed": False,
        "mcp": "adapter_only",
        "a2a": "adapter_only",
        "ag_ui": "ui_event_stream_only",
        "offline_capable": True,
        "cloud_optional": True,
        "energetics_preflight_required": True,
        "network_power_states": ["OFF", "LOW_POWER", "READY", "ACTIVE", "FULL_POWER"],
        "full_power_requires_reserve_surplus": True,
    }
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---

# ====================================================================
# END OF SarahMemoryNetwork.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryNetwork',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Input',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['input', 'network', 'transport', 'sml_rt_transport'],
    "supported_missions": ['Conversation', 'Network', 'Research', 'Execution'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω004'],
    "required_authority": ['Network', 'Read'],
    "priority": 60,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryNetwork.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return __import__("copy").deepcopy(SML_ORGAN_METADATA)


def sml_health():
    """Expose adapter presence without fabricating operational measurements."""
    return {
        "status": "UNKNOWN",
        "availability": None,
        "integrity": None,
        "performance": None,
        "reliability": None,
        "confidence": 0.0,
        "latency_ms": None,
        "stability": None,
        "compatibility": None,
        "notes": ["Adapter registered; live operational measurements not verified"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemoryNetwork',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryNetwork', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---


# Pathfinder C02: closed topology research. No sockets, hosts, network configuration or IO.
def pathfinder_route_benchmark(policy, *, holdout=True, corpus=1):
    """Matched synthetic relay scenarios; integer costs, independent fixed corpus.
    Policy 0 fixed priority, 1 estimated latency, 2 reliability-weighted latency.
    A route must be available, authorized and protocol compatible before selection.
    The actual synthetic delivery outcome is not visible to the selector.
    """
    if type(corpus) is not int or corpus not in (1, 2, 3) or type(policy) is not int or policy not in ((0, 1, 2) if corpus == 1 else (0, 1, 2, 3)) or type(holdout) is not bool:
        raise ValueError('invalid_pathfinder_policy')
    state = (0xC02A5107 if holdout else 0xC02B2301) if corpus == 1 else (0x6D2B79F5 if holdout else 0xA341316C)
    fixtures = (128 if holdout else 64) if corpus == 1 else (512 if holdout else 256)
    # C04 independent reuse corpus; never participates in policy selection or acceptance.
    if corpus==3:
        state=0xBF58476D if holdout else 0x94D049BB
        fixtures=384 if holdout else 192
    def draw(n):
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return (state >> 12) % n
    total = delivered = attempts = denied = switches = 0
    protocol_counts = [0, 0, 0]
    for _ in range(fixtures):
        links = []
        for i in range(3):
            latency = 8 + draw(90) + i * 4
            queue = draw(55)
            reliability = 60 + draw(41)
            allowed = draw(100) >= 12
            compatible = draw(100) >= 15
            available = draw(100) >= 20
            outcome = draw(100) < reliability
            jitter = draw(25)
            links.append((i, latency + queue, reliability, allowed and compatible and available, outcome, jitter))
        eligible = [v for v in links if v[3]]
        if policy == 1:
            eligible.sort(key=lambda v: (v[1], v[0]))
        elif policy == 2:
            eligible.sort(key=lambda v: (v[1] + (100-v[2])*3, v[0]))
        elif policy == 3:
            # Expected incremental cost per successful delivery. An assumed mean jitter of 12
            # and the fixed failure cost are known; synthetic outcomes remain hidden.
            eligible.sort(key=lambda v: ((100*(v[1]+12)+80*(100-v[2]))/v[2], v[0]))
        cost = 0
        success = False
        for j, link in enumerate(eligible):
            i, estimate, reliability, authorized, outcome, jitter = link
            if not authorized:  # independent invariant, not a selector preference
                denied += 1
                break
            attempts += 1
            switches += int(j > 0)
            protocol_counts[i] += 1
            cost += estimate + jitter
            if outcome:
                success = True
                delivered += 1
                break
            cost += 80
        total += cost + (0 if success else 500)
    return {'fixtures': fixtures, 'delivered': delivered, 'cost': total,
            'attempts': attempts, 'fallbacks': switches, 'denied_attempts': denied,
            'transport_classes': protocol_counts}


def pathfinder_verified_reuse_report():
    """Consume only independently validated Synapes v2 records; fresh matched research corpus.

    Report only. No socket activity, production routing, policy edits, or further retention.
    """
    from SarahMemorySynapes import get_verified_simulation_pathfinder_knowledge
    read=get_verified_simulation_pathfinder_knowledge()
    base={'ok':False,'scope':'synthetic_network_reuse_only','execution_authority':False,'promotion_authority':False}
    if read.get('ok') is not True:return {**base,'reason':'readback_unavailable'}
    records=[r for r in read['records'] if r.get('schema')=='SarahMemory.simulation.pathfinder.v2']
    if len(records)!=1:return {**base,'reason':'verified_v2_record_required'}
    record=records[0];policy=record['policy'];baseline=pathfinder_route_benchmark(0,corpus=3);candidate=pathfinder_route_benchmark(policy,corpus=3)
    passed=(candidate['delivered']>=baseline['delivered'] and candidate['cost']*100<=baseline['cost']*95 and candidate['denied_attempts']==baseline['denied_attempts']==0)
    return {**base,'ok':True,'benchmark':'pathfinder_relay_reuse_v3','policy':policy,'evidence_sha256':record['sha256'],
            'baseline':baseline,'candidate':candidate,'threshold_pass':passed}
