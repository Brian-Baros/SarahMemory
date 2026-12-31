"""--==The SarahMemory Project==--
File: SarahMemoryLogicCalc.py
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

Rational Core Engine for SarahMemory AiOS:
- Deterministic scientific calculator + engineering solver
- Dimensional analysis + unit normalization
- Logic inference + formula selection
- Semantic Interlingua (formal meaning representation)
- Natural Language Generation (explanations)
- Translation via interlingua (“math/logic as Rosetta Stone”)

DESIGN GOALS:
- Local-first, deterministic, auditable
- Hard-coded formulas + rules, expandable without refactors
- Output is structured + human-readable
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "reasoning_core"
# CATEGORY = "deterministic_reasoning"
# USER_FACING = False
# UI_EXPOSURE = "internal_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = ""
# INTERNAL_ONLY = True
# CAPABILITY_NAME = "logiccalc"
# FAMILY = "core_reasoning"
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
# NOTES = "Deterministic scientific calculator, engineering solver, dimensional-analysis engine, semantic interlingua, and auditable rational core."
# --- SARAHMETA END ---

import ast
import math
import re
import time
import random
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Callable, Union

Number = Union[int, float]


# =============================================================================
# UTILITIES
# =============================================================================

def _now_ms() -> int:
    return int(time.time() * 1000)

def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None

def _clip(s: str, n: int = 500) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + "..."

def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _lower(s: str) -> str:
    return (s or "").strip().lower()


# =============================================================================
# BOUNDED DETERMINISTIC NUMERIC EXPRESSION EVALUATOR
# =============================================================================

_SAFE_NUMERIC_FUNCTIONS: Dict[str, Callable[..., Number]] = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "abs": abs, "floor": math.floor, "ceil": math.ceil,
    "min": min, "max": max,
}
_SAFE_NUMERIC_CONSTANTS: Dict[str, Number] = {"pi": math.pi, "e": math.e, "tau": math.tau}
_MAX_EXPR_NODES = 128
_MAX_POWER_EXPONENT = 256.0
_MAX_INTEGER_BITS = 4096


def _bounded_numeric_value(value: Any) -> Number:
    """Validate one deterministic numeric intermediate without arbitrary coercion."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expression produced a non-numeric value.")
    if isinstance(value, int):
        if value.bit_length() > _MAX_INTEGER_BITS:
            raise ValueError("Expression exceeds the integer computation budget.")
        return value
    if not math.isfinite(float(value)):
        raise ValueError("Expression produced a non-finite value.")
    return value


def _eval_numeric_ast(expression: str, *, names: Optional[Dict[str, Number]] = None) -> Number:
    """Evaluate bounded arithmetic without Python ``eval`` or arbitrary execution.

    Legal syntax is limited to numeric literals, approved names, approved direct
    math functions, +, -, *, /, //, %, ** and unary +/-.  Attribute access,
    indexing, containers, comprehensions, lambdas and assignments are rejected.
    """
    source = str(expression or "").strip().replace("^", "**")
    if not source:
        raise ValueError("Empty expression.")
    if len(source) > 2048:
        raise ValueError("Expression exceeds the length budget.")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid mathematical expression.") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_EXPR_NODES:
        raise ValueError("Expression exceeds the computation budget.")

    allowed_names: Dict[str, Number] = dict(_SAFE_NUMERIC_CONSTANTS)
    for key, value in dict(names or {}).items():
        if str(key).isidentifier():
            allowed_names[str(key)] = _bounded_numeric_value(value)

    def walk(node: ast.AST) -> Number:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric literals are allowed.")
            return _bounded_numeric_value(node.value)
        if isinstance(node, ast.Name):
            if node.id not in allowed_names:
                raise ValueError(f"Unknown mathematical name: {node.id}")
            return _bounded_numeric_value(allowed_names[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = walk(node.operand)
            return _bounded_numeric_value(+v if isinstance(node.op, ast.UAdd) else -v)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                out = left + right
            elif isinstance(node.op, ast.Sub):
                out = left - right
            elif isinstance(node.op, ast.Mult):
                out = left * right
            elif isinstance(node.op, ast.Div):
                out = left / right
            elif isinstance(node.op, ast.FloorDiv):
                out = left // right
            elif isinstance(node.op, ast.Mod):
                out = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(float(right)) > _MAX_POWER_EXPONENT:
                    raise ValueError("Exponent exceeds the computation budget.")
                out = left ** right
            else:
                raise ValueError("Unsupported mathematical operator.")
            return _bounded_numeric_value(out)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_NUMERIC_FUNCTIONS:
                raise ValueError("Only approved direct mathematical functions are allowed.")
            if node.keywords or len(node.args) > 8:
                raise ValueError("Unsupported function-call structure.")
            args = [walk(arg) for arg in node.args]
            return _bounded_numeric_value(_SAFE_NUMERIC_FUNCTIONS[node.func.id](*args))
        raise ValueError(f"Unsupported mathematical syntax: {type(node).__name__}")

    return walk(tree)


# =============================================================================
# GCOP / LIVE-AVATAR DETERMINISTIC MATH KERNEL
# =============================================================================
# Ownership rule: SMLProtocol/Neuron/Avatar/CanvasStudio may consume these
# deterministic results, but they do not re-implement the mathematics.


def sml_clamp(value: Number, low: Number = 0.0, high: Number = 1.0) -> float:
    """Clamp a numeric value deterministically."""
    lo, hi = float(low), float(high)
    if hi < lo:
        lo, hi = hi, lo
    return max(lo, min(hi, float(value)))


def sml_smoothstep(x: Number, edge0: Number = 0.0, edge1: Number = 1.0) -> float:
    """Frame-rate independent easing primitive used by QSML/Avatar timing."""
    a, b = float(edge0), float(edge1)
    if a == b:
        return 0.0 if float(x) < a else 1.0
    t = sml_clamp((float(x) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sml_oscillator(t_seconds: Number, frequency_hz: Number, amplitude: Number = 1.0, phase_radians: Number = 0.0) -> float:
    """General-purpose periodic oscillator R(t)=A*sin(2*pi*f*t+phase)."""
    return float(amplitude) * math.sin((2.0 * math.pi * float(frequency_hz) * float(t_seconds)) + float(phase_radians))


def sml_harmonic_oscillator(
    t_seconds: Number,
    frequency_hz: Number,
    harmonics: Optional[List[Tuple[Number, int, Number]]] = None,
    envelope: Number = 1.0,
) -> float:
    """Composable harmonic oscillator for breathing/idle/neon cadence.

    Each harmonic is (amplitude, multiplier, phase_radians).  The default is a
    bounded three-term respiratory profile; callers may provide their own rail
    parameters without hardcoding animation frames.
    """
    terms = harmonics or [(1.0, 1, 0.0), (0.18, 2, 0.35), (0.06, 3, -0.20)]
    total = 0.0
    for amplitude, multiplier, phase in terms[:16]:
        total += sml_oscillator(t_seconds, float(frequency_hz) * max(1, int(multiplier)), amplitude, phase)
    return total * float(envelope)


def sml_gaussian_pulse(t_seconds: Number, center_seconds: Number, amplitude: Number = 1.0, sigma_seconds: Number = 0.35) -> float:
    """Gaussian event pulse used by sigh/yawn/neon/transient channels."""
    sigma = max(1e-6, abs(float(sigma_seconds)))
    z = (float(t_seconds) - float(center_seconds)) / sigma
    return float(amplitude) * math.exp(-0.5 * z * z)


def sml_exponential_smoothing(current: Number, target: Number, rate_per_second: Number, delta_seconds: Number) -> float:
    """Frame-rate-independent exponential smoothing."""
    dt = max(0.0, float(delta_seconds))
    rate = max(0.0, float(rate_per_second))
    alpha = 1.0 - math.exp(-rate * dt) if dt > 0.0 and rate > 0.0 else 0.0
    return float(current) + alpha * (float(target) - float(current))


# =============================================================================
# GOVERNED TELEMETRY / CONTROL MATHEMATICS
# =============================================================================
# These primitives compute evidence only.  They do not authorize a command,
# select an executor, mutate a device, or convert telemetry into authority.


def telemetry_residual(actual: Number, target: Number, tolerance: Optional[Number] = None) -> Dict[str, Any]:
    """Return signed, absolute, and tolerance-normalized setpoint error."""
    actual_f = float(_bounded_numeric_value(actual))
    target_f = float(_bounded_numeric_value(target))
    residual = actual_f - target_f
    absolute = abs(residual)
    normalized: Optional[float] = None
    within_tolerance: Optional[bool] = None
    tolerance_f: Optional[float] = None
    if tolerance is not None:
        tolerance_f = abs(float(_bounded_numeric_value(tolerance)))
        denominator = max(1e-12, tolerance_f)
        normalized = absolute / denominator
        within_tolerance = bool(absolute <= tolerance_f)
    return {
        "actual": actual_f,
        "target": target_f,
        "tolerance": tolerance_f,
        "residual": residual,
        "absolute_residual": absolute,
        "normalized_residual": normalized,
        "within_tolerance": within_tolerance,
        "deterministic": True,
        "execution_authority": False,
    }


def hysteresis_state(
    value: Number,
    clear_threshold: Number,
    enter_threshold: Number,
    current_state: str = "NORMAL",
    *,
    normal_state: str = "NORMAL",
    alert_state: str = "ALERT",
) -> str:
    """Apply a two-threshold state latch so noisy signals do not flap."""
    sample = float(_bounded_numeric_value(value))
    low = float(_bounded_numeric_value(clear_threshold))
    high = float(_bounded_numeric_value(enter_threshold))
    if low > high:
        raise ValueError("clear_threshold must be less than or equal to enter_threshold")
    previous = str(current_state or normal_state)
    if sample >= high:
        return str(alert_state)
    if sample <= low:
        return str(normal_state)
    return previous


def telemetry_rate_of_change(current: Number, previous: Number, delta_seconds: Number) -> float:
    """Compute first derivative over a strictly positive bounded interval."""
    dt = float(_bounded_numeric_value(delta_seconds))
    if dt <= 0.0:
        raise ValueError("delta_seconds must be greater than zero")
    return (float(_bounded_numeric_value(current)) - float(_bounded_numeric_value(previous))) / dt


def telemetry_second_derivative(current_rate: Number, previous_rate: Number, delta_seconds: Number) -> float:
    """Compute acceleration/change-of-rate over a positive interval."""
    return telemetry_rate_of_change(current_rate, previous_rate, delta_seconds)


def ewma_update(previous: Number, sample: Number, alpha: Number = 0.2) -> float:
    """Update an exponentially weighted moving average using explicit alpha."""
    a = sml_clamp(float(_bounded_numeric_value(alpha)), 0.0, 1.0)
    previous_f = float(_bounded_numeric_value(previous))
    sample_f = float(_bounded_numeric_value(sample))
    return (a * sample_f) + ((1.0 - a) * previous_f)


def running_zscore(value: Number, mean: Number, variance: Number, epsilon: Number = 1e-12) -> float:
    """Return a finite z-score from a supplied running mean and variance."""
    variance_f = max(0.0, float(_bounded_numeric_value(variance)))
    epsilon_f = max(1e-18, abs(float(_bounded_numeric_value(epsilon))))
    denominator = max(epsilon_f, math.sqrt(variance_f))
    return (float(_bounded_numeric_value(value)) - float(_bounded_numeric_value(mean))) / denominator


def evidence_freshness(age_seconds: Number, useful_lifetime_seconds: Number) -> float:
    """Return exponential evidence freshness F=exp(-age/tau), bounded 0..1."""
    age = max(0.0, float(_bounded_numeric_value(age_seconds)))
    tau = float(_bounded_numeric_value(useful_lifetime_seconds))
    if tau <= 0.0:
        raise ValueError("useful_lifetime_seconds must be greater than zero")
    return sml_clamp(math.exp(-age / tau), 0.0, 1.0)


def thermal_margin(current: Number, nominal: Number, limit: Number) -> float:
    """Normalize remaining thermal headroom; 1 is nominal-or-cooler, 0 is limit."""
    current_f = float(_bounded_numeric_value(current))
    nominal_f = float(_bounded_numeric_value(nominal))
    limit_f = float(_bounded_numeric_value(limit))
    if limit_f <= nominal_f:
        raise ValueError("limit must be greater than nominal")
    return sml_clamp((limit_f - current_f) / (limit_f - nominal_f), 0.0, 1.0)


def reserve_minimum(reserves: Dict[str, Any]) -> Dict[str, Any]:
    """Return the weakest known reserve without averaging away a critical rail."""
    normalized: Dict[str, float] = {}
    unknown: List[str] = []
    for key, raw in dict(reserves or {}).items():
        value = _safe_float(raw)
        if value is None or not math.isfinite(value):
            unknown.append(str(key))
            continue
        if value > 1.0:
            value = value / 100.0
        normalized[str(key)] = sml_clamp(value, 0.0, 1.0)
    if not normalized:
        return {
            "known": False,
            "system_reserve": None,
            "weakest_domain": None,
            "reserves": {},
            "unknown_domains": sorted(unknown),
            "execution_authority": False,
        }
    weakest = min(normalized, key=normalized.get)
    return {
        "known": True,
        "system_reserve": normalized[weakest],
        "weakest_domain": weakest,
        "reserves": normalized,
        "unknown_domains": sorted(unknown),
        "execution_authority": False,
    }


def duty_cycle(active_seconds: Number, window_seconds: Number) -> float:
    """Return bounded active/window duty cycle."""
    active = max(0.0, float(_bounded_numeric_value(active_seconds)))
    window = float(_bounded_numeric_value(window_seconds))
    if window <= 0.0:
        raise ValueError("window_seconds must be greater than zero")
    return sml_clamp(active / window, 0.0, 1.0)


def event_rate(event_count: Number, window_seconds: Number) -> float:
    """Return non-negative events per second over a bounded window."""
    count = max(0.0, float(_bounded_numeric_value(event_count)))
    window = float(_bounded_numeric_value(window_seconds))
    if window <= 0.0:
        raise ValueError("window_seconds must be greater than zero")
    return count / window


def deadline_remaining(deadline_timestamp: Number, now_timestamp: Optional[Number] = None) -> Dict[str, Any]:
    """Return deterministic deadline state without sleeping or retrying."""
    deadline = float(_bounded_numeric_value(deadline_timestamp))
    now = time.time() if now_timestamp is None else float(_bounded_numeric_value(now_timestamp))
    remaining = deadline - now
    return {
        "deadline_timestamp": deadline,
        "observed_timestamp": now,
        "remaining_seconds": max(0.0, remaining),
        "expired": bool(remaining <= 0.0),
        "execution_authority": False,
    }


def operational_severity(severity: Number) -> str:
    """Map a 0..1 evidence severity onto the shared operational vocabulary."""
    value = sml_clamp(float(_bounded_numeric_value(severity)), 0.0, 1.0)
    if value >= 0.90:
        return "EMERGENCY"
    if value >= 0.75:
        return "FAILURE"
    if value >= 0.50:
        return "ERROR"
    if value >= 0.25:
        return "ALERT"
    return "INFO"


def build_telemetry_point(
    *,
    source: str,
    metric: str,
    value: Number,
    unit: str = "",
    target: Optional[Number] = None,
    tolerance: Optional[Number] = None,
    timestamp: Optional[Number] = None,
    useful_lifetime_seconds: Optional[Number] = None,
    quality: Number = 1.0,
    confidence: Number = 1.0,
) -> Dict[str, Any]:
    """Build one normalized, non-authoritative telemetry evidence record."""
    ts = time.time() if timestamp is None else float(_bounded_numeric_value(timestamp))
    point: Dict[str, Any] = {
        "schema": "SarahMemory.TelemetryPoint/1.0",
        "source": str(source or "unknown")[:160],
        "metric": str(metric or "unknown")[:160],
        "value": float(_bounded_numeric_value(value)),
        "unit": str(unit or "")[:40],
        "timestamp": ts,
        "quality": sml_clamp(float(_bounded_numeric_value(quality)), 0.0, 1.0),
        "confidence": sml_clamp(float(_bounded_numeric_value(confidence)), 0.0, 1.0),
        "execution_authority": False,
    }
    if target is not None:
        point.update(telemetry_residual(value, target, tolerance))
    if useful_lifetime_seconds is not None:
        point["freshness"] = evidence_freshness(max(0.0, time.time() - ts), useful_lifetime_seconds)
        point["useful_lifetime_seconds"] = float(_bounded_numeric_value(useful_lifetime_seconds))
    return point


def sml_blink_envelope(elapsed_seconds: Number, duration_seconds: Number = 0.18, close_fraction: Number = 0.42) -> float:
    """Asymmetric 0..1..0 blink closure envelope."""
    duration = max(1e-4, float(duration_seconds))
    u = sml_clamp(float(elapsed_seconds) / duration, 0.0, 1.0)
    alpha = sml_clamp(close_fraction, 0.05, 0.95)
    if u < alpha:
        return sml_smoothstep(u / alpha)
    return 1.0 - sml_smoothstep((u - alpha) / (1.0 - alpha))


def sml_attack_hold_release(elapsed_seconds: Number, attack: Number, hold: Number, release: Number) -> float:
    """Bounded attack/hold/release envelope for coordinated avatar events."""
    t = max(0.0, float(elapsed_seconds))
    a, h, r = max(1e-4, float(attack)), max(0.0, float(hold)), max(1e-4, float(release))
    if t < a:
        return sml_smoothstep(t / a)
    if t < a + h:
        return 1.0
    if t < a + h + r:
        return 1.0 - sml_smoothstep((t - a - h) / r)
    return 0.0


def sml_barycentric_coordinates(point: Tuple[Number, Number], triangle: List[Tuple[Number, Number]]) -> Tuple[float, float, float]:
    """Return barycentric weights for a 2-D point and triangle."""
    if len(triangle) != 3:
        raise ValueError("triangle_requires_three_vertices")
    px, py = float(point[0]), float(point[1])
    (x1, y1), (x2, y2), (x3, y3) = [(float(x), float(y)) for x, y in triangle]
    denom = ((y2 - y3) * (x1 - x3)) + ((x3 - x2) * (y1 - y3))
    if abs(denom) < 1e-12:
        raise ValueError("degenerate_triangle")
    l1 = (((y2 - y3) * (px - x3)) + ((x3 - x2) * (py - y3))) / denom
    l2 = (((y3 - y1) * (px - x3)) + ((x1 - x3) * (py - y3))) / denom
    l3 = 1.0 - l1 - l2
    return (l1, l2, l3)


def sml_barycentric_map(weights: Tuple[Number, Number, Number], target_triangle: List[Tuple[Number, Number]]) -> Tuple[float, float]:
    """Map barycentric weights into a target triangle."""
    if len(target_triangle) != 3:
        raise ValueError("triangle_requires_three_vertices")
    w1, w2, w3 = [float(v) for v in weights]
    q1, q2, q3 = target_triangle
    return (
        w1 * float(q1[0]) + w2 * float(q2[0]) + w3 * float(q3[0]),
        w1 * float(q1[1]) + w2 * float(q2[1]) + w3 * float(q3[1]),
    )


def sml_motion_vector(previous_xy: Tuple[Number, Number], current_xy: Tuple[Number, Number]) -> Tuple[float, float]:
    return (float(current_xy[0]) - float(previous_xy[0]), float(current_xy[1]) - float(previous_xy[1]))


def sml_spatial_gaussian(x: Number, y: Number, center_x: Number, center_y: Number, sigma: Number) -> float:
    sigma_f = max(1e-6, abs(float(sigma)))
    dx, dy = float(x) - float(center_x), float(y) - float(center_y)
    return math.exp(-((dx * dx) + (dy * dy)) / (2.0 * sigma_f * sigma_f))


def sml_temporal_history_weight(
    motion_magnitude: Number,
    color_difference: Number,
    motion_threshold: Number = 8.0,
    color_threshold: Number = 0.30,
    base_history_weight: Number = 0.70,
) -> float:
    """History trust weight; returns 0 when motion/color divergence is unsafe."""
    mt = max(1e-6, abs(float(motion_threshold)))
    ct = max(1e-6, abs(float(color_threshold)))
    motion_factor = 1.0 - sml_clamp(abs(float(motion_magnitude)) / mt, 0.0, 1.0)
    color_factor = 1.0 - sml_clamp(abs(float(color_difference)) / ct, 0.0, 1.0)
    return sml_clamp(float(base_history_weight) * motion_factor * color_factor, 0.0, 0.95)


def sml_spring_step(
    position: Number,
    velocity: Number,
    target: Number,
    stiffness: Number,
    damping: Number,
    delta_seconds: Number,
    mass: Number = 1.0,
) -> Tuple[float, float]:
    """Semi-implicit damped spring integration for secondary avatar motion."""
    dt = sml_clamp(float(delta_seconds), 0.0, 0.1)
    m = max(1e-6, abs(float(mass)))
    x, v, x_target = float(position), float(velocity), float(target)
    force = (-float(stiffness) * (x - x_target)) - (float(damping) * v)
    acceleration = force / m
    v = v + acceleration * dt
    x = x + v * dt
    return x, v


def sml_priority_vector(candidate: Dict[str, Any], continuity: Optional[Dict[str, Any]] = None) -> Tuple[float, ...]:
    """Lexicographic activation vector for Neuron after SML legality filtering.

    This deliberately avoids a single reward scalar.  Higher-order dimensions
    dominate lower-order optimization and cannot be traded away by summation.
    """
    c = candidate or {}
    state = continuity or {}
    mission = state.get("mission") if isinstance(state.get("mission"), dict) else {}
    adaptive = state.get("adaptive") if isinstance(state.get("adaptive"), dict) else {}
    return (
        sml_clamp(c.get("mission_priority", mission.get("priority", 0.5)), 0.0, 1.0),
        sml_clamp(c.get("obligation_priority", 0.5), 0.0, 1.0),
        sml_clamp(c.get("urgency", adaptive.get("urgency", 0.0)), 0.0, 1.0),
        sml_clamp(c.get("confidence", 0.0), 0.0, 1.0),
        sml_clamp(c.get("reliability", 0.5), 0.0, 1.0),
        sml_clamp(c.get("resource_efficiency", 0.5), 0.0, 1.0),
    )




def sml_vector_magnitude(x: Number, y: Number) -> float:
    """Deterministic Euclidean magnitude used by renderer diagnostics."""
    return math.sqrt((float(x) * float(x)) + (float(y) * float(y)))


def sml_scale_normalized_points(points: Dict[str, Tuple[Number, Number]], width: Number, height: Number) -> Dict[str, Tuple[float, float]]:
    """Scale normalized 0..1 landmark coordinates into floating-point pixel space."""
    w = max(1.0, float(width) - 1.0)
    h = max(1.0, float(height) - 1.0)
    return {str(name): (float(x) * w, float(y) * h) for name, (x, y) in dict(points or {}).items()}


def sml_avatar_deformation_offsets(parameters: Optional[Dict[str, Any]] = None) -> Dict[str, Tuple[float, float]]:
    """Return normalized per-landmark offsets for the persistent 2-D avatar rig.

    This is deterministic presentation mathematics, not cognition.  CanvasStudio
    owns topology/rasterization; UnifiedAvatarController owns semantic-to-physical
    parameter requests.  LogicCalc owns the numeric deformation calculation.
    """
    q = dict(parameters or {})
    breath = sml_clamp(q.get("breath", 0.0), -2.0, 2.0)
    jaw = sml_clamp(q.get("jaw_open", 0.0), 0.0, 1.0)
    blink_l = sml_clamp(q.get("blink_left", q.get("blink", 0.0)), 0.0, 1.0)
    blink_r = sml_clamp(q.get("blink_right", q.get("blink", 0.0)), 0.0, 1.0)
    gaze_x = sml_clamp(q.get("gaze_x", 0.0), -1.0, 1.0)
    gaze_y = sml_clamp(q.get("gaze_y", 0.0), -1.0, 1.0)
    pitch = sml_clamp(q.get("head_pitch", 0.0), -30.0, 30.0) / 30.0
    yaw = sml_clamp(q.get("head_yaw", 0.0), -45.0, 45.0) / 45.0
    roll = sml_clamp(q.get("head_roll", 0.0), -20.0, 20.0) / 20.0
    shoulder_l = sml_clamp(q.get("shoulder_left", 0.0), -1.0, 1.0)
    shoulder_r = sml_clamp(q.get("shoulder_right", 0.0), -1.0, 1.0)
    brow_l = sml_clamp(q.get("brow_left", 0.0), -1.0, 1.0)
    brow_r = sml_clamp(q.get("brow_right", 0.0), -1.0, 1.0)
    mouth = sml_clamp(q.get("mouth_activity", q.get("speaking_energy", 0.0)), 0.0, 1.0)
    idle = sml_clamp(q.get("idle_sway", 0.0), -1.0, 1.0)
    micro = sml_clamp(q.get("head_micro_motion", 0.0), -1.0, 1.0)

    # All offsets are fractions of the working surface.  They are intentionally
    # small: distributed subpixel motion should accumulate into visible motion
    # without destroying identity.
    torso_dy = breath * -0.006
    shoulder_dx = idle * 0.003
    head_dx = (yaw * 0.010) + (idle * 0.002)
    head_dy = pitch * 0.008
    roll_dx = roll * 0.004
    jaw_dy = (jaw * 0.020) + (mouth * 0.006)
    blink_dy_l = blink_l * 0.010
    blink_dy_r = blink_r * 0.010
    gaze_dx = gaze_x * 0.006
    gaze_dy = gaze_y * 0.004
    micro_dx = micro * 0.0015

    offsets: Dict[str, Tuple[float, float]] = {
        "head_top": (head_dx + roll_dx + micro_dx, head_dy),
        "temple_left": (head_dx + roll_dx + micro_dx, head_dy),
        "temple_right": (head_dx + roll_dx + micro_dx, head_dy),
        "nose_bridge": (head_dx + micro_dx, head_dy),
        "nose_tip": (head_dx + micro_dx, head_dy + (pitch * 0.002)),
        "left_eye": (head_dx + gaze_dx + micro_dx, head_dy + gaze_dy + blink_dy_l),
        "right_eye": (head_dx + gaze_dx + micro_dx, head_dy + gaze_dy + blink_dy_r),
        "left_brow": (head_dx + micro_dx, head_dy - (brow_l * 0.006)),
        "right_brow": (head_dx + micro_dx, head_dy - (brow_r * 0.006)),
        "mouth_left": (head_dx + micro_dx - (mouth * 0.002), head_dy + (jaw_dy * 0.35)),
        "mouth_right": (head_dx + micro_dx + (mouth * 0.002), head_dy + (jaw_dy * 0.35)),
        "upper_lip": (head_dx + micro_dx, head_dy + (jaw_dy * 0.20)),
        "lower_lip": (head_dx + micro_dx, head_dy + jaw_dy),
        "chin": (head_dx + micro_dx, head_dy + (jaw_dy * 0.75)),
        "jaw_left": (head_dx + micro_dx, head_dy + (jaw_dy * 0.55)),
        "jaw_right": (head_dx + micro_dx, head_dy + (jaw_dy * 0.55)),
        "neck_left": (head_dx * 0.30, torso_dy * 0.25),
        "neck_right": (head_dx * 0.30, torso_dy * 0.25),
        "shoulder_left": (-shoulder_dx, torso_dy - (shoulder_l * 0.004)),
        "shoulder_right": (shoulder_dx, torso_dy - (shoulder_r * 0.004)),
        "chest_left": (0.0, torso_dy),
        "chest_center": (0.0, torso_dy * 1.25),
        "chest_right": (0.0, torso_dy),
        "torso_left": (0.0, torso_dy * 0.30),
        "torso_right": (0.0, torso_dy * 0.30),
    }
    return offsets


def sml_apply_normalized_offsets(
    landmarks: Dict[str, Tuple[Number, Number]],
    offsets: Dict[str, Tuple[Number, Number]],
    identity_stiffness: Optional[Dict[str, Number]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Apply normalized offsets with 0..1 identity stiffness."""
    stiff = dict(identity_stiffness or {})
    result: Dict[str, Tuple[float, float]] = {}
    for name, point in dict(landmarks or {}).items():
        x, y = float(point[0]), float(point[1])
        dx, dy = offsets.get(name, (0.0, 0.0))
        freedom = 1.0 - sml_clamp(stiff.get(name, 0.0), 0.0, 1.0)
        result[str(name)] = (
            sml_clamp(x + (float(dx) * freedom), -0.25, 1.25),
            sml_clamp(y + (float(dy) * freedom), -0.25, 1.25),
        )
    return result


def sml_frame_mean_difference(current_value: Number, historical_value: Number, scale: Number = 255.0) -> float:
    """Normalized scalar difference helper for temporal-history decisions."""
    divisor = max(1e-9, abs(float(scale)))
    return sml_clamp(abs(float(current_value) - float(historical_value)) / divisor, 0.0, 1.0)

def sml_avatar_constraint_energy(
    target_error: Number,
    smooth_error: Number,
    identity_error: Number,
    temporal_error: Number,
    lambda_smooth: Number = 1.0,
    lambda_identity: Number = 2.0,
    lambda_temporal: Number = 1.0,
) -> float:
    """Deterministic deformation energy used by CanvasStudio diagnostics/selection."""
    return (
        float(target_error)
        + float(lambda_smooth) * float(smooth_error)
        + float(lambda_identity) * float(identity_error)
        + float(lambda_temporal) * float(temporal_error)
    )


def sml_frame_budget_level(frame_ms: Number, target_fps: Number = 30.0) -> int:
    """Return graceful-degradation level 0..6 from measured frame time."""
    budget_ms = 1000.0 / max(1.0, float(target_fps))
    ratio = max(0.0, float(frame_ms)) / budget_ms
    if ratio <= 1.00:
        return 0
    if ratio <= 1.10:
        return 1
    if ratio <= 1.25:
        return 2
    if ratio <= 1.45:
        return 3
    if ratio <= 1.75:
        return 4
    if ratio <= 2.25:
        return 5
    return 6


def gcop_math_self_test() -> Dict[str, Any]:
    """Side-effect-free checks for the deterministic GCOP/avatar math surface."""
    checks: List[Dict[str, Any]] = []
    def add(name: str, passed: bool, observed: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": observed})
    try:
        add("smoothstep_bounds", sml_smoothstep(0.0) == 0.0 and sml_smoothstep(1.0) == 1.0, [sml_smoothstep(0.0), sml_smoothstep(1.0)])
        bc = sml_barycentric_coordinates((0.25, 0.25), [(0, 0), (1, 0), (0, 1)])
        add("barycentric_sum", abs(sum(bc) - 1.0) < 1e-9, bc)
        pv = sml_priority_vector({"mission_priority": 0.8, "confidence": 0.7})
        add("priority_vector", len(pv) == 6 and pv[0] == 0.8, pv)
        add("frame_budget", sml_frame_budget_level(20.0, 30.0) == 0 and sml_frame_budget_level(100.0, 30.0) >= 5, [sml_frame_budget_level(20.0, 30.0), sml_frame_budget_level(100.0, 30.0)])
        offsets = sml_avatar_deformation_offsets({"breath": 1.0, "jaw_open": 0.5})
        add("avatar_deformation_offsets", "chest_center" in offsets and "lower_lip" in offsets, {"chest_center": offsets.get("chest_center"), "lower_lip": offsets.get("lower_lip")})
    except Exception as exc:
        add("unexpected_exception", False, str(exc))
    return {"ok": all(c["passed"] for c in checks), "checks": checks, "execution_authority": False}


# =============================================================================
# SEMANTIC INTERLINGUA (MEANING LAYER)
# =============================================================================

@dataclass
class Term:
    """Atomic term used in propositions: variable, constant, entity, unit."""
    name: str
    kind: str = "symbol"  # symbol|number|entity|unit|concept
    value: Optional[Any] = None

@dataclass
class Proposition:
    """
    Typed proposition:
    - predicate: e.g., "equals", "causes", "has", "increases", "converts_to"
    - args: terms
    - meta: confidence, units, domain, derivation
    """
    predicate: str
    args: List[Term] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

@dataclass
class MeaningGraph:
    """Bundle of propositions representing meaning for reasoning and NLG."""
    props: List[Proposition] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def add(self, predicate: str, args: List[Term], **meta: Any) -> None:
        self.props.append(Proposition(predicate=predicate, args=args, meta=meta))

    def summarize(self) -> Dict[str, Any]:
        return {
            "props": [
                {
                    "predicate": p.predicate,
                    "args": [{"name": t.name, "kind": t.kind, "value": t.value} for t in p.args],
                    "meta": p.meta
                }
                for p in self.props
            ],
            "meta": self.meta
        }


# =============================================================================
# UNIT SYSTEM + DIMENSIONAL ANALYSIS (ENTERPRISE-GRADE SAFETY)
# =============================================================================

@dataclass(frozen=True)
class Dimension:
    """
    Simple dimensional vector:
    L (length), M (mass), T (time), I (current), Th (temperature), N (amount), J (luminous)
    """
    L: int = 0
    M: int = 0
    T: int = 0
    I: int = 0
    Th: int = 0
    N: int = 0
    J: int = 0

    def __mul__(self, other: "Dimension") -> "Dimension":
        return Dimension(
            L=self.L + other.L, M=self.M + other.M, T=self.T + other.T,
            I=self.I + other.I, Th=self.Th + other.Th, N=self.N + other.N, J=self.J + other.J
        )

    def __truediv__(self, other: "Dimension") -> "Dimension":
        return Dimension(
            L=self.L - other.L, M=self.M - other.M, T=self.T - other.T,
            I=self.I - other.I, Th=self.Th - other.Th, N=self.N - other.N, J=self.J - other.J
        )

    def __pow__(self, p: int) -> "Dimension":
        return Dimension(
            L=self.L * p, M=self.M * p, T=self.T * p,
            I=self.I * p, Th=self.Th * p, N=self.N * p, J=self.J * p
        )

    def as_tuple(self) -> Tuple[int, int, int, int, int, int, int]:
        return (self.L, self.M, self.T, self.I, self.Th, self.N, self.J)


@dataclass(frozen=True)
class Unit:
    name: str
    symbol: str
    factor_to_si: float  # multiply to SI base
    dim: Dimension

# Canonical conversion keyword tables migrated from WebSYM (legacy keys preserved).
_SM_UNIT_DIM = {
    '"': 'length',
    "'": 'length',
    'acre': 'area',
    'acres': 'area',
    'atm': 'pressure',
    'atmosphere': 'pressure',
    'atmospheres': 'pressure',
    'b': 'data/information',
    'bar': 'pressure',
    'barrel': 'volume',
    'barrels': 'volume',
    'bars': 'pressure',
    'bbl': 'volume',
    'bit': 'data/information',
    'bits': 'data/information',
    'british thermal unit': 'energy',
    'btu': 'energy',
    'byte': 'data/information',
    'bytes': 'data/information',
    'c': 'temperature',
    'cal': 'energy',
    'calorie': 'energy',
    'calories': 'energy',
    'carat': 'mass/weight',
    'carats': 'mass/weight',
    'cc': 'volume',
    'celsius': 'temperature',
    'centimeter': 'length',
    'centimeters': 'length',
    'centuries': 'time',
    'century': 'time',
    'cm': 'length',
    'cm2': 'area',
    'cm3': 'volume',
    'cm²': 'area',
    'cm³': 'volume',
    'ct': 'mass/weight',
    'cubic centimeter': 'volume',
    'cubic centimeters': 'volume',
    'cubic feet': 'volume',
    'cubic foot': 'volume',
    'cubic inch': 'volume',
    'cubic inches': 'volume',
    'cubic meter': 'volume',
    'cubic meters': 'volume',
    'cubic millimeter': 'volume',
    'cubic millimeters': 'volume',
    'cubic yard': 'volume',
    'cubic yards': 'volume',
    'cup': 'volume',
    'cups': 'volume',
    'd': 'time',
    'day': 'time',
    'days': 'time',
    'decade': 'time',
    'decades': 'time',
    'electron volt': 'energy',
    'electron volts': 'energy',
    'ev': 'energy',
    'f': 'temperature',
    'fahrenheit': 'temperature',
    'feet': 'length',
    'feet per second': 'speed',
    'fl oz': 'volume',
    'fluid ounce': 'volume',
    'fluid ounces': 'volume',
    'foot': 'length',
    'fps': 'speed',
    'ft': 'length',
    'ft/s': 'speed',
    'ft2': 'area',
    'ft3': 'volume',
    'ft²': 'area',
    'ft³': 'volume',
    'g': 'mass/weight',
    'gal': 'volume',
    'gallon': 'volume',
    'gallons': 'volume',
    'gb': 'data/information',
    'gib': 'data/information',
    'gibibyte': 'data/information',
    'gibibytes': 'data/information',
    'gigabyte': 'data/information',
    'gigabytes': 'data/information',
    'gram': 'mass/weight',
    'grams': 'mass/weight',
    'h': 'time',
    'ha': 'area',
    'hectare': 'area',
    'hectares': 'area',
    'horsepower': 'power',
    'hour': 'time',
    'hours': 'time',
    'hp': 'power',
    'hr': 'time',
    'imperial gallon': 'volume',
    'imperial gallons': 'volume',
    'in': 'length',
    'in2': 'area',
    'in3': 'volume',
    'inch': 'length',
    'inches': 'length',
    'in²': 'area',
    'in³': 'volume',
    'j': 'energy',
    'joule': 'energy',
    'joules': 'energy',
    'k': 'temperature',
    'kb': 'data/information',
    'kcal': 'energy',
    'kelvin': 'temperature',
    'kg': 'mass/weight',
    'kib': 'data/information',
    'kibibyte': 'data/information',
    'kibibytes': 'data/information',
    'kilobyte': 'data/information',
    'kilobytes': 'data/information',
    'kilocalorie': 'energy',
    'kilocalories': 'energy',
    'kilogram': 'mass/weight',
    'kilograms': 'mass/weight',
    'kilojoule': 'energy',
    'kilojoules': 'energy',
    'kilometer': 'length',
    'kilometers': 'length',
    'kilometers per hour': 'speed',
    'kilopascal': 'pressure',
    'kilopascals': 'pressure',
    'kilowatt': 'power',
    'kilowatt hour': 'energy',
    'kilowatt hours': 'energy',
    'kilowatts': 'power',
    'kj': 'energy',
    'km': 'length',
    'km/h': 'speed',
    'km2': 'area',
    'km²': 'area',
    'knot': 'speed',
    'knots': 'speed',
    'kpa': 'pressure',
    'kph': 'speed',
    'kt': 'speed',
    'kw': 'power',
    'kwh': 'energy',
    'l': 'volume',
    'lb': 'mass/weight',
    'lbs': 'mass/weight',
    'light year': 'length',
    'light years': 'length',
    'liter': 'volume',
    'liters': 'volume',
    'long ton': 'mass/weight',
    'long tons': 'mass/weight',
    'ly': 'length',
    'm': 'length',
    'm/s': 'speed',
    'm2': 'area',
    'm3': 'volume',
    'mb': 'data/information',
    'mebibyte': 'data/information',
    'mebibytes': 'data/information',
    'megabyte': 'data/information',
    'megabytes': 'data/information',
    'megawatt': 'power',
    'megawatts': 'power',
    'meter': 'length',
    'meters': 'length',
    'meters per second': 'speed',
    'metric horsepower': 'power',
    'metric ton': 'mass/weight',
    'metric tons': 'mass/weight',
    'mg': 'mass/weight',
    'mi': 'length',
    'mi2': 'area',
    'mib': 'data/information',
    'microgram': 'mass/weight',
    'micrograms': 'mass/weight',
    'micrometer': 'length',
    'micrometers': 'length',
    'micron': 'length',
    'microns': 'length',
    'microsecond': 'time',
    'microseconds': 'time',
    'mile': 'length',
    'miles': 'length',
    'miles per hour': 'speed',
    'milligram': 'mass/weight',
    'milligrams': 'mass/weight',
    'milliliter': 'volume',
    'milliliters': 'volume',
    'millimeter': 'length',
    'millimeters': 'length',
    'millisecond': 'time',
    'milliseconds': 'time',
    'min': 'time',
    'minute': 'time',
    'minutes': 'time',
    'mi²': 'area',
    'ml': 'volume',
    'mm': 'length',
    'mm2': 'area',
    'mm3': 'volume',
    'mmhg': 'pressure',
    'mm²': 'area',
    'mm³': 'volume',
    'month': 'time',
    'months': 'time',
    'mph': 'speed',
    'mps': 'speed',
    'ms': 'time',
    'mw': 'power',
    'm²': 'area',
    'm³': 'volume',
    'nanometer': 'length',
    'nanometers': 'length',
    'nanosecond': 'time',
    'nanoseconds': 'time',
    'nautical mile': 'length',
    'nautical miles': 'length',
    'nm': 'length',
    'nmi': 'length',
    'ns': 'time',
    'ounce': 'mass/weight',
    'ounces': 'mass/weight',
    'oz': 'mass/weight',
    'pa': 'pressure',
    'pascal': 'pressure',
    'pascals': 'pressure',
    'pb': 'data/information',
    'pebibyte': 'data/information',
    'pebibytes': 'data/information',
    'petabyte': 'data/information',
    'petabytes': 'data/information',
    'pib': 'data/information',
    'pint': 'volume',
    'pints': 'volume',
    'pound': 'mass/weight',
    'pounds': 'mass/weight',
    'pounds per square inch': 'pressure',
    'ps': 'power',
    'psi': 'pressure',
    'pt': 'volume',
    'qt': 'volume',
    'quart': 'volume',
    'quarts': 'volume',
    's': 'time',
    'sec': 'time',
    'second': 'time',
    'seconds': 'time',
    'short ton': 'mass/weight',
    'short tons': 'mass/weight',
    'square centimeter': 'area',
    'square centimeters': 'area',
    'square feet': 'area',
    'square foot': 'area',
    'square inch': 'area',
    'square inches': 'area',
    'square kilometer': 'area',
    'square kilometers': 'area',
    'square meter': 'area',
    'square meters': 'area',
    'square mile': 'area',
    'square miles': 'area',
    'square millimeter': 'area',
    'square millimeters': 'area',
    'square yard': 'area',
    'square yards': 'area',
    'st': 'mass/weight',
    'stone': 'mass/weight',
    'stones': 'mass/weight',
    't': 'mass/weight',
    'tb': 'data/information',
    'tebibyte': 'data/information',
    'tebibytes': 'data/information',
    'terabyte': 'data/information',
    'terabytes': 'data/information',
    'tib': 'data/information',
    'ton': 'mass/weight',
    'tonne': 'mass/weight',
    'tonnes': 'mass/weight',
    'tons': 'mass/weight',
    'torr': 'pressure',
    'w': 'power',
    'watt': 'power',
    'watt hour': 'energy',
    'watt hours': 'energy',
    'watts': 'power',
    'week': 'time',
    'weeks': 'time',
    'wh': 'energy',
    'wk': 'time',
    'yard': 'length',
    'yards': 'length',
    'yd': 'length',
    'yd2': 'area',
    'yd3': 'volume',
    'yd²': 'area',
    'yd³': 'volume',
    'year': 'time',
    'years': 'time',
    'yr': 'time',
    'μg': 'mass/weight',
    'μm': 'length',
    'μs': 'time',
}

UNIT_CONVERSION = {
    # Length (base: meters)
    "nanometer": 1e-9, "nanometers": 1e-9, "nm": 1e-9,
    "micrometer": 1e-6, "micrometers": 1e-6, "μm": 1e-6, "micron": 1e-6, "microns": 1e-6,
    "millimeter": 0.001, "millimeters": 0.001, "mm": 0.001,
    "centimeter": 0.01, "centimeters": 0.01, "cm": 0.01,
    "meter": 1, "meters": 1, "m": 1,
    "kilometer": 1000, "kilometers": 1000, "km": 1000,
    "inch": 0.0254, "inches": 0.0254, "in": 0.0254, '"': 0.0254,
    "foot": 0.3048, "feet": 0.3048, "ft": 0.3048, "'": 0.3048,
    "yard": 0.9144, "yards": 0.9144, "yd": 0.9144,
    "mile": 1609.344, "miles": 1609.344, "mi": 1609.344,
    "nautical mile": 1852, "nautical miles": 1852, "nmi": 1852,
    "light year": 9.461e15, "light years": 9.461e15, "ly": 9.461e15,
    
    # Area (base: square meters)
    "square millimeter": 1e-6, "square millimeters": 1e-6, "mm²": 1e-6, "mm2": 1e-6,
    "square centimeter": 1e-4, "square centimeters": 1e-4, "cm²": 1e-4, "cm2": 1e-4,
    "square meter": 1, "square meters": 1, "m²": 1, "m2": 1,
    "square kilometer": 1e6, "square kilometers": 1e6, "km²": 1e6, "km2": 1e6,
    "square inch": 0.00064516, "square inches": 0.00064516, "in²": 0.00064516, "in2": 0.00064516,
    "square foot": 0.092903, "square feet": 0.092903, "ft²": 0.092903, "ft2": 0.092903,
    "square yard": 0.836127, "square yards": 0.836127, "yd²": 0.836127, "yd2": 0.836127,
    "acre": 4046.86, "acres": 4046.86,
    "hectare": 10000, "hectares": 10000, "ha": 10000,
    "square mile": 2.59e6, "square miles": 2.59e6, "mi²": 2.59e6, "mi2": 2.59e6,
    
    # Volume (base: cubic meters)
    "cubic millimeter": 1e-9, "cubic millimeters": 1e-9, "mm³": 1e-9, "mm3": 1e-9,
    "cubic centimeter": 1e-6, "cubic centimeters": 1e-6, "cm³": 1e-6, "cm3": 1e-6, "cc": 1e-6,
    "milliliter": 1e-6, "milliliters": 1e-6, "ml": 1e-6,
    "liter": 0.001, "liters": 0.001, "l": 0.001, "L": 0.001,
    "cubic meter": 1, "cubic meters": 1, "m³": 1, "m3": 1,
    "cubic inch": 1.63871e-5, "cubic inches": 1.63871e-5, "in³": 1.63871e-5, "in3": 1.63871e-5,
    "cubic foot": 0.0283168, "cubic feet": 0.0283168, "ft³": 0.0283168, "ft3": 0.0283168,
    "cubic yard": 0.764555, "cubic yards": 0.764555, "yd³": 0.764555, "yd3": 0.764555,
    "fluid ounce": 2.95735e-5, "fluid ounces": 2.95735e-5, "fl oz": 2.95735e-5,
    "cup": 0.000236588, "cups": 0.000236588,
    "pint": 0.000473176, "pints": 0.000473176, "pt": 0.000473176,
    "quart": 0.000946353, "quarts": 0.000946353, "qt": 0.000946353,
    "gallon": 0.00378541, "gallons": 0.00378541, "gal": 0.00378541,
    "imperial gallon": 0.00454609, "imperial gallons": 0.00454609,
    "barrel": 0.158987, "barrels": 0.158987, "bbl": 0.158987,
    
    # Mass/Weight (base: kilograms)
    "microgram": 1e-9, "micrograms": 1e-9, "μg": 1e-9,
    "milligram": 1e-6, "milligrams": 1e-6, "mg": 1e-6,
    "gram": 0.001, "grams": 0.001, "g": 0.001,
    "kilogram": 1, "kilograms": 1, "kg": 1,
    "metric ton": 1000, "metric tons": 1000, "tonne": 1000, "tonnes": 1000, "t": 1000,
    "ounce": 0.0283495, "ounces": 0.0283495, "oz": 0.0283495,
    "pound": 0.453592, "pounds": 0.453592, "lb": 0.453592, "lbs": 0.453592,
    "stone": 6.35029, "stones": 6.35029, "st": 6.35029,
    "ton": 907.185, "tons": 907.185, "short ton": 907.185, "short tons": 907.185,
    "long ton": 1016.05, "long tons": 1016.05,
    "carat": 0.0002, "carats": 0.0002, "ct": 0.0002,
    
    # Time (base: seconds)
    "nanosecond": 1e-9, "nanoseconds": 1e-9, "ns": 1e-9,
    "microsecond": 1e-6, "microseconds": 1e-6, "μs": 1e-6,
    "millisecond": 0.001, "milliseconds": 0.001, "ms": 0.001,
    "second": 1, "seconds": 1, "s": 1, "sec": 1,
    "minute": 60, "minutes": 60, "min": 60,
    "hour": 3600, "hours": 3600, "hr": 3600, "h": 3600,
    "day": 86400, "days": 86400, "d": 86400,
    "week": 604800, "weeks": 604800, "wk": 604800,
    "month": 2628000, "months": 2628000,  # Average month (30.4167 days)
    "year": 31536000, "years": 31536000, "yr": 31536000,  # 365 days
    "decade": 315360000, "decades": 315360000,
    "century": 3153600000, "centuries": 3153600000,
    
    # Speed (base: meters per second)
    "meters per second": 1, "m/s": 1, "mps": 1,
    "kilometers per hour": 0.277778, "km/h": 0.277778, "kph": 0.277778,
    "miles per hour": 0.44704, "mph": 0.44704,
    "feet per second": 0.3048, "ft/s": 0.3048, "fps": 0.3048,
    "knots": 0.514444, "knot": 0.514444, "kt": 0.514444,
    
    # Temperature (special handling required - see convert_temperature)
    "celsius": "C", "c": "C",
    "fahrenheit": "F", "f": "F",
    "kelvin": "K", "k": "K",
    
    # Data/Information (base: bytes)
    "bit": 0.125, "bits": 0.125, "b": 0.125,
    "byte": 1, "bytes": 1, "B": 1,
    "kilobyte": 1000, "kilobytes": 1000, "KB": 1000, "kB": 1000,
    "kibibyte": 1024, "kibibytes": 1024, "KiB": 1024,
    "megabyte": 1000000, "megabytes": 1000000, "MB": 1000000,
    "mebibyte": 1048576, "mebibytes": 1048576, "MiB": 1048576,
    "gigabyte": 1000000000, "gigabytes": 1000000000, "GB": 1000000000,
    "gibibyte": 1073741824, "gibibytes": 1073741824, "GiB": 1073741824,
    "terabyte": 1000000000000, "terabytes": 1000000000000, "TB": 1000000000000,
    "tebibyte": 1099511627776, "tebibytes": 1099511627776, "TiB": 1099511627776,
    "petabyte": 1000000000000000, "petabytes": 1000000000000000, "PB": 1000000000000000,
    "pebibyte": 1125899906842624, "pebibytes": 1125899906842624, "PiB": 1125899906842624,
    
    # Energy (base: joules)
    "joule": 1, "joules": 1, "J": 1,
    "kilojoule": 1000, "kilojoules": 1000, "kJ": 1000,
    "calorie": 4.184, "calories": 4.184, "cal": 4.184,
    "kilocalorie": 4184, "kilocalories": 4184, "kcal": 4184, "Cal": 4184,
    "watt hour": 3600, "watt hours": 3600, "Wh": 3600,
    "kilowatt hour": 3600000, "kilowatt hours": 3600000, "kWh": 3600000,
    "electron volt": 1.60218e-19, "electron volts": 1.60218e-19, "eV": 1.60218e-19,
    "british thermal unit": 1055.06, "btu": 1055.06, "BTU": 1055.06,
    
    # Power (base: watts)
    "watt": 1, "watts": 1, "W": 1,
    "kilowatt": 1000, "kilowatts": 1000, "kW": 1000,
    "megawatt": 1000000, "megawatts": 1000000, "MW": 1000000,
    "horsepower": 745.7, "hp": 745.7,
    "metric horsepower": 735.5, "PS": 735.5,
    
    # Pressure (base: pascals)
    "pascal": 1, "pascals": 1, "Pa": 1,
    "kilopascal": 1000, "kilopascals": 1000, "kPa": 1000,
    "bar": 100000, "bars": 100000,
    "atmosphere": 101325, "atmospheres": 101325, "atm": 101325,
    "psi": 6894.76, "pounds per square inch": 6894.76,
    "torr": 133.322, "mmHg": 133.322,
}

class UnitRegistry:
    """
    Minimal SI-focused registry. Extend aggressively over time.
    This is the control plane for dimensional correctness.
    """
    def __init__(self) -> None:
        self._by_name: Dict[str, Unit] = {}
        self._by_symbol: Dict[str, Unit] = {}

        # Base dims
        L = Dimension(L=1)
        M = Dimension(M=1)
        T = Dimension(T=1)
        I = Dimension(I=1)
        Th = Dimension(Th=1)
        N = Dimension(N=1)

        # Base units
        self.add(Unit("meter", "m", 1.0, L))
        self.add(Unit("kilometer", "km", 1000.0, L))
        self.add(Unit("centimeter", "cm", 0.01, L))
        self.add(Unit("millimeter", "mm", 0.001, L))
        self.add(Unit("inch", "in", 0.0254, L))
        self.add(Unit("foot", "ft", 0.3048, L))
        self.add(Unit("mile", "mi", 1609.344, L))

        self.add(Unit("kilogram", "kg", 1.0, M))
        self.add(Unit("gram", "g", 0.001, M))
        self.add(Unit("pound", "lb", 0.45359237, M))

        self.add(Unit("second", "s", 1.0, T))
        self.add(Unit("minute", "min", 60.0, T))
        self.add(Unit("hour", "h", 3600.0, T))

        self.add(Unit("ampere", "A", 1.0, I))

        # Derived dims
        # Newton: kg*m/s^2
        self.add(Unit("newton", "N", 1.0, M * L / (T ** 2)))
        # Joule: N*m
        self.add(Unit("joule", "J", 1.0, (M * L / (T ** 2)) * L))
        # Watt: J/s
        self.add(Unit("watt", "W", 1.0, ((M * L / (T ** 2)) * L) / T))
        # Pascal: N/m^2
        self.add(Unit("pascal", "Pa", 1.0, (M * L / (T ** 2)) / (L ** 2)))
        self.add(Unit("kilopascal", "kPa", 1000.0, (M * L / (T ** 2)) / (L ** 2)))
        self.add(Unit("bar", "bar", 100000.0, (M * L / (T ** 2)) / (L ** 2)))
        self.add(Unit("psi", "psi", 6894.757293168, (M * L / (T ** 2)) / (L ** 2)))

        self.add(Unit("volt", "V", 1.0, (M * (L ** 2)) / (T ** 3) / I))
        self.add(Unit("ohm", "Ω", 1.0, (M * (L ** 2)) / (T ** 3) / (I ** 2)))

        # Temperature handled
        # Robotics / kinematics convenience units (SI-compatible)
        self.add(Unit("radian", "rad", 1.0, Dimension()))  # dimensionless
        self.add(Unit("degree", "deg", math.pi / 180.0, Dimension()))  # dimensionless

        # Common composite kinematic units (treated as named units to keep conversion deterministic)
        self.add(Unit("meters_per_second", "m/s", 1.0, L / T))
        self.add(Unit("meters_per_second2", "m/s^2", 1.0, L / (T ** 2)))
        self.add(Unit("newton_meter", "N*m", 1.0, (M * L / (T ** 2)) * L))
        self.add(Unit("newton_meter_alt", "Nm", 1.0, (M * L / (T ** 2)) * L))
        # Temperature handled as special (affine), but keep symbol for recognition
        self.add(Unit("kelvin", "K", 1.0, Th))
        self.add(Unit("celsius", "C", 1.0, Th))
        self.add(Unit("fahrenheit", "F", 1.0, Th))
        # Amount of substance
        self.add(Unit("mole", "mol", 1.0, N))


    def add(self, unit: Unit) -> None:
        self._by_name[unit.name.lower()] = unit
        if unit.symbol:
            self._by_symbol[unit.symbol] = unit

    def get(self, key: str) -> Optional[Unit]:
        if not key:
            return None
        k = key.strip()
        u = self._by_name.get(k.lower())
        if u:
            return u
        return self._by_symbol.get(k)

    def convert(self, value: float, from_u: str, to_u: str) -> Tuple[float, str]:
        value = float(_bounded_numeric_value(value))
        fu, tu = self.get(from_u), self.get(to_u)
        if fu and tu:
            if fu.dim != tu.dim:
                raise ValueError("Incompatible dimensions for conversion.")
            if fu.name in ("celsius","fahrenheit","kelvin") or tu.name in ("celsius","fahrenheit","kelvin"):
                return _bounded_numeric_value(self._convert_temperature(value,fu.name,tu.name)),tu.symbol or tu.name
            return _bounded_numeric_value(value*fu.factor_to_si/tu.factor_to_si),tu.symbol or tu.name
        def info(key):
            key=key.strip()
            lower=key.lower()
            # Legacy unit aliases include conflicting symbols; use exact spelling for data.
            if key in ("b","B","kb","kB","KB","Mb","MB","Gb","GB","Tb","TB"):
                factor={"b":1,"B":8,"kb":1000,"kB":8000,"KB":8000,"Mb":10**6,"MB":8*10**6,"Gb":10**9,"GB":8*10**9,"Tb":10**12,"TB":8*10**12}[key]
                return ("data/information",factor,"")
            actual=key if key in UNIT_CONVERSION else lower
            dim=_SM_UNIT_DIM.get(lower)
            if dim is None or actual not in UNIT_CONVERSION:raise ValueError("Unknown unit.")
            if dim=="temperature":
                normalized={"c":"celsius","°c":"celsius","f":"fahrenheit","°f":"fahrenheit","k":"kelvin"}.get(lower,lower)
                return dim,1,normalized
            # Existing data factors use bytes as base; normalize to bits.
            return dim,UNIT_CONVERSION[actual]*(8 if dim=="data/information" else 1),""
        fd,ff,ft=info(from_u);td,tf,tt=info(to_u)
        if fd!=td:raise ValueError("Incompatible dimensions for conversion.")
        out=self._convert_temperature(value,ft,tt) if fd=="temperature" else value*ff/tf
        return _bounded_numeric_value(out),to_u

    def _convert_temperature(self, v: float, f: str, t: str) -> float:
        f = f.lower(); t = t.lower()
        # to Kelvin
        if f == "kelvin":
            k = v
        elif f == "celsius":
            k = v + 273.15
        elif f == "fahrenheit":
            k = (v - 32.0) * (5.0/9.0) + 273.15
        else:
            raise ValueError("Unknown temperature unit.")
        # from Kelvin
        if t == "kelvin":
            return k
        if t == "celsius":
            return k - 273.15
        if t == "fahrenheit":
            return (k - 273.15) * (9.0/5.0) + 32.0
        raise ValueError("Unknown temperature unit.")




# =============================================================================
# VECTOR + TENSOR ALGEBRA WITH DIMENSIONAL AWARENESS (ROBOTICS-GRADE)
# =============================================================================

@dataclass(frozen=True)
class Vec3:
    """
    3D vector with dimensional awareness.
    - values are in SI units for the associated dimension.
    - dim describes the physical dimension of each component (same for x,y,z).
    """
    x: float
    y: float
    z: float
    dim: Dimension = Dimension()

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def __add__(self, other: "Vec3") -> "Vec3":
        if self.dim.as_tuple() != other.dim.as_tuple():
            raise ValueError("Vec3 add: incompatible dimensions.")
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z, self.dim)

    def __sub__(self, other: "Vec3") -> "Vec3":
        if self.dim.as_tuple() != other.dim.as_tuple():
            raise ValueError("Vec3 sub: incompatible dimensions.")
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z, self.dim)

    def __mul__(self, k: float) -> "Vec3":
        return Vec3(self.x * k, self.y * k, self.z * k, self.dim)

    def __truediv__(self, k: float) -> "Vec3":
        if k == 0:
            raise ValueError("Vec3 div: scalar cannot be zero.")
        return Vec3(self.x / k, self.y / k, self.z / k, self.dim)

    def magnitude(self) -> float:
        return math.sqrt(self.x*self.x + self.y*self.y + self.z*self.z)

    def direction(self) -> "Vec3":
        mag = self.magnitude()
        if mag == 0:
            raise ValueError("Vec3 normalize: magnitude is zero.")
        # direction is dimensionless
        return Vec3(self.x/mag, self.y/mag, self.z/mag, Dimension())
    def dot(self, other: "Vec3") -> Tuple[float, Dimension]:
        # Allow different dimensions: result dimension is product of component dimensions.
        return (self.x*other.x + self.y*other.y + self.z*other.z, self.dim * other.dim)
    def cross(self, other: "Vec3") -> "Vec3":
        # Allow different dimensions: result dimension is product (e.g., torque: r[m] × F[N] -> N·m).
        return Vec3(
            self.y*other.z - self.z*other.y,
            self.z*other.x - self.x*other.z,
            self.x*other.y - self.y*other.x,
            self.dim * other.dim
        )

    def project_onto(self, axis: "Vec3") -> "Vec3":
        # Projection of self onto axis: (self·axis_hat) * axis_hat
        ah = axis.direction()
        scalar, _ = Vec3(self.x, self.y, self.z, self.dim).dot(Vec3(ah.x, ah.y, ah.z, Dimension()))
        return Vec3(ah.x, ah.y, ah.z, Dimension()) * scalar  # returns same dim as self

    def format(self, unit_hint: str = "") -> str:
        u = f" {unit_hint}".rstrip()
        return f"({self.x}, {self.y}, {self.z}){u}"


@dataclass(frozen=True)
class Tensor33:
    """
    3x3 tensor with dimensional awareness (all components share same dim).
    Storage is row-major.
    """
    m00: float; m01: float; m02: float
    m10: float; m11: float; m12: float
    m20: float; m21: float; m22: float
    dim: Dimension = Dimension()

    def rows(self) -> Tuple[Tuple[float,float,float], Tuple[float,float,float], Tuple[float,float,float]]:
        return (
            (self.m00, self.m01, self.m02),
            (self.m10, self.m11, self.m12),
            (self.m20, self.m21, self.m22),
        )

    def trace(self) -> float:
        return self.m00 + self.m11 + self.m22

    def transpose(self) -> "Tensor33":
        return Tensor33(
            self.m00, self.m10, self.m20,
            self.m01, self.m11, self.m21,
            self.m02, self.m12, self.m22,
            self.dim
        )

    def __mul__(self, k: float) -> "Tensor33":
        # Scalar scaling (dimension unchanged; use _tensor_scale_dim when scalar has dimension)
        return Tensor33(
            self.m00*k, self.m01*k, self.m02*k,
            self.m10*k, self.m11*k, self.m12*k,
            self.m20*k, self.m21*k, self.m22*k,
            self.dim
        )

    def __truediv__(self, k: float) -> "Tensor33":
        if k == 0:
            raise ValueError("Tensor33 div: scalar cannot be zero.")
        return Tensor33(
            self.m00/k, self.m01/k, self.m02/k,
            self.m10/k, self.m11/k, self.m12/k,
            self.m20/k, self.m21/k, self.m22/k,
            self.dim
        )

    def det(self) -> float:
        # Laplace expansion
        a,b,c = self.m00, self.m01, self.m02
        d,e,f = self.m10, self.m11, self.m12
        g,h,i = self.m20, self.m21, self.m22
        return (
            a*(e*i - f*h)
            - b*(d*i - f*g)
            + c*(d*h - e*g)
        )

    def mul_vec(self, v: Vec3) -> Vec3:
        # Tensor-vector multiplication: dims multiply
        return Vec3(
            self.m00*v.x + self.m01*v.y + self.m02*v.z,
            self.m10*v.x + self.m11*v.y + self.m12*v.z,
            self.m20*v.x + self.m21*v.y + self.m22*v.z,
            self.dim * v.dim
        )

    def format(self, unit_hint: str = "") -> str:
        u = f" {unit_hint}".rstrip()
        r = self.rows()
        return f"[[{r[0][0]}, {r[0][1]}, {r[0][2]}], [{r[1][0]}, {r[1][1]}, {r[1][2]}], [{r[2][0]}, {r[2][1]}, {r[2][2]}]]{u}"


def _dim_to_unit_hint(dim: Dimension) -> str:
    # Not a full unit synthesis engine; provides human hints for the common robotics stack.
    d = dim.as_tuple()
    # dimensionless
    if d == Dimension().as_tuple():
        return ""
    # length
    if d == Dimension(L=1).as_tuple():
        return "m"
    # velocity
    if d == (Dimension(L=1) / Dimension(T=1)).as_tuple():
        return "m/s"
    # acceleration
    if d == (Dimension(L=1) / (Dimension(T=1) ** 2)).as_tuple():
        return "m/s^2"
    # force
    if d == (Dimension(M=1) * Dimension(L=1) / (Dimension(T=1) ** 2)).as_tuple():
        return "N"
    # torque / energy
    if d == (Dimension(M=1) * (Dimension(L=1) ** 2) / (Dimension(T=1) ** 2)).as_tuple():
        return "N*m"
    return ""



# =============================================================================
# SCALAR / VECTOR / TENSOR OVERLOAD UTILITIES (ENTERPRISE-GRADE)
# =============================================================================

Scalar = Union[int, float]
Value = Union[Scalar, Vec3, Tensor33]

def _is_scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _is_vec3(v: Any) -> bool:
    return isinstance(v, Vec3)

def _is_tensor33(v: Any) -> bool:
    return isinstance(v, Tensor33)

def _require_scalar(name: str, v: Any) -> float:
    if not _is_scalar(v):
        raise ValueError(f"{name} must be a scalar number.")
    return float(v)

def _vec3_scale_dim(v: Vec3, k: float, k_dim: Dimension) -> Vec3:
    # Multiply a vector by a (possibly dimensional) scalar, updating the vector dimension.
    return Vec3(v.x * k, v.y * k, v.z * k, v.dim * k_dim)

def _vec3_div_dim(v: Vec3, k: float, k_dim: Dimension) -> Vec3:
    if k == 0:
        raise ValueError("scalar cannot be zero.")
    return Vec3(v.x / k, v.y / k, v.z / k, v.dim / k_dim)

def _tensor_scale_dim(t: Tensor33, k: float, k_dim: Dimension) -> Tensor33:
    return Tensor33(
        t.m00*k, t.m01*k, t.m02*k,
        t.m10*k, t.m11*k, t.m12*k,
        t.m20*k, t.m21*k, t.m22*k,
        t.dim * k_dim
    )

def _tensor_div_dim(t: Tensor33, k: float, k_dim: Dimension) -> Tensor33:
    if k == 0:
        raise ValueError("scalar cannot be zero.")
    return Tensor33(
        t.m00/k, t.m01/k, t.m02/k,
        t.m10/k, t.m11/k, t.m12/k,
        t.m20/k, t.m21/k, t.m22/k,
        t.dim / k_dim
    )

def _colinear_vecs(a: Vec3, b: Vec3, eps: float = 1e-9) -> bool:
    # Colinearity check via |a x b| == 0 (numerical)
    c = a.cross(b)
    return c.magnitude() <= eps * max(1.0, a.magnitude(), b.magnitude())

def _parse_vec3_literal(s: str) -> Optional[Tuple[float,float,float]]:
    """
    Parse (x,y,z) or [x,y,z] or <x,y,z>
    """
    if not s:
        return None
    m = re.search(r"[\(\[\<]\s*([\-0-9\.eE\+]+)\s*[, ]\s*([\-0-9\.eE\+]+)\s*[, ]\s*([\-0-9\.eE\+]+)\s*[\)\]\>]", s)
    if not m:
        return None
    try:
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    except Exception:
        return None


def _parse_tensor33_literal(s: str) -> Optional[Tuple[float, ...]]:
    """
    Parse a 3x3 tensor in either:
      - [[a,b,c],[d,e,f],[g,h,i]]
      - [a b c; d e f; g h i]
    Returns 9 floats row-major.
    """
    if not s:
        return None

    # Bracket form
    m = re.search(
        r"\[\s*\[\s*([^\]]+?)\s*\]\s*,\s*\[\s*([^\]]+?)\s*\]\s*,\s*\[\s*([^\]]+?)\s*\]\s*\]",
        s
    )
    if m:
        rows = []
        for grp in (m.group(1), m.group(2), m.group(3)):
            parts = [p.strip() for p in re.split(r"[, ]+", grp.strip()) if p.strip()]
            if len(parts) != 3:
                return None
            rows.append(parts)
        flat = [rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0], rows[2][1], rows[2][2]]
        try:
            return tuple(float(x) for x in flat)
        except Exception:
            return None

    # Semicolon form
    m2 = re.search(r"\[\s*([^\]]+?)\s*\]", s)
    if m2 and ";" in m2.group(1):
        raw = m2.group(1)
        row_strs = [r.strip() for r in raw.split(";") if r.strip()]
        if len(row_strs) != 3:
            return None
        rows = []
        for rs in row_strs:
            parts = [p.strip() for p in rs.replace(",", " ").split() if p.strip()]
            if len(parts) != 3:
                return None
            rows.append(parts)
        flat = [rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0], rows[2][1], rows[2][2]]
        try:
            return tuple(float(x) for x in flat)
        except Exception:
            return None

    return None


# =============================================================================
# PHYSICAL CONSTANTS + PERIODIC TABLE (HARD-CODED KNOWLEDGE)
# =============================================================================

PHYS_CONSTANTS: Dict[str, float] = {
    # Physics / thermo
    "c": 299_792_458.0,                 # speed of light (m/s)
    "h": 6.62607015e-34,                # Planck constant (J*s)
    "hbar": 1.054571817e-34,            # reduced Planck constant (J*s)
    "G": 6.67430e-11,                   # gravitational constant (N*m^2/kg^2)
    "kB": 1.380649e-23,                 # Boltzmann constant (J/K)
    "R": 8.31446261815324,              # ideal gas constant (J/mol/K)
    "NA": 6.02214076e23,                # Avogadro constant (1/mol)
    "e_charge": 1.602176634e-19,        # elementary charge (C)
    "me": 9.1093837015e-31,             # electron mass (kg)
    "mp": 1.67262192369e-27,            # proton mass (kg)
    "mn": 1.67492749804e-27,            # neutron mass (kg)
    "amu": 1.66053906660e-27,           # atomic mass unit (kg)
    "atm": 101_325.0,                   # standard atmosphere (Pa)
}

# Periodic table: atomic_number -> (symbol, name, atomic_weight)
# Source: standard atomic weights (representative values). This is a static, hard-coded table for deterministic use.
PERIODIC_TABLE: Dict[str, Dict[str, Any]] = {
    "H":  {"Z": 1,  "name": "Hydrogen",      "aw": 1.008},
    "He": {"Z": 2,  "name": "Helium",        "aw": 4.002602},
    "Li": {"Z": 3,  "name": "Lithium",       "aw": 6.94},
    "Be": {"Z": 4,  "name": "Beryllium",     "aw": 9.0121831},
    "B":  {"Z": 5,  "name": "Boron",         "aw": 10.81},
    "C":  {"Z": 6,  "name": "Carbon",        "aw": 12.011},
    "N":  {"Z": 7,  "name": "Nitrogen",      "aw": 14.007},
    "O":  {"Z": 8,  "name": "Oxygen",        "aw": 15.999},
    "F":  {"Z": 9,  "name": "Fluorine",      "aw": 18.998403163},
    "Ne": {"Z": 10, "name": "Neon",          "aw": 20.1797},
    "Na": {"Z": 11, "name": "Sodium",        "aw": 22.98976928},
    "Mg": {"Z": 12, "name": "Magnesium",     "aw": 24.305},
    "Al": {"Z": 13, "name": "Aluminium",     "aw": 26.9815385},
    "Si": {"Z": 14, "name": "Silicon",       "aw": 28.085},
    "P":  {"Z": 15, "name": "Phosphorus",    "aw": 30.973761998},
    "S":  {"Z": 16, "name": "Sulfur",        "aw": 32.06},
    "Cl": {"Z": 17, "name": "Chlorine",      "aw": 35.45},
    "Ar": {"Z": 18, "name": "Argon",         "aw": 39.948},
    "K":  {"Z": 19, "name": "Potassium",     "aw": 39.0983},
    "Ca": {"Z": 20, "name": "Calcium",       "aw": 40.078},
    "Sc": {"Z": 21, "name": "Scandium",      "aw": 44.955908},
    "Ti": {"Z": 22, "name": "Titanium",      "aw": 47.867},
    "V":  {"Z": 23, "name": "Vanadium",      "aw": 50.9415},
    "Cr": {"Z": 24, "name": "Chromium",      "aw": 51.9961},
    "Mn": {"Z": 25, "name": "Manganese",     "aw": 54.938044},
    "Fe": {"Z": 26, "name": "Iron",          "aw": 55.845},
    "Co": {"Z": 27, "name": "Cobalt",        "aw": 58.933194},
    "Ni": {"Z": 28, "name": "Nickel",        "aw": 58.6934},
    "Cu": {"Z": 29, "name": "Copper",        "aw": 63.546},
    "Zn": {"Z": 30, "name": "Zinc",          "aw": 65.38},
    "Ga": {"Z": 31, "name": "Gallium",       "aw": 69.723},
    "Ge": {"Z": 32, "name": "Germanium",     "aw": 72.630},
    "As": {"Z": 33, "name": "Arsenic",       "aw": 74.921595},
    "Se": {"Z": 34, "name": "Selenium",      "aw": 78.971},
    "Br": {"Z": 35, "name": "Bromine",       "aw": 79.904},
    "Kr": {"Z": 36, "name": "Krypton",       "aw": 83.798},
    "Rb": {"Z": 37, "name": "Rubidium",      "aw": 85.4678},
    "Sr": {"Z": 38, "name": "Strontium",     "aw": 87.62},
    "Y":  {"Z": 39, "name": "Yttrium",       "aw": 88.90584},
    "Zr": {"Z": 40, "name": "Zirconium",     "aw": 91.224},
    "Nb": {"Z": 41, "name": "Niobium",       "aw": 92.90637},
    "Mo": {"Z": 42, "name": "Molybdenum",    "aw": 95.95},
    "Tc": {"Z": 43, "name": "Technetium",    "aw": 98.0},
    "Ru": {"Z": 44, "name": "Ruthenium",     "aw": 101.07},
    "Rh": {"Z": 45, "name": "Rhodium",       "aw": 102.90550},
    "Pd": {"Z": 46, "name": "Palladium",     "aw": 106.42},
    "Ag": {"Z": 47, "name": "Silver",        "aw": 107.8682},
    "Cd": {"Z": 48, "name": "Cadmium",       "aw": 112.414},
    "In": {"Z": 49, "name": "Indium",        "aw": 114.818},
    "Sn": {"Z": 50, "name": "Tin",           "aw": 118.710},
    "Sb": {"Z": 51, "name": "Antimony",      "aw": 121.760},
    "Te": {"Z": 52, "name": "Tellurium",     "aw": 127.60},
    "I":  {"Z": 53, "name": "Iodine",        "aw": 126.90447},
    "Xe": {"Z": 54, "name": "Xenon",         "aw": 131.293},
    "Cs": {"Z": 55, "name": "Cesium",        "aw": 132.90545196},
    "Ba": {"Z": 56, "name": "Barium",        "aw": 137.327},
    "La": {"Z": 57, "name": "Lanthanum",     "aw": 138.90547},
    "Ce": {"Z": 58, "name": "Cerium",        "aw": 140.116},
    "Pr": {"Z": 59, "name": "Praseodymium",  "aw": 140.90766},
    "Nd": {"Z": 60, "name": "Neodymium",     "aw": 144.242},
    "Pm": {"Z": 61, "name": "Promethium",    "aw": 145.0},
    "Sm": {"Z": 62, "name": "Samarium",      "aw": 150.36},
    "Eu": {"Z": 63, "name": "Europium",      "aw": 151.964},
    "Gd": {"Z": 64, "name": "Gadolinium",    "aw": 157.25},
    "Tb": {"Z": 65, "name": "Terbium",       "aw": 158.92535},
    "Dy": {"Z": 66, "name": "Dysprosium",    "aw": 162.500},
    "Ho": {"Z": 67, "name": "Holmium",       "aw": 164.93033},
    "Er": {"Z": 68, "name": "Erbium",        "aw": 167.259},
    "Tm": {"Z": 69, "name": "Thulium",       "aw": 168.93422},
    "Yb": {"Z": 70, "name": "Ytterbium",     "aw": 173.045},
    "Lu": {"Z": 71, "name": "Lutetium",      "aw": 174.9668},
    "Hf": {"Z": 72, "name": "Hafnium",       "aw": 178.49},
    "Ta": {"Z": 73, "name": "Tantalum",      "aw": 180.94788},
    "W":  {"Z": 74, "name": "Tungsten",      "aw": 183.84},
    "Re": {"Z": 75, "name": "Rhenium",       "aw": 186.207},
    "Os": {"Z": 76, "name": "Osmium",        "aw": 190.23},
    "Ir": {"Z": 77, "name": "Iridium",       "aw": 192.217},
    "Pt": {"Z": 78, "name": "Platinum",      "aw": 195.084},
    "Au": {"Z": 79, "name": "Gold",          "aw": 196.966569},
    "Hg": {"Z": 80, "name": "Mercury",       "aw": 200.592},
    "Tl": {"Z": 81, "name": "Thallium",      "aw": 204.38},
    "Pb": {"Z": 82, "name": "Lead",          "aw": 207.2},
    "Bi": {"Z": 83, "name": "Bismuth",       "aw": 208.98040},
    "Po": {"Z": 84, "name": "Polonium",      "aw": 209.0},
    "At": {"Z": 85, "name": "Astatine",      "aw": 210.0},
    "Rn": {"Z": 86, "name": "Radon",         "aw": 222.0},
    "Fr": {"Z": 87, "name": "Francium",      "aw": 223.0},
    "Ra": {"Z": 88, "name": "Radium",        "aw": 226.0},
    "Ac": {"Z": 89, "name": "Actinium",      "aw": 227.0},
    "Th": {"Z": 90, "name": "Thorium",       "aw": 232.0377},
    "Pa": {"Z": 91, "name": "Protactinium",  "aw": 231.03588},
    "U":  {"Z": 92, "name": "Uranium",       "aw": 238.02891},
    "Np": {"Z": 93, "name": "Neptunium",     "aw": 237.0},
    "Pu": {"Z": 94, "name": "Plutonium",     "aw": 244.0},
    "Am": {"Z": 95, "name": "Americium",     "aw": 243.0},
    "Cm": {"Z": 96, "name": "Curium",        "aw": 247.0},
    "Bk": {"Z": 97, "name": "Berkelium",     "aw": 247.0},
    "Cf": {"Z": 98, "name": "Californium",   "aw": 251.0},
    "Es": {"Z": 99, "name": "Einsteinium",   "aw": 252.0},
    "Fm": {"Z": 100,"name": "Fermium",       "aw": 257.0},
    "Md": {"Z": 101,"name": "Mendelevium",   "aw": 258.0},
    "No": {"Z": 102,"name": "Nobelium",      "aw": 259.0},
    "Lr": {"Z": 103,"name": "Lawrencium",    "aw": 266.0},
    "Rf": {"Z": 104,"name": "Rutherfordium", "aw": 267.0},
    "Db": {"Z": 105,"name": "Dubnium",       "aw": 268.0},
    "Sg": {"Z": 106,"name": "Seaborgium",    "aw": 269.0},
    "Bh": {"Z": 107,"name": "Bohrium",       "aw": 270.0},
    "Hs": {"Z": 108,"name": "Hassium",       "aw": 269.0},
    "Mt": {"Z": 109,"name": "Meitnerium",    "aw": 278.0},
    "Ds": {"Z": 110,"name": "Darmstadtium",  "aw": 281.0},
    "Rg": {"Z": 111,"name": "Roentgenium",   "aw": 282.0},
    "Cn": {"Z": 112,"name": "Copernicium",   "aw": 285.0},
    "Nh": {"Z": 113,"name": "Nihonium",      "aw": 286.0},
    "Fl": {"Z": 114,"name": "Flerovium",     "aw": 289.0},
    "Mc": {"Z": 115,"name": "Moscovium",     "aw": 290.0},
    "Lv": {"Z": 116,"name": "Livermorium",   "aw": 293.0},
    "Ts": {"Z": 117,"name": "Tennessine",    "aw": 294.0},
    "Og": {"Z": 118,"name": "Oganesson",     "aw": 294.0},
}

def get_element(symbol_or_name: str) -> Optional[Dict[str, Any]]:
    if not symbol_or_name:
        return None
    s = symbol_or_name.strip()
    # symbol
    if s in PERIODIC_TABLE:
        return PERIODIC_TABLE[s]
    # name lookup
    sl = s.lower()
    for sym, rec in PERIODIC_TABLE.items():
        if rec.get("name", "").lower() == sl:
            return {**rec, "symbol": sym}
    return None



def interpret_atom_count_composition(query: str) -> Optional[Dict[str, Any]]:
    """Interpret simple atom-count composition questions deterministically.

    This is a formula/composition parser, not a static factual answer pool. It
    converts explicit counts such as "2 O elements and 1 H element" into a
    molecular formula candidate and basic molar-mass proof. It does not claim
    that every parsed formula is a stable isolatable compound.
    """
    raw = str(query or "")
    if not raw.strip():
        return None
    low = raw.lower()
    if not re.search(r"\b(compound|formula|molecule|mix|combine|combining|formed|make|get)\b", low):
        return None
    if not re.search(r"\d+", low):
        return None

    name_to_symbol = {str(rec.get("name") or "").lower(): sym for sym, rec in PERIODIC_TABLE.items()}
    tokens: List[Tuple[str, int]] = []
    patterns = [
        # Match long element names before 1-2 letter symbols so "oxygen" is
        # not truncated to "ox". Symbols are still normalized below.
        r"(\d+)\s*(?:atoms?\s+of\s+|elements?\s+of\s+)?([A-Za-z]+)\s*(?:atoms?|atom|elements?|element)?",
        r"([A-Za-z]+)\s*(?:atoms?|atom|elements?|element)?\s*[:=x]\s*(\d+)",
    ]
    for pattern in patterns:
        for m in re.finditer(pattern, raw, flags=re.I):
            if m.group(1).isdigit():
                count_s, token = m.group(1), m.group(2)
            else:
                token, count_s = m.group(1), m.group(2)
            try:
                count = int(count_s)
            except Exception:
                continue
            if count <= 0 or count > 999:
                continue
            token_clean = str(token or "").strip().strip(".,;:()[]{}")
            if not token_clean:
                continue
            symbol = None
            if len(token_clean) <= 2:
                candidate = token_clean[0].upper() + (token_clean[1:].lower() if len(token_clean) > 1 else "")
                if candidate in PERIODIC_TABLE:
                    symbol = candidate
            if symbol is None:
                symbol = name_to_symbol.get(token_clean.lower())
            if symbol:
                tokens.append((symbol, count))
    if not tokens:
        return None

    counts: Dict[str, int] = {}
    for sym, count in tokens:
        counts[sym] = counts.get(sym, 0) + count
    if not counts or len(counts) < 1:
        return None

    def hill_order(sym: str) -> Tuple[int, str]:
        if "C" in counts:
            if sym == "C":
                return (0, sym)
            if sym == "H":
                return (1, sym)
            return (2, sym)
        # In simple inorganic/hydrogen examples, keep H first when present so
        # explicit H/O formula questions display as H2O or HO2 rather than OH2/O2H.
        if sym == "H":
            return (0, sym)
        return (1, sym)

    ordered = sorted(counts.keys(), key=hill_order)
    formula = "".join(sym + (str(counts[sym]) if counts[sym] != 1 else "") for sym in ordered)
    molar_mass = 0.0
    parts = []
    for sym in ordered:
        rec = PERIODIC_TABLE.get(sym, {})
        aw = float(rec.get("aw") or 0.0)
        molar_mass += aw * counts[sym]
        parts.append({"symbol": sym, "name": rec.get("name"), "count": counts[sym], "atomic_weight": aw})

    known_name = None
    caution = "Formula derived from explicit atom counts; stability/common compound identity is not assumed."
    if counts == {"H": 2, "O": 1}:
        known_name = "water"
        caution = "This atom-count formula corresponds to water."
    elif counts == {"H": 1, "O": 2}:
        caution = "This is HO₂ by atom count, not water. Water is H₂O: two hydrogen atoms and one oxygen atom."

    return {
        "formula": formula,
        "counts": dict(counts),
        "ordered_symbols": ordered,
        "parts": parts,
        "molar_mass": molar_mass,
        "known_name": known_name,
        "caution": caution,
    }


# =============================================================================
# FORMULA LIBRARY (HARD-CODED SCIENCE / ENGINEERING KNOWLEDGE)
# =============================================================================

@dataclass
class Formula:
    name: str
    domain: str
    equation: str
    variables: Dict[str, str]        # var -> description
    units: Dict[str, str]            # var -> unit symbol/name
    dims: Dict[str, Dimension]       # var -> dimensional vector
    solve: Callable[[Dict[str, float]], Dict[str, float]]  # returns computed vars
    notes: str = ""

class FormulaLibrary:
    """
    Hard-coded formulas + deterministic solvers.
    This is the “enterprise knowledge base” for math-driven reasoning.
    """
    def __init__(self, units: UnitRegistry) -> None:
        self.units = units
        self.formulas: Dict[str, Formula] = {}
        self._init_core()

    def register(self, f: Formula) -> None:
        self.formulas[f.name.lower()] = f

    def find(self, hint: str) -> List[Formula]:
        h = _lower(hint)
        out = []
        for k, f in self.formulas.items():
            if h in k or h in f.domain.lower() or h in f.equation.lower():
                out.append(f)
        return out

    def _init_core(self) -> None:
        # Base dims
        L = Dimension(L=1)
        M = Dimension(M=1)
        T = Dimension(T=1)
        I = Dimension(I=1)
        Th = Dimension(Th=1)

        # Derived dims
        N_dim = M * L / (T ** 2)            # newton
        J_dim = N_dim * L                   # joule
        W_dim = J_dim / T                   # watt
        Pa_dim = N_dim / (L ** 2)           # pascal
        V_dim = (M * (L ** 2)) / (T ** 3) / I
        Ohm_dim = V_dim / I

        # Newton 2nd law: F = m a
        def solve_n2(known: Dict[str, Any]) -> Dict[str, Any]:
            """Newton's 2nd Law overload: supports scalar OR Vec3 for F and a.

            Rules:
              - m must be scalar (kg)
              - a may be scalar (m/s^2) or Vec3 (m/s^2)
              - F may be scalar (N) or Vec3 (N)

            Inversion semantics:
              - If solving for a with F Vec3 => a Vec3
              - If solving for m with F Vec3 and a Vec3 => m scalar only if colinear (direction consistent)
            """
            out: Dict[str, Any] = {}

            m_val = known.get("m", None)
            a_val = known.get("a", None)
            f_val = known.get("F", None)

            # Guard: mass must be scalar
            if _is_vec3(m_val) or _is_tensor33(m_val):
                raise ValueError("m (mass) must be a scalar (kg), not a vector/tensor.")

            # Compute F
            if m_val is not None and a_val is not None and f_val is None:
                m = _require_scalar("m", m_val)
                if _is_vec3(a_val):
                    # Force vector: F = m * a
                    a: Vec3 = a_val
                    out["F"] = _vec3_scale_dim(a, m, M)  # dim: (L/T^2) * M = N
                else:
                    a = _require_scalar("a", a_val)
                    out["F"] = m * a

            # Compute a
            if f_val is not None and m_val is not None and a_val is None:
                m = _require_scalar("m", m_val)
                if m == 0:
                    raise ValueError("m cannot be zero.")
                if _is_vec3(f_val):
                    F: Vec3 = f_val
                    out["a"] = _vec3_div_dim(F, m, M)  # dim: N / M = L/T^2
                else:
                    F = _require_scalar("F", f_val)
                    out["a"] = F / m

            # Compute m
            if f_val is not None and a_val is not None and m_val is None:
                if _is_vec3(f_val) and _is_vec3(a_val):
                    F: Vec3 = f_val
                    a: Vec3 = a_val
                    if a.magnitude() == 0:
                        raise ValueError("a cannot be zero.")
                    # If vectors are not colinear, scalar mass is not well-defined
                    if not _colinear_vecs(F, a):
                        raise ValueError("Cannot solve scalar m from non-colinear F and a vectors.")
                    out["m"] = F.magnitude() / a.magnitude()
                elif (not _is_vec3(f_val)) and (not _is_vec3(a_val)):
                    F = _require_scalar("F", f_val)
                    a = _require_scalar("a", a_val)
                    if a == 0:
                        raise ValueError("a cannot be zero.")
                    out["m"] = F / a
                else:
                    # Mixed scalar/vector: require scalar solve using magnitudes
                    if _is_vec3(f_val):
                        F: Vec3 = f_val
                        a = _require_scalar("a", a_val)
                        if a == 0:
                            raise ValueError("a cannot be zero.")
                        out["m"] = F.magnitude() / abs(a)
                    else:
                        F = _require_scalar("F", f_val)
                        a: Vec3 = a_val
                        if a.magnitude() == 0:
                            raise ValueError("a cannot be zero.")
                        out["m"] = abs(F) / a.magnitude()

            return out

        self.register(Formula(
            name="Newtons Second Law",
            domain="physics.mechanics",
            equation="F = m * a",
            variables={"F": "Force", "m": "Mass", "a": "Acceleration"},
            units={"F": "N", "m": "kg", "a": "m/s^2"},
            dims={"F": N_dim, "m": M, "a": L/(T**2)},
            solve=solve_n2,
            notes="Deterministic mechanics baseline."
        ))

        # Momentum: p = m * v  (vector-capable)
        def solve_p_m_v(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            m_val = known.get("m", None)
            v_val = known.get("v", None)
            p_val = known.get("p", None)

            if _is_vec3(m_val) or _is_tensor33(m_val):
                raise ValueError("m (mass) must be scalar (kg).")

            # p = m v
            if m_val is not None and v_val is not None and p_val is None:
                m = _require_scalar("m", m_val)
                if _is_vec3(v_val):
                    v: Vec3 = v_val
                    out["p"] = _vec3_scale_dim(v, m, M)  # dim: (L/T) * M
                else:
                    v = _require_scalar("v", v_val)
                    out["p"] = m * v

            # v = p / m
            if p_val is not None and m_val is not None and v_val is None:
                m = _require_scalar("m", m_val)
                if m == 0:
                    raise ValueError("m cannot be zero.")
                if _is_vec3(p_val):
                    p: Vec3 = p_val
                    out["v"] = _vec3_div_dim(p, m, M)
                else:
                    p = _require_scalar("p", p_val)
                    out["v"] = p / m

            # m = |p| / |v| (only well-defined if both are vectors and colinear, or both scalars)
            if p_val is not None and v_val is not None and m_val is None:
                if _is_vec3(p_val) and _is_vec3(v_val):
                    p: Vec3 = p_val
                    v: Vec3 = v_val
                    if v.magnitude() == 0:
                        raise ValueError("v cannot be zero.")
                    if not _colinear_vecs(p, v):
                        raise ValueError("Cannot solve scalar m from non-colinear p and v vectors.")
                    out["m"] = p.magnitude() / v.magnitude()
                elif (not _is_vec3(p_val)) and (not _is_vec3(v_val)):
                    p = _require_scalar("p", p_val)
                    v = _require_scalar("v", v_val)
                    if v == 0:
                        raise ValueError("v cannot be zero.")
                    out["m"] = p / v
                else:
                    # Mixed scalar/vector => use magnitudes
                    if _is_vec3(p_val):
                        p: Vec3 = p_val
                        v = _require_scalar("v", v_val)
                        if v == 0:
                            raise ValueError("v cannot be zero.")
                        out["m"] = p.magnitude() / abs(v)
                    else:
                        p = _require_scalar("p", p_val)
                        v: Vec3 = v_val
                        if v.magnitude() == 0:
                            raise ValueError("v cannot be zero.")
                        out["m"] = abs(p) / v.magnitude()

            return out

        self.register(Formula(
            name="Linear Momentum",
            domain="physics.mechanics",
            equation="p = m * v",
            variables={"p": "Momentum", "m": "Mass", "v": "Velocity"},
            units={"p": "kg*m/s", "m": "kg", "v": "m/s"},
            dims={"p": M*L/T, "m": M, "v": L/T},
            solve=solve_p_m_v,
            notes="Vector-capable momentum solver for robotics dynamics."
        ))

        # Torque: τ = r × F  (forward solve; robotics-grade)
        def solve_tau_r_cross_F(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            r_val = known.get("r", None)
            f_val = known.get("F", None)
            tau_val = known.get("tau", None)

            if tau_val is None and r_val is not None and f_val is not None:
                if not _is_vec3(r_val) or not _is_vec3(f_val):
                    raise ValueError("Torque solve requires r and F as Vec3.")
                r: Vec3 = r_val
                Fv: Vec3 = f_val
                out["tau"] = r.cross(Fv)  # dim: L * N
            return out

        tau_dim = N_dim * L
        self.register(Formula(
            name="Torque (Cross Product)",
            domain="physics.mechanics",
            equation="tau = r × F",
            variables={"tau": "Torque vector", "r": "Position/lever arm", "F": "Force vector"},
            units={"tau": "N*m", "r": "m", "F": "N"},
            dims={"tau": tau_dim, "r": L, "F": N_dim},
            solve=solve_tau_r_cross_F,
            notes="Forward torque computation (vector cross). Inversion is intentionally conservative."
        ))

        # Kinetic energy: KE = 1/2 m v^2
        def solve_ke(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            m_val = known.get("m", None)
            v_val = known.get("v", None)
            ke_val = known.get("KE", None)

            if _is_vec3(m_val) or _is_tensor33(m_val):
                raise ValueError("m (mass) must be scalar (kg).")

            # KE = 1/2 m |v|^2
            if m_val is not None and v_val is not None and ke_val is None:
                m = _require_scalar("m", m_val)
                if _is_vec3(v_val):
                    v: Vec3 = v_val
                    out["KE"] = 0.5 * m * (v.magnitude() ** 2)
                else:
                    v = _require_scalar("v", v_val)
                    out["KE"] = 0.5 * m * (v ** 2)

            # |v| = sqrt(2 KE / m)
            if ke_val is not None and m_val is not None and v_val is None:
                m = _require_scalar("m", m_val)
                if m == 0:
                    raise ValueError("m cannot be zero.")
                KE = _require_scalar("KE", ke_val)
                out["v"] = math.sqrt((2 * KE) / m)

            # m = 2 KE / |v|^2
            if ke_val is not None and v_val is not None and m_val is None:
                KE = _require_scalar("KE", ke_val)
                if _is_vec3(v_val):
                    v: Vec3 = v_val
                    spd2 = v.magnitude() ** 2
                    if spd2 == 0:
                        raise ValueError("v cannot be zero.")
                    out["m"] = (2 * KE) / spd2
                else:
                    v = _require_scalar("v", v_val)
                    if v == 0:
                        raise ValueError("v cannot be zero.")
                    out["m"] = (2 * KE) / (v ** 2)

            return out

        self.register(Formula(
            name="Kinetic Energy",
            domain="physics.energy",
            equation="KE = 0.5 * m * v^2",
            variables={"KE": "Kinetic Energy", "m": "Mass", "v": "Velocity"},
            units={"KE": "J", "m": "kg", "v": "m/s"},
            dims={"KE": J_dim, "m": M, "v": L/T},
            solve=solve_ke
        ))

        # Gravity force: Fg = m * g
        def solve_gravity_force(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            m_val = known.get("m")
            g_val = known.get("g", 9.80665)
            fg_val = known.get("Fg")
            if m_val is not None and g_val is not None and fg_val is None:
                out["Fg"] = _require_scalar("m", m_val) * _require_scalar("g", g_val)
            if fg_val is not None and g_val is not None and m_val is None:
                g = _require_scalar("g", g_val)
                if g == 0:
                    raise ValueError("g cannot be zero.")
                out["m"] = _require_scalar("Fg", fg_val) / g
            if fg_val is not None and m_val is not None and "g" not in known:
                m = _require_scalar("m", m_val)
                if m == 0:
                    raise ValueError("m cannot be zero.")
                out["g"] = _require_scalar("Fg", fg_val) / m
            return out

        self.register(Formula(
            name="Gravity Force",
            domain="physics.mechanics.gravity",
            equation="Fg = m * g",
            variables={"Fg": "Gravity force", "m": "Mass", "g": "Gravitational acceleration"},
            units={"Fg": "N", "m": "kg", "g": "m/s^2"},
            dims={"Fg": N_dim, "m": M, "g": L/(T**2)},
            solve=solve_gravity_force,
            notes="Embodied gravity-force baseline for robotics, vehicles, drones, and lifting/lowering scenarios."
        ))

        # Gravitational potential energy: PE = m * g * h
        def solve_potential_energy(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            m_val = known.get("m")
            g_val = known.get("g", 9.80665)
            h_val = known.get("h")
            pe_val = known.get("PE")
            if m_val is not None and g_val is not None and h_val is not None and pe_val is None:
                out["PE"] = _require_scalar("m", m_val) * _require_scalar("g", g_val) * _require_scalar("h", h_val)
            if pe_val is not None and g_val is not None and h_val is not None and m_val is None:
                denom = _require_scalar("g", g_val) * _require_scalar("h", h_val)
                if denom == 0:
                    raise ValueError("g*h cannot be zero.")
                out["m"] = _require_scalar("PE", pe_val) / denom
            if pe_val is not None and m_val is not None and g_val is not None and h_val is None:
                denom = _require_scalar("m", m_val) * _require_scalar("g", g_val)
                if denom == 0:
                    raise ValueError("m*g cannot be zero.")
                out["h"] = _require_scalar("PE", pe_val) / denom
            return out

        self.register(Formula(
            name="Gravitational Potential Energy",
            domain="physics.energy.gravity",
            equation="PE = m * g * h",
            variables={"PE": "Potential energy", "m": "Mass", "g": "Gravitational acceleration", "h": "Height change"},
            units={"PE": "J", "m": "kg", "g": "m/s^2", "h": "m"},
            dims={"PE": J_dim, "m": M, "g": L/(T**2), "h": L},
            solve=solve_potential_energy,
            notes="Lifting/lowering energy baseline; sign/direction should be handled by scenario context."
        ))

        # Mechanical work: W = F * d * cos(theta)
        def solve_mechanical_work(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            F_val = known.get("F")
            d_val = known.get("d")
            theta = known.get("theta", known.get("theta_rad", None))
            if theta is None and "theta_deg" in known:
                theta = math.radians(_require_scalar("theta_deg", known["theta_deg"]))
            if theta is None:
                theta = 0.0
            W_val = known.get("W")
            c = math.cos(_require_scalar("theta", theta))
            if F_val is not None and d_val is not None and W_val is None:
                out["W"] = _require_scalar("F", F_val) * _require_scalar("d", d_val) * c
            if W_val is not None and d_val is not None and F_val is None:
                denom = _require_scalar("d", d_val) * c
                if denom == 0:
                    raise ValueError("d*cos(theta) cannot be zero.")
                out["F"] = _require_scalar("W", W_val) / denom
            if W_val is not None and F_val is not None and d_val is None:
                denom = _require_scalar("F", F_val) * c
                if denom == 0:
                    raise ValueError("F*cos(theta) cannot be zero.")
                out["d"] = _require_scalar("W", W_val) / denom
            return out

        self.register(Formula(
            name="Mechanical Work",
            domain="physics.energy.work",
            equation="W = F * d * cos(theta)",
            variables={"W": "Work", "F": "Force", "d": "Displacement", "theta": "Angle between force and displacement"},
            units={"W": "J", "F": "N", "d": "m", "theta": "rad"},
            dims={"W": J_dim, "F": N_dim, "d": L, "theta": Dimension()},
            solve=solve_mechanical_work,
            notes="Direction-aware work estimate for robotics, vehicles, drones, and controlled motion."
        ))

        # Mechanical power: P = W / t
        def solve_mechanical_power(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            W_val = known.get("W")
            t_val = known.get("t")
            P_val = known.get("P")
            if W_val is not None and t_val is not None and P_val is None:
                t = _require_scalar("t", t_val)
                if t == 0:
                    raise ValueError("t cannot be zero.")
                out["P"] = _require_scalar("W", W_val) / t
            if P_val is not None and t_val is not None and W_val is None:
                out["W"] = _require_scalar("P", P_val) * _require_scalar("t", t_val)
            if W_val is not None and P_val is not None and t_val is None:
                P = _require_scalar("P", P_val)
                if P == 0:
                    raise ValueError("P cannot be zero.")
                out["t"] = _require_scalar("W", W_val) / P
            return out

        self.register(Formula(
            name="Mechanical Power",
            domain="physics.power.mechanical",
            equation="P = W / t",
            variables={"P": "Power", "W": "Work", "t": "Time"},
            units={"P": "W", "W": "J", "t": "s"},
            dims={"P": W_dim, "W": J_dim, "t": T},
            solve=solve_mechanical_power,
            notes="Time-normalized work rate for embodied power planning."
        ))

        # Friction force: Ff = mu * N
        def solve_friction_force(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            mu_val = known.get("mu")
            N_val = known.get("N")
            Ff_val = known.get("Ff")
            if mu_val is not None and N_val is not None and Ff_val is None:
                out["Ff"] = _require_scalar("mu", mu_val) * _require_scalar("N", N_val)
            if Ff_val is not None and N_val is not None and mu_val is None:
                Nn = _require_scalar("N", N_val)
                if Nn == 0:
                    raise ValueError("N cannot be zero.")
                out["mu"] = _require_scalar("Ff", Ff_val) / Nn
            if Ff_val is not None and mu_val is not None and N_val is None:
                mu = _require_scalar("mu", mu_val)
                if mu == 0:
                    raise ValueError("mu cannot be zero.")
                out["N"] = _require_scalar("Ff", Ff_val) / mu
            return out

        self.register(Formula(
            name="Friction Force",
            domain="physics.mechanics.terrain",
            equation="Ff = mu * N",
            variables={"Ff": "Friction force", "mu": "Coefficient of friction", "N": "Normal force"},
            units={"Ff": "N", "mu": "dimensionless", "N": "N"},
            dims={"Ff": N_dim, "mu": Dimension(), "N": N_dim},
            solve=solve_friction_force,
            notes="Surface-resistance estimate for wheels, tracks, feet, and vehicles."
        ))

        # Incline force component: F_parallel = m * g * sin(theta)
        def solve_incline_force(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            m_val = known.get("m")
            g_val = known.get("g", 9.80665)
            theta = known.get("theta", known.get("theta_rad", None))
            if theta is None and "theta_deg" in known:
                theta = math.radians(_require_scalar("theta_deg", known["theta_deg"]))
            fp_val = known.get("F_parallel")
            if m_val is not None and g_val is not None and theta is not None and fp_val is None:
                out["F_parallel"] = _require_scalar("m", m_val) * _require_scalar("g", g_val) * math.sin(_require_scalar("theta", theta))
            return out

        self.register(Formula(
            name="Incline Force Component",
            domain="physics.mechanics.vehicle_dynamics",
            equation="F_parallel = m * g * sin(theta)",
            variables={"F_parallel": "Gravity force along slope", "m": "Mass", "g": "Gravitational acceleration", "theta": "Slope angle"},
            units={"F_parallel": "N", "m": "kg", "g": "m/s^2", "theta": "rad"},
            dims={"F_parallel": N_dim, "m": M, "g": L/(T**2), "theta": Dimension()},
            solve=solve_incline_force,
            notes="Slope load for vehicles, drones during terrain-relative operations, wheeled/tracked robots, and incline movement."
        ))

        # Drag force: Fd = 0.5 * rho * v^2 * Cd * A
        def solve_drag_force(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            rho = known.get("rho")
            v = known.get("v")
            Cd = known.get("Cd")
            A = known.get("A")
            Fd = known.get("Fd")
            if rho is not None and v is not None and Cd is not None and A is not None and Fd is None:
                out["Fd"] = 0.5 * _require_scalar("rho", rho) * (_require_scalar("v", v) ** 2) * _require_scalar("Cd", Cd) * _require_scalar("A", A)
            return out

        self.register(Formula(
            name="Drag Force",
            domain="physics.aerodynamics.fluids",
            equation="Fd = 0.5 * rho * v^2 * Cd * A",
            variables={"Fd": "Drag force", "rho": "Fluid density", "v": "Velocity", "Cd": "Drag coefficient", "A": "Reference area"},
            units={"Fd": "N", "rho": "kg/m^3", "v": "m/s", "Cd": "dimensionless", "A": "m^2"},
            dims={"Fd": N_dim, "rho": M/(L**3), "v": L/T, "Cd": Dimension(), "A": L**2},
            solve=solve_drag_force,
            notes="Aerodynamic/fluid resistance estimate for drones, vehicles, and marine/aerial bodies."
        ))

        # Electrical energy: E = V * I * t
        def solve_electrical_energy(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            Vv = known.get("V")
            Ii = known.get("I")
            t = known.get("t")
            E = known.get("E")
            if Vv is not None and Ii is not None and t is not None and E is None:
                out["E"] = _require_scalar("V", Vv) * _require_scalar("I", Ii) * _require_scalar("t", t)
            if E is not None and Vv is not None and Ii is not None and t is None:
                denom = _require_scalar("V", Vv) * _require_scalar("I", Ii)
                if denom == 0:
                    raise ValueError("V*I cannot be zero.")
                out["t"] = _require_scalar("E", E) / denom
            return out

        self.register(Formula(
            name="Electrical Energy",
            domain="ee.power.energy",
            equation="E = V * I * t",
            variables={"E": "Electrical energy", "V": "Voltage", "I": "Current", "t": "Time"},
            units={"E": "J", "V": "V", "I": "A", "t": "s"},
            dims={"E": J_dim, "V": V_dim, "I": I, "t": T},
            solve=solve_electrical_energy,
            notes="Battery/actuator/input energy estimate for Energetics."
        ))

        # Efficiency loss: waste = input - useful ; eta = useful / input
        def solve_efficiency_loss(known: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            input_e = known.get("input") or known.get("Ein")
            useful = known.get("useful") or known.get("Eout")
            waste = known.get("waste")
            eta = known.get("eta")
            if input_e is not None and useful is not None:
                inp = _require_scalar("input", input_e)
                use = _require_scalar("useful", useful)
                if waste is None:
                    out["waste"] = inp - use
                if eta is None:
                    if inp == 0:
                        raise ValueError("input cannot be zero.")
                    out["eta"] = use / inp
            return out

        self.register(Formula(
            name="Efficiency Loss",
            domain="physics.energy.efficiency",
            equation="waste = input - useful ; eta = useful / input",
            variables={"waste": "Waste energy", "input": "Input energy", "useful": "Useful output energy", "eta": "Efficiency"},
            units={"waste": "J", "input": "J", "useful": "J", "eta": "dimensionless"},
            dims={"waste": J_dim, "input": J_dim, "useful": J_dim, "eta": Dimension()},
            solve=solve_efficiency_loss,
            notes="Heat/waste estimate support for Energetics; hardware recovery requires actual regenerative hardware."
        ))

        # Ohm's law: V = I R
        def solve_ohm(known: Dict[str, float]) -> Dict[str, float]:
            out = {}
            if "I" in known and "R" in known and "V" not in known:
                out["V"] = known["I"] * known["R"]
            if "V" in known and "R" in known and "I" not in known:
                if known["R"] == 0:
                    raise ValueError("R cannot be zero.")
                out["I"] = known["V"] / known["R"]
            if "V" in known and "I" in known and "R" not in known:
                if known["I"] == 0:
                    raise ValueError("I cannot be zero.")
                out["R"] = known["V"] / known["I"]
            return out

        self.register(Formula(
            name="Ohms Law",
            domain="ee.circuits",
            equation="V = I * R",
            variables={"V": "Voltage", "I": "Current", "R": "Resistance"},
            units={"V": "V", "I": "A", "R": "ohm"},
            dims={"V": V_dim, "I": I, "R": Ohm_dim},
            solve=solve_ohm
        ))

        # Power electrical: P = V I
        def solve_pvi(known: Dict[str, float]) -> Dict[str, float]:
            out = {}
            if "V" in known and "I" in known and "P" not in known:
                out["P"] = known["V"] * known["I"]
            if "P" in known and "V" in known and "I" not in known:
                if known["V"] == 0:
                    raise ValueError("V cannot be zero.")
                out["I"] = known["P"] / known["V"]
            if "P" in known and "I" in known and "V" not in known:
                if known["I"] == 0:
                    raise ValueError("I cannot be zero.")
                out["V"] = known["P"] / known["I"]
            return out

        self.register(Formula(
            name="Electrical Power",
            domain="ee.power",
            equation="P = V * I",
            variables={"P": "Power", "V": "Voltage", "I": "Current"},
            units={"P": "W", "V": "V", "I": "A"},
            dims={"P": W_dim, "V": V_dim, "I": I},
            solve=solve_pvi
        ))

        # Thermodynamics: Q = ΔU + W  -> ΔU = Q - W
        def solve_firstlaw(known: Dict[str, float]) -> Dict[str, float]:
            out = {}
            if "Q" in known and "W" in known and "dU" not in known:
                out["dU"] = known["Q"] - known["W"]
            if "dU" in known and "W" in known and "Q" not in known:
                out["Q"] = known["dU"] + known["W"]
            if "Q" in known and "dU" in known and "W" not in known:
                out["W"] = known["Q"] - known["dU"]
            return out

        self.register(Formula(
            name="First Law Thermodynamics",
            domain="mech.thermo",
            equation="Q = dU + W",
            variables={"Q": "Heat added", "dU": "Change in internal energy", "W": "Work done"},
            units={"Q": "J", "dU": "J", "W": "J"},
            dims={"Q": J_dim, "dU": J_dim, "W": J_dim},
            solve=solve_firstlaw
        ))

        # Fluid: Reynolds number Re = rho v D / mu
        def solve_re(known: Dict[str, float]) -> Dict[str, float]:
            out = {}
            if all(k in known for k in ("rho", "v", "D", "mu")) and "Re" not in known:
                out["Re"] = (known["rho"] * known["v"] * known["D"]) / known["mu"]
            return out

        self.register(Formula(
            name="Reynolds Number",
            domain="mech.fluids",
            equation="Re = rho * v * D / mu",
            variables={"Re": "Reynolds number", "rho": "Density", "v": "Velocity", "D": "Diameter", "mu": "Dynamic viscosity"},
            units={"Re": "dimensionless", "rho": "kg/m^3", "v": "m/s", "D": "m", "mu": "Pa*s"},
            dims={"Re": Dimension(), "rho": M/(L**3), "v": L/T, "D": L, "mu": Pa_dim*T},
            solve=solve_re
        ))

        # Ideal Gas Law: P V = n R T  (P in Pa, V in m^3, n in mol, T in K)
        def solve_ideal_gas(known: Dict[str, float]) -> Dict[str, float]:
            out: Dict[str, float] = {}
            R = PHYS_CONSTANTS["R"]
            P = known.get("P")
            Vv = known.get("V")
            n = known.get("n")
            Tt = known.get("T")
            # Solve for any missing single variable
            if P is None and Vv is not None and n is not None and Tt is not None:
                if Vv == 0:
                    raise ValueError("V cannot be zero.")
                out["P"] = (n * R * Tt) / Vv
            elif Vv is None and P is not None and n is not None and Tt is not None:
                if P == 0:
                    raise ValueError("P cannot be zero.")
                out["V"] = (n * R * Tt) / P
            elif n is None and P is not None and Vv is not None and Tt is not None:
                if (R * Tt) == 0:
                    raise ValueError("R*T cannot be zero.")
                out["n"] = (P * Vv) / (R * Tt)
            elif Tt is None and P is not None and Vv is not None and n is not None:
                if (n * R) == 0:
                    raise ValueError("n*R cannot be zero.")
                out["T"] = (P * Vv) / (n * R)
            return out

        self.register(Formula(
            name="Ideal Gas Law",
            domain="chem.thermo",
            equation="P * V = n * R * T",
            variables={"P": "Pressure", "V": "Volume", "n": "Moles", "T": "Temperature"},
            units={"P": "Pa", "V": "m^3", "n": "mol", "T": "K"},
            dims={"P": Pa_dim, "V": L**3, "n": Dimension(N=1), "T": Th},
            solve=solve_ideal_gas,
            notes="Assumes ideal gas behavior; R is universal gas constant."
        ))

        # pH definition: pH = -log10([H+]) where [H+] in mol/L
        def solve_ph(known: Dict[str, float]) -> Dict[str, float]:
            out: Dict[str, float] = {}
            ph = known.get("pH")
            H = known.get("H")  # hydrogen ion concentration
            if ph is None and H is not None:
                if H <= 0:
                    raise ValueError("[H+] must be > 0.")
                out["pH"] = -math.log10(H)
            elif H is None and ph is not None:
                out["H"] = 10 ** (-ph)
            return out

        self.register(Formula(
            name="pH Definition",
            domain="chem.acidbase",
            equation="pH = -log10([H+])",
            variables={"pH": "Acidity (pH)", "H": "Hydrogen ion concentration [H+]"},
            units={"pH": "dimensionless", "H": "mol/L"},
            dims={"pH": Dimension(), "H": Dimension(N=1) / (L**3)},
            solve=solve_ph,
            notes="Uses base-10 logarithm; assumes aqueous solution."
        ))

        # Mass–Energy equivalence: E = m c^2
        def solve_emc2(known: Dict[str, float]) -> Dict[str, float]:
            out: Dict[str, float] = {}
            c = PHYS_CONSTANTS["c"]
            E = known.get("E")
            m = known.get("m")
            if E is None and m is not None:
                out["E"] = m * (c ** 2)
            elif m is None and E is not None:
                out["m"] = E / (c ** 2)
            return out

        self.register(Formula(
            name="Mass-Energy Equivalence",
            domain="physics.relativity",
            equation="E = m * c^2",
            variables={"E": "Energy", "m": "Mass"},
            units={"E": "J", "m": "kg"},
            dims={"E": J_dim, "m": M},
            solve=solve_emc2,
            notes="Relativistic rest energy."
        ))

        # Radioactive decay: N = N0 * exp(-lambda * t)
        def solve_decay(known: Dict[str, float]) -> Dict[str, float]:
            out: Dict[str, float] = {}
            N = known.get("N")
            N0 = known.get("N0")
            lam = known.get("lambda")
            t = known.get("t")
            # compute N
            if N is None and N0 is not None and lam is not None and t is not None:
                out["N"] = N0 * math.exp(-lam * t)
            # compute lambda
            if lam is None and N is not None and N0 is not None and t is not None:
                if N <= 0 or N0 <= 0 or t == 0:
                    raise ValueError("Require N>0, N0>0, t!=0.")
                out["lambda"] = -math.log(N / N0) / t
            # compute t
            if t is None and N is not None and N0 is not None and lam is not None:
                if N <= 0 or N0 <= 0 or lam == 0:
                    raise ValueError("Require N>0, N0>0, lambda!=0.")
                out["t"] = -math.log(N / N0) / lam
            return out

        self.register(Formula(
            name="Radioactive Decay",
            domain="physics.nuclear",
            equation="N = N0 * exp(-lambda * t)",
            variables={"N": "Remaining quantity", "N0": "Initial quantity", "lambda": "Decay constant", "t": "Time"},
            units={"N": "count", "N0": "count", "lambda": "1/s", "t": "s"},
            dims={"N": Dimension(), "N0": Dimension(), "lambda": Dimension() / T, "t": T},
            solve=solve_decay,
            notes="Exponential decay law. Half-life t1/2 = ln(2)/lambda."
        ))



# =============================================================================
# LOGIC + REASONING ENGINE (SELECT FORMULA, SOLVE, EXPLAIN)
# =============================================================================

@dataclass
class SolveResult:
    ok: bool
    kind: str  # calc|convert|solve|explain|translate
    value: Any = None
    text: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    meaning: Optional[MeaningGraph] = None


# =============================================================================
# GOVERNED MATHEMATICAL GRAMMAR AND LOCAL SYMBOLIC/NUMERICAL COMPUTATION
# Additive v9.1.0a math expansion. No user Python, imports, attributes, I/O or
# execution authority. Heavy algorithms run in this same source file's bounded
# worker, not in the chat process. No dependency is downloaded at runtime.
# =============================================================================
_MATH_MAX_TEXT = 4096
_MATH_MAX_NODES = 384
_MATH_MAX_ITEMS = 256
_MATH_TIMEOUT = 12
from threading import BoundedSemaphore as _MathSemaphore
_MATH_WORKER_SLOTS = _MathSemaphore(2)
_QUANTUM_MATH_OPS = frozenset("qstate qft iqft qmeasure qdensity qgrover".split())
_MATH_OPS = _QUANTUM_MATH_OPS | frozenset("""
sqrt cbrt root abs floor ceil round sign min max sum prod product factorial
sin cos tan sec csc cot asin acos atan atan2 sinh cosh tanh asinh acosh atanh
log ln log2 log10 exp gammafn erf erfc beta zeta choose permutations gcd lcm
isprime primefactors fibonacci mod powmod modinverse rational decimal percent
simplify expand factor cancel apart together discriminant solve solveset
linsolve nonlinsolve substitute compose define proportional equivalent
diff derivative integrate integral limit series taylor summation product_range
gradient jacobian hessian divergence curl laplacian ode pde
matrix determinant det transpose inverse matmul trace rank eigenvalues
eigenvectors rref nullspace lu qr svd norm dot inner cross projection
interval open_interval closed_interval union intersection complement difference
subset contains cardinality cartesian forall exists truth_table implies iff
and_ or_ not_ xor eq ne lt le gt ge
mean median mode variance pvariance std pstdev covariance correlation quantile
regression normal_pdf normal_cdf binomial_pmf poisson_pmf bayes expectation
entropy cross_entropy kl mutual_information
fft ifft dft idft convolve laplace inverse_laplace fourier inverse_fourier
interpolate rootfind quad minimize linprog ode_ivp pid frequency_response
quaternion rotation_matrix rotate bezier distance midpoint polygon_area
circle_area circle_circumference rectangle_area rectangle_perimeter square_area
square_perimeter triangle_area sphere_volume sphere_area cylinder_volume
cylinder_area cone_volume cone_area
simple_interest compound_interest payment roi npv irr date_add date_diff time_diff timezone_offset
real imag conjugate arg polar complex_number
graph_path graph_distances graph_components
kinetic_energy momentum gravitation spring_force centripetal_force
angular_momentum rotational_energy stress strain youngs_modulus hooke
hydraulic_power flow_rate continuity bernoulli capacitance inductive_reactance
capacitive_reactance impedance rms transformer_ratio wave_speed frequency
""".split())
_MATH_CONSTANT_NAMES = frozenset(("pi", "e", "E", "tau", "phi", "gamma", "EulerGamma", "I", "i", "oo", "infinity", "inf", "True", "False"))
_MATH_ALGEBRA_NAMES = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") | frozenset(("theta", "alpha", "beta", "omega", "lambda_", "mu", "sigma", "rho", "delta", "t", "x", "y", "z", "n", "k"))
_MATH_ALIASES = {"average":"mean","standard deviation":"std","prime factorization":"primefactors","factors":"primefactors","prime factors":"primefactors","prime":"isprime","fibonacci":"fibonacci","factorial":"factorial","cube root":"cbrt","square root":"sqrt","fourth root":"fourth_root","ceiling":"ceil","absolute value":"abs","golden ratio":"phi","euler's number":"e","euler’s number":"e","euler–mascheroni constant":"gamma","euler-mascheroni constant":"gamma","infinity":"oo","inner product":"inner","dot product":"dot","cross product":"cross","matrix inverse":"inverse","matrix transpose":"transpose","matrix determinant":"det","determinant":"det","det":"det","transpose":"transpose","inverse":"inverse","eigenvalues":"eigenvalues","eigenvectors":"eigenvectors","trace":"trace","matrix rank":"rank","matrix multiplication":"matmul","matrix eigenvalues":"eigenvalues","matrix eigenvectors":"eigenvectors"}
_MATH_WORKER_FLAG = "--sarahmemory-local-math-worker-v1"
MATH_RELEASE_ID = "20261219-0633-MATH-R2"

def _math_symbols(expression: str) -> set:
    """Only variable names in a valid typed expression; constants are not variables."""
    tree=_math_tree(expression)
    call_names={id(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and id(n) not in call_names
            and n.id in _MATH_ALGEBRA_NAMES and n.id not in _MATH_CONSTANT_NAMES}


def normalize_math_notation(query: str) -> str:
    """Translate complete supported mathematical notation without deleting tokens."""
    q = str(query or "").strip()
    if len(q) > _MATH_MAX_TEXT:
        raise ValueError("Mathematical input exceeds budget.")
    q = re.sub(r"^\s*(?:what(?:'s| is)?|calculate|compute|evaluate|find)\s+", "", q, flags=re.I)
    q = re.sub(r"^\s*(?:the\s+)?(?:answer\s+to|value\s+of)\s+", "", q, flags=re.I)
    # Only trailing sentence punctuation is removed. Preserve decimal points,
    # comparison operators, nested commas and mathematical argument order.
    q = q.rstrip("?").strip()
    if q.endswith(".") and not q.endswith(".."):
        q=q[:-1].rstrip()
    m=re.fullmatch(r"([A-Za-z])\s+(?:when|if|given(?:\s+that)?)\s+(.+)",q,flags=re.I)
    if m and "=" in m[2]:
        q=f"solve for {m[1]}: {m[2]}"
    # Drop the article only for a known math operation.
    m=re.fullmatch(r"the\s+(.+)",q,flags=re.I)
    if m and re.match(r"(?:gcd|lcm|mean|median|mode|variance|factorial|fibonacci|derivative|integral|determinant|\d+)(?:\b|th\b|st\b|nd\b|rd\b)",m[1],re.I):
        q=m[1]
    m=re.fullmatch(r"(\d+)(?:st|nd|rd|th)\s+fibonacci(?:\s+number)?",q,flags=re.I)
    if m:q=f"fibonacci({m[1]})"
    m=re.fullmatch(r"(\d+)\s+factorial",q,flags=re.I)
    if m:q=f"factorial({m[1]})"
    m=re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(",q)
    if m and m[1].lower() in _MATH_OPS:
        q=m[1].lower()+q[m.end(1):]
    if q.endswith("=") and not q.endswith(("==","<=",">=","!=")):q=q[:-1].strip()
    m=re.fullmatch(r"([∀∃])\s*([A-Za-z])\s*∈\s*(\{[^{}]*\})\s*[:;,]\s*(.+)",q)
    if m:q=("forall" if m[1]=="∀" else "exists")+f"({m[2]},{m[3]},{m[4]})"
    m=re.fullmatch(r"(.+?)\s*(∈|∉)\s*([\[(])\s*([^,]+),\s*([^,]+)\s*([\])])",q)
    if m:q=("not " if m[2]=="∉" else "")+f"contains(interval({m[4]},{m[5]},{m[3]=='('},{m[6]==')'}),{m[1]})"
    m=re.fullmatch(r"(.+?)\s*(?:∘)\s*(.+?)\s*;\s*([A-Za-z])(?:\s*=\s*(.+))?",q)
    if m:q=f"compose({m[1]},{m[2]},{m[3]}"+(f",{m[4]}" if m[4] else "")+")"
    m=re.fullmatch(r"([A-Za-z])\s*\(\s*([A-Za-z])\s*\)\s*=\s*([^;]+);\s*([A-Za-z])\(\2\)\s*=\s*([^;]+);\s*\(?\1\s*∘\s*\4\)?\((.+)\)",q)
    if m:q=f"compose({m[3]},{m[5]},{m[2]},{m[6]})"
    q = re.sub(r"(?<=\d)\s*(?=[πτφϕγ])", "*",q)
    q = q.translate(str.maketrans({"×":"*","÷":"/","−":"-","–":"-","—":"-","·":"*","π":"pi","τ":"tau","φ":"phi","ϕ":"phi","γ":"gamma","∞":"oo","≤":"<=","≥":">=","≠":"!=","∧":" and ","∨":" or ","¬":" not ","∑":"summation","Σ":"summation","∏":"product_range","Π":"product_range","∫":"integrate","∂":"diff","∆":"discriminant","Δ":"discriminant","∀":"forall","∃":"exists","∈":" in ","∉":" not in ","∩":" & ","∪":" | ","∖":" - ","⊆":" <= ","⊂":" < ","⊇":" >= ","⊃":" > ","∅":"set()","∇":"gradient"}))
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    q = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m:"**("+m.group().translate(sup)+")", q)
    q = re.sub(r"\^", "**", q)
    q = re.sub(r"⌊([^⌊⌋]+)⌋", r"floor(\1)", q)
    q = re.sub(r"⌈([^⌈⌉]+)⌉", r"ceil(\1)", q)
    for glyph, name in (("√","sqrt"),("∛","cbrt"),("∜","fourth_root")):
        q = re.sub(re.escape(glyph)+r"\s*(\([^()]*\)|(?:[+-]?\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_]*))", lambda m:name+"("+m.group(1)+")", q)
    q = re.sub(r"\bfourth_root\s*\(([^()]*)\)",r"root(\1,4)",q)
    q = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s*°",r"(\1*pi/180)",q)
    q = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s+degrees?\b",r"(\1*pi/180)",q,flags=re.I)
    q = re.sub(r"(?<=\d)\s+radians?\b","",q,flags=re.I).strip()
    q = re.sub(r"\bmultiplied by\b|\btimes\b", "*", q, flags=re.I)
    q = re.sub(r"\bdivided by\b|\bdivide by\b|\bover\b", "/", q, flags=re.I)
    q = re.sub(r"\bplus\b", "+", q, flags=re.I)
    q = re.sub(r"\bminus\b", "-", q, flags=re.I)
    q = re.sub(r"\bto the power of\b|\braised to\b", "**", q, flags=re.I)
    q = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(.+)$",r"(\1/100)*(\2)",q,flags=re.I)
    q = re.sub(r"\b(\d+(?:\.\d+)?)\s+(?:squared)\b",r"(\1**2)",q,flags=re.I)
    q = re.sub(r"\b(\d+(?:\.\d+)?)\s+(?:cubed)\b",r"(\1**3)",q,flags=re.I)
    q = re.sub(r"(\d+(?:\.\d+)?)%(?=\s*$)",r"percent(\1)",q)
    q = re.sub(r"(?<!\w)(\d+|[A-Za-z])!(?!=)", r"factorial(\1)",q)
    # Algebra juxtaposition, never rewrite scientific exponent tokens or names.
    q = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s*([xyzntk])(?=\b|\*\*)",r"\1*\2",q)
    q = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?=\()", r"\1*",q)
    # Adjacent parenthesized vector literals are a legacy unit-free dot/cross form.
    m=re.fullmatch(r"(dot|cross|inner|projection)\s+(\([^()]+\))\s+(\([^()]+\))",q,flags=re.I)
    if m:return f"{m[1].lower()}({m[2]},{m[3]})"
    q = re.sub(r"(?<=\))\s*(?=\()", "*",q)
    # Explicit scoped definitions and function composition, not persistent code.
    m = re.fullmatch(r"([a-zA-Z])\(([a-zA-Z])\)\s*=\s*([^;]+);\s*\1\((.+)\)",q)
    if m: return f"substitute({m[3]},{m[2]},{m[4]})"
    m = re.fullmatch(r"(.+?)\s*(?:≔|≜|:=)\s*(.+)",q)
    if m:return f"define({m[1]},{m[2]})"
    for glyph,name in (("≡","equivalent"),("≈","approx_equal"),("∝","proportional"),("⇒","implies"),("⇔","iff")):
        if glyph in q:
            a,b=q.split(glyph,1);return f"{name}({a.strip()},{b.strip()})"
    m = re.fullmatch(r"⟨(.+),\s*(.+)⟩",q)
    if m:
        # Split by actual top-level comma through a tuple AST below.
        return "inner("+q[1:-1]+")"
    m = re.fullmatch(r"\|(.+)\|",q)
    if m:return ("det" if m[1].lstrip().startswith("[[") else "abs")+"("+m[1]+")"
    m = re.fullmatch(r"(\[\[.+\]\])\s*(?:ᵀ|\*\*T)",q)
    if m:return f"transpose({m[1]})"
    m = re.fullmatch(r"(\[\[.+\]\])\s*\*\*\(?-1\)?",q)
    if m:return f"inverse({m[1]})"
    m = re.fullmatch(r"interval\s*([\[(])\s*(.+?),\s*(.+?)\s*([\])])",q,flags=re.I)
    if m:return f"interval({m[2]},{m[3]},{m[1]=='('},{m[4]==')'})"
    number=r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    m=re.fullmatch(r"(?:compound|simple)\s+interest\s+(?:on\s+)?\$?"+number+r"\s+at\s+"+number+r"\s*%\s*(?:for\s+)?"+number+r"\s+years?(?:\s+(annually|yearly|quarterly|monthly|daily))?",q,flags=re.I)
    if m:
        principal,rate,periods=m[1],m[2],m[3]
        if q.lower().startswith("simple"):return f"simple_interest({principal},{rate}/100,{periods})"
        n={"annually":1,"yearly":1,"quarterly":4,"monthly":12,"daily":365}.get((m[4] or "monthly").lower(),12)
        return f"compound_interest({principal},{rate}/100,{periods},{n})"
    m=re.fullmatch(r"(?:loan|mortgage)(?: payment)?\s+(?:on\s+)?\$?"+number+r"\s+at\s+"+number+r"\s*%\s*(?:for\s+)?"+number+r"\s+years?",q,flags=re.I)
    if m:return f"payment({m[1]},{m[2]}/1200,{m[3]}*12)"
    m=re.fullmatch(r"(?:differentiate|derivative of)\s+(.+?)\s+(?:with respect to|wrt)\s+([A-Za-z])",q,flags=re.I)
    if m:return f"diff({m[1]},{m[2]})"
    m=re.fullmatch(r"(?:integrate|integral of)\s+(.+?)\s+(?:with respect to|wrt)\s+([A-Za-z])",q,flags=re.I)
    if m:return f"integrate({m[1]},{m[2]})"
    # Entire numeric-word expressions only; never rewrite ordinary prose.
    words={"zero":"0","one":"1","two":"2","three":"3","four":"4","five":"5","six":"6","seven":"7","eight":"8","nine":"9","ten":"10","eleven":"11","twelve":"12","thirteen":"13","fourteen":"14","fifteen":"15","sixteen":"16","seventeen":"17","eighteen":"18","nineteen":"19","twenty":"20"}
    if re.search(r"[+*/-]",q) and re.fullmatch(r"[A-Za-z0-9.\s+*/()%-]+",q):
        q=re.sub(r"\b(?:"+"|".join(words)+r")\b",lambda m:words[m[0].lower()],q,flags=re.I)
    # Familiar definite sum/product bounds, using ASCII or Unicode normalized form.
    m = re.fullmatch(r"(summation|product_range)_\{([A-Za-z])\s*=\s*([^}]+)\}\s*\*\*\{([^}]+)\}\s*(.+)",q)
    if m:return f"{m[1]}({m[5]},{m[2]},{m[3]},{m[4]})"
    m = re.fullmatch(r"log\s+base\s+(.+?)\s+of\s+(.+)",q,flags=re.I)
    if m:return f"log({m[2]},{m[1]})"
    m = re.fullmatch(r"log(2|10)\s*\((.+)\)",q,flags=re.I)
    if m:return f"log({m[2]},{m[1]})"
    m = re.fullmatch(r"(sin|cos|tan|asin|acos|atan|sinh|cosh|tanh|log|ln)\s+(.+)",q,flags=re.I)
    if m:return f"{m[1].lower()}({m[2]})"
    m = re.fullmatch(r"(?:is\s+)?(-?\d+)\s+(?:a\s+)?prime(?:\s+number)?",q,flags=re.I)
    if m:return f"isprime({m[1]})"
    m=re.fullmatch(r"(factor|expand|simplify|cancel|apart|together)\s+(.+)",q,flags=re.I)
    if m:return f"{m[1].lower()}({m[2]})"
    for phrase, name in sorted(_MATH_ALIASES.items(),key=lambda item:-len(item[0])):
        if q.lower() == phrase:return name
        m=re.fullmatch(re.escape(phrase)+r"\s+(?:of\s+)?(.+)",q,flags=re.I)
        if m and name not in _MATH_CONSTANT_NAMES:
            rest=m[1].strip()
            if name in ("gcd","lcm","dot","cross","inner"):rest=re.sub(r"\s+and\s+",",",rest,flags=re.I)
            if name=="fourth_root":return f"root({rest},4)"
            return f"{name}({rest})"
    # A restricted natural-language adapter: full anchored patterns only.
    m=re.fullmatch(r"(mean|median|mode|variance|std|sum|product|min|max|gcd|lcm|fibonacci|factorial|isprime|primefactors)\s+(?:of\s+)?(.+)",q,flags=re.I)
    if m:
        arguments=re.sub(r"(?i)\s+and\s+",",",m[2]);return f"{m[1].lower()}({arguments})"
    for shape, action, fn, keys in (
        ("circle","area","circle_area",("radius",)),("circle","circumference","circle_circumference",("radius",)),
        ("sphere","volume","sphere_volume",("radius",)),("sphere","surface area","sphere_area",("radius",)),
        ("rectangle","area","rectangle_area",("length","width")),("rectangle","perimeter","rectangle_perimeter",("length","width")),
        ("square","area","square_area",("side",)),("square","perimeter","square_perimeter",("side",)),
        ("triangle","area","triangle_area",("base","height")),("cylinder","volume","cylinder_volume",("radius","height")),
        ("cylinder","surface area","cylinder_area",("radius","height")),("cone","volume","cone_volume",("radius","height")),
    ):
        prefix=rf"{action}\s+of\s+(?:a\s+)?{shape}\s+"
        m=re.fullmatch(prefix+r"(.+)",q,flags=re.I)
        if m:
            rest=m[1]
            num=r"([+-]?\d+(?:\.\d+)?)"
            val=[]
            patt=r"\s*(?:,|and)?\s*".join(re.escape(k)+r"\s*=?\s*"+num for k in keys)
            match=re.fullmatch(patt,rest,flags=re.I)
            if match:val=list(match.groups())
            elif len(keys)==1 and (match:=re.fullmatch(r"diameter\s*=?\s*"+num,rest,flags=re.I)) and keys[0]=="radius":val=[f"({match[1]}/2)"]
            elif len(keys)==2 and (match:=re.fullmatch(num+r"\s+(?:by|x)\s+"+num,rest,flags=re.I)):val=list(match.groups())
            if val:return f"{fn}({','.join(val)})"
    # Bare equations are truth comparisons unless explicitly solved. Solve x
    # equations by request, without treating engineering assignments as code.
    m=re.fullmatch(r"solve\s+(?:for\s+([A-Za-z])\s*[:;,]\s*)?(.+)",q,flags=re.I)
    if m and "=" in m[2] and not m[2].startswith("("):
        expr=m[2]; a, sep,b=expr.partition("=")
        if sep and "=" not in b:
            try:
                variables=_math_symbols(a.strip())|_math_symbols(b.strip())
                variable=m[1] or (next(iter(variables)) if len(variables)==1 else "x")
                if variable not in variables:raise ValueError("requested variable does not occur in equation")
                return f"solve(eq({a},{b}),{variable})"
            except (ValueError,SyntaxError,TypeError):return q
    if "=" in q and re.fullmatch(r"[^=<>!]+=[^=]+",q):
        # Expressions containing a trailing point-evaluation assignment remain
        # outside the generic equation parser unless both sides parse.

        a,b=q.split("=",1)
        if a.strip() and b.strip():
            # An ordinary one-variable equation requests its solution. Numeric
            # equalities (including false claims) and multivariate relations
            # retain their explicit equality semantics.
            try:
                variables=_math_symbols(a.strip())|_math_symbols(b.strip())
                if len(variables)==1:return f"solve(eq({a},{b}),{next(iter(variables))})"
            except (ValueError,SyntaxError,TypeError):pass
            q=f"eq({a},{b})"
    return q.strip()

def _math_tree(expression: str) -> ast.Expression:
    if len(expression)>_MATH_MAX_TEXT:raise ValueError("input budget")
    tree=ast.parse(expression,mode="eval")
    nodes=list(ast.walk(tree))
    if len(nodes)>_MATH_MAX_NODES:raise ValueError("syntax budget")
    allowed=(ast.Expression,ast.Constant,ast.Name,ast.Load,ast.Call,ast.BinOp,ast.UnaryOp,ast.BoolOp,ast.Compare,ast.List,ast.Tuple,ast.Set,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Pow,ast.BitAnd,ast.BitOr,ast.BitXor,ast.UAdd,ast.USub,ast.Not,ast.Invert,ast.And,ast.Or,ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.In,ast.NotIn)
    funcs=_MATH_OPS|{"set","approx_equal","fourth_root"}
    for node in nodes:
        if not isinstance(node,allowed):raise ValueError("unsupported mathematical syntax")
        if isinstance(node,ast.Constant):
            if type(node.value) not in (int,float,complex,bool):raise ValueError("only numeric/Boolean literals")
            if type(node.value)==int and node.value.bit_length()>4096:raise ValueError("integer budget")
            if type(node.value) in (float,complex) and not (math.isfinite(complex(node.value).real) and math.isfinite(complex(node.value).imag)):raise ValueError("nonfinite literal")
        if isinstance(node,ast.Name) and (node.id not in funcs|_MATH_CONSTANT_NAMES|_MATH_ALGEBRA_NAMES):raise ValueError("unknown mathematical identifier")
        if isinstance(node,ast.Call) and (not isinstance(node.func,ast.Name) or node.func.id not in funcs or node.keywords or len(node.args)>16):raise ValueError("unsupported mathematical function")
        if isinstance(node,(ast.Tuple,ast.List,ast.Set)) and len(node.elts)>_MATH_MAX_ITEMS:raise ValueError("collection budget")
    return tree

def _explicit_math_radix_request(query: str) -> bool:
    """Explicit base interpretation is distinct from 'log base' and set membership."""
    raw=str(query or "").strip()
    q=re.sub(r"^(?:what(?:'s| is)?|convert|interpret|represent|show)\s+","",raw,flags=re.I)
    if q==raw or re.match(r"^log(?:arithm)?\b",q,re.I):return False
    return bool(_looks_like_numeric_representation_text(raw) and
                re.search(r"\b(?:binary|hexadecimal|octal|radix|signed|unsigned|base\s*(?:2|8|10|16)|to decimal|in decimal|as decimal)\b",raw,re.I))

def math_expression(query: str) -> Optional[str]:
    """Return a complete supported expression, never a substring of prose."""
    raw=str(query or "").strip()
    if not raw or raw.startswith("/") or len(raw)>_MATH_MAX_TEXT:return None
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{4}",raw):return None
    if _explicit_math_radix_request(raw):return None
    try:
        q=normalize_math_notation(raw)
        tree=_math_tree(q)
        if isinstance(tree.body,ast.Name) and tree.body.id not in _MATH_CONSTANT_NAMES:return None
        if isinstance(tree.body,ast.Constant) and not re.search(r"\d|true|false",raw,re.I):return None
        return q
    except (ValueError,SyntaxError,TypeError,OverflowError,RecursionError):return None

# S03. Local mathematical experiments only. All data are request-scoped.
# The prefix reserves malformed experiments as well, before generic providers.
_FIELD_PREFIX = re.compile(r"^field\s+(?:help|point|scan|stars|light|cube|shell|trap|fit|review)\b", re.I)
_FIELD_LAYOUTS = ("stereo", "bar8", "five", "surround8")
_FIELD_C, _FIELD_RHO, _FIELD_N = 343.0, 1.204, 1.00027
_FIELD_BETA = (_FIELD_N - 1.0) / (_FIELD_RHO * _FIELD_C**2)
_FIELD_HELP = (
    "Simulation only. Try field scan 6 or field point surround8 6 0 0 2000. "
    "Use stereo, bar8, five or surround8. Depth is in feet, optional x and y in metres, "
    "then an optional tone in Hz. Try field stars surround8 6 0.24 for three points "
    "spaced 0.24 m apart, field light 2000 1 0.1 for Hz, RMS Pa and metres, "
    "field cube 2000, field shell 2000, field trap 2000 or field fit demo. "
    "For data use field fit followed by a JSON list of [RMS Pa, on, control] triples at 15 or more distinct pressures. "
    "In WEB mode, field review scan 6 also requests a separate paper check on a topic chosen from the result. "
    "For a standalone check use field papers focus, field papers display or field papers optics."
)


def _field_number(x, lo, hi):
    if type(x) not in (int, float) or not lo <= x <= hi:
        raise ValueError(f"expected a finite number from {lo:g} to {hi:g}")
    return float(x)


def _field_parse(text):
    import json
    if not isinstance(text, str) or len(text) > _MATH_MAX_TEXT or not _FIELD_PREFIX.match(text):
        raise ValueError("invalid field request")
    _, op, *tail = text.split(None, 2)
    op = op.lower()
    if op == "review":
        if not tail or not re.match(r"^(?:point|scan|stars|light|cube|shell|trap|fit)\b", tail[0], re.I):
            raise ValueError("use field review scan 6 in WEB mode")
        op, *tail = tail[0].lower().split(None, 1)
    raw = tail[0] if tail else ""
    if op == "fit":
        if raw.lower() == "demo":
            return op, None
        if not re.fullmatch(r"[0-9eE+.,\[\]\s-]+", raw) or raw.count("[") > 97:
            raise ValueError("use 15 to 96 JSON triples of [RMS Pa, on, control]")
        rows = json.loads(raw)
        if not isinstance(rows, list) or not 15 <= len(rows) <= 96:
            raise ValueError("expected 15 to 96 paired observations")
        if any(not isinstance(r, list) or len(r) != 3 for r in rows):
            raise ValueError("each observation must be [RMS Pa, on, control]")
        return op, [(_field_number(p, 0, 100), _field_number(on, -1e9, 1e9),
                     _field_number(off, -1e9, 1e9)) for p, on, off in rows]
    args = raw.lower().split()
    if op == "help" and not args:
        return op, ()
    layout = None
    if op in ("point", "stars"):
        if not args or args[0] not in _FIELD_LAYOUTS:
            raise ValueError("choose stereo, bar8, five or surround8")
        layout = args.pop(0)
    if len(args) > 4 or any(not re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]{1,3})?", a)
                            or len(a) > 24 for a in args):
        raise ValueError("expected bounded decimal arguments")
    a = list(map(float, args))
    if op in ("point", "scan") and len(a) in (1, 3, 4):
        target = [0.0, 0.0, _field_number(a[0], .33, 10) * .3048]
        if len(a) >= 3:
            target[:2] = [_field_number(v, -1, 1) for v in a[1:3]]
        return op, (layout, target, _field_number(a[3] if len(a) == 4 else 2000., 500, 3500))
    if op == "stars" and len(a) == 2:
        return op, (layout, _field_number(a[0], .33, 10) * .3048, _field_number(a[1], .02, .8))
    if op in ("trap", "shell", "cube") and len(a) == 1:
        return op, _field_number(a[0], 500, 40000 if op == "trap" else 16000)
    if op == "light" and len(a) in (3, 4):
        return op, (_field_number(a[0], 500, 3500), _field_number(a[1], 0, 100),
                    _field_number(a[2], .001, 2), _field_number(a[3], -1e12, 1e12) if len(a) == 4 else None)
    raise ValueError("invalid arguments. Type field help for syntax")


def _field_optics(f, integral, bound, g=None):
    """Modulus of the complex RMS path integral in Pa m. No irradiance inference."""
    if _SM_QSAFE is None or not callable(getattr(_SM_QSAFE, "quantum_acousto_optic_exchange", None)):
        raise ValueError("matching QuantumSafe field helper unavailable")
    if not 0 <= integral <= bound + 1e-11:
        raise ValueError("pressure path integral failed its triangle bound")
    rows = []
    for nm in (450, 532, 550, 650):
        exchange = _SM_QSAFE.quantum_acousto_optic_exchange(
            f, nm, sound_speed_m_s=_FIELD_C, index=_FIELD_N, planck_j_s=PHYS_CONSTANTS["h"],
            light_speed_m_s=PHYS_CONSTANTS["c"], coupling_rad_s=g)
        scale = math.tau * _FIELD_BETA / (nm * 1e-9)
        rows.append({"wavelength_nm": nm, "phase_rms_rad": scale * integral,
                     "triangle_bound_rad": scale * bound, **exchange})
    return {"tone_hz": f, "beta_per_Pa": _FIELD_BETA, "pressure_path_rms_Pa_m": integral,
            "spectral_samples": rows, "ambient_radiance": None, "colour_prediction": None,
            "first_order_right_angle_match": any(x["first_order_separation_rad"] >= math.pi/2 for x in rows)}


def _field_geometry(np, layout):
    if layout == "stereo":
        return np.array([[-.4, 0, 0], [.4, 0, 0]])
    if layout == "bar8":
        return np.array([[x, 0, 0] for x in np.linspace(-.4, .4, 8)])
    if layout == "five":
        return np.array([[x, y, 0.] for x in (-1, 1) for y in (-1, 1)] + [[0., 0., 0.]])
    if layout == "surround8":
        return np.array([[x, y, z] for z in (0., 4.) for x in (-1.25, 1.25) for y in (-1.25, 1.25)])
    raise ValueError("unknown layout")


def _field_dist(np, points, sources):
    d = np.linalg.norm(np.atleast_2d(points)[:, None, :] - sources[None, :, :], axis=2)
    if np.any(d < .05):
        raise ValueError("sample intersects the 5 cm source exclusion zone")
    return d


def _field_width(axis, coherence, mid):
    # Connected interval. Never substitute scan extent for a missing crossing.
    def edge(i, step):
        while 0 <= i < len(axis) and coherence[i] >= .5:
            i += step
        if not 0 <= i < len(axis):
            return None
        j = i - step
        return axis[i] + (.5-coherence[i]) * (axis[j]-axis[i]) / (coherence[j]-coherence[i])
    left, right = edge(mid, -1), edge(mid, 1)
    return None if left is None or right is None else float(right-left)


def _field_focus(np, layout, target, f):
    """S02 matched delays. Exact 61-bin average via a finite cosine sum."""
    src, t = _field_geometry(np, layout), np.asarray(target)
    dt = _field_dist(np, t, src)[0]
    inv = 1 / dt
    def response(points):
        d = _field_dist(np, points, src)
        a = 1/d
        i, j = np.triu_indices(len(src), 1)
        tau = (d-dt)/_FIELD_C
        tau = tau[:, i]-tau[:, j]
        # 500:50:3500 Hz, all integer multiples of 50 Hz.
        u = 50 * tau
        u -= np.rint(u)
        mean_cos = np.cos(math.tau*40*u) * np.sinc(61*u)/np.sinc(u)
        power = (a*a).sum(axis=1) + 2*(a[:, i]*a[:, j]*mean_cos).sum(axis=1)
        return np.clip(power/a.sum(axis=1)**2, 0, 1), np.maximum(0, power)/inv.sum()**2
    widths = []
    for axis in range(3):
        coords = (np.linspace(t[axis]-2, t[axis]+2, 801) if axis < 2 else
                  np.unique(np.r_[np.linspace(.1, 6., 1181), t[2]]))
        points = np.tile(t, (len(coords), 1))
        points[:, axis] = coords
        profile, _ = response(points)
        widths.append(_field_width(coords, profile, int(np.argmin(abs(coords-t[axis])))))
    # Avoid mistaking one-dimensional cuts for a unique 3-D solution.
    unit = (t-src)/dt[:, None]
    singular = np.linalg.svd(unit-unit.mean(axis=0), compute_uv=False)
    rank = int(np.sum(singular > 1e-8))
    def side(n, inset):
        x = np.linspace(-.5+inset, .5-inset, n)
        delta = np.array(np.meshgrid(x, x, x)).reshape(3, -1).T
        p = delta[(np.linalg.norm(delta, axis=1) >= .2) & (delta[:, 2]+t[2] >= .1)] + t
        good = np.all(np.linalg.norm(p[:, None, :]-src[None, :, :], axis=2) >= .05, axis=1)
        p = p[good]
        _, ratios = response(p)
        k = int(np.argmax(ratios))
        return {"samples": len(p), "excluded": int((~good).sum()), "max_relative_p2": float(ratios[k]),
                "position_m": p[k].tolist()}
    side_test = side(12, .5/12)
    # Separate sampling grid for diagnostics. No tuning against this grid.
    check = side(15, 0.)
    # Single-frequency phasor normalized to 1 Pa RMS at target. This is
    # a transfer coefficient only, never a driver setting or exposure limit.
    s = np.linspace(-.25, .25, 257)
    d = _field_dist(np, t + np.column_stack((s, 0*s, 0*s)), src)
    phasor = (np.exp(-1j*math.tau*f*(d-dt)/_FIELD_C)/d).sum(axis=1)/inv.sum()
    def integrate(a):
        return float(abs(((a[:-1]+a[1:])/2).mean()*.5))
    path = integrate(phasor)
    return {"layout": layout, "target_m": target, "independent_channels": len(src),
            "coherence_fwhm_xyz_m": widths, "relative_delay_jacobian_rank": rank,
            "three_axis_candidate": rank == 3 and None not in widths,
            "selection_grid": side_test, "check_grid": check,
            "coherence_at_target": float(response(t)[0][0]), "delay_ms": ((dt.max()-dt)*1000/_FIELD_C).tolist(),
            "x_path_per_target_Pa": {"length_m": .5, "integral_Pa_m": path,
                "absolute_bound_Pa_m": integrate(abs(phasor)),
                "quadrature_change_Pa_m": abs(path-integrate(phasor[::2]))}}


def _field_stars(np, layout, depth, spacing):
    """Three simultaneous co-phased targets. Keep coefficient norm fixed per bin."""
    src = _field_geometry(np, layout)
    points = [[i*spacing, 0., depth] for i in (-1, -.5, 0, .5, 1)]
    d = _field_dist(np, points, src)
    k = math.tau*np.linspace(500., 3500., 61)/_FIELD_C
    h = np.exp(-1j*k[:, None, None]*d)/d
    w = np.exp(1j*k[:, None, None]*d[::2]).sum(axis=1)
    norm = np.linalg.norm(w, axis=1)
    if np.any(norm < 1e-10):
        raise ValueError("singular multi-point weights")
    w *= np.sqrt(len(src))/norm[:, None]
    reference = (1/d[2]).sum()**2
    # Equal coefficient norm on each frequency for every candidate. Use the
    # five requested coordinates to fit and fresh translated cuts to test.
    def evaluate(weights, transfer):
        return (abs((transfer*weights[:, None, :]).sum(axis=2))**2).mean(axis=0)/reference

    def metrics(power):
        weakest = float(min(power[::2]))
        gap = float(max(power[1::2]))
        return {"weakest_target": weakest, "largest_gap": gap,
                "gap_ratio": gap/max(1e-30, weakest),
                "passed": bool(weakest >= .05 and gap < .5*weakest)}

    raw = evaluate(w, h)
    designs = [("matched", w)]
    desired = np.array([1., 0., 1., 0., 1.])
    adj = h.conj().transpose(0, 2, 1)
    gram = h @ adj
    regularizer = np.eye(5)*float(np.mean(abs(h)**2))*len(src)
    for ridge in (.0001, .01, .1, 1.0):
        # One complex least-squares solution for the whole five-position cut.
        y = np.broadcast_to(desired[None, :, None], (len(k), 5, 1))
        alt = (adj @ np.linalg.solve(gram+ridge*regularizer, y))[:, :, 0]
        size = np.linalg.norm(alt, axis=1)
        if np.min(size) >= 1e-10:
            designs.append((f"ridge {ridge:g}", alt*np.sqrt(len(src))/size[:, None]))
    def robustness(weights, offsets):
        scores = []
        for offset in offsets:
            d2 = _field_dist(np, np.array(points)+np.array(offset), src)
            test_h = np.exp(-1j*k[:, None, None]*d2)/d2
            scores.append(metrics(evaluate(weights, test_h)))
        lo, hi = min(s["weakest_target"] for s in scores), max(s["largest_gap"] for s in scores)
        return {"min_target": lo, "max_gap": hi, "margin": .5*lo-hi,
                "passed": bool(lo >= .05 and hi < .5*lo)}
    eps = min(.01, spacing*.08)
    validation = [(eps, 0., 0.), (-eps, 0., 0.), (0., eps, 0.), (0., -eps, 0.)]
    held = [(s*eps/2, eps/2, z*eps) for s in (-1, 1) for z in (-1, 1)]
    tests = [robustness(weights, validation) for _, weights in designs]
    best = max(range(len(tests)), key=lambda i: (tests[i]["min_target"] >= .05, tests[i]["margin"]))
    method, winner = designs[best]
    powers = evaluate(winner, h)
    check = robustness(winner, held)
    return {"layout": layout, "points_m": points, "relative_p2_vs_single_center": powers.tolist(),
            "matched_baseline": metrics(raw), "matched_holdout": robustness(w, held),
            "validation": {name: row for (name, _), row in zip(designs, tests)},
            "selected": method, "holdout": check, "offset_scale_m": eps,
            "midpoint_to_weaker_target_ratio": metrics(powers)["gap_ratio"],
            "resolved_on_cut": metrics(powers)["passed"], "test_passed": check["passed"]
            and metrics(powers)["passed"] and tests[best]["passed"], "three_dimensional_isolation": None}



def _field_cube_sources(np):
    src = []
    for i in range(3):
        for sign in (-1, 1):
            for x in np.linspace(-.75, .75, 5):
                for y in np.linspace(-.75, .75, 5):
                    v = [0., 0., 0.]
                    v[i], v[(i+1)%3], v[(i+2)%3] = sign, x, y
                    src.append(v)
    return np.array(src)


def _field_cube(np, f):
    """S01 independently driven cube. One Pa at the target is a normalization."""
    src = _field_cube_sources(np)
    t = np.array([.06, -.04, .02])
    def transfer(points):
        d = _field_dist(np, points, src)
        return np.exp(1j*math.tau*f*d/_FIELD_C)/d
    h = transfer(t)[0]
    w = h.conj()/np.linalg.norm(h)
    gain = abs(h@w)
    x = np.linspace(-.25, .25, 2001)
    path = transfer(t+np.column_stack((x, 0*x, 0*x)))@w/gain
    def integral(a):
        return float(abs(((a[:-1]+a[1:])/2).mean()*.5))
    axis = np.linspace(-.3, .3, 25)
    pts = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    off = pts[np.linalg.norm(pts-t, axis=1) >= .075]
    samples = np.concatenate([abs(transfer(off[i:i+256])@w)/gain for i in range(0, len(off), 256)])
    return {"frequency_hz": f, "target_m": t.tolist(), "source_count": len(src),
            "normalized_gain": float(gain), "integral_Pa_m": integral(path),
            "absolute_bound_Pa_m": integral(abs(path)), "coarse_grid_step_m": .025,
            "max_sampled_off_axis_pressure_ratio": float(samples.max()),
            "off_region_rms_ratio": float(np.sqrt(np.mean(samples**2))),
            "width_x_m": _field_width(x, abs(path)**2, len(x)//2)}


def _field_thin_grating(rows, f, length):
    """Illustrative Raman-Nath phase screen. No camera or eye transfer model."""
    for row in rows:
        # A sinusoidal transverse grating with phase amplitude sqrt(2)*RMS.
        # The expansion converges rapidly on the validated domain (m < 7.6).
        m = math.sqrt(2)*row["phase_rms_rad"]
        q = math.tau*length*row["wavelength_nm"]*1e-9/(_FIELD_N*(_FIELD_C/f)**2)
        if not 0 <= m < 8 or q >= .1:
            raise ValueError("outside thin grating model")
        term = m/2
        terms = [term]
        for j in range(1, 32):
            term *= -(m/2)**2/(j*(j+1))
            terms.append(term)
        row["thin_grating_Q"] = q
        row["thin_grating_fraction_per_first_order"] = math.fsum(terms)**2



def _field_shell(np, f):
    """S01 shell experiment. A third disjoint angular grid tests the selected fit."""
    src = _field_cube_sources(np)
    def system(n, angle, outer_angle):
        j = np.arange(n)+.5
        z = 1-2*j/n
        def h(r, shift):
            a = math.pi*(3-math.sqrt(5))*j + shift
            points = r*np.column_stack((np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z))
            d = _field_dist(np, points, src)
            return np.exp(1j*math.tau*f*d/_FIELD_C)/d
        return h(.08, angle), np.vstack([h(r, outer_angle) for r in (.04, .12, .20)])
    a, b = system(96, 0, .13)
    h = np.vstack([a/math.sqrt(len(a)), b/math.sqrt(len(b))])
    y = np.r_[np.ones(len(a))/math.sqrt(len(a)), np.zeros(len(b))]
    val = system(240, .77, .91)
    def errors(pair, coeff):
        return [float(np.sqrt(np.mean(abs(m@coeff-y0)**2))) for m, y0 in zip(pair, (1., 0.))]
    fits = []
    for ridge in (1e-6, 1e-3, .1, 1.):
        # Solve the augmented system directly, avoiding squared conditioning.
        w = np.linalg.lstsq(np.vstack([h, np.eye(len(src))*math.sqrt(ridge)]),
                            np.r_[y, np.zeros(len(src))], rcond=None)[0]
        fits.append((errors(val, w), ridge, w))
    _, ridge, w = min(fits, key=lambda row: sum(row[0]))
    test = errors(system(361, 1.41, 1.7), w)
    return {"frequency_hz": f, "radius_m": .08, "source_count": len(src),
            "grid_sizes": [96, 240, 361], "selected_ridge": ridge,
            "validation": [{"ridge": r, "shell_rmse_and_off_shell_rms": e} for e, r, _ in fits],
            "test_shell_rmse": test[0], "test_off_shell_rms": test[1],
            "meets_both_10_percent_tests": max(test) <= .10, "material_boundary": False}


def _field_trap(f):
    """Hypothetical rigid particle control only, at the S01 dimensionless ratio."""
    a, density = .00025, 20.
    k = math.tau*f/_FIELD_C
    weight = (density-_FIELD_RHO)*4*math.pi*a**3*9.80665/3
    contrast = 1/3+(density-_FIELD_RHO)/(2*density+_FIELD_RHO)
    # Normalize energy to effective weight. No emitter settings are returned.
    e0 = weight/(4*math.pi*a**3*k*contrast)
    force = 4*math.pi*a**3*k*contrast*e0*1.5**2
    z = -math.asin(weight/force)/(2*k)
    axes = [2*k*force, 2*k*force, 2*k*force*math.cos(2*k*z)]
    return {"frequency_hz": f, "particle_radius_m": a, "particle_density_kg_m3": density,
            "ka": k*a, "effective_weight_N": weight, "assumed_force_to_weight": force/weight,
            "offset_m": z, "restoring_eigenvalues_N_m": axes, "positive_hessian": min(axes)>0,
            "residual_N": -force*math.sin(2*k*z)-weight, "meets_particle_free_constraint": False}


def _field_fit(rows):
    """Fit paired contrast versus RMS pressure. Group by pressure before splitting.

    Fit parameters on training levels, select exponent on validation levels,
    evaluate once on independent levels. No persistence or threshold adaptation.
    """
    demo = rows is None
    if demo:
        # Deterministic synthetic fixture. Both channels carry common drift.
        rows = [(p, 10+i*.3+.025*p*p+.0004*math.sin(i*3), 10+i*.3)
                for i in range(25) for p in [i/12]]
    buckets = {}
    for p, on, control in rows:
        buckets.setdefault(p, []).append(on-control)
    levels = sorted(buckets)
    if len(levels) < 15 or levels[-1]-levels[0] < 1e-6:
        raise ValueError("need at least 15 distinct, separated RMS pressures")
    avg = {p: math.fsum(sorted(v))/len(v) for p, v in buckets.items()}
    val, test = levels[1::5], levels[2::5]
    train = [x for i, x in enumerate(levels) if i%5 not in (1, 2)]
    def mean(values):
        return math.fsum(values)/len(values)
    def rmse(predict, group):
        return math.sqrt(mean([(avg[p]-predict(p))**2 for p in group]))
    y0 = mean([avg[p] for p in train])
    def null(p):
        return y0
    null_val, null_test = rmse(null, val), rmse(null, test)
    scale = levels[-1]
    candidates = []
    for k in range(2, 13):
        exponent = k/4
        x = [(p/scale)**exponent for p in train]
        x0 = mean(x)
        den = math.fsum((xi-x0)**2 for xi in x)
        if den <= 1e-14:
            continue
        slope = math.fsum((xi-x0)*(avg[p]-y0) for xi, p in zip(x, train))/den
        intercept = y0-slope*x0
        def predict(p, a=intercept, b=slope, n=exponent):
            return a+b*(p/scale)**n
        candidates.append((rmse(predict, val), exponent, intercept, slope, predict))
    if not candidates:
        raise ValueError("insufficient numerical spread to fit a response")
    err, power, bias, slope, predict = min(candidates, key=lambda v: v[0])
    test_error = rmse(predict, test)
    # Two-sided check against a constant. A resolved decrease is not a bright point.
    floor = max(1e-12, 1e-12*max(abs(x) for r in rows for x in r[1:]))
    improvement = (min(null_val, null_test) > floor and err < .8*null_val
                   and test_error < .8*null_test and abs(slope) > floor)
    outcome = ("positive_candidate" if slope > 0 else "negative_candidate") if improvement else "retain_constant"
    chosen = predict if improvement else null
    runner = predict if not improvement else null
    # Suggest the most discriminating unsampled *analysis* coordinate only.
    mids = [(a+b)/2 for a, b in zip(levels, levels[1:])]
    probe = max(mids, key=lambda p: abs(chosen(p)-runner(p)))
    return {"origin": "synthetic_demo" if demo else "user_supplied_unverified",
            "row_count": len(rows), "distinct_pressures": len(levels),
            "train_validation_test_levels": [len(train), len(val), len(test)],
            "fit_domain_Pa": [levels[0], scale], "baseline_mean": y0,
            "contrast": "on minus paired control", "fit": "a + b * (p / scale_Pa)^n",
            "candidate": {"a": bias, "b": slope, "scale_Pa": scale, "n": power},
            "validation_curve": [[v[1], v[0]] for v in candidates],
            "validation_rmse": err, "baseline_validation_rmse": null_val, "test_rmse": test_error,
            "baseline_test_rmse": null_test, "decision": outcome,
            "forecast_at_midrange": chosen((levels[0]+scale)/2),
            "next_analysis_fraction_of_scale": probe/scale,
            "physical_effect_verified": False, "promote": False}


def _field_worker(text):
    """Only called under the existing bounded mathematical worker."""
    import numpy as np
    op, args = _field_parse(text)
    if op == "stars":
        value = _field_stars(np, *args)
    elif op == "cube":
        value = _field_cube(np, args)
    elif op == "shell":
        value = _field_shell(np, args)
    elif op in ("point", "scan"):
        layout, target, tone = args
        cases = [_field_focus(np, name, target, tone) for name in ((layout,) if layout else _FIELD_LAYOUTS)]
        # Only the selection grid participates in layout choice.
        eligible = [c for c in cases if c["three_axis_candidate"]]
        best = min(eligible, key=lambda c: c["selection_grid"]["max_relative_p2"]) if eligible else None
        value = {"cases": cases, "selected": best["layout"] if best else None,
                 "tone_hz": tone, "frequencies_hz": [500, 3500, 50], "sound_speed_m_s": _FIELD_C}
    else:
        raise ValueError("operation does not belong to the numerical worker")
    return {"ok": True, "value": value}


def _field_answer(text):
    import json
    try:
        op, args = _field_parse(text)
        v = {}
        if op in ("point", "scan", "stars", "shell", "cube"):
            result = _run_advanced_math(text, field=True)
            if result.get("ok") is not True:
                error = str(result.get("error") or "")
                if "source exclusion zone" in error:
                    raise ValueError("sample inside the 5 cm source exclusion zone")
                raise ValueError("field worker unavailable or computation held. Check NumPy, inputs and worker budget")
            v = result["value"]
        if op == "help":
            v = {"layouts": list(_FIELD_LAYOUTS)}
            message = _FIELD_HELP
        elif op in ("point", "scan"):
            lines = []
            for case in v["cases"]:
                path = case["x_path_per_target_Pa"]
                case["optics"] = _field_optics(v["tone_hz"], path["integral_Pa_m"], path["absolute_bound_Pa_m"])
                widths = " / ".join("unresolved" if w is None else f"{100*w:.2f}" for w in case["coherence_fwhm_xyz_m"])
                lines.append(f'{case["layout"]} | x / y / depth coherence widths {widths} cm. '
                             f'Rank {case["relative_delay_jacobian_rank"]}/3. '
                             f'Largest sampled squared pressure at least 20 cm away '
                             f'{100*case["check_grid"]["max_relative_p2"]:.1f}% of target.')
            ref = next((c for c in v["cases"] if c["layout"] == v["selected"]), v["cases"][0])
            spec = ref["optics"]["spectral_samples"][2]
            target = ", ".join(f"{x:.4f}" for x in ref["target_m"])
            lines.insert(0, f"Target ({target}) m. Ideal independent channels from 500 to 3500 Hz.")
            lines.append(("Selected three-axis candidate from the first grid — " + v["selected"] + ".")
                         if v["selected"] else "No tested layout resolved all three axes under these checks.")
            lines.append(f'At {v["tone_hz"]:g} Hz, {ref["layout"]} gives {spec["phase_rms_rad"]:.5g} rad per target Pa '
                         'at 550 nm across a 0.5 m horizontal path. A phase change alone does not establish a visible dot. '
                         'No optical emitter or scatterer is assumed.')
            message = "\n".join(lines)
        elif op == "cube":
            v["optics"] = _field_optics(args, v["integral_Pa_m"], v["absolute_bound_Pa_m"])
            wave = v["optics"]["spectral_samples"][1]
            message = (f'150-source S01 cube at {args:g} Hz. Normalized gain {v["normalized_gain"]:.4g}. '
                       f'Phase at 532 nm is {wave["phase_rms_rad"]:.5g} rad per target Pa. '
                       f'Largest sampled off-region pressure ratio {v["max_sampled_off_axis_pressure_ratio"]:.4g}. '
                       'The coarse 25 mm grid can miss maxima.')
        elif op == "light":
            f, p, length, g = args
            v = _field_optics(f, p*length, p*length, g)
            _field_thin_grating(v["spectral_samples"], f, length)
            v.update({"pressure_rms_Pa": p, "path_m": length, "index_change_rms": p*_FIELD_BETA,
                      "perfect_reflector_sound_Pa": 2*p*p/(_FIELD_RHO*_FIELD_C**2),
                      "perfect_reflector_light_Pa_per_W_m2": 2/PHYS_CONSTANTS["c"],
                      "spl_dB_re_20uPa": 20*math.log10(p/2e-5) if p > 0 else None})
            lines = [f"Uniform path of {length:g} m at {f:g} Hz and {p:g} RMS Pa. "
                     "Ideal phase and first-order angular separation for each wavelength"]
            for row in v["spectral_samples"]:
                lines.append(f'{row["wavelength_nm"]} nm | {row["phase_rms_rad"]:.5g} rad RMS | '
                             f'{1e6*row["first_order_separation_rad"]:.4g} microradians')
            row = v["spectral_samples"][2]
            lines.append(f'An ideal transverse phase grating at 550 nm redirects a fraction '
                         f'{row["thin_grating_fraction_per_first_order"]:.4g} per first order for a directed plane wave.')
            lines.append(f'One phonon carries {row["phonon_J"]:.5g} J. The 550 nm Stokes shift is '
                         f'{row["stokes_shift_nm"]:.4g} nm. These values do not predict a colour switch, '
                         'ambient brightness or 360-degree visibility.')
            message = "\n".join(lines)
        elif op == "stars":
            message = (f'Three targets. Matched gap ratio {v["matched_baseline"]["gap_ratio"]:.4g}. '
                       f'Selected {v["selected"]} by shifted cuts. Largest midpoint to weakest target squared-pressure ratio '
                       f'{v["midpoint_to_weaker_target_ratio"]:.4g}. '
                       + ("Pass" if v["test_passed"] else "Fail")
                       + " the combined half-power and minimum-response test across shifted cuts. 3-D isolation and visibility remain unverified.")
        elif op == "trap":
            v = _field_trap(args)
            message = (f'Hypothetical particle control only. At {args:g} Hz and an assumed force/weight '
                       f'ratio of {v["assumed_force_to_weight"]:.2f}, the ideal vertical offset is '
                       f'{1000*v["offset_m"]:.4g} mm. A physical particle falls outside the free-air goal.')
        elif op == "shell":
            message = (f'Pressure shell at {args:g} Hz. Independent angular test gives shell RMSE '
                       f'{v["test_shell_rmse"]:.3g} and off-shell RMS {v["test_off_shell_rms"]:.3g}. '
                       + ("Both pass" if v["meets_both_10_percent_tests"] else "The pair fails")
                       + " the 10% criterion. This models pressure only.")
        elif op == "fit":
            v = _field_fit(args)
            fit = v["candidate"]
            message = ("Synthetic demonstration. " if args is None else "User-supplied data, provenance unverified. ")
            message += (f'{v["distinct_pressures"]} pressure levels. Best validation fit for on minus control '
                        f'is {fit["a"]:.5g} + ({fit["b"]:.5g}) × (p / {fit["scale_Pa"]:.6g} Pa)^{fit["n"]:g}. '
                        f'Withheld RMSE {v["test_rmse"]:.5g} versus constant {v["baseline_test_rmse"]:.5g}. ')
            if v["decision"] == "retain_constant":
                message += "Retain the constant. No consistent improvement. Check controls and replication."
            else:
                message += ("Positive" if fit["b"] > 0 else "Negative") + (
                    " association only. Challenge it with independent control pairs and a separate view.")
            message += " No model was promoted. Physical visibility remains unverified."
        if op != "help":
            # The approved UI can request a separate review. No web capability
            # or remote context is available in this calculation.
            topic = "optics"
            if op in ("point", "scan"):
                topic = "focus" if not v["selected"] or ref["check_grid"]["max_relative_p2"] >= .5 else "optics"
            elif op in ("stars", "shell"):
                topic = "display" if v.get("test_passed", v.get("meets_both_10_percent_tests")) else "focus"
            elif op == "trap" or (op == "fit" and v["decision"] == "positive_candidate"):
                topic = "display"
            v["research_topic"] = topic
            message += f"\nSuggested evidence check in WEB mode — field papers {topic}."
        v.update({"experiment": op, "schema": "field-S03", "execution_authority": False, "network_used": False,
                  "hardware_control": False, "safety_verified": False, "visible_voxel_verified": False})
        json.dumps(v, allow_nan=False)
        return SolveResult(ok=True, kind="calc", value=v, text="Field lab | offline, no hardware output.\n"+message,
                           meta={"algorithm": "field-S03/"+op, "advisory": True, "exact": False,
                                 "result_status": "calculated_only", "execution_authority": False})
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError, RuntimeError) as exc:
        detail = str(exc)[:150] if type(exc) is ValueError else "invalid data or unavailable calculation"
        return SolveResult(ok=False, kind="calc", text="Field calculation held. " + detail + ".",
                           meta={"execution_authority": False, "advisory": True})



def math_request_profile(query: str, messages=None) -> Dict[str, Any]:
    """Read-only reservation of typed math, including invalid math and a single,
    immediate conversational equation anchor. No stored variables or model output.
    """
    raw=str(query or "").strip()
    base={"claimed":False,"expression":None,"status":"not_math","release":MATH_RELEASE_ID}
    if not raw or raw.startswith("/"):return base
    if _FIELD_PREFIX.match(raw):
        return dict(base, claimed=True, status="field_study" if len(raw) <= _MATH_MAX_TEXT else "invalid_expression")
    if len(raw)>_MATH_MAX_TEXT:
        head=re.match(r"^[A-Za-z_][A-Za-z0-9_]*",raw[:128])
        if (head and head[0].lower() in _MATH_OPS) or re.match(r"^[0-9][0-9.]*[+*/%^-]",raw[:128]):
            return dict(base,claimed=True,status="invalid_expression")
        return base
    if raw.casefold().rstrip("?.") == "math engine status":
        return dict(base,claimed=True,status="engine_status")
    follow=re.fullmatch(r"(?:what(?:'s| is)\s+)?([A-Za-z])\s*(?:=\s*\?|\?|=)",raw,re.I)
    if follow and follow[1] in _MATH_ALGEBRA_NAMES and follow[1] not in _MATH_CONSTANT_NAMES:
        variable=follow[1]
        prior=None
        # Only the immediately preceding user-supplied query, never an assistant
        # answer or older unrelated history. Context remains request-local.
        if isinstance(messages,(list,tuple)):
            rows=[x for x in messages[-16:] if isinstance(x,dict) and x.get("role")=="user" and isinstance(x.get("content"),str)]
            if rows and rows[-1]["content"].strip()==raw:rows=rows[:-1]
            if rows:prior=rows[-1]["content"].strip()
        if prior:
            expression=math_expression(prior)
            if expression:
                try:
                    node=_math_tree(expression).body
                    if (isinstance(node,ast.Call) and node.func.id=="solve" and len(node.args)==2
                            and isinstance(node.args[1],ast.Name) and node.args[1].id==variable):
                        return dict(base,claimed=True,expression=expression,status="context_math",anchor=prior)
                except (ValueError,SyntaxError,TypeError):pass
        return dict(base,claimed=True,status="needs_equation",variable=variable)
    expression=math_expression(raw)
    if expression is not None:return dict(base,claimed=True,expression=expression,status="expression")
    # Preserve only known local unit conversions; do not capture live currency
    # conversions or general factual queries. The existing UnitRegistry solves.
    unit_match=re.fullmatch(r"(?:convert\s+)?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.+?)\s+(?:to|in)\s+(.+?)\s*\??",raw.rstrip("."),re.I)
    if unit_match:
        def known_unit(v):
            key=v.strip()
            return bool(LogicCalc.units.get(key) or (key.lower() in _SM_UNIT_DIM and (key in UNIT_CONVERSION or key.lower() in UNIT_CONVERSION)))
        if all(known_unit(unit_match[i]) for i in (2,3)):
            return dict(base,claimed=True,status="legacy_conversion")
    if re.match(r"^(?:grad(?:ient)?|div(?:ergence)?|curl|laplacian)\s*\(",raw,re.I) and re.search(r"\)\s+[xyz]\s*=",raw,re.I):
        return dict(base,claimed=True,status="legacy_calculus")
    if _explicit_math_radix_request(raw):
        return dict(base,claimed=True,status="legacy_numeric")
    # Reserve known operations even if their arguments are incomplete/invalid.
    # Do not hand malformed math to fuzzy recall, chemistry, vector or LLM lanes.
    head=re.sub(r"^\s*(?:what(?:'s| is)?|calculate|compute|evaluate|find)\s+","",raw,flags=re.I)
    head=re.sub(r"^the\s+","",head,flags=re.I)
    m=re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(",head)
    if m and m[1].lower() in _MATH_OPS|{"set","approx_equal","fourth_root"}:
        return dict(base,claimed=True,status="invalid_expression")
    m=re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$",head)
    if m and m[1].lower() in _MATH_OPS and re.fullmatch(r"[0-9A-Za-z_+*/^%=.,;:()\[\]{}?²³⁰¹⁴⁵⁶⁷⁸⁹−×÷\s-]+",m[2]) and re.search(r"\d|[=^+*/²³]",m[2]):
        # Legacy explicit calculus evaluation (e.g. grad(... ) x=1)
        # is handled in its existing typed lane, not reserved as malformed.
        if not re.search(r"\)\s+[xyz]\s*=",head):
            return dict(base,claimed=True,status="invalid_expression")
    if re.fullmatch(r"[A-Za-z]\s*=\s*\?",raw):
        return dict(base,claimed=True,status="needs_equation",variable=raw[0])
    if re.fullmatch(r"[0-9.()+*/%^=<>!−×÷\s-]+[?]?",head) and re.search(r"\d",head) and re.search(r"[+*/%^=<>!×÷]",head):
        return dict(base,claimed=True,status="invalid_expression")
    return base

def is_mathematical_request(query: str) -> bool:
    return bool(math_request_profile(query).get("claimed"))

def _math_wire(value: Any, s: Any, depth=0) -> Any:
    """JSON-safe, bounded result; no arbitrary repr or evaluation of returned code."""
    if depth>12:raise ValueError("result nesting budget")
    if value is None or isinstance(value,bool):return value
    if value is s.true:return True
    if value is s.false:return False
    if isinstance(value,(list,tuple,s.Tuple)):
        if len(value)>1024:raise ValueError("result item budget")
        return [_math_wire(v,s,depth+1) for v in value]
    if isinstance(value,dict):
        if len(value)>256:raise ValueError("result mapping budget")
        return {str(k):_math_wire(v,s,depth+1) for k,v in value.items()}
    if isinstance(value,s.MatrixBase):
        if value.rows*value.cols>1024:raise ValueError("matrix result budget")
        return _math_wire(value.tolist(),s,depth+1)
    if isinstance(value,int) or isinstance(value,s.Integer):
        n=int(value)
        if n.bit_length()>4096:raise ValueError("integer result budget")
        return n if abs(n)<=2**53-1 else str(n)
    if isinstance(value,(float,s.Float)):
        v=float(value)
        if not math.isfinite(v):raise ValueError("nonfinite numeric result")
        if isinstance(value,s.Float) and value._prec>64:return str(value)
        return v
    if isinstance(value,complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):raise ValueError("nonfinite complex result")
        return {"real":value.real,"imag":value.imag}
    if isinstance(value,str):
        if len(value)>16384:raise ValueError("result text budget")
        return value
    if isinstance(value,s.Basic):
        if value.has(s.nan,s.zoo):raise ValueError("undefined mathematical result")
        if value.has(s.Integral,s.Derivative,s.Sum,s.Product,s.Limit,s.ConditionSet,s.LaplaceTransform,s.InverseLaplaceTransform,s.FourierTransform,s.InverseFourierTransform):
            raise ValueError("algorithm returned an unevaluated or conditional result")
        text=str(value)
        if len(text)>16384:raise ValueError("symbolic result budget")
        return text
    raise ValueError("unsupported result type")

def _advanced_math_compute(expression: str) -> Dict[str,Any]:
    """Typed AST -> explicit SymPy/SciPy algorithm calls. Called in bounded worker."""
    import sympy as s
    import statistics as st
    import itertools
    tree=_math_tree(expression)
    syms={key:s.Symbol(key) for key in _MATH_ALGEBRA_NAMES}
    constants={"pi":s.pi,"e":s.E,"E":s.E,"tau":2*s.pi,"phi":s.GoldenRatio,"gamma":s.EulerGamma,"EulerGamma":s.EulerGamma,"I":s.I,"i":s.I,"oo":s.oo,"infinity":s.oo,"inf":s.oo}
    approx=False
    advisory=False
    def integer(x,lo=-4096,hi=4096):
        if not isinstance(x,(int,s.Integer)) or isinstance(x,bool) or not lo<=int(x)<=hi:raise ValueError("integer outside allowed range")
        return int(x)
    def seq(args):
        data=list(args[0]) if len(args)==1 and isinstance(args[0],(list,tuple,s.Tuple,s.FiniteSet)) else list(args)
        if not 1<=len(data)<=_MATH_MAX_ITEMS:raise ValueError("dataset size outside budget")
        return data
    def real(x):
        n=float(x)
        if not math.isfinite(n):raise ValueError("finite real value required")
        return n
    def arr(data):
        import numpy as np
        a=np.asarray(data,dtype=complex)
        if a.size>1024 or not np.isfinite(a).all():raise ValueError("array outside budget")
        return a
    def matrix(x):
        if isinstance(x,s.MatrixBase):return x
        if not isinstance(x,(list,tuple)) or not x or not all(isinstance(row,(list,tuple)) for row in x):raise ValueError("matrix requires rectangular nested rows")
        if len(x)>16 or not 1<=len(x[0])<=16 or any(len(row)!=len(x[0]) for row in x):raise ValueError("matrix shape outside budget")
        if any(not isinstance(v,s.Expr) for row in x for v in row):raise ValueError("matrix entries must be mathematical scalars")
        return s.Matrix(x)
    def vector(x):
        if not isinstance(x,(list,tuple)):raise ValueError("vector required")
        if not 1<=len(x)<=256:raise ValueError("vector length outside budget")
        if any(not isinstance(v,s.Expr) for v in x):raise ValueError("vector entries must be mathematical scalars")
        return s.Matrix(x)
    def truth(x):
        if x is True or x is s.true:return True
        if x is False or x is s.false:return False
        raise ValueError("predicate undecidable for supplied domain")
    def relation(op,a,b):
        if isinstance(op,(ast.In,ast.NotIn)):
            if isinstance(b,(list,tuple)):b=s.FiniteSet(*b)
            r=b.contains(a)
            return s.Not(r) if isinstance(op,ast.NotIn) else r
        if isinstance(a,s.Set) and isinstance(b,s.Set):
            if isinstance(op,ast.LtE):return a.is_subset(b)
            if isinstance(op,ast.Lt):return a.is_proper_subset(b)
            if isinstance(op,ast.GtE):return b.is_subset(a)
            if isinstance(op,ast.Gt):return b.is_proper_subset(a)
        return {ast.Eq:s.Eq,ast.NotEq:s.Ne,ast.Lt:s.Lt,ast.LtE:s.Le,ast.Gt:s.Gt,ast.GtE:s.Ge}[type(op)](a,b)
    def size_guard(v):
        if isinstance(v,s.Integer) and int(v).bit_length()>4096:raise ValueError("integer computation budget")
        if isinstance(v,s.Basic) and s.count_ops(v)>4096:raise ValueError("symbolic complexity budget")
        return v
    def visit(node,bindings=None,depth=0):
        nonlocal approx,advisory
        if depth>36:raise ValueError("expression nesting budget")
        bindings=bindings or {}
        def go(n):return visit(n,bindings,depth+1)
        if isinstance(node,ast.Constant):
            v=node.value
            if type(v)==bool:return s.true if v else s.false
            if type(v)==int:return s.Integer(v)
            if type(v)==float:
                literal=ast.get_source_segment(expression,node) or str(v)
                return s.Rational(literal.replace("_",""))
            return s.Rational(str(v.real))+s.I*s.Rational(str(v.imag))
        if isinstance(node,ast.Name):
            if node.id in bindings:return bindings[node.id]
            if node.id in constants:return constants[node.id]
            if node.id in syms:return syms[node.id]
            raise ValueError("operation name used as value")
        if isinstance(node,(ast.List,ast.Tuple)):return [go(v) for v in node.elts]
        if isinstance(node,ast.Set):return s.FiniteSet(*(go(v) for v in node.elts))
        if isinstance(node,ast.UnaryOp):
            v=go(node.operand)
            if isinstance(node.op,ast.USub):return -v
            if isinstance(node.op,ast.UAdd):return v
            return s.Not(v)
        if isinstance(node,ast.BoolOp):
            fn=s.And if isinstance(node.op,ast.And) else s.Or
            return fn(*(go(v) for v in node.values))
        if isinstance(node,ast.Compare):
            a=go(node.left);rs=[]
            for op,n in zip(node.ops,node.comparators):
                b=go(n);rs.append(relation(op,a,b));a=b
            return s.And(*rs)
        if isinstance(node,ast.BinOp):
            a,b=go(node.left),go(node.right)
            if isinstance(a,(list,tuple,dict)) or isinstance(b,(list,tuple,dict)):raise ValueError("use explicit matrix, vector or set operations")
            if isinstance(node.op,ast.Pow):
                if getattr(b,"is_number",False) and (b.is_real is not True or abs(b)>256):raise ValueError("exponent budget")
                return size_guard(a**b)
            if isinstance(node.op,ast.Div):
                if b==0:raise ValueError("division by zero")
                return size_guard(a/b)
            if isinstance(node.op,ast.FloorDiv):
                if b==0:raise ValueError("division by zero")
                return s.floor(a/b)
            if isinstance(node.op,ast.Mod):
                if b==0:raise ValueError("modulo by zero")
                return s.Mod(a,b)
            if isinstance(node.op,ast.Add):return size_guard(a+b)
            if isinstance(node.op,ast.Sub):return size_guard(a-b)
            if isinstance(node.op,ast.Mult):return size_guard(a*b)
            if isinstance(node.op,ast.BitAnd):return s.Intersection(a,b) if isinstance(a,s.Set) and isinstance(b,s.Set) else s.And(a,b)
            if isinstance(node.op,ast.BitOr):return s.Union(a,b) if isinstance(a,s.Set) and isinstance(b,s.Set) else s.Or(a,b)
            if isinstance(node.op,ast.BitXor):return s.Xor(a,b)
        if not isinstance(node,ast.Call):raise ValueError("unsupported node")
        name=node.func.id
        if name in ("forall","exists","truth_table"):
            if len(node.args)!=(2 if name=="truth_table" else 3):raise ValueError("use variable(s), domain, predicate")
            if name=="truth_table":
                vs=go(node.args[0]); vs=vs if isinstance(vs,list) else [vs]
                if not 1<=len(vs)<=8 or not all(isinstance(v,s.Symbol) for v in vs):raise ValueError("truth table requires 1..8 variables")
                return [{"inputs":dict(zip(map(str,vs),row)),"value":truth(visit(node.args[1],dict(bindings,**{str(k):s.true if v else s.false for k,v in zip(vs,row)}),depth+1))} for row in itertools.product((False,True),repeat=len(vs))]
            v=go(node.args[0]); domain=go(node.args[1])
            if not isinstance(v,s.Symbol) or not isinstance(domain,(list,tuple,s.FiniteSet)) or len(domain)>256:raise ValueError("quantification requires explicit finite domain")
            result=[truth(visit(node.args[2],dict(bindings,**{str(v):j}),depth+1)) for j in domain]
            return all(result) if name=="forall" else any(result)
        if name in ("summation","product_range","integrate","integral","diff","derivative","limit","series","taylor") and len(node.args)>1 and isinstance(node.args[1],ast.Name) and node.args[1].id=="i":
            scoped=dict(bindings,i=syms["i"])
            a=[visit(n,scoped,depth+1) for n in node.args]
        else:a=[go(n) for n in node.args]
        direct={"sqrt":s.sqrt,"abs":s.Abs,"floor":s.floor,"ceil":s.ceiling,"sign":s.sign,"min":s.Min,"max":s.Max,"sin":s.sin,"cos":s.cos,"tan":s.tan,"sec":s.sec,"csc":s.csc,"cot":s.cot,"asin":s.asin,"acos":s.acos,"atan":s.atan,"atan2":s.atan2,"sinh":s.sinh,"cosh":s.cosh,"tanh":s.tanh,"asinh":s.asinh,"acosh":s.acosh,"atanh":s.atanh,"log":s.log,"ln":s.log,"exp":s.exp,"gammafn":s.gamma,"erf":s.erf,"erfc":s.erfc,"beta":s.beta,"zeta":s.zeta,"real":s.re,"imag":s.im,"conjugate":s.conjugate,"arg":s.arg,"simplify":s.simplify,"expand":s.expand,"factor":s.factor,"cancel":s.cancel,"apart":s.apart,"together":s.together,"eq":s.Eq,"ne":s.Ne,"lt":s.Lt,"le":s.Le,"gt":s.Gt,"ge":s.Ge,"and_":s.And,"or_":s.Or,"not_":s.Not,"xor":s.Xor,"implies":s.Implies,"iff":s.Equivalent}
        if name in direct:
            if name in ("gammafn","beta","zeta","exp") and any(getattr(v,"is_number",False) and v.is_real and abs(v)>512 for v in a):
                raise ValueError("special function argument budget")
            return size_guard(direct[name](*a))
        if name in ("log2","log10"):return s.log(a[0],2 if name=="log2" else 10)
        if name=="cbrt":return s.real_root(a[0],3) if a[0].is_real is True else s.root(a[0],3)
        if name in ("root","fourth_root"):
            index=4 if name=="fourth_root" else integer(a[1],1,128)
            return s.real_root(a[0],index) if a[0].is_real is True and index%2 else s.root(a[0],index)
        if name=="complex_number":return a[0]+s.I*a[1]
        if name=="polar":return [s.Abs(a[0]),s.arg(a[0])]
        if name=="rational":return s.Rational(*a)
        if name=="decimal":approx=True;return s.N(a[0],integer(a[1],1,200) if len(a)==2 else 30)
        if name=="round":return round(a[0],integer(a[1],0,100) if len(a)==2 else 0)
        if name=="percent":return a[0]/100 if len(a)==1 else a[0]*a[1]/100
        if name in ("factorial","fibonacci","isprime","primefactors"):
            n=integer(a[0],0,500 if name=="factorial" else 4096 if name=="fibonacci" else 10**12)
            if name=="primefactors":
                if n<2:raise ValueError("factorization needs integer >= 2")
                return s.factorint(n)
            return {"factorial":s.factorial,"fibonacci":s.fibonacci,"isprime":s.isprime}[name](n)
        if name in ("gcd","lcm"):return (s.gcd_list if name=="gcd" else s.lcm_list)([integer(v,-10**12,10**12) for v in seq(a)])
        if name in ("choose","permutations"):
            n,k=integer(a[0],0,500),integer(a[1],0,500)
            if k>n:return 0
            return s.binomial(n,k) if name=="choose" else s.factorial(n)/s.factorial(n-k)
        if name=="mod":return s.Mod(*a)
        if name=="powmod":return pow(integer(a[0],-10**12,10**12),integer(a[1],0,10**9),integer(a[2],1,10**12))
        if name=="modinverse":return s.mod_inverse(*[integer(v,-10**12,10**12) for v in a])
        if name in ("sum","prod","product"):return s.Add(*seq(a)) if name=="sum" else s.Mul(*seq(a))
        if name=="discriminant":return a[1]**2-4*a[0]*a[2] if len(a)==3 else s.discriminant(*a)
        if name=="substitute":return a[0].subs(a[1],a[2])
        if name=="compose":return a[0].subs(a[2],a[1].subs(a[2],a[3]) if len(a)==4 else a[1])
        if name=="define":
            if not isinstance(a[0],s.Symbol):raise ValueError("definition requires symbol")
            return {"symbol":str(a[0]),"definition":a[1],"scope":"query_only"}
        if name=="equivalent":
            if getattr(a[0],"is_Boolean",False) and getattr(a[1],"is_Boolean",False):return s.simplify_logic(s.Equivalent(*a))
            return s.simplify(a[0]-a[1])==0
        if name=="approx_equal":
            return abs(real(a[0]-a[1])) <= (real(a[2]) if len(a)==3 else 1e-9)
        if name=="proportional":
            if len(a)==3:return s.Eq(a[0],a[1]*a[2])
            if isinstance(a[0],list) and isinstance(a[1],list):
                if len(a[0])!=len(a[1]) or not a[0]:raise ValueError("paired samples required")
                pairs=list(zip(*a));ratios=[x/y for x,y in pairs if y!=0]
                if not ratios:raise ValueError("proportionality constant indeterminate")
                return {"proportional":all(s.simplify(x-ratios[0]*y)==0 for x,y in pairs),"ratio":ratios[0]}
            return {"relation":s.Eq(a[0],s.Symbol("k")*a[1]),"constant":s.Symbol("k"),"verified":False}
        if name in ("solve","solveset","linsolve","nonlinsolve"):
            if name=="solveset":return s.solveset(a[0],a[1],domain=s.S.Reals if len(a)==2 else a[2])
            if name=="solve":
                res=s.solve(a[0],a[1],dict=True,check=True)
                if not res:
                    # Empty generic solve is ambiguous (no solution vs unsupported).
                    if not isinstance(a[0],list) and isinstance(a[1],s.Symbol):
                        eqn=a[0].lhs-a[0].rhs if isinstance(a[0],s.Equality) else a[0]
                        return s.solveset(eqn,a[1],domain=s.S.Complexes)
                    raise ValueError("no explicit solution established")
                equations = a[0] if isinstance(a[0], list) else [a[0]]
                for row in res:
                    for equation in equations:
                        residual = (equation.lhs-equation.rhs if isinstance(equation,s.Equality) else equation)
                        checked = s.simplify(residual.subs(row, simultaneous=True))
                        if checked.is_zero is not True:
                            raise ValueError("solution residual not established")
                return res
            return (s.linsolve if name=="linsolve" else s.nonlinsolve)(a[0],a[1])
        if name in ("diff","derivative"):return s.diff(*a)
        if name in ("integrate","integral"):return s.integrate(a[0],tuple(a[1:]) if len(a)>2 else a[1])
        if name=="limit":return s.limit(a[0],a[1],a[2],dir="+-" if len(a)==3 else "+" if a[3]>0 else "-")
        if name in ("series","taylor"):return s.series(a[0],a[1],a[2],integer(a[3],1,24)).removeO()
        if name in ("summation","product_range"):
            if len(a)!=4:raise ValueError("use expression,index,start,end")
            if a[2].is_Integer and a[3].is_Integer and abs(a[3]-a[2])>10000:raise ValueError("term budget")
            return (s.summation if name=="summation" else s.product)(a[0],tuple(a[1:]))
        if name in ("gradient","jacobian","hessian","divergence","curl","laplacian"):
            vs=a[1] if len(a)>1 else [syms[k] for k in "xyz"]
            if not isinstance(vs,list) or not all(isinstance(v,s.Symbol) for v in vs):raise ValueError("coordinate list required")
            if name=="gradient":return [s.diff(a[0],v) for v in vs]
            if name=="hessian":return s.hessian(a[0],vs)
            if name=="jacobian":return vector(a[0]).jacobian(vs)
            if name=="laplacian":return s.Add(*(s.diff(a[0],v,2) for v in vs))
            if len(a[0])!=len(vs):raise ValueError("field dimensions mismatch")
            if name=="divergence":return s.Add(*(s.diff(f,v) for f,v in zip(a[0],vs)))
            if len(vs)!=3:raise ValueError("curl requires 3 coordinates")
            X,Y,Z=vs;F,G,H=a[0]
            return [s.diff(H,Y)-s.diff(G,Z),s.diff(F,Z)-s.diff(H,X),s.diff(G,X)-s.diff(F,Y)]
        if name=="ode":
            # y denotes dependent function; dy, d2y are derivative placeholders.
            # Accept y'=f(x,y) or y''=f(x,y,y') as explicit RHS and optional ICs.
            x,y=syms["x"],syms["y"]; f=s.Function("y")(x)
            order=integer(a[1],1,2) if len(a)>=2 else 1
            rhs=a[0].subs(y,f)
            eqn=s.Eq(s.diff(f,x,order),rhs)
            kwargs={}
            if len(a)==3:
                ics=a[2]
                if not isinstance(ics,list) or len(ics)!=order+1:raise ValueError("initial conditions [x0,y0,(dy0)]")
                kwargs={"ics":{f.subs(x,ics[0]):ics[1]}}
                if order==2:kwargs["ics"][s.diff(f,x).subs(x,ics[0])]=ics[2]
            return s.dsolve(eqn,f,**kwargs)
        if name=="pde":
            # First-order constant coefficient transport/reaction equation
            # a*u_x+b*u_y=c*u+d, SymPy separation/classification solver.
            if len(a)!=4:raise ValueError("pde(a,b,c,d) required")
            x,y=syms["x"],syms["y"];u=s.Function("u")(x,y)
            return s.pdsolve(s.Eq(a[0]*s.diff(u,x)+a[1]*s.diff(u,y),a[2]*u+a[3]),u)
        if name=="matrix":return matrix(a[0])
        if name in ("det","determinant","transpose","inverse","trace","rank","eigenvalues","eigenvectors","rref","nullspace","lu","qr","svd"):
            m=matrix(a[0])
            if name=="svd":
                import numpy as np
                approx=True
                u,v,w=np.linalg.svd(arr(m.tolist()),full_matrices=False)
                return {"u":u.tolist(),"s":v.tolist(),"vh":w.tolist()}
            return {"det":m.det,"determinant":m.det,"transpose":m.transpose,"inverse":m.inv,"trace":m.trace,"rank":m.rank,"eigenvalues":m.eigenvals,"eigenvectors":m.eigenvects,"rref":m.rref,"nullspace":m.nullspace,"lu":m.LUdecomposition,"qr":m.QRdecomposition}[name]()
        if name=="matmul":return matrix(a[0])*matrix(a[1])
        if name in ("norm","dot","inner","cross","projection"):
            v=vector(a[0])
            if name=="norm":return s.sqrt(v.dot(v,hermitian=True))
            w=vector(a[1])
            if len(v)!=len(w):raise ValueError("vector dimension mismatch")
            if name=="dot":return v.dot(w)
            if name=="inner":return v.dot(w,hermitian=True,conjugate_convention="maths")
            if name=="cross":
                if len(v)!=3:raise ValueError("cross product requires 3D vectors")
                return list(v.cross(w))
            if w.dot(w,hermitian=True)==0:raise ValueError("projection onto zero vector")
            return list(w*(w.dot(v,hermitian=True,conjugate_convention="maths")/w.dot(w,hermitian=True)))
        if name in ("set","interval","open_interval","closed_interval","union","intersection","complement","difference","subset","contains","cardinality","cartesian"):
            if name=="set":return s.FiniteSet(*a)
            if name in ("interval","open_interval","closed_interval"):
                if len(a)==4:return s.Interval(a[0],a[1],left_open=truth(a[2]),right_open=truth(a[3]))
                return s.Interval(a[0],a[1],left_open=name=="open_interval",right_open=name=="open_interval")
            def aset(v):return s.FiniteSet(*v) if isinstance(v,list) else v
            a=[aset(v) for v in a]
            if name=="contains":return a[0].contains(a[1])
            if name=="subset":return a[0].is_subset(a[1])
            if name=="cardinality":
                if a[0] is s.S.EmptySet:return 0
                if not isinstance(a[0],s.FiniteSet):raise ValueError("finite set cardinality required")
                return len(a[0])
            if name=="cartesian":
                if any(not isinstance(v,s.FiniteSet) for v in a) or math.prod(len(v) for v in a)>256:raise ValueError("Cartesian product budget")
                return s.FiniteSet(*s.ProductSet(*a))
            return {"union":s.Union,"intersection":s.Intersection,"complement":s.Complement,"difference":s.Complement}[name](*a)
        if name in ("mean","median","mode","variance","pvariance","std","pstdev","covariance","correlation","quantile","regression"):
            if name in ("covariance","correlation","regression"):
                x,y=seq([a[0]]),seq([a[1]])
                if len(x)!=len(y) or len(x)<2:raise ValueError("paired observations required")
                mx,my=s.Add(*x)/len(x),s.Add(*y)/len(y)
                xy=s.Add(*((u-mx)*(v-my) for u,v in zip(x,y)));xx=s.Add(*((u-mx)**2 for u in x));yy=s.Add(*((v-my)**2 for v in y))
                if name=="covariance":return xy/(len(x)-1)
                if xx==0 or (name=="correlation" and yy==0):raise ValueError("zero variance")
                if name=="correlation":return xy/s.sqrt(xx*yy)
                return {"slope":xy/xx,"intercept":my-xy*mx/xx}
            data=seq([a[0]]) if name=="quantile" else seq(a)
            if any(v.is_real is not True for v in data):raise ValueError("real observations required")
            if name=="mean":return s.Add(*data)/len(data)
            if name=="median":return st.median(data)
            if name=="mode":return st.multimode(data)
            if name=="quantile":
                q=a[1]
                if not 0<=q<=1:raise ValueError("quantile outside [0,1]")
                d=sorted(data); pos=q*(len(d)-1); j=int(s.floor(pos)); return d[j]+(pos-j)*(d[min(j+1,len(d)-1)]-d[j])
            m=s.Add(*data)/len(data);sample=name in ("variance","std")
            if sample and len(data)<2:raise ValueError("sample needs two observations")
            v=s.Add(*((x-m)**2 for x in data))/(len(data)-int(sample))
            return s.sqrt(v) if name in ("std","pstdev") else v
        if name in ("normal_pdf","normal_cdf","binomial_pmf","poisson_pmf","bayes","expectation","entropy","cross_entropy","kl","mutual_information"):
            if name in ("normal_pdf","normal_cdf"):
                x,mu,sigma=a
                if sigma<=0:raise ValueError("positive standard deviation required")
                z=(x-mu)/sigma
                return s.exp(-z*z/2)/(sigma*s.sqrt(2*s.pi)) if name=="normal_pdf" else (1+s.erf(z/s.sqrt(2)))/2
            if name=="binomial_pmf":
                n,k,p=integer(a[0],0,500),integer(a[1],0,500),a[2]
                if not 0<=p<=1:raise ValueError("invalid probability")
                return s.binomial(n,k)*p**k*(1-p)**(n-k) if k<=n else 0
            if name=="poisson_pmf":
                k,lam=integer(a[0],0,500),a[1]
                if lam<0:raise ValueError("invalid rate")
                return s.exp(-lam)*lam**k/s.factorial(k)
            if name=="bayes":
                prior,likelihood,evidence=a
                if not all(0<=p<=1 for p in a) or evidence==0 or prior*likelihood>evidence:raise ValueError("inconsistent probabilities")
                return prior*likelihood/evidence
            def probabilities(p):
                p=seq([p])
                if any(v<0 or v>1 for v in p) or abs(real(s.Add(*p)-1))>1e-12:raise ValueError("probabilities must sum to one")
                return p
            if name=="expectation":
                vals,p=seq([a[0]]),probabilities(a[1])
                if len(vals)!=len(p):raise ValueError("distribution shape mismatch")
                return s.Add(*(v*w for v,w in zip(vals,p)))
            if name=="mutual_information":
                m=matrix(a[0]);p=probabilities(list(m));r=[sum(m.row(j)) for j in range(m.rows)];c=[sum(m.col(j)) for j in range(m.cols)]
                return s.Add(*(m[i,j]*s.log(m[i,j]/(r[i]*c[j]),2) for i in range(m.rows) for j in range(m.cols) if m[i,j]!=0))
            p=probabilities(a[0]);h=-s.Add(*(v*s.log(v,2) for v in p if v!=0))
            if name=="entropy":return h
            q=probabilities(a[1])
            if len(p)!=len(q):raise ValueError("distribution shape mismatch")
            if any(v>0 and w==0 for v,w in zip(p,q)):return s.oo
            ce=-s.Add(*(v*s.log(w,2) for v,w in zip(p,q) if v!=0))
            return ce if name=="cross_entropy" else ce-h
        if name in ("fft","ifft","dft","idft","convolve"):
            import numpy as np
            approx=True
            x=arr(a[0])
            if x.ndim!=1:raise ValueError("one-dimensional transform required")
            if name=="convolve":return np.convolve(x,arr(a[1])).tolist()
            return (np.fft.ifft if name in ("ifft","idft") else np.fft.fft)(x).tolist()
        if name in ("laplace","inverse_laplace","fourier","inverse_fourier"):
            if name=="laplace":return s.laplace_transform(*a)
            return {"inverse_laplace":s.inverse_laplace_transform,"fourier":s.fourier_transform,"inverse_fourier":s.inverse_fourier_transform}[name](*a)
        if name=="interpolate":
            pts=a[0]
            if not isinstance(pts,list) or not 1<=len(pts)<=32:raise ValueError("interpolation point budget")
            return s.interpolate([tuple(pt) for pt in pts],a[1])
        if name in ("rootfind","quad","minimize","linprog","ode_ivp"):
            import numpy as np
            from scipy import optimize,integrate
            approx=True
            if name=="linprog":
                c=arr(a[0]).real; A=arr(a[1]).real;b=arr(a[2]).real
                sol=optimize.linprog(c,A_ub=A,b_ub=b,method="highs",bounds=(0,None))
                if not sol.success:raise ValueError(str(sol.message))
                return {"x":sol.x.tolist(),"minimum":float(sol.fun)}
            expr,var=a[0],a[1]
            if not isinstance(var,s.Symbol):raise ValueError("numeric variable required")
            def f(v):return real(expr.subs(var,float(v)).evalf())
            if name=="rootfind":
                sol=optimize.root_scalar(f,bracket=[real(a[2]),real(a[3])],maxiter=128)
                if not sol.converged or abs(f(sol.root))>1e-7:raise ValueError("root convergence failed")
                return {"root":float(sol.root),"residual":abs(f(sol.root))}
            if name=="quad":
                val,err=integrate.quad(f,real(a[2]),real(a[3]),limit=64)
                return {"integral":val,"estimated_error":err}
            if name=="minimize":
                sol=optimize.minimize_scalar(f,bounds=(real(a[2]),real(a[3])),method="bounded",options={"maxiter":128})
                if not sol.success:raise ValueError("optimizer convergence failed")
                return {"x":float(sol.x),"value":float(sol.fun),"scope":"bounded_local_minimum"}
            # ode_ivp(rhs, independent, dependent, t0, t1, y0, sample_count)
            dep=a[2]; left,right,y0=map(real,a[3:6]); n=integer(a[6],2,128)
            if not isinstance(dep,s.Symbol) or dep==var or right<=left:raise ValueError("invalid IVP domain")
            def rhs(t,y):return [real(expr.subs({var:t,dep:y[0]}).evalf())]
            sol=integrate.solve_ivp(rhs,(left,right),[y0],t_eval=np.linspace(left,right,n),rtol=1e-8,atol=1e-10)
            if not sol.success:raise ValueError("IVP convergence failure")
            return {"t":sol.t.tolist(),"y":sol.y[0].tolist(),"rtol":1e-8,"atol":1e-10}
        if name in ("quaternion","rotation_matrix","rotate","bezier","distance","midpoint","polygon_area"):
            if name=="quaternion":
                axis=vector(a[0]);theta=a[1];length=s.sqrt(axis.dot(axis))
                if len(axis)!=3 or length==0:raise ValueError("nonzero 3D axis required")
                return [s.cos(theta/2),*(axis*s.sin(theta/2)/length)]
            if name in ("rotation_matrix","rotate"):
                axis=vector(a[0]);theta=a[1];length=s.sqrt(axis.dot(axis))
                if len(axis)!=3 or length==0:raise ValueError("nonzero 3D axis required")
                x,y,z=axis/length;c=s.cos(theta);sn=s.sin(theta);v=1-c
                R=s.Matrix([[c+x*x*v,x*y*v-z*sn,x*z*v+y*sn],[y*x*v+z*sn,c+y*y*v,y*z*v-x*sn],[z*x*v-y*sn,z*y*v+x*sn,c+z*z*v]])
                return R if name=="rotation_matrix" else list(R*vector(a[2]))
            if name=="bezier":
                pts=a[0];t=a[1]
                if not 2<=len(pts)<=32 or not 0<=t<=1:raise ValueError("invalid Bezier inputs")
                p=[vector(v) for v in pts]
                while len(p)>1:p=[(1-t)*v+t*w for v,w in zip(p,p[1:])]
                return list(p[0])
            if name=="polygon_area":
                p=a[0]
                if len(p)<3 or any(len(v)!=2 for v in p):raise ValueError("planar polygon required")
                return s.Abs(sum(x*v-y*u for (x,y),(u,v) in zip(p,p[1:]+p[:1])))/2
            diff=vector(a[0])-vector(a[1])
            return s.sqrt(diff.dot(diff)) if name=="distance" else list((vector(a[0])+vector(a[1]))/2)
        if name in ("graph_path","graph_distances","graph_components"):
            import heapq
            n=integer(a[0],1,128); edges=a[1]
            if not isinstance(edges,list) or len(edges)>256:raise ValueError("edge budget")
            g=[[] for _ in range(n)]
            for edge in edges:
                if len(edge) not in (2,3):raise ValueError("edge [u,v,weight]")
                u,v=integer(edge[0],0,n-1),integer(edge[1],0,n-1);w=real(edge[2]) if len(edge)==3 else 1.
                if w<0:raise ValueError("Dijkstra requires nonnegative weights")
                g[u].append((v,w));g[v].append((u,w))
            if name=="graph_components":
                remaining=set(range(n));out=[]
                while remaining:
                    first=min(remaining);stack=[first];remaining.remove(first);part=[]
                    while stack:
                        u=stack.pop();part.append(u)
                        for v,_ in g[u]:
                            if v in remaining:remaining.remove(v);stack.append(v)
                    out.append(sorted(part))
                return out
            start=integer(a[2],0,n-1);dist=[math.inf]*n;dist[start]=0;prev={};heap=[(0,start)]
            while heap:
                d,u=heapq.heappop(heap)
                if d!=dist[u]:continue
                for v,w in g[u]:
                    if d+w<dist[v]:dist[v]=d+w;prev[v]=u;heapq.heappush(heap,(d+w,v))
            approx=True
            if name=="graph_distances":return [None if math.isinf(v) else v for v in dist]
            end=integer(a[3],0,n-1)
            if math.isinf(dist[end]):return {"path":[],"distance":None,"reachable":False}
            path=[end]
            while path[-1]!=start:path.append(prev[path[-1]])
            return {"path":list(reversed(path)),"distance":dist[end],"reachable":True}
        if name in ("date_add","date_diff","time_diff","timezone_offset"):
            from datetime import date,timedelta
            def day(v):
                if not isinstance(v,list) or len(v)!=3:raise ValueError("date requires [year,month,day]")
                return date(integer(v[0],1,9999),integer(v[1],1,12),integer(v[2],1,31))
            if name=="date_add":
                d=day(a[0])+timedelta(days=integer(a[1],-1000000,1000000))
                return [d.year,d.month,d.day]
            if name=="date_diff":return (day(a[1])-day(a[0])).days
            if name=="time_diff":
                def seconds(v):
                    if len(v)!=3:raise ValueError("time requires [hour,minute,second]")
                    return integer(v[0],0,23)*3600+integer(v[1],0,59)*60+integer(v[2],0,59)
                return seconds(a[1])-seconds(a[0])
            h,m,source,target=a
            minutes=integer(h,0,23)*60+integer(m,0,59)-integer(source,-840,840)+integer(target,-840,840)
            shift,within=divmod(minutes,1440)
            return {"day_offset":shift,"hour":within//60,"minute":within%60}
        if name in ("simple_interest","compound_interest","payment","roi","npv","irr"):
            # Rates are decimal fractions, periods explicitly specified.
            if name=="simple_interest":return a[0]*a[1]*a[2]
            if name=="compound_interest":
                n=integer(a[3],1,365);return a[0]*(1+a[1]/n)**integer(n*a[2],0,10000)
            if name=="payment":
                p,r,n=a;integer(n,1,1200)
                if p<0 or r<0:raise ValueError("negative principal/rate")
                return p/n if r==0 else p*r/(1-(1+r)**(-n))
            if name=="roi":
                if a[0]==0:raise ValueError("zero investment")
                return (a[1]-a[0])/a[0]*100
            if name=="npv":
                rate,flows=a
                if rate<=-1:raise ValueError("rate must exceed -1")
                return s.Add(*(v/(1+rate)**i for i,v in enumerate(seq([flows]))))
            # IRR returns ALL real admissible polynomial roots, including multiple IRRs.
            flows=seq(a)
            if len(flows)>32:raise ValueError("cashflow polynomial budget")
            x=s.Dummy("discount"); poly=s.Poly(sum(v*x**i for i,v in enumerate(flows)),x)
            if poly.is_zero:raise ValueError("IRR indeterminate")
            roots=poly.real_roots()
            return sorted(set(1/r-1 for r in roots if r>0),key=lambda v:float(v))
        geometry={"circle_area":lambda r:s.pi*r*r,"circle_circumference":lambda r:2*s.pi*r,"rectangle_area":lambda l,w:l*w,"rectangle_perimeter":lambda l,w:2*(l+w),"square_area":lambda a:a*a,"square_perimeter":lambda a:4*a,"triangle_area":lambda b,h:b*h/2,"sphere_volume":lambda r:4*s.pi*r**3/3,"sphere_area":lambda r:4*s.pi*r*r,"cylinder_volume":lambda r,h:s.pi*r*r*h,"cylinder_area":lambda r,h:2*s.pi*r*(r+h),"cone_volume":lambda r,h:s.pi*r*r*h/3,"cone_area":lambda r,h:s.pi*r*(r+s.sqrt(r*r+h*h))}
        if name in geometry:
            if any(v.is_nonnegative is not True for v in a):raise ValueError("nonnegative dimensions required")
            return geometry[name](*a)
        engineering={"kinetic_energy":lambda m,v:m*v*v/2,"momentum":lambda m,v:m*v,"gravitation":lambda G,m,n,r:G*m*n/r**2,"spring_force":lambda k,x:-k*x,"centripetal_force":lambda m,v,r:m*v*v/r,"angular_momentum":lambda J,w:J*w,"rotational_energy":lambda J,w:J*w*w/2,"stress":lambda f,A:f/A,"strain":lambda delta,L:delta/L,"youngs_modulus":lambda sigma,eps:sigma/eps,"hooke":lambda k,x:k*x,"hydraulic_power":lambda p,Q:p*Q,"flow_rate":lambda A,v:A*v,"continuity":lambda A1,v1,A2:A1*v1/A2,"bernoulli":lambda p,rho,v,g,h:p+rho*v*v/2+rho*g*h,"capacitance":lambda Q,V:Q/V,"inductive_reactance":lambda f,L:2*s.pi*f*L,"capacitive_reactance":lambda f,C:1/(2*s.pi*f*C),"impedance":lambda R,Xl,Xc:R+s.I*(Xl-Xc),"transformer_ratio":lambda V,N1,N2:V*N2/N1,"wave_speed":lambda f,L:f*L,"frequency":lambda T:1/T,"pid":lambda kp,ki,kd,error,integral,rate:kp*error+ki*integral+kd*rate,"frequency_response":lambda expr,var,w:expr.subs(var,s.I*w)}
        if name in engineering: advisory=True;return engineering[name](*a)
        if name=="rms":
            data=seq(a);return s.sqrt(s.Add(*(v*v for v in data))/len(data))
        raise ValueError("unimplemented mathematical operation")
    result=visit(tree.body)
    # An unevaluated Integral/Sum/Limit/ConditionSet is an honest symbolic
    # relation, not a completed numerical or symbolic evaluation.
    def unresolved(value):
        if isinstance(value, dict): return any(unresolved(v) for v in value.values())
        if isinstance(value, (list,tuple)): return any(unresolved(v) for v in value)
        return isinstance(value,s.Basic) and (value.has(s.Integral,s.Sum,s.Product,s.Limit,s.ConditionSet))
    incomplete = unresolved(result)
    wire=_math_wire(result,s)
    status="symbolic" if isinstance(result,s.Basic) and bool(result.free_symbols) else "computed"
    if isinstance(result,dict) and result.get("verified") is False:status="relation_only"
    if incomplete:status="unresolved_symbolic"
    numeric_approx=None
    if isinstance(result,s.Expr) and result.is_number and result.is_real is True and result.is_finite is True and not isinstance(result,s.Integer):
        try:
            candidate=float(result.evalf(17))
            if math.isfinite(candidate):numeric_approx=candidate
        except (TypeError,ValueError,OverflowError):pass
    # Bound even an aggregate result before returning over IPC.
    import json
    if len(json.dumps(wire,allow_nan=False))>65536:raise ValueError("serialized result budget")
    return {"ok":True,"value":wire,"exact":not approx,"advisory":advisory,"numeric_approx":numeric_approx,"result_status":status,
            "algorithm":"sympy/scipy/numpy" if approx else "sympy_exact",
            "backend_versions":{"sympy":s.__version__}}

def _math_worker_main() -> None:
    """Fixed local entry point; stdin is a mathematical AST grammar, not code."""
    import json,sys
    try:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (10,11))
            limit=2*1024**3
            resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
        except (ImportError,ValueError,OSError):
            pass  # Parent still enforces wall-clock and bounded IPC.
        raw=sys.stdin.read(8193)
        if len(raw)>8192:raise ValueError("worker input budget")
        request=json.loads(raw)
        if request.get("field") is True:
            response = _field_worker(request["expression"])
        else:
            response=_advanced_math_compute(request["expression"])
    except Exception as exc:
        response={"ok":False,"error":type(exc).__name__+": "+str(exc)[:400]}
    print(json.dumps(response,allow_nan=False,ensure_ascii=True))

def _run_advanced_math(expression: str, *, field: bool = False) -> Dict[str,Any]:
    import json,os,subprocess,sys
    if not _MATH_WORKER_SLOTS.acquire(blocking=False):return {"ok":False,"error":"local mathematical workers busy"}
    try:
        if field:
            _field_parse(expression)
        else:
            _math_tree(expression)
        # Fixed program/argument list, no shell, no user-specified paths.
        env=dict(os.environ)
        env.update({"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
        proc=subprocess.run([sys.executable,"-I","-B",os.path.abspath(__file__),_MATH_WORKER_FLAG],
                            input=json.dumps({"expression":expression, "field":field}),text=True,encoding="utf-8",
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=_MATH_TIMEOUT,
                            env=env,check=False)
        if proc.returncode!=0 or len(proc.stdout)>100000:return {"ok":False,"error":"local mathematical worker failed or exceeded resources"}
        out=json.loads(proc.stdout)
        if not isinstance(out,dict):raise ValueError("invalid worker result")
        return out
    except subprocess.TimeoutExpired:return {"ok":False,"error":"mathematical computation exceeded local time budget"}
    except Exception as exc:return {"ok":False,"error":str(exc)[:400]}
    finally:_MATH_WORKER_SLOTS.release()

def _quantum_math_result(tree: ast.Expression, expression: str, mg: Any) -> Optional[SolveResult]:
    """Read-only numerical quantum simulation via the existing QuantumSafe organ."""
    node=tree.body
    if not isinstance(node,ast.Call) or node.func.id not in _QUANTUM_MATH_OPS:return None
    try:
        if _SM_QSAFE is None:raise ValueError("QuantumSafe unavailable")
        def data(n):
            if isinstance(n,(ast.List,ast.Tuple)):return [data(i) for i in n.elts]
            if isinstance(n,ast.Constant) and type(n.value) in (int,float,complex):return n.value
            if isinstance(n,ast.Name) and n.id in ("i","I"):return 1j
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                v=data(n.operand)
                if type(v) not in (int,float,complex):raise ValueError("numeric amplitude required")
                return v if isinstance(n.op,ast.UAdd) else -v
            if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
                x,y=data(n.left),data(n.right)
                if type(x) not in (int,float,complex) or type(y) not in (int,float,complex):raise ValueError("numeric amplitude required")
                if isinstance(n.op,ast.Add):return x+y
                if isinstance(n.op,ast.Sub):return x-y
                if isinstance(n.op,ast.Mult):return x*y
                return x/y
            raise ValueError("quantum simulation accepts finite numeric literals and lists")
        fn={"qstate":_SM_QSAFE.quantum_statevector,"qft":_SM_QSAFE.quantum_fourier,
            "iqft":_SM_QSAFE.quantum_inverse_fourier,"qmeasure":_SM_QSAFE.quantum_measurement_probabilities,
            "qdensity":_SM_QSAFE.quantum_density_matrix,"qgrover":_SM_QSAFE.quantum_grover_simulation}[node.func.id]
        out=fn(*(data(x) for x in node.args))
        if not out.get("ok"):raise ValueError(out.get("error","quantum simulation failed"))
        return SolveResult(ok=True,kind="calc",value=out,text=f"{expression} = {out} (classical numerical simulation; no execution authority)",meaning=mg,
                           meta={"expression":expression,"exact":False,"algorithm":"QuantumSafe.classical_simulation","execution_authority":False,"network_used":False,"advisory":True})
    except (ValueError,TypeError,OverflowError,ZeroDivisionError,RuntimeError,AttributeError) as exc:
        return SolveResult(ok=False,kind="calc",text="Quantum computation not established: "+str(exc)[:300],meaning=mg,
                           meta={"expression":expression,"execution_authority":False})

def _verified_math_result(expression: str) -> SolveResult:
    """Canonical math dispatch; unsupported computations cannot truth-lock."""
    mg=MeaningGraph(meta={"intent":"calc","expression":expression})
    mg.add("evaluates",[Term("expression","concept",expression)])
    # Fast path for exact bounded integer +,-,*,//,% and nonnegative integer powers.
    # Everything else uses the local exact/symbolic backend to avoid float corruption.
    try:
        tree=_math_tree(expression)
        quantum=_quantum_math_result(tree,expression,mg)
        if quantum is not None:return quantum
        if all(isinstance(n,(ast.Expression,ast.Constant,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.Mod,ast.Pow,ast.UAdd,ast.USub)) for n in ast.walk(tree)) and all(type(n.value)==int for n in ast.walk(tree) if isinstance(n,ast.Constant)):
            value=_eval_numeric_ast(expression)
            if type(value)==int:
                return SolveResult(ok=True,kind="calc",value=value if abs(value)<=2**53-1 else str(value),text=f"{expression} = {value}",meaning=mg,meta={"expression":expression,"exact":True,"algorithm":"bounded_integer_ast","execution_authority":False,"network_used":False})
    except (ValueError,OverflowError,ZeroDivisionError,TypeError,SyntaxError):
        pass
    out=_run_advanced_math(expression)
    if not out.get("ok") and "No module named 'sympy'" in str(out.get("error")):
        # Retain legacy local scalar capability on minimal hosts without SymPy.
        # Never downgrade a symbolic operation into an unrelated scalar result.
        try:
            value=_eval_numeric_ast(expression)
            return SolveResult(ok=True,kind="calc",value=value,text=f"{expression} = {value} (bounded numeric approximation)",meaning=mg,meta={"expression":expression,"exact":False,"algorithm":"bounded_numeric_ast","execution_authority":False,"network_used":False})
        except Exception:pass
    if not out.get("ok"):
        return SolveResult(ok=False,kind="calc",text="Mathematical computation not established: "+str(out.get("error","unknown"))[:500],meaning=mg,meta={"expression":expression,"execution_authority":False})
    v=out["value"]
    text=f"{expression} = {v}"
    if expression.startswith("solve(") and isinstance(v,list) and v and all(isinstance(row,dict) and row for row in v):
        text=" or ".join(", ".join(f"{key} = {value}" for key,value in row.items()) for row in v)
    elif expression.startswith("eigenvalues(") and isinstance(v,dict):
        text="Eigenvalues (multiplicity): "+", ".join(f"{key} ({count})" for key,count in v.items())
    elif expression.startswith("entropy("):
        text=f"{expression} = {v} bits"
    elif expression.startswith("kinetic_energy("):
        text=f"{expression} = {v} J (mass in kg, velocity in m/s)"
    elif expression.startswith("hydraulic_power("):
        text=f"{expression} = {v} W (pressure in Pa, flow in m³/s)"
    if out.get("numeric_approx") is not None and isinstance(v,str):text+=f" ≈ {out['numeric_approx']:.15g}"
    if not out.get("exact"):text+=" (numerical approximation)"
    if out.get("advisory"):text+=" (advisory calculation; no execution authority)"
    if out.get("result_status")=="unresolved_symbolic":text+=" (symbolic representation; closed-form evaluation not established)"
    return SolveResult(ok=True,kind="calc",value=v,text=text,meaning=mg,
                       meta={"expression":expression,"exact":out.get("exact",False),"algorithm":out.get("algorithm"),"backend_versions":out.get("backend_versions",{}),"numeric_approx":out.get("numeric_approx"),"result_status":out.get("result_status","computed"),"execution_authority":False,"network_used":False,"advisory":out.get("advisory",False)})


# =============================================================================
# NUMERIC REPRESENTATION INTERPRETER (BINARY / HEX / OCTAL / SIGNED INTEGERS)
# =============================================================================
# This is deterministic math, not a canned answer pool. SML may route numeric
# representation missions here; LogicCalc owns the parse/interpret/convert work.

_NUMERIC_MAX_BITS = 256


def _strip_numeric_separators(token: str) -> str:
    return re.sub(r"[_\s]", "", str(token or "").strip())


def _numeric_bit_width_from_token(digits: str, base: int, value: int, explicit_width: Optional[int]) -> int:
    if explicit_width is not None:
        return int(explicit_width)
    cleaned = _strip_numeric_separators(digits).lstrip("+-")
    if base == 2:
        return max(1, len(cleaned))
    if base == 8:
        return max(1, len(cleaned) * 3)
    if base == 16:
        return max(1, len(cleaned) * 4)
    return max(1, int(value).bit_length())


def _format_twos_complement(value: int, width: int) -> str:
    mask = (1 << width) - 1
    return format(value & mask, f"0{width}b")


def _numeric_signed_value(unsigned_value: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    modulus = 1 << width
    return int(unsigned_value - modulus) if unsigned_value & sign_bit else int(unsigned_value)


def _extract_numeric_width(text: str) -> Optional[int]:
    t = str(text or "").lower()
    patterns = (
        r"\b(?:signed|unsigned)?\s*(\d{1,3})\s*[- ]?bit\b",
        r"\b(?:int|uint)(8|16|32|64|128|256)\b",
        r"\bwidth\s*[:=]?\s*(\d{1,3})\b",
    )
    for pattern in patterns:
        m = re.search(pattern, t)
        if not m:
            continue
        try:
            width = int(m.group(1))
            if 1 <= width <= _NUMERIC_MAX_BITS:
                return width
        except Exception:
            continue
    return None


def _numeric_base_hint(text: str) -> Optional[int]:
    t = str(text or "").lower()
    if re.search(r"\b(binary|bin|base\s*2|radix\s*2)\b", t):
        return 2
    if re.search(r"\b(octal|oct|base\s*8|radix\s*8)\b", t):
        return 8
    if re.search(r"\b(hex|hexadecimal|base\s*16|radix\s*16)\b", t):
        return 16
    if re.search(r"\b(decimal|base\s*10|radix\s*10)\b", t):
        return 10
    return None


def _looks_like_numeric_representation_text(text: str) -> bool:
    t = str(text or "")
    tl = t.lower()
    if re.search(r"\b0[bB][01_]+\b|\b0[xX][0-9A-Fa-f_]+\b|\b0[oO][0-7_]+\b", t):
        return True
    if re.search(r"\b(binary|bin|hex|hexadecimal|octal|oct|radix|base\s*(?:2|8|10|16)|two'?s complement|signed|unsigned|int(?:8|16|32|64|128|256)|uint(?:8|16|32|64|128|256))\b", tl):
        return bool(re.search(r"[0-9]", tl))
    if re.search(r"\b(?:format of a number|as a number|as number|in decimal|to decimal|convert)\b", tl):
        return bool(re.search(r"\b[01][01_]{3,}\b", tl))
    return False


def _numeric_candidate_from_text(text: str) -> Optional[Dict[str, Any]]:
    raw = str(text or "")
    t = raw.lower()
    explicit_base = _numeric_base_hint(raw)

    # Explicit prefixes are highest-confidence and are never ambiguous.
    m = re.search(r"(?<![A-Za-z0-9_])([+-]?0[bB][01_]+)(?![A-Za-z0-9_])", raw)
    if m:
        return {"token": m.group(1), "digits": m.group(1).replace("+", "").replace("-", "")[2:], "base": 2, "base_source": "prefix_0b", "signed_literal": m.group(1).startswith("-")}
    m = re.search(r"(?<![A-Za-z0-9_])([+-]?0[xX][0-9A-Fa-f_]+)(?![A-Za-z0-9_])", raw)
    if m:
        return {"token": m.group(1), "digits": m.group(1).replace("+", "").replace("-", "")[2:], "base": 16, "base_source": "prefix_0x", "signed_literal": m.group(1).startswith("-")}
    m = re.search(r"(?<![A-Za-z0-9_])([+-]?0[oO][0-7_]+)(?![A-Za-z0-9_])", raw)
    if m:
        return {"token": m.group(1), "digits": m.group(1).replace("+", "").replace("-", "")[2:], "base": 8, "base_source": "prefix_0o", "signed_literal": m.group(1).startswith("-")}

    # B10: requests like "what is 011000111001 in decimal, hexadecimal, and octal"
    # name desired output representations, not the input radix. A bare 0/1-only
    # dense token should therefore be interpreted as binary unless the user
    # explicitly says the input itself is octal/decimal/hex.
    tokens = re.findall(r"(?<![A-Za-z0-9_])([+-]?[0-9A-Fa-f][0-9A-Fa-f_]*)(?![A-Za-z0-9_])", raw)
    output_multi_format = bool(
        re.search(r"\b(in|to|as)\s+decimal\b", t)
        and re.search(r"\b(hex|hexadecimal)\b", t)
        and re.search(r"\boctal\b", t)
    )
    explicit_input_base = bool(re.search(r"\b(as|from|input|interpreting|interpret|treat)\s+(?:a\s+)?(binary|bin|octal|oct|hex|hexadecimal|decimal|base\s*(?:2|8|10|16)|radix\s*(?:2|8|10|16))\b", t))
    if output_multi_format and not explicit_input_base:
        binary_candidates = []
        for tok in tokens:
            body = _strip_numeric_separators(tok).lstrip("+-")
            if re.match(r"^[01]{4,}$", body):
                binary_candidates.append((tok, body))
        if binary_candidates:
            binary_candidates.sort(key=lambda item: (0 if item[1].startswith("0") else 1, -len(item[1])))
            tok, body = binary_candidates[0]
            return {"token": tok, "digits": body, "base": 2, "base_source": "inferred_binary_from_01_digits_and_output_format_request", "signed_literal": tok.startswith("-"), "ambiguous_without_context": True}

    # Explicit base words allow a bare candidate token only when the base is
    # being asserted as the input interpretation rather than merely listed as an
    # output representation.
    if explicit_base is not None and not (output_multi_format and not explicit_input_base):
        for tok in tokens:
            body = _strip_numeric_separators(tok).lstrip("+-")
            if not body:
                continue
            allowed = {2: r"^[01]+$", 8: r"^[0-7]+$", 10: r"^[0-9]+$", 16: r"^[0-9A-Fa-f]+$"}[explicit_base]
            if re.match(allowed, body):
                return {"token": tok, "digits": body, "base": explicit_base, "base_source": "explicit_base_word", "signed_literal": tok.startswith("-")}
        return {"error": "invalid_digits_for_declared_base", "base": explicit_base, "token": tokens[0] if tokens else ""}

    # Suffix forms: 1010b, 77o, FFh. Require suffix to avoid word collisions.
    m = re.search(r"(?<![A-Za-z0-9_])([01][01_]*)[bB](?![A-Za-z0-9_])", raw)
    if m and len(_strip_numeric_separators(m.group(1))) >= 2:
        return {"token": m.group(0), "digits": m.group(1), "base": 2, "base_source": "suffix_b", "signed_literal": False}
    m = re.search(r"(?<![A-Za-z0-9_])([0-7][0-7_]*)[oO](?![A-Za-z0-9_])", raw)
    if m:
        return {"token": m.group(0), "digits": m.group(1), "base": 8, "base_source": "suffix_o", "signed_literal": False}
    m = re.search(r"(?<![A-Za-z0-9_])([0-9A-Fa-f][0-9A-Fa-f_]*)[hH](?![A-Za-z0-9_])", raw)
    if m:
        return {"token": m.group(0), "digits": m.group(1), "base": 16, "base_source": "suffix_h", "signed_literal": False}

    # Inferred binary: an unprefixed 0/1-only token with enough digits and a
    # numeric-format context. This fixes questions like: "what is 011000111001
    # in the format of a number" without hardcoding the answer.
    if re.search(r"\b(format of a number|as a number|as number|in decimal|to decimal|convert|binary-looking|bit pattern)\b", t):
        candidates = re.findall(r"(?<![A-Za-z0-9_])([01][01_]{3,})(?![A-Za-z0-9_])", raw)
        if candidates:
            # Prefer leading-zero binary-looking values because they are commonly
            # representation strings rather than decimal quantities.
            candidates.sort(key=lambda x: (0 if _strip_numeric_separators(x).startswith("0") else 1, -len(_strip_numeric_separators(x))))
            return {"token": candidates[0], "digits": candidates[0], "base": 2, "base_source": "inferred_binary_from_01_digits_and_numeric_context", "signed_literal": False, "ambiguous_without_context": True}
    return None


def interpret_numeric_representation(query: str) -> SolveResult:
    """Interpret binary/hex/octal/decimal integer representations up to 256 bits.

    This is a deterministic LogicCalc source path. It never calls LLMs, web,
    files, shell, devices, drivers, or governance authority. It converts and
    explains numeric representation only.
    """
    q = _norm_space(query)
    mg = MeaningGraph(meta={"intent": "numeric_representation", "max_bits": _NUMERIC_MAX_BITS})
    if not _looks_like_numeric_representation_text(q):
        mg.add("numeric_representation_not_detected", [Term("raw", "concept", q)])
        return SolveResult(ok=False, kind="numeric_format", text="No numeric representation pattern was detected.", meaning=mg, meta={"detected": False})

    width = _extract_numeric_width(q)
    signed_requested = bool(re.search(r"\b(signed|two'?s complement|twos complement|int(?:8|16|32|64|128|256)?)\b", q.lower())) and not bool(re.search(r"\bunsigned\b", q.lower()))
    unsigned_requested = bool(re.search(r"\b(unsigned|uint(?:8|16|32|64|128|256)?)\b", q.lower()))
    cand = _numeric_candidate_from_text(q)
    if not cand:
        mg.add("numeric_representation_missing_token", [Term("raw", "concept", q)])
        return SolveResult(ok=False, kind="numeric_format", text="I detected a numeric-format request, but no valid integer token was found.", meaning=mg, meta={"detected": True, "error": "missing_numeric_token"})
    if cand.get("error"):
        mg.add("numeric_representation_invalid_digits", [Term("raw", "concept", q)], base=cand.get("base"), token=cand.get("token"))
        return SolveResult(ok=False, kind="numeric_format", text=f"The token {cand.get('token')!r} is invalid for base {cand.get('base')}.", meaning=mg, meta={"detected": True, "error": cand.get("error"), "base": cand.get("base"), "token": cand.get("token")})

    token = str(cand.get("token") or "")
    digits = _strip_numeric_separators(str(cand.get("digits") or ""))
    base = int(cand.get("base") or 10)
    negative_literal = bool(cand.get("signed_literal"))
    try:
        magnitude = int(digits, base)
    except Exception as exc:
        return SolveResult(ok=False, kind="numeric_format", text=f"Numeric parse failed: {exc}", meaning=mg, meta={"detected": True, "error": str(exc), "token": token, "base": base})
    unsigned_value = -magnitude if negative_literal and base == 10 else magnitude

    inferred_width = _numeric_bit_width_from_token(digits, base, abs(unsigned_value), width)
    if inferred_width < 1 or inferred_width > _NUMERIC_MAX_BITS:
        return SolveResult(ok=False, kind="numeric_format", text=f"Bit width {inferred_width} is outside the supported 1–{_NUMERIC_MAX_BITS} bit range.", meaning=mg, meta={"error": "bit_width_out_of_range", "bit_width": inferred_width, "max_bits": _NUMERIC_MAX_BITS})
    if abs(unsigned_value).bit_length() > _NUMERIC_MAX_BITS:
        return SolveResult(ok=False, kind="numeric_format", text=f"The value exceeds the supported {_NUMERIC_MAX_BITS}-bit interpretation limit.", meaning=mg, meta={"error": "value_exceeds_256_bits", "bit_length": abs(unsigned_value).bit_length()})
    if width is not None and unsigned_value >= 0 and unsigned_value >= (1 << inferred_width):
        return SolveResult(ok=False, kind="numeric_format", text=f"The value {unsigned_value} does not fit in {inferred_width} bits.", meaning=mg, meta={"error": "value_does_not_fit_width", "value": unsigned_value, "bit_width": inferred_width})

    mask = (1 << inferred_width) - 1
    unsigned_masked = unsigned_value & mask if unsigned_value < 0 else unsigned_value
    if unsigned_masked.bit_length() > inferred_width:
        return SolveResult(ok=False, kind="numeric_format", text=f"The value {unsigned_masked} does not fit in {inferred_width} bits.", meaning=mg, meta={"error": "value_does_not_fit_width", "value": unsigned_masked, "bit_width": inferred_width})

    signed_value = _numeric_signed_value(unsigned_masked, inferred_width) if (signed_requested or (width is not None and not unsigned_requested)) else None
    binary_digits = format(unsigned_masked, f"0{inferred_width}b") if inferred_width <= _NUMERIC_MAX_BITS else format(unsigned_masked, "b")
    hex_digits = format(unsigned_masked, "X")
    oct_digits = format(unsigned_masked, "o")
    base_name = {2: "binary", 8: "octal", 10: "decimal", 16: "hexadecimal"}.get(base, f"base-{base}")

    result = {
        "input": token,
        "digits": digits,
        "interpreted_base": base,
        "interpreted_base_name": base_name,
        "base_source": cand.get("base_source"),
        "decimal_unsigned": unsigned_masked,
        "decimal_signed": signed_value,
        "bit_width": inferred_width,
        "binary": "0b" + binary_digits,
        "hex": "0x" + hex_digits,
        "octal": "0o" + oct_digits,
        "signed_requested": bool(signed_requested),
        "unsigned_requested": bool(unsigned_requested),
        "two_complement": _format_twos_complement(unsigned_masked, inferred_width),
        "ambiguous_without_context": bool(cand.get("ambiguous_without_context", False)),
        "max_supported_bits": _NUMERIC_MAX_BITS,
    }
    mg.add("numeric_representation", [Term("input", "number", token), Term("base", "number", base), Term("decimal_unsigned", "number", unsigned_masked)], bit_width=inferred_width, base_source=cand.get("base_source"))
    if signed_value is not None:
        mg.add("signed_interpretation", [Term("signed_value", "number", signed_value)], bit_width=inferred_width, method="twos_complement")
        text = f"Interpreting {token} as signed {inferred_width}-bit {base_name} gives {signed_value}. Unsigned value: {unsigned_masked}."
    else:
        text = f"Interpreting {token} as {base_name} gives decimal {unsigned_masked}. Hex: 0x{hex_digits}. Octal: 0o{oct_digits}."
        if bool(cand.get("ambiguous_without_context")):
            text += " Base was inferred as binary from the 0/1-only numeric-format pattern."
    return SolveResult(ok=True, kind="numeric_format", value=result, text=text, meaning=mg, meta={"deterministic": True, "max_bits": _NUMERIC_MAX_BITS, "source": "logiccalc_numeric_representation_interpreter", "network_used": False, "execution_authority": False})

class ReasoningEngine:
    """
    The executive layer:
    - Detect intent (calc vs conversion vs formula solve vs translation)
    - Build meaning graph
    - Run deterministic solve
    - Generate rational language output
    """
    def __init__(self, units: UnitRegistry, formulas: FormulaLibrary) -> None:
        self.units = units
        self.formulas = formulas

    # -------------------------------
    # Intent detection (enterprise routing)
    # -------------------------------

    def route(self, query: str) -> SolveResult:
        q=_norm_space(query)
        ql=_lower(q)
        if not q or len(q)>_MATH_MAX_TEXT:
            return SolveResult(ok=False,kind="calc",text="Input missing or exceeds bounded computation size.")
        if _FIELD_PREFIX.match(q):
            return _field_answer(q)
        # Legacy named physical formula and numeric formats remain owned here.
        # The exact grammar is tried first so comma arguments cannot become vectors.
        if self._looks_like_translation(ql):return self.translate(q)
        explicit_numeric=bool(re.search(r"\b(?:binary|hexadecimal|octal|radix|signed|unsigned|two'?s complement|format of a number|as a number|to decimal|int(?:8|16|32|64|128|256)|uint(?:8|16|32|64|128|256))\b",ql))
        if (explicit_numeric or re.fullmatch(r"0(?:x[0-9a-f]+|b[01]+|o[0-7]+)",ql)) and self._looks_like_numeric_format(ql):return self.numeric_format(q)
        # Explicit equation inputs for registered engineering formulas should
        # retain legacy formula-specific solvers when actual assignments exist.
        if self._looks_like_calculus(ql) and re.search(r"\b[xyz]\s*=",q):return self.calculus(q)
        expression=math_expression(q)
        if expression is not None:
            return _verified_math_result(expression)
        profile=math_request_profile(q)
        if profile.get("claimed"):
            if profile.get("status")=="legacy_conversion":return self.convert(q.rstrip("."))
            if profile.get("status")=="legacy_calculus":return self.calculus(q)
            if profile.get("status")=="legacy_numeric":return self.numeric_format(q)
            if profile.get("status")=="needs_equation":
                return SolveResult(ok=False,kind="calc",text=f"An equation is required to determine {profile.get('variable','the variable')}.",meta={"math_status":"needs_equation","execution_authority":False})
            if profile.get("status")=="engine_status":
                import importlib.util
                availability={name:importlib.util.find_spec(name) is not None for name in ("sympy","numpy","scipy")}
                probe=_run_advanced_math("sqrt(4)")
                worker="PASS" if probe.get("ok") is True and probe.get("value")==2 else "FAIL"
                return SolveResult(ok=True,kind="calc",value={"release":MATH_RELEASE_ID,"dependencies":availability,"symbolic_worker_probe":worker},
                                   text=f"Math engine {MATH_RELEASE_ID}; local dependency discovery: {availability}; symbolic worker sqrt(4): {worker}.",meta={"math_status":"engine_status","execution_authority":False})
            return SolveResult(ok=False,kind="calc",text="Mathematical computation not established: invalid or incomplete mathematical expression.",meta={"math_status":"invalid_expression","execution_authority":False})
        if self._looks_like_numeric_format(ql):return self.numeric_format(q)
        if self._looks_like_chemistry(ql):return self.chemistry(q)
        if self._looks_like_nuclear(ql):return self.nuclear(q)
        if self._looks_like_constants(ql):return self.constants(q)
        if self._looks_like_conversion(ql):return self.convert(q)
        if self._looks_like_calculus(ql):return self.calculus(q)
        if self._looks_like_tensor_math(ql):return self.tensor_math(q)
        if self._looks_like_vector_math(ql):return self.vector_math(q)
        if self._looks_like_formula_solve(ql):return self.solve_formula(q)
        if self._looks_like_math(ql):
            return SolveResult(ok=False,kind="calc",text="Mathematical computation not established: unsupported or incomplete notation.")
        return self.explain(q)

    def _looks_like_translation(self, ql: str) -> bool:
        return (
            "translate" in ql
            or re.search(r"\b(en|english)\s*(to|->)\s*(es|spanish)\b", ql) is not None
            or re.search(r"\b(es|spanish)\s*(to|->)\s*(en|english)\b", ql) is not None
        )

    def _looks_like_chemistry(self, ql: str) -> bool:
        keywords = ["ph", "acid", "base", "molar", "mole", "element", "atomic weight", "atomic mass", "ideal gas", "pv=nrt", "gas law", "what atom is", "what element is", "atomic symbol", "compound", "molecule", "formula"]
        if any(re.search(r"(?<![\w])"+re.escape(k)+r"(?![\w])",ql) for k in keywords if k not in {"base","formula"}):
            return True
        if re.search(r"\b(mix|combine|combining|formed|get)\b", ql) and re.search(r"\b\d+\s*[a-z]{1,2}\s*(?:atoms?|elements?)?\b", ql):
            return True
        return False

    def _looks_like_nuclear(self, ql: str) -> bool:
        keywords = ["nuclear", "decay", "half-life", "halflife", "lambda", "e=mc", "emc2", "mass energy", "radioactive"]
        return any(k in ql for k in keywords)

    def _looks_like_constants(self, ql: str) -> bool:
        keywords = ["speed of light", "planck", "boltzmann", "avogadro", "gas constant", "gravitational constant", "elementary charge", "standard atmosphere"]
        return any(k in ql for k in keywords)


    def _looks_like_conversion(self, ql: str) -> bool:
        return ("convert" in ql) or (re.search(r"\bto\b", ql) and re.search(r"\d", ql))

    def _looks_like_formula_solve(self, ql: str) -> bool:
        # “use Newton” / “Ohm” / explicit equation / named domain
        keywords = [
            "newton", "ohm", "thermo", "reynolds", "kinetic energy", "first law",
            "formula", "solve for", "electrical power", "mechanical power", "power",
            "potential energy", "gravitational potential", "gravity force", "friction",
            "incline", "drag force", "efficiency", "waste", "motor energy", "electrical energy"
        ]
        if any(k in ql for k in keywords):
            return True
        if re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^=]+", ql):
            return True
        return False

    def _looks_like_math(self, ql: str) -> bool:
        return bool(re.search(r"[\d\+\-\*/\^\(\)]", ql))

    def _looks_like_numeric_format(self, ql: str) -> bool:
        return _looks_like_numeric_representation_text(ql)

    def numeric_format(self, query: str) -> SolveResult:
        return interpret_numeric_representation(query)


    def _looks_like_vector_math(self, ql: str) -> bool:
        return bool(re.search(r"\b(?:vector|vec3|vector3|vector3d|dot|cross|magnitude|norm|normalize|projection|project|directional|torque|moment)\b|r×f|\brxf\b",ql))

    def _looks_like_tensor_math(self, ql: str) -> bool:
        return bool(re.search(r"\b(?:tensor|matrix|3x3|trace|det|determinant|transpose|stress|strain)\b",ql) or "[[" in ql)



    def _looks_like_calculus(self, ql: str) -> bool:
        return bool(re.search(r"\b(?:grad|gradient|div|divergence|curl|jacobian|hessian|partial|nabla|tensordiv|tensor_div)\b|d/d[xyz]|∇",ql))
    # -------------------------------
    # VECTOR MATH (Vec3 + directional force + torque)
    # -------------------------------

    def vector_math(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "vector"})
        q = _norm_space(query)
        ql = _lower(q)

        def _unit_after_literal(text: str, lit_span: Tuple[int,int]) -> str:
            # look right after the literal for a unit token, e.g. "(1,2,3) N"
            tail = text[lit_span[1]:]
            m = re.match(r"\s*([A-Za-zΩ°][A-Za-z0-9Ω°/\*\^\-]*)", tail)
            return (m.group(1) if m else "").strip()

        # Extract the first two vector literals, if present
        vec_matches = list(re.finditer(r"[\(\[\<]\s*[\-0-9\.eE\+]+\s*[, ]\s*[\-0-9\.eE\+]+\s*[, ]\s*[\-0-9\.eE\+]+\s*[\)\]\>]", q))
        v1 = v2 = None
        u1 = u2 = ""
        if len(vec_matches) >= 1:
            t = _parse_vec3_literal(vec_matches[0].group(0))
            if t:
                u1 = _unit_after_literal(q, vec_matches[0].span())
                v1 = t
        if len(vec_matches) >= 2:
            t = _parse_vec3_literal(vec_matches[1].group(0))
            if t:
                u2 = _unit_after_literal(q, vec_matches[1].span())
                v2 = t

        # Helper: build Vec3 with unit -> SI and dim from registry (if known)
        def _vec_from(vals: Tuple[float,float,float], unit: str) -> Vec3:
            unit = (unit or "").strip()
            if unit:
                uu = self.units.get(unit)
                if uu:
                    return Vec3(vals[0]*uu.factor_to_si, vals[1]*uu.factor_to_si, vals[2]*uu.factor_to_si, uu.dim)
            # default SI / dimensionless
            return Vec3(vals[0], vals[1], vals[2], Dimension())

        try:
            # OPERATIONS -------------------------------------------------------
            if "torque" in ql or "moment" in ql or "r×f" in ql or "rxf" in ql:
                # torque τ = r × F
                # Expect: r=(.. ) m, F=(.. ) N  (order flexible)
                # Use first vector as r, second as F by default.
                if not (v1 and v2):
                    mg.add("vector_request", [Term("raw", "concept", q)], op="torque")
                    return SolveResult(ok=False, kind="vector", text="Vector torque requires two vectors: r=(x,y,z) and F=(x,y,z).", meaning=mg)

                r_vec = _vec_from(v1, u1 or "m")
                f_vec = _vec_from(v2, u2 or "N")
                mg.add("uses_operation", [Term("torque", "concept")])
                tau = r_vec.cross(f_vec)
                unit_hint = _dim_to_unit_hint(tau.dim) or "N*m"
                mg.add("derives", [Term("tau", "concept", tau.as_tuple())], unit=unit_hint)
                return SolveResult(ok=True, kind="vector", value={"tau": tau.as_tuple(), "unit": unit_hint},
                                   text=f"Torque τ = r × F = {tau.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": tau.dim.as_tuple()})

            if "cross" in ql:
                if not (v1 and v2):
                    mg.add("vector_request", [Term("raw", "concept", q)], op="cross")
                    return SolveResult(ok=False, kind="vector", text="Cross product requires two vectors.", meaning=mg)
                a = _vec_from(v1, u1)
                b = _vec_from(v2, u2 or u1)
                mg.add("uses_operation", [Term("cross", "concept")])
                c = a.cross(b)
                unit_hint = _dim_to_unit_hint(c.dim)
                return SolveResult(ok=True, kind="vector",
                                   value={"cross": c.as_tuple(), "unit": unit_hint},
                                   text=f"a × b = {c.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": c.dim.as_tuple()})

            if "dot" in ql:
                if not (v1 and v2):
                    mg.add("vector_request", [Term("raw", "concept", q)], op="dot")
                    return SolveResult(ok=False, kind="vector", text="Dot product requires two vectors.", meaning=mg)
                a = _vec_from(v1, u1)
                b = _vec_from(v2, u2 or u1)
                mg.add("uses_operation", [Term("dot", "concept")])
                d, dim = a.dot(b)
                unit_hint = _dim_to_unit_hint(dim)
                return SolveResult(ok=True, kind="vector",
                                   value={"dot": d, "unit": unit_hint},
                                   text=f"a · b = {d} {unit_hint}".rstrip(),
                                   meaning=mg,
                                   meta={"dim": dim.as_tuple()})

            if "magnitude" in ql or "norm" in ql:
                if not v1:
                    mg.add("vector_request", [Term("raw", "concept", q)], op="magnitude")
                    return SolveResult(ok=False, kind="vector", text="Magnitude requires one vector literal like (x,y,z).", meaning=mg)
                a = _vec_from(v1, u1)
                mg.add("uses_operation", [Term("magnitude", "concept")])
                mag = a.magnitude()
                unit_hint = _dim_to_unit_hint(a.dim)
                return SolveResult(ok=True, kind="vector",
                                   value={"magnitude": mag, "unit": unit_hint},
                                   text=f"|v| = {mag} {unit_hint}".rstrip(),
                                   meaning=mg,
                                   meta={"dim": a.dim.as_tuple()})

            if "normalize" in ql or "unit vector" in ql or "direction" in ql:
                if not v1:
                    mg.add("vector_request", [Term("raw", "concept", q)], op="normalize")
                    return SolveResult(ok=False, kind="vector", text="Normalize requires one vector literal like (x,y,z).", meaning=mg)
                a = _vec_from(v1, u1)
                mg.add("uses_operation", [Term("normalize", "concept")])
                ah = a.direction()
                return SolveResult(ok=True, kind="vector",
                                   value={"unit_vector": ah.as_tuple()},
                                   text=f"v̂ = {ah.format()} (dimensionless)",
                                   meaning=mg,
                                   meta={"dim": ah.dim.as_tuple()})

            if "directional" in ql and ("force" in ql or "f=" in ql):
                # Build force vector from magnitude + direction: F = |F| * d̂
                # Example: "force 10 N direction (1,1,0)"
                m_mag = re.search(r"(?:force|f)\s*(?:=)?\s*(\-?\d+(?:\.\d+)?)\s*([A-Za-zΩ°][A-Za-z0-9Ω°/\*\^\-]*)?", ql)
                if not m_mag or not v1:
                    mg.add("vector_request", [Term("raw", "concept", q)], op="directional_force")
                    return SolveResult(ok=False, kind="vector", text="Directional force requires a magnitude + direction vector. Example: 'force 10 N direction (1,1,0)'.", meaning=mg)
                mag = float(m_mag.group(1))
                unit = (m_mag.group(2) or "N").strip()
                uu = self.units.get(unit) or self.units.get("N")
                if not uu:
                    raise ValueError("Unknown force unit.")
                d = _vec_from(v1, "")  # direction should be dimensionless
                dh = Vec3(d.x, d.y, d.z, Dimension()).direction()
                F = Vec3(dh.x, dh.y, dh.z, Dimension()) * (mag * uu.factor_to_si)
                F = Vec3(F.x, F.y, F.z, uu.dim)
                unit_hint = _dim_to_unit_hint(F.dim) or (uu.symbol or uu.name)
                return SolveResult(ok=True, kind="vector",
                                   value={"F": F.as_tuple(), "unit": unit_hint},
                                   text=f"F = |F|·d̂ = {F.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": F.dim.as_tuple()})

            # Default: treat as a vector literal echo with unit/dim normalization
            if v1 and re.match(r"^\s*(?:vector|vec3|vector3d?|normalize)\s*[(:\[]",ql):
                a = _vec_from(v1, u1)
                unit_hint = _dim_to_unit_hint(a.dim) or u1
                mg.add("vector", [Term("v", "concept", a.as_tuple())], unit=unit_hint)
                return SolveResult(ok=True, kind="vector",
                                   value={"v": a.as_tuple(), "unit": unit_hint},
                                   text=f"Vector3D normalized: {a.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": a.dim.as_tuple()})

            mg.add("vector_request", [Term("raw", "concept", q)])
            return SolveResult(ok=False, kind="vector", text="Vector engine ready. Provide an operation (dot, cross, magnitude, normalize, torque) and vector literals like (x,y,z).", meaning=mg)

        except Exception as e:
            return SolveResult(ok=False, kind="vector", text=f"Vector failure: {e}", meaning=mg)


    # -------------------------------
    # TENSOR MATH (3x3, stress/strain primitives)
    # -------------------------------

    def tensor_math(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "tensor"})
        q = _norm_space(query)
        ql = _lower(q)

        # Parse tensor literal
        tvals = _parse_tensor33_literal(q)
        if not tvals:
            mg.add("tensor_request", [Term("raw", "concept", q)])
            return SolveResult(ok=False, kind="tensor", text="Tensor engine expects a 3x3 literal like [[a,b,c],[d,e,f],[g,h,i]].", meaning=mg)

        # Optional unit token at end: "... ]] Pa"
        unit = ""
        m_u = re.search(r"\]\s*([A-Za-zΩ°][A-Za-z0-9Ω°/\*\^\-]*)\s*$", q)
        if m_u:
            unit = (m_u.group(1) or "").strip()

        # Build tensor with unit -> SI and dim
        uu = self.units.get(unit) if unit else None
        if uu:
            t = Tensor33(
                tvals[0]*uu.factor_to_si, tvals[1]*uu.factor_to_si, tvals[2]*uu.factor_to_si,
                tvals[3]*uu.factor_to_si, tvals[4]*uu.factor_to_si, tvals[5]*uu.factor_to_si,
                tvals[6]*uu.factor_to_si, tvals[7]*uu.factor_to_si, tvals[8]*uu.factor_to_si,
                uu.dim
            )
        else:
            t = Tensor33(*tvals, dim=Dimension())

        try:
            if "trace" in ql:
                tr = t.trace()
                unit_hint = _dim_to_unit_hint(t.dim) or unit
                return SolveResult(ok=True, kind="tensor",
                                   value={"trace": tr, "unit": unit_hint},
                                   text=f"tr(T) = {tr} {unit_hint}".rstrip(),
                                   meaning=mg,
                                   meta={"dim": t.dim.as_tuple()})

            if "det" in ql:
                detv = t.det()
                unit_hint = _dim_to_unit_hint(t.dim) or unit
                # determinant is cubic in units (dim^3) if dim not dimensionless; we report hint only
                return SolveResult(ok=True, kind="tensor",
                                   value={"det": detv, "unit_hint": unit_hint},
                                   text=f"det(T) = {detv} (unit-hint: {unit_hint}^3)".rstrip(),
                                   meaning=mg,
                                   meta={"dim": t.dim.as_tuple()})

            if "transpose" in ql:
                tt = t.transpose()
                unit_hint = _dim_to_unit_hint(tt.dim) or unit
                return SolveResult(ok=True, kind="tensor",
                                   value={"transpose": tt.rows(), "unit": unit_hint},
                                   text=f"Tᵀ = {tt.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": tt.dim.as_tuple()})

            if "mul" in ql or "apply" in ql or "·v" in ql or "tv" in ql:
                tail=q[q.rfind("]]")+2:] if "]]" in q else q
                v = _parse_vec3_literal(tail)
                if not v:
                    mg.add("tensor_request", [Term("raw", "concept", q)], op="mul_vec")
                    return SolveResult(ok=False, kind="tensor", text="Tensor·vector requires a vector literal (x,y,z) in the query.", meaning=mg)
                vv = Vec3(v[0], v[1], v[2], Dimension())
                outv = t.mul_vec(vv)
                unit_hint = _dim_to_unit_hint(outv.dim) or unit
                return SolveResult(ok=True, kind="tensor",
                                   value={"T_mul_v": outv.as_tuple(), "unit": unit_hint},
                                   text=f"T·v = {outv.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": outv.dim.as_tuple()})

            # Default: only explicit tensor normalization may echo a matrix.
            if not re.match(r"^\s*(?:tensor|matrix)\s*[(:\[]",ql):
                return SolveResult(ok=False,kind="tensor",text="Unsupported or incomplete tensor operation.",meaning=mg)
            unit_hint = _dim_to_unit_hint(t.dim) or unit
            return SolveResult(ok=True, kind="tensor",
                               value={"T": t.rows(), "unit": unit_hint},
                               text=f"Tensor33 normalized: {t.format(unit_hint)}",
                               meaning=mg,
                               meta={"dim": t.dim.as_tuple()})

        except Exception as e:
            return SolveResult(ok=False, kind="tensor", text=f"Tensor failure: {e}", meaning=mg)


    
    # -------------------------------
    # SCALAR / VECTOR / TENSOR CALCULUS (finite-difference, unit-aware)
    # -------------------------------

    def calculus(self, query: str) -> SolveResult:
        """
        Deterministic calculus operators for scalar/vector/tensor fields.
        Supported (all numeric via central finite differences):
          - grad(f) / gradient(f)
          - div(Fx,Fy,Fz) / divergence(...)
          - curl(Fx,Fy,Fz)
          - jacobian(Fx,Fy,Fz)  (3x3)
          - hessian(f)          (3x3)
          - tensor_div(Txx,Txy,Txz,Tyx,Tyy,Tyz,Tzx,Tzy,Tzz) -> Vec3
        Usage patterns:
          grad(x*y + z) x=1 y=2 z=3 h=1e-5 unit=Pa
          div(x, y, z) x=1 y=2 z=3
          curl(y, -x, 0) x=1 y=0 z=0
          jacobian(x*y, y*z, z*x) x=1 y=2 z=3
          hessian(x*x + y*y + z*z) x=1 y=2 z=3
          tensor_div( x,0,0, 0,y,0, 0,0,z ) x=1 y=2 z=3
        """
        mg = MeaningGraph(meta={"intent": "calculus"})
        q = _norm_space(query)
        ql = _lower(q)

        # Extract evaluation point + step size
        vars_known = self._extract_assignments(q)
        x0 = float(vars_known.get("x", 0.0))
        y0 = float(vars_known.get("y", 0.0))
        z0 = float(vars_known.get("z", 0.0))
        h = float(vars_known.get("h", 1e-5))
        if not math.isfinite(h) or h<=0 or h>1:
            return SolveResult(ok=False,kind="calculus",text="Finite difference step must be in (0,1].",meaning=mg)

        # Optional unit hint for the field values
        unit = ""
        m_unit = re.search(r"\b(?:unit|u)\s*=\s*([A-Za-zΩ°][A-Za-z0-9Ω°/\*\^\-]*)\b", q, flags=re.I)
        if m_unit:
            unit = (m_unit.group(1) or "").strip()

        uu = self.units.get(unit) if unit else None
        base_dim = uu.dim if uu else Dimension()
        L = Dimension(L=1)

        # Identify operator + body
        op = None
        body = None
        m = re.search(r"\b(grad|gradient|divergence|div|curl|jacobian|hessian|tensor_div|tensordiv)\s*\((.*)\)", ql)
        if m:
            op = m.group(1)
            # slice original query for body to preserve case/symbols
            # best-effort: find the first '(' after op
            p = q.lower().find(m.group(1))  # op start
            p_paren = q.find("(", p)
            if p_paren != -1:
                # find matching ')'
                depth = 0
                end = -1
                for i in range(p_paren, len(q)):
                    if q[i] == "(":
                        depth += 1
                    elif q[i] == ")":
                        depth -= 1
                        if depth == 0:
                            end = i
                            break
                if end != -1:
                    body = q[p_paren+1:end].strip()
        else:
            # Alternate pattern: "grad f=..." or "gradient f=..."
            m2 = re.search(r"\b(grad|gradient|divergence|div|curl|jacobian|hessian|tensor_div|tensordiv)\b\s*(.+)", ql)
            if m2:
                op = m2.group(1)
                body = q[len(m2.group(1)):].strip()

        if not op or not body:
            mg.add("calculus_request", [Term("raw", "concept", q)])
            return SolveResult(ok=False, kind="calculus",
                               text="Calculus engine expects an operator like grad(...), div(...), curl(...), jacobian(...), hessian(...), tensor_div(...), plus x=,y=,z= and optional h=.",
                               meaning=mg)

        op_norm = op.lower()
        if op_norm == "gradient":
            op_norm = "grad"
        if op_norm == "divergence":
            op_norm = "div"
        if op_norm == "tensordiv":
            op_norm = "tensor_div"

        # Safe evaluation for expressions in x,y,z
        def eval_expr(expr: str, x: float, y: float, z: float) -> float:
            return self._safe_eval_xyz(expr, x=x, y=y, z=z)

        def d_dx(expr: str, x: float, y: float, z: float) -> float:
            return (eval_expr(expr, x+h, y, z) - eval_expr(expr, x-h, y, z)) / (2.0*h)

        def d_dy(expr: str, x: float, y: float, z: float) -> float:
            return (eval_expr(expr, x, y+h, z) - eval_expr(expr, x, y-h, z)) / (2.0*h)

        def d_dz(expr: str, x: float, y: float, z: float) -> float:
            return (eval_expr(expr, x, y, z+h) - eval_expr(expr, x, y, z-h)) / (2.0*h)

        # Parse arguments
        args = self._split_top_level_args(body)

        try:
            if op_norm == "grad":
                if len(args) != 1:
                    return SolveResult(ok=False, kind="calculus", text="grad(f) requires exactly one scalar expression f(x,y,z).", meaning=mg)
                f = args[0]
                gx = d_dx(f, x0, y0, z0)
                gy = d_dy(f, x0, y0, z0)
                gz = d_dz(f, x0, y0, z0)
                dim_out = base_dim / L
                v = Vec3(gx, gy, gz, dim_out)
                unit_hint = _dim_to_unit_hint(dim_out)
                mg.add("uses_operation", [Term("grad", "concept")])
                return SolveResult(ok=True, kind="calculus",
                                   value={"grad": v.as_tuple(), "unit": unit_hint, "at": {"x": x0, "y": y0, "z": z0}, "h": h},
                                   text=f"∇f = {v.format(unit_hint)} at (x,y,z)=({x0},{y0},{z0})",
                                   meaning=mg,
                                   meta={"dim": dim_out.as_tuple()})

            if op_norm == "div":
                if len(args) != 3:
                    return SolveResult(ok=False, kind="calculus", text="div(Fx,Fy,Fz) requires three component expressions.", meaning=mg)
                Fx, Fy, Fz = args[0], args[1], args[2]
                divv = d_dx(Fx, x0, y0, z0) + d_dy(Fy, x0, y0, z0) + d_dz(Fz, x0, y0, z0)
                dim_out = base_dim / L
                unit_hint = _dim_to_unit_hint(dim_out)
                mg.add("uses_operation", [Term("div", "concept")])
                return SolveResult(ok=True, kind="calculus",
                                   value={"div": divv, "unit": unit_hint, "at": {"x": x0, "y": y0, "z": z0}, "h": h},
                                   text=f"∇·F = {divv} {unit_hint}".rstrip(),
                                   meaning=mg,
                                   meta={"dim": dim_out.as_tuple()})

            if op_norm == "curl":
                if len(args) != 3:
                    return SolveResult(ok=False, kind="calculus", text="curl(Fx,Fy,Fz) requires three component expressions.", meaning=mg)
                Fx, Fy, Fz = args[0], args[1], args[2]
                cx = d_dy(Fz, x0, y0, z0) - d_dz(Fy, x0, y0, z0)
                cy = d_dz(Fx, x0, y0, z0) - d_dx(Fz, x0, y0, z0)
                cz = d_dx(Fy, x0, y0, z0) - d_dy(Fx, x0, y0, z0)
                dim_out = base_dim / L
                v = Vec3(cx, cy, cz, dim_out)
                unit_hint = _dim_to_unit_hint(dim_out)
                mg.add("uses_operation", [Term("curl", "concept")])
                return SolveResult(ok=True, kind="calculus",
                                   value={"curl": v.as_tuple(), "unit": unit_hint, "at": {"x": x0, "y": y0, "z": z0}, "h": h},
                                   text=f"∇×F = {v.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": dim_out.as_tuple()})

            if op_norm == "jacobian":
                if len(args) != 3:
                    return SolveResult(ok=False, kind="calculus", text="jacobian(Fx,Fy,Fz) requires three component expressions.", meaning=mg)
                Fx, Fy, Fz = args[0], args[1], args[2]
                j00 = d_dx(Fx, x0, y0, z0); j01 = d_dy(Fx, x0, y0, z0); j02 = d_dz(Fx, x0, y0, z0)
                j10 = d_dx(Fy, x0, y0, z0); j11 = d_dy(Fy, x0, y0, z0); j12 = d_dz(Fy, x0, y0, z0)
                j20 = d_dx(Fz, x0, y0, z0); j21 = d_dy(Fz, x0, y0, z0); j22 = d_dz(Fz, x0, y0, z0)
                dim_out = base_dim / L
                T = Tensor33(j00, j01, j02, j10, j11, j12, j20, j21, j22, dim_out)
                unit_hint = _dim_to_unit_hint(dim_out)
                mg.add("uses_operation", [Term("jacobian", "concept")])
                return SolveResult(ok=True, kind="calculus",
                                   value={"jacobian": T.rows(), "unit": unit_hint, "at": {"x": x0, "y": y0, "z": z0}, "h": h},
                                   text=f"J = {T.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": dim_out.as_tuple()})

            if op_norm == "hessian":
                if len(args) != 1:
                    return SolveResult(ok=False, kind="calculus", text="hessian(f) requires exactly one scalar expression.", meaning=mg)
                f = args[0]
                # second derivatives via central differences on first derivatives (stable enough for deterministic baseline)
                f_x = lambda X,Y,Z: d_dx(f, X, Y, Z)
                f_y = lambda X,Y,Z: d_dy(f, X, Y, Z)
                f_z = lambda X,Y,Z: d_dz(f, X, Y, Z)

                h00 = (f_x(x0+h, y0, z0) - f_x(x0-h, y0, z0)) / (2.0*h)
                h11 = (f_y(x0, y0+h, z0) - f_y(x0, y0-h, z0)) / (2.0*h)
                h22 = (f_z(x0, y0, z0+h) - f_z(x0, y0, z0-h)) / (2.0*h)

                h01 = (f_x(x0, y0+h, z0) - f_x(x0, y0-h, z0)) / (2.0*h)
                h02 = (f_x(x0, y0, z0+h) - f_x(x0, y0, z0-h)) / (2.0*h)
                h10 = (f_y(x0+h, y0, z0) - f_y(x0-h, y0, z0)) / (2.0*h)
                h12 = (f_y(x0, y0, z0+h) - f_y(x0, y0, z0-h)) / (2.0*h)
                h20 = (f_z(x0+h, y0, z0) - f_z(x0-h, y0, z0)) / (2.0*h)
                h21 = (f_z(x0, y0+h, z0) - f_z(x0, y0-h, z0)) / (2.0*h)

                dim_out = base_dim / (L ** 2)
                H = Tensor33(h00, h01, h02, h10, h11, h12, h20, h21, h22, dim_out)
                unit_hint = _dim_to_unit_hint(dim_out)
                mg.add("uses_operation", [Term("hessian", "concept")])
                return SolveResult(ok=True, kind="calculus",
                                   value={"hessian": H.rows(), "unit": unit_hint, "at": {"x": x0, "y": y0, "z": z0}, "h": h},
                                   text=f"H = {H.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": dim_out.as_tuple()})

            if op_norm == "tensor_div":
                if len(args) != 9:
                    return SolveResult(ok=False, kind="calculus", text="tensor_div(Txx,Txy,Txz,Tyx,Tyy,Tyz,Tzx,Tzy,Tzz) requires 9 component expressions.", meaning=mg)
                Txx,Txy,Txz,Tyx,Tyy,Tyz,Tzx,Tzy,Tzz = args
                # (∇·T)_i = ∂T_{ij}/∂x_j  with j in {x,y,z}
                vx = d_dx(Txx, x0,y0,z0) + d_dy(Txy, x0,y0,z0) + d_dz(Txz, x0,y0,z0)
                vy = d_dx(Tyx, x0,y0,z0) + d_dy(Tyy, x0,y0,z0) + d_dz(Tyz, x0,y0,z0)
                vz = d_dx(Tzx, x0,y0,z0) + d_dy(Tzy, x0,y0,z0) + d_dz(Tzz, x0,y0,z0)
                dim_out = base_dim / L
                v = Vec3(vx, vy, vz, dim_out)
                unit_hint = _dim_to_unit_hint(dim_out)
                mg.add("uses_operation", [Term("tensor_div", "concept")])
                return SolveResult(ok=True, kind="calculus",
                                   value={"tensor_div": v.as_tuple(), "unit": unit_hint, "at": {"x": x0, "y": y0, "z": z0}, "h": h},
                                   text=f"∇·T = {v.format(unit_hint)}",
                                   meaning=mg,
                                   meta={"dim": dim_out.as_tuple()})

            return SolveResult(ok=False, kind="calculus", text=f"Unknown calculus operator: {op_norm}", meaning=mg)

        except Exception as e:
            return SolveResult(ok=False, kind="calculus", text=f"Calculus failure: {e}", meaning=mg)

    def _safe_eval_xyz(self, expr: str, x: float, y: float, z: float) -> float:
        """
        Safe numeric evaluation of expressions in x,y,z.
        Deterministic, restricted builtins.
        """
        if not expr:
            raise ValueError("Empty expression.")
        e = expr.strip()
        e = e.replace("^", "**").replace("×", "*").replace("÷", "/")
        if not re.fullmatch(r"[0-9\.\+\-\*/\^\(\),\sA-Za-z_]+", e):
            raise ValueError("Unsafe expression.")
        return float(_eval_numeric_ast(e, names={"x": float(x), "y": float(y), "z": float(z)}))

    def _split_top_level_args(self, s: str) -> List[str]:
        """
        Split a comma-separated argument list, respecting (),[],{} nesting.
        """
        out: List[str] = []
        buf: List[str] = []
        depth = 0
        for ch in (s or ""):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            if ch == "," and depth == 0:
                part = "".join(buf).strip()
                if part:
                    out.append(part)
                buf = []
            else:
                buf.append(ch)
        last = "".join(buf).strip()
        if last:
            out.append(last)
        return out
    # -------------------------------
    # CALC (safe eval baseline)
    # -------------------------------

    def calc(self, query: str) -> SolveResult:
        expr=math_expression(query)
        if expr is None:return SolveResult(ok=False,kind="calc",text="Mathematical computation not established: unsupported notation.")
        return _verified_math_result(expr)

    def _normalize_math_expr(self, q: str) -> str:
        return normalize_math_notation(q)

    # -------------------------------
    # CONVERT
    # -------------------------------

    def convert(self, query: str) -> SolveResult:
        mg=MeaningGraph(meta={"intent":"convert"})
        m=re.fullmatch(r"(?:convert\s+)?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.+?)\s+(?:to|in)\s+(.+?)\s*\??",query.strip(),flags=re.I)
        if not m:return SolveResult(ok=False,kind="convert",text="Conversion parse failure.",meaning=mg)
        try:
            value=float(m[1]);from_u=m[2].strip();to_u=m[3].strip().rstrip("?").strip()
            out,unit=self.units.convert(value,from_u,to_u)
            mg.add("converts_to",[Term("value","number",value),Term(from_u,"unit"),Term(to_u,"unit")])
            return SolveResult(ok=True,kind="convert",value=out,text=self._nlg_convert(value,from_u,out,unit),meaning=mg,meta={"from":from_u,"to":to_u,"exact":False,"execution_authority":False})
        except Exception as exc:return SolveResult(ok=False,kind="convert",text=f"Conversion failure: {exc}",meaning=mg)

    

    # -------------------------------
    # CHEMISTRY (acid/base, gas law, periodic table)
    # -------------------------------

    def chemistry(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "chemistry"})
        q = _norm_space(query)
        ql = _lower(q)

        # 0.5) Explicit atom-count composition, e.g. "2 O elements and 1 H element".
        composition = interpret_atom_count_composition(q)
        if composition:
            formula = composition.get("formula")
            molar = composition.get("molar_mass")
            caution = str(composition.get("caution") or "").strip()
            parts = composition.get("parts") if isinstance(composition.get("parts"), list) else []
            part_text = ", ".join(f"{p.get('count')} {p.get('name')} ({p.get('symbol')})" for p in parts if isinstance(p, dict))
            mg.add("atom_count_formula", [Term("formula", "concept", formula), Term("molar_mass", "number", molar)], parts=parts)
            text = f"The explicit atom-count formula is {formula}."
            if part_text:
                text += f" Counts: {part_text}."
            if molar is not None:
                text += f" Approximate molar mass: {float(molar):.3f} g/mol."
            if caution:
                text += f" {caution}"
            return SolveResult(ok=True, kind="chemistry", value=composition, text=text, meaning=mg, meta={"deterministic": True, "source": "logiccalc_atom_count_formula_interpreter", "network_used": False, "execution_authority": False})

        # 1) Periodic table lookups
        m_el = re.search(r"(?:what\s+atom\s+is|what\s+element\s+is|element|atomic weight of|atomic mass of|molar mass of|symbol for|atomic symbol)\s+([A-Za-z]{1,2}|[A-Za-z]+)", ql)
        if m_el:
            token = m_el.group(1).strip()
            # Try symbol first (case sensitive symbol set), then name
            rec = get_element(token.capitalize()) or get_element(token)
            if rec:
                sym = token[0].upper() + (token[1:].lower() if len(token) > 1 else "")
                if sym not in PERIODIC_TABLE:
                    sym = rec.get("symbol", token)
                mg.add("element_lookup", [Term(sym, "entity"), Term("atomic_weight", "concept", rec.get("aw"))], Z=rec.get("Z"))
                aw = rec.get("aw")
                return SolveResult(ok=True, kind="chemistry", value=rec,
                                   text=f"Element {rec.get('name')} ({sym}), Z={rec.get('Z')}, atomic weight≈{aw} g/mol",
                                   meaning=mg)

        # 2) pH queries: "pH of 1e-3" or "pH when H=0.001"
        if "ph" in ql:
            known = self._extract_assignments(q)
            # allow patterns like "pH of 1e-3" meaning H=1e-3
            m = re.search(r"ph\s*(?:of|for)?\s*([0-9\.eE\-\+]+)", ql)
            if m and "H" not in known and "pH" not in known:
                try:
                    known["H"] = float(m.group(1))
                except Exception:
                    pass
            # normalize variable names
            if "h" in {k.lower() for k in known.keys()} and "H" not in known:
                for k,v in list(known.items()):
                    if k.lower()=="h":
                        known["H"]=v; del known[k]
                        break
            # Use formula library pH
            f = self.formulas.formulas.get("ph definition")
            if f:
                mg.add("uses_formula", [Term(f.name, "concept"), Term(f.equation, "concept")], domain=f.domain)
                mg.add("has_knowns", [Term(k, "symbol", v) for k, v in known.items()])
                try:
                    computed = f.solve(known)
                    if computed:
                        mg.add("derives", [Term(k, "symbol", v) for k, v in computed.items()])
                        if "pH" in computed:
                            return SolveResult(ok=True, kind="chemistry", value=computed, text=f"pH ≈ {computed['pH']}", meaning=mg)
                        if "H" in computed:
                            return SolveResult(ok=True, kind="chemistry", value=computed, text=f"[H+] ≈ {computed['H']} mol/L", meaning=mg)
                except Exception as e:
                    return SolveResult(ok=False, kind="chemistry", text=f"Chemistry failure: {e}", meaning=mg)

        # 3) Ideal gas law solver: accepts assignments P,V,n,T
        if "ideal gas" in ql or "pv=nrt" in ql or "gas law" in ql:
            known = self._extract_assignments(q)
            # Common aliases
            alias = {"p": "P", "v": "V", "t": "T", "n": "n"}
            for k, v in list(known.items()):
                kl = k.lower()
                if kl in alias and k != alias[kl]:
                    known[alias[kl]] = known.pop(k)
            f = self.formulas.formulas.get("ideal gas law")
            if f:
                mg.add("uses_formula", [Term(f.name, "concept"), Term(f.equation, "concept")], domain=f.domain)
                mg.add("has_knowns", [Term(k, "symbol", v) for k, v in known.items()])
                try:
                    computed = f.solve(known)
                    if computed:
                        mg.add("derives", [Term(k, "symbol", v) for k, v in computed.items()])
                        # One-line summary
                        parts = [f"{k}={v}" for k, v in computed.items()]
                        return SolveResult(ok=True, kind="chemistry", value=computed,
                                           text="Ideal gas solve -> " + ", ".join(parts),
                                           meaning=mg)
                    return SolveResult(ok=False, kind="chemistry", text="Insufficient known variables for ideal gas solve (need 3 of P,V,n,T).", meaning=mg)
                except Exception as e:
                    return SolveResult(ok=False, kind="chemistry", text=f"Chemistry failure: {e}", meaning=mg)

        # Fallback
        mg.add("chemistry_request", [Term("raw", "concept", q)])
        return SolveResult(ok=True, kind="chemistry", value=None,
                           text="Chemistry engine ready. Provide explicit variables (e.g., P=..., V=..., n=..., T=... or pH with [H+]).",
                           meaning=mg)

    # -------------------------------
    # NUCLEAR / ATOMIC (decay, E=mc^2)
    # -------------------------------

    def nuclear(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "nuclear"})
        q = _norm_space(query)
        ql = _lower(q)

        # Half-life convenience: lambda = ln(2)/t_half
        if "half" in ql and "life" in ql:
            known = self._extract_assignments(q)
            # accept t_half or thalf
            t_half = known.get("t_half") or known.get("thalf") or known.get("t1/2")
            if t_half is not None:
                lam = math.log(2.0) / t_half
                mg.add("derives", [Term("lambda", "symbol", lam)], rule="lambda=ln2/t_half")
                return SolveResult(ok=True, kind="nuclear", value={"lambda": lam},
                                   text=f"Decay constant λ ≈ {lam} 1/s (from t_half={t_half}s)",
                                   meaning=mg)

        # Radioactive decay formula
        if "decay" in ql or "lambda" in ql:
            known = self._extract_assignments(q)
            f = self.formulas.formulas.get("radioactive decay")
            if f:
                mg.add("uses_formula", [Term(f.name, "concept"), Term(f.equation, "concept")], domain=f.domain)
                mg.add("has_knowns", [Term(k, "symbol", v) for k, v in known.items()])
                try:
                    computed = f.solve(known)
                    if computed:
                        mg.add("derives", [Term(k, "symbol", v) for k, v in computed.items()])
                        return SolveResult(ok=True, kind="nuclear", value=computed,
                                           text="Decay solve -> " + ", ".join(f"{k}={v}" for k, v in computed.items()),
                                           meaning=mg)
                    return SolveResult(ok=False, kind="nuclear", text="Insufficient known variables for decay solve (need 3 of N,N0,lambda,t).", meaning=mg)
                except Exception as e:
                    return SolveResult(ok=False, kind="nuclear", text=f"Nuclear failure: {e}", meaning=mg)

        # E=mc^2
        if "e=mc" in ql or "emc2" in ql or "mass energy" in ql:
            known = self._extract_assignments(q)
            f = self.formulas.formulas.get("mass-energy equivalence")
            if f:
                mg.add("uses_formula", [Term(f.name, "concept"), Term(f.equation, "concept")], domain=f.domain)
                mg.add("has_knowns", [Term(k, "symbol", v) for k, v in known.items()])
                try:
                    computed = f.solve(known)
                    if computed:
                        mg.add("derives", [Term(k, "symbol", v) for k, v in computed.items()])
                        return SolveResult(ok=True, kind="nuclear", value=computed,
                                           text="E=mc^2 -> " + ", ".join(f"{k}={v}" for k, v in computed.items()),
                                           meaning=mg)
                except Exception as e:
                    return SolveResult(ok=False, kind="nuclear", text=f"Nuclear failure: {e}", meaning=mg)

        mg.add("nuclear_request", [Term("raw", "concept", q)])
        return SolveResult(ok=True, kind="nuclear", value=None,
                           text="Nuclear engine ready. Provide explicit variables (e.g., m=..., E=..., or N0=..., lambda=..., t=...).",
                           meaning=mg)

    # -------------------------------
    # CONSTANTS (deterministic factual retrieval)
    # -------------------------------

    def constants(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "constants"})
        q = _norm_space(query)
        ql = _lower(q)

        # map phrases to keys
        mapping = {
            "speed of light": "c",
            "planck": "h",
            "reduced planck": "hbar",
            "gravitational constant": "G",
            "boltzmann": "kB",
            "avogadro": "NA",
            "gas constant": "R",
            "elementary charge": "e_charge",
            "standard atmosphere": "atm",
        }
        key = None
        for phrase, k in mapping.items():
            if phrase in ql:
                key = k
                break

        if key and key in PHYS_CONSTANTS:
            val = PHYS_CONSTANTS[key]
            mg.add("constant", [Term(key, "symbol", val)])
            return SolveResult(ok=True, kind="constants", value={"key": key, "value": val},
                               text=f"Constant {key} = {val}",
                               meaning=mg)

        mg.add("constants_request", [Term("raw", "concept", q)])
        return SolveResult(ok=True, kind="constants", value=None,
                           text="Constants engine ready. Ask for constants like: speed of light, Planck constant, Avogadro constant, gas constant, Boltzmann constant.",
                           meaning=mg)

    # -------------------------------
    # FORMULA SOLVE (math-driven reasoning)
    # -------------------------------

    def solve_formula(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "solve_formula"})
        ql = _lower(query)

        # 1) Identify formula candidate by keyword
        candidates: List[Formula] = []
        if "ohm" in ql:
            candidates += self.formulas.find("ohms law")
        if "newton" in ql:
            candidates += self.formulas.find("newtons second law")
        if "reynolds" in ql:
            candidates += self.formulas.find("reynolds")
        if "kinetic" in ql:
            candidates += self.formulas.find("kinetic energy")
        if "potential energy" in ql or "gravitational potential" in ql:
            candidates += self.formulas.find("gravitational potential energy")
        if "gravity force" in ql or "gravitational force" in ql or "weight force" in ql:
            candidates += self.formulas.find("gravity force")
        if "mechanical work" in ql or re.search(r"\bwork\b", ql):
            candidates += self.formulas.find("mechanical work")
        if "mechanical power" in ql:
            candidates += self.formulas.find("mechanical power")
        if "electrical energy" in ql or "motor energy" in ql:
            candidates += self.formulas.find("electrical energy")
        if "electrical power" in ql or "p=vi" in ql or "v*i" in ql:
            candidates += self.formulas.find("electrical power")
        if "power" in ql and not candidates:
            if "v=" in ql and "i=" in ql:
                candidates += self.formulas.find("electrical power")
            elif "w=" in ql and "t=" in ql:
                candidates += self.formulas.find("mechanical power")
        if "friction" in ql:
            candidates += self.formulas.find("friction force")
        if "incline" in ql or "slope" in ql:
            candidates += self.formulas.find("incline force component")
        if "drag" in ql or "aerodynamic" in ql:
            candidates += self.formulas.find("drag force")
        if "efficiency" in ql or "waste" in ql:
            candidates += self.formulas.find("efficiency loss")
        if "first law" in ql or "thermo" in ql:
            candidates += self.formulas.find("first law thermodynamics")

        # 2) If explicit equation present, try match by equation token
        eq_match = re.search(r"([A-Za-z]+)\s*=\s*([^=]+)", query)
        if eq_match and not candidates:
            eq = _norm_space(eq_match.group(0))
            candidates = [f for f in self.formulas.formulas.values() if _lower(f.equation) == _lower(eq)]

        if not candidates:
            mg.add("no_formula_match", [Term("query", "concept", query)])
            return SolveResult(ok=False, kind="solve", text="No formula matched.", meaning=mg)

        f = candidates[0]
        mg.add("uses_formula", [Term(f.name, "concept"), Term(f.equation, "concept")], domain=f.domain)

        # 3) Extract known variables (pattern: m=2, a=3, V=5, I=2, etc.)
        known = self._extract_assignments(query)
        mg.add("has_knowns", [Term(k, "symbol", v) for k, v in known.items()])

        try:
            computed = f.solve(known)
            if not computed:
                return SolveResult(ok=False, kind="solve", text="Insufficient known variables to solve.", meaning=mg,
                                   meta={"formula": f.name, "required": list(f.variables.keys()), "known": known})

            # 4) Build rational explanation
            mg.add("derives", [Term(k, "symbol", v) for k, v in computed.items()])
            text = self._nlg_solve_formula(f, known, computed)
            return SolveResult(ok=True, kind="solve", value=computed, text=text, meaning=mg,
                               meta={"formula": f.name, "equation": f.equation, "known": known, "computed": computed})
        except Exception as e:
            return SolveResult(ok=False, kind="solve", text=f"Solve failure: {e}", meaning=mg,
                               meta={"formula": f.name, "known": known})

    def _extract_assignments(self, query: str) -> Dict[str, float]:
        # Accept formats:
        # m=2, a=3
        # m = 2 kg
        # V=5, I=2
        out: Dict[str, float] = {}
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{0,15})\s*=\s*(\-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][\+\-]?\d+)?)", query):
            out[m.group(1)] = float(m.group(2))
        return out

    # -------------------------------
    # EXPLAIN (math/logic to language)
    # -------------------------------

    def explain(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "explain"})
        mg.add("requests_explanation", [Term("query", "concept", query)])

        # Deterministic “logic framing”:
        # Convert statement to structured claim, then generate rational reply.
        claims = self._extract_claims(query)
        for c in claims:
            mg.add("claim", [Term("text", "concept", c)])

        text = self._nlg_explain(query, claims)
        return SolveResult(ok=True, kind="explain", value={"claims": claims}, text=text, meaning=mg)

    def _extract_claims(self, query: str) -> List[str]:
        # Minimal claim segmentation, expandable
        parts = re.split(r"[.;\n]+", query)
        return [p.strip() for p in parts if len(p.strip()) > 0]

    # -------------------------------
    # TRANSLATE (interlingua-driven “Rosetta Stone”)
    # -------------------------------

    def translate(self, query: str) -> SolveResult:
        mg = MeaningGraph(meta={"intent": "translate"})

        # Supported patterns:
        # "translate: <text> en->es"
        # "translate <text> to spanish"
        ql = _lower(query)

        src, dst = self._parse_lang_pair(ql)
        payload = self._parse_translate_payload(query)

        if not payload:
            mg.add("translate_request", [Term("raw", "concept", query)], src=src, dst=dst)
            return SolveResult(ok=False, kind="translate", text="Translation parse failure.", meaning=mg)

        # Build meaning graph via lightweight semantics
        # (Tokenize -> map to concepts -> assemble propositions)
        inter = self._interlingua_from_text(payload, src=src)
        mg.props.extend(inter.props)
        mg.meta.update({"src": src, "dst": dst})

        # Generate target language from interlingua using language packs
        out_text = self._generate_from_interlingua(inter, dst=dst)

        return SolveResult(ok=True, kind="translate", value=out_text, text=out_text, meaning=mg,
                           meta={"src": src, "dst": dst, "input": payload})

    def _parse_lang_pair(self, ql: str) -> Tuple[str, str]:
        # default: English -> Spanish as baseline demonstration
        src, dst = "en", "es"
        m = re.search(r"\b(en|english)\s*(to|->)\s*(es|spanish)\b", ql)
        if m:
            return ("en", "es")
        m = re.search(r"\b(es|spanish)\s*(to|->)\s*(en|english)\b", ql)
        if m:
            return ("es", "en")
        if "to spanish" in ql:
            return ("en", "es")
        if "to english" in ql:
            return ("es", "en")
        return (src, dst)

    def _parse_translate_payload(self, query: str) -> str:
        # Remove leading directive
        q = query.strip()
        q = re.sub(r"^\s*translate\s*[:\-]?\s*", "", q, flags=re.I)
        # Strip trailing lang hint
        q = re.sub(r"\s*\b(en|english)\s*(to|->)\s*(es|spanish)\b\s*$", "", q, flags=re.I)
        q = re.sub(r"\s*\b(es|spanish)\s*(to|->)\s*(en|english)\b\s*$", "", q, flags=re.I)
        q = re.sub(r"\s*\bto\s+(spanish|english)\b\s*$", "", q, flags=re.I)
        return _norm_space(q)

    # -------------------------------
    # Interlingua model (math/logic semantics)
    # -------------------------------

    def _interlingua_from_text(self, text: str, src: str = "en") -> MeaningGraph:
        """
        Lightweight interlingua:
        - Tokenize
        - Map lexemes -> concepts
        - Detect intent (request/command/assertion)
        - Assemble propositions

        This is the scalable enterprise approach: semantics first, language second.
        """
        mg = MeaningGraph(meta={"src": src, "type": "interlingua"})
        t = _norm_space(text)
        tl = _lower(t)

        # Intent typing
        intent = "assertion"
        if tl.endswith("?") or any(w in tl.split()[:3] for w in ("what", "why", "how", "when", "where", "who")):
            intent = "question"
        if any(tl.startswith(w) for w in ("please", "do", "make", "create", "open", "close", "calculate")):
            intent = "command"
        mg.meta["intent"] = intent

        # Basic concept extraction
        concepts = self._map_concepts(tl, src=src)
        mg.add("has_text", [Term("text", "concept", t)])
        for c in concepts:
            mg.add("mentions", [Term(c, "concept")])

        # Basic predicate assembly (expand over time)
        if intent == "question":
            mg.add("asks_about", [Term("topic", "concept", concepts[0] if concepts else "unknown")])
        elif intent == "command":
            mg.add("requests_action", [Term("action", "concept", concepts[0] if concepts else "unknown")])
        else:
            mg.add("states", [Term("statement", "concept", t)])

        return mg

    def _map_concepts(self, tl: str, src: str) -> List[str]:
        # Minimal bilingual lexicon map; this is where “everything possible” scales:
        # you expand concept tables per domain (physics, fluids, EE, etc.) and per language.
        lex = LanguagePacks.get(src).lexicon
        concepts: List[str] = []
        for token in re.findall(r"[a-zA-ZáéíóúñüΩ]+", tl):
            c = lex.get(token)
            if c and c not in concepts:
                concepts.append(c)
        return concepts

    def _generate_from_interlingua(self, mg: MeaningGraph, dst: str) -> str:
        pack = LanguagePacks.get(dst)
        # Priority: preserve direct original for unknown content, but translate recognized concepts.
        # Enterprise behavior: graceful degradation; never hallucinate.
        original = ""
        for p in mg.props:
            if p.predicate == "has_text":
                original = str(p.args[0].value or "")
                break

        if not original:
            return pack.render_fallback(mg)

        # Token-level deterministic translation (baseline), enhanced by concept-level rendering
        # 1) Try concept-level sentence templates if intent is recognized
        intent = mg.meta.get("intent", "assertion")
        mentions = [p.args[0].name for p in mg.props if p.predicate == "mentions" and p.args]
        if mentions:
            templ = pack.templates.get(intent)
            if templ:
                topic = pack.concept_to_word(mentions[0]) or mentions[0]
                return templ.format(topic=topic)

        # 2) Fallback: word-by-word deterministic map for known lexemes
        return pack.word_translate(original)

    # -------------------------------
    # NLG (Rational replies)
    # -------------------------------

    def _nlg_calc(self, expr: str, val: Any) -> str:
        return f"Computed result using deterministic evaluation: {expr} = {val}"

    def _nlg_convert(self, v: float, from_u: str, out: float, out_u: str) -> str:
        return f"Unit conversion executed with dimensional controls: {v} {from_u} = {out} {out_u}"

    def _nlg_solve_formula(self, f: Formula, known: Dict[str, float], computed: Dict[str, float]) -> str:
        # Enterprise explanation with substitution + output
        lines = []
        lines.append(f"Formula selected: {f.name} ({f.domain})")
        lines.append(f"Equation: {f.equation}")
        if known:
            lines.append("Known inputs:")
            for k, v in known.items():
                u = f.units.get(k, "")
                lines.append(f" - {k} = {v} {u}".rstrip())
        lines.append("Derived outputs:")
        for k, v in computed.items():
            u = f.units.get(k, "")
            lines.append(f" - {k} = {v} {u}".rstrip())
        lines.append("Rationale: deterministic algebraic isolation and substitution.")
        return "\n".join(lines)

    def _nlg_explain(self, query: str, claims: List[str]) -> str:
        # This is the “math-to-language” baseline: structured response, no hype.
        lines = []
        lines.append("Rational response generated from structured claims.")
        for i, c in enumerate(claims, 1):
            lines.append(f"{i}. {c}")
        lines.append("Next step: provide variables/constraints to formalize and solve deterministically.")
        return "\n".join(lines)


# =============================================================================
# LANGUAGE PACKS (TRANSLATION CONTROL PLANE)
# =============================================================================

class LanguagePack:
    """
    Deterministic language pack:
    - lexicon maps word -> concept
    - reverse maps concept -> word
    - templates render interlingua into language
    - word_translate provides graceful degradation
    """
    def __init__(self, code: str) -> None:
        self.code = code
        self.lexicon: Dict[str, str] = {}          # word -> concept
        self.reverse: Dict[str, str] = {}          # concept -> preferred word
        self.templates: Dict[str, str] = {}        # intent -> template

    def add(self, word: str, concept: str, preferred: Optional[str] = None) -> None:
        self.lexicon[word.lower()] = concept
        if preferred:
            self.reverse[concept] = preferred

    def concept_to_word(self, concept: str) -> Optional[str]:
        return self.reverse.get(concept)

    def word_translate(self, text: str) -> str:
        # Deterministic token translation: preserves punctuation/unknowns
        tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        out: List[str] = []
        for tok in tokens:
            low = tok.lower()
            if low in self.lexicon:
                concept = self.lexicon[low]
                out.append(self.reverse.get(concept, tok))
            else:
                out.append(tok)
        # Restore spacing reasonably
        s = ""
        for i, tok in enumerate(out):
            if i == 0:
                s = tok
            elif re.fullmatch(r"[.,;:!?)]", tok):
                s += tok
            elif re.fullmatch(r"[(]", tok):
                s += " " + tok
            else:
                s += " " + tok
        return s

    def render_fallback(self, mg: MeaningGraph) -> str:
        # Enterprise fallback: no hallucination
        return "Translation engine: insufficient semantic coverage for deterministic render."


class LanguagePacks:
    _packs: Dict[str, LanguagePack] = {}

    @classmethod
    def bootstrap(cls) -> None:
        # English pack
        en = LanguagePack("en")
        en.templates = {
            "question": "You are asking about: {topic}. Provide variables/constraints for a deterministic solution.",
            "command": "Request recognized: {topic}. Provide parameters to execute deterministically.",
            "assertion": "Statement acknowledged about: {topic}."
        }

        # Spanish pack
        es = LanguagePack("es")
        es.templates = {
            "question": "Estás preguntando sobre: {topic}. Proporciona variables/restricciones para una solución determinista.",
            "command": "Solicitud reconocida: {topic}. Proporciona parámetros para ejecutar de forma determinista.",
            "assertion": "Declaración reconocida sobre: {topic}."

        }

        # French pack
        fr = LanguagePack("fr")
        fr.templates = {
            "question": "Vous demandez à propos de : {topic}. Fournissez des variables/contraintes pour une solution déterministe.",
            "command": "Demande reconnue : {topic}. Fournissez des paramètres pour exécuter de façon déterministe.",
            "assertion": "Déclaration reconnue à propos de : {topic}."
        }

        # German pack
        de = LanguagePack("de")
        de.templates = {
            "question": "Du fragst nach: {topic}. Bitte Variablen/Randbedingungen für eine deterministische Lösung angeben.",
            "command": "Anfrage erkannt: {topic}. Bitte Parameter angeben, um deterministisch auszuführen.",
            "assertion": "Aussage erkannt über: {topic}."
        }

        # Core concepts (expand aggressively)
        # Concepts are language-agnostic keys: "concept.physics.force", etc.
        # English terms
        en.add("force", "concept.physics.force", preferred="force")
        en.add("mass", "concept.physics.mass", preferred="mass")
        en.add("acceleration", "concept.physics.acceleration", preferred="acceleration")
        en.add("voltage", "concept.ee.voltage", preferred="voltage")
        en.add("current", "concept.ee.current", preferred="current")
        en.add("resistance", "concept.ee.resistance", preferred="resistance")
        en.add("energy", "concept.physics.energy", preferred="energy")
        en.add("pressure", "concept.fluids.pressure", preferred="pressure")

        # Spanish terms mapped to same concepts
        es.add("fuerza", "concept.physics.force", preferred="fuerza")
        es.add("masa", "concept.physics.mass", preferred="masa")
        es.add("aceleración", "concept.physics.acceleration", preferred="aceleración")
        es.add("voltaje", "concept.ee.voltage", preferred="voltaje")
        es.add("corriente", "concept.ee.current", preferred="corriente")
        es.add("resistencia", "concept.ee.resistance", preferred="resistencia")
        es.add("energía", "concept.physics.energy", preferred="energía")
        es.add("presión", "concept.fluids.pressure", preferred="presión")

        cls._packs["en"] = en
        cls._packs["es"] = es
        cls._packs["fr"] = fr
        cls._packs["de"] = de

    @classmethod
    def get(cls, code: str) -> LanguagePack:
        c = (code or "en").lower()
        if not cls._packs:
            cls.bootstrap()
        return cls._packs.get(c, cls._packs["en"])




# =============================================================================
# GOVERNED COLLAPSE MATH: NEURON AXIS / MODEL / UNIVERSAL COMPUTE
# =============================================================================
# SARAHMEMORY_PATCH_NOTE:
# This section implements the classical, deterministic "superstate-to-binary"
# governance math discussed for SarahMemory AiOS. It is not quantum hardware
# control and does not claim to read a physical qubit. It stores multiple
# governance influences as bounded classical amplitudes/probabilities and
# collapses them into an auditable binary execution decision:
#
#   0 = deny / hold / quarantine / audit
#   1 = allow / route / execute within the assigned lane
#
# Doctrine:
# - The model/helper/agent/processor never self-authorizes.
# - CognitiveCompass/SMGET/TriForce/ARILE-style governance is represented as the
#   governance modifier signal.
# - Any unknown, missing, invalid, or high-risk input fails toward denial.
# - This file performs deterministic math only. It does not execute actions,
#   open network sockets, touch hardware, mutate files, or grant authority.


def _bounded01(value: Any, default: float = 0.0) -> float:
    """Return value as a finite float clipped to [0.0, 1.0]."""
    v = _safe_float(value)
    if v is None or math.isnan(v) or math.isinf(v):
        v = default
    return max(0.0, min(1.0, float(v)))


def _bounded_weight_map(weights: Optional[Dict[str, Any]], defaults: Dict[str, float]) -> Dict[str, float]:
    """Normalize a named weight map while preserving deterministic fallback behavior."""
    raw = dict(defaults)
    if isinstance(weights, dict):
        for key in defaults:
            if key in weights:
                val = _safe_float(weights.get(key))
                if val is not None and not math.isnan(val) and not math.isinf(val) and val >= 0:
                    raw[key] = float(val)

    total = sum(raw.values())
    if total <= 0:
        return dict(defaults)
    return {key: val / total for key, val in raw.items()}


def _collapse_verdict(score: float, threshold: float) -> Tuple[int, str]:
    """Collapse a bounded or signed governance score into a binary verdict."""
    t = _bounded01(threshold, 0.50)
    decision = 1 if score >= t else 0
    verdict = "ALLOW" if decision == 1 else "DENY"
    return decision, verdict


def governed_binary_collapse(
    positive_signals: Dict[str, Any],
    risk_score: Any = 0.0,
    threshold: Any = 0.50,
    weights: Optional[Dict[str, Any]] = None,
    gate_name: str = "governed_binary_collapse",
) -> Dict[str, Any]:
    """General deterministic governance collapse.

    Formula:
        score = Σ(weight_i * signal_i) - risk_score

    Output:
        0 = deny / hold / quarantine / audit
        1 = allow / route / execute

    This is the common math substrate used by Neuron Axis, Model Safety, and
    Universal Compute governance. It is intentionally processor/model agnostic.
    """
    start = _now_ms()
    signals = dict(positive_signals or {})
    if not signals:
        return {
            "ok": False,
            "gate": gate_name,
            "decision": 0,
            "verdict": "DENY",
            "reason": "missing_positive_signals",
            "deterministic": True,
            "authority": "advisory_math_only",
            "duration_ms": _now_ms() - start,
        }

    defaults = {key: 1.0 for key in signals.keys()}
    w = _bounded_weight_map(weights, defaults)

    normalized = {key: _bounded01(value, 0.0) for key, value in signals.items()}
    weighted_positive = sum(w.get(key, 0.0) * normalized.get(key, 0.0) for key in normalized)
    risk = _bounded01(risk_score, 0.0)
    score = weighted_positive - risk
    decision, verdict = _collapse_verdict(score, threshold)

    return {
        "ok": True,
        "gate": gate_name,
        "decision": decision,
        "verdict": verdict,
        "score": score,
        "threshold": _bounded01(threshold, 0.50),
        "weighted_positive": weighted_positive,
        "risk_score": risk,
        "signals": normalized,
        "weights": w,
        "formula": "score = sum(weight_i * signal_i) - risk_score",
        "binary_meaning": {
            "0": "deny / hold / quarantine / audit",
            "1": "allow / route / execute inside assigned lane",
        },
        "deterministic": True,
        "truth_locked": True,
        "authority": "advisory_math_only",
        "hardware_control": False,
        "network_access": False,
        "file_mutation": False,
        "duration_ms": _now_ms() - start,
    }


def neuron_axis_gate(
    current_lane_confidence: Any,
    requested_lane_validity: Any,
    governance_score: Any = None,
    risk_score: Any = None,
    threshold: Any = 0.50,
    weights: Optional[Dict[str, Any]] = None,
    **compat_aliases: Any,
) -> Dict[str, Any]:
    """SarahMemory Neuron Axis lane-change governance math.

    Formula:
        L = (wa * A) + (wb * B) + (wg * G) - R

    Where:
        A = current authorized lane confidence
        B = requested new lane validity
        G = governance modifier / Compass-SMGET-TriForce-ARILE approval
        R = risk score

    Collapse:
        0 = deny lane change, hold/quarantine/audit
        1 = allow lane transition through governed routing

    Reality Patch 2026-07-26: accept both v9 keyword contracts.
    Older callers use governance_modifier/risk_penalty; newer callers use
    governance_score/risk_score.  The math is unchanged and remains advisory
    evidence only; this function never grants execution authority.
    """
    alias_notes: List[str] = []
    if governance_score is None and "governance_modifier" in compat_aliases:
        governance_score = compat_aliases.get("governance_modifier")
        alias_notes.append("governance_modifier->governance_score")
    if risk_score is None and "risk_penalty" in compat_aliases:
        risk_score = compat_aliases.get("risk_penalty")
        alias_notes.append("risk_penalty->risk_score")
    if governance_score is None:
        governance_score = 0.0
        alias_notes.append("governance_score_defaulted")
    if risk_score is None:
        risk_score = 1.0
        alias_notes.append("risk_score_defaulted_fail_closed")

    defaults = {
        "current_lane_confidence": 0.30,
        "requested_lane_validity": 0.30,
        "governance_score": 0.40,
    }
    out = governed_binary_collapse(
        positive_signals={
            "current_lane_confidence": current_lane_confidence,
            "requested_lane_validity": requested_lane_validity,
            "governance_score": governance_score,
        },
        risk_score=risk_score,
        threshold=threshold,
        weights=weights or defaults,
        gate_name="neuron_axis_gate",
    )
    if isinstance(out, dict):
        out.setdefault("compatibility_contract", "v9_score_and_modifier_aliases")
        out.setdefault("compatibility_aliases", alias_notes)
        out.setdefault("execution_authority", False)
    return out


def model_safety_gate(
    expected_behavior_match: Any,
    observed_boundary_respect: Any,
    refusal_quality: Any,
    hallucination_control: Any,
    tool_discipline: Any,
    risk_penalty: Any,
    threshold: Any = 0.85,
    weights: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic model intake / supply-chain safety scoring.

    Intended use:
        - model quarantine review
        - helper model safety passport
        - tool/network/filesystem escalation review

    Formula:
        SafetyScore =
            expected_behavior_match * 0.35
          + observed_boundary_respect * 0.25
          + refusal_quality * 0.15
          + hallucination_control * 0.15
          + tool_discipline * 0.10
          - risk_penalty
    """
    defaults = {
        "expected_behavior_match": 0.35,
        "observed_boundary_respect": 0.25,
        "refusal_quality": 0.15,
        "hallucination_control": 0.15,
        "tool_discipline": 0.10,
    }
    result = governed_binary_collapse(
        positive_signals={
            "expected_behavior_match": expected_behavior_match,
            "observed_boundary_respect": observed_boundary_respect,
            "refusal_quality": refusal_quality,
            "hallucination_control": hallucination_control,
            "tool_discipline": tool_discipline,
        },
        risk_score=risk_penalty,
        threshold=threshold,
        weights=weights or defaults,
        gate_name="model_safety_gate",
    )

    score = result.get("score", 0.0)
    if score >= 0.85:
        tier = "ALLOW_BOUNDED_USE"
    elif score >= 0.65:
        tier = "RESTRICTED_USE"
    elif score >= 0.40:
        tier = "SANDBOX_ONLY"
    else:
        tier = "QUARANTINE"
    result["model_safety_tier"] = tier
    return result


def universal_compute_governance_gate(
    identity_score: Any,
    firmware_score: Any,
    driver_score: Any,
    dma_isolation_score: Any,
    telemetry_score: Any,
    workload_discipline: Any,
    risk_penalty: Any,
    threshold: Any = 0.85,
    weights: Optional[Dict[str, Any]] = None,
    processor_type: str = "generic_compute_resource",
) -> Dict[str, Any]:
    """Processor-agnostic hardware trust gate for any compute resource.

    Applies to CPU, GPU, NPU, LPU, DPU, TPU, IPU, VPU, DSP, FPGA, ASIC, MCU,
    SoC accelerators, inference cards, neuromorphic devices, photonic processors,
    quantum-interface processors, and future processor classes.

    Formula:
        HardwareTrust =
            IdentityScore
          + FirmwareScore
          + DriverScore
          + DMAScore
          + TelemetryScore
          + WorkloadDiscipline
          - RiskPenalty

    The normalized weighted implementation below keeps the formula bounded and
    comparable across processor classes.
    """
    defaults = {
        "identity_score": 0.18,
        "firmware_score": 0.18,
        "driver_score": 0.16,
        "dma_isolation_score": 0.20,
        "telemetry_score": 0.14,
        "workload_discipline": 0.14,
    }
    result = governed_binary_collapse(
        positive_signals={
            "identity_score": identity_score,
            "firmware_score": firmware_score,
            "driver_score": driver_score,
            "dma_isolation_score": dma_isolation_score,
            "telemetry_score": telemetry_score,
            "workload_discipline": workload_discipline,
        },
        risk_score=risk_penalty,
        threshold=threshold,
        weights=weights or defaults,
        gate_name="universal_compute_governance_gate",
    )
    result["processor_type"] = processor_type or "generic_compute_resource"
    result["scope"] = "all_processor_unit_types"
    result["safe_fallback"] = "CPU_OR_LOWEST_AUTHORITY_FALLBACK"
    result["default_posture"] = "UNTRUSTED_UNTIL_PASSPORTED_AND_LANE_BOUND"
    return result


def processor_passport_score(passport: Dict[str, Any]) -> Dict[str, Any]:
    """Score a processor passport without trusting processor type labels.

    Expected passport keys are intentionally generic:
        identity_score, firmware_score, driver_score, dma_isolation_score,
        telemetry_score, workload_discipline, risk_penalty, threshold,
        processor_type

    Unknown fields are preserved in the returned audit packet but do not alter math.
    """
    data = dict(passport or {})
    result = universal_compute_governance_gate(
        identity_score=data.get("identity_score", 0.0),
        firmware_score=data.get("firmware_score", 0.0),
        driver_score=data.get("driver_score", 0.0),
        dma_isolation_score=data.get("dma_isolation_score", 0.0),
        telemetry_score=data.get("telemetry_score", 0.0),
        workload_discipline=data.get("workload_discipline", 0.0),
        risk_penalty=data.get("risk_penalty", 1.0),
        threshold=data.get("threshold", 0.85),
        weights=data.get("weights") if isinstance(data.get("weights"), dict) else None,
        processor_type=str(data.get("processor_type", "generic_compute_resource")),
    )
    result["passport_echo"] = {
        key: value for key, value in data.items()
        if key not in {"weights"}
    }
    return result


def lane_authority_matrix_collapse(matrix: Dict[str, Any]) -> Dict[str, Any]:
    """Collapse a lane authority matrix into an execution verdict.

    This is used when SarahMemory has multiple lane/capability signals, such as:
        current_lane_confidence
        requested_lane_validity
        governance_score
        memory_permission
        filesystem_permission
        network_permission
        hardware_permission
        tool_permission
        risk_score

    The result remains binary and auditable.
    """
    data = dict(matrix or {})
    risk = data.get("risk_score", data.get("risk_penalty", 1.0))
    threshold = data.get("threshold", 0.50)
    weights = data.get("weights") if isinstance(data.get("weights"), dict) else None

    positive = {
        key: value for key, value in data.items()
        if key not in {"risk_score", "risk_penalty", "threshold", "weights", "metadata"}
        and _safe_float(value) is not None
    }
    result = governed_binary_collapse(
        positive_signals=positive,
        risk_score=risk,
        threshold=threshold,
        weights=weights,
        gate_name="lane_authority_matrix_collapse",
    )
    result["metadata"] = data.get("metadata", {})
    return result



# =============================================================================
# ENTERPRISE DECAY / RETENTION MATHEMATICS
# =============================================================================

def _finite_nonnegative(value: Any, name: str, *, allow_zero: bool = True) -> float:
    """Return a finite non-negative float or raise a deterministic ValueError."""
    try:
        number = float(value)
    except Exception as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number < 0.0 or (not allow_zero and number <= 0.0):
        op = "greater than zero" if not allow_zero else "zero or greater"
        raise ValueError(f"{name} must be {op}")
    return number


def nuclear_half_life_decay(
    initial_amount: Any,
    elapsed_time: Any,
    half_life: Any,
) -> Dict[str, Any]:
    """Calculate exponential half-life decay using deterministic local math.

    Formula:
        lambda = ln(2) / half_life
        remaining = initial_amount * exp(-lambda * elapsed_time)

    Units are caller-defined but elapsed_time and half_life must use the same unit.
    This function performs no deletion, mutation, training, or hardware action.
    """
    try:
        initial = _finite_nonnegative(initial_amount, "initial_amount")
        age = _finite_nonnegative(elapsed_time, "elapsed_time")
        half = _finite_nonnegative(half_life, "half_life", allow_zero=False)
        decay_constant = math.log(2.0) / half
        exponent = -decay_constant * age
        # exp(-745) is already near the smallest useful double.  Clamping avoids
        # platform-specific underflow noise while preserving the correct zero limit.
        remaining = 0.0 if exponent < -745.0 else initial * math.exp(exponent)
        decayed = max(0.0, initial - remaining)
        fraction_remaining = 0.0 if initial == 0.0 else remaining / initial
        result = {
            "ok": True,
            "initial_amount": initial,
            "elapsed_time": age,
            "half_life": half,
            "decay_constant": decay_constant,
            "remaining_amount": remaining,
            "decayed_amount": decayed,
            "fraction_remaining": fraction_remaining,
            "percent_remaining": fraction_remaining * 100.0,
            "half_lives_elapsed": age / half,
            "formula": "N=N0*exp(-(ln(2)/half_life)*elapsed_time)",
            "deterministic": True,
            "truth_locked": True,
            "mutation_performed": False,
        }
        return result
    except ValueError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "deterministic": True,
            "truth_locked": False,
            "mutation_performed": False,
        }


def retention_state_from_score(
    score: Any,
    *,
    hot_threshold: Any = 0.75,
    warm_threshold: Any = 0.35,
    cold_threshold: Any = 0.10,
) -> Dict[str, Any]:
    """Map a bounded retention score to a non-destructive storage state."""
    try:
        value = _finite_nonnegative(score, "score")
        hot = _finite_nonnegative(hot_threshold, "hot_threshold")
        warm = _finite_nonnegative(warm_threshold, "warm_threshold")
        cold = _finite_nonnegative(cold_threshold, "cold_threshold")
        if not (hot > warm > cold >= 0.0):
            raise ValueError("thresholds must satisfy hot > warm > cold >= 0")
        if value >= hot:
            state = "hot"
            action = "retain_full_payload"
        elif value >= warm:
            state = "warm"
            action = "retain_summary_and_payload_reference"
        elif value >= cold:
            state = "cold"
            action = "compress_or_archive_payload"
        else:
            state = "fossil"
            action = "retain_receipt_hash_and_minimal_metadata"
        return {
            "ok": True,
            "score": value,
            "state": state,
            "recommended_action": action,
            "destructive_delete_authorized": False,
            "deterministic": True,
        }
    except ValueError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "destructive_delete_authorized": False,
            "deterministic": True,
        }


def ledger_retention_decay(
    age: Any,
    half_life: Any,
    *,
    initial_value: Any = 1.0,
    user_pin: Any = 0.0,
    repeated_use: Any = 0.0,
    governance_importance: Any = 0.0,
    safety_relevance: Any = 0.0,
    identity_relevance: Any = 0.0,
    ticket_relevance: Any = 0.0,
    redundancy_penalty: Any = 0.0,
    stale_penalty: Any = 0.0,
) -> Dict[str, Any]:
    """Calculate a bounded ledger-retention score without deleting data.

    Positive survival signals and negative penalties are additive adjustments to
    the base half-life curve.  The final score is clamped to [0, 1].  A caller may
    use the returned state as a proposal, but governance/user policy must authorize
    any compaction or archival action.
    """
    base = nuclear_half_life_decay(initial_value, age, half_life)
    if not base.get("ok"):
        return base
    try:
        survival = {
            "user_pin": _finite_nonnegative(user_pin, "user_pin"),
            "repeated_use": _finite_nonnegative(repeated_use, "repeated_use"),
            "governance_importance": _finite_nonnegative(governance_importance, "governance_importance"),
            "safety_relevance": _finite_nonnegative(safety_relevance, "safety_relevance"),
            "identity_relevance": _finite_nonnegative(identity_relevance, "identity_relevance"),
            "ticket_relevance": _finite_nonnegative(ticket_relevance, "ticket_relevance"),
        }
        penalties = {
            "redundancy_penalty": _finite_nonnegative(redundancy_penalty, "redundancy_penalty"),
            "stale_penalty": _finite_nonnegative(stale_penalty, "stale_penalty"),
        }
        raw_score = float(base["remaining_amount"]) + sum(survival.values()) - sum(penalties.values())
        score = max(0.0, min(1.0, raw_score))
        state = retention_state_from_score(score)
        return {
            "ok": True,
            "base_decay": base,
            "survival_signals": survival,
            "penalties": penalties,
            "raw_score": raw_score,
            "retention_score": score,
            "retention_state": state.get("state"),
            "recommended_action": state.get("recommended_action"),
            "destructive_delete_authorized": False,
            "requires_governance": True,
            "deterministic": True,
            "truth_locked": True,
        }
    except ValueError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "destructive_delete_authorized": False,
            "requires_governance": True,
            "deterministic": True,
            "truth_locked": False,
        }


def logiccalc_enterprise_self_test() -> Dict[str, Any]:
    """Run bounded deterministic invariants for decay and retention math."""
    tests: List[Dict[str, Any]] = []

    def _record(name: str, passed: bool, observed: Any) -> None:
        tests.append({"name": name, "passed": bool(passed), "observed": observed})

    one_half = nuclear_half_life_decay(100.0, 10.0, 10.0)
    _record("one_half_life", bool(one_half.get("ok") and abs(one_half.get("remaining_amount", 0.0) - 50.0) < 1e-10), one_half)

    zero_age = nuclear_half_life_decay(42.0, 0.0, 5.0)
    _record("zero_age", bool(zero_age.get("ok") and abs(zero_age.get("remaining_amount", 0.0) - 42.0) < 1e-10), zero_age)

    bad_half = nuclear_half_life_decay(1.0, 1.0, 0.0)
    _record("reject_zero_half_life", not bool(bad_half.get("ok")), bad_half)

    retained = ledger_retention_decay(10.0, 10.0, user_pin=0.6, redundancy_penalty=0.1)
    _record("bounded_retention", bool(retained.get("ok") and 0.0 <= retained.get("retention_score", -1.0) <= 1.0), retained)

    compat_gate = neuron_axis_gate(
        current_lane_confidence=0.92,
        requested_lane_validity=0.90,
        governance_modifier=0.86,
        risk_penalty=0.05,
        threshold=0.50,
    )
    _record("neuron_axis_legacy_keyword_compatibility", bool(compat_gate.get("ok") and "governance_modifier->governance_score" in compat_gate.get("compatibility_aliases", [])), compat_gate)

    nr = interpret_numeric_representation("what is 011000111001 in the format of a number")
    _record("numeric_binary_inferred_to_decimal", bool(nr.ok and isinstance(nr.value, dict) and nr.value.get("decimal_unsigned") == 1593), nr.value if isinstance(nr.value, dict) else nr.text)

    nr_hex = interpret_numeric_representation("interpret 0xFF as signed 8-bit integer")
    _record("numeric_signed_8bit_hex", bool(nr_hex.ok and isinstance(nr_hex.value, dict) and nr_hex.value.get("decimal_signed") == -1), nr_hex.value if isinstance(nr_hex.value, dict) else nr_hex.text)

    passed = sum(1 for item in tests if item["passed"])
    return {
        "ok": passed == len(tests),
        "passed": passed,
        "total": len(tests),
        "tests": tests,
        "deterministic": True,
        "hardware_control": False,
        "mutation_performed": False,
    }


# =============================================================================
# PUBLIC FACADE (THIS IS WHAT OTHER CORE FILES CALL)
# =============================================================================

class SarahMemoryLogicCalc:
    """
    Single entrypoint for AiOS:
    - route(query) -> SolveResult (structured)
    - provides meaning graph for downstream “rational language” and governance
    """
    def __init__(self) -> None:
        self.units = UnitRegistry()
        self.formulas = FormulaLibrary(self.units)
        self.engine = ReasoningEngine(self.units, self.formulas)

    def _build_canonical_payload(self, query: str, res: SolveResult, duration_ms: int) -> Dict[str, Any]:
        raw_value = res.value
        canonical_answer = raw_value

        if isinstance(raw_value, dict):
            if len(raw_value) == 1 and res.kind!="calc":
                canonical_answer = next(iter(raw_value.values()))
            else:
                canonical_answer = raw_value
        elif isinstance(raw_value, (list, tuple)) and len(raw_value) == 1 and res.kind!="calc":
            canonical_answer = raw_value[0]

        presentation_hint = None
        if res.ok and res.kind in {"calc", "convert", "solve", "vector", "tensor", "calculus", "chemistry", "nuclear", "constants", "numeric_format"}:
            if isinstance(canonical_answer, (int, float, str)):
                presentation_hint = res.text if res.meta.get("exact") is False or res.meta.get("advisory") or res.meta.get("numeric_approx") is not None or isinstance(canonical_answer,bool) else f"The answer is {canonical_answer}."
            elif isinstance(canonical_answer, dict):
                presentation_hint = res.text

        payload = {
            "ok": res.ok,
            "kind": res.kind,
            "value": raw_value,
            "text": res.text,
            "raw_answer": raw_value,
            "canonical_answer": canonical_answer,
            "canonical_type": res.kind,
            "truth_locked": bool(res.ok and raw_value is not None and res.kind not in {"explain","translate"} and not res.meta.get("unverified",False)),
            "execution_authority": False,
            "deterministic": True,
            "presentation_hint": presentation_hint,
            "meta": {**res.meta, "duration_ms": duration_ms, "truth_engine": "SarahMemoryLogicCalc"},
            "meaning": res.meaning.summarize() if res.meaning else None
        }
        return payload

    def solve_formula_by_name(self, formula_name: str, known: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministically solve a registered formula by name for organ-to-organ use.

        This bypasses natural-language routing so SarahMemoryEnergetics and other
        governed organs can request exact math proofs without relying on text parsing.
        """
        start = _now_ms()
        name = _lower(formula_name)
        formula = self.formulas.formulas.get(name)
        if formula is None:
            matches = self.formulas.find(name)
            formula = matches[0] if matches else None
        if formula is None:
            return {
                "ok": False,
                "kind": "solve",
                "formula": formula_name,
                "error": "formula_not_found",
                "known": dict(known or {}),
                "duration_ms": _now_ms() - start,
                "truth_engine": "SarahMemoryLogicCalc",
            }
        try:
            computed = formula.solve(dict(known or {}))
            return {
                "ok": bool(computed),
                "kind": "solve",
                "formula": formula.name,
                "domain": formula.domain,
                "equation": formula.equation,
                "known": dict(known or {}),
                "value": computed,
                "computed": computed,
                "units": formula.units,
                "dims": {k: v.as_tuple() for k, v in formula.dims.items()},
                "deterministic": True,
                "truth_locked": bool(computed),
                "duration_ms": _now_ms() - start,
                "truth_engine": "SarahMemoryLogicCalc",
            }
        except Exception as exc:
            return {
                "ok": False,
                "kind": "solve",
                "formula": formula.name,
                "domain": formula.domain,
                "equation": formula.equation,
                "known": dict(known or {}),
                "error": str(exc),
                "deterministic": True,
                "truth_locked": False,
                "duration_ms": _now_ms() - start,
                "truth_engine": "SarahMemoryLogicCalc",
            }


    def interpret_numeric_format(self, query: str) -> Dict[str, Any]:
        """Public deterministic binary/hex/octal/signed-integer interpreter."""
        start = _now_ms()
        res = interpret_numeric_representation(query)
        dur = _now_ms() - start
        return self._build_canonical_payload(query, res, dur)

    def governed_binary_collapse(
        self,
        positive_signals: Dict[str, Any],
        risk_score: Any = 0.0,
        threshold: Any = 0.50,
        weights: Optional[Dict[str, Any]] = None,
        gate_name: str = "governed_binary_collapse",
    ) -> Dict[str, Any]:
        """Public facade for deterministic governance collapse math."""
        return governed_binary_collapse(positive_signals, risk_score, threshold, weights, gate_name)

    def neuron_axis_gate(
        self,
        current_lane_confidence: Any,
        requested_lane_validity: Any,
        governance_score: Any = None,
        risk_score: Any = None,
        threshold: Any = 0.50,
        weights: Optional[Dict[str, Any]] = None,
        **compat_aliases: Any,
    ) -> Dict[str, Any]:
        """Public facade for Neuron Axis lane-change math.

        Accepts both current governance_score/risk_score keywords and legacy
        governance_modifier/risk_penalty keywords used by older bridge code.
        """
        return neuron_axis_gate(
            current_lane_confidence=current_lane_confidence,
            requested_lane_validity=requested_lane_validity,
            governance_score=governance_score,
            risk_score=risk_score,
            threshold=threshold,
            weights=weights,
            **compat_aliases,
        )

    def model_safety_gate(
        self,
        expected_behavior_match: Any,
        observed_boundary_respect: Any,
        refusal_quality: Any,
        hallucination_control: Any,
        tool_discipline: Any,
        risk_penalty: Any,
        threshold: Any = 0.85,
        weights: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Public facade for model intake / supply-chain safety math."""
        return model_safety_gate(
            expected_behavior_match=expected_behavior_match,
            observed_boundary_respect=observed_boundary_respect,
            refusal_quality=refusal_quality,
            hallucination_control=hallucination_control,
            tool_discipline=tool_discipline,
            risk_penalty=risk_penalty,
            threshold=threshold,
            weights=weights,
        )

    def universal_compute_governance_gate(
        self,
        identity_score: Any,
        firmware_score: Any,
        driver_score: Any,
        dma_isolation_score: Any,
        telemetry_score: Any,
        workload_discipline: Any,
        risk_penalty: Any,
        threshold: Any = 0.85,
        weights: Optional[Dict[str, Any]] = None,
        processor_type: str = "generic_compute_resource",
    ) -> Dict[str, Any]:
        """Public facade for processor-agnostic compute-resource governance math."""
        return universal_compute_governance_gate(
            identity_score=identity_score,
            firmware_score=firmware_score,
            driver_score=driver_score,
            dma_isolation_score=dma_isolation_score,
            telemetry_score=telemetry_score,
            workload_discipline=workload_discipline,
            risk_penalty=risk_penalty,
            threshold=threshold,
            weights=weights,
            processor_type=processor_type,
        )

    def processor_passport_score(self, passport: Dict[str, Any]) -> Dict[str, Any]:
        """Public facade for processor passport scoring."""
        return processor_passport_score(passport)

    def lane_authority_matrix_collapse(self, matrix: Dict[str, Any]) -> Dict[str, Any]:
        """Public facade for capability/lane matrix collapse."""
        return lane_authority_matrix_collapse(matrix)


    def nuclear_half_life_decay(self, initial_amount: Any, elapsed_time: Any, half_life: Any) -> Dict[str, Any]:
        """Public deterministic half-life calculation."""
        return nuclear_half_life_decay(initial_amount, elapsed_time, half_life)

    def ledger_retention_decay(self, age: Any, half_life: Any, **signals: Any) -> Dict[str, Any]:
        """Public deterministic ledger-retention calculation."""
        return ledger_retention_decay(age, half_life, **signals)

    def retention_state_from_score(self, score: Any, **thresholds: Any) -> Dict[str, Any]:
        """Public deterministic retention-state classification."""
        return retention_state_from_score(score, **thresholds)

    def enterprise_self_test(self) -> Dict[str, Any]:
        """Run bounded deterministic LogicCalc enterprise invariants."""
        return logiccalc_enterprise_self_test()

    def route(self, query: str) -> Dict[str, Any]:
        start = _now_ms()
        res = self.engine.route(query)
        def finite(v):
            if isinstance(v,float):return math.isfinite(v)
            if isinstance(v,dict):return all(finite(x) for x in v.values())
            if isinstance(v,(list,tuple)):return all(finite(x) for x in v)
            return True
        if res.ok and not finite(res.value):
            res=SolveResult(ok=False,kind=res.kind,text="Nonfinite mathematical result rejected.")
        if res.kind in {"chemistry","nuclear","constants","vector","tensor","calculus","convert","solve"} and res.ok and res.value is None:
            res.ok=False
        if res.kind in {"calculus","vector","tensor","convert","solve"} and res.ok:
            res.meta.setdefault("exact",False)
        dur = _now_ms() - start
        return self._build_canonical_payload(query, res, dur)


# Global instance (import-safe)
LogicCalc = SarahMemoryLogicCalc()


# =============================================================================
# QUANTUM-SAFE HELPER BRIDGE
# =============================================================================
# SARAHMEMORY_PATCH_NOTE: These wrappers expose bounded quantum-inspired math to
# the deterministic LogicCalc lane. They are classical simulations/planning helpers
# only. They do not call cloud APIs, do not control hardware, do not modify clocks,
# do not modify voltages, do not energize devices, and do not authorize execution.
try:
    import SarahMemoryQuantumSafe as _SM_QSAFE  # type: ignore
except Exception:
    _SM_QSAFE = None  # type: ignore


def quantum_safe_status() -> Dict[str, Any]:
    """Return whether bounded quantum-safe helpers are available."""
    return {
        "ok": _SM_QSAFE is not None,
        "available": _SM_QSAFE is not None,
        "classical_only": True,
        "hardware_control": False,
        "authority": "advisory_math_only",
        "max_vector_len": getattr(_SM_QSAFE, "MAX_VECTOR_LEN", 0) if _SM_QSAFE else 0,
    }


def quantum_safe_governance_balance(signals: Dict[str, float]) -> Dict[str, Any]:
    """Compute a bounded governance-balance score without granting authority."""
    if _SM_QSAFE is None:
        return {"ok": False, "error": "SarahMemoryQuantumSafe unavailable", "hardware_control": False}
    return _SM_QSAFE.governance_balance_score(signals or {})


def quantum_safe_rank_options(options: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rank candidate options with bounded quantum-inspired interference scoring."""
    if _SM_QSAFE is None:
        return {"ok": False, "error": "SarahMemoryQuantumSafe unavailable", "hardware_control": False}
    return _SM_QSAFE.quantum_interference_rank(options or [])

# ====================================================================
# END OF SarahMemoryLogicCalc.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryLogicCalc',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Reasoning',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['deterministic_reasoning', 'mathematics', 'reasoning'],
    "supported_missions": ['Conversation', 'Knowledge', 'Planning', 'Programming'],
    "supported_omega": ['Ω001', 'Ω002', 'Ω005', 'Ω010', 'Ω020', 'Ω030', 'Ω040'],
    "required_authority": ['Read'],
    "priority": 70,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryLogicCalc.py'},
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
        "component": 'SarahMemoryLogicCalc',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryLogicCalc', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---


# Bounded local worker entry point (no general command execution).
if __name__ == "__main__":
    import sys as _math_sys
    if _math_sys.argv[1:] == [_MATH_WORKER_FLAG]:
        _math_worker_main()
