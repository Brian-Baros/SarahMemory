"""--==The SarahMemory Project==--
File: SarahMemoryCanvasStudio.py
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

SarahMemory Canvas Studio -Art & Graphics Editing Engine
=====================================================================

OVERVIEW:
---------
Canvas Studio is the premier creative art engine for SarahMemory, providing
professional-grade graphics editing, image generation, and rendering capabilities.
This module serves as the foundation for all visual creativity within the
SarahMemory ecosystem.

CAPABILITIES:
-------------
1. Advanced Image Creation & Editing
- Multi-layer composition with blend modes
- Professional color correction and grading
- HDR and tone mapping
- Advanced filters and effects

2. AI-Powered Art Generation
- Text-to-image synthesis
- Style transfer and artistic effects
- Intelligent upscaling and enhancement
- Content-aware editing

3. Professional Graphics Tools
- Vector graphics support
- Brush engine with custom brushes
- Selection tools and masking
- Transform operations (rotate, scale, skew, perspective)

4. Rendering Pipeline
- High-quality anti-aliasing
- Batch processing capabilities
- Export to multiple formats (PNG, JPG, WebP, TIFF, SVG)
- ICC color profile management

5. Effects & Filters
- Gaussian/Motion/Box blur
- Edge detection (Sobel, Canny, Laplacian)
- Artistic filters (oil paint, watercolor, sketch)
- Color adjustment (HSL, curves, levels)
- Noise generation and reduction

INTEGRATION POINTS:
------------------
- SarahMemoryGlobals: Configuration and paths
- SarahMemoryDatabase: Store artwork metadata and history
- SarahMemoryAiFunctions: AI-powered generation and enhancement
- SarahMemoryLLM: Natural language art direction
- UnifiedAvatarController: Generate avatar assets

FILE STRUCTURE:
--------------
{DATA_DIR}/
canvas/
projects/          # Saved project files (.scp format)
exports/           # Final rendered outputs
cache/             # Temporary processing files
templates/         # Preset templates and styles
brushes/           # Custom brush definitions

USAGE EXAMPLES:
--------------
Basic canvas creation
studio = CanvasStudio()
canvas = studio.create_canvas(1920, 1080, "My Artwork")

Add layers and effects
layer1 = canvas.add_layer("Background")
layer1.fill_color((100, 150, 200))
layer1.apply_gradient("linear", colors=[(0,0,0), (255,255,255)])

AI generation
ai_image = studio.generate_from_prompt(
"A serene landscape with mountains and lakes at sunset",
style="photorealistic",
quality="high"
)

Apply professional effects
canvas.apply_effect("gaussian_blur", radius=5)
canvas.color_correct(brightness=10, contrast=15, saturation=5)

Export final artwork
studio.export_canvas(canvas, "masterpiece.png", format="PNG", quality=95)

TECHNICAL SPECIFICATIONS:
------------------------
- Color Depth: 8-bit, 16-bit, 32-bit float per channel
- Color Spaces: RGB, RGBA, CMYK, HSL, HSV, LAB
- Max Canvas Size: 16,384 x 16,384 pixels (hardware dependent)
- Supported Formats: PNG, JPG, WebP, TIFF, BMP, TGA, SVG, PDF
- Layer Blend Modes: 20+ modes including normal, multiply, screen, overlay
- Undo History: Configurable (default 50 steps)

PERFORMANCE NOTES:
-----------------
- GPU acceleration available when supported
- Multi-threaded processing for batch operations
- Intelligent caching for faster re-rendering
- Progressive rendering for large canvases
- Memory-efficient streaming for huge images

ERROR HANDLING:
--------------
All functions implement comprehensive error handling and logging.
Failures are gracefully handled with fallbacks where appropriate.
All exceptions are logged to SarahMemory unified logging system.

===============================================================================
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "C"
# ROLE = "creative_engine"
# CATEGORY = "graphics_and_art"
# USER_FACING = True
# UI_EXPOSURE = "candidate"
# DEPLOYMENT_TARGET = "addon"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = "gpu_optional"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "canvas_studio"
# FAMILY = "creative_studios"
# GOVERNANCE_LEVEL = "bounded"
# AUTONOMOUS_SAFE = True
# FRONTEND_CANDIDATE = True
# ADDON_CANDIDATE = True
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-11-01"
# VALIDATION_TIME = "10:11:54"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Professional art and graphics editing engine for image creation, editing, rendering, filters, layer workflows, and AI-assisted visual generation."
# --- SARAHMETA END ---

import os
import sys
import math
import contextlib
import functools
import copy
import tempfile
import shutil
import re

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

import json
import logging
import time
import threading
import traceback
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
from enum import Enum
import hashlib
import base64
from io import BytesIO

# Standard image processing
import numpy as np
import cv2

# Advanced imaging (attempt imports, fall back gracefully)
try:
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageOps, ImageChops
    PIL_AVAILABLE = True
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None
    ImageFilter = None
    ImageEnhance = None
    ImageOps = None
    ImageChops = None
    PIL_AVAILABLE = False
    logging.warning("[CanvasStudio] PIL/Pillow not available - some features disabled")

# Scientific computing
try:
    from scipy import ndimage
    from scipy.ndimage import gaussian_filter, median_filter
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logging.warning("[CanvasStudio] SciPy not available - some filters disabled")

# Import SarahMemory globals
try:
    import SarahMemoryGlobals as SMG
    DEBUG_MODE = SMG.DEBUG_MODE
except ImportError:
    SMG = None  # type: ignore
    DEBUG_MODE = True
    logging.warning("[CanvasStudio] Running in standalone mode without SarahMemoryGlobals")

DATA_DIR = str(getattr(SMG, "DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))) if SMG is not None else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================

# Version information
CANVAS_STUDIO_VERSION = "2.0.0"
CANVAS_STUDIO_BUILD = "20251204"  # Internal project serialization build; preserved
CANVAS_STUDIO_RELEASE = "9.1.0a"

# Directory structure
try:
    # Prefer centralized v9.0.0 paths
    CANVAS_DIR = SMG.CANVAS_DIR
    CANVAS_PROJECTS_DIR = SMG.CANVAS_PROJECTS_DIR
    CANVAS_EXPORTS_DIR = SMG.CANVAS_EXPORTS_DIR
    CANVAS_CACHE_DIR = SMG.CANVAS_CACHE_DIR
    CANVAS_BRUSHES_DIR = getattr(SMG, "CANVAS_BRUSHES_DIR", os.path.join(CANVAS_DIR, "brushes"))
    CANVAS_TEMPLATES_DIR = SMG.CANVAS_TEMPLATES_DIR
except Exception:
    CANVAS_DIR = os.path.join(DATA_DIR, "canvas")
    CANVAS_PROJECTS_DIR = os.path.join(CANVAS_DIR, "projects")
    CANVAS_EXPORTS_DIR = os.path.join(CANVAS_DIR, "exports")
    CANVAS_CACHE_DIR = os.path.join(CANVAS_DIR, "cache")
    CANVAS_BRUSHES_DIR = os.path.join(CANVAS_DIR, "brushes")
    CANVAS_TEMPLATES_DIR = os.path.join(CANVAS_DIR, "templates")

# Directories are created lazily by CanvasStudio.__init__ to keep imports side-effect free.
CANVAS_BRUSHES_DIR = os.path.join(CANVAS_DIR, "brushes")

# Canvas limitations
MAX_CANVAS_WIDTH = 16384
MAX_CANVAS_HEIGHT = 16384
MIN_CANVAS_WIDTH = 1
MIN_CANVAS_HEIGHT = 1
DEFAULT_CANVAS_WIDTH = 1920
DEFAULT_CANVAS_HEIGHT = 1080

# Color depth options
COLOR_DEPTH_8BIT = 8
COLOR_DEPTH_16BIT = 16
COLOR_DEPTH_32BIT = 32

# Supported file formats
SUPPORTED_EXPORT_FORMATS = ["PNG", "JPG", "JPEG", "WEBP", "TIFF", "BMP", "TGA", "SVG", "PDF"]
SUPPORTED_IMPORT_FORMATS = ["PNG", "JPG", "JPEG", "WEBP", "TIFF", "BMP", "TGA", "GIF"]

# Default settings
DEFAULT_UNDO_HISTORY = 50
DEFAULT_JPEG_QUALITY = 90
DEFAULT_PNG_COMPRESSION = 6
# V9.1.0a bounded local-first raster and persistence budgets. Override only
# downward on constrained deployments through existing globals/environment.
def _canvas_budget(name: str, default: int, maximum: int) -> int:
    try:
        return max(1, min(maximum, int(os.getenv(name, str(default)))))
    except (TypeError, ValueError, OverflowError):
        return default

CANVAS_MAX_PIXELS = _canvas_budget("SARAH_CANVAS_MAX_PIXELS", 8_388_608, 16_777_216)
CANVAS_MAX_LAYER_BYTES = _canvas_budget("SARAH_CANVAS_MAX_LAYER_BYTES", 128 * 1024 * 1024, 256 * 1024 * 1024)
CANVAS_MAX_HISTORY_BYTES = _canvas_budget("SARAH_CANVAS_MAX_HISTORY_BYTES", 128 * 1024 * 1024, 256 * 1024 * 1024)
CANVAS_MAX_LAYERS = _canvas_budget("SARAH_CANVAS_MAX_LAYERS", 32, 64)
CANVAS_MAX_IMAGE_BYTES = _canvas_budget("SARAH_CANVAS_MAX_IMAGE_BYTES", 32 * 1024 * 1024, 64 * 1024 * 1024)
CANVAS_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
CANVAS_MAX_PROJECT_BYTES = _canvas_budget("SARAH_CANVAS_MAX_PROJECT_BYTES", 256 * 1024 * 1024, 512 * 1024 * 1024)
CANVAS_MAX_AVATAR_STREAMS = 4
CANVAS_MAX_OCR_OBSERVATIONS = 256
CANVAS_MAX_OCR_PASSES = 8
CANVAS_OCR_DEADLINE_SECONDS = 10.0
_CANVAS_PROJECT_IO_LOCK = threading.RLock()  # serialize local studio project I/O

def _synchronized_project_io(fn):
    @functools.wraps(fn)
    def guarded(*args, **kwargs):
        with _CANVAS_PROJECT_IO_LOCK:
            return fn(*args, **kwargs)
    return guarded

def _strict_image_dimensions(width: Any, height: Any, *, depth: int = 8) -> Tuple[int, int]:
    w, h = int(width), int(height)
    if w <= 0 or h <= 0 or w > MAX_CANVAS_WIDTH or h > MAX_CANVAS_HEIGHT:
        raise ValueError("invalid_canvas_dimensions")
    if depth not in (COLOR_DEPTH_8BIT, COLOR_DEPTH_16BIT, COLOR_DEPTH_32BIT):
        raise ValueError("unsupported_canvas_depth")
    if w * h > CANVAS_MAX_PIXELS or w * h * 4 * (4 if depth == 32 else (2 if depth == 16 else 1)) > CANVAS_MAX_LAYER_BYTES:
        raise ValueError("canvas_allocation_budget_exceeded")
    return w, h

def _validate_image_byte_count(data: bytes) -> None:
    if not isinstance(data, (bytes, bytearray)) or not data or len(data) > CANVAS_MAX_IMAGE_BYTES:
        raise ValueError("image_input_size_exceeded")

def _check_image_header(raw: bytes) -> Tuple[int, int]:
    """Require Pillow header inspection before any image decompression."""
    _validate_image_byte_count(raw)
    if not PIL_AVAILABLE or Image is None:
        raise ValueError("image_header_inspector_unavailable")
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        _strict_image_dimensions(w, h)
        if im.format not in {"PNG", "JPEG", "WEBP", "TIFF", "BMP", "GIF", "TGA"}:
            raise ValueError("unsupported_image_encoding")
        return int(w), int(h)

def _bounded_image_file(path: str) -> bytes:
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError("image_path_not_regular_file")
    st = os.stat(path)
    if st.st_size <= 0 or st.st_size > CANVAS_MAX_IMAGE_BYTES:
        raise ValueError("image_input_size_exceeded")
    with open(path, 'rb') as fh:
        raw = fh.read(CANVAS_MAX_IMAGE_BYTES + 1)
    _check_image_header(raw)
    return raw

def _depth_nbytes(width: int, height: int, depth: int) -> int:
    return int(width) * int(height) * 4 * {8: 1, 16: 2, 32: 4}[depth]

def _project_manifest_safe_path(filepath: str) -> str:
    path = os.path.abspath(os.fspath(filepath))
    if os.path.islink(path) or os.path.islink(_project_layer_dir(path)):
        raise ValueError("project_symlink_not_allowed")
    return path



# ============================================================================
# ENUMERATIONS
# ============================================================================

class BlendMode(Enum):
    """Layer blend modes for compositing"""
    NORMAL = "normal"
    MULTIPLY = "multiply"
    SCREEN = "screen"
    OVERLAY = "overlay"
    HARD_LIGHT = "hard_light"
    SOFT_LIGHT = "soft_light"
    DARKEN = "darken"
    LIGHTEN = "lighten"
    COLOR_DODGE = "color_dodge"
    COLOR_BURN = "color_burn"
    LINEAR_DODGE = "linear_dodge"
    LINEAR_BURN = "linear_burn"
    DIFFERENCE = "difference"
    EXCLUSION = "exclusion"
    HUE = "hue"
    SATURATION = "saturation"
    COLOR = "color"
    LUMINOSITY = "luminosity"


class FilterType(Enum):
    """Available image filters"""
    BLUR_GAUSSIAN = "gaussian_blur"
    BLUR_BOX = "box_blur"
    BLUR_MOTION = "motion_blur"
    SHARPEN = "sharpen"
    EDGE_SOBEL = "edge_sobel"
    EDGE_CANNY = "edge_canny"
    EDGE_LAPLACIAN = "edge_laplacian"
    EMBOSS = "emboss"
    CONTOUR = "contour"
    FIND_EDGES = "find_edges"
    NOISE_GAUSSIAN = "noise_gaussian"
    NOISE_SALT_PEPPER = "noise_salt_pepper"
    DENOISE = "denoise"
    OIL_PAINT = "oil_paint"
    WATERCOLOR = "watercolor"
    SKETCH = "sketch"
    CARTOON = "cartoon"
    VIGNETTE = "vignette"
    SEPIA = "sepia"
    VINTAGE = "vintage"


class GradientType(Enum):
    """Gradient fill types"""
    LINEAR = "linear"
    RADIAL = "radial"
    ANGULAR = "angular"
    REFLECTED = "reflected"
    DIAMOND = "diamond"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def ensure_canvas_directories():
    """Create all required Canvas Studio directories"""
    directories = [
        CANVAS_DIR,
        CANVAS_PROJECTS_DIR,
        CANVAS_EXPORTS_DIR,
        CANVAS_CACHE_DIR,
        CANVAS_TEMPLATES_DIR,
        CANVAS_BRUSHES_DIR
    ]
    
    for directory in directories:
        try:
            os.makedirs(directory, exist_ok=True)
        except Exception as e:
            logging.error(f"[CanvasStudio] Failed to create directory {directory}: {e}")


def validate_canvas_dimensions(width: int, height: int) -> Tuple[int, int]:
    """Bound raster dimensions by pixel/byte budgets; reject unsafe allocations."""
    return _strict_image_dimensions(width, height)


def generate_unique_id() -> str:
    """Generate a unique identifier for canvas objects"""
    timestamp = datetime.now().isoformat()
    random_component = os.urandom(8)
    combined = f"{timestamp}{random_component}".encode()
    return hashlib.sha256(combined).hexdigest()[:16]


def clamp_color(value: Union[int, float], depth: int = 8) -> int:
    """Clamp color values to valid range based on color depth"""
    if depth == 8:
        return max(0, min(255, int(value)))
    elif depth == 16:
        return max(0, min(65535, int(value)))
    else:
        return max(0.0, min(1.0, float(value)))


def rgb_to_hsv(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Convert RGB to HSV color space"""
    r, g, b = r/255.0, g/255.0, b/255.0
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    diff = max_c - min_c
    
    if diff == 0:
        h = 0
    elif max_c == r:
        h = (60 * ((g - b) / diff) + 360) % 360
    elif max_c == g:
        h = (60 * ((b - r) / diff) + 120) % 360
    else:
        h = (60 * ((r - g) / diff) + 240) % 360
    
    s = 0 if max_c == 0 else (diff / max_c)
    v = max_c
    
    return h, s, v


def hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
    """Convert HSV to RGB color space"""
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    
    if 0 <= h < 60:
        r, g, b = c, x, 0
    elif 60 <= h < 120:
        r, g, b = x, c, 0
    elif 120 <= h < 180:
        r, g, b = 0, c, x
    elif 180 <= h < 240:
        r, g, b = 0, x, c
    elif 240 <= h < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
    
    return int((r + m) * 255), int((g + m) * 255), int((b + m) * 255)


# ============================================================================
# INTERNAL PIXEL / CONTRACT HELPERS
# ============================================================================

def _depth_max_value(depth: int) -> float:
    """Return the numeric full-scale value for a layer depth."""
    if int(depth) == COLOR_DEPTH_16BIT:
        return 65535.0
    if int(depth) == COLOR_DEPTH_32BIT:
        return 1.0
    return 255.0


def _depth_dtype(depth: int):
    if int(depth) == COLOR_DEPTH_16BIT:
        return np.uint16
    if int(depth) == COLOR_DEPTH_32BIT:
        return np.float32
    return np.uint8


def _coerce_rgba_color_for_depth(color: Tuple[int, int, int, int], depth: int) -> np.ndarray:
    """Coerce an RGBA color tuple into the layer's native depth.

    User-facing colors may be supplied as conventional 0-255 RGBA values. For
    16-bit layers those values are scaled up; for 32-bit float layers they are
    normalized into 0.0-1.0. Existing full-range 16-bit / normalized float values
    are also accepted.
    """
    if color is None:
        color = (255, 255, 255, 255)
    if len(color) == 3:
        color = (*color, 255)
    arr = np.asarray(color[:4], dtype=np.float32)
    depth = int(depth)
    if depth == COLOR_DEPTH_32BIT:
        if float(np.nanmax(arr)) > 1.0:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0).astype(np.float32)
    if depth == COLOR_DEPTH_16BIT:
        if float(np.nanmax(arr)) <= 255.0:
            arr = arr * 257.0
        return np.clip(arr, 0, 65535).astype(np.uint16)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _rgba_to_float01(data: np.ndarray, depth: int) -> np.ndarray:
    """Convert native RGBA data into float32 0..1 RGBA."""
    if data is None:
        return np.zeros((1, 1, 4), dtype=np.float32)
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.full_like(arr, _depth_max_value(depth))], axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), _depth_max_value(depth), dtype=arr.dtype)
        arr = np.concatenate([arr, alpha], axis=2)
    elif arr.ndim != 3 or arr.shape[2] < 4:
        raise ValueError("image_data_must_be_rgba_compatible")
    arr = arr[:, :, :4].astype(np.float32, copy=False)
    max_value = _depth_max_value(depth)
    if max_value <= 0:
        max_value = 255.0
    return np.clip(arr / max_value, 0.0, 1.0).astype(np.float32)


def _float01_to_rgba_depth(data: np.ndarray, depth: int) -> np.ndarray:
    """Convert float32 0..1 RGBA data into the requested native depth."""
    arr = np.clip(np.asarray(data, dtype=np.float32), 0.0, 1.0)
    if int(depth) == COLOR_DEPTH_32BIT:
        return arr.astype(np.float32)
    if int(depth) == COLOR_DEPTH_16BIT:
        return np.round(arr * 65535.0).astype(np.uint16)
    return np.round(arr * 255.0).astype(np.uint8)


def _rgba_to_uint8(data: np.ndarray, depth: int) -> np.ndarray:
    return _float01_to_rgba_depth(_rgba_to_float01(data, depth), COLOR_DEPTH_8BIT)


def _rgb_uint8_from_layer(layer: "CanvasLayer") -> Tuple[np.ndarray, np.ndarray]:
    rgba = _rgba_to_uint8(layer.data, layer.depth)
    return rgba[:, :, :3].copy(), rgba[:, :, 3].copy()


def _write_rgb_uint8_to_layer(layer: "CanvasLayer", rgb: np.ndarray, alpha: Optional[np.ndarray] = None) -> None:
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    if alpha is None:
        try:
            alpha = _rgba_to_uint8(layer.data, layer.depth)[:, :, 3]
        except Exception:
            alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha, 0, 255).astype(np.uint8)])
    layer.data = _float01_to_rgba_depth(rgba.astype(np.float32) / 255.0, layer.depth)


def _normalize_export_format(fmt: str) -> str:
    fmt = (fmt or "PNG").strip().upper().lstrip('.')
    if fmt == "JPG":
        return "JPEG"
    return fmt


def _project_layer_dir(filepath: str) -> str:
    root, ext = os.path.splitext(filepath)
    if ext.lower() != ".scp":
        root = filepath
    return root + "_layers"


def _parse_dt(value: Any, default: Optional[datetime] = None) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except Exception:
            pass
    return default or datetime.now()


def _safe_imwrite(path: str, image: np.ndarray, params: Optional[List[int]] = None) -> bool:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        ok = cv2.imwrite(path, image, params or [])
        return bool(ok) and os.path.isfile(path) and os.path.getsize(path) > 0
    except Exception as exc:
        logging.error(f"[CanvasStudio] Image write failed for {path}: {exc}")
        return False



# ============================================================================
# LOCAL-FIRST IMAGE GENERATION / OUTPUT VERIFICATION CONTRACTS
# ============================================================================

LANE_LOCAL = "LOCAL"
LANE_AUTO = "AUTO"
LANE_API = "API"
LANE_OFFLINE = "OFFLINE"
LANE_VALUES = {LANE_LOCAL, LANE_AUTO, LANE_API, LANE_OFFLINE}

ARTIFACT_VERIFIED = "verified_generated_image"
ARTIFACT_UNVERIFIED = "generated_unverified"
ARTIFACT_PLACEHOLDER = "placeholder_preview"
ARTIFACT_FAILED = "generation_failed"

_CANVAS_STOPWORDS = {
    "a", "an", "and", "are", "art", "create", "draw", "for", "from", "generate", "give", "image", "in",
    "make", "me", "of", "on", "picture", "please", "render", "show", "the", "to", "with", "write",
}
_KNOWN_VISUAL_SUBJECTS = {
    "cat", "cats", "dog", "dogs", "person", "people", "woman", "man", "girl", "boy", "avatar", "robot", "car",
    "truck", "city", "street", "building", "logo", "shirt", "backpack", "sunglasses", "glasses", "hat", "apple",
    "phone", "computer", "keyboard", "mouse", "screen", "mountain", "lake", "tree", "house", "bird", "horse",
}


def _normalize_lane_mode(lane: Optional[str] = None) -> str:
    """Normalize the active creative lane without owning the global lane system."""
    candidates = [lane]
    try:
        if SMG is not None:
            for attr in ("LANE", "ACTIVE_LANE", "CURRENT_LANE", "SARAH_LANE", "CREATIVE_LANE", "IMAGE_LANE"):
                value = getattr(SMG, attr, None)
                if value:
                    candidates.append(str(value))
    except Exception:
        pass
    candidates.extend([os.getenv("SARAH_CANVAS_LANE"), os.getenv("SARAH_LANE")])
    for value in candidates:
        if value is None:
            continue
        lane_value = str(value).strip().upper()
        if lane_value in ("LOCAL_ONLY", "LOCAL-FIRST", "LOCAL_FIRST"):
            lane_value = LANE_LOCAL
        if lane_value in ("ONLINE", "CLOUD", "REMOTE"):
            lane_value = LANE_API
        if lane_value in LANE_VALUES:
            return lane_value
    return LANE_AUTO


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value or b"").hexdigest()


def _stable_json_hash(value: Any) -> str:
    try:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8", errors="replace")
    except Exception:
        payload = repr(value).encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


def _normalize_word(value: str) -> str:
    return "".join(ch for ch in str(value or "").lower() if ch.isalnum() or ch in ("+", "#", ".")).strip()


def _extract_quoted_text(prompt: str) -> List[str]:
    import re as _re
    found: List[str] = []
    for pattern in (r'"([^"]{1,160})"', r"'([^']{1,160})'"):
        for item in _re.findall(pattern, prompt or ""):
            value = str(item).strip()
            if value and value not in found:
                found.append(value)
    return found


def _extract_expected_subjects(prompt: str) -> List[str]:
    import re as _re
    text = (prompt or "").lower()
    tokens = [_normalize_word(t) for t in _re.findall(r"[A-Za-z0-9+#.]{2,}", text)]
    subjects: List[str] = []
    for token in tokens:
        if not token or token in _CANVAS_STOPWORDS:
            continue
        singular = token[:-1] if token.endswith("s") and len(token) > 3 else token
        if token in _KNOWN_VISUAL_SUBJECTS or singular in _KNOWN_VISUAL_SUBJECTS:
            item = singular if singular in _KNOWN_VISUAL_SUBJECTS else token
            if item not in subjects:
                subjects.append(item)
    return subjects[:32]


def _decode_image_bytes_rgba(img_bytes: bytes, width: int, height: int) -> Optional[np.ndarray]:
    """Inspect encoded dimensions and size before any decompression or resize."""
    try:
        width, height = _strict_image_dimensions(width, height)
        _check_image_header(img_bytes)
        with Image.open(BytesIO(img_bytes)) as im:
            im.load()
            im = im.convert("RGBA")
            if im.size != (width, height):
                im = im.resize((width, height), resample=Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(im))
    except Exception as exc:
        logging.warning("[CanvasStudio] Rejected image input: %s", exc)
        return None


def _ocr_preprocess_bgr(bgr: np.ndarray) -> np.ndarray:
    """Return the legacy high-contrast OCR preprocessing surface."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        pass
    gray = cv2.bilateralFilter(gray, 5, 55, 55)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)


def _ocr_preprocess_variants_bgr(bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Build a bounded deterministic set of OCR preprocessing variants.

    The variants are local image transforms only. They do not call an LLM, a
    network provider, or a filesystem scanner. Coordinates are mapped back to
    the original image using the returned scale values.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
    except Exception:
        enhanced = gray
    enhanced = cv2.bilateralFilter(enhanced, 5, 55, 55)
    adaptive = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9
    )
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    variants: List[Dict[str, Any]] = [
        {"name": "clahe_bilateral_adaptive", "image": adaptive, "scale_x": 1.0, "scale_y": 1.0},
        {"name": "otsu", "image": otsu, "scale_x": 1.0, "scale_y": 1.0},
        {"name": "inverted", "image": cv2.bitwise_not(adaptive), "scale_x": 1.0, "scale_y": 1.0},
    ]

    # Upscaling can materially help small rendered text, but is deliberately
    # bounded so a large canvas does not trigger a memory/CPU spike.
    height, width = gray.shape[:2]
    if max(width, height) <= 1800:
        upscaled = cv2.resize(adaptive, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        variants.append({"name": "upscaled_2x", "image": upscaled, "scale_x": 2.0, "scale_y": 2.0})
    return variants


def _sha256_ndarray(value: np.ndarray) -> str:
    """Hash ndarray bytes without creating a second full-size byte string."""
    arr = np.ascontiguousarray(value)
    try:
        return hashlib.sha256(memoryview(arr).cast("B")).hexdigest()
    except Exception:
        return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


class CanvasGenerationManifest:
    """Serializable creative intent contract for image generation and verification."""

    SCHEMA = "SarahMemory.canvas.generation_intent.v1"

    @staticmethod
    def build(
        *,
        prompt: str,
        width: int,
        height: int,
        style: str = "default",
        quality: str = "standard",
        lane: Optional[str] = None,
        expected_subjects: Optional[List[str]] = None,
        expected_text: Optional[List[str]] = None,
        verification_required: bool = True,
        minimum_confidence: float = 0.75,
    ) -> Dict[str, Any]:
        prompt_text = str(prompt or "").strip()
        manifest = {
            "schema": CanvasGenerationManifest.SCHEMA,
            "task": "image.generate",
            "prompt": prompt_text,
            "prompt_hash": _stable_json_hash({"prompt": prompt_text}),
            "width": int(width),
            "height": int(height),
            "style": str(style or "default"),
            "quality": str(quality or "standard"),
            "lane": _normalize_lane_mode(lane),
            "expected_subjects": list(expected_subjects) if expected_subjects is not None else _extract_expected_subjects(prompt_text),
            "expected_text": list(expected_text) if expected_text is not None else _extract_quoted_text(prompt_text),
            "verification_required": bool(verification_required),
            "minimum_confidence": float(max(0.0, min(1.0, minimum_confidence))),
            "created_at": datetime.now().isoformat(),
            "local_first": True,
            "execution_authority": False,
            "direct_provider_calls": False,
        }
        manifest["manifest_hash"] = _stable_json_hash(manifest)
        return manifest


class LocalImageGenerationBackend:
    """Bounded adapter for explicit local image backends.

    It never scans the filesystem and never calls network endpoints. It only calls
    known in-process SarahMemory/local hooks if they are installed and callable.
    """

    MODULE_FUNCTIONS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("SarahMemoryLocalImageGenerator", ("generate_image", "image_generate", "generate")),
        ("SarahMemoryImageGenerator", ("generate_image", "image_generate", "generate")),
        ("SarahMemoryDiffusionLocal", ("generate_image", "image_generate", "txt2img", "generate")),
        ("SarahMemoryStableDiffusion", ("generate_image", "image_generate", "txt2img", "generate")),
        ("SarahMemoryAPI", ("generate_image_local", "local_image_generate", "generate_local_image", "image_generate_local")),
    )

    def __init__(self):
        self.name = "local_image_backend"
        self.execution_authority = False
        self.network_authority = False

    _registry_generation_lock = threading.Lock()

    @staticmethod
    def _registry_selection():
        # Registry owns model selection. Do not scan, download, or mutate it here.
        try:
            from SarahMemoryLLM import get_active_model_record
            record = get_active_model_record("image_generation", refresh=False)
            if (record.get("installed") and not record.get("missing")
                    and record.get("active_allowed", True) is not False
                    and record.get("adapter_type") == "diffusers"
                    and record.get("path") and os.path.isdir(record["path"])):
                return record
        except Exception:
            pass
        return {}

    def _generate_registry_model(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Explicit local Diffusers candidate, one GPU job, no remote/custom code."""
        failed = {"ok": False, "status": "local_image_model_unavailable", "provider": "local_registry_diffusers",
                  "artifact_type": ARTIFACT_FAILED, "network_used": False, "execution_authority": False}
        rec = self._registry_selection()
        if not rec:
            return failed
        if not self._registry_generation_lock.acquire(blocking=False):
            return dict(failed, status="local_image_model_busy")
        pipe = None
        try:
            width, height = int(manifest["width"]), int(manifest["height"])
            if min(width, height) < 256 or max(width, height) > 1024 or width % 8 or height % 8:
                return dict(failed, status="local_image_dimensions_unsupported")
            model_index = Path(rec["path"]) / "model_index.json"
            if not model_index.is_file() or model_index.stat().st_size > 65536:
                return dict(failed, status="local_image_model_index_invalid")
            spec = json.loads(model_index.read_text(encoding="utf-8"))
            allowed = {"StableDiffusionPipeline", "StableDiffusionXLPipeline", "FluxPipeline"}
            name = spec.get("_class_name")
            if name not in allowed:
                return dict(failed, status="local_image_pipeline_unsupported")
            # Reject custom component libraries rather than importing code from weights.
            for key, value in spec.items():
                if not key.startswith("_") and isinstance(value, list) and value and value[0] not in {None, "diffusers", "transformers", "stable_diffusion", "stable_diffusion_xl"}:
                    return dict(failed, status="local_image_custom_component_rejected")
            import torch
            import diffusers
            if not torch.cuda.is_available():
                return dict(failed, status="local_image_cuda_unavailable")
            if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
                return dict(failed, status="local_image_gpu_memory_insufficient")
            cls = getattr(diffusers, name)
            pipe = cls.from_pretrained(rec["path"], local_files_only=True, use_safetensors=True,
                                       torch_dtype=torch.float16)
            pipe = pipe.to("cuda")
            prompt = str(manifest.get("prompt") or "")[:8192]
            style = str(manifest.get("style") or "default")[:100]
            if style != "default":
                prompt += ", visual style: " + style
            steps = 4 if name == "FluxPipeline" else 25
            with torch.inference_mode():
                generated = pipe(prompt=prompt, width=width, height=height, num_inference_steps=steps)
            if getattr(generated, "nsfw_content_detected", None) and any(generated.nsfw_content_detected):
                return dict(failed, status="local_image_safety_rejected")
            image = generated.images[0]
            stream = BytesIO()
            image.save(stream, format="PNG")
            data = stream.getvalue()
            _check_image_header(data)
            return dict(failed, ok=True, status=ARTIFACT_UNVERIFIED, artifact_type=ARTIFACT_UNVERIFIED,
                        image_bytes=data, mime="image/png")
        except Exception as exc:
            return dict(failed, status="local_image_model_failed", error=type(exc).__name__)
        finally:
            del pipe
            self._registry_generation_lock.release()

    def capabilities(self) -> Dict[str, Any]:
        available = []
        for module_name, function_names in self.MODULE_FUNCTIONS:
            try:
                module = __import__(module_name)
            except Exception:
                continue
            for fn_name in function_names:
                if callable(getattr(module, fn_name, None)):
                    available.append({"module": module_name, "function": fn_name})
        return {
            "ok": True,
            "backend": self.name,
            "available_hooks": available,
            "available": bool(available or self._registry_selection()),
            "registry_model_selected": bool(self._registry_selection()),
            "local_first": True,
            "network_authority": False,
            "execution_authority": False,
        }

    @staticmethod
    def _extract_bytes(result: Any) -> Tuple[Optional[bytes], Optional[str], Dict[str, Any]]:
        """Accept bounded decoded images from existing provider contracts."""
        metadata: Dict[str, Any] = {}
        mime = "image/png"
        value = None
        try:
            if isinstance(result, (bytes, bytearray)):
                value = bytes(result)
            elif isinstance(result, dict):
                metadata = {k: v for k, v in result.items() if k not in {"bytes", "image_bytes", "b64", "image_base64", "data"}}
                mime = str(result.get("mime") or result.get("content_type") or "image/png")
                raw = result.get("bytes") or result.get("image_bytes") or result.get("data")
                if isinstance(raw, (bytes, bytearray)):
                    value = bytes(raw)
                elif isinstance(result.get("b64") or result.get("image_base64"), str):
                    token = result.get("b64") or result.get("image_base64")
                    if len(token) > (CANVAS_MAX_IMAGE_BYTES * 4 // 3 + 256):
                        raise ValueError("base64_input_size_exceeded")
                    value = base64.b64decode(token, validate=True)
                elif isinstance(result.get("path") or result.get("filepath") or result.get("file"), str):
                    value = _bounded_image_file(result.get("path") or result.get("filepath") or result.get("file"))
            if value is not None:
                _check_image_header(value)
                return value, mime, metadata
        except Exception as exc:
            metadata["read_error"] = str(exc)
        return None, None, metadata

    def generate(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(manifest.get("prompt") or "")
        width = int(manifest.get("width") or DEFAULT_CANVAS_WIDTH)
        height = int(manifest.get("height") or DEFAULT_CANVAS_HEIGHT)
        style = str(manifest.get("style") or "default")
        quality = str(manifest.get("quality") or "standard")
        if self._registry_selection():
            return self._generate_registry_model(manifest)
        attempted: List[str] = []
        for module_name, function_names in self.MODULE_FUNCTIONS:
            try:
                module = __import__(module_name)
            except Exception as exc:
                attempted.append(f"{module_name}:import_unavailable:{exc}")
                continue
            for fn_name in function_names:
                fn = getattr(module, fn_name, None)
                if not callable(fn):
                    continue
                attempted.append(f"{module_name}.{fn_name}")
                try:
                    try:
                        result = fn(prompt=prompt, width=width, height=height, style=style, quality=quality, lane=LANE_LOCAL, manifest=manifest)
                    except TypeError:
                        try:
                            result = fn(prompt=prompt, width=width, height=height, style=style, quality=quality)
                        except TypeError:
                            result = fn(prompt, width, height)
                    img_bytes, mime, meta = self._extract_bytes(result)
                    if img_bytes:
                        return {
                            "ok": True,
                            "status": ARTIFACT_UNVERIFIED,
                            "artifact_type": ARTIFACT_UNVERIFIED,
                            "provider": f"{module_name}.{fn_name}",
                            "image_bytes": img_bytes,
                            "mime": mime or "image/png",
                            "metadata": meta,
                            "attempted": attempted,
                            "network_used": False,
                            "execution_authority": False,
                        }
                except Exception as exc:
                    attempted.append(f"{module_name}.{fn_name}:failed:{exc}")
        return {
            "ok": False,
            "status": "local_image_backend_unavailable",
            "artifact_type": ARTIFACT_FAILED,
            "provider": "none",
            "image_bytes": None,
            "mime": None,
            "attempted": attempted,
            "network_used": False,
            "execution_authority": False,
        }


class CanvasOutputVerifier:
    """Local-first image readback, visual analysis, and verification helper."""

    SCHEMA = "SarahMemory.canvas.output_verification.v1"
    ANALYSIS_SCHEMA = "SarahMemory.canvas.visual_analysis.v1"

    def __init__(self):
        self.execution_authority = False

    @staticmethod
    def _bbox_iou(a: List[int], b: List[int]) -> float:
        if len(a) != 4 or len(b) != 4:
            return 0.0
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    @staticmethod
    def _normalize_ocr_text(value: Any) -> str:
        return "".join(ch.lower() for ch in str(value or "") if ch.isalnum())

    def _fuse_ocr_boxes(self, boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Fuse repeated OCR observations only when text and geometry agree."""
        fused: List[Dict[str, Any]] = []
        for item in sorted(boxes[:CANVAS_MAX_OCR_OBSERVATIONS], key=lambda row: float(row.get("confidence") or 0.0), reverse=True):
            text_key = self._normalize_ocr_text(item.get("text"))
            bbox = [int(v) for v in (item.get("bbox") or [])[:4]]
            if not text_key or len(bbox) != 4:
                continue
            match = None
            for existing in fused:
                if self._normalize_ocr_text(existing.get("text")) != text_key:
                    continue
                if self._bbox_iou(existing.get("bbox") or [], bbox) >= 0.25:
                    match = existing
                    break
            if match is None:
                clean = dict(item)
                clean["bbox"] = bbox
                clean["votes"] = 1
                clean["variants"] = [str(item.get("preprocess_variant") or "unknown")]
                clean["psm_modes"] = [int(item.get("psm") or 0)]
                fused.append(clean)
                continue
            votes = int(match.get("votes") or 1) + 1
            previous_conf = float(match.get("confidence") or 0.0)
            new_conf = float(item.get("confidence") or 0.0)
            match["confidence"] = min(0.99, ((previous_conf * (votes - 1)) + new_conf) / votes + min(0.08, 0.015 * (votes - 1)))
            match["votes"] = votes
            variant = str(item.get("preprocess_variant") or "unknown")
            if variant not in match["variants"]:
                match["variants"].append(variant)
            psm = int(item.get("psm") or 0)
            if psm not in match["psm_modes"]:
                match["psm_modes"].append(psm)
        return sorted(fused, key=lambda row: ((row.get("bbox") or [0, 0])[1], (row.get("bbox") or [0, 0])[0]))

    @staticmethod
    def _text_region_fallback(bgr: np.ndarray, error: str = "") -> Dict[str, Any]:
        """Detect likely text regions without claiming to have read their contents."""
        try:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 80, 180)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (12, 3))
            dilated = cv2.dilate(edges, kernel, iterations=1)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            regions = []
            for c in sorted(contours, key=cv2.contourArea, reverse=True)[:80]:
                x, y, w, h = cv2.boundingRect(c)
                if w >= 24 and h >= 8:
                    regions.append({
                        "bbox": [int(x), int(y), int(x + w), int(y + h)],
                        "confidence": 0.25,
                        "geometry_only": True,
                    })
            return {
                "available": False,
                "engine": "text_region_fallback",
                "error": error,
                "text": [],
                "boxes": regions,
                "evidence": {
                    "ocr_text_available": False,
                    "geometry_only": True,
                    "execution_authority": False,
                },
            }
        except Exception as exc:
            return {
                "available": False,
                "engine": "unavailable",
                "error": error or str(exc),
                "text": [],
                "boxes": [],
                "evidence": {"ocr_text_available": False, "geometry_only": False, "execution_authority": False},
            }

    def _ocr_text(self, rgba: np.ndarray) -> Dict[str, Any]:
        """Run bounded multi-pass local OCR and return inspectable evidence."""
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        try:
            import pytesseract  # type: ignore
        except Exception as exc:
            return self._text_region_fallback(bgr, f"pytesseract_unavailable:{exc}")

        variants = _ocr_preprocess_variants_bgr(bgr)
        observations: List[Dict[str, Any]] = []
        pass_records: List[Dict[str, Any]] = []
        successful_passes = 0
        last_error = ""
        original_h, original_w = bgr.shape[:2]

        deadline = time.monotonic() + CANVAS_OCR_DEADLINE_SECONDS
        passes = 0
        for variant in variants:
            if passes >= CANVAS_MAX_OCR_PASSES or time.monotonic() >= deadline:
                break
            name = str(variant.get("name") or "unknown")
            image = variant.get("image")
            if not isinstance(image, np.ndarray) or image.size == 0:
                continue
            scale_x = max(1e-6, float(variant.get("scale_x") or 1.0))
            scale_y = max(1e-6, float(variant.get("scale_y") or 1.0))
            if name == "clahe_bilateral_adaptive":
                psm_modes = (6, 11, 7)
            elif name == "upscaled_2x":
                psm_modes = (11, 7)
            else:
                psm_modes = (11,)

            for psm in psm_modes:
                if passes >= CANVAS_MAX_OCR_PASSES or time.monotonic() >= deadline or len(observations) >= CANVAS_MAX_OCR_OBSERVATIONS:
                    break
                passes += 1
                cfg = f"--oem 3 --psm {psm} -c preserve_interword_spaces=1"
                record = {"variant": name, "psm": int(psm), "ok": False, "word_count": 0}
                try:
                    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT, config=cfg, timeout=min(2.0, max(0.1, deadline - time.monotonic())))
                    successful_passes += 1
                    count = min(1_024, len(data.get("text", [])))
                    word_count = 0
                    for i in range(count):
                        if len(observations) >= CANVAS_MAX_OCR_OBSERVATIONS:
                            break
                        txt = str(data.get("text", [""])[i] or "").strip()
                        if not txt:
                            continue
                        try:
                            raw_conf = float(data.get("conf", [0])[i])
                        except Exception:
                            raw_conf = 0.0
                        conf = raw_conf / 100.0 if raw_conf > 1.0 else raw_conf
                        if conf < 0.20:
                            continue
                        try:
                            x = float(data["left"][i]) / scale_x
                            y = float(data["top"][i]) / scale_y
                            w = float(data["width"][i]) / scale_x
                            h = float(data["height"][i]) / scale_y
                        except Exception:
                            continue
                        if w < 2.0 or h < 2.0:
                            continue
                        x1 = max(0, min(original_w - 1, int(round(x))))
                        y1 = max(0, min(original_h - 1, int(round(y))))
                        x2 = max(x1 + 1, min(original_w, int(round(x + w))))
                        y2 = max(y1 + 1, min(original_h, int(round(y + h))))
                        observations.append({
                            "text": txt,
                            "confidence": max(0.0, min(1.0, float(conf))),
                            "bbox": [x1, y1, x2, y2],
                            "engine": "pytesseract",
                            "preprocess_variant": name,
                            "psm": int(psm),
                            "geometry_verified": True,
                        })
                        word_count += 1
                    record["ok"] = True
                    record["word_count"] = word_count
                except Exception as exc:
                    last_error = str(exc)
                    record["error"] = str(exc)
                pass_records.append(record)

        if successful_passes <= 0:
            return self._text_region_fallback(bgr, f"tesseract_execution_failed:{last_error}" if last_error else "tesseract_execution_failed")

        boxes = self._fuse_ocr_boxes(observations)
        ordered_text = [str(item.get("text") or "").strip() for item in boxes if str(item.get("text") or "").strip()]
        full_text = " ".join(ordered_text).strip()
        texts: List[str] = []
        if full_text:
            texts.append(full_text)
        for word in ordered_text:
            if word not in texts:
                texts.append(word)

        confidence = sum(float(item.get("confidence") or 0.0) for item in boxes) / max(1, len(boxes))
        evidence = {
            "source_sha256": _sha256_ndarray(rgba),
            "engine": "pytesseract",
            "variants_used": [str(item.get("name")) for item in variants],
            "successful_passes": int(successful_passes),
            "pass_records": pass_records,
            "raw_observation_count": len(observations),
            "fused_box_count": len(boxes),
            "full_text_hash": _stable_json_hash(full_text),
            "confidence": float(confidence),
            "local_first": True,
            "network_used": False,
            "execution_authority": False,
        }
        return {
            "available": True,
            "engine": "pytesseract",
            "text": texts,
            "full_text": full_text,
            "boxes": boxes,
            "confidence": float(confidence),
            "evidence": evidence,
        }

    def _object_tags(self, rgba: np.ndarray) -> Dict[str, Any]:
        """Use the existing SarahMemorySOBJE frame contract when available."""
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        try:
            import SarahMemorySOBJE as _SOBJE  # type: ignore
            answer_fn = getattr(_SOBJE, "answer_visual_question", None)
            if callable(answer_fn):
                request = {
                    "query_type": "detect_objects",
                    "requested_attributes": ["objects"],
                    "action_expectation": "answer_only",
                    "module_hints": ["SarahMemoryCanvasStudio"],
                }
                result = answer_fn(request, bgr)
                details = result.get("details") if isinstance(result, dict) else {}
                details = details if isinstance(details, dict) else {}
                tags = [str(x) for x in (details.get("observed_subjects") or []) if str(x).strip()]
                detections = details.get("detections") if isinstance(details.get("detections"), list) else []
                faces = details.get("faces") if isinstance(details.get("faces"), dict) else {}
                return {
                    "available": bool(tags or detections),
                    "engine": "SarahMemorySOBJE.answer_visual_question",
                    "tags": tags,
                    "detections": detections,
                    "faces": faces,
                    "confidence": float(details.get("confidence") or 0.0),
                    "errors": list(details.get("errors") or []),
                    "execution_authority": False,
                }
            fn = getattr(_SOBJE, "ultra_detect_objects", None)
            if callable(fn):
                tags = fn(bgr)
                if isinstance(tags, (list, tuple)):
                    return {
                        "available": bool(tags),
                        "engine": "SarahMemorySOBJE.ultra_detect_objects",
                        "tags": [str(x) for x in tags],
                        "detections": [],
                        "faces": {},
                        "confidence": 0.0,
                        "execution_authority": False,
                    }
        except Exception as exc:
            return {
                "available": False,
                "engine": "SarahMemorySOBJE",
                "error": str(exc),
                "tags": [],
                "detections": [],
                "faces": {},
                "confidence": 0.0,
                "execution_authority": False,
            }
        return {
            "available": False,
            "engine": "none",
            "tags": [],
            "detections": [],
            "faces": {},
            "confidence": 0.0,
            "execution_authority": False,
        }

    @staticmethod
    def _match_terms(expected: List[str], observed_values: List[str]) -> Tuple[List[str], List[str]]:
        """Match complete normalized words/phrases, never incidental substrings."""
        words = set()
        normalized_phrases = []
        for value in observed_values or []:
            tokens = re.findall(r'\w+', str(value).casefold(), flags=re.UNICODE)
            words.update(tokens)
            normalized_phrases.append(' '.join(tokens))
        haystack = ' ' + ' '.join(normalized_phrases) + ' '
        matched, missing = [], []
        for item in expected or []:
            text = str(item).strip()
            tokens = re.findall(r'\w+', text.casefold(), flags=re.UNICODE)
            if not tokens:
                continue
            found = (tokens[0] in words) if len(tokens) == 1 else (' ' + ' '.join(tokens) + ' ') in haystack
            (matched if found else missing).append(text)
        return matched, missing

    @staticmethod
    def _analyze_color(rgba: np.ndarray) -> Dict[str, Any]:
        """Deterministic local color statistics; no semantic branding assumptions."""
        try:
            rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
            h, w = rgb.shape[:2]
            sample = cv2.resize(rgb, (min(64, max(1, w)), min(64, max(1, h))), interpolation=cv2.INTER_AREA)
            flat = sample.reshape(-1, 3)
            quantized = (flat // 32) * 32 + 16
            quantized = np.clip(quantized, 0, 255).astype(np.uint8)
            unique, counts = np.unique(quantized, axis=0, return_counts=True)
            order = np.argsort(counts)[::-1][:5]
            total = max(1, int(counts.sum()))
            palette = [
                {
                    "rgb": [int(v) for v in unique[idx].tolist()],
                    "fraction": float(counts[idx] / total),
                }
                for idx in order
            ]
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            return {
                "dominant_palette": palette,
                "mean_saturation": float(np.mean(hsv[:, :, 1]) / 255.0),
                "mean_brightness": float(np.mean(hsv[:, :, 2]) / 255.0),
                "contrast": float(min(1.0, np.std(gray) / 127.5)),
                "transparent_fraction": float(np.mean(rgba[:, :, 3] < 255)) if rgba.shape[2] >= 4 else 0.0,
                "execution_authority": False,
            }
        except Exception as exc:
            return {"error": str(exc), "dominant_palette": [], "execution_authority": False}

    @staticmethod
    def _analyze_composition(rgba: np.ndarray) -> Dict[str, Any]:
        """Compute bounded edge-based composition measurements from pixels."""
        try:
            rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            h, w = gray.shape[:2]
            if max(h, w) > 1024:
                scale = 1024.0 / max(h, w)
                gray_work = cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            else:
                gray_work = gray
            edges = cv2.Canny(gray_work, 80, 180)
            weights = edges.astype(np.float32) / 255.0
            total = float(weights.sum())
            if total > 0.0:
                yy, xx = np.mgrid[0:weights.shape[0], 0:weights.shape[1]].astype(np.float32)
                cx = float((xx * weights).sum() / total) / max(1.0, float(weights.shape[1] - 1))
                cy = float((yy * weights).sum() / total) / max(1.0, float(weights.shape[0] - 1))
            else:
                cx, cy = 0.5, 0.5
            intersections = ((1/3, 1/3), (2/3, 1/3), (1/3, 2/3), (2/3, 2/3))
            nearest = min(((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5 for tx, ty in intersections)
            max_nearest = (2.0 ** 0.5) / 3.0
            thirds_score = max(0.0, min(1.0, 1.0 - nearest / max_nearest))
            midpoint = weights.shape[1] // 2
            left_energy = float(weights[:, :midpoint].sum())
            right_energy = float(weights[:, midpoint:].sum())
            balance = 1.0 - abs(left_energy - right_energy) / max(1e-6, left_energy + right_energy)
            return {
                "resolution": [int(w), int(h)],
                "aspect_ratio": float(w / max(1, h)),
                "detail_density": float(np.mean(edges > 0)),
                "center_of_detail_normalized": [float(cx), float(cy)],
                "rule_of_thirds_proximity": float(thirds_score),
                "left_right_balance": float(max(0.0, min(1.0, balance))),
                "measurement_basis": "edge_distribution",
                "execution_authority": False,
            }
        except Exception as exc:
            return {"error": str(exc), "execution_authority": False}

    @staticmethod
    def _analyze_typography(ocr: Dict[str, Any], rgba: np.ndarray) -> Dict[str, Any]:
        """Estimate text hierarchy from verified OCR geometry only."""
        boxes = [dict(item) for item in (ocr.get("boxes") or []) if isinstance(item, dict) and item.get("text")]
        h, w = rgba.shape[:2]
        if not boxes:
            return {
                "available": False,
                "text_block_count": 0,
                "hierarchy": [],
                "title_candidates": [],
                "text_coverage_ratio": 0.0,
                "execution_authority": False,
            }
        heights = [max(1, int((item.get("bbox") or [0, 0, 0, 0])[3]) - int((item.get("bbox") or [0, 0, 0, 0])[1])) for item in boxes]
        median_height = float(np.median(heights)) if heights else 1.0
        hierarchy: List[Dict[str, Any]] = []
        total_area = 0.0
        for item, box_h in zip(boxes, heights):
            bbox = [int(v) for v in (item.get("bbox") or [0, 0, 0, 0])[:4]]
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            area = max(0, x2 - x1) * max(0, y2 - y1)
            total_area += area
            center_x = ((x1 + x2) / 2.0) / max(1.0, float(w))
            center_y = ((y1 + y2) / 2.0) / max(1.0, float(h))
            relative_height = float(box_h / max(1.0, median_height))
            role_hint = "body"
            if relative_height >= 1.5 and center_y <= 0.45:
                role_hint = "title_candidate"
            elif center_y >= 0.85:
                role_hint = "footer_candidate"
            alignment_hint = "center" if abs(center_x - 0.5) <= 0.10 else "left_region" if center_x < 0.5 else "right_region"
            hierarchy.append({
                "text": str(item.get("text") or ""),
                "confidence": float(item.get("confidence") or 0.0),
                "bbox": bbox,
                "relative_height": relative_height,
                "role_hint": role_hint,
                "alignment_hint": alignment_hint,
                "heuristic": True,
            })
        hierarchy.sort(key=lambda row: (row["bbox"][1], row["bbox"][0]))
        title_candidates = [row["text"] for row in hierarchy if row.get("role_hint") == "title_candidate"][:8]
        confidence = sum(float(row.get("confidence") or 0.0) for row in hierarchy) / max(1, len(hierarchy))
        return {
            "available": True,
            "text_block_count": len(hierarchy),
            "hierarchy": hierarchy[:80],
            "title_candidates": title_candidates,
            "median_text_height_px": float(median_height),
            "text_coverage_ratio": float(min(1.0, total_area / max(1.0, float(w * h)))),
            "mean_ocr_confidence": float(confidence),
            "heuristic_classification": True,
            "execution_authority": False,
        }

    def analyze_rgba(
        self,
        rgba: np.ndarray,
        manifest: Optional[Dict[str, Any]] = None,
        *,
        verification: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a provider-neutral visual analysis packet from actual pixel evidence."""
        if rgba is None or not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] < 3:
            return {"schema": self.ANALYSIS_SCHEMA, "ok": False, "error": "rgba_image_required", "execution_authority": False}
        try:
            _strict_image_dimensions(rgba.shape[1], rgba.shape[0])
        except Exception:
            return {"schema": self.ANALYSIS_SCHEMA, "ok": False, "error": "image_budget_exceeded", "execution_authority": False}
        if rgba.shape[2] == 3:
            rgba = cv2.cvtColor(rgba, cv2.COLOR_RGB2RGBA)
        elif rgba.shape[2] > 4:
            rgba = rgba[:, :, :4]

        manifest = manifest if isinstance(manifest, dict) else {}
        verification = verification if isinstance(verification, dict) else {}
        ocr = verification.get("ocr") if isinstance(verification.get("ocr"), dict) else self._ocr_text(rgba)
        objects = verification.get("objects") if isinstance(verification.get("objects"), dict) else self._object_tags(rgba)
        color = self._analyze_color(rgba)
        composition = self._analyze_composition(rgba)
        typography = self._analyze_typography(ocr, rgba)
        face_count = 0
        try:
            face_count = int(((objects.get("faces") or {}).get("count")) or 0)
        except Exception:
            face_count = 0
        summary = {
            "text_block_count": int(len(ocr.get("boxes") or [])),
            "ocr_available": bool(ocr.get("available")),
            "object_detection_available": bool(objects.get("available")),
            "observed_subjects": list(objects.get("tags") or [])[:32],
            "face_count": face_count,
            "title_candidates": list(typography.get("title_candidates") or [])[:8],
        }
        evidence = {
            "source_sha256": _sha256_ndarray(rgba),
            "ocr_hash": _stable_json_hash({"text": ocr.get("full_text") or ocr.get("text"), "boxes": ocr.get("boxes")}),
            "objects_hash": _stable_json_hash({"tags": objects.get("tags"), "detections": objects.get("detections")}),
            "color_hash": _stable_json_hash(color),
            "composition_hash": _stable_json_hash(composition),
            "typography_hash": _stable_json_hash(typography),
            "local_first": True,
            "network_used": False,
            "execution_authority": False,
        }
        return {
            "schema": self.ANALYSIS_SCHEMA,
            "ok": True,
            "ocr": ocr,
            "objects": objects,
            "color": color,
            "composition": composition,
            "typography": typography,
            "summary": summary,
            "evidence": evidence,
            "manifest_hash": manifest.get("manifest_hash", ""),
            "execution_authority": False,
        }

    def verify_rgba(self, rgba: np.ndarray, manifest: Dict[str, Any], *, artifact_type: str, provider: str = "") -> Dict[str, Any]:
        expected_subjects = [str(x) for x in manifest.get("expected_subjects") or []]
        expected_text = [str(x) for x in manifest.get("expected_text") or []]
        ocr = self._ocr_text(rgba)
        objects = self._object_tags(rgba)
        detected_text = list(ocr.get("text") or [])
        detected_tags = list(objects.get("tags") or [])
        matched_text, missing_text = self._match_terms(expected_text, detected_text)
        # Words printed on a picture do not prove that the depicted object exists.
        matched_subjects, missing_subjects = self._match_terms(expected_subjects, detected_tags)

        checks: List[Dict[str, Any]] = []
        if expected_text:
            checks.append({"name": "expected_text", "passed": len(missing_text) == 0, "matched": matched_text, "missing": missing_text})
        if expected_subjects:
            checks.append({"name": "expected_subjects", "passed": len(missing_subjects) == 0, "matched": matched_subjects, "missing": missing_subjects})
        if artifact_type == ARTIFACT_PLACEHOLDER:
            checks.append({"name": "not_placeholder", "passed": False, "missing": ["real_image_backend"]})
        if not expected_text and not expected_subjects:
            checks.append({"name": "verification_criteria", "passed": False, "note": "insufficient_expected_content_for_semantic_verification"})

        total = max(1, len(checks))
        passed = sum(1 for c in checks if c.get("passed"))
        confidence = passed / total
        available_engines = [name for name, available in ((ocr.get("engine"), ocr.get("available")), (objects.get("engine"), objects.get("available"))) if available and name]
        ok = bool(expected_text or expected_subjects) and bool(available_engines) and confidence >= float(manifest.get("minimum_confidence", 0.75)) and artifact_type != ARTIFACT_PLACEHOLDER
        if artifact_type == ARTIFACT_PLACEHOLDER:
            status = "placeholder_rejected"
        elif ok:
            status = "verified"
        elif not expected_text and not expected_subjects:
            status = "verification_criteria_missing"
        elif available_engines:
            status = "verification_failed"
        else:
            status = "verification_unavailable"
        return {
            "schema": self.SCHEMA,
            "ok": bool(ok),
            "status": status,
            "confidence": float(confidence),
            "checks": checks,
            "expected_text": expected_text,
            "detected_text": detected_text,
            "matched_text": matched_text,
            "missing_text": missing_text,
            "expected_subjects": expected_subjects,
            "detected_objects": detected_tags,
            "matched_subjects": matched_subjects,
            "missing_subjects": missing_subjects,
            "ocr": ocr,
            "objects": objects,
            "provider": provider,
            "artifact_type": artifact_type,
            "execution_authority": False,
        }

    def render_overlay(self, rgba: np.ndarray, verification: Dict[str, Any]) -> np.ndarray:
        overlay = rgba.copy()
        try:
            boxes = list(((verification.get("ocr") or {}).get("boxes")) or [])
            for item in boxes:
                bbox = item.get("bbox") or []
                if len(bbox) == 4:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    geometry_only = bool(item.get("geometry_only"))
                    color = (255, 192, 0, 255) if geometry_only else (0, 255, 255, 255)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    label = str(item.get("text") or ("text-region" if geometry_only else "text"))[:64]
                    cv2.putText(overlay, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            status = str(verification.get("status") or "unknown")
            ok = bool(verification.get("ok"))
            status_color = (64, 255, 96, 255) if ok else (255, 192, 0, 255)
            cv2.rectangle(overlay, (8, 8), (min(overlay.shape[1] - 1, 520), 46), (0, 0, 0, 180), -1)
            cv2.putText(overlay, f"VERIFY: {status}  conf={float(verification.get('confidence') or 0):.2f}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
        except Exception:
            return rgba.copy()
        return overlay


# ============================================================================
# LAYER CLASS
# ============================================================================

class CanvasLayer:
    """
    Represents a single layer in the canvas composition.
    
    Each layer has its own image data, opacity, blend mode, and transformations.
    Layers can be independently edited, hidden, locked, and reordered.
    """
    
    def __init__(self, name: str, width: int, height: int, depth: int = 8):
        """
        Initialize a new canvas layer
        
        Args:
            name: Layer name for identification
            width: Layer width in pixels
            height: Layer height in pixels
            depth: Color depth (8, 16, or 32 bits per channel)
        """
        self.id = generate_unique_id()
        self.name = name
        width, height = _strict_image_dimensions(width, height, depth=depth)
        self.width = width
        self.height = height
        self.depth = depth
        
        # Initialize layer data based on depth
        if depth == 32:
            self.data = np.zeros((height, width, 4), dtype=np.float32)
        elif depth == 16:
            self.data = np.zeros((height, width, 4), dtype=np.uint16)
        else:
            self.data = np.zeros((height, width, 4), dtype=np.uint8)
        
        # Layer properties
        self.opacity = 100  # 0-100
        self.blend_mode = BlendMode.NORMAL
        self.visible = True
        self.locked = False
        
        # Transform properties
        self.position = (0, 0)  # x, y offset
        self.rotation = 0  # degrees
        self.scale = (1.0, 1.0)  # x, y scale factors
        
        # Metadata
        self.created_at = datetime.now()
        self.modified_at = datetime.now()
        
        logging.info(f"[CanvasStudio] Created layer '{name}' ({width}x{height}, {depth}-bit)")
    
    def fill_color(self, color: Tuple[int, int, int, int] = None):
        """Fill the entire layer with a solid RGBA color using depth-safe scaling."""
        if self.locked:
            raise PermissionError("layer_locked")
        self.data[:] = _coerce_rgba_color_for_depth(color, self.depth)
        self.modified_at = datetime.now()
        logging.debug(f"[CanvasStudio] Filled layer '{self.name}' with color {color}")

    def clear(self):
        """Clear the layer (make it fully transparent)"""
        if self.locked:
            raise PermissionError("layer_locked")
        self.data[:] = 0
        self.modified_at = datetime.now()
        logging.debug(f"[CanvasStudio] Cleared layer '{self.name}'")
    
    def apply_opacity(self, opacity: int):
        """Set layer opacity (0-100)"""
        if self.locked:
            raise PermissionError("layer_locked")
        self.opacity = max(0, min(100, opacity))
        self.modified_at = datetime.now()
        logging.debug(f"[CanvasStudio] Set opacity of layer '{self.name}' to {self.opacity}%")
    
    def set_blend_mode(self, mode: BlendMode):
        """Set the blend mode for this layer"""
        if self.locked:
            raise PermissionError("layer_locked")
        self.blend_mode = mode
        self.modified_at = datetime.now()
        logging.debug(f"[CanvasStudio] Set blend mode of layer '{self.name}' to {mode.value}")
    
    def apply_gradient(self, gradient_type: str, colors: List[Tuple[int, int, int]], 
                       angle: float = 0, center: Tuple[float, float] = None):
        """Apply a depth-safe gradient fill to the layer.

        Supported gradient types: linear, radial, angular, reflected, diamond.
        Unknown gradient types raise ValueError instead of reporting false success.
        """
        if self.locked:
            raise PermissionError("layer_locked")
        if not colors:
            raise ValueError("gradient_requires_at_least_one_color")
        if center is None:
            center = (0.5, 0.5)

        gradient_type = str(gradient_type or "linear").lower()
        height, width = self.data.shape[:2]
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        cx, cy = float(center[0]) * max(1, width - 1), float(center[1]) * max(1, height - 1)

        if gradient_type == "linear":
            angle_rad = np.radians(float(angle))
            projection = x * np.cos(angle_rad) + y * np.sin(angle_rad)
            t = (projection - projection.min()) / max(1e-6, float(projection.max() - projection.min()))
        elif gradient_type == "radial":
            dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            t = dist / max(1e-6, float(dist.max()))
        elif gradient_type == "angular":
            theta = (np.arctan2(y - cy, x - cx) + np.pi) / (2.0 * np.pi)
            t = theta
        elif gradient_type == "reflected":
            angle_rad = np.radians(float(angle))
            projection = x * np.cos(angle_rad) + y * np.sin(angle_rad)
            projection = (projection - projection.min()) / max(1e-6, float(projection.max() - projection.min()))
            t = np.abs((projection * 2.0) - 1.0)
        elif gradient_type == "diamond":
            dist = np.abs(x - cx) / max(1.0, width) + np.abs(y - cy) / max(1.0, height)
            t = dist / max(1e-6, float(dist.max()))
        else:
            raise ValueError(f"unsupported_gradient_type:{gradient_type}")

        t = np.clip(t, 0.0, 1.0)
        stops = np.asarray([_coerce_rgba_color_for_depth((*c[:3], c[3] if len(c) > 3 else 255), COLOR_DEPTH_8BIT) for c in colors], dtype=np.float32) / 255.0
        if len(stops) == 1:
            rgba = np.broadcast_to(stops[0], (height, width, 4)).copy()
        else:
            scaled = t * (len(stops) - 1)
            idx = np.floor(scaled).astype(np.int32)
            idx = np.clip(idx, 0, len(stops) - 2)
            local_t = (scaled - idx)[..., None]
            rgba = stops[idx] * (1.0 - local_t) + stops[idx + 1] * local_t

        self.data = _float01_to_rgba_depth(rgba, self.depth)
        self.modified_at = datetime.now()
        logging.debug(f"[CanvasStudio] Applied {gradient_type} gradient to layer '{self.name}'")

    def _interpolate_colors(self, colors: List[Tuple[int, int, int]], t: float) -> Tuple[int, int, int]:
        """Interpolate between color stops"""
        if len(colors) < 2:
            return colors[0] if colors else (0, 0, 0)
        
        # Find the two colors to interpolate between
        segment = t * (len(colors) - 1)
        idx = int(segment)
        local_t = segment - idx
        
        if idx >= len(colors) - 1:
            return colors[-1]
        
        c1 = colors[idx]
        c2 = colors[idx + 1]
        
        r = int(c1[0] + (c2[0] - c1[0]) * local_t)
        g = int(c1[1] + (c2[1] - c1[1]) * local_t)
        b = int(c1[2] + (c2[2] - c1[2]) * local_t)
        
        return (r, g, b)
    
    def to_dict(self) -> Dict:
        """Serialize layer to dictionary for saving"""
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "opacity": self.opacity,
            "blend_mode": self.blend_mode.value,
            "visible": self.visible,
            "locked": self.locked,
            "position": self.position,
            "rotation": self.rotation,
            "scale": self.scale,
            "created_at": self.created_at.isoformat(),
            "modified_at": self.modified_at.isoformat()
        }


# ============================================================================
# CANVAS CLASS
# ============================================================================

class Canvas:
    """
    Main canvas object representing a complete artwork with multiple layers.
    
    The Canvas class manages the layer stack, handles composition, and provides
    high-level operations for the entire artwork.
    """
    
    def __init__(self, name: str, width: int, height: int, depth: int = 8, 
                 background_color: Tuple[int, int, int, int] = None):
        """
        Initialize a new canvas
        
        Args:
            name: Canvas/project name
            width: Canvas width in pixels
            height: Canvas height in pixels
            depth: Color depth (8, 16, or 32 bits per channel)
            background_color: Initial background color (RGBA)
        """
        self.id = generate_unique_id()
        self.name = name
        self.width, self.height = _strict_image_dimensions(width, height, depth=depth)
        self.depth = depth
        
        # Initialize layers
        self.layers: List[CanvasLayer] = []
        self.active_layer_index = 0
        
        # Create background layer
        bg_layer = CanvasLayer("Background", self.width, self.height, self.depth)
        if background_color:
            bg_layer.fill_color(background_color)
        else:
            bg_layer.fill_color((255, 255, 255, 255))  # White background
        self.layers.append(bg_layer)
        
        # Metadata
        self.created_at = datetime.now()
        self.modified_at = datetime.now()
        self.author = os.getenv("USER", "SarahMemory")
        
        # Undo/redo history
        self.history = []
        self.history_index = -1
        self._redo_history = []
        self.max_history = DEFAULT_UNDO_HISTORY
        
        logging.info(f"[CanvasStudio] Created canvas '{name}' ({width}x{height}, {depth}-bit)")
    
    def add_layer(self, name: str, position: int = None) -> CanvasLayer:
        """
        Add a new layer to the canvas
        
        Args:
            name: Layer name
            position: Insert position (None = top of stack)
        
        Returns:
            The newly created layer
        """
        if len(self.layers) >= CANVAS_MAX_LAYERS:
            raise ValueError("canvas_layer_limit_exceeded")
        if _depth_nbytes(self.width, self.height, self.depth) * (len(self.layers) + 1) > CANVAS_MAX_PROJECT_BYTES:
            raise ValueError("canvas_total_layer_budget_exceeded")
        self.push_history("add_layer")
        layer = CanvasLayer(name, self.width, self.height, self.depth)
        
        if position is None:
            self.layers.append(layer)
            self.active_layer_index = len(self.layers) - 1
        else:
            position = max(0, min(position, len(self.layers)))
            self.layers.insert(position, layer)
            self.active_layer_index = position
        
        self.modified_at = datetime.now()
        logging.info(f"[CanvasStudio] Added layer '{name}' to canvas '{self.name}'")
        return layer
    
    def remove_layer(self, layer_index: int) -> bool:
        """Remove a layer from the canvas."""
        if 0 <= layer_index < len(self.layers):
            if self.layers[layer_index].locked:
                return False
            if len(self.layers) > 1:
                self.push_history("remove_layer")
                removed_layer = self.layers.pop(layer_index)
                self.active_layer_index = min(self.active_layer_index, len(self.layers) - 1)
                self.modified_at = datetime.now()
                logging.info(f"[CanvasStudio] Removed layer '{removed_layer.name}' from canvas '{self.name}'")
                return True
            logging.warning(f"[CanvasStudio] Cannot remove last layer from canvas '{self.name}'")
            return False
        return False
    
    def get_active_layer(self) -> Optional[CanvasLayer]:
        """Get the currently active layer."""
        if 0 <= self.active_layer_index < len(self.layers):
            return self.layers[self.active_layer_index]
        return None
    
    def set_active_layer(self, layer_index: int) -> bool:
        """Set the active layer by index."""
        if 0 <= layer_index < len(self.layers):
            self.active_layer_index = layer_index
            logging.debug(f"[CanvasStudio] Set active layer to index {layer_index}")
            return True
        return False

    def _history_snapshot(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "active_layer_index": self.active_layer_index,
            "author": self.author,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "layers": [
                {
                    "id": layer.id,
                    "name": layer.name,
                    "width": layer.width,
                    "height": layer.height,
                    "depth": layer.depth,
                    "opacity": layer.opacity,
                    "blend_mode": layer.blend_mode,
                    "visible": layer.visible,
                    "locked": layer.locked,
                    "position": tuple(layer.position),
                    "rotation": layer.rotation,
                    "scale": tuple(layer.scale),
                    "created_at": layer.created_at,
                    "modified_at": layer.modified_at,
                    "data": layer.data.copy(),
                }
                for layer in self.layers
            ],
        }

    def _restore_history_snapshot(self, snapshot: Dict[str, Any]) -> None:
        self.id = snapshot.get("id", self.id)
        self.name = snapshot.get("name", self.name)
        self.width = int(snapshot.get("width", self.width))
        self.height = int(snapshot.get("height", self.height))
        self.depth = int(snapshot.get("depth", self.depth))
        self.active_layer_index = int(snapshot.get("active_layer_index", 0))
        self.author = snapshot.get("author", self.author)
        self.created_at = snapshot.get("created_at", self.created_at)
        self.modified_at = datetime.now()
        restored: List[CanvasLayer] = []
        for item in snapshot.get("layers", []):
            layer = CanvasLayer(item.get("name", "Layer"), int(item.get("width", self.width)), int(item.get("height", self.height)), int(item.get("depth", self.depth)))
            layer.id = item.get("id", layer.id)
            layer.opacity = int(item.get("opacity", 100))
            try:
                layer.blend_mode = item.get("blend_mode") if isinstance(item.get("blend_mode"), BlendMode) else BlendMode(item.get("blend_mode", BlendMode.NORMAL.value))
            except Exception:
                layer.blend_mode = BlendMode.NORMAL
            layer.visible = bool(item.get("visible", True))
            layer.locked = bool(item.get("locked", False))
            layer.position = tuple(item.get("position", (0, 0)))
            layer.rotation = float(item.get("rotation", 0))
            layer.scale = tuple(item.get("scale", (1.0, 1.0)))
            layer.created_at = item.get("created_at", datetime.now())
            layer.modified_at = item.get("modified_at", datetime.now())
            layer.data = np.asarray(item.get("data", layer.data)).copy()
            restored.append(layer)
        if restored:
            self.layers = restored
        self.active_layer_index = max(0, min(self.active_layer_index, len(self.layers) - 1))

    def push_history(self, label: str = "edit") -> None:
        """Bound undo snapshot retention by both count and aggregate bytes."""
        if self.max_history <= 0:
            return
        needed = sum(int(layer.data.nbytes) for layer in self.layers)
        if needed > CANVAS_MAX_HISTORY_BYTES:
            logging.warning("[CanvasStudio] Undo snapshot skipped: allocation budget")
            self.history.clear()
            self._redo_history.clear()
            self.history_index = -1
            return
        try:
            snap = self._history_snapshot()
            snap["label"] = str(label)[:80]
            self.history.append(snap)
            self._redo_history.clear()
            budget = max(1, CANVAS_MAX_HISTORY_BYTES)
            def memory(items):
                return sum(layer["data"].nbytes for entry in items for layer in entry.get("layers", []))
            while self.history and (len(self.history) > self.max_history or memory(self.history) > budget):
                self.history.pop(0)
            self.history_index = len(self.history) - 1
        except Exception as exc:
            logging.warning("[CanvasStudio] Failed to push history snapshot: %s", exc)

    def undo(self) -> bool:
        """Restore the previous state, retaining the current state for redo."""
        if not self.history:
            return False
        current = self._history_snapshot()
        previous = self.history.pop()
        self._redo_history.append(current)
        self._restore_history_snapshot(previous)
        self.history_index = len(self.history) - 1
        return True

    def redo(self) -> bool:
        """Reapply a single undone state, without losing the redo chain."""
        if not self._redo_history:
            return False
        current = self._history_snapshot()
        future = self._redo_history.pop()
        self.history.append(current)
        self._restore_history_snapshot(future)
        self.history_index = len(self.history) - 1
        return True

    def resize(self, width: int, height: int) -> bool:
        """Resize the canvas and every layer."""
        width, height = _strict_image_dimensions(width, height, depth=self.depth)
        if any(layer.locked for layer in self.layers):
            return False
        if width == self.width and height == self.height:
            return True
        if _depth_nbytes(width, height, self.depth) * len(self.layers) > CANVAS_MAX_PROJECT_BYTES:
            return False
        self.push_history("resize")
        for layer in self.layers:
            interp = cv2.INTER_AREA if width < layer.width or height < layer.height else cv2.INTER_LINEAR
            layer.data = cv2.resize(layer.data, (width, height), interpolation=interp)
            layer.width = width
            layer.height = height
            layer.modified_at = datetime.now()
        self.width = width
        self.height = height
        self.modified_at = datetime.now()
        return True

    @staticmethod
    def _blend_rgb(base_rgb: np.ndarray, top_rgb: np.ndarray, mode: BlendMode) -> np.ndarray:
        """Blend two float RGB arrays before alpha compositing."""
        b = np.clip(base_rgb, 0.0, 1.0)
        t = np.clip(top_rgb, 0.0, 1.0)
        mode_value = mode.value if isinstance(mode, BlendMode) else str(mode)
        if mode_value == BlendMode.MULTIPLY.value:
            return b * t
        if mode_value == BlendMode.SCREEN.value:
            return 1.0 - (1.0 - b) * (1.0 - t)
        if mode_value == BlendMode.OVERLAY.value:
            return np.where(b <= 0.5, 2.0 * b * t, 1.0 - 2.0 * (1.0 - b) * (1.0 - t))
        if mode_value == BlendMode.HARD_LIGHT.value:
            return np.where(t <= 0.5, 2.0 * b * t, 1.0 - 2.0 * (1.0 - b) * (1.0 - t))
        if mode_value == BlendMode.SOFT_LIGHT.value:
            return (1.0 - 2.0 * t) * b * b + 2.0 * t * b
        if mode_value == BlendMode.DARKEN.value:
            return np.minimum(b, t)
        if mode_value == BlendMode.LIGHTEN.value:
            return np.maximum(b, t)
        if mode_value == BlendMode.COLOR_DODGE.value:
            return np.where(t >= 1.0, 1.0, np.minimum(1.0, b / np.maximum(1e-6, 1.0 - t)))
        if mode_value == BlendMode.COLOR_BURN.value:
            return np.where(t <= 0.0, 0.0, 1.0 - np.minimum(1.0, (1.0 - b) / np.maximum(1e-6, t)))
        if mode_value == BlendMode.LINEAR_DODGE.value:
            return np.minimum(1.0, b + t)
        if mode_value == BlendMode.LINEAR_BURN.value:
            return np.maximum(0.0, b + t - 1.0)
        if mode_value == BlendMode.DIFFERENCE.value:
            return np.abs(b - t)
        if mode_value == BlendMode.EXCLUSION.value:
            return b + t - 2.0 * b * t
        # HSL color-space blending for the four documented non-separable modes.
        if mode_value in {BlendMode.HUE.value, BlendMode.SATURATION.value, BlendMode.COLOR.value, BlendMode.LUMINOSITY.value}:
            # HLS conversion at uint8 precision is explicit rather than silent normal blend.
            bb = cv2.cvtColor(np.round(b * 255).astype(np.uint8), cv2.COLOR_RGB2HLS)
            tt = cv2.cvtColor(np.round(t * 255).astype(np.uint8), cv2.COLOR_RGB2HLS)
            if mode_value == BlendMode.HUE.value:
                bb[..., 0] = tt[..., 0]
            elif mode_value == BlendMode.SATURATION.value:
                bb[..., 2] = tt[..., 2]
            elif mode_value == BlendMode.COLOR.value:
                bb[..., 0] = tt[..., 0]
                bb[..., 2] = tt[..., 2]
            else:
                bb[..., 1] = tt[..., 1]
            return cv2.cvtColor(bb, cv2.COLOR_HLS2RGB).astype(np.float32) / 255.0
        return t

    def _transformed_layer_rgba(self, layer: CanvasLayer) -> np.ndarray:
        """Return a layer as canvas-sized float RGBA, with transforms applied."""
        rgba = _rgba_to_float01(layer.data, layer.depth)
        if rgba.shape[:2] != (self.height, self.width):
            rgba = cv2.resize(rgba, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        sx, sy = layer.scale if isinstance(layer.scale, (tuple, list)) and len(layer.scale) == 2 else (1.0, 1.0)
        px, py = layer.position if isinstance(layer.position, (tuple, list)) and len(layer.position) == 2 else (0, 0)
        rot = float(layer.rotation or 0.0)
        if abs(float(sx) - 1.0) < 1e-6 and abs(float(sy) - 1.0) < 1e-6 and abs(rot) < 1e-6 and int(px) == 0 and int(py) == 0:
            return rgba
        center = (self.width / 2.0, self.height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, rot, 1.0)
        matrix[0, 0] *= float(sx)
        matrix[0, 1] *= float(sx)
        matrix[1, 0] *= float(sy)
        matrix[1, 1] *= float(sy)
        matrix[0, 2] += float(px)
        matrix[1, 2] += float(py)
        return cv2.warpAffine(rgba, matrix, (self.width, self.height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    def flatten(self) -> np.ndarray:
        """Flatten visible layers into one depth-safe RGBA composite."""
        if not self.layers:
            return np.zeros((self.height, self.width, 4), dtype=_depth_dtype(self.depth))
        result = np.zeros((self.height, self.width, 4), dtype=np.float32)
        for layer in self.layers:
            if not layer.visible:
                continue
            src = self._transformed_layer_rgba(layer)
            layer_alpha = np.clip(float(layer.opacity) / 100.0, 0.0, 1.0)
            src_a = np.clip(src[:, :, 3:4] * layer_alpha, 0.0, 1.0)
            if np.max(src_a) <= 0.0:
                continue
            dst_a = result[:, :, 3:4]
            blend_rgb = self._blend_rgb(result[:, :, :3], src[:, :, :3], layer.blend_mode)
            out_a = src_a + dst_a * (1.0 - src_a)
            out_rgb_premul = blend_rgb * src_a + result[:, :, :3] * dst_a * (1.0 - src_a)
            result[:, :, :3] = np.where(out_a > 1e-6, out_rgb_premul / np.maximum(out_a, 1e-6), 0.0)
            result[:, :, 3:4] = out_a
        logging.debug(f"[CanvasStudio] Flattened {len(self.layers)} layers")
        return _float01_to_rgba_depth(result, self.depth)
    
    def merge_layers(self, layer1_index: int, layer2_index: int) -> bool:
        """Merge layer2 onto layer1 using the same compositor as flatten."""
        if not (0 <= layer1_index < len(self.layers) and 0 <= layer2_index < len(self.layers) and layer1_index != layer2_index):
            return False
        if self.layers[layer1_index].locked or self.layers[layer2_index].locked:
            return False
        self.push_history("merge_layers")
        layer1 = self.layers[layer1_index]
        layer2 = self.layers[layer2_index]
        temp = Canvas("_merge", self.width, self.height, self.depth, (0, 0, 0, 0))
        temp.layers = []
        temp.layers.append(layer1)
        temp.layers.append(layer2)
        merged = temp.flatten()
        layer1.data = merged
        layer1.modified_at = datetime.now()
        self.layers.pop(layer2_index)
        if self.active_layer_index >= layer2_index:
            self.active_layer_index = max(0, self.active_layer_index - 1)
        self.modified_at = datetime.now()
        logging.info(f"[CanvasStudio] Merged layers in canvas '{self.name}'")
        return True
    
    def apply_effect(self, effect_type: str, **kwargs) -> bool:
        """Apply an effect to the active layer. Returns False for unsupported effects."""
        layer = self.get_active_layer()
        if not layer or layer.locked:
            return False
        effect_type = str(effect_type or "").lower()
        rgb, alpha = _rgb_uint8_from_layer(layer)
        applied = True
        try:
            if effect_type == "gaussian_blur":
                radius = max(0.1, float(kwargs.get("radius", 5)))
                out = cv2.GaussianBlur(rgb, (0, 0), radius)
            elif effect_type == "box_blur":
                k = max(1, int(kwargs.get("kernel", kwargs.get("radius", 5))))
                k = k if k % 2 == 1 else k + 1
                out = cv2.blur(rgb, (k, k))
            elif effect_type == "motion_blur":
                k = max(3, int(kwargs.get("kernel", 9)))
                k = k if k % 2 == 1 else k + 1
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0 / k
                out = cv2.filter2D(rgb, -1, kernel)
            elif effect_type == "sharpen":
                kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
                out = cv2.filter2D(rgb, -1, kernel)
            elif effect_type == "edge_sobel":
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                edges = np.sqrt(sx ** 2 + sy ** 2)
                max_edge = float(edges.max())
                edges = np.uint8(edges / max_edge * 255) if max_edge > 0 else np.zeros_like(gray, dtype=np.uint8)
                out = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            elif effect_type == "edge_canny":
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, int(kwargs.get("threshold1", 100)), int(kwargs.get("threshold2", 200)))
                out = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            elif effect_type == "edge_laplacian":
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                lap = cv2.Laplacian(gray, cv2.CV_64F)
                out = cv2.cvtColor(np.uint8(np.clip(np.abs(lap), 0, 255)), cv2.COLOR_GRAY2RGB)
            elif effect_type == "emboss":
                kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
                out = cv2.filter2D(rgb, -1, kernel) + 128
            elif effect_type in ("contour", "find_edges"):
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, 80, 160)
                out = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            elif effect_type == "noise_gaussian":
                sigma = float(kwargs.get("sigma", 12.0))
                noise = np.random.normal(0.0, sigma, rgb.shape).astype(np.float32)
                out = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            elif effect_type == "noise_salt_pepper":
                amount = float(kwargs.get("amount", 0.01))
                out = rgb.copy()
                mask = np.random.random(rgb.shape[:2])
                out[mask < amount / 2.0] = 0
                out[mask > 1.0 - amount / 2.0] = 255
            elif effect_type == "denoise":
                out = cv2.fastNlMeansDenoisingColored(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, 7, 7, 7, 21)
                out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            elif effect_type == "oil_paint":
                if hasattr(cv2, "xphoto") and hasattr(cv2.xphoto, "oilPainting"):
                    out = cv2.xphoto.oilPainting(rgb, 7, 1)
                else:
                    out = cv2.bilateralFilter(rgb, 9, 80, 80)
            elif effect_type == "watercolor":
                smooth = cv2.bilateralFilter(rgb, 9, 75, 75)
                out = cv2.addWeighted(smooth, 0.82, cv2.GaussianBlur(smooth, (0, 0), 1.2), 0.18, 0)
            elif effect_type == "sketch":
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                inv = 255 - gray
                blur = cv2.GaussianBlur(inv, (21, 21), 0)
                sketch = cv2.divide(gray, 255 - blur, scale=256)
                out = cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)
            elif effect_type == "cartoon":
                smooth = cv2.bilateralFilter(rgb, 9, 90, 90)
                edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 160)
                edges = cv2.cvtColor(255 - edges, cv2.COLOR_GRAY2RGB)
                out = cv2.bitwise_and(smooth, edges)
            elif effect_type == "vignette":
                rows, cols = rgb.shape[:2]
                kernel_x = cv2.getGaussianKernel(cols, cols / 2.5)
                kernel_y = cv2.getGaussianKernel(rows, rows / 2.5)
                mask = kernel_y @ kernel_x.T
                mask = mask / max(mask.max(), 1e-6)
                out = np.clip(rgb.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
            elif effect_type == "sepia":
                matrix = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], dtype=np.float32)
                out = np.clip(rgb.astype(np.float32) @ matrix.T, 0, 255).astype(np.uint8)
            elif effect_type == "vintage":
                matrix = np.array([[1.08, 0.05, 0.02], [0.03, 0.95, 0.04], [0.02, 0.06, 0.82]], dtype=np.float32)
                out = np.clip(rgb.astype(np.float32) @ matrix.T + np.array([8, 4, -6]), 0, 255).astype(np.uint8)
            else:
                logging.warning(f"[CanvasStudio] Unsupported effect: {effect_type}")
                return False
            self.push_history(f"effect:{effect_type}")
            _write_rgb_uint8_to_layer(layer, out, alpha)
            layer.modified_at = datetime.now()
            self.modified_at = datetime.now()
            logging.info(f"[CanvasStudio] Applied effect '{effect_type}' to layer '{layer.name}'")
            return applied
        except Exception as e:
            logging.error(f"[CanvasStudio] Failed to apply effect '{effect_type}': {e}")
            return False
    
    def color_correct(self, brightness: int = 0, contrast: int = 0, saturation: int = 0) -> bool:
        """Apply RGB-only color correction to the active layer while preserving alpha."""
        layer = self.get_active_layer()
        if not layer or layer.locked:
            return False
        try:
            rgb, alpha = _rgb_uint8_from_layer(layer)
            out = rgb.astype(np.float32)
            if brightness != 0:
                out += float(brightness)
            if contrast != 0:
                c = max(-255.0, min(255.0, float(contrast)))
                factor = (259.0 * (c + 255.0)) / (255.0 * (259.0 - c))
                out = factor * (out - 128.0) + 128.0
            out = np.clip(out, 0, 255).astype(np.uint8)
            if saturation != 0:
                hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + float(saturation) / 100.0), 0, 255)
                out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            self.push_history("color_correct")
            _write_rgb_uint8_to_layer(layer, out, alpha)
            layer.modified_at = datetime.now()
            self.modified_at = datetime.now()
            logging.info(f"[CanvasStudio] Applied color correction to layer '{layer.name}'")
            return True
        except Exception as e:
            logging.error(f"[CanvasStudio] Failed to apply color correction: {e}")
            return False
    
    def to_dict(self) -> Dict:
        """Serialize canvas to dictionary for saving."""
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "layers": [layer.to_dict() for layer in self.layers],
            "active_layer_index": self.active_layer_index,
            "created_at": self.created_at.isoformat(),
            "modified_at": self.modified_at.isoformat(),
            "author": self.author,
            "version": CANVAS_STUDIO_VERSION,
        }




class NeRFRenderer:
    """
    Bounded optional NeRF renderer contract for CanvasStudio.

    This class is intentionally non-authoritative. It may render only from
    explicitly supplied scene/camera packets. It does not self-train, scan the
    filesystem, or call network providers directly.
    """

    def __init__(self):
        self.name = "nerf"
        self.enabled = False
        self.loaded_scene: Optional[Dict[str, Any]] = None
        self.loaded_scene_fingerprint: str = ""
        self.execution_authority = False
        self.network_authority = False
        self.training_authority = False
        self.schema = "SarahMemory.canvas.neural_view.v1"

    @staticmethod
    def _packet_fingerprint(packet: Optional[Dict[str, Any]]) -> str:
        try:
            encoded = json.dumps(packet or {}, sort_keys=True, default=str).encode("utf-8")
        except Exception:
            encoded = repr(packet).encode("utf-8", errors="ignore")
        return hashlib.sha256(encoded).hexdigest()[:16]

    @staticmethod
    def _coerce_rgba(color: Any, fallback: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        try:
            if isinstance(color, (list, tuple)) and len(color) >= 3:
                values = list(color[:4])
                while len(values) < 4:
                    values.append(255)
                return tuple(max(0, min(255, int(v))) for v in values[:4])
        except Exception:
            pass
        return fallback

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "renderer": self.name,
            "display_name": "Neural Radiance Fields",
            "enabled": bool(self.enabled),
            "execution_authority": False,
            "network_authority": False,
            "training_authority": False,
            "scene_loaded": bool(self.loaded_scene),
            "scene_fingerprint": self.loaded_scene_fingerprint,
            "supported_modes": ["bounded_preview_contract", "novel_view_render_contract"],
            "requires_explicit_scene_packet": True,
            "requires_explicit_camera_packet": True,
            "local_first": True,
        }

    def set_enabled(self, enabled: bool) -> Dict[str, Any]:
        self.enabled = bool(enabled)
        return {
            "ok": True,
            "renderer": self.name,
            "enabled": bool(self.enabled),
            "execution_authority": False,
            "network_authority": False,
            "training_authority": False,
        }

    def load_scene(self, scene_packet: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(scene_packet, dict) or not scene_packet:
            return {
                "ok": False,
                "renderer": self.name,
                "error": "explicit_scene_packet_required",
                "execution_authority": False,
            }
        self.loaded_scene = dict(scene_packet)
        self.loaded_scene_fingerprint = self._packet_fingerprint(scene_packet)
        return {
            "ok": True,
            "renderer": self.name,
            "scene_fingerprint": self.loaded_scene_fingerprint,
            "execution_authority": False,
            "network_authority": False,
            "training_authority": False,
        }

    def _governed_metadata(
        self,
        *,
        ok: bool,
        status: str,
        width: int,
        height: int,
        scene_packet: Optional[Dict[str, Any]],
        camera_packet: Optional[Dict[str, Any]],
        error: str = "",
        warning: str = "",
        mode: str = "contract_shell",
    ) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "renderer": self.name,
            "ok": bool(ok),
            "status": status,
            "mode": mode,
            "width": int(width),
            "height": int(height),
            "enabled": bool(self.enabled),
            "scene_packet_supplied": isinstance(scene_packet, dict) and bool(scene_packet),
            "camera_packet_supplied": isinstance(camera_packet, dict) and bool(camera_packet),
            "scene_fingerprint": self._packet_fingerprint(scene_packet) if isinstance(scene_packet, dict) and scene_packet else "",
            "camera_fingerprint": self._packet_fingerprint(camera_packet) if isinstance(camera_packet, dict) and camera_packet else "",
            "execution_authority": False,
            "network_authority": False,
            "training_authority": False,
            "governance": {
                "local_first": True,
                "explicit_scene_required": True,
                "explicit_camera_required": True,
                "direct_provider_calls": False,
                "filesystem_scan_authority": False,
                "autonomous_training": False,
            },
            "error": error or "",
            "warning": warning or "",
        }

    def render_view(
        self,
        *,
        scene_packet: Optional[Dict[str, Any]],
        camera_packet: Optional[Dict[str, Any]],
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        try:
            width, height = _strict_image_dimensions(width, height)
        except Exception:
            return self._governed_metadata(ok=False, status="invalid_request", width=0, height=0, scene_packet=scene_packet, camera_packet=camera_packet, error="render_budget_exceeded")

        if not isinstance(scene_packet, dict) or not scene_packet:
            return self._governed_metadata(
                ok=False,
                status="invalid_request",
                width=width,
                height=height,
                scene_packet=scene_packet,
                camera_packet=camera_packet,
                error="explicit_scene_packet_required",
            )
        if not isinstance(camera_packet, dict) or not camera_packet:
            return self._governed_metadata(
                ok=False,
                status="invalid_request",
                width=width,
                height=height,
                scene_packet=scene_packet,
                camera_packet=camera_packet,
                error="explicit_camera_packet_required",
            )

        self.load_scene(scene_packet)

        if not self.enabled:
            return self._governed_metadata(
                ok=False,
                status="disabled",
                width=width,
                height=height,
                scene_packet=scene_packet,
                camera_packet=camera_packet,
                error="renderer_disabled",
                warning="NeRFRenderer is present but disabled by default",
            )

        bg = self._coerce_rgba(scene_packet.get("background_rgba"), (10, 14, 22, 255))
        accent = self._coerce_rgba(scene_packet.get("accent_rgba"), (72, 180, 255, 255))
        frame = np.zeros((height, width, 4), dtype=np.uint8)
        frame[:, :] = bg

        # Deterministic bounded preview shell. This is not full NeRF training or inference.
        yaw = float(camera_packet.get("yaw", 0.0) or 0.0)
        pitch = float(camera_packet.get("pitch", 0.0) or 0.0)
        roll = float(camera_packet.get("roll", 0.0) or 0.0)
        depth_hint = float(camera_packet.get("depth_hint", 0.5) or 0.5)
        depth_hint = max(0.0, min(1.0, depth_hint))
        center_x = int((0.5 + max(-1.0, min(1.0, yaw / 90.0)) * 0.2) * width)
        center_y = int((0.5 + max(-1.0, min(1.0, pitch / 90.0)) * 0.2) * height)
        radius = max(18, int(min(width, height) * (0.16 + (0.18 * depth_hint))))

        overlay = np.zeros_like(frame)
        horizon_y = int(height * (0.58 - max(-1.0, min(1.0, pitch / 90.0)) * 0.18))
        cv2.line(overlay, (0, horizon_y), (width - 1, horizon_y), accent, 1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (center_x, center_y), radius, accent, 2, lineType=cv2.LINE_AA)
        cv2.line(overlay, (center_x - radius, center_y), (center_x + radius, center_y), accent, 1, lineType=cv2.LINE_AA)
        cv2.line(overlay, (center_x, center_y - radius), (center_x, center_y + radius), accent, 1, lineType=cv2.LINE_AA)
        arrow_len = max(10, radius // 2)
        roll_rad = np.radians(roll)
        arrow_x = int(center_x + np.cos(roll_rad) * arrow_len)
        arrow_y = int(center_y + np.sin(roll_rad) * arrow_len)
        cv2.arrowedLine(overlay, (center_x, center_y), (arrow_x, arrow_y), accent, 1, line_type=cv2.LINE_AA, tipLength=0.25)
        grid_color = (max(0, accent[0] // 3), max(0, accent[1] // 3), max(0, accent[2] // 3), 110)
        step = max(24, min(width, height) // 10)
        for x in range(0, width, step):
            cv2.line(overlay, (x, 0), (x, height - 1), grid_color, 1, lineType=cv2.LINE_AA)
        for y in range(0, height, step):
            cv2.line(overlay, (0, y), (width - 1, y), grid_color, 1, lineType=cv2.LINE_AA)
        frame = cv2.addWeighted(frame, 1.0, overlay, 0.72, 0.0)

        meta = self._governed_metadata(
            ok=True,
            status="preview_contract",
            width=width,
            height=height,
            scene_packet=scene_packet,
            camera_packet=camera_packet,
            warning="Bounded NeRF contract shell active; full radiance-field inference not yet wired",
            mode="bounded_preview_contract",
        )
        meta.update({
            "frame_rgba": frame,
            "scene_loaded": bool(self.loaded_scene),
            "backend_ready": False,
            "owner": "NeRFRenderer",
        })
        return meta

# ============================================================================
# CANVAS STUDIO - Main Class
# ============================================================================

class CanvasStudio:
    """
    Main Canvas Studio interface providing high-level art creation and editing capabilities.
    
    This class serves as the primary API for all Canvas Studio operations,
    managing canvases, rendering, export, and AI-powered generation.
    """
    
    def __init__(self):
        """Initialize Canvas Studio"""
        ensure_canvas_directories()
        self.canvases: Dict[str, Canvas] = {}
        self.active_canvas_id: Optional[str] = None

        # Persistent live-avatar renderer state.  This is presentation-only RAM
        # history; CanvasStudio has no cognitive or execution authority.
        self._live_avatar_lock = threading.RLock()
        self._live_avatar_history: Optional[np.ndarray] = None
        self._live_avatar_previous_landmarks: Dict[str, Tuple[float, float]] = {}
        self._live_avatar_previous_parameters: Dict[str, Any] = {}
        self._live_avatar_frame_id = 0
        self._live_avatar_last_health: Dict[str, Any] = {}
        self._live_avatar_streams: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        # Bounded stat-aware RAM cache avoids decoding the same identity artwork
        # every render frame. Cached data is presentation-only and invalidates on
        # file metadata changes; it grants no execution or memory authority.
        self._live_avatar_reference_cache: Dict[Tuple[str, int, int, int, int], np.ndarray] = {}
        self._live_avatar_reference_cache_max = 4

        # Optional bounded neural rendering backends. These are rendering-only
        # helpers and hold no execution, network, or training authority.
        self._neural_renderers: Dict[str, Any] = {"nerf": NeRFRenderer()}

        # Local-first creative production helpers. CanvasStudio orchestrates
        # generation and verification, but does not own provider credentials,
        # network authority, device control, or autonomous training.
        self._local_image_backend = LocalImageGenerationBackend()
        self._output_verifier = CanvasOutputVerifier()
        self.last_generation_result: Optional[Dict[str, Any]] = None
        
        logging.info(f"[CanvasStudio] Initialized v{CANVAS_STUDIO_VERSION} (Build {CANVAS_STUDIO_BUILD})")
    
    # ---------------------------------------------------------------------
    # Persistent Live Avatar Renderer
    # ---------------------------------------------------------------------
    @staticmethod
    def _live_avatar_landmark_atlas() -> Dict[str, Tuple[float, float]]:
        """Normalized reference topology; identity artwork remains external.

        These are topology/anchor rails rather than animation frames.  Projects
        may later replace this default atlas with calibrated landmarks derived
        from the user's existing SarahMemory avatar reference artwork.
        """
        return {
            "head_top": (0.50, 0.10),
            "temple_left": (0.31, 0.25), "temple_right": (0.69, 0.25),
            "left_brow": (0.40, 0.30), "right_brow": (0.60, 0.30),
            "left_eye": (0.40, 0.36), "right_eye": (0.60, 0.36),
            "nose_bridge": (0.50, 0.35), "nose_tip": (0.50, 0.47),
            "mouth_left": (0.43, 0.55), "upper_lip": (0.50, 0.54),
            "mouth_right": (0.57, 0.55), "lower_lip": (0.50, 0.58),
            "jaw_left": (0.36, 0.52), "chin": (0.50, 0.66), "jaw_right": (0.64, 0.52),
            "neck_left": (0.42, 0.68), "neck_right": (0.58, 0.68),
            "shoulder_left": (0.25, 0.76), "shoulder_right": (0.75, 0.76),
            "chest_left": (0.34, 0.80), "chest_center": (0.50, 0.82), "chest_right": (0.66, 0.80),
            "torso_left": (0.28, 0.96), "torso_right": (0.72, 0.96),
        }

    @staticmethod
    def _live_avatar_identity_stiffness() -> Dict[str, float]:
        return {
            "head_top": 0.92, "temple_left": 0.86, "temple_right": 0.86,
            "nose_bridge": 0.94, "nose_tip": 0.88,
            "left_eye": 0.72, "right_eye": 0.72,
            "jaw_left": 0.70, "jaw_right": 0.70,
            "neck_left": 0.55, "neck_right": 0.55,
            "mouth_left": 0.25, "mouth_right": 0.25, "upper_lip": 0.18, "lower_lip": 0.15,
            "left_brow": 0.20, "right_brow": 0.20, "chin": 0.45,
            "shoulder_left": 0.25, "shoulder_right": 0.25,
            "chest_left": 0.10, "chest_center": 0.08, "chest_right": 0.10,
            "torso_left": 0.15, "torso_right": 0.15,
        }

    @staticmethod
    def _live_avatar_triangles() -> List[Tuple[str, str, str]]:
        return [
            ("head_top", "temple_left", "left_brow"), ("head_top", "left_brow", "right_brow"),
            ("head_top", "right_brow", "temple_right"), ("temple_left", "left_brow", "left_eye"),
            ("left_brow", "nose_bridge", "left_eye"), ("right_brow", "right_eye", "nose_bridge"),
            ("temple_right", "right_eye", "right_brow"), ("left_eye", "nose_bridge", "nose_tip"),
            ("nose_bridge", "right_eye", "nose_tip"), ("temple_left", "left_eye", "jaw_left"),
            ("left_eye", "nose_tip", "mouth_left"), ("right_eye", "mouth_right", "nose_tip"),
            ("temple_right", "jaw_right", "right_eye"), ("nose_tip", "upper_lip", "mouth_left"),
            ("nose_tip", "mouth_right", "upper_lip"), ("mouth_left", "upper_lip", "lower_lip"),
            ("upper_lip", "mouth_right", "lower_lip"), ("mouth_left", "lower_lip", "jaw_left"),
            ("mouth_right", "jaw_right", "lower_lip"), ("jaw_left", "lower_lip", "chin"),
            ("lower_lip", "jaw_right", "chin"), ("jaw_left", "chin", "neck_left"),
            ("chin", "neck_right", "neck_left"), ("chin", "jaw_right", "neck_right"),
            ("neck_left", "neck_right", "chest_center"), ("neck_left", "chest_center", "chest_left"),
            ("neck_right", "chest_right", "chest_center"), ("shoulder_left", "neck_left", "chest_left"),
            ("neck_right", "shoulder_right", "chest_right"), ("shoulder_left", "chest_left", "torso_left"),
            ("chest_left", "chest_center", "torso_left"), ("chest_center", "torso_right", "torso_left"),
            ("chest_center", "chest_right", "torso_right"), ("chest_right", "shoulder_right", "torso_right"),
        ]

    @staticmethod
    def _live_avatar_reference_candidates() -> List[str]:
        values: List[str] = []
        if SMG is not None:
            for attr in ("DEFAULT_AVATAR",):
                candidate = getattr(SMG, attr, None)
                if candidate:
                    values.append(os.path.abspath(os.fspath(candidate)))
            avatar_dir = getattr(SMG, "AVATAR_DIR", None)
            if avatar_dir:
                for name in ("avatar.png", "avatar.jpg", "SarahMemory.png", "SarahMemory.jpg", "default.png", "default.jpg"):
                    values.append(os.path.abspath(os.path.join(os.fspath(avatar_dir), name)))
        return values

    @staticmethod
    def _coerce_live_avatar_rgba(reference_rgba: Any, width: int, height: int) -> np.ndarray:
        """Convert caller/reference artwork into a bounded RGBA working surface."""
        if reference_rgba is None:
            raise ValueError("reference_rgba_required")
        arr = np.asarray(reference_rgba)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("reference_must_be_rgb_or_rgba")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2RGBA)
        if arr.shape[1] != width or arr.shape[0] != height:
            arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(arr)

    def _load_live_avatar_reference(self, width: int, height: int, reference_path: Optional[str] = None) -> Tuple[Optional[np.ndarray], str]:
        candidates = [os.path.abspath(reference_path)] if reference_path else []
        candidates.extend(self._live_avatar_reference_candidates())
        seen = set()
        for path in candidates:
            if not path or path in seen:
                continue
            seen.add(path)
            try:
                if not os.path.isfile(path):
                    continue
                st = os.stat(path)
                key = (
                    os.path.abspath(path), int(width), int(height),
                    int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1_000_000_000))),
                    int(st.st_size),
                )
                with self._live_avatar_lock:
                    cached = self._live_avatar_reference_cache.get(key)
                    if isinstance(cached, np.ndarray):
                        return cached, path

                raw_bytes = _bounded_image_file(path)
                bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if bgr is None:
                    continue
                if bgr.ndim == 2:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGRA)
                elif bgr.shape[2] == 3:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
                else:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGBA)
                rgba = self._coerce_live_avatar_rgba(bgr, width, height)
                with self._live_avatar_lock:
                    # Remove stale versions of the same path/working size.
                    stale = [k for k in self._live_avatar_reference_cache if k[0] == key[0] and k[1:3] == key[1:3] and k != key]
                    for k in stale:
                        self._live_avatar_reference_cache.pop(k, None)
                    self._live_avatar_reference_cache[key] = rgba
                    while len(self._live_avatar_reference_cache) > self._live_avatar_reference_cache_max:
                        self._live_avatar_reference_cache.pop(next(iter(self._live_avatar_reference_cache)), None)
                return rgba, path
            except Exception:
                continue
        return None, ""

    @staticmethod
    def _warp_live_avatar_triangle(source: np.ndarray, destination: np.ndarray, source_tri: List[Tuple[float, float]], target_tri: List[Tuple[float, float]]) -> None:
        """Warp one RGBA triangle using OpenCV's affine raster primitive."""
        src = np.float32(source_tri)
        dst = np.float32(target_tri)
        src_rect = cv2.boundingRect(src)
        dst_rect = cv2.boundingRect(dst)
        sx, sy, sw, sh = src_rect
        dx, dy, dw, dh = dst_rect
        if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
            return
        src_crop = source[sy:sy + sh, sx:sx + sw]
        if src_crop.size == 0:
            return
        src_local = np.float32([(p[0] - sx, p[1] - sy) for p in source_tri])
        dst_local = np.float32([(p[0] - dx, p[1] - dy) for p in target_tri])
        matrix = cv2.getAffineTransform(src_local, dst_local)
        warped = cv2.warpAffine(src_crop, matrix, (dw, dh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = np.zeros((dh, dw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(dst_local), 255, lineType=cv2.LINE_AA)
        y2 = min(destination.shape[0], dy + dh)
        x2 = min(destination.shape[1], dx + dw)
        if dx < 0 or dy < 0 or x2 <= dx or y2 <= dy:
            return
        warped = warped[:y2 - dy, :x2 - dx]
        mask = mask[:y2 - dy, :x2 - dx]
        roi = destination[dy:y2, dx:x2]
        inv = cv2.bitwise_not(mask)
        for channel in range(destination.shape[2]):
            roi[:, :, channel] = cv2.bitwise_or(cv2.bitwise_and(roi[:, :, channel], inv), cv2.bitwise_and(warped[:, :, channel], mask))

    @staticmethod
    def _resolve_live_avatar_logic():
        """Return SarahMemoryLogicCalc or a bounded local math fallback for diagnostics."""
        try:
            import SarahMemoryLogicCalc as _LC  # type: ignore
            return _LC, "SarahMemoryLogicCalc"
        except Exception:
            class _FallbackLogic:
                @staticmethod
                def sml_clamp(value, low, high):
                    return max(low, min(high, float(value)))

                @staticmethod
                def sml_avatar_deformation_offsets(params):
                    clamp = _FallbackLogic.sml_clamp
                    jaw = clamp(params.get("jaw_open", 0.0), 0.0, 1.0)
                    blink_l = clamp(params.get("blink_left", 0.0), 0.0, 1.0)
                    blink_r = clamp(params.get("blink_right", 0.0), 0.0, 1.0)
                    gaze_x = clamp(params.get("gaze_x", 0.0), -1.0, 1.0)
                    gaze_y = clamp(params.get("gaze_y", 0.0), -1.0, 1.0)
                    breath = clamp(params.get("breath", 0.0), -1.0, 1.0)
                    smile = clamp(params.get("smile", 0.0), -1.0, 1.0)
                    return {
                        "lower_lip": (0.0, 0.035 * jaw),
                        "chin": (0.0, 0.018 * jaw),
                        "mouth_left": (-0.012 * smile, -0.012 * smile),
                        "mouth_right": (0.012 * smile, -0.012 * smile),
                        "left_eye": (0.010 * gaze_x, 0.006 * gaze_y + 0.012 * blink_l),
                        "right_eye": (0.010 * gaze_x, 0.006 * gaze_y + 0.012 * blink_r),
                        "left_brow": (0.0, -0.010 * (1.0 - blink_l)),
                        "right_brow": (0.0, -0.010 * (1.0 - blink_r)),
                        "chest_center": (0.0, -0.015 * breath),
                        "chest_left": (-0.006 * breath, -0.010 * breath),
                        "chest_right": (0.006 * breath, -0.010 * breath),
                    }

                @staticmethod
                def sml_apply_normalized_offsets(points, offsets, stiffness):
                    out = dict(points)
                    for name, delta in offsets.items():
                        if name in out:
                            x, y = out[name]
                            dx, dy = delta
                            mobility = 1.0 - float(stiffness.get(name, 0.5))
                            out[name] = (_FallbackLogic.sml_clamp(x + dx * mobility, 0.0, 1.0), _FallbackLogic.sml_clamp(y + dy * mobility, 0.0, 1.0))
                    return out

                @staticmethod
                def sml_scale_normalized_points(points, width, height):
                    return {k: (float(v[0]) * (int(width) - 1), float(v[1]) * (int(height) - 1)) for k, v in points.items()}

                @staticmethod
                def sml_motion_vector(previous, current):
                    return (float(current[0]) - float(previous[0]), float(current[1]) - float(previous[1]))

                @staticmethod
                def sml_vector_magnitude(x, y):
                    return float((float(x) ** 2 + float(y) ** 2) ** 0.5)

                @staticmethod
                def sml_temporal_history_weight(motion_magnitude, color_difference):
                    motion_penalty = min(1.0, float(motion_magnitude) / 24.0)
                    color_penalty = min(1.0, float(color_difference) * 2.0)
                    return max(0.0, min(0.72, 0.55 * (1.0 - max(motion_penalty, color_penalty))))

                @staticmethod
                def sml_frame_budget_level(frame_ms, target_fps):
                    budget = 1000.0 / max(1.0, float(target_fps))
                    if frame_ms <= budget:
                        return 0
                    if frame_ms <= budget * 1.5:
                        return 1
                    if frame_ms <= budget * 2.0:
                        return 2
                    if frame_ms <= budget * 3.0:
                        return 3
                    return 4
            return _FallbackLogic, "local_fallback"

    def _apply_live_avatar_neon(self, frame: np.ndarray, landmarks_px: Dict[str, Tuple[float, float]], parameters: Dict[str, Any], quality_level: int) -> np.ndarray:
        _LC, _logic_source = self._resolve_live_avatar_logic()
        try:
            intensity = _LC.sml_clamp(parameters.get("neon_intensity", 0.35), 0.0, 1.0)
            wave = _LC.sml_clamp(parameters.get("neon_wave", 0.0), -1.0, 1.0)
        except Exception:
            return frame
        if intensity <= 0.001:
            return frame
        points = []
        for key in ("shoulder_left", "chest_left", "chest_center", "chest_right", "shoulder_right"):
            if key in landmarks_px:
                points.append(tuple(int(v) for v in landmarks_px[key]))
        if len(points) < 2:
            return frame
        emission = np.zeros(frame.shape[:2], dtype=np.uint8)
        thickness = 2 if quality_level >= 4 else 3
        cv2.polylines(emission, [np.int32(points)], False, int(128 + (127 * intensity)), thickness=thickness, lineType=cv2.LINE_AA)
        highlight_index = 0 if wave < -0.33 else (len(points) // 2 if wave < 0.33 else len(points) - 1)
        cv2.circle(emission, points[highlight_index], 5 if quality_level < 3 else 3, 255, -1, lineType=cv2.LINE_AA)
        blur_radius = 11 if quality_level == 0 else (7 if quality_level <= 2 else 3)
        glow = cv2.GaussianBlur(emission, (blur_radius | 1, blur_radius | 1), 0)
        overlay = np.zeros_like(frame)
        overlay[:, :, 0] = np.maximum(emission, glow)
        overlay[:, :, 1] = np.maximum(emission, glow)
        overlay[:, :, 2] = np.maximum(emission, glow)
        overlay[:, :, 3] = np.maximum(emission, glow)
        return cv2.addWeighted(frame, 1.0, overlay, float(intensity) * 0.32, 0.0)

    def render_live_avatar_frame(
        self,
        parameter_packet: Optional[Dict[str, Any]] = None,
        *,
        width: int = 512,
        height: int = 512,
        reference_path: Optional[str] = None,
        reference_rgba: Any = None,
        use_temporal_history: bool = True,
    ) -> Dict[str, Any]:
        """Render one persistent live-avatar RGBA frame with isolated stream history."""
        started = time.perf_counter()
        width, height = validate_canvas_dimensions(width, height)
        packet = dict(parameter_packet or {})
        params = packet.get("parameters") if isinstance(packet.get("parameters"), dict) else packet
        _LC, logic_source = self._resolve_live_avatar_logic()

        if reference_rgba is not None:
            try:
                source = self._coerce_live_avatar_rgba(reference_rgba, width, height)
                source_id = "caller_rgba:" + _sha256_ndarray(source)[:16]
            except Exception as exc:
                return {"ok": False, "error": f"invalid_reference_rgba:{exc}", "execution_authority": False, "pixel_authority": True}
        else:
            source, source_id = self._load_live_avatar_reference(width, height, reference_path=reference_path)
            if source is None:
                return {
                    "ok": False,
                    "error": "avatar_reference_artwork_not_found",
                    "reference_candidates": self._live_avatar_reference_candidates(),
                    "execution_authority": False,
                    "pixel_authority": True,
                    "fallback_required": True,
                    "logic_source": logic_source,
                }

        normalized = self._live_avatar_landmark_atlas()
        offsets = _LC.sml_avatar_deformation_offsets(params)
        target_norm = _LC.sml_apply_normalized_offsets(normalized, offsets, self._live_avatar_identity_stiffness())
        source_px = _LC.sml_scale_normalized_points(normalized, width, height)
        target_px = _LC.sml_scale_normalized_points(target_norm, width, height)

        current = source.copy()
        for names in self._live_avatar_triangles():
            if not all(name in source_px and name in target_px for name in names):
                continue
            self._warp_live_avatar_triangle(source, current, [source_px[n] for n in names], [target_px[n] for n in names])

        stream_key = (str(source_id), int(width), int(height))
        with self._live_avatar_lock:
            if stream_key not in self._live_avatar_streams and len(self._live_avatar_streams) >= CANVAS_MAX_AVATAR_STREAMS:
                self._live_avatar_streams.pop(next(iter(self._live_avatar_streams)))
            stream = self._live_avatar_streams.setdefault(stream_key, {"history": None, "landmarks": {}, "parameters": {}, "frame_id": 0, "last_health": {}})
            quality_level = int((stream.get("last_health") or {}).get("quality_level") or 0)

        current = self._apply_live_avatar_neon(current, target_px, params, quality_level)

        with self._live_avatar_lock:
            stream = self._live_avatar_streams.setdefault(stream_key, {"history": None, "landmarks": {}, "parameters": {}, "frame_id": 0, "last_health": {}})
            history_weight = 0.0
            motion_magnitude = 0.0
            color_difference = 0.0
            previous_history = stream.get("history")
            previous_landmarks = stream.get("landmarks") or {}
            previous_parameters = stream.get("parameters") or {}
            if use_temporal_history and isinstance(previous_history, np.ndarray) and previous_history.shape == current.shape:
                vectors = []
                for name, point in target_px.items():
                    prev = previous_landmarks.get(name)
                    if prev is not None:
                        vectors.append(_LC.sml_motion_vector(prev, point))
                if vectors:
                    magnitudes = [_LC.sml_vector_magnitude(v[0], v[1]) for v in vectors]
                    motion_magnitude = sum(magnitudes) / len(magnitudes)
                diff = cv2.absdiff(current, previous_history)
                color_difference = _LC.sml_clamp(float(np.mean(diff)) / 255.0, 0.0, 1.0)
                history_weight = _LC.sml_temporal_history_weight(motion_magnitude, color_difference)
                if history_weight > 0.0:
                    current = cv2.addWeighted(current, 1.0 - history_weight, previous_history, history_weight, 0.0)

            changed_parameters = [k for k, v in params.items() if previous_parameters.get(k) != v]
            stream["history"] = current.copy()
            stream["landmarks"] = dict(target_px)
            stream["parameters"] = dict(params)
            stream["frame_id"] = int(stream.get("frame_id") or 0) + 1
            frame_id = int(stream["frame_id"])
            self._live_avatar_frame_id += 1

        frame_ms = (time.perf_counter() - started) * 1000.0
        quality_level = _LC.sml_frame_budget_level(frame_ms, 30.0)
        health = {
            "schema": "SarahMemory.avatar.render_health.v1",
            "frame_id": frame_id,
            "global_frame_id": self._live_avatar_frame_id,
            "frame_ms": frame_ms,
            "target_fps": 30.0,
            "quality_level": quality_level,
            "history_weight": history_weight,
            "motion_magnitude": motion_magnitude,
            "color_difference": color_difference,
            "changed_parameters": changed_parameters[:64],
            "dirty_region_tracking": False,
            "partial_raster_update": False,
            "reference": source_id,
            "stream_key": stream_key,
            "logic_source": logic_source,
            "execution_authority": False,
        }
        with self._live_avatar_lock:
            self._live_avatar_streams[stream_key]["last_health"] = dict(health)
            self._live_avatar_last_health = dict(health)
        return {
            "ok": True,
            "schema": "SarahMemory.avatar.live_frame.v1",
            "frame_id": frame_id,
            "timestamp_monotonic": time.monotonic(),
            "frame_rgba": current,
            "landmarks": target_px,
            "render_health": health,
            "execution_authority": False,
            "pixel_authority": True,
            "owner": "SarahMemoryCanvasStudio",
        }

    def live_avatar_renderer_self_test(self) -> Dict[str, Any]:
        """Use an isolated in-memory renderer; never alter the live stream histories."""
        probe = object.__new__(CanvasStudio)
        probe._live_avatar_lock = threading.RLock()
        probe._live_avatar_streams = {}
        probe._live_avatar_frame_id = 0
        probe._live_avatar_last_health = {}
        probe._live_avatar_reference_cache = {}
        probe._live_avatar_reference_cache_max = 4
        synthetic = np.zeros((256, 256, 4), dtype=np.uint8)
        synthetic[:, :, 3] = 255
        cv2.circle(synthetic, (128, 92), 58, (85, 110, 145, 255), -1, lineType=cv2.LINE_AA)
        cv2.rectangle(synthetic, (70, 145), (186, 255), (45, 65, 90, 255), -1)
        packet = {"parameters": {"breath": 0.5, "jaw_open": 0.25, "blink_left": 0.1, "blink_right": 0.1, "gaze_x": 0.1, "neon_intensity": 0.4, "neon_wave": 0.2}}
        out = probe.render_live_avatar_frame(packet, width=256, height=256, reference_rgba=synthetic)
        second = probe.render_live_avatar_frame(packet, width=256, height=256, reference_rgba=synthetic)
        frame = out.get("frame_rgba")
        checks = [
            {"name": "render_ok", "passed": bool(out.get("ok"))},
            {"name": "rgba_shape", "passed": isinstance(frame, np.ndarray) and frame.shape == (256, 256, 4)},
            {"name": "persistent_frame_id", "passed": int(second.get("frame_id") or 0) > int(out.get("frame_id") or 0)},
            {"name": "temporal_metadata", "passed": "history_weight" in (second.get("render_health") or {})},
            {"name": "no_execution_authority", "passed": out.get("execution_authority") is False},
        ]
        return {"ok": all(c["passed"] for c in checks), "checks": checks, "render_health": second.get("render_health"), "execution_authority": False}



    def create_canvas(self, width: int, height: int, name: str = None, 
                     depth: int = 8, background_color: Tuple[int, int, int, int] = None) -> Canvas:
        """
        Create a new canvas
        
        Args:
            width: Canvas width in pixels
            height: Canvas height in pixels
            name: Canvas name (auto-generated if None)
            depth: Color depth (8, 16, or 32 bits)
            background_color: Initial background color
        
        Returns:
            The newly created Canvas object
        """
        if name is None:
            name = f"Canvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        canvas = Canvas(name, width, height, depth, background_color)
        self.canvases[canvas.id] = canvas
        self.active_canvas_id = canvas.id
        
        logging.info(f"[CanvasStudio] Created canvas '{name}' ({width}x{height})")
        return canvas
    
    def get_canvas(self, canvas_id: str = None) -> Optional[Canvas]:
        """Get a canvas by ID (or active canvas if ID is None)"""
        if canvas_id is None:
            canvas_id = self.active_canvas_id
        return self.canvases.get(canvas_id)
    
    @_synchronized_project_io
    def save_canvas(self, canvas: Canvas, filepath: str = None) -> bool:
        """Transactionally persist the existing .scp + _layers project format.

        All data is written and verified in a sibling stage directory before existing
        project files are touched. Any promotion failure restores both legacy paths.
        """
        stage = None
        retain_stage = False
        try:
            if not isinstance(canvas, Canvas) or not 1 <= len(canvas.layers) <= CANVAS_MAX_LAYERS:
                raise ValueError("invalid_canvas_layer_count")
            _strict_image_dimensions(canvas.width, canvas.height, depth=canvas.depth)
            total = sum(int(layer.data.nbytes) for layer in canvas.layers)
            if total > CANVAS_MAX_PROJECT_BYTES:
                raise ValueError("canvas_total_layer_budget_exceeded")
            for layer in canvas.layers:
                _strict_image_dimensions(layer.width, layer.height, depth=layer.depth)
                expected = (canvas.height, canvas.width, 4)
                if layer.data.shape != expected or layer.data.dtype != _depth_dtype(layer.depth):
                    raise ValueError("invalid_layer_shape_or_dtype")
            if filepath is None:
                filename = f"{canvas.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.scp"
                filepath = os.path.join(CANVAS_PROJECTS_DIR, filename)
            if not str(filepath).lower().endswith(".scp"):
                filepath = f"{filepath}.scp"
            path = _project_manifest_safe_path(filepath)
            parent = os.path.dirname(path)
            os.makedirs(parent, exist_ok=True)
            layers_path = _project_layer_dir(path)
            stage = tempfile.mkdtemp(prefix='.canvas-stage-', dir=parent)
            staged_layers = os.path.join(stage, 'new_layers')
            staged_manifest = os.path.join(stage, 'new_project.scp')
            backup_layers = os.path.join(stage, 'old_layers')
            backup_manifest = os.path.join(stage, 'old_project.scp')
            os.mkdir(staged_layers)
            checksums = {}
            for i, layer in enumerate(canvas.layers):
                name = f'layer_{i:03d}.npy'
                output = os.path.join(staged_layers, name)
                with open(output, 'wb') as stream:
                    np.save(stream, layer.data, allow_pickle=False)
                with open(output, 'rb') as stream:
                    checksums[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
                preview = _rgba_to_uint8(layer.data, layer.depth)
                _safe_imwrite(os.path.join(staged_layers, f'layer_{i:03d}.png'), cv2.cvtColor(preview, cv2.COLOR_RGBA2BGRA))
            data = {"canvas": canvas.to_dict(), "studio_version": CANVAS_STUDIO_VERSION,
                    "saved_at": datetime.now().isoformat(), "layer_storage": "npy_lossless_rgba",
                    "layer_sha256": checksums}
            raw = json.dumps(data, indent=2, ensure_ascii=False).encode('utf-8')
            if len(raw) > CANVAS_MAX_MANIFEST_BYTES:
                raise ValueError("manifest_size_limit_exceeded")
            with open(staged_manifest, 'wb') as stream:
                stream.write(raw)
            if not os.path.isfile(staged_manifest) or not all(os.path.isfile(os.path.join(staged_layers, n)) for n in checksums):
                raise OSError("stage_verification_failed")

            old_layers = False
            old_manifest = False
            new_layers = False
            new_manifest = False
            try:
                if os.path.exists(layers_path):
                    os.replace(layers_path, backup_layers)
                    old_layers = True
                if os.path.exists(path):
                    os.replace(path, backup_manifest)
                    old_manifest = True
                os.replace(staged_layers, layers_path)
                new_layers = True
                os.replace(staged_manifest, path)
                new_manifest = True
            except Exception as promotion_error:
                # Preserve staged backups if any rollback step itself fails.
                failures = []
                if new_manifest and os.path.isfile(path):
                    try:
                        os.remove(path)
                    except OSError as exc:
                        failures.append(str(exc))
                if new_layers and os.path.isdir(layers_path):
                    try:
                        shutil.rmtree(layers_path)
                    except OSError as exc:
                        failures.append(str(exc))
                if old_manifest:
                    try:
                        os.replace(backup_manifest, path)
                    except OSError as exc:
                        failures.append(str(exc))
                if old_layers:
                    try:
                        os.replace(backup_layers, layers_path)
                    except OSError as exc:
                        failures.append(str(exc))
                if failures:
                    retain_stage = True
                    logging.critical("[CanvasStudio] Rollback incomplete; operator recovery files retained at %s: %s", stage, failures)
                raise promotion_error
            logging.info("[CanvasStudio] Verified transactional project save: %s", path)
            return True
        except Exception as exc:
            logging.error("[CanvasStudio] Project save failed: %s; rollback recovery retained=%s", exc, retain_stage)
            return False
        finally:
            if not retain_stage and stage and os.path.isdir(stage):
                shutil.rmtree(stage, ignore_errors=True)
    
    @_synchronized_project_io
    def load_canvas(self, filepath: str) -> Optional[Canvas]:
        """Load bounded legacy .scp projects, verifying layer arrays before allocation."""
        try:
            path = _project_manifest_safe_path(filepath)
            if not os.path.isfile(path) or os.path.getsize(path) > CANVAS_MAX_MANIFEST_BYTES:
                raise ValueError("missing_or_oversized_project_manifest")
            with open(path, 'r', encoding='utf-8') as stream:
                project_data = json.load(stream)
            data = project_data['canvas']
            if not isinstance(data, dict):
                raise ValueError("invalid_canvas_manifest")
            width = int(data.get('width', DEFAULT_CANVAS_WIDTH))
            height = int(data.get('height', DEFAULT_CANVAS_HEIGHT))
            depth = int(data.get('depth', COLOR_DEPTH_8BIT))
            _strict_image_dimensions(width, height, depth=depth)
            layer_list = data.get('layers')
            if not isinstance(layer_list, list) or not 1 <= len(layer_list) <= CANVAS_MAX_LAYERS:
                raise ValueError("invalid_canvas_layer_count")
            if _depth_nbytes(width, height, depth) * len(layer_list) > CANVAS_MAX_PROJECT_BYTES:
                raise ValueError("canvas_total_layer_budget_exceeded")
            layer_dir = _project_layer_dir(path)
            legacy_dir = path.replace('.scp', '_layers')
            if not os.path.isdir(layer_dir) and os.path.isdir(legacy_dir):
                layer_dir = legacy_dir
            if os.path.islink(layer_dir):
                raise ValueError("project_layer_symlink_not_allowed")
            checksums = project_data.get('layer_sha256') or {}
            if not isinstance(checksums, dict):
                raise ValueError("invalid_layer_integrity_record")
            loaded_layers = []
            for index, info in enumerate(layer_list):
                if not isinstance(info, dict):
                    raise ValueError("invalid_layer_record")
                w, h, d = int(info.get('width', width)), int(info.get('height', height)), int(info.get('depth', depth))
                if (w, h, d) != (width, height, depth):
                    raise ValueError("inconsistent_layer_dimensions")
                npy = os.path.join(layer_dir, f'layer_{index:03d}.npy')
                png = os.path.join(layer_dir, f'layer_{index:03d}.png')
                if os.path.islink(npy) or os.path.islink(png):
                    raise ValueError("layer_symlink_not_allowed")
                if os.path.isfile(npy):
                    if os.stat(npy).st_size > _depth_nbytes(w, h, d) + 1_048_576:
                        raise ValueError("oversized_layer_file")
                    with contextlib.nullcontext(np.load(npy, allow_pickle=False, mmap_mode='r')) as mapped:
                        if mapped.shape != (h, w, 4) or mapped.dtype != _depth_dtype(d):
                            raise ValueError("invalid_layer_shape_or_dtype")
                        if checksums.get(os.path.basename(npy)):
                            with open(npy, 'rb') as stream:
                                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                            if digest != checksums[os.path.basename(npy)]:
                                raise ValueError("layer_integrity_mismatch")
                        pixels = np.array(mapped, copy=True)
                elif os.path.isfile(png):
                    encoded = _bounded_image_file(png)
                    pixels8 = _decode_image_bytes_rgba(encoded, w, h)
                    if pixels8 is None:
                        raise ValueError("invalid_layer_preview")
                    pixels = _float01_to_rgba_depth(pixels8.astype(np.float32) / 255.0, d)
                else:
                    raise ValueError("layer_data_missing")
                layer = CanvasLayer(str(info.get('name', f'Layer {index}'))[:160], w, h, d)
                layer.id = str(info.get('id') or layer.id)[:160]
                layer.opacity = max(0, min(100, int(info.get('opacity', 100))))
                try:
                    layer.blend_mode = BlendMode(info.get('blend_mode', BlendMode.NORMAL.value))
                except ValueError:
                    layer.blend_mode = BlendMode.NORMAL
                layer.visible = info.get('visible') is True if isinstance(info.get('visible'), bool) else str(info.get('visible', True)).lower() not in ('false', '0', 'no')
                layer.locked = info.get('locked') is True if isinstance(info.get('locked'), bool) else str(info.get('locked', False)).lower() in ('true', '1', 'yes')
                for attr, fallback in (("position", (0.0, 0.0)), ("scale", (1.0, 1.0))):
                    raw = info.get(attr, fallback)
                    values = tuple(raw) if isinstance(raw, (list, tuple)) and len(raw) == 2 else fallback
                    values = tuple(float(v) for v in values)
                    if not all(math.isfinite(v) and abs(v) <= 10_000 for v in values):
                        raise ValueError("invalid_layer_transform")
                    setattr(layer, attr, values)
                layer.rotation = float(info.get('rotation', 0))
                if not math.isfinite(layer.rotation):
                    raise ValueError("invalid_layer_rotation")
                layer.created_at = _parse_dt(info.get('created_at'), layer.created_at)
                layer.modified_at = _parse_dt(info.get('modified_at'), layer.modified_at)
                layer.data = pixels
                loaded_layers.append(layer)
            canvas = Canvas(str(data.get('name', 'Canvas'))[:160], width, height, depth, (0, 0, 0, 0))
            canvas.id = str(data.get('id') or canvas.id)[:160]
            canvas.author = str(data.get('author', canvas.author))[:160]
            canvas.created_at = _parse_dt(data.get('created_at'), canvas.created_at)
            canvas.modified_at = _parse_dt(data.get('modified_at'), canvas.modified_at)
            canvas.layers = loaded_layers
            canvas.active_layer_index = max(0, min(int(data.get('active_layer_index', 0)), len(loaded_layers) - 1))
            self.canvases[canvas.id] = canvas
            self.active_canvas_id = canvas.id
            logging.info("[CanvasStudio] Validated project load: %s", path)
            return canvas
        except Exception as exc:
            logging.error("[CanvasStudio] Project load rejected: %s", exc)
            return None
    
    def _export_uint8_rgba(self, canvas: Canvas, flatten: bool = True) -> np.ndarray:
        if flatten:
            image_data = canvas.flatten()
            depth = canvas.depth
        else:
            if not (0 <= canvas.active_layer_index < len(canvas.layers)):
                raise ValueError("active_layer_index_out_of_range")
            layer = canvas.layers[canvas.active_layer_index]
            image_data = layer.data
            depth = layer.depth
        return _rgba_to_uint8(image_data, depth)

    def export_canvas(self, canvas: Canvas, filepath: str, format: str = "PNG", quality: int = 90, flatten: bool = True) -> bool:
        """Stage/verify exports before replacing a previously valid output."""
        stage = ''
        try:
            fmt = _normalize_export_format(format)
            if fmt not in {_normalize_export_format(x) for x in SUPPORTED_EXPORT_FORMATS}:
                return False
            extension = 'jpg' if fmt == 'JPEG' else fmt.lower()
            path = os.path.abspath(os.fspath(filepath))
            if not path.lower().endswith('.' + extension):
                path += '.' + extension
            if os.path.islink(path):
                raise ValueError('export_symlink_not_allowed')
            parent = os.path.dirname(path)
            os.makedirs(parent, exist_ok=True)
            rgba8 = self._export_uint8_rgba(canvas, flatten=flatten)
            _strict_image_dimensions(rgba8.shape[1], rgba8.shape[0])
            quality = max(0, min(100, int(quality)))
            fd, stage = tempfile.mkstemp(prefix='.canvas-export-', suffix='.' + extension, dir=parent)
            os.close(fd)
            if fmt in ('PNG', 'BMP', 'WEBP', 'TIFF', 'TGA'):
                if fmt == 'TGA':
                    if not PIL_AVAILABLE or Image is None:
                        raise ValueError('tga_encoder_unavailable')
                    Image.fromarray(rgba8, 'RGBA').save(stage, 'TGA')
                    ok = True
                else:
                    out = cv2.cvtColor(rgba8, cv2.COLOR_RGBA2BGRA if fmt in ('PNG', 'WEBP', 'TIFF') else cv2.COLOR_RGBA2BGR)
                    params = []
                    if fmt == 'WEBP':
                        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
                    elif fmt == 'PNG':
                        params = [cv2.IMWRITE_PNG_COMPRESSION, DEFAULT_PNG_COMPRESSION]
                    elif fmt == 'TIFF':
                        params = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
                    ok = _safe_imwrite(stage, out, params)
            elif fmt == 'JPEG':
                out = cv2.cvtColor(rgba8, cv2.COLOR_RGBA2BGR)
                ok = _safe_imwrite(stage, out, [cv2.IMWRITE_JPEG_QUALITY, quality])
            elif fmt == 'PDF':
                if not PIL_AVAILABLE or Image is None:
                    return False
                Image.fromarray(rgba8[:, :, :3], 'RGB').save(stage, 'PDF', resolution=100.0)
                ok = True
            elif fmt == 'SVG':
                encoded_ok, encoded = cv2.imencode('.png', cv2.cvtColor(rgba8, cv2.COLOR_RGBA2BGRA))
                if not encoded_ok:
                    return False
                payload = base64.b64encode(encoded.tobytes()).decode('ascii')
                markup = f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas.width}" height="{canvas.height}" viewBox="0 0 {canvas.width} {canvas.height}"><image width="{canvas.width}" height="{canvas.height}" href="data:image/png;base64,{payload}"/></svg>'
                with open(stage, 'w', encoding='utf-8') as stream:
                    stream.write(markup)
                ok = True
            else:
                ok = False
            if not ok or not os.path.isfile(stage) or os.path.getsize(stage) <= 0:
                raise ValueError('export_stage_empty')
            if fmt in ('PNG', 'JPEG', 'WEBP', 'TIFF', 'BMP', 'TGA'):
                with Image.open(stage) as check:
                    if check.size != (canvas.width, canvas.height):
                        raise ValueError('export_dimension_mismatch')
                    check.verify()
            elif fmt == 'PDF':
                with open(stage, 'rb') as stream:
                    if stream.read(4) != b'%PDF':
                        raise ValueError('invalid_pdf_header')
            else:
                with open(stage, 'rb') as stream:
                    if b'<svg ' not in stream.read(512):
                        raise ValueError('invalid_svg_header')
            os.replace(stage, path)
            stage = ''
            logging.info("[CanvasStudio] Verified image export: %s", path)
            return True
        except Exception as exc:
            logging.error("[CanvasStudio] Export failed without replacing previous output: %s", exc)
            return False
        finally:
            if stage and os.path.exists(stage):
                try:
                    os.unlink(stage)
                except OSError:
                    pass

    def build_generation_manifest(
        self,
        prompt: str,
        width: int = None,
        height: int = None,
        *,
        style: str = "default",
        quality: str = "standard",
        lane: Optional[str] = None,
        expected_subjects: Optional[List[str]] = None,
        expected_text: Optional[List[str]] = None,
        verification_required: bool = True,
        minimum_confidence: float = 0.75,
    ) -> Dict[str, Any]:
        """Build a governed creative intent manifest for image generation."""
        width, height = validate_canvas_dimensions(int(width or 1024), int(height or 1024))
        return CanvasGenerationManifest.build(
            prompt=prompt,
            width=width,
            height=height,
            style=style,
            quality=quality,
            lane=lane,
            expected_subjects=expected_subjects,
            expected_text=expected_text,
            verification_required=verification_required,
            minimum_confidence=minimum_confidence,
        )

    def get_image_generation_backends(self) -> Dict[str, Any]:
        """Return available image generation hooks without invoking generation."""
        local = self._local_image_backend.capabilities()
        api_available = False
        api_hooks: List[str] = []
        try:
            import SarahMemoryAPI as _API  # type: ignore
            for name in ("generate_image", "image_generate", "generate_media_image", "generate_creative_image"):
                if callable(getattr(_API, name, None)):
                    api_available = True
                    api_hooks.append(name)
        except Exception:
            api_available = False
        return {
            "schema": "SarahMemory.canvas.generation_backends.v1",
            "local": local,
            "api": {"available": api_available, "hooks": api_hooks, "authority_owner": "SarahMemoryAPI"},
            "placeholder_preview_available": True,
            "placeholder_is_verified_generation": False,
            "local_first": True,
            "execution_authority": False,
        }

    def generate_from_prompt(
        self,
        prompt: str,
        width: int = None,
        height: int = None,
        style: str = "default",
        quality: str = "standard",
        *,
        lane: Optional[str] = None,
        verification_required: bool = True,
        allow_placeholder_preview: bool = False,
        minimum_confidence: float = 0.75,
    ) -> Optional[Canvas]:
        """Generate artwork and return a Canvas only for non-placeholder results by default.

        Backward-compatible callers still receive a Canvas for real generated
        output. Procedural fallback previews are no longer reported as completed
        image generation unless allow_placeholder_preview=True is explicit.
        Detailed state is always stored in self.last_generation_result.
        """
        result = self.generate_from_prompt_result(
            prompt,
            width=width,
            height=height,
            style=style,
            quality=quality,
            lane=lane,
            verification_required=verification_required,
            allow_placeholder_preview=allow_placeholder_preview,
            minimum_confidence=minimum_confidence,
        )
        canvas = result.get("canvas") if isinstance(result, dict) else None
        if isinstance(canvas, Canvas):
            return canvas
        return None

    def generate_from_prompt_result(
        self,
        prompt: str,
        width: int = None,
        height: int = None,
        style: str = "default",
        quality: str = "standard",
        *,
        lane: Optional[str] = None,
        expected_subjects: Optional[List[str]] = None,
        expected_text: Optional[List[str]] = None,
        verification_required: bool = True,
        allow_placeholder_preview: bool = False,
        minimum_confidence: float = 0.75,
        export_overlay_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create, inspect, verify, and classify an image generation attempt."""
        manifest = self.build_generation_manifest(
            prompt,
            width=width,
            height=height,
            style=style,
            quality=quality,
            lane=lane,
            expected_subjects=expected_subjects,
            expected_text=expected_text,
            verification_required=verification_required,
            minimum_confidence=minimum_confidence,
        )
        prompt_text = str(manifest.get("prompt") or "").strip()
        if len(prompt_text) > 8_192:
            result = {"ok": False, "status": "prompt_size_exceeded", "artifact_type": ARTIFACT_FAILED, "canvas": None, "verification": None, "execution_authority": False}
            self.last_generation_result = result
            return result
        if not prompt_text:
            result = {
                "ok": False,
                "status": "empty_prompt",
                "artifact_type": ARTIFACT_FAILED,
                "manifest": manifest,
                "canvas": None,
                "verification": None,
                "execution_authority": False,
            }
            self.last_generation_result = result
            return result

        width = int(manifest["width"])
        height = int(manifest["height"])
        lane_mode = str(manifest.get("lane") or LANE_AUTO).upper()
        generation: Dict[str, Any] = {}
        attempts: List[Dict[str, Any]] = []

        # LOCAL and AUTO always try explicit local hooks first.
        if lane_mode in (LANE_LOCAL, LANE_AUTO, LANE_OFFLINE):
            local_result = self._local_image_backend.generate(manifest)
            attempts.append({k: v for k, v in local_result.items() if k not in {"image_bytes"}})
            if local_result.get("ok") and local_result.get("image_bytes"):
                generation = local_result

        # API lane asks SarahMemoryAPI. AUTO only escalates when local failed.
        if not generation and lane_mode in (LANE_API, LANE_AUTO):
            api_result = self._try_generate_via_sarahmemory_api(
                prompt_text,
                width,
                height,
                style=str(manifest.get("style") or "default"),
                quality=str(manifest.get("quality") or "standard"),
                lane=lane_mode,
                manifest=manifest,
            )
            attempts.append({k: v for k, v in api_result.items() if k not in {"image_bytes"}})
            if api_result.get("ok") and api_result.get("image_bytes"):
                generation = api_result

        if not generation and not allow_placeholder_preview:
            result = {"ok": False, "accepted": False, "status": "image_backend_unavailable",
                      "artifact_type": ARTIFACT_FAILED, "canvas": None, "manifest": manifest,
                      "attempts": attempts, "verification": None,
                      "failure_reason": "; ".join(str(a.get("status") or "unavailable") for a in attempts[:4]) or "no_real_image_backend",
                      "execution_authority": False}
            self.last_generation_result = result
            return result

        # Final fallback is explicitly a placeholder preview, never verified generation.
        if not generation:
            img_bytes, mime = self._generate_offline_fallback(prompt_text, width, height, style=str(manifest.get("style") or "default"))
            generation = {
                "ok": bool(img_bytes),
                "status": ARTIFACT_PLACEHOLDER if img_bytes else ARTIFACT_FAILED,
                "artifact_type": ARTIFACT_PLACEHOLDER if img_bytes else ARTIFACT_FAILED,
                "provider": "CanvasStudio.procedural_placeholder",
                "image_bytes": img_bytes,
                "mime": mime,
                "network_used": False,
                "execution_authority": False,
                "reason": "no_real_local_or_api_image_backend_returned_bytes",
            }
            attempts.append({k: v for k, v in generation.items() if k not in {"image_bytes"}})

        result = self._finalize_generation_result(
            manifest=manifest,
            generation=generation,
            attempts=attempts,
            verification_required=verification_required,
            allow_placeholder_preview=allow_placeholder_preview,
            export_overlay_path=export_overlay_path,
        )
        self.last_generation_result = result
        return result

    def _finalize_generation_result(
        self,
        *,
        manifest: Dict[str, Any],
        generation: Dict[str, Any],
        attempts: List[Dict[str, Any]],
        verification_required: bool,
        allow_placeholder_preview: bool,
        export_overlay_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        width = int(manifest.get("width") or DEFAULT_CANVAS_WIDTH)
        height = int(manifest.get("height") or DEFAULT_CANVAS_HEIGHT)
        artifact_type = str(generation.get("artifact_type") or ARTIFACT_FAILED)
        img_bytes = generation.get("image_bytes")
        rgba = _decode_image_bytes_rgba(img_bytes if isinstance(img_bytes, (bytes, bytearray)) else b"", width, height)
        if rgba is None:
            return {
                "ok": False,
                "status": "image_decode_failed",
                "artifact_type": ARTIFACT_FAILED,
                "manifest": manifest,
                "attempts": attempts,
                "provider": generation.get("provider", "unknown"),
                "canvas": None,
                "verification": None,
                "execution_authority": False,
            }

        provider = str(generation.get("provider") or "unknown")
        verification = self._output_verifier.verify_rgba(rgba, manifest, artifact_type=artifact_type, provider=provider) if verification_required else {
            "schema": CanvasOutputVerifier.SCHEMA,
            "ok": artifact_type != ARTIFACT_PLACEHOLDER,
            "status": "verification_skipped",
            "confidence": 0.0,
            "artifact_type": artifact_type,
            "provider": provider,
            "execution_authority": False,
        }

        analysis = self._output_verifier.analyze_rgba(rgba, manifest, verification=verification)

        overlay_path = ""
        if export_overlay_path:
            try:
                overlay = self._output_verifier.render_overlay(rgba, verification)
                overlay_bgra = cv2.cvtColor(overlay, cv2.COLOR_RGBA2BGRA)
                if _safe_imwrite(export_overlay_path, overlay_bgra):
                    overlay_path = os.path.abspath(export_overlay_path)
            except Exception as exc:
                logging.warning(f"[CanvasStudio] Verification overlay export failed: {exc}")

        if artifact_type == ARTIFACT_PLACEHOLDER:
            status = "placeholder_preview_only"
            ok = bool(allow_placeholder_preview)
            accepted = bool(allow_placeholder_preview)
        elif verification_required and verification.get("ok") and verification.get("checks") and all(c.get("passed") for c in verification["checks"]):
            status = ARTIFACT_VERIFIED
            ok = True
            accepted = True
            artifact_type = ARTIFACT_VERIFIED
        elif generation.get("ok") and artifact_type != ARTIFACT_FAILED and not verification_required:
            status = ARTIFACT_UNVERIFIED
            ok = True
            accepted = True
            # Skipped verification cannot inherit a provider-asserted verified label.
            artifact_type = ARTIFACT_UNVERIFIED
        else:
            status = ARTIFACT_FAILED
            ok = False
            accepted = False

        canvas: Optional[Canvas] = None
        if accepted:
            canvas_name = f"AI_Generated_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            canvas = self.create_canvas(width, height, canvas_name)
            self._apply_rgba_to_canvas(canvas, rgba)
            try:
                canvas.generation_manifest = dict(manifest)  # type: ignore[attr-defined]
                canvas.generation_status = status  # type: ignore[attr-defined]
                canvas.generation_verification = dict(verification)  # type: ignore[attr-defined]
                canvas.generation_provider = provider  # type: ignore[attr-defined]
            except Exception:
                pass

        result = {
            "ok": bool(ok),
            "accepted": bool(accepted),
            "status": status,
            "artifact_type": artifact_type,
            "provider": provider,
            "lane": manifest.get("lane"),
            "manifest": manifest,
            "attempts": attempts,
            "canvas": canvas,
            "canvas_id": getattr(canvas, "id", "") if canvas is not None else "",
            "verification": verification,
            "analysis": analysis,
            "overlay_path": overlay_path,
            "image_sha256": _sha256_bytes(bytes(img_bytes) if isinstance(img_bytes, (bytes, bytearray)) else b""),
            "network_used": bool(generation.get("network_used", False)),
            "placeholder_preview": artifact_type == ARTIFACT_PLACEHOLDER,
            "failure_reason": "" if ok else (generation.get("reason") or verification.get("status") or status),
            "execution_authority": False,
        }
        if not ok:
            logging.warning(f"[CanvasStudio] Image generation not accepted: {result['failure_reason']}")
        else:
            logging.info(f"[CanvasStudio] Image generation accepted: {status} via {provider}")
        return result

    def preview_world_building(self, design: Dict[str, Any], *, reference_receipts: Optional[List[str]] = None) -> Dict[str, Any]:
        """Bind the last studio-verified art to an original bounded world concept.

        References are provenance pointers for later independent review, not
        permission to copy a design or proof of research. Never writes the world.
        """
        denied = {"ok": False, "schema": "SarahMemory.canvas.world_preview.v1", "execution_authority": False,
                  "world_mutation_authority": False, "production_learning_authority": False}
        result = self.last_generation_result
        if not isinstance(result, dict) or result.get("ok") is not True or result.get("accepted") is not True or result.get("artifact_type") != ARTIFACT_VERIFIED or result.get("placeholder_preview") is not False:
            return {**denied, "reason": "studio_verified_art_required"}
        manifest, verification = result.get("manifest"), result.get("verification")
        if not isinstance(manifest, dict) or not isinstance(verification, dict) or verification.get("status") != "verified" or verification.get("ok") is not True:
            return {**denied, "reason": "verification_missing"}
        checks = verification.get("checks")
        if not isinstance(checks, list) or not checks or not all(isinstance(c, dict) and c.get("passed") is True for c in checks):
            return {**denied, "reason": "verification_checks_failed"}
        if not any(c.get("name") == "expected_subjects" and c.get("passed") is True for c in checks):
            return {**denied, "reason": "subject_verification_required"}
        digest = result.get("image_sha256")
        manifest_hash = manifest.get("manifest_hash")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(manifest_hash, str) or manifest_hash != _stable_json_hash({k: v for k, v in manifest.items() if k != "manifest_hash"}):
            return {**denied, "reason": "artifact_or_manifest_integrity_missing"}
        refs = [] if reference_receipts is None else reference_receipts
        if not isinstance(refs, list) or len(refs) > 8 or not all(isinstance(x, str) and re.fullmatch(r"rcpt_[0-9a-f]{32}", x) for x in refs):
            return {**denied, "reason": "invalid_reference_receipts"}
        try:
            from SarahMemoryWorld import evaluate_world_creative_preview
            world = evaluate_world_creative_preview(design)
        except Exception:
            return {**denied, "reason": "world_preview_unavailable"}
        if world.get("ok") is not True:
            return {**denied, "reason": world.get("reason", "world_design_rejected"), "world": world}
        return {**denied, "ok": True, "status": "candidate_only", "image_sha256": digest,
                "manifest_hash": manifest_hash, "reference_receipts": list(dict.fromkeys(refs)),
                "references_independently_verified": False, "world": world, "requires_review": True}

    def _try_generate_via_sarahmemory_api(
        self,
        prompt: str,
        width: int,
        height: int,
        *,
        style: str = "default",
        quality: str = "standard",
        lane: str = LANE_API,
        manifest: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Ask SarahMemoryAPI to generate an image through provider-agnostic routing."""
        try:
            import SarahMemoryAPI as _API  # type: ignore
        except Exception as exc:
            return {"ok": False, "status": "sarahmemory_api_unavailable", "error": str(exc), "artifact_type": ARTIFACT_FAILED, "execution_authority": False}
        hook_names = ("generate_image", "image_generate", "generate_media_image", "generate_creative_image")
        for hook_name in hook_names:
            fn = getattr(_API, hook_name, None)
            if not callable(fn):
                continue
            try:
                try:
                    res = fn(prompt=prompt, width=width, height=height, style=style, quality=quality, lane=lane, manifest=manifest)
                except TypeError:
                    try:
                        res = fn(prompt=prompt, width=width, height=height, style=style, quality=quality)
                    except TypeError:
                        res = fn(prompt, width, height)
                img_bytes, mime, meta = LocalImageGenerationBackend._extract_bytes(res)
                if img_bytes:
                    return {
                        "ok": True,
                        "status": ARTIFACT_UNVERIFIED,
                        "artifact_type": ARTIFACT_UNVERIFIED,
                        "provider": f"SarahMemoryAPI.{hook_name}",
                        "image_bytes": img_bytes,
                        "mime": mime or "image/png",
                        "metadata": meta,
                        "network_used": lane == LANE_API or bool(meta.get("network_used", False)) if isinstance(meta, dict) else lane == LANE_API,
                        "execution_authority": False,
                    }
            except Exception as exc:
                logging.info(f"[CanvasStudio] SarahMemoryAPI hook {hook_name} failed: {exc}")
                continue
        return {
            "ok": False,
            "status": "sarahmemory_api_no_image_result",
            "artifact_type": ARTIFACT_FAILED,
            "provider": "SarahMemoryAPI",
            "image_bytes": None,
            "mime": None,
            "network_used": lane == LANE_API,
            "execution_authority": False,
        }

    def _try_generate_via_openai(self, prompt: str, width: int, height: int, *, style: str = "default", quality: str = "standard"):
        """Disabled direct-vendor path. Use SarahMemoryAPI/provider adapters instead."""
        logging.info("[CanvasStudio] Direct OpenAI image generation is disabled; use SarahMemoryAPI/provider routing")
        return (None, None)

    def _generate_offline_fallback(self, prompt: str, width: int, height: int, *, style: str = "default"):
        """Offline placeholder preview: deterministic graphic, not real image generation."""
        import io, hashlib, random
        w, h = int(width), int(height)
        seed = int(hashlib.sha256((prompt + "|" + str(style)).encode("utf-8")).hexdigest()[:8], 16)
        rnd = random.Random(seed)
        banner = "PLACEHOLDER PREVIEW - LOCAL IMAGE MODEL UNAVAILABLE"
        if PIL_AVAILABLE and Image is not None and ImageDraw is not None:
            img = Image.new("RGBA", (w, h), (0, 0, 0, 255))
            d = ImageDraw.Draw(img)
            for y in range(h):
                v = int(20 + 70 * (y / max(1, h - 1)))
                d.line([(0, y), (w, y)], fill=(v, v, min(255, v + 28), 255))
            for _ in range(120):
                x = rnd.randint(0, max(0, w - 1))
                y = rnd.randint(0, max(0, h - 1))
                r = rnd.randint(8, max(10, min(w, h)//10))
                col = (rnd.randint(60, 220), rnd.randint(60, 220), rnd.randint(60, 220), rnd.randint(55, 125))
                d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=2)
            try:
                font = ImageFont.truetype("arial.ttf", max(16, min(w, h) // 34)) if ImageFont else None
                small = ImageFont.truetype("arial.ttf", max(12, min(w, h) // 48)) if ImageFont else None
            except Exception:
                font = ImageFont.load_default() if ImageFont else None
                small = font
            pad = min(max(2, min(w, h) // 32), max(1, min(w, h) // 4))
            text = prompt if len(prompt) <= 220 else (prompt[:217] + "...")
            d.rectangle((pad - 8, pad - 8, w - pad + 8, pad + 70), fill=(110, 52, 0, 210))
            if font:
                d.text((pad, pad), banner, fill=(255, 255, 255, 240), font=font)
                d.text((pad, pad + 36), "This is not a verified generated image.", fill=(255, 235, 190, 240), font=small or font)
            d.rectangle((pad - 8, max(0, h - 170), w - pad + 8, h - pad + 8), fill=(0, 0, 0, 160))
            if font:
                d.text((pad, max(0, h - 155)), "Requested prompt:", fill=(255, 255, 255, 230), font=small or font)
                d.text((pad, max(0, h - 120)), text, fill=(230, 230, 230, 230), font=small or font)
            bio = io.BytesIO()
            img.save(bio, format="PNG")
            return (bio.getvalue(), "image/png")
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        for y in range(h):
            v = int(20 + 70 * (y / max(1, h - 1)))
            arr[y, :, :] = (v, v, min(255, v + 28), 255)
        for _ in range(80):
            center = (rnd.randint(0, max(0, w - 1)), rnd.randint(0, max(0, h - 1)))
            radius = rnd.randint(6, max(8, min(w, h)//10))
            color = (rnd.randint(60, 220), rnd.randint(60, 220), rnd.randint(60, 220), rnd.randint(80, 170))
            cv2.circle(arr, center, radius, color, 1, lineType=cv2.LINE_AA)
        cv2.rectangle(arr, (10, 10), (min(w - 1, 760), 58), (110, 52, 0, 255), -1)
        cv2.putText(arr, "PLACEHOLDER PREVIEW - LOCAL IMAGE MODEL UNAVAILABLE", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255, 255), 2, cv2.LINE_AA)
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA))
        return (encoded.tobytes() if ok else b'', "image/png")

    def _apply_rgba_to_canvas(self, canvas: 'Canvas', rgba: np.ndarray) -> bool:
        """Push RGBA pixels into the active layer data as internal RGBA."""
        layer = canvas.get_active_layer()
        if layer is None:
            return False
        if rgba.shape[:2] != (int(canvas.height), int(canvas.width)):
            rgba = cv2.resize(rgba, (int(canvas.width), int(canvas.height)), interpolation=cv2.INTER_LINEAR)
        layer.data = _float01_to_rgba_depth(rgba.astype(np.float32) / 255.0, layer.depth)
        layer.modified_at = datetime.now()
        canvas.modified_at = datetime.now()
        return True

    def _apply_image_bytes_to_canvas(self, canvas: 'Canvas', img_bytes: bytes, *, mime: str | None = None):
        """Decode image bytes and push them into the active layer data as internal RGBA."""
        rgba = _decode_image_bytes_rgba(img_bytes, int(canvas.width), int(canvas.height))
        if rgba is None:
            return False
        return self._apply_rgba_to_canvas(canvas, rgba)

    def analyze_canvas_output(
        self,
        canvas: Optional[Canvas] = None,
        *,
        expected_text: Optional[List[str]] = None,
        expected_subjects: Optional[List[str]] = None,
        minimum_confidence: float = 0.75,
    ) -> Dict[str, Any]:
        """Inspect a current canvas through the same evidence path used after generation."""
        canvas = canvas or self.get_canvas()
        if canvas is None:
            return {"ok": False, "error": "canvas_not_found", "execution_authority": False}
        rgba = _rgba_to_uint8(canvas.flatten(), canvas.depth)
        manifest = {
            "expected_text": list(expected_text or []),
            "expected_subjects": list(expected_subjects or []),
            "minimum_confidence": float(max(0.0, min(1.0, minimum_confidence))),
        }
        verification = self._output_verifier.verify_rgba(
            rgba,
            manifest,
            artifact_type="canvas_output",
            provider="SarahMemoryCanvasStudio",
        )
        analysis = self._output_verifier.analyze_rgba(rgba, manifest, verification=verification)
        return {
            "ok": bool(analysis.get("ok")),
            "canvas_id": canvas.id,
            "verification": verification,
            "analysis": analysis,
            "execution_authority": False,
        }

    def read_and_understand_existing(
        self,
        image_path: str,
        *,
        expected_text: Optional[List[str]] = None,
        expected_subjects: Optional[List[str]] = None,
        minimum_confidence: float = 0.75,
    ) -> Dict[str, Any]:
        """Read an explicitly supplied image file without scanning for other files."""
        path = os.path.abspath(os.fspath(image_path))
        if not os.path.isfile(path) or os.path.islink(path):
            return {"ok": False, "error": "image_file_not_found", "source": path, "execution_authority": False}
        try:
            encoded = _bounded_image_file(path)
            raw = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise ValueError("image_decode_failed")
            if raw.ndim == 2:
                rgba = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGBA)
            elif raw.ndim == 3 and raw.shape[2] == 3:
                rgba = cv2.cvtColor(raw, cv2.COLOR_BGR2RGBA)
            elif raw.ndim == 3 and raw.shape[2] >= 4:
                rgba = cv2.cvtColor(raw[:, :, :4], cv2.COLOR_BGRA2RGBA)
            else:
                raise ValueError("unsupported_image_shape")
        except Exception as exc:
            return {"ok": False, "error": f"image_decode_failed:{exc}", "source": path, "execution_authority": False}

        manifest = {
            "expected_text": list(expected_text or []),
            "expected_subjects": list(expected_subjects or []),
            "minimum_confidence": float(max(0.0, min(1.0, minimum_confidence))),
        }
        verification = self._output_verifier.verify_rgba(
            rgba,
            manifest,
            artifact_type="existing_image",
            provider="SarahMemoryCanvasStudio.file_readback",
        )
        analysis = self._output_verifier.analyze_rgba(rgba, manifest, verification=verification)
        return {
            "ok": bool(analysis.get("ok")),
            "source": path,
            "verification": verification,
            "analysis": analysis,
            "execution_authority": False,
        }

    def get_neural_renderers(self) -> Dict[str, Dict[str, Any]]:
        """Return metadata for bounded neural renderers available to CanvasStudio."""
        result: Dict[str, Dict[str, Any]] = {}
        for name, renderer in getattr(self, "_neural_renderers", {}).items():
            try:
                result[str(name)] = renderer.get_capabilities()
            except Exception as exc:
                result[str(name)] = {
                    "renderer": str(name),
                    "ok": False,
                    "error": f"renderer_capability_error:{exc}",
                    "execution_authority": False,
                }
        return result

    def render_neural_view(
        self,
        scene_packet: Optional[Dict[str, Any]],
        camera_packet: Optional[Dict[str, Any]],
        *,
        renderer_name: str = "nerf",
        width: int = 512,
        height: int = 512,
    ) -> Dict[str, Any]:
        """Render a bounded neural view from explicit scene and camera packets."""
        name = str(renderer_name or "nerf").strip().lower()
        renderer = getattr(self, "_neural_renderers", {}).get(name)
        if renderer is None:
            return {
                "schema": "SarahMemory.canvas.neural_view.v1",
                "renderer": name,
                "ok": False,
                "status": "unknown_renderer",
                "error": "renderer_not_registered",
                "execution_authority": False,
                "network_authority": False,
                "training_authority": False,
                "governance": {
                    "local_first": True,
                    "direct_provider_calls": False,
                },
            }
        return renderer.render_view(
            scene_packet=scene_packet,
            camera_packet=camera_packet,
            width=int(width),
            height=int(height),
        )

    def batch_process(self, canvas_ids: List[str], operation: str, **kwargs) -> List[bool]:
        """Apply an operation to multiple canvases without false-success reporting."""
        results: List[bool] = []
        operation = str(operation or "").lower()
        for canvas_id in canvas_ids:
            canvas = self.get_canvas(canvas_id)
            if not canvas:
                results.append(False)
                continue
            try:
                if operation == "resize":
                    width = kwargs.get("width", kwargs.get("new_width", canvas.width))
                    height = kwargs.get("height", kwargs.get("new_height", canvas.height))
                    results.append(bool(canvas.resize(int(width), int(height))))
                elif operation == "color_correct":
                    results.append(bool(canvas.color_correct(**kwargs)))
                elif operation == "apply_effect":
                    effect = kwargs.get("effect_type", kwargs.get("effect"))
                    options = {k: v for k, v in kwargs.items() if k not in ("effect_type", "effect")}
                    results.append(bool(canvas.apply_effect(effect, **options)))
                elif operation == "export":
                    results.append(bool(self.export_canvas(canvas, **kwargs)))
                else:
                    logging.warning(f"[CanvasStudio] Unknown batch operation: {operation}")
                    results.append(False)
            except Exception as e:
                logging.error(f"[CanvasStudio] Batch operation failed for canvas {canvas_id}: {e}")
                results.append(False)
        successful = sum(1 for item in results if item)
        logging.info(f"[CanvasStudio] Batch operation '{operation}': {successful}/{len(canvas_ids)} successful")
        return results

    def get_studio_info(self) -> Dict:
        """Get Canvas Studio system information."""
        return {
            "version": CANVAS_STUDIO_VERSION,
            "release": CANVAS_STUDIO_RELEASE,
            "build": CANVAS_STUDIO_BUILD,
            "engine": "SarahMemoryCanvasStudio",
            "local_first": True,
            "import_side_effect_free": True,
            "execution_authority": False,
            "active_canvases": len(self.canvases),
            "pil_available": PIL_AVAILABLE,
            "scipy_available": SCIPY_AVAILABLE,
            "neural_renderers": self.get_neural_renderers(),
            "image_generation_backends": self.get_image_generation_backends(),
            "output_verification": {
                "schema": CanvasOutputVerifier.SCHEMA,
                "analysis_schema": CanvasOutputVerifier.ANALYSIS_SCHEMA,
                "ocr_local_first": True,
                "multi_pass_ocr": True,
                "object_detection_local_first": True,
                "structured_sobje_readback": True,
                "color_analysis": True,
                "composition_analysis": True,
                "typography_analysis": True,
                "existing_image_readback": True,
                "placeholder_rejection": True,
                "execution_authority": False,
            },
            "supported_formats": list(SUPPORTED_EXPORT_FORMATS),
            "implemented_blend_modes": [mode.value for mode in BlendMode],
            "native_16bit_export_verified": False,
            "svg_vector_editing": False,
            "nerf_model_inference": False,
            "gpu_raster_acceleration_verified": False,
            "implemented_filters": [item.value for item in FilterType],
            "implemented_gradients": [item.value for item in GradientType],
            "max_canvas_size": (MAX_CANVAS_WIDTH, MAX_CANVAS_HEIGHT),
            "directories": {
                "projects": CANVAS_PROJECTS_DIR,
                "exports": CANVAS_EXPORTS_DIR,
                "cache": CANVAS_CACHE_DIR,
                "templates": CANVAS_TEMPLATES_DIR,
                "brushes": CANVAS_BRUSHES_DIR
            }
        }


    def build_output_manifest(self, canvas: Canvas, filepath: str = "") -> Dict[str, Any]:
        """Return a bounded, serializable description of a canvas/output contract."""
        layer_count = len(canvas.layers) if canvas is not None else 0
        return {
            "schema": "SARAHMEMORY_CANVAS_OUTPUT_V1",
            "studio_version": CANVAS_STUDIO_VERSION,
            "canvas_id": getattr(canvas, "id", ""),
            "name": getattr(canvas, "name", ""),
            "width": int(getattr(canvas, "width", 0) or 0),
            "height": int(getattr(canvas, "height", 0) or 0),
            "depth": int(getattr(canvas, "depth", 0) or 0),
            "layer_count": layer_count,
            "output_path": os.path.abspath(filepath) if filepath else "",
            "created_at": datetime.now().isoformat(),
            "local_first": True,
            "execution_authority": False,
        }

    def enterprise_self_test(self) -> Dict[str, Any]:
        """Run bounded in-memory Canvas Studio checks without exporting files."""
        checks: List[Dict[str, Any]] = []
        try:
            dims = validate_canvas_dimensions(320, 180)
            checks.append({"name": "dimension_validation", "passed": dims == (320, 180), "observed": dims})
            canvas = Canvas("EnterpriseSelfTest", 64, 64, 8, (0, 0, 0, 0))
            top = canvas.add_layer("Top")
            top.fill_color((255, 0, 0, 255))
            flattened = canvas.flatten()
            checks.append({"name": "alpha_composite", "passed": int(flattened[0, 0, 3]) == 255 and int(flattened[0, 0, 0]) == 255, "observed": flattened[0, 0].tolist()})
            top.apply_opacity(50)
            before_alpha = int(top.data[0, 0, 3])
            ok_cc = canvas.color_correct(brightness=15)
            after_alpha = int(canvas.get_active_layer().data[0, 0, 3])
            checks.append({"name": "color_preserves_alpha", "passed": ok_cc and before_alpha == after_alpha, "observed": [before_alpha, after_alpha]})
            checks.append({"name": "resize_operation", "passed": canvas.resize(32, 48) and canvas.width == 32 and canvas.height == 48, "observed": [canvas.width, canvas.height]})
            checks.append({"name": "unsupported_effect_rejected", "passed": canvas.apply_effect("not_a_filter") is False})
            manifest = self.build_output_manifest(canvas)
            checks.append({"name": "manifest_contract", "passed": manifest.get("schema") == "SARAHMEMORY_CANVAS_OUTPUT_V1", "observed": manifest})
            analyzer_rgba = np.zeros((48, 64, 4), dtype=np.uint8)
            analyzer_rgba[:, :, :3] = (32, 96, 160)
            analyzer_rgba[:, :, 3] = 255
            color_metrics = self._output_verifier._analyze_color(analyzer_rgba)
            composition_metrics = self._output_verifier._analyze_composition(analyzer_rgba)
            checks.append({"name": "color_analysis", "passed": bool(color_metrics.get("dominant_palette")), "observed": color_metrics})
            checks.append({"name": "composition_analysis", "passed": composition_metrics.get("resolution") == [64, 48], "observed": composition_metrics})
            avatar = self.live_avatar_renderer_self_test()
            checks.append({"name": "live_avatar_self_test", "passed": bool(avatar.get("ok")), "observed": avatar.get("render_health")})
        except Exception as exc:
            checks.append({"name": "unexpected_exception", "passed": False, "observed": str(exc)})
        passed = sum(1 for check in checks if check.get("passed"))
        return {
            "ok": passed == len(checks),
            "passed": passed,
            "total": len(checks),
            "checks": checks,
            "file_write_performed": False,
            "network_used": False,
            "hardware_control": False,
        }



def design_from_verified_media_ratio(proof):
    """Original deterministic scene-only architectural draft from a proven ratio."""
    from fractions import Fraction
    from SarahMemoryCompare import compare_media_application_equation
    denied = {"ok": False, "execution_authority": False, "reason": "verified_rectangle_ratio_required"}
    if not isinstance(proof, dict):
        return denied
    checked = compare_media_application_equation(proof.get("equation"))
    if checked != proof or not checked.get("ok") or not checked.get("rectangle_ratio"):
        return denied
    a,b = map(Fraction, checked["rectangle_ratio"])
    # Fit an original model to the existing World plot envelope; no physical units.
    width, depth = float(a), float(b)
    return {"ok": True, "scope": "original_scene_design_only", "execution_authority": False,
            "design": {"style":"arcade", "floors":1, "width":width, "depth":depth,
                       "floorHeight":0.6, "parts":8, "era":2},
            "basis": "proven multiplication applied as a dimensionless aspect ratio",
            "physical_model_validated": False}


def render_verified_scene_mesh(proof, design):
    """Generate an original closed box mesh (OBJ), scene units only, no file writes."""
    import hashlib, math
    draft = design_from_verified_media_ratio(proof)
    denied = {"ok":False,"execution_authority":False}
    if not draft.get("ok") or not isinstance(design,dict): return denied
    try:
        w,d,h = (design[k] for k in ("width","depth","floorHeight"))
        if (not all(type(v) in (int,float) and math.isfinite(v) and 0<v<=1.08 for v in (w,d,h))
                or design.get("floors")!=1 or not .5<=h<=.7
                or not math.isclose(w/d,draft["design"]["width"]/draft["design"]["depth"],rel_tol=1e-10)):
            return denied
        vertices=[(-w/2,0,-d/2),(w/2,0,-d/2),(w/2,0,d/2),(-w/2,0,d/2),
                  (-w/2,h,-d/2),(w/2,h,-d/2),(w/2,h,d/2),(-w/2,h,d/2)]
        faces=[(1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(4,8,5,1)]
        obj="# SarahMemory original virtual footprint mesh; not physical engineering\no SarahMemoryScene\n"
        obj += "".join("v %.9f %.9f %.9f\n"%v for v in vertices)
        obj += "".join("f %d %d %d %d\n"%f for f in faces)
        return {"ok":True,"format":"obj","content":obj,"sha256":hashlib.sha256(obj.encode("ascii")).hexdigest(),
                "scope":"virtual_scene_mesh_only","execution_authority":False,"physical_model_validated":False}
    except (KeyError,TypeError,ValueError,ZeroDivisionError,OverflowError):
        return denied


def get_canvas_studio_capabilities() -> Dict[str, Any]:
    """Read-only module capability report; does not initialize a project or write files."""
    return {
        "ok": True,
        "module": "SarahMemoryCanvasStudio",
        "version": CANVAS_STUDIO_VERSION,
        "build": CANVAS_STUDIO_BUILD,
        "pil_available": bool(PIL_AVAILABLE),
        "opencv_available": cv2 is not None,
        "scipy_available": bool(SCIPY_AVAILABLE),
        "supported_import_formats": list(SUPPORTED_IMPORT_FORMATS),
        "supported_export_formats": list(SUPPORTED_EXPORT_FORMATS),
        "implemented_filters": [item.value for item in FilterType],
        "implemented_blend_modes": [item.value for item in BlendMode],
        "implemented_gradients": [item.value for item in GradientType],
        "max_canvas_size": [MAX_CANVAS_WIDTH, MAX_CANVAS_HEIGHT],
        "local_first": True,
        "network_optional": False,
        "direct_vendor_network_disabled": True,
        "local_image_backend_contract": True,
        "generation_manifest_schema": CanvasGenerationManifest.SCHEMA,
        "output_verification_schema": CanvasOutputVerifier.SCHEMA,
        "visual_analysis_schema": CanvasOutputVerifier.ANALYSIS_SCHEMA,
        "multi_pass_ocr": True,
        "structured_sobje_readback": True,
        "color_analysis": True,
        "composition_analysis": True,
        "typography_analysis": True,
        "existing_image_readback": True,
        "placeholder_preview_is_not_success": True,
        "lane_modes": sorted(LANE_VALUES),
        "artifact_statuses": [ARTIFACT_VERIFIED, ARTIFACT_UNVERIFIED, ARTIFACT_PLACEHOLDER, ARTIFACT_FAILED],
        "execution_authority": False,
        "persistent_live_avatar_renderer": True,
        "live_avatar_schema": "SarahMemory.avatar.live_frame.v1",
        "persistent_frame_history": True,
        "temporal_reconstruction": True,
        "reference_atlas_required_for_identity_render": True,
        "import_side_effect_free": True,
    }


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================

def main():
    """Main entry point for standalone execution"""
    print("=" * 80)
    print("SarahMemory Canvas Studio - World-Class Art & Graphics Engine")
    print(f"Version {CANVAS_STUDIO_VERSION} (Build {CANVAS_STUDIO_BUILD})")
    print("=" * 80)
    print()
    
    # Initialize studio
    studio = CanvasStudio()
    
    # Display system info
    info = studio.get_studio_info()
    print(f"Active Canvases: {info['active_canvases']}")
    print(f"PIL Available: {info['pil_available']}")
    print(f"SciPy Available: {info['scipy_available']}")
    print(f"Supported Formats: {', '.join(info['supported_formats'])}")
    print(f"Max Canvas Size: {info['max_canvas_size'][0]}x{info['max_canvas_size'][1]} pixels")
    print()
    
    # Create demo canvas
    print("Creating demo canvas...")
    canvas = studio.create_canvas(1920, 1080, "Demo_Canvas")
    
    # Add layers and effects
    print("Adding layers...")
    layer1 = canvas.add_layer("Gradient Layer")
    layer1.apply_gradient("radial", [(255, 0, 0), (0, 0, 255), (0, 255, 0)])
    
    layer2 = canvas.add_layer("Effect Layer")
    layer2.fill_color((255, 255, 255, 128))
    
    # Apply effects
    print("Applying effects...")
    canvas.set_active_layer(1)
    canvas.apply_effect("gaussian_blur", radius=10)
    canvas.color_correct(brightness=20, contrast=10, saturation=15)
    
    # Export canvas
    export_path = os.path.join(CANVAS_EXPORTS_DIR, "demo_output.png")
    print(f"Exporting to {export_path}...")
    
    if studio.export_canvas(canvas, export_path, format="PNG", quality=95):
        print(f"✓ Successfully exported to: {export_path}")
    else:
        print("✗ Export failed")
    
    # Save project
    project_path = os.path.join(CANVAS_PROJECTS_DIR, "demo_project.scp")
    print(f"Saving project to {project_path}...")
    
    if studio.save_canvas(canvas, project_path):
        print(f"✓ Successfully saved project: {project_path}")
    else:
        print("✗ Save failed")
    
    print()
    print("Demo complete!")
    print("=" * 80)


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if DEBUG_MODE else logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)

# ====================================================================
# END OF SarahMemoryCanvasStudio.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryCanvasStudio',
    "version": "v9.1.0a-enterprise-sml-0.3",
    "category": 'CreativeRendering',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['graphics_rendering', 'image_editing', 'avatar_frame_rendering', 'image_generation_routing', 'output_verification', 'ocr_readback', 'multi_pass_ocr', 'visual_analysis', 'composition_analysis', 'typography_analysis', 'existing_image_readback'],
    "supported_missions": ['Conversation', 'CreativeRendering', 'AvatarPresentation', 'VisualUnderstanding'],
    "supported_omega": ['Ω001', 'Ω070', 'Ω100'],
    "required_authority": ['Read', 'WriteCanvas'],
    "execution_authority": False,
    "priority": 50,
    "trust_level": "source_integrated",
    "internal_only": False,
    "metadata": {"sml_adapter": "creative_rendering_non_executing", "source_file": 'SarahMemoryCanvasStudio.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return copy.deepcopy(SML_ORGAN_METADATA)


def sml_health():
    """Report observed importability; unmeasured performance is not certified."""
    available = bool(np is not None and cv2 is not None)
    notes = ["SML adapter present", "execution_authority=False", "reliability/performance/stability/latency have not been measured"]
    if not PIL_AVAILABLE:
        notes.append("Pillow unavailable: image header inspection and PDF export disabled")
    if not SCIPY_AVAILABLE:
        notes.append("SciPy optional filters unavailable")
    return {
        "status": "Healthy" if available else "Degraded",
        "availability": 1.0 if available else 0.0,
        "integrity": 0.0, "performance": 0.0, "reliability": 0.0,
        "confidence": 0.0, "latency_ms": 0.0, "stability": 0.0,
        "compatibility": 0.0, "execution_authority": False,
        "notes": notes,
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'SarahMemoryCanvasStudio',
        "sml_adapter": True,
        "metadata": copy.deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
        "capabilities": get_canvas_studio_capabilities(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(copy.deepcopy(SML_ORGAN_METADATA))
        return sml_touch_packet(packet, organ='SarahMemoryCanvasStudio', action=action, note=note or "creative rendering organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

