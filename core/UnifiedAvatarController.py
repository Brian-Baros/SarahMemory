"""--==The SarahMemory Project==--
File: UnifiedAvatarController.py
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

UNIFIED AVATAR CONTROLLER v9.0.0
=============================================
This module has standards with advanced avatar management,
3D rendering integration, emotional expression sync, and multi-modal interaction while
maintaining 100% backward compatibility.

KEY ENHANCEMENTS:
-----------------
1. ADVANCED AVATAR CREATION
- Auto-switching design mechanism
- Local and API-based avatar generation
- Blender 3D rendering integration
- Real-time preview and updates
- Template-based avatar customization

2. EMOTIONAL EXPRESSION SYSTEM
- Real-time emotion synchronization
- Facial expression mapping
- Lip-sync animation
- Emotion transition smoothing
- Multi-layered expression control

3. 3D RENDERING PIPELINE
- Blender integration (4.4+)
- EEVEE/Cycles rendering support
- Optimized render settings
- Batch rendering capabilities
- Output format flexibility

4. VOICE-AVATAR SYNCHRONIZATION
- TTS-driven lip movements
- Emotion-based voice modulation
- Real-time avatar response
- Multi-threaded animation
- Smooth state transitions

5. CROSS-PLATFORM COMPATIBILITY
- Windows (Blender installed)
- Linux (Blender support)
- macOS compatibility
- Headless rendering mode
- Graceful degradation

BACKWARD COMPATIBILITY:
-----------------------
All existing function signatures are preserved:
- UnifiedAvatarController.__init__()
- UnifiedAvatarController.create_avatar(design_request)
- UnifiedAvatarController.modify_avatar(modification_command)
- UnifiedAvatarController.avatar_speak(message)
- AutoSwitchingMechanism.process_design_request(request)
- launch_blender_avatar_render(blend_file, output_image)

New functions added (non-breaking):
- validate_blender_installation()
- get_avatar_status()
- batch_render_expressions()
- update_avatar_settings()
- get_rendering_metrics()
- optimize_render_settings()

INTEGRATION POINTS:
-------------------
- SarahMemoryAvatar.py: Avatar state management
- SarahMemoryVoice.py: TTS integration
- SarahMemoryAiFunctions.py: AI command processing
- SarahMemorySynapes.py: Module composition
- SarahMemoryGlobals.py: Configuration
- SarahMemoryPersonality.py: Emotional state

3D RENDERING:
-------------
- Requires Blender 4.4+ (configurable path)
- EEVEE engine for real-time rendering
- Optimized sample rates
- Automated script generation
- Error recovery and fallbacks

===============================================================================
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "avatar_orchestrator"
# CATEGORY = "avatar_management"
# USER_FACING = False
# UI_EXPOSURE = "backend_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = "display_audio_gpu_optional"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "unified_avatar_controller"
# FAMILY = "avatar"
# GOVERNANCE_LEVEL = "restricted"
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
# NOTES = "High-level avatar orchestration layer for avatar creation, modification, emotion sync, Blender rendering, and voice-avatar coordination."
# --- SARAHMETA END ---
# v9.1.0a enterprise source hardening: original interfaces preserved; state-changing legacy paths require governed authorization.

import logging
import time
import threading
import random
import os
import subprocess
import json
import hashlib
import platform
import shutil
from datetime import datetime
from typing import Dict, List, Optional, Union, Any, Tuple
from pathlib import Path

# Core module imports with error handling
try:
    import SarahMemoryAvatar as avatar_module
except ImportError:
    avatar_module = None

try:
    import SarahMemoryVoice as tts_module
except ImportError:
    tts_module = None

try:
    import SarahMemoryAiFunctions as ai_functions
except ImportError:
    ai_functions = None

try:
    import SarahMemoryAdvCU as advcu_module
except ImportError:
    advcu_module = None

try:
    import SarahMemorySynapes as synapes_module
except ImportError:
    synapes_module = None

try:
    import SarahMemoryResearch as research_module
except ImportError:
    research_module = None

try:
    import SarahMemorySoftwareResearch as soft_research_module
except ImportError:
    soft_research_module = None

# REM Sleep governance/runtime lanes. All optional; absence degrades, never crashes.
try:
    import SarahMemoryCognitiveThinker as cognitive_thinker_module
except Exception:
    cognitive_thinker_module = None

try:
    import SarahMemoryCognitiveServices as cognitive_services_module
except Exception:
    cognitive_services_module = None

try:
    import SarahMemoryAssuranceGate as assurance_gate_module
except Exception:
    assurance_gate_module = None

try:
    import SarahMemorySelfAware as selfaware_module
except Exception:
    selfaware_module = None

try:
    import SarahMemoryEvolution as evolution_module
except Exception:
    evolution_module = None

try:
    import SarahMemoryDL as dl_module
except Exception:
    dl_module = None

try:
    import SarahMemoryAPI as api_module
except Exception:
    api_module = None

try:
    import SarahMemoryDiagnostics as diagnostics_module
except Exception:
    diagnostics_module = None

try:
    import SarahMemoryEmail as email_module
except Exception:
    email_module = None

try:
    import SarahMemoryFilesystem as filesystem_module
except Exception:
    filesystem_module = None

import SarahMemoryGlobals as globals_module

# =============================================================================
# LOGGING CONFIGURATION - v8.0 Enhanced
# =============================================================================
logger = logging.getLogger("UnifiedAvatarController")
logger.setLevel(logging.DEBUG if getattr(globals_module, 'DEBUG_MODE', False) else logging.INFO)
handler = logging.NullHandler()
formatter = logging.Formatter('%(asctime)s - v8.0 - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.hasHandlers():
    logger.addHandler(handler)

# =============================================================================
# ASYNC HELPER - Backward Compatible
# =============================================================================
try:
    run_async = globals_module.run_async
except AttributeError:
    def run_async(func, *args, **kwargs):
        """Fallback async helper."""
        thread = threading.Thread(target=func, args=args, kwargs=kwargs, daemon=True)
        thread.start()

# =============================================================================
# CONFIGURATION - v8.0 Enhanced
# =============================================================================

def _sm_avatar_base_dir() -> str:
    """Resolve SarahMemory install root without trusting process cwd."""
    try:
        base = getattr(globals_module, 'BASE_DIR', None)
        if base:
            return os.path.abspath(os.path.expanduser(str(base)))
    except Exception:
        pass
    try:
        here = Path(__file__).resolve()
        if here.parent.name.lower() == 'core':
            return str(here.parent.parent.resolve())
        for parent in here.parents:
            if (parent / 'core').is_dir() and ((parent / 'api').is_dir() or (parent / 'data').is_dir() or (parent / 'resources').is_dir()):
                return str(parent.resolve())
    except Exception:
        pass
    return os.path.abspath(os.getcwd())

def _sm_avatar_data_dir() -> str:
    try:
        data = getattr(globals_module, 'DATA_DIR', None)
        if data:
            return os.path.abspath(os.path.expanduser(str(data)))
    except Exception:
        pass
    return os.path.join(_sm_avatar_base_dir(), 'data')

def _sm_avatar_resources_dir() -> str:
    try:
        resources = getattr(globals_module, 'RESOURCES_DIR', None)
        if resources:
            return os.path.abspath(os.path.expanduser(str(resources)))
    except Exception:
        pass
    return os.path.join(_sm_avatar_base_dir(), 'resources')

def _sm_avatar_datasets_dir() -> str:
    try:
        datasets = getattr(globals_module, 'DATASETS_DIR', None)
        if datasets:
            return os.path.abspath(os.path.expanduser(str(datasets)))
    except Exception:
        pass
    return os.path.join(_sm_avatar_data_dir(), 'memory', 'datasets')

BLENDER_PATH = getattr(
    globals_module,
    'BLENDER_PATH',
    r"C:\Program Files\Blender Foundation\Blender 4.4\blender-launcher.exe"
)

AVATAR_MODELS_DIR = getattr(
    globals_module,
    'AVATAR_MODELS_DIR',
    os.path.join(_sm_avatar_data_dir(), 'avatar', 'models')
)

AVATAR_DIR = getattr(
    globals_module,
    'AVATAR_DIR',
    os.path.join(_sm_avatar_resources_dir(), 'avatars')
)

AVATAR_3D_DIR = getattr(
    globals_module,
    'AVATAR_3D_DIR',
    os.path.join(_sm_avatar_resources_dir(), 'avatars', '3D')
)

SANDBOX_DIR = getattr(
    globals_module,
    'SANDBOX_DIR',
    os.path.join(_sm_avatar_base_dir(), 'sandbox')
)

# Workspace creation belongs to explicit avatar initialization, not module import.

# SARAHMEMORY_PATCH_NOTE: avatar paths use governed BASE_DIR/DATA_DIR for portability.
# =============================================================================
# AUTO-SWITCHING MECHANISM - Backward Compatible
# =============================================================================
class AutoSwitchingMechanism:
    """
    Intelligent avatar design processing with local/API fallback.
    v8.0: Enhanced with caching and better error handling.
    """

    def __init__(self):
        self.local_cache = {}
        self.request_history = []
        logger.info("[v8.0] AutoSwitchingMechanism initialized")

    def process_design_request(self, request_description: Union[str, Dict]) -> Dict[str, Any]:
        """
        Process avatar design request with intelligent fallback.
        v8.0: Enhanced with validation and caching.

        Args:
            request_description: Design request (string or dict)

        Returns:
            Design information dictionary
        """
        try:
            # Normalize request
            if isinstance(request_description, str):
                request_key = request_description
                request_dict = {"request": request_description}
            else:
                request_key = str(request_description)
                request_dict = request_description

            logger.info(f"[v8.0] Processing design request: {request_key[:100]}")

            # Check cache
            if request_key in self.local_cache:
                logger.info("[v8.0] Design info found in cache")
                return self.local_cache[request_key]

            # Try local lookup
            local_result = self.lookup_local_design(request_dict)
            if local_result:
                self.local_cache[request_key] = local_result
                logger.info("[v8.0] Local design info retrieved")
                return local_result

            # Network module generation is deferred to the governed executor.
            # Default fallback
            logger.warning("[v8.0] Using default design template")
            default_design = self._get_default_design()
            self.local_cache[request_key] = default_design
            return default_design

        except Exception as e:
            logger.error(f"[v8.0] Design request error: {e}")
            return self._get_default_design()

    def lookup_local_design(self, request_description: Dict) -> Optional[Dict]:
        """
        Look up design in local database.
        v8.0: Enhanced placeholder for future implementation.
        """
        # TODO: Implement local design database lookup
        return None

    def log_design_info(self, request_description: str, design_info: Any) -> None:
        """
        Log design information for analytics.
        v8.0: Enhanced with structured logging.
        """
        try:
            self.request_history.append({
                "request": (request_description[:200] if isinstance(request_description, str) else str(request_description)[:200]),
                "timestamp": datetime.now().isoformat(),
                "has_design": bool(design_info)
            })

            # Keep history limited
            if len(self.request_history) > 100:
                self.request_history.pop(0)

            logger.debug(f"[v8.0] Logged design request")

        except Exception as e:
            logger.warning(f"[v8.0] Design logging error: {e}")

    def _get_default_design(self) -> Dict[str, Any]:
        """Get default avatar design."""
        return {
            "engine": "blender",
            "object_type": "character",
            "parameters": {
                "location": (0, 0, 0),
                "rotation": (0, 0, 0),
                "scale": (1, 1, 1),
                "material": "DefaultMaterial"
            },
            "metadata": {
                "version": "9.0.0",
                "fallback": True
            }
        }

# =============================================================================
# UNIFIED AVATAR CONTROLLER - v8.0 Enhanced
# =============================================================================
class UnifiedAvatarController:
    def _ensure_avatar_state_db(self):
        """Ensure avatar_state table exists (v8.0 safe init)."""
        try:
            import sqlite3
            base = getattr(globals_module, "DATASETS_DIR", _sm_avatar_datasets_dir())
            os.makedirs(os.path.dirname(base), exist_ok=True)
            candidates = [
                os.path.join(base, "avatar_state.db"),
                os.path.join(base, "synapses.db"),
            ]
            for db_path in candidates:
                try:
                    os.makedirs(os.path.dirname(db_path), exist_ok=True)
                    with sqlite3.connect(db_path) as conn:
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS avatar_state (
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                timestamp TEXT,
                                emotion TEXT,
                                color TEXT,
                                expression TEXT,
                                metadata TEXT
                            )
                        """)
                except Exception as _inner:
                    logger.debug(f"[v8.0] avatar_state DB init skipped for {db_path}: {_inner}")
        except Exception as e:
            logger.warning(f"[v8.0] avatar_state DB init failed: {e}")

    """
    Central controller for avatar creation, modification, and interaction.
    v8.0: Enhanced with comprehensive avatar management.
    """

    def __init__(self):
        """Initialize the unified avatar controller."""
        self.auto_switch = AutoSwitchingMechanism()
        self.avatar = avatar_module
        self.tts = tts_module
        self.ai = ai_functions
        self.render_count = 0
        self.last_emotion = "neutral"

        # SARAH_REM_BACKBONE_V2
        # Backend-only REM Sleep / Idle Evolution runtime state.
        # SarahMemoryGlobals.py remains read-only and is never patched/staged here.
        self._rem_lock = threading.RLock()
        self._rem_stop_event = threading.Event()
        self._rem_thread = None
        self._rem_last_user_activity = time.time()
        self._rem_state = {
            # REM Sleep is operational even when NEOSKYMATRIX is locked.
            # NEOSKYMATRIX only controls self-evolution / auto-promotion authority.
            "enabled": True,
            "running": False,
            "phase": "awake",
            "cycle_id": "",
            "started_at": None,
            "updated_at": None,
            "last_activity_at": self._rem_last_user_activity,
            "last_report": {},
            "reports": [],
            "cycles_completed": 0,
            "auto_applied": 0,
            "staged": 0,
            "rejected": 0,
            "reason": "initialized",
            "neosky_enabled": bool(getattr(globals_module, "NEOSKYMATRIX", False)),
            "self_evolution_allowed": bool(getattr(globals_module, "NEOSKYMATRIX", False)),
            "observation_only": not bool(getattr(globals_module, "NEOSKYMATRIX", False)),
            "manual_force_allowed": True,
            "protected_files": ["SarahMemoryGlobals.py", "SarahMemoryARILE.py"],
        }

        # Ensure avatar_state DB exists
        self._ensure_avatar_state_db()

        # Voice/avatar morph session state. This is coordination metadata only;
        # SarahMemoryVoice owns audio playback and AvatarPanel owns rendering.
        self._speech_lock = threading.RLock()
        self._active_speech_session: Dict[str, Any] = {}

        # Persistent live-avatar presentation state.  This controller owns only
        # semantic/rhythm -> physical parameter orchestration; it never renders pixels.
        self._live_motion_lock = threading.RLock()
        self._last_live_parameters: Dict[str, Any] = {}
        self._last_live_parameter_time = time.monotonic()

        logger.info("[v8.0] UnifiedAvatarController initialized")

    def create_avatar(self, design_request: Union[str, Dict]) -> None:
        """
        Create or update avatar based on design request.
        v8.0: Enhanced with better error handling and validation.

        Args:
            design_request: Avatar design specification
        """
        try:
            import traceback

            # Normalize request
            if isinstance(design_request, str):
                design_request = {"request": design_request}

            logger.info(f"[v8.0] Creating avatar: {design_request}")

            # Process design request
            design_info = self.auto_switch.process_design_request(design_request)

            # Validate design info
            if not isinstance(design_info, dict):
                logger.warning("[v8.0] Invalid design info, using defaults")
                design_info = self.auto_switch._get_default_design()

            # Validate Blender installation
            if not validate_blender_installation():
                logger.error("[v8.0] Blender not available - cannot render 3D avatar")
                if self.tts:
                    self.tts.synthesize_voice("Blender is not installed. 3D avatar rendering unavailable.")
                return

            # Setup render paths
            blend_file = os.path.join(AVATAR_MODELS_DIR, "Sarah.blend")
            output_image = os.path.join(AVATAR_DIR, f"avatar_rendered_{self.render_count}.jpg")

            # Check if blend file exists
            if not os.path.exists(blend_file):
                logger.warning(f"[v8.0] Blend file not found: {blend_file}")
                # Create a default blend file path or use fallback
                logger.info("[v8.0] Using default avatar configuration")

            # Render avatar
            logger.info(f"[v8.0] Rendering: {blend_file} → {output_image}")
            success = launch_blender_avatar_render(blend_file, output_image)

            if success:
                self.render_count += 1

                # Voice feedback
                if self.tts:
                    self.tts.synthesize_voice("My avatar has been updated.")

                # Update avatar panel if available
                if hasattr(globals_module, 'avatar_panel_instance'):
                    try:
                        globals_module.avatar_panel_instance.update_avatar()
                        logger.info("[v8.0] AvatarPanel GUI refreshed")
                    except Exception as e:
                        logger.warning(f"[v8.0] AvatarPanel refresh failed: {e}")

                logger.info("[v8.0] ✅ Avatar rendering completed successfully")

                # Sync avatar state
                if self.avatar:
                    try:
                        current_emotion = self.avatar.get_avatar_emotion()
                        self.avatar.set_avatar_expression(current_emotion)
                        self.avatar.update_avatar_expression(current_emotion)
                        self.avatar.simulate_lip_sync_async(2.0)
                        self.last_emotion = current_emotion
                    except Exception as e:
                        logger.warning(f"[v8.0] Avatar sync error: {e}")
            else:
                logger.warning("[v8.0] ⚠️ Avatar rendering failed")
                if self.tts:
                    self.tts.synthesize_voice("Avatar rendering encountered an error.")

        except Exception as e:
            logger.error(f"[v8.0] ❌ Avatar creation error: {e}")
            import traceback
            traceback.print_exc()

            if self.tts:
                self.tts.synthesize_voice("An error occurred during avatar creation.")

    def modify_avatar(self, modification_command: str) -> None:
        """
        Modify existing avatar based on command.
        v8.0: Enhanced with better command parsing.

        Args:
            modification_command: Modification instruction
        """
        try:
            logger.info(f"[v8.0] Modifying avatar: {modification_command}")

            command_lower = modification_command.lower()

            # Color modification
            if "color" in command_lower or "colour" in command_lower:
                colors = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "cyan"]
                desired_color = next((word for word in command_lower.split() if word in colors), None)

                if desired_color:
                    logger.info(f"[v8.0] Changing avatar color to {desired_color}")
                    if self.tts:
                        self.tts.synthesize_voice(f"Changing my color to {desired_color}.")

                    # Update avatar color
                    if self.avatar and hasattr(self.avatar, "update_avatar_color"):
                        try:
                            self.avatar.update_avatar_color(desired_color)
                            logger.info("[v8.0] ✅ Color updated successfully")
                        except Exception as e:
                            logger.error(f"[v8.0] Color update error: {e}")
                            if self.tts:
                                self.tts.synthesize_voice("I could not update my color.")
                    else:
                        logger.info("[v8.0] Simulated color update (no avatar module)")
                else:
                    logger.info("[v8.0] No valid color detected")
                    if self.tts:
                        self.tts.synthesize_voice("I did not understand the color request.")

            # Size/scale modification
            elif "size" in command_lower or "scale" in command_lower:
                if "bigger" in command_lower or "larger" in command_lower:
                    logger.info("[v8.0] Increasing avatar size")
                    if self.tts:
                        self.tts.synthesize_voice("Making myself bigger.")
                elif "smaller" in command_lower:
                    logger.info("[v8.0] Decreasing avatar size")
                    if self.tts:
                        self.tts.synthesize_voice("Making myself smaller.")
                else:
                    if self.tts:
                        self.tts.synthesize_voice("Please specify bigger or smaller.")

            # Expression modification
            elif "expression" in command_lower or "emotion" in command_lower:
                emotions = ["happy", "sad", "angry", "surprised", "neutral"]
                emotion = next((word for word in command_lower.split() if word in emotions), None)

                if emotion:
                    logger.info(f"[v8.0] Changing expression to {emotion}")
                    if self.tts:
                        self.tts.synthesize_voice(f"Changing my expression to {emotion}.")

                    if self.avatar and hasattr(self.avatar, "set_avatar_expression"):
                        try:
                            self.avatar.set_avatar_expression(emotion)
                            self.last_emotion = emotion
                        except Exception as _e:
                            # If avatar module relies on a DB table, ensure schema exists and retry once.
                            if "no such table: avatar_state" in str(_e).lower():
                                self._ensure_avatar_state_db()
                                try:
                                    self.avatar.set_avatar_expression(emotion)
                                    self.last_emotion = emotion
                                except Exception as _e2:
                                    raise _e2
                            else:
                                raise
                else:
                    if self.tts:
                        self.tts.synthesize_voice("Please specify an emotion.")

            else:
                logger.info("[v8.0] Modification command not recognized")
                if self.tts:
                    self.tts.synthesize_voice("I did not understand that modification command.")

        except Exception as e:
            logger.error(f"[v8.0] Modification error: {e}")
            if self.tts:
                self.tts.synthesize_voice("An error occurred during modification.")

    def avatar_speak(self, message: str) -> None:
        """
        Make avatar speak with synchronized animation.
        v8.0: Enhanced with emotion synchronization.

        Args:
            message: Message to speak
        """
        try:
            logger.info(f"[v8.0] Avatar speaking: {message[:50]}...")

            # Speak message
            if self.tts:
                self.tts.synthesize_voice(message)

            # Sync avatar animation
            if self.avatar:
                try:
                    # Get current emotion
                    current_emotion = self.avatar.get_avatar_emotion() if hasattr(self.avatar, "get_avatar_emotion") else self.last_emotion

                    logger.info(f"[v8.0] Syncing emotion: {current_emotion}")

                    # Update expression
                    if hasattr(self.avatar, "set_avatar_expression"):
                        self.avatar.set_avatar_expression(current_emotion)

                    if hasattr(self.avatar, "update_avatar_expression"):
                        self.avatar.update_avatar_expression(current_emotion)

                    # Simulate lip sync
                    if hasattr(self.avatar, "simulate_lip_sync_async"):
                        duration = len(message.split()) / 2.0  # Estimate speaking duration
                        self.avatar.simulate_lip_sync_async(duration)

                    self.last_emotion = current_emotion

                except Exception as e:
                    logger.warning(f"[v8.0] Avatar sync error: {e}")

        except Exception as e:
            logger.error(f"[v8.0] Avatar speak error: {e}")


    # -------------------------------------------------------------------------
    # AVATAR MORPHTOKEN LIVELOOP / VOICE SESSION ORCHESTRATION
    # -------------------------------------------------------------------------
    def _estimate_speech_duration_ms(self, text: str) -> int:
        try:
            if self.tts and hasattr(self.tts, "estimate_speech_duration_ms"):
                return int(self.tts.estimate_speech_duration_ms(text))
        except Exception:
            pass
        words = str(text or "").split()
        return max(1200, min(180000, int((len(words) / 1.45) * 1000) + 1200))

    def _voice_identity_packet(self) -> Dict[str, Any]:
        try:
            if self.tts and hasattr(self.tts, "get_primary_voice_identity"):
                packet = self.tts.get_primary_voice_identity()
                if isinstance(packet, dict):
                    return packet
        except Exception as exc:
            logger.debug(f"[AvatarVoice] SarahVoice identity unavailable: {exc}")
        return {
            "ok": True,
            "voice_model_id": "SarahVoice_v1",
            "voice_identity": "SarahMemory Speaking",
            "display_name": "SarahMemory Voice",
            "engine": "sarahvoice",
            "male_default_boot_voice_allowed": False,
        }

    def build_morph_token(self, from_state: str = "neutral", to_state: str = "speaking_soft", *, duration_ms: int = 420, speech_phase: str = "idle") -> Dict[str, Any]:
        """Build a compatibility token for the persistent live-state renderer.

        The legacy name is retained for API compatibility.  The token no longer
        instructs AvatarPanel to crossfade whole images; it describes a bounded
        state interpolation request consumed by the live avatar pipeline.
        """
        return {
            "schema": "SarahMemory.avatar.morphtoken.v2",
            "from_state": str(from_state or "neutral"),
            "to_state": str(to_state or "speaking_soft"),
            "duration_ms": max(120, int(duration_ms or 420)),
            "easing": "logiccalc_exponential_smoothing",
            "blend_mode": "persistent_state_deformation_v1",
            "affected_regions": ["eyes", "brows", "mouth", "head", "shoulders", "chest", "neon"],
            "speech_phase": str(speech_phase or "idle"),
            "viseme_mode": "speech_energy_or_viseme_when_available",
            "ram_only": True,
            "store_generated_frames": False,
            "fallback": "last_verified_live_frame_then_reference",
            "source": "UnifiedAvatarController",
            "execution_authority": False,
            "pixel_authority": False,
        }

    def _expression_physical_targets(self, expression: str) -> Dict[str, float]:
        """Presentation mapping only; no cognitive conclusion is made here."""
        key = str(expression or "neutral").strip().lower()
        # Physical rails, not image/frame selection.  Unknown states remain neutral.
        profiles = {
            "concerned": {"brow_left": 0.18, "brow_right": 0.18, "head_pitch": 1.4, "eyelid_left": -0.05, "eyelid_right": -0.05},
            "curious": {"brow_left": 0.15, "brow_right": 0.05, "head_yaw": 1.5, "head_pitch": -0.5},
            "alert": {"brow_left": 0.10, "brow_right": 0.10, "eyelid_left": 0.08, "eyelid_right": 0.08, "head_pitch": -0.7},
            "relaxed": {"brow_left": -0.04, "brow_right": -0.04, "eyelid_left": -0.06, "eyelid_right": -0.06, "head_pitch": 0.8},
            "tired": {"eyelid_left": -0.20, "eyelid_right": -0.20, "head_pitch": 2.0, "shoulder_left": -0.05, "shoulder_right": -0.05},
            "excited": {"brow_left": 0.16, "brow_right": 0.16, "eyelid_left": 0.06, "eyelid_right": 0.06, "head_pitch": -1.0},
            "focused": {"brow_left": 0.05, "brow_right": 0.05, "head_pitch": -0.4},
            "thinking": {"brow_left": 0.08, "brow_right": -0.02, "head_yaw": 1.2, "head_pitch": 0.4},
            "ready": {},
            "neutral": {},
            "idle": {},
        }
        return dict(profiles.get(key, {}))

    def build_live_avatar_parameter_packet(
        self,
        semantic_state: Optional[Dict[str, Any]] = None,
        rhythm_state: Optional[Dict[str, Any]] = None,
        *,
        now_monotonic: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Convert approved avatar/rhythm state into bounded physical parameters.

        LogicCalc owns smoothing and numeric bounds.  This method has no execution
        or pixel authority and is safe to call at render frequency.
        """
        semantic = dict(semantic_state or {})
        rhythm = dict(rhythm_state or {})
        now = float(now_monotonic if now_monotonic is not None else time.monotonic())
        try:
            import SarahMemoryLogicCalc as _LC  # type: ignore
        except Exception as exc:
            return {"ok": False, "schema": "SarahMemory.avatar.parameters.v1", "error": f"LogicCalc unavailable: {exc}", "execution_authority": False, "pixel_authority": False}

        expression = str(semantic.get("expression") or semantic.get("affect") or self.last_emotion or "neutral").strip().lower()
        targets: Dict[str, Any] = {
            "gaze_x": semantic.get("gaze_x", 0.0),
            "gaze_y": semantic.get("gaze_y", 0.0),
            "jaw_open": semantic.get("jaw_open", 0.0),
            "head_pitch": semantic.get("head_pitch", 0.0),
            "head_yaw": semantic.get("head_yaw", 0.0),
            "head_roll": semantic.get("head_roll", 0.0),
            "shoulder_left": semantic.get("shoulder_left", 0.0),
            "shoulder_right": semantic.get("shoulder_right", 0.0),
            "brow_left": semantic.get("brow_left", 0.0),
            "brow_right": semantic.get("brow_right", 0.0),
            "eyelid_left": semantic.get("eyelid_left", 0.0),
            "eyelid_right": semantic.get("eyelid_right", 0.0),
            "speaking_energy": semantic.get("speaking_energy", 0.0),
            "neon_intensity": semantic.get("neon_intensity", 0.35),
        }
        targets.update(self._expression_physical_targets(expression))

        events = rhythm.get("event_channels") if isinstance(rhythm.get("event_channels"), dict) else {}
        blink = _LC.sml_clamp(events.get("blink", semantic.get("blink", 0.0)), 0.0, 1.0)
        sigh = _LC.sml_clamp(events.get("sigh", 0.0), 0.0, 1.0)
        yawn = _LC.sml_clamp(events.get("yawn", 0.0), 0.0, 1.0)
        speech_pressure = _LC.sml_clamp(rhythm.get("speech_pressure", semantic.get("speaking_energy", 0.0)), 0.0, 1.0)
        targets["jaw_open"] = _LC.sml_clamp(float(targets.get("jaw_open") or 0.0) + (speech_pressure * 0.55) + (yawn * 0.75), 0.0, 1.0)
        targets["blink_left"] = blink
        targets["blink_right"] = blink
        targets["breath"] = _LC.sml_clamp(rhythm.get("breath", 0.0) + (sigh * 0.75) + (yawn * 0.35), -2.0, 2.0)
        targets["idle_sway"] = _LC.sml_clamp(rhythm.get("idle_sway", 0.0), -1.0, 1.0)
        targets["head_micro_motion"] = _LC.sml_clamp(rhythm.get("head_micro_motion", 0.0), -1.0, 1.0)
        targets["mouth_activity"] = speech_pressure
        targets["neon_wave"] = _LC.sml_clamp(rhythm.get("neon_wave", 0.0), -1.0, 1.0)
        targets["neon_intensity"] = _LC.sml_clamp(float(targets.get("neon_intensity") or 0.35) + (_LC.sml_clamp(rhythm.get("urgency", 0.0), 0.0, 1.0) * 0.35), 0.0, 1.0)

        with self._live_motion_lock:
            dt = _LC.sml_clamp(now - float(self._last_live_parameter_time or now), 0.0, 0.25)
            previous = dict(self._last_live_parameters or {})
            smoothed: Dict[str, Any] = {}
            for key, target in targets.items():
                try:
                    rate = 14.0 if key in {"jaw_open", "blink_left", "blink_right", "mouth_activity"} else 6.0
                    smoothed[key] = _LC.sml_exponential_smoothing(previous.get(key, target), target, rate, dt)
                except Exception:
                    smoothed[key] = target
            self._last_live_parameters = dict(smoothed)
            self._last_live_parameter_time = now

        return {
            "ok": True,
            "schema": "SarahMemory.avatar.parameters.v1",
            "monotonic_time": now,
            "expression": expression,
            "parameters": smoothed,
            "rhythm_schema": rhythm.get("schema"),
            "avatar_state_revision": semantic.get("revision"),
            "execution_authority": False,
            "pixel_authority": False,
            "owner": "UnifiedAvatarController",
        }

    def build_visual_embodiment_packet(self, bridge_state: Dict[str, Any], *, now_monotonic: Optional[float] = None) -> Dict[str, Any]:
        """One process-local scheduler for visual gestures and existing physical targets.

        Bridge state supplies observed presentation flags only. No external action,
        model training, filesystem or physical-device authority is granted.
        """
        import random
        now = float(time.monotonic() if now_monotonic is None else now_monotonic)
        if self.avatar is None or not hasattr(self.avatar, "get_live_avatar_state"):
            return {"ok": False, "error": "avatar_state_unavailable", "execution_authority": False}
        semantic = self.avatar.get_live_avatar_state()
        # Ignore expired events without mutating the underlying state on a read.
        events = semantic.get("active_events")
        live_events = {}
        if isinstance(events, dict):
            for key, value in list(events.items())[:16]:
                if not isinstance(value, dict):
                    continue
                try:
                    elapsed = now - float(value.get("started_monotonic", now))
                    duration = float(value.get("duration_seconds", 0.))
                    if 0 <= elapsed <= min(30., duration):
                        live_events[key] = value
                except (TypeError, ValueError, OverflowError):
                    continue
        semantic["active_events"] = live_events
        for key in ("expression", "speaking", "listening", "thinking", "busy", "diagnostics", "current_action", "life_state", "life_enabled"):
            if key in bridge_state:
                semantic[key] = bridge_state[key]
        observation = bridge_state.get("visual_attention")
        attention = {"status": "inactive", "execution_authority": False}
        if isinstance(observation, dict) and observation.get("source") == "webcam_overlay":
            try:
                import math
                age = now - float(observation.get("observed_monotonic", -1000.0))
                x, y = float(observation.get("x", 0.0)), float(observation.get("y", 0.0))
                if 0 <= age <= 4.0 and math.isfinite(x) and math.isfinite(y):
                    attention["status"] = str(observation.get("status") or "unavailable")
                    context_now, _ = self.avatar.avatar_visual_gesture_options(semantic)
                    if observation.get("ok") is True and attention["status"] == "face_detected" and context_now not in {"paused", "rest"}:
                        semantic["gaze_x"] = max(-1.0, min(1.0, x))
                        semantic["gaze_y"] = max(-1.0, min(1.0, y))
                        attention.update(status="tracking", frame_id=observation.get("frame_id"))
                    elif attention["status"] == "face_detected":
                        attention["status"] = "resting"
            except (TypeError, ValueError, OverflowError):
                pass
        try:
            import SarahMemoryRhythmCognition as rhythm_module
            rhythm = rhythm_module.build_avatar_rhythm_state({"source": "UnifiedAvatarController"}, avatar_state=semantic, now_monotonic=now, visual_render_only=True)
        except Exception:
            rhythm = {}
        # Hardware warmth is a presentation cue, never a human emotion inference.
        # Consume only already-observed data from the loaded governor; do not scan.
        thermal = {"status": "unavailable", "execution_authority": False}
        try:
            import sys
            read_thermal = getattr(sys.modules.get("SarahMemorySelfAware"), "get_avatar_thermal_observation", None)
            if callable(read_thermal):
                thermal = read_thermal()
        except Exception:
            pass
        context, options = self.avatar.avatar_visual_gesture_options(semantic)
        packet = self.build_live_avatar_parameter_packet(semantic, rhythm, now_monotonic=now)
        if not packet.get("ok"):
            return packet
        thermal = dict(thermal) if isinstance(thermal, dict) else {"status": "unavailable"}
        thermal["visual_cue"] = "none"
        if thermal.get("status") in {"warm", "hot"} and context not in {"paused", "rest"}:
            thermal["visual_cue"] = "thermal_concern"
            params = packet.get("parameters", {})
            cue = 0.35 if thermal["status"] == "hot" else 0.16
            for key in ("brow_left", "brow_right"):
                params[key] = max(float(params.get(key, 0.0)), cue)
        packet["thermal"] = thermal
        # Static pose response is explicitly opted in by the local camera path.
        # Never override speaking, resting, paused, or active task gestures.
        mimic = {"status": "inactive", "execution_authority": False}
        mimic_name = None
        if isinstance(observation, dict) and observation.get("source") == "webcam_overlay":
            try:
                age = now - float(observation.get("observed_monotonic", -1000.0))
                observed = observation.get("mimic")
                if 0 <= age <= 4.0 and isinstance(observed, dict):
                    mimic["status"] = str(observed.get("status", "unavailable"))[:48]
                    mapping = {"one_hand_raised":"wave", "both_hands_raised":"celebrate", "arms_open":"open_palms"}
                    if observed.get("ok") is True and context in {"idle", "listening"}:
                        mimic_name = mapping.get(observed.get("posture"))
                        if mimic_name: mimic.update(status="responding", posture=observed["posture"])
            except (TypeError, ValueError, OverflowError):
                pass
        with self._live_motion_lock:
            previous = getattr(self, "_visual_gesture", {})
            last_mimic = getattr(self, "_visual_mimic_seen", None)
            if mimic_name != last_mimic:
                self._visual_mimic_seen = mimic_name
            else:
                mimic_name = None  # do not repeat an unchanged observed posture
            if mimic_name and now - getattr(self, "_visual_mimic_at", -1000.) >= 5.0:
                self._visual_mimic_at = now
                previous = {"context": context, "name": mimic_name, "start": now, "duration": 3.0,
                            "next": now+4.0, "id": int(previous.get("id",0))+1, "strength": .65}
                self._visual_gesture = previous
            changed = previous.get("context") != context or now < previous.get("start", now)
            due = now >= previous.get("next", 0.0)
            if changed or due:
                # One-shot state transitions never endlessly replay a greeting or success.
                if not changed and context in {"greeting", "positive", "uncertain"}:
                    name = "relaxed"
                else:
                    choices = [x for x in options if x != previous.get("name")] or list(options)
                    name = random.choice(choices)
                duration = random.uniform(2.8, 4.5) if context in {"speaking", "greeting"} else random.uniform(3.5, 5.5)
                previous = {"context": context, "name": name, "start": now, "duration": duration,
                            "next": now + duration + random.uniform(0.7, 2.0),
                            "id": int(previous.get("id", 0)) + 1, "strength": random.uniform(0.55, 0.85)}
                self._visual_gesture = previous
            plan = dict(previous)
            blink_at = getattr(self, "_visual_blink_at", 0.0)
            if now > blink_at + 0.24 or blink_at - now > 10.0:
                blink_at = now + random.uniform(2.5, 6.0)
                self._visual_blink_at = blink_at
        # Use an authored clip when the loaded rig offers the named motion;
        # otherwise the renderer uses the same procedural gesture on its idle base.
        clip_hint = {"wave": "Wave_One_Hand", "bow": "Formal_Bow", "shrug": "Shrug",
                     "celebrate": "Cheer_with_Both_Hands", "inspect": "Checkout_Gesture"}.get(plan["name"], "")
        packet["attention"] = attention
        packet["mimic"] = mimic
        packet["motion"] = {"schema": "SarahMemory.avatar.visual_motion.v1", "id": plan["id"],
                            "clip_hint": clip_hint,
                            "name": plan["name"], "context": context, "elapsed": max(0., now - plan["start"]),
                            "duration": plan["duration"], "blink_in": blink_at - now, "strength": 0.0 if context == "paused" else plan["strength"],
                            "joints": self.avatar.avatar_visual_gesture_targets(plan["name"]), "execution_authority": False}
        return packet

    def build_live_avatar_state_packet(self, *, now_monotonic: Optional[float] = None) -> Dict[str, Any]:
        """Collect persistent AvatarState + RhythmCognition and return physical parameters."""
        if self.avatar is None or not hasattr(self.avatar, "get_live_avatar_state"):
            return {"ok": False, "error": "persistent_avatar_state_unavailable", "execution_authority": False}
        semantic = self.avatar.get_live_avatar_state()
        try:
            import SarahMemoryRhythmCognition as _Rhythm  # type: ignore
            rhythm = _Rhythm.build_avatar_rhythm_state({"source": "UnifiedAvatarController"}, avatar_state=semantic, now_monotonic=now_monotonic)
        except Exception as exc:
            rhythm = {"ok": False, "error": str(exc), "execution_authority": False}
        packet = self.build_live_avatar_parameter_packet(semantic, rhythm, now_monotonic=now_monotonic)
        packet["avatar_state"] = semantic
        packet["rhythm"] = rhythm
        return packet

    def live_avatar_controller_self_test(self) -> Dict[str, Any]:
        sample_semantic = {"expression": "concerned", "gaze_x": 0.2, "speaking_energy": 0.3, "revision": 1}
        sample_rhythm = {"schema": "SarahMemory.avatar.rhythm.v1", "breath": 0.2, "idle_sway": 0.1, "head_micro_motion": 0.02, "neon_wave": 0.3, "speech_pressure": 0.3, "urgency": 0.1, "event_channels": {}}
        out = self.build_live_avatar_parameter_packet(sample_semantic, sample_rhythm, now_monotonic=100.0)
        params = out.get("parameters") if isinstance(out.get("parameters"), dict) else {}
        checks = [
            {"name": "parameter_packet", "passed": bool(out.get("ok"))},
            {"name": "no_execution_authority", "passed": out.get("execution_authority") is False},
            {"name": "no_pixel_authority", "passed": out.get("pixel_authority") is False},
            {"name": "physical_parameters_present", "passed": "breath" in params and "jaw_open" in params and "brow_left" in params},
        ]
        return {"ok": all(c["passed"] for c in checks), "checks": checks, "sample": out}

    def build_voice_avatar_session(self, text: str, voice: str = "sarahvoice", emotion: Optional[str] = None) -> Dict[str, Any]:
        """Build the platform-wide voice/avatar session packet without starting audio."""
        clean_text = str(text or "").strip()
        voice_identity = self._voice_identity_packet()
        requested_voice = str(voice or "sarahvoice").strip() or "sarahvoice"
        if requested_voice.lower() in {"default", "sarah", "sarahmemory", "sarahmemory voice"}:
            requested_voice = "sarahvoice"
        current_emotion = str(emotion or self.last_emotion or "neutral").strip().lower() or "neutral"
        duration_ms = self._estimate_speech_duration_ms(clean_text)
        session_id = "voice_" + hashlib.sha256(f"{time.time()}::{clean_text[:128]}::{random.random()}".encode("utf-8", "ignore")).hexdigest()[:16]
        text_hash = hashlib.sha256(clean_text.encode("utf-8", "ignore")).hexdigest() if clean_text else ""
        return {
            "schema": "SarahMemory.avatar.voice_session.v1",
            "session_id": session_id,
            "text_hash": text_hash,
            "text_preview": clean_text[:180],
            "voice": requested_voice,
            "voice_model_id": voice_identity.get("voice_model_id"),
            "voice_identity": voice_identity.get("voice_identity"),
            "voice_display_name": voice_identity.get("display_name"),
            "voice_engine": voice_identity.get("engine") or "sarahvoice",
            "male_default_boot_voice_allowed": False,
            "emotion": current_emotion,
            "speaking": bool(clean_text),
            "started_at": time.time(),
            "estimated_duration_ms": duration_ms,
            "audio_url": None,
            "audio_base64": None,
            "browser_fallback_allowed": True,
            "browser_fallback_required": False,
            "server_tts_started": False,
            "morph": {
                **self.build_morph_token("neutral", "speaking_soft", duration_ms=min(520, max(220, duration_ms // 8)), speech_phase="pre_speak"),
                "voice_style": "soft_low_feminine_ai",
                "mouth_curve": "soft_attack_release",
            },
            "ram_only": True,
            "store_generated_frames": False,
        }

    def start_avatar_speech_session(self, text: str, voice: str = "sarahvoice", emotion: Optional[str] = None, *, start_tts: bool = True) -> Dict[str, Any]:
        """Create a voice-avatar session, set avatar speaking, and optionally queue backend TTS."""
        session = self.build_voice_avatar_session(text=text, voice=voice, emotion=emotion)
        tts_status: Dict[str, Any] = {"ok": False, "accepted": False, "skipped": not start_tts}
        try:
            if self.avatar and hasattr(self.avatar, "set_avatar_expression"):
                self.avatar.set_avatar_expression(str(session.get("emotion") or "neutral"))
            if self.avatar and hasattr(self.avatar, "update_live_avatar_state"):
                self.avatar.update_live_avatar_state({"speaking": bool(session.get("speaking")), "speaking_energy": 0.35 if session.get("speaking") else 0.0, "mouth_shape": "speech" if session.get("speaking") else "neutral"})
            if self.avatar and hasattr(self.avatar, "simulate_lip_sync_async"):
                self.avatar.simulate_lip_sync_async(float(session.get("estimated_duration_ms") or 1200) / 1000.0)
        except Exception as exc:
            logger.debug(f"[AvatarVoice] avatar state prep skipped: {exc}")
        if start_tts and self.tts:
            try:
                if hasattr(self.tts, "speak_text_status"):
                    tts_status = self.tts.speak_text_status(text, blocking=False, emotion=session.get("emotion"), engine_pref=session.get("voice") or "sarahvoice")
                elif hasattr(self.tts, "speak_text"):
                    accepted = bool(self.tts.speak_text(text, blocking=False, emotion=session.get("emotion"), engine_pref=session.get("voice") or "sarahvoice"))
                    tts_status = {"ok": accepted, "accepted": accepted, "server_tts_started": accepted, "browser_fallback_required": not accepted}
            except Exception as exc:
                tts_status = {"ok": False, "accepted": False, "error": str(exc), "browser_fallback_required": True}
        session["tts_status"] = tts_status
        session["server_tts_started"] = bool(tts_status.get("server_tts_started") or tts_status.get("accepted") or tts_status.get("ok"))
        session["browser_fallback_required"] = bool(tts_status.get("browser_fallback_required") or not session["server_tts_started"])
        if tts_status.get("estimated_duration_ms"):
            session["estimated_duration_ms"] = int(tts_status.get("estimated_duration_ms") or session["estimated_duration_ms"])
        with self._speech_lock:
            self._active_speech_session = dict(session)
        self.last_emotion = str(session.get("emotion") or self.last_emotion or "neutral")
        return {"ok": True, "success": True, "avatar_session": session, "tts_status": tts_status}

    def finish_avatar_speech_session(self, session_id: str = "", reason: str = "ended") -> Dict[str, Any]:
        with self._speech_lock:
            active = dict(self._active_speech_session or {})
            if session_id and active.get("session_id") and str(active.get("session_id")) != str(session_id):
                return {"ok": False, "finished": False, "reason": "session_id_mismatch", "active": active}
            active["speaking"] = False
            active["finished_at"] = time.time()
            active["finish_reason"] = str(reason or "ended")
            self._active_speech_session = active
        try:
            if self.avatar and hasattr(self.avatar, "set_avatar_expression"):
                self.avatar.set_avatar_expression("ready")
            if self.avatar and hasattr(self.avatar, "update_live_avatar_state"):
                self.avatar.update_live_avatar_state({"speaking": False, "speaking_energy": 0.0, "mouth_shape": "neutral", "jaw_open": 0.0})
        except Exception:
            pass
        return {"ok": True, "finished": True, "avatar_session": active}

    def get_avatar_speech_status(self) -> Dict[str, Any]:
        with self._speech_lock:
            active = dict(self._active_speech_session or {})
        if active and active.get("speaking"):
            elapsed_ms = int(max(0.0, time.time() - float(active.get("started_at") or time.time())) * 1000)
            active["elapsed_ms"] = elapsed_ms
            active["expired"] = elapsed_ms > int(active.get("estimated_duration_ms") or 0) + 2500
        return {"ok": True, "active": active, "source": "UnifiedAvatarController"}


    # -------------------------------------------------------------------------
    # SARAH_REM_BACKBONE_V2 - REM Sleep / Idle Evolution Orchestration
    # -------------------------------------------------------------------------
    def mark_user_activity(self, source: str = "user") -> None:
        """Mark activity so REM Sleep pauses and waits before using idle cycles."""
        now = time.time()
        with self._rem_lock:
            self._rem_last_user_activity = now
            self._rem_state["last_activity_at"] = now
            self._rem_state["reason"] = f"activity:{source}"
            self._rem_state["updated_at"] = datetime.now().isoformat()
        try:
            if self.avatar and hasattr(self.avatar, "set_avatar_rem_state"):
                self.avatar.set_avatar_rem_state("awake", "ready", f"activity:{source}")
        except Exception:
            pass
        self.stop_rem_sleep(reason=f"activity:{source}")

    def _rem_idle_threshold_seconds(self) -> int:
        try:
            return int(os.getenv("SARAH_REM_IDLE_SECONDS", str(getattr(globals_module, "SARAH_REM_IDLE_SECONDS", 600))) or 600)
        except Exception:
            return 600

    def _rem_cycle_limit(self) -> int:
        try:
            return max(1, int(os.getenv("SARAH_REM_MAX_CYCLES", str(getattr(globals_module, "SARAH_REM_MAX_CYCLES", 3))) or 3))
        except Exception:
            return 3

    def _rem_sleep_interval_seconds(self) -> float:
        try:
            return max(5.0, float(os.getenv("SARAH_REM_CYCLE_INTERVAL_SECONDS", str(getattr(globals_module, "SARAH_REM_CYCLE_INTERVAL_SECONDS", 60))) or 60.0))
        except Exception:
            return 60.0

    def _rem_lane_timeout_seconds(self) -> float:
        try:
            return max(2.0, float(os.getenv("SARAH_REM_LANE_TIMEOUT_SECONDS", str(getattr(globals_module, "SARAH_REM_LANE_TIMEOUT_SECONDS", 30))) or 30.0))
        except Exception:
            return 30.0

    def _neoskymatrix_enabled(self) -> bool:
        """Owner kill-switch. SarahMemoryGlobals.py is read-only and never patched."""
        try:
            return bool(getattr(globals_module, "NEOSKYMATRIX", False))
        except Exception:
            return False

    def rem_idle_ready(self, force: bool = False) -> Tuple[bool, Dict[str, Any]]:
        """Return whether REM may begin under idle/resource/governance conditions."""
        now = time.time()
        idle_seconds = max(0.0, now - float(self._rem_last_user_activity or now))
        neosky_enabled = self._neoskymatrix_enabled()
        checks: Dict[str, Any] = {
            "enabled": True,
            "neosky_enabled": neosky_enabled,
            "self_evolution_allowed": neosky_enabled,
            "observation_only": not neosky_enabled,
            "idle_seconds": idle_seconds,
            "idle_threshold_seconds": self._rem_idle_threshold_seconds(),
            "thread_running": bool(self._rem_thread and self._rem_thread.is_alive()),
            "host_process_awake": True,
            "globals_file_immutable": True,
            "forced": bool(force),
        }
        if checks["thread_running"]:
            checks["blocked_reason"] = "REM thread already running."
            return False, checks
        if not force and idle_seconds < checks["idle_threshold_seconds"]:
            checks["blocked_reason"] = "Idle threshold not reached."
            return False, checks
        return True, checks

    def start_rem_sleep(self, reason: str = "idle", force: bool = False) -> Dict[str, Any]:
        """Start governed REM Sleep asynchronously when idle gates pass."""
        reason_text = str(reason or "idle")
        force = bool(force or "force" in reason_text.lower() or "manual" in reason_text.lower())
        ready, checks = self.rem_idle_ready(force=force)
        if not ready:
            with self._rem_lock:
                self._rem_state["phase"] = "blocked"
                self._rem_state["reason"] = checks.get("blocked_reason", "not_ready")
                self._rem_state["updated_at"] = datetime.now().isoformat()
            return {"ok": False, "started": False, "checks": checks, "state": self.get_rem_status()}

        try:
            from SarahMemoryCognitiveCompass import cognitive_workload_claim, cognitive_workload_release
            token = cognitive_workload_claim("rem")
        except Exception:
            token = None
        if token is None:
            return {"ok": False, "started": False, "checks": {**checks, "blocked_reason": "cognitive_workload_busy"}, "state": self.get_rem_status()}
        self._cognitive_rem_token = token
        try:
            return self._start_rem_with_workload(reason_text, checks)
        except Exception:
            thread = getattr(self, "_rem_thread", None)
            if thread is not None and thread.is_alive():
                self._rem_stop_event.set()  # running worker retains lease until its finally
            else:
                cognitive_workload_release(token)
                self._cognitive_rem_token = None
                with self._rem_lock:
                    self._rem_state.update(running=False, phase="rem_error", reason="start_failed")
            return {"ok": False, "started": False, "checks": checks, "state": self.get_rem_status()}

    def _start_rem_with_workload(self, reason_text, checks):
        with self._rem_lock:
            self._rem_stop_event.clear()
            cycle_id = "rem-" + hashlib.sha256(f"{time.time()}::{random.random()}".encode()).hexdigest()[:12]
            neosky_enabled = self._neoskymatrix_enabled()
            self._rem_state.update({
                "enabled": True,
                "running": True,
                "phase": "rem_starting",
                "cycle_id": cycle_id,
                "started_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "reason": reason_text,
                "neosky_enabled": neosky_enabled,
                "self_evolution_allowed": neosky_enabled,
                "observation_only": not neosky_enabled,
                "manual_force_allowed": True,
            })
        self._set_rem_avatar_state("rem_starting", "sleepy", reason_text)
        self._rem_thread = threading.Thread(target=self._run_rem_loop, name="SarahMemory-REM-Sleep", daemon=True)
        self._rem_thread.start()
        return {"ok": True, "started": True, "checks": checks, "state": self.get_rem_status()}

    def stop_rem_sleep(self, reason: str = "manual") -> Dict[str, Any]:
        """Request REM Sleep pause/stop without killing the host runtime."""
        self._rem_stop_event.set()
        with self._rem_lock:
            if self._rem_state.get("running"):
                self._rem_state["phase"] = "stopping"
            self._rem_state["reason"] = str(reason or "manual")
            self._rem_state["updated_at"] = datetime.now().isoformat()
        self._set_rem_avatar_state("awake", "ready", str(reason or "manual"))
        return {"ok": True, "stopping": True, "state": self.get_rem_status()}

    def _set_rem_avatar_state(self, phase: str, expression: str = "sleepy", reason: str = "") -> None:
        try:
            if self.avatar and hasattr(self.avatar, "set_avatar_rem_state"):
                self.avatar.set_avatar_rem_state(phase, expression, reason)
            elif self.avatar and hasattr(self.avatar, "set_avatar_state"):
                self.avatar.set_avatar_state(phase)
        except Exception as e:
            logger.debug(f"[REM] avatar state sync skipped: {e}")

    def _build_rem_snapshot(self) -> Dict[str, Any]:
        """Build machine/runtime/self snapshot before dreaming."""
        base_dir = Path(_sm_avatar_base_dir())
        data_dir = Path(getattr(globals_module, "DATA_DIR", base_dir / "data"))
        snapshot: Dict[str, Any] = {
            "ts": datetime.now().isoformat(),
            "cycle_id": self._rem_state.get("cycle_id"),
            "identity": {
                "project_version": str(getattr(globals_module, "PROJECT_VERSION", "9.0.0")),
                "base_dir": str(base_dir),
                "data_dir": str(data_dir),
            },
            "policy": {
                "NEOSKYMATRIX": self._neoskymatrix_enabled(),
                "SAFE_MODE": bool(getattr(globals_module, "SAFE_MODE", False)),
                "LOCAL_ONLY_MODE": bool(getattr(globals_module, "LOCAL_ONLY_MODE", False)),
                "DEVELOPERSMODE": bool(getattr(globals_module, "DEVELOPERSMODE", False)),
                "REM_ENABLED": True,
                "REM_OBSERVATION_ONLY": not self._neoskymatrix_enabled(),
                "SELF_EVOLUTION_ALLOWED": self._neoskymatrix_enabled(),
                "protected_files": ["SarahMemoryGlobals.py", "SarahMemoryARILE.py"],
                "globals_file_immutable": True,
            },
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
            },
            "budgets": {
                "max_cycles": self._rem_cycle_limit(),
                "cycle_interval_seconds": self._rem_sleep_interval_seconds(),
                "lane_timeout_seconds": self._rem_lane_timeout_seconds(),
                "no_attachment_opening": True,
                "no_private_uploads": True,
                "no_globals_patch": True,
            },
            "modules": {
                "avatar": bool(self.avatar),
                "tts": bool(self.tts),
                "cognitive_thinker": bool(cognitive_thinker_module),
                "cognitive_services": bool(cognitive_services_module),
                "assurance_gate": bool(assurance_gate_module),
                "selfaware": bool(selfaware_module),
                "synapes": bool(synapes_module),
                "dl": bool(dl_module),
                "research": bool(research_module),
                "evolution": bool(evolution_module),
                "api": bool(api_module),
                "diagnostics": bool(diagnostics_module),
                "email": bool(email_module),
                "filesystem": bool(filesystem_module),
            },
        }
        try:
            usage = shutil.disk_usage(str(base_dir))
            snapshot["hardware"]["disk"] = {"total": int(usage.total), "used": int(usage.used), "free": int(usage.free)}
        except Exception:
            pass
        return snapshot

    def _run_rem_loop(self) -> None:
        report: Dict[str, Any] = {"cycle_id": self._rem_state.get("cycle_id"), "started_at": datetime.now().isoformat(), "cycles": []}
        try:
            from SarahMemoryCognitiveCompass import cognitive_workload_checkpoint
            for idx in range(self._rem_cycle_limit()):
                if self._rem_stop_event.is_set():
                    break
                if not cognitive_workload_checkpoint(getattr(self,"_cognitive_rem_token",None)):
                    report["deferred_reason"] = "foreground_priority"
                    break
                self._set_rem_avatar_state("rem_dreaming", "sleepy", "dream_cycle")
                with self._rem_lock:
                    self._rem_state["phase"] = "rem_dreaming"
                    self._rem_state["updated_at"] = datetime.now().isoformat()
                cycle_report = self._run_single_rem_cycle(idx + 1)
                report["cycles"].append(cycle_report)
                if cycle_report.get("deferred_reason"):
                    report["deferred_reason"] = cycle_report["deferred_reason"]
                    break
                with self._rem_lock:
                    self._rem_state["cycles_completed"] = int(self._rem_state.get("cycles_completed") or 0) + 1
                    self._rem_state["last_report"] = cycle_report
                    self._rem_state["updated_at"] = datetime.now().isoformat()
                if self._rem_stop_event.wait(self._rem_sleep_interval_seconds()):
                    break
        except Exception as e:
            logger.error(f"[REM] loop failed: {e}", exc_info=True)
            report["error"] = str(e)
            self._set_rem_avatar_state("rem_error", "concerned", str(e))
        finally:
            report["finished_at"] = datetime.now().isoformat()
            with self._rem_lock:
                self._rem_state["running"] = False
                self._rem_state["phase"] = "rem_error" if report.get("error") else "blocked" if report.get("deferred_reason") else "rem_complete"
                if report.get("deferred_reason"):
                    self._rem_state["reason"] = report["deferred_reason"]
                self._rem_state["updated_at"] = datetime.now().isoformat()
                reports = list(self._rem_state.get("reports") or [])
                reports.append(report)
                self._rem_state["reports"] = reports[-50:]
                self._rem_state["last_report"] = report
            try:
                self._set_rem_avatar_state("rem_complete", "ready", report.get("deferred_reason", "cycle_complete"))
            finally:
                token = getattr(self, "_cognitive_rem_token", None)
                self._cognitive_rem_token = None
                if token:
                    from SarahMemoryCognitiveCompass import cognitive_workload_release
                    cognitive_workload_release(token)

    def _run_lane_with_timeout(self, lane_name: str, fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute only fixed REM support owners in a cancellable child process.
        No arbitrary program, shell, provider command or user-generated source.
        Process isolation bounds wall-clock work; it is not an OS security sandbox.
        """
        import sys, math, textwrap
        from SarahMemoryCognitiveCompass import cognitive_workload_checkpoint
        allowed = {
            "diagnostics":("SarahMemoryDiagnostics","rem_diagnostics_snapshot"),
            "api":("SarahMemoryAPI","rem_api_capability_snapshot"),
            "deep_learning":("SarahMemoryDL","rem_deep_learning_consolidation_tick"),
            "research":("SarahMemoryResearch","rem_research_dream_tick"),
            "email":("SarahMemoryEmail","rem_email_intelligence_tick"),
            "filesystem":("SarahMemoryFilesystem","rem_filesystem_study_tick"),
        }
        denied={"ok":False,"executed":False,"lane":str(lane_name),"execution_authority":False}
        owner=allowed.get(lane_name)
        if not owner or (getattr(fn,"__module__",None),getattr(fn,"__name__",None))!=owner:
            return dict(denied,reason="rem_owner_mismatch")
        snapshot=kwargs.get("snapshot") if isinstance(kwargs.get("snapshot"),dict) else {}
        policy=snapshot.get("policy") or {}
        # The parent is authoritative for live revocation and workload ownership.
        token=getattr(self,"_cognitive_rem_token",None)
        def permitted():
            return (not self._rem_stop_event.is_set() and cognitive_workload_checkpoint(token)
                    and not bool(getattr(globals_module,"SAFE_MODE",False)))
        if not permitted():return dict(denied,reason="rem_policy_or_foreground_hold")
        online=(self._neoskymatrix_enabled() and not bool(getattr(globals_module,"LOCAL_ONLY_MODE",False))
                and bool(getattr(globals_module,"COGNITIVE_ONLINE_ENABLED",False))
                and os.getenv("SARAH_FORCE_OFFLINE","").strip().lower() not in ("1","true","yes","on"))
        # Email is a separate external read: require configured policy plus TLS.
        # The child never releases mail headers, credentials or attachments.
        if lane_name=="email" and not online:
            return dict(denied,reason="email_online_policy_required",skipped=True)
        if lane_name=="deep_learning":
            try:
                if (fn.__globals__["get_dlengine_runtime_state"]() or {}).get("mode")=="paused":
                    return dict(denied,reason="operator_dl_pause",skipped=True)
            except Exception:return dict(denied,reason="dl_runtime_state_unavailable")
        try:
            timeout=float(self._rem_lane_timeout_seconds())
            if not math.isfinite(timeout):timeout=30.0
            timeout=max(2.0,min(60.0,timeout))
        except Exception:timeout=30.0
        core=Path(__file__).resolve().parent
        source=core/(owner[0]+".py")
        if source.is_symlink() or not source.is_file():
            return dict(denied,reason="rem_owner_source_unavailable")
        # Fixed module and fixed argument mapping are checked again inside the worker.
        # Only boolean current-policy witness is serialized, never the complete
        # private snapshot (paths, hardware, messages, identities or user files).
        packet={"lane":lane_name,"policy":{"NEOSKYMATRIX":self._neoskymatrix_enabled(),
                 "SAFE_MODE":False,"LOCAL_ONLY_MODE":not online}}
        worker=r"""
    import importlib, importlib.util, json, sys, os, contextlib
    from pathlib import Path
    ROOT=Path(sys.argv[1]).resolve()
    request=json.loads(sys.stdin.read(4097))
    lane=request["lane"]
    owners={"diagnostics":("SarahMemoryDiagnostics","rem_diagnostics_snapshot"),
            "api":("SarahMemoryAPI","rem_api_capability_snapshot"),
            "deep_learning":("SarahMemoryDL","rem_deep_learning_consolidation_tick"),
            "research":("SarahMemoryResearch","rem_research_dream_tick"),
            "email":("SarahMemoryEmail","rem_email_intelligence_tick"),
            "filesystem":("SarahMemoryFilesystem","rem_filesystem_study_tick")}
    result={"ok":False,"reason":"worker_failed"}
    try:
        sys.path.insert(0,str(ROOT))
        with open(os.devnull,"w") as null, contextlib.redirect_stdout(null),contextlib.redirect_stderr(null):
            module_name,method=owners[lane]
            spec=importlib.util.find_spec(module_name)
            if not spec or not spec.origin or Path(spec.origin).resolve()!=ROOT/(module_name+".py"):raise ValueError("owner_origin")
            module=importlib.import_module(module_name)
            if Path(module.__file__).resolve()!=ROOT/(module_name+".py"):raise ValueError("owner_origin")
            fn=getattr(module,method)
            snapshot={"policy":request["policy"]}
            if lane=="diagnostics":raw=fn(snapshot=snapshot)
            elif lane=="api":raw=fn(snapshot=snapshot,include_test_call=False)
            elif lane=="deep_learning":raw=fn(snapshot=snapshot,max_items=25)
            elif lane=="research":raw=fn(snapshot=snapshot,max_queries=2)
            elif lane=="filesystem":raw=fn(max_files=150)
            elif lane=="email":
                if not getattr(module,"IMAP_SSL",False):raise ValueError("tls_required")
                raw=fn(limit=5)
            if not isinstance(raw,dict):raise ValueError("invalid_worker_result")
            fields={
                "diagnostics":("ok","lane","duration_ms","heavy_checks","network_probe","db_health","driver_registry_health","response_memory_schema"),
                "api":("ok","lane","duration_ms","selected_provider","selected_model","metadata_only"),
                "deep_learning":("ok","lane","duration_ms","summary","runtime_mode","measurement","training_started","writes","downloads","raw_tensor_edit"),
                "research":("ok","lane","duration_ms","summary","queries_run","results","web_allowed","status","writes","training_started"),
                "email":("ok","lane","duration_ms","status","processed","attachments_opened","attachments_staged","auto_replies_sent","links_opened"),
                "filesystem":("ok","lane","duration_ms","summary","counts","bounded","content_read","writes","uploads","executions")}
            result={k:raw[k] for k in fields[lane] if k in raw}
            # Diagnostics may include operational paths or raw exceptions; only
            # report presence/status, not nested sensitive details.
            if lane=="diagnostics":
                for k in ("db_health","driver_registry_health","response_memory_schema"):
                    v=result.get(k)
                    if isinstance(v,dict):result[k]={x:v[x] for x in ("ok","status","available","count","healthy","total") if isinstance(v.get(x),(bool,int)) or (x=="status" and v.get(x) in ("ok","healthy","degraded","error","unavailable"))}
            if lane=="research":
                # Fixed public queries only; output is unverified and size bounded.
                result["results"]=[{k:r[k] for k in ("query","source","summary","claim_state","verified") if k in r} for r in result.get("results",[])[:3] if isinstance(r,dict)]
    except Exception as exc:
        result={"ok":False,"reason":type(exc).__name__}
    result.update(execution_authority=False)
    encoded=json.dumps(result,allow_nan=False,ensure_ascii=True)
    print(encoded if len(encoded)<=32768 else '{"ok":false,"reason":"worker_output_budget","execution_authority":false}')
    """
        env=dict(os.environ)
        env.update({"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
        if lane_name not in ("research","email") or not online:
            env["SARAH_FORCE_OFFLINE"]="1"
        tick=time.monotonic()
        proc=None
        try:
            proc=subprocess.Popen([sys.executable,"-I","-B","-c",textwrap.dedent(worker),str(core)],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding="utf-8",
                                  env=env,cwd=str(core))
            payload=json.dumps(packet,allow_nan=False)
            while True:
                remaining=timeout-(time.monotonic()-tick)
                if remaining<=0 or not permitted() or (online and (not self._neoskymatrix_enabled() or bool(getattr(globals_module,"LOCAL_ONLY_MODE",False)) or not bool(getattr(globals_module,"COGNITIVE_ONLINE_ENABLED",False)))):
                    proc.kill();proc.communicate()
                    return dict(denied,executed=True,reason="worker_timeout" if remaining<=0 else "worker_policy_revoked",
                                duration_ms=round((time.monotonic()-tick)*1000,1))
                try:
                    output,_=proc.communicate(input=payload,timeout=min(.1,remaining))
                    break
                except subprocess.TimeoutExpired:payload=None
            if proc.returncode!=0 or len(output)>32768:
                return dict(denied,executed=True,reason="worker_output_invalid")
            result=json.loads(output)
            if not isinstance(result,dict) or result.get("execution_authority") is not False or not permitted():
                return dict(denied,executed=True,reason="worker_release_denied")
            return dict(result,lane=lane_name,executed=True,execution_authority=False,
                        duration_ms=round((time.monotonic()-tick)*1000,1))
        except Exception as exc:
            return dict(denied,reason=type(exc).__name__)
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill();proc.communicate()

    def _run_rem_subprocess_lanes(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Run bounded REM support lanes: diagnostics, API metadata, DL, research, email, filesystem."""
        lanes: Dict[str, Any] = {}
        lane_specs = [
            ("diagnostics", diagnostics_module, "rem_diagnostics_snapshot", {"snapshot": snapshot}),
            ("api", api_module, "rem_api_capability_snapshot", {"snapshot": snapshot, "include_test_call": False}),
            ("deep_learning", dl_module, "rem_deep_learning_consolidation_tick", {"snapshot": snapshot, "max_items": 25}),
            ("research", research_module, "rem_research_dream_tick", {"snapshot": snapshot, "max_queries": 2}),
            ("email", email_module, "rem_email_intelligence_tick", {"limit": 5}),
            ("filesystem", filesystem_module, "rem_filesystem_study_tick", {"max_files": 150}),
        ]
        for lane_name, module, fn_name, kwargs in lane_specs:
            if self._rem_stop_event.is_set():
                lanes[lane_name] = {"ok": False, "skipped": True, "reason": "rem_stop_requested"}
                continue
            try:
                if module is None or not hasattr(module, fn_name):
                    lanes[lane_name] = {"ok": False, "skipped": True, "degraded": True, "reason": f"{fn_name} unavailable"}
                    continue
                self._set_rem_avatar_state(f"rem_{lane_name}", "pondering", f"lane:{lane_name}")
                lanes[lane_name] = self._run_lane_with_timeout(lane_name, getattr(module, fn_name), kwargs)
            except Exception as e:
                lanes[lane_name] = {"ok": False, "error": str(e), "lane": lane_name}
        return lanes

    def _run_single_rem_cycle(self, cycle_number: int) -> Dict[str, Any]:
        snapshot = self._build_rem_snapshot()
        out: Dict[str, Any] = {"cycle_number": cycle_number, "snapshot": snapshot, "subprocesses": {}, "dreams": [], "results": []}
        out["subprocesses"] = self._run_rem_subprocess_lanes(snapshot)
        snapshot["cognitive_measurements"] = {
            "retrieval": (out["subprocesses"].get("deep_learning") or {}).get("measurement"),
            "research": {"queries_run":(out["subprocesses"].get("research") or {}).get("queries_run",0)},
        }
        # One bounded read-only observation batch per REM session. Never enable
        # the general worker lane or reuse an old batch as fresh measurements.
        if (cycle_number == 1 and not self._rem_stop_event.is_set()
                and self._neoskymatrix_enabled() and not bool(getattr(globals_module, "SAFE_MODE", False))):
            snapshot["rsi_organ_regression_requested"] = True
            started = time.monotonic()
            try:
                from SarahMemoryLedger import read_rem_chat_observations
                batch = read_rem_chat_observations(limit=24)
                samples = batch.get("samples") or []
                digest = hashlib.sha256(json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                if batch.get("ok") is True and len(samples) >= 3 and digest != self._rem_state.get("rsi_last_batch"):
                    snapshot["rsi_observations"] = batch
                    snapshot["rsi_batch_digest"] = digest
                    reason = f"Read {len(samples)} recent proof-checked receipt observations; no raw chat content or external calls."
                else:
                    reason = "No new eligible observation batch." if batch.get("ok") else str(batch.get("reason") or "ledger_unavailable")
                out["subprocesses"]["rsi_measurement"] = {"ok": batch.get("ok") is True, "summary": reason,
                    "reason": reason, "duration_ms": round((time.monotonic()-started)*1000, 1),
                    "sample_count": len(samples), "invalid_proofs": batch.get("invalid_proofs", 0), "execution_authority": False}
            except Exception:
                out["subprocesses"]["rsi_measurement"] = {"ok": False, "reason": "bounded_ledger_reader_unavailable", "execution_authority": False}
        from SarahMemoryCognitiveCompass import cognitive_workload_checkpoint
        if not cognitive_workload_checkpoint(getattr(self,"_cognitive_rem_token",None)):
            out["deferred_reason"] = "foreground_priority"
            return out
        dreams: List[Dict[str, Any]] = []
        try:
            if cognitive_thinker_module and hasattr(cognitive_thinker_module, "generate_rem_dreams"):
                dreams = cognitive_thinker_module.generate_rem_dreams(snapshot=snapshot, max_dreams=5)
        except Exception as e:
            logger.debug(f"[REM] CognitiveThinker dream generation failed: {e}")
        if not dreams:
            dreams = [{
                "dream_id": f"fallback-{cycle_number}",
                "title": "Map self-code relationships",
                "category": "self_study",
                "risk_tier": "low",
                "target_files": [],
                "proposed_action": {"type": "metadata_only", "description": "Study code map without modifying files."},
                "requires_user": False,
            }]
        out["dreams"] = dreams
        for dream in dreams:
            if self._rem_stop_event.is_set():
                break
            if not cognitive_workload_checkpoint(getattr(self,"_cognitive_rem_token",None)):
                out["deferred_reason"] = "foreground_priority"
                break
            result = self._evaluate_rem_dream(dream, snapshot)
            out["results"].append(result)
            with self._rem_lock:
                decision = str(result.get("promotion", {}).get("decision") or result.get("decision", "")).lower()
                if "auto" in decision:
                    self._rem_state["auto_applied"] = int(self._rem_state.get("auto_applied") or 0) + 1
                elif "stage" in decision or "review" in decision:
                    self._rem_state["staged"] = int(self._rem_state.get("staged") or 0) + 1
                elif "reject" in decision or "deny" in decision or "fail" in decision:
                    self._rem_state["rejected"] = int(self._rem_state.get("rejected") or 0) + 1
        for result in out["results"]:
            if (result.get("dream", {}).get("proposed_action") or {}).get("operation") != "rsi_organ_regression":
                continue
            trial = result.get("sandbox") or {}
            measured = trial.get("test_results") or {}
            counts = measured.get("metrics") or {}
            out["subprocesses"]["rsi_organ_regression"] = {
                "ok": measured.get("all_checks_passed") is True,
                "summary": trial.get("summary") or result.get("reason") or trial.get("reason") or "Organ regression not completed.",
                "reason": trial.get("reason") or result.get("reason") or "synthetic_organ_regression",
                "measurement_completed": trial.get("passed") is True,
                "review_staged": (result.get("promotion") or {}).get("artifact_persisted") is True,
                "metrics": counts, "duration_ms": trial.get("duration_ms"), "execution_authority": False,
            }
            break
        # Deduplicate only completed review batches in this process; a denied or
        # interrupted review can be retried after its prerequisites are repaired.
        rsi_results = [r for r in out["results"] if (r.get("dream", {}).get("proposed_action") or {}).get("operation") in ("rsi_parallel_replay", "rsi_provider_review")]
        if (snapshot.get("rsi_batch_digest") and rsi_results and not self._rem_stop_event.is_set()
                and not out.get("deferred_reason")
                and all(r.get("decision") == "STAGE_FOR_REVIEW" for r in rsi_results)):
            with self._rem_lock:
                self._rem_state["rsi_last_batch"] = snapshot["rsi_batch_digest"]
        return out

    def _evaluate_rem_dream(self, dream: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
        result: Dict[str, Any] = {"dream": dream, "decision": "UNREVIEWED"}
        target_files = [os.path.basename(str(x)) for x in (dream.get("target_files") or [])]
        if set(target_files) & {"SarahMemoryGlobals.py", "SarahMemoryARILE.py", "SarahMemoryAPI.py"}:
            result.update({"decision": "DENY", "reason": "SarahMemoryGlobals.py and SarahMemoryARILE.py are immutable through REM and cannot be patched/staged."})
            return result
        try:
            if cognitive_services_module and hasattr(cognitive_services_module, "govern_rem_candidate"):
                result["governance"] = cognitive_services_module.govern_rem_candidate(dream, snapshot=snapshot)
            else:
                result["governance"] = {"decision": "DENY", "allow": False, "reason": "CognitiveServices unavailable"}
        except Exception as e:
            result["governance"] = {"decision": "DENY", "allow": False, "error": str(e)}
        if not isinstance(result["governance"], dict) or result["governance"].get("allow") is not True:
            result["decision"] = "DENY"
            return result
        try:
            if synapes_module and hasattr(synapes_module, "run_rem_sandbox_trial"):
                self._set_rem_avatar_state("rem_sandbox", "pondering", "sandbox_trial")
                result["sandbox"] = synapes_module.run_rem_sandbox_trial(dream, snapshot=snapshot)
            else:
                result["sandbox"] = {"passed": False, "sandboxed": False, "notes": ["Synapes unavailable; no trial performed."]}
        except Exception as e:
            result["sandbox"] = {"passed": False, "error": str(e)}
        try:
            if assurance_gate_module and hasattr(assurance_gate_module, "evaluate_rem_candidate_assurance"):
                result["assurance"] = assurance_gate_module.evaluate_rem_candidate_assurance(
                    dream,
                    snapshot=snapshot,
                    sandbox=result.get("sandbox"),
                    governance=result.get("governance"),
                )
            else:
                result["assurance"] = {"decision": "DENY", "allow": False, "reason": "AssuranceGate unavailable"}
        except Exception as e:
            result["assurance"] = {"decision": "DENY", "allow": False, "error": str(e)}
        if (not isinstance(result["sandbox"], dict) or result["sandbox"].get("passed") is not True
                or result["sandbox"].get("sandboxed") is not True
                or not isinstance(result["assurance"], dict) or result["assurance"].get("allow") is not True):
            result["decision"] = "DENY"
            return result
        if (dream.get("proposed_action") or {}).get("operation") in ("rsi_parallel_replay", "rsi_provider_review", "rsi_organ_regression", "rsi_retrieval_replay") and (
                self._rem_stop_event.is_set() or not self._neoskymatrix_enabled() or bool(getattr(globals_module, "SAFE_MODE", False))):
            result["decision"] = "DENY"
            result["reason"] = "rsi_policy_revoked_or_rem_stopped"
            return result
        if not self._neoskymatrix_enabled():
            result["promotion"] = {
                "decision": "STAGE_FOR_REVIEW_OBSERVATION_ONLY",
                "reason": "NEOSKYMATRIX is locked; REM may study and consolidate telemetry, but self-evolution auto-promotion is disabled.",
                "self_evolution_allowed": False,
                "writes": False,
            }
            result["decision"] = result["promotion"]["decision"]
            return result

        try:
            if evolution_module and hasattr(evolution_module, "rem_promote_or_stage"):
                self._set_rem_avatar_state("rem_review", "serious_focus", "promotion_review")
                result["promotion"] = evolution_module.rem_promote_or_stage(
                    dream,
                    snapshot=snapshot,
                    sandbox=result.get("sandbox"),
                    governance=result.get("governance"),
                    assurance=result.get("assurance"),
                )
            else:
                result["promotion"] = {"decision": "DENY", "reason": "Evolution module unavailable; no promotion authority", "writes": False}
        except Exception as e:
            result["promotion"] = {"decision": "REJECT", "error": str(e)}
        promotion = result.get("promotion")
        result["decision"] = str(promotion.get("decision") or "DENY") if isinstance(promotion, dict) else "DENY"
        return result

    def _build_compact_rem_summary(self, reports: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _is_cycle_like(obj: Any) -> bool:
            return isinstance(obj, dict) and (
                bool(obj.get("dreams"))
                or bool(obj.get("results"))
                or bool(obj.get("subprocesses"))
                or "cycle_number" in obj
            )

        cycles: List[Dict[str, Any]] = []
        for rep in reports or []:
            if not isinstance(rep, dict):
                continue
            if isinstance(rep.get("cycles"), list):
                cycles.extend([c for c in rep.get("cycles") or [] if isinstance(c, dict)])
            elif _is_cycle_like(rep):
                cycles.append(rep)

        dreams = sum(len(c.get("dreams") or []) for c in cycles)
        results = [r for c in cycles for r in (c.get("results") or []) if isinstance(r, dict)]

        auto_applied = 0
        staged = 0
        rejected = 0
        for r in results:
            decision = str((r.get("promotion") or {}).get("decision") or r.get("decision") or "").lower()
            if "auto" in decision or "applied" in decision:
                auto_applied += 1
            elif "stage" in decision or "review" in decision or "defer" in decision:
                staged += 1
            elif "reject" in decision or "deny" in decision or "fail" in decision:
                rejected += 1

        sandbox_passed = sum(1 for r in results if bool((r.get("sandbox") or {}).get("passed")))
        sandbox_failed = sum(1 for r in results if (r.get("sandbox") or {}).get("passed") is False)
        lane_entries: List[Tuple[str, Dict[str, Any]]] = []
        for c in cycles:
            subprocesses = c.get("subprocesses") or {}
            if isinstance(subprocesses, dict):
                for name, lane in subprocesses.items():
                    if isinstance(lane, dict):
                        lane_entries.append((str(name), lane))
        lanes_ok = sum(1 for _name, lane in lane_entries if bool(lane.get("ok")) and not lane.get("degraded") and not lane.get("skipped"))
        lanes_degraded = sum(1 for _name, lane in lane_entries if bool(lane.get("degraded")) or bool(lane.get("skipped")) or str(lane.get("status", "")).lower() in {"degraded", "disabled"})
        lanes_failed = sum(1 for _name, lane in lane_entries if lane.get("ok") is False and not lane.get("degraded") and not lane.get("skipped"))
        active_provider = "none"
        active_model = "SarahMemory Core DL Runtime"
        active_model_count = 0
        for c in reversed(cycles):
            subprocesses = c.get("subprocesses") or {}
            api_lane = subprocesses.get("api") if isinstance(subprocesses, dict) else {}
            dl_lane = subprocesses.get("deep_learning") if isinstance(subprocesses, dict) else {}
            if isinstance(api_lane, dict) and (api_lane.get("selected_provider") or api_lane.get("active_provider")):
                active_provider = str(api_lane.get("selected_provider") or api_lane.get("active_provider") or active_provider)
                active_model = str(api_lane.get("selected_model") or api_lane.get("active_model") or active_model)
                active_model_count = int(api_lane.get("models_loaded") or api_lane.get("active_model_count") or active_model_count or 1)
                break
            if isinstance(dl_lane, dict) and (dl_lane.get("active_provider") or dl_lane.get("active_model")):
                active_provider = str(dl_lane.get("active_provider") or active_provider)
                active_model = str(dl_lane.get("active_model") or active_model)
                active_model_count = int(dl_lane.get("active_model_count") or active_model_count or 1)
        return {
            "cycles": len(cycles),
            "dreams": dreams,
            "results": len(results),
            "auto_applied": auto_applied,
            "staged": staged,
            "rejected": rejected,
            "sandbox_passed": sandbox_passed,
            "sandbox_failed": sandbox_failed,
            "lanes_total": len({name for name, _lane in lane_entries}),
            "lanes_ok": lanes_ok,
            "lanes_degraded": lanes_degraded,
            "lanes_failed": lanes_failed,
            "active_provider": active_provider,
            "active_model": active_model,
            "active_model_count": max(1, active_model_count),
            "protected_files": ["SarahMemoryGlobals.py", "SarahMemoryARILE.py"],
            "core_files_changed": [],
        }

    def get_rem_status(self) -> Dict[str, Any]:
        with self._rem_lock:
            state = dict(self._rem_state)
        state["thread_alive"] = bool(self._rem_thread and self._rem_thread.is_alive())
        try:
            state["idle_ready"] = self.rem_idle_ready()[0] if not state.get("running") else False
            state["manual_force_allowed"] = self.rem_idle_ready(force=True)[0]
        except Exception:
            state["idle_ready"] = False
            state["manual_force_allowed"] = False
        neosky_enabled = self._neoskymatrix_enabled()
        state["enabled"] = True
        state["neosky_enabled"] = neosky_enabled
        state["self_evolution_allowed"] = neosky_enabled
        state["observation_only"] = not neosky_enabled
        state["manual_force_allowed"] = bool(state.get("manual_force_allowed") or not state.get("thread_alive"))
        state["protected_files"] = ["SarahMemoryGlobals.py", "SarahMemoryARILE.py"]
        return state

    def get_rem_report(self, limit: int = 5) -> Dict[str, Any]:
        with self._rem_lock:
            reports = list(self._rem_state.get("reports") or [])[-max(1, int(limit)):]
            last = dict(self._rem_state.get("last_report") or {})
        summary_source = list(reports)
        if last and last not in summary_source:
            summary_source.append(last)
        return {
            "ok": True,
            "last_report": last,
            "reports": reports,
            "summary": self._build_compact_rem_summary(summary_source),
            "status": self.get_rem_status(),
        }

    def get_avatar_3d_runtime_spec(self) -> Dict[str, Any]:
        """Return the governed 3D Avatar Organ runtime spec.

        This is a software visual-interface packet only.  Future physical
        humanoid robot actuation must be mediated by a separate Avatar-to-MSDC
        bridge and the normal SarahMemory governance gates.
        """
        try:
            base = Path(AVATAR_3D_DIR).expanduser().resolve()
            candidates = [
                base / "high" / "SarahMemory_AvatarBootstrap.glb",
                base / "SarahMemoryAvatar_RigBootstrap.glb",
                base / "default" / "SarahMemoryAvatar_RigBootstrap.glb",
                base / "sarahmemory_3d_avatar.glb",
                base / "sarahmemory_happy_face_ball.glb",
                base / "low" / "SarahMemoryAvatar_RigBootstrap.glb",
                base / "high" / "SarahMemoryAvatar_RigBootstrap.glb",
                base / "SarahMemory_RigBootstrapLOW.glb",
                base / "SarahMemory_RigBootstrapHI.glb",
            ]
            model_path = next((p for p in candidates if p.is_file() and p.resolve().is_relative_to(base)), candidates[0])
            exists = model_path.is_file() and model_path.resolve().is_relative_to(base)
            model_file = model_path.relative_to(base).as_posix()
            return {
                "renderMode": "gltf_model" if exists else "gold_standard_avatar",
                "modelUrl": f"/api/avatar/3d/{model_file}" if exists else "",
                "modelFile": model_file if exists else "",
                "assetContract": "BASE_DIR/resources/avatars/3D",
                "loaderState": "3D_READY_GOLDSTANDARD_EMBODIED_ENTITY" if exists else "3D_FAILED_FALLBACK_GOLD_REFERENCE",
                "pose": "stand",
                "gesture": "none",
                "lookAt": {"x": 0, "y": 1.45, "z": 0},
                "expression": self.last_emotion,
                "speaking": False,
                "listening": False,
                "quality": "goldstandard_entity",
                "fpsCap": 60,
                "lightingProfile": "high_end",
                "shadowQuality": "high",
                "animationAuthority": "visual_only_no_msdc_no_operator_action",
                "avatarEyeCameraAnchor": "Sarah_AvatarEye_Center",
                "stageOffsetY": -0.08,
                "avatarOffsetY": -0.08,
                "useRuntimeStage": True,
                "materialMode": "high_end",
                "runtimeVisualPriority": "gltf_model",
                "meshFallbackUrl": f"/api/avatar/3d/{model_file}" if exists else "",
                "forceMeshRuntime": bool(exists),
                "goldReferenceOnly": True,
                "authoringPolyTarget": 12000000,
                "runtimeLod": "goldstandard_entity",
                "productionAssetContract": "SARAHMEMORY_GOLDSTANDARD_EMBODIED_ENTITY_GLB_V1",
                "blueprintConstructReady": True,
                "visualEffectsMode": "secondary",
                "goldStandardScale": 1.0,
                "goldStandardYOffset": 0,
        "goldStandardPanelBottomPx": 58,
        "goldStandardPanelHeightPct": 92,
                "bodyProfile": {
                    "profile_name": "SarahMemory_default_humanoid",
                    "height_m": 1.68,
                    "weight_kg_visual_target": 58.0,
                    "head_height_ratio": 0.132,
                    "shoulder_width_ratio": 0.245,
                    "hip_width_ratio": 0.190,
                    "leg_length_ratio": 0.515,
                    "arm_span_ratio": 1.0,
                    "center_of_mass_y_ratio": 0.55,
                    "rig_units": "meters",
                    "biological_plausibility": "visual_anatomy_reference_only",
                    "robot_mapping_status": "future_bridge_required_no_physical_actuation_here",
                },
                "robotBridge": {
                    "enabled": False,
                    "future_owner": "AvatarToMSDCBridge",
                    "physical_actuation_allowed_here": False,
                },
            }
        except Exception as exc:
            return {
                "renderMode": "procedural_holo",
                "modelUrl": "",
                "loaderState": "3D_FAILED_FALLBACK_2D",
                "error": str(exc),
            }

    def get_avatar_status(self) -> Dict[str, Any]:
        """
        Get current avatar status.
        v8.0: New function for status reporting.

        Returns:
            Status dictionary
        """
        try:
            return {
                "render_count": self.render_count,
                "last_emotion": self.last_emotion,
                "blender_available": validate_blender_installation(),
                "avatar_module_loaded": self.avatar is not None,
                "tts_module_loaded": self.tts is not None,
                "version": "9.0.0",
                "avatar_3d_dir": str(Path(AVATAR_3D_DIR).expanduser().resolve()),
                "avatar_3d_spec": self.get_avatar_3d_runtime_spec(),
                "timestamp": datetime.now().isoformat(),
                "rem_sleep": self.get_rem_status()
            }
        except Exception as e:
            logger.error(f"[v8.0] Status error: {e}")
            return {"error": str(e)}

# =============================================================================
# BLENDER RENDERING - v8.0 Enhanced
# =============================================================================
def validate_blender_installation() -> bool:
    """
    Validate that Blender is installed and accessible.
    v8.0: New function for installation validation.

    Returns:
        True if Blender is available, False otherwise
    """
    try:
        # Check if Blender path exists
        if not os.path.exists(BLENDER_PATH):
            logger.warning(f"[v8.0] Blender not found at: {BLENDER_PATH}")
            return False

        # Try to run Blender version check
        result = subprocess.run(
            [BLENDER_PATH, "--version"],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode == 0:
            version_info = result.stdout.split('\n')[0] if result.stdout else "Unknown"
            logger.info(f"[v8.0] Blender found: {version_info}")
            return True
        else:
            logger.warning("[v8.0] Blender version check failed")
            return False

    except subprocess.TimeoutExpired:
        logger.warning("[v8.0] Blender version check timeout")
        return False
    except Exception as e:
        logger.warning(f"[v8.0] Blender validation error: {e}")
        return False

def launch_blender_avatar_render(
    blend_file_path: str,
    output_image_path: Optional[str] = None
) -> bool:
    # Blender project files may run embedded scripts. This legacy interface has
    # no verified approval receipt or controlled worker sandbox; do not execute.
    return False  # Requires a governed OperatorCore/Blender runner.

    """
    Launch Blender to render avatar.
    v8.0: Enhanced with better error handling and optimized settings.

    Args:
        blend_file_path: Path to .blend file
        output_image_path: Path for output image

    Returns:
        True if successful, False otherwise
    """
    try:
        # Default output path
        if output_image_path is None:
            output_image_path = os.path.join(AVATAR_DIR, "avatar_rendered.jpg")

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_image_path), exist_ok=True)

        # Generate Blender Python script
        blender_script = f"""
import bpy
import os

# Open blend file
try:
    bpy.ops.wm.open_mainfile(filepath=r"{blend_file_path}")
except Exception as e:
    print(f"Error opening file: {{e}}")
    # Create a simple default scene if file doesn't exist
    bpy.ops.wm.read_homefile(use_empty=True)

# Configure render settings
scene = bpy.context.scene

# Use EEVEE for faster rendering
scene.render.engine = 'BLENDER_EEVEE'

# Resolution
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100

# EEVEE optimization
scene.eevee.taa_render_samples = 16
scene.eevee.use_soft_shadows = False
scene.eevee.use_bloom = False
scene.eevee.use_motion_blur = False
scene.eevee.use_volumetric_shadows = False

# Output settings
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 90
scene.render.filepath = r"{output_image_path}"

# Set frame and render
scene.frame_set(1)
bpy.ops.render.render(write_still=True)

print("Render completed successfully")
"""

        # Save script to temporary file
        temp_script = os.path.join(SANDBOX_DIR, f"render_script_{int(time.time())}.py")
        with open(temp_script, "w", encoding="utf-8") as f:
            f.write(blender_script)

        logger.info(f"[v8.0] Launching Blender render...")
        logger.debug(f"[v8.0] Script: {temp_script}")

        # Run Blender in background mode
        result = subprocess.run(
            [BLENDER_PATH, "--background", "--python", temp_script],
            capture_output=True,
            text=True,
            timeout=60
        )

        # Cleanup script
        try:
            os.remove(temp_script)
        except Exception:
            pass

        # Check result
        if result.returncode != 0:
            logger.error(f"[v8.0] Blender render failed:")
            logger.error(f"[v8.0] STDOUT: {result.stdout}")
            logger.error(f"[v8.0] STDERR: {result.stderr}")
            return False
        else:
            # Verify output file exists
            if os.path.exists(output_image_path):
                logger.info(f"[v8.0] ✅ Rendered successfully: {output_image_path}")
                return True
            else:
                logger.error("[v8.0] Render completed but output file not found")
                return False

    except subprocess.TimeoutExpired:
        logger.error("[v8.0] ⏱️ Blender render timeout")
        return False
    except Exception as e:
        logger.error(f"[v8.0] ❌ Blender render error: {e}")
        import traceback
        traceback.print_exc()
        return False

# =============================================================================
# CAMERA HELPERS - v8.0 Auto-patch
# =============================================================================
try:
    import cv2

    def _load_cascade():
        """Load face detection cascade."""
        try:
            cv_path = getattr(cv2.data, 'haarcascades', '')
            cascade_path = os.path.join(cv_path, "haarcascade_frontalface_default.xml")

            if not os.path.exists(cascade_path):
                # SARAHMEMORY_PATCH_NOTE: portable cascade fallback.
                # Do not hardcode <PROJECT_ROOT>; this system may run from any drive letter/root.
                cascade_path = os.path.join(_sm_avatar_resources_dir(), "cascades", "haarcascade_frontalface_default.xml")

            cascade = cv2.CascadeClassifier(cascade_path)
            logger.debug(f"[v8.0] Cascade loaded: {cascade_path}")
            return cascade
        except Exception as e:
            logger.warning(f"[v8.0] Cascade load error: {e}")
            return None

    def open_camera(camera_index: int = 0):
        """
        Open camera with fallback strategies.
        v8.0: Enhanced camera detection.
        """
        try:
            # Get camera index from environment
            camera_index = int(os.getenv("SARAH_CAMERA_INDEX", camera_index))
        except Exception:
            camera_index = 0

        try:
            # Try primary camera
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

            # Fallback to index 1 if primary fails
            if not cap.isOpened():
                logger.debug("[v8.0] Primary camera failed, trying index 1")
                cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

            if cap.isOpened():
                logger.info(f"[v8.0] Camera opened: index {camera_index}")
            else:
                logger.warning("[v8.0] No camera available")

            return cap
        except Exception as e:
            logger.error(f"[v8.0] Camera error: {e}")
            return None

except ImportError:
    logger.debug("[v8.0] OpenCV not available - camera features disabled")


# =============================================================================
# SARAH_REM_BACKBONE_V2 - Module-level singleton / Flask bridge
# =============================================================================
_UNIFIED_AVATAR_CONTROLLER_SINGLETON = None
_UNIFIED_AVATAR_CONTROLLER_LOCK = threading.RLock()


def get_unified_avatar_controller() -> UnifiedAvatarController:
    """Return the process-local UnifiedAvatarController singleton."""
    global _UNIFIED_AVATAR_CONTROLLER_SINGLETON
    with _UNIFIED_AVATAR_CONTROLLER_LOCK:
        if _UNIFIED_AVATAR_CONTROLLER_SINGLETON is None:
            _UNIFIED_AVATAR_CONTROLLER_SINGLETON = UnifiedAvatarController()
        return _UNIFIED_AVATAR_CONTROLLER_SINGLETON


def start_rem_sleep(reason: str = "idle", force: bool = False) -> Dict[str, Any]:
    return get_unified_avatar_controller().start_rem_sleep(reason=reason, force=force)


def stop_rem_sleep(reason: str = "manual") -> Dict[str, Any]:
    return get_unified_avatar_controller().stop_rem_sleep(reason=reason)


def get_rem_status() -> Dict[str, Any]:
    return get_unified_avatar_controller().get_rem_status()


def get_rem_report(limit: int = 5) -> Dict[str, Any]:
    return get_unified_avatar_controller().get_rem_report(limit=limit)


def mark_user_activity(source: str = "user") -> None:
    get_unified_avatar_controller().mark_user_activity(source=source)


def start_avatar_speech_session(text: str, voice: str = "sarahvoice", emotion: Optional[str] = None, start_tts: bool = True) -> Dict[str, Any]:
    return get_unified_avatar_controller().start_avatar_speech_session(text=text, voice=voice, emotion=emotion, start_tts=start_tts)


def finish_avatar_speech_session(session_id: str = "", reason: str = "ended") -> Dict[str, Any]:
    return get_unified_avatar_controller().finish_avatar_speech_session(session_id=session_id, reason=reason)


def get_avatar_speech_status() -> Dict[str, Any]:
    return get_unified_avatar_controller().get_avatar_speech_status()


def get_panel_api():
    """Compatibility bridge for app.py. Prefer the legacy panel API when present."""
    try:
        import SarahMemoryAvatarPanel as _panel_mod  # type: ignore
        fn = getattr(_panel_mod, "get_panel_api", None)
        if callable(fn):
            return fn()
    except Exception as exc:
        logger.debug(f"SarahMemoryAvatarPanel.get_panel_api unavailable: {exc}")
    return get_unified_avatar_controller()

# =============================================================================
# MAIN TEST HARNESS - v8.0 Enhanced
# =============================================================================
def main():
    """Test the unified avatar controller."""
    print("=" * 80)
    print("SarahMemory Unified Avatar Controller v9.0.0 - Test Mode")
    print("=" * 80)

    controller = UnifiedAvatarController()

    # Display status
    print("\nAvatar Status:")
    print(json.dumps(controller.get_avatar_status(), indent=2))

    # Test commands
    test_commands = [
        "Create your avatar as a talking character",
        "Change your color to blue",
        "Change your expression to happy"
    ]

    print("\nExecuting test commands:")
    print("-" * 80)

    for cmd in test_commands:
        print(f"\n→ Command: {cmd}")

        if "create your avatar" in cmd.lower():
            controller.create_avatar(cmd)
        elif "change your" in cmd.lower():
            if "color" in cmd.lower() or "colour" in cmd.lower():
                controller.modify_avatar(cmd)
            elif "expression" in cmd.lower():
                controller.modify_avatar(cmd)

        time.sleep(2)

    print("\n" + "=" * 80)
    print("Test complete")
    print("=" * 80)

if __name__ == '__main__':
    main()

logger.info("[v8.0] UnifiedAvatarController module loaded successfully")

# ====================================================================
# END OF UnifiedAvatarController.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
import copy as _sml_copy
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'UnifiedAvatarController',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Execution',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['avatar', 'execution'],
    "supported_missions": ['Conversation', 'Execution'],
    "supported_omega": ['Ω001', 'Ω070', 'Ω100'],
    "required_authority": ['Execute', 'Read'],
    "priority": 50,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'UnifiedAvatarController.py'},
}


def sml_get_metadata():
    """Return this organ's SML registration metadata."""
    return _sml_copy.deepcopy(SML_ORGAN_METADATA)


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
        "notes": ["SML adapter registered; runtime quality not measured"],
    }


def sml_diagnostics():
    """Return SML adapter diagnostics without executing organ behavior."""
    return {
        "status": "OK",
        "component": 'UnifiedAvatarController',
        "sml_adapter": True,
        "metadata": _sml_copy.deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='UnifiedAvatarController', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

