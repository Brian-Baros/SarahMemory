"""--==The SarahMemory Project==--
File: SarahMemoryUIupdater.py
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

SarahMemoryUIupdater.py
SarahMemory Web UI artifact verifier/stager (local, governed)

Behavior:
- Validate a checked dist/build under data/ui/V9_ui_src.
- Verify entrypoint references, all built-in theme styles, bounded file inventory
  and SHA-256 hashes.
- Stage a distinct candidate under data/ui/staging, never mutate data/ui/v9.
- Repository synchronization, installation, build execution and live promotion
  require the existing governed execution or explicit operator workflow.
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "ui_update_tool"
# CATEGORY = "frontend_build_and_deploy"
# USER_FACING = False
# UI_EXPOSURE = "internal_tool"
# DEPLOYMENT_TARGET = "standalone_tool"
# API_DOMAIN = "webui_admin"
# HARDWARE_DOMAIN = "filesystem_network"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "ui_updater"
# FAMILY = "ui_governance"
# GOVERNANCE_LEVEL = "bounded"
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
# NOTES = "Web UI repo sync/build/deploy updater for V9_ui_src to v9. Handles clone/pull, npm install, npm build, backup, and static deployment."
# --- SARAHMETA END ---

import os
import sys
import subprocess
import shutil
from datetime import datetime
from pathlib import Path
import argparse
import re
import hashlib
import json
import tempfile
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote

# Try to load .env (if python-dotenv is available)
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception as e:
    print(f"[WARN] python-dotenv unavailable or failed, .env not loaded: {e}")
import warnings
warnings.filterwarnings("error", category=SyntaxWarning)

# ---------------------------------------------------------------------------
# CONFIG / DEFAULTS
# ---------------------------------------------------------------------------

BASE_DIR = Path(os.getenv("SARAHMEMORY_ROOT") or (Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name.lower() == "core" else Path(__file__).resolve().parent)).resolve()

# SARAHMEMORY_PATCH_NOTE 2026-06-24:
# V9 UI source and built dist live under BASE_DIR/data/ui. Keeping updater,
# backend serving, and GUI launch on the same path prevents blank embedded UI
# windows and avoids writing frontend assets into the wrong project root.
DATA_UI_DIR = BASE_DIR / "data" / "ui"
SRC_DIR = DATA_UI_DIR / "V9_ui_src"   # where the repo lives & builds
TARGET_DIR = DATA_UI_DIR / "v9"       # where the built UI is deployed

# Load GitHub token from .env (preferred)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# Default repo URL if not overridden via env
if GITHUB_TOKEN:
    DEFAULT_REPO_URL = (
        "https://github.com/Brian-Baros/sarah-s-dashboard.git"
    )
else:
    # Works if repo is public; private needs token
    DEFAULT_REPO_URL = "https://github.com/Brian-Baros/sarah-s-dashboard.git"

REPO_URL = os.getenv("UI_REPO_URL", DEFAULT_REPO_URL)

# The repo itself will live directly in SRC_DIR
REPO_DIR = SRC_DIR.resolve()

# Build directories to look for (Vite/Lovable uses dist; CRA uses build)
DEFAULT_BUILD_DIR_NAME = "dist"

# Backups (optional): old UI from V8 can be copied to backups/ if desired
BACKUP_ROOT = DATA_UI_DIR / "backups"


# ---------------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------------
# NOTE:
# Some UI repos are "source-only" (need npm build) while others ship pre-built static assets.
# This updater supports BOTH:
#   - If a package.json is present (either at repo root or a nested subdir), we run npm.
#   - If no package.json exists, we skip npm and deploy prebuilt dist/build or raw static files.

_NODE_CWD: Path | None = None

def _detect_node_project_dir() -> Path | None:
    """Locate a root or shallow nested Node project without descending dependencies."""
    global _NODE_CWD
    if _NODE_CWD is not None and (_NODE_CWD / "package.json").is_file():
        return _NODE_CWD
    _NODE_CWD = None
    visited = 0
    for current, dirs, files in os.walk(REPO_DIR, followlinks=False):
        path = Path(current)
        visited += 1
        if visited > 256:
            break
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in {"node_modules", "dist", "build", "assets", "public"} and not (path / d).is_symlink())
        if len(path.relative_to(REPO_DIR).parts) >= 3:
            dirs[:] = []
        if "package.json" in files:
            _NODE_CWD = path
            return path
    return None

def _mask_token(url: str) -> str:
    """Avoid printing raw GitHub tokens in console logs."""
    try:
        if not url:
            return url
        # mask https://TOKEN@github.com/...
        return re.sub(r"(https?://)([^/@:]+)(@github\.com/)", r"\1***\3", url)
    except Exception:
        return url

def run_cmd(cmd: str, cwd: Path | None = None, check: bool = True) -> int:
    """Legacy shell-string runner is disabled; command execution is not authorized here."""
    raise PermissionError('UI updater shell execution requires governed build executor')


def ensure_base_dirs() -> None:
    """
    Ensure data/ui, v9, and V9_ui_src directories exist.
    """
    print(f"[INFO] Ensuring base directories under: {DATA_UI_DIR}")
    DATA_UI_DIR.mkdir(parents=True, exist_ok=True)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] DATA_UI_DIR = {DATA_UI_DIR}")
    print(f"[INFO] SRC_DIR     = {SRC_DIR}")
    print(f"[INFO] TARGET_DIR  = {TARGET_DIR}")


def ensure_repo() -> None:
    """Review-only entry: never replace an existing checkout automatically."""
    raise PermissionError('Repository mutation requires reviewed, authenticated checkout workflow')


def ensure_node_modules(skip_install: bool = False) -> None:
    """
    Install npm dependencies if node_modules is missing or incomplete.

    Fix for common headless/PythonAnywhere issues:
      - node_modules may exist but devDependencies (vite) are missing, causing: `vite: not found`
      - npm may have been run previously with production/omit=dev settings
    """
    pkg_json = REPO_DIR / "package.json"
    if not pkg_json.exists():
        print("[INFO] No package.json found; this repo does not appear to be a Node project. Skipping npm install.")
        return

    node_modules = REPO_DIR / "node_modules"
    vite_bin = node_modules / ".bin" / ("vite.cmd" if os.name == "nt" else "vite")

    if skip_install and node_modules.exists() and vite_bin.exists():
        print("[INFO] Skipping npm install (requested) and node_modules looks complete.")
        return

    if node_modules.exists() and not vite_bin.exists():
        print("[WARN] node_modules exists but Vite is missing. Re-installing dependencies with dev deps included...")
        lock = REPO_DIR / "package-lock.json"
        if lock.exists():
            try:
                run_cmd("npm ci --include=dev", cwd=REPO_DIR)
                print("[INFO] npm ci complete.")
                return
            except Exception as e:
                print(f"[WARN] npm ci failed, falling back to npm install: {e}")

        run_cmd("npm install --include=dev", cwd=REPO_DIR)
        print("[INFO] npm install complete.")
        return

    if node_modules.exists():
        print("[INFO] node_modules already exists. Skipping npm install.")
        return

    if skip_install:
        print("[WARN] --skip-install specified but node_modules is missing; build will likely fail.")
        return

    print("[INFO] node_modules missing. Running npm install (this may take a while)...")
    lock = REPO_DIR / "package-lock.json"
    if lock.exists():
        try:
            run_cmd("npm ci --include=dev", cwd=REPO_DIR)
            print("[INFO] npm ci complete.")
            return
        except Exception as e:
            print(f"[WARN] npm ci failed, falling back to npm install: {e}")

    run_cmd("npm install --include=dev", cwd=REPO_DIR)
    print("[INFO] npm install complete.")


def build_frontend(skip_build: bool = False, build_script: str = "build") -> None:
    """
    Run npm run <build_script> (default: build).
    """
    if skip_build:
        print("[INFO] Skipping npm run build (requested).")
        return

    node_cwd = _detect_node_project_dir()
    if node_cwd is None:
        print("[INFO] No package.json detected in repo. Skipping npm build (static UI repo).")
        return

    print(f"[INFO] Running npm run {build_script} in {node_cwd}...")
    run_cmd(f"npm run {build_script}", cwd=node_cwd)
    print("[INFO] Frontend build complete.")


# The build is a static artifact, never a repository checkout or live server tree.
def locate_build_output(custom_build_dir: str | None = None) -> Path:
    source = SRC_DIR.absolute()
    if source.resolve() != source or not source.is_dir():
        raise ValueError("Source directory must be an existing, non-redirected checkout")
    project = _detect_node_project_dir() or source
    if custom_build_dir:
        rel = Path(custom_build_dir)
        if rel.is_absolute() or ".." in rel.parts or rel == Path("."):
            raise ValueError("Build directory must be a child of the source checkout")
        candidates = [project / rel]
    else:
        candidates = [project / "dist", project / "build", source / "dist", source / "build"]
    for candidate in candidates:
        if candidate.resolve() != candidate.absolute():
            raise ValueError("Redirected build directory refused")
        if source in candidate.parents and candidate.is_dir() and (candidate / "index.html").is_file():
            return candidate
    raise FileNotFoundError("No built index.html in a source dist/build directory; run npm run build:checked first")


_THEME_FILES = {"Dark_Theme.css", "Light_Theme.css", "Matrix_Theme.css", "Tron.css",
                "HAL2000_Theme.css", "Skynet_Theme.css", "Vibrant_Theme.css",
                "WarGames_Theme.css", "HackThePlanet_Theme.css"}
_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
_MAX_ARTIFACT_FILES = 4096
_SAFE_SUFFIXES = {".html", ".js", ".mjs", ".css", ".json", ".png", ".jpg", ".jpeg", ".webp",
                  ".gif", ".ico", ".svg", ".avif", ".woff", ".woff2", ".ttf", ".otf", ".txt",
                  ".wasm", ".glb", ".gltf", ".bin", ".mp3", ".wav", ".ogg", ".mp4", ".webm"}

def _artifact_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

class _IndexReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.modules = 0
    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "script" and values.get("src"):
            self.references.append(values["src"])
            if values.get("type") == "module":
                self.modules += 1
        if tag == "link" and values.get("href") and values.get("rel", "").lower() in {"stylesheet", "icon", "preload", "modulepreload"}:
            self.references.append(values["href"])

def inspect_build(build_dir: Path) -> dict:
    """Bounded, read-only verification of actual files and entrypoint references."""
    root = build_dir.absolute()
    source = SRC_DIR.absolute()
    if root.resolve() != root or source not in root.parents or not root.is_dir():
        raise ValueError("Artifact must be a non-redirected subdirectory of the source checkout")
    files = {}
    total = 0
    directories = 0
    for current, dirs, names in os.walk(root, followlinks=False):
        folder = Path(current)
        directories += 1
        if directories + len(dirs) > 512 or len(folder.relative_to(root).parts) > 12:
            raise ValueError("Artifact directory budget exceeded")
        dirs.sort()
        for name in dirs:
            path = folder / name
            if name.startswith(".") or name in {"node_modules", "src", "core"} or path.resolve() != path.absolute():
                raise ValueError("Non-artifact or redirected directory: " + name)
        for name in sorted(names):
            path = folder / name
            rel = path.relative_to(root).as_posix()
            if (path.resolve() != path.absolute() or not path.is_file() or name.startswith(".")
                    or path.suffix.lower() not in _SAFE_SUFFIXES or name.lower() in {"package.json", "package-lock.json", "runtime-config.js"}):
                raise ValueError("Non-artifact or redirected file: " + rel)
            size = path.stat().st_size
            total += size
            if len(files) >= _MAX_ARTIFACT_FILES or total > _MAX_ARTIFACT_BYTES:
                raise ValueError("Artifact exceeds staging budget")
            files[rel] = {"size": size, "sha256": _artifact_hash(path)}
    if "index.html" not in files or files["index.html"]["size"] > 1024 * 1024:
        raise ValueError("Missing or oversized entrypoint")
    parser = _IndexReferences()
    parser.feed((root / "index.html").read_text(encoding="utf-8"))
    if not parser.modules:
        raise ValueError("No production module entrypoint")
    for reference in parser.references:
        parts = urlsplit(reference)
        if reference == "/api/ui/runtime-config.js" or parts.scheme == "data":
            continue
        if parts.scheme or parts.netloc:
            raise ValueError("Entrypoint uses external executable or stylesheet dependency")
        name = unquote(parts.path).lstrip("/")
        if name.startswith("./"):
            name = name[2:]
        if name not in files:
            raise ValueError("Entrypoint references missing artifact: " + name)
    if not all("themes/" + name in files for name in _THEME_FILES):
        raise ValueError("One or more built-in theme style files are missing")
    return {"schema": "SarahMemory.ui_artifact.v1", "file_count": len(files),
            "size_bytes": total, "files": files, "execution_authority": False,
            "live_deployment": False}

def stage_build(build_dir: Path) -> Path:
    """Prepare an independently checked candidate without changing the active UI."""
    manifest = inspect_build(build_dir)
    stage_root = DATA_UI_DIR / "staging"
    if stage_root.resolve() != stage_root.absolute():
        raise ValueError("Redirected staging directory refused")
    stage_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="ui_", dir=stage_root))
    try:
        candidate = stage / "dist"
        for name, info in manifest["files"].items():
            target = candidate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = build_dir / name
            if source.resolve() != source.absolute():
                raise ValueError("Artifact changed during staging")
            shutil.copyfile(source, target)
            if target.stat().st_size != info["size"] or _artifact_hash(target) != info["sha256"]:
                raise ValueError("Staged artifact hash mismatch: " + name)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return stage
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def backup_existing_target(skip_backup: bool = False) -> None:
    """
    Optional: backup current TARGET_DIR contents (if any) into a timestamped folder.
    Currently used but can be disabled via flag.
    """
    if skip_backup:
        print("[INFO] Skipping backup of existing UI (requested).")
        return

    if not TARGET_DIR.exists() or not any(TARGET_DIR.iterdir()):
        print("[INFO] No existing UI in TARGET_DIR to backup.")
        return

    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    backup_dir = BACKUP_ROOT / f"V8_{timestamp}"

    print(f"[INFO] Backing up existing UI from {TARGET_DIR} to {backup_dir}...")
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)

    shutil.copytree(TARGET_DIR, backup_dir)
    print(f"[INFO] Backup complete: {backup_dir}")


def clear_target_dir() -> None:
    """Reject destructive direct deployment until promotion transaction exists."""
    raise PermissionError('Live UI deletion requires verified OperatorCore promotion')


def deploy_build(build_dir: Path) -> None:
    """Stage build outputs separately; never alter the active UI without a receipt."""
    raise PermissionError('Live deployment requires validated artifacts and authenticated promotion')


def clear_src_dir() -> None:
    """Never destroy source checkout as an automatic cleanup step."""
    raise PermissionError('Source checkout deletion disabled')


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="SarahMemory governed UI artifact staging (no live writes)")
    parser.add_argument("--skip-install", action="store_true", help="Compatibility option; staging never installs dependencies.")
    parser.add_argument("--skip-build", action="store_true", help="Compatibility option; staging uses an existing checked build.")
    parser.add_argument("--skip-backup", action="store_true", help="Compatibility option; staging never overwrites the live UI.")
    parser.add_argument("--build-script", default="build", help="Compatibility option; execute reviewed build scripts separately.")
    parser.add_argument("--build-dir", default=None, help="Built artifact directory relative to the source checkout.")
    parser.add_argument("--verify-only", action="store_true", help="Validate artifact without staging or writing files.")
    args = parser.parse_args()
    try:
        build = locate_build_output(args.build_dir)
        if args.verify_only:
            manifest = inspect_build(build)
            print(json.dumps({k:v for k,v in manifest.items() if k != "files"}, sort_keys=True))
        else:
            stage = stage_build(build)
            print(f"[OK] Verified candidate staged: {stage}")
        print("[INFO] Active UI unchanged; authenticated promotion remains required.")
        return 0
    except Exception as exc:
        print(f"[ERROR] UI artifact not staged: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

# ====================================================================
# END OF SarahMemoryUIupdater.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryUIupdater',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Infrastructure',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['infrastructure', 'presentation'],
    "supported_missions": ['Conversation'],
    "supported_omega": ['Ω001'],
    "required_authority": ['Read'],
    "priority": 55,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryUIupdater.py'},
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
        "component": 'SarahMemoryUIupdater',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryUIupdater', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

