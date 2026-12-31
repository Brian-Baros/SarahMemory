"""--==The SarahMemory Project==--
File: SarahMemorySystemIndexer.py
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
"""

from __future__ import annotations

# --- SARAHMETA START ---
# GRADE = "B"
# ROLE = "indexing_engine"
# CATEGORY = "system_indexing"
# USER_FACING = False
# UI_EXPOSURE = "internal_tool"
# DEPLOYMENT_TARGET = "standalone_tool"
# API_DOMAIN = "data_memory"
# HARDWARE_DOMAIN = "filesystem_registry"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "system_indexer"
# FAMILY = "learning"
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
# NOTES = "Filesystem and Windows-registry indexing engine that builds system_index.db for downstream learning and discovery workflows."
# --- SARAHMETA END ---

import os
import sqlite3
import time
import datetime
import hashlib
import psutil
try:
    import winreg
except Exception:
    winreg = None  # type: ignore
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

# Import global configuration flags where available
try:
    import SarahMemoryGlobals as config  # type: ignore
    from SarahMemoryGlobals import SAFE_MODE, LOCAL_ONLY_MODE, is_offline  # type: ignore
except Exception:
    config = None  # Fallback if globals not available
    SAFE_MODE = False
    LOCAL_ONLY_MODE = False
    def is_offline() -> bool:
        return False

FILE_EXTENSIONS = {
    '.doc', '.docx', '.pdf', '.txt', '.jpg', '.png',
    '.mp3', '.wav', '.mp4', '.md', '.csv', '.json', '.xml',
    '.yaml', '.yml', '.odt', '.jpeg', '.bmp', '.tif', '.tiff',
    '.ogg', '.flac', '.m4a', '.mkv', '.mov', '.avi',
    '.py', '.ipynb', '.js', '.html', '.css', '.php',
    '.asp', '.bat', '.sh', '.sql'
}
REGISTRY_ROOTS = [] if winreg is None else [
    (winreg.HKEY_CURRENT_USER, "Software"),
    (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE")
]
MAX_REGISTRY_DEPTH = 3

# Runtime optimization: filesystem indexing is explicit/user-run only, but when
# invoked it must not hash caches, logs, models, virtual environments, or massive
# binary/model files by default.
EXCLUDED_DIR_NAMES = {
    "__pycache__", ".git", ".venv", "venv", "env", "site-packages", "node_modules",
    "logs", "cache", "tmp", "temp", "backups", "backup", "archive",
    "models", "model_cache", ".cache", "dist", "build"
}
DEFAULT_MAX_HASH_BYTES = int(os.getenv("SARAH_INDEXER_MAX_HASH_BYTES", str(64 * 1024 * 1024)) or (64 * 1024 * 1024))
DEFAULT_MAX_FILES_PER_SCAN = max(1, min(5000, int(os.getenv("SARAH_INDEXER_MAX_FILES_PER_SCAN", "5000") or 5000)))
BATCH_COMMIT_SIZE = int(os.getenv("SARAH_INDEXER_BATCH_COMMIT", "100") or 100)

# Dynamically derive the path to the system index database using SarahMemoryGlobals when available.
if config:
    DB_PATH = os.path.join(config.DATASETS_DIR, "system_index.db")
else:
    # Fallback to the hard-coded default when config is not available
    DB_PATH = os.path.join("c:\\SarahMemory", "data", "memory", "datasets", "system_index.db")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS file_index (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            file_type TEXT,
            file_size INTEGER,
            modified TEXT,
            sha256 TEXT,
            indexed_at TEXT,
    tagged_topic TEXT DEFAULT NULL        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS registry_index (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            root_key TEXT,
            key_path TEXT,
            value_name TEXT,
            value_data TEXT,
            value_type TEXT,
            indexed_at TEXT
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_file_index_path_hash ON file_index(file_path, sha256)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_registry_index_key ON registry_index(root_key, key_path, value_name)")
    conn.commit()
    conn.close()

def insert_file_record(file_path, file_type, file_size, modified, sha256):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO file_index
        (file_path, file_type, file_size, modified, sha256, indexed_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (file_path, file_type, file_size, modified, sha256, datetime.datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()

def registry_entry_already_indexed(root_key, key_path, value_name, value_data):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id FROM registry_index WHERE root_key = ? AND key_path = ? AND value_name = ? AND value_data = ?",
                (root_key, key_path, value_name, str(value_data)))
    exists = cur.fetchone()
    conn.close()
    return exists is not None

def insert_registry_record(root_key, key_path, value_name, value_data, value_type):
    if registry_entry_already_indexed(root_key, key_path, value_name, value_data):
        print(f"[Skipped] Already indexed: {key_path} - {value_name}")
        return
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO registry_index
        (root_key, key_path, value_name, value_data, value_type, indexed_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (root_key, key_path, value_name, str(value_data), value_type, datetime.datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()

def _path_is_excluded(path: str) -> bool:
    try:
        parts = [p.lower() for p in os.path.normpath(path).split(os.sep) if p]
        return any(p in EXCLUDED_DIR_NAMES for p in parts)
    except Exception:
        return False


def _prune_dirs_in_place(root: str, dirs: list) -> None:
    try:
        dirs[:] = [d for d in dirs if d.lower() not in EXCLUDED_DIR_NAMES and not _path_is_excluded(os.path.join(root, d))]
    except Exception:
        pass


def _file_metadata_already_indexed(cur, file_path: str, modified: str, file_size: int) -> bool:
    try:
        cur.execute("SELECT id FROM file_index WHERE file_path=? AND modified=? AND file_size=? LIMIT 1", (file_path, modified, int(file_size)))
        return cur.fetchone() is not None
    except Exception:
        return False


def _insert_file_record_cur(cur, file_path, file_type, file_size, modified, sha256):
    cur.execute("""
        INSERT INTO file_index
        (file_path, file_type, file_size, modified, sha256, indexed_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (file_path, file_type, int(file_size), modified, sha256, datetime.datetime.utcnow().isoformat()))

def compute_sha256(filepath, block_size=65536, max_bytes=None):
    sha256 = hashlib.sha256()
    try:
        if max_bytes is None:
            max_bytes = DEFAULT_MAX_HASH_BYTES
        size = os.path.getsize(filepath)
        if max_bytes and size > int(max_bytes):
            # Avoid reading multi-GB archives/models during interactive runtime.
            return f"SKIPPED_SIZE_{size}"
        with open(filepath, 'rb') as f:
            for block in iter(lambda: f.read(block_size), b""):
                sha256.update(block)
        return sha256.hexdigest()
    except Exception as e:
        print(f"[Error] Could not compute SHA256 for {filepath}: {e}")
        return None

def file_already_indexed(file_path, sha256):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id FROM file_index WHERE file_path = ? AND sha256 = ?", (file_path, sha256))
    exists = cur.fetchone()
    conn.close()
    return exists is not None

def scan_filesystem_gui(selected_drive, selected_ext):
    print("[Indexer] Starting optimized GUI-based file scan...")
    drives = [selected_drive] if selected_drive != "ALL" else [part.mountpoint for part in psutil.disk_partitions(all=False) if "cdrom" not in part.opts and part.fstype]
    extensions = [selected_ext] if selected_ext != "ALL" else list(FILE_EXTENSIONS)
    processed = 0
    skipped = 0
    inserted = 0
    scan_started = time.monotonic()
    dirs_visited = 0

    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    cur = conn.cursor()
    try:
        for mount_point in drives:
            if processed >= DEFAULT_MAX_FILES_PER_SCAN:
                break
            for root, dirs, files in os.walk(mount_point, followlinks=False):
                dirs_visited += 1
                if dirs_visited > 2500 or time.monotonic() - scan_started > 30:
                    dirs[:] = []
                    break
                _prune_dirs_in_place(root, dirs)
                dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
                if _path_is_excluded(root):
                    continue
                for file in files:
                    if processed >= DEFAULT_MAX_FILES_PER_SCAN:
                        break
                    ext = os.path.splitext(file)[1].lower()
                    if ext not in extensions:
                        continue
                    full_path = os.path.join(root, file)
                    if _path_is_excluded(full_path):
                        skipped += 1
                        continue
                    try:
                        stat = os.stat(full_path)
                        file_size = int(stat.st_size)
                        modified = datetime.datetime.fromtimestamp(stat.st_mtime).isoformat()
                        processed += 1
                        if _file_metadata_already_indexed(cur, full_path, modified, file_size):
                            skipped += 1
                            continue
                        file_hash = compute_sha256(full_path)
                        if not file_hash:
                            skipped += 1
                            continue
                        cur.execute("SELECT 1 FROM file_index WHERE file_path=? AND sha256=? LIMIT 1",(full_path,file_hash))
                        if cur.fetchone() is None:
                            _insert_file_record_cur(cur, full_path, ext, file_size, modified, file_hash)
                            inserted += 1
                            if inserted % max(1, BATCH_COMMIT_SIZE) == 0:
                                conn.commit()
                        else:
                            skipped += 1
                    except Exception as e:
                        print(f"[Error] Indexing file {full_path}: {e}")
                if processed >= DEFAULT_MAX_FILES_PER_SCAN:
                    break
        conn.commit()
    finally:
        conn.close()
    print(f"[Indexer] File system scan complete. processed={processed}, inserted={inserted}, skipped={skipped}, cap={DEFAULT_MAX_FILES_PER_SCAN}")

def scan_registry():
    if winreg is None:
        print("[Indexer] Registry scan skipped: winreg unavailable on this platform.")
        return
    print("[Indexer] Starting registry scan...")
    # Scan original registry hives
    for root, base_path in REGISTRY_ROOTS:
        try:
            scan_registry_key(root, base_path, depth=0)
        except Exception as e:
            print(f"[Error] Scanning registry root {base_path}: {e}")

    # NEW: Scan for executable app paths from App Paths key
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths") as app_paths:
            for i in range(0, winreg.QueryInfoKey(app_paths)[0]):
                subkey = winreg.EnumKey(app_paths, i)
                subkey_path = fr"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{subkey}"
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey_path) as sub:
                        try:
                            value, _ = winreg.QueryValueEx(sub, None)
                            insert_registry_record("HKLM", subkey_path, "exe_path", value, "AppPath")
                        except FileNotFoundError:
                            pass
                except Exception as e:
                    print(f"[AppPaths] Failed subkey {subkey_path}: {e}")
    except Exception as e:
        print(f"[AppPaths] Could not scan App Paths: {e}")

    # NEW: Scan Uninstall keys for friendly app names
    uninstall_keys = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall")
    ]
    for root, path in uninstall_keys:
        try:
            with winreg.OpenKey(root, path) as uninstall_root:
                for i in range(winreg.QueryInfoKey(uninstall_root)[0]):
                    subkey = winreg.EnumKey(uninstall_root, i)
                    subkey_path = f"{path}\\{subkey}"
                    try:
                        with winreg.OpenKey(root, subkey_path) as app_key:
                            try:
                                display_name, _ = winreg.QueryValueEx(app_key, "DisplayName")
                                display_icon, _ = winreg.QueryValueEx(app_key, "DisplayIcon")
                                insert_registry_record(str(root), subkey_path, "friendly_name", display_name, "string")
                                insert_registry_record(str(root), subkey_path, "exe_path", display_icon, "string")
                            except FileNotFoundError:
                                continue
                    except Exception as e:
                        print(f"[Uninstall] Failed key {subkey_path}: {e}")
        except Exception as e:
            print(f"[Uninstall] Failed path {path}: {e}")

    print("[Indexer] Registry scan complete.")

def scan_registry_key(root, key_path, depth=0):
    if depth > MAX_REGISTRY_DEPTH:
        return
    if any(bad in key_path.lower() for bad in [".vob", ".ifo", ".bup", "video_ts"]):
        return
    try:
        with winreg.OpenKey(root, key_path) as key:
            for i in range(winreg.QueryInfoKey(key)[1]):
                try:
                    value_name, value_data, value_type = winreg.EnumValue(key, i)
                    insert_registry_record(str(root), key_path, value_name, value_data, str(value_type))
                except Exception as e:
                    print(f"[Error] Reading value in {key_path}: {e}")
            for j in range(winreg.QueryInfoKey(key)[0]):
                try:
                    subkey_name = winreg.EnumKey(key, j)
                    scan_registry_key(root, os.path.join(key_path, subkey_name), depth + 1)
                except Exception as e:
                    print(f"[Error] Subkey in {key_path}: {e}")
    except Exception as e:
        print(f"[Error] Opening key {key_path}: {e}")

def launch_indexer_gui():
    root = tk.Tk()
    root.title("SarahMemory Indexer v7.0 by Brian Baros")
    root.geometry("450x250")

    tk.Label(root, text="Select Drive:").pack(pady=5)
    drives = ["ALL"] + [part.mountpoint for part in psutil.disk_partitions(all=False) if "cdrom" not in part.opts and part.fstype]
    drive_var = tk.StringVar(value=drives[0])
    ttk.Combobox(root, textvariable=drive_var, values=drives).pack()

    tk.Label(root, text="Select File Type:").pack(pady=5)
    exts = ["ALL"] + sorted(FILE_EXTENSIONS)
    ext_var = tk.StringVar(value=exts[0])
    ttk.Combobox(root, textvariable=ext_var, values=exts).pack()

    registry_var = tk.BooleanVar(value=True)
    tk.Checkbutton(root, text="Include Registry Scan", variable=registry_var).pack(pady=5)

    def start_indexing():
        """
        Kick off the indexing process. Respect SAFE_MODE and LOCAL_ONLY_MODE flags so
        that heavy indexing does not occur during safe or local-only operation.
        """
        # If the system is in safe mode or local-only mode, skip indexing entirely
        try:
            if SAFE_MODE or LOCAL_ONLY_MODE:
                messagebox.showwarning(
                    "Indexing Disabled",
                    "System indexing is disabled while SAFE_MODE or LOCAL_ONLY_MODE is enabled."
                )
                return
        except Exception:
            # If flags are missing, proceed normally
            pass
        init_db()
        scan_filesystem_gui(drive_var.get(), ext_var.get())
        if registry_var.get():
            scan_registry()
        messagebox.showinfo("Indexing Complete", "System Indexing is complete!")

    tk.Button(root, text="START INDEXING", command=start_indexing).pack(pady=20)
    root.mainloop()

if __name__ == "__main__":
    launch_indexer_gui()

# ====================================================================
# END OF SarahMemorySystemIndexer.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemorySystemIndexer',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Unknown',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": [],
    "supported_missions": ['Conversation'],
    "supported_omega": ['Ω001'],
    "required_authority": ['Read'],
    "priority": 40,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemorySystemIndexer.py'},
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
        "component": 'SarahMemorySystemIndexer',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemorySystemIndexer', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---


# --- Incremental, explicitly approved visual directory catalog ---
# The existing system_index.db remains the owner. The catalog is separate from
# file_index/registry_index because images are observations, not verified facts.
def visual_library_connect():
    conn = sqlite3.connect(DB_PATH, timeout=5)
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS visual_roots(root TEXT PRIMARY KEY, updated REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS visual_dirs(root TEXT NOT NULL, path TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(root,path));
    CREATE TABLE IF NOT EXISTS visual_files(root TEXT NOT NULL,path TEXT NOT NULL,size INTEGER NOT NULL,modified INTEGER NOT NULL,sha TEXT,status TEXT NOT NULL,PRIMARY KEY(root,path));
    CREATE TABLE IF NOT EXISTS visual_content(sha TEXT PRIMARY KEY, observation TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS visual_terms(term TEXT NOT NULL,sha TEXT NOT NULL,PRIMARY KEY(term,sha));
    CREATE INDEX IF NOT EXISTS idx_visual_dirs_pending ON visual_dirs(root,done,path);
    CREATE INDEX IF NOT EXISTS idx_visual_files_hash ON visual_files(sha,root);
    CREATE INDEX IF NOT EXISTS idx_visual_terms_sha ON visual_terms(sha);
    """)
    return conn


def _visual_reparse(path):
    st=os.lstat(path)
    return os.path.islink(path) or bool(getattr(st,"st_file_attributes",0)&0x400)


def _visual_model_storage(path):
    model_root=getattr(config,"MODELS_DIR",None)
    if not model_root:return False
    try:
        a=os.path.normcase(os.path.realpath(path))
        b=os.path.normcase(os.path.realpath(model_root))
        return os.path.commonpath([a,b])==b
    except (OSError,ValueError):return False


def approved_visual_root(path):
    from pathlib import Path
    if not isinstance(path,str) or not path.strip() or len(path)>1024:
        raise ValueError("Select an absolute local image-library folder.")
    p=Path(path)
    if not p.is_absolute() or p.anchor.startswith(("\\\\","//")) or p==Path(p.anchor):
        raise ValueError("Select a specific local folder, not a drive or network share.")
    if not p.is_dir() or any(_visual_reparse(q) for q in [p,*p.parents]):
        raise ValueError("Unavailable folder or symbolic link/reparse point.")
    protected={"windows","program files","program files (x86)","programdata","appdata","system volume information","$recycle.bin","node_modules",".git",".ssh"}
    if any(q.lower() in protected for q in p.parts) or _visual_model_storage(p):
        raise ValueError("System, application, model and credential directories are excluded.")
    if os.name=="nt":
        import ctypes
        # Mapped network drives are not a local library even with a drive letter.
        if ctypes.windll.kernel32.GetDriveTypeW(str(p.anchor)) not in (2,3,5,6):
            raise ValueError("Select a local fixed, removable, optical or RAM drive.")
    return str(p.resolve(strict=True))


def visual_library_status():
    from contextlib import closing
    with closing(visual_library_connect()) as c:
        roots=[]
        for (root,) in c.execute("SELECT root FROM visual_roots ORDER BY updated DESC LIMIT 32"):
            dirs=c.execute("SELECT count(*),coalesce(sum(done),0) FROM visual_dirs WHERE root=?",(root,)).fetchone()
            rows=dict(c.execute("SELECT status,count(*) FROM visual_files WHERE root=? GROUP BY status",(root,)))
            kinds=dict(c.execute("""SELECT coalesce(json_extract(v.observation,'$.asset_kind'),'image'),count(*)
                FROM visual_files f JOIN visual_content v ON v.sha=f.sha WHERE f.root=? AND f.status IN ('observed','inventory')
                GROUP BY 1""",(root,)))
            unclassified=c.execute("""SELECT count(*) FROM visual_files f JOIN visual_content v ON v.sha=f.sha
                WHERE f.root=? AND f.status='observed' AND coalesce(json_extract(v.observation,'$.asset_kind'),'image')='image'
                AND NOT EXISTS(SELECT 1 FROM visual_terms t WHERE t.sha=f.sha)""",(root,)).fetchone()[0]
            roots.append({"root":root,"directories":dirs[0],"directories_done":dirs[1],"files":sum(rows.values()),
                          "observed":rows.get("observed",0),"inventory":rows.get("inventory",0),"skipped":rows.get("skipped",0),
                          "failed":rows.get("failed",0),"unclassified":unclassified,"asset_kinds":kinds})
        counts=dict(c.execute("SELECT coalesce(json_extract(observation,'$.asset_kind'),'image'),count(*) FROM visual_content GROUP BY 1"))
        return {"roots":roots,"unique_images":counts.get("image",0),"unique_assets":sum(counts.values()),"asset_kinds":counts}


def prepare_visual_library(path, *, rescan=False):
    from contextlib import closing
    root=approved_visual_root(path)
    with closing(visual_library_connect()) as c, c:
        if not c.execute("SELECT 1 FROM visual_roots WHERE root=?",(root,)).fetchone() and c.execute("SELECT count(*) FROM visual_roots").fetchone()[0]>=32:
            raise ValueError("Visual root capacity reached.")
        c.execute("INSERT INTO visual_roots VALUES (?,?) ON CONFLICT(root) DO UPDATE SET updated=excluded.updated",(root,time.time()))
        c.execute("INSERT OR IGNORE INTO visual_dirs VALUES (?,?,0)",(root,root))
        if rescan:
            c.execute("UPDATE visual_dirs SET done=0 WHERE root=?",(root,))
    return root


def run_visual_library(root, stop, observe, admit, release, *, pause_seconds=.2, max_files=1000000, retry_unclassified=False):
    """Checkpoint at each file and directory. Reopening an interrupted folder
    skips unchanged files; no original is copied or modified. Explicitly
    approved root only, no registry, no network and no model download."""
    import json
    from pathlib import Path
    from contextlib import closing
    root=approved_visual_root(root)
    from SarahMemorySystemLearn import VISUAL_ASSET_EXTENSIONS
    extensions=VISUAL_ASSET_EXTENSIONS
    protected={"windows","program files","program files (x86)","programdata","appdata","system volume information","$recycle.bin",".ssh"}
    def within(path):
        return os.path.commonpath([root,str(Path(path).resolve(strict=True))])==root
    with closing(visual_library_connect()) as c:
        if not c.execute("SELECT 1 FROM visual_roots WHERE root=?",(root,)).fetchone():raise ValueError("Unapproved root.")
        count=c.execute("SELECT count(*) FROM visual_files WHERE root=?",(root,)).fetchone()[0]
        while not stop.is_set():
            row=c.execute("SELECT path FROM visual_dirs WHERE root=? AND done=0 ORDER BY path LIMIT 1",(root,)).fetchone()
            if not row:return "complete"
            directory=row[0]
            try:
                if not within(directory) or _visual_reparse(directory):raise OSError("Untrusted directory")
                with os.scandir(directory) as it:
                    for i,e in enumerate(it):
                        if i%64==0:stop.wait(.015)
                        if stop.is_set():return "paused"
                        try:
                            if _visual_reparse(e.path) or not within(e.path):continue
                            if e.is_dir(follow_symlinks=False):
                                if e.name.lower() not in (EXCLUDED_DIR_NAMES-{"models","dist","build","archive","backup","backups"})|protected and not _visual_model_storage(e.path):
                                    with c:c.execute("INSERT OR IGNORE INTO visual_dirs VALUES (?,?,0)",(root,e.path))
                                continue
                            if not e.is_file(follow_symlinks=False) or Path(e.name).suffix.lower() not in extensions:continue
                            st=e.stat(follow_symlinks=False)
                            old=c.execute("SELECT size,modified,status,sha FROM visual_files WHERE root=? AND path=?",(root,e.path)).fetchone()
                            if old and old[:2]==(st.st_size,st.st_mtime_ns) and old[2]!="failed":
                                if not retry_unclassified or old[2] not in ("observed","inventory"):continue
                                prior_data=c.execute("SELECT observation FROM visual_content WHERE sha=?",(old[3],)).fetchone()
                                if prior_data:
                                    v=json.loads(prior_data[0])
                                    stale=v.get("observation_version")!=2 or (v.get("asset_kind")=="image" and not (v.get("subjects") or v.get("caption_terms")))
                                    if not stale:continue
                            if not old and count>=max_files:return "capacity"
                            token=None
                            while not stop.is_set() and token is None:
                                token=admit()
                                if token is None:stop.wait(.5)
                            if token is None:return "paused"
                            sha=None;status="skipped"
                            try:
                                if st.st_size>0:
                                    # Only this operator-selected image study path reads large originals.
                                    # Keep background hashing interruptible between bounded reads.
                                    digest=hashlib.sha256()
                                    with open(e.path,"rb") as image_source:
                                        for block_index,block in enumerate(iter(lambda:image_source.read(1024*1024),b"")):
                                            if stop.is_set():return "paused"
                                            digest.update(block)
                                            if block_index%32==31 and stop.wait(.025):return "paused"
                                    sha=digest.hexdigest()
                                    if not sha or len(sha)!=64:raise ValueError("hash unavailable")
                                    prior=c.execute("SELECT observation FROM visual_content WHERE sha=?",(sha,)).fetchone()
                                    prior_obs=json.loads(prior[0]) if prior else {}
                                    enrich=bool(prior and retry_unclassified and (prior_obs.get("observation_version")!=2 or
                                        (prior_obs.get("asset_kind")=="image" and not (prior_obs.get("subjects") or prior_obs.get("caption_terms")))))
                                    obs=observe(e.path) if not prior or enrich else None
                                    after=os.stat(e.path,follow_symlinks=False)
                                    if (after.st_size,after.st_mtime_ns)!=(st.st_size,st.st_mtime_ns):continue
                                    if obs is None and not prior:raise ValueError("missing observation")
                                    if obs is not None:
                                        encoded=json.dumps(obs,ensure_ascii=True,separators=(",",":"))
                                        if len(encoded)>16384:raise ValueError("observation too large")
                                        with c:
                                            c.execute("INSERT INTO visual_content VALUES (?,?) ON CONFLICT(sha) DO UPDATE SET observation=excluded.observation",(sha,encoded))
                                            c.execute("DELETE FROM visual_terms WHERE sha=?",(sha,))
                                            c.executemany("INSERT OR IGNORE INTO visual_terms VALUES (?,?)",
                                                [(term,sha) for term in (obs.get("subjects",[])[:32]+obs.get("caption_terms",[])[:32])])
                                    status="inventory" if (obs if obs is not None else prior_obs).get("analysis_level")=="inventory_only" else "observed"
                            except Exception:status="failed"
                            finally:release(token)
                            with c:c.execute("INSERT OR REPLACE INTO visual_files VALUES (?,?,?,?,?,?)",(root,e.path,st.st_size,st.st_mtime_ns,sha,status))
                            if not old:count+=1
                            stop.wait(pause_seconds)
                        except OSError:continue
            except OSError:
                # Leave unavailable root or directory pending for an explicit retry.
                return "directory_unavailable"
            with c:c.execute("UPDATE visual_dirs SET done=1 WHERE root=? AND path=?",(root,directory))
    return "paused"


def search_visual_library(terms):
    """Bounded retrieval of actual model observations. Never return paths or
    private pixels to a generation request; text labels remain candidates."""
    from contextlib import closing
    import re
    terms=sorted(set(t.lower() for t in terms if isinstance(t,str) and re.fullmatch(r"[A-Za-z0-9 -]{1,64}",t)))[:16]
    if not terms or not os.path.isfile(DB_PATH):return None
    hits={}
    with closing(visual_library_connect()) as c:
        for term in terms:
            for sha,path,root,size,modified,encoded in c.execute("SELECT t.sha,f.path,f.root,f.size,f.modified,v.observation FROM visual_terms t JOIN visual_files f ON f.sha=t.sha JOIN visual_content v ON v.sha=t.sha WHERE t.term=? AND f.status='observed' ORDER BY t.sha LIMIT 12",(term,)):
                try:
                    if os.path.commonpath([root,os.path.realpath(path)])!=root or _visual_reparse(path):continue
                    st=os.stat(path)
                    if (st.st_size,st.st_mtime_ns)!=(size,modified):continue
                    import json
                    rec=json.loads(encoded)
                    detected=term in rec.get("subjects",[])
                    hit=hits.setdefault(sha,{"sha256":sha,"observed_subjects":[],"caption_candidates":[],
                        "source":"approved_directory_caption_candidate","visual_features":{k:rec[k] for k in ("palette","detail","contrast_red_channel","average_rgb","dimensions") if k in rec},
                        "semantic_verified":False})
                    key="observed_subjects" if detected else "caption_candidates"
                    if term not in hit[key]:hit[key].append(term)
                    if detected:hit["source"]="approved_directory_model_observation"
                except (OSError,ValueError,TypeError,KeyError):continue
    ranked=sorted(hits.values(),key=lambda h:(-(2*len(h["observed_subjects"])+len(h["caption_candidates"])),h["sha256"]))[:3]
    if not ranked:return None
    return {**ranked[0],"related_observations":ranked,"retrieval_scope":"bounded_feature_evidence","training_authority":False}


def list_visual_asset_observations(offset=0, limit=20):
    from contextlib import closing
    import json
    if type(offset) is not int or type(limit) is not int or offset<0 or not 1<=limit<=50:
        raise ValueError("invalid_asset_page")
    with closing(visual_library_connect()) as c:
        rows=list(c.execute("""SELECT v.sha,v.observation,f.path FROM visual_content v
            JOIN visual_files f ON f.rowid=(SELECT min(x.rowid) FROM visual_files x WHERE x.sha=v.sha AND x.status IN ('observed','inventory'))
            ORDER BY v.rowid DESC LIMIT ? OFFSET ?""",(limit+1,offset)))
        return {"items":[{"sha256":sha,"name":os.path.basename(path),"observation":json.loads(obs)} for sha,obs,path in rows[:limit]],
                "next_offset":offset+limit if len(rows)>limit else None}
