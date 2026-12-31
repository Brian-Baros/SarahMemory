"""--==The SarahMemory Project==--
File: SarahMemorySystemLearn.py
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
# ROLE = "learning_engine"
# CATEGORY = "indexed_learning"
# USER_FACING = True
# UI_EXPOSURE = "direct_screen_candidate"
# DEPLOYMENT_TARGET = "classic_ui"
# API_DOMAIN = "data_memory"
# HARDWARE_DOMAIN = "filesystem_gpu_optional"
# INTERNAL_ONLY = False
# CAPABILITY_NAME = "system_learn"
# FAMILY = "learning"
# GOVERNANCE_LEVEL = "bounded"
# AUTONOMOUS_SAFE = False
# FRONTEND_CANDIDATE = True
# ADDON_CANDIDATE = False
# DRIVER_CANDIDATE = False
# RELEASE_PHASE = "ALPHA"
# RELEASE_TRACK = "developer"
# VALIDATION_DATE = "2026-11-01"
# VALIDATION_TIME = "10:11:54"
# PROJECT_SECTION = "SarahMemory AiOS Governed Cognitive Runtime"
# STRUCTURAL_MARKER = "from __future__ import annotations"
# NOTES = "Indexed learning and dataset-ingestion engine with Tk GUI, text/media extraction, vectorization hooks, external dataset import, and database learning flows."
# --- SARAHMETA END ---

import sys
import os
import sqlite3
import datetime
import hashlib
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
try:
    import spacy
except Exception:
    spacy = None
try:
    from langdetect import detect
except Exception:
    def detect(text):
        # Optional dependency fallback: do not kill SystemLearn import.
        # Treat non-empty text as acceptable for bounded local learning filters.
        return 'en' if str(text or '').strip() else 'unknown'
try:
    from docx import Document as DocxDocument
except Exception:
    DocxDocument = None
try:
    import PyPDF2
except Exception:
    PyPDF2 = None
import subprocess
import threading
import importlib
import SarahMemoryAdvCU
# Import-time reload disabled; preserve existing AdvCU runtime state
import SarahMemoryGlobals as config
from SarahMemoryGlobals import DATASETS_DIR, TOOLS_DIR  # content = extract_text(...)
from SarahMemoryAdvCU import classify_intent
from SarahMemoryAdaptive import advanced_emotional_learning
from SarahMemoryWebSYM import WebSemanticSynthesizer
from SarahMemoryFacialRecognition import add_vector

# ---------------------------------------------------------------------------
# Import safe/offline flags. If not available, provide sane defaults.
# These flags control network and safety posture. LOCAL_ONLY_MODE means
# no cloud/API/model download. It must NOT disable local datasets or local
# vector readiness when LOCAL_DATA_ENABLED=True.
try:
    from SarahMemoryGlobals import SAFE_MODE, LOCAL_ONLY_MODE, is_offline  # type: ignore
except Exception:
    SAFE_MODE = False
    LOCAL_ONLY_MODE = False
    def is_offline() -> bool:
        return False

# Learning state is owned by the current runtime; do not reset on import
# Initialize FAISS and SentenceTransformer
from SarahMemoryGlobals import MODEL_CONFIG, MULTI_MODEL

def get_active_sentence_model():
    """
    Resolver-driven embedding model selector for learning/vectorization.
    - No hardcoded model IDs here; model catalog lives in SarahMemoryGlobals.py.
    - POOR tier with no user overrides => LiteEmbedder (core-only, deterministic).
    - LOCAL_ONLY/SAFE/offline => local-only load attempts, else LiteEmbedder.
    """
    class _LiteEmbedder:
        def encode(self, text, convert_to_tensor=False):
            import hashlib
            import numpy as np
            h = hashlib.sha1((text or "").encode("utf-8")).digest()
            v = np.frombuffer(h * 6, dtype=np.uint8)[:384].astype("float32")
            return v

    offline = bool(
        SAFE_MODE or
        LOCAL_ONLY_MODE or
        is_offline() or
        os.getenv("HF_HUB_OFFLINE") == "1" or
        os.getenv("TRANSFORMERS_OFFLINE") == "1"
    )

    # Preferred: Globals resolver
    candidates = []
    try:
        if hasattr(config, "resolve_model") and callable(getattr(config, "resolve_model")):
            res = config.resolve_model("embeddings", text="", meta=None, models_dir=getattr(config, "MODELS_DIR", None)) or {}
            selected = res.get("selected")
            fallbacks = res.get("fallbacks") or []
            candidates = [c for c in ([selected] + list(fallbacks)) if c]
            if res.get("tier_rating") == "Poor" and res.get("source") == "none":
                candidates = []
    except Exception:
        candidates = []

    # Legacy: MULTI_MODEL + MODEL_CONFIG (back-compat), but still NO hardcoded fallback
    if not candidates and MULTI_MODEL and isinstance(MODEL_CONFIG, dict):
        try:
            for model_name, enabled in MODEL_CONFIG.items():
                if not enabled:
                    continue
                try:
                    repo = config.resolve_model_repo(model_name) if hasattr(config, "resolve_model_repo") else model_name
                except Exception:
                    repo = model_name
                if repo and repo not in candidates:
                    candidates.append(repo)
        except Exception:
            pass

    if not candidates:
        return _LiteEmbedder()

    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return _LiteEmbedder()

    for repo in candidates:
        try:
            return SentenceTransformer(repo, local_files_only=bool(offline))
        except Exception as e:
            print(f"[MODEL LOAD ERROR] {repo} failed: {e}")

    return _LiteEmbedder()

# Enterprise v9.1.0a: heavy embedding/FAISS initialization is explicit, never import-time.
model = None
vector_index = None

# GUI CONFIGURATION
FILETYPE_GROUPS = {
    "doc/docx": ['.doc', '.docx'],
    "pdf": ['.pdf'],
    "text": ['.txt', '.md', '.csv', '.json', '.xml', '.yaml', '.yml'],
    "images": ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'],
    "audio": ['.mp3', '.wav', '.ogg', '.flac', '.m4a'],
    "video": ['.mp4', '.mkv', '.mov', '.avi'],
    "code": ['.py', '.ipynb', '.js', '.html', '.css', '.php', '.asp', '.bat', '.sh', '.sql'],
    "odt": ['.odt']
}
def memory_autocorrect():
    """
    Scans system logs and learning cache for flagged or low-confidence entries
    and fixes them by updating the override intent cache for future accuracy.
    """
    import json

    override_path = os.path.join(DATASETS_DIR, "intent_override_cache.json")
    cache = {}
    if os.path.exists(override_path):
        try:
            with open(override_path, "r") as f:
                cache = json.load(f)
        except:
            cache = {}

    qa_path = os.path.join(DATASETS_DIR, "functions.db")
    import sqlite3
    conn = sqlite3.connect(qa_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, query, ai_answer, hit_score FROM qa_cache")
    updates = 0

    for row in cursor.fetchall():
        qa_id, query, answer, hit_score = row
        if hit_score <= 0:
            new_intent = classify_intent(query)
            if query not in cache:
                cache[query] = new_intent
                updates += 1

    with open(override_path, "w") as f:
        json.dump(cache, f, indent=4)

    conn.close()
    print(f"🧠 Autocorrected and cached {updates} misclassified intents.")
    return updates


# ---------------------------------------------------------------------------
# Process files
# ---------------------------------------------------------------------------
def process_files(files, use_mammoth=True, use_antiword=True, learn_registry=False):
    log(f"📁 Processing {len(files)} files from index...")
    previous_learning_state = bool(getattr(config, "LEARNING_PHASE_ACTIVE", False))
    config.LEARNING_PHASE_ACTIVE = True
    total = 0
    try:
        for file_path, file_type in files:
            if _path_is_excluded(file_path):
                continue
            if not os.path.exists(file_path):
                continue
            # Call extract_text with proper flags
            content = extract_text(file_path, use_mammoth=use_mammoth, use_antiword=use_antiword)
            if not content and not file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            if content and not is_clean_content(content):
                log(f"🧹 Skipped low-quality or non-English content: {file_path}")
                continue
            category = categorize_text_by_path_or_content(file_path, content or "")
            if not entry_already_learned(category, content or "", file_path):
                if insert_to_database(category, content or "", filepath=file_path,user_consented=True):
                    total += 1
                    log(f"✅ {file_path} => {category}")
        log(f"✅ Completed processing {total} files.")
        return total
    finally:
        config.LEARNING_PHASE_ACTIVE = previous_learning_state

# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
PARSERS = []  # Disabled due to Mammoth/Antiword deprecation
# GUI window
class LearnGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SarahMemory Learning Module")
        self.geometry("800x650")

        drives = sorted({os.path.splitdrive(fp)[0] for fp, _ in read_index_db()[0] if os.path.splitdrive(fp)[0]})
        self.selected_drive = tk.StringVar(value="ALL")
        drive_frame = tk.Frame(self)
        drive_frame.pack(pady=5)
        ttk.Label(drive_frame, text="Select Drive to Learn From:").pack(side="left")
        self.drive_menu = ttk.Combobox(drive_frame, textvariable=self.selected_drive, values=["ALL"] + drives)
        self.drive_menu.pack(side="left")



        self.filetypes = { ext: tk.BooleanVar() for ext in [
            '.doc', '.docx', '.pdf', '.txt', '.jpg', '.png', '.mp3', '.wav',
            '.mp4', '.md', '.csv', '.json', '.xml', '.yaml', '.yml', '.odt',
            '.jpeg', '.bmp', '.tif', '.tiff', '.ogg', '.flac', '.m4a',
            '.mkv', '.mov', '.avi', '.py', '.ipynb', '.js', '.html', '.css',
            '.php', '.asp', '.bat', '.sh', '.sql'
        ]}
        self.mammoth_enabled = tk.BooleanVar(value=True)
        self.antiword_enabled = tk.BooleanVar(value=True)
        self.registry_enabled = tk.BooleanVar(value=False)
        self.init_gui()

    def init_gui(self):
        frame = tk.Frame(self)
        frame.pack(pady=10)

        ttk.Label(frame, text="Select File Types to Learn From:").pack()
        types_frame = tk.Frame(frame)
        types_frame.pack()

        for idx, (ext, var) in enumerate(self.filetypes.items()):
            cb = ttk.Checkbutton(types_frame, text=ext, variable=var)
            cb.grid(row=idx//6, column=idx % 6, sticky='w')

        options = tk.Frame(frame)
        options.pack(pady=10)
        ttk.Checkbutton(options, text="Use Mammoth", variable=self.mammoth_enabled).pack(side="left")
        ttk.Checkbutton(options, text="Use Antiword", variable=self.antiword_enabled).pack(side="left")
        ttk.Checkbutton(options, text="Learn Registry", variable=self.registry_enabled).pack(side="left")

        action_frame = tk.Frame(frame)
        action_frame.pack(pady=10)
        ttk.Button(action_frame, text="Learn From Indexed Files", command=self.start_indexed_learning).pack(side="left", padx=10)
        ttk.Button(action_frame, text="Browse and Learn Single File", command=self.learn_single_file).pack(side="left", padx=10)
        ttk.Button(action_frame, text="Import Dataset (.db/.csv/.xml)", command=self.import_external_dataset).pack(side="left", padx=10)

        self.console = scrolledtext.ScrolledText(self, wrap=tk.WORD, height=20)
        self.console.pack(fill="both", expand=True)

    # -------------------------------------------------------------------
    # Import/absorb external dataset methods. These methods were originally
    # nested inside a procedural launch_learning_gui() definition, but have
    # been moved into the class for proper usage via self.absorb_*.
    # -------------------------------------------------------------------
    def absorb_sqlite(self, filepath):
        """Import all tables from an external SQLite database into the learning db."""
        try:
            ext_conn = sqlite3.connect(filepath)
            ext_cursor = ext_conn.cursor()
            ext_cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = ext_cursor.fetchall()
            for (table,) in tables:
                try:
                    ext_cursor.execute(f"SELECT * FROM {table}")
                    rows = ext_cursor.fetchall()
                    col_names = [desc[0] for desc in ext_cursor.description]
                    for row in rows:
                        row_dict = dict(zip(col_names, row))
                        content = " ".join(str(v) for v in row_dict.values())
                        if content.strip():
                            category = categorize_text_by_path_or_content(filepath, content)
                            insert_to_database(category, content, filepath,user_consented=True)
                except Exception as table_error:
                    self.print_console(f"⚠️ Skipped table '{table}': {table_error}")
            ext_conn.close()
        except Exception as e:
            self.print_console(f"❌ SQLite import error: {e}")

    def absorb_csv(self, filepath):
        """Import rows from a CSV file into the learning db."""
        try:
            import csv
            with open(filepath, newline='', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    content = " ".join(str(v) for v in row.values())
                    if content.strip():
                        category = categorize_text_by_path_or_content(filepath, content)
                        insert_to_database(category, content, filepath,user_consented=True)
        except Exception as e:
            self.print_console(f"❌ CSV import error: {e}")

    def absorb_json(self, filepath):
        """Import entries from a JSON file into the learning db."""
        try:
            import json
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                entries = [data]
            elif isinstance(data, list):
                entries = data
            else:
                self.print_console("⚠️ Unrecognized JSON structure.")
                return
            for entry in entries:
                if isinstance(entry, dict):
                    content = " ".join(str(v) for v in entry.values())
                    if content.strip():
                        category = categorize_text_by_path_or_content(filepath, content)
                        insert_to_database(category, content, filepath,user_consented=True)
        except Exception as e:
            self.print_console(f"❌ JSON import error: {e}")

    def absorb_excel(self, filepath):
        """Import rows from an Excel file into the learning db."""
        try:
            import pandas as pd
            df = pd.read_excel(filepath)
            for _, row in df.iterrows():
                content = " ".join(str(v) for v in row.values)
                if content.strip():
                    category = categorize_text_by_path_or_content(filepath, content)
                    insert_to_database(category, content, filepath,user_consented=True)
        except Exception as e:
            self.print_console(f"❌ Excel import error: {e}")

    def absorb_xml(self, filepath):
        """Import text elements from an XML file into the learning db."""
        try:
            import xml.etree.ElementTree as ET
            tree = ET.parse(filepath)
            root = tree.getroot()
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    content = elem.text.strip()
                    category = categorize_text_by_path_or_content(filepath, content)
                    insert_to_database(category, content, filepath,user_consented=True)
        except Exception as e:
            self.print_console(f"❌ XML import error: {e}")

    def import_external_dataset(self):
        filepath = filedialog.askopenfilename(filetypes=[("Data Files", "*.db *.csv *.xml *.json *.xlsx")])
        if not filepath:
            return
        try:
            if filepath.endswith(".db"):
                self.print_console(f"🧠 Importing database: {filepath}")
                self.absorb_sqlite(filepath)
            elif filepath.endswith(".csv"):
                self.print_console(f"🧠 Importing CSV: {filepath}")
                self.absorb_csv(filepath)
            elif filepath.endswith(".json"):
                self.print_console(f"🧠 Importing JSON: {filepath}")
                self.absorb_json(filepath)
            elif filepath.endswith(".xlsx"):
                self.print_console(f"🧠 Importing Excel: {filepath}")
                self.absorb_excel(filepath)
            elif filepath.endswith(".xml"):
                self.print_console(f"🧠 Importing XML: {filepath}")
                self.absorb_xml(filepath)
        except Exception as e:
            self.print_console(f"❌ Import failed: {e}")

    def print_console(self, msg):
        self.console.insert(tk.END, msg + "\n")
        self.console.see(tk.END)

    def start_indexed_learning(self):
        from SarahMemorySystemLearn import read_index_db
        files, registry = read_index_db()
        selected_exts = [ext for ext, var in self.filetypes.items() if var.get()]
        drive = self.selected_drive.get()
        if drive != "ALL":
            files = [(f, t) for f, t in files if f.upper().startswith(drive.upper())]
        filtered = [(f, t) for f, t in files if os.path.splitext(f)[1].lower() in selected_exts]
        self.print_console(f"Processing {len(filtered)} files from drive {drive}...")
        process_files(filtered, use_mammoth=self.mammoth_enabled.get(),
                      use_antiword=self.antiword_enabled.get(),
                      learn_registry=self.registry_enabled.get())
        self.print_console("✅ Finished Learning From Indexed Files.")

    def process_indexed_files(self, exts):
        from SarahMemorySystemLearn import read_index_db, process_files
        files, registry = read_index_db()
        filtered = [(path, typ) for path, typ in files if os.path.splitext(path)[1].lower() in exts]
        self.print_console(f"Processing {len(filtered)} files...")
        process_files(filtered, use_mammoth=self.mammoth_enabled.get(), use_antiword=self.antiword_enabled.get(), learn_registry=self.registry_enabled.get())
        self.print_console("✅ Finished Learning From Indexed Files.")

    def learn_single_file(self):
        path = filedialog.askopenfilename()
        if not path:
            return
        from SarahMemorySystemLearn import extract_text, categorize_text_by_path_or_content, entry_already_learned, insert_to_database
        ext = os.path.splitext(path)[1].lower()
        content = extract_text(path, use_mammoth=self.mammoth_enabled.get(), use_antiword=self.antiword_enabled.get())
        if not content:
            self.print_console(f"❌ Unable to extract from: {path}")
            return
        category = categorize_text_by_path_or_content(path, content)
        if not entry_already_learned(category, content, path):
            accepted=insert_to_database(category, content, path,user_consented=True)
            self.print_console(f"Review record retained: {path}" if accepted else f"Review retention declined: {path}")
        else:
            self.print_console(f"⏭️ Skipped already-learned file: {path}")

log_console = None

def launch_learning_gui():
    gui = LearnGUI()
    gui.mainloop()

def get_available_drives():
    drives = set()
    if os.path.exists(INDEX_DB):
        conn = sqlite3.connect(INDEX_DB)
        cur = conn.cursor()
        cur.execute("SELECT file_path FROM file_index")
        for (fp,) in cur.fetchall():
            root = os.path.splitdrive(fp)[0]
            if root:
                drives.add(root)
        conn.close()
    return sorted(drives)

# # Define antiword path globally from tools directory
ANTIWORD_PATH = os.path.join(TOOLS_DIR, "antiword", "antiword.exe")

class _SystemLearnBlankNLP:
    max_length = 1000000000
    def __call__(self, text):
        class _Doc:
            ents = []
            def __iter__(self):
                return iter([])
        return _Doc()

# NLP runtime is resolved only by explicit extraction.
nlp = _SystemLearnBlankNLP()
nlp.max_length = 1_000_000

def _systemlearn_get_nlp():
    global nlp
    if isinstance(nlp, _SystemLearnBlankNLP) and spacy is not None:
        try:
            nlp = spacy.load('en_core_web_sm')
            nlp.max_length = 1_000_000
        except Exception:
            pass
    return nlp
# DB Paths
PERSONALITY_DB = os.path.join(config.DATASETS_DIR, "personality1.db")
FUNCTIONS_DB = os.path.join(DATASETS_DIR, "functions.db")
SOFTWARE_DB = os.path.join(DATASETS_DIR, "software.db")
PROGRAMMING_DB = os.path.join(DATASETS_DIR, "programming.db")
AVATAR_DB = os.path.join(DATASETS_DIR, "avatar.db")
SYSTEM_LOGS_DB = os.path.join(DATASETS_DIR, "system_logs.db")
INDEX_DB = os.path.join(DATASETS_DIR, "system_index.db")


# ---------------------------------------------------------------------------
# Helper functions, logging, and database operations
# ---------------------------------------------------------------------------
def log(msg):
    timestamp = datetime.datetime.now().isoformat()
    print(f"[{timestamp}] {msg}")
    try:
        os.makedirs(DATASETS_DIR, exist_ok=True)
    except Exception:
        pass
    try:
        conn = sqlite3.connect(os.path.join(DATASETS_DIR, "system_logs.db"))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                level TEXT,
                source TEXT,
                message TEXT
            )
        """)
        conn.execute("""
            INSERT INTO logs (timestamp, level, source, message)
            VALUES (?, ?, ?, ?)
        """, (timestamp, "INFO", "SystemLearn", msg))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[LogError] Failed to log to system_logs.db: {e}")
# --- VECTOR INDEX PERSISTENCE CHECK ---
VECTOR_INDEX_PATH = os.path.join(DATASETS_DIR, "vectors.index")
VECTOR_HASH_PATH = os.path.join(DATASETS_DIR, "vector_hash.md5")
FORCE_REBUILD = False

# Runtime optimization / anti-thrash guardrails.  SystemLearn can still be run
# manually, but import/boot must not recursively hash or learn from the virtual
# environment, package cache, logs, model files, or other volatile runtime paths.
SYSTEMLEARN_EXCLUDED_DIR_NAMES = {
    "__pycache__", ".git", ".venv", "venv", "env", "site-packages",
    "node_modules", "logs", "cache", "tmp", "temp", "backups", "backup",
    "archive", "models", "model_cache", ".cache", "dist", "build",
}
SYSTEMLEARN_EXCLUDED_PATH_PARTS = {
    os.sep + ".venv" + os.sep, os.sep + "venv" + os.sep,
    os.sep + "site-packages" + os.sep, os.sep + "node_modules" + os.sep,
    os.sep + "__pycache__" + os.sep, os.sep + "data" + os.sep + "logs" + os.sep,
    os.sep + "data" + os.sep + "cache" + os.sep, os.sep + "data" + os.sep + "runtime" + os.sep,
    os.sep + "data" + os.sep + "models" + os.sep,
}
SYSTEMLEARN_MAX_HASH_BYTES = int(os.getenv("SARAH_SYSTEMLEARN_MAX_HASH_BYTES", str(16 * 1024 * 1024)) or (16 * 1024 * 1024))
SYSTEMLEARN_MAX_HASH_FILES = int(os.getenv("SARAH_SYSTEMLEARN_MAX_HASH_FILES", "2500") or 2500)
SYSTEMLEARN_MAX_FILES_PER_RUN = int(os.getenv("SARAH_SYSTEMLEARN_MAX_FILES_PER_RUN", "1000") or 1000)

def _env_truthy(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")

def _systemlearn_import_vector_check_enabled() -> bool:
    return bool(
        _env_truthy("SARAH_SYSTEMLEARN_VECTOR_CHECK_ON_IMPORT", False)
        or bool(getattr(config, "SYSTEMLEARN_VECTOR_CHECK_ON_IMPORT", False))
    )

def _norm_path_for_exclusion(path: str) -> str:
    try:
        return os.path.abspath(str(path or "")).replace("/", os.sep).lower()
    except Exception:
        return str(path or "").replace("/", os.sep).lower()

def _path_is_excluded(path: str) -> bool:
    p = _norm_path_for_exclusion(path)
    if not p:
        return False
    parts = set([x.lower() for x in p.split(os.sep) if x])
    if parts.intersection(SYSTEMLEARN_EXCLUDED_DIR_NAMES):
        return True
    wrapped = os.sep + p.strip(os.sep) + os.sep
    return any(part in wrapped for part in SYSTEMLEARN_EXCLUDED_PATH_PARTS)

def _prune_dirs_in_place(root: str, dirs: list) -> None:
    try:
        dirs[:] = [d for d in dirs if str(d).lower() not in SYSTEMLEARN_EXCLUDED_DIR_NAMES and not _path_is_excluded(os.path.join(root, d))]
    except Exception:
        pass

def compute_dataset_hash(directory):
    hash_md5 = hashlib.md5()
    files_seen = 0
    for root, dirs, files in os.walk(directory):
        _prune_dirs_in_place(root, dirs)
        if _path_is_excluded(root):
            continue
        for name in sorted(files):
            path = os.path.join(root, name)
            if _path_is_excluded(path):
                continue
            try:
                if os.path.getsize(path) > SYSTEMLEARN_MAX_HASH_BYTES:
                    continue
            except Exception:
                continue
            try:
                with open(path, 'rb') as f:
                    while chunk := f.read(8192):
                        hash_md5.update(chunk)
                files_seen += 1
                if files_seen >= SYSTEMLEARN_MAX_HASH_FILES:
                    break
            except Exception:
                continue
        if files_seen >= SYSTEMLEARN_MAX_HASH_FILES:
            break
    hash_md5.update(str(files_seen).encode("ascii", errors="ignore"))
    return hash_md5.hexdigest()

def _run_vector_index_import_check() -> None:
    # This function is intentionally opt-in. Normal boot/import must not trigger
    # vector rebuilds or whole-dataset hashing.
    if os.path.exists(VECTOR_INDEX_PATH) and not FORCE_REBUILD:
        current_hash = compute_dataset_hash(DATASETS_DIR)
        if os.path.exists(VECTOR_HASH_PATH):
            with open(VECTOR_HASH_PATH, 'r') as f:
                cached_hash = f.read().strip()
            if current_hash == cached_hash:
                log("✅ Vector index and dataset hash match. Skipping vector rebuild.")
                return
        with open(VECTOR_HASH_PATH, 'w') as f:
            f.write(current_hash)
    else:
        log("⚠️ Vector index missing or rebuild forced. Manual/on-demand vector rebuild required; boot/import will not rebuild automatically.")

if _systemlearn_import_vector_check_enabled():
    _run_vector_index_import_check()
# Index reader
# ⬇️ NEW FUNCTION: Extract named entities from document

def extract_named_entities(text):
    doc = _systemlearn_get_nlp()(str(text)[:1_000_000])
    return [(ent.text, ent.label_) for ent in doc.ents if ent.label_ in ["PERSON", "GPE", "ORG"]]

# ⬇️ NEW FUNCTION: Detect language of content

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

# ⬇️ NEW FUNCTION: Extract metadata from PDFs and DOCX

def extract_doc_metadata(file_path):
    try:
        if file_path.endswith(".pdf"):
            if PyPDF2 is None:
                return {}
            with open(file_path, "rb") as f:
                pdf = PyPDF2.PdfReader(f)
                meta = pdf.metadata
                return {
                    "created": str(meta.get('/CreationDate', '')),
                    "author": meta.get('/Author', '')
                }
        elif file_path.endswith(".docx"):
            if DocxDocument is None:
                return {}
            doc = DocxDocument(file_path)
            core_props = doc.core_properties
            return {
                "created": str(core_props.created),
                "author": str(core_props.author)
            }
    except Exception as e:
        print(f"[ExtractDocMetadataError] {file_path}: {e}")
    return {}

def extract_text(file_path, use_mammoth=True, use_antiword=True):
    text = ""
    if _path_is_excluded(file_path):
        return ""
    try:
        if os.path.islink(file_path) or _path_is_excluded(file_path) or os.path.getsize(file_path)>32*1024*1024:
            return ""
        if file_path.lower().endswith(".docx"):
            import zipfile
            with zipfile.ZipFile(file_path) as archive:
                if len(archive.infolist())>2048 or sum(item.file_size for item in archive.infolist())>64*1024*1024:return ""
            from docx import Document
            doc = Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        elif file_path.lower().endswith(".pdf"):
            import PyPDF2
            with open(file_path, "rb") as f:
                pdf = PyPDF2.PdfReader(f)
                if len(pdf.pages)>256:return ""
                for page in pdf.pages:
                    text += page.extract_text() or ""
                    if len(text)>262144:return ""
        elif file_path.lower().endswith(".doc"):
            # Try Mammoth if enabled
            if use_mammoth:
                try:
                    import mammoth
                    with open(file_path, "rb") as doc_file:
                        result = mammoth.convert_to_text(doc_file)
                    text = result.value
                except Exception as e:
                    print(f"[MammothError] {file_path}: {e}")
            # Fallback to Antiword if enabled and Mammoth failed
            if not text and use_antiword:
                import subprocess
                env = os.environ.copy()
                env["HOME"] = os.getcwd()
                for mapping_code in ["8859-1", "8859-2", "8859-9"]:
                    try:
                        mapping_path = os.path.join(TOOLS_DIR, "antiword", f"{mapping_code}.txt")
                        antiword_exe = os.path.join(TOOLS_DIR, "antiword", "antiword.exe")
                        result = subprocess.run(
                            [antiword_exe, f"-m{mapping_path}", file_path],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            env=env, timeout=15
                        )
                        if result.returncode == 0:
                            text = result.stdout.strip()
                            break
                        else:
                            print(f"[AntiwordSubprocessError] [{mapping_code}] {file_path}: {result.stderr}")
                    except Exception as e2:
                        print(f"[AntiwordError] [{mapping_code}] {file_path}: {e2}")
        elif file_path.lower().endswith((".txt",".xml",".md",".csv",".json",".yaml",".yml",".py",".js",".ts",".tsx",".html",".css",".sql",".ini",".cfg",".rst",".log",".sh",".bat",".ps1")):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read(262145)
                if len(text)>262144:return ""
    except Exception as e:
        print(f"[ExtractTextError] {file_path}: {e}")
    return text.strip() if len(text.encode("utf-8"))<=262144 else ""

# ⬇️ INJECTION POINT IN `insert_to_database()` — Add:

def read_index_db():
    INDEX_DB = os.path.join(DATASETS_DIR, "system_index.db")
    if not os.path.exists(INDEX_DB):
        log("❌ system_index.db not found!")
        return [], []
    conn = sqlite3.connect(INDEX_DB)
    cur = conn.cursor()
    cur.execute("SELECT file_path, file_type FROM file_index ORDER BY id")
    files = []
    while len(files)<SYSTEMLEARN_MAX_FILES_PER_RUN:
        rows=cur.fetchmany(128)
        if not rows:break
        files.extend((p,t) for p,t in rows if not _path_is_excluded(str(p)))
    files=files[:SYSTEMLEARN_MAX_FILES_PER_RUN]
    cur.execute("SELECT root_key, key_path, value_name, value_data FROM registry_index")
    registry = cur.fetchall()
    conn.close()
    return files, registry

# ---------------------------------------------------------------------------
# Categorization, vectorization, and insertion functions
# (Keep these functions as in your original code)
# ---------------------------------------------------------------------------
def categorize_text_by_path_or_content(path, text):
    intent = classify_intent(text)
    if WebSemanticSynthesizer.is_math_query(text):
        return "programming"
    p = path.lower()
    if any(kw in p for kw in ["avatar", "profile", ".jpg", ".png"]):
        return "avatar"
    if any(kw in p for kw in ["reminder", "calendar", "schedule", ".ics", ".vcf", ".contact"]):
        return "reminders"
    if any(kw in p for kw in ["userprefs", "settings", "theme", ".ini", ".profile", "ai_name"]):
        return "user_profile"
    if any(p.endswith(ext) for ext in [".bat", ".cmd", ".sh", "notepad.exe", "mspaint.exe", "control.exe"]):
        return "windows10"
    if intent == "command":
        return "functions"
    if intent == "question" or "install" in p or "program files" in p:
        return "software"
    if intent == "statement" and any(x in p for x in ["code", ".py", ".cpp"]):
        return "programming"
    return "personality"
# Vector conversion (basic)

def text_to_vector(text):
    """
    Convert text to an embedding vector for learning/indexing.
    Uses Globals resolver-driven embedding selection.
    Falls back to deterministic core vector when models are unavailable or disabled.
    """
    try:
        import numpy as np
        # Use the shared selector (resolver-driven)
        model = get_active_sentence_model()

        # If a transformer is returned, it will have .encode supporting convert_to_tensor
        try:
            emb = model.encode(text, convert_to_tensor=True)
            try:
                import torch
                if hasattr(torch, "is_tensor") and torch.is_tensor(emb):
                    emb = emb.detach().cpu().numpy()
            except Exception:
                pass
        except Exception:
            # Some lightweight embedders return numpy directly
            emb = model.encode(text)

        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        return emb

    except Exception as e:
        log(f"⚠️ Embedding fallback engaged due to error: {e}")
        words = (text or "").lower().split()
        vector = np.zeros(int(os.getenv('SARAH_VECTOR_DIM', '384')), dtype=np.float32)
        for i, word in enumerate(words[:128]):
            vector[i] = float(len(word)) % 10
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector


def extract_exif_info(image_path):
    data = {
        "path": image_path,
        "datetime": None,
        "camera": None,
        "gps_lat": None,
        "gps_lon": None
    }
    try:
        image = Image.open(image_path)
        exif_data = image._getexif()
        if not exif_data:
            return data
        for tag, value in exif_data.items():
            key = TAGS.get(tag, tag)
            if key == 'DateTimeOriginal':
                data["datetime"] = value
            elif key == 'Model':
                data["camera"] = value
            elif key == 'GPSInfo':
                gps_info = {}
                for t in value:
                    sub = GPSTAGS.get(t, t)
                    gps_info[sub] = value[t]
                def convert_gps(gps):
                    d, m, s = gps
                    return d[0]/d[1] + m[0]/m[1]/60 + s[0]/s[1]/3600
                if 'GPSLatitude' in gps_info and 'GPSLatitudeRef' in gps_info:
                    lat = convert_gps(gps_info['GPSLatitude'])
                    if gps_info['GPSLatitudeRef'] != 'N':
                        lat = -lat
                    data['gps_lat'] = lat
                if 'GPSLongitude' in gps_info and 'GPSLongitudeRef' in gps_info:
                    lon = convert_gps(gps_info['GPSLongitude'])
                    if gps_info['GPSLongitudeRef'] != 'E':
                        lon = -lon
                    data['gps_lon'] = lon
    except Exception as e:
        log(f"EXIF extraction failed for {image_path}: {e}")
    return data

# Insert metadata-aware info into DBs

def entry_already_learned(category, content, filepath=""):
    if filepath and content:
        try:
            from SarahMemorySynapes import file_knowledge_candidate_exists
            return file_knowledge_candidate_exists(content,filepath)
        except Exception:return False
    try:
        if category == "avatar":
            return False  # Always store EXIF
        elif category == "functions":
            db = sqlite3.connect(FUNCTIONS_DB)
            cur = db.cursor()
            cur.execute("SELECT id FROM functions WHERE description = ?", (content[:255],))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        elif category == "software":
            db = sqlite3.connect(SOFTWARE_DB)
            cur = db.cursor()
            cur.execute("SELECT app_name FROM software_apps WHERE app_name = ?", ("System Indexed Software",))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        elif category == "programming":
            db = sqlite3.connect(PROGRAMMING_DB)
            cur = db.cursor()
            cur.execute("SELECT id FROM knowledge_base WHERE content = ?", (content,))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        elif category == "reminders":
            db = sqlite3.connect(os.path.join(DATASETS_DIR, "reminders.db"))
            cur = db.cursor()
            cur.execute("SELECT id FROM reminders WHERE description = ?", (content[:255],))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        elif category == "user_profile":
            db = sqlite3.connect(os.path.join(DATASETS_DIR, "user_profile.db"))
            cur = db.cursor()
            cur.execute("SELECT id FROM user_preferences WHERE advanced_metrics = ?", (content[:255],))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        elif category == "windows10":
            db = sqlite3.connect(os.path.join(DATASETS_DIR, "windows10.db"))
            cur = db.cursor()
            cur.execute("SELECT id FROM os_commands WHERE description = ?", (content[:255],))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        elif category == "personality":
            db = sqlite3.connect(PERSONALITY_DB)
            cur = db.cursor()
            cur.execute("SELECT id FROM responses WHERE response = ?", (content[:500],))
            exists = cur.fetchone()
            db.close()
            return exists is not None
        return False
    except Exception as e:
        log(f"[DupCheckError] {e}")
        return False

def insert_to_database(category, content, filepath="", *, user_consented=False):
    if filepath and content:
        if _path_is_excluded(filepath) or user_consented is not True:return False
        try:
            from SarahMemorySynapes import record_file_knowledge_candidate
            result=record_file_knowledge_candidate(category,content,filepath,user_consented=True)
            log("[FILE REVIEW] "+str(result.get("reason") or "unknown"))
            return result.get("recorded") is True
        except Exception as exc:
            log("[FILE REVIEW] "+type(exc).__name__);return False
    if filepath and user_consented is not True:return False
    now = datetime.datetime.now().isoformat()
    try:
        if category == "avatar" and filepath.lower().endswith(('.jpg', '.jpeg', '.png')):
            info = extract_exif_info(filepath)
            db = sqlite3.connect(AVATAR_DB)
            db.execute("""
                CREATE TABLE IF NOT EXISTS photo_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT, taken_date TEXT, gps_lat REAL, gps_lon REAL, camera TEXT
                )
            """)
            db.execute("""
                INSERT INTO photo_metadata (file_path, taken_date, gps_lat, gps_lon, camera)
                VALUES (?, ?, ?, ?, ?)
            """, (info['path'], info['datetime'], info['gps_lat'], info['gps_lon'], info['camera']))
            db.commit()
            db.close()
            log(f"🖼️ Photo metadata saved for {filepath}")

        elif category == "functions":
            db = sqlite3.connect(FUNCTIONS_DB)
            db.execute("""
                      INSERT INTO functions (function_name, description, is_enabled, user_input, timestamp)
                      VALUES (?, ?, ?, ?, ?)
                    """, (
                        func_name,                 # Full function name parsed
                        clean_text[:255],          # Cleaned up function description (max 255 chars)
                        True,                      # is_enabled set to True by default
                        func_name,                 # Using function name as default user_input value
                        datetime.now().isoformat() # Current timestamp
                    ))
            db.commit()
            db.close()
        elif category == "software":
            db = sqlite3.connect(SOFTWARE_DB)
            db.execute("""
                INSERT OR IGNORE INTO software_apps (app_name, category, path, is_installed)
                VALUES (?, ?, ?, 1)
            """, ("System Indexed Software", "utility", "system-indexed"))
            db.commit()
            db.close()
        elif category == "programming":
            db = sqlite3.connect(PROGRAMMING_DB)
            db.execute("""
                INSERT INTO knowledge_base (category, content)
                VALUES (?, ?)
            """, ("system-indexed", content))
            db.commit()
            db.close()
        elif category == "reminders":
            db = sqlite3.connect(os.path.join(DATASETS_DIR, "reminders.db"))
            db.execute("""
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    description TEXT,
                    datetime TEXT,
                    repeat TEXT DEFAULT 'none',
                    priority INTEGER DEFAULT 0,
                    active BOOLEAN DEFAULT 1
                )
            """)
            db.execute("""
                INSERT INTO reminders (title, description, datetime)
                VALUES (?, ?, ?)
            """, ("Indexed Reminder", content[:255], now))
            db.commit()
            db.close()
        elif category == "user_profile":
            db = sqlite3.connect(os.path.join(DATASETS_DIR, "user_profile.db"))
            db.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ai_name TEXT,
                    voice_pitch REAL,
                    voice_speed REAL,
                    theme TEXT,
                    language TEXT,
                    accessibility_mode BOOLEAN,
                    advanced_metrics TEXT
                )
            """)
            db.execute("""
                INSERT INTO user_preferences (ai_name, voice_pitch, voice_speed, theme, language, accessibility_mode, advanced_metrics)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, ("Sarah", 1.0, 1.0, "dark", "en", 0, content[:255]))
            db.commit()
            db.close()
        elif category == "windows10":
            db = sqlite3.connect(os.path.join(DATASETS_DIR, "windows10.db"))
            db.execute("""
                CREATE TABLE IF NOT EXISTS os_commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    command TEXT,
                    description TEXT,
                    version TEXT CHECK(version IN ('10', '11'))
                )
            """)
            db.execute("""
                INSERT INTO os_commands (command, description, version)
                VALUES (?, ?, ?)
            """, ("System Indexed Command", content[:255], "10"))
            db.commit()
            db.close()
        elif category == "personality":
            emo = advanced_emotional_learning(content)
            mood_summary = f"Emotional balance: {emo['emotional_balance']}, Engagement: {emo['engagement']}"
            ensure_responses_timestamp_column()
            db = sqlite3.connect(PERSONALITY_DB)
            db.execute("""
                INSERT INTO responses (intent, response, tone, complexity, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, ("statement", content[:500], "neutral", "student", now))
            db.commit()
            db.close()
            log(f"💬 Emotion captured: {mood_summary}")

        if content:
        # Entity tagging
            named_entities = extract_named_entities(content)
            for name, label in named_entities:
                db = sqlite3.connect(PERSONALITY_DB)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS named_references (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT, type TEXT, source TEXT, timestamp TEXT
                    )""")
                db.execute("INSERT INTO named_references (name, type, source, timestamp) VALUES (?, ?, ?, ?)",
                        (name, label, filepath, now))
                db.commit()
                db.close()

            # Language tagging
            lang = detect_language(content)
            db = sqlite3.connect(PERSONALITY_DB)
            db.execute("""
                CREATE TABLE IF NOT EXISTS language_references (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT, lang TEXT, timestamp TEXT
                )""")
            db.execute("INSERT INTO language_references (path, lang, timestamp) VALUES (?, ?, ?)",
                    (filepath, lang, now))
            db.commit()
            db.close()

        # Metadata tagging
        if filepath.endswith(".pdf") or filepath.endswith(".docx"):
            meta = extract_doc_metadata(filepath)
            db = sqlite3.connect(PERSONALITY_DB)
            db.execute("""
                CREATE TABLE IF NOT EXISTS doc_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT, created TEXT, author TEXT, timestamp TEXT
                )""")
            db.execute("INSERT INTO doc_metadata (path, created, author, timestamp) VALUES (?, ?, ?, ?)",
                       (filepath, meta.get("created", ""), meta.get("author", ""), now))
            db.commit()
            db.close()

        if content:
            # Vectorize and add to index only when the system is not in safe
            # or local-only mode and network connectivity is available. This
            # avoids heavy computation when running offline or in reduced mode.
            if not (SAFE_MODE or LOCAL_ONLY_MODE or is_offline()):
                vector = text_to_vector(content)
                add_vector(vector)
        return True
    except Exception as e:
        log(f"❌ Failed to insert to {category}: {e}")
        return False

def is_clean_content(text):
    """Review ingestion accepts multilingual text and code, not binary or blank data.
    Semantic truth is evaluated separately; linguistic form alone is not verification."""
    if not isinstance(text,str) or len(text.strip())<5 or len(text.encode("utf-8"))>262144:
        return False
    if "\x00" in text:return False
    return sum(c.isalnum() for c in text)>=3



# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    launch_learning_gui()

    from SarahMemoryGlobals import IMPORT_OTHER_DATA_LEARN
    if not IMPORT_OTHER_DATA_LEARN:
        log("🛑 SystemLearn vector embedding skipped: IMPORT_OTHER_DATA_LEARN is False.")
        sys.exit(0)

    log("🚀 Starting SarahMemory System Learning Phase...")
    files, registry = read_index_db()
    if files:
        process_files(files)  # Process all indexed files using default extraction flags
    else:
        log("No files found in system index.")
    log("🎓 Knowledge parsed and absorbed into core Class 1 datasets.")

    # NEW: QA Cache Initialization
    try:
        qa_db_path = os.path.join(config.DATASETS_DIR, "ai_learning.db")
        try:
            from SarahMemoryDatabase import ensure_qa_cache_schema  # type: ignore
            ensure_qa_cache_schema(qa_db_path)
        except Exception:
            pass
        qa_conn = sqlite3.connect(qa_db_path)
        qa_conn.execute("""
            CREATE TABLE IF NOT EXISTS qa_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT,
                ai_answer TEXT,
                hit_score REAL,
                feedback TEXT,
                timestamp TEXT,
                source TEXT,
                source_type TEXT,
                verification_state TEXT DEFAULT 'UNVERIFIED',
                verified INTEGER DEFAULT 0,
                verifier TEXT,
                verified_ts TEXT,
                evidence_hash TEXT,
                provenance_json TEXT,
                volatile INTEGER DEFAULT 0,
                do_not_learn INTEGER DEFAULT 0
            )
        """)
        for file_path, file_type in files:
            content = global_extract_text(file_path)
            if not content:
                continue
            category = categorize_text_by_path_or_content(file_path, content)
            if category in {"functions", "programming", "personality"}:
                qa_conn.execute("""
                    INSERT INTO qa_cache (query, ai_answer, hit_score, feedback, timestamp, source, source_type, verification_state, verified, verifier, provenance_json, do_not_learn)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (content[:200], content[:300], 0, "ungraded", datetime.datetime.now().isoformat(), "SarahMemorySystemLearn", "training_candidate", "UNVERIFIED", 0, "", "{}", 1))
        qa_conn.commit()
        qa_conn.close()
        log("📚 QA cache initialized with unverified training candidates for future grading.")
    except Exception as e:
        log(f"❌ Failed to initialize qa_cache: {e}")

    # NEW: Process registry software entries...
    software_entries = [(rk, kp, vn, vd) for rk, kp, vn, vd in registry if vn in ('friendly_name', 'exe_path')]
    software_map = {}
    for rk, kp, vn, vd in software_entries:
        key = kp.lower()
        if key not in software_map:
            software_map[key] = {}
        software_map[key][vn] = vd

    if software_map:
        db = sqlite3.connect(os.path.join(DATASETS_DIR, "software.db"))
        db.execute("""
            CREATE TABLE IF NOT EXISTS software_apps (
                app_name TEXT PRIMARY KEY,
                category TEXT,
                path TEXT,
                is_installed BOOLEAN DEFAULT 1
            )
        """)
        for entry in software_map.values():
            name = entry.get("friendly_name")
            path = entry.get("exe_path")
            if name and path:
                db.execute("""
                    INSERT OR REPLACE INTO software_apps (app_name, category, path, is_installed)
                    VALUES (?, ?, ?, 1)
                """, (name, "system", path))
        db.commit()
        db.close()
        log(f"🔍 Mapped {len(software_map)} registry software entries into software.db")


# --- injected: on-demand ensure table for `response` ---
def _ensure_response_table(db_path=None):
    try:
        import sqlite3, os, logging
        try:
            import SarahMemoryGlobals as config
        except Exception:
            class config: pass
        if db_path is None:
            base = getattr(config, "BASE_DIR", os.getcwd())
            db_path = os.path.join(config.DATASETS_DIR, "system_logs.db")
        con = sqlite3.connect(db_path); cur = con.cursor()
        cur.execute('CREATE TABLE IF NOT EXISTS response (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, user TEXT, content TEXT, source TEXT, intent TEXT)'); con.commit(); con.close()
        logging.debug("[DB] ensured table `response` in %s", db_path)
    except Exception as e:
        try:
            import logging; logging.warning("[DB] ensure `response` failed: %s", e)
        except Exception:
            pass
try:
    _ensure_response_table()
except Exception:
    pass

# --- PATCH v7.7.3: ensure responses.timestamp exists for compatibility ---

def ensure_responses_timestamp_column():
    try:
        with sqlite3.connect(PERSONALITY_DB) as con:
            cur = con.cursor()
            cur.execute("PRAGMA table_info(responses)")
            cols = [r[1] for r in cur.fetchall()]
            if "timestamp" not in cols:
                cur.execute("ALTER TABLE responses ADD COLUMN timestamp TEXT")
                con.commit()
    except Exception as e:
        try:
            print("[SystemLearn] responses.timestamp ensure skipped:", e)
        except Exception:
            pass

# ====================================================================
# END OF SarahMemorySystemLearn.py v9.0.0
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemorySystemLearn',
    "version": "v9.0.0-alpha-sml-0.2",
    "category": 'Learning',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['learning'],
    "supported_missions": ['Conversation', 'Learning', 'Patch', 'Repair'],
    "supported_omega": ['Ω001', 'Ω080', 'Ω120'],
    "required_authority": ['Learning', 'Read'],
    "priority": 65,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemorySystemLearn.py'},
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
        "component": 'SarahMemorySystemLearn',
        "sml_adapter": True,
        "metadata": __import__("copy").deepcopy(SML_ORGAN_METADATA),
        "health": sml_health(),
    }


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemorySystemLearn', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---



def study_visual_library_file(path, analyzer=None, *, captioner=None):
    """Measure a bounded image locally; detector labels are observations, not
    verified identity, factual training data or executable content."""
    import tempfile
    import re
    from PIL import ImageOps, ImageStat, ImageFilter
    # Limit decoded pixels and avoid embedded metadata/EXIF transfer.
    with Image.open(path) as image:
        if image.width*image.height>40_000_000:raise ValueError("image pixel budget exceeded")
        dims=[int(image.width),int(image.height)]
        frames=int(getattr(image,"n_frames",1))
        thumb=ImageOps.exif_transpose(image).convert("RGB")
        thumb.thumbnail((512,512))
        stat=ImageStat.Stat(thumb)
        gray=thumb.convert("L").resize((8,8))
        values=list(gray.getdata());avg=sum(values)/len(values)
        phash=hex(sum((v>=avg)<<i for i,v in enumerate(values)))[2:].zfill(16)
        palette=thumb.resize((64,64)).quantize(colors=6)
        pal=palette.getpalette();colors=sorted(palette.getcolors(),reverse=True)
        rgb=[pal[3*i:3*i+3] for _,i in colors]
        subjects=[];detector_available=False
        if analyzer:
            # The existing Canvas/SOBJE detector is invoked against a private
            # temporary thumbnail, not the original path or full photo.
            with tempfile.TemporaryDirectory(prefix="sm_visual_") as tmp:
                dst=os.path.join(tmp,"study.png")
                thumb.save(dst)
                out=analyzer(dst)
                summary=(out.get("analysis") or {}).get("summary") or {}
                detector_available=bool(summary.get("object_detection_available"))
                subjects=sorted(set(x.strip().lower() for x in summary.get("observed_subjects",[])[:32] if isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9 -]{1,64}",x.strip())))
        caption=None
        if captioner:
            caption=captioner(thumb)
        inferred=_visual_caption_terms(caption)
        # Keep detector observations and caption concepts separate. The latter are
        # retrieval candidates, never asserted object identities.
        edges=thumb.convert("L").filter(ImageFilter.FIND_EDGES)
        detail=round(ImageStat.Stat(edges).mean[0],2)
        contrast=round(stat.stddev[0],2)
        return {"dimensions":dims,"frame_count_reported":frames,"animated":frames>1,"detail":detail,"contrast_red_channel":contrast,
                "caption":caption,"caption_terms":inferred,"caption_state":getattr(captioner,"state","not_requested"),
                "average_rgb":[round(v,2) for v in stat.mean],"palette":rgb,"perceptual_hash":phash,
                "subjects":subjects,"detector_available":detector_available,"classification":"model_observation" if subjects else "caption_candidate" if inferred else "unclassified",
                "learning_authority":False,"training_authority":False,"execution_authority":False}

# --- Creative Studios governed asset observation, v2 ---
# Extensions are discovery hints, never proof of format or permission to execute.
VISUAL_RASTER_EXTENSIONS = frozenset(".png .jpg .jpeg .webp .bmp .tif .tiff .gif .ico .tga .dds .avif .heic .heif .psd .exr .hdr".split())
VISUAL_MESH_EXTENSIONS = frozenset(".glb .gltf .obj .stl .ply .fbx .dae .blend .3ds .abc .usd .usda .usdc .usdz .vrm .x .off .3mf".split())
VISUAL_CAD_EXTENSIONS = frozenset(".cad .step .stp .iges .igs .dxf .dwg .fcstd .sldprt .sldasm .ipt .iam .sat .x_t .x_b".split())
VISUAL_GAME_EXTENSIONS = frozenset(".pak .ucas .utoc .ros .wbd .uasset .umap .bsp .vpk .wad .bsa .ba2 .bundle .assets .res .resource .replay .gma".split())
VISUAL_VIDEO_EXTENSIONS = frozenset(".mp4 .mkv .avi .mov .webm .m4v .mpeg .mpg".split())
VISUAL_ASSET_EXTENSIONS = VISUAL_RASTER_EXTENSIONS | VISUAL_MESH_EXTENSIONS | VISUAL_CAD_EXTENSIONS | VISUAL_GAME_EXTENSIONS | VISUAL_VIDEO_EXTENSIONS
_VISUAL_CONCEPTS = frozenset("tree forest leaf leaves grass field meadow road asphalt pavement stone rock sand beach snow ice water river lake ocean concrete brick wood timber bark metal steel glass window door house building city bridge car truck bus bicycle train traffic light traffic-light lamp street chair bench table animal dog cat horse bird person clothing fabric skin hair face mountain sky cloud flower plant soil tile wall roof floor".split())
_VISUAL_PHRASES = ("traffic light", "street light", "road surface", "tree bark", "brick wall", "metal roof", "wood floor")

def visual_caption_model_status():
    from pathlib import Path
    from importlib.util import find_spec
    root = Path(config.MODELS_DIR) / "Salesforce_blip-image-captioning-base"
    required = ("config.json", "preprocessor_config.json", "tokenizer_config.json", "model.safetensors")
    try:
        present = all((root / n).is_file() and not (root / n).is_symlink() for n in required)
        present = present and any((root / n).is_file() for n in ("tokenizer.json", "vocab.txt"))
        modules = all(find_spec(n) is not None for n in ("torch", "transformers", "safetensors"))
        return {"folder":str(root), "state":"installed_not_inference_verified" if present and modules else
                "dependency_missing" if present else "model_missing", "engine":"BLIP", "device":"cpu"}
    except Exception:
        return {"state":"unavailable", "engine":"BLIP", "device":"cpu"}

class VisualLibraryCaptioner:
    """One lazily loaded local safetensors model per study worker. No remote code."""
    def __init__(self):
        self.state = visual_caption_model_status()["state"]
        self.processor = self.model = None

    def __call__(self, image):
        if self.state not in ("installed_not_inference_verified", "inference_observed"):
            return None
        try:
            import torch
            from transformers import BlipProcessor, BlipForConditionalGeneration
            if self.model is None:
                path = visual_caption_model_status()["folder"]
                self.processor = BlipProcessor.from_pretrained(path, local_files_only=True)
                self.model = BlipForConditionalGeneration.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
            inputs = self.processor(images=image.convert("RGB"),return_tensors="pt")
            with torch.inference_mode():
                result = self.model.generate(**inputs,max_new_tokens=35,num_beams=2)
            caption = self.processor.decode(result[0],skip_special_tokens=True).strip()[:400]
            self.state = "inference_observed"
            return caption or None
        except Exception:
            self.state = "inference_failed"
            self.processor = self.model = None
            return None

def _visual_caption_terms(caption):
    import re
    text = str(caption or "").lower()
    words = set(re.findall(r"[a-z][a-z-]{1,30}",text))
    return sorted((words & _VISUAL_CONCEPTS) | {p for p in _VISUAL_PHRASES if re.search(r"\b"+p+r"\b",text)})[:32]

def _visual_asset_base(ext, kind, level, **fields):
    return {"observation_version":2,"format":ext.lstrip("."),"asset_kind":kind,
            "analysis_level":level,"subjects":[],"learning_authority":False,
            "training_authority":False,"execution_authority":False,**fields}

def _visual_gltf_metadata(path, binary):
    import json,struct,math
    from pathlib import Path
    p=Path(path)
    with p.open("rb") as f:
        if binary:
            magic,version,total=struct.unpack("<4sII",f.read(12))
            length,tag=struct.unpack("<I4s",f.read(8))
            if magic!=b"glTF" or version!=2 or total!=p.stat().st_size or tag!=b"JSON" or not 0<length<=8*1024*1024 or length+20>total:
                raise ValueError("invalid GLB header")
            doc=json.loads(f.read(length))
        else:
            if p.stat().st_size>8*1024*1024:raise ValueError("glTF metadata budget")
            doc=json.load(f)
    if not isinstance(doc,dict) or str(doc.get("asset",{}).get("version",""))!="2.0":
        raise ValueError("invalid glTF metadata")
    def seq(name):
        data=doc.get(name,[])
        if not isinstance(data,list) or len(data)>200000:raise ValueError("glTF metadata count")
        return data
    meshes,accessors=seq("meshes"),seq("accessors")
    vertices=triangles=0
    bounds=[]
    for mesh in meshes:
        for primitive in mesh.get("primitives",[]):
            pos=primitive.get("attributes",{}).get("POSITION")
            if type(pos) is not int or not 0<=pos<len(accessors):continue
            a=accessors[pos];n=a.get("count",0)
            if type(n) is not int or not 0<n<=100000000:continue
            vertices+=n
            ix=primitive.get("indices")
            count=accessors[ix].get("count",0) if type(ix) is int and 0<=ix<len(accessors) else n
            if type(count) is int and 0<=count<=300000000 and primitive.get("mode",4)==4:triangles+=count//3
            lo,hi=a.get("min"),a.get("max")
            if isinstance(lo,list) and isinstance(hi,list) and len(lo)==len(hi)==3 and all(type(v) in (int,float) and math.isfinite(v) and abs(v)<1e15 for v in lo+hi):
                bounds.append([lo,hi])
    mats=[]
    for material in seq("materials")[:16]:
        obj=material.get("pbrMetallicRoughness",{})
        m={}
        for k in ("metallicFactor","roughnessFactor"):
            v=obj.get(k,1)
            if type(v) in (int,float) and 0<=v<=1:m[k]=v
        c=obj.get("baseColorFactor",[1,1,1,1])
        if isinstance(c,list) and len(c)==4 and all(type(v) in (int,float) and 0<=v<=1 for v in c):m["baseColorFactor"]=c
        mats.append(m)
    animation=[]
    for anim in seq("animations")[:32]:
        channels=anim.get("channels",[])
        if isinstance(channels,list):
            keys=sorted({c.get("target",{}).get("path") for c in channels if c.get("target",{}).get("path") in {"rotation","translation","scale","weights"}})
            animation.append({"channels":len(channels),"target_paths":keys})
    # Never dereference URLs, external resources or embedded instructions.
    return {"meshes":len(meshes),"nodes":len(seq("nodes")),"vertices_reported":vertices,"triangles_reported":triangles,
            "textures":len(seq("textures")),"materials":len(seq("materials")),"pbr_samples":mats,
            "skins":len(seq("skins")),"animations":len(seq("animations")),"animation_samples":animation,
            "local_accessor_bounds":bounds[:16],"external_resources":sum(1 for x in seq("buffers")+seq("images") if isinstance(x.get("uri"),str) and not x["uri"].startswith("data:"))}

def study_graphics_asset(path, analyzer=None, captioner=None):
    """Read-only, bounded parsers. No archives extracted, scripts launched or meshes copied."""
    from pathlib import Path
    import math, re, struct
    p=Path(path);ext=p.suffix.lower()
    if ext in VISUAL_RASTER_EXTENSIONS:
        # Existing observation contract remains available for callers.
        result=study_visual_library_file(path,analyzer,captioner=captioner)
        return {**result,"observation_version":2,"format":ext[1:],"asset_kind":"image","analysis_level":"decoded_pixels"}
    if ext in {".glb",".gltf",".vrm"}:
        return _visual_asset_base(ext,"mesh","structured_mesh_metadata",geometry=_visual_gltf_metadata(p,ext!=".gltf"))
    if ext in {".obj",".stl",".ply",".off",".dxf",".step",".stp",".iges",".igs"}:
        # Limit parsing to 16 MiB. File identity is hashed separately by the indexer.
        with p.open("rb") as f:raw=f.read(16*1024*1024+1)
        truncated=len(raw)>16*1024*1024;raw=raw[:16*1024*1024]
        if ext==".stl" and len(raw)>=84:
            triangles=struct.unpack_from("<I",raw,80)[0]
            if p.stat().st_size==84+50*triangles:
                return _visual_asset_base(ext,"mesh","binary_header_and_size",geometry={"triangles_reported":triangles})
        lines=raw.splitlines()
        if ext==".obj":
            vertices=faces=0;lo=[math.inf]*3;hi=[-math.inf]*3
            for line in lines:
                parts=line.split(None,4)
                if not parts:continue
                if parts[0]==b"v" and len(parts)>=4:
                    try: values=[float(x) for x in parts[1:4]]
                    except ValueError:continue
                    if all(math.isfinite(x) for x in values):
                        vertices+=1;lo=[min(a,b) for a,b in zip(lo,values)];hi=[max(a,b) for a,b in zip(hi,values)]
                elif parts[0]==b"f" and len(parts)>=4:faces+=1
            if not vertices:raise ValueError("OBJ vertices not found")
            return _visual_asset_base(ext,"mesh","sampled_geometry",geometry={"vertices_sampled":vertices,"faces_sampled":faces,"bounds_sampled":[lo,hi],"truncated":truncated})
        if ext==".ply":
            header=raw[:65536].split(b"end_header",1)
            if len(header)!=2 or not header[0].startswith(b"ply"):raise ValueError("invalid PLY")
            counts={k.decode():int(v) for k,v in re.findall(rb"(?m)^element (vertex|face) ([0-9]{1,12})\s*$",header[0])}
            return _visual_asset_base(ext,"mesh","structured_header",geometry=counts)
        if ext==".off":
            parts=[x.split(b"#",1)[0].strip() for x in lines[:100] if x.split(b"#",1)[0].strip()]
            if len(parts)<2 or parts[0]!=b"OFF":raise ValueError("unsupported OFF header")
            counts=[int(x) for x in parts[1].split()[:3]]
            if len(counts)!=3 or any(x<0 for x in counts):raise ValueError("invalid OFF counts")
            return _visual_asset_base(ext,"mesh","structured_header",geometry=dict(zip(("vertices","faces","edges"),counts)))
        if ext==".stl":
            if not raw.lstrip().startswith(b"solid") or b"facet normal" not in raw:raise ValueError("invalid STL")
            return _visual_asset_base(ext,"mesh","sampled_geometry",geometry={"facets_sampled":raw.count(b"facet normal"),"truncated":truncated})
        if ext in (".step",".stp"):
            if b"ISO-10303-21" not in raw[:256]:raise ValueError("invalid STEP")
            types={}
            for t in re.findall(rb"(?m)^\s*#[0-9]+\s*=\s*(ADVANCED_FACE|CARTESIAN_POINT|MANIFOLD_SOLID_BREP|EDGE_CURVE|B_SPLINE_SURFACE_WITH_KNOTS)\s*\(",raw):
                key=t.decode();types[key]=types.get(key,0)+1
            return _visual_asset_base(ext,"cad","sampled_entity_metadata",entities=types,truncated=truncated)
        if ext==".dxf":
            names={b"LINE",b"LWPOLYLINE",b"CIRCLE",b"ARC",b"3DFACE",b"INSERT",b"MESH",b"SPLINE"}
            entities={}
            for i in range(0,len(lines)-1,2):
                if lines[i].strip()==b"0" and lines[i+1].strip() in names:
                    key=lines[i+1].strip().decode();entities[key]=entities.get(key,0)+1
            return _visual_asset_base(ext,"cad","sampled_entity_metadata",entities=entities,truncated=truncated)
        if ext in (".iges",".igs"):
            sections={key:sum(1 for line in lines if len(line)>=73 and line[72:73]==key.encode()) for key in "SGDPT"}
            return _visual_asset_base(ext,"cad","sampled_section_metadata",sections=sections,truncated=truncated)
    if ext==".fbx":
        # Read only textual/binary node structure, not embedded content or scripts.
        with p.open("rb") as f:sample=f.read(16*1024*1024)
        keys={b"Geometry",b"Model",b"Material",b"Texture",b"Deformer",b"AnimationStack",b"AnimationLayer",b"AnimationCurveNode",b"AnimationCurve"}
        counts={};version=None;truncated=p.stat().st_size>len(sample)
        if sample.startswith(b"Kaydara FBX Binary  \x00\x1a\x00") and len(sample)>=27:
            version=struct.unpack_from("<I",sample,23)[0]
            fmt="<QQQB" if version>=7500 else "<IIIB"
            size=struct.calcsize(fmt);total=p.stat().st_size;nodes=0
            def visit(start,limit,depth):
                nonlocal nodes,truncated
                while start+size<=min(limit,len(sample)) and nodes<100000 and depth<32:
                    end,_,prop_bytes,name_len=struct.unpack_from(fmt,sample,start)
                    if not end:return
                    name_at=start+size;child_at=name_at+name_len+prop_bytes
                    if not start<end<=limit or child_at>end or end>total or name_at+name_len>len(sample):truncated=True;return
                    name=sample[name_at:name_at+name_len];nodes+=1
                    if name in keys:
                        key=name.decode("ascii");counts[key]=counts.get(key,0)+1
                    if child_at<end:
                        if child_at<len(sample):visit(child_at,end,depth+1)
                        else:truncated=True
                    if end>len(sample):truncated=True;return
                    start=end
                if nodes>=100000 or depth>=32:truncated=True
            if 6000<=version<=10000:visit(27,total,0)
        elif sample.startswith(b"; FBX"):
            for node in re.findall(rb"(?m)^\s*(Geometry|Model|Material|Texture|Deformer|AnimationStack|AnimationLayer|AnimationCurveNode|AnimationCurve)\s*:",sample):
                key=node.decode("ascii");counts[key]=counts.get(key,0)+1
            match=re.search(rb"FBXVersion:\s*([0-9]{4})",sample[:65536])
            version=int(match[1]) if match else None
        if counts:
            return _visual_asset_base(ext,"mesh","sampled_scene_node_metadata",geometry={"version":version,"node_counts":counts,"truncated":truncated})
    # Unsupported or proprietary container: no guessed contents or decryption.
    with p.open("rb") as f:header=f.read(64)
    kind="game_package" if ext in VISUAL_GAME_EXTENSIONS else "cad" if ext in VISUAL_CAD_EXTENSIONS else "video" if ext in VISUAL_VIDEO_EXTENSIONS else "mesh"
    signature= next((name for sig,name in ((b"Kaydara FBX Binary","fbx_binary"),(b"; FBX","fbx_ascii"),(b"BLENDER","blend"),(b"PK\x03\x04","zip_container"),(b"#usda","usd_ascii"),(b"PXR-USDC","usd_crate"),(b"AC10","dwg"),(b"\x1a\x45\xdf\xa3","ebml"),(b"RIFF","riff")) if header.startswith(sig)),None)
    if len(header)>=12 and header[4:8]==b"ftyp":signature="iso_media"
    return _visual_asset_base(ext,kind,"inventory_only",signature=signature,bytes=p.stat().st_size,reason="supported_content_reader_not_available")
