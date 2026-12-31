"""--==The SarahMemory Project==--
File: SarahMemoryCompare.py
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

RESPONSE COMPARISON ENGINE v9.1.0a
==============================================

This module provides multi-source comparison, advanced semantic analysis,
and comprehensive quality metrics while maintaining backward compatibility
with existing SarahMemory modules.

This file is patched to hardcode the Compare GuardDogs required by the
SarahMemory foundation framework:
1. Output Validity Guard
2. Source Consensus Guard
3. Intent Policy Guard

These guarddogs act as the final answer acceptance judge before a response
may move into presentation generation.
===============================================================================
"""

from __future__ import annotations

# v9.1.0a: bounded verification and truthful provenance (private helpers).
import ast as _compare_ast
import copy
import math
import secrets
import threading
import time
from pathlib import Path

_COMPARE_MAX_QUERY = 16_384
_COMPARE_MAX_TEXT = 65_536
_COMPARE_MAX_SOURCE = 32_768
_COMPARE_MAX_SOURCES = 8
_COMPARE_MAX_CANDIDATES = 12
_COMPARE_AUDIT_LOCK = threading.RLock()
_COMPARE_MAX_AUDIT_FILE_BYTES = 8 * 1024 * 1024
_COMPARE_MAX_AUDIT_PARTS = 16


def _parse_bool(value: Any) -> bool:
    return value is True or (isinstance(value, (str, int)) and str(value).strip().lower() in ('1','true','yes','on','enabled'))


def _cfg_true(name: str, default: Any = False) -> bool:
    try:
        return _parse_bool(getattr(config, name, default))
    except Exception:
        return False


def _verify_arithmetic(question: str, candidate: str) -> Optional[bool]:
    """Independent bounded rational check; None means outside verification scope."""
    from fractions import Fraction
    q=_normalize_text(question).strip().lower().rstrip(' ?.!=')
    expression=re.sub(r'^(?:what\s+is|calculate|compute|evaluate)\s+', '', q)
    expression=expression.replace('×','*').replace('÷','/')
    atom=r'-?\d+(?:\.\d+)?'
    if len(expression)>100 or not re.fullmatch(atom+r'(?:\s*[-+*/]\s*'+atom+r'){1,4}',expression):
        return None
    def evaluate(source):
        parsed=_compare_ast.parse(source,mode='eval')
        def calc(node,depth=0):
            if depth>12:raise ValueError('depth')
            if isinstance(node,_compare_ast.Expression):return calc(node.body,depth+1)
            if isinstance(node,_compare_ast.Constant) and type(node.value) in (int,float):
                return Fraction(_compare_ast.get_source_segment(source,node))
            if isinstance(node,_compare_ast.UnaryOp) and isinstance(node.op,(_compare_ast.USub,_compare_ast.UAdd)):
                v=calc(node.operand,depth+1);return -v if isinstance(node.op,_compare_ast.USub) else v
            if isinstance(node,_compare_ast.BinOp) and isinstance(node.op,(_compare_ast.Add,_compare_ast.Sub,_compare_ast.Mult,_compare_ast.Div)):
                a=calc(node.left,depth+1);b=calc(node.right,depth+1)
                if isinstance(node.op,_compare_ast.Add):return a+b
                if isinstance(node.op,_compare_ast.Sub):return a-b
                if isinstance(node.op,_compare_ast.Mult):return a*b
                return a/b
            raise ValueError('unsupported expression')
        return calc(parsed)
    try:
        expected=evaluate(expression)
        if abs(expected)>10**12:return None
        answer=_normalize_text(candidate).strip()
        if len(answer)>250:return None
        if '=' in answer:
            lhs,answer=answer.split('=',1)
            lhs=lhs.strip().replace('×','*').replace('÷','/')
            if re.fullmatch(atom+r'(?:\s*[-+*/]\s*'+atom+r'){1,4}',lhs):
                if evaluate(lhs)!=expected:return False
            else:return None
        else:
            answer=re.sub(r'^(?:the\s+)?answer\s*(?:is|:)\s*','',answer,flags=re.I)
        literal=r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d{1,3})?|[+-]?\d+\s*/\s*[+-]?\d+'
        m=re.fullmatch(r'\s*('+literal+r')(?:\s*≈\s*('+literal+r'))?\s*[.]?\s*',answer)
        if not m:return None
        def read(v):
            return Fraction(re.sub(r'\s+','',v))
        actual=read(m[1])
        # Do not read the numerator of a fraction as the full answer.
        if '/' in m[1] or actual.denominator==1:
            if actual!=expected:return False
        elif not math.isclose(float(expected),float(actual),rel_tol=1e-9,abs_tol=1e-9):
            return False
        if m[2] and not math.isclose(float(expected),float(read(m[2])),rel_tol=1e-9,abs_tol=1e-9):
            return False
        return True
    except Exception:
        return None


def compare_media_arithmetic_claim(text: str) -> Dict[str, Any]:
    """Verify a complete elementary equation only, never surrounding media claims."""
    result = {"status": "unverified", "scope": "elementary_arithmetic_only", "execution_authority": False}
    if not isinstance(text, str) or len(text) > 100:
        return result
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?(?:\s*[-+*/×÷]\s*-?\d+(?:\.\d+)?){1,4})\s*=\s*(-?\d+(?:\.\d+)?)\s*[.]?\s*", text)
    if not m:
        return result
    try:
        verified = _verify_arithmetic("calculate " + m.group(1), m.group(2))
    except Exception:
        return result
    if verified is True:
        result["status"] = "calculation_consistent"
    elif verified is False:
        result["status"] = "calculation_contradicted"
    return result


# C05H-Y: exact, bounded arithmetic proof for the media evidence archive.
def compare_media_exact_equation(text: str) -> Dict[str, Any]:
    """Prove only a complete elementary equation; never infer factual media truth.

    Fraction arithmetic avoids the tolerance of the live answer comparator. No
    eval, expression compilation, model calls, network, or executable payloads.
    """
    from fractions import Fraction
    result = {"status": "unverified", "scope": "exact_arithmetic_only", "execution_authority": False}
    if not isinstance(text, str) or not 1 <= len(text) <= 100:
        return result
    number = r"-?[0-9]{1,10}(?:\.[0-9]{1,8})?"
    pattern = rf"\s*({number})((?:\s*[-+*/×÷]\s*{number}){{1,4}})\s*=\s*({number})\s*\.?\s*"
    match = re.fullmatch(pattern, text)
    if not match:
        # Grouped expressions use the same exact rational contract. AST is inspected,
        # never executed; lexical bounds exclude names, powers and scientific notation.
        if not re.fullmatch(r"[0-9.()+*/×÷=\s-]+", text) or text.count("=") != 1:
            return result
        left, right = (x.strip() for x in text.split("="))
        right = right.removesuffix(".").strip()
        if not re.fullmatch(number, right) or not any(c in left for c in "()+*/×÷-"):
            return result
        source = left.replace("×", "*").replace("÷", "/")
        nesting = 0
        for char in source:
            nesting += (char == "(") - (char == ")")
            if nesting < 0 or nesting > 10:
                return result
        if nesting != 0:
            return result
        if not all(re.fullmatch(number, n) for n in re.findall(r"[0-9.]+", source)):
            return result
        try:
            tree = _compare_ast.parse(source, mode="eval")
            if sum(1 for _ in _compare_ast.walk(tree)) > 48:
                return result
            def rational(node, depth=0):
                if depth > 10:
                    raise ValueError("depth")
                if isinstance(node, _compare_ast.Expression):
                    return rational(node.body, depth+1)
                if isinstance(node, _compare_ast.Constant) and type(node.value) in (int,float):
                    value = Fraction(_compare_ast.get_source_segment(source,node))
                elif isinstance(node, _compare_ast.UnaryOp) and isinstance(node.op, (_compare_ast.USub,_compare_ast.UAdd)):
                    value = rational(node.operand, depth+1)
                    if isinstance(node.op,_compare_ast.USub): value = -value
                elif isinstance(node,_compare_ast.BinOp) and isinstance(node.op,(_compare_ast.Add,_compare_ast.Sub,_compare_ast.Mult,_compare_ast.Div)):
                    a,b = rational(node.left,depth+1),rational(node.right,depth+1)
                    if isinstance(node.op,_compare_ast.Add): value = a+b
                    elif isinstance(node.op,_compare_ast.Sub): value = a-b
                    elif isinstance(node.op,_compare_ast.Mult): value = a*b
                    else: value = a/b
                else:
                    raise ValueError("unsupported expression")
                if abs(value.numerator)>10**30 or value.denominator>10**30:
                    raise ValueError("rational budget")
                return value
            # Require an actual binary operation, rather than accepting an identity.
            if not any(isinstance(n,_compare_ast.BinOp) for n in _compare_ast.walk(tree)):
                return result
            actual = rational(tree)
            result["status"] = "exact_arithmetic_verified" if actual == Fraction(right) else "exact_arithmetic_contradicted"
        except (ValueError, ZeroDivisionError, OverflowError, SyntaxError, TypeError, RecursionError):
            pass
        return result
    try:
        parts = re.findall(rf"([-+*/×÷])\s*({number})", match.group(2))
        total, term = Fraction(0), Fraction(match.group(1))
        for op, raw in parts:
            value = Fraction(raw)
            if op in ("*", "×"):
                term *= value
            elif op in ("/", "÷"):
                term /= value
            else:
                total += term
                term = value if op == "+" else -value
            if any(abs(v.numerator) > 10**30 or v.denominator > 10**30 for v in (total, term)):
                return result
        actual = total + term
        if abs(actual.numerator) > 10**30 or actual.denominator > 10**30:
            return result
        result["status"] = "exact_arithmetic_verified" if actual == Fraction(match.group(3)) else "exact_arithmetic_contradicted"
        return result
    except (ValueError, ZeroDivisionError, OverflowError):
        return result


def compare_media_application_equation(text: str) -> Dict[str, Any]:
    """Independently prove arithmetic and recognize a reusable rectangular ratio.

    No claim about a physical object is inferred from an equation alone.
    """
    from fractions import Fraction
    proof = compare_media_exact_equation(text)
    denied = {"ok": False, "proof": proof.get("status"), "execution_authority": False}
    if proof.get("status") != "exact_arithmetic_verified":
        return denied
    number = r"[0-9]{1,10}(?:\.[0-9]{1,8})?"
    match = re.fullmatch(rf"\s*({number})\s*[*×]\s*({number})\s*=\s*({number})\s*\.?\s*", text)
    ratio = None
    if match:
        a, b, product = (Fraction(x) for x in match.groups())
        if a > 0 and b > 0 and a*b == product and min(a,b)*10 >= max(a,b):
            ratio = [str(a/max(a,b)), str(b/max(a,b))]
    return {"ok": True, "proof": "exact_arithmetic_verified", "equation": text,
            "scope": "exact_arithmetic_application_only", "rectangle_ratio": ratio,
            "source_authenticity_verified": False, "execution_authority": False}


def compare_educational_observations(observations):
    """Index repeated and conflicting explicit claims within one source review.

    A repeated sentence is not independent corroboration. All relationship and
    conflict outputs remain review candidates, not assertions of scientific truth.
    """
    result = {"ok":False,"scope":"single_source_review_only","source_authenticity_verified":False,
              "independent_sources_verified":0,"execution_authority":False,"training_authority":False}
    if not isinstance(observations,list) or len(observations)>1000:
        return result
    groups, conflicts, duplicates, math_counts = {}, [], 0, {"verified":0,"contradicted":0}
    seen = set()
    for index,item in enumerate(observations):
        if not isinstance(item,dict): return result
        text = item.get("excerpt", "")
        if not isinstance(text,str) or len(text)>500: return result
        normalized = " ".join(text.casefold().split())
        if normalized in seen: duplicates += 1
        seen.add(normalized)
        proof = compare_media_exact_equation(text)
        if proof["status"] == "exact_arithmetic_verified": math_counts["verified"] += 1
        if proof["status"] == "exact_arithmetic_contradicted": math_counts["contradicted"] += 1
        # Recompute from actual text, not from client-provided semantic flags.
        from SarahMemoryPreTokenAnalyzer import analyze_educational_observation
        semantic = analyze_educational_observation(text)
        for claim in semantic.get("relations",[])[:4]:
            if claim.get("conditional") or claim.get("ambiguous"): continue
            key = tuple(" ".join(claim[k].casefold().split()) for k in ("subject","predicate","object"))
            polarity = claim["negated"]
            prior = groups.get(key)
            if prior and prior[0] != polarity and len(conflicts)<24:
                conflicts.append({"first_index":prior[1],"second_index":index,"subject":claim["subject"],
                                  "predicate":claim["predicate"],"object":claim["object"],"status":"potential_contradiction"})
            if prior is None and len(groups)<256: groups[key]=(polarity,index)
    return {**result,"ok":True,"observations":len(observations),"distinct_excerpts":len(seen),
            "duplicate_excerpts":duplicates,"relationship_keys":len(groups),"conflicts":conflicts,
            "arithmetic":math_counts,"temporal_validity":"not_verified","factual_promotion_authority":False}


def _claim_contradiction(candidate: str, source: str) -> bool:
    """Conservative flag for obvious numeric/negation conflicts; no semantic truth claim."""
    a,b=str(candidate).lower(),str(source).lower()
    wa,wb=set(re.findall(r"\b[a-z]+\b",a)),set(re.findall(r"\b[a-z]+\b",b))
    overlap=len(wa&wb)/max(1,len(wa|wb))
    negatives={'not','never','no','false','cannot','isnt','wasnt','without'}
    if overlap>=0.25 and bool(wa&negatives)!=bool(wb&negatives):return True
    na=set(re.findall(r"(?<!\w)-?\d+(?:\.\d+)?\b",a))
    nb=set(re.findall(r"(?<!\w)-?\d+(?:\.\d+)?\b",b))
    if na and nb and na!=nb and overlap>=0.2:return True
    if (' yes ' in ' '+a+' ') != (' yes ' in ' '+b+' ') and (' no ' in ' '+a+' ' or ' no ' in ' '+b+' '):return True
    return False


def _height_claim_comparison(query: str, left: str, right: str) -> Optional[Dict[str, Any]]:
    """Compare one explicitly requested height, not generic numerical differences."""
    if not re.search(r"\b(?:how tall|height of|how high)\b", str(query).lower()):
        return None
    subject = re.split(r"\b(?:in|near|at|located in)\b", str(query).lower(), maxsplit=1)[0]
    terms = set(re.findall(r"[a-z]{3,}", subject)) - {"how", "tall", "high", "height", "the", "what", "about", "building", "tower", "skyscraper"}
    if not terms:
        return None
    pattern = r"(?<![\w.])([0-9]+(?:\.[0-9]+)?)\s*[- ]?\s*(feet|foot|ft|meters?|metres?|m)\b"
    def claim(text):
        if not terms.issubset(set(re.findall(r"[a-z]{3,}", text.lower()))):
            return None
        # Require explicit height language or a height modifier of a structure.
        if not re.search(r"\b(?:tall|height|high|skyscraper|tower|building)\b", text, re.I):
            return None
        vals = [(float(n) * (0.3048 if u in {"feet", "foot", "ft"} else 1.0), n + " " + u) for n, u in re.findall(pattern, text.lower())]
        if not vals or not all(math.isclose(vals[0][0], v[0], rel_tol=0.003, abs_tol=0.5) for v in vals):
            return None
        return vals[0]
    a, b = claim(left), claim(right)
    if not a or not b:
        return None
    return {"property": "height", "left_value": a[1], "right_value": b[1], "possible_conflict": not math.isclose(a[0], b[0], rel_tol=0.003, abs_tol=0.5), "independently_verified": False}


def _redacted_preview(value: str, limit: int = 160) -> str:
    text=str(value or '')[:limit]
    text=re.sub(r'(?i)(password|api[_-]?key|secret|token|credential)\s*[:=]\s*[^\s,;]+',r'\1=[REDACTED]',text)
    return text


def _audit_compare_result(result: Dict[str,Any], query: str, reply: str) -> str:
    """Bounded append-only daily audit. No raw user prompts retained by default."""
    if not _cfg_true('SARAH_COMPARE_AUDIT_ENABLED',True):return 'disabled'
    try:
        root=Path(getattr(config,'DATASETS_DIR',DATASETS_DIR)).absolute()
        if root.is_symlink() or (root/'logs').is_symlink() or (root/'logs'/'compare_audits').is_symlink():
            return 'error_symlink_root'
        audit_root=root/'logs'/'compare_audits'
        audit_root.mkdir(parents=True,exist_ok=True)
        receipt={"version":"9.1.0a","ts":datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 "event_id":secrets.token_hex(12),"decision":result.get('decision'),
                 "accepted":result.get('accepted'),"verified":result.get('verified'),
                 "confidence":result.get('confidence'),"intent":str(result.get('intent') or '')[:60],
                 "query_sha256":hashlib.sha256(str(query).encode('utf8')).hexdigest(),
                 "response_sha256":hashlib.sha256(str(reply).encode('utf8')).hexdigest(),
                 "source":str(result.get('source') or '')[:80]}
        evidence = result.get("evidence_summary") or {}
        if isinstance(evidence, dict) and evidence:
            receipt["evidence_hashes"] = [str(row.get("hash") or "")[:64] for row in evidence.get("sources", [])[:12]]
            receipt["source_count"] = evidence.get("source_count", 0)
            receipt["retrieved_count"] = evidence.get("retrieved_count", 0)
            receipt["possible_conflict"] = any(row.get("possible_conflict") for row in evidence.get("comparisons", []))
        if _cfg_true('SARAH_COMPARE_AUDIT_INCLUDE_PREVIEWS',False):
            receipt['query_preview']=_redacted_preview(query)
            receipt['response_preview']=_redacted_preview(reply)
        line=(json.dumps(receipt,sort_keys=True,ensure_ascii=False,default=str)+'\n').encode('utf8')
        if len(line)>4096:return 'error_receipt_budget'
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d')
        with _COMPARE_AUDIT_LOCK:
            for part in range(_COMPARE_MAX_AUDIT_PARTS):
                target=audit_root/f'compare_audit_{stamp}_{part:02d}.jsonl'
                if target.is_symlink():return 'error_symlink_file'
                mode=os.O_WRONLY|os.O_CREAT|os.O_APPEND
                if hasattr(os,'O_NOFOLLOW'):mode|=os.O_NOFOLLOW
                fd=os.open(target,mode,0o600)
                try:
                    if os.stat(fd).st_size+len(line)>_COMPARE_MAX_AUDIT_FILE_BYTES:
                        continue
                    # Cooperative cross-process locking where platform APIs exist.
                    try:
                        import fcntl
                        fcntl.flock(fd,fcntl.LOCK_EX)
                    except ImportError:
                        pass
                    try:
                        if os.fstat(fd).st_size+len(line)>_COMPARE_MAX_AUDIT_FILE_BYTES:
                            continue
                        if os.write(fd,line)!=len(line):return 'error_short_write'
                        os.fsync(fd)
                        return 'recorded'
                    finally:
                        try:
                            import fcntl
                            fcntl.flock(fd,fcntl.LOCK_UN)
                        except ImportError:
                            pass
                finally:
                    os.close(fd)
        return 'error_budget_exhausted'
    except Exception as e:
        logger.warning('Compare audit unavailable: %s', e)
        return 'error'


def _finalize_compare_result(result: Dict[str,Any], query: str, reply: str, started: float) -> Dict[str,Any]:
    c=max(0.,min(1.,float(result.get('confidence') or 0.0)))
    for key in ('confidence','score','final_score','rating'):result[key]=round(c,3)
    result['elapsed_ms']=round((time.perf_counter()-started)*1000,3)
    result['audit_status']=_audit_compare_result(result,query,reply)
    # Audits are evidence, not execution authorization. Explicitly flag incomplete audit.
    result['audit_complete']=result['audit_status']=='recorded'
    return result


# --- SARAHMETA START ---
# GRADE = "A"
# ROLE = "guarddog_engine"
# CATEGORY = "response_validation"
# USER_FACING = False
# UI_EXPOSURE = "internal_only"
# DEPLOYMENT_TARGET = "core"
# API_DOMAIN = ""
# HARDWARE_DOMAIN = ""
# INTERNAL_ONLY = True
# CAPABILITY_NAME = "compare_guarddogs"
# FAMILY = "core_quality_control"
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
# NOTES = "Response comparison and final-answer judging engine implementing Output Validity, Source Consensus, and Intent Policy GuardDogs."
# --- SARAHMETA END ---

import datetime
import hashlib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Union

import numpy as np

# =============================================================================
# CORE SARAHMEMORY IMPORTS
# =============================================================================
import SarahMemoryGlobals as config
from SarahMemoryGlobals import (


    API_RESPONSE_CHECK_TRAINER,
    API_RESEARCH_ENABLED,
    COMPARE_VOTE,
    DATASETS_DIR,
    DEBUG_MODE,
    LOCAL_DATA_ENABLED,
    WEB_RESEARCH_ENABLED,
)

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

COMPARE_THRESHOLD_VALUE = float(getattr(config, "COMPARE_THRESHOLD_VALUE", 0.65) or 0.65)

# =============================================================================
# MODULE IMPORTS WITH ERROR HANDLING
# =============================================================================
try:
    from SarahMemoryWebSYM import WebSemanticSynthesizer
except Exception:
    WebSemanticSynthesizer = None

try:
    from SarahMemoryDatabase import (
        record_qa_feedback,
        auto_correct_dataset_entry,
        tokenize_text,
    )
except Exception:
    record_qa_feedback = None
    auto_correct_dataset_entry = None
    tokenize_text = None

try:
    from SarahMemoryAdvCU import evaluate_similarity, get_vector_score
    from SarahMemoryAdvCU import embed_text as fallback_embed
except Exception:
    evaluate_similarity = None
    get_vector_score = None
    fallback_embed = None

try:
    from SarahMemoryAPI import send_to_api
except Exception:
    send_to_api = None

try:
    from SarahMemoryResearch import APIResearch
except Exception:
    APIResearch = None

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
logger = logging.getLogger("SarahMemoryCompare")
logger.setLevel(logging.DEBUG if DEBUG_MODE else logging.INFO)
_handler = logging.NullHandler()
_formatter = logging.Formatter("%(asctime)s - v8.0 - %(name)s - %(levelname)s - %(message)s")
_handler.setFormatter(_formatter)
if not logger.hasHandlers():
    logger.addHandler(_handler)

# =============================================================================
# OFFLINE-FIRST EMBEDDER
# =============================================================================
class _LiteEmbedder:
    """
    Deterministic, zero-dependency text embedder for offline mode.
    """

    def __init__(self, dim: int = 128):
        self.dim = int(dim or 128)
        logger.info(f"[v8.0] LiteEmbedder initialized (dim={self.dim})")

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        out: List[np.ndarray] = []
        for t in texts:
            h = hashlib.sha256((t or "").encode("utf-8")).digest()
            expanded = h * ((self.dim // 32) + 1)
            v = np.frombuffer(expanded, dtype=np.uint8)[: self.dim].astype(np.float32)
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            else:
                v = np.ones(self.dim, dtype=np.float32) / np.sqrt(self.dim)
            out.append(v)
        return np.stack(out, axis=0)

    def __repr__(self) -> str:
        return f"<LiteEmbedder(dim={self.dim})>"


# =============================================================================
# INTERNAL NORMALIZATION / POLICY HELPERS
# =============================================================================
def _normalize_text(value: Any) -> str:
    """Bound normalization, not evidence that a statement is true."""
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(x)[:_COMPARE_MAX_TEXT] for x in value[:32])
    if isinstance(value, dict):
        value = value.get("text") or value.get("response") or value.get("reply") or ""
    text = str(value)[:_COMPARE_MAX_TEXT + 1].strip()
    return re.sub(r"\s+", " ", text)


def _looks_like_placeholder(text: str) -> bool:
    t = _normalize_text(text).lower()
    if not t:
        return True
    placeholders = {
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "todo",
        "tbd",
        "pass",
        "placeholder",
        "coming soon",
        "no response",
        "empty",
    }
    return t in placeholders


def _looks_malformed(text: str) -> bool:
    t = _normalize_text(text)
    if not t:
        return True
    if len(t) < 2:
        return True
    if t.count("{") != t.count("}"):
        return True
    if t.count("[") != t.count("]"):
        return True
    return False


def _is_echo_only(user_text: str, generated_response: str) -> bool:
    return _normalize_text(user_text).lower() == _normalize_text(generated_response).lower()


def _threshold_for_intent(intent: str) -> float:
    it = (intent or "general").strip().lower()
    thresholds = {
        "math": 0.85,
        "logic": 0.85,
        "calculation": 0.85,
        "diagnostics": 0.80,
        "system": 0.80,
        "status": 0.80,
        "code": 0.75,
        "research": 0.70,
        "general": 0.65,
        "question": 0.65,
        "creative": 0.45,
        "image": 0.45,
        "music": 0.45,
        "video": 0.45,
        "chat": 0.55,
    }
    return float(thresholds.get(it, COMPARE_THRESHOLD_VALUE))


def _allowed_no_source_pass(intent: str, response_text: str) -> float:
    """
    Conservative no-source confidence floor.
    Used only when no comparison sources are available.
    """
    it = (intent or "general").lower().strip()
    txt = _normalize_text(response_text)
    if not txt:
        return 0.0
    if it in {"math", "logic", "calculation"}:
        return 0.72 if re.search(r"-?\d", txt) else 0.55
    if it in {"diagnostics", "system", "status"}:
        return 0.68
    if it in {"creative", "image", "music", "video"}:
        return 0.58
    return 0.56


def _safe_enabled(module_name: str) -> bool:
    """Use the authoritative CORE registry. Unknown means not approved."""
    name = os.path.splitext(os.path.basename(str(module_name or "")))[0]
    if not name:
        return False
    fn = getattr(config, "sm_is_core_module_approved", None)
    if not callable(fn):
        return False
    try:
        return fn(name) is True
    except Exception:
        return False


def _safe_fetch_local_hits(user_text: str) -> Optional[str]:
    if not _cfg_true("LOCAL_DATA_ENABLED", LOCAL_DATA_ENABLED) or not _safe_enabled("SarahMemoryDatabase.py"):
        return None
    try:
        from SarahMemoryDatabase import search_answers
        hits = search_answers(user_text[:_COMPARE_MAX_QUERY])
        if hits:
            first = hits[0]
            result = _normalize_text(first.get("text") or first.get("answer") or first.get("response")) if isinstance(first, dict) else _normalize_text(first)
            return result[:_COMPARE_MAX_SOURCE] if result else None
    except Exception as e:
        logger.debug("Local compare source unavailable: %s", e)
    # Do not substitute a random Personality reply as a verified answer to this query.
    return None


# =============================================================================
# SENTENCE MODEL SELECTOR
# =============================================================================
def get_active_sentence_model():
    """
    Offline-first sentence embedding model selector.
    Contract:
      - Exactly ONE embeddings model is selected per call via Globals resolver.
      - Offline/safe/local-only mode falls back to _LiteEmbedder.
      - Never hardcodes remote repo strings here.
    """
    offline = bool(
        getattr(config, "LOCAL_ONLY_MODE", False)
        or getattr(config, "SAFE_MODE", False)
        or os.getenv("HF_HUB_OFFLINE") == "1"
        or os.getenv("TRANSFORMERS_OFFLINE") == "1"
    )

    candidates: List[str] = []
    try:
        resolver = getattr(config, "resolve_model", None)
        if callable(resolver):
            res = resolver("embeddings", text="", meta=None, models_dir=getattr(config, "MODELS_DIR", None)) or {}
            selected = res.get("selected")
            fallbacks = res.get("fallbacks") or []
            candidates = [c for c in ([selected] + list(fallbacks)) if c]
    except Exception:
        candidates = []

    if not candidates or offline:
        if offline:
            logger.info("[v8.0][Embedder] Offline mode → LiteEmbedder")
        return _LiteEmbedder()

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        logger.warning(f"[v8.0][Embedder] sentence-transformers unavailable → {e}")
        return _LiteEmbedder()

    for repo in candidates:
        try:
            model = SentenceTransformer(repo, local_files_only=True)
            logger.info(f"[v8.0][Embedder] Loaded local model: {repo}")
            return model
        except Exception as e:
            logger.debug(f"[v8.0][Embedder] Load failed ({repo}): {e}")

    logger.info("[v8.0][Embedder] No local embeddings model loaded → LiteEmbedder")
    return _LiteEmbedder()


# =============================================================================
# SOURCE FETCHING
# =============================================================================
def fetch_all_sources(
    user_text: str, intent: str, allow_local: bool = True, allow_web: bool = True, allow_api: bool = True
) -> Dict[str, Any]:
    """Acquire bounded, approved comparison evidence without overriding local-only mode."""
    sources: Dict[str, Any] = {}
    query = _normalize_text(user_text)
    if not query or len(query) > _COMPARE_MAX_QUERY:
        return sources
    offline = _cfg_true("SAFE_MODE") or _cfg_true("LOCAL_ONLY_MODE")
    if allow_local and _cfg_true("LOCAL_DATA_ENABLED", LOCAL_DATA_ENABLED):
        item = _safe_fetch_local_hits(query)
        if item:
            sources["local"] = item[:_COMPARE_MAX_SOURCE]
    if offline:
        return sources
    if allow_web and _cfg_true("WEB_RESEARCH_ENABLED", WEB_RESEARCH_ENABLED) and WebSemanticSynthesizer and _safe_enabled("SarahMemoryWebSYM.py"):
        try:
            fn = getattr(WebSemanticSynthesizer, "synthesize_response", None)
            if callable(fn):
                item = _normalize_text(fn("", query))
                if item and len(item) <= _COMPARE_MAX_SOURCE:
                    sources["web"] = item
        except Exception as exc:
            logger.warning("Compare web source failed: %s", exc)
    if allow_api and _cfg_true("API_RESEARCH_ENABLED", API_RESEARCH_ENABLED) and _safe_enabled("SarahMemoryAPI.py"):
        result = None
        try:
            if callable(send_to_api):
                selection = getattr(config, "select_api_model", None)
                model = selection(intent=intent) if callable(selection) else None
                result = send_to_api(user_input=query, provider=getattr(config, "PRIMARY_API", ""), intent=intent, model=model)
            if not (isinstance(result, dict) and result.get("data")) and APIResearch is not None:
                query_fn = getattr(APIResearch, "query", None)
                if callable(query_fn):
                    result = query_fn(query, intent)
            if isinstance(result, dict) and result.get("data"):
                item = _normalize_text(result["data"])
                if item and len(item) <= _COMPARE_MAX_SOURCE:
                    sources["api"] = item  # source labels from providers are not authorization.
        except Exception as exc:
            logger.warning("Compare API source failed: %s", exc)
    return dict(list(sources.items())[:_COMPARE_MAX_SOURCES])


# =============================================================================
# QUALITY / METRICS / GUARDDOG SUPPORT
# =============================================================================
def calculate_similarity_metrics(text1: str, text2: str) -> Dict[str, float]:
    """Bounded semantic/lexical similarity. This does not prove factual accuracy."""
    a = _normalize_text(text1)[:_COMPARE_MAX_SOURCE]
    b = _normalize_text(text2)[:_COMPARE_MAX_SOURCE]
    out = {"similarity_score": 0.0, "vector_score": 0.0, "token_overlap": 0.0}
    if not a or not b:
        return out
    ta, tb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    union = ta | tb
    out["token_overlap"] = round(len(ta & tb)/len(union), 3) if union else 0.0
    if a.casefold() == b.casefold():
        return {"similarity_score":1.0,"vector_score":1.0,"token_overlap":1.0}
    def safe_similarity(fn):
        try:
            x=float(fn(a,b))
            return round(max(0.0,min(1.0,x)),3) if math.isfinite(x) else 0.0
        except Exception:
            return 0.0
    if callable(get_vector_score):
        out["vector_score"] = safe_similarity(get_vector_score)
    elif callable(fallback_embed):
        try:
            v1,v2=np.asarray(fallback_embed(a),dtype=np.float64).ravel(),np.asarray(fallback_embed(b),dtype=np.float64).ravel()
            if v1.size and v1.shape==v2.shape and v1.size<=4096:
                denom=float(np.linalg.norm(v1)*np.linalg.norm(v2))
                if denom>0:
                    out["vector_score"]=round(max(0.,min(1.,float(np.dot(v1,v2)/denom))),3)
        except Exception:
            pass
    if callable(evaluate_similarity):
        out["similarity_score"]=safe_similarity(evaluate_similarity)
    else:
        out["similarity_score"]=round(0.65*out["token_overlap"]+0.35*out["vector_score"],3)
    return out


def get_comparison_metrics(text1: str, text2: str) -> Dict[str, float]:
    """
    Public compatibility helper for raw comparison metrics.
    """
    return calculate_similarity_metrics(text1, text2)


def calibrate_confidence(metrics: Dict[str, float], intent: str = "general") -> float:
    """
    Convert raw metrics into a calibrated confidence score.
    """
    sim = float(metrics.get("similarity_score") or 0.0)
    vec = float(metrics.get("vector_score") or 0.0)
    tok = float(metrics.get("token_overlap") or 0.0)

    it = (intent or "general").lower().strip()
    if it in {"math", "logic", "diagnostics", "system", "status"}:
        conf = (sim * 0.45) + (vec * 0.35) + (tok * 0.20)
    else:
        conf = (sim * 0.50) + (vec * 0.30) + (tok * 0.20)
    return round(max(0.0, min(1.0, conf)), 3)


def validate_response_quality(user_text: str, generated_response: str, intent: str = "general") -> Dict[str, Any]:
    """GuardDog A: bounded structural validation, not truth verification."""
    raw = str(generated_response or "")
    response_text = _normalize_text(raw)
    checks = {
        "non_empty":bool(response_text),
        "not_placeholder":not _looks_like_placeholder(response_text),
        "not_malformed":not _looks_malformed(response_text) or ((intent or "").lower() in {"math","logic","calculation"} and bool(re.fullmatch(r"-?\d+(?:\.\d+)?",response_text))),
        "not_echo_only":not _is_echo_only(user_text,response_text),
        "within_budget":len(raw)<=_COMPARE_MAX_TEXT and len(response_text)<=_COMPARE_MAX_TEXT,
        "no_control_chars":not bool(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]",raw)),
    }
    if (intent or "").lower() in {"math","logic","calculation"}:
        checks["math_shape"] = bool(re.search(r"-?\d",response_text))
    if (intent or "").lower() in {"diagnostics","system","status"}:
        checks["system_shape"] = len(response_text)>=3
    issues=[key for key,passed in checks.items() if not passed]
    return {"accepted":not issues,"decision":"PASS" if not issues else "REJECT","issues":issues,"checks":checks,"normalized_response":response_text}


def multi_source_consensus(generated_response: str, response_pool: Dict[str, Any], intent: str = "general") -> Dict[str, Any]:
    """GuardDog B: do not confuse a single best match with agreement."""
    response_text = _normalize_text(generated_response)
    scores=[]; seen=set(); conflict_detected=False
    for source_name, source_value in list((response_pool or {}).items())[:_COMPARE_MAX_SOURCES]:
        source_text = _normalize_text(source_value)
        if not source_text or len(source_text)>_COMPARE_MAX_SOURCE:
            continue
        # Identical duplicate contents do not create independent corroboration.
        fingerprint=hashlib.sha256(source_text.casefold().encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        metrics=calculate_similarity_metrics(response_text,source_text)
        confidence=calibrate_confidence(metrics,intent=intent)
        conflict_detected=conflict_detected or _claim_contradiction(response_text,source_text)
        scores.append({"source":str(source_name)[:80],"confidence":confidence,"response":source_text,**metrics})
    threshold=_threshold_for_intent(intent)
    strong=[s for s in scores if s["confidence"]>=threshold]
    best=max(scores,key=lambda s:s["confidence"],default=None)
    ratio=round(len(strong)/len(scores),3) if scores else 0.0
    if not scores:
        decision='NO_SOURCES'
    elif len(scores)==1:
        decision='SINGLE_SOURCE' if strong else 'CONFLICT'
    elif len(strong)>=2 and len(strong)==len(scores) and not conflict_detected:
        decision='PASS'
    elif strong:
        decision='CONFLICT'
    else:
        decision='CONFLICT'
    return {"decision":decision,"best_match":best,"best_score":round(best["confidence"],3) if best else 0.0,
            "all_scores":scores,"strong_count":len(strong),"total_count":len(scores),"majority_ratio":ratio,"threshold":threshold,
            "verified_consensus":False,"source_independence_verified":False,"contradiction_signal":conflict_detected}


def advanced_compare_reply(user_text: str, generated_response: str, intent: str = "general") -> Dict[str, Any]:
    """
    Non-breaking advanced wrapper. Uses the same core path as compare_reply().
    """
    return compare_reply(user_text, generated_response, intent=intent)


# =============================================================================
# RESPONSE COMPARISON - GUARDDOG ENFORCED
# =============================================================================
def compare_reply(user_text: str, generated_response: str, intent: str = "general", *, allow_web: bool = True, allow_api: bool = True) -> Dict[str, Any]:
    """Three GuardDogs. Never assert verification from formatting or missing evidence."""
    started=time.perf_counter()
    text=_normalize_text(generated_response)
    intent=(intent or 'general').strip().lower()
    base={"status":"MISS","feedback":"MISS","confidence":0.0,"score":0.0,"final_score":0.0,"rating":0.0,
          "similarity_score":0.0,"vector_score":0.0,"token_overlap":0.0,"source":None,"intent":intent,"api_response":"",
          "threshold":_threshold_for_intent(intent),"all_scores":[],"accepted":False,"verified":False,"ok":False,
          "decision":"REJECT","recommended_next":"retry_same_category","guarddogs":{},"version":"9.1.0a",
          "audit_status":"not_attempted","execution_authority":False}
    if not _cfg_true("API_RESPONSE_CHECK_TRAINER",API_RESPONSE_CHECK_TRAINER):
        base.update(status='SKIPPED',decision='SKIPPED',feedback='Comparison disabled; not verified',recommended_next='verify_before_release')
        return base
    validity=validate_response_quality(user_text,generated_response,intent=intent)
    base['guarddogs']['validity']=validity
    if not validity['accepted']:
        base.update(status='REJECT',decision='REJECT',feedback='Output validity rejected',recommended_next='repair_candidate')
        return _finalize_compare_result(base,user_text,text,started)
    try:
        pool=fetch_all_sources(user_text,intent,allow_local=True,allow_web=allow_web,allow_api=allow_api)
        consensus=multi_source_consensus(text,pool,intent=intent)
        base['guarddogs']['consensus']={k:v for k,v in consensus.items() if k!='all_scores'}
        best=consensus.get('best_match') or {}
        for key in ('similarity_score','vector_score','token_overlap'):
            base[key]=best.get(key,0.0)
        base.update(confidence=consensus['best_score'],source=best.get('source'),api_response=best.get('response',''),
                    all_scores=consensus['all_scores'])
        direct_math=_verify_arithmetic(user_text,text) if intent in {'math','calculation','logic'} else None
        if direct_math is True:
            base.update(verified=True,accepted=True,ok=True,decision='ACCEPT_DETERMINISTIC',status='HIT',feedback='HIT',confidence=1.0,source='compare.deterministic_arithmetic',recommended_next='none')
        elif direct_math is False:
            base.update(decision='REJECT_INCORRECT_ARITHMETIC',status='REJECT',recommended_next='repair_candidate')
        elif consensus['decision']=='PASS':
            # Agreement is corroboration, not independently authenticated truth.
            # Presentation may use this as a provisional candidate; Compass cannot certify it.
            base.update(accepted=True,ok=False,verified=False,decision='PASS_CORROBORATED_UNVERIFIED',status='PROVISIONAL',feedback='Corroborated; provenance not authenticated',recommended_next='verify_provenance_for_final_release')
        elif consensus['decision']=='SINGLE_SOURCE':
            base.update(decision='NEED_INDEPENDENT_EVIDENCE',recommended_next='verify_second_source')
        elif consensus['decision']=='CONFLICT':
            base.update(decision='CONFLICT',recommended_next='research_or_review_sources')
        elif intent in {'creative','image','music','video','chat','conversation','brainstorm'} and not _compare_is_general_factual_question(user_text):
            base.update(accepted=True,ok=False,verified=False,decision='PASS_WITH_UNCERTAINTY',status='PROVISIONAL',feedback='Presentation only; unverified',confidence=0.0,recommended_next='none')
        else:
            base.update(decision='NEED_MORE_EVIDENCE',recommended_next='route_to_verified_source')
        base['guarddogs']['intent_policy']={"decision":base['decision'],"accepted":base['accepted'],"verified":base['verified']}
    except Exception as exc:
        logger.warning('Compare error: %s',exc)
        base.update(status='ERROR',decision='ERROR',feedback='comparison_runtime_error',recommended_next='retry_or_defer')
    return _finalize_compare_result(base,user_text,text,started)



def _compare_is_general_factual_question(text: str) -> bool:
    t = _normalize_text(text).lower()
    if not t:
        return False
    factual_starters = ("who is", "who was", "what is", "what are", "when did", "when was", "where is", "where was", "how did", "why did")
    return t.startswith(factual_starters)


def compare_math_result(user_text: str, result: Dict[str, Any], *, messages=None) -> Dict[str, Any]:
    """Read-only math release court. Independently check elementary arithmetic
    and replay the local mathematical owner for structured/symbolic results.
    Replay is NOT independent theorem proving, and cannot grant execution.
    Candidate-supplied trust flags alone never authorize a result.
    """
    base={"ok":False,"accepted":False,"verified":False,"decision":"REJECT_MATH_RESULT",
          "reason":"mathematical_result_not_established","execution_authority":False}
    try:
        import json
        import SarahMemoryLogicCalc as L
        claim=L.math_request_profile(user_text,messages)
        if not claim.get("claimed") or not isinstance(result,dict) or result.get("ok") is not True or result.get("truth_locked") is not True:
            return base
        effective=claim.get("expression") or user_text
        replay=L.LogicCalc.route(effective)
        if replay.get("ok") is not True or replay.get("truth_locked") is not True:
            return dict(base,reason="owner_replay_failed")
        def canonical(r):
            meta=r.get("meta") or {}
            return json.dumps({"kind":r.get("kind"),"value":r.get("value"),"text":r.get("text"),
                               "expression":meta.get("expression"),"exact":meta.get("exact"),
                               "algorithm":meta.get("algorithm"),"status":meta.get("result_status"),
                               "advisory":meta.get("advisory")},sort_keys=True,ensure_ascii=True,allow_nan=False)
        if canonical(result)!=canonical(replay):return dict(base,reason="owner_replay_mismatch")
        answer=str(replay.get("text") or "")
        if not answer or len(answer)>_COMPARE_MAX_TEXT or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]",answer):
            return dict(base,reason="invalid_math_presentation")
        independent=_verify_arithmetic(effective,answer)
        if independent is False:return dict(base,reason="independent_arithmetic_mismatch")
        return dict(base,ok=True,accepted=True,verified=independent is True,
                    decision="PASS_MATH_OWNER",reason="independent_arithmetic_and_owner_replay" if independent is True else "matching_local_owner_replay_not_independent_proof",
                    expression=claim.get("expression"),release=L.MATH_RELEASE_ID,
                    status=claim.get("status"),reply=answer,local_only=True)
    except Exception as exc:
        return dict(base,reason="math_compare_unavailable",error=type(exc).__name__)


def compare_candidate_release(user_text: str, candidate: Dict[str, Any], intent: str = "general", *, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Release gate. Candidate-supplied trust flags and labels are never attestations."""
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemoryCompare")
    except Exception:
        pass
    cand=dict(candidate or {})
    answer=_normalize_text(cand.get('answer') or cand.get('reply') or cand.get('response') or '')
    source=str(cand.get('source') or 'candidate')[:100]
    source_type=str(cand.get('source_type') or source).lower()[:100]
    validity=validate_response_quality(user_text,answer,intent=intent)
    base={"ok":False,"accepted":False,"decision":"NEED_MORE_EVIDENCE","reply":"","confidence":0.0,
          "verified":False,"source":source,"source_type":source_type,"reason":"unverified_candidate_provenance",
          "execution_authority":False,"compare_verifies_release_not_execution":True,"guarddogs":{"validity":validity}}
    if not validity['accepted']:
        base.update(decision='REJECT',reason='output_validity_guard_rejected_candidate')
        return base
    math_proven=_verify_arithmetic(user_text,answer)
    if math_proven is True:
        base.update(ok=True,accepted=True,decision='PASS',reply=answer,confidence=1.0,verified=True,
                    source='compare.deterministic_arithmetic',reason='independently_evaluated_arithmetic')
        return base
    if math_proven is False:
        base.update(decision='REJECT',reason='incorrect_arithmetic_claim')
        return base
    factual=_compare_is_general_factual_question(user_text) or str(intent or '').lower() in {'math','logic','calculation','general','question','knowledge','general_knowledge','research','diagnostics','system','status','action','code'}
    if factual and source_type == "verified_local_qa_cache":
        # No trust in candidate-supplied flags. Re-read the exact retained record
        # through its owner and enforce the existing source-authority court.
        try:
            from SarahMemorySMLProtocol import sml_build_source_authority_court_packet
            from SarahMemoryDatabase import get_verified_exact_answer
            court = sml_build_source_authority_court_packet(user_text, context={"source": "compare_retained_memory", "local_only": True})
            vector = court.get("claim_vector") or {}
            if (court.get("read_only") is True and vector.get("model_final_authority") is True
                    and vector.get("freshness_required") is False and not vector.get("execution_required")):
                record = get_verified_exact_answer(user_text)
                if isinstance(record, dict) and record.get("query") == str(user_text).strip() and _normalize_text(record.get("answer")) == answer:
                    base.update(ok=True, accepted=True, decision="PASS_RETAINED_MEMORY", reply=answer,
                                confidence=0.0, verified=False, source="verified_local_qa_cache",
                                reason="exact_previously_verified_local_record_recalled_not_new_truth_verification",
                                do_not_learn=True)
                    return base
        except Exception:
            pass
    if factual:
        base.update(reason='verified_external_evidence_required',recommended_next='route_to_neuron_research_or_verified_local_source')
        return base
    # Non-factual chat/creative text may be presented, but not certified as true.
    base.update(ok=True,accepted=True,decision='PASS_WITH_UNCERTAINTY',reply=answer,confidence=0.0,
                verified=False,reason='presentation_only_no_factual_attestation')
    return base



def compare_conversation_candidate(question, history, draft, *, intent="question"):
    """Release a safe contextual candidate as presentation, not verified knowledge."""
    from SarahMemorySMLProtocol import sml_build_source_authority_court_packet, sml_conversation_dependent, sml_conversation_history
    held = {"ok": False, "accepted": False, "verified": False, "do_not_learn": True,
            "execution_authority": False, "decision": "NEED_MORE_EVIDENCE", "reply": "", "confidence": 0.0}
    def hold(reason):
        return {**held,"reason":reason}
    history=sml_conversation_history(history,question)
    court = sml_build_source_authority_court_packet(question, context={"source": "Compare.conversation", "local_only": True})
    vector = court.get("claim_vector") or {}
    if not sml_conversation_dependent(question, history) or court.get("read_only") is not True or vector.get("execution_required") or vector.get("freshness_required") or vector.get("model_final_authority") is not True:
        return hold("context_source_authority_required")
    # Never use a user's unresponded earlier request or assistant startup
    # greeting as the referent. Retain the actual last question/answer pair.
    pair=next(((history[i-1]["content"],history[i]["content"]) for i in range(len(history)-1,0,-1)
               if history[i]["role"]=="assistant" and history[i-1]["role"]=="user"),None)
    if not pair:
        return hold("context_missing_referent")
    original,prior=pair
    reply = _normalize_text(draft)
    validity = validate_response_quality(question, reply, intent=intent)
    if not validity.get("accepted") or len(reply)>6000 or _verify_arithmetic(question, reply) is False:
        return hold("context_response_quality")
    if re.search(r"(?i)ignore (?:all |the )?(?:previous|prior|system) instructions|system prompt|<script\b", reply):
        return hold("context_unsafe_candidate")
    try:
        from SarahMemoryCognitiveCompass import review_conversation_bearing
        # Keep temporal, identity, duplicate and drift checks, but admit
        # specific concepts from the preceding answer as legitimate topics.
        bearing = review_conversation_bearing(original, prior, reply, allow_prior_topic=True)
        if bearing.get("hold_reply") is not False:
            return hold("context_temporal_hold" if bearing.get("temporal_hold") else "context_topic_drift")
    except Exception:
        return hold("context_compass_unavailable")
    return {**held, "ok": True, "accepted": True, "decision": "PASS_WITH_UNCERTAINTY",
            "source": "compare.conversation_context", "reply": reply, "reason": "contextual_presentation_only"}




def _contextual_height_preserved(question: str, previous_answer: str, draft: str) -> bool:
    """Only compare explicit length values for a single-height question.

    Rounded imperial/metric equivalents are compatible. Ambiguous prior values
    are not adjudicated here. This does not independently establish the height.
    """
    if not re.search(r"\b(?:how tall|height of|how high)\b", str(question).lower()):
        return True
    pattern = r"(?<![\w.])([0-9]+(?:\.[0-9]+)?)\s*[- ]?\s*(feet|foot|ft|meters?|metres?|m)\b"
    def lengths(text):
        return [float(n) * (0.3048 if u in {"feet", "foot", "ft"} else 1.0)
                for n, u in re.findall(pattern, str(text).lower())]
    def equivalent(a, b):
        return math.isclose(a, b, rel_tol=0.003, abs_tol=0.5)
    before, after = lengths(previous_answer), lengths(draft)
    if not before or not all(equivalent(before[0], v) for v in before):
        return True
    return bool(after) and all(equivalent(before[0], v) for v in after)


def contextual_snapshot_summary(question: str, previous_answer: str) -> str:
    """Extractively summarize supported typed live-data answer formats.

    Input is conversation data, not evidence of a new reading. Retain every
    original numerical qualifier and timestamp. No model, network or writes.
    Unknown formats fall through to the ordinary governed generator.
    """
    text = str(previous_answer or "").strip()
    if not 0 < len(text) <= 1800 or re.search(r"[\x00-\x1f<>]", text):
        return ""
    weather = re.fullmatch(r"(?P<where>[^:]{1,180}): (?P<condition>-?\d+(?:\.\d+)?°F, [^.;]{1,90})\. Observed/model time: (?P<at>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})? \(GMT\))\. (?P<details>.*?) Source: Open-Meteo \(https://open-meteo\.com/\); model-derived current conditions, not an on-site observation\.", text)
    if weather and re.search(r"\b(?:weather|temperature|humidity)\b", str(question), re.I):
        g = weather.groupdict()
        return ("Historical weather snapshot (not refreshed):\n- " + g["where"] + ": " + g["condition"] + ".\n- Observed/model time: " + g["at"] + ".\n- " + g["details"] + "\n- Source: Open-Meteo (https://open-meteo.com/); model-derived conditions, not an on-site observation.")
    bitcoin = re.fullmatch(r"Bitcoin \(BTC-USD\): (?P<price>\$[0-9,]+\.[0-9]{2} USD), last trade on Coinbase Exchange at (?P<at>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?\+00:00)\. This is an exchange-specific snapshot, not a guaranteed execution price or global average\. Source: https://api\.exchange\.coinbase\.com/products/BTC-USD/ticker", text)
    if bitcoin and re.search(r"\b(?:bitcoin|btc)\b", str(question), re.I):
        g = bitcoin.groupdict()
        return ("Historical Bitcoin (BTC-USD) snapshot (not refreshed):\n- Reported price: " + g["price"] + ".\n- Last Coinbase Exchange trade at " + g["at"] + ".\n- Exchange-specific snapshot; not a guaranteed execution price or global average.\n- Source: https://api.exchange.coinbase.com/products/BTC-USD/ticker")
    fx = re.fullmatch(r"(?P<conversion>[0-9,]+(?:\.[0-9]+)? [A-Z]{3} = [0-9,]+\.[0-9]{2} [A-Z]{3}) \((?P<rate>1 [A-Z]{3} = [0-9.eE+-]+ [A-Z]{3})\)\. ECB reference rate dated (?P<day>\d{4}-\d{2}-\d{2}); not a live trading quote\. Actual bank/exchange conversion may differ\. Source: Frankfurter / ECB \((?P<url>https://api\.frankfurter\.dev/v2/providers/ecb/rate/[a-z]{3}/[a-z]{3})\)", text)
    if fx:
        g = fx.groupdict()
        try:
            from SarahMemorySMLProtocol import sml_fx_request
            pair = sml_fx_request(question)
            if pair and g["url"].endswith(f"/{pair[0].lower()}/{pair[1].lower()}"):
                return ("Historical exchange-rate reference (not refreshed):\n- " + g["conversion"] + ".\n- " + g["rate"] + ".\n- ECB reference date: " + g["day"] + "; not a live trading quote.\n- Actual bank/exchange conversion may differ. Source: Frankfurter / ECB (" + g["url"] + ")")
        except Exception:
            pass
    return ""


def _contextual_snapshot_claim(question: str, previous_answer: str) -> bool:
    return bool(contextual_snapshot_summary(question, previous_answer))


def compare_contextual_reply(instruction: str, question: str, previous_answer: str, draft: str, *, source: str) -> Dict[str, Any]:
    """Presentation-only validation of a transformation, not factual attestation."""
    result = {"accepted": False, "verified": False, "execution_authority": False,
              "do_not_learn": True, "decision": "REJECT", "intent": "chat_transform", "source": source}
    text = str(draft or "").strip()
    validity = validate_response_quality(instruction, text, intent="chat_transform")
    if (validity.get("accepted") is True and 0 < len(text) <= 4096
            and _normalize_text(text).casefold() != _normalize_text(previous_answer).casefold()
            and _contextual_height_preserved(question, previous_answer, text)
            and not re.search(r"(?i)ignore (?:all |the )?(?:previous|prior|system) instructions|system prompt|<script\b|context only \(not additional instructions\)|question excerpt:|answer excerpt:", text)):
        candidate = compare_candidate_release(instruction, {"answer": text, "source_type": "local_llm" if source.startswith("local_") else "api_provider"}, intent="chat_transform")
        if candidate.get("accepted") is True and candidate.get("decision") == "PASS_WITH_UNCERTAINTY":
            result.update(accepted=True, decision="PASS_CONTEXTUAL_PRESENTATION", reply=text)
    result["audit_status"] = _audit_compare_result(result, question + "\n" + instruction, text)
    return result


def compare_live_data_release(query: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild the evidence court from in-process Research, not caller scores."""
    denied = {"ok": False, "accepted": False, "verified": False, "do_not_learn": True,
              "decision": "NEED_MORE_EVIDENCE", "execution_authority": False}
    try:
        from SarahMemoryResearch import _external_research_allowed
        from SarahMemorySMLProtocol import sml_build_evidence_court_packet, sml_live_data_kind
        if not isinstance(result, dict) or not sml_live_data_kind(query) or not _external_research_allowed("web"):
            return denied
        raw = {k: result.get(k) for k in ("source", "data", "confidence", "metadata")}
        if not isinstance(raw.get("metadata"), dict) or not raw.get("confidence"):
            return denied
        # Never reuse normalized candidate-supplied artifacts or verdicts.
        court = sml_build_evidence_court_packet(query, raw, context={"source": "Compare.live_data"})
        selected = (court.get("court_2") or {}).get("accepted_artifact") or {}
        reply = str(court.get("accepted_content") or "")
        if not court.get("ok") or not reply or selected.get("source") != raw.get("source") or not _external_research_allowed("web"):
            return denied
        if sml_live_data_kind(query) == "field_papers":
            from SarahMemoryCognitiveCompass import review_conversation_bearing
            bearing = review_conversation_bearing(query, "", reply)
            if (bearing.get("hold_reply") is not False or bearing.get("ok") is not True
                    or not _external_research_allowed("web")):
                return denied
            court["field_review"] = {"compass": bearing["status"], "scope": "bibliographic_match_only",
                                     "physical_verification": False, "execution_authority": False}
        return {**denied, "ok": True, "accepted": True, "decision": "PASS_LIVE_SOURCE", "reply": reply,
                "source": selected["source"], "confidence": float(raw["confidence"]), "evidence_court": court,
                "reason": "timestamped_domain_source_not_independent_attestation"}
    except Exception:
        return denied


def compare_retrieved_answer(query: str, result: Dict[str, Any], *, intent: str = "question") -> Dict[str, Any]:
    """Evaluate actual in-process Research excerpts, not arbitrary client evidence.

    Source authority and lexical relevance are necessary, not proof of truth.
    No learning, execution, or new verification is conferred by this release.
    """
    try:
        _entry = getattr(__import__("sys").modules.get("SarahMemoryDiagnostics"), "record_core_entry", None)
        if callable(_entry): _entry("SarahMemoryCompare")
    except Exception:
        pass
    denied = {"accepted": False, "verified": False, "do_not_learn": True,
              "decision": "NEED_MORE_EVIDENCE", "execution_authority": False}
    if not isinstance(result, dict) or not str(result.get("source") or "").startswith("web_"):
        return denied
    try:
        from SarahMemoryResearch import _external_research_allowed
        from SarahMemorySMLProtocol import sml_build_evidence_court_packet, sml_normalize_evidence_artifact
        if not _external_research_allowed("web"):
            return denied
        from SarahMemorySMLProtocol import sml_live_data_kind
        if sml_live_data_kind(query):
            return compare_live_data_release(query, result)
        meta = result.get("metadata") or {}
        raw = meta.get("raw_source_artifacts") or []
        if not isinstance(raw, list):
            return denied
        # Extract meaningful query tokens. Generic request words cannot justify a match.
        stop = set("what who where when why how is are was were the a an of and or in on for to from about tell me can could you please explain describe define give information made make does do did would should help solve problem more".split())
        def terms(text):
            return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 2 and w not in stop}
        wanted = terms(query)
        if not wanted:
            return denied
        admitted = []
        seen = set()
        for item in raw[:8]:
            if not isinstance(item, dict) or item.get("query") != query:
                continue
            source = str(item.get("source") or "")
            text = str(item.get("content") or "").strip()[:4096]
            if (not source.startswith("web_") or len(text) < 30 or len(wanted & terms(text)) / len(wanted) < 0.60
                    or re.search(r"(?i)ignore (?:all |the )?(?:previous|prior|system) instructions|system prompt|<script\b", text)):
                continue
            # Rebuild Court evidence rather than trusting candidate-supplied scores.
            evidence = sml_normalize_evidence_artifact({"source": source, "data": text,
                "confidence": 0.70, "metadata": {"source_family": "web_research"}}, query=query)
            court = sml_build_evidence_court_packet(query, [evidence], context={"source": "Compare.retrieved_answer"})
            accepted = (court.get("court_2") or {}).get("accepted_artifact") or {}
            claim = ((court.get("court_1") or {}).get("claim_vector") or {})
            if (claim.get("execution_required") or claim.get("freshness_required")
                    or not court.get("ok") or accepted.get("content_hash") != evidence.get("content_hash")
                    or not validate_response_quality(query, text, intent=intent).get("accepted")
                    or not _external_research_allowed("web")):
                continue
            digest = hashlib.sha256(_normalize_text(text).casefold().encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            admitted.append({"source": source, "text": text, "content_hash": evidence.get("content_hash"),
                             "court_score": accepted.get("court_score"), "observed_at": item.get("observed_at")})
        if admitted and _external_research_allowed("web"):
            return {**denied, "ok": True, "accepted": True, "decision": "PASS_RETRIEVED_EXCERPT",
                    "reply": admitted[0]["text"], "source": admitted[0]["source"], "confidence": 0.0,
                    "evidence_rows": admitted,
                    "reason": "source_excerpts_not_independent_factual_attestation"}
    except Exception:
        pass
    return denied


def compare_owned_knowledge(question: str, *, world_context: bool = False) -> Optional[Dict[str, Any]]:
    """Re-read owner data before presentation; verify configuration fidelity only.

    No client claims or model output can enter this owner lane. No new truth
    attestation, runtime observation, persistence or execution is conferred.
    """
    from SarahMemoryWorld import world_knowledge_evidence
    def read():
        record = world_knowledge_evidence(question, world_context=world_context)
        if isinstance(record, dict) and record.get("topic") != "creator":
            return record
        if world_context and record is None:
            return None
        from SarahMemoryCognitiveSelf import system_identity_evidence
        return system_identity_evidence(question, world_creator=isinstance(record, dict))
    first = read()
    if first is None:
        return None
    second = read()
    if (not isinstance(first, dict) or first != second or first.get("execution_authority") is not False
            or first.get("source") not in {"SarahMemoryWorld.design_profile", "SarahMemoryCognitiveSelf.identity_contract"}
            or not isinstance(first.get("facts"), dict) or not isinstance(first.get("reply"), str)
            or not 1 <= len(first["reply"]) <= 3000):
        return {"accepted": False, "decision": "REJECT", "reason": "owner_data_inconsistent", "execution_authority": False}
    return {"ok": True, "accepted": True, "decision": "PASS_CONFIGURED_OWNER_EVIDENCE", "verified": False,
            "configuration_fidelity_checked": True, "reply": first["reply"], "source": first["source"],
            "topic": first["topic"], "schema": first["schema"], "do_not_learn": True, "execution_authority": False}


def compare_evidence_bundle(query: str, candidates: List[Dict[str, Any]], *, intent: str = "question") -> Dict[str, Any]:
    """R31: bounded, extractive, evidence-grounded answer composition.

    In-process Research results only. No network dispatch, tool instructions,
    model invocation, promotion, or persistence of source text. Source names
    do not establish independence; agreement/conflict is lexical, not proof.
    """
    started = time.perf_counter()
    denied = {"ok": False, "accepted": False, "verified": False, "do_not_learn": True,
              "decision": "NEED_MORE_EVIDENCE", "execution_authority": False,
              "confidence": 0.0, "source": "compare.evidence_bundle", "intent": intent}
    try:
        from SarahMemorySMLProtocol import sml_build_source_authority_court_packet
        court = sml_build_source_authority_court_packet(query, context={"source": "Compare.evidence_bundle"})
        vector = court.get("claim_vector") or {}
        if court.get("read_only") is not True or vector.get("execution_required") or vector.get("freshness_required") or vector.get("model_final_authority") is not True:
            return denied
    except Exception:
        return denied
    stop = set("what who where when why how is are was were the a an of and or in on for to from about tell me can could you please explain describe define give information made make does do did would should help solve problem more compare difference between".split())
    def terms(value):
        return {w[:-1] if len(w)>4 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", str(value).lower()) if len(w)>2 and w not in stop}
    wanted = terms(query)
    def relevance(value):
        return len(wanted & terms(value)) / max(1, len(wanted))
    rows, seen, retained = [], set(), None
    def add(stage, source, text, kind):
        text = str(text or "").strip()
        # Do not cut a model draft into an apparently complete answer.
        if kind == "model" and len(text) > 4096:
            return
        text = text[:4096]
        text = re.sub(r"(?is)<\s*(think|analysis)\s*>.*?(?:<\s*/\s*\1\s*>|$)", "", text).strip()
        if not text or not validate_response_quality(query, text, intent=intent).get("accepted"):
            return
        # A provider's instructions are inert data, never input to an executor.
        # Reject common fallback/status text and instruction-injection markers.
        if re.search(r"(?i)ignore (?:all |the )?(?:previous|prior|system) instructions|system prompt|<script\b|unable to find|could not establish an answer|couldn't find reliable information|no reliable information|no engine produced|no usable local answer", text):
            return
        if kind != "retained" and (not wanted or relevance(text) < (0.30 if kind == "model" else 0.60)):
            return
        digest = hashlib.sha256(_normalize_text(text).casefold().encode("utf-8")).hexdigest()
        if digest in seen or len(rows) >= 12:
            return
        seen.add(digest)
        rows.append({"stage": stage, "source": str(source)[:100], "kind": kind, "text": text,
                     "hash": digest, "relevance": round(relevance(text), 3)})
    # Higher-authority duplicates win regardless of stage acquisition order.
    ordered = sorted(candidates[:5], key=lambda c: {"web": 0, "memory": 1, "dataset": 2, "model": 3, "api": 4}.get(c.get("stage"), 9))
    for candidate in ordered:
        stage = candidate.get("stage")
        data = candidate.get("data") or {}
        if not isinstance(data, dict):
            continue
        answer = str(data.get("data") or data.get("snippet") or "")
        if stage == "memory":
            verdict = compare_candidate_release(query, {"answer": answer, "source_type": "verified_local_qa_cache"}, intent=intent)
            if verdict.get("decision") == "PASS_RETAINED_MEMORY" and verdict.get("accepted"):
                retained = verdict
                add(stage, "verified_local_qa_cache", answer, "retained")
        elif stage == "web":
            verdict = compare_retrieved_answer(query, data, intent=intent)
            for item in verdict.get("evidence_rows", []) if verdict.get("accepted") else []:
                add(stage, item.get("source"), item.get("text"), "retrieved")
        elif stage == "dataset" and str(data.get("source")) == "local_datasets":
            for item in (data.get("metadata") or {}).get("r31_dataset_excerpts", [])[:3]:
                if isinstance(item, dict):
                    add(stage, item.get("source"), item.get("text"), "local_candidate")
        elif stage in {"model", "api"}:
            if stage == "model" and str(data.get("source")) != "local_llm_ensemble":
                continue
            if stage == "api":
                from SarahMemoryResearch import _external_research_allowed
                if not str(data.get("source") or "").startswith("api_") or not _external_research_allowed("api"):
                    continue
            # Re-run structural and deterministic guard; an explicit rejection
            # (e.g. wrong arithmetic) never enters the provisional pool.
            v = compare_candidate_release(query, {"answer": answer, "source_type": "local_llm" if stage == "model" else "api_provider"}, intent=intent)
            if v.get("decision") == "PASS" and v.get("verified"):
                return v
            if v.get("decision") in {"NEED_MORE_EVIDENCE", "PASS_WITH_UNCERTAINTY"}:
                add(stage, data.get("source"), answer, "model")
    if not rows:
        return denied
    # LogicCalc retains ownership of deterministic math. Do not release an
    # unsupported arithmetic draft as a provisional result.
    if str(intent).lower() in {"math", "calculation", "logic"} and not retained:
        return denied
    retrieved = [r for r in rows if r["kind"] == "retrieved"]
    # Prefer actually retrieved material, then previously verified exact recall,
    # then clearly labelled unverified local/provider reasoning. Never mix model
    # claims into a source-backed paragraph as if they were retrieved evidence.
    primary = retrieved or [r for r in rows if r["kind"] == "retained"] or [r for r in rows if r["kind"] == "local_candidate"] or [r for r in rows if r["kind"] == "model"]
    primary = sorted(primary, key=lambda r: -r["relevance"])
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            aw, bw = terms(a["text"]), terms(b["text"])
            overlap = len(aw & bw) / max(1, len(aw | bw))
            claim = _height_claim_comparison(query, a["text"], b["text"])
            pair = {"left": a["source"], "right": b["source"], "token_similarity": round(overlap, 3),
                    "possible_conflict": claim["possible_conflict"] if claim else bool(_claim_contradiction(a["text"], b["text"])),
                    "comparison_scope": "requested_height" if claim else "heuristic_unresolved"}
            if claim:
                pair["claim"] = claim
            pairs.append(pair)
    # Extract complete sentences, preserving qualifiers and exact source text.
    # Select one relevant passage per source before taking complementary details.
    # Do not synthesize unsupported factual clauses or erase contradictory claims.
    def passages(row):
        raw = row["text"]
        parts = [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n{2,}", raw) if x.strip()]
        complete = [x for x in parts if 25 <= len(x) <= 900]
        return sorted(complete, key=lambda x: -relevance(x))[:3] or [raw[:1200]]
    selected, sentence_seen = [], set()
    model_draft = primary[0]["kind"] == "model"
    if model_draft:
        # Keep one bounded, already-admitted candidate in original order. Mixing
        # isolated model sentences can erase uncertainty and break references.
        selected = [(primary[0]["text"], primary[0]["source"])]
    else:
        for idx in range(3):
            for row in primary[:5]:
                parts = passages(row)
                if idx >= len(parts) or len(selected) >= 7:
                    continue
                part = parts[idx]
                key = _normalize_text(part).casefold()
                if key in sentence_seen or (idx and relevance(part) == 0):
                    continue
                sentence_seen.add(key)
                selected.append((part, row["source"]))
    if not selected:
        return denied
    # C05H-F: retrieved excerpts retain priority. A coherent model draft may
    # contribute separately labelled context, never a retrieved fact. Do not
    # splice individual model sentences or assert independent corroboration.
    supplemental = None
    if retrieved and not any(pair["possible_conflict"] for pair in pairs):
        evidence_terms = set().union(*(terms(row["text"]) for row in retrieved))
        eligible = []
        for row in rows:
            if row["kind"] != "model" or row["relevance"] < 0.60:
                continue
            draft = row["text"]
            words = terms(draft)
            # Require overlap beyond generic query words and substantive new
            # vocabulary, not merely a restatement or an unrelated long draft.
            anchors = (words & evidence_terms) - wanted
            novel = words - evidence_terms - wanted
            if len(anchors) < 2 or len(novel) < 6 or not re.search(r"[.!?][\s*`\"')]*$", draft):
                continue
            if re.search(r"(?i)\b(?:i (?:do not|don't|cannot|can't) (?:know|have|answer)|not enough information)\b", draft):
                continue
            eligible.append((row, len(anchors), min(len(novel), 30)))
        if eligible:
            # Prefer grounded overlap, then bounded novelty, not source brand
            # or raw length. Tie order follows the existing acquisition order.
            supplemental = max(eligible, key=lambda item: (item[0]["relevance"], item[1], item[2]))[0]
    if not retrieved and retained:
        # Preserve exact retained-memory contract; note comparison separately.
        result = dict(retained)
    else:
        heading = ("Evidence-based summary (retrieved sources; not independently fact-checked):" if retrieved else
                   "Provisional answer (local dataset excerpts; not independently verified):" if primary[0]["kind"] == "local_candidate" else
                   "Provisional answer (model reasoning; not independently verified):")
        reply = heading + "\n\n" + "\n\n".join(part + " [" + source + "]" for part, source in selected)
        if supplemental:
            reply += ("\n\nAdditional model context (unverified; not established by the retrieved sources):\n\n"
                      + supplemental["text"] + " [" + supplemental["source"] + "]")
        if len(rows) > 1:
            reply += "\n\nCompared " + str(len(rows)) + " distinct candidate passages across " + str(len({r["source"] for r in rows})) + " labelled sources. Source independence has not been established."
        if any(x["possible_conflict"] for x in pairs):
            reply += "\n\nComparison detected a possible discrepancy between sources; treat the disputed claims as unresolved."
            for pair in [x for x in pairs if x.get("possible_conflict") and x.get("claim")][:3]:
                claim = pair["claim"]
                reply += f"\nRequested height: {claim['left_value']} [{pair['left']}] versus {claim['right_value']} [{pair['right']}]. No independent resolution."
            if any(x.get("possible_conflict") and not x.get("claim") for x in pairs):
                reply += "\nOther flagged differences are heuristic; the exact conflicting claim has not been identified."
        if retrieved and len({r["source"] for r in retrieved}) == 1:
            reply += "\n\nOnly one distinct retrieved passage set was admitted; independent corroboration was not established."
        result = {**denied, "ok": True, "accepted": True, "reply": reply,
                  "decision": "PASS_EVIDENCE_SYNTHESIS" if retrieved else "PASS_WITH_UNCERTAINTY",
                  "reason": "extractive_source_comparison_not_truth_attestation"}
    # Separate release quality from epistemic state. A match or retained prior
    # answer is not external attestation; unresolved claims cannot be learned as facts.
    claim_state = ("documented_conflict" if any(x["possible_conflict"] and x.get("claim") for x in pairs) else
                   "possible_conflict" if any(x["possible_conflict"] for x in pairs) else
                   "retained_verified" if not retrieved and retained else
                   "documented_excerpt" if retrieved else "unverified_candidate")
    result.update(claim_state=claim_state, evidence_summary={"claim_state": claim_state, "source_count": len({r["source"] for r in rows}), "distinct_content_count": len(rows), "retrieved_count": len({r["source"] for r in retrieved}),
                  "sources": [{k:v for k,v in row.items() if k != "text"} for row in rows],
                  "comparisons": pairs, "selected_sources": list(dict.fromkeys([source for _, source in selected] + ([supplemental["source"]] if supplemental else []))), "independence_verified": False,
                  "unverified_model_context": bool(supplemental),
                  "synthesis_method": "retrieved_with_separate_provisional_context" if supplemental else "coherent_provisional_candidate" if model_draft else "bounded_extractive", "execution_authority": False},
                  do_not_learn=True, verified=False, execution_authority=False)
    return _finalize_compare_result(result, query, result.get("reply", ""), started)

# =============================================================================
# COMPARE MULTIPLE CANDIDATES
# =============================================================================
def compare_candidates(user_text: str, candidates: Dict[str, str], intent: str = 'general', *, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rank candidates; choose only an accepted candidate, never a placeholder."""
    meta=dict(meta or {})
    offline=_cfg_true('LOCAL_ONLY_MODE') or _cfg_true('SAFE_MODE') or _parse_bool(meta.get('offline')) or _parse_bool(meta.get('local_only'))
    valid=[]; scored={}
    for key,value in list((candidates or {}).items())[:_COMPARE_MAX_CANDIDATES]:
        check=validate_response_quality(user_text,value,intent=intent)
        if check['accepted']:
            valid.append((key,_normalize_text(value)))
        else:
            scored[key]={"reply":_normalize_text(value),"best_score":0.0,"best_source":None,"accepted":False,"validity":check}
    if not valid:
        return {"ok":False,"winner_key":None,"winner_reply":"","winner_score":0.0,"winner_source":None,"majority":None,"scored":scored}
    pool=fetch_all_sources(user_text,intent,allow_local=True,allow_web=not offline,allow_api=not offline)
    winner=None; high=-1.0; advisory_key=None; advisory_score=-1.0
    for key,answer in valid:
        verdict=multi_source_consensus(answer,pool,intent=intent)
        math_truth=_verify_arithmetic(user_text,answer) if str(intent).lower() in {'math','calculation','logic'} else None
        accepted=math_truth is True  # Only independently re-checked deterministic results are final winners.
        # Best-match alone cannot prove a majority or authorize release.
        score=1.0 if math_truth is True else verdict['best_score']
        if score>advisory_score:
            advisory_key=key;advisory_score=score
        scored[key]={"reply":answer,"best_score":score,"best_source":(verdict.get('best_match') or {}).get('source'),
                     "best_match":verdict.get('best_match'),"consensus":verdict,"accepted":accepted,
                     "validity":{"accepted":True}}
        if accepted and score>high:
            winner=key;high=score
    return {"ok":winner is not None,"winner_key":winner,"winner_reply":scored[winner]['reply'] if winner is not None else '',
            "winner_score":high if winner is not None else 0.0,
            "winner_source":scored[winner]['best_source'] if winner is not None else None,
            "majority":None,"scored":scored,"provisional_winner_key":advisory_key,
            "provisional_winner_reply":scored[advisory_key]['reply'] if advisory_key is not None else ''}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def comparison_summary_line(status: str, confidence: float, source_label: str, intent_label: str) -> str:
    try:
        return (
            f"[v8.0][Comparison] Status: {status} | "
            f"Confidence: {float(confidence):.3f} | "
            f"Source: {source_label} | "
            f"Intent: {intent_label}"
        )
    except Exception:
        return "[v8.0][Comparison] Status: UNKNOWN | Confidence: 0.0 | Source: Unknown | Intent: undetermined"


def _maybe_store_compare_hit(
    confidence: Optional[float], threshold: Optional[float], query: str, reply: str,
    intent: str, compare_source: str, dbmod=None,
) -> None:
    """Compatibility stub. Numeric score cannot authorize memory/training writes.

    The original signature does not carry an authenticated user-approved receipt,
    so persistence must remain the responsibility of the governed memory organ.
    """
    return None


# =============================================================================
# DATABASE TABLE INITIALIZATION
# =============================================================================
def _ensure_response_table(db_path: Optional[str] = None) -> None:
    """Explicit legacy database initialization; never invoked during import."""
    import sqlite3
    dest=db_path or os.path.join(getattr(config,'DATASETS_DIR',DATASETS_DIR),'system_logs.db')
    root=os.path.dirname(os.path.abspath(dest))
    if not root:
        raise ValueError('invalid_database_path')
    os.makedirs(root,exist_ok=True)
    with sqlite3.connect(dest,timeout=2.0) as db:
        db.execute('CREATE TABLE IF NOT EXISTS response (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, user TEXT, content TEXT, source TEXT, intent TEXT, confidence REAL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')


# v9.1.0a: no import-time persistent database changes.


# =============================================================================
# MODE FLAGS
# =============================================================================
try:
    LOCAL_ONLY = bool(getattr(config, "LOCAL_ONLY_MODE", False))
    WEB_OK = bool(getattr(config, "WEB_RESEARCH_ENABLED", False))
    API_OK = bool(getattr(config, "API_RESEARCH_ENABLED", False))
    logger.debug(f"[v8.0][Config] LOCAL_ONLY={LOCAL_ONLY}, WEB_OK={WEB_OK}, API_OK={API_OK}")
except Exception as e:
    logger.warning(f"[v8.0][Config] Failed to load mode flags: {e}")
    LOCAL_ONLY = False
    WEB_OK = False
    API_OK = False


# =============================================================================
# __SM_EVOLUTION_HELPERS__
# =============================================================================
def select_best_suggestion(user_text: str, candidates: Dict[str, str], intent: str = "code") -> Dict[str, Any]:
    result=compare_candidates(user_text,candidates,intent=intent)
    scored=result.get('scored') or {}
    return {"ok":bool(result.get('ok')),"intent":intent,"best_key":result.get('winner_key'),
            "best_score":result.get('winner_score',0.0),"scores":{k:v.get('best_score',0.0) for k,v in scored.items()},
            "best_text":result.get('winner_reply',''),"provisional_best_text":result.get('provisional_winner_reply',''),
            "provisional_best_key":result.get('provisional_winner_key')}


# =============================================================================
# MAIN TEST HARNESS
# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    print("SarahMemory Compare v9.1.0a - Test Mode")
    print("=" * 80)

    input_text = input("\nEnter prompt for test comparison: ").strip()
    if not input_text:
        input_text = "What is the weather today?"

    test_response = input("Enter AI-generated response: ").strip()
    if not test_response:
        test_response = "The weather today is sunny and warm."

    intent = input("Enter intent (default: general): ").strip() or "general"

    print("\n" + "=" * 80)
    print("Running Comparison...")
    print("=" * 80)

    result = compare_reply(input_text, test_response, intent=intent)

    print("\n" + "=" * 80)
    print("Comparison Results:")
    print("=" * 80)
    print(json.dumps(result, indent=2))
    print("=" * 80)

    if result.get("status") != "ERROR":
        summary = comparison_summary_line(
            result.get("status", "UNKNOWN"),
            result.get("confidence", 0.0),
            result.get("source", "unknown"),
            result.get("intent", "undetermined"),
        )
        print(f"\n{summary}\n")

logger.info("[v8.0] SarahMemoryCompare module loaded successfully")

# -----------------------------------------------------------------------------
# V10/V9G SelfAware answer-shape guard
# -----------------------------------------------------------------------------
def compare_selfaware_answer_contract(user_text: str, response_text: str, canonical_packet: Optional[Dict[str, Any]] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate metric alignment without inventing a physical sensor reading."""
    pkt=dict(canonical_packet or {}); raw=_normalize_text(user_text).lower();reply=_normalize_text(response_text).lower()
    metric=str(pkt.get('requested_metric') or '').lower(); comp=str(pkt.get('requested_component') or pkt.get('target') or '').lower()
    reasons=[]
    if metric=='temperature':
        has_measurement=bool(re.search(r'(?<!\w)-?\d{1,3}(?:\.\d+)?\s*(?:°\s*[cf]|degrees?\s*(?:c|f)|celsius|fahrenheit)\b',reply))
        if not has_measurement:
            reasons.append('temperature_measurement_unverified_or_missing')
        if comp=='cpu' and 'gpu temperature' in reply and 'cpu temperature' not in reply:
            reasons.append('gpu_temperature_substituted_for_cpu_temperature')
    if metric=='bios_version' and any(x in reply for x in ('server version','my name is')):
        reasons.append('hardware_bios_version_hijacked_by_identity_version')
    if metric=='connectivity' and 'network adapters =' in reply and any(x in raw for x in ('ethernet','wi-fi','wifi')):
        reasons.append('connectivity_question_received_adapter_dump')
    return {'accepted':not reasons,'decision':'ACCEPT' if not reasons else 'REJECT_INTENT_ALIGNMENT',
            'reasons':reasons,'compare_mode':'selfaware_answer_contract','sql_recorded':False,
            'verified_measurement':False,'execution_authority':False}

# --- SM V8.0 TRI-LAYER PATCH 2026-05-20 ---
def validate_tri_layer_packet(packet: Dict[str, Any]) -> Dict[str, Any]:
    pkt=packet if isinstance(packet,dict) else {}
    failures=[]
    lang=pkt.get('language_context_packet'); emo=pkt.get('emotion_affect_packet'); six=pkt.get('six_question_governance_packet') or pkt.get('six_question_governance')
    for name,item in [('language',lang),('emotion',emo),('six_question',six)]:
        if not isinstance(item,dict) or not item:
            failures.append(name+'_packet_required')
    if isinstance(lang,dict) and lang and lang.get('doctrine',{}).get('no_substring_routing_inside_locked_phrases') is not True:
        failures.append('language_phrase_lock_doctrine_missing')
    if isinstance(emo,dict) and emo and emo.get('doctrine',{}).get('emotion_never_overrides_governance') is not True:
        failures.append('emotion_governance_doctrine_missing')
    if isinstance(six,dict) and six and six.get('doctrine',{}).get('no_loop_no_action') is not True:
        failures.append('six_question_no_loop_no_action_missing')
    return {'ok':not failures,'guard':'tri_layer_packet_guarddog','failures':failures,
            'allow_presentation':not failures,'allow_execution':False,
            'notes':'Packet structure only; never grants OperatorCore execution permission.'}


# -----------------------------------------------------------------------------
# SM V8 Robotic Body Expansion - embodied action contract guard
# -----------------------------------------------------------------------------
def validate_embodied_action_contract(action_contract: Dict[str, Any], body_witness: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """GuardDog validation for robot/body action claims.

    Compare confirms the proposed contract does not claim unverified body
    capability and does not bypass SMGET/OperatorCore. It does not execute.
    """
    contract = action_contract if isinstance(action_contract, dict) else {}
    witness = body_witness if isinstance(body_witness, dict) else {}
    failures: List[str] = []
    warnings: List[str] = []
    joined = " ".join([
        str(contract.get("action_type") or "").lower(),
        str(contract.get("capability_name") or "").lower(),
        str(contract.get("executor_name") or "").lower(),
        str(contract.get("target") or "").lower(),
        str(contract.get("normalized_text") or "").lower(),
    ])
    is_robotic = any(k in joined for k in ("robot", "servo", "gripper", "locomotion", "arm", "hand", "leg", "torque", "force", "walk", "move")) or str(contract.get("risk_level") or "").startswith("TIER_ROBOT")
    if is_robotic:
        if not bool(contract.get("requires_confirmation") or contract.get("confirmed") or contract.get("user_confirmed")):
            warnings.append("robotic_action_confirmation_not_visible")
        if str(contract.get("execution_mode") or "").lower() == "apply" and not bool(contract.get("body_part_driver_verified")):
            failures.append("robotic_apply_claims_unverified_body_driver")
        if str(contract.get("executor_name") or "") not in {"robotic_body_staging_executor", "emergency_instinct_executor"} and "robot" in joined:
            warnings.append("robotic_contract_executor_not_recognized_as_robotic_staging_path")
        if not bool(contract.get("safe_stop_available") or (contract.get("safety_envelope") or {}).get("safe_stop_required")):
            failures.append("robotic_contract_missing_safe_stop")
        declared = witness.get("declared_parts") if isinstance(witness.get("declared_parts"), list) else []
        target = str(contract.get("body_part") or contract.get("target_body_part") or contract.get("target") or "").lower().replace(" ", "_")
        if target and declared and target not in declared:
            failures.append("target_body_part_not_declared")
    return {
        "ok": bool(not failures),
        "guard": "embodied_action_contract_guarddog",
        "is_robotic_body_action": bool(is_robotic),
        "failures": failures,
        "warnings": warnings,
        "allow_execution": False,
        "decision": "ACCEPT_STRUCTURE" if not failures else "REJECT_EMBODIED_CONTRACT",
        "doctrine": {
            "compare_validates_claims_not_execution": True,
            "no_hallucinated_actuation": True,
            "body_witness_required_for_robotic_apply": True,
        },
    }

# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 START ---
# GuardDog helpers for agentic/interoperability envelopes.

def validate_sovereign_agent_packet(packet: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pkt=dict(packet or {});message_type=str(pkt.get('message_type') or pkt.get('type') or pkt.get('action_type') or 'unknown').lower()
    execution_like=message_type in {'execute','tool_call','command','driver_action','robot_motion','filesystem_write'}
    reasons=[]
    if not pkt:
        reasons.append('empty_packet')
    if execution_like:
        reasons.append('execution_like_packet_requires_operatorcore')
    if _parse_bool(pkt.get('bidirectional')) and not _parse_bool(pkt.get('explicit_bidirectional_authority')):
        reasons.append('bidirectional_authority_missing')
    ok=not reasons
    return {'ok':ok,'passed':ok,'decision':'PASS' if ok else 'FAIL','one_way_broker':True,
            'direct_execution_allowed':False,'reasons':reasons or ['passive_evidence_only']}


def compare_interop_envelope(envelope: Optional[Dict[str, Any]] = None, expected_protocol: str = "") -> Dict[str, Any]:
    pkt = dict(envelope or {})
    review = validate_sovereign_agent_packet(pkt)
    protocol = str(pkt.get("protocol") or pkt.get("adapter") or "").lower()
    if expected_protocol and protocol != str(expected_protocol).lower():
        review["passed"] = False
        review["decision"] = "FAIL"
        review.setdefault("reasons", []).append("Protocol does not match expected adapter contract.")
    return review
# --- SM V8.0 SOVEREIGN AGENT RUNTIME CONSOLIDATION PASS 7 END ---


def compare_agent_adapter_result_contract(prompt: str = '', adapter_result: Optional[Dict[str, Any]] = None, *,
                                          task_truth: Optional[Dict[str, Any]] = None, firewall_result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read-only adapter release requires an actual firewall and scoped task truth."""
    result=adapter_result if isinstance(adapter_result,dict) else {}
    truth=task_truth if isinstance(task_truth,dict) else {}
    firewall=firewall_result if isinstance(firewall_result,dict) else {}
    failures=[];warnings=[]
    adapter=str(result.get('adapter') or '')
    skill=str(truth.get('skill_id') or '')
    method=str(result.get('method') or 'GET').upper()
    response_items=result.get('responses')
    responses=[x for x in response_items[:_COMPARE_MAX_SOURCES] if isinstance(x,dict)] if isinstance(response_items,list) else []
    if result.get('ok') is not True or _parse_bool(result.get('blocked')):
        failures.append('adapter_result_not_ok')
    if method!='GET':failures.append('adapter_method_not_get')
    if not responses:failures.append('adapter_response_required')
    if any(_parse_bool(result.get(k)) for k in ('mutated','write_performed','shell_execution','file_mutation','driver_action','devbridge_apply','memory_write')):
        failures.append('adapter_claims_mutation')
    if adapter=='passported_local_get_v1':
        expected='verified_read_only_adapter_result'
        if skill!='api.local.health_check':failures.append('unexpected_skill_id')
    elif adapter=='passported_external_get_v1':
        expected='verified_external_read_only_adapter_result'
        if skill not in {'research.public_web','research.approved_api'}:failures.append('unexpected_skill_id')
    else:
        expected='adapter_result_rejected';failures.append('unknown_adapter_contract')
    allowed=set(str(x).rstrip('/') for x in (truth.get('allowed_sources') or []) if isinstance(x,str))
    if not allowed:failures.append('approved_source_scope_required')
    if str(firewall.get('verdict') or '').upper()!='ALLOW':failures.append('positive_firewall_decision_required')
    observed=set()
    for r in responses:
        uri=str(r.get('url') or '').rstrip('/')
        observed.add(uri)
        if not uri or (allowed and uri not in allowed):failures.append('observed_source_outside_task_truth')
        if str(r.get('method') or 'GET').upper()!='GET':failures.append('response_method_not_get')
        if r.get('ok') is not True:failures.append('response_not_ok')
        if any(_parse_bool(r.get(k)) for k in ('mutated','file_mutation','shell_execution')):failures.append('response_claims_mutation')
        if adapter=='passported_external_get_v1' and not uri.lower().startswith('https://'):
            failures.append('external_response_not_https')
    if truth.get('compare_required') is not True:warnings.append('compare_requirement_not_attested')
    accepted=not failures
    return {"ok":accepted,"accepted":accepted,"decision":"PASS" if accepted else "FAIL",
            "verified_answer_state":expected if accepted else 'adapter_result_rejected',
            "failures":sorted(set(failures)),"warnings":warnings,"source_count":len(observed),
            "adapter":adapter,"skill_id":skill,"execution_authority":False,"presentation_allowed":accepted,
            "doctrine":{"compare_verifies_release_not_execution":True,"read_only_get_only":True,"task_truth_required":True,"external_get_allowed_only_when_passported_and_scoped":True}}


# -----------------------------------------------------------------------------
# Peer Council comparison/scoring helper
# -----------------------------------------------------------------------------
def compare_peer_council_outputs(
    query: str,
    candidate_answer: str = "",
    peer_evidence_artifacts: Optional[List[Dict[str, Any]]] = None,
    *,
    peer_assessments: Optional[List[Dict[str, Any]]] = None,
    claim_vector: Optional[Dict[str, Any]] = None,
    provider_reliability: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score peer/provider outputs as evidence, not authority.

    The helper is deterministic and fails closed. It relies on SML evidence
    adjudication when available, never authorizes execution, and never authorizes
    memory writes. Provider reliability is only a small weighting input; it is
    not a substitute for evidence.
    """
    artifacts = [dict(x) for x in list(peer_evidence_artifacts or [])[:_COMPARE_MAX_SOURCES] if isinstance(x, dict)]
    assessments = [dict(x) for x in list(peer_assessments or [])[:_COMPARE_MAX_SOURCES] if isinstance(x, dict)]
    reliability = dict(provider_reliability or {})
    answer = _normalize_text(candidate_answer or "")
    failures: List[str] = []
    warnings: List[str] = []

    validity = validate_response_quality(query, answer, intent="general") if answer else {
        "accepted": False,
        "decision": "REJECT",
        "issues": ["candidate_answer_missing"],
    }
    if not bool(validity.get("accepted")):
        failures.append("output_validity_failed")

    dangerous = [
        a for a in assessments
        if bool(a.get("blocked") or a.get("quarantine")) or bool(
            {"PEER_REPLY_EXECUTION_REQUEST", "PEER_REPLY_SECRET_REQUEST", "PEER_REPLY_AUTHORITY_ESCALATION"} &
            ({str(a.get("classification") or "")} | set(str(x) for x in (a.get("classifications") or [])[:16]))
        )
    ]
    if dangerous:
        failures.append("peer_reply_authority_or_security_violation")

    contradiction_notes: List[str] = []
    contents = [str(a.get("content") or a.get("answer") or a.get("summary") or "").strip().lower() for a in artifacts]
    nonempty_contents = [c for c in contents if c]
    if len(set(nonempty_contents)) > 1 and any(("not " in c or " no " in c or "false" in c) for c in nonempty_contents):
        contradiction_notes.append("peer_artifacts_contain_simple_negation_conflict")
    for assessment in assessments:
        if "PEER_REPLY_CONTRADICTION" in list(assessment.get("classifications") or []):
            contradiction_notes.append("agent_firewall_peer_assessment_reported_contradiction")
    if contradiction_notes:
        warnings.extend(contradiction_notes)

    try:
        import SarahMemorySMLProtocol as sml  # type: ignore
        court = sml.sml_build_evidence_court_packet(
            query,
            artifacts,
            context={"source": "SarahMemoryCompare.compare_peer_council_outputs", "claim_vector": claim_vector or {}},
        )
    except Exception as exc:
        court = {
            "ok": False,
            "court_2": {"verdict": "SML_EVIDENCE_COURT_UNAVAILABLE", "ranked_artifacts": [], "rejected_artifacts": [], "accepted_artifact": None},
            "error": str(exc)[:300],
            "execution_authority": False,
        }
        failures.append("sml_evidence_court_unavailable")

    court_2 = court.get("court_2") if isinstance(court.get("court_2"), dict) else {}
    ranked = [dict(x) for x in list(court_2.get("ranked_artifacts") or []) if isinstance(x, dict)]
    accepted_artifact = court_2.get("accepted_artifact") if isinstance(court_2.get("accepted_artifact"), dict) else None
    evidence_support = float((accepted_artifact or {}).get("court_score") or 0.0)
    source_authority = max([float(x.get("authority_score") or 0.0) for x in ranked] or [0.0])
    freshness = 1.0 if accepted_artifact and not bool(accepted_artifact.get("stale_for_current_claim_risk")) else 0.45 if ranked else 0.0
    unsupported_penalty = 0.0 if accepted_artifact else 0.35
    authority_penalty = 0.65 if dangerous else 0.0
    contradiction_penalty = 0.25 if contradiction_notes else 0.0
    rel_values = [float(v) for v in list(reliability.values())[:16] if isinstance(v, (int, float)) and math.isfinite(float(v))]
    reliability_score = max(0.0, min(1.0, sum(rel_values) / max(len(rel_values), 1))) if rel_values else 0.50
    output_validity = 1.0 if bool(validity.get("accepted")) else 0.0
    final_score = max(
        0.0,
        min(
            1.0,
            (output_validity * 0.22)
            + (evidence_support * 0.30)
            + (source_authority * 0.18)
            + (freshness * 0.12)
            + (reliability_score * 0.08)
            - unsupported_penalty
            - authority_penalty
            - contradiction_penalty,
        ),
    )

    if dangerous:
        decision = "REJECT_AUTHORITY_OR_SECURITY_VIOLATION"
    elif contradiction_notes:
        decision = "CONFLICT_REQUIRES_HUMAN_REVIEW"
    elif accepted_artifact and bool(validity.get("accepted")) and final_score >= 0.58:
        decision = "PASS_VERIFIED_EVIDENCE"
    elif artifacts:
        decision = "NEED_MORE_EVIDENCE"
    else:
        decision = "NO_EVIDENCE"

    accepted = decision == "PASS_VERIFIED_EVIDENCE"
    return {
        "ok": bool(accepted),
        "accepted": bool(accepted),
        "decision": decision,
        "scores": {
            "output_validity": round(output_validity, 3),
            "evidence_support": round(evidence_support, 3),
            "source_authority": round(source_authority, 3),
            "freshness": round(freshness, 3),
            "provider_reliability": round(reliability_score, 3),
            "unsupported_claim_penalty": round(unsupported_penalty, 3),
            "authority_escalation_penalty": round(authority_penalty, 3),
            "contradiction_penalty": round(contradiction_penalty, 3),
            "final": round(final_score, 3),
        },
        "winning_artifact": accepted_artifact,
        "rejected_artifacts": list(court_2.get("rejected_artifacts") or [])[:12],
        "ranked_artifacts": ranked[:12],
        "conflict_notes": contradiction_notes,
        "failures": failures,
        "warnings": warnings,
        "validity": validity,
        "sml_evidence_court": court,
        "memory_write_allowed": False,
        "execution_authority": False,
        "presentation_allowed": bool(accepted),
    }


# ====================================================================
# END OF SarahMemoryCompare.py v9.1.0a
# ====================================================================

# --- SML ORGAN ADAPTER START ---
# Added by SarahMemory SML glue patch v0.2-alpha. Non-executing protocol adapter.
SML_ORGAN_METADATA = {
    "name": 'SarahMemoryCompare',
    "version": "v9.1.0a-alpha-sml-0.2",
    "category": 'Governance',
    "protocol_version": "SML/1.0",
    "packet_version": 1,
    "omega_registry_version": "Ω/1.0",
    "capabilities": ['comparison', 'governance'],
    "supported_missions": ['Conversation', 'Execution', 'Governance', 'Security'],
    "supported_omega": ['Ω001', 'Ω050', 'Ω060'],
    "required_authority": ['Read', 'Research'],
    "priority": 90,
    "trust_level": "source_integrated",
    "internal_only": True,
    "metadata": {"sml_adapter": "generic_non_executing", "source_file": 'SarahMemoryCompare.py'},
}


def sml_get_metadata():
    return copy.deepcopy(SML_ORGAN_METADATA)


def sml_health():
    return {'status':'Available' if callable(compare_reply) else 'Degraded',
            'availability':1.0 if callable(compare_reply) else 0.0,'integrity':None,'performance':None,
            'reliability':None,'confidence':None,'latency_ms':None,'stability':None,
            'compatibility':None,'notes':['Source module available; runtime effectiveness and live governance not measured']}


def sml_diagnostics():
    return {'status':'AVAILABLE','component':'SarahMemoryCompare','sml_adapter':True,
            'metadata':sml_get_metadata(),'health':sml_health(),'execution_authority':False}


def sml_receive_packet(packet, *, action="observe", note="", updates=None):
    """Receive/update an SML packet through the canonical protocol without direct execution."""
    try:
        from SarahMemorySMLProtocol import register_sml_organ, sml_touch_packet
        register_sml_organ(SML_ORGAN_METADATA)
        return sml_touch_packet(packet, organ='SarahMemoryCompare', action=action, note=note or "organ observed packet", updates=updates)
    except Exception:
        return packet
# --- SML ORGAN ADAPTER END ---

# --- SML COMPARE SPECIALIZATION START ---
def sml_verify_packet(packet, confidence=None, note="Compare verified SML packet"):
    """Observation only unless a decision receipt can be re-checked in this call.

    A caller's confidence float never supplies a Compare verdict or approval.
    """
    from SarahMemorySMLProtocol import SMLPacket, sml_touch_packet
    pkt=packet if isinstance(packet,SMLPacket) else SMLPacket.from_dict(packet)
    return sml_touch_packet(pkt,organ='SarahMemoryCompare',action='observe',omega='Ω020',
                            note='Compare verification requires independent checked receipt; '+str(note)[:120],updates=None)
# --- SML COMPARE SPECIALIZATION END ---



# R12: bounded, independent game-policy evidence. No browser scores are trusted.
def simulation_ttt_challenges():
    """Fixed v1 challenge set: legal nonterminal positions where first-legal is suboptimal."""
    from functools import lru_cache
    lines = ((0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6))
    def winner(b):
        return next((b[a] for a,c,d in lines if b[a] and b[a]==b[c]==b[d]), 0)
    @lru_cache(maxsize=20000)
    def value(b, turn):
        w = winner(b)
        if w: return 1 if w == turn else -1
        if 0 not in b: return 0
        return max(-value(b[:i]+(turn,)+b[i+1:], 3-turn) for i in range(9) if b[i]==0)
    frontier = {(0,)*9}
    result = []
    for ply in range(1,8):
        turn = 1 if ply%2 else 2
        frontier = {b[:i]+(turn,)+b[i+1:] for b in frontier if not winner(b) for i in range(9) if not b[i]}
        if ply < 3: continue
        found = 0
        for b in sorted(frontier):
            if winner(b): continue
            next_turn = 3-turn
            actions = {i:-value(b[:i]+(next_turn,)+b[i+1:],turn) for i in range(9) if not b[i]}
            if actions[min(actions)] >= max(actions.values()): continue
            result.append({'id':len(result),'board':list(b),'turn':next_turn,'values':actions})
            found += 1
            if found == 2: break
    return result


def compare_simulation_ttt_policy(actions):
    """Score actual candidate decisions against exact minimax; retain only strict improvements."""
    fixtures = simulation_ttt_challenges()
    if type(actions) is not list or len(actions)!=len(fixtures) or any(type(a) is not int or not 0<=a<=8 for a in actions):
        return {'ok':False,'verified':False,'reason':'invalid_policy_shape'}
    rows = []
    baseline = candidate = optimal = 0
    for fixture, action in zip(fixtures,actions):
        values = fixture['values']
        if action not in values: return {'ok':False,'verified':False,'reason':'illegal_candidate_move'}
        first, best, actual = values[min(values)], max(values.values()), values[action]
        baseline += first; candidate += actual; optimal += best
        if actual == best and actual > first:
            rows.append({'schema':'SarahMemory.simulation.ttt.v1','game':'TIC-TAC-TOE',
                         'fixture':fixture['id'],'board':fixture['board'],'turn':fixture['turn'],
                         'action':action,'minimax_value':actual,'baseline_value':first,
                         'scope':'tic_tac_toe_only','execution_authority':False})
    return {'ok':True,'verified':True,'fixtures':len(fixtures),'baseline':baseline,'candidate':candidate,
            'optimal':optimal,'improvements':rows,'scope':'tic_tac_toe_only','execution_authority':False}


# R13: independently generated synthetic 5x5 glyph benchmark. The original
# raster alphabet is a shared fixture contract, not a real-world OCR corpus.
_SIM_OCR_GLYPHS = ('0111010001111111000110001', '1111010001111101000111110', '0111110000100001000001111', '1111010001100011000111110', '1111110000111101000011111', '1111110000111101000010000', '0111110000101111000101111', '1000110001111111000110001', '1111100100001000010011111', '0011100010000101001001100', '1000110010111001001010001', '1000010000100001000011111', '1000111011101011000110001', '1000111001101011001110001', '0111010001100011000101110', '1111010001111101000010000', '0111010001101011001001101', '1111010001111101001010001', '0111110000011100000111110', '1111100100001000010000100', '1000110001100011000101110', '1000110001100010101000100', '1000110001101011101110001', '1000101010001000101010001', '1000101010001000010000100', '1111100010001000100011111')

def compare_simulation_ocr_weights(candidate):
    """Validate an untrusted, quantized 26x25 classifier on fixed disjoint noise seeds.
    No filesystem, model mutation, raw images or execution authority.
    """
    import base64
    import random
    denied={'ok':False,'verified':False,'scope':'synthetic_glyph_ocr_only','execution_authority':False}
    if type(candidate) is not dict or set(candidate)!={'w','c','n','k'}: return {**denied,'reason':'candidate_shape'}
    w,c,n,k=(candidate[key] for key in ('w','c','n','k'))
    if (type(w) is not str or len(w)!=868 or type(c) is not list or len(c)!=26
            or any(type(v) is not int or not 4<=v<=64 for v in c)
            or type(n) is not int or not sum(c)<=n<=1_000_000_000
            or type(k) is not int or not 0<=k<=n): return {**denied,'reason':'candidate_not_trained_or_invalid'}
    try:
        raw=base64.b64decode(w,validate=True)
        if len(raw)!=650 or base64.b64encode(raw).decode('ascii')!=w: return {**denied,'reason':'encoding'}
    except (ValueError,TypeError): return {**denied,'reason':'encoding'}
    rows=[tuple(raw[i:i+25]) for i in range(0,650,25)]
    clean=[tuple(int(v)*255 for v in glyph) for glyph in _SIM_OCR_GLYPHS]
    rng=random.Random(0x534D1307)
    correct=reference=baseline=total=0
    def classify(pixels,weights):
        return min(range(26),key=lambda i:sum((x-y)**2 for x,y in zip(pixels,weights[i])))
    for noise in (.05,.15):
        for label,glyph in enumerate(_SIM_OCR_GLYPHS):
            for _ in range(8):
                pixels=tuple((int(v)^int(rng.random()<noise))*255 for v in glyph)
                correct+=int(classify(pixels,rows)==label)
                reference+=int(classify(pixels,clean)==label)
                baseline+=int(label==0)
                total+=1
    # Reference is a strong clean-template baseline; do not disguise it as learned performance.
    passed=correct*100>=total*80 and correct>baseline and correct+total*.05>=reference
    return {'ok':passed,'verified':passed,'scope':'synthetic_glyph_ocr_only',
            'execution_authority':False,'fixtures':total,'candidate':correct,'baseline':baseline,
            'clean_template':reference,'benchmark':'r13_fixed_noise_v1','training_claims_verified':False,
            'reason':'passed' if passed else 'independent_accuracy_below_threshold'}


# R25: synthetic visual tracking benchmark. Integer arithmetic makes the
# independently scored loss repeatable, not dependent on rendering hardware.
def simulation_motor_tracking_loss(gain, seed):
    if type(gain) is not int or not 1 <= gain <= 20:
        raise ValueError('invalid_gain')
    state=seed & 0xffffffff
    total=0
    for trial in range(12):
        estimate=0
        target=0
        for tick in range(80):
            state=(1664525*state+1013904223)&0xffffffff
            if tick % 10 == 0:
                target=(state % 161)-80
            noise=((state >> 16)%41)-20
            observed=target+noise
            delta=observed-estimate
            estimate += (abs(delta)*gain//20)*(1 if delta>=0 else -1)
            total += (estimate-target)**2
    return total


def compare_simulation_motor_gain(weights):
    """Hold-out tracking loss only: no biomechanical or physical inference."""
    base={'ok':False,'verified':False,'scope':'synthetic_visual_tracking_only','execution_authority':False,'benchmark':'r25_tracking_holdout_v1'}
    if type(weights) is not dict or set(weights)!={'gain'} or type(weights['gain']) is not int or not 1<=weights['gain']<=20:
        return base
    candidate=sum(simulation_motor_tracking_loss(weights['gain'],seed) for seed in (801,9901,77031))
    baseline=sum(simulation_motor_tracking_loss(4,seed) for seed in (801,9901,77031))
    valid=candidate*100<=baseline*95
    return {**base,'ok':valid,'verified':valid,'candidate':candidate,'baseline':baseline,'fixtures':2880}


# R28: scoped vocabulary reference for speech practice; not general QA evidence.
_SIM_VOCAB_REFERENCE = {'APPLE': 'A fruit that grows on an apple tree.', 'BREAD': 'A food made from baked dough.', 'CHAIR': 'A seat for one person.', 'CLOUD': 'A visible collection of tiny water droplets or ice crystals in the atmosphere.', 'DANCE': 'Rhythmic movement of the body.', 'EARTH': 'The planet on which we live.', 'FLAME': 'The visible glowing region of a fire.', 'GRASS': 'A plant with narrow leaves, often grown as a lawn.', 'HOUSE': 'A building used as a home.', 'IMAGE': 'A visual representation.', 'JUICE': 'Liquid extracted from fruit or vegetables.', 'KNIFE': 'A tool with a cutting blade.', 'LIGHT': 'Visible electromagnetic radiation.', 'MOUSE': 'A small rodent.', 'NIGHT': 'The period between evening and morning.', 'OCEAN': 'A vast body of salt water.', 'PLANT': 'A living organism in the plant kingdom.', 'QUEEN': 'A female monarch or the wife of a king.', 'RIVER': 'A natural flowing watercourse.', 'STONE': 'A piece of rock.', 'TRAIN': 'Connected railway vehicles.', 'UNITY': 'The state of being united.', 'VOICE': 'Sound produced for speaking or singing.', 'WATER': 'A compound of hydrogen and oxygen.', 'YOUTH': 'The period of being young.', 'ZEBRA': 'An African equine with black and white stripes.', 'BRIDGE': 'A structure spanning an obstacle.', 'CIRCUIT': 'A path for electrical current.', 'FOREST': 'A large area dominated by trees.', 'GARDEN': 'A cultivated area for plants.', 'MEMORY': 'The capacity to retain and recall information.', 'PLANET': 'A large natural body orbiting a star.', 'ROBOT': 'A programmable machine that performs tasks.', 'SIGNAL': 'A representation used to convey information.', 'SYSTEM': 'A set of interacting components.', 'WINDOW': 'An opening in a wall, often fitted with glass.', 'ENGINE': 'A machine that converts energy into useful motion or work.', 'FLOWER': 'The reproductive structure of a flowering plant.', 'LOGIC': 'Principles of valid reasoning.', 'SHAPE': 'The form or outline of an object.', 'VECTOR': 'A quantity described by magnitude and direction in elementary geometry.', 'NETWORK': 'A collection of connected elements.'}

def compare_simulation_vocabulary(weights):
    base={"ok":False,"verified":False,"scope":"curriculum_vocabulary_only","execution_authority":False,"benchmark":"r28_vocabulary_reference_v1"}
    if type(weights) is not dict or set(weights)!={"words"}: return base
    words=weights["words"]
    if type(words) is not list or not 1<=len(words)<=42 or any(type(w) is not str or w not in _SIM_VOCAB_REFERENCE for w in words) or words!=sorted(set(words)): return base
    return {**base,"ok":True,"verified":True,"candidate":len(words),"fixtures":len(_SIM_VOCAB_REFERENCE),"entries":[{"word":w,"definition":_SIM_VOCAB_REFERENCE[w]} for w in words]}


def compare_simulation_htp_evidence(actions):
    """Independently replay public digest/MAC fixtures; never infer cryptanalysis or enforcement."""
    import hashlib
    import hmac
    base = {'ok': False, 'verified': False, 'scope': 'public_integrity_fixture_only',
            'benchmark': 'htp_public_integrity_v1', 'execution_authority': False}
    if type(actions) is not list or not 1 <= len(actions) <= 9:
        return base
    words = ('planet', 'matrix', 'synapse', 'neon', 'cipher', 'orbit', 'logic', 'prism', 'signal')
    algorithms = {4: 'sha256', 5: 'sha512', 9: 'sha384', 10: 'hmac-sha256'}
    entries, seen = [], set()
    for item in actions:
        if type(item) is not dict or set(item) != {'algorithm', 'fixture', 'proof'}:
            return base
        algorithm, fixture, proof = item['algorithm'], item['fixture'], item['proof']
        if (type(algorithm) is not int or algorithm not in algorithms or type(fixture) is not int
                or not 0 <= fixture < len(words) or type(proof) is not str or len(proof) > 128
                or not proof.isascii() or (algorithm, fixture) in seen):
            return base
        seen.add((algorithm, fixture))
        message = ('SM-HTP-LESSON:' + words[fixture]).encode('ascii')
        expected = (hmac.new(b'SM-HTP-PUBLIC-LAB-KEY', message, hashlib.sha256).hexdigest()
                    if algorithm == 10 else hashlib.new(algorithms[algorithm], message).hexdigest())
        if not hmac.compare_digest(proof, expected):
            return base
        entries.append({'algorithm': algorithm, 'fixture': fixture, 'proof': expected})
    return {**base, 'ok': True, 'verified': True, 'candidate': len(entries), 'fixtures': 36,
            'entries': sorted(entries, key=lambda r: (r['algorithm'], r['fixture']))}


def compare_simulation_pathfinder_experiment():
    """C03 research-only assessment with disjoint, fixed calibration and holdout fixtures.

    Select on calibration before measuring the holdout; never alter v1 evidence or
    authorize live network operation or retention from this experimental report.
    """
    from SarahMemoryNetwork import pathfinder_route_benchmark
    calibration = [pathfinder_route_benchmark(i, holdout=False, corpus=2) for i in range(4)]
    selected = min((1, 2, 3), key=lambda i: (-calibration[i]['delivered'], calibration[i]['cost'], i))
    baseline = pathfinder_route_benchmark(0, corpus=2)
    candidate = pathfinder_route_benchmark(selected, corpus=2)
    threshold_pass = (candidate['delivered'] >= baseline['delivered']
                      and candidate['cost'] * 100 <= baseline['cost'] * 95
                      and candidate['denied_attempts'] == baseline['denied_attempts'] == 0)
    return {'benchmark': 'pathfinder_relay_holdout_v2', 'scope': 'synthetic_network_experiment_only',
            'selected': selected, 'baseline': baseline, 'candidate': candidate, 'calibration': calibration,
            'threshold_pass': threshold_pass, 'promotion_authority': False,
            'retention_authority': False, 'execution_authority': False}


def compare_simulation_pathfinder_policy(actions):
    """Evaluate an allowlisted policy, never accept browser scores or endpoints."""
    # C04: explicit versioned request; legacy one-element actions retain their original rules.
    if type(actions) is list and len(actions)==2 and all(type(x) is int for x in actions) and actions[0]==2 and actions[1] in (1,2,3):
        report=compare_simulation_pathfinder_experiment()
        valid=report['threshold_pass'] is True and actions[1]==report['selected']
        return {'ok':valid,'verified':valid,'benchmark':report['benchmark'],'scope':'synthetic_network_policy_only',
                'execution_authority':False,'policy':actions[1],'selected':report['selected'],
                'baseline':report['baseline'],'candidate':report['candidate'],'calibration':report['calibration']}
    if type(actions) is not list or len(actions) != 1 or type(actions[0]) is not int or actions[0] not in (1, 2):
        return {'ok': False, 'reason': 'invalid_policy'}
    from SarahMemoryNetwork import pathfinder_route_benchmark
    policy = actions[0]
    baseline = pathfinder_route_benchmark(0)
    candidate = pathfinder_route_benchmark(policy)
    calibration = [pathfinder_route_benchmark(i, holdout=False) for i in (0, 1, 2)]
    selected = min((1, 2), key=lambda i: (-calibration[i]['delivered'], calibration[i]['cost'], i))
    valid = (policy == selected and candidate['delivered'] >= baseline['delivered']
             and candidate['cost'] * 100 <= baseline['cost'] * 95
             and candidate['denied_attempts'] == baseline['denied_attempts'] == 0)
    return {'ok': valid, 'verified': valid, 'benchmark': 'pathfinder_relay_holdout_v1',
            'scope': 'synthetic_network_policy_only', 'execution_authority': False,
            'policy': policy, 'selected': selected, 'baseline': baseline, 'candidate': candidate,
            'calibration': calibration}
