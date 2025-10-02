import json
import re
from datetime import datetime
from typing import Dict, List, Tuple, Any, DefaultDict
from collections import defaultdict

from utils.config import settings

# Paths from config
PDF_FILE = settings.PDF_FILE
ALIASES_FILE = settings.ALIASES_FILE

# LangChain (newer split packages)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

KNOWN_OVERRIDES: Dict[str, str] = {
    "PTO": "Paid Time Off",
    "FMLA": "Family and Medical Leave Act",
    "COBRA": "Consolidated Omnibus Budget Reconciliation Act",
    "ADA": "Americans with Disabilities Act",
    "EEOC": "Equal Employment Opportunity Commission",
    "OSHA": "Occupational Safety and Health Administration",
    "DOL": "Department of Labor",
    "FLSA": "Fair Labor Standards Act",
    "HIPAA": "Health Insurance Portability and Accountability Act",
    "EAP": "Employee Assistance Program",
    "LTD": "Long-Term Disability",
    "STD": "Short-Term Disability",
    "HSA": "Health Savings Account",
    "HRA": "Health Reimbursement Arrangement",
    "FSA": "Flexible Spending Account",
    "HMO": "Health Maintenance Organization",
    "PPO": "Preferred Provider Organization",
    "DOT": "Department of Transportation",
}


# Helper: gather text; regex extract explicit defs
ACRONYM_RE = re.compile(r"\b([A-Z]{2,6})(?:'s)?\b")

# Pattern A: "Paid Time Off (PTO)"
FULL_THEN_ACRONYM_RE = re.compile(
    r"\b([A-Za-z][A-Za-z&/\-\s]{2,80}?)\s*\(\s*([A-Z]{2,6})\s*\)"
)

# Pattern B: "PTO (Paid Time Off)"
ACRONYM_THEN_FULL_RE = re.compile(
    r"\b([A-Z]{2,6})\s*\(\s*([A-Za-z][A-Za-z&/\-\s]{2,80}?)\s*\)"
)

def _get_all_docs_texts(docs) -> List[Tuple[str, dict]]:
    out = []
    for d in docs:
        text = getattr(d, "page_content", "") or ""
        meta = getattr(d, "metadata", {}) or {}
        if text.strip():
            out.append((text, meta))
    return out

def _regex_extract_aliases(all_texts: List[Tuple[str, dict]]) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    explicit_map: Dict[str, str] = {}
    contexts: DefaultDict[str, List[str]] = defaultdict(list)

    for text, _meta in all_texts:
        for m in FULL_THEN_ACRONYM_RE.finditer(text):
            full = m.group(1).strip()
            acr = m.group(2).strip()
            explicit_map.setdefault(acr, full)

        for m in ACRONYM_THEN_FULL_RE.finditer(text):
            acr = m.group(1).strip()
            full = m.group(2).strip()
            explicit_map.setdefault(acr, full)

        for m in ACRONYM_RE.finditer(text):
            acr = m.group(1).strip()
            snippet = text[max(0, m.start() - 120): m.end() + 120]
            contexts[acr].append(snippet[:240])

    # dedupe contexts and cap per acronym
    for acr, lst in contexts.items():
        seen = set()
        uniq = []
        for s in lst:
            s2 = " ".join(s.split())
            if s2 and s2 not in seen:
                uniq.append(s2)
                seen.add(s2)
            if len(uniq) >= 6:  # allow a bit more context
                break
        contexts[acr] = uniq

    return explicit_map, contexts


# Post-processing / normalization step
TRIM_PATTERNS = [
    r"^(?:in|of|for|to|the|and|with|from)\b\s*",                          # leading prepositions/articles
    r"^(?:Bartlett|Company|Employer|Employee|Employees)\b.*?\b(?:with|in|under)\b\s*",  # employer boilerplate
    r"^(?:not including any|in accordance with the requirements of)\b\s*",              # filler
    r"\s{2,}",                                                           # multiple spaces
]

def _clean_phrase(s: str) -> str:
    s = s.replace("\n", " ").replace("\r", " ")
    s = s.strip(' .,:;-"“”')
    for pat in TRIM_PATTERNS:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip(' .,:;-"“”')
    # limit length to a reasonable noun phrase
    words = s.split()
    if len(words) > 12:
        s = " ".join(words[:12]).rstrip(",.;:")
    # Title-case heuristics (don’t lower all-caps like OSHA)
    if not s.isupper():
        s = " ".join(w if w.isupper() else w.capitalize() for w in words) if words else s
    return s

def _normalize_alias_map(aliases: Dict[str, str]) -> Dict[str, str]:
    normalized: Dict[str, str] = {}
    for k, v in aliases.items():
        acr = k.strip().upper()
        if not acr or not acr.isalpha():
            continue
        if acr in KNOWN_OVERRIDES:
            normalized[acr] = KNOWN_OVERRIDES[acr]
            continue
        if isinstance(v, str):
            cleaned = _clean_phrase(v)
            # If the cleaned value still looks wrong (too short), keep override if available
            if len(cleaned) < 3 and acr in KNOWN_OVERRIDES:
                cleaned = KNOWN_OVERRIDES[acr]
            normalized[acr] = cleaned
    return normalized

# LLM enrichment for unresolved items
def _llm_guess_aliases(acronyms: List[str], contexts: Dict[str, List[str]], llm) -> Dict[str, str]:
    if not acronyms:
        return {}

    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_template(
        """You are given acronyms from an employee handbook and short context snippets where they appear.
Infer each acronym's canonical expanded form as a short noun phrase (no sentences, no employer names, no prepositions).
Return ONLY valid JSON mapping acronym→expanded form (Title Case), e.g.:
{"PTO":"Paid Time Off","FMLA":"Family And Medical Leave Act"}

Acronyms:
{acronyms}

Contexts:
{contexts}
"""
    )

    ctx_lines = []
    for acr in acronyms:
        c = contexts.get(acr, [])
        ctx_lines.append(f"{acr}: " + (" || ".join(c) if c else "(no context)"))
    ctx_str = "\n".join(ctx_lines)

    chain = prompt | llm | parser
    try:
        result = chain.invoke({"acronyms": ", ".join(acronyms), "contexts": ctx_str})
        if isinstance(result, dict):
            return {str(k).upper(): str(v) for k, v in result.items() if v}
    except Exception:
        pass
    return {}


# Public API
def extract_aliases_from_docs(docs, llm) -> Dict[str, str]:
    """
    1) Regex pass: extract explicit 'Full (ACR)' or 'ACR (Full)'.
    2) LLM pass: infer unresolved acronyms from local contexts.
    3) Normalize and apply overrides.
    """
    all_texts = _get_all_docs_texts(docs)
    if not all_texts:
        return {}

    explicit_map, contexts = _regex_extract_aliases(all_texts)

    unresolved = sorted([a for a in contexts.keys() if a not in explicit_map])
    merged = dict(explicit_map)

    # Batch unresolved acronyms
    BATCH = 24
    for i in range(0, len(unresolved), BATCH):
        batch = unresolved[i:i+BATCH]
        guesses = _llm_guess_aliases(batch, contexts, llm)
        for k, v in guesses.items():
            merged.setdefault(k, v)

    # Final normalization & overrides
    merged = _normalize_alias_map(merged)
    return merged

def load_or_update_aliases(docs, llm) -> Dict[str, str]:
    """
    Load aliases from file if newer than the PDF; otherwise regenerate.
    """
    try:
        if ALIASES_FILE.exists():
            pdf_mtime = datetime.fromtimestamp(PDF_FILE.stat().st_mtime)
            alias_mtime = datetime.fromtimestamp(ALIASES_FILE.stat().st_mtime)
            if alias_mtime > pdf_mtime:
                with ALIASES_FILE.open("r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return {str(k).upper(): str(v) for k, v in data.items()}
    except Exception:
        pass

    print("🔄 Extracting aliases (regex + LLM + normalization)…")
    aliases = extract_aliases_from_docs(docs, llm)

    try:
        with ALIASES_FILE.open("w") as f:
            json.dump(aliases, f, indent=2)
    except Exception:
        pass

    return aliases
