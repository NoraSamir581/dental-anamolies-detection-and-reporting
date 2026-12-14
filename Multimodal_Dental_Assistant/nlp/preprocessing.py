"""NLP preprocessing that reproduces the original notebook contract exactly.

The model input is built from the same five clinical sections with the same ``sec_*``
markers and the same cleaner as ``dental-nlp.ipynb``. Rule-based extraction is kept in a
separate namespace and is never presented as a model prediction.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

INPUT_COLS = [
    "chief_complaint",
    "present_illness",
    "past_medical_record",
    "examination",
    "radiographs_examination",
]

SECTION_LABELS = {
    "chief_complaint": "Chief complaint",
    "present_illness": "Present illness",
    "past_medical_record": "Past medical record",
    "examination": "Examination",
    "radiographs_examination": "Radiographic examination",
}

STOPWORDS = (
    r"teeth|tooth|permanent|deep|moderate|severe|mild|secondary|"
    r"in|on|of|affecting|and|at|for|involving|with|the|between"
)
NON_DIAGNOSIS = {"", "same as previous", "information gathering"}
FAKE_NULLS = r"^\s*(none|n/?a|nil|-+|/|\.|same as previous\.?|not applicable)?\s*$"

# The original label rules from the notebook, unchanged. Used only to build targets
# during training and to provide clearly-labelled supporting rule-based evidence.
RULES: dict[str, str] = {
    "caries": r"caries|pits? fissures?",
    "pulp_disease": r"pulpitis|pulp necrosis|necrosis",
    "periodontal": r"periodontitis|periodontal|gingivitis|gingival|calculus",
    "impaction": r"impact",
    "tooth_structure_defect": (
        r"structure (defect|loss)|hard tissue defect|crown defect|"
        r"wedge|fracture|crack|\bwear\b|hypomineral|^defect$"
    ),
    "missing_teeth": r"dental arch defect|edentul|\bmissing\b|(?<!structure )\bloss\b",
    "malocclusion": (
        r"\bangle\b|crowding|malocclusion|malalignment|retention|retained|"
        r"spacing|diastema|overbite|overjet|crossbite|protrusion|orthodontic"
    ),
    "developmental_anomaly": r"microdontia|supernumerary|eruption|hypoplasia|fluorosis",
    "discoloration": r"pigmentation|discolou?ration|staining|yellow",
    "previous_treatment": r"restoration|root canal treatment|post preparation|post implant",
    "residual_root": r"residual roots?",
}

# Canonical label order used by the trained model.
LABELS = [
    "caries",
    "developmental_anomaly",
    "discoloration",
    "impaction",
    "malocclusion",
    "missing_teeth",
    "periodontal",
    "previous_treatment",
    "pulp_disease",
    "residual_root",
    "tooth_structure_defect",
]

LABEL_DISPLAY = {
    "caries": "Dental caries",
    "developmental_anomaly": "Developmental anomaly",
    "discoloration": "Discoloration / staining",
    "impaction": "Tooth impaction",
    "malocclusion": "Malocclusion / alignment",
    "missing_teeth": "Missing teeth",
    "periodontal": "Periodontal disease",
    "previous_treatment": "Previous dental treatment",
    "pulp_disease": "Pulpal disease",
    "residual_root": "Residual root",
    "tooth_structure_defect": "Tooth structure defect",
}

# Symptom vocabulary for the supporting (non-model) information panel.
SYMPTOM_PATTERNS: dict[str, str] = {
    "pain": r"\bpain(?:ful)?\b|\bache\b|\bsore(?:ness)?\b",
    "swelling": r"\bswelling\b|\bswollen\b|\bedema\b|\bswell\b",
    "bleeding": r"\bbleed(?:ing)?\b|\bhemorrhage\b",
    "sensitivity": r"\bsensitiv(?:e|ity)\b|\bsharp response\b",
    "mobility": r"\bmobility\b|\bloose tooth\b|\bloosening\b",
    "bad_breath": r"\bhalitosis\b|\bbad breath\b|\bfoul taste\b",
    "trismus": r"\btrismus\b|\blimited opening\b|\bdifficulty opening\b",
    "fever": r"\bfever\b|\bpyrexia\b",
    "pus": r"\bpus\b|\bpurulent\b|\bexudate\b",
    "food_impaction": r"\bfood (?:impaction|trapping|packing)\b",
    "difficulty_chewing": r"\bdifficulty (?:chewing|biting|eating)\b|\bpain on chewing\b",
    "gingival_bleeding": r"\bbleeding (?:gums|on probing)\b|\bgum bleeding\b",
    "discoloration": r"\bstain(?:ing|ed)?\b|\bdiscolou?r(?:ed|ation)?\b|\byellow(?:ing)?\b",
    "fracture": r"\bfractur(?:e|ed)\b|\bcrack(?:ed)?\b|\bchipped\b",
    "missing_tooth": r"\bmissing (?:tooth|teeth)\b|\btooth loss\b|\bedentulous\b",
    "clicking": r"\bclicking\b|\bpopping\b",
    "ulcer": r"\bulcer(?:ation)?\b|\baphthous\b|\bsore mouth\b",
}

NEGATION_CUES = re.compile(
    r"\b(no|not|without|denies|denied|negative for|absence of|free of|never)\b",
    re.IGNORECASE,
)


def clean_input(text) -> str:
    """Exact reproduction of the notebook's clinical text cleaner."""
    text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\+20\s?\d{3}\s?\d{3}\s?\d{4}", "", text)
    text = re.sub(r"\b01[0-25]\d{8}\b", "", text)
    text = re.sub(r"[^\x00-\x7F]+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.lower()
    return text


def to_empty_if_null(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    value = str(value).strip()
    return "" if re.fullmatch(FAKE_NULLS, value, flags=re.I) else value


def join_columns(row: Mapping) -> str:
    """Join the five clinical sections with the exact training markers."""
    parts = []
    for col in INPUT_COLS:
        value = to_empty_if_null(row.get(col))
        parts.append(f"sec_{col} {value if value else 'missing'}")
    return " ".join(parts)


def build_model_text(
    clinical_note: str = "",
    structured: Optional[Mapping[str, str]] = None,
) -> tuple[str, str, str]:
    """Return (raw_joined_text, cleaned_model_text, input_mode).

    ``structured`` follows the original five columns. The free-text mode places the note
    under the examination section and marks the other sections as missing; this is the
    closest in-distribution mapping for a single free-text note.
    """
    has_structured = bool(structured) and any(to_empty_if_null(v) for v in structured.values())
    if has_structured:
        raw = join_columns(structured)
        mode = "structured"
    else:
        note = "" if clinical_note is None else str(clinical_note)
        raw = f"sec_chief_complaint {note.strip() if note.strip() else 'missing'} " + " ".join(
            f"sec_{col} missing" for col in INPUT_COLS[1:]
        )
        mode = "free_text"
    return raw, clean_input(raw), mode


def clean_diagnosis(text) -> Optional[str]:
    """Exact target-cleaning rule used to build the multi-label targets."""
    if text is None:
        return None
    try:
        if pd.isna(text):
            return None
    except (TypeError, ValueError):
        pass
    t = str(text).lower().replace("\ufffd", "x")
    t = re.sub(r"angle['\ufffd]?s", "angle", t)
    t = re.sub(r"k\d{2}\.\d{3}(\s*x\s*\d{3})?", " ", t)
    t = re.sub(r"\[\d\]\[[a-z]\]", " ", t)
    t = re.sub(r"\b\d+\b", " ", t)
    t = re.sub(rf"\b({STOPWORDS})\b", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return None if t in NON_DIAGNOSIS else t


def get_labels(clean_text: Optional[str]) -> list[str]:
    if not isinstance(clean_text, str) or not clean_text:
        return []
    return [label for label, pattern in RULES.items() if re.search(pattern, clean_text)]


def format_target(df: pd.DataFrame, col: str = "diagnosis", min_count: int = 30):
    """Reproduce the notebook's target builder. Returns (df, Y, label_list, counts)."""
    from sklearn.preprocessing import MultiLabelBinarizer

    out = df.copy()
    out["diag_clean"] = out[col].apply(clean_diagnosis)
    out["labels"] = out["diag_clean"].apply(get_labels)
    n_before = len(out)
    out = out[out["labels"].str.len() > 0]
    counts = pd.Series([lab for labels in out["labels"] for lab in labels]).value_counts()
    keep = counts[counts >= min_count].index.tolist()
    out["labels"] = out["labels"].apply(lambda ls: [lab for lab in ls if lab in keep])
    out = out[out["labels"].str.len() > 0].reset_index(drop=True)
    # Re-fit without fixed classes, exactly like the notebook's final alignment cell:
    # MultiLabelBinarizer.classes_ is alphabetical and becomes the model label order.
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(out["labels"])
    return out, y, list(mlb.classes_), counts.to_dict(), n_before


# ---------------------------------------------------------------------------
# Supporting rule-based extraction (explicitly NOT model predictions)
# ---------------------------------------------------------------------------
def _negation_window(text: str, start: int, width: int = 45) -> str:
    return text[max(0, start - width):start]


def _is_negated(text: str, match_start: int) -> bool:
    window = _negation_window(text, match_start)
    return bool(NEGATION_CUES.search(window))


def rule_based_label_mentions(raw_text: str) -> list[dict]:
    """Keyword hits from the original label rules, with negation awareness.

    These are supporting signals only. They are never mixed into the BiomedBERT
    probabilities and the UI labels them separately.
    """
    text = "" if raw_text is None else str(raw_text)
    low = text.lower()
    out: list[dict] = []
    for label, pattern in RULES.items():
        try:
            matches = list(re.finditer(pattern, low, flags=re.IGNORECASE))
        except re.error:
            matches = []
        for m in matches:
            out.append({
                "label": label,
                "label_display": LABEL_DISPLAY.get(label, label),
                "matched_text": text[max(0, m.start() - 25):m.end() + 25].strip(),
                "negated": _is_negated(low, m.start()),
                "source": "rule_based_support",
            })
    return out


def extract_symptoms(raw_text: str) -> list[dict]:
    text = "" if raw_text is None else str(raw_text)
    low = text.lower()
    found = []
    for name, pattern in SYMPTOM_PATTERNS.items():
        for m in re.finditer(pattern, low, flags=re.IGNORECASE):
            found.append({
                "symptom": name.replace("_", " "),
                "matched_text": text[max(0, m.start() - 20):m.end() + 20].strip(),
                "negated": _is_negated(low, m.start()),
            })
            break  # one representative mention per symptom
    return found


TOOTH_BLOCK = re.compile(
    r"(?:\btooth\b|\bteeth\b|\btooth\s*#|\bteeth\s*#|#)\s*"
    r"((?:\d{1,2})(?:\s*(?:,|and|&|/|-)\s*\d{1,2})*)",
    re.IGNORECASE,
)
TOOTH_SINGLE = re.compile(r"\btooth\s*#?\s*(\d{1,2})\b", re.IGNORECASE)


def _valid_fdi(n: int) -> bool:
    if n < 11 or n > 48:
        return False
    quadrant, tooth = divmod(n, 10)
    return 1 <= quadrant <= 4 and 1 <= tooth <= 8


def extract_tooth_numbers(raw_text: str) -> list[dict]:
    """Conservative FDI tooth-number extraction near explicit tooth references.

    Only numbers preceded by 'tooth', 'teeth' or '#' are considered, which avoids ages,
    dates and doses. Each number is validated against FDI quadrants (11-48).
    """
    text = "" if raw_text is None else str(raw_text)
    out: list[dict] = []
    seen: set[int] = set()
    for m in TOOTH_BLOCK.finditer(text):
        block = m.group(1)
        for token in re.findall(r"\d{1,2}", block):
            n = int(token)
            if _valid_fdi(n) and n not in seen:
                seen.add(n)
                out.append({
                    "tooth": n,
                    "notation": "FDI",
                    "context": text[max(0, m.start() - 20):m.end() + 20].strip(),
                })
    # fall back to single explicit "tooth N" mentions already covered above
    for m in TOOTH_SINGLE.finditer(text):
        n = int(m.group(1))
        if _valid_fdi(n) and n not in seen:
            seen.add(n)
            out.append({"tooth": n, "notation": "FDI", "context": m.group(0)})
    return sorted(out, key=lambda d: d["tooth"])


def supporting_information(raw_text: str) -> dict:
    mentions = rule_based_label_mentions(raw_text)
    symptoms = extract_symptoms(raw_text)
    teeth = extract_tooth_numbers(raw_text)
    positive_mentions = [m for m in mentions if not m["negated"]]
    negated_mentions = [m for m in mentions if m["negated"]]
    return {
        "source": "rule_based_support",
        "note": (
            "Keyword rules from the original project. These are supporting signals, not "
            "BiomedBERT predictions; keyword matches can be incomplete or wrong."
        ),
        "label_mentions": positive_mentions,
        "negated_label_mentions": negated_mentions,
        "symptoms": [s for s in symptoms if not s["negated"]],
        "negated_symptoms": [s for s in symptoms if s["negated"]],
        "tooth_numbers": teeth,
    }
