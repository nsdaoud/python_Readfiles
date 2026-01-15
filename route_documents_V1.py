# route_documents.py

from pathlib import Path
import shutil
import re
import unicodedata

import pdfplumber
from docx import Document as DocxDocument
import pandas as pd
import joblib


# --------- CONFIGURATION ---------

INCOMING_DIR = Path("Incoming")

FINANCE_DIR = Path("Finance")         # INVOICE
HR_DIR = Path("HR")                   # CV
PO_DIR = Path("PO")                   # PO
HOKOUK_DIR = Path("hokouk")           # مدرسة الحقوق + الأكاديمية اللبنانية
REVIEW_DIR = Path("Manual_Review")

MODEL_PATH = Path("doc_classifier.joblib")  # single-label OR multi-label bundle

CONFIDENCE_THRESHOLD = 0.7
MULTILABEL_PROB_THRESHOLD = 0.5


# --------- Normalization (match training as much as possible) ---------

ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"

# Invisible / bidi marks that often appear in Arabic text and break equality checks
INVISIBLES_TRANSLATION = dict.fromkeys([
    0x200E,  # LRM
    0x200F,  # RLM
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # bidi embedding/override
    0x2066, 0x2067, 0x2068, 0x2069,          # bidi isolate marks
    0xFEFF,  # BOM / ZWNBSP
    0x200B,  # zero width space
], None)

# Pipe variants that look like | but are different characters
PIPE_VARIANTS = {
    "│": "|",
    "￨": "|",
    "┃": "|",
    "丨": "|",
}


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(INVISIBLES_TRANSLATION)

    text = text.replace("\u00A0", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # Arabic normalization (light)
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("[ىي]", "ي", text)
    text = text.replace("ة", "ه")

    return text.lower()


def normalize_label(label: str) -> str:
    """
    Strong normalization for reliable label matching in Arabic.
    Handles:
    - quotes (normal & smart)
    - invisible bidi marks
    - non-breaking spaces
    - pipe variants (│, ￨, etc.)
    - spaces around |
    - Arabic letter normalization (ة/ه, أ/ا, etc.)
    """
    if not label:
        return ""

    s = unicodedata.normalize("NFKC", str(label))
    s = s.translate(INVISIBLES_TRANSLATION)
    s = s.replace("\u00A0", " ")
    s = s.strip()

    # strip wrapping quotes (normal + smart)
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ['"', "'", "“", "”", "‘", "’"]:
        s = s[1:-1].strip()

    # normalize punctuation
    s = s.replace("،", ",")

    # normalize pipe variants and spacing around pipes
    for k, v in PIPE_VARIANTS.items():
        s = s.replace(k, v)
    s = re.sub(r"\s*\|\s*", "|", s)

    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()

    # Arabic normalization (match training)
    s = ARABIC_DIACRITICS.sub("", s)
    s = s.replace(TATWEEL, "")
    s = re.sub("[إأآا]", "ا", s)
    s = re.sub("[ىي]", "ي", s)
    s = s.replace("ة", "ه")

    return s.casefold()


# --------- Routing rules ---------

SINGLE_LABEL_MAP = {
    normalize_label("INVOICE"): FINANCE_DIR,
    normalize_label("CV"): HR_DIR,
    normalize_label("PO"): PO_DIR,

    # Arabic combined label variants (single-label model)
    normalize_label("مدرسة"): HOKOUK_DIR
    # extra space variant
}

# Multi-label rule: if BOTH labels present -> hokouk
MULTILABEL_RULES = [
    (frozenset([normalize_label("INVOICE")]), FINANCE_DIR),
    (frozenset([normalize_label("CV")]), HR_DIR),
    (frozenset([normalize_label("PO")]), PO_DIR),
    (frozenset([
        normalize_label("مدرسة")
    ]), HOKOUK_DIR),
]


# --------- Text extraction helpers ---------

def extract_text_from_pdf(path: Path) -> str:
    parts = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    parts.append(t)
    except Exception as e:
        print(f"[WARN] Failed to read PDF {path}: {e}")
    return "\n".join(parts)


def extract_text_from_word(path: Path) -> str:
    parts = []
    try:
        doc = DocxDocument(str(path))
        for para in doc.paragraphs:
            if para.text and para.text.strip():
                parts.append(para.text)
    except Exception as e:
        print(f"[WARN] Failed to read Word {path}: {e}")
    return "\n".join(parts)


def extract_text_from_excel(path: Path) -> str:
    parts = []
    try:
        sheets = pd.read_excel(str(path), sheet_name=None, header=None)
        for _, df in sheets.items():
            for row in df.values:
                row_str = " ".join(str(cell) for cell in row if not pd.isna(cell))
                if row_str.strip():
                    parts.append(row_str)
    except Exception as e:
        print(f"[WARN] Failed to read Excel {path}: {e}")
    return "\n".join(parts)


def extract_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext == ".docx":
        return extract_text_from_word(path)
    elif ext in [".xlsx", ".xls"]:
        return extract_text_from_excel(path)
    else:
        print(f"[WARN] Unsupported file type for {path}, extension: {ext}")
        return ""


# --------- Model loading / prediction ---------

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Train first.")
    print(f"[INFO] Loading model from {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def is_multilabel_bundle(model_obj) -> bool:
    return isinstance(model_obj, dict) and "pipeline" in model_obj and "mlb" in model_obj


def predict_single_label(model, text: str):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        labels = model.classes_
        max_idx = probs.argmax()
        return labels[max_idx], float(probs[max_idx])
    else:
        return model.predict([text])[0], None


def predict_multi_labels(bundle, text: str):
    pipeline = bundle["pipeline"]
    mlb = bundle["mlb"]
    label_names = list(mlb.classes_)

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
    else:
        pred = pipeline.predict([text])[0]
        probs = pred.astype(float)

    label_probs = {label_names[i]: float(probs[i]) for i in range(len(label_names))}
    present = [label_names[i] for i in range(len(label_names)) if probs[i] >= MULTILABEL_PROB_THRESHOLD]
    return present, label_probs


def route_from_multilabel(predicted_labels_norm_set):
    for required_set, target_dir in MULTILABEL_RULES:
        if required_set.issubset(predicted_labels_norm_set):
            return target_dir
    return REVIEW_DIR


# --------- File moving ---------

def ensure_directories():
    for d in [INCOMING_DIR, FINANCE_DIR, HR_DIR, PO_DIR, HOKOUK_DIR, REVIEW_DIR]:
        d.mkdir(exist_ok=True)


def move_to_dir(src: Path, target_dir: Path):
    target_dir.mkdir(exist_ok=True)
    dest = target_dir / src.name

    if dest.exists():
        stem, suffix = src.stem, src.suffix
        i = 1
        while True:
            candidate = target_dir / f"{stem}__{i}{suffix}"
            if not candidate.exists():
                dest = candidate
                break
            i += 1

    print(f"[INFO] Moving file to: {dest}")
    shutil.move(str(src), str(dest))


def route_file(path: Path, model_obj):
    print(f"\n[INFO] Processing file: {path.name}")

    raw_text = extract_text_from_file(path)
    text = normalize_text(raw_text)
    print(f"[INFO] Processing text: {text}")
    if not text.strip():
        print("[WARN] No text extracted. Sending to Manual_Review.")
        move_to_dir(path, REVIEW_DIR)
        return

    # ---- MULTI-LABEL MODEL ----
    if is_multilabel_bundle(model_obj):
        present_labels, _ = predict_multi_labels(model_obj, text)
        present_norm = {normalize_label(l) for l in present_labels}

        print(f"[INFO] Predicted multi-labels: {present_labels}")
        target_dir = route_from_multilabel(present_norm)

        if target_dir is REVIEW_DIR:
            print("[INFO] No routing rule matched. Sending to Manual_Review.")
        move_to_dir(path, target_dir)
        return

    # ---- SINGLE-LABEL MODEL ----
    predicted_label, confidence = predict_single_label(model_obj, text)
    print(f"[INFO] Predicted label: {predicted_label}" + (f", confidence: {confidence:.3f}" if confidence is not None else ""))

    if confidence is not None and confidence < CONFIDENCE_THRESHOLD:
        print("[INFO] Low confidence. Sending to Manual_Review.")
        move_to_dir(path, REVIEW_DIR)
        return

    predicted_norm = normalize_label(predicted_label)

    # Debug that reveals hidden chars if mapping fails
    print("[DEBUG] predicted_norm repr:", repr(predicted_norm))

    target_dir = SINGLE_LABEL_MAP.get(predicted_norm, REVIEW_DIR)
    if target_dir is REVIEW_DIR:
        print("[DEBUG] map keys repr:", [repr(k) for k in SINGLE_LABEL_MAP.keys()])
        print("[INFO] Label not mapped. Sending to Manual_Review.")

    move_to_dir(path, target_dir)


def main():
    ensure_directories()
    model_obj = load_model()

    for file_path in INCOMING_DIR.iterdir():
        if file_path.is_file():
            route_file(file_path, model_obj)

    print("\n[INFO] Routing complete.")


if __name__ == "__main__":
    main()
