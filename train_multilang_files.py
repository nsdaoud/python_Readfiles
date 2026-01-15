#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import sys
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import joblib
import pandas as pd
import pdfplumber
import pytesseract
from PIL import Image
from docx import Document
import openpyxl
from unidecode import unidecode

from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix


# ============================
# CONFIGURATION
# ============================
CSV_PATH_DEFAULT = r"C:\Work\sysmatrics\AI_Read_files\generated_documents\training_data_New.csv"
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

LABELS = ["Invoice", "CV", "PO", "Government"]
VALID_LABELS = set(LABELS)

SUPPORTED_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff",
                 ".bmp", ".docx", ".xlsx", ".xlsm", ".txt"}

TESS_LANGS = "eng+fra+ara+deu+ita"
PDF_OCR_MIN_CHARS = 80
MAX_OCR_PAGES = 2
OCR_DPI = 200


# ============================
# TESSERACT SETUP (WINDOWS)
# ============================
def configure_tesseract():
    if not os.path.exists(TESSERACT_PATH):
        raise RuntimeError(f"Tesseract not found: {TESSERACT_PATH}")
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
    pytesseract.get_tesseract_version()


# ============================
# LABEL NORMALIZATION
# ============================
def _strip_lower(s: str) -> str:
    s = str(s).strip().strip('"').strip("'")
    s = re.sub(r"\s+", " ", s)
    return unidecode(s).lower()


LABEL_SYNONYMS = {
    # Invoice
    "invoice": "Invoice",
    "invoices": "Invoice",
    "inv": "Invoice",
    "facture": "Invoice",
    "fattura": "Invoice",
    "rechnung": "Invoice",
    "invoice number": "Invoice",

    # CV
    "cv": "CV",
    "resume": "CV",
    "résumé": "CV",
    "resumé": "CV",
    "curriculum vitae": "CV",

    # PO
    "po": "PO",
    "p.o.": "PO",
    "purchase order": "PO",
    "bon de commande": "PO",
    "po number": "PO",

    # Government
    "government": "Government",
    "gov": "Government",
    "govt": "Government",
    "official": "Government",
}

ARABIC_GOV_PATTERN = re.compile(r"الأكاديمية\s+اللبنانية")


def normalize_label(raw) -> Optional[str]:
    if raw is None:
        return None

    s = str(raw).strip().strip('"').strip("'")
    if not s or s.lower() in {"nan", "none"}:
        return None

    # Arabic academy label -> Government
    if ARABIC_GOV_PATTERN.search(s):
        return "Government"

    key = _strip_lower(s)

    # Canonical direct match
    for lbl in LABELS:
        if _strip_lower(lbl) == key:
            return lbl

    # Synonyms
    return LABEL_SYNONYMS.get(key)


# ============================
# TEXT EXTRACTION
# ============================
def normalize_text(text: str) -> str:
    text = text.replace("\u200f", " ").replace("\u200e", " ")
    return re.sub(r"\s+", " ", text).strip()


def is_arabic_heavy(text: str, threshold: float = 0.15) -> bool:
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    return arabic / max(len(text), 1) >= threshold


def ocr_image(img: Image.Image) -> str:
    return pytesseract.image_to_string(img, lang=TESS_LANGS)


def extract_text_from_pdf(path: Path) -> str:
    text_chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            if t.strip():
                text_chunks.append(t)

    text = normalize_text("\n".join(text_chunks))
    if len(text) >= PDF_OCR_MIN_CHARS:
        return text

    # OCR fallback (first pages only)
    ocr_chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages[:MAX_OCR_PAGES]:
            img = page.to_image(resolution=OCR_DPI).original
            ocr_chunks.append(ocr_image(img))

    return normalize_text("\n".join(ocr_chunks))


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()

    if ext == ".pdf":
        text = extract_text_from_pdf(path)
    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        text = ocr_image(Image.open(path))
    elif ext == ".docx":
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text)
    elif ext in {".xlsx", ".xlsm"}:
        wb = openpyxl.load_workbook(path, data_only=True)
        chunks = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                for v in row:
                    if v is not None:
                        chunks.append(str(v))
        text = "\n".join(chunks)
    elif ext == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    text = normalize_text(text)
    return text if is_arabic_heavy(text) else unidecode(text)


# ============================
# CSV LOADING (ROBUST)
# ============================
def read_csv_safely(csv_path: str) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "cp1256", "cp1252"):
        try:
            return pd.read_csv(csv_path, encoding=enc, engine="python")
        except Exception:
            pass
    return pd.read_csv(csv_path, engine="python")


def pick_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def load_dataset(csv_path: str) -> Tuple[List[str], List[str]]:
    df = read_csv_safely(csv_path)

    filepath_col = pick_column(df, ["filepath", "file_path", "path", "filename"])
    label_col = pick_column(df, ["label", "type", "doc_type", "class"])

    print("=== CSV Columns Detected ===")
    print("All columns:", list(df.columns))
    print("filepath_col:", filepath_col)
    print("label_col   :", label_col)
    print("============================\n")

    if not filepath_col or not label_col:
        raise RuntimeError("Could not find filepath/label columns in CSV. Check headers.")

    X, y = [], []

    stats: Dict[str, int] = {
        "rows_total": 0,
        "missing_filepath": 0,
        "missing_label": 0,
        "invalid_label": 0,
        "missing_file": 0,
        "unsupported_ext": 0,
        "extract_failed": 0,
        "empty_text": 0,
        "kept": 0,
    }

    for i, row in df.iterrows():
        stats["rows_total"] += 1

        raw_fp = row.get(filepath_col, "")
        raw_lb = row.get(label_col, None)

        fp = str(raw_fp).strip().strip('"').strip("'")
        if not fp or fp.lower() in {"nan", "none"}:
            stats["missing_filepath"] += 1
            continue

        label = normalize_label(raw_lb)
        if label is None:
            stats["invalid_label"] += 1
            continue

        p = Path(fp)
        if not p.is_absolute():
            # If relative path in CSV, resolve relative to CSV file folder
            p = (Path(csv_path).parent / p).resolve()

        if not p.exists():
            stats["missing_file"] += 1
            continue

        if p.suffix.lower() not in SUPPORTED_EXT:
            stats["unsupported_ext"] += 1
            continue

        try:
            text = extract_text(p)
            if not text.strip():
                stats["empty_text"] += 1
                continue
            X.append(text)
            y.append(label)
            stats["kept"] += 1
        except Exception:
            stats["extract_failed"] += 1

    print("=== Dataset Load Stats ===")
    for k, v in stats.items():
        print(f"{k:>16}: {v}")
    print("==========================\n")

    return X, y


# ============================
# MODEL
# ============================
def build_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=80_000)),
    ])

    base = Pipeline([
        ("features", features),
        ("clf", LinearSVC())
    ])

    # Calibrate for confidence scoring
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


# ============================
# MAIN
# ============================
def main():
    configure_tesseract()

    csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH_DEFAULT
    model_out = sys.argv[2] if len(sys.argv) > 2 else "doc_type_model.joblib"

    if not Path(csv_path).exists():
        raise RuntimeError(f"CSV not found: {csv_path}")

    X, y = load_dataset(csv_path)

    if len(X) == 0:
        raise RuntimeError(
            "Loaded 0 samples. Check the printed stats above:\n"
            "- Are filepath/label columns detected correctly?\n"
            "- Do file paths exist and are they absolute?\n"
            "- Are labels mapped (Invoice/CV/PO/Government)?"
        )

    # Split (stratify may fail if class counts too small)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        print("[WARN] Stratified split failed (small class counts). Using random split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    model = build_model()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, preds))

    print("=== Confusion Matrix (rows=true, cols=pred) ===")
    print(confusion_matrix(y_test, preds, labels=LABELS))
    print("Label order:", LABELS)

    joblib.dump(model, model_out)
    print(f"\nSaved model to: {model_out}")


if __name__ == "__main__":
    main()
