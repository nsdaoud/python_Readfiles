#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
routed_doc_multilang.py — Classify and route documents into folders.

Usage:
  python routed_doc_multilang.py "C:\\Work\\incoming" "C:\\Work\\routed" doc_type_model.joblib ^
    --copy --threshold 0.70 --log routed_log.csv

Default behavior: move files. Use --copy to copy instead.

Routing map:
- Invoice -> Finance
- CV -> HR
- PO -> Procurement
- Government -> GV
- Unknown -> Unknown
"""

import argparse
import csv
import os
import re
import shutil
from pathlib import Path
from typing import Optional, Tuple

import joblib
import pdfplumber
import pytesseract
from PIL import Image
from docx import Document
import openpyxl
from unidecode import unidecode


# ============================
# CONFIG
# ============================
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESS_LANGS = "eng+fra+ara+deu+ita"

SUPPORTED_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".docx", ".xlsx", ".xlsm", ".txt"}

LABELS = ["Invoice", "CV", "PO", "Government"]

ROUTE_MAP = {
    "Invoice": "Finance",
    "CV": "HR",
    "PO": "Procurement",
    "Government": "GV",
    "Unknown": "Unknown",
}

# OCR speed knobs
PDF_OCR_MIN_CHARS = 80
MAX_OCR_PAGES = 2
OCR_DPI = 200

# Hybrid keyword rules (fast + robust)
KEYWORD_RULES = [
    ("Government", [r"الأكاديمية\s+اللبنانية"]),
    ("PO", [r"\bPO\s*Number\b", r"\bPO\s*Code\b", r"\bP\.?O\.?\b", r"\bPurchase\s+Order\b"]),
    ("Invoice", [r"\bInvoice\b", r"\bInvoice\s*Number\b", r"\bFacture\b", r"\bFattura\b", r"\bRechnung\b"]),
    ("CV", [r"\bCurriculum\s+Vitae\b", r"\bCV\b", r"\bRésumé\b", r"\bResume\b"]),
]


# ============================
# Tesseract setup
# ============================
def configure_tesseract():
    if os.path.exists(TESSERACT_PATH):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
    # If it doesn't exist, pytesseract will try PATH; error will be raised on OCR call.


# ============================
# Text extraction utilities
# ============================
def normalize_text(text: str) -> str:
    text = text.replace("\u200f", " ").replace("\u200e", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_arabic_heavy(text: str, threshold: float = 0.15) -> bool:
    if not text:
        return False
    arabic_chars = sum(
        1 for c in text
        if ("\u0600" <= c <= "\u06FF") or ("\u0750" <= c <= "\u077F")
    )
    return (arabic_chars / max(len(text), 1)) >= threshold


def ocr_image(pil_img: Image.Image) -> str:
    return pytesseract.image_to_string(pil_img, lang=TESS_LANGS)


def extract_text_from_pdf(path: str) -> str:
    # Try normal PDF text extraction first
    text_chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_chunks.append(page_text)
    text = normalize_text("\n".join(text_chunks))

    # OCR fallback (fast): only first N pages, lower DPI
    if len(text) < PDF_OCR_MIN_CHARS:
        ocr_chunks = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:MAX_OCR_PAGES]:
                pil_img = page.to_image(resolution=OCR_DPI).original
                ocr_chunks.append(ocr_image(pil_img))
        text = normalize_text("\n".join(ocr_chunks))

    return text


def extract_text_from_docx(path: str) -> str:
    doc = Document(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text)
    return normalize_text(text)


def extract_text_from_xlsx(path: str, max_cells: int = 5000) -> str:
    wb = openpyxl.load_workbook(path, data_only=True)
    chunks = []
    count = 0
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            for v in row:
                if v is None:
                    continue
                chunks.append(str(v))
                count += 1
                if count >= max_cells:
                    break
            if count >= max_cells:
                break
        if count >= max_cells:
            break
    return normalize_text("\n".join(chunks))


def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return normalize_text(f.read())


def extract_text_from_image(path: str) -> str:
    img = Image.open(path)
    return normalize_text(ocr_image(img))


def extract_text(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported file type: {ext}")

    if ext == ".pdf":
        text = extract_text_from_pdf(path)
    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        text = extract_text_from_image(path)
    elif ext == ".docx":
        text = extract_text_from_docx(path)
    elif ext in {".xlsx", ".xlsm"}:
        text = extract_text_from_xlsx(path)
    elif ext == ".txt":
        text = extract_text_from_txt(path)
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    if not is_arabic_heavy(text):
        text = unidecode(text)

    return text


# ============================
# Prediction + Confidence
# ============================
def rule_based_label(text: str) -> Optional[str]:
    for label, patterns in KEYWORD_RULES:
        for pat in patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                return label
    return None


def predict_with_confidence(model, text: str) -> Tuple[str, float, str]:
    rb = rule_based_label(text)
    if rb:
        return rb, 0.99, "rule"

    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    best_i = int(probs.argmax())
    return classes[best_i], float(probs[best_i]), "ml"


# ============================
# Routing
# ============================
def safe_dest_path(dest_dir: Path, src: Path) -> Path:
    dest = dest_dir / src.name
    if not dest.exists():
        return dest
    stem, suf = src.stem, src.suffix
    i = 1
    while True:
        candidate = dest_dir / f"{stem}__{i}{suf}"
        if not candidate.exists():
            return candidate
        i += 1


def transfer_file(src: Path, dest: Path, copy_mode: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode:
        shutil.copy2(str(src), str(dest))
    else:
        shutil.move(str(src), str(dest))


def main():
    configure_tesseract()

    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Folder containing incoming documents")
    parser.add_argument("output_dir", help="Root folder to route documents into")
    parser.add_argument("model_path", nargs="?", default="doc_type_model.joblib", help="Path to trained model .joblib")
    parser.add_argument("--copy", action="store_true", help="Copy instead of move (default: move)")
    parser.add_argument("--threshold", type=float, default=0.70, help="Confidence threshold for known classes")
    parser.add_argument("--log", default=None, help="Optional CSV log output path")
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    log_rows = []
    processed = 0

    for p in input_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in SUPPORTED_EXT:
            continue

        row = {
            "file": str(p),
            "predicted_label": "",
            "confidence": "",
            "final_label": "",
            "routed_to": "",
            "method": "",
            "error": "",
        }

        try:
            text = extract_text(str(p))
            if not text.strip():
                final_label = "Unknown"
                conf = 0.0
                method = "none"
                pred_label = ""
            else:
                pred_label, conf, method = predict_with_confidence(model, text)
                final_label = pred_label if conf >= args.threshold else "Unknown"

            row["predicted_label"] = pred_label
            row["confidence"] = f"{conf:.4f}"
            row["method"] = method
            row["final_label"] = final_label

            bucket = ROUTE_MAP.get(final_label, "Unknown")
            dest_dir = output_dir / bucket
            dest = safe_dest_path(dest_dir, p)

            transfer_file(p, dest, args.copy)
            row["routed_to"] = str(dest)

            processed += 1
            print(f"[OK] {p.name} => {final_label} (conf={conf:.4f}, method={method})")

        except Exception as e:
            row["error"] = str(e)
            print(f"[ERR] {p}: {e}")

        log_rows.append(row)

    if args.log and log_rows:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(log_rows)
        print(f"\nWrote log to: {log_path}")

    print(f"\nDone. Processed {processed} files into: {output_dir}")
    print(f"Mode: {'COPY' if args.copy else 'MOVE'} | Threshold: {args.threshold:.2f}")


if __name__ == "__main__":
    main()
