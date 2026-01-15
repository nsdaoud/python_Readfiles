# train_model.py
# Adds a "safe print" mode so Arabic labels don't become "????" in broken terminals.
# It prints BOTH:
#  1) Normal report (may show ???? depending on your console)
#  2) A "Unicode-escaped" version that always shows correctly (e.g. \u0645\u062f...)

from pathlib import Path
import re
import sys
import io
import pandas as pd
import pdfplumber
from docx import Document as DocxDocument

from PIL import Image
from pdf2image import convert_from_path

from paddleocr import PaddleOCR

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib


# ----------------- UTF-8 output + safe printing helpers -----------------

def configure_utf8_output():
    """Try to force UTF-8 stdout/stderr where possible."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        return
    except Exception:
        pass

    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass


def unicode_escape(s: str) -> str:
    """
    Return a display-safe version of text for terminals that can't render Arabic.
    Example: 'مدرسة' -> '\\u0645\\u062f\\u0631\\u0633\\u0629'
    """
    if s is None:
        return ""
    return s.encode("unicode_escape").decode("ascii")


def print_report_safe(y_true, y_pred):
    """
    Prints:
      1) normal classification_report
      2) a Unicode-escaped classification_report so you can read labels even if terminal shows ????.
    """
    # Normal print
    print("\n[REPORT] Normal classification_report (may show ???? depending on your terminal):")
    print(classification_report(y_true, y_pred, zero_division=0))

    # Safe print: replace Arabic labels in the text report with escaped versions
    report_text = classification_report(y_true, y_pred, zero_division=0)

    # Replace each known label occurrence with its escaped form
    # (we build from unique labels in y_true/y_pred to avoid escaping metrics like 'accuracy')
    all_labels = sorted(set(list(y_true) + list(y_pred)), key=len, reverse=True)

    safe_text = report_text
    for lab in all_labels:
        safe_text = safe_text.replace(lab, unicode_escape(lab))

    print("\n[REPORT] Unicode-escaped classification_report (always readable):")
    print(safe_text)

    # Also print a legend mapping escaped->original (useful when copy/pasting)
    print("\n[REPORT] Label legend (escaped -> original):")
    for lab in all_labels:
        print(f"  {unicode_escape(lab)}  ->  {lab}")


configure_utf8_output()


# ----------------- OCR: PaddleOCR (multilingual) -----------------
OCR_EN = PaddleOCR(use_angle_cls=True, lang="en")

try:
    OCR_AR = PaddleOCR(use_angle_cls=True, lang="arabic")
except Exception:
    OCR_AR = PaddleOCR(use_angle_cls=True, lang="ar")


# ----------------- Text normalization (Arabic + Latin) -----------------
ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"

def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\u00A0", " ")
    text = re.sub(r"\s+", " ", text).strip()

    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("[ىي]", "ي", text)
    text = text.replace("ة", "ه")

    return text.lower()


def normalize_label(label: str) -> str:
    """Keep Arabic labels; normalize whitespace + Arabic variants to avoid split classes."""
    if label is None:
        return ""

    label = str(label).replace("\u00A0", " ")
    label = re.sub(r"\s+", " ", label).strip()

    label = ARABIC_DIACRITICS.sub("", label)
    label = label.replace(TATWEEL, "")
    label = re.sub("[إأآا]", "ا", label)
    label = re.sub("[ىي]", "ي", label)
    label = label.replace("ة", "ه")

    return label


# ----------------- Extraction helpers -----------------
def extract_text_from_pdf_textlayer(path: Path) -> str:
    text_parts = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
    except Exception as e:
        print(f"[WARN] Failed text-layer PDF read {path}: {e}")
    return "\n".join(text_parts).strip()


def ocr_image_with_paddle(img):
    import numpy as np
    arr = np.array(img.convert("RGB"))

    out_texts = []

    try:
        result_en = OCR_EN.ocr(arr, cls=True)
        if result_en:
            for line in result_en[0]:
                out_texts.append(line[1][0])
    except Exception as e:
        print(f"[WARN] OCR_EN failed: {e}")

    try:
        result_ar = OCR_AR.ocr(arr, cls=True)
        if result_ar:
            for line in result_ar[0]:
                out_texts.append(line[1][0])
    except Exception as e:
        print(f"[WARN] OCR_AR failed: {e}")

    return "\n".join(out_texts).strip()


def extract_text_from_pdf_with_ocr(path: Path, dpi: int = 250) -> str:
    text_parts = []
    try:
        pages = convert_from_path(str(path), dpi=dpi)
        for img in pages:
            t = ocr_image_with_paddle(img)
            if t:
                text_parts.append(t)
    except Exception as e:
        print(f"[WARN] Failed OCR PDF read {path}: {e}")
    return "\n".join(text_parts).strip()


def extract_text_from_pdf(path: Path, min_text_chars: int = 60) -> str:
    text = extract_text_from_pdf_textlayer(path)
    if len(text) >= min_text_chars:
        return normalize_text(text)

    ocr_text = extract_text_from_pdf_with_ocr(path)
    return normalize_text(ocr_text if ocr_text else text)


def extract_text_from_word(path: Path) -> str:
    text_parts = []
    try:
        doc = DocxDocument(str(path))
        for para in doc.paragraphs:
            text_parts.append(para.text)
    except Exception as e:
        print(f"[WARN] Failed to read Word {path}: {e}")
    return normalize_text("\n".join(text_parts))


def extract_text_from_excel(path: Path) -> str:
    text_parts = []
    try:
        sheets = pd.read_excel(str(path), sheet_name=None, header=None)
        for _, df in sheets.items():
            for row in df.values:
                row_str = " ".join(str(cell) for cell in row if not pd.isna(cell))
                if row_str.strip():
                    text_parts.append(row_str)
    except Exception as e:
        print(f"[WARN] Failed to read Excel {path}: {e}")
    return normalize_text("\n".join(text_parts))


def extract_text_from_image(path: Path) -> str:
    try:
        img = Image.open(str(path))
        text = ocr_image_with_paddle(img)
        return normalize_text(text)
    except Exception as e:
        print(f"[WARN] Failed to OCR image {path}: {e}")
        return ""


def extract_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext == ".docx":
        return extract_text_from_word(path)
    elif ext in [".xlsx", ".xls"]:
        return extract_text_from_excel(path)
    elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"]:
        return extract_text_from_image(path)
    else:
        print(f"[WARN] Unsupported file type for {path}, extension: {ext}")
        return ""


# ----------------- Training logic -----------------
def load_training_data(csv_path: Path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_cols = {"file_path", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. Found: {list(df.columns)}")

    texts, labels = [], []

    for _, row in df.iterrows():
        file_path = Path(str(row["file_path"]))
        label = normalize_label(row["label"])

        if not label:
            print(f"[WARN] Empty label for file: {file_path}")
            continue

        if not file_path.exists():
            print(f"[WARN] File does not exist: {file_path}")
            continue

        print(f"[INFO] Extracting text from: {file_path}")
        text = extract_text_from_file(file_path)

        if not text.strip():
            print(f"[WARN] No text extracted from: {file_path}")
            continue

        texts.append(text)
        labels.append(label)

    return texts, labels


def train_and_save_model(texts, labels, model_path: Path):
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 6),
            min_df=2,
            max_features=50000
        )),
        ("clf", LogisticRegression(max_iter=3000))
    ])

    print("[INFO] Training model...")
    pipeline.fit(X_train, y_train)

    print("[INFO] Evaluating on validation set...")
    y_pred = pipeline.predict(X_val)

    # ✅ Print both normal + safe (escaped) versions
    print_report_safe(y_val, y_pred)

    # Save report to Excel (Arabic displays correctly there)
    rep = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
    pd.DataFrame(rep).transpose().to_excel("classification_report.xlsx", index=True)
    print("[INFO] Saved report to classification_report.xlsx")

    print(f"[INFO] Saving model to {model_path}")
    joblib.dump(pipeline, model_path)


def main():
    csv_path = Path(r"C:\Work\sysmatrics\AI_Read_files\generated_documents\training_data_New.csv")
    model_path = Path("doc_classifier.joblib")

    print("[INFO] Loading training data...")
    texts, labels = load_training_data(csv_path)

    if not texts:
        print("[ERROR] No training texts loaded. Check your CSV and files.")
        return

    train_and_save_model(texts, labels, model_path)
    print("[INFO] Training complete.")

    print("\n[NOTE] If you still see ???? in the NORMAL report, that's your terminal font/encoding.")
    print("       The Unicode-escaped report and classification_report.xlsx will always be correct.")


if __name__ == "__main__":
    main()
