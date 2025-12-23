# train_model.py

from pathlib import Path
import re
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


# ----------------- OCR: PaddleOCR (multilingual) -----------------
# PaddleOCR supports many languages; for mixed languages, "en" works well for Latin scripts.
# For Arabic, use lang="arabic". If your dataset mixes Arabic + Latin, a practical approach is:
# - run OCR twice (en + arabic) and combine results (implemented below).
OCR_EN = PaddleOCR(use_angle_cls=True, lang="en")        # English + general Latin
OCR_AR = PaddleOCR(use_angle_cls=True, lang="arabic")    # Arabic

# If you prefer speed, you can disable angle_cls, but accuracy may drop:
# PaddleOCR(use_angle_cls=False, lang="en")


# ----------------- Text normalization (good for Arabic + Latin) -----------------

ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"

def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\u00A0", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # Arabic normalization
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("[ىي]", "ي", text)
    text = text.replace("ة", "ه")

    return text.lower()


# ----------------- Extraction helpers -----------------

def extract_text_from_pdf_textlayer(path: Path) -> str:
    """Fast extraction for text-based PDFs."""
    text_parts = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
    except Exception as e:
        print(f"[WARN] Failed text-layer PDF read {path}: {e}")
    return "\n".join(text_parts).strip()


def ocr_image_with_paddle(img: Image.Image) -> str:
    """
    Run OCR with PaddleOCR. We run both English and Arabic OCR and merge text.
    """
    # PaddleOCR accepts numpy arrays (RGB)
    import numpy as np
    arr = np.array(img.convert("RGB"))

    out_texts = []

    # English/Latin OCR
    try:
        result_en = OCR_EN.ocr(arr, cls=True)
        if result_en:
            for line in result_en[0]:
                out_texts.append(line[1][0])
    except Exception as e:
        print(f"[WARN] OCR_EN failed: {e}")

    # Arabic OCR
    try:
        result_ar = OCR_AR.ocr(arr, cls=True)
        if result_ar:
            for line in result_ar[0]:
                out_texts.append(line[1][0])
    except Exception as e:
        print(f"[WARN] OCR_AR failed: {e}")

    return "\n".join(out_texts).strip()


def extract_text_from_pdf_with_ocr(path: Path, dpi: int = 250) -> str:
    """
    Convert PDF pages to images then OCR with PaddleOCR.
    Requires poppler installed for pdf2image.
    """
    text_parts = []
    try:
        pages = convert_from_path(str(path), dpi=dpi)
        for img in pages:
            text_parts.append(ocr_image_with_paddle(img))
    except Exception as e:
        print(f"[WARN] Failed OCR PDF read {path}: {e}")
    return "\n".join([t for t in text_parts if t]).strip()


def extract_text_from_pdf(path: Path, min_text_chars: int = 60) -> str:
    """
    1) Try text layer (pdfplumber)
    2) If empty/too short => OCR fallback (PaddleOCR)
    """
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
    df = pd.read_csv(csv_path)
    texts, labels = [], []

    for _, row in df.iterrows():
        file_path = Path(str(row["file_path"]))
        label = str(row["label"]).strip().upper()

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

    # Multilingual-friendly TF-IDF:
    # Char ngrams work across EN/DE/IT/AR better than word TF-IDF + English stopwords.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 6),
            min_df=2,
            max_features=50000
        )),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    print("[INFO] Training model...")
    pipeline.fit(X_train, y_train)

    print("[INFO] Evaluating on validation set...")
    y_pred = pipeline.predict(X_val)
    print(classification_report(y_val, y_pred))

    print(f"[INFO] Saving model to {model_path}")
    joblib.dump(pipeline, model_path)


def main():
    # IMPORTANT: use raw string on Windows
    csv_path = Path(r"C:\Work\sysmatrics\AI_Read_files\generated_documents\training_data.csv")
    model_path = Path("doc_classifier.joblib")

    print("[INFO] Loading training data...")
    texts, labels = load_training_data(csv_path)

    if not texts:
        print("[ERROR] No training texts loaded. Check your CSV and files.")
        return

    train_and_save_model(texts, labels, model_path)
    print("[INFO] Training complete.")


if __name__ == "__main__":
    main()
