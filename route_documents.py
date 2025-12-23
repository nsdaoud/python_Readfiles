# route_documents.py

from pathlib import Path
import shutil
import pdfplumber
from docx import Document as DocxDocument
import pandas as pd
import joblib

# --------- CONFIGURATION ---------

# Incoming folder where new files arrive
INCOMING_DIR = Path("Incoming")

# Target folders (you can change these paths to A01, A02, A03, etc.)
FINANCE_DIR = Path("Finance")  # for INVOICE
HR_DIR = Path("HR")            # for CV
PO_DIR = Path("PO")            # for PO
REVIEW_DIR = Path("Manual_Review")  # for low-confidence or unknown

# Map labels to directories
LABEL_TO_DIR = {
    "INVOICE": FINANCE_DIR,
    "CV": HR_DIR,
    "PO": PO_DIR,
}

MODEL_PATH = Path("doc_classifier.joblib")

# Confidence threshold – below this goes to Manual_Review
CONFIDENCE_THRESHOLD = 0.7


# --------- Text extraction helpers (same as training) ---------

def extract_text_from_pdf(path: Path) -> str:
    text_parts = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
    except Exception as e:
        print(f"[WARN] Failed to read PDF {path}: {e}")
    return "\n".join(text_parts)


def extract_text_from_word(path: Path) -> str:
    text_parts = []
    try:
        doc = DocxDocument(str(path))
        for para in doc.paragraphs:
            text_parts.append(para.text)
    except Exception as e:
        print(f"[WARN] Failed to read Word {path}: {e}")
    return "\n".join(text_parts)


def extract_text_from_excel(path: Path) -> str:
    text_parts = []
    try:
        sheets = pd.read_excel(str(path), sheet_name=None, header=None)
        for sheet_name, df in sheets.items():
            for row in df.values:
                row_str = " ".join(str(cell) for cell in row if not pd.isna(cell))
                text_parts.append(row_str)
    except Exception as e:
        print(f"[WARN] Failed to read Excel {path}: {e}")
    return "\n".join(text_parts)


def extract_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in [".docx"]:
        return extract_text_from_word(path)
    elif ext in [".xlsx", ".xls"]:
        return extract_text_from_excel(path)
    else:
        print(f"[WARN] Unsupported file type for {path}, extension: {ext}")
        return ""


# --------- Routing logic ---------

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Run train_model.py first.")
    print(f"[INFO] Loading model from {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    return model


def ensure_directories():
    for d in [INCOMING_DIR, FINANCE_DIR, HR_DIR, PO_DIR, REVIEW_DIR]:
        d.mkdir(exist_ok=True)


def route_file(path: Path, model):
    print(f"[INFO] Processing file: {path.name}")

    text = extract_text_from_file(path)
    if not text.strip():
        print("[WARN] No text extracted. Sending to Manual_Review.")
        target_dir = REVIEW_DIR
    else:
        # We assume classifier is a scikit-learn model with predict_proba
        try:
            probs = model.predict_proba([text])[0]
            labels = model.classes_
            max_idx = probs.argmax()
            predicted_label = labels[max_idx]
            confidence = probs[max_idx]

            print(f"[INFO] Predicted label: {predicted_label}, confidence: {confidence:.3f}")

            if confidence < CONFIDENCE_THRESHOLD:
                print("[INFO] Low confidence. Sending to Manual_Review.")
                target_dir = REVIEW_DIR
            else:
                target_dir = LABEL_TO_DIR.get(predicted_label, REVIEW_DIR)
                if target_dir is REVIEW_DIR:
                    print("[INFO] Label not mapped. Sending to Manual_Review.")
        except AttributeError:
            # If model doesn't support predict_proba, fallback to predict only
            predicted_label = model.predict([text])[0]
            print(f"[INFO] Predicted label (no probas): {predicted_label}")
            target_dir = LABEL_TO_DIR.get(predicted_label, REVIEW_DIR)

    target_dir.mkdir(exist_ok=True)
    dest = target_dir / path.name
    print(f"[INFO] Moving file to: {dest}")
    shutil.move(str(path), str(dest))


def main():
    ensure_directories()
    model = load_model()

    for file_path in INCOMING_DIR.iterdir():
        if file_path.is_file():
            route_file(file_path, model)

    print("[INFO] Routing complete.")


if __name__ == "__main__":
    main()
