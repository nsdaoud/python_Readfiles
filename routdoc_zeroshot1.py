import argparse
import shutil
import re
from pathlib import Path

import numpy as np
from PIL import Image

from transformers import pipeline
from pypdf import PdfReader
from docx import Document
from paddleocr import PaddleOCR

LABELS = ["Invoice", "CV", "PO"]  # Purchase Order
DEST_FOLDERS = {
    "Invoice": "Finance",
    "CV": "HR",
    "PO": "PO",
    "IMAGE": "Images",     # NEW
    "OTHER": "Unsorted",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Prompt template used internally by the NLI zero-shot pipeline
HYPOTHESIS_TEMPLATE = "This document is about {}."

# Initialize PaddleOCR ONCE (important for performance)
# lang: "en", "fr", "ar", etc. (PaddleOCR doesn't use eng+fra+ara format)
OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="en")


def extract_text_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()


def extract_text_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs).strip()


def extract_text_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def extract_text_image_paddle(path: Path) -> str:
    """
    OCR an image using PaddleOCR and return plain text.
    """
    img = np.array(Image.open(path).convert("RGB"))
    result = OCR_ENGINE.ocr(img)

    if not result or not result[0]:
        return ""

    lines = []
    for line in result[0]:
        # line format: [box, (text, confidence)]
        lines.append(line[1][0])
    return "\n".join(lines).strip()


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_pdf(path)
    if ext == ".docx":
        return extract_text_docx(path)
    if ext in (".txt", ".md", ".log"):
        return extract_text_txt(path)
    if ext in IMAGE_EXTENSIONS:
        return extract_text_image_paddle(path)
    return ""  # unsupported


def shorten_for_model(text: str, max_chars: int = 6000) -> str:
    """
    Zero-shot models have limited input length; take a slice from start and end.
    """
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n...\n" + tail


def is_real_image_not_document(ocr_text: str, min_chars: int = 40, min_wordlike: int = 6) -> bool:
    """
    If OCR extracted too little text, treat it as an image (photo/logo/etc.)
    and route to Images/.
    """
    t = (ocr_text or "").strip()
    if len(t) < min_chars:
        return True
    tokens = re.findall(r"[A-Za-z0-9]{2,}", t)
    return len(tokens) < min_wordlike


def route_file(path: Path, classifier, threshold: float) -> tuple[str, float]:
    ext = path.suffix.lower()
    text = extract_text(path)

    # --- NEW: if image and looks like a real image (not a doc) => Images folder
    if ext in IMAGE_EXTENSIONS and is_real_image_not_document(text):
        return "IMAGE", 1.0

    if not text:
        return "OTHER", 0.0

    text = shorten_for_model(text)

    result = classifier(
        text,
        candidate_labels=LABELS,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        multi_label=False,
    )

    top_label = result["labels"][0]
    top_score = float(result["scores"][0])

    if top_score < threshold:
        return "OTHER", top_score

    return top_label, top_score


def safe_move(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.move(str(src), str(dst))
        return

    stem, suf = src.stem, src.suffix
    i = 1
    while True:
        candidate = dst.parent / f"{stem}_{i}{suf}"
        if not candidate.exists():
            shutil.move(str(src), str(candidate))
            return
        i += 1


def main():
    ap = argparse.ArgumentParser(description="Route documents to folders using zero-shot + PaddleOCR for images.")
    ap.add_argument("--in", dest="in_dir", required=True, help="Input folder containing incoming files")
    ap.add_argument("--out", dest="out_dir", required=True, help="Output root folder for routed files")
    ap.add_argument("--threshold", type=float, default=0.55, help="Min confidence to accept a label")
    ap.add_argument("--device", type=int, default=-1, help="GPU device id (0,1,...) or -1 for CPU")
    ap.add_argument("--dry-run", action="store_true", help="Print actions without moving files")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Multilingual zero-shot model (downloads once, runs locally afterward)
    classifier = pipeline(
        "zero-shot-classification",
        model="joeddav/xlm-roberta-large-xnli",
        device=args.device,
    )

    # Ensure destination folders exist
    for folder in DEST_FOLDERS.values():
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    for path in in_dir.iterdir():
        if not path.is_file():
            continue

        label, score = route_file(path, classifier, args.threshold)
        dest_folder = DEST_FOLDERS.get(label, DEST_FOLDERS["OTHER"])
        dest_path = out_dir / dest_folder / path.name

        if label == "IMAGE":
            print(f"{path.name:40s} -> {dest_folder:10s}  (IMAGE)")
        else:
            print(f"{path.name:40s} -> {dest_folder:10s}  ({label}, {score:.3f})")

        if not args.dry_run:
            safe_move(path, dest_path)


if __name__ == "__main__":
    main()
