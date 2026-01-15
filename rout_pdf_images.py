import argparse
import shutil
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from transformers import pipeline
from pypdf import PdfReader
from docx import Document
from paddleocr import PaddleOCR

# Tesseract OCR (for scanned PDFs)
import pytesseract

# PDF page rendering for OCR fallback
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


# ---- TESSERACT PATH (Windows) ----
# If you have Tesseract installed here, this removes any dependency on PATH.
TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if Path(TESSERACT_EXE).exists():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
else:
    print(f"[WARN] Tesseract EXE not found at: {TESSERACT_EXE}")


LABELS = ["Invoice", "CV", "PO"]  # Purchase Order

# Rule-based labels (not used by the classifier)
RULE_LABEL_GVR_REP = "GVR_REP"  # Conservatoire + République
RULE_LABEL_GVR_CV = "GVR_CV"    # Conservatoire + CV

# IMPORTANT: keys must match classifier labels: "Invoice", "CV", "PO"
DEST_FOLDERS = {
    "Invoice": "Finance",
    "CV": "HR",
    "PO": "PO",
    "IMAGE": "Images",
    "OTHER": "Unsorted",

    # absolute destinations
    RULE_LABEL_GVR_REP: r"C:\Work\sysmatrics\AI_Read_files\A00-UOB Governance & Management\A10-UOB Governance\A10-00-01-GVR",
    RULE_LABEL_GVR_CV:  r"C:\Work\sysmatrics\AI_Read_files\A00-UOB Governance & Management\A10-UOB Governance\A10-00-02-GVR",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
HYPOTHESIS_TEMPLATE = "This document is about {}."

# PaddleOCR for images
OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="en")


def extract_text_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs).strip()


def extract_text_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def extract_text_image_paddle(path: Path) -> str:
    img = np.array(Image.open(path).convert("RGB"))
    result = OCR_ENGINE.ocr(img)

    if not result or not result[0]:
        return ""

    lines = []
    for line in result[0]:
        lines.append(line[1][0])
    return "\n".join(lines).strip()


def _prep_for_ocr(img: Image.Image) -> Image.Image:
    """
    Preprocess scanned pages for better OCR:
    - grayscale
    - autocontrast
    - binarize (threshold)
    """
    g = img.convert("L")
    g = ImageOps.autocontrast(g)
    g = g.point(lambda x: 0 if x < 160 else 255, mode="1")
    return g


def ocr_pdf_with_tesseract(path: Path, dpi: int = 400, lang: str = "fra+eng") -> str:
    """
    Render each PDF page to an image and OCR it with Tesseract.
    Requires PyMuPDF (pymupdf) for rendering.
    """
    if fitz is None:
        raise RuntimeError(
            "PyMuPDF is required for OCR fallback on scanned PDFs. "
            "Install it with: pip install pymupdf"
        )

    doc = fitz.open(str(path))
    texts = []

    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    # LSTM engine, assume a single column-ish layout
    config = "--oem 3 --psm 4"

    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

        img = _prep_for_ocr(img)

        page_text = pytesseract.image_to_string(img, lang=lang, config=config)
        if page_text and page_text.strip():
            texts.append(page_text.strip())

    return "\n".join(texts).strip()


def extract_text_pdf(path: Path, ocr_dpi: int = 400, ocr_lang: str = "fra+eng") -> str:
    """
    Try normal PDF text extraction first. If it's empty/too short, fallback to Tesseract OCR.
    """
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    text = "\n".join(parts).strip()

    print("Heuristic:", len(text))

    # If extracted text is too short, treat as scanned and OCR it.
    if len(text) < 30:
        try:
            text = ocr_pdf_with_tesseract(path, dpi=ocr_dpi, lang=ocr_lang)
            print("Tesseract OCR used.")
        except Exception as e:
            print(f"[WARN] Tesseract OCR fallback failed for {path.name}: {e}")

    return text.strip()


def extract_text(path: Path, ocr_dpi: int = 400, ocr_lang: str = "fra+eng") -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_pdf(path, ocr_dpi=ocr_dpi, ocr_lang=ocr_lang)
    if ext == ".docx":
        return extract_text_docx(path)
    if ext in (".txt", ".md", ".log"):
        return extract_text_txt(path)
    if ext in IMAGE_EXTENSIONS:
        return extract_text_image_paddle(path)
    return ""


def shorten_for_model(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n...\n" + tail


def is_real_image_not_document(ocr_text: str, min_chars: int = 40, min_wordlike: int = 6) -> bool:
    t = (ocr_text or "").strip()
    if len(t) < min_chars:
        return True
    tokens = re.findall(r"[A-Za-z0-9]{2,}", t)
    return len(tokens) < min_wordlike


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def rule_based_label(text: str) -> str | None:
    t = normalize_for_match(text)

    has_conservatoire = "conservatoire" in t
    # simple accent tolerant check
    has_republique = ("république" in t) or ("republique" in t)
    has_cv = re.search(r"\bcv\b", t) is not None

    if has_conservatoire and has_republique:
        return RULE_LABEL_GVR_REP
    if has_conservatoire and has_cv:
        return RULE_LABEL_GVR_CV
    return None


def format_extracted_text(text: str, max_chars: int) -> str:
    t = (text or "").strip()
    if not t:
        return "[NO TEXT EXTRACTED]"
    if len(t) <= max_chars:
        return t
    return t[:max_chars] + "\n... [TRUNCATED] ..."


def route_file(
    path: Path,
    classifier,
    threshold: float,
    ocr_dpi: int,
    ocr_lang: str,
    return_text: bool = False,
):
    ext = path.suffix.lower()
    text = extract_text(path, ocr_dpi=ocr_dpi, ocr_lang=ocr_lang)

    special = rule_based_label(text)
    if special:
        return (special, 1.0, text) if return_text else (special, 1.0)

    # If image and OCR doesn't look like a document => Images folder
    if ext in IMAGE_EXTENSIONS and is_real_image_not_document(text):
        return ("IMAGE", 1.0, text) if return_text else ("IMAGE", 1.0)

    if not text:
        return ("OTHER", 0.0, text) if return_text else ("OTHER", 0.0)

    text_for_model = shorten_for_model(text)

    result = classifier(
        text_for_model,
        candidate_labels=LABELS,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        multi_label=False,
    )

    top_label = result["labels"][0]
    top_score = float(result["scores"][0])

    if top_score < threshold:
        return ("OTHER", top_score, text) if return_text else ("OTHER", top_score)

    return (top_label, top_score, text) if return_text else (top_label, top_score)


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


def resolve_destination(out_dir: Path, dest_value: str, filename: str) -> Path:
    p = Path(dest_value)
    if p.is_absolute():
        return p / filename
    return out_dir / dest_value / filename


def main():
    ap = argparse.ArgumentParser(
        description="Route documents to folders using zero-shot + PaddleOCR (images) and Tesseract OCR fallback for scanned PDFs."
    )
    ap.add_argument("--in", dest="in_dir", required=True, help="Input folder containing incoming files")
    ap.add_argument("--out", dest="out_dir", required=True, help="Output root folder for routed files (used for relative destinations)")
    ap.add_argument("--threshold", type=float, default=0.55, help="Min confidence to accept a label")
    ap.add_argument("--device", type=int, default=-1, help="GPU device id (0,1,...) or -1 for CPU")
    ap.add_argument("--dry-run", action="store_true", help="Print actions without moving files")

    # OCR settings for scanned PDFs
    ap.add_argument("--ocr-dpi", type=int, default=400, help="DPI used when rendering scanned PDFs for OCR")
    ap.add_argument("--ocr-lang", type=str, default="fra+eng", help="Tesseract language(s), e.g. fra+eng or fra+eng+ara")

    # Optional override: if you want to pass a different tesseract.exe
    ap.add_argument("--tesseract-cmd", type=str, default=None, help="Full path to tesseract.exe (overrides TESSERACT_EXE)")

    # Show extracted text
    ap.add_argument("--show-text", action="store_true", help="Print extracted text for each file")
    ap.add_argument("--text-chars", type=int, default=1200, help="Max chars of extracted text to show")
    ap.add_argument("--text-to", type=str, default=None, help="Optional path to write extracted text log")

    args = ap.parse_args()

    # If user passes an override, use it
    if args.tesseract_cmd:
        if Path(args.tesseract_cmd).exists():
            pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
        else:
            print(f"[WARN] --tesseract-cmd not found: {args.tesseract_cmd}")

    # Sanity check early (makes failures obvious)
    try:
        v = pytesseract.get_tesseract_version()
        print(f"[OK] Tesseract detected: {v}")
        print(f"[OK] Using: {pytesseract.pytesseract.tesseract_cmd}")
    except Exception as e:
        print(f"[ERROR] Tesseract not usable: {e}")
        print(f"[HINT] Expected at: {pytesseract.pytesseract.tesseract_cmd}")

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classifier = pipeline(
        "zero-shot-classification",
        model="joeddav/xlm-roberta-large-xnli",
        device=args.device,
    )

    # Ensure destination folders exist
    for _, folder in DEST_FOLDERS.items():
        p = Path(folder)
        if not p.is_absolute():
            (out_dir / folder).mkdir(parents=True, exist_ok=True)
        else:
            p.mkdir(parents=True, exist_ok=True)

    log_fp = None
    if args.text_to:
        log_fp = open(args.text_to, "a", encoding="utf-8")

    try:
        for path in in_dir.iterdir():
            if not path.is_file():
                continue

            if args.show_text or log_fp:
                label, score, text = route_file(
                    path,
                    classifier,
                    args.threshold,
                    ocr_dpi=args.ocr_dpi,
                    ocr_lang=args.ocr_lang,
                    return_text=True,
                )
            else:
                label, score = route_file(
                    path,
                    classifier,
                    args.threshold,
                    ocr_dpi=args.ocr_dpi,
                    ocr_lang=args.ocr_lang,
                    return_text=False,
                )
                text = None

            dest_value = DEST_FOLDERS.get(label, DEST_FOLDERS["OTHER"])
            dest_path = resolve_destination(out_dir, dest_value, path.name)

            if label == "IMAGE":
                print(f"{path.name:40s} -> {dest_path.parent}  (IMAGE)")
            else:
                print(f"{path.name:40s} -> {dest_path.parent}  ({label}, {score:.3f})")

            # Print / log extracted text
            if args.show_text or log_fp:
                shown = format_extracted_text(text, args.text_chars)

                if args.show_text:
                    print("----- EXTRACTED TEXT START -----")
                    print(shown)
                    print("------ EXTRACTED TEXT END ------\n")

                if log_fp:
                    log_fp.write(f"\n==== {path.name} ====\n")
                    log_fp.write(shown)
                    log_fp.write("\n")

            if not args.dry_run:
                safe_move(path, dest_path)
    finally:
        if log_fp:
            log_fp.close()


if __name__ == "__main__":
    main()
