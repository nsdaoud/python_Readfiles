import argparse
import os
import shutil
from pathlib import Path

from transformers import pipeline
from pypdf import PdfReader
from docx import Document

LABELS = ["Invoice", "CV", "PO"]  # Purchase Order
DEST_FOLDERS = {
    "Invoice": "Finance",
    "CV": "HR",
    "PO": "PO",
    "OTHER": "Unsorted",
}

# Prompt template used internally by the NLI zero-shot pipeline
HYPOTHESIS_TEMPLATE = "This document is about {}."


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


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_pdf(path)
    if ext == ".docx":
        return extract_text_docx(path)
    if ext in (".txt", ".md", ".log"):
        return extract_text_txt(path)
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


def route_file(path: Path, out_root: Path, classifier, threshold: float) -> tuple[str, float]:
    text = extract_text(path)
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


def main():
    ap = argparse.ArgumentParser(description="Route documents to folders using zero-shot classification.")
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

        label, score = route_file(path, out_dir, classifier, args.threshold)
        dest_folder = DEST_FOLDERS.get(label, DEST_FOLDERS["OTHER"])
        dest_path = out_dir / dest_folder / path.name

        print(f"{path.name:40s} -> {dest_folder:10s}  ({label}, {score:.3f})")

        if not args.dry_run:
            # Avoid overwrite
            if dest_path.exists():
                stem, suf = path.stem, path.suffix
                i = 1
                while True:
                    candidate = out_dir / dest_folder / f"{stem}_{i}{suf}"
                    if not candidate.exists():
                        dest_path = candidate
                        break
                    i += 1
            shutil.move(str(path), str(dest_path))


if __name__ == "__main__":
    main()
