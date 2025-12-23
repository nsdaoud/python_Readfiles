import json
import re
import uuid
from typing import List, Dict

import pypdfium2 as pdfium
from PIL import Image
import numpy as np
import easyocr

PDF_PATH = r"C:\Work\sysmatrics\AI_Read_files\Routed\Images\Input.pdf"
OCR_LANGS = ["ar", "en"]
MAX_CHARS_PER_CHUNK = 3000


def clean_text(text: str) -> str:
    text = text.replace("\u200f", "").replace("\u200e", "")  # bidi marks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def chunk_text(page_texts: List[Dict], max_chars: int) -> List[Dict]:
    chunks = []
    buf = ""
    page_start = None
    page_end = None

    for item in page_texts:
        p = item["page"]
        t = item["text"]
        if not t:
            continue

        if page_start is None:
            page_start = p
        page_end = p

        if buf and (len(buf) + 1 + len(t) > max_chars):
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "page_start": page_start,
                "page_end": page_end - 1,
                "text": buf,
                "char_count": len(buf),
            })
            buf = t
            page_start = p
            page_end = p
        else:
            buf = (buf + "\n" + t).strip() if buf else t

    if buf:
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "page_start": page_start,
            "page_end": page_end,
            "text": buf,
            "char_count": len(buf),
        })

    return chunks


def render_pdf_pages(pdf_path: str, scale: float = 2.5) -> List[Image.Image]:
    pdf = pdfium.PdfDocument(pdf_path)
    images = []
    for i in range(len(pdf)):
        page = pdf.get_page(i)
        pil_img = page.render(scale=scale).to_pil()
        images.append(pil_img)
        page.close()
    pdf.close()
    return images


def ocr_images_to_text(images: List[Image.Image]) -> List[Dict]:
    reader = easyocr.Reader(OCR_LANGS, gpu=False,quantize=True )
    out = []
    for idx, pil_img in enumerate(images, start=1):
        # EasyOCR expects: file path / bytes / numpy array
        img_np = np.array(pil_img.convert("RGB"))
        lines = reader.readtext(img_np, detail=0, paragraph=True)
        text = clean_text("\n".join(lines))
        out.append({"page": idx, "method": "ocr", "text": text})
    return out


def pdf_to_llm_json(pdf_path: str) -> Dict:
    images = render_pdf_pages(pdf_path, scale=2.0)
    page_texts = ocr_images_to_text(images)
    chunks = chunk_text(page_texts, MAX_CHARS_PER_CHUNK)

    return {
        "document_id": str(uuid.uuid4()),
        "source_file": pdf_path,
        "total_pages": len(page_texts),
        "pages": page_texts,   # traceability
        "chunks": chunks       # ingestion units
    }


if __name__ == "__main__":
    result = pdf_to_llm_json(PDF_PATH)
    print(json.dumps(result, ensure_ascii=False, indent=2))
