import os
import json
import  PyMuPDF
import pytesseract
from pdf2image import convert_from_path

# --------------------------------------------------
# CONFIG (CHANGE THESE)
# --------------------------------------------------
PDF_PATH = "C:\Work\sysmatrics\AI_Read_files\Routed\Images\iCPP-1951-09-20-CPP.pdf"

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\poppler\Library\bin"   # Windows only

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# --------------------------------------------------
# PDF → JSON EXTRACTION
# --------------------------------------------------
def pdf_to_json(pdf_path):
    doc = fitz.open(pdf_path)
    pages_json = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()

        # ---------- CASE 1: Digital PDF ----------
        if text:
            pages_json.append({
                "page": page_num + 1,
                "method": "native_text",
                "content": text
            })

        # ---------- CASE 2: Scanned PDF (OCR) ----------
        else:
            images = convert_from_path(
                pdf_path,
                dpi=300,
                first_page=page_num + 1,
                last_page=page_num + 1,
                poppler_path=POPPLER_PATH
            )

            ocr_text = pytesseract.image_to_string(
                images[0],
                config="--oem 3 --psm 6"
            )

            pages_json.append({
                "page": page_num + 1,
                "method": "ocr",
                "content": ocr_text.strip()
            })

    return {
        "file_name": os.path.basename(pdf_path),
        "total_pages": len(doc),
        "pages": pages_json
    }

# --------------------------------------------------
# RUN & OUTPUT
# --------------------------------------------------
result = pdf_to_json(PDF_PATH)

print(json.dumps(result, indent=2))
