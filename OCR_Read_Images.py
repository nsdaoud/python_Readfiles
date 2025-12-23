import json
from PIL import Image, ImageEnhance, ImageOps
import pytesseract

import os
import pytesseract
import subprocess

TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# 1. Confirm file exists
assert os.path.exists(TESSERACT_EXE), "tesseract.exe not found"

# 2. Bind explicitly
pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

# 3. Low-level execution test (THIS IS CRITICAL)
subprocess.run([TESSERACT_EXE, "--version"], check=True)

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
IMAGE_PATH = "C:\Work\sysmatrics\AI_Read_files\Routed\Images\p17.png"   # path to the image
OCR_CONFIG = "--psm 3"             # automatic page segmentation

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------
img = Image.open(IMAGE_PATH)

# upscale for better OCR
scale = 3
img = img.resize((img.width * scale, img.height * scale), Image.Resampling.LANCZOS)

# grayscale + contrast
img = ImageOps.grayscale(img)
img = ImageEnhance.Contrast(img).enhance(2.0)

# --------------------------------------------------
# OCR EXTRACTION
# --------------------------------------------------
raw_text = pytesseract.image_to_string(img, config=OCR_CONFIG)

# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------
lines = [line.strip() for line in raw_text.split("\n") if line.strip()]

# known biological entities to detect
entities = {
    "pathways": [],
    "hormones": [],
    "enzymes": [],
    "notes": []
}

PATHWAY_KEYWORDS = ["Mineral", "Glucocorticoid", "Androgen"]
HORMONES = [
    "Pregnenolone",
    "Progesterone",
    "17-OH Progesterone",
    "Dehydroepiandrosterone",
    "DHEA",
    "Androstenedione",
    "Corticosterone",
    "Cortisol",
    "Aldosterone"
]

# --------------------------------------------------
# PARSING LOGIC
# --------------------------------------------------
for line in lines:
    # pathways
    if "Pathway" in line:
        entities["pathways"].append(line)

    # hormones
    for hormone in HORMONES:
        if hormone.lower() in line.lower():
            entities["hormones"].append(hormone)

    # enzymes
    if "Hydroxylase" in line:
        entities["enzymes"].append(line)

    # notes / annotations
    if "stress" in line.lower() or "preferential" in line.lower():
        entities["notes"].append(line)

# remove duplicates
for k in entities:
    entities[k] = sorted(set(entities[k]))

# --------------------------------------------------
# FINAL JSON OUTPUT
# --------------------------------------------------
output = {
    "figure_title": "Adrenal Steroid Synthesis Pathway",
    "extracted_text_lines": lines,
    "structured_data": entities
}

print(json.dumps(output, indent=2))
