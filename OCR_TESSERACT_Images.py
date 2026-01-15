#!/usr/bin/env python3
"""
OCR with Tesseract + preprocessing, deskew (OSD), and extracting Arabic fields.

Fix applied:
- Set TESSDATA_PREFIX to the actual tessdata directory (user-local tessdata folder),
  not to its parent. Tesseract in many builds expects TESSDATA_PREFIX to point
  directly at the folder that contains the .traineddata files.

Behavior:
- Uses a per-user tessdata directory:
    Windows: %USERPROFILE%\.local_tessdata\tessdata
    Unix  : $HOME/.local_tessdata/tessdata
- Copies traineddata from common system locations when available or downloads
  missing traineddata from the official tessdata repo.
- Does NOT pass --tessdata-dir via pytesseract config (avoids quoting issues).
- Prints debug info about TESSDATA_PREFIX and presence of traineddata files.

Usage:
  python ocr_tesseract_images_fixed2.py input.jpg --lang ara --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
"""
from __future__ import annotations
import argparse
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

import cv2
from PIL import Image
import pytesseract

# Default Tesseract executable path (Windows). Override with --tesseract-cmd if needed.
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

TESSDATA_GITHUB_RAW = "https://github.com/tesseract-ocr/tessdata/raw/main"

# user-local tessdata parent and tessdata directory
USER_TESSDATA_PARENT = Path.home() / ".local_tessdata"
USER_TESSDATA_DIR = USER_TESSDATA_PARENT / "tessdata"  # THIS is the directory that will contain .traineddata


def set_tesseract_cmd(path: Optional[str]):
    if not path:
        return
    p = Path(path)
    if not p.exists():
        print(f"Warning: provided tesseract path does not exist: {path}", file=sys.stderr)
    pytesseract.pytesseract.tesseract_cmd = str(path)


def find_system_tessdata_candidates() -> List[Path]:
    candidates: List[Path] = []
    tdp = os.environ.get("TESSDATA_PREFIX")
    if tdp:
        p = Path(tdp)
        # if env points to tessdata directory already, keep it; otherwise append tessdata
        tess = p if (p / "").exists() and any(p.glob("*.traineddata")) else p / "tessdata"
        candidates.append(tess)
    try:
        exec_parent = Path(pytesseract.pytesseract.tesseract_cmd).parent
        cand = exec_parent / "tessdata"
        candidates.append(cand)
    except Exception:
        pass
    candidates.append(Path(r"C:\Program Files\Tesseract-OCR\tessdata"))
    unique: List[Path] = []
    for c in candidates:
        if c and c not in unique and c.exists() and c.is_dir():
            unique.append(c)
    return unique


def ensure_user_tessdata() -> Path:
    USER_TESSDATA_DIR.mkdir(parents=True, exist_ok=True)
    return USER_TESSDATA_DIR


def copy_from_system_if_available(langs: List[str]) -> List[str]:
    found: List[str] = []
    for lg in langs:
        local_file = USER_TESSDATA_DIR / f"{lg}.traineddata"
        if local_file.exists() and local_file.stat().st_size > 0:
            found.append(lg)
    remaining = [lg for lg in langs if lg not in found]
    candidates = find_system_tessdata_candidates()
    for cand in candidates:
        for lg in list(remaining):
            src = cand / f"{lg}.traineddata"
            if src.exists() and src.stat().st_size > 0:
                try:
                    shutil.copy2(src, USER_TESSDATA_DIR / src.name)
                    found.append(lg)
                    remaining.remove(lg)
                    print(f"Copied {src.name} from {cand} -> {USER_TESSDATA_DIR}")
                except Exception as e:
                    print(f"Warning: failed to copy {src} -> {e}", file=sys.stderr)
    return found


def download_traineddata(langs: List[str]) -> List[str]:
    downloaded: List[str] = []
    USER_TESSDATA_DIR.mkdir(parents=True, exist_ok=True)
    for lg in langs:
        if not lg:
            continue
        fname = f"{lg}.traineddata"
        dest = USER_TESSDATA_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            downloaded.append(lg)
            continue
        url = f"{TESSDATA_GITHUB_RAW}/{fname}"
        try:
            print(f"Downloading {fname} ...", end=" ", flush=True)
            with urllib.request.urlopen(url, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    print(f"failed (HTTP {status})")
                    continue
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(resp, f)
                tmp.replace(dest)
            if dest.exists() and dest.stat().st_size > 0:
                print("ok")
                downloaded.append(lg)
            else:
                print("failed (empty file)")
        except Exception as e:
            print(f"failed ({e})")
    return downloaded


def prepare_user_tessdata_for_langs(lang_str: str) -> None:
    """
    Ensure languages in lang_str exist in USER_TESSDATA_DIR.
    Copies from system tessdata when possible and downloads missing files.
    Sets TESSDATA_PREFIX to USER_TESSDATA_DIR (the tessdata directory itself).
    Exits with error if files cannot be obtained.
    """
    ensure_user_tessdata()
    langs = [l for l in re.split(r'\s*\+\s*', lang_str.strip()) if l]
    if not langs:
        return

    # If already present locally
    present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
    if set(present) == set(langs):
        # IMPORTANT: set TESSDATA_PREFIX to the tessdata dir itself
        os.environ["TESSDATA_PREFIX"] = str(USER_TESSDATA_DIR)
        return

    # Attempt to copy from system tessdata locations
    _ = copy_from_system_if_available(langs)
    present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
    missing = [lg for lg in langs if lg not in present]

    if missing:
        # Attempt download into user-local tessdata
        _ = download_traineddata(missing)
        present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
        missing = [lg for lg in langs if lg not in present]

    if missing:
        print("Error: could not obtain traineddata for the requested language(s):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}.traineddata", file=sys.stderr)
        print("", file=sys.stderr)
        print(f"Please place the missing files into: {USER_TESSDATA_DIR}", file=sys.stderr)
        print(f"Download URL example: {TESSDATA_GITHUB_RAW}/<lang>.traineddata", file=sys.stderr)
        sys.exit(1)

    # Success - SET TESSDATA_PREFIX TO THE ACTUAL tessdata DIRECTORY
    os.environ["TESSDATA_PREFIX"] = str(USER_TESSDATA_DIR)
    print(f"Using user-local tessdata at: {USER_TESSDATA_DIR} (TESSDATA_PREFIX={os.environ['TESSDATA_PREFIX']})")
    # Debug: list the traineddata files present
    available = [p.name for p in USER_TESSDATA_DIR.glob("*.traineddata")]
    print("Available traineddata files in user tessdata:", available)


# ---------- OCR helpers ----------
def load_image(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise_and_threshold(gray):
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    th = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 15, 9)
    return th


def deskew_image_for_tesseract(img):
    """
    Use Tesseract OSD to detect rotation and rotate image accordingly.
    Do NOT pass --tessdata-dir in config; rely on TESSDATA_PREFIX env var.
    """
    try:
        osd = pytesseract.image_to_osd(img)
        angle = 0
        for line in osd.splitlines():
            if line.startswith("Rotate:"):
                angle = int(line.split(":")[1].strip())
                break
    except Exception:
        angle = 0
    if angle == 0:
        return img
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def ocr_with_data(img, lang="ara", psm=3, oem=3, conf_threshold=0):
    """
    Run pytesseract.image_to_data and image_to_string without explicit --tessdata-dir.
    Rely on TESSDATA_PREFIX environment variable.
    """
    config = f'--psm {psm} --oem {oem}'.strip()
    data = pytesseract.image_to_data(img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    results = []
    texts = data.get('text', [])
    n = len(texts)
    for i in range(n):
        text = (texts[i] or "").strip()
        conf_raw = data.get('conf', [None] * n)[i]
        try:
            conf_val = float(conf_raw)
        except Exception:
            conf_val = -1.0
        if text and conf_val >= conf_threshold:
            x = data.get('left', [0] * n)[i]
            y = data.get('top', [0] * n)[i]
            w = data.get('width', [0] * n)[i]
            h = data.get('height', [0] * n)[i]
            results.append({
                'text': text,
                'conf': int(round(conf_val)),
                'box': (x, y, w, h),
                'block_num': data.get('block_num', [None] * n)[i],
                'par_num': data.get('par_num', [None] * n)[i],
                'line_num': data.get('line_num', [None] * n)[i],
                'word_num': data.get('word_num', [None] * n)[i],
            })
    full_text = pytesseract.image_to_string(img, lang=lang, config=config)
    return full_text, results, data


# Digit normalization (Arabic-Indic and extended Arabic-Indic)
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_ARABIC_INDIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_INDIC_DIGIT_MAP = str.maketrans(ARABIC_INDIC_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS, "0123456789" * 2)


def normalize_arabic_indic_digits(s: str) -> str:
    if not s:
        return s
    s = s.translate(ARABIC_INDIC_DIGIT_MAP)
    s = s.replace("،", ",")
    s = s.replace("ـ", "-")
    return s


def build_lines_from_data(data):
    texts = data.get('text', [])
    lefts = data.get('left', [])
    tops = data.get('top', [])
    widths = data.get('width', [])
    heights = data.get('height', [])
    blocks = data.get('block_num', [])
    pars = data.get('par_num', [])
    lines = data.get('line_num', [])
    n = len(texts)
    line_map = {}
    for i in range(n):
        txt = (texts[i] or "").strip()
        if not txt:
            continue
        key = (blocks[i] if i < len(blocks) else None,
               pars[i] if i < len(pars) else None,
               lines[i] if i < len(lines) else None)
        x = lefts[i] if i < len(lefts) else 0
        y = tops[i] if i < len(tops) else 0
        w = widths[i] if i < len(widths) else 0
        h = heights[i] if i < len(heights) else 0
        if key not in line_map:
            line_map[key] = {'words': [(x, txt)], 'bbox': [x, y, x + w, y + h]}
        else:
            item = line_map[key]
            item['words'].append((x, txt))
            bx1, by1, bx2, by2 = item['bbox']
            bx1 = min(bx1, x)
            by1 = min(by1, y)
            bx2 = max(bx2, x + w)
            by2 = max(by2, y + h)
            item['bbox'] = [bx1, by1, bx2, by2]
    lines_list = []
    for key, val in line_map.items():
        val['words'].sort(key=lambda x: x[0])
        line_text = " ".join(w for _, w in val['words'])
        bx1, by1, bx2, by2 = val['bbox']
        lines_list.append((key, line_text, (bx1, by1, bx2 - bx1, by2 - by1)))
    lines_list.sort(key=lambda item: item[2][1])
    return lines_list


def extract_field_by_label(lines, label_variants):
    for _, line_text, _ in lines:
        text = line_text.strip()
        for label in label_variants:
            if label in text:
                parts = re.split(r'[:\-–—\u0640]\s*', text, maxsplit=1)
                if len(parts) == 1:
                    candidate = text.replace(label, "").strip()
                else:
                    candidate = parts[1].strip() if label in parts[0] else parts[0].strip()
                if candidate:
                    return candidate
    return None


def find_dates_in_text(text):
    if not text:
        return []
    t = normalize_arabic_indic_digits(text)
    date_pattern = r'\b(?:\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4})\b'
    return re.findall(date_pattern, t)


def extract_fields_from_ocr(full_text, data_dict):
    lines = build_lines_from_data(data_dict)
    labels = {
        'name': ["الاسم", "اسم", "الاسم الأول", "الاسم الاول", "الاسم الشخصي"],
        'last_name': ["اللقب", "اسم العائلة", "الاسم الأخير", "الاسم الاخير"],
        'dob': ["تاريخ الميلاد", "تاريخ الولادة"],
        'father': ["اسم الأب", "اسم الاب", "اسم والد"],
        'mother': ["اسم الأم", "اسم الام", "اسم والدة"],
    }
    extracted = {'name': None, 'last_name': None, 'dob': None, 'father_name': None, 'mother_name': None}
    extracted['dob'] = extract_field_by_label(lines, labels['dob'])
    extracted['father_name'] = extract_field_by_label(lines, labels['father'])
    extracted['mother_name'] = extract_field_by_label(lines, labels['mother'])
    extracted['name'] = extract_field_by_label(lines, labels['name'])
    extracted['last_name'] = extract_field_by_label(lines, labels['last_name'])
    if not extracted['dob']:
        dates = find_dates_in_text(full_text)
        if dates:
            extracted['dob'] = dates[0]
    for k, v in extracted.items():
        if v:
            extracted[k] = normalize_arabic_indic_digits(v).strip()
    if not extracted['name'] or not extracted['last_name']:
        all_lines = [ln for _, ln, _ in lines if ln.strip()]
        for ln in all_lines:
            cleaned = re.sub(r'[\d\W_]+', ' ', ln)
            arabic_letters = re.findall(r'[\u0600-\u06FF]+', cleaned)
            tokens = cleaned.split()
            if len(tokens) >= 2 and arabic_letters:
                if not extracted['name']:
                    extracted['name'] = tokens[0]
                if not extracted['last_name']:
                    extracted['last_name'] = " ".join(tokens[1:])
                break
    return extracted


def draw_boxes(img, results, box_color=(0, 255, 0), thickness=2):
    out = img.copy()
    for r in results:
        x, y, w, h = r['box']
        cv2.rectangle(out, (x, y), (x + w, y + h), box_color, thickness)
    return out


def main():
    parser = argparse.ArgumentParser(description="OCR Arabic fields using user-local tessdata")
    parser.add_argument("image", type=Path, help="Path to input image")
    parser.add_argument("--lang", default="ara", help="Tesseract language(s), e.g. ara or ara+eng")
    parser.add_argument("--psm", type=int, default=3, help="Tesseract PSM mode")
    parser.add_argument("--oem", type=int, default=3, help="Tesseract OEM mode")
    parser.add_argument("--conf", type=int, default=0, help="Minimum confidence to keep word (0-100)")
    parser.add_argument("--tesseract-cmd", type=str, default=None, help="Path to tesseract executable")
    parser.add_argument("--draw-boxes", type=Path, default=None, help="Save image with word boxes drawn")
    parser.add_argument("--save-text", type=Path, default=None, help="Save full OCR text to file")
    args = parser.parse_args()

    if args.tesseract_cmd:
        set_tesseract_cmd(args.tesseract_cmd)

    # Prepare user-local tessdata and ensure requested languages available
    prepare_user_tessdata_for_langs(args.lang)

    # Debug: print TESSDATA_PREFIX and check that traineddata file exists
    print("DEBUG: TESSDATA_PREFIX =", os.environ.get("TESSDATA_PREFIX"))
    for lg in re.split(r'\s*\+\s*', args.lang):
        if not lg:
            continue
        p = Path(os.environ.get("TESSDATA_PREFIX", "")) / f"{lg}.traineddata"
        print(f"DEBUG: traineddata path for '{lg}': {p} exists={p.exists()} size={(p.stat().st_size if p.exists() else 0)}")

    img = load_image(args.image)
    deskewed = deskew_image_for_tesseract(img)
    gray = to_grayscale(deskewed)
    pre = denoise_and_threshold(gray)
    pil_img = Image.fromarray(pre)

    full_text, words, data_dict = ocr_with_data(pil_img, lang=args.lang, psm=args.psm, oem=args.oem,
                                               conf_threshold=args.conf)

    print("----- Full OCR text -----")
    print(full_text)
    print("----- Words with boxes and confidences -----")
    for w in words:
        print(f"{w['conf']:3d} | {w['text']} | box={w['box']}")

    fields = extract_fields_from_ocr(full_text, data_dict)
    print("\n----- Extracted Fields -----")
    print(f"Name (الاسم): {fields.get('name') or ''}")
    print(f"Last Name (اللقب/اسم العائلة): {fields.get('last_name') or ''}")
    print(f"Date of Birth (تاريخ الميلاد): {fields.get('dob') or ''}")
    print(f"Father's Name (اسم الأب): {fields.get('father_name') or ''}")
    print(f"Mother's Name (اسم الأم): {fields.get('mother_name') or ''}")

    if args.save_text:
        args.save_text.write_text(full_text, encoding="utf-8")
        print(f"Saved OCR text to {args.save_text}")

    if args.draw_boxes:
        out_img = draw_boxes(deskewed, words)
        cv2.imwrite(str(args.draw_boxes), out_img)
        print(f"Saved visualization with boxes to {args.draw_boxes}")


if __name__ == "__main__":
    main()