#!/usr/bin/env python3
"""
ID / Passport scanner with a fixed "cadre" (overlay rectangle) to align the document
in the webcam preview. When the user presses SPACE the image inside the cadre is
captured, cropped and processed with Tesseract OCR (Arabic supported). Results are
saved (JSON/CSV) and an optional visualization with boxes can be written.

Usage:
  # Capture from webcam using ID-sized cadre
  python id_passport_cadre_scanner.py --capture --mode id --lang ara --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"

  # Process an existing image file, crop by the same cadre (centered)
  python id_passport_cadre_scanner.py --image ./scan.jpg --mode passport --lang ara

Options of interest:
  --mode {id,passport}   Select cadre geometry (ID card or passport page)
  --save-crop            Save the cropped document image to output folder
  --draw-boxes           Save visualization with detection boxes
  --out-dir              Output folder (default ./ocr_outputs)
Notes:
 - This script uses a per-user tessdata folder and will attempt to copy or download
   required traineddata files (e.g. ara.traineddata) into %USERPROFILE%/.local_tessdata/tessdata
 - Make sure pytesseract and tesseract binary are installed and compatible with your env.
"""

from __future__ import annotations
import argparse
import json
import csv
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional

import cv2
from PIL import Image
import pytesseract

# Default Tesseract executable path (Windows). Can be overridden via --tesseract-cmd
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA_GITHUB_RAW = "https://github.com/tesseract-ocr/tessdata/raw/main"

# User-local tessdata
USER_TESSDATA_PARENT = Path.home() / ".local_tessdata"
USER_TESSDATA_DIR = USER_TESSDATA_PARENT / "tessdata"


# ---------------- tessdata helpers (copy/download into user tessdata) ----------------
def set_tesseract_cmd(path: Optional[str]):
    if not path:
        return
    p = Path(path)
    if not p.exists():
        print(f"Warning: provided tesseract path does not exist: {path}", file=sys.stderr)
    pytesseract.pytesseract.tesseract_cmd = str(path)


def ensure_user_tessdata_dir() -> Path:
    USER_TESSDATA_DIR.mkdir(parents=True, exist_ok=True)
    return USER_TESSDATA_DIR


def find_system_tessdata_dirs() -> List[Path]:
    candidates = []
    tdp = os.environ.get("TESSDATA_PREFIX")
    if tdp:
        p = Path(tdp)
        if (p / "tessdata").exists():
            candidates.append(p / "tessdata")
        else:
            candidates.append(p)
    try:
        exec_parent = Path(pytesseract.pytesseract.tesseract_cmd).parent
        candidates.append(exec_parent / "tessdata")
    except Exception:
        pass
    candidates.append(Path(r"C:\Program Files\Tesseract-OCR\tessdata"))
    unique = []
    for c in candidates:
        if c and c not in unique and c.exists() and c.is_dir():
            unique.append(c)
    return unique


def copy_traineddata_from_system(langs: List[str]) -> List[str]:
    found = []
    ensure_user_tessdata_dir()
    # mark what is already local
    for lg in langs:
        if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists():
            found.append(lg)
    remaining = [lg for lg in langs if lg not in found]
    for sys_dir in find_system_tessdata_dirs():
        for lg in list(remaining):
            src = sys_dir / f"{lg}.traineddata"
            if src.exists() and src.stat().st_size > 0:
                try:
                    shutil.copy2(src, USER_TESSDATA_DIR / src.name)
                    found.append(lg)
                    remaining.remove(lg)
                    print(f"Copied {src.name} from {sys_dir} -> {USER_TESSDATA_DIR}")
                except Exception as e:
                    print(f"Warning: failed to copy {src} -> {e}", file=sys.stderr)
    return found


def download_traineddata(langs: List[str]) -> List[str]:
    downloaded = []
    ensure_user_tessdata_dir()
    for lg in langs:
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


def prepare_user_tessdata_for_langs(lang_str: str):
    """
    Ensure requested languages exist in USER_TESSDATA_DIR. Set TESSDATA_PREFIX to the tessdata dir itself.
    """
    ensure_user_tessdata_dir()
    langs = [l for l in re.split(r'\s*\+\s*', lang_str.strip()) if l]
    if not langs:
        return
    present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
    if set(present) == set(langs):
        os.environ["TESSDATA_PREFIX"] = str(USER_TESSDATA_DIR)
        return
    _ = copy_traineddata_from_system(langs)
    present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
    missing = [lg for lg in langs if lg not in present]
    if missing:
        _ = download_traineddata(missing)
        present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
        missing = [lg for lg in langs if lg not in present]
    if missing:
        raise RuntimeError(f"Missing traineddata for languages: {missing}. Put the files in {USER_TESSDATA_DIR}")
    os.environ["TESSDATA_PREFIX"] = str(USER_TESSDATA_DIR)
    print(f"TESSDATA_PREFIX set to {os.environ['TESSDATA_PREFIX']}")


# ---------------- OCR / preprocessing / extraction helpers (kept small) ----------------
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


def ocr_with_data(img, lang="ara", psm=6, oem=3, conf_threshold=0):
    # rely on TESSDATA_PREFIX env var, don't pass --tessdata-dir
    config = f'--psm {psm} --oem {oem}'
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
                'box': (x, y, w, h)
            })
    full_text = pytesseract.image_to_string(img, lang=lang, config=config)
    return full_text, results, data


# reuse the extraction methods from earlier scripts (labels, normalization, line building)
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


# ---------------- cadre overlay and capture ----------------
def get_cadre_rect(frame_w: int, frame_h: int, mode: str) -> Tuple[int, int, int, int]:
    """
    Return (x1, y1, x2, y2) of centered rectangle for mode.
    mode: 'id' or 'passport' - choose aspect ratios and relative sizes.
    """
    # Aspect ratios (width / height)
    ASPECT_ID = 85.6 / 54.0      # standard ID-1 card (≈1.585)
    ASPECT_PASSPORT = 125.0 / 88.0  # approximate passport page area ratio (≈1.420)
    if mode == "passport":
        ar = ASPECT_PASSPORT
        box_width = int(frame_w * 0.9)
    else:
        ar = ASPECT_ID
        box_width = int(frame_w * 0.8)
    box_height = int(box_width / ar)
    if box_height > frame_h * 0.95:
        box_height = int(frame_h * 0.95)
        box_width = int(box_height * ar)
    x1 = (frame_w - box_width) // 2
    y1 = (frame_h - box_height) // 2
    x2 = x1 + box_width
    y2 = y1 + box_height
    return x1, y1, x2, y2


def capture_with_cadre(mode: str) -> Path:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")
    print("Webcam opened. Align document inside the green rectangle.")
    print("Press SPACE to capture, ESC to exit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = get_cadre_rect(w, h, mode)
        overlay = frame.copy()
        # draw semi-transparent mask outside rectangle
        mask = overlay.copy()
        mask[:] = (0, 0, 0)
        alpha = 0.5
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # darken outside area
        cv2.rectangle(mask, (x1, y1), (x2, y2), (255, 255, 255), -1)
        inv_mask = cv2.bitwise_not(mask)
        dark = cv2.addWeighted(frame, 1.0, inv_mask, -0.3, 0)
        # combine: show dark for outside and original for inside
        frame_display = frame.copy()
        frame_display = cv2.addWeighted(dark, alpha, frame_display, 1 - alpha, 0)
        # draw the green rectangle again on top
        cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame_display, "Align document in rectangle. SPACE=Capture ESC=Exit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.imshow("Cadre Capture", frame_display)
        k = cv2.waitKey(1)
        if k == 27:  # ESC
            cap.release()
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Capture cancelled by user.")
        elif k == 32:  # SPACE
            # crop and save
            crop = frame[y1:y2, x1:x2].copy()
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = Path.cwd() / f"capture_{mode}_{ts}.jpg"
            cv2.imwrite(str(out_path), crop)
            print("Saved crop to", out_path)
            cap.release()
            cv2.destroyAllWindows()
            return out_path
    cap.release()
    cv2.destroyAllWindows()
    raise RuntimeError("Failed to capture from webcam.")


# ---------------- result saving ----------------
def save_results(out_dir: Path, image_path: Path, full_text: str, words: List[dict], fields: dict, draw_img: Optional):
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = out_dir / f"ocr_{timestamp}"
    # JSON
    json_data = {
        "timestamp": timestamp,
        "image": str(image_path),
        "fields": fields,
        "full_text": full_text,
        "words": words,
    }
    json_file = base.with_suffix(".json")
    json_file.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved JSON ->", json_file)
    # CSV append
    csv_file = out_dir / "ocr_results.csv"
    header = ["timestamp", "image", "name", "last_name", "dob", "father_name", "mother_name", "full_text"]
    row = [timestamp, str(image_path), fields.get("name") or "", fields.get("last_name") or "",
           fields.get("dob") or "", fields.get("father_name") or "", fields.get("mother_name") or "",
           (full_text or "").replace("\n", "\\n")]
    write_header = not csv_file.exists()
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)
    print("Appended CSV ->", csv_file)
    if draw_img is not None:
        img_file = base.with_suffix(".boxes.jpg")
        cv2.imwrite(str(img_file), draw_img)
        print("Saved visualization ->", img_file)


# ---------------- image processing flow ----------------
def process_image_file(image_path: Path, mode: str, lang: str, psm: int, oem: int,
                       conf: int, out_dir: Path, save_crop: bool, draw_boxes_flag: bool):
    # Ensure tessdata present
    prepare_user_tessdata_for_langs(lang)

    # If the input is a full image with extra background and user wants same centered cadre crop:
    img = load_image(image_path)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = get_cadre_rect(w, h, mode)
    crop = img[y1:y2, x1:x2].copy()
    if save_crop:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        crop_path = out_dir / f"crop_{mode}_{ts}.jpg"
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(crop_path), crop)
        print("Saved crop ->", crop_path)
    # preprocess & OCR
    deskewed = deskew_image_for_tesseract(crop)
    gray = to_grayscale(deskewed)
    pre = denoise_and_threshold(gray)
    pil_img = Image.fromarray(pre)
    full_text, words, data = ocr_with_data(pil_img, lang=lang, psm=psm, oem=oem, conf_threshold=conf)
    fields = extract_fields_from_ocr(full_text, data)
    draw_img = None
    if draw_boxes_flag and words:
        draw_img = draw_boxes(deskewed, words)
    save_results(out_dir, image_path, full_text, words, fields, draw_img)
    return fields, full_text, words


# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser(description="ID/Passport scanner with fixed cadre overlay")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", action="store_true", help="Capture from webcam using cadre")
    group.add_argument("--image", type=Path, help="Process an existing image file (will center-crop by the same cadre)")
    parser.add_argument("--mode", choices=("id", "passport"), default="id", help="Cadre geometry mode")
    parser.add_argument("--lang", default="ara", help="Tesseract language(s) e.g. ara or ara+eng")
    parser.add_argument("--psm", type=int, default=6, help="Tesseract PSM mode (6 works well for single blocks)")
    parser.add_argument("--oem", type=int, default=3, help="Tesseract OEM mode")
    parser.add_argument("--conf", type=int, default=0, help="Minimum confidence to keep a word")
    parser.add_argument("--tesseract-cmd", type=str, default=None, help="Path to tesseract executable")
    parser.add_argument("--out-dir", type=Path, default=Path.cwd() / "ocr_outputs", help="Output directory")
    parser.add_argument("--save-crop", action="store_true", help="Save the cropped document image")
    parser.add_argument("--draw-boxes", action="store_true", help="Save visualization with word boxes")
    args = parser.parse_args()

    if args.tesseract_cmd:
        set_tesseract_cmd(args.tesseract_cmd)

    try:
        if args.capture:
            crop_file = capture_with_cadre(args.mode)
            image_path = crop_file
        else:
            image_path = args.image
            if not image_path.exists():
                print("Image file not found:", image_path, file=sys.stderr)
                return

        print("Processing:", image_path)
        fields, full_text, words = process_image_file(image_path, mode=args.mode, lang=args.lang,
                                                       psm=args.psm, oem=args.oem, conf=args.conf,
                                                       out_dir=args.out_dir, save_crop=args.save_crop, draw_boxes_flag=args.draw_boxes)
        print("\nExtracted fields:")
        for k, v in fields.items():
            print(f"  {k}: {v}")
    except KeyboardInterrupt:
        print("Cancelled by user.")
    except Exception as e:
        print("Error:", e, file=sys.stderr)
        raise


if __name__ == "__main__":
    main()