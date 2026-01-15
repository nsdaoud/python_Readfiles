#!/usr/bin/env python3
"""
OCR with Tesseract + preprocessing, deskew (OSD), improved Arabic-field extraction,
OCR-correction heuristics, transliteration, tolerant date-cleaning fallback, and
mother name splitting into given name + family.

Usage:
  python ocr_tesseract_images_fixed7.py input.jpg --lang ara --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
"""
from __future__ import annotations
import argparse
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
from PIL import Image
import pytesseract
import difflib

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
        # If env points directly at tessdata, keep it; otherwise append tessdata
        if any((p / f).exists() for f in ("eng.traineddata", "ara.traineddata")):
            candidates.append(p)
        else:
            candidates.append(p / "tessdata")
    try:
        exec_parent = Path(pytesseract.pytesseract.tesseract_cmd).parent
        candidates.append(exec_parent / "tessdata")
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

    present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
    if set(present) == set(langs):
        os.environ["TESSDATA_PREFIX"] = str(USER_TESSDATA_DIR)
        return

    _ = copy_from_system_if_available(langs)
    present = [lg for lg in langs if (USER_TESSDATA_DIR / f"{lg}.traineddata").exists()]
    missing = [lg for lg in langs if lg not in present]

    if missing:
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

    os.environ["TESSDATA_PREFIX"] = str(USER_TESSDATA_DIR)
    print(f"Using user-local tessdata at: {USER_TESSDATA_DIR} (TESSDATA_PREFIX={os.environ['TESSDATA_PREFIX']})")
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
    s = re.sub(r'\s+', ' ', s).strip()
    return s


# Normalization helpers used for label matching and corrections
DIACRITICS_RE = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]')
DIR_MARKS_RE = re.compile(r'[\u200e\u200f]')
TATWEEL_RE = re.compile(r'\u0640')
PUNCT_RE = re.compile(r'[:\-\–—\.\,؛؟!\(\)\[\]"\'\/\\]+')
WHITESPACE_RE = re.compile(r'\s+')


def normalize_for_label(s: str) -> str:
    """Remove diacritics, punctuation, tatweel, direction marks; collapse whitespace."""
    if not s:
        return ""
    s = DIR_MARKS_RE.sub('', s)
    s = DIACRITICS_RE.sub('', s)
    s = TATWEEL_RE.sub(' ', s)
    s = PUNCT_RE.sub(' ', s)
    s = WHITESPACE_RE.sub(' ', s)
    return s.strip()


# Small map of common OCR confusions / custom name fixes.
OCR_CORRECTIONS = {
    "ناحي": "ناجي",
    "وشهرةًا": "وشهرة",
    "وشهرهً": "وشهرة",
}


def apply_ocr_corrections(s: Optional[str]) -> Optional[str]:
    if not s:
        return s
    s_norm = normalize_for_label(s)
    if s_norm in OCR_CORRECTIONS:
        return OCR_CORRECTIONS[s_norm]
    keys = list(OCR_CORRECTIONS.keys())
    if keys:
        close = difflib.get_close_matches(s_norm, keys, n=1, cutoff=0.75)
        if close:
            return OCR_CORRECTIONS[close[0]]
    return s


# Simple Arabic->Latin transliteration (approximate)
_AR_TO_LAT = {
    "ا": "a", "أ": "a", "إ": "i", "آ": "a", "ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "h",
    "خ": "kh", "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "s", "ض": "d",
    "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m",
    "ن": "n", "ه": "h", "و": "w", "ي": "y", "ى": "a", "ئ": "y", "ء": "'", "ة": "a", "ّ": "",
}


def transliterate_arabic_to_latin(s: Optional[str]) -> Optional[str]:
    if not s:
        return s
    s_clean = DIR_MARKS_RE.sub('', DIACRITICS_RE.sub('', s)).strip()
    out = []
    for ch in s_clean:
        out.append(_AR_TO_LAT.get(ch, ch))
    res = "".join(out)
    res = re.sub(r"[']{2,}", "'", res)
    res = re.sub(r'\s+', ' ', res).strip()
    if res:
        return res[0].upper() + res[1:]
    return res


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


# ------------------ Tolerant date cleaning ------------------
def clean_and_find_date(text: str) -> Optional[str]:
    """
    Tolerant cleaning and date extraction:
    - Normalize Arabic-Indic digits to ASCII digits.
    - Remove short letter sequences that lie between digits (e.g., '1مم1' -> '11').
    - Collapse many separators/spaces into a single '/'.
    - Try to match dd/mm/yyyy-style patterns; else collect digit groups and join first 3.
    """
    if not text:
        return None
    t = normalize_arabic_indic_digits(text)
    # Remove letters between digits
    t2 = re.sub(r'(?<=\d)[^\d\/\.\-]+(?=\d)', '', t)
    # Replace sequences of spaces, dots, commas, hyphens with a single '/'
    t2 = re.sub(r'[\s\.,\-]+', '/', t2)
    # Collapse repeated slashes to a single one
    t2 = re.sub(r'/+', '/', t2)
    # Try explicit three-group pattern
    m = re.search(r'(\d{1,4})[\/\.\-]+(\d{1,2})[\/\.\-]+(\d{1,4})', t2)
    if m:
        return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
    groups = re.findall(r'\d+', t2)
    if len(groups) >= 3:
        return "/".join(groups[:3])
    return None
# -------------------------------------------------------------------


def extract_fields_improved(full_text: str, data: dict) -> dict:
    """
    Extract Name, Mother's Name+Family, Date of Birth, Father's Name using:
     - multi-token normalized label matching
     - spatial token collection
     - prioritized specific labels first (mother/father) to avoid misassignment
     - token-level DOB label detection prioritized for "تاريخ الولادة"
     - uses clean_and_find_date() as extra fallback for DOB
     - returns mother_given_name and mother_family in addition to mother_name
    """
    labels = {
        'mother': [
            "اسم الأم", "اسم الام", "اسم والدة", "ام", "أم",
            "اسم الام وشهرة", "اسم الام وشهرةًا", "اسم الام وشهره", "اسم الام وشهرهًا",
            "ام وشهرة", "ام وشهرةًا", "وشهرة", "وشهرةًا", "وشهرهً"
        ],
        'father': ["اسم الأب", "اسم الاب", "اسم والد", "اسم اب", "اب", "أب", "والد", "الاب"],
        'last_name': ["الشهرة", "الشهرة:", "اسم العائلة", "اللقب", "العائلة"],
        'name': ["الاسم", "اسم", "الاسم الأول", "الاسم الاول", "الاسم الشخصي"],
        'dob': [
            "تاريخ الولادة", "تاريخ الميلاد", "تاريخ", "الولادة",
            "تاريخ الرلادةة", "تاريخ الرلادة", "تاريخ ال?ولادة",
            "ت. الميلاد", "ميلاد", "تولد", "تاريخالولادة"
        ]
    }

    tokens: List[str] = data.get('text', [])[:]  # raw tokens
    line_nums = data.get('line_num', [])
    n = len(tokens)

    # normalized tokens & punctuation flags
    norm_tokens = []
    is_punct = []
    for t in tokens:
        t0 = (t or "").strip()
        norm = normalize_for_label(t0).lower()
        norm_tokens.append(norm)
        is_punct.append(bool(PUNCT_RE.fullmatch(t0) or re.fullmatch(r'[:\u061F\-\–—\.\,؛]+', t0) or t0 == ':'))

    def find_label_sequence(label_variant: str) -> Optional[Tuple[int, int]]:
        """Find normalized multi-word label among tokens, allowing punctuation tokens between label words."""
        if not label_variant:
            return None
        label_norm = normalize_for_label(label_variant).lower()
        if not label_norm:
            return None
        label_words = [w for w in label_norm.split() if w]
        L = len(label_words)
        if L == 0:
            return None
        i = 0
        while i < n:
            if not norm_tokens[i]:
                i += 1
                continue
            k = i
            lw_idx = 0
            matched = True
            while k < n and lw_idx < L:
                if norm_tokens[k] == label_words[lw_idx]:
                    lw_idx += 1
                else:
                    if is_punct[k] or not norm_tokens[k]:
                        # skip and continue
                        pass
                    else:
                        matched = False
                        break
                k += 1
            if matched and lw_idx == L:
                return (i, k - 1)
            i += 1
        return None

    def collect_value_after(end_idx: int, same_line_required=True, max_words=10) -> Optional[str]:
        vals = []
        ln = line_nums[end_idx] if end_idx < len(line_nums) else None
        j = end_idx + 1
        while j < n and len(vals) < max_words:
            if same_line_required and j < len(line_nums) and line_nums[j] != ln:
                break
            tok = (tokens[j] or "").strip()
            if not tok:
                j += 1
                continue
            if re.fullmatch(r'[:\u061F\-\–—\.\,؛]+', tok) or tok.endswith(':') or tok.startswith(':'):
                j += 1
                continue
            vals.append(tok)
            j += 1
        if vals:
            return " ".join(vals).strip(" -:،\u200e\u200f")
        return None

    def collect_value_before(start_idx: int, same_line_required=True, max_words=8) -> Optional[str]:
        vals = []
        ln = line_nums[start_idx] if start_idx < len(line_nums) else None
        j = start_idx - 1
        while j >= 0 and len(vals) < max_words:
            if same_line_required and j < len(line_nums) and line_nums[j] != ln:
                break
            tok = (tokens[j] or "").strip()
            if not tok:
                j -= 1
                continue
            if re.fullmatch(r'[:\u061F\-\–—\.\,؛]+', tok) or tok.endswith(':') or tok.startswith(':'):
                j -= 1
                continue
            vals.insert(0, tok)
            j -= 1
        if vals:
            return " ".join(vals).strip(" -:،\u200e\u200f")
        return None

    extracted = {'name': None, 'last_name': None, 'dob': None, 'father_name': None, 'mother_name': None,
                 'mother_given_name': None, 'mother_family': None}

    # 1) Extract mother & father first
    for role, variants in (('mother', labels['mother']), ('father', labels['father'])):
        found = None
        for v in variants:
            seq = find_label_sequence(v)
            if seq:
                s, e = seq
                val = collect_value_after(e)
                if not val:
                    val = collect_value_before(s)
                if val:
                    found = val
                    break
        if found:
            if role == 'mother':
                found = apply_ocr_corrections(found)
                extracted['mother_name'] = found
            else:
                extracted['father_name'] = found

    # 2) Last name (الشهرة)
    last_found = None
    for v in labels['last_name']:
        seq = find_label_sequence(v)
        if seq:
            s, e = seq
            val = collect_value_after(e) or collect_value_before(s)
            if val:
                last_found = val
                break
    if last_found:
        extracted['last_name'] = last_found

    # 3) Name (الاسم) - avoid mis-assignments
    name_found = None
    for v in labels['name']:
        seq = find_label_sequence(v)
        if seq:
            s, e = seq
            val = collect_value_after(e) or collect_value_before(s)
            if val:
                norm_val = normalize_for_label(val).lower()
                if any(x in norm_val for x in ['الام', 'الاب', 'الشهرة', 'ام', 'اب']):
                    pass
                else:
                    name_found = val
                    break
    if name_found:
        extracted['name'] = name_found

    # 4) If name still missing, infer from lines (first line with at least two Arabic words)
    if not extracted['name']:
        lines = build_lines_from_data(data)
        for _, line_text, _ in lines:
            cleaned = re.sub(r'[\d\W_]+', ' ', line_text)
            arabic_letters = re.findall(r'[\u0600-\u06FF]+', cleaned)
            tokens_line = cleaned.split()
            if len(tokens_line) >= 2 and arabic_letters:
                extracted['name'] = tokens_line[0]
                if not extracted.get('last_name'):
                    extracted['last_name'] = " ".join(tokens_line[1:])
                break

    # ---------------- DOB extraction ----------------
    dob_found = None

    # token-level DOB label matching
    for v in labels['dob']:
        seq = find_label_sequence(v)
        if seq:
            s, e = seq
            nearby = []
            for j in range(e + 1, min(n, e + 12)):
                if tokens[j]:
                    nearby.append(tokens[j])
            combined = " ".join(nearby)
            dob_try = clean_and_find_date(combined)
            if dob_try:
                dob_found = dob_try
                break
            val = collect_value_after(e) or collect_value_before(s)
            if val:
                dob_try2 = clean_and_find_date(val)
                if dob_try2:
                    dob_found = dob_try2
                    break
            # line-level fallback for the line containing the label
            ln_idx = line_nums[s] if s < len(line_nums) else None
            if ln_idx is not None:
                lines = build_lines_from_data(data)
                for _, line_text, _ in lines:
                    if normalize_for_label(line_text).lower().find(normalize_for_label(v).lower().split()[0]) != -1:
                        cd = clean_and_find_date(line_text)
                        if cd:
                            dob_found = cd
                            break
                if dob_found:
                    break

    # line-level DOB search
    if not dob_found:
        lines = build_lines_from_data(data)
        for _, line_text, _ in lines:
            if re.search(r'تاريخ|ميلاد|ولادة|الر?لادة', normalize_for_label(line_text), flags=re.IGNORECASE):
                cd = clean_and_find_date(line_text)
                if cd:
                    dob_found = cd
                    break

    # full-text fallback
    if not dob_found:
        cd = clean_and_find_date(full_text)
        if cd:
            dob_found = cd

    if dob_found:
        extracted['dob'] = dob_found

    # If father missing, heuristics to find it
    if not extracted.get('father_name'):
        for i, t in enumerate(tokens):
            if normalize_for_label(t).lower() in ('اب', 'الاب', 'أب'):
                val = collect_value_after(i) or collect_value_before(i)
                if val:
                    extracted['father_name'] = val
                    break
        if not extracted.get('father_name'):
            for i, t in enumerate(tokens):
                if normalize_for_label(t).lower() == 'اسم':
                    for j in range(i + 1, min(n, i + 6)):
                        if normalize_for_label(tokens[j]).lower() in ('الاب', 'اب', 'أب', 'والد'):
                            val = collect_value_after(j) or collect_value_before(i)
                            if val:
                                extracted['father_name'] = val
                                break
                    if extracted.get('father_name'):
                        break

    # Normalize digits / whitespace on all extracted values
    for k, v in list(extracted.items()):
        if v:
            extracted[k] = normalize_arabic_indic_digits(v).strip()

    # Apply small corrections map
    for k in ('name', 'last_name', 'father_name', 'mother_name'):
        if extracted.get(k):
            corrected = apply_ocr_corrections(extracted[k])
            extracted[k] = corrected

    # Split mother's field into given + family (best-effort)
    mother_full = extracted.get('mother_name') or ""
    mother_full = mother_full.strip(" -:،\u200e\u200f")
    if mother_full:
        mother_full = apply_ocr_corrections(mother_full)
        parts = mother_full.split()
        if len(parts) == 1:
            extracted['mother_given_name'] = parts[0]
            extracted['mother_family'] = None
        else:
            extracted['mother_given_name'] = " ".join(parts[:-1])
            extracted['mother_family'] = parts[-1]

    # Clean trailing hyphens etc.
    if extracted.get('mother_name'):
        extracted['mother_name'] = re.sub(r'[-–—]+$', '', extracted['mother_name']).strip()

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
    parser.add_argument("--no-translit", action="store_true", help="Don't show Latin transliteration output")
    args = parser.parse_args()

    if args.tesseract_cmd:
        set_tesseract_cmd(args.tesseract_cmd)

    prepare_user_tessdata_for_langs(args.lang)

    # Debug: print TESSDATA_PREFIX and check traineddata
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

    fields = extract_fields_improved(full_text, data_dict)

    # Print results
    def show_field(label: str, ar: Optional[str]):
        ar_str = ar or ""
        if not args.no_translit:
            lat = transliterate_arabic_to_latin(ar_str) if ar_str else ""
            print(f"{label}: {ar_str}  ->  {lat}")
        else:
            print(f"{label}: {ar_str}")

    print("\n----- Extracted Fields -----")
    show_field("Name", fields.get('name'))
    show_field("Last Name / Family", fields.get('last_name'))
    show_field("Date of Birth", fields.get('dob'))
    show_field("Father's Name", fields.get('father_name'))
    # Mother's combined and split fields
    show_field("Mother (combined)", fields.get('mother_name'))
    show_field("Mother Given Name", fields.get('mother_given_name'))
    show_field("Mother Family", fields.get('mother_family'))

    if args.save_text:
        args.save_text.write_text(full_text, encoding="utf-8")
        print(f"Saved OCR text to {args.save_text}")

    if args.draw_boxes:
        out_img = draw_boxes(deskewed, words)
        cv2.imwrite(str(args.draw_boxes), out_img)
        print(f"Saved visualization with boxes to {args.draw_boxes}")


if __name__ == "__main__":
    main()