import re
import argparse
from typing import Optional, Tuple, List, Dict
import pandas as pd
from pypdf import PdfReader  # <- modern replacement for PyPDF2

# ---------------- Helpers ----------------

def read_pdf_text(path: str) -> str:
    """
    Extract text from a (digital/text) PDF using pypdf.
    If your PDF is scanned (image-only), you'll need OCR (e.g., pytesseract) instead.
    """
    pages = []
    reader = PdfReader(path)
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)

def normalize_spaces(s: str) -> str:
    """Normalize various unicode spaces and collapse repeats."""
    s = s.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\r\n?", "\n", s)
    return s.strip()

def search_one(pattern: str, text: str, flags=0) -> Optional[str]:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None

def find_first_two_euro_amounts(lines: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """
    Heuristic: find the first line with two euro amounts (e.g., '950 € 950 €').
    Returns (first_amount, second_amount) as strings.
    """
    euro_re = re.compile(r"(\d[\d\s.,]*)\s*€")
    for line in lines:
        amounts = euro_re.findall(line)
        if len(amounts) >= 2:
            def clean_amt(a: str) -> str:
                a = a.replace("\u202f", " ").replace("\u00a0", " ").strip()
                return a
            return clean_amt(amounts[0]), clean_amt(amounts[1])
    return None, None

def post_clean_siren(s: Optional[str]) -> Optional[str]:
    if not s:
        return s
    # strip trailing annotations like R.C.S, city, punctuation
    s = re.split(r"\s*(?:R\.?C\.?S|–|-|/)", s)[0]
    return re.sub(r"[^\d\- ]", "", s).strip()

# ---------------- Extraction ----------------

def extract_fields_from_text(text: str) -> Dict[str, str]:
    """
    Extract the required fields from the given text.
    Returns a dict ready to become a DataFrame row.
    """
    t = normalize_spaces(text)
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]

    # Siren (e.g., "Siren : 829-204-627 R.C.S Rodez")
    siren = search_one(r"Siren\s*:\s*([0-9][0-9\-\s]+)", t)
    siren = post_clean_siren(siren)

    # Description: first line starting with "Conférence:" or "Conference:"
    description = None
    for ln in lines:
        lnl = ln.lower()
        if lnl.startswith("conférence:") or lnl.startswith("conference:"):
            description = ln.split(":", 1)[-1].strip()
            break

    # Date d’émission (handles curly or straight apostrophe)
    date_emission = search_one(r"Date d[’']émission\s*:\s*([0-9]{2}/[0-9]{2}/[0-9]{4})", t)

    # Devis number "Devis N° XXXXX"
    num_devis = search_one(r"Devis\s*(?:\n|\s)*N[°º]\s*([A-Z0-9\-]+)", t, flags=re.IGNORECASE)

    # Forfait amounts
    forfait_net, forfait_total = find_first_two_euro_amounts(lines)

    # Fallback: take first two euro amounts in the full doc if not found above
    if not forfait_net or not forfait_total:
        euro_all = re.findall(r"(\d[\d\s.,]*)\s*€", t)
        if len(euro_all) >= 2:
            forfait_net = forfait_net or euro_all[0].strip()
            forfait_total = forfait_total or euro_all[1].strip()

    return {
        "Siren": siren or "",
        "Description": description or "",
        "Forfait Prix net": forfait_net or "",
        "Forfait total": forfait_total or "",
        "N°": num_devis or "",
        "Date d’émission": date_emission or "",
    }

# ---------------- Main CLI ----------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract fields from a PDF and write them to an Excel file."
    )
    parser.add_argument("pdf", help="Path to the input PDF (digital text PDF).")
    parser.add_argument(
        "-o", "--output",
        default="Devis_extracted.xlsx",
        help="Output Excel filename (default: Devis_extracted.xlsx)"
    )
    args = parser.parse_args()

    text = read_pdf_text(args.pdf)
    fields = extract_fields_from_text(text)

    df = pd.DataFrame([fields], columns=[
        "Siren", "Description", "Forfait Prix net", "Forfait total", "N°", "Date d’émission"
    ])
    df.to_excel(args.output, index=False)
    print(f"Saved: {args.output}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
