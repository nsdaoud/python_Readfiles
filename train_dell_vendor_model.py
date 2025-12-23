#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Train/predict approval model from a FLAT folder of .txt files.

Label rules (pick one with --rule):
- label        : approved (1) if any line matches  ^\s*LABEL\s*:\s*approved\b   (case-insensitive)
- vendor_dell  : approved (1) if vendor is DELL (detected in text/filename)
- reason       : approved (1) if a reason line matches --reason_regex

Creates:
- artifacts/tfidf_logreg_flat.joblib   (sklearn pipeline)
- artifacts/cache.json                  (sha256 -> {label, vendor, pred})

Usage (PowerShell on Windows):
# Train with LABEL rule
python train_flat_folder_model.py train `
  --data_dir "C:\Work\sysmatrics\AI Read files\all_projects_flat" `
  --out_dir  "C:\Work\sysmatrics\AI Read files\artifacts" `
  --rule label

# Train with vendor==DELL rule
python train_flat_folder_model.py train `
  --data_dir "C:\Work\sysmatrics\AI Read files\all_projects_flat" `
  --out_dir  "C:\Work\sysmatrics\AI Read files\artifacts" `
  --rule vendor_dell

# Train with a REASON rule (you set the regex)
python train_flat_folder_model.py train `
  --data_dir "C:\Work\sysmatrics\AI Read files\all_projects_flat" `
  --out_dir  "C:\Work\sysmatrics\AI Read files\artifacts" `
  --rule reason `
  --reason_regex "(?im)^\s*reason\s*:\s*approved\b|^\s*reason\s*:\s*compliant\b"

# Predict on one file later
python train_flat_folder_model.py predict `
  --model_path "C:\Work\sysmatrics\AI Read files\artifacts\tfidf_logreg_flat.joblib" `
  --file_path  "C:\Work\sysmatrics\AI Read files\all_projects_flat\P0123_approved_DELL_offer.txt"
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

# ---------- helpers ----------
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def file_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def detect_vendor(text: str, fname: str) -> str:
    m = re.search(r"Offer\s+submitted\s+by\s+([A-Za-z]+)\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    for b in ["DELL", "HP", "TOSHIBA"]:
        if re.search(rf"\b{b}\b", text, re.IGNORECASE) or (f"_{b.lower()}_" in fname.lower()):
            return b
    return "UNKNOWN"

def label_from_rule(rule: str, text: str, fname: str, reason_regex: str|None) -> int:
    if rule == "label":
        return 1 if re.search(r"(?im)^\s*label\s*:\s*approved\b", text) else 0
    if rule == "vendor_dell":
        return 1 if detect_vendor(text, fname) == "DELL" else 0
    if rule == "reason":
        if not reason_regex:
            raise ValueError("--reason_regex is required when --rule reason")
        return 1 if re.search(reason_regex, text) else 0
    raise ValueError(f"Unknown rule: {rule}")

def load_flat_dataset(data_dir: Path, rule: str, reason_regex: str|None) -> pd.DataFrame:
    rows = []
    for p in sorted(data_dir.glob("*.txt")):
        txt = read_text(p)
        lab = label_from_rule(rule, txt, p.name, reason_regex)
        vendor = detect_vendor(txt, p.name)
        rows.append({
            "file": str(p),
            "filename": p.name,
            "text": txt,
            "approved": lab,
            "vendor": vendor,
            "hash": file_hash(txt),
        })
    if not rows:
        raise RuntimeError(f"No .txt files found in: {data_dir}")
    return pd.DataFrame(rows)

def save_cache(df: pd.DataFrame, cache_path: Path):
    cache: Dict[str, Dict] = {}
    for _, r in df.iterrows():
        cache[r["hash"]] = {
            "file": r["file"],
            "filename": r["filename"],
            "vendor": r["vendor"],
            "label": int(r["approved"]),
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

def load_cache(cache_path: Path) -> Dict[str, Dict]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return {}

# ---------- train / predict ----------
def train(data_dir: Path, out_dir: Path, rule: str, reason_regex: str|None,
          val_size: float = 0.2, random_state: int = 42):
    df = load_flat_dataset(data_dir, rule, reason_regex)

    train_df, val_df = train_test_split(
        df, test_size=val_size, random_state=random_state, stratify=df["approved"]
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=100_000, ngram_range=(1,2), min_df=2)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)),
    ])
    pipe.fit(train_df["text"], train_df["approved"])

    preds = pipe.predict(val_df["text"])
    probs = pipe.predict_proba(val_df["text"])[:, 1]
    print("\n=== Validation ===")
    print(classification_report(val_df["approved"], preds, digits=3))
    try:
        print("ROC-AUC:", roc_auc_score(val_df["approved"], probs))
    except Exception:
        pass
    print("Confusion matrix:")
    print(confusion_matrix(val_df["approved"], preds))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "tfidf_logreg_flat.joblib"
    joblib.dump({"pipe": pipe, "rule": rule, "reason_regex": reason_regex}, model_path)
    print(f"\nSaved model to: {model_path}")

    cache_path = out_dir / "cache.json"
    save_cache(df, cache_path)
    print(f"Saved cache to: {cache_path}")

def predict(file_path: Path, model_path: Path):
    saved = joblib.load(model_path)
    pipe = saved["pipe"]
    txt = read_text(file_path)
    h = file_hash(txt)

    cache_path = model_path.parent / "cache.json"
    cache = load_cache(cache_path)
    seen = cache.get(h)

    y_hat = int(pipe.predict([txt])[0])
    p_hat = float(pipe.predict_proba([txt])[0, 1])
    vendor = detect_vendor(txt, file_path.name)

    result = {
        "file": str(file_path),
        "detected_vendor": vendor,
        "predicted_approved": bool(y_hat),
        "probability": p_hat,
        "seen_before": bool(seen is not None),
    }
    if seen:
        result["seen_details"] = {
            "original_filename": seen.get("filename"),
            "original_label": bool(seen.get("label")),
            "original_vendor": seen.get("vendor"),
        }
    print(json.dumps(result, indent=2))

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="Train/predict from a flat folder of .txt offers")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data_dir", type=Path, required=True)
    tr.add_argument("--out_dir", type=Path, required=True)
    tr.add_argument("--rule", choices=["label", "vendor_dell", "reason"], default="label",
                    help="How to derive labels from files")
    tr.add_argument("--reason_regex", type=str, default=None,
                    help="Regex used when --rule reason (case-insensitive recommended)")
    tr.add_argument("--val_size", type=float, default=0.2)
    tr.add_argument("--random_state", type=int, default=42)

    pr = sub.add_parser("predict")
    pr.add_argument("--model_path", type=Path, required=True)
    pr.add_argument("--file_path", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        train(args.data_dir, args.out_dir, args.rule, args.reason_regex, args.val_size, args.random_state)
    elif args.cmd == "predict":
        predict(args.file_path, args.model_path)

if __name__ == "__main__":
    main()
