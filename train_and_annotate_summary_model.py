#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Train on tender summaries (summary.txt) + label; predict & annotate new summaries.

Folder layout (under --data_dir):
  P0001/
    requirements.txt
    summary.txt  (contains "LABEL: approved" or "LABEL: not approved")
  P0002/
  ...
  P0350/

Usage (PowerShell):

# Optional: auto-fix labels by comparing requirements vs summary
python .\train_and_annotate_summary_model.py autofix `
  --data_dir "C:\Work\sysmatrics\AI_Read_files\criteria_match_dataset_350\data"

# Train
python .\train_and_annotate_summary_model.py train `
  --data_dir "C:\Work\sysmatrics\AI_Read_files\criteria_match_dataset_350\data" `
  --out_dir  "C:\Work\sysmatrics\AI_Read_files\artifacts_summary_model"

# Predict & write back on a NEW project folder
python .\train_and_annotate_summary_model.py predict `
  --model_path "C:\Work\sysmatrics\AI_Read_files\artifacts_summary_model\summary_model.joblib" `
  --project_dir "C:\Work\sysmatrics\AI_Read_files\criteria_match_dataset_350\data\NEW_PROJECT" `
  --write_back true
"""

import os, re, json, datetime, sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

# -----------------------------
# Helpers
# -----------------------------

def read_text(p: Path) -> str:
    if not p.exists(): return ""
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return p.read_text(encoding="latin-1", errors="ignore")

def write_text(p: Path, txt: str):
    p.write_text(txt, encoding="utf-8")

def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\x00"," ")).strip()

# Field regex (matches dataset formats)
TITLE_RE   = re.compile(r"(?im)^\s*project\s+title\s*:\s*(.+?)\s*$")
VENDOR_RE  = re.compile(r"(?im)^\s*(?:offer\s+submitted\s+by|vendor)\s*[: ]\s*([A-Za-z0-9\-\._]+)\b")
BUDGET_RE  = re.compile(r"(?im)^\s*(?:total\s+price|price|proposed\s+budget|budget)\s*[:=]\s*\$?([0-9]+)k\b")
WEEKS_RE   = re.compile(r"(?im)^\s*delivery\s+timeline\s*[:=]\s*([0-9]+)\s*weeks?\b")
RISK_RE    = re.compile(r"(?im)^\s*risk\s*level\s*[:=]\s*(low|medium|high)\b")
DATE_RE    = re.compile(r"(?im)^\s*submission\s+date\s*[:=]\s*([0-9]{4}-[0-9]{2}-[0-9]{2})\b")
LABEL_RE   = re.compile(r"(?im)^\s*label\s*:\s*(approved|not\s*approved)\s*$")
REASON_RE  = re.compile(r"(?im)^\s*reason\s*:\s*(.+?)\s*$", re.MULTILINE)

def parse_fields(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["title"]   = (m.group(1).strip() if (m:=TITLE_RE.search(text)) else None)
    f["vendor"]  = (m.group(1).upper() if (m:=VENDOR_RE.search(text)) else None)
    f["budget_k"]= (int(m.group(1)) if (m:=BUDGET_RE.search(text)) else None)
    f["weeks"]   = (int(m.group(1)) if (m:=WEEKS_RE.search(text)) else None)
    f["risk"]    = ((m.group(1).lower()) if (m:=RISK_RE.search(text)) else None)
    f["date"]    = (m.group(1) if (m:=DATE_RE.search(text)) else None)
    lab_m = LABEL_RE.search(text)
    f["approved"]= (1 if (lab_m and lab_m.group(1).lower().startswith("approved")) else (0 if lab_m else None))
    f["reason"]  = (m.group(1).strip() if (m:=REASON_RE.search(text)) else "")
    return f

def compare_req_sum(req: Dict[str, Any], summ: Dict[str, Any]) -> List[str]:
    diffs = []
    mapping = {
        "title":"Project Title differs from requirements",
        "vendor":"Vendor differs from requirements",
        "budget_k":"Proposed budget differs from requirements",
        "weeks":"Delivery timeline differs from requirements",
        "risk":"Risk level differs from requirements",
        "date":"Submission date differs from requirements",
    }
    for k, msg in mapping.items():
        if req.get(k) is not None and summ.get(k) is not None and str(req[k]) != str(summ[k]):
            diffs.append(msg)
    return diffs

# -----------------------------
# Data loading (train on summaries only)
# -----------------------------

def _date_to_days(x: Optional[str]) -> float:
    try:
        return (datetime.date.fromisoformat(x) - datetime.date(1970,1,1)).days
    except Exception:
        return np.nan

def load_train(data_dir: Path) -> pd.DataFrame:
    rows = []
    for proj in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        s_raw = read_text(proj/"summary.txt")
        if not s_raw:
            continue
        f = parse_fields(s_raw)                 # <- use RAW here
        if f["approved"] is None:
            continue
        s_norm = norm_ws(s_raw)                 # keep normalized for TF-IDF only
        rows.append({
            "project_id": proj.name,
            "title": f["title"],
            "vendor": f["vendor"],
            "risk": f["risk"],
            "budget_k": f["budget_k"],
            "weeks": f["weeks"],
            "date_days": _date_to_days(f["date"]),
            "summary_text": s_norm,             # TF-IDF uses normalized text
            "approved": f["approved"]
        })
    if not rows:
        raise RuntimeError("No trainable rows found (need summary.txt with LABEL: ...).")
    return pd.DataFrame(rows)


# -----------------------------
# Model
# -----------------------------

def build_pipeline() -> Pipeline:
    # TF-IDF on the full summary text
    text_vect = ("summary_text", TfidfVectorizer(
        max_features=150_000,
        ngram_range=(1, 2),
        min_df=2
    ), "summary_text")

    cat_cols = ["title", "vendor", "risk"]
    num_cols = ["budget_k", "weeks", "date_days"]

    # Categorical: impute then one-hot. Use sparse_output for sklearn>=1.2
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    # Numeric: impute missing
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
    ])

    pre = ColumnTransformer(
        transformers=[
            text_vect,
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop"
    )

    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


# -----------------------------
# Autofix (optional utility)
# -----------------------------

def normalize_summary(sum_text: str, label_line: str, reason_line: Optional[str]) -> str:
    t = LABEL_RE.sub("", sum_text)
    t = REASON_RE.sub("", t).rstrip()
    if reason_line:
        t += "\n" + reason_line
    t += "\n" + label_line + "\n"
    return t

def autofix_labels(data_dir: Path) -> Tuple[int,int]:
    added = normalized = 0
    for proj in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        req_p, sum_p = proj/"requirements.txt", proj/"summary.txt"
        if not req_p.exists() or not sum_p.exists():
            continue
        req_txt, sum_txt = read_text(req_p), read_text(sum_p)
        rf, sf = parse_fields(req_txt), parse_fields(sum_txt)

        has_label = (sf["approved"] is not None)
        diffs = compare_req_sum(rf, sf)
        approved = (len(diffs) == 0)
        label = "LABEL: approved" if approved else "LABEL: not approved"
        reason = None if approved else "Reason: " + "; ".join(diffs) + "."
        new = normalize_summary(sum_txt, label, reason)
        write_text(sum_p, new)
        if has_label: normalized += 1
        else: added += 1
    return added, normalized

# -----------------------------
# Train / Predict
# -----------------------------

def train(data_dir: Path, out_dir: Path, val_size: float=0.2, random_state: int=42):
    df = load_train(data_dir)
    cls = df["approved"].value_counts().to_dict()
    print("Class distribution:", cls)
    if len(cls) < 2:
        raise ValueError("Both classes are required. Found: " + str(cls))

    ids = df["project_id"].unique()
    y_by_proj = df.groupby("project_id")["approved"].max().reindex(ids).values
    tr_ids, va_ids = train_test_split(ids, test_size=val_size, random_state=random_state, stratify=y_by_proj)
    tr = df[df.project_id.isin(tr_ids)].reset_index(drop=True)
    va = df[df.project_id.isin(va_ids)].reset_index(drop=True)

    pipe = build_pipeline()
    feats = ["summary_text","title","vendor","risk","budget_k","weeks","date_days"]
    pipe.fit(tr[feats], tr["approved"])

    preds = pipe.predict(va[feats])
    probs = pipe.predict_proba(va[feats])[:,1]
    print("\n=== Validation ===")
    print(classification_report(va["approved"], preds, digits=3))
    try:
        print("ROC-AUC:", roc_auc_score(va["approved"], probs))
    except Exception:
        pass
    print("Confusion matrix:\n", confusion_matrix(va["approved"], preds))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "summary_model.joblib"
    joblib.dump({"pipe": pipe}, model_path)
    print("\nSaved model to:", model_path)

def predict(model_path: Path, project_dir: Path, write_back: bool=False):
    saved = joblib.load(model_path)
    pipe: Pipeline = saved["pipe"]

    req_txt = norm_ws(read_text(project_dir/"requirements.txt"))
    sum_txt_raw = read_text(project_dir / "summary.txt")
    if not sum_txt_raw:
        raise RuntimeError("summary.txt is required for prediction.")
    sum_txt = norm_ws(sum_txt_raw)

    req_f = parse_fields(req_txt)
    sum_f = parse_fields(sum_txt_raw)  # <- use RAW here

    X = pd.DataFrame([{
        "summary_text": sum_txt,
        "title": sum_f.get("title"),
        "vendor": sum_f.get("vendor"),
        "risk": sum_f.get("risk"),
        "budget_k": sum_f.get("budget_k"),
        "weeks": sum_f.get("weeks"),
        "date_days": _date_to_days(sum_f.get("date")),
    }])

    y_hat = int(pipe.predict(X)[0])
    p_hat = float(pipe.predict_proba(X)[0,1])
    approved = bool(y_hat)

    diffs = compare_req_sum(req_f, sum_f)
    if approved:
        reason_line = "" if not diffs else "Reason: " + "; ".join(diffs) + "."
    else:
        reason_line = "Reason: " + ("; ".join(diffs) + "." if diffs else "Rejected based on learned patterns in prior tenders for similar summaries.")

    result = {
        "project_dir": str(project_dir),
        "predicted_approved": approved,
        "probability": p_hat,
        "diffs_vs_requirements": diffs,
        "reason": reason_line.replace("Reason: ","") if reason_line else ""
    }
    print(json.dumps(result, indent=2))

    if write_back:
        cleaned = LABEL_RE.sub("", sum_txt_raw)
        cleaned = REASON_RE.sub("", cleaned).strip()
        new_label = "LABEL: approved" if approved else "LABEL: not approved"
        new_summary = cleaned.rstrip() + "\n"
        if reason_line:
            new_summary += reason_line + "\n"
        new_summary += new_label + "\n"
        write_text(project_dir/"summary.txt", new_summary)

# -----------------------------
# CLI
# -----------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Train on summaries + labels; predict & annotate new summary.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fix = sub.add_parser("autofix", help="Auto-add/normalize LABEL/Reason by comparing requirements vs summary.")
    fix.add_argument("--data_dir", type=Path, required=True)

    tr = sub.add_parser("train", help="Train the model from summaries (requires LABEL lines).")
    tr.add_argument("--data_dir", type=Path, required=True)
    tr.add_argument("--out_dir", type=Path, required=True)
    tr.add_argument("--val_size", type=float, default=0.2)
    tr.add_argument("--random_state", type=int, default=42)

    pr = sub.add_parser("predict", help="Predict on a new project folder; optionally write back LABEL/Reason.")
    pr.add_argument("--model_path", type=Path, required=True)
    pr.add_argument("--project_dir", type=Path, required=True)
    pr.add_argument("--write_back", type=lambda s: s.lower() in ["1","true","yes","y"], default=False)

    args = ap.parse_args()
    if args.cmd == "autofix":
        added, normalized = autofix_labels(args.data_dir)
        print(f"Labels added: {added}, normalized: {normalized}")
    elif args.cmd == "train":
        train(args.data_dir, args.out_dir, args.val_size, args.random_state)
    elif args.cmd == "predict":
        predict(args.model_path, args.project_dir, args.write_back)

if __name__ == "__main__":
    main()
