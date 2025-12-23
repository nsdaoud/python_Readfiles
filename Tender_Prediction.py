#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Tender_Prediction.py

Train on historical tenders using summary + explicit LABEL, *and* agreement features
between requirements.txt and summary.txt. Predict on a new project and write back:

- If approved: writes only `LABEL: approved`
- If not approved: writes `Reason: ...` then `LABEL: not approved`

Optional hard rule (default ON): vendor mismatch => veto (force not approved).

USAGE (PowerShell)

# (Optional) normalize/add LABEL lines across your dataset by comparing req vs summary
python .\Tender_Prediction.py autofix `
  --data_dir "C:\Work\sysmatrics\AI_Read_files\criteria_match_dataset_350\data"

# Train
python .\Tender_Prediction.py train `
  --data_dir "C:\Work\sysmatrics\AI_Read_files\criteria_match_dataset_350\data" `
  --out_dir  "C:\Work\sysmatrics\AI_Read_files\artifacts_summary_model"

# Predict on a NEW project & write back
python .\Tender_Prediction.py predict `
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
# Helpers / IO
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
    # For ML features (TF-IDF). DO NOT use for regex line-anchored parsing.
    return re.sub(r"\s+", " ", s.replace("\x00"," ")).strip()

# -----------------------------
# Patterns (line-anchored)
# -----------------------------

TITLE_RE   = re.compile(r"(?im)^\s*project\s+title\s*:\s*(.+?)\s*$")
VENDOR_RE  = re.compile(r"(?im)^\s*(?:offer\s+submitted\s+by|vendor)\s*[: ]\s*([A-Za-z0-9\-\._]+)\b")
BUDGET_RE  = re.compile(r"(?im)^\s*(?:total\s+price|price|proposed\s+budget|budget)\s*[:=]\s*\$?([0-9]+)k\b")
WEEKS_RE   = re.compile(r"(?im)^\s*delivery\s+timeline\s*[:=]\s*([0-9]+)\s*weeks?\b")
RISK_RE    = re.compile(r"(?im)^\s*risk\s*level\s*[:=]\s*(low|medium|high)\b")
DATE_RE    = re.compile(r"(?im)^\s*submission\s+date\s*[:=]\s*([0-9]{4}-[0-9]{2}-[0-9]{2})\b")
LABEL_RE   = re.compile(r"(?im)^\s*label\s*:\s*(approved|not\s*approved)\s*$")
REASON_RE  = re.compile(r"(?im)^\s*reason\s*:\s*(.+?)\s*$", re.MULTILINE)

def parse_fields(raw_text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["title"]    = (m.group(1).strip() if (m:=TITLE_RE.search(raw_text)) else None)
    f["vendor"]   = (m.group(1).upper() if (m:=VENDOR_RE.search(raw_text)) else None)
    f["budget_k"] = (int(m.group(1)) if (m:=BUDGET_RE.search(raw_text)) else None)
    f["weeks"]    = (int(m.group(1)) if (m:=WEEKS_RE.search(raw_text)) else None)
    f["risk"]     = ((m.group(1).lower()) if (m:=RISK_RE.search(raw_text)) else None)
    f["date"]     = (m.group(1) if (m:=DATE_RE.search(raw_text)) else None)
    lab_m = LABEL_RE.search(raw_text)
    f["approved"] = (1 if (lab_m and lab_m.group(1).lower().startswith("approved")) else (0 if lab_m else None))
    f["reason"]   = (m.group(1).strip() if (m:=REASON_RE.search(raw_text)) else "")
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

def _date_to_days(x: Optional[str]) -> float:
    try:
        return (datetime.date.fromisoformat(x) - datetime.date(1970,1,1)).days
    except Exception:
        return np.nan

# -----------------------------
# Feature engineering (agreement features)
# -----------------------------

def agreement_features(req: Dict[str,Any], summ: Dict[str,Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    def eq(a,b):
        return int(a is not None and b is not None and str(a)==str(b))

    out["title_match"]  = eq(req.get("title"),  summ.get("title"))
    out["vendor_match"] = eq(req.get("vendor"), summ.get("vendor"))
    out["risk_match"]   = eq(req.get("risk"),   summ.get("risk"))
    out["weeks_match"]  = eq(req.get("weeks"),  summ.get("weeks"))
    out["date_match"]   = eq(req.get("date"),   summ.get("date"))

    # Numeric differences (0 if missing)
    def diff_int(a,b):
        try:
            return int(a) - int(b)
        except Exception:
            return 0
    out["budget_diff_k"] = diff_int(summ.get("budget_k"), req.get("budget_k"))  # + => summary higher than req
    out["weeks_diff"]    = diff_int(summ.get("weeks"), req.get("weeks"))

    # Count mismatches among key fields
    mismatches = 0
    for k in ["title","vendor","risk","weeks","date"]:
        if req.get(k) is not None and summ.get(k) is not None and str(req[k]) != str(summ[k]):
            mismatches += 1
    # budget considered separately, treat any nonzero diff as mismatch
    if req.get("budget_k") is not None and summ.get("budget_k") is not None and req["budget_k"] != summ["budget_k"]:
        mismatches += 1
    out["num_mismatches"] = mismatches

    return out

# -----------------------------
# Dataset loader (uses requirements + summary)
# -----------------------------

def load_train(data_dir: Path) -> pd.DataFrame:
    rows = []
    for proj in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        req_raw = read_text(proj/"requirements.txt")
        sum_raw = read_text(proj/"summary.txt")
        if not sum_raw:
            continue

        rf, sf = parse_fields(req_raw), parse_fields(sum_raw)
        if sf["approved"] is None:
            continue  # need explicit LABEL in summary

        feats = agreement_features(rf, sf)
        s_norm = norm_ws(sum_raw)  # free-text input to TF-IDF

        rows.append({
            "project_id": proj.name,
            # structured fields from summary (categoricals)
            "title": sf["title"],
            "vendor": sf["vendor"],
            "risk": sf["risk"],
            # numeric from summary
            "budget_k": sf["budget_k"],
            "weeks": sf["weeks"],
            "date_days": _date_to_days(sf["date"]),
            # agreement features
            **feats,
            # text
            "summary_text": s_norm,
            # label
            "approved": sf["approved"]
        })

    if not rows:
        raise RuntimeError("No trainable rows found (need summary.txt with LABEL: ...).")
    return pd.DataFrame(rows)

# -----------------------------
# Model (sklearn ≥ 1.2)
# -----------------------------

def build_pipeline() -> Pipeline:
    text_vect = ("summary_text", TfidfVectorizer(
        max_features=200_000,
        ngram_range=(1, 2),
        min_df=2
    ), "summary_text")

    cat_cols = ["title", "vendor", "risk"]
    num_cols = [
        "budget_k", "weeks", "date_days",
        # agreement features
        "title_match", "vendor_match", "risk_match", "weeks_match", "date_match",
        "budget_diff_k", "weeks_diff", "num_mismatches"
    ]

    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh",  OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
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
# Optional: autofix labels
# -----------------------------

def _normalize_summary(sum_raw: str, new_label: str, reason_line: Optional[str]) -> str:
    t = LABEL_RE.sub("", sum_raw)
    t = REASON_RE.sub("", t).rstrip()
    if reason_line:
        t += "\n" + reason_line
    t += "\n" + new_label + "\n"
    return t

def autofix_labels(data_dir: Path) -> Tuple[int,int]:
    added = normalized = 0
    for proj in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        req_p, sum_p = proj/"requirements.txt", proj/"summary.txt"
        if not req_p.exists() or not sum_p.exists():
            continue
        req_raw, sum_raw = read_text(req_p), read_text(sum_p)
        rf, sf = parse_fields(req_raw), parse_fields(sum_raw)
        diffs = compare_req_sum(rf, sf)
        approved = (len(diffs) == 0)
        new_label = "LABEL: approved" if approved else "LABEL: not approved"
        reason = None if approved else "Reason: " + "; ".join(diffs) + "."
        new_text = _normalize_summary(sum_raw, new_label, reason)
        write_text(sum_p, new_text)
        if sf["approved"] is None: added += 1
        else: normalized += 1
    return added, normalized

# -----------------------------
# Train / Predict
# -----------------------------

def train(data_dir: Path, out_dir: Path, val_size: float=0.2, random_state: int=42):
    df = load_train(data_dir)

    # --- Rule-adjusted labels:
    # If summary budget is LOWER than requirements budget (budget_diff_k < 0),
    # treat as approved (1), overriding the original label.
    df["approved_adj"] = df["approved"]
    mask_lower_budget = df["budget_diff_k"] < 0
    n_lower_budget = int(mask_lower_budget.sum())
    n_upgraded = int(((mask_lower_budget) & (df["approved"] == 0)).sum())
    df.loc[mask_lower_budget, "approved_adj"] = 1

    # Log what we changed so it's transparent
    print(f"Adjusted labels for lower-budget summaries: {n_upgraded} upgraded "
          f"(out of {n_lower_budget} with summary budget < requirements).")

    # Sanity: both classes must be present after adjustment
    cls = df["approved_adj"].value_counts().to_dict()
    print("Class distribution (after adjustment):", cls)
    if len(cls) < 2:
        raise ValueError("Both classes are required after adjustment. Found: " + str(cls))

    # Project-level split, stratified on adjusted labels
    ids = df["project_id"].unique()
    y_by_proj = df.groupby("project_id")["approved_adj"].max().reindex(ids).values
    tr_ids, va_ids = train_test_split(ids, test_size=val_size, random_state=random_state, stratify=y_by_proj)
    tr = df[df.project_id.isin(tr_ids)].reset_index(drop=True)
    va = df[df.project_id.isin(va_ids)].reset_index(drop=True)

    pipe = build_pipeline()
    feats = ["summary_text","title","vendor","risk","budget_k","weeks","date_days",
             "title_match","vendor_match","risk_match","weeks_match","date_match",
             "budget_diff_k","weeks_diff","num_mismatches"]

    # Fit on adjusted labels
    pipe.fit(tr[feats], tr["approved_adj"])

    # Validate against adjusted labels
    preds = pipe.predict(va[feats])
    probs = pipe.predict_proba(va[feats])[:,1]

    print("\n=== Validation (vs adjusted labels) ===")
    print(classification_report(va["approved_adj"], preds, digits=3))
    try:
        print("ROC-AUC:", roc_auc_score(va["approved_adj"], probs))
    except Exception:
        pass
    print("Confusion matrix:\n", confusion_matrix(va["approved_adj"], preds))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "summary_model.joblib"
    joblib.dump({"pipe": pipe}, model_path)
    print("\nSaved model to:", model_path)


#def train(data_dir: Path, out_dir: Path, val_size: float=0.2, random_state: int=42):
#    df = load_train(data_dir)
#    cls = df["approved"].value_counts().to_dict()
#    print("Class distribution:", cls)
#   if len(cls) < 2:
#       raise ValueError("Both classes are required. Found: " + str(cls))

    #    ids = df["project_id"].unique()
    #y_by_proj = df.groupby("project_id")["approved"].max().reindex(ids).values
    #tr_ids, va_ids = train_test_split(ids, test_size=val_size, random_state=random_state, stratify=y_by_proj)
    #tr = df[df.project_id.isin(tr_ids)].reset_index(drop=True)
    #va = df[df.project_id.isin(va_ids)].reset_index(drop=True)

    #pipe = build_pipeline()
    #feats = ["summary_text","title","vendor","risk","budget_k","weeks","date_days",
    #         "title_match","vendor_match","risk_match","weeks_match","date_match",
    #         "budget_diff_k","weeks_diff","num_mismatches"]
    #pipe.fit(tr[feats], tr["approved"])

    #preds = pipe.predict(va[feats])
    #probs = pipe.predict_proba(va[feats])[:,1]

    #print("\n=== Validation ===")
    #print(classification_report(va["approved"], preds, digits=3))
    #try:
    #    print("ROC-AUC:", roc_auc_score(va["approved"], probs))
    #except Exception:
    #    pass
    #print("Confusion matrix:\n", confusion_matrix(va["approved"], preds))

    #out_dir.mkdir(parents=True, exist_ok=True)
    ##model_path = out_dir / "summary_model.joblib"
    #joblib.dump({"pipe": pipe}, model_path)
    #print("\nSaved model to:", model_path)

def predict(model_path: Path, project_dir: Path, write_back: bool=False,
            vendor_veto: bool=True, budget_veto: bool=True):
    saved = joblib.load(model_path)
    pipe: Pipeline = saved["pipe"]

    req_raw = read_text(project_dir/"requirements.txt")
    sum_raw = read_text(project_dir/"summary.txt")
    if not sum_raw:
        raise RuntimeError("summary.txt is required for prediction.")

    rf, sf = parse_fields(req_raw), parse_fields(sum_raw)
    sum_norm = norm_ws(sum_raw)
    agre = agreement_features(rf, sf)

    X = pd.DataFrame([{
        "summary_text": sum_norm,
        "title": sf.get("title"),
        "vendor": sf.get("vendor"),
        "risk": sf.get("risk"),
        "budget_k": sf.get("budget_k"),
        "weeks": sf.get("weeks"),
        "date_days": _date_to_days(sf.get("date")),
        **agre
    }])

    # default: model prediction
    approved = bool(int(pipe.predict(X)[0]))
    p_used = float(pipe.predict_proba(X)[0, 1])

    # HARD RULES
    if vendor_veto and agre.get("vendor_match", 1) == 0:
        approved = False
        p_used = min(p_used, 0.49)

    # budget_diff_k > 0 means summary budget > requirements budget
    if budget_veto and agre.get("budget_diff_k", 0) > 0:
        approved = False
        p_used = min(p_used, 0.49)

    diffs = compare_req_sum(rf, sf)
    reason_line = None
    if not approved:
        reason_line = "Reason: " + ("; ".join(diffs) + "." if diffs else "Rejected based on learned patterns in prior tenders for similar summaries.")

    result = {
        "project_dir": str(project_dir),
        "predicted_approved": approved,
        "probability": round(p_used, 4),
        "diffs_vs_requirements": diffs,
        "reason": (reason_line or "").replace("Reason: ","")
    }
    print(json.dumps(result, indent=2))

    if write_back:
        cleaned = LABEL_RE.sub("", sum_raw)
        cleaned = REASON_RE.sub("", cleaned).rstrip()
        new_label = "LABEL: approved" if approved else "LABEL: not approved"
        new_summary = cleaned + "\n"
        if reason_line:  # ONLY when not approved
            new_summary += reason_line + "\n"
        new_summary += new_label + "\n"
        write_text(project_dir/"summary.txt", new_summary)

# -----------------------------
# CLI
# -----------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Train with agreement features; predict & annotate new summary.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fix = sub.add_parser("autofix", help="Normalize/add LABEL (and Reason when rejected) by comparing requirements vs summary.")
    fix.add_argument("--data_dir", type=Path, required=True)

    tr = sub.add_parser("train", help="Train model using summaries + agreement features.")
    tr.add_argument("--data_dir", type=Path, required=True)
    tr.add_argument("--out_dir", type=Path, required=True)
    tr.add_argument("--val_size", type=float, default=0.2)
    tr.add_argument("--random_state", type=int, default=42)

    pr = sub.add_parser("predict", help="Predict on a new project; write back LABEL (and Reason only when not approved).")
    pr.add_argument("--model_path", type=Path, required=True)
    pr.add_argument("--project_dir", type=Path, required=True)
    pr.add_argument("--write_back", type=lambda s: s.lower() in ["1","true","yes","y"], default=False)
    pr.add_argument("--no_vendor_veto", action="store_true", help="Disable hard vendor mismatch veto.")
    pr.add_argument("--no_budget_veto", action="store_true", help="Disable hard veto when summary budget > requirements.")
    args = ap.parse_args()
    if args.cmd == "autofix":
        added, normalized = autofix_labels(args.data_dir)
        print(f"Labels added: {added}, normalized: {normalized}")
    elif args.cmd == "train":
        train(args.data_dir, args.out_dir, args.val_size, args.random_state)
    elif args.cmd == "predict":
        predict(args.model_path, args.project_dir, args.write_back,vendor_veto=(not args.no_vendor_veto),budget_veto=(not args.no_budget_veto))

if __name__ == "__main__":
    main()
