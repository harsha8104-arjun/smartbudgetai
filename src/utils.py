from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

import pandas as pd

COMMON_DATE_COLS = ["date","transaction_date","posted_date","time","datetime","txn_date"]
COMMON_DESC_COLS = ["description","details","narration","merchant","payee","memo","transaction_details"]
COMMON_CATEGORY_COLS = ["category","cat","merchant_category"]
COMMON_AMOUNT_COLS = ["amount","amt","value","transaction_amount","total"]
COMMON_DEBIT_COLS = ["debit","dr","withdrawal","spent"]
COMMON_CREDIT_COLS = ["credit","cr","deposit","received"]

def _find_col(cols, candidates):
    cols_l = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in cols_l:
            return cols_l[cand]
    # fuzzy match: contains
    for cand in candidates:
        for c in cols:
            if cand in c.lower():
                return c
    return None

def standardize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str,str]]:
    """Map input columns to: date, description, category, amount"""
    mapping = {}
    date_col = _find_col(df.columns, COMMON_DATE_COLS)
    desc_col = _find_col(df.columns, COMMON_DESC_COLS)
    cat_col  = _find_col(df.columns, COMMON_CATEGORY_COLS)
    amt_col  = _find_col(df.columns, COMMON_AMOUNT_COLS)
    debit_col  = _find_col(df.columns, COMMON_DEBIT_COLS)
    credit_col = _find_col(df.columns, COMMON_CREDIT_COLS)

    if date_col: mapping["date"] = date_col
    if desc_col: mapping["description"] = desc_col
    if cat_col:  mapping["category"] = cat_col

    out = df.copy()

    # Amount handling
    if amt_col:
        mapping["amount"] = amt_col
        out["amount"] = pd.to_numeric(out[amt_col], errors="coerce")
    elif debit_col or credit_col:
        # bank statements often have separate debit/credit
        d = pd.to_numeric(out[debit_col], errors="coerce") if debit_col else 0
        c = pd.to_numeric(out[credit_col], errors="coerce") if credit_col else 0
        out["amount"] = (c.fillna(0) - d.fillna(0)).astype(float)
        mapping["amount"] = f"{credit_col or '0'} - {debit_col or '0'}"
    else:
        raise ValueError("Could not find an amount column. Expected one of: amount/amt OR debit+credit.")

    # Date parsing
    if date_col:
        out["date"] = pd.to_datetime(out[date_col], errors="coerce", infer_datetime_format=True)
    else:
        raise ValueError("Could not find a date column. Please include a column like: date / transaction_date / posted_date.")

    out["description"] = out[desc_col].astype(str) if desc_col else ""
    out["category"] = out[cat_col].astype(str) if cat_col else ""

    # clean
    out = out.dropna(subset=["date","amount"]).copy()
    out["description_norm"] = out["description"].astype(str).str.strip()
    out["month"] = out["date"].dt.to_period("M").astype(str)
    return out[["date","month","description_norm","category","amount"]], mapping

def money(x: float) -> str:
    try:
        return f"${x:,.2f}"
    except Exception:
        return str(x)

def normalize_key(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().upper())
