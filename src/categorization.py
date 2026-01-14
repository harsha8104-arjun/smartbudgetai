from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from .utils import normalize_key

CONFIG_PATH = Path(__file__).resolve().parents[1] / "data" / "user_config.json"

def load_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {"category_overrides": {}, "keyword_categories": {}, "default_budgets_monthly": {}}

def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

def categorize(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Assign category using (1) user overrides, then (2) keyword rules."""
    overrides = {normalize_key(k): v for k, v in cfg.get("category_overrides", {}).items()}
    kw_map = cfg.get("keyword_categories", {})

    def infer(row):
        desc = normalize_key(row["description_norm"])
        # override by exact merchant keyword key
        for k, v in overrides.items():
            if k in desc:
                return v
        # if already provided, keep it (unless empty)
        if isinstance(row.get("category",""), str) and row["category"].strip():
            return row["category"].strip()
        # keyword categories
        for cat, kws in kw_map.items():
            for kw in kws:
                if kw.upper() in desc:
                    return cat
        # income vs expense fallback
        return "Income" if row["amount"] > 0 else "Other"

    out = df.copy()
    out["category"] = out.apply(infer, axis=1)
    out["is_income"] = out["amount"] > 0
    out["is_expense"] = out["amount"] < 0
    out["expense_abs"] = out["amount"].clip(upper=0).abs()
    return out

def add_override(merchant_keyword: str, category: str) -> None:
    cfg = load_config()
    cfg.setdefault("category_overrides", {})[merchant_keyword] = category
    save_config(cfg)
