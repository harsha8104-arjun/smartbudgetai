from __future__ import annotations
import io
import pandas as pd
from .utils import standardize_columns

SUPPORTED = (".csv", ".xlsx", ".xls")

def read_upload(uploaded_file) -> tuple[pd.DataFrame, dict]:
    """Read Streamlit uploaded file and return standardized DF + column mapping."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw = pd.read_csv(uploaded_file)
    elif name.endswith((".xlsx",".xls")):
        raw = pd.read_excel(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}. Please upload CSV/XLSX.")
    df, mapping = standardize_columns(raw)
    return df, mapping
