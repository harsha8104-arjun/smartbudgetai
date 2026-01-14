from __future__ import annotations
import numpy as np
import pandas as pd

def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["month","category"], as_index=False).agg(
        expenses=("expense_abs","sum"),
        income=("amount", lambda s: s[s>0].sum())
    )
    # net per category-month: income - expenses
    g["net"] = g["income"] - g["expenses"]
    return g.sort_values(["month","expenses"], ascending=[True,False])

def top_merchants(df: pd.DataFrame, n=10) -> pd.DataFrame:
    return (df[df["is_expense"]]
            .groupby("description_norm", as_index=False)["expense_abs"].sum()
            .sort_values("expense_abs", ascending=False)
            .head(n))

def detect_recurring(df: pd.DataFrame, min_occ=3) -> pd.DataFrame:
    """Heuristic recurring detector: same merchant appears >= min_occ and spacing ~ 25-35 days."""
    d = df.copy()
    d = d.sort_values("date")
    out = []
    for merch, g in d.groupby("description_norm"):
        if len(g) < min_occ:
            continue
        # compute gaps in days
        gaps = g["date"].diff().dt.days.dropna()
        if len(gaps)==0:
            continue
        # recurring monthly-ish
        if (gaps.between(25,35).mean() >= 0.6) or (gaps.between(6,8).mean() >= 0.6):  # weekly-ish
            amt_med = g["amount"].median()
            cat = g["category"].mode().iloc[0] if len(g["category"].mode()) else "Other"
            cadence = "Monthly" if gaps.between(25,35).mean() >= 0.6 else "Weekly"
            next_due = g["date"].max() + pd.Timedelta(days=30 if cadence=="Monthly" else 7)
            out.append({
                "merchant": merch,
                "category": cat,
                "cadence": cadence,
                "typical_amount": float(amt_med),
                "last_seen": g["date"].max().date().isoformat(),
                "next_due_est": next_due.date().isoformat(),
                "occurrences": len(g)
            })
    return pd.DataFrame(out).sort_values(["cadence","occurrences"], ascending=[True,False]) if out else pd.DataFrame(columns=[
        "merchant","category","cadence","typical_amount","last_seen","next_due_est","occurrences"
    ])

def spending_trends(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    m = d.groupby("month", as_index=False).agg(
        total_expenses=("expense_abs","sum"),
        total_income=("amount", lambda s: s[s>0].sum())
    )
    m["net"] = m["total_income"] - m["total_expenses"]
    return m.sort_values("month")

def simple_forecast_net(trends: pd.DataFrame, months_ahead: int = 2) -> pd.DataFrame:
    """Naive forecast: last 3-month mean net."""
    t = trends.copy().sort_values("month")
    if len(t)==0:
        return t
    last_mean = t["net"].tail(3).mean()
    # build next months
    last_p = pd.Period(t["month"].iloc[-1], freq="M")
    fut = []
    for i in range(1, months_ahead+1):
        p = (last_p + i).strftime("%Y-%m")
        fut.append({"month": p, "net_forecast": float(last_mean)})
    return pd.DataFrame(fut)
