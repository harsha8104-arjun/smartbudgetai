from __future__ import annotations
import pandas as pd
from sklearn.ensemble import IsolationForest

def overspend_alerts(df: pd.DataFrame, budgets: dict, month: str) -> pd.DataFrame:
    """Budget overspend alerts for a selected month."""
    d = df[df["month"]==month].copy()
    spent = d.groupby("category", as_index=False)["expense_abs"].sum()
    rows = []
    for _, r in spent.iterrows():
        cat = r["category"]
        budget = float(budgets.get(cat, 0) or 0)
        if budget > 0 and r["expense_abs"] > budget:
            rows.append({
                "type": "Overspend",
                "month": month,
                "category": cat,
                "spent": float(r["expense_abs"]),
                "budget": budget,
                "delta": float(r["expense_abs"] - budget),
                "message": f"Overspent {cat} by {r['expense_abs']-budget:,.2f}"
            })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["type","month","category","spent","budget","delta","message"])

def anomaly_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """Transaction anomaly detection on expense amounts."""
    d = df[df["is_expense"]].copy()
    if len(d) < 20:
        return pd.DataFrame(columns=["type","date","merchant","category","amount","score","message"])
    X = d[["expense_abs"]].values
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    model.fit(X)
    scores = -model.decision_function(X)  # higher = more anomalous
    flags = model.predict(X)  # -1 anomaly, 1 normal
    d["anomaly_score"] = scores
    d["is_anomaly"] = flags == -1
    a = d[d["is_anomaly"]].sort_values("anomaly_score", ascending=False).head(25)
    out = a.assign(
        type="Unusual transaction",
        merchant=a["description_norm"],
        amount=-a["expense_abs"]
    )[["type","date","merchant","category","amount"]].copy()
    out["score"] = a["anomaly_score"].values
    out["message"] = out.apply(lambda r: f"Unusual spend: {r['merchant']} ({r['category']}) {r['amount']:.2f}", axis=1)
    return out
