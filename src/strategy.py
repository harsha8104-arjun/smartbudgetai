from __future__ import annotations
import pandas as pd

def suggest_actions(trends: pd.DataFrame, risk: str, goal: str) -> list[str]:
    """Simple rule-based recommendations."""
    recs = []
    if len(trends) == 0:
        return ["Upload data to get recommendations."]
    last = trends.sort_values("month").iloc[-1]
    exp = float(last.get("total_expenses", 0))
    inc = float(last.get("total_income", 0))
    net = float(last.get("net", 0))

    if inc > 0 and exp/inc > 0.85:
        recs.append("Spending is high relative to income (over 85%). Consider cutting 1–2 discretionary categories this month.")
    if net < 0:
        recs.append("Your last month is cashflow negative. Prioritize essentials, pause non-critical subscriptions, and build a 1-month buffer.")
    else:
        recs.append(f"You have a positive surplus. Consider auto-transferring part of it to savings to stay consistent.")

    # savings/investing split
    if risk == "Low":
        recs.append("Low risk: keep 3–6 months expenses in a high-yield savings / liquid fund; invest remainder gradually.")
    elif risk == "Medium":
        recs.append("Medium risk: build emergency fund, then consider broad index funds + some bonds for stability.")
    else:
        recs.append("High risk: after emergency fund, consider higher equity exposure; avoid concentrating in a single stock.")

    # goal-specific
    if "debt" in goal.lower():
        recs.append("Debt payoff: target highest-interest debt first (avalanche). Auto-pay minimums to avoid late fees.")
    if "house" in goal.lower() or "car" in goal.lower():
        recs.append("Major purchase: keep the goal amount in lower-volatility options; avoid market risk close to purchase date.")
    if "retire" in goal.lower():
        recs.append("Retirement: prioritize tax-advantaged accounts (if available) and consistent monthly contributions.")

    return recs

def simulate_auto_transfer(trends: pd.DataFrame, transfer_rate: float = 0.5, min_buffer: float = 200.0) -> pd.DataFrame:
    """Simulate moving surplus funds to savings if net > buffer."""
    t = trends.sort_values("month").copy()
    rows = []
    savings = 0.0
    for _, r in t.iterrows():
        net = float(r.get("net", 0))
        if net > min_buffer:
            move = (net - min_buffer) * transfer_rate
        else:
            move = 0.0
        savings += move
        rows.append({
            "month": r["month"],
            "net": net,
            "auto_transfer": move,
            "savings_balance_sim": savings
        })
    return pd.DataFrame(rows)
