import streamlit as st
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import plotly.express as px

from src.ingestion import read_upload
from src.categorization import load_config, save_config, categorize, add_override
from src.insights import monthly_summary, top_merchants, detect_recurring, spending_trends, simple_forecast_net
from src.alerts import overspend_alerts, anomaly_alerts
from src.strategy import suggest_actions, simulate_auto_transfer
from src.utils import money
from src.rag_store import build_rag_index, query_rag, summarize_df_for_prompt
from src.groq_client import groq_chat

st.set_page_config(page_title="Smart AI Budget Assistant", layout="wide")

st.title("💸 Smart AI Budget Assistant")
st.caption("Upload your expense document (CSV/XLSX). Get dashboard, insights, alerts, and auto-savings simulation.")

cfg = load_config()
default_budgets = cfg.get("default_budgets_monthly", {})

with st.sidebar:
    st.header("Upload")
    uploaded = st.file_uploader("Upload CSV/XLSX (your transactions document)", type=["csv","xlsx","xls"])
    st.divider()
    st.header("Preferences")
    risk = st.selectbox("Risk level (for suggestions)", ["Low","Medium","High"], index=1)
    goal = st.text_input("Your main financial goal", value="Build emergency fund")
    st.divider()
    st.header("Budget (monthly)")
    budgets = {}
    cats = list(default_budgets.keys())
    for c in cats:
        budgets[c] = st.number_input(f"{c}", min_value=0.0, value=float(default_budgets.get(c, 0.0)), step=10.0)
    st.caption("Tip: Add/adjust budgets in `data/user_config.json` too.")

if not uploaded:
    st.info("Upload a file to begin. You can try the sample: `data/sample_transactions.csv`")
    st.stop()

try:
    raw_df, mapping = read_upload(uploaded)
except Exception as e:
    st.error(str(e))
    st.stop()

df = categorize(raw_df, cfg)

# header stats
col1, col2, col3, col4 = st.columns(4)
total_exp = df["expense_abs"].sum()
total_inc = df.loc[df["amount"]>0, "amount"].sum()
net = total_inc - total_exp
col1.metric("Total Expenses", money(total_exp))
col2.metric("Total Income", money(total_inc))
col3.metric("Net (Income - Expenses)", money(net))
col4.metric("Transactions", f"{len(df):,}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📤 Data", "📊 Dashboard", "🧠 Insights", "🚨 Alerts", "🎯 Goals & Automation", "🤖 Ask AI (RAG + Groq)"])

with tab1:
    st.subheader("Column mapping detected")
    st.json(mapping)
    st.subheader("Cleaned preview")
    st.dataframe(df.head(50), use_container_width=True)
    st.download_button("Download cleaned CSV", df.to_csv(index=False).encode("utf-8"), file_name="cleaned_transactions.csv", mime="text/csv")

    st.markdown("### Teach the app (optional)")
    st.caption("If a merchant is mis-categorized, add an override keyword. Example: 'AMAZON' → 'Shopping'")
    c1, c2 = st.columns([2,2])
    with c1:
        kw = st.text_input("Merchant keyword (case-insensitive)", value="")
    with c2:
        new_cat = st.text_input("Category name", value="")
    if st.button("Save override"):
        if kw.strip() and new_cat.strip():
            cfg.setdefault("category_overrides", {})[kw.strip()] = new_cat.strip()
            save_config(cfg)
            st.success("Saved. Re-upload (or refresh) to apply overrides.")
        else:
            st.warning("Enter both keyword and category.")

with tab2:
    st.subheader("Monthly Trend")
    trends = spending_trends(df)
    if len(trends):
        fig = px.line(trends, x="month", y=["total_expenses","total_income","net"], markers=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data for monthly trend.")

    st.subheader("Spending by Category")
    by_cat = df[df["is_expense"]].groupby("category", as_index=False)["expense_abs"].sum().sort_values("expense_abs", ascending=False)
    fig2 = px.bar(by_cat, x="category", y="expense_abs")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top Merchants")
    st.dataframe(top_merchants(df, n=10), use_container_width=True)

with tab3:
    st.subheader("Recurring bills / subscriptions (estimated)")
    rec = detect_recurring(df, min_occ=3)
    st.dataframe(rec, use_container_width=True)

    st.subheader("Monthly Summary Table")
    ms = monthly_summary(df)
    st.dataframe(ms, use_container_width=True)

    st.subheader("Next months net forecast (simple)")
    fc = simple_forecast_net(trends, months_ahead=2)
    if len(fc):
        st.dataframe(fc, use_container_width=True)
    else:
        st.info("Not enough history for forecast.")

with tab4:
    st.subheader("Overspending alerts")
    month_options = sorted(df["month"].unique())
    sel_month = st.selectbox("Select month", month_options, index=len(month_options)-1)
    over = overspend_alerts(df, budgets, sel_month)
    st.dataframe(over, use_container_width=True)

    st.subheader("Unusual transaction alerts (AI anomaly detection)")
    anom = anomaly_alerts(df)
    st.dataframe(anom, use_container_width=True)

    # Export alerts
    alerts_export = pd.concat([
        over.assign(section="overspend"),
        anom.assign(section="anomaly")
    ], ignore_index=True, sort=False)
    st.download_button("Download alerts report CSV",
                       alerts_export.to_csv(index=False).encode("utf-8"),
                       file_name="alerts_report.csv",
                       mime="text/csv")

with tab5:
    st.subheader("Personalized saving / investing suggestions")
    recs = suggest_actions(trends, risk=risk, goal=goal)
    for r in recs:
        st.write("✅ ", r)

    st.subheader("Auto-transfer (surplus → savings) simulation")
    c1, c2, c3 = st.columns(3)
    with c1:
        transfer_rate = st.slider("Transfer rate of surplus", 0.0, 1.0, 0.5, 0.05)
    with c2:
        min_buffer = st.number_input("Keep at least this buffer each month", min_value=0.0, value=200.0, step=50.0)
    with c3:
        st.caption("This is a simulation (no real bank transfer).")

    sim = simulate_auto_transfer(trends, transfer_rate=transfer_rate, min_buffer=min_buffer)
    st.dataframe(sim, use_container_width=True)
    if len(sim):
        fig = px.line(sim, x="month", y=["net","auto_transfer","savings_balance_sim"], markers=True)
        st.plotly_chart(fig, use_container_width=True)

    st.success("Tip: To make this a true 'agent' (SharePoint + bank APIs), we can integrate Graph API + banking aggregator APIs.")


with tab6:
    st.subheader("Ask questions about your transactions (RAG + Groq)")
    st.caption("Your full dataset stays in the app. We retrieve only the most relevant transaction chunks and send those to Groq for answering.")

    with st.expander("Setup: Groq API key", expanded=False):
        st.markdown("""
1) Create a Groq API key in your Groq account
2) Set it in your terminal before running Streamlit:

**Windows (PowerShell)**
```powershell
$env:GROQ_API_KEY="YOUR_KEY"
```
**macOS/Linux**
```bash
export GROQ_API_KEY="YOUR_KEY"
```

Optional (choose model):
```bash
export GROQ_MODEL="llama-3.1-70b-versatile"
```
""")

    # Build index (cache so it doesn't re-embed every rerun)
    @st.cache_resource
    def _cached_index(df_):
        return build_rag_index(df_)

    rag = _cached_index(df)

    q = st.text_input("Ask anything (examples: 'Why did I overspend in December?', 'List my recurring bills', 'How much did I spend on Uber last month?')")
    k = st.slider("How many relevant chunks to retrieve", 3, 20, 8)

    if st.button("Ask Groq"):
        if not q.strip():
            st.warning("Type a question first.")
        else:
            retrieved = query_rag(rag, q, k=k)
            ctx_chunks = [t for (t, meta, score) in retrieved]

            system = (
                "You are a financial assistant. Use the provided transaction context to answer accurately. "
                "If the context is insufficient, say what is missing and suggest how to find it. "
                "Be specific with months, merchants, and amounts. Keep the answer structured."
            )

            # Add a small overall summary too
            summary = summarize_df_for_prompt(df)
            user = f"Dataset summary:\n{summary}\n\nQuestion: {q}"

            try:
                ans = groq_chat(system=system, user=user, context_chunks=ctx_chunks)
                st.markdown("### Answer")
                st.write(ans)
            except Exception as e:
                st.error(str(e))

            st.markdown("### Retrieved context (for transparency)")
            show = st.checkbox("Show retrieved chunks", value=False)
            if show:
                for i, (t, meta, score) in enumerate(retrieved, start=1):
                    st.write(f"**{i}. score={score:.3f}** — {t}")
