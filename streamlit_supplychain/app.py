"""Portfolio demo. No training, private data, or external API calls at startup."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from supplychain.inventory import plan

st.set_page_config(page_title="Autonomous Supply Chain Optimization",layout="wide")
st.title("Autonomous Supply Chain Optimization")
st.caption("Research prototype · probabilistic demand forecasting · multi-market replenishment")
st.info("Historical recorded purchases are a demand proxy; warehouses, costs and supplier capacity are hypothetical. This is not a live operational system.")
a,b,c=st.tabs(["Forecast intelligence","Inventory planner","Policy evaluation"])
with a:
    st.subheader("Historical Favorita research")
    legacy=ROOT/"reports"/"model_comparison.csv"
    if legacy.exists():
        df=pd.read_csv(legacy)
        sub=df[df.granularity=="lightgbm_full_population"].groupby("model").rmsle.mean()
        st.dataframe(sub.rename("Mean RMSLE").to_frame())
        st.caption("Previously committed Favorita results, not rerun by the new UCI workflow. These metrics use a different dataset and must not be compared directly to UCI.")
    st.subheader("UCI Online Retail evaluation")
    p=ROOT/"demo_supplychain"/"forecast_metrics.json"
    if p.exists():
        r=json.loads(p.read_text())
        st.write("Selected on August validation:",r["selected"])
        st.dataframe(pd.DataFrame(r["test"]).T)
        st.metric("Empirical P10–P90 coverage",f'{r["probabilistic"]["coverage_80"]:.1%}')
        st.caption(r["limitations"])
        f=ROOT/"demo_supplychain"/"daily_forecasts.csv"
        if f.exists():
            df=pd.read_csv(f,dtype={"sku":str})
            market=st.selectbox("Market",sorted(df.market.unique()))
            m=df[df.market==market]
            sku=st.selectbox("SKU",sorted(m.sku.unique()))
            st.line_chart(m[m.sku==sku].set_index("date")[["actual","point","p10","p90"]])
    else:
        st.info("New evaluation results will appear after verified CI artifacts are published.")
with b:
    st.subheader("Interactive stochastic replenishment")
    st.caption("Illustrative forecasts for three warehouses, one product and seven days. Orders arrive the next morning.")
    cap=st.slider("Shared supplier units per day",10,200,75)
    shock=st.slider("Demand uncertainty (%)",0,100,35)
    stock=st.slider("Initial units per warehouse",0,80,10)
    lost=st.slider("Lost sale penalty per unit",1.,8.,3.,.5)
    mode=st.radio("Planning mode",["Deterministic","Scenario-based"],horizontal=True)
    base=np.array([[25.,18.,30.]]*7)
    factors=np.array([1-shock/100,1.,1+shock/100])
    demand=base[None,:,:] if mode=="Deterministic" else factors[:,None,None]*base[None,:,:]
    q,cost=plan(np.full(3,stock),demand,np.full(7,cap),lost=lost)
    st.metric("Expected modeled cost",f"{cost:,.2f}")
    st.dataframe(pd.DataFrame(q,columns=["Warehouse A","Warehouse B","Warehouse C"],index=range(1,8)),use_container_width=True)
    st.bar_chart(pd.DataFrame({"Planned orders":q.sum(axis=1),"Capacity":np.full(7,cap)}))
    st.caption("Scenario orders are shared across all demand paths; only the first order is executed in rolling deployment. Fractional units are a research relaxation.")
with c:
    st.subheader("Rolling inventory backtests")
    p=ROOT/"demo_supplychain"/"inventory_metrics.json"
    if p.exists():
        r=json.loads(p.read_text())
        df=pd.DataFrame(r["policies"])
        stress=st.checkbox("Supplier disruption")
        penalty=st.selectbox("Lost-sale penalty",sorted(df.lost_penalty.unique()),index=1)
        subset=df[(df.stress==stress)&(df.lost_penalty==penalty)]
        st.dataframe(subset[["policy","cost","fill_rate","lost_units","mean_inventory"]],hide_index=True)
        st.bar_chart(subset.set_index("policy")["cost"])
        st.caption(r["limitations"])
    else:
        st.info("No new measured policy results have been published yet.")
st.markdown("[Source code](https://github.com/Joseph9464/retail-demand-forecasting/tree/portfolio-ai-2027) · [UCI Online Retail data (CC BY 4.0)](https://archive.ics.uci.edu/dataset/352/online+retail)")
