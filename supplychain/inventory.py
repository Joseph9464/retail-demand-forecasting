"""Scenario-based multi-period replenishment and chronological policy backtest.

Orders are common across scenarios; inventory/sales recourse is scenario-specific.
Only the first planned order is executed; supply arrives next morning.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

POLICIES=("moving_average","deterministic_lp","stochastic_lp")


def plan(stock, demand, capacity, holding=.15, lost=3., purchase=.4):
    d=np.asarray(demand,float)
    if d.ndim!=3:
        raise ValueError("Expected scenario x horizon x node")
    s,h,n=d.shape
    stock=np.asarray(stock,float); capacity=np.asarray(capacity,float)
    if min(s,h,n)<1 or stock.shape!=(n,) or capacity.shape!=(h,) or any(not np.isfinite(a).all() or np.any(a<0) for a in (d,stock,capacity)):
        raise ValueError("Invalid planning inputs")
    if min(holding,lost,purchase)<=0 or not np.isfinite([holding,lost,purchase]).all():
        raise ValueError("Costs must be finite and positive")
    m=h*n
    # q, then end-of-day inventory and lost sales for each scenario.
    size=m+2*s*m
    c=np.r_[np.full(m,purchase),np.full(s*m,holding/s),np.full(s*m,lost/s)]
    eq=lil_matrix((s*m,size)); rhs=np.empty(s*m)
    bounds=[(0,None)]*(m+s*m)+[(0,float(v)) for v in d.ravel()]
    for a in range(s):
        for t in range(h):
            for j in range(n):
                k=t*n+j; r=a*m+k
                eq[r,k]=-1
                eq[r,m+r]=1
                eq[r,m+s*m+r]=-1
                if t:
                    eq[r,m+r-n]=-1
                rhs[r]=(stock[j] if t==0 else 0)-d[a,t,j]
    ub=lil_matrix((h,size))
    for t in range(h):
        ub[t,t*n:(t+1)*n]=1
    res=linprog(c,A_ub=ub.tocsr(),b_ub=capacity,A_eq=eq.tocsr(),b_eq=rhs,bounds=bounds,method="highs")
    if not res.success:
        raise RuntimeError(f"Planning LP failed: {res.message}")
    q=np.maximum(0,res.x[:m].reshape(h,n))
    if np.any(q.sum(axis=1)>capacity+1e-5) or np.max(np.abs(eq.tocsr()@res.x-rhs))>1e-5:
        raise RuntimeError("Invalid LP solution")
    return q,float(res.fun)


def execute(stock,order,actual):
    available=np.asarray(stock)+np.asarray(order)
    sales=np.minimum(available,actual)
    return available-sales, np.asarray(actual)-sales, sales


def baseline(stock,forecast,cap):
    # Four-week moving average, two days of expected sales as stock target.
    request=np.maximum(0,2*np.asarray(forecast)-stock)
    if request.sum()>cap:
        request*=cap/request.sum()
    return request


def capacity_schedule(t,h,cap,stress):
    # A pre-announced disruption is known to all policies. No future sales known.
    return np.array([cap*(.45 if stress and 20<=k<30 else 1.) for k in range(t,t+h)])


def backtest(arrays,policy,stress,lost=3.,seed=2027):
    points=arrays["point"]; residuals=arrays["residuals"]; actual=arrays["actual"]
    training=arrays["train"]; dates=arrays["dates"]
    cap=float(np.quantile(training.sum(axis=1),.75))
    stock=2*training.mean(axis=0)
    initial=stock.copy()
    rows=[]
    for t,p in enumerate(points):
        caps=capacity_schedule(t,len(p),cap,stress)
        if policy=="moving_average":
            q=baseline(stock,arrays["baseline"][t],caps[0])
        else:
            if policy=="deterministic_lp":
                scenarios=p[None,:,:]
            elif policy=="stochastic_lp":
                # Sample the joint horizon/node residual block, not independent cells.
                idx=np.random.default_rng(seed+t).choice(len(residuals),size=min(8,len(residuals)),replace=False)
                scenarios=np.maximum(0,p[None,:,:]+residuals[idx])
            else:
                raise ValueError("Unknown policy")
            q=plan(stock,scenarios,caps,lost=lost)[0][0]
        if q.sum()>caps[0]+1e-5:
            raise RuntimeError("Supplier capacity violated")
        prev=stock.copy()
        stock,short,sales=execute(stock,q,actual[t])
        if not np.allclose(prev+q,stock+sales) or not np.allclose(sales+short,actual[t]):
            raise RuntimeError("Flow conservation violated")
        cost=.4*q.sum()+.15*stock.sum()+lost*short.sum()
        rows.append({"date":str(dates[t]),"policy":policy,"stress":stress,"lost_penalty":lost,"order":float(q.sum()),"demand":float(actual[t].sum()),"sales":float(sales.sum()),"lost":float(short.sum()),"inventory":float(stock.sum()),"capacity":float(caps[0]),"cost":float(cost)})
    frame=pd.DataFrame(rows)
    summary={"policy":policy,"stress":stress,"lost_penalty":lost,"days":len(frame),"cost":float(frame.cost.sum()),"fill_rate":float(frame.sales.sum()/max(1,frame.demand.sum())),"lost_units":float(frame.lost.sum()),"mean_inventory":float(frame.inventory.mean()),"order_units":float(frame.order.sum()),"initial_inventory":float(initial.sum()),"ending_inventory":float(stock.sum()),"supplier_capacity":cap}
    return summary,frame


def run(path,output):
    output.mkdir(parents=True,exist_ok=True)
    with np.load(path,allow_pickle=False) as arrays:
        summaries=[]; traces=[]
        for lost in (1.5,3.,6.):
            for stress in (False,True):
                for policy in POLICIES:
                    row,trace=backtest(arrays,policy,stress,lost)
                    summaries.append(row);traces.append(trace)
    results={"policies":summaries,"assumptions":{"lead_time_days":1,"holding_cost":.15,"purchase_cost":.4,"lost_sale_penalties":[1.5,3.,6.],"stress":"pre-announced 55% supplier capacity reduction on days 21–30","scenario_count":8,"inventory":"continuous units, lost sales, no backorders or transshipments, no terminal salvage; initial inventory same for all policies"},"limitations":"Historical purchase counts used as demand proxy; modeled network and costs. Single chronological test period, no real-world cost or service guarantee. Future orders common across all scenarios; only first order executed."}
    pd.concat(traces,ignore_index=True).to_csv(output/"inventory_trace.csv",index=False)
    (output/"inventory_metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print("INVENTORY_METRICS "+json.dumps(results,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecasts",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.forecasts,a.output)
