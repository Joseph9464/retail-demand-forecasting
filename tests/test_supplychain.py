import numpy as np
import pandas as pd
from supplychain.forecast import design, scenario_bank, origins, pinball
from supplychain.inventory import plan, execute, baseline, capacity_schedule, backtest
from supplychain.data import aggregate

def test_causal_design_and_seasonal_alignment():
    x=np.arange(35,dtype=float)[:,None]
    features,s,a=design(x,"2011-07-31",[("France","12345")])
    assert np.array_equal(s[:,0],np.arange(28,35))
    assert np.allclose(a,x[-28:].mean())
    assert features.shape[0]==7

def test_origins_do_not_cross_cutoffs():
    dates=pd.date_range("2011-01-01","2011-03-31")
    ix=origins(dates,pd.Timestamp("2011-02-01"),pd.Timestamp("2011-02-28"))
    assert all(dates[i]>=pd.Timestamp("2011-02-01") and dates[i+7]<=pd.Timestamp("2011-02-28") for i in ix)

def test_joint_scenario_and_pinball():
    p=np.array([[5.,8.]])
    r=np.array([[[1.,-10.]], [[-3.,2.]]])
    assert np.array_equal(scenario_bank(p,r),[[[6.,0.]],[[2.,10.]]])
    assert pinball(np.array([2.]),np.array([1.]),.9)==.9

def test_single_period_capacity_and_cost():
    q,c=plan([0.],np.array([[[10.]]]),[6.])
    assert np.allclose(q,[[6.]])
    assert np.isclose(c,6*.4+4*3)

def test_shared_order_under_uncertainty():
    q,c=plan([0.],np.array([[[0.]],[[10.]]]),[20.])
    assert np.allclose(q,[[10.]])
    assert np.isclose(c,10*.4+10*.15/2)

def test_multiperiod_inventory_conservation():
    q,c=plan([0.],np.array([[[0.],[8.]]]),[5.,3.])
    assert np.allclose(q,[[5.],[3.]])
    stock,lost,sales=execute([0.],q[0],[0.])
    stock,lost,sales=execute(stock,q[1],[8.])
    assert np.allclose(stock,0) and np.allclose(lost,0)

def test_baseline_and_disruption():
    q=baseline(np.zeros(2),np.array([5.,10.]),6.)
    assert np.isclose(q.sum(),6.)
    assert np.allclose(capacity_schedule(19,3,100,True),[100,45,45])

def test_backtest_reproducibility_and_accounting():
    rng=np.random.default_rng(42)
    a={"point":np.full((3,7,2),3.),"residuals":rng.normal(size=(8,7,2)),"actual":np.array([[2.,5.],[4.,0.],[1.,2.]]),"baseline":np.full((3,2),3.),"train":np.full((28,2),3.),"dates":np.array(["2011-10-01","2011-10-02","2011-10-03"])}
    s,t=backtest(a,"stochastic_lp",False)
    s2,t2=backtest(a,"stochastic_lp",False)
    assert s==s2
    assert np.allclose(t.sales+t.lost,t.demand)
    assert np.all(t.order<=t.capacity+1e-5)
    assert 0<=s["fill_rate"]<=1

def test_selection_uses_training_only():
    rows=[]
    for i in range(6):
        rows.append({"InvoiceNo":"1","StockCode":str(10000+i),"Quantity":10,"InvoiceDate":"2011-01-01","UnitPrice":1,"Country":"France"})
    rows.append({"InvoiceNo":"2","StockCode":"99999","Quantity":100000,"InvoiceDate":"2011-10-01","UnitPrice":1,"Country":"France"})
    panel,meta=aggregate(pd.DataFrame(rows))
    assert "99999" not in meta["skus"]
    assert len(meta["skus"])==6 and panel.sales.sum()==60
