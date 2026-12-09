"""Direct seven-day forecasts; chronological selection and joint residual scenarios."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

H=7
TRAIN_END=pd.Timestamp("2011-07-31")
VALID_END=pd.Timestamp("2011-08-31")
CAL_END=pd.Timestamp("2011-09-30")
SEED=2027


def panel_arrays(path):
    frame=pd.read_csv(path,parse_dates=["date"],dtype={"sku":str})
    if frame.duplicated(["date","market","sku"]).any():
        raise ValueError("Duplicate panel keys")
    wide=frame.pivot(index="date",columns=["market","sku"],values="sales").sort_index().sort_index(axis=1)
    if wide.isna().any().any() or (wide.to_numpy()<0).any() or not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Incomplete or invalid sales panel")
    if not wide.index.equals(pd.date_range(wide.index[0],wide.index[-1])):
        raise ValueError("Non-contiguous daily panel")
    return wide.index, list(wide.columns), wide.to_numpy(dtype=float)


def design(history, date, nodes):
    """History ends at the origin; targets begin tomorrow."""
    history=np.asarray(history,float)
    if len(history)<28 or history.shape[1]!=len(nodes):
        raise ValueError("Expected 28 or more observed days")
    x=[]; seasonal=[]; average=[]
    markets={s:i for i,s in enumerate(sorted(set(a for a,b in nodes)))}
    skus={s:i for i,s in enumerate(sorted(set(b for a,b in nodes)))}
    for h in range(1,H+1):
        target=pd.Timestamp(date)+pd.Timedelta(days=h)
        for j,(market,sku) in enumerate(nodes):
            v=history[:,j]
            same=v[-8+h]
            avg=v[-28:].mean()
            x.append([markets[market],skus[sku],h,target.dayofweek,target.month,target.day,
                      v[-1],v[-7],v[-14],v[-28],v[-7:].mean(),avg,v[-28:].std(),same,
                      np.mean(v[-28:]==0),np.mean(v[-28:][(np.arange(28)-27-h)%7==0])])
            seasonal.append(same); average.append(avg)
    return np.asarray(x),np.asarray(seasonal).reshape(H,-1),np.asarray(average).reshape(H,-1)


def origins(dates,start,end):
    return [t for t in range(27,len(dates)-H) if dates[t]>=start and dates[t+H]<=end]


def pinball(y,p,q):
    e=y-p
    return float(np.mean(np.maximum(q*e,(q-1)*e)))


def metrics(y,p,scale):
    e=p-y
    return {"MAE":float(np.abs(e).mean()),"RMSE":float(np.sqrt(np.mean(e**2))),
            "WAPE":float(np.abs(e).sum()/max(1,y.sum())),
            "scaled_MAE":float(np.mean(np.abs(e)/scale)),
            "bias":float(e.mean())}


def scenario_bank(point,residuals):
    return np.maximum(0,np.asarray(point)[None,:,:]+np.asarray(residuals))


def run(path,output):
    dates,nodes,y=panel_arrays(path)
    fit=origins(dates,dates[0],TRAIN_END)
    validation=origins(dates,TRAIN_END+pd.Timedelta(days=1),VALID_END)
    calibration=origins(dates,VALID_END+pd.Timedelta(days=1),CAL_END)
    test=origins(dates,CAL_END,CAL_END+pd.Timedelta(days=100))
    if min(map(len,(fit,validation,calibration,test)))<10:
        raise ValueError("Insufficient chronological windows")
    scale=np.maximum(1,y[dates<=TRAIN_END].mean(axis=0))
    def row(t):
        return design(y[:t+1],dates[t],nodes)
    x=np.concatenate([row(t)[0] for t in fit])
    target=np.concatenate([y[t+1:t+H+1].ravel() for t in fit])
    model=HistGradientBoostingRegressor(loss="poisson",max_iter=150,max_leaf_nodes=31,l2_regularization=2,random_state=SEED)
    model.fit(x,target)
    def predict(t):
        x,s,a=row(t)
        return {"seasonal_naive":s,"moving_average":a,"hist_gradient_boosting":np.maximum(0,model.predict(x)).reshape(H,-1)}
    vy=np.stack([y[t+1:t+H+1] for t in validation])
    vp=[predict(t) for t in validation]
    scores={name:metrics(vy,np.stack([p[name] for p in vp]),scale) for name in vp[0]}
    selected=min(scores,key=lambda k:scores[k]["scaled_MAE"])
    residuals=np.stack([y[t+1:t+H+1]-predict(t)[selected] for t in calibration])
    yp=np.stack([y[t+1:t+H+1] for t in test])
    tp=[predict(t) for t in test]
    predictions=np.stack([p[selected] for p in tp])
    scenarios=np.stack([scenario_bank(p,residuals) for p in predictions])
    q10,q50,q90=np.quantile(scenarios,[.1,.5,.9],axis=1)
    report={"selected":selected,"validation":scores,"test":{name:metrics(yp,np.stack([p[name] for p in tp]),scale) for name in tp[0]},
            "probabilistic":{"coverage_80":float(np.mean((yp>=q10)&(yp<=q90))),"mean_width":float(np.mean(q90-q10)),
            "pinball_p10":pinball(yp,q10,.1),"pinball_p50":pinball(yp,q50,.5),"pinball_p90":pinball(yp,q90,.9)},
            "train_origins":len(fit),"validation_origins":len(validation),"calibration_origins":len(calibration),"test_origins":len(test),
            "test_target_start":str(dates[test[0]+1].date()),"test_target_end":str(dates[test[-1]+H].date()),
            "nodes":len(nodes),"horizon":H,"limitations":"Recorded purchases proxy demand; overlapping windows and empirical residual scenarios do not imply exchangeable coverage. Models frozen before holdout."}
    output.mkdir(parents=True,exist_ok=True)
    (output/"forecast_metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(output/"forecast_arrays.npz",point=predictions,residuals=residuals,actual=y[np.array(test)+1],baseline=np.stack([p["moving_average"][0] for p in tp]),train=y[dates<=TRAIN_END],dates=np.array([str(dates[t+1].date()) for t in test]),nodes=np.array(nodes,dtype=str))
    records=[]
    for i,t in enumerate(test):
        for j,(market,sku) in enumerate(nodes):
            records.append({"date":str(dates[t+1].date()),"market":market,"sku":sku,"actual":yp[i,0,j],"point":predictions[i,0,j],"p10":q10[i,0,j],"p50":q50[i,0,j],"p90":q90[i,0,j]})
    pd.DataFrame(records).to_csv(output/"daily_forecasts.csv",index=False)
    print("FORECAST_METRICS "+json.dumps(report,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.panel,a.output)
