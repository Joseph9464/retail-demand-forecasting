"""UCI Online Retail: aggregate public transactions into a fixed daily panel."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
MARKETS = ("United Kingdom", "France", "Germany")
TRAIN_END = "2011-07-31"
START = "2010-12-01"
END = "2011-12-08"  # omit partial final day


def aggregate(frame):
    required = {"InvoiceNo","StockCode","Quantity","InvoiceDate","UnitPrice","Country"}
    if not required.issubset(frame.columns):
        raise ValueError("Unexpected source schema")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame.InvoiceDate).dt.normalize()
    frame["sku"] = frame.StockCode.astype(str).str.strip()
    keep = (frame.Quantity>0)&(frame.UnitPrice>0)&(~frame.InvoiceNo.astype(str).str.upper().str.startswith("C"))&frame.sku.str.fullmatch(r"[0-9]{5}[A-Z]?")&frame.Country.isin(MARKETS)&frame.date.between(START,END)
    sales = frame.loc[keep,["date","Country","sku","Quantity"]]
    past = sales[sales.date<=TRAIN_END]
    # Choose SKUs by training-only volume across markets; stable tie-break.
    ranked = past.groupby("sku").Quantity.sum().reset_index().sort_values(["Quantity","sku"],ascending=[False,True])
    skus = ranked.sku.head(6).tolist()
    if len(skus)!=6:
        raise ValueError("Insufficient training SKUs")
    dates = pd.date_range(START,END)
    index = pd.MultiIndex.from_product([dates,MARKETS,skus],names=["date","market","sku"])
    panel = sales[sales.sku.isin(skus)].groupby(["date","Country","sku"]).Quantity.sum()
    panel.index=panel.index.set_names(index.names)
    out=panel.reindex(index,fill_value=0).rename("sales").reset_index()
    return out, {"markets":list(MARKETS),"skus":skus,"rows_used":int(len(sales)),"selection_cutoff":TRAIN_END}


def acquire(output):
    with urlopen(Request(URL,headers={"User-Agent":"SupplyChainResearch/1.0"}),timeout=120) as response:
        payload=response.read(60_000_001)
    if len(payload)>60_000_000:
        raise ValueError("Archive exceeds size limit")
    with ZipFile(io.BytesIO(payload)) as z:
        books=[i for i in z.infolist() if i.filename.lower().endswith(".xlsx")]
        if len(books)!=1 or books[0].file_size>60_000_000:
            raise ValueError("Unexpected workbook")
        frame=pd.read_excel(io.BytesIO(z.read(books[0])),engine="openpyxl",usecols=["InvoiceNo","StockCode","Quantity","InvoiceDate","UnitPrice","Country"])
    if len(frame)!=541909:
        raise ValueError(f"Unexpected source row count: {len(frame)}")
    panel,meta=aggregate(frame)
    output.mkdir(parents=True,exist_ok=True)
    panel.to_csv(output/"panel.csv",index=False)
    meta.update({"source":URL,"source_page":"https://archive.ics.uci.edu/dataset/352/online+retail","license":"CC BY 4.0","attribution":"Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.","archive_sha256":hashlib.sha256(payload).hexdigest(),"raw_rows":len(frame),"panel_rows":len(panel),"target":"positive recorded purchase quantities; not latent demand","network":"three hypothetical fulfillment markets, not observed warehouses"})
    (output/"provenance.json").write_text(json.dumps(meta,indent=2))
    print("DATA_META "+json.dumps(meta))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    acquire(p.parse_args().output)
