"""Builds artifacts/customer_geo.joblib (customer number -> most common country/region) from the SALT parquet files.
Run once, in a folder that contains JoinedTables_train.parquet, JoinedTables_test.parquet and artifacts/geo_lookup.joblib:
    python tools/build_customer_geo.py
"""
import pandas as pd, joblib
geo = joblib.load("artifacts/geo_lookup.joblib")
d = pd.concat([pd.read_parquet("JoinedTables_train.parquet"), pd.read_parquet("JoinedTables_test.parquet")])
out = {}
for cust, addr in [("SOLDTOPARTY", "ADDRESSID_SOLDTOPARTY"), ("SHIPTOPARTY", "ADDRESSID_SHIPTOPARTY")]:
    x = d[[cust, addr]].drop_duplicates()
    x = x.assign(c=x[addr].map(geo["country"]), r=x[addr].map(geo["region"])).dropna(subset=["c"])
    g = x.groupby(cust).agg(c=("c", lambda s: s.mode().iat[0]), r=("r", lambda s: s.mode().iat[0]))
    for k, c, r in zip(g.index, g.c, g.r):
        out.setdefault(k, (c, r))
joblib.dump(out, "artifacts/customer_geo.joblib", compress=3)
print(len(out), "customers saved")
