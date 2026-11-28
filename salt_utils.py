"""
salt_utils.py - helper functions shared by the notebook logic and the Streamlit app.

It rebuilds, for ONE (or many) order item(s), exactly the same input features that the notebook
created in Chapter 10, and turns model probabilities into "top-3 suggestions + confidence + review flag".
"""
import os
import numpy as np
import pandas as pd
import joblib

TARGETS = ["PLANT", "SHIPPINGPOINT", "SHIPPINGCONDITION", "CUSTOMERPAYMENTTERMS"]
TARGET_LABELS = {
    "PLANT": "Plant",
    "SHIPPINGPOINT": "Shipping point",
    "SHIPPINGCONDITION": "Shipping condition",
    "CUSTOMERPAYMENTTERMS": "Customer payment terms",
}
RARE = "__RARE__"
HIST_KEYS = ["SOLDTOPARTY", "SHIPTOPARTY", "PAYERPARTY", "PRODUCT", "SOLD_PROD"]
HIST_KEY_LABELS = {"SOLDTOPARTY": "Sold-to customer", "SHIPTOPARTY": "Ship-to customer", "PAYERPARTY": "Payer",
                   "PRODUCT": "Product", "SOLD_PROD": "Sold-to + product"}

# Fields the user (or a CSV row) must provide for one order item
BASE_CAT = ["SALESDOCUMENTTYPE", "SALESORGANIZATION", "DISTRIBUTIONCHANNEL", "BILLINGCOMPANYCODE",
            "TRANSACTIONCURRENCY", "SALESDOCUMENTITEMCATEGORY",
            "SOLD_COUNTRY", "SOLD_REGION", "SHIP_COUNTRY", "SHIP_REGION"]
ORDER_FIELDS = BASE_CAT + ["SOLDTOPARTY", "SHIPTOPARTY", "BILLTOPARTY", "PAYERPARTY", "PRODUCT",
                           "WEEKDAY", "HOUR", "ITEM_NO"]

# most common values in the training data (used only as friendly defaults in the form)
DEFAULTS = {"SALESDOCUMENTTYPE": "ZMUN", "SALESORGANIZATION": "0010", "DISTRIBUTIONCHANNEL": "10",
            "BILLINGCOMPANYCODE": "D011", "TRANSACTIONCURRENCY": "EUR", "SALESDOCUMENTITEMCATEGORY": "ZMUP"}


def load_bundles(art_dir="artifacts"):
    """Load the four saved model bundles (model + history lookup tables + threshold + metrics)."""
    return {t: joblib.load(os.path.join(art_dir, f"{t}_model.joblib")) for t in TARGETS}


def load_geo(art_dir="artifacts"):
    """address-id -> country / region lookups; returns (country list, region list, country -> regions dict)."""
    geo = joblib.load(os.path.join(art_dir, "geo_lookup.joblib"))
    pairs = pd.DataFrame({"country": pd.Series(geo["country"]), "region": pd.Series(geo["region"])}).dropna()
    c2r = pairs.groupby("country")["region"].agg(lambda s: sorted(set(s))).to_dict()
    return sorted(c2r), c2r


def category_options(bundle):
    """Allowed (= seen in training) values of every categorical input, read from the fitted encoder."""
    ct = bundle["pipeline"].named_steps["prep"]
    for name, trans, cols in ct.transformers_:
        if name == "cat":
            return {c: [str(v) for v in cats] for c, cats in zip(cols, trans.categories_)}
    return {}


def history_keys_frame(bundle, key):
    return bundle["hist_tables"][key]


def _col(df, name, default):
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


def build_features(orders, bundle):
    """orders: DataFrame with the ORDER_FIELDS columns -> feature DataFrame in the order the model expects."""
    o = orders.copy()
    for c in BASE_CAT:
        o[c] = o[c].astype(str).replace({"": "UNKNOWN", "nan": "UNKNOWN"})
    for c in ["SOLDTOPARTY", "SHIPTOPARTY", "BILLTOPARTY", "PAYERPARTY", "PRODUCT"]:
        o[c] = o[c].astype(str).str.strip()
    o["SOLD_PROD"] = o["SOLDTOPARTY"] + "|" + o["PRODUCT"]
    X = pd.DataFrame(index=o.index)
    for c in BASE_CAT:
        X[c] = o[c]
    X["SHIP_EQ_SOLD"] = (o["SHIPTOPARTY"] == o["SOLDTOPARTY"]).astype("int8")
    X["BILL_EQ_SOLD"] = (o["BILLTOPARTY"] == o["SOLDTOPARTY"]).astype("int8")
    X["PAYER_EQ_SOLD"] = (o["PAYERPARTY"] == o["SOLDTOPARTY"]).astype("int8")
    X["WEEKDAY"] = pd.to_numeric(o["WEEKDAY"]).astype("int8")
    X["HOUR"] = pd.to_numeric(o["HOUR"]).astype("int16")
    X["ITEM_NO"] = pd.to_numeric(o["ITEM_NO"]).astype("int32")
    for key in HIST_KEYS:
        tab = bundle["hist_tables"][key]
        X[f"H_{key}_top"] = o[key].map(tab["top"]).fillna("NONE")
        X[f"H_{key}_share"] = o[key].map(tab["share"]).fillna(0.0).astype("float64")
        X[f"H_{key}_logn"] = np.log1p(o[key].map(tab["total"]).fillna(0).astype("float64"))
    cat_cols = bundle["cat_cols"]
    X[cat_cols] = X[cat_cols].astype(object)
    return X[bundle["features"]]


def suggest(bundle, orders, k=3):
    """Return, per order row, a dict with the top-k (class, probability) list, confidence and a review decision."""
    X = build_features(orders, bundle)
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(X)
    classes = np.asarray(pipe.classes_, dtype=object)
    thr = bundle.get("confidence_threshold")
    results = []
    for i in range(len(X)):
        order = np.argsort(-proba[i])[:k]
        top = [(str(classes[j]), float(proba[i, j])) for j in order]
        conf = top[0][1]
        tm = bundle.get("test_metrics", {})
        acc, top3 = tm.get("accuracy"), tm.get("top3_accuracy")
        if top[0][0] == RARE:
            status, reason = "review", "The model expects an unusual / rare value - please enter it manually."
        elif thr is None:
            status = "review"
            reason = ("This field was right about %.0f%% of the time in testing - below the 98%% goal for automatic suggestions - so a person "
                      "should confirm it; the correct value was among the top 3 in %.0f%% of cases." % (acc * 100, top3 * 100)
                      if acc else "This field is not reliable enough to suggest automatically - please confirm one of the suggestions.")
        elif conf < thr:
            status, reason = "review", f"Confidence {conf:.0%} is below the threshold {thr:.0%} - please check."
        elif thr <= 0.10:
            status = "ok"
            reason = ("Accurate enough at any confidence level in testing (about %.1f%% correct), so it can be suggested directly." % (acc * 100)
                      if acc else "Accurate enough at any confidence level in testing.")
        else:
            status, reason = "ok", f"Confidence {conf:.0%} is above the threshold {thr:.0%}."
        results.append({"top": top, "confidence": conf, "status": status, "reason": reason})
    return results


def history_evidence(bundle, order_row):
    """What did the history lookups say for this order? (one row per key)"""
    rows = []
    o = {k: str(order_row[k]).strip() for k in ["SOLDTOPARTY", "SHIPTOPARTY", "PAYERPARTY", "PRODUCT"]}
    o["SOLD_PROD"] = o["SOLDTOPARTY"] + "|" + o["PRODUCT"]
    for key in HIST_KEYS:
        tab = bundle["hist_tables"][key]
        if o[key] in tab.index:
            r = tab.loc[o[key]]
            rows.append({"History of": HIST_KEY_LABELS[key], "Most frequent past value": str(r["top"]),
                         "Share of past orders": float(r["share"]), "Past order items": int(r["total"])})
        else:
            rows.append({"History of": HIST_KEY_LABELS[key], "Most frequent past value": "- (never seen)",
                         "Share of past orders": np.nan, "Past order items": 0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- v2 additions
def load_customer_geo(art_dir="artifacts"):
    """customer number -> (country, region), the most common value seen in the data (may be empty)."""
    path = os.path.join(art_dir, "customer_geo.joblib")
    return joblib.load(path) if os.path.exists(path) else {}


def customer_info(bundle, customer):
    """(number of past order items, has history?) of a sold-to customer."""
    tab = bundle["hist_tables"]["SOLDTOPARTY"]
    customer = str(customer).strip()
    if customer in tab.index:
        return int(tab.loc[customer, "total"]), True
    return 0, False


def product_info(bundle, product):
    tab = bundle["hist_tables"]["PRODUCT"]
    product = str(product).strip()
    if product in tab.index:
        return int(tab.loc[product, "total"]), True
    return 0, False


BATCH_REQUIRED = ["SOLDTOPARTY", "PRODUCT"]
BATCH_OPTIONAL = ["SHIPTOPARTY", "PAYERPARTY", "BILLTOPARTY", "SALESDOCUMENTTYPE", "SALESORGANIZATION",
                  "DISTRIBUTIONCHANNEL", "BILLINGCOMPANYCODE", "TRANSACTIONCURRENCY", "SALESDOCUMENTITEMCATEGORY",
                  "SOLD_COUNTRY", "SOLD_REGION", "SHIP_COUNTRY", "SHIP_REGION", "WEEKDAY", "HOUR", "ITEM_NO"]


def prepare_orders(df, customer_geo=None, now=None):
    """Turn a user table (at least SOLDTOPARTY and PRODUCT) into the full set of ORDER_FIELDS, filling sensible defaults."""
    import datetime
    now = now or datetime.datetime.now()
    o = df.copy()
    for c in o.columns:
        o[c] = o[c].astype(str).str.strip()
    missing = [c for c in BATCH_REQUIRED if c not in o.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    for c in ["SHIPTOPARTY", "PAYERPARTY", "BILLTOPARTY"]:
        if c not in o.columns:
            o[c] = o["SOLDTOPARTY"]
        o[c] = o[c].where(~o[c].isin(["", "nan"]), o["SOLDTOPARTY"])
    for c, v in DEFAULTS.items():
        if c not in o.columns:
            o[c] = v
    cg = customer_geo or {}
    for who, key in [("SOLD", "SOLDTOPARTY"), ("SHIP", "SHIPTOPARTY")]:
        for part, idx in [("COUNTRY", 0), ("REGION", 1)]:
            col = f"{who}_{part}"
            if col not in o.columns:
                o[col] = o[key].map(lambda k, i=idx: cg.get(k, ("UNKNOWN", "UNKNOWN"))[i])
    if "WEEKDAY" not in o.columns:
        o["WEEKDAY"] = now.weekday()
    if "HOUR" not in o.columns:
        o["HOUR"] = now.hour
    if "ITEM_NO" not in o.columns:
        o["ITEM_NO"] = 10
    return o[ORDER_FIELDS]


def suggest_frame(bundle, orders, k=3):
    """Vectorised top-k suggestions for many rows -> DataFrame (top1/top2/top3, conf1/conf2/conf3, status)."""
    X = build_features(orders, bundle)
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(X)
    classes = np.asarray(pipe.classes_, dtype=object)
    k = min(k, proba.shape[1])
    order = np.argsort(-proba, axis=1)[:, :k]
    rows = np.arange(len(proba))[:, None]
    top, conf = classes[order], proba[rows, order]
    thr = bundle.get("confidence_threshold")
    status = np.where(top[:, 0] == RARE, "review",
                      np.where(thr is None, "review", np.where(conf[:, 0] < (thr or 0), "review", "ok")))
    out = pd.DataFrame(index=orders.index)
    for j in range(k):
        out[f"top{j + 1}"] = top[:, j]
        out[f"conf{j + 1}"] = conf[:, j]
    out["status"] = status
    return out
