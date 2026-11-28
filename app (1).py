"""SAP Sales Order Entry Assistant - Streamlit prototype (decision support, NOT connected to SAP)."""
import io
import os
import json
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import salt_utils as su

st.set_page_config(page_title="SAP Sales Order Entry Assistant", page_icon="🧾", layout="wide",
                   initial_sidebar_state="expanded")

ACCESS_DATE = "November 2026"
CITATION = ("Klein, T., Biehl, C., Costa, M., Sres, A., Kolk, J., & Hoffart, J. (2024). "
            "SALT: Sales Autocompletion Linked Business Tables Dataset. NeurIPS 2024 Table Representation Learning Workshop. "
            "https://huggingface.co/datasets/SAP/SALT (licence CC-BY-NC-SA 4.0)")

# Baselines on the TEST period (Jul-Dec 2020), copied from notebook Chapter 17: (accuracy, macro-F1, top-3)
BASELINES = {
    "PLANT": {"Global majority": (0.5830, 0.0246, 0.6603), "Customer history": (0.7572, 0.4171, 0.9122),
              "Customer + product history": (0.8190, 0.5813, 0.9136)},
    "SHIPPINGPOINT": {"Global majority": (0.4774, 0.0129, 0.6054), "Customer history": (0.6707, 0.3368, 0.8620),
                      "Customer + product history": (0.7883, 0.6022, 0.8794)},
    "SHIPPINGCONDITION": {"Global majority": (0.3577, 0.0188, 0.6955), "Customer history": (0.5649, 0.2970, 0.8398),
                          "Customer + product history": (0.6378, 0.4954, 0.8371)},
    "CUSTOMERPAYMENTTERMS": {"Global majority": (0.2250, 0.0042, 0.5397), "Customer history": (0.7942, 0.6850, 0.9512),
                             "Customer + product history": (0.8071, 0.7144, 0.9378)},
}


def best_baseline(t):
    """best value per metric over the three baselines (same definition as the notebook's comparison table)"""
    v = np.array(list(BASELINES[t].values()))
    return tuple(v.max(axis=0))


# Confidence vs coverage on the VALIDATION period (notebook Chapter 16): threshold -> (coverage %, accuracy of accepted %)
TRADEOFF_VAL = {
    "PLANT": {0.3: (99.7, 99.7), 0.5: (99.7, 99.7), 0.7: (99.7, 99.8), 0.8: (99.7, 99.8), 0.9: (99.6, 99.8)},
    "SHIPPINGPOINT": {0.3: (99.9, 98.5), 0.5: (99.8, 98.5), 0.7: (99.6, 98.7), 0.8: (99.3, 98.9), 0.9: (98.6, 99.0)},
    "SHIPPINGCONDITION": {0.3: (100.0, 71.2), 0.5: (96.8, 72.4), 0.7: (82.2, 77.2), 0.8: (73.4, 80.2), 0.9: (61.2, 84.7)},
    "CUSTOMERPAYMENTTERMS": {0.3: (99.7, 84.9), 0.5: (97.2, 86.3), 0.7: (90.4, 88.7), 0.8: (86.5, 89.9), 0.9: (79.9, 91.2)},
}
# Tuning, validation period, full fit data (notebook Chapter 14B): (macro-F1 default, macro-F1 tuned)
TUNING = [
    ("Plant", "Random Forest", 0.651, 0.747), ("Plant", "Gradient Boosting", 0.848, 0.856),
    ("Shipping point", "Random Forest", 0.742, 0.824), ("Shipping point", "Gradient Boosting", 0.883, 0.864),
    ("Shipping condition", "Logistic Regression", 0.520, 0.511), ("Shipping condition", "Random Forest", 0.427, 0.511),
    ("Shipping condition", "Gradient Boosting", 0.545, 0.556),
    ("Payment terms", "Random Forest", 0.667, 0.706), ("Payment terms", "Gradient Boosting", 0.744, 0.756),
]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CONTEXT_FIELDS = ["SALESDOCUMENTTYPE", "SALESORGANIZATION", "DISTRIBUTIONCHANNEL", "BILLINGCOMPANYCODE",
                  "TRANSACTIONCURRENCY", "SALESDOCUMENTITEMCATEGORY"]
MODEL_NICE = {"HistGradientBoosting": "Gradient Boosting", "HistGradientBoosting_tuned": "Gradient Boosting (tuned)",
              "LogisticRegression": "Logistic Regression", "RandomForest": "Random Forest",
              "RandomForest_tuned": "Random Forest (tuned)", "LogisticRegression_tuned": "Logistic Regression (tuned)"}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg, #123A7A 0%, #1F5FBF 100%); color: #fff; padding: 1.6rem 1.8rem;
       border-radius: 14px; margin-bottom: 1.1rem;}
.hero h1 {color: #fff; margin: 0 0 .3rem 0; font-size: 2rem; padding: 0;}
.hero p {color: #DCE8FA; margin: 0; font-size: 1.02rem;}
.badge {display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .82rem; font-weight: 600;}
.badge.ok {background: #E3F6EA; color: #11713A;} .badge.check {background: #FFF1D6; color: #8A5A00;}
.badge.rare {background: #FDE4E4; color: #9B1C1C;}
.card-title {font-size: 1.15rem; font-weight: 700; margin-bottom: .1rem;}
.big {font-size: 2.1rem; font-weight: 700; line-height: 1.15; color: #123A7A;}
.muted {color: #5B6776; font-size: .9rem;}
.pill {display:inline-block; background:#EAF1FC; color:#123A7A; border-radius:8px; padding:.15rem .55rem; margin-right:.35rem; font-size:.85rem;}
div[data-testid="stMetric"] {background: #F1F5FB; border-radius: 10px; padding: .6rem .9rem;}
</style>
"""


# the model files normally live in the "artifacts" folder; if they were uploaded next to app.py, use that folder instead
ART = "artifacts" if os.path.isdir("artifacts") else "."


@st.cache_resource(show_spinner="Loading models ...")
def load_everything():
    bundles = su.load_bundles(ART)
    countries, c2r = su.load_geo(ART)
    c2r = {k: sorted(set(v) | {"UNKNOWN"}) for k, v in c2r.items()}
    options = su.category_options(bundles["PLANT"])
    samples = pd.read_csv("sample_orders.csv", dtype=str)
    results = json.load(open(os.path.join(ART, "test_results.json")))
    analysis = json.load(open("analysis_data.json"))
    cust_geo = su.load_customer_geo(ART)
    return bundles, countries, c2r, options, samples, results, analysis, cust_geo


bundles, COUNTRIES, C2R, OPTIONS, SAMPLES, RESULTS, ANALYSIS, CUST_GEO = load_everything()
TEST = {r["target"]: r for r in RESULTS}
st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def nice(model):
    return MODEL_NICE.get(model, model)


def opts(field, extra=None):
    vals = sorted(set(OPTIONS.get(field, [])) | set(extra or []))
    return vals if vals else ["UNKNOWN"]


def default_index(field, values):
    d = su.DEFAULTS.get(field)
    return values.index(d) if d in values else 0


def regions_for(country):
    return C2R.get(country, ["UNKNOWN"])


def grouped_bar(wide):
    for kw in ({"stack": False, "horizontal": True}, {"stack": False}, {}):
        try:
            st.bar_chart(wide, **kw)
            return
        except TypeError:
            continue


def percent_bars(df, x_col, y_col):
    try:
        import altair as alt
        chart = alt.Chart(df).mark_bar(color="#1F5FBF").encode(
            x=alt.X(f"{x_col}:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=[0, 100]), title=y_col), tooltip=[x_col, y_col])
        st.altair_chart(chart)
    except Exception:
        st.bar_chart(df.set_index(x_col)[[y_col]])


# =============================================================================== state helpers
def init_state():
    now = datetime.datetime.now()
    ss = st.session_state
    for k, v in {"sold": "", "product": "", "ship_same": True, "payer_same": True, "bill_same": True, "ship": "",
                 "payer": "", "item_no": 10, "weekday": WEEKDAYS[now.weekday()], "hour": now.hour,
                 "ship_same_geo": True, "actual": None}.items():
        ss.setdefault(k, v)
    ss.setdefault("sold_country", "DE" if "DE" in COUNTRIES else COUNTRIES[0])
    for f in CONTEXT_FIELDS:
        v = opts(f)
        ss.setdefault(f, v[default_index(f, v)])


def _apply_geo(customer, country_key, region_key):
    g = CUST_GEO.get(customer.strip())
    if g and g[0] in COUNTRIES:
        st.session_state[country_key] = g[0]
        st.session_state[region_key] = g[1] if g[1] in regions_for(g[0]) else regions_for(g[0])[0]


def on_sold_change():
    _apply_geo(st.session_state.sold, "sold_country", "sold_region")


def on_ship_change():
    _apply_geo(st.session_state.ship, "ship_country", "ship_region")


def load_example():
    r = SAMPLES.sample(1).iloc[0]
    ss = st.session_state
    ss.sold, ss.product = r["SOLDTOPARTY"], r["PRODUCT"]
    ss.ship_same, ss.payer_same, ss.bill_same = (r["SHIPTOPARTY"] == r["SOLDTOPARTY"], r["PAYERPARTY"] == r["SOLDTOPARTY"],
                                                 r["BILLTOPARTY"] == r["SOLDTOPARTY"])
    ss.ship, ss.payer = r["SHIPTOPARTY"], r["PAYERPARTY"]
    ss.item_no, ss.hour, ss.weekday = int(r["ITEM_NO"]), int(r["HOUR"]), WEEKDAYS[int(r["WEEKDAY"])]
    for f in CONTEXT_FIELDS:
        ss[f] = r[f] if r[f] in opts(f) else opts(f)[0]
    ss.sold_country = r["SOLD_COUNTRY"] if r["SOLD_COUNTRY"] in COUNTRIES else COUNTRIES[0]
    ss.sold_region = r["SOLD_REGION"] if r["SOLD_REGION"] in regions_for(ss.sold_country) else regions_for(ss.sold_country)[0]
    ss.ship_same_geo = r["SHIP_COUNTRY"] == r["SOLD_COUNTRY"] and r["SHIP_REGION"] == r["SOLD_REGION"]
    ss.ship_country = r["SHIP_COUNTRY"] if r["SHIP_COUNTRY"] in COUNTRIES else COUNTRIES[0]
    ss.ship_region = r["SHIP_REGION"] if r["SHIP_REGION"] in regions_for(ss.ship_country) else regions_for(ss.ship_country)[0]
    ss.actual = {t: r[t] for t in su.TARGETS}


def clear_form():
    for k in ["sold", "product", "ship", "payer"]:
        st.session_state[k] = ""
    st.session_state.actual = None


# =============================================================================== page: overview
def page_overview():
    hero("SAP Sales Order Entry Assistant",
         "Machine-learning suggestions for sales-order fields - with confidence scores and a clear signal when a human should check.")
    sz = ANALYSIS["sizes"]
    c = st.columns(4)
    c[0].metric("Fields predicted", "4", help="Plant, Shipping point, Shipping condition, Customer payment terms")
    c[1].metric("Training order items", f"{sz['train_items']:,}", help="Jan 2018 - Jun 2020")
    c[2].metric("Best test accuracy", f"{max(r['accuracy'] for r in RESULTS):.1%}", help="Plant, on future orders (Jul-Dec 2020)")
    c[3].metric("Tested on", "Future orders", help="Chronological split: train on the past, test on Jul-Dec 2020")

    st.subheader("How it works")
    a, b, d = st.columns(3)
    with a.container(border=True):
        st.markdown("**1 · Enter the order context**")
        st.caption("Customer, product, order type, organisation, currency, geography and time - plus what the same "
                   "customer and product received in **past** orders.")
    with b.container(border=True):
        st.markdown("**2 · Models suggest values**")
        st.caption("One model per field returns probabilities. The three most likely values are shown with a confidence score.")
    with d.container(border=True):
        st.markdown("**3 · A human confirms**")
        st.caption("Fields that did not reach the accuracy goal in testing are always marked **Please check**. Nothing is written to SAP.")

    st.subheader("Results at a glance (test period Jul-Dec 2020)")
    rows = []
    for t in su.TARGETS:
        r, bb = TEST[t], best_baseline(t)
        auto = bundles[t]["confidence_threshold"] is not None
        rows.append({"Field": su.TARGET_LABELS[t], "Model": nice(r["model"]), "Accuracy": f"{r['accuracy']:.1%}",
                     "Best baseline": f"{bb[0]:.1%}", "Top-3 accuracy": f"{r['top3_accuracy']:.1%}",
                     "Suggested automatically?": "✅ Yes" if auto else "⚠️ No - human check"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.info("**Responsible use:** academic prototype for decision support. It is not connected to SAP, never creates or changes orders, "
            "and a person always confirms the final values. Use the menu on the left to try the assistant.")


# =============================================================================== page: order assistant
def render_card(t, res, order, actual):
    top1, conf = res["top"][0]
    with st.container(border=True):
        head = st.columns([3, 2])
        head[0].markdown(f'<div class="card-title">{su.TARGET_LABELS[t]}</div>', unsafe_allow_html=True)
        if top1 == su.RARE:
            badge = '<span class="badge rare">Rare value</span>'
        elif res["status"] == "ok":
            badge = '<span class="badge ok">✔ Suggest</span>'
        else:
            badge = '<span class="badge check">⚠ Please check</span>'
        head[1].markdown(f'<div style="text-align:right">{badge}</div>', unsafe_allow_html=True)
        shown = "Rare / other value" if top1 == su.RARE else top1
        st.markdown(f'<div class="big">{shown}</div>', unsafe_allow_html=True)
        st.progress(min(max(conf, 0.0), 1.0))
        st.caption(f"Confidence {conf:.1%}")
        tbl = pd.DataFrame([{"Rank": n + 1, "Value": ("rare / other" if c == su.RARE else c), "Confidence (%)": round(p * 100, 1)}
                            for n, (c, p) in enumerate(res["top"])])
        st.dataframe(tbl, hide_index=True,
                     column_config={"Confidence (%)": st.column_config.ProgressColumn("Confidence (%)", min_value=0.0,
                                                                                      max_value=100.0, format="%.1f")})
        st.caption(res["reason"])
        if actual:
            truth = actual[t]
            truth_grp = truth if truth in set(bundles[t]["classes"]) else su.RARE
            note = " (rare value, grouped as 'rare / other' in training)" if truth_grp == su.RARE else ""
            verdict = ("✅ matches the top suggestion" if truth_grp == top1 else
                       ("🟡 is in the top 3" if truth_grp in [c for c, _ in res["top"]] else "❌ not in the top 3"))
            st.markdown(f"**Actual value in the data:** `{truth}`{note} → {verdict}")
        with st.expander("Why? Evidence from past orders"):
            ev = su.history_evidence(bundles[t], order)
            ev["Share of past orders (%)"] = (ev.pop("Share of past orders") * 100).round(1)
            st.dataframe(ev, hide_index=True)
            st.caption("The model uses what the same customer, ship-to, payer, product and customer+product pair received before.")


def page_assistant():
    init_state()
    ss = st.session_state
    hero("Order assistant", "Describe one order item and get suggestions for four fields. Use a real example to see how it performs.")
    c1, c2, _ = st.columns([2, 1, 4])
    c1.button("🎲 Load a real example order", on_click=load_example, type="secondary")
    c2.button("Clear form", on_click=clear_form)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### 1 · Customer and product")
        st.text_input("Sold-to customer number", key="sold", placeholder="e.g. 3341757164", on_change=on_sold_change)
        if ss.sold.strip():
            n, known = su.customer_info(bundles["PLANT"], ss.sold)
            if known:
                st.caption(f"✅ Known customer - {n:,} past order items" + (
                    f" · {CUST_GEO[ss.sold.strip()][0]}" if ss.sold.strip() in CUST_GEO else ""))
            else:
                st.caption("⚠️ No history for this customer - suggestions will rely on order context only.")
        st.checkbox("Ship-to is the same customer", key="ship_same")
        if not ss.ship_same:
            st.text_input("Ship-to customer number", key="ship", on_change=on_ship_change)
        st.checkbox("Payer is the same customer", key="payer_same")
        if not ss.payer_same:
            st.text_input("Payer customer number", key="payer")
        st.checkbox("Bill-to is the same customer", key="bill_same")
        st.text_input("Product number", key="product", placeholder="e.g. 7375855942")
        if ss.product.strip():
            n, known = su.product_info(bundles["PLANT"], ss.product)
            st.caption(f"✅ Known product - {n:,} past order items" if known else "⚠️ No history for this product.")

        st.markdown("##### 2 · Order context")
        a, b = st.columns(2)
        a.selectbox("Document type", opts("SALESDOCUMENTTYPE"), key="SALESDOCUMENTTYPE")
        b.selectbox("Sales organization", opts("SALESORGANIZATION"), key="SALESORGANIZATION")
        a.selectbox("Distribution channel", opts("DISTRIBUTIONCHANNEL"), key="DISTRIBUTIONCHANNEL")
        b.selectbox("Billing company code", opts("BILLINGCOMPANYCODE"), key="BILLINGCOMPANYCODE")
        a.selectbox("Currency", opts("TRANSACTIONCURRENCY"), key="TRANSACTIONCURRENCY")
        b.selectbox("Item category", opts("SALESDOCUMENTITEMCATEGORY"), key="SALESDOCUMENTITEMCATEGORY")
    with right:
        st.markdown("##### 3 · Geography (filled automatically for known customers)")
        a, b = st.columns(2)
        a.selectbox("Sold-to country", COUNTRIES, key="sold_country")
        sold_region = b.selectbox("Sold-to region", regions_for(ss.sold_country), key="sold_region")
        st.checkbox("Ship-to is in the same country/region", key="ship_same_geo")
        if ss.ship_same_geo:
            ship_country, ship_region = ss.sold_country, sold_region
        else:
            a, b = st.columns(2)
            ship_country = a.selectbox("Ship-to country", COUNTRIES, key="ship_country")
            ship_region = b.selectbox("Ship-to region", regions_for(ship_country), key="ship_region")

        st.markdown("##### 4 · Entry details")
        a, b, c = st.columns(3)
        a.number_input("Item number", min_value=0, max_value=9999, step=10, key="item_no")
        b.selectbox("Weekday", WEEKDAYS, key="weekday")
        c.number_input("Hour of day", min_value=0, max_value=23, key="hour")
        go = st.button("🔮 Get suggestions", type="primary")

    if not go:
        st.info("Fill in the form (or load an example order) and press **Get suggestions**.")
        return
    if not ss.sold.strip() or not ss.product.strip():
        st.warning("Please enter at least the sold-to customer number and the product number.")
        return

    sold = ss.sold.strip()
    order = {"SOLDTOPARTY": sold, "SHIPTOPARTY": sold if ss.ship_same else (ss.ship.strip() or sold),
             "PAYERPARTY": sold if ss.payer_same else (ss.payer.strip() or sold),
             "BILLTOPARTY": sold if ss.bill_same else "OTHER", "PRODUCT": ss.product.strip(),
             "SOLD_COUNTRY": ss.sold_country, "SOLD_REGION": sold_region, "SHIP_COUNTRY": ship_country, "SHIP_REGION": ship_region,
             "WEEKDAY": WEEKDAYS.index(ss.weekday), "HOUR": int(ss.hour), "ITEM_NO": int(ss.item_no)}
    for f in CONTEXT_FIELDS:
        order[f] = ss[f]
    row = pd.DataFrame([order])

    notes = []
    if not su.customer_info(bundles["PLANT"], sold)[1]:
        notes.append("this **customer has no order history**")
    if not su.product_info(bundles["PLANT"], order["PRODUCT"])[1]:
        notes.append("this **product has no order history**")
    if notes:
        st.warning("Lower reliability: " + " and ".join(notes) + ". The model then relies mainly on the order context.")

    results = {t: su.suggest(bundles[t], row)[0] for t in su.TARGETS}
    n_ok = sum(1 for r in results.values() if r["status"] == "ok")
    st.divider()
    head = st.columns([3, 1])
    head[0].subheader("Suggestions")
    flat = pd.DataFrame([{"Field": su.TARGET_LABELS[t], "Rank": n + 1, "Value": c, "Confidence": round(p, 4),
                          "Decision": "Suggest" if results[t]["status"] == "ok" else "Please check"}
                         for t in su.TARGETS for n, (c, p) in enumerate(results[t]["top"])])
    head[1].download_button("⬇ Download suggestions (CSV)", flat.to_csv(index=False).encode("utf-8"),
                            file_name="order_suggestions.csv", mime="text/csv")
    st.markdown(f'<span class="pill">{n_ok} of 4 fields can be suggested directly</span>'
                f'<span class="pill">{4 - n_ok} need a human check</span>', unsafe_allow_html=True)
    cols = st.columns(2, gap="large")
    for i, t in enumerate(su.TARGETS):
        with cols[i % 2]:
            render_card(t, results[t], order, ss.actual)
    st.caption("Confidence = the model's probability for the value. Fields marked *Please check* did not reach the accuracy goal in testing, "
               "so a person should confirm them. Codes are shown as stored in the data.")


# =============================================================================== page: batch
def run_batch(df_in, label):
    try:
        orders = su.prepare_orders(df_in, CUST_GEO)
    except ValueError as e:
        st.error(str(e))
        return
    if len(orders) > 5000:
        st.warning("Only the first 5,000 rows are processed.")
        orders = orders.head(5000)
        df_in = df_in.head(5000)
    out = df_in.reset_index(drop=True).copy()
    metrics = []
    with st.spinner("Predicting ..."):
        for t in su.TARGETS:
            sf = su.suggest_frame(bundles[t], orders.reset_index(drop=True))
            name = su.TARGET_LABELS[t]
            out[f"{name} - suggestion"] = sf["top1"]
            out[f"{name} - confidence (%)"] = (sf["conf1"] * 100).round(1)
            out[f"{name} - 2nd / 3rd"] = sf["top2"] + " / " + sf["top3"]
            out[f"{name} - decision"] = np.where(sf["status"] == "ok", "Suggest", "Please check")
            if t in df_in.columns:
                truth = df_in[t].reset_index(drop=True)
                known = set(bundles[t]["classes"])
                tg = truth.where(truth.isin(known), su.RARE)
                hit1 = (tg == sf["top1"]).mean()
                hit3 = ((tg == sf["top1"]) | (tg == sf["top2"]) | (tg == sf["top3"])).mean()
                metrics.append({"Field": name, "Rows": len(truth), "Top-1 accuracy": f"{hit1:.1%}", "Top-3 accuracy": f"{hit3:.1%}"})
    # put the results first, so they are visible without scrolling sideways
    result_cols = [c for c in out.columns if " - " in c and c.split(" - ")[0] in su.TARGET_LABELS.values()]
    lead = [c for c in ["SOLDTOPARTY", "PRODUCT"] if c in out.columns]
    out = out[lead + result_cols + [c for c in out.columns if c not in lead + result_cols]]
    st.success(f"{label}: {len(out):,} rows processed.")
    if metrics:
        st.markdown("##### Accuracy against the actual values in your file")
        st.dataframe(pd.DataFrame(metrics), hide_index=True)
        st.caption("Rare values are counted as correct when the model predicts 'rare / other'.")
    st.markdown("##### Results")
    st.dataframe(out.head(500), hide_index=True)
    if len(out) > 500:
        st.caption("Showing the first 500 rows - download the CSV for all rows.")
    st.download_button("⬇ Download all results (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="batch_suggestions.csv", mime="text/csv")


def page_batch():
    hero("Batch suggestions", "Upload a CSV with many order items and download suggestions for all four fields.")
    st.markdown("**Required columns:** `SOLDTOPARTY`, `PRODUCT`. **Optional columns** (defaults are used when missing, so suggestions "
                "are most accurate when you provide the context): `" + "`, `".join(su.BATCH_OPTIONAL) + "`. "
                "If your file also contains the real values (`PLANT`, `SHIPPINGPOINT`, `SHIPPINGCONDITION`, `CUSTOMERPAYMENTTERMS`), "
                "the app reports how accurate the suggestions were.")
    tmpl = SAMPLES[su.ORDER_FIELDS].head(10)
    st.download_button("⬇ Download a CSV template (10 real example rows)", tmpl.to_csv(index=False).encode("utf-8"),
                       file_name="batch_template.csv", mime="text/csv")
    up = st.file_uploader("Upload your CSV", type=["csv"])
    c1, _ = st.columns([2, 3])
    demo = c1.button("▶ Run on the built-in sample (300 real test orders)")
    if up is not None:
        try:
            df = pd.read_csv(up, dtype=str).fillna("")
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return
        run_batch(df, "Your file")
    elif demo:
        run_batch(SAMPLES.drop(columns=["SALESDOCUMENT"], errors="ignore"), "Sample")
    else:
        st.info("Upload a CSV, or press the sample button to see how the batch mode works.")


# =============================================================================== page: performance
def page_performance():
    hero("Model performance", "Evaluated once on future orders (Jul-Dec 2020) and compared with simple baselines.")
    cols = st.columns(4)
    for col, t in zip(cols, su.TARGETS):
        r, bb = TEST[t], best_baseline(t)
        col.metric(su.TARGET_LABELS[t], f"{r['accuracy']:.1%}", f"{(r['accuracy'] - bb[0]) * 100:+.1f} pts vs baseline")
    st.caption("Accuracy on the test period; the change shows the gain over the best simple baseline.")

    st.subheader("Model vs. best baseline")
    rows = []
    for t in su.TARGETS:
        r, bb = TEST[t], best_baseline(t)
        rows.append({"Field": su.TARGET_LABELS[t], "Model": nice(r["model"]),
                     "Accuracy (%)": round(r["accuracy"] * 100, 1), "Baseline (%)": round(bb[0] * 100, 1),
                     "Macro-F1": f"{r['macro_f1']:.2f}", "Baseline F1": f"{bb[1]:.2f}",
                     "Top-3 (%)": round(r["top3_accuracy"] * 100, 1), "Baseline Top-3 (%)": round(bb[2] * 100, 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    wide = pd.DataFrame({"Model": [round(TEST[t]["accuracy"] * 100, 1) for t in su.TARGETS],
                         "Best baseline": [round(best_baseline(t)[0] * 100, 1) for t in su.TARGETS]},
                        index=[su.TARGET_LABELS[t] for t in su.TARGETS])
    grouped_bar(wide)
    st.caption("Baseline = the best of three simple rules per metric: global majority, customer history, customer + product history. "
               "The final models beat it on accuracy and Macro-F1 for all four fields; only for Payment terms is the baseline's Top-3 slightly higher "
               f"({best_baseline('CUSTOMERPAYMENTTERMS')[2]:.1%} vs {TEST['CUSTOMERPAYMENTTERMS']['top3_accuracy']:.1%}).")

    with st.expander("All three baselines in detail"):
        brow = [{"Field": su.TARGET_LABELS[t], "Baseline": name, "Accuracy (%)": round(v[0] * 100, 1),
                 "Macro-F1": f"{v[1]:.2f}", "Top-3 (%)": round(v[2] * 100, 1)}
                for t in su.TARGETS for name, v in BASELINES[t].items()]
        st.dataframe(pd.DataFrame(brow), hide_index=True)

    st.subheader("Model tuning (validation period)")
    st.write("Random search of model settings, judged on the period after the training data. The tuned model is kept only when it helps; "
             "the final choice per field is the best candidate on validation Macro-F1.")
    tdf = pd.DataFrame(TUNING, columns=["Field", "Model", "Macro-F1 default", "Macro-F1 tuned"])
    tdf["Change"] = (tdf["Macro-F1 tuned"] - tdf["Macro-F1 default"]).round(3)
    st.dataframe(tdf, hide_index=True)
    st.caption("Random Forest gained most from tuning; Gradient Boosting and Logistic Regression were already close to their best settings.")

    st.subheader("Confidence thresholds (test period)")
    thr = pd.DataFrame([{"Field": su.TARGET_LABELS[t],
                         "Threshold": ("%.2f" % bundles[t]["confidence_threshold"]) if bundles[t]["confidence_threshold"] is not None else "none reached the goal",
                         "Rows suggested automatically (%)": round(TEST[t]["coverage_%"], 1),
                         "Accuracy of those rows (%)": (str(round(TEST[t]["accuracy_of_accepted_%"], 1))
                                                         if TEST[t]["accuracy_of_accepted_%"] is not None else "-")} for t in su.TARGETS])
    st.dataframe(thr, hide_index=True)
    st.markdown("* **Plant** and **Shipping point** are accurate enough (about 99 %) to be suggested directly.\n"
                "* **Shipping condition** and **Payment terms** never reached the 98 % accuracy goal at any confidence level, so they are always "
                "marked *please check* - their **Top-3** list (about 95-96 %) is the useful part.")


# =============================================================================== page: analysis
def page_analysis():
    A = ANALYSIS
    hero("Analysis findings", "Key results of the exploratory analysis and model evaluation on the SAP SALT data.")
    sz = A["sizes"]
    c = st.columns(4)
    c[0].metric("Training items", f"{sz['train_items']:,}")
    c[1].metric("Training orders", f"{sz['train_orders']:,}")
    c[2].metric("Test items (Jul-Dec 2020)", f"{sz['test_items']:,}")
    c[3].metric("Sold-to customers", f"{A['concentration']['n_customers']:,}")

    st.subheader("1. Orders per month - the chronological split")
    m = pd.DataFrame(A["monthly"]).set_index("month")
    st.bar_chart(m[["train", "test"]])
    st.caption("Volume is stable over time. Models learn from Jan 2018 - Jun 2020 and are tested on the future (Jul - Dec 2020).")

    st.subheader("2. Order size")
    ipo = pd.DataFrame(A["items_per_order"])
    ipo["items"] = ["01", "02", "03", "04-05", "06-10", "11-20", "21-50", "51+"]
    st.bar_chart(ipo.set_index("items"))
    stt = A["items_per_order_stats"]
    st.caption(f"Typical order: {stt['median']:.0f} items (average {stt['mean']}), but up to {stt['max']} - a few large orders weigh more in item-level scores.")

    st.subheader("3. Class imbalance of the 8 label fields")
    imb = pd.DataFrame(A["imbalance"]).rename(columns={
        "label": "Label", "classes": "Classes", "top_class": "Most common class", "top_class_share_pct": "Most common class (% of rows)",
        "classes_under_100_rows": "Classes with < 100 rows", "unknown_pct": "Unknown (%)"})
    st.dataframe(imb, hide_index=True)
    st.caption("Sales office is 99.7 % one value (trivial) - rejected as a target. Plant, Shipping point, Shipping condition and Payment terms "
               "were chosen: a clear main class but many other classes behind it.")

    st.subheader("4. Distribution of the four prediction targets")
    t = st.selectbox("Field", su.TARGETS, format_func=lambda x: su.TARGET_LABELS[x], key="analysis_target")
    lt = pd.DataFrame(A["label_top"][t])
    lt["class"] = [f"{i + 1:02d} | {cl}" for i, cl in enumerate(lt["class"])]
    st.bar_chart(lt.set_index("class"))
    st.caption("Share of training rows (%) for the 10 most common classes. A long tail of rare classes means Macro-F1 and Top-3 are reported besides accuracy.")

    st.subheader("5. Customer concentration")
    cc = pd.DataFrame(A["concentration"]["points"])
    cc["Top N customers"] = [f"top {n:,}" for n in cc["top_n"]]
    cc["Cumulative share of items (%)"] = cc["cum_share_pct"]
    percent_bars(cc[["Top N customers", "Cumulative share of items (%)"]], "Top N customers", "Cumulative share of items (%)")
    st.caption("Cumulative % of order items from the top N customers: a few hundred customers generate about half of the volume.")

    st.subheader("6. How habitual are customers?")
    cons = pd.DataFrame({"Field": [su.TARGET_LABELS[k] for k in A["customer_consistency_pct"]],
                         "Customer habit match (%)": list(A["customer_consistency_pct"].values())})
    percent_bars(cons, "Field", "Customer habit match (%)")
    st.caption("Share of items whose value equals the value this customer received most often (in-sample hint, not a test result). "
               "Customer history is a strong signal, so it is used as a baseline and as model input - from past orders only.")

    st.subheader("7. Confidence vs. coverage (validation period)")
    tg = st.selectbox("Field ", su.TARGETS, format_func=lambda x: su.TARGET_LABELS[x], key="tradeoff_target")
    td = pd.DataFrame([{"Confidence threshold": k, "Rows suggested automatically (%)": v[0], "Accuracy of those rows (%)": v[1]}
                       for k, v in TRADEOFF_VAL[tg].items()])
    st.dataframe(td, hide_index=True)
    st.caption("Raising the threshold sends more cases to a human but makes the accepted suggestions more accurate. "
               "Plant and Shipping point are accurate at any confidence; Shipping condition and Payment terms never reach the 98 % goal.")

    st.subheader("Key findings")
    st.markdown("""
1. **Plant** and **Shipping point** can be predicted very reliably (about 99 %), far above the best baseline (about 79-82 %).
2. **Shipping condition** (69 % accuracy) and **Payment terms** (85 %) are harder; the right answer is in the top 3 in 95-96 % of cases, so they are shown as *please check* lists.
3. **Customer and product history** is the strongest signal; the models add order context and geography on top of it.
4. **Hyper-parameter tuning** mainly helped Random Forest; the final results barely changed, which shows the models were already well set up.
5. **Rare values and new customers/products** remain difficult - the app flags them for a human.
6. Everything is **decision support**: a person confirms the final values; nothing is written to SAP.
""")


# =============================================================================== page: about
def page_about():
    hero("About this prototype", "Capstone Project 2 - Machine Learning Specialization")
    st.markdown("""
**What it is.** An academic machine-learning prototype trained on the anonymised **SAP SALT** dataset. Given an order item's context it suggests the most likely
**Plant, Shipping point, Shipping condition and Customer payment terms**, with confidence, and flags uncertain cases for a human.

**How it works**
1. Order context + *what the same customer / product / payer got in past orders* become the model inputs (past orders only - no leakage).
2. A model per field (Gradient Boosting or Logistic Regression, chosen on validation data after tuning) returns probabilities.
3. The three most likely values are shown with confidence; low confidence or rare values → *please check*.

**Method summary:** chronological train / validation / test split · three baselines · Logistic Regression, Random Forest, Gradient Boosting ·
random-search tuning · Accuracy, Macro-F1, Top-3 · confidence-threshold and error analysis.

**Limitations and responsible use**
* Not connected to SAP; it never creates or changes orders - a person always confirms.
* Trained on one anonymised data set and a sample of its orders; results may differ elsewhere.
* New customers and products have no history, so suggestions are less reliable.
* The model repeats past habits, including past mistakes. Rare values are grouped as *rare / other* and must be entered by a person.
* Geography is filled from the customer's most common address in the data; it can be changed manually.
* Codes (e.g. plant `0001`) are shown as stored in the data; the data set has no code descriptions.
""")
    st.subheader("Data source and citation")
    st.markdown(f"> {CITATION}\n\nAccessed: {ACCESS_DATE}. Used for non-commercial, educational purposes under the CC-BY-NC-SA 4.0 licence.")
    st.caption("Tools: Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Git/GitHub.")


PAGES = {"🏠 Overview": page_overview, "🧾 Order assistant": page_assistant, "📂 Batch suggestions": page_batch,
         "📊 Model performance": page_performance, "🔎 Analysis findings": page_analysis, "ℹ️ About & limitations": page_about}
st.sidebar.markdown("### 🧾 SAP Order Assistant")
choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Decision support only.\nHuman confirmation required.\n\nData: SAP SALT (CC-BY-NC-SA 4.0).")
PAGES[choice]()
