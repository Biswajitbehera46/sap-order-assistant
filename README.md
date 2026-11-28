# SAP Sales Order Entry Assistant - Streamlit prototype

Decision-support demo for **Capstone Project 2 (Machine Learning)**. For an order item it suggests likely **Plant, Shipping point,
Shipping condition and Customer payment terms** - top-3 values, confidence, and a *Suggest / Please check* decision.
**Not connected to SAP - it never writes orders.**

## Pages
| Page | What it does |
|---|---|
| Overview | project summary, headline results, how it works |
| Order assistant | one order item -> suggestions with confidence; **real example loader** shows the actual value; "Why?" evidence from past orders; CSV download |
| Batch suggestions | upload a CSV of many items -> suggestions for all four fields (+ accuracy if the file contains the real values); built-in sample of 300 real test orders |
| Model performance | test-period results vs. baselines, tuning results, confidence thresholds |
| Analysis findings | EDA charts and key findings |
| About & limitations | method, responsible use, data citation |

## Folder contents
| File | Purpose |
|---|---|
| `app.py` | the Streamlit app |
| `salt_utils.py` | builds the model inputs exactly like Chapter 10 of the notebook; top-3 / review logic; batch helpers |
| `artifacts/` | 4 trained models (`*_model.joblib`, include history lookup tables), `geo_lookup.joblib`, `customer_geo.joblib`, `test_results.json` |
| `sample_orders.csv` | 300 real order items from the test period (Jul-Dec 2020) |
| `analysis_data.json` | summary numbers behind the *Analysis findings* page (no raw data) |
| `.streamlit/config.toml` | theme |
| `tools/build_customer_geo.py` | how `customer_geo.joblib` was created |
| `requirements.txt` | packages - scikit-learn must be **1.7.2** (the version the models were trained with) |

## Run it on your computer (Windows / Anaconda)
1. Open **Anaconda Prompt** and go to this folder, e.g. `cd C:\Users\victus\sap_order_assistant`
2. Check the scikit-learn version - it must print `1.7.2`:  `python -c "import sklearn; print(sklearn.__version__)"`
3. Install Streamlit (once): `pip install streamlit`
4. Start the app: `streamlit run app.py`  (opens http://localhost:8501)

## Deploy online (Streamlit Community Cloud)
1. Put this folder on GitHub (largest file about 16 MB; the limit is 100 MB per file).
2. Go to https://share.streamlit.io, sign in with GitHub, press **Create app**, choose the repository, branch `main`, main file `app.py`.
3. Open **Advanced settings** and choose **Python 3.12** (or 3.11) - numpy 2.3.5 needs Python 3.11 or newer.
4. Keep `requirements.txt` as it is: the exact versions (scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.5) are the ones the model files were created with.

## Notes
* Data: SAP SALT, CC-BY-NC-SA 4.0 - educational, non-commercial use only (attribution required, share-alike). `sample_orders.csv` is a 300-row excerpt of the test data; the model files and lookup tables are derived from the data. Citation is in the app's About page and below.
* Model files are Python pickles: only load files you created yourself, with the same scikit-learn version.
* Update `ACCESS_DATE` at the top of `app.py` to the date you downloaded the data.

Klein, T., Biehl, C., Costa, M., Sres, A., Kolk, J., & Hoffart, J. (2024). *SALT: Sales Autocompletion Linked Business Tables Dataset.*
NeurIPS 2024 Third Table Representation Learning Workshop. https://huggingface.co/datasets/SAP/SALT
