"""Streamlit UI - Statistical vs ML models for water quality (uses pipeline.py)."""
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt, seaborn as sns
import statsmodels.api as sm
import pipeline as P

st.set_page_config(page_title="Water Quality: Statistical vs ML", layout="wide")
st.title("Statistical vs Machine Learning Models - Water Potability")
st.caption("Statistical Modeling (24AM5PCSML) AAT | SDG 6: Clean Water and Sanitation")

# ---------------- sidebar / data
up = st.sidebar.file_uploader("Upload water_potability.csv", type="csv")
try:
    raw = pd.read_csv(up) if up else pd.read_csv("data/water_potability.csv")
except FileNotFoundError:
    st.info("Upload water_potability.csv in the sidebar (or place it in the data/ folder)."); st.stop()
cont = P.continuous_columns(raw)
TARGET = st.sidebar.selectbox("Target (continuous)", cont, index=cont.index("ph") if "ph" in cont else 0)
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
SEED = int(st.sidebar.number_input("Random seed", value=42, step=1))
tune = st.sidebar.checkbox("Tune RF/GB (slower)", value=False)

# ---------------- cached computation
@st.cache_data(show_spinner="Preparing data...")
def get_data(df, target, ts, seed):
    return P.prepare(df, target, ts, seed)

@st.cache_data(show_spinner="Fitting regression models...")
def get_phase1(_data, key):
    best1, slr, slr_te = P.fit_slr(_data)
    mlr, mlr_te = P.fit_mlr(_data)
    table, vif, infl = P.assumption_tests(mlr, _data["Xtr"])
    return best1, slr, slr_te, mlr, mlr_te, table, vif, infl

@st.cache_data(show_spinner="Running cross-validation and bootstrap...")
def get_validation(_data, key, n_boot):
    return P.validate_estimator(_data, n_boot)

@st.cache_resource(show_spinner="Training models (feature selection, regularization, ML)...")
def get_phase2(_data, key, tune):
    fs_table, selected = P.feature_selection(_data)
    coefs, a_r, a_l = P.regularization(_data)
    fitted, ev = P.train_models(_data, selected, (a_r, a_l), tune=tune)
    final, best_cv = P.select_final(ev)
    return fs_table, selected, coefs, a_r, a_l, fitted, ev, final, best_cv

key = (TARGET, test_size, SEED)
data = get_data(raw, TARGET, test_size, SEED)
best1, slr, slr_te, mlr, mlr_te, assump, vif, infl = get_phase1(data, key)

tabs = st.tabs(["EDA", "Phase 1: Regression", "Assumptions", "Validation", "Phase 2: Models", "Predict"])

# ---------------- EDA
with tabs[0]:
    st.write(f"{raw.shape[0]} rows, {raw.shape[1]} columns")
    st.dataframe(raw.describe().T.assign(missing=raw.isna().sum()).round(3))
    c1, c2 = st.columns(2)
    col = c1.selectbox("Histogram of", raw.columns)
    fig, ax = plt.subplots(figsize=(5, 3)); sns.histplot(raw[col].dropna(), kde=raw[col].nunique() > 2, ax=ax); c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 4)); sns.heatmap(raw.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 6}, ax=ax); c2.pyplot(fig)

# ---------------- Phase 1
with tabs[1]:
    st.subheader(f"Simple linear regression: {TARGET} ~ {best1}")
    st.dataframe(P.coef_table(slr).round(5))
    st.write(f"Train R2 = {slr.rsquared:.4f} | Test R2 = {slr_te['R2']:.4f}")
    st.subheader("Multiple linear regression (all predictors)")
    st.dataframe(P.coef_table(mlr).round(5))
    a, b, c = st.columns(3)
    a.metric("Train R2", f"{mlr.rsquared:.4f}"); b.metric("Adj R2", f"{mlr.rsquared_adj:.4f}"); c.metric("Test R2", f"{mlr_te['R2']:.4f}")
    d, e = st.columns(2)
    d.metric("Test RMSE", f"{mlr_te['RMSE']:.3f}"); e.metric("Test MAE", f"{mlr_te['MAE']:.3f}")

# ---------------- Assumptions
with tabs[2]:
    st.table(assump.round(4))
    st.write(f"Influential points (Cook's D > 4/n): {infl['n_influential']} | max Cook's D = {infl['max_cook']:.4f}")
    st.dataframe(vif.round(3).to_frame())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(mlr.fittedvalues, mlr.resid, s=5, alpha=.4); ax[0].axhline(0, color="r"); ax[0].set_title("Residuals vs fitted")
    sm.qqplot(mlr.resid, line="s", ax=ax[1], markersize=3); ax[1].set_title("Q-Q plot"); st.pyplot(fig)

# ---------------- Validation
with tabs[3]:
    n_boot = st.slider("Bootstrap resamples", 200, 2000, 500, 100)
    cv_summary, boot, draws = get_validation(data, key, n_boot)
    st.write("Repeated 5-fold CV (25 fits), multiple linear regression")
    st.dataframe(cv_summary.round(4))
    out = boot.copy(); out.insert(0, "OLS SE", mlr.bse.values)
    st.dataframe(out.round(5))
    v = st.selectbox("Coefficient distribution", list(draws.columns[1:]))
    fig, ax = plt.subplots(figsize=(5, 3)); sns.histplot(draws[v], kde=True, ax=ax); ax.axvline(0, color="r", ls="--"); st.pyplot(fig)

# ---------------- Phase 2
fs_table, selected, coefs, a_r, a_l, fitted, ev, final, best_cv = get_phase2(data, key, tune)
with tabs[4]:
    st.subheader("Feature selection (4 methods)")
    st.dataframe(fs_table.round(4)); st.write("Selected: " + ", ".join(selected))
    st.subheader("Ridge / LASSO coefficients (standardized)")
    st.dataframe(coefs.round(4))
    st.subheader("Model comparison")
    show = ev.drop(columns=["complexity", "CV RMSE SE"]).round(4)
    st.dataframe(show, hide_index=True)
    fig, ax = plt.subplots(figsize=(6, 3.4)); ev.set_index("Model")[["CV RMSE", "Test RMSE"]].plot.barh(ax=ax); st.pyplot(fig)
    st.success(f"Final model (one-standard-error rule): {final}. Lowest CV RMSE: {best_cv}.")
    st.caption("Compare every model with the baseline; an R2 near 0 means little predictive value.")

# ---------------- Predict
with tabs[5]:
    names = [m for m in fitted if not m.startswith("Baseline")]
    choice = st.selectbox("Model", names, index=names.index(final))
    st.write(f"Enter water measurements to estimate **{TARGET}**.")
    vals, cols = {}, st.columns(3)
    for i, f in enumerate(data["feats"]):
        lo, hi, med = float(raw[f].min()), float(raw[f].max()), float(raw[f].median())
        vals[f] = cols[i % 3].number_input(f, min_value=lo, max_value=hi, value=med)
    if st.button("Predict"):
        pred = P.predict_one(fitted, choice, vals)
        rm = float(ev.set_index("Model").loc[choice, "Test RMSE"])
        st.metric(f"Predicted {TARGET}", f"{pred:.3f}")
        st.caption(f"Typical error about +/- {rm:.2f} (test RMSE). Screening aid only, not a lab replacement.")
