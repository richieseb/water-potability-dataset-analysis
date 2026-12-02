"""Streamlit UI - Comparative Analysis of Statistical and ML Models (Water Potability)."""
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt, seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, linear_rainbow
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from scipy import stats
from sklearn.model_selection import train_test_split, KFold, RepeatedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Water Quality: Statistical vs ML", layout="wide")
st.title("Statistical vs Machine Learning Models - Water Potability")
st.caption("Statistical Modeling (24AM5PCSML) AAT | SDG 6: Clean Water and Sanitation")

# ---------------- sidebar
up = st.sidebar.file_uploader("Upload water_potability.csv", type="csv")
try:
    raw = pd.read_csv(up) if up else pd.read_csv("data/water_potability.csv")
except FileNotFoundError:
    st.info("Upload water_potability.csv in the sidebar (or place it in data/)."); st.stop()
cont = [c for c in raw.columns if raw[c].nunique() > 2]
TARGET = st.sidebar.selectbox("Target (continuous)", cont, index=cont.index("ph") if "ph" in cont else 0)
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
SEED = st.sidebar.number_input("Random seed", value=42, step=1)

@st.cache_data(show_spinner="Preparing data...")
def prep(df, target, ts, seed):
    d = df.dropna(subset=[target]).reset_index(drop=True)
    feats = [c for c in d.columns if c != target]
    tr, te = train_test_split(d, test_size=ts, random_state=seed)
    imp = SimpleImputer(strategy="median").fit(tr[feats])
    Xtr = pd.DataFrame(imp.transform(tr[feats]), columns=feats, index=tr.index)
    Xte = pd.DataFrame(imp.transform(te[feats]), columns=feats, index=te.index)
    return feats, Xtr, Xte, tr[target], te[target], imp

feats, Xtr, Xte, ytr, yte, imp = prep(raw, TARGET, test_size, int(SEED))
def met(y, p): return dict(R2=r2_score(y, p), RMSE=np.sqrt(mean_squared_error(y, p)), MAE=mean_absolute_error(y, p))

tabs = st.tabs(["EDA", "Phase 1: Regression", "Assumptions", "Validation", "Phase 2: Model comparison", "Predict"])

# ---------------- EDA
with tabs[0]:
    st.subheader("Data")
    st.write(f"{raw.shape[0]} rows, {raw.shape[1]} columns")
    st.dataframe(raw.describe().T.assign(missing=raw.isna().sum()).round(3))
    c1, c2 = st.columns(2)
    col = c1.selectbox("Histogram of", raw.columns)
    fig, ax = plt.subplots(figsize=(5, 3)); sns.histplot(raw[col].dropna(), kde=raw[col].nunique() > 2, ax=ax); c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 4)); sns.heatmap(raw.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 6}, ax=ax); c2.pyplot(fig)

# ---------------- Phase 1
@st.cache_resource
def fit_ols(Xtr, ytr):
    return sm.OLS(ytr, sm.add_constant(Xtr)).fit()
mlr = fit_ols(Xtr, ytr)
with tabs[1]:
    nums = [f for f in feats if f in cont]
    r = {f: abs(np.corrcoef(Xtr[f], ytr)[0, 1]) for f in nums}
    best1 = max(r, key=r.get)
    slr = sm.OLS(ytr, sm.add_constant(Xtr[[best1]])).fit()
    st.subheader(f"Simple linear regression: {TARGET} ~ {best1}")
    st.dataframe(pd.DataFrame({"coef": slr.params, "p": slr.pvalues}).round(5))
    st.write(f"R2 = {slr.rsquared:.4f}")
    st.subheader("Multiple linear regression (all predictors)")
    ci = mlr.conf_int()
    st.dataframe(pd.DataFrame({"coef": mlr.params, "std err": mlr.bse, "t": mlr.tvalues, "p": mlr.pvalues, "CI low": ci[0], "CI high": ci[1]}).round(5))
    m = met(yte, mlr.predict(sm.add_constant(Xte, has_constant="add")))
    a, b, c = st.columns(3); a.metric("Train R2", f"{mlr.rsquared:.4f}"); b.metric("Adj R2", f"{mlr.rsquared_adj:.4f}"); c.metric("Test R2", f"{m['R2']:.4f}")

# ---------------- Assumptions
with tabs[2]:
    res, fit = mlr.resid, mlr.fittedvalues
    rb, bp, jb, dw = linear_rainbow(mlr), het_breuschpagan(res, mlr.model.exog), jarque_bera(res), durbin_watson(res)
    Xc = sm.add_constant(Xtr); vifs = [variance_inflation_factor(Xc.values, i + 1) for i in range(len(feats))]
    ok = lambda b: "Satisfied" if b else "Violated"
    st.table(pd.DataFrame([["Linearity", "Rainbow", rb[1], ok(rb[1] > .05)], ["Normality", "Jarque-Bera", jb[1], ok(jb[1] > .05)],
        ["Homoscedasticity", "Breusch-Pagan", bp[1], ok(bp[1] > .05)], ["Independence", "Durbin-Watson", dw, ok(1.5 <= dw <= 2.5)],
        ["Multicollinearity", "max VIF", max(vifs), ok(max(vifs) < 5)]], columns=["Assumption", "Test", "p / statistic", "Verdict"]).round(4))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(fit, res, s=5, alpha=.4); ax[0].axhline(0, color="r"); ax[0].set_title("Residuals vs fitted")
    sm.qqplot(res, line="s", ax=ax[1], markersize=3); ax[1].set_title("Q-Q plot"); st.pyplot(fig)

# ---------------- Validation
with tabs[3]:
    cv = cross_validate(LinearRegression(), Xtr, ytr, cv=RepeatedKFold(n_splits=5, n_repeats=5, random_state=int(SEED)), scoring="r2")["test_score"]
    st.write(f"Repeated 5-fold CV R2: mean {cv.mean():.4f}, sd {cv.std():.4f}")
    B = st.slider("Bootstrap resamples", 200, 2000, 500, 100)
    rng = np.random.default_rng(int(SEED)); X, y = sm.add_constant(Xtr).values, ytr.values
    bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(B))])
    names = list(mlr.params.index)
    st.dataframe(pd.DataFrame({"OLS SE": mlr.bse.values, "Bootstrap SE": bs.std(0, ddof=1), "Boot CI low": np.percentile(bs, 2.5, 0), "Boot CI high": np.percentile(bs, 97.5, 0)}, index=names).round(5))
    v = st.selectbox("Coefficient distribution", names[1:]); fig, ax = plt.subplots(figsize=(5, 3))
    sns.histplot(bs[:, names.index(v)], kde=True, ax=ax); ax.axvline(0, color="r", ls="--"); st.pyplot(fig)

# ---------------- Phase 2
@st.cache_resource(show_spinner="Training models...")
def train_all(Xtr, ytr, Xte, yte, seed):
    ridge = Pipeline([("s", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-3, 3, 40), cv=5))])
    lasso = Pipeline([("s", StandardScaler()), ("m", LassoCV(cv=5, random_state=seed))])
    models = {"Baseline (mean)": DummyRegressor(), "Multiple linear": LinearRegression(), "Ridge": ridge, "LASSO": lasso,
              "Random Forest": RandomForestRegressor(300, min_samples_leaf=5, random_state=seed, n_jobs=-1),
              "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed)}
    kf, rows = KFold(5, shuffle=True, random_state=seed), []
    for n, mdl in models.items():
        cvr = cross_validate(mdl, Xtr, ytr, cv=kf, scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
        mdl.fit(Xtr, ytr); t = met(yte, mdl.predict(Xte))
        rows.append({"Model": n, "CV R2": cvr["test_r2"].mean(), "CV RMSE": -cvr["test_rmse"].mean(), "Test R2": t["R2"], "Test RMSE": t["RMSE"], "Test MAE": t["MAE"]})
    return models, pd.DataFrame(rows)
models, ev = train_all(Xtr, ytr, Xte, yte, int(SEED))
with tabs[4]:
    st.dataframe(ev.round(4), hide_index=True)
    fig, ax = plt.subplots(figsize=(6, 3)); ev.set_index("Model")[["CV RMSE", "Test RMSE"]].plot.barh(ax=ax); st.pyplot(fig)
    imp_rf = pd.Series(models["Random Forest"].feature_importances_, index=feats).sort_values()
    fig, ax = plt.subplots(figsize=(5, 3)); imp_rf.plot.barh(ax=ax, title="Random Forest importance"); st.pyplot(fig)
    cand = ev[~ev.Model.str.startswith("Baseline")]; best = cand.loc[cand["CV RMSE"].idxmin(), "Model"]
    st.success(f"Lowest cross-validated RMSE: {best}. Compare with the baseline before trusting any model.")

# ---------------- Predict
with tabs[5]:
    choice = st.selectbox("Model", [m for m in models if not m.startswith("Baseline")], index=list(ev.Model[1:]).index(best))
    st.write(f"Enter water measurements to estimate **{TARGET}**.")
    vals, cols = {}, st.columns(3)
    for i, f in enumerate(feats):
        lo, hi, med = float(raw[f].min()), float(raw[f].max()), float(raw[f].median())
        vals[f] = cols[i % 3].number_input(f, min_value=lo, max_value=hi, value=med)
    if st.button("Predict"):
        pred = models[choice].predict(pd.DataFrame([vals])[feats])[0]
        rm = ev.set_index("Model").loc[choice, "Test RMSE"]
        st.metric(f"Predicted {TARGET}", f"{pred:.3f}"); st.caption(f"Typical error about +/- {rm:.2f} (test RMSE). Use for screening only, not as a lab replacement.")
