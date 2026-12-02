"""Analysis pipeline for the Streamlit app (no report generation).
Every function takes/returns plain pandas / numpy / sklearn objects so app.py can cache them.
"""
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.diagnostic import het_breuschpagan, linear_rainbow
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from scipy import stats
from sklearn.model_selection import train_test_split, KFold, RepeatedKFold, cross_validate, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, Ridge, Lasso
from sklearn.feature_selection import f_regression, RFECV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def metrics(y, yhat):
    return dict(R2=r2_score(y, yhat), RMSE=np.sqrt(mean_squared_error(y, yhat)), MAE=mean_absolute_error(y, yhat))


# ------------------------------------------------------------------ data
def continuous_columns(df):
    return [c for c in df.columns if df[c].nunique() > 2]


def prepare(df, target, test_size=0.2, seed=42):
    """Drop rows with missing target, split, impute with TRAIN medians (no leakage)."""
    d = df.dropna(subset=[target]).reset_index(drop=True)
    feats = [c for c in d.columns if c != target]
    tr, te = train_test_split(d, test_size=test_size, random_state=seed)
    imp = SimpleImputer(strategy="median").fit(tr[feats])
    Xtr = pd.DataFrame(imp.transform(tr[feats]), columns=feats, index=tr.index)
    Xte = pd.DataFrame(imp.transform(te[feats]), columns=feats, index=te.index)
    return dict(feats=feats, Xtr=Xtr, Xte=Xte, ytr=tr[target], yte=te[target], imputer=imp, target=target, seed=seed)


# ------------------------------------------------------------------ Phase 1
def fit_slr(data):
    cont = [f for f in data["feats"] if data["Xtr"][f].nunique() > 2]
    r = {f: abs(np.corrcoef(data["Xtr"][f], data["ytr"])[0, 1]) for f in cont}
    best = max(r, key=r.get)
    model = sm.OLS(data["ytr"], sm.add_constant(data["Xtr"][[best]])).fit()
    te = metrics(data["yte"], model.predict(sm.add_constant(data["Xte"][[best]], has_constant="add")))
    return best, model, te


def fit_mlr(data):
    model = sm.OLS(data["ytr"], sm.add_constant(data["Xtr"])).fit()
    te = metrics(data["yte"], model.predict(sm.add_constant(data["Xte"], has_constant="add")))
    return model, te


def coef_table(model):
    ci = model.conf_int()
    return pd.DataFrame({"coef": model.params, "std err": model.bse, "t": model.tvalues,
                         "p": model.pvalues, "CI low": ci[0], "CI high": ci[1]})


def assumption_tests(model, Xtr):
    res, n = model.resid, len(model.resid)
    rb = linear_rainbow(model)
    jb = jarque_bera(res)
    bp = het_breuschpagan(res, model.model.exog)
    dw = durbin_watson(res)
    Xc = sm.add_constant(Xtr)
    vif = pd.Series([variance_inflation_factor(Xc.values, i + 1) for i in range(Xtr.shape[1])], index=Xtr.columns, name="VIF")
    cook = OLSInfluence(model).cooks_distance[0]
    ok = lambda b: "Satisfied" if b else "Violated"
    table = pd.DataFrame([
        ["Linearity", "Rainbow", rb[1], ok(rb[1] > .05)],
        ["Normality", "Jarque-Bera", jb[1], ok(jb[1] > .05)],
        ["Homoscedasticity", "Breusch-Pagan", bp[1], ok(bp[1] > .05)],
        ["Independence", "Durbin-Watson", dw, ok(1.5 <= dw <= 2.5)],
        ["Multicollinearity", "max VIF", vif.max(), ok(vif.max() < 5)]],
        columns=["Assumption", "Test", "p / statistic", "Verdict"])
    return table, vif, dict(n_influential=int((cook > 4 / n).sum()), max_cook=float(cook.max()))


def validate_estimator(data, n_boot=1000):
    seed = data["seed"]
    cv = cross_validate(LinearRegression(), data["Xtr"], data["ytr"],
                        cv=RepeatedKFold(n_splits=5, n_repeats=5, random_state=seed),
                        scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    cv_summary = pd.DataFrame({"mean": [cv["test_r2"].mean(), -cv["test_rmse"].mean()],
                               "sd": [cv["test_r2"].std(), cv["test_rmse"].std()]}, index=["R2", "RMSE"])
    X = sm.add_constant(data["Xtr"]).values
    y = data["ytr"].values
    rng = np.random.default_rng(seed)
    bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0]
                   for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))])
    names = ["const"] + list(data["Xtr"].columns)
    boot = pd.DataFrame({"Bootstrap SE": bs.std(0, ddof=1), "CI low": np.percentile(bs, 2.5, 0),
                         "CI high": np.percentile(bs, 97.5, 0)}, index=names)
    return cv_summary, boot, pd.DataFrame(bs, columns=names)


# ------------------------------------------------------------------ Phase 2
def feature_selection(data):
    X, y, seed = data["Xtr"], data["ytr"], data["seed"]
    F, p = f_regression(X, y)
    rfecv = RFECV(LinearRegression(), cv=5, scoring="r2", min_features_to_select=1).fit(X, y)
    rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=seed, n_jobs=-1).fit(X, y)
    lasso = Pipeline([("s", StandardScaler()), ("m", LassoCV(cv=5, random_state=seed))]).fit(X, y)
    t = pd.DataFrame({"F-stat": F, "p (F-test)": p, "RFECV keeps": rfecv.support_,
                      "RF importance": rf.feature_importances_, "LASSO nonzero": lasso.named_steps["m"].coef_ != 0}, index=X.columns)
    t["Votes"] = ((t["p (F-test)"] < .05).astype(int) + t["RFECV keeps"].astype(int)
                  + (t["RF importance"] > t["RF importance"].mean()).astype(int) + t["LASSO nonzero"].astype(int))
    t = t.sort_values(["Votes", "RF importance"], ascending=False)
    selected = list(t.index[t["Votes"] >= 2]) or list(t.index[:2])
    if len(selected) < 2:
        selected = list(t.index[:2])
    return t, selected


def regularization(data):
    X, y, seed = data["Xtr"], data["ytr"], data["seed"]
    ridge = Pipeline([("s", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-3, 3, 60), cv=5))]).fit(X, y)
    lasso = Pipeline([("s", StandardScaler()), ("m", LassoCV(cv=5, random_state=seed))]).fit(X, y)
    ols = Pipeline([("s", StandardScaler()), ("m", LinearRegression())]).fit(X, y)
    coefs = pd.DataFrame({"OLS": ols.named_steps["m"].coef_, "Ridge": ridge.named_steps["m"].coef_,
                          "LASSO": lasso.named_steps["m"].coef_}, index=X.columns)
    return coefs, ridge.named_steps["m"].alpha_, lasso.named_steps["m"].alpha_


def train_models(data, selected=None, alphas=(1.0, 0.01), tune=False):
    """Fit all models; return (fitted dict {name: (model, columns)}, evaluation DataFrame)."""
    X, y, Xte, yte, seed, feats = data["Xtr"], data["ytr"], data["Xte"], data["yte"], data["seed"], data["feats"]
    rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed)
    kf = KFold(5, shuffle=True, random_state=seed)
    if tune:
        rf = RandomizedSearchCV(RandomForestRegressor(random_state=seed, n_jobs=-1),
            {"n_estimators": [200, 400], "max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5, 10], "max_features": [0.5, 0.8, 1.0]},
            n_iter=12, cv=kf, scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=-1).fit(X, y).best_estimator_
        gb = RandomizedSearchCV(GradientBoostingRegressor(random_state=seed),
            {"n_estimators": [100, 200, 300], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 4],
             "subsample": [0.7, 1.0], "min_samples_leaf": [5, 10, 20]},
            n_iter=12, cv=kf, scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=-1).fit(X, y).best_estimator_
    best1, _, _ = fit_slr(data)
    spec = [("Baseline (mean)", DummyRegressor(), feats, 0), ("Simple linear", LinearRegression(), [best1], 1),
            ("Multiple linear", LinearRegression(), feats, 2)]
    if selected:
        spec.append((f"Multiple linear (selected {len(selected)})", LinearRegression(), selected, 2))
    spec += [("Ridge", Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=alphas[0]))]), feats, 2),
             ("LASSO", Pipeline([("s", StandardScaler()), ("m", Lasso(alpha=alphas[1]))]), feats, 2),
             ("Random Forest", rf, feats, 3), ("Gradient Boosting", gb, feats, 3)]
    fitted, rows = {}, []
    for name, est, cols, cx in spec:
        cv = cross_validate(est, X[cols], y, cv=kf, scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
        est = clone(est).fit(X[cols], y)
        m = metrics(yte, est.predict(Xte[cols]))
        fitted[name] = (est, cols)
        rows.append({"Model": name, "complexity": cx, "CV R2": cv["test_r2"].mean(), "CV RMSE": -cv["test_rmse"].mean(),
                     "CV RMSE SE": cv["test_rmse"].std() / np.sqrt(5), "Train R2": r2_score(y, est.predict(X[cols])),
                     "Test R2": m["R2"], "Test RMSE": m["RMSE"], "Test MAE": m["MAE"]})
    return fitted, pd.DataFrame(rows)


def select_final(ev):
    """One-standard-error rule: simplest multi-variable model within 1 SE of the best CV RMSE."""
    cand = ev[ev["complexity"] >= 2]
    best = cand.loc[cand["CV RMSE"].idxmin()]
    within = cand[cand["CV RMSE"] <= best["CV RMSE"] + best["CV RMSE SE"]]
    return within.sort_values(["complexity", "CV RMSE"]).iloc[0]["Model"], best["Model"]


def predict_one(fitted, name, values: dict):
    model, cols = fitted[name]
    return float(model.predict(pd.DataFrame([values])[cols])[0])
