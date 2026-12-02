# Statistical vs Machine Learning Models for Water Quality Prediction

Statistical Modeling (24AM5PCSML) AAT, Dept. of Machine Learning, B.M.S College of Engineering.

| | |
|---|---|
| Dataset | Kaggle *Water Potability* (`water_potability.csv`) |
| Target | `ph` (continuous; changeable in the app) |
| SDG | SDG 6: Clean Water and Sanitation |
| Team | Add names and USNs here |

## Overview
The project compares classical statistical regression with machine-learning models for predicting a water-quality parameter from the other measurements.

- **Phase 1:** simple and multiple linear regression, assumption tests, cross-validation and bootstrap.
- **Phase 2:** feature selection, Ridge/LASSO, Random Forest and Gradient Boosting, model comparison and final model selection.
- A **Streamlit app** lets you explore every step and make predictions.

## Workflow
```mermaid
flowchart TD
  A[Load data, split 80/20, impute on train] --> B[Exploratory data analysis]
  B --> C[Simple and multiple regression]
  C --> D[Assumption tests]
  D --> E[Cross-validation and bootstrap]
  E --> F[Feature selection, Ridge, LASSO]
  F --> G[Random Forest, Gradient Boosting]
  G --> H[Compare models, select final]
  H --> I[Streamlit app]
  H --> J[Word report]
```

## Project structure
```
.
├── app.py              # Streamlit UI
├── pipeline.py         # Importable analysis functions (no report code)
├── aat_pipeline.py     # Full analysis + Word report generator
├── requirements.txt
├── data/               # put water_potability.csv here
└── assets/             # logo, flowchart source
```

## Setup
```bash
git clone https://github.com/<your-username>/aat-water-potability.git
cd aat-water-potability
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Download `water_potability.csv` from Kaggle and place it in `data/` (or upload it from the app sidebar).

## Run the app
```bash
streamlit run app.py
```

| Tab | Content |
|---|---|
| EDA | Summary statistics, histograms, correlation heatmap |
| Phase 1: Regression | Simple and multiple linear regression, coefficients, R² |
| Assumptions | Linearity, normality, homoscedasticity, independence, VIF, diagnostic plots |
| Validation | Repeated 5-fold CV, bootstrap standard errors and intervals |
| Phase 2: Model comparison | Baseline, linear, Ridge, LASSO, Random Forest, Gradient Boosting |
| Predict | Enter measurements and get a prediction from the chosen model |

## Generate the Word report (optional)
```bash
python aat_pipeline.py data/water_potability.csv ph assets/logo.png
```
Creates `AAT_SML_Report.docx` and a `figs/` folder. LibreOffice is optional and only fills in the table-of-contents page numbers.

## Using `pipeline.py`
```python
import pipeline as P

data = P.prepare(raw_df, "ph", test_size=0.2, seed=42)
mlr, mlr_test = P.fit_mlr(data)
fitted, ev = P.train_models(data)
final_model, best_cv = P.select_final(ev)
```

## Method notes
- Rows with a missing target are dropped; predictor gaps are filled with **training-set medians** only, so there is no test-set leakage.
- All models are compared on identical 5-fold CV splits and the same 20% hold-out set.
- Final model: **one-standard-error rule**, i.e. the simplest multi-variable model within one standard error of the best CV RMSE.
- A mean-only baseline is included so weak models cannot look better than they are.

## Results (target = `ph`, seed 42)
- Linear models explain almost none of the variance (test R² near 0).
- Random Forest is the final model: test R² ≈ 0.10, RMSE ≈ 1.47, MAE ≈ 1.17, against a baseline RMSE of ≈ 1.55.
- The predictors are only weakly related to the target, so the model is suitable for **screening and filling sensor gaps only**, not for replacing laboratory measurement.

## Limitations
The dataset is a single snapshot with unknown sampling design and no time or location information. Re-validate on local data before any real use.

## Deploy
Push to GitHub, then at [share.streamlit.io](https://share.streamlit.io) choose the repo, branch `main` and main file `app.py`.
