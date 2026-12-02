import pipeline as P

data = P.prepare(raw, TARGET, test_size, int(SEED))
best1, slr, slr_te = P.fit_slr(data)
mlr, mlr_te = P.fit_mlr(data)
assump_table, vif, infl = P.assumption_tests(mlr, data["Xtr"])
cv_summary, boot, boot_draws = P.validate_estimator(data, n_boot=500)
fs_table, selected = P.feature_selection(data)
coefs, a_ridge, a_lasso = P.regularization(data)
fitted, ev = P.train_models(data, selected, (a_ridge, a_lasso))
final_model, best_cv = P.select_final(ev)
prediction = P.predict_one(fitted, final_model, input_values)
