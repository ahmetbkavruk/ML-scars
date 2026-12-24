import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

PARAMETER_NAMES = ("lambda2", "lambda3", "lambda22", "delta", "V")

PARAMETER_BOUNDS = np.array([
    [-0.2, 0.2],
    [-0.2, 0.2],
    [-0.2, 0.2],
    [-0.5, 0.5],
    [-0.5, 0.5]
])


def sample_parameter_vectors(number_of_samples, seed):
    rng = np.random.default_rng(seed)

    lower_bounds = PARAMETER_BOUNDS[:, 0]
    upper_bounds = PARAMETER_BOUNDS[:, 1]

    parameter_vectors = rng.uniform(low=lower_bounds, high=upper_bounds, size=(number_of_samples, len(PARAMETER_NAMES)))

    return parameter_vectors


def regression_data(df, feature_columns=None, target="score", degree=1, active_only=False):
    if feature_columns is None:
        feature_columns = PARAMETER_NAMES

    sub = df[df["score"] > 0.0] if active_only else df
    if len(sub) < 6:
        raise ValueError(f"Need at least 6 rows for cross-validated regression, got {len(sub)}.")

    X_raw = sub[list(feature_columns)].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X_raw)
    feature_names = poly.get_feature_names_out(feature_columns)
    degrees = poly.powers_.sum(axis=1)

    return X_poly, y, feature_names, degrees


def make_cv_splits(n_samples, seed=23):
    if n_samples < 6:
        raise ValueError(f"Need at least 6 rows for cross-validation, got {n_samples}.")

    outer_splits = min(5, max(2, n_samples // 10))
    inner_train = int(n_samples * (outer_splits - 1) / outer_splits)
    inner_splits = min(3, max(2, inner_train // 10))

    outer_cv = KFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    inner_cv = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)

    return outer_cv, inner_cv


def _fit_cv_pipeline(cv_estimator, fit_estimator, X, y, outer_cv):
    cv_pipe = make_pipeline(StandardScaler(), cv_estimator)
    if np.allclose(y, y[0]):
        cv_preds = np.full_like(y, y[0], dtype=float)
    else:
        cv_preds = cross_val_predict(cv_pipe, X, y, cv=outer_cv)

    pipe = make_pipeline(StandardScaler(), fit_estimator)
    pipe.fit(X, y)

    return pipe, cv_preds


def fit_ridge_cv(X, y, outer_cv, inner_cv, alphas=None):
    if alphas is None:
        alphas = np.logspace(-4, 4, 50)

    cv_estimator = RidgeCV(alphas=alphas, cv=inner_cv)
    fit_estimator = RidgeCV(alphas=alphas, cv=outer_cv)

    return _fit_cv_pipeline(cv_estimator, fit_estimator, X, y, outer_cv)


def fit_lasso_cv(X, y, outer_cv, inner_cv, max_iter=30000, seed=94):
    cv_estimator = LassoCV(cv=inner_cv, max_iter=max_iter, random_state=seed)
    fit_estimator = LassoCV(cv=outer_cv, max_iter=max_iter, random_state=seed)

    return _fit_cv_pipeline(cv_estimator, fit_estimator, X, y, outer_cv)


def regression_metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if np.allclose(y_true, y_true[0]):
        return 0.0, rmse

    return float(r2_score(y_true, y_pred)), rmse


def coefficient_table(feature_names, degrees, lasso_pipe, ridge_pipe, tol=1e-8):
    lasso_coef = lasso_pipe.named_steps["lassocv"].coef_
    ridge_coef = ridge_pipe.named_steps["ridgecv"].coef_
    active = np.abs(lasso_coef) > tol

    return (
        pd.DataFrame({
            "feature": feature_names,
            "degree": degrees,
            "lasso_coef": lasso_coef,
            "ridge_coef": ridge_coef,
            "active": active,
        })
        .sort_values(
            by=["lasso_coef", "ridge_coef"],
            key=lambda col: col.abs(),
            ascending=False,
        )
        .reset_index(drop=True)
    )