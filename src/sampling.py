import numpy as np
from scipy.stats import qmc
from sklearn.preprocessing import PolynomialFeatures
from .pxp import PARAMETER_NAMES, PARAMETER_BOUNDS


def sample_parameter_vectors(number_of_samples, seed):
    rng = np.random.default_rng(seed)

    lower_bounds = PARAMETER_BOUNDS[:, 0]
    upper_bounds = PARAMETER_BOUNDS[:, 1]

    parameter_vectors = rng.uniform(low=lower_bounds, high=upper_bounds, size=(number_of_samples, len(PARAMETER_NAMES)))

    return parameter_vectors


def sample_lhs_vectors(number_of_samples, seed, include_bare=True):
    sampler = qmc.LatinHypercube(d=len(PARAMETER_NAMES), seed=seed)
    scaled = qmc.scale(sampler.random(n=number_of_samples), PARAMETER_BOUNDS[:, 0], PARAMETER_BOUNDS[:, 1])

    if include_bare:
        return np.vstack([np.zeros((1, len(PARAMETER_NAMES))), scaled])

    return scaled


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