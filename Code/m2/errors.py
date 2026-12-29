"""Artificial forecast errors of the AE track (AE3).

Battery e forecasts, for hour t of day d,
    lambda_hat_e,t = max(0, lambda*_t + b + c * (eta_t + eta_e,t))
    eta_t   common error, the same for every battery;  eta_e,t  own error of battery e
    each an AR(1) path over the day: x_t = rho x_t-1 + sqrt(1 - rho^2) xi_t (stationary), with variance share s for the
    common part and 1 - s for the own part; xi normal, or Student t with 3 degrees of freedom (heavy tails), scaled
    to unit variance; c is set so that the mean absolute error of the random part, b excluded, equals the target MAE.
The clip at 0 (no negative prices in the model) changes the realised errors, so they are recorded with every run.

Seeds: common path [31, setting, draw, d], own path [37, setting, draw, d, e]: every setting, draw, day and battery
has its own reproducible numbers, and the same day and battery see the same draw in every run.
"""
import numpy as np

from . import T

# the sweep: one change at a time around the base setting (MAE 4 EUR/MWh, about LEAR's)
BASE = dict(mae=4.0, share=0.5, rho=0.8, shape="normal", bias=0.0)
SETTINGS = [
    dict(BASE, name="base"),
    dict(BASE, name="mae1", mae=1.0), dict(BASE, name="mae2", mae=2.0), dict(BASE, name="mae8", mae=8.0),
    dict(BASE, name="own_only", share=0.0), dict(BASE, name="common_only", share=1.0),
    dict(BASE, name="heavy_tails", shape="t3"),
    dict(BASE, name="no_persistence", rho=0.0),
    dict(BASE, name="bias_down", bias=-2.0), dict(BASE, name="bias_up", bias=2.0),
]


def _innovations(rng, n, shape):
    """n draws of unit variance: normal, or Student t with 3 degrees of freedom (variance 3) divided by sqrt(3)."""
    return rng.standard_normal(n) if shape == "normal" else rng.standard_t(3, n) / np.sqrt(3.0)


def _ar1(rng, rho, shape, n_paths=1):
    """Stationary AR(1) paths of unit variance over the T hours (n_paths x T)."""
    xi = _innovations(rng, n_paths * T, shape).reshape(n_paths, T)
    x = np.empty_like(xi)
    x[:, 0] = xi[:, 0]
    for t in range(1, T):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1.0 - rho ** 2) * xi[:, t]
    return x


_SCALE = {}


def scale(setting):
    """c such that the random part c (sqrt(s) eta + sqrt(1-s) eta_e) has the target MAE (computed once by simulation)."""
    key = (setting["share"], setting["rho"], setting["shape"])
    if key not in _SCALE:
        rng = np.random.default_rng(2026)
        common = _ar1(rng, setting["rho"], setting["shape"], 20000)
        own = _ar1(rng, setting["rho"], setting["shape"], 20000)
        unit = np.sqrt(setting["share"]) * common + np.sqrt(1.0 - setting["share"]) * own
        _SCALE[key] = 1.0 / np.mean(np.abs(unit))
    return setting["mae"] * _SCALE[key]


def forecasts(lam_star, n_batteries, k, draw, d):
    """The forecasts of every battery for day d under setting number k (SETTINGS[k]) and draw number `draw`."""
    st = SETTINGS[k]
    c = scale(st)
    common = _ar1(np.random.default_rng([31, k, draw, d]), st["rho"], st["shape"])[0]
    out = []
    for e in range(n_batteries):
        own = _ar1(np.random.default_rng([37, k, draw, d, e]), st["rho"], st["shape"])[0]
        err = st["bias"] + c * (np.sqrt(st["share"]) * common + np.sqrt(1.0 - st["share"]) * own)
        out.append(np.maximum(lam_star + err, 0.0))
    return out
