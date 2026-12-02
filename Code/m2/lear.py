"""LEAR price forecasts (Lago et al. 2021, simplified), refitted every day on the simulated price history P (days x 24).

One LASSO per hour (penalty by 5-fold CV over 20 values). Prices are scaled with the median and MAD of the training
window and transformed with asinh. Inputs for target day j: prices of j-1, j-2 and j-7, min and max of j-1, demand and
renewables of j (known), weekday dummies. Training days: the last W days (at least 14; otherwise yesterday's prices).
forecast_next is the direct forecast of day d+1 made on day d: the same model trained for the two-day-ahead target
(inputs: prices of d-1, d-2, d-6, min/max of d-1, demand / renewables / weekday of d+1).
"""
import warnings

import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from . import T, VOLL

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def _fit_hour(X, y, xq):
    """LASSO of one delivery hour (penalty chosen by 5-fold CV); prediction at the inputs xq."""
    m = LassoCV(cv=5, alphas=20, max_iter=3000, random_state=0).fit(X, y)
    return float(m.predict(xq[None, :])[0])


class Lear:
    """Forecasts on a price history P that grows day by day (world A's or world B's own prices)."""

    def __init__(self, demand, renewables, weekday):
        """demand, renewables: (days x 24) of the simulated period; weekday: (days,) 0 = Monday."""
        self.DEM, self.REN, self.DOW = demand, renewables, weekday

    def _x(self, Pt, j):            # inputs for target day j
        return np.concatenate([Pt[j - 1], Pt[j - 2], Pt[j - 7], [Pt[j - 1].min(), Pt[j - 1].max()],
                               self.DEM[j], self.REN[j], np.eye(7)[self.DOW[j]]])

    def _x_next(self, Pt, j):       # inputs for day j+1 known on day j
        n = min(j + 1, len(self.DEM) - 1)
        return np.concatenate([Pt[j - 1], Pt[j - 2], Pt[j - 6], [Pt[j - 1].min(), Pt[j - 1].max()],
                               self.DEM[n], self.REN[n], np.eye(7)[self.DOW[n]]])

    def _fit_predict(self, P, d, W, days, feats, target):
        """Fit the 24 hourly models on the training days and predict day d (feats builds the inputs of a day)."""
        # scale with the median and MAD of the training window, then asinh: spikes are compressed
        lo = max(7, d - W)
        hist = P[max(0, lo - 7):d]
        med = np.median(hist)
        mad = max(np.median(np.abs(hist - med)), 1.0)
        Pt = np.arcsinh((P - med) / mad)

        # inputs of the training days and of the day to forecast, standardised
        X = np.array([feats(Pt, j) for j in days])
        xq = feats(Pt, d)
        sc = StandardScaler().fit(X)
        Xs = sc.transform(X)
        xqs = sc.transform(xq[None, :])[0]

        # one model per hour, then back to EUR/MWh
        y = np.array([_fit_hour(Xs, Pt[target, h], xqs) for h in range(T)])
        return np.clip(np.sinh(y) * mad + med, 0.0, VOLL)

    def forecast(self, P, d, W):
        """Today's prices (day d) from the history P[:d], window W days."""
        days = list(range(max(7, d - W), d))
        if len(days) < 14:
            return P[d - 1].copy()
        return self._fit_predict(P, d, W, days, self._x, days)

    def forecast_next(self, P, d, W):
        """Tomorrow's prices (day d+1), made on day d from P[:d]."""
        days = list(range(max(7, d - W), d - 1))
        if len(days) < 14:
            return P[d - 1].copy()
        return self._fit_predict(P, d, W, days, self._x_next, [j + 1 for j in days])
