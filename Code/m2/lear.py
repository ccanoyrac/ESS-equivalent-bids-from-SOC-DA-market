"""LEAR price forecasts (Lago et al. 2021, simplified), refitted every day on the simulated price history P (days x 24).

One LASSO per delivery hour (penalty by 5-fold cross-validation over 20 values). Prices are scaled with the median and
MAD of the training window and transformed with asinh, so that spikes are compressed.

forecast(P, d, W): today's prices (day d). Inputs of a target day j: prices of j-1, j-2 and j-7, min and max of j-1,
    demand and renewables of j (taken as known), weekday dummies. Training days: the last W days before d.
forecast_next(P, d, W): tomorrow's prices (day d+1), a direct forecast made on day d: the same model trained for a
    two-day-ahead target (inputs: prices of d-1, d-2, d-6, min / max of d-1, demand / renewables / weekday of d+1).
With fewer than 14 training days both return yesterday's prices.
"""
import warnings

import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from . import T, VOLL

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MIN_TRAIN_DAYS = 14      # fewer training days: no LEAR, yesterday's prices instead


def _fit_hour(X_train, y_train, x_target):
    """LASSO of one delivery hour (penalty chosen by 5-fold CV); prediction at the inputs of the target day."""
    model = LassoCV(cv=5, alphas=20, max_iter=3000, random_state=0).fit(X_train, y_train)
    return float(model.predict(x_target[None, :])[0])


class Lear:
    """Forecasts on a price history P that grows day by day (world A's or world B's own prices)."""

    def __init__(self, demand, renewables, weekday):
        """demand, renewables: (days x 24) of the simulated period; weekday: (days,) 0 = Monday."""
        self.demand, self.renewables, self.weekday = demand, renewables, weekday

    def _inputs_today(self, P_scaled, j):
        """Inputs for target day j."""
        return np.concatenate([P_scaled[j - 1], P_scaled[j - 2], P_scaled[j - 7], [P_scaled[j - 1].min(), P_scaled[j - 1].max()],
                               self.demand[j], self.renewables[j], np.eye(7)[self.weekday[j]]])

    def _inputs_tomorrow(self, P_scaled, j):
        """Inputs for target day j+1, known on day j (the last day of the period repeats itself)."""
        n = min(j + 1, len(self.demand) - 1)
        return np.concatenate([P_scaled[j - 1], P_scaled[j - 2], P_scaled[j - 6], [P_scaled[j - 1].min(), P_scaled[j - 1].max()],
                               self.demand[n], self.renewables[n], np.eye(7)[self.weekday[n]]])

    def _fit_predict(self, P, d, W, train_days, inputs_of, targets):
        """Fit the 24 hourly models on the training days (inputs_of(day) -> its inputs; targets: the days whose prices
        are learnt) and predict from the inputs of day d."""
        # scale with the median and MAD of the training window (plus the 7 days its lags reach), then asinh
        first = max(7, d - W)
        window = P[max(0, first - 7):d]
        median = np.median(window)
        mad = max(np.median(np.abs(window - median)), 1.0)
        P_scaled = np.arcsinh((P - median) / mad)

        # inputs of the training days and of day d, standardised with the training days
        X_train = np.array([inputs_of(P_scaled, j) for j in train_days])
        x_target = inputs_of(P_scaled, d)
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        x_target = scaler.transform(x_target[None, :])[0]

        # one model per hour, then back to EUR/MWh
        y = np.array([_fit_hour(X_train, P_scaled[targets, h], x_target) for h in range(T)])
        return np.clip(np.sinh(y) * mad + median, 0.0, VOLL)

    def forecast(self, P, d, W):
        """Today's prices (day d) from the history P[:d], window W days."""
        train_days = list(range(max(7, d - W), d))
        if len(train_days) < MIN_TRAIN_DAYS:
            return P[d - 1].copy()
        return self._fit_predict(P, d, W, train_days, self._inputs_today, train_days)

    def forecast_next(self, P, d, W):
        """Tomorrow's prices (day d+1), made on day d from P[:d]: trained on the pairs (inputs of j, prices of j+1)."""
        train_days = list(range(max(7, d - W), d - 1))
        if len(train_days) < MIN_TRAIN_DAYS:
            return P[d - 1].copy()
        return self._fit_predict(P, d, W, train_days, self._inputs_tomorrow, [j + 1 for j in train_days])
