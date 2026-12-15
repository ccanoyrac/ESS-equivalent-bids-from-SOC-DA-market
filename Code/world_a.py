"""World A: the SOC design, days chained. Every day each battery sends the ISO its own end value w'.

w' comes from the battery's 48-hour plan (owner.end_value) with its forecasts:
  today    : persistence = yesterday's price of world A; lear1/lear3 = LEAR on world A's price history;
             perfect = like lear1 (so perfect and lear1 owners share world A);
  tomorrow : direct LEAR forecast of day d+1 on world A's history (persistence: today's forecast).
Welfare counts stored energy at the fixed accounting value w, so the sum over the days telescopes.
Output: <out>/dk1_bench<suf>.pkl = dict(info, bench=[one dict per day], FC)."""
import os
import pickle
import time

import numpy as np

from m2 import T
from m2.experiment import arguments, Experiment, noisy
from m2.owner import end_value
from m2.soc_design import clear_day, prices_without_storage

a = arguments(__doc__)
X = Experiment(a)
FC = a.mode
N, nd, D0 = X.N, X.n_days, a.first_day
ess = X.cases[0]["ess"]
wfix = np.array([S["w_account"] for S in ess])                    # accounting values of stored energy
smax = np.array([S["soc_max"] for S in ess])

PA = np.zeros((nd, T))                                    # world A's price history
s0 = np.zeros(N)                                          # the batteries start empty
R = [None] * D0
t0 = time.time()
ty = X.types if FC in ("lear1", "lear3") else np.full(N, a.window)

for k in range(nd):
    d = D0 + k
    case = X.cases_all[d]
    Sd = [dict(S, soc_start=float(x)) for S, x in zip(case["ess"], s0)]

    # ---- forecasts of tomorrow (f2) and of today (f1), by LEAR window
    f2 = {W: X.lear.forecast_next(PA, k, W) if (k >= 8 and FC != "persistence") else None for W in (X.windows or [a.window])}
    if k == 0:
        f1 = {W: prices_without_storage(case) for W in f2}
    elif FC == "persistence":
        f1 = {W: PA[k - 1].copy() for W in f2}
    else:
        f1 = {W: X.lear.forecast(PA, k, W) for W in f2}

    # ---- each battery's own forecasts and its end value w' (last day: the accounting value w)
    F1 = [noisy(f1[ty[e]], [11, k, e]) for e in range(N)]
    F2 = [noisy(f2[ty[e]] if f2[ty[e]] is not None else f1[ty[e]], [13, k, e]) for e in range(N)]
    wv = wfix.copy() if k + 1 >= nd else np.array([end_value(S, F1[e], F2[e]) for e, S in enumerate(Sd)])

    # ---- the ISO clears the day
    r = clear_day(case, s0, wv)
    r["lam0"] = prices_without_storage(case)
    sT = np.clip(r["s"][:, -1], 0.0, smax)

    # welfare with the energy kept counted at w, not at w'
    r["SW_w48"] = r["SW"]
    r["SW"] = r["SW"] - float(np.dot(wv - wfix, sT - s0))
    r["V"] = r["SW"] - r["SWno"]
    r["w48"] = wv

    # ---- record the day; tomorrow starts with the energy left tonight
    R.append(r)
    PA[k] = r["lam"]
    s0 = sT
    print(k, X.dates[k], "V %.0f" % r["V"], "w' mean %.1f" % wv.mean(), "%.0fs" % (time.time() - t0), flush=True)

os.makedirs(a.out, exist_ok=True)
pickle.dump(dict(info=X.info_all, bench=R, FC=FC), open(os.path.join(a.out, f"dk1_bench{a.run_name}.pkl"), "wb"))
print("saved", a.run_name, "%.0fs" % (time.time() - t0))
