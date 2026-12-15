"""World B: the existing hourly market, days chained, against the world A of the same run (dk1_bench<suf>.pkl).

Every day each battery
  1. forecasts today's and tomorrow's prices from world B's own price history (types as in world_a.py);
     perfect owners use today's optimal prices lambda* of world A for their bids, but compute w' from LEAR
     forecasts on world A's price history (like the LEAR owners of world A);
  2. computes its end value w' from a 48-hour plan (owner.end_value) and turns today's plan into hourly bids;
then the market clears every hour, real time repairs undeliverable schedules, and the day's welfare is compared with
world A's (dSW = SW_A - SW_B). Output: <out>/dk1_<mode><suf>.pkl = dict(H, MODE, ERR, TYPES, info, ndone)."""
import copy
import os
import pickle
import time

import numpy as np

from m2 import T, DT, ERR
from m2.experiment import arguments, Experiment, noisy
from m2.owner import end_value, hourly_bids
from m2.hourly_market import evaluate, profit

a = arguments(__doc__)
X = Experiment(a)
MODE, WIN = a.mode, a.window
B = pickle.load(open(os.path.join(a.out, f"dk1_bench{a.run_name}.pkl"), "rb"))["bench"][a.first_day:]     # world A, one dict per day
INFO = dict(X.info_all, dates=X.dates)
NDAY, N, TYPES = X.n_days, X.N, X.types
ESS = X.cases[0]["ess"]
SMAX = np.array([S["soc_max"] for S in ESS])
W_ = np.array([S["w_account"] for S in ESS])                      # accounting values of stored energy

P = np.zeros((NDAY, T))                                   # world B's price history
H = {k: [] for k in ["lam", "SW", "dSW", "V", "shed", "und", "prof", "fc", "G0", "GC", "P0", "PC", "spill", "s0", "sT", "comp"]}
S0 = np.array(B[0]["s0"], float) if "s0" in B[0] else np.zeros(N)   # owners start where the ISO starts
t0 = time.time()

for d in range(NDAY):
    case = copy.deepcopy(X.cases[d])
    b = B[d]
    for S, x in zip(case["ess"], S0):
        S["soc_start"] = float(x)
    ESSd = case["ess"]

    # ---- 1. common forecasts of today (fc) and tomorrow (fcn), by type (0 or the LEAR window)
    fc, fcn = {}, {}
    if MODE == "perfect":
        fc[0] = b["lam"].copy()
    elif MODE == "persistence" or d == 0:
        fc[0] = (b["lam0"] if d == 0 else P[d - 1]).copy()

    if MODE == "perfect":                                 # tomorrow: LEAR on world A's prices
        LA = np.array([B[j]["lam"] for j in range(d + 1)] + [np.zeros(T)] * (NDAY - d - 1))
        fcn[0] = X.lear.forecast_next(LA, d, WIN) if d >= 8 else (b["lam0"] if d == 0 else LA[d - 1]).copy()
    elif MODE == "persistence" or d == 0:
        fcn[0] = fc[0].copy()

    for W in X.windows:                                   # lear1 / lear3
        if d == 0:
            fc[W] = b["lam0"].copy()
            fcn[W] = fc[W].copy()
        else:
            fc[W] = X.lear.forecast(P, d, W)
            fcn[W] = X.lear.forecast_next(P, d, W) if d >= 8 else fc[W].copy()

    # ---- 2. each battery: own forecasts, end value w', bids
    F = [noisy(fc[TYPES[e]] if TYPES[e] in fc else fc[0], [11, d, e], jitter=True) for e in range(N)]
    ESSb = ESSd
    if d + 1 < NDAY:                                      # last day: w' = w
        F2 = [noisy(fcn[TYPES[e]] if TYPES[e] in fcn else fcn[0], [13, d, e]) for e in range(N)]
        Fw = F
        if MODE == "perfect":                             # w' from LEAR forecasts on world A's prices, not from lambda*
            f1 = b["lam0"].copy() if d == 0 else X.lear.forecast(LA, d, WIN)
            Fw = [noisy(f1, [11, d, e]) for e in range(N)]
        wv = [end_value(S, Fw[e], F2[e]) for e, S in enumerate(ESSd)]
        ESSb = [dict(S, w_account=x) for S, x in zip(ESSd, wv)]
        H.setdefault("w48", []).append(np.array(wv))
    bl = [hourly_bids(S, F[e], e, d) for e, S in enumerate(ESSb)]

    # ---- 3. market, real time, welfare
    out = evaluate(case, [x[1] for x in bl])
    da = out["da"]
    w = out["welfare"]
    lam = np.array(da["lam"])
    P[d] = lam

    # profit of each battery, minus the value of the energy it inherited (so that it telescopes like the welfare)
    pr = [profit(S, da["p"][e], da["g"][e], out["p_rt"][e], out["g_rt"][e], out["s_rt"][e][-1], da["lam"]) - S["w_account"] * S["soc_start"]
          for e, S in enumerate(ESSd)]
    sT = np.clip(np.array([out["s_rt"][e][-1] for e in range(N)], float), 0.0, SMAX)
    SWd = w["SW"] - float(np.dot(W_, S0))                 # the value of the inherited energy is subtracted (telescopes)

    # ---- record the day; tomorrow starts with the energy left tonight
    H["lam"].append(lam)
    H["SW"].append(SWd)
    H["dSW"].append(b["SW"] - SWd)
    H["s0"].append(S0.copy())
    H["sT"].append(sT.copy())
    H["V"].append(b["V"])
    H["comp"].append(dict(gen=w["gen"], red=w["red"], shed=w["shed"], deg=w["deg"], term=w["term"], term0=float(np.dot(W_, S0)),
                          cons=float(np.dot(da["lam"], case["D"][0]) * DT)))
    S0 = sT
    H["shed"].append(DT * out["shed_rt"].sum())
    H["und"].append(out["undeliverable"])
    H["prof"].append(np.array(pr))
    H["fc"].append({k: v.copy() for k, v in fc.items()})
    H["spill"].append(DT * out["spill"])
    H["G0"].append(np.array([x[0]["g0"] for x in bl], np.float32))      # offered discharge
    H["GC"].append(np.array(da["g"], np.float32))                        # cleared discharge
    H["P0"].append(np.array([x[0]["p0"] for x in bl], np.float32))      # offered charge
    H["PC"].append(np.array(da["p"], np.float32))                        # cleared charge

    print(d, X.dates[d], "dSW/V %.1f%%" % (100 * H["dSW"][-1] / max(b["V"], 1.0)), "gap %.1f" % np.abs(lam - b["lam"]).mean(),
          "shed %.0f (opt %.0f)" % (H["shed"][-1], b["shed"].sum()), "%.0fs" % (time.time() - t0), flush=True)
    if (d + 1) % 20 == 0 or d == NDAY - 1:                # save every 20 days and at the end
        pickle.dump(dict(H=H, MODE=MODE, ERR=ERR, TYPES=TYPES, info=INFO, ndone=d + 1),
                    open(os.path.join(a.out, f"dk1_{MODE}{a.run_name}.pkl"), "wb"))
