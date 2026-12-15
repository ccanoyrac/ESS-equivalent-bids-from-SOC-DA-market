"""Computation time per day of the market clearing in both worlds, and of the owners' steps, against the number of
batteries N (800 MWh, LEAR owners, 10 evaluation days of the grid runs; Section 7.5 of the report).
The problems are rebuilt from the stored runs (same start energy, end values and bids); the hourly clearing must
reproduce the stored prices.   usage: python timing/time_clearing.py  -> results/clearing_times.pkl"""
import os, sys, time, copy, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scipy.optimize as so
from m2 import VOLL
from m2 import soc_design, hourly_market
from m2.system import all_cases
from m2.experiment import noisy
from m2.owner import end_value, hourly_bids

RES = os.environ.get("M2_RESULTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))

LOG = []


def timed(*a, **k):                     # linprog that records solver time and problem size
    t0 = time.perf_counter()
    r = so.linprog(*a, **k)
    dt = time.perf_counter() - t0
    nrow = lambda A: 0 if A is None else (A.shape[0] if hasattr(A, "shape") else len(A))
    LOG.append((dt, len(a[0] if a else k["c"]), nrow(k.get("A_eq")) + nrow(k.get("A_ub"))))
    return r


# both markets now call the timed linprog
soc_design.linprog = timed
hourly_market.linprog = timed

load = lambda f: pickle.load(open(os.path.join(RES, f), "rb"))
out, DAYS = {}, list(range(162, 212, 5))

for N in [1, 10, 30, 100, 200]:
    E = 800
    run = f"_w48_grid_E{E}_N{N}_lear1"
    cases, _ = all_cases(n_batteries=N, total_mwh=E)
    A = load(f"dk1_bench{run}.pkl")["bench"]
    rB = load(f"dk1_lear1{run}.pkl")
    H, TY = rB["H"], rB["TYPES"]
    res = dict(A=[], B=[], plan=[], bid=[])

    for d in DAYS:
        k = d - 106

        # ---- world A: the ISO's LP, with the stored start energy and end values
        case = copy.deepcopy(cases[d])
        for S, s0, w in zip(case["ess"], A[d]["s0"], A[d]["w48"]):
            S["soc_start"] = float(s0)
            S["w_account"] = float(w)
        c = soc_design.with_shedding(case)
        LOG.clear()
        t0 = time.perf_counter()
        soc_design.solve(c)
        tw = time.perf_counter() - t0
        res["A"].append(dict(t=LOG[0][0], var=LOG[0][1], con=LOG[0][2], wall=tw))

        # ---- owners: 48-hour plan + w', then the bids (with the stored w')
        fc = H["fc"][k]
        s0 = np.asarray(H["s0"][k])
        w = np.asarray(H["w48"][k])
        tp = tb = 0.0
        blocks = []
        for e in range(N):
            F = noisy(fc[TY[e]] if TY[e] in fc else fc[0], [11, k, e], jitter=True)
            S = dict(cases[d]["ess"][e], soc_start=float(s0[e]))
            t0 = time.perf_counter()
            end_value(S, F, F)
            tp += time.perf_counter() - t0
            t0 = time.perf_counter()
            _, bl = hourly_bids(dict(S, w_account=float(w[e])), F, e, k)
            tb += time.perf_counter() - t0
            blocks.append(bl)
        res["plan"].append(tp / N)
        res["bid"].append(tb / N)

        # ---- world B: 24 hourly clearings; the prices must equal the stored ones
        LOG.clear()
        t0 = time.perf_counter()
        da = hourly_market.clear_day(cases[d], blocks, VOLL)
        tw = time.perf_counter() - t0
        res["B"].append(dict(t=sum(x[0] for x in LOG), var=max(x[1] for x in LOG), con=max(x[2] for x in LOG), wall=tw,
                             lam_err=float(np.abs(da["lam"] - np.asarray(H["lam"][k])).max())))

    out[N] = res
    med = lambda L, key: np.median([x[key] for x in L])
    print(N, "world A: %.3f s (%d variables, %d constraints) | world B: %.3f s (24 LPs, up to %d variables) | owner: plan %.3f s, bids %.3f s"
          " | price check %.1e" % (med(res["A"], "t"), res["A"][0]["var"], res["A"][0]["con"], med(res["B"], "t"), res["B"][0]["var"],
                                   np.median(res["plan"]), np.median(res["bid"]), max(x["lam_err"] for x in res["B"])), flush=True)

pickle.dump(out, open(os.path.join(RES, "clearing_times.pkl"), "wb"))
