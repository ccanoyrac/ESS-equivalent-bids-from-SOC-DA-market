"""AE track: single days of world B from the global optimum of the same configuration (dk1_global<run_name>.pkl).

    ae2   perfect prices: every battery forecasts lambda* of the global optimum, x (1 + U(-2 %, 2 %)) to break ties.
    ae3   artificial errors (m2/errors.py): lambda* + bias + common and own AR(1) errors, for each setting and draw.

Every day is independent: the batteries start with the global optimum's energy and use w' = pi at midnight (m2/ae.py).
AE0 is the global optimum cut to the day. Output: <out>/dk1_<mode><run_name>.pkl = dict(days, mode, config, dates),
one dict per day (and per setting and draw in ae3) with SW_A (AE0), SW_B, loss = SW_A - SW_B, V_A, V_B, the market
results of world B and, in ae3, the realised error of the forecasts (MAE, RMSE, bias against lambda*).

    python ae.py ae2 --run-name _main [--n-days 10] [--workers 4]
    python ae.py ae3 --run-name _main --days-file results/ae_main/representative_days.csv --draws 3 [--settings 0,1,2]
"""
import argparse
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from m2.system import all_cases
from m2.experiment import noisy
from m2 import ae, errors

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mode", choices=["ae2", "ae3"], help="experiment of the AE track")
ap.add_argument("--run-name", required=True, help="run name of the global optimum; the result is dk1_<mode><run-name>.pkl")
ap.add_argument("--n-days", type=int, default=0, help="only the first days (0 = all days of the global optimum)")
ap.add_argument("--days-file", default="", help="csv with a column 'day' (e.g. the representative days): only those days")
ap.add_argument("--settings", default="", help="ae3: settings of m2/errors.py, e.g. 0,1,2 (default: all)")
ap.add_argument("--draws", type=int, default=3, help="ae3: draws of every setting")
ap.add_argument("--workers", type=int, default=1, help="days solved in parallel")
ap.add_argument("--out", default="results", help="folder of the result files")
a = ap.parse_args()

# the global optimum and the same system (cases) it was solved on
GLOBAL = pickle.load(open(os.path.join(a.out, f"dk1_global{a.run_name}.pkl"), "rb"))
G, CONFIG = GLOBAL["G"], GLOBAL["config"]
CASES = all_cases(n_batteries=CONFIG["n_batteries"], total_mwh=CONFIG["storage_mwh"])[0][CONFIG["first_day"]:][:CONFIG["n_days"]]
N = len(CASES[0]["ess"])
DAYS = (pd.read_csv(a.days_file)["day"].astype(int).tolist() if a.days_file else list(range(a.n_days or len(CASES))))
SETTINGS = [int(k) for k in a.settings.split(",")] if a.settings else list(range(len(errors.SETTINGS)))
JOBS = ([(d, None, None) for d in DAYS] if a.mode == "ae2"
        else [(d, k, r) for k, r, d in itertools.product(SETTINGS, range(a.draws), DAYS)])


def one_day(job):
    """AE0 (global optimum cut to day d) and world B on day d (in ae3 under setting k, draw r)."""
    d, k, r = job
    A = ae.ae0_day(G, d)
    if a.mode == "ae2":
        forecasts = [noisy(A["lam"], [11, d, e], jitter=True) for e in range(N)]
    else:
        forecasts = errors.forecasts(A["lam"], N, k, r, d)
    B = ae.world_b_day(CASES[d], G, d, forecasts)
    err = np.array(forecasts) - A["lam"]
    B.update(day=d, date=GLOBAL["dates"][d], setting=k, draw=r, SW_A=A["SW"], SW_B=B["SW"], loss=A["SW"] - B["SW"],
             SWno=A["SWno"], V_A=A["V"], V_B=B["SW"] - A["SWno"], lam_A=A["lam"],
             err_mae=float(np.abs(err).mean()), err_rmse=float(np.sqrt((err ** 2).mean())), err_bias=float(err.mean()))
    return B


if __name__ == "__main__":
    t0 = time.time()
    days = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(one_day, JOBS):
            days.append(r)
            print(f"{r['day']:3d} {r['date']}  setting {r['setting']} draw {r['draw']}  V_A {r['V_A']:9.0f}  V_B {r['V_B']:9.0f}  "
                  f"loss {r['loss']:8.0f}  MAE {r['err_mae']:.2f}  {time.time() - t0:.0f}s", flush=True)
    for r in days:                           # keep the files small: drop the per-battery offers of ae3
        if a.mode == "ae3":
            for key in ("offered_charge", "offered_discharge", "cleared_charge", "cleared_discharge"):
                r.pop(key, None)
    suffix = f"_{a.settings.replace(',', '-')}" if a.settings else ""
    pickle.dump(dict(days=days, mode=a.mode, config=CONFIG, days_run=DAYS, settings=SETTINGS, draws=a.draws,
                     error_settings=errors.SETTINGS), open(os.path.join(a.out, f"dk1_{a.mode}{a.run_name}{suffix}.pkl"), "wb"))
    print(f"{len(JOBS)} days, {time.time() - t0:.0f} s")
