"""AE track: single days of world B from the global optimum of the same configuration (dk1_global<run_name>.pkl).

    ae2   perfect prices: every battery forecasts lambda* of the global optimum, x (1 + U(-2 %, 2 %)) to break ties.
    (ae3, artificial errors, follows.)

Every day is independent: the batteries start with the global optimum's energy and use w' = pi at midnight (m2/ae.py).
AE0 is the global optimum cut to the day. Output: <out>/dk1_<mode><run_name>.pkl = dict(days, mode, config, dates),
one dict per day with SW_A (AE0), SW_B, loss = SW_A - SW_B, V_A, V_B and the market results of world B.

    python ae.py ae2 --run-name _main [--n-days 10] [--workers 4]
"""
import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

from m2.system import all_cases
from m2.experiment import noisy
from m2 import ae

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mode", choices=["ae2"], help="experiment of the AE track")
ap.add_argument("--run-name", required=True, help="run name of the global optimum; the result is dk1_<mode><run-name>.pkl")
ap.add_argument("--n-days", type=int, default=0, help="only the first days (0 = all days of the global optimum)")
ap.add_argument("--workers", type=int, default=1, help="days solved in parallel")
ap.add_argument("--out", default="results", help="folder of the result files")
a = ap.parse_args()

# the global optimum and the same system (cases) it was solved on
GLOBAL = pickle.load(open(os.path.join(a.out, f"dk1_global{a.run_name}.pkl"), "rb"))
G, CONFIG = GLOBAL["G"], GLOBAL["config"]
CASES = all_cases(n_batteries=CONFIG["n_batteries"], total_mwh=CONFIG["storage_mwh"])[0][CONFIG["first_day"]:][:CONFIG["n_days"]]
N = len(CASES[0]["ess"])
N_DAYS = a.n_days or len(CASES)


def one_day(d):
    """AE0 (global optimum cut to day d) and world B on day d."""
    A = ae.ae0_day(G, d)
    if a.mode == "ae2":
        forecasts = [noisy(A["lam"], [11, d, e], jitter=True) for e in range(N)]
    B = ae.world_b_day(CASES[d], G, d, forecasts)
    B.update(day=d, date=GLOBAL["dates"][d], SW_A=A["SW"], SW_B=B["SW"], loss=A["SW"] - B["SW"], SWno=A["SWno"],
             V_A=A["V"], V_B=B["SW"] - A["SWno"], lam_A=A["lam"])
    return B


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        days = list(pool.map(one_day, range(N_DAYS)))
    for r in days:
        print(f"{r['day']:3d} {r['date']}  V_A {r['V_A']:9.0f}  V_B {r['V_B']:9.0f}  loss {r['loss']:8.0f}", flush=True)
    VA, VB = sum(r["V_A"] for r in days), sum(r["V_B"] for r in days)
    print(f"{N_DAYS} days, {time.time() - t0:.0f} s: V_A {VA:.0f}, V_B {VB:.0f}, loss {100 * (VA - VB) / VA:.1f} % of V_A")
    pickle.dump(dict(days=days, mode=a.mode, config=CONFIG, dates=GLOBAL["dates"][:N_DAYS]),
                open(os.path.join(a.out, f"dk1_{a.mode}{a.run_name}.pkl"), "wb"))
