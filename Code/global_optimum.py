"""Global optimum of one configuration: the ISO's SOC programme over the whole run period in one LP (m2/global_opt.py).

It is the benchmark of the chained runs and gives the AE track its start energy and end value w' = pi of every day.
Output: <out>/dk1_global<run_name>.pkl = dict(G (global_opt.solve), info, dates, config (the options of the run)).

    python global_optimum.py --run-name _main                                   (800 MWh, 100 batteries, from 1 Oct)
    python global_optimum.py --run-name _grid_E192_N10 --first-day 106 --storage-mwh 192 --n-batteries 10
"""
import argparse
import os
import pickle

import numpy as np

from m2.system import all_cases
from m2 import global_opt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run-name", required=True, help="the result file is dk1_global<run-name>.pkl")
ap.add_argument("--first-day", type=int, default=0, help="first day (0 = 1 Oct 2024; the grid starts at 106 = 15 Jan 2025)")
ap.add_argument("--storage-mwh", type=float, default=None, help="total storage (MWh); default 8 MWh per battery")
ap.add_argument("--n-batteries", type=int, default=100, help="number of batteries")
ap.add_argument("--n-days", type=int, default=0, help="only this many days (0 = until 30 Apr 2025)")
ap.add_argument("--out", default="results", help="folder of the result files")
a = ap.parse_args()

cases, info = all_cases(n_batteries=a.n_batteries, total_mwh=a.storage_mwh)
cases = cases[a.first_day:]
if a.n_days:
    cases = cases[:a.n_days]
D = np.concatenate([c["D"][0] for c in cases])
R = np.concatenate([c["generators"][0]["blocks"][0][1] for c in cases])

G = global_opt.solve(D, R, info["block_mw"], info["block_cost"], cases[0]["ess"])
print(f"{len(cases)} days, {G['size']['variables']} variables, {G['seconds']:.0f} s; V = {G['V']:.0f} EUR")

os.makedirs(a.out, exist_ok=True)
config = dict(first_day=a.first_day, n_days=len(cases), storage_mwh=a.storage_mwh, n_batteries=a.n_batteries)
pickle.dump(dict(G=G, info=info, dates=info["dates"][a.first_day:a.first_day + len(cases)], config=config),
            open(os.path.join(a.out, f"dk1_global{a.run_name}.pkl"), "wb"))
