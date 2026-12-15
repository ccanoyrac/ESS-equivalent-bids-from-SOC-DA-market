"""Time of one LEAR forecast (24 LASSO models, W = 84) and of one direct forecast of tomorrow, one process."""
import os, sys, time, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from m2.system import all_cases
from m2.lear import Lear

RES = os.environ.get("M2_RESULTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))

cases, info = all_cases()
L = Lear(np.array([c["D"][0] for c in cases]), np.array([c["generators"][0]["blocks"][0][1] for c in cases]),
         np.array(list(pd.to_datetime(info["dates"]).dayofweek)))

# price history of the main LEAR run (world B)
P = np.array(pickle.load(open(os.path.join(RES, "dk1_lear1_w48_main_lear1.pkl"), "rb"))["H"]["lam"])
out = dict(today=[], next=[])

for d in (150, 170, 190):
    t0 = time.perf_counter()
    L.forecast(P, d, 84)
    out["today"].append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    L.forecast_next(P, d, 84)
    out["next"].append(time.perf_counter() - t0)

print({k: np.round(v, 1) for k, v in out.items()})
