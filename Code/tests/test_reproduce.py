"""Check that the code reproduces stored results: reruns the first days of some runs and compares, number by number,
with the result files of the full runs (the last simulated day is excluded: there w' = w by construction).
Runs made on the same kind of machine agree exactly; across machines (e.g. Windows vs Linux) the solvers can differ in
the last digits, so differences up to TOL are accepted and reported.

  python tests/test_reproduce.py --stored results --days 25            # grid E192 N10 (lear1, perfect)
  python tests/test_reproduce.py --stored results --days 25 --main     # also the main runs of the persistence and lear3 owners
"""
import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TOL = 1e-6
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [("_w48_grid_E192_N10_lear1", "lear1", ["--first-day", "106", "--window", "56", "--storage-mwh", "192", "--n-batteries", "10"]),
         ("_w48_grid_E192_N10_perfect", "perfect", ["--first-day", "106", "--window", "56", "--storage-mwh", "192", "--n-batteries", "10"])]
MAIN = [("_w48_main_persistence", "persistence", ["--first-day", "0", "--window", "84"]), ("_w48_main_lear3", "lear3", ["--first-day", "0", "--window", "84"])]


def run(tmp, suf, mode, args, days, stored):
    """Rerun the first `days` days of one run into the folder tmp."""
    cmd = lambda s: [sys.executable, os.path.join(HERE, s), mode, "--run-name", suf, "--out", tmp, "--n-days", str(days)] + args
    if mode == "perfect":                       # perfect owners use the world A of the lear1 owners (stored)
        shutil.copyfile(os.path.join(stored, f"dk1_bench{suf}.pkl"), os.path.join(tmp, f"dk1_bench{suf}.pkl"))
    else:
        subprocess.run(cmd("world_a.py"), check=True, cwd=HERE, stdout=subprocess.DEVNULL)
    subprocess.run(cmd("world_b.py"), check=True, cwd=HERE, stdout=subprocess.DEVNULL)


def diff(x, y):
    """Largest absolute difference between two numbers, arrays or dicts of them."""
    if isinstance(x, dict):
        return max([diff(x[k], y[k]) for k in x] + [0.0])
    return float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) if np.size(x) else 0.0


def compare(tmp, suf, mode, days, stored, d0):
    """Largest difference in world A (all fields) and in world B (by field), over the days rerun."""
    A1 = pickle.load(open(os.path.join(tmp, f"dk1_bench{suf}.pkl"), "rb"))["bench"]
    A0 = pickle.load(open(os.path.join(stored, f"dk1_bench{suf}.pkl"), "rb"))["bench"]
    dA = max(diff({k: A1[d][k] for k in ("lam", "SW", "V", "SWno", "p", "g", "s", "shed", "lam0", "s0", "w48")},
                  {k: A0[d][k] for k in ("lam", "SW", "V", "SWno", "p", "g", "s", "shed", "lam0", "s0", "w48")})
             for d in range(d0, d0 + days - 1))

    H1 = pickle.load(open(os.path.join(tmp, f"dk1_{mode}{suf}.pkl"), "rb"))["H"]
    H0 = pickle.load(open(os.path.join(stored, f"dk1_{mode}{suf}.pkl"), "rb"))["H"]
    dB = {k: max(diff(H1[k][d], H0[k][d]) for d in range(days - 1)) for k in H1 if k != "w48"}
    dB["w48"] = max(diff(H1["w48"][d], H0["w48"][d]) for d in range(days - 1))
    return dA, dB


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored", required=True)
    ap.add_argument("--days", type=int, default=25)
    ap.add_argument("--main", action="store_true")
    a = ap.parse_args()

    ok = True
    for suf, mode, args in CASES + (MAIN if a.main else []):
        with tempfile.TemporaryDirectory() as tmp:
            run(tmp, suf, mode, args, a.days, a.stored)
            dA, dB = compare(tmp, suf, mode, a.days, a.stored, int(args[1]))
        worst = max([dA] + list(dB.values()))
        print(f"{suf:32s} world A max diff {dA:.1e} | world B max diff {max(dB.values()):.1e}",
              "identical" if worst == 0 else ("OK (within %.0e)" % TOL if worst <= TOL else dB), flush=True)
        ok &= worst <= TOL

    print("REPRODUCED" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)
