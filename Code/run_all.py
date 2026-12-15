"""Run all experiments of the report, in parallel, one process per job (Windows, Linux, macOS).

Job = one configuration and one owner type: first world A (world_a.py), then world B (world_b.py) against it.
Perfect and lear1 owners share world A (copied, not rerun). Finished jobs are skipped: stop and restart at will.

  python run_all.py --scope test --workers 2      # 2 jobs of 12 days, checks the installation (about 1 minute)
  python run_all.py --scope full --workers 8      # main runs (4 owner types) + 5x5 grid with lear1 and perfect owners
  python run_all.py --summary                     # table of results -> results/summary_w48.csv
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
LOG = os.path.join(OUT, "logs")
ENV = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")   # one core per job
E_GRID = [48, 192, 384, 800, 1600]                        # total storage (MWh)
N_GRID = [1, 10, 30, 100, 200]                            # number of batteries


def jobs(scope):
    """(run name, owner type, arguments)"""
    if scope == "test":
        return [(f"_test_{m}", m, ["--first-day", "106", "--window", "56", "--storage-mwh", "192", "--n-batteries", "10", "--n-days", "12"]) for m in ("lear1", "perfect")]

    J = [(f"_w48_main_{m}", m, ["--first-day", "0", "--window", "84"]) for m in ("lear1", "lear3", "persistence", "perfect")]   # 800 MWh, 100 batteries
    for E in sorted(E_GRID, reverse=True):                                   # largest first: the longest jobs start early
        for N in sorted(N_GRID, reverse=True):
            for m in ("lear1", "perfect"):
                J.append((f"_w48_grid_E{E}_N{N}_{m}", m, ["--first-day", "106", "--window", "56", "--storage-mwh", str(E), "--n-batteries", str(N)]))
    return J


A_DONE = {}   # world A of the lear1 jobs, which the perfect jobs copy


def run(job):
    """One job: world A (unless its file exists), then world B. Returns (run name, status, seconds)."""
    suf, mode, args = job
    fA, fB = os.path.join(OUT, f"dk1_bench{suf}.pkl"), os.path.join(OUT, f"dk1_{mode}{suf}.pkl")

    # perfect owners: wait for the lear1 world A of the same configuration and copy it
    if mode == "perfect" and not os.path.exists(fA):
        lsuf = suf[: -len("perfect")] + "lear1"
        if lsuf in A_DONE:
            A_DONE[lsuf].wait()
        if os.path.exists(os.path.join(OUT, f"dk1_bench{lsuf}.pkl")):
            shutil.copyfile(os.path.join(OUT, f"dk1_bench{lsuf}.pkl"), fA)

    if os.path.exists(fB):
        if suf in A_DONE:
            A_DONE[suf].set()
        return suf, "skipped", 0.0

    cmd = lambda script: [sys.executable, os.path.join(HERE, script), mode, "--run-name", suf, "--out", OUT] + args
    env = dict(os.environ, **ENV)
    t0 = time.time()

    try:
        if not os.path.exists(fA):
            with open(os.path.join(LOG, f"A{suf}.log"), "w") as lg:
                if subprocess.call(cmd("world_a.py"), env=env, cwd=HERE, stdout=lg, stderr=subprocess.STDOUT):
                    return suf, f"FAILED world A (see {LOG}/A{suf}.log)", time.time() - t0
    finally:
        if suf in A_DONE:                                 # release the perfect job waiting for this world A
            A_DONE[suf].set()

    with open(os.path.join(LOG, f"B{suf}.log"), "w") as lg:
        if subprocess.call(cmd("world_b.py"), env=env, cwd=HERE, stdout=lg, stderr=subprocess.STDOUT):
            return suf, f"FAILED world B (see {LOG}/B{suf}.log)", time.time() - t0
    return suf, "done", time.time() - t0


def summary():
    """Mean over the evaluation days (main: last 100, grid: last 50): value of storage V (world A), loss of world B."""
    import pickle, numpy as np, pandas as pd
    rows = []
    for suf, mode, args in jobs("full") + jobs("test"):
        fA, fB = [os.path.join(OUT, f) for f in (f"dk1_bench{suf}.pkl", f"dk1_{mode}{suf}.pkl")]
        if not (os.path.exists(fA) and os.path.exists(fB)):
            continue

        A = [r for r in pickle.load(open(fA, "rb"))["bench"] if r is not None]
        H = pickle.load(open(fB, "rb"))["H"]
        n = len(H["dSW"])
        k = slice(n - min(100 if "main" in suf else (50 if "grid" in suf else n), n), n)    # evaluation days
        dS, V = np.array(H["dSW"][k]), np.array(H["V"][k])
        opt = dict(zip(args[::2], args[1::2]))

        rows.append(dict(run=suf.strip("_"), mode=mode, days=n, E=opt.get("--storage-mwh", "800"), N=opt.get("--n-batteries", "100"),
                         V_A=V.mean(), loss_B=dS.mean(), loss_pct=100 * dS.sum() / max(V.sum(), 1.0),
                         wA=np.mean([r["w48"].mean() for r in A[k]]), wB=np.mean([w.mean() for w in H.get("w48", [np.nan])]),
                         profit_B=np.mean([p.sum() for p in H["prof"][k]])))

    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "summary_w48.csv"), index=False)
    pd.set_option("display.width", 200)
    print(T.round(1).to_string() if len(T) else "no finished runs yet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", choices=["test", "full"], default="full")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(LOG, exist_ok=True)

    if a.summary:
        summary()
        sys.exit()

    J = jobs(a.scope)
    t0 = time.time()
    for suf, mode, _ in J:
        if mode == "lear1":
            A_DONE[suf] = threading.Event()

    print(f"{len(J)} jobs, {a.workers} workers; logs in {LOG}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, j) for j in J])):
            suf, st, dt = f.result()
            print(f"[{i + 1}/{len(J)}] {suf}: {st} ({dt / 60:.1f} min, total {(time.time() - t0) / 60:.1f} min)", flush=True)
    summary()
