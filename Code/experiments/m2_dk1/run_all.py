"""Launcher for the w' experiments (works on Windows, Linux and macOS).

Each job = one configuration and one owner mode:
  1) world A : dk1_bench_w48.py   (SOC/ISO design, every battery sends its own w')
  2) world B : dk1_m2.py MODE     (hourly bids, every battery uses its own w'), compared against that world A
Jobs run in parallel as separate processes (one core each). Finished jobs are skipped, so you can stop and restart.

  python run_all.py --scope reduced --workers 8          # main runs + grid with lear1 (about half the work)
  python run_all.py --scope full    --workers 8          # main runs + grid with lear1 and perfect
  python run_all.py --scope test    --workers 2          # 2 tiny jobs (12 days) to check the installation
  python run_all.py --summary                            # table of results (summary_w48.csv)
"""
import argparse, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results"); LOG = os.path.join(HERE, "logs")
BASE = dict(THERMAL="cont", KTH="210", ERR="0.02", CHAIN="1", H48="1", W48RULE="mid", PAR="1",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
E_GRID = [48, 192, 384, 800, 1600]; N_GRID = [1, 10, 30, 100, 200]


def jobs(scope):
    J = []
    if scope == "perfect":                                                   # only the perfect-price runs (world A taken from lear1)
        return [j for j in jobs("full") if j[1] == "perfect"]
    if scope == "test":
        for m in ["lear1", "perfect"]:
            J.append((f"_test_{m}", m, dict(D0="106", WIN="56", TOTMWH="192", NESS="10", NDAYS="12")))
        return J
    for m in ["lear1", "lear3", "naive", "perfect"]:                       # main: 1 Oct 2024 - Apr 2025, 800 MWh, 100 batteries (lear1 before perfect: they share world A)
        J.append((f"_w48_main_{m}", m, dict(D0="0", WIN="84")))
    modes = ["lear1"] if scope == "reduced" else ["lear1", "perfect"]
    for E in sorted(E_GRID, reverse=True):                                  # biggest first (longest jobs start early)
        for N in sorted(N_GRID, reverse=True):
            for m in modes:
                J.append((f"_w48_grid_E{E}_N{N}_{m}", m, dict(D0="106", WIN="56", TOTMWH=str(E), NESS=str(N))))
    return J


A_DONE = {}   # world A of the LEAR owners, shared with the perfect owners (their w' come from the same forecasts)


def run(job):
    suf, mode, env = job
    fA = os.path.join(OUT, f"dk1_bench{suf}.pkl")
    if mode == "perfect" and not os.path.exists(fA):
        lsuf = suf[: -len("perfect")] + "lear1"; fL = os.path.join(OUT, f"dk1_bench{lsuf}.pkl")
        if lsuf in A_DONE: A_DONE[lsuf].wait()
        if os.path.exists(fL): shutil.copyfile(fL, fA)
    fB = os.path.join(OUT, f"dk1_{mode}{suf}.pkl")
    if os.path.exists(fB):
        if suf in A_DONE: A_DONE[suf].set()
        return suf, "skipped", 0.0
    e = dict(os.environ, **BASE, **env, SUF=suf, FC=mode, M2_OUT=OUT)
    t0 = time.time()
    try:
        if not os.path.exists(fA):
            with open(os.path.join(LOG, f"A{suf}.log"), "w") as lg:
                if subprocess.call([sys.executable, os.path.join(HERE, "dk1_bench_w48.py")], env=e, stdout=lg, stderr=subprocess.STDOUT):
                    return suf, "FAILED world A (see logs/A%s.log)" % suf, time.time() - t0
    finally:
        if suf in A_DONE: A_DONE[suf].set()
    with open(os.path.join(LOG, f"B{suf}.log"), "w") as lg:
        if subprocess.call([sys.executable, os.path.join(HERE, "dk1_m2.py"), mode], env=e, stdout=lg, stderr=subprocess.STDOUT):
            return suf, "FAILED world B (see logs/B%s.log)" % suf, time.time() - t0
    return suf, "done", time.time() - t0


def summary():
    import pickle, numpy as np, pandas as pd
    rows = []
    for suf, mode, env in jobs("full") + jobs("test"):
        fA, fB = [os.path.join(OUT, f) for f in (f"dk1_bench{suf}.pkl", f"dk1_{mode}{suf}.pkl")]
        if not (os.path.exists(fA) and os.path.exists(fB)): continue
        A = [r for r in pickle.load(open(fA, "rb"))["bench"] if r is not None]; H = pickle.load(open(fB, "rb"))["H"]
        n = len(H["dSW"]); nev = 100 if "main" in suf else (50 if "grid" in suf else n)   # evaluation window (last days)
        k = slice(n - min(nev, n), n)
        dS, V = np.array(H["dSW"][k]), np.array(H["V"][k])
        rows.append(dict(run=suf.strip("_"), mode=mode, days=n, E=env.get("TOTMWH", "800"), N=env.get("NESS", "100"),
                         V_A=V.mean(), loss_B=dS.mean(), loss_pct=100 * dS.sum() / max(V.sum(), 1.0),
                         wA=np.mean([r["w48"].mean() for r in A[k]]), wB=np.mean([w.mean() for w in H.get("w48", [np.nan])]),
                         profit_B=np.mean([p.sum() for p in H["prof"][k]])))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(HERE, "summary_w48.csv"), index=False)
    pd.set_option("display.width", 200); print(T.round(1).to_string() if len(T) else "no finished runs yet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["test", "reduced", "full", "perfect"], default="reduced")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    if a.summary:
        summary(); sys.exit()
    J = jobs(a.scope); t0 = time.time()
    for suf, mode, _ in J:
        if mode == "lear1": A_DONE[suf] = threading.Event()
    print(f"{len(J)} jobs, {a.workers} workers; logs in {LOG}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, j) for j in J])):
            suf, st, dt = f.result()
            print(f"[{i + 1}/{len(J)}] {suf}: {st} ({dt / 60:.1f} min, total {(time.time() - t0) / 60:.1f} min)", flush=True)
    summary()
