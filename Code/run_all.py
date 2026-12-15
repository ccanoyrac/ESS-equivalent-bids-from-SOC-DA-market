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
    """(run name, owner type, options)"""
    if scope == "test":
        return [(f"_test_{m}", m, ["--first-day", "106", "--window", "56", "--storage-mwh", "192", "--n-batteries", "10", "--n-days", "12"]) for m in ("lear1", "perfect")]

    J = [(f"_w48_main_{m}", m, ["--first-day", "0", "--window", "84"]) for m in ("lear1", "lear3", "persistence", "perfect")]   # 800 MWh, 100 batteries
    for E in sorted(E_GRID, reverse=True):                                   # largest first: the longest jobs start early
        for N in sorted(N_GRID, reverse=True):
            for m in ("lear1", "perfect"):
                J.append((f"_w48_grid_E{E}_N{N}_{m}", m, ["--first-day", "106", "--window", "56", "--storage-mwh", str(E), "--n-batteries", str(N)]))
    return J


WORLD_A_READY = {}   # one signal per lear1 job: its world A is ready (the perfect job of the same configuration copies it)


def world_b_finished(file_b, options):
    """True if the world B file holds every day of the run. world_b.py saves every 20 days, so a run that was stopped
    leaves a file with fewer days (ndone): that run is not finished and is done again."""
    import pickle
    if not os.path.exists(file_b):
        return False
    saved = pickle.load(open(file_b, "rb"))
    n_days = int(dict(zip(options[::2], options[1::2])).get("--n-days", 0)) or len(saved["info"]["dates"])
    return saved["ndone"] >= n_days


def run(job):
    """One job: world A (unless its file exists), then world B. Returns (run name, status, seconds)."""
    run_name, owner_type, options = job
    file_a = os.path.join(OUT, f"dk1_bench{run_name}.pkl")
    file_b = os.path.join(OUT, f"dk1_{owner_type}{run_name}.pkl")

    # perfect owners: wait for the lear1 world A of the same configuration and copy it
    if owner_type == "perfect" and not os.path.exists(file_a):
        lear1_run_name = run_name[: -len("perfect")] + "lear1"
        if lear1_run_name in WORLD_A_READY:
            WORLD_A_READY[lear1_run_name].wait()
        if os.path.exists(os.path.join(OUT, f"dk1_bench{lear1_run_name}.pkl")):
            shutil.copyfile(os.path.join(OUT, f"dk1_bench{lear1_run_name}.pkl"), file_a)

    if world_b_finished(file_b, options):
        if run_name in WORLD_A_READY:
            WORLD_A_READY[run_name].set()
        return run_name, "skipped", 0.0

    command = lambda script: [sys.executable, os.path.join(HERE, script), owner_type, "--run-name", run_name, "--out", OUT] + options
    process_env = dict(os.environ, **ENV)
    start_time = time.time()

    try:
        if not os.path.exists(file_a):
            with open(os.path.join(LOG, f"A{run_name}.log"), "w") as log_file:
                if subprocess.call(command("world_a.py"), env=process_env, cwd=HERE, stdout=log_file, stderr=subprocess.STDOUT):
                    return run_name, f"FAILED world A (see {LOG}/A{run_name}.log)", time.time() - start_time
    finally:
        if run_name in WORLD_A_READY:                     # release the perfect job waiting for this world A
            WORLD_A_READY[run_name].set()

    with open(os.path.join(LOG, f"B{run_name}.log"), "w") as log_file:
        if subprocess.call(command("world_b.py"), env=process_env, cwd=HERE, stdout=log_file, stderr=subprocess.STDOUT):
            return run_name, f"FAILED world B (see {LOG}/B{run_name}.log)", time.time() - start_time
    return run_name, "done", time.time() - start_time


def summary():
    """Mean over the evaluation days (main: last 100, grid: last 50): value of storage V (world A), loss of world B."""
    import pickle, numpy as np, pandas as pd
    rows = []
    for run_name, owner_type, options in jobs("full") + jobs("test"):
        file_a, file_b = [os.path.join(OUT, f) for f in (f"dk1_bench{run_name}.pkl", f"dk1_{owner_type}{run_name}.pkl")]
        if not (os.path.exists(file_a) and os.path.exists(file_b)):
            continue

        A = [r for r in pickle.load(open(file_a, "rb"))["bench"] if r is not None]
        H = pickle.load(open(file_b, "rb"))["H"]
        n = len(H["dSW"])
        k = slice(n - min(100 if "main" in run_name else (50 if "grid" in run_name else n), n), n)    # evaluation days
        dS, V = np.array(H["dSW"][k]), np.array(H["V"][k])
        opt = dict(zip(options[::2], options[1::2]))

        rows.append(dict(run=run_name.strip("_"), mode=owner_type, days=n, E=opt.get("--storage-mwh", "800"), N=opt.get("--n-batteries", "100"),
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
    start_time = time.time()
    for run_name, owner_type, _ in J:
        if owner_type == "lear1":
            WORLD_A_READY[run_name] = threading.Event()

    print(f"{len(J)} jobs, {a.workers} workers; logs in {LOG}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, j) for j in J])):
            run_name, status, seconds = f.result()
            print(f"[{i + 1}/{len(J)}] {run_name}: {status} ({seconds / 60:.1f} min, total {(time.time() - start_time) / 60:.1f} min)", flush=True)
    summary()
