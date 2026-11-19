"""Computational burden on the extended Baldick system.

Design: T in {24, 48, 96, 144, 288} x E in {1, 10, 50, 200} x seeds 1..5. For every case both
formats are solved (HiGHS dual simplex and interior point); the existing format uses the
equivalent bids built from the SOC duals, and max |dlam| checks that prices coincide.
Times are solver-only (matrix construction excluded): median of 3 runs, or 1 run when a
single solve takes more than 10 s. Results are appended to scripts/out/burden_ext.jsonl.
"""
import json, sys, time, platform
from pathlib import Path
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import computational_burden as cb
from scipy.optimize import linprog

OUT = Path(__file__).with_name("out"); OUT.mkdir(exist_ok=True)
F = OUT / "burden_ext.jsonl"
TS, ES, SEEDS = [24, 48, 96, 144, 288], [1, 10, 50, 200], [1, 2, 3, 4, 5]


def timed(prob, method):
    cvec, Aub, bub, Aeq, beq, bnd, _ = prob
    ts = []
    while True:
        t0 = time.perf_counter()
        r = linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnd, method=method)
        ts.append(time.perf_counter() - t0); assert r.status == 0, r.message
        if len(ts) == 3 or ts[0] > 10: return r, float(np.median(ts)), len(ts)


done = set()
if F.exists():
    for line in open(F):
        d = json.loads(line); done.add((d["T"], d["E"], d["seed"]))
meta = dict(python=platform.python_version(), scipy=scipy.__version__, cpu=platform.processor() or platform.machine())
for seed in SEEDS:
    for E in ES:
        for T in TS:
            if (T, E, seed) in done: continue
            I = cb.instance_ext(T, E, seed)
            P = cb.build(I, "SOC")
            r, ts_soc, n1 = timed(P, "highs-ds")
            _, ti_soc, _ = timed(P, "highs-ipm")
            dT, S = I["dT"], I["ess"]
            lam = r.eqlin.marginals[:T] / dT
            pi = -r.eqlin.marginals[T:].reshape(E, T)
            nmu = -r.ineqlin.marginals.reshape(E, T, 2)
            u = S["a"][:, None] * (pi - nmu[:, :, 0]) - S["eps"][:, None]
            c = S["zet"][:, None] + S["b"][:, None] * (pi + nmu[:, :, 1])
            Pc = cb.build(I, "CD", u, c)
            rc, ts_cd, _ = timed(Pc, "highs-ds")
            _, ti_cd, _ = timed(Pc, "highs-ipm")
            (ms, ns, zs), (mc, nc, zc) = cb.size(P), cb.size(Pc)
            d = dict(T=T, E=E, seed=seed, rows_soc=ms, rows_cd=mc, cols_soc=ns, cols_cd=nc, nnz_soc=zs, nnz_cd=zc,
                     simplex_soc=ts_soc, simplex_cd=ts_cd, ipm_soc=ti_soc, ipm_cd=ti_cd, runs=n1,
                     dlam=float(np.abs(rc.eqlin.marginals[:T] / dT - lam).max()), **meta)
            with open(F, "a") as fh: fh.write(json.dumps(d) + "\n")
            print(f"seed {seed} E {E:3d} T {T:3d}  simplex {ts_soc:8.3f}/{ts_cd:6.3f}  ipm {ti_soc:7.3f}/{ti_cd:6.3f}  "
                  f"dlam {d['dlam']:.0e}", flush=True)
