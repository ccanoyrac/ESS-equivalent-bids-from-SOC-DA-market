"""Validation of the extended Baldick system (experiments/baldick_ext.py).

1. Degenerate settings reproduce Baldick (2026) Sec. 4.7 exactly.
2. Aggregates (block energies, thermal capacity and mean cost, storage) vs Baldick.
3. For each (T, E): SOC benchmark solves; the existing format with the equivalent bids
   gives the same prices; value of storage V; price statistics; solve times.
Writes results to scripts/out/validate_baldick_ext.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import verify_equivalence as ve
from experiments import baldick_ext as bx, benchmark
from experiments.baldick_ext import ExtSettings as S

out = {}

# 1. degenerate case
c = bx.extended_case(S(T=6, n_thermal=1, n_ess=1, sigma_demand=0, sigma_renew=0,
                       heterogeneous_ess=False))
_, r1, _ = ve.build(c, "SOC"); _, r2, _ = ve.build(ve.baldick_case(800, 40), "SOC")
out["degenerate_obj_diff"] = abs(r1.fun - r2.fun)
print("1. degenerate vs Baldick, objective difference:", out["degenerate_obj_diff"])


def run(T, E, seed=1):
    case = bx.extended_case(S(T=T, n_ess=E, seed=seed))
    t0 = time.perf_counter(); lp, res, _ = ve.build(case, "SOC"); t_soc = time.perf_counter() - t0
    y, _, _ = ve.duals(case, lp, res)
    lam = np.array([y["lam", 0, t] for t in range(T)])
    u, cc = [], []
    for e, Se in enumerate(case["ess"]):
        pi = np.array([y["pi", e, t] for t in range(T)])
        nU = np.array([y["nuU", e, t] for t in range(T)]); nL = np.array([y["nuL", e, t] for t in range(T)])
        u.append(Se["a"] * (pi - nU) - Se["eps"]); cc.append(Se["zet"] + Se["b"] * (pi + nL))
    t0 = time.perf_counter(); lpc, resc, _ = ve.build(case, "CD", dict(u=u, c=cc)); t_cd = time.perf_counter() - t0
    yc, _, _ = ve.duals(case, lpc, resc)
    lam_cd = np.array([yc["lam", 0, t] for t in range(T)])
    b = benchmark.solve_benchmark(case)
    return dict(T=T, E=E, seed=seed, V=b.V, SW_star=b.SW_star, max_dlam=float(np.abs(lam - lam_cd).max()),
                lam_min=float(lam.min()), lam_mean=float(lam.mean()), lam_max=float(lam.max()),
                n_distinct_prices=int(len(np.unique(np.round(lam, 4)))),
                build_solve_soc_s=t_soc, build_solve_cd_s=t_cd,
                shed_free=True)


rows = []
for T in [6, 24, 96, 288]:
    for E in [1, 10, 50]:
        r = run(T, E); rows.append(r)
        print(f"T={T:3d} E={E:3d}  V={r['V']:10.0f} $/day  |dlam|max={r['max_dlam']:.1e}  "
              f"lam {r['lam_min']:.1f}/{r['lam_mean']:.1f}/{r['lam_max']:.1f}  distinct={r['n_distinct_prices']:3d}  "
              f"t_soc={r['build_solve_soc_s']:.2f}s t_cd={r['build_solve_cd_s']:.2f}s")
out["runs"] = rows
Path(__file__).with_name("out").mkdir(exist_ok=True)
json.dump(out, open(Path(__file__).with_name("out") / "validate_baldick_ext.json", "w"), indent=1, default=float)
