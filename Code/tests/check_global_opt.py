"""Check of the global optimum (m2/global_opt.py) on the first days of the main configuration.

Every day alone (the SOC programme of soc_design) with the global start energy and w' = pi at midnight must have the
same optimal value as the global solution evaluated in that day's problem: the global solution, cut to the day, is
optimal for the day. Prices may differ in degenerate hours and quantities are not unique (with w' = pi the battery is
indifferent to the energy kept at midnight), so they are reported, not asserted.

    python tests/check_global_opt.py [n_days]     (default 5)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from m2 import system, soc_design, global_opt  # noqa: E402

n_days = int(sys.argv[1]) if len(sys.argv) > 1 else 5
cases, info = system.all_cases(n_batteries=100, total_mwh=800.0)
cases = cases[:n_days]
D = np.concatenate([c["D"][0] for c in cases])
R = np.concatenate([c["generators"][0]["blocks"][0][1] for c in cases])
G = global_opt.solve(D, R, info["block_mw"], info["block_cost"], cases[0]["ess"])
print(f"global: {G['size']['variables']} variables, {G['seconds']:.1f} s, V = {G['V']:.0f} EUR")

for d, case in enumerate(cases):
    day = soc_design.with_shedding(dict(case, ess=[dict(b, soc_start=float(s0), w_account=float(w))
                                                   for b, s0, w in zip(case["ess"], G["soc_start"][d], G["w_end"][d])]))
    res, _ = soc_design.solve(day)
    h = slice(24 * d, 24 * d + 24)
    global_in_day = G["cost_by_hour"][h].sum() - float(G["w_end"][d] @ G["s"][:, h][:, -1])
    gap = res.fun - global_in_day
    dlam = np.abs(soc_design.prices(res, case) - G["lam"][h]).max()
    print(f"day {d:2d}: day optimum {res.fun:12.4f}, global in the day's problem {global_in_day:12.4f}, gap {gap:9.1e}, "
          f"max |price difference| {dlam:.3f}")
    assert abs(gap) <= 1e-6 * max(1.0, abs(global_in_day)), f"day {d}: the global solution is not optimal for the day"
print("ok: the global solution is optimal for every single day")
