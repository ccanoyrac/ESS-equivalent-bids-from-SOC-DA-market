import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
"""Shared setup for the perfect-competition experiments (M1-M3) on Baldick's 6x4 h day
with diversified batteries."""
import sys, copy, numpy as np
def _find_code():
    """Folder that contains src/ (the model code): M2_CODE, or the first parent folder that has src/verify_price_based.py or Code/src/."""
    if os.environ.get("M2_CODE"): return os.environ["M2_CODE"]
    d = HERE
    for _ in range(6):
        if os.path.isfile(os.path.join(d, "src", "verify_price_based.py")): return d
        if os.path.isfile(os.path.join(d, "Code", "src", "verify_price_based.py")): return os.path.join(d, "Code")
        d = os.path.dirname(d)
    return "/home/claude/work/repo/Code"
CODE = _find_code()
sys.path.insert(0, os.path.join(CODE, "src")); sys.path.insert(0, CODE)
import verify_equivalence as ve
import verify_price_based as vpb
from src.experiments import bids, market, benchmark, runner, welfare, realtime
from src.experiments.config import RealTime
from src.experiments.baldick_ext import ExtSettings, extended_case
from scipy.optimize import linprog

PSI = 10.0
VOLL = 1000.0

DUR = os.environ.get("DUR")   # battery duration in hours (smax/pbar); unset = Baldick's 0.8 h (1.25 MW/MWh)

SYS = os.environ.get("SYS", "a10")   # 'a10' (reduced Baldick, 6x4 h) | 'ext' (full extended system, default settings)
TEXT = int(os.environ.get("T", "24"))  # resolution of the 'ext' system (must divide 288)

def a10(n_ess=10, seed=1):
    kw = {} if DUR is None else dict(ess_power_ratio=1.0 / float(DUR))
    if SYS == "ext":
        return extended_case(ExtSettings(T=TEXT, n_ess=n_ess, seed=seed, **kw))
    st = ExtSettings(T=6, n_thermal=1, n_ess=n_ess, seed=seed, sigma_demand=0.0, sigma_renew=0.0,
                     equal_ess_size=True, wear_range=(0.5, 5.0), **kw)
    return extended_case(st)

def noess_prices(case):
    c = copy.deepcopy(case); c["ess"] = []; c = benchmark.with_shedding_generator(c, VOLL)
    lp, res, _ = ve.build(c, "SOC"); y, _, _ = ve.duals(c, lp, res)
    return np.array([y["lam", 0, t] for t in range(c["T"])])

def plan_sw(case, q_blocks, P, G, Sfin, shed):
    """Welfare of a dispatch (same convention as benchmark.SW_star: inelastic demand value dropped)."""
    dT = case["dT"]; cost = 0.0; j = 0
    for Gn in case["gens"]:
        for c, _ in Gn["blocks"]:
            cost += dT * c * q_blocks[j].sum(); j += 1
    for e, S in enumerate(case["ess"]):
        cost += dT * (S["eps"] * P[e].sum() + S["zet"] * G[e].sum()) - S["w"] * Sfin[e]
    return -cost - dT * VOLL * shed.sum()

# --- patch for the open real-time bug: if the batteries' net injection exceeds demand,
#     generators cannot go below zero; let the surplus be spilled at the premium psi.
_orig = realtime.redispatch_hour
def _redispatch_hour(case, t, q_da_t, net_supply_needed, psi, voll):
    if net_supply_needed >= -1e-9:
        return _orig(case, t, q_da_t, max(net_supply_needed, 0.0), psi, voll)
    r = _orig(case, t, q_da_t, 0.0, psi, voll)
    SPILL.append((t, -net_supply_needed))
    return r
SPILL = []
realtime.redispatch_hour = _redispatch_hour


class _SerialPool:
    """Stand-in for multiprocessing.Pool when running one process per job (Windows has no 'fork')."""
    def map(self, f, it, chunksize=None): return [f(x) for x in it]
    def close(self): pass
    def join(self): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


def get_pool(n):
    import multiprocessing as _mp
    if n > 1 and "fork" in _mp.get_all_start_methods():
        return _mp.get_context("fork").Pool(n)
    return _SerialPool()
