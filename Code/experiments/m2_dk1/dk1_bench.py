"""Daily SOC benchmark of the scaled DK1 system: lambda*_d, SW*_d, V_d, battery plans and no-ESS prices.
Run from the repo's Code directory."""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import multiprocessing as mp
from dk1_system import all_cases, VOLL as V0

CASES, INFO = all_cases()

CHAIN = os.environ.get("CHAIN", "0") == "1"   # 1: each day starts with the ISO's own end-of-previous-day SOC


def one(d, s0=None, wv=None):
    case = CASES[d]
    if s0 is not None or wv is not None:
        case = copy.deepcopy(case)
        if s0 is not None:
            for S, x in zip(case["ess"], s0): S["s0"] = float(x)
        if wv is not None:
            for S, x in zip(case["ess"], wv): S["w"] = float(x)
    c = benchmark.with_shedding_generator(case, V0)
    b = benchmark.solve_benchmark(c, voll=V0)
    shed_idx = len(c["gens"]) - 1   # the shedding block is the last generator block
    q = np.array(b.q_star)
    lam0 = noess_prices(CASES[d])
    return dict(lam=b.lam_star[0], SW=b.SW_star, V=b.V, SWno=b.SW_noESS, p=np.array(b.p_star), g=np.array(b.g_star),
                s=np.array(b.s_star), shed=q[-1], lam0=lam0,
                s0=np.array([S["s0"] for S in case["ess"]]))

if __name__ == "__main__":
    t0 = time.time()
    D0 = int(os.environ.get("D0", "0"))
    if CHAIN:   # sequential: day d needs the end SOC of day d-1
        R = [None] * D0; s0 = np.zeros(len(CASES[0]["ess"]))
        for d in range(D0, len(CASES)):
            r = one(d, s0); R.append(r)
            smax = np.array([S["smax"] for S in CASES[d]["ess"]])
            s0 = np.clip(r["s"][:, -1], 0.0, smax)
    else:
        with get_pool(int(os.environ.get("PAR", "2"))) as P:
            R = [None] * D0 + P.map(one, range(D0, len(CASES)))
    out = dict(info=INFO, bench=R)
    pickle.dump(out, open(os.path.join(HERE, "dk1_bench" + os.environ.get("SUF", "") + ".pkl"), "wb"))
    R2 = [r for r in R if r is not None]
    V = np.array([r["V"] for r in R2]); sh = np.array([r["shed"].sum() for r in R2])
    print("done %.0fs" % (time.time() - t0), "V mean %.0f min %.0f max %.0f" % (V.mean(), V.min(), V.max()),
          "days with shed in SOC optimum", (sh > 1e-6).sum(), "shed MWh total %.0f" % sh.sum())
    L = np.array([r["lam"] for r in R2]); print("lam* mean %.1f, share of hours at VOLL %.3f" % (L.mean(), (L >= V0 - 1e-6).mean()))
