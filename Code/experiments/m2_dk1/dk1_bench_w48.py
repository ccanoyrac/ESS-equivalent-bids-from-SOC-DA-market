"""World A (SOC design, chained days) where every battery sends the ISO its own end value w'.

Each day d and battery e:  w'_e = mid-rule value of energy at midnight from a 48-h price-taker plan that starts at
the battery's SOC in world A, using
  today    : the owner's forecast of today's prices (FC=naive / lear1 / lear3); FC=perfect computes w' like lear1
             (LEAR on world A's history, no iteration), so its world A equals the LEAR one;
  tomorrow : direct LEAR d+1 forecast trained on world A's own lambda* history (no perfect prices), D6: no end
             value at hour 48.
Welfare is still counted with the fixed w (so the chained sum telescopes).

usage:  FC=perfect|naive|lear1|lear3  SUF=_w48_<tag>  [D0 WIN ERR PAR NDAYS TOTMWH NESS ...]  python dk1_bench_w48.py
output: dk1_bench{SUF}.pkl  (same structure as dk1_bench.py, so dk1_m2.py can use it as world A)"""
import os, sys, pickle, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
FC = os.environ.get("FC", "lear1")
OUTSUF = os.environ.get("SUF", f"_w48_{FC}")
os.environ["SUF"] = "_none_"                  # dk1_m2 is only used as a library here (no benchmark file needed)
sys.argv = ["x", FC]
import dk1_m2 as M                            # _w48, lear_forecast, lear_next, TYPES, WINDOWS, ERR, D0 slicing
import dk1_bench as BB
from common import get_pool

D0 = M.D0; WIN = M.WIN; T = 24
TOL = float(os.environ.get("FPTOL", "0.05")); MAXIT = int(os.environ.get("FPMAXIT", "5"))


def noisy(base, seed):
    r = np.random.default_rng(seed)
    return np.maximum(base * (1 + r.uniform(-M.ERR, M.ERR, T)), 0.0)


if __name__ == "__main__":
    pool = get_pool(M.PAR)
    ess = BB.CASES[D0]["ess"]; N = len(ess)
    wfix = np.array([S["w"] for S in ess]); smax = np.array([S["smax"] for S in ess])
    nd = M.NDAY                                # days counted from D0
    PA = np.zeros((nd, T)); s0 = np.zeros(N); R = [None] * D0; t0 = time.time()
    for k in range(nd):
        d = D0 + k
        Sd = [dict(S, s0=float(x)) for S, x in zip(BB.CASES[d]["ess"], s0)]
        last = k + 1 >= nd

        def w_of(F1, F2):
            return wfix.copy() if last else np.array(pool.map(M._w48, [(S, F1[e], F2[e]) for e, S in enumerate(Sd)]))

        # tomorrow's forecasts, by owner type (perfect / naive owners use the WIN window)
        b2 = {}
        for W in (M.WINDOWS or [WIN]):
            b2[W] = M.lear_next(PA, k, W, pool) if (k >= 8 and FC != "naive") else None   # naive: yesterday for both days
        it = 0
        # perfect owners compute w' exactly like the LEAR owners (forecasts on world A's price history, no iteration):
        # their world A is therefore identical to the one of the LEAR owners; perfect prices only enter in world B.
        if True:
            if k == 0: b1 = {W: BB.noess_prices(BB.CASES[d]) for W in b2}
            elif FC == "naive": b1 = {W: PA[k - 1].copy() for W in b2}
            else: b1 = {W: M.lear_forecast(PA, k, W, pool) for W in b2}
            ty = M.TYPES if FC in ("lear1", "lear3") else np.full(N, WIN)
            F1 = [noisy(b1[ty[e]], [11, k, e]) for e in range(N)]
            F2 = [noisy(b2[ty[e]] if b2[ty[e]] is not None else b1[ty[e]], [13, k, e]) for e in range(N)]
            wv = w_of(F1, F2); r = BB.one(d, s0, wv); it = 1
        sT = np.clip(r["s"][:, -1], 0.0, smax)
        corr = float(np.dot(wv - wfix, sT - s0))     # solver counted w'(sT-s0); count it with the fixed w instead
        r["SW_w48"] = r["SW"]; r["SW"] = r["SW"] - corr; r["V"] = r["SW"] - r["SWno"]; r["w48"] = wv; r["it"] = it
        R.append(r); PA[k] = r["lam"]; s0 = sT
        print(k, M.INFO["dates"][k], "V %.0f" % r["V"], "w' mean %.1f" % wv.mean(), "it %d" % it, "%.0fs" % (time.time() - t0), flush=True)
    pickle.dump(dict(info=BB.INFO, bench=R, FC=FC), open(os.path.join(M.OUTD, f"dk1_bench{OUTSUF}.pkl"), "wb"))
    print("saved", OUTSUF, "%.0fs" % (time.time() - t0))
