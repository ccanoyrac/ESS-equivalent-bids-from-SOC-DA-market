"""M2 on the scaled DK1 system: a new day every iteration, 100 batteries of 2 h, hourly bids built at
opportunity cost from each battery's own price forecast (+-ERR individual multiplicative error).

MODE = perfect | naive | lear1 | lear3
  perfect : forecast = lambda*_d (sanity check: loss only from ties)
  naive   : forecast = yesterday's cleared price (day 0: prices without batteries)
  lear1   : one LEAR model for all batteries, window 84 days
  lear3   : three operator types, windows 56 / 84 / 112 days, batteries split evenly
LEAR (Lago et al. 2021, simplified): one LASSO per hour, inputs = prices of d-1, d-2, d-7 (24 each),
min/max of d-1, demand and renewables of day d (24 each, perfect), weekday dummies; prices
asinh-transformed after median/MAD scaling; penalty by 5-fold CV; refitted every day on the
simulated history. Fewer than 14 training days -> naive forecast.
Run from the repo's Code directory: python dk1_m2.py MODE
"""
import os, sys, pickle, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import multiprocessing as mp
from dk1_system import all_cases, VOLL as V0
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

MODE = sys.argv[1]
ERR = float(os.environ.get("ERR", "0.02"))
NDAYS = int(os.environ.get("NDAYS", "0")) or None
PAR = int(os.environ.get("PAR", "2"))
Q = os.environ.get("Q", "plan")          # plan: only the planned quantity | extra: plan + rest of capacity at +-0.01
START = int(os.environ.get("START", "0"))  # first day (only for MODE=perfect, which needs no history)
TAG = os.environ.get("TAG", "")
CHAIN = os.environ.get("CHAIN", "0") == "1"
H48 = os.environ.get("H48", "0") == "1"   # 1: owners plan today + tomorrow (48 h); the value of energy at midnight sets their end value   # 1: each battery starts the day with its own realised end-of-previous-day SOC

CASES, INFO = all_cases()
OUTD = os.environ.get("M2_OUT", HERE)   # where benchmark / result pickles live
_bf = os.path.join(OUTD, "dk1_bench" + os.environ.get("SUF", "") + ".pkl")
B = pickle.load(open(_bf, "rb"))["bench"] if os.path.exists(_bf) else [None] * len(CASES)   # world A benchmark (none needed when imported as a library)
D0 = int(os.environ.get("D0", "0"))        # first day used (shorter runs)
CASES, B = CASES[D0:], B[D0:]; INFO = dict(INFO, dates=INFO["dates"][D0:])
WIN = int(os.environ.get("WIN", "84"))
NDAY = NDAYS or len(CASES)
ESS = CASES[0]["ess"]; N = len(ESS); T = 24; dT = 1.0
DOW = np.array([pd_dow for pd_dow in __import__("pandas").to_datetime(INFO["dates"]).dayofweek])
DEM = np.array([c["D"][0] for c in CASES]); REN = np.array([c["gens"][0]["blocks"][0][1] for c in CASES])

if MODE == "lear1": TYPES = np.full(N, WIN)
elif MODE == "lear3": TYPES = np.array([56, 84, 112])[np.arange(N) % 3]
else: TYPES = np.zeros(N, int)
WINDOWS = sorted(set(TYPES.tolist()) - {0})


def _bid_top(args):
    S, f, e, k = args
    for j in range(5):
        try:
            return bids.bid_fcst(S, f if j == 0 else f + np.random.default_rng([97, k, e, j]).uniform(-1e-3, 1e-3, T), T, dT, "prelimit", 0.0)
        except AssertionError:
            pass
    raise RuntimeError(f"bid_fcst failed 5 times (day {k}, battery {e})")


def features(P, d):
    """Inputs for target day d from the price history P (days x 24)."""
    x = [P[d - 1], P[d - 2], P[d - 7], [P[d - 1].min(), P[d - 1].max()], DEM[d], REN[d], np.eye(7)[DOW[d]]]
    return np.concatenate(x)


def _fit_hour(args):
    X, y, xq = args
    m = LassoCV(cv=5, alphas=20, max_iter=3000, random_state=0).fit(X, y)
    if xq.ndim == 2: return m.predict(xq)
    return float(m.predict(xq[None, :])[0])


def lear_forecast2(P, d, W, pool):
    """Forecast of day d and (recursively, with the forecast of d as its 'yesterday') of day d+1, same fitted models."""
    lo = max(7, d - W); days = list(range(lo, d))
    if len(days) < 14:
        return P[d - 1].copy(), P[d - 1].copy()
    hist = P[max(0, lo - 7):d]
    med = np.median(hist); mad = max(np.median(np.abs(hist - med)), 1.0)
    Pt = np.arcsinh((P - med) / mad)
    X = np.array([features(Pt, j) for j in days]); x1 = features(Pt, d)
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    # tomorrow's inputs need today's prices: use today's forecast. Lagged prices are inputs, so fit once and predict twice
    # by iterating: first today's forecast, then tomorrow's with it (same models).
    dn = min(d + 1, len(DEM) - 1)
    Y = np.array(pool.map(_fit_hour2, [(Xs, Pt[days, h], sc, x1, Pt, d, dn, h) for h in range(T)]))
    y1 = Y[:, 0]
    Pt2 = Pt.copy(); Pt2[d] = y1; x2 = sc.transform(features(Pt2, dn)[None, :])
    y2 = np.array([c @ x2[0] + i for c, i in zip(Y[:, 1:-1], Y[:, -1])])
    f = lambda y: np.clip(np.sinh(y) * mad + med, 0.0, V0)
    return f(y1), f(y2)


def features_next(Pt, j):
    """Inputs for day j+1 known when bidding for day j: prices j-1, j-2, j-6 (same weekday as j+1), min/max of j-1,
    demand / renewables / weekday of j+1."""
    n = min(j + 1, len(DEM) - 1)
    return np.concatenate([Pt[j - 1], Pt[j - 2], Pt[j - 6], [Pt[j - 1].min(), Pt[j - 1].max()], DEM[n], REN[n], np.eye(7)[DOW[n]]])


def lear_next(P, d, W, pool):
    """Direct LEAR forecast of day d+1 (24 LASSO models trained for the two-day-ahead target)."""
    lo = max(7, d - W); days = list(range(lo, d - 1))          # targets j+1 <= d-1 are known
    if len(days) < 14:
        return P[d - 1].copy()
    hist = P[max(0, lo - 7):d]
    med = np.median(hist); mad = max(np.median(np.abs(hist - med)), 1.0)
    Pt = np.arcsinh((P - med) / mad)
    X = np.array([features_next(Pt, j) for j in days]); xq = features_next(Pt, d)
    sc = StandardScaler().fit(X); Xs = sc.transform(X); xqs = sc.transform(xq[None, :])[0]
    y = np.array(pool.map(_fit_hour, [(Xs, Pt[[j + 1 for j in days], h], xqs) for h in range(T)]))
    return np.clip(np.sinh(y) * mad + med, 0.0, V0)


def _fit_hour2(args):
    """Fit one hour; return [prediction for day d, coefficients..., intercept] so tomorrow can be predicted later."""
    X, y, sc, x1, Pt, d, dn, h = args
    m = LassoCV(cv=5, alphas=20, max_iter=3000, random_state=0).fit(X, y)
    return np.concatenate([[m.predict(sc.transform(x1[None, :]))[0]], m.coef_, [m.intercept_]])


W48RULE = os.environ.get("W48RULE", "mid")   # dual: the solver's multiplier | add: value of one extra MWh | mid: middle of the range


def _w48(args):
    """Value of energy at the end of today from a 48-h price-taker plan (today + tomorrow forecasts).
    Any end value between 'add' (worth of one more MWh) and 'rem' (cost of one MWh less) keeps today's plan optimal."""
    S, f1, f2 = args
    wfix = S["w"]; S = dict(S, w=0.0)          # D6: no end value at hour 48 (energy left after tomorrow is worth 0)
    res, _ = vpb.self_schedule(S, np.concatenate([f1, f2]), 2 * T, dT)
    if res.status != 0: return wfix
    if W48RULE == "dual":
        return float(np.clip(-S["g"] * res.eqlin.marginals[T], 0.0, V0))
    s24 = res.x[2 * 2 * T + T - 1]; dl = 0.01 * S["smax"]
    def cost(x0):
        r, _ = vpb.self_schedule(dict(S, s0=float(np.clip(x0, S["smin"], S["smax"]))), f2, T, dT); return r.fun
    c0 = cost(s24)
    add = (c0 - cost(s24 + dl)) / dl * S["g"] if s24 + dl <= S["smax"] else 0.0
    rem = (cost(s24 - dl) - c0) / dl * S["g"] if s24 - dl >= S["smin"] else add
    v = add if W48RULE == "add" else 0.5 * (add + rem)
    return float(np.clip(v, 0.0, V0))


def lear_forecast(P, d, W, pool):
    lo = max(7, d - W)
    days = list(range(lo, d))
    if len(days) < 14:
        return P[d - 1].copy()
    hist = P[max(0, lo - 7):d]
    med = np.median(hist); mad = max(np.median(np.abs(hist - med)), 1.0)
    tr = lambda p: np.arcsinh((p - med) / mad)
    Pt = tr(P)
    X = np.array([features(Pt, j) for j in days]); xq = features(Pt, d)
    sc = StandardScaler().fit(X); Xs = sc.transform(X); xqs = sc.transform(xq[None, :])[0]
    args = [(Xs, Pt[days, h], xqs) for h in range(T)]
    yh = np.array(pool.map(_fit_hour, args) if pool else [_fit_hour(a) for a in args])
    return np.clip(np.sinh(yh) * mad + med, 0.0, V0)


if __name__ == "__main__":
    pool = get_pool(PAR)
    P = np.zeros((NDAY, T))          # cleared prices (simulated history)
    H = {k: [] for k in ["lam", "SW", "dSW", "V", "shed", "und", "prof", "fc", "G0", "GC", "P0", "PC", "spill", "s0", "sT", "comp"]}
    SMAX = np.array([S["smax"] for S in ESS]); W_ = np.array([S["w"] for S in ESS])
    S0 = np.array(B[START]["s0"], float) if (CHAIN and "s0" in B[START]) else np.zeros(N)   # owners start where the ISO starts
    t0 = time.time()
    for d in range(START, NDAY):
        case = CASES[d]; b = B[d]
        if CHAIN:
            case = copy.deepcopy(case)
            for S, x in zip(case["ess"], S0): S["s0"] = float(x)
        ESSd = case["ess"]
        # 1. forecasts by type
        fc = {}
        if MODE == "perfect": fc[0] = b["lam"].copy()
        elif MODE == "naive" or d == 0: fc[0] = (b["lam0"] if d == 0 else P[d - 1]).copy()
        fcn = {}
        if H48:   # tomorrow: direct LEAR on the relevant price history (perfect: world A's prices, which are 'the' prices)
            if MODE == "perfect":
                LA = np.array([B[j]["lam"] for j in range(d + 1)] + [np.zeros(T)] * (NDAY - d - 1))
                fcn[0] = lear_next(LA, d, WIN, pool) if d >= 8 else (b["lam0"] if d == 0 else LA[d - 1]).copy()
            elif MODE == "naive" or d == 0: fcn[0] = fc[0].copy()
        if MODE in ("lear1", "lear3"):
            for W in WINDOWS:
                if d == 0: fc[W] = b["lam0"].copy(); fcn[W] = fc[W].copy()
                else:
                    fc[W] = lear_forecast(P, d, W, pool)
                    if H48: fcn[W] = lear_next(P, d, W, pool) if d >= 8 else fc[W].copy()
        # 2. individual forecasts and bids
        F = []
        for e in range(N):
            base = fc[TYPES[e]] if TYPES[e] in fc else fc[0]
            r = np.random.default_rng([11, d, e])
            F.append(np.maximum(base * (1 + r.uniform(-ERR, ERR, T)), 0.0) + r.uniform(-1e-4, 1e-4, T))
        ESSb = ESSd
        if H48 and d + 1 < NDAY:
            F2 = []
            for e in range(N):
                base = fcn[TYPES[e]] if TYPES[e] in fcn else fcn[0]
                r = np.random.default_rng([13, d, e])
                F2.append(np.maximum(base * (1 + r.uniform(-ERR, ERR, T)), 0.0))
            Fw = F
            if MODE == "perfect":   # w' from forecasts (LEAR today, direct LEAR tomorrow, on world A's price history), fixed;
                #                     the perfect prices lambda* only enter the 24-h plan behind today's bids
                b1 = b["lam0"].copy() if d == 0 else lear_forecast(LA, d, WIN, pool)
                Fw = []
                for e in range(N):
                    r = np.random.default_rng([11, d, e])
                    Fw.append(np.maximum(b1 * (1 + r.uniform(-ERR, ERR, T)), 0.0))
            wv = pool.map(_w48, [(S, Fw[e], F2[e]) for e, S in enumerate(ESSd)])
            ESSb = [dict(S, w=x) for S, x in zip(ESSd, wv)]
            H.setdefault("w48", []).append(np.array(wv))
        bl = pool.map(_bid_top, [(S, F[e], e, d) for e, S in enumerate(ESSb)], chunksize=max(1, N // (4 * PAR)))
        blocks = [bids.quantity_blocks(x, S, 0.01, False) for x, S in zip(bl, ESSb)]
        if Q == "plan":
            blocks = [dict(charge=[[bk["charge"][t][0]] for t in range(T)], discharge=[[bk["discharge"][t][0]] for t in range(T)]) for bk in blocks]
        SPILL.clear()
        out = runner.evaluate_blocks(case, blocks, RealTime(psi=PSI, voll=V0)); da = out.da
        lam = np.array(da.lam_cd); P[d] = lam
        pr = [welfare.ess_profit(S, da.p_da[e], da.g_da[e], out.p_rt[e], out.g_rt[e], out.s_rt[e][-1], da.lam_cd, PSI, dT).profit - S["w"] * S["s0"] for e, S in enumerate(ESSd)]
        sT = np.clip(np.array([out.s_rt[e][-1] for e in range(N)], float), 0.0, SMAX)
        SWd = out.welfare.SW_real - float(np.dot(W_, S0))   # chained: value of the inherited energy is subtracted (telescopes over days)
        H["lam"].append(lam); H["SW"].append(SWd); H["dSW"].append(b["SW"] - SWd); H["s0"].append(S0.copy()); H["sT"].append(sT.copy())
        H["V"].append(b["V"]); w_ = out.welfare
        H["comp"].append(dict(gen=w_.generation_cost, red=w_.redispatch_cost, shed=w_.shed_cost, deg=w_.degradation_cost,
                              term=w_.terminal_value, term0=float(np.dot(W_, S0)), cons=float(np.dot(da.lam_cd, case["D"][0]) * dT)))
        if CHAIN: S0 = sT
        H["shed"].append(dT * out.shed_rt.sum()); H["und"].append(out.undeliverable_mwh); H["prof"].append(np.array(pr))
        H["fc"].append({k: v.copy() for k, v in fc.items()}); H["spill"].append(dT * sum(s for _, s in SPILL))
        H["G0"].append(np.array([x.g0 for x in bl], np.float32)); H["GC"].append(np.array(da.g_da, np.float32))
        H["P0"].append(np.array([x.p0 for x in bl], np.float32)); H["PC"].append(np.array(da.p_da, np.float32))
        print(d, INFO["dates"][d], "dSW/V %.1f%%" % (100 * H["dSW"][-1] / max(b["V"], 1.0)), "gap %.1f" % np.abs(lam - b["lam"]).mean(),
              "shed %.0f (opt %.0f)" % (H["shed"][-1], b["shed"].sum()), "%.0fs" % (time.time() - t0), flush=True)
        if (d + 1) % 20 == 0 or d == NDAY - 1:
            pickle.dump(dict(H=H, MODE=MODE, ERR=ERR, TYPES=TYPES, info=INFO, ndone=d + 1), open(os.path.join(OUTD, f"dk1_{MODE}" + os.environ.get("SUF", "") + f"{TAG}.pkl"), "wb"))
    print("TOTAL loss / V over days 112-: %.2f%%" % (100 * sum(H["dSW"][112:]) / max(sum(H["V"][112:]), 1.0)))
