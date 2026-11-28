"""Scaled DK1 system (Oct 2024 - Apr 2025), one case per day, in the extended-Baldick format.

Scaling (plan of 22 Nov 2026):
* demand and renewables (on/offshore wind + solar) times one factor k = 200 / mean demand;
* thermal capacity K such that demand - renewables > K in 1/6 of the hours (Baldick: 4 of 24 h),
  split into 20 units (Dirichlet sizes) with costs 50 +- 10 EUR/MWh, capacity-weighted mean 50;
* storage 800 MWh = 1/6 of the mean daily demand energy (Baldick's ratio): 100 batteries of
  8 MWh and 4 MW (2 h), efficiencies / end value / wear drawn as in System B (wear 0.5-5);
* VOLL = price cap = 1000 EUR/MWh; perfect forecasts of demand and renewables.
"""
import os, copy
import numpy as np, pandas as pd

def _find_data(name="dk1_settlement_2024Oct_2025Apr.csv"):
    """DK1 csv: M2_DATA, or data/dk1 or Data/dk1 in this folder or any parent folder."""
    if os.environ.get("M2_DATA"): return os.environ["M2_DATA"]
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        for sub in ("data", "Data"):
            c = os.path.join(d, sub, "dk1", name)
            if os.path.exists(c): return c
        d = os.path.dirname(d)
    return "/home/claude/work/learnB/data/dk1/" + name
DATA = _find_data()
VOLL = 1000.0
N_THERMAL = 20


def load_profiles():
    a = pd.read_csv(DATA, parse_dates=["HourDK"]).set_index("HourDK").sort_index()
    D = a.GrossConsumptionMWh
    R = a.filter(like="Wind").sum(axis=1) + a.filter(regex="^SolarPower(Lt|Ge)").sum(axis=1) + a.SolarPowerSelfConMWh.fillna(0)
    k = 200.0 / D.mean()
    # complete days of 24 hours only (DST days have 23 or 25): reindex each day to 24 hourly values
    days = []
    for day, g in pd.DataFrame(dict(D=D * k, R=R * k)).groupby(D.index.normalize()):
        h = g.index.hour
        d = g.groupby(h).mean().reindex(range(24)).interpolate().bfill().ffill()
        days.append((day, d.D.values, d.R.values))
    net = np.concatenate([d - r for _, d, r in days])
    K = float(np.percentile(net, 100 * 5 / 6))
    return days, k, K


THERMAL = os.environ.get("THERMAL", "steps")   # steps: 20 units (original) | cont: linear supply curve
NSTEP = int(os.environ.get("NSTEP", "100"))     # blocks used to approximate the linear curve (LP)
C_LO, C_HI = 35.0, 65.0                          # linear marginal cost from C_LO at 0 to C_HI at K (mean 50)


def build_fleet(K, n_ess=100, seed=1, total_mwh=800.0, dur=2.0, wear=(0.5, 5.0)):
    ss = np.random.SeedSequence(seed)
    r_th, r_ess = (np.random.default_rng(s) for s in ss.spawn(2))
    if THERMAL == "cont":
        r_th.dirichlet(np.full(N_THERMAL, 5.0)); r_th.uniform(-1, 1, N_THERMAL)   # keep the battery draws unchanged
        cap = np.full(NSTEP, K / NSTEP)
        cost = C_LO + (C_HI - C_LO) * (np.arange(NSTEP) + 0.5) / NSTEP
    else:
        cap = K * r_th.dirichlet(np.full(N_THERMAL, 5.0))
        cost = 50.0 + 10.0 * r_th.uniform(-1, 1, N_THERMAL)
        cost += 50.0 - np.dot(cap, cost) / cap.sum()
    sm = total_mwh / n_ess
    a = r_ess.uniform(0.86, 0.94, n_ess); b = r_ess.uniform(1.00, 1.06, n_ess); w = r_ess.uniform(35, 45, n_ess)
    c = r_ess.uniform(*wear, n_ess)
    ess = [dict(n=0, a=float(a[e]), b=float(b[e]), g=1.0, eps=float(c[e]), zet=float(c[e]), smin=0.0, smax=sm, s0=0.0,
                pbar=sm / dur, gbar=sm / dur, w=float(w[e])) for e in range(n_ess)]
    return cap, cost, ess


def day_case(Dd, Rd, cap, cost, ess, name=""):
    T = 24
    gens = [dict(n=0, blocks=[(0.0, [float(x) for x in Rd])], Ru=1e6, Rd=1e6, kind="renewable", name="R")]
    gens += [dict(n=0, blocks=[(float(cost[j]), [float(cap[j])] * T)], Ru=1e6, Rd=1e6, kind="thermal", name=f"G{j+1}")
             for j in range(len(cap))]
    return dict(name=name, T=T, dT=1.0, N=1, lines=[], y=[], fbar=[], ref=0, gens=gens, loads=[],
                D=np.asarray(Dd, float)[None, :], ess=copy.deepcopy(ess), meta={})


def all_cases(n_ess=None, seed=1):
    n_ess = n_ess or int(os.environ.get("NESS", "100"))   # batteries of 8 MWh / 4 MW each
    days, k, K = load_profiles()
    if os.environ.get("KTH"): K = float(os.environ["KTH"])
    cap, cost, ess = build_fleet(K, n_ess, seed, total_mwh=float(os.environ.get("TOTMWH", 8.0 * n_ess)))
    cases = [day_case(d, r, cap, cost, ess, str(day.date())) for day, d, r in days]
    return cases, dict(k=k, K=K, cap=cap, cost=cost, dates=[str(day.date()) for day, _, _ in days])


if __name__ == "__main__":
    cases, info = all_cases()
    net = np.concatenate([c["D"][0] - np.array(c["gens"][0]["blocks"][0][1]) for c in cases])
    print("days", len(cases), "k %.4f K %.1f" % (info["k"], info["K"]), "share net>K %.3f" % (net > info["K"]).mean())
    print("thermal costs %.1f-%.1f, wmean %.1f" % (info["cost"].min(), info["cost"].max(), np.dot(info["cap"], info["cost"]) / info["cap"].sum()))
    print("ESS total", sum(S["smax"] for S in cases[0]["ess"]), "pbar", cases[0]["ess"][0]["pbar"])
