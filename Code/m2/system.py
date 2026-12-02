"""Scaled DK1 system, 1 Oct 2024 - 30 Apr 2025: one case per day.

* demand and renewables (wind + solar) of DK1 times one factor k = 200 / mean demand;
* thermal capacity K = 210 MW with a linear supply curve from 35 to 65 EUR/MWh (mean 50), in 100 equal blocks;
* storage of total_mwh split into n_ess equal batteries of 2 h; efficiencies, accounting value w and wear cost
  drawn at random (fixed seed);
* demand and renewables are known (no forecast error).

A case is a dict: T, dT, D (1 x T demand), gens (renewables first, then the thermal blocks; each with
blocks=[(cost, [capacity per hour])]), ess (one dict per battery), plus the fields the SOC programme expects.
"""
import copy
import os

import numpy as np
import pandas as pd

# DK1 hourly settlement data (set M2_DATA to use another file)
DATA = os.environ.get("M2_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Data", "dk1",
                                                  "dk1_settlement_2024Oct_2025Apr.csv")

K_TH = 210.0                     # thermal capacity (MW): smallest K with which the SOC optimum sheds no load on any day
NSTEP = 100                      # blocks of the thermal supply curve
C_LO, C_HI = 35.0, 65.0          # marginal cost of the first and of the last MW (EUR/MWh)


def load_profiles():
    """Days of 24 hourly values: [(date, demand, renewables)] scaled to mean demand 200 MW, and the factor k."""
    a = pd.read_csv(DATA, parse_dates=["HourDK"]).set_index("HourDK").sort_index()

    # demand, and renewables = wind + solar (including the solar consumed on site)
    D = a.GrossConsumptionMWh
    R = a.filter(like="Wind").sum(axis=1) + a.filter(regex="^SolarPower(Lt|Ge)").sum(axis=1) + a.SolarPowerSelfConMWh.fillna(0)

    # one factor for both series, so that the mean demand is 200 MW
    k = 200.0 / D.mean()

    days = []
    for day, g in pd.DataFrame(dict(D=D * k, R=R * k)).groupby(D.index.normalize()):
        # days with a clock change have 23 or 25 hours: average by hour of day, then fill to 24 values
        d = g.groupby(g.index.hour).mean().reindex(range(24)).interpolate().bfill().ffill()
        days.append((day, d.D.values, d.R.values))
    return days, k


def build_fleet(K=K_TH, n_ess=100, seed=1, total_mwh=800.0, dur=2.0, wear=(0.5, 5.0)):
    """Thermal blocks (capacities, costs) and the batteries.
    Battery dict: a, b charge/discharge efficiency factors, g self-discharge (1 = none), eps = zet wear cost,
    smin/smax energy limits, s0 energy at the start, pbar/gbar power limits, w accounting value of stored energy."""
    r = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])

    # thermal supply curve: NSTEP equal blocks, each priced at the cost of its middle MW
    cap = np.full(NSTEP, K / NSTEP)
    cost = C_LO + (C_HI - C_LO) * (np.arange(NSTEP) + 0.5) / NSTEP

    # batteries of equal size; the order of the random draws fixes every battery's data
    sm = total_mwh / n_ess
    a = r.uniform(0.86, 0.94, n_ess)
    b = r.uniform(1.00, 1.06, n_ess)
    w = r.uniform(35, 45, n_ess)
    c = r.uniform(*wear, n_ess)

    ess = [dict(n=0, a=float(a[e]), b=float(b[e]), g=1.0, eps=float(c[e]), zet=float(c[e]), smin=0.0, smax=sm, s0=0.0,
                pbar=sm / dur, gbar=sm / dur, w=float(w[e])) for e in range(n_ess)]
    return cap, cost, ess


def day_case(Dd, Rd, cap, cost, ess, name=""):
    """The case of one day: renewables (free, capacity = what is available), then the thermal blocks."""
    T = 24
    gens = [dict(n=0, blocks=[(0.0, [float(x) for x in Rd])], Ru=1e6, Rd=1e6, kind="renewable", name="R")]
    gens += [dict(n=0, blocks=[(float(cost[j]), [float(cap[j])] * T)], Ru=1e6, Rd=1e6, kind="thermal", name=f"G{j+1}")
             for j in range(len(cap))]
    return dict(name=name, T=T, dT=1.0, N=1, gens=gens, D=np.asarray(Dd, float)[None, :], ess=copy.deepcopy(ess))


def all_cases(n_ess=100, total_mwh=None, seed=1):
    """One case per day and the common data: k, K, thermal blocks, dates."""
    days, k = load_profiles()
    cap, cost, ess = build_fleet(K_TH, n_ess, seed, total_mwh=float(total_mwh or 8.0 * n_ess))

    cases = [day_case(d, r, cap, cost, ess, str(day.date())) for day, d, r in days]
    return cases, dict(k=k, K=K_TH, cap=cap, cost=cost, dates=[str(day.date()) for day, _, _ in days])
