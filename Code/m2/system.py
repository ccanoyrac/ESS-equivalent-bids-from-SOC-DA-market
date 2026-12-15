"""Scaled DK1 system, 1 Oct 2024 - 30 Apr 2025: one case per day.

* demand and renewables (wind + solar) of DK1 times one factor, scale = 200 / mean demand;
* thermal capacity THERMAL_CAPACITY_MW = 210 MW with a linear supply curve from 35 to 65 EUR/MWh (mean 50),
  in N_THERMAL_BLOCKS = 100 equal blocks;
* storage of total_mwh split into n_batteries equal batteries of 2 h; efficiencies, accounting value w_account and
  wear cost drawn at random (fixed seed);
* demand and renewables are known (no forecast error).

A case is a dict: T (hours), dt (hours per period), n_nodes, D (1 x T demand), generators (renewables first, then the
thermal blocks; each with blocks=[(cost, [capacity per hour])]) and ess (one dict per battery, keys in build_fleet).
"""
import copy
import os

import numpy as np
import pandas as pd

# DK1 hourly settlement data (set M2_DATA to use another file)
DK1_CSV_PATH = os.environ.get("M2_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Data",
                                                          "dk1", "dk1_settlement_2024Oct_2025Apr.csv")

THERMAL_CAPACITY_MW = 210.0      # thermal capacity (MW); with it the SOC optimum sheds no load for storage of 192 MWh or more
N_THERMAL_BLOCKS = 100           # blocks of the thermal supply curve
COST_FIRST_MW, COST_LAST_MW = 35.0, 65.0   # marginal cost of the first and of the last MW (EUR/MWh)


def load_daily_profiles():
    """Days of 24 hourly values: [(date, demand, renewables)] scaled to mean demand 200 MW, and the factor scale."""
    raw = pd.read_csv(DK1_CSV_PATH, parse_dates=["HourDK"]).set_index("HourDK").sort_index()

    # demand, and renewables = wind + solar (including the solar consumed on site)
    demand = raw.GrossConsumptionMWh
    renewables = (raw.filter(like="Wind").sum(axis=1) + raw.filter(regex="^SolarPower(Lt|Ge)").sum(axis=1)
                  + raw.SolarPowerSelfConMWh.fillna(0))

    # one factor for both series, so that the mean demand is 200 MW
    scale = 200.0 / demand.mean()

    days = []
    for day, day_hours in pd.DataFrame(dict(D=demand * scale, R=renewables * scale)).groupby(demand.index.normalize()):
        # days with a clock change have 23 or 25 hours: average by hour of day, then fill to 24 values
        day_24h = day_hours.groupby(day_hours.index.hour).mean().reindex(range(24)).interpolate().bfill().ffill()
        days.append((day, day_24h.D.values, day_24h.R.values))
    return days, scale


def build_fleet(thermal_mw=THERMAL_CAPACITY_MW, n_batteries=100, seed=1, total_mwh=800.0, duration_h=2.0,
                wear_range=(0.5, 5.0)):
    """Thermal blocks (capacities block_mw, costs block_cost) and the batteries.

    Battery dict:
      eta_charge          MWh stored per MWh charged
      inv_eta_discharge   MWh taken from storage per MWh discharged (1 / discharge efficiency)
      retention           share of the stored energy kept from one hour to the next (1 = no self-discharge)
      wear_charge, wear_discharge   wear cost per MWh charged / discharged (EUR/MWh, equal)
      soc_min, soc_max    energy limits (MWh)
      soc_start           energy at the start of the day (MWh)
      p_charge_max, p_discharge_max power limits (MW)
      w_account           accounting value of stored energy (EUR/MWh)
      node                node of the battery (one node: 0)
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])

    # thermal supply curve: N_THERMAL_BLOCKS equal blocks, each priced at the cost of its middle MW
    block_mw = np.full(N_THERMAL_BLOCKS, thermal_mw / N_THERMAL_BLOCKS)
    block_cost = COST_FIRST_MW + (COST_LAST_MW - COST_FIRST_MW) * (np.arange(N_THERMAL_BLOCKS) + 0.5) / N_THERMAL_BLOCKS

    # batteries of equal size; the order of the random draws fixes every battery's data
    battery_mwh = total_mwh / n_batteries
    eta_charge = rng.uniform(0.86, 0.94, n_batteries)
    inv_eta_discharge = rng.uniform(1.00, 1.06, n_batteries)
    w_account = rng.uniform(35, 45, n_batteries)
    wear = rng.uniform(*wear_range, n_batteries)

    ess = [dict(node=0, eta_charge=float(eta_charge[e]), inv_eta_discharge=float(inv_eta_discharge[e]), retention=1.0,
                wear_charge=float(wear[e]), wear_discharge=float(wear[e]), soc_min=0.0, soc_max=battery_mwh,
                soc_start=0.0, p_charge_max=battery_mwh / duration_h, p_discharge_max=battery_mwh / duration_h,
                w_account=float(w_account[e]))
           for e in range(n_batteries)]
    return block_mw, block_cost, ess


def day_case(demand_d, renewables_d, block_mw, block_cost, ess, name=""):
    """The case of one day: renewables (free, capacity = what is available), then the thermal blocks.
    Ramp limits are set so high that they never bind."""
    T = 24
    generators = [dict(node=0, blocks=[(0.0, [float(x) for x in renewables_d])], ramp_up=1e6, ramp_down=1e6,
                       kind="renewable", name="R")]
    generators += [dict(node=0, blocks=[(float(block_cost[j]), [float(block_mw[j])] * T)], ramp_up=1e6, ramp_down=1e6,
                        kind="thermal", name=f"G{j+1}")
                   for j in range(len(block_mw))]
    return dict(name=name, T=T, dt=1.0, n_nodes=1, generators=generators, D=np.asarray(demand_d, float)[None, :],
                ess=copy.deepcopy(ess))


def all_cases(n_batteries=100, total_mwh=None, seed=1):
    """One case per day and the common data: scale, thermal_mw, thermal blocks, dates."""
    days, scale = load_daily_profiles()
    block_mw, block_cost, ess = build_fleet(THERMAL_CAPACITY_MW, n_batteries, seed,
                                            total_mwh=float(total_mwh or 8.0 * n_batteries))

    cases = [day_case(demand_d, renewables_d, block_mw, block_cost, ess, str(day.date()))
             for day, demand_d, renewables_d in days]
    return cases, dict(scale=scale, thermal_mw=THERMAL_CAPACITY_MW, block_mw=block_mw, block_cost=block_cost,
                       dates=[str(day.date()) for day, _, _ in days])
