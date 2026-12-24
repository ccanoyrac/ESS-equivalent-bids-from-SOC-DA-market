"""World A: the ISO clears one day with the batteries' state of charge inside the problem (Baldick's SOC design).

Notation (report, Section 4.2)  ->  key of the battery dict (system.build_fleet)
    alpha_e  MWh stored per MWh charged            eta_charge
    beta_e   MWh taken from storage per MWh sold    inv_eta_discharge
    gamma_e  share of the energy kept each hour     retention
    eps_e, zeta_e  wear cost of charge / discharge  wear_charge, wear_discharge
    w'_e     end value the battery sends            w_account (overwritten by clear_day)

    min  sum_t dt [ sum_j c_j q_jt + sum_e (eps_e p_et + zeta_e g_et) ] - sum_e w'_e s_e,T
    s.t. sum_j q_jt + sum_e (g_et - p_et) = D_t                                   (lambda_t, the price)
         s_et = gamma_e s_e,t-1 + dt alpha_e p_et - dt beta_e g_et               (SOC dynamics)
         gamma_e s_e,t-1 + dt alpha_e p_et <= smax_e,  gamma_e s_e,t-1 - dt beta_e g_et >= smin_e
         0 <= q_jt <= Q_jt,  0 <= p_et <= pbar_e,  0 <= g_et <= gbar_e

q: generator blocks (renewables, thermal blocks, load shedding at VOLL as the last block), p: charge, g: discharge,
s: energy stored at the end of hour t.

The rows and their order are exactly those of the LP that produced the stored results (including a bus angle and
generator ramp rows, which never bind here), so that the solver returns the same vertex and the same prices.
"""
import copy

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from . import VOLL


class _LP:
    """A linear programme built row by row: variables are named by keys, rows are lists of (key, coefficient)."""

    def __init__(self):
        self.column = {}                     # key -> column index
        self.n_vars = 0
        self.eq_rows, self.eq_rhs = [], []   # equality rows  (A_eq x  = b_eq)
        self.le_rows, self.le_rhs = [], []   # inequality rows (A_ub x <= b_ub)

    def add_var(self, key):
        self.column[key] = self.n_vars
        self.n_vars += 1

    def _row(self, terms):
        """[(key, coefficient)] -> {column: coefficient}; repeated keys are added up."""
        row = {}
        for key, coef in terms:
            j = self.column[key]
            row[j] = row.get(j, 0.0) + coef
        return row

    def sparse(self, rows):
        """List of rows {column: coefficient} -> sparse matrix."""
        r_idx, c_idx, vals = [], [], []
        for i, row in enumerate(rows):
            for j, coef in row.items():
                r_idx.append(i)
                c_idx.append(j)
                vals.append(coef)
        return sp.csr_matrix((vals, (r_idx, c_idx)), shape=(len(rows), self.n_vars))

    def eq(self, terms, rhs):
        self.eq_rows.append(self._row(terms))
        self.eq_rhs.append(rhs)

    def le(self, terms, rhs):
        self.le_rows.append(self._row(terms))
        self.le_rhs.append(rhs)


def solve(case):
    """Solve the SOC programme of one day (single bus). Returns (scipy result, column of every variable key).

    Variable keys: ("gen", i, k, t) block k of generator i, ("angle", t) bus angle,
                   ("charge", e, t), ("discharge", e, t), ("soc", e, t) of battery e."""
    T, dt = case["T"], case["dt"]
    generators, batteries = case["generators"], case["ess"]
    lp = _LP()

    # ---- variables, in this order: generator blocks, bus angle, then charge, discharge and energy of every battery
    for i, gen in enumerate(generators):
        for k in range(len(gen["blocks"])):
            for t in range(T):
                lp.add_var(("gen", i, k, t))
    for t in range(T):
        lp.add_var(("angle", t))
    for e in range(len(batteries)):
        for t in range(T):
            lp.add_var(("charge", e, t))
            lp.add_var(("discharge", e, t))
            lp.add_var(("soc", e, t))
    col = lp.column

    # ---- costs and bounds; the energy left at midnight earns w' (a negative cost)
    cost = np.zeros(lp.n_vars)
    bounds = [(None, None)] * lp.n_vars
    for i, gen in enumerate(generators):
        for k, (block_cost, block_mw) in enumerate(gen["blocks"]):
            for t in range(T):
                cost[col["gen", i, k, t]] = dt * block_cost
                bounds[col["gen", i, k, t]] = (0, block_mw[t])
    for e, bat in enumerate(batteries):
        for t in range(T):
            bounds[col["charge", e, t]] = (0, bat["p_charge_max"])
            bounds[col["discharge", e, t]] = (0, bat["p_discharge_max"])
            cost[col["charge", e, t]] = dt * bat["wear_charge"]
            cost[col["discharge", e, t]] = dt * bat["wear_discharge"]
        cost[col["soc", e, T - 1]] -= bat["w_account"]

    # ---- balance of every hour (the first T equality rows): its dual is the price
    for t in range(T):
        terms = [(("gen", i, k, t), -1) for i, gen in enumerate(generators) for k in range(len(gen["blocks"]))]
        for e in range(len(batteries)):
            terms += [(("discharge", e, t), -1), (("charge", e, t), 1)]
        lp.eq(terms, -case["D"][0, t])

    # ---- reference angle and generator ramps: kept only so that the LP has the same rows as before (never binding)
    for t in range(T):
        lp.eq([(("angle", t), 1)], 0)
    for i, gen in enumerate(generators):
        n_blocks = len(gen["blocks"])
        for t in range(1, T):
            ramp = [(("gen", i, k, t), 1) for k in range(n_blocks)] + [(("gen", i, k, t - 1), -1) for k in range(n_blocks)]
            lp.le(ramp, gen["ramp_up"])
            lp.le([(key, -coef) for key, coef in ramp], gen["ramp_down"])

    # ---- state of charge: dynamics, then the upper and lower energy limits within the hour
    for e, bat in enumerate(batteries):
        alpha, beta, gamma = bat["eta_charge"], bat["inv_eta_discharge"], bat["retention"]
        for t in range(T):
            start = gamma * bat["soc_start"] if t == 0 else 0.0     # the start energy enters the first hour's right-hand side
            before = [(("soc", e, t - 1), -gamma)] if t > 0 else []  # -gamma s_e,t-1
            lp.eq([(("soc", e, t), 1), (("charge", e, t), -dt * alpha), (("discharge", e, t), dt * beta)] + before, start)
            lp.le([(("charge", e, t), dt * alpha)] + [(key, -coef) for key, coef in before], bat["soc_max"] - start)
            lp.le([(("discharge", e, t), dt * beta)] + before, -bat["soc_min"] + start)

    res = linprog(cost, A_ub=lp.sparse(lp.le_rows) if lp.le_rows else None, b_ub=lp.le_rhs or None,
                  A_eq=lp.sparse(lp.eq_rows), b_eq=lp.eq_rhs, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return res, col


def prices(res, case):
    """Prices = duals of the T balance rows (the first T equality rows), in EUR/MWh."""
    return np.array([-res.eqlin.marginals[t] / case["dt"] for t in range(case["T"])])


def with_shedding(case, voll=VOLL):
    """Copy of the case with a load-shedding block at VOLL (capacity twice the peak demand) as the last generator."""
    out = copy.deepcopy(case)
    shed_mw = max(float(out["D"][0].max()), 1.0) * 2.0
    out["generators"].append(dict(node=0, blocks=[(voll, [shed_mw] * out["T"])], ramp_up=1e9, ramp_down=1e9))
    return out


def prices_without_storage(case):
    """Prices of the day with no battery (lambda_no in the report)."""
    no_storage = copy.deepcopy(case)
    no_storage["ess"] = []
    no_storage = with_shedding(no_storage)
    res, _ = solve(no_storage)
    return prices(res, no_storage)


def clear_day(case, soc_start, w_end):
    """World A on one day: battery e starts with soc_start[e] MWh and values the energy left at midnight at w_end[e]
    (the w' it sent). SW counts the energy left at w' (world_a.py recounts it at the fixed accounting value).

    Returns dict(lam: prices, SW, V = SW - SWno, SWno: welfare without storage, p / g / s: charge, discharge and
    energy (battery x hour), shed: load shed by hour, s0: start energy)."""
    case = copy.deepcopy(case)
    for bat, s0, w in zip(case["ess"], soc_start, w_end):
        bat["soc_start"] = float(s0)
        bat["w_account"] = float(w)
    full = with_shedding(case)
    res, col = solve(full)

    # schedules (battery x hour); load shedding is the last generator, with one block
    T, n_bat = full["T"], len(full["ess"])
    schedule = lambda name: np.array([[res.x[col[name, e, t]] for t in range(T)] for e in range(n_bat)])
    shed = np.array([res.x[col["gen", len(full["generators"]) - 1, 0, t]] for t in range(T)])

    # welfare = -(cost) + value of the energy kept, minus the value of the energy inherited from yesterday
    SW = -(res.fun + sum(bat["w_account"] * bat["retention"] ** T * bat["soc_start"] for bat in full["ess"]))

    # welfare without storage (same day, same shedding block)
    no_storage = copy.deepcopy(full)
    no_storage["ess"] = []
    SWno = -solve(no_storage)[0].fun
    return dict(lam=prices(res, full), SW=SW, V=SW - SWno, SWno=SWno, p=schedule("charge"), g=schedule("discharge"),
                s=schedule("soc"), shed=shed, s0=np.array([bat["soc_start"] for bat in case["ess"]]))
