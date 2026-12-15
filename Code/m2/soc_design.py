"""World A: the ISO clears one day with the batteries' state of charge inside the problem (Baldick's SOC design).

    min  sum_t dT [ sum_j c_j q_jt + sum_e (eps_e p_et + zet_e g_et) ] - sum_e w_e s_eT
    s.t. sum_j q_jt + sum_e (g_et - p_et) = D_t                           (lambda_t, the price)
         s_et = g_e s_e,t-1 + dT a_e p_et - dT b_e g_et                    (SOC dynamics)
         g_e s_e,t-1 + dT a_e p_et <= smax_e,  g_e s_e,t-1 - dT b_e g_et >= smin_e
         0 <= q_jt <= Q_jt,  0 <= p_et <= pbar_e,  0 <= g_et <= gbar_e

Load shedding is a generator block at VOLL. w_e is the end value each battery sends (w' in the report).
The rows and their order are exactly those of the LP that produced the stored results (including a bus angle
and generator ramp rows, which never bind here), so that the solver returns the same vertex and prices.
"""
import copy

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from . import VOLL


class _LP:
    """Variables by key, rows as sparse dicts."""

    def __init__(self):
        self.idx, self.nv = {}, 0
        self.Aeq, self.beq, self.Aub, self.bub = [], [], [], []

    def var(self, key):
        self.idx[key] = self.nv
        self.nv += 1

    def row(self, coefs):
        """[(key, coefficient)] -> {column: coefficient}; repeated keys are added up."""
        r = {}
        for key, v in coefs:
            j = self.idx[key]
            r[j] = r.get(j, 0.0) + v
        return r

    def matrix(self, rows):
        R, C, V = [], [], []
        for i, r in enumerate(rows):
            for j, v in r.items():
                R.append(i)
                C.append(j)
                V.append(v)
        return sp.csr_matrix((V, (R, C)), shape=(len(rows), self.nv))

    def eq(self, coefs, rhs):
        self.Aeq.append(self.row(coefs))
        self.beq.append(rhs)

    def le(self, coefs, rhs):
        self.Aub.append(self.row(coefs))
        self.bub.append(rhs)


def solve(case):
    """Solve the SOC programme of one day (single bus). Returns (scipy result, variable index)."""
    T, dT = case["T"], case["dt"]
    lp = _LP()

    # ---- variables: generator blocks q, bus angle th, then charge p, discharge g and energy s of every battery
    for i, G in enumerate(case["generators"]):
        for k in range(len(G["blocks"])):
            for t in range(T):
                lp.var(("q", i, k, t))
    for t in range(T):   # bus angle (fixed to 0)
        lp.var(("th", t))
    for e in range(len(case["ess"])):
        for t in range(T):
            lp.var(("p", e, t))
            lp.var(("g", e, t))
            lp.var(("s", e, t))

    # ---- costs and bounds; the energy left at midnight earns w (a negative cost)
    c = np.zeros(lp.nv)
    bnd = [(None, None)] * lp.nv
    for i, G in enumerate(case["generators"]):
        for k, (ck, qb) in enumerate(G["blocks"]):
            for t in range(T):
                c[lp.idx["q", i, k, t]] = dT * ck
                bnd[lp.idx["q", i, k, t]] = (0, qb[t])
    for e, S in enumerate(case["ess"]):
        for t in range(T):
            bnd[lp.idx["p", e, t]] = (0, S["p_charge_max"])
            bnd[lp.idx["g", e, t]] = (0, S["p_discharge_max"])
            c[lp.idx["p", e, t]] = dT * S["wear_charge"]
            c[lp.idx["g", e, t]] = dT * S["wear_discharge"]
        c[lp.idx["s", e, T - 1]] -= S["w_account"]

    # ---- balance of every hour: its dual is the price
    for t in range(T):
        co = [(("q", i, k, t), -1) for i, G in enumerate(case["generators"]) for k in range(len(G["blocks"]))]
        for e in range(len(case["ess"])):
            co += [(("g", e, t), -1), (("p", e, t), 1)]
        lp.eq(co, -case["D"][0, t])

    # ---- reference angle and generator ramps: kept only so that the LP has the same rows as before (never binding)
    for t in range(T):
        lp.eq([(("th", t), 1)], 0)
    for i, G in enumerate(case["generators"]):
        K = len(G["blocks"])
        for t in range(1, T):
            up = [(("q", i, k, t), 1) for k in range(K)] + [(("q", i, k, t - 1), -1) for k in range(K)]
            lp.le(up, G["ramp_up"])
            lp.le([(key, -v) for key, v in up], G["ramp_down"])

    # ---- state of charge: dynamics, then the upper and lower energy limits within the hour
    for e, S in enumerate(case["ess"]):
        for t in range(T):
            s0 = S["retention"] * S["soc_start"] if t == 0 else 0.0          # the start energy enters the first hour's right-hand side
            lp.eq([(("s", e, t), 1), (("p", e, t), -dT * S["eta_charge"]), (("g", e, t), dT * S["inv_eta_discharge"])]
                  + ([(("s", e, t - 1), -S["retention"])] if t > 0 else []), s0)
            lp.le([(("p", e, t), dT * S["eta_charge"])] + ([(("s", e, t - 1), S["retention"])] if t > 0 else []), S["soc_max"] - s0)
            lp.le([(("g", e, t), dT * S["inv_eta_discharge"])] + ([(("s", e, t - 1), -S["retention"])] if t > 0 else []), -S["soc_min"] + s0)

    res = linprog(c, A_ub=lp.matrix(lp.Aub) if lp.Aub else None, b_ub=lp.bub or None,
                  A_eq=lp.matrix(lp.Aeq), b_eq=lp.beq, bounds=bnd, method="highs")
    assert res.status == 0, res.message
    return res, lp.idx


def prices(res, case):
    """Prices = duals of the T balance rows (the first T equality rows), in EUR/MWh."""
    return np.array([-res.eqlin.marginals[t] / case["dt"] for t in range(case["T"])])


def with_shedding(case, voll=VOLL):
    """Copy of the case with a load-shedding block at VOLL (twice the peak demand)."""
    out = copy.deepcopy(case)
    out["generators"].append(dict(node=0, blocks=[(voll, [max(float(out["D"][0].max()), 1.0) * 2.0] * out["T"])], ramp_up=1e9, ramp_down=1e9))
    return out


def prices_without_storage(case):
    c = copy.deepcopy(case)
    c["ess"] = []
    c = with_shedding(c)
    res, _ = solve(c)
    return prices(res, c)


def clear_day(case, s0, w):
    """World A on one day, batteries starting at s0 and valuing the energy left at midnight at w (the w' they sent).
    SW counts the energy left at w (world_a.py recounts it at the fixed accounting value)."""
    case = copy.deepcopy(case)
    for S, x, y in zip(case["ess"], s0, w):
        S["soc_start"] = float(x)
        S["w_account"] = float(y)
    c = with_shedding(case)
    res, I = solve(c)

    # schedules (battery x hour) and the generator blocks (block x hour; the last block is load shedding)
    T, E = c["T"], range(len(c["ess"]))
    get = lambda key: np.array([[res.x[I[key, e, t]] for t in range(T)] for e in E])
    q = np.array([[res.x[I["q", i, k, t]] for t in range(T)] for i, G in enumerate(c["generators"]) for k in range(len(G["blocks"]))])

    # welfare = -(cost) + value of the energy kept, minus the value of the energy inherited from yesterday
    SW = -(res.fun + sum(S["w_account"] * S["retention"] ** T * S["soc_start"] for S in c["ess"]))
    c0 = copy.deepcopy(c)
    c0["ess"] = []
    SWno = -solve(with_shedding(c0))[0].fun                     # without storage
    return dict(lam=prices(res, c), SW=SW, V=SW - SWno, SWno=SWno, p=get("p"), g=get("g"), s=get("s"), shed=q[-1],
                s0=np.array([S["soc_start"] for S in case["ess"]]))
