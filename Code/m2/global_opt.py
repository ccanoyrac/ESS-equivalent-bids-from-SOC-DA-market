"""Global optimum: the ISO's SOC programme over the whole run period in one LP (perfect foresight, no end value).

Same model as soc_design.solve, but over H = 24 x days hours at once, so the energy is carried from day to day by the
SOC dynamics instead of by an end value. Batteries start empty and the energy left at the end is worth nothing.

    min  sum_t dt [ sum_j c_j q_jt + sum_e (eps_e p_et + zeta_e g_et) ]
    s.t. sum_j q_jt + sum_e (g_et - p_et) = D_t                                (lambda_t)
         s_et - gamma_e s_e,t-1 - dt alpha_e p_et + dt beta_e g_et = 0         (pi_et: value of stored energy)
         gamma_e s_e,t-1 + dt alpha_e p_et <= smax_e,  -gamma_e s_e,t-1 + dt beta_e g_et <= -smin_e
         0 <= q_jt <= Q_jt,  0 <= p_et <= pbar_e,  0 <= g_et <= gbar_e,  s_e,-1 = 0

q: renewables, thermal blocks and load shedding at VOLL (last block). The bus angle and the ramp rows of
soc_design.solve are left out: on one bus with ramps of 1e6 MW they never bind.

The matrices are built with numpy (no row-by-row builder): with 100 batteries over 212 days the LP has about
2 million variables.

From the solution, for the single days of the AE track (day d = hours 24d .. 24d+23):
    soc_start[d, e] = s_e at hour 24d - 1 (0 on the first day)
    w_end[d, e]     = pi_e at hour 24d + 23: the value of one more MWh stored at midnight
    w_start[d, e]   = w_end[d-1, e] (0 on the first day): the value of the energy the day inherits
The welfare of a single day counts the energy kept at w_end and the energy inherited at w_start,
    SW_d = -cost_d + sum_e w_end[d,e] s_e,end - sum_e w_start[d,e] s_e,start,
so that the days add up to the global welfare (the batteries start empty and pi = 0 at the end).
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from . import VOLL


def build(D, R, block_mw, block_cost, batteries, dt=1.0, voll=VOLL):
    """LP data of the global optimum. D, R: demand and renewables over the H hours (MW).
    Variables, in this order: q (blocks x H: renewables, thermal blocks, shedding), p, g, s (batteries x H each)."""
    D, R = np.asarray(D, float), np.asarray(R, float)
    H, N = len(D), len(batteries)
    n_blocks = 2 + len(block_mw)                         # renewables, thermal blocks, shedding
    Q = n_blocks * H
    col_q = lambda j: j * H + np.arange(H)               # columns of block j over the H hours
    col_p = lambda e: Q + e * H + np.arange(H)
    col_g = lambda e: Q + N * H + e * H + np.arange(H)
    col_s = lambda e: Q + 2 * N * H + e * H + np.arange(H)
    n = Q + 3 * N * H

    # ---- costs and bounds
    cost = np.zeros(n)
    lb, ub = np.zeros(n), np.full(n, np.inf)
    ub[col_q(0)] = R                                                     # renewables: free, what is available
    for j, (mw, c) in enumerate(zip(block_mw, block_cost)):              # thermal blocks
        cost[col_q(1 + j)] = dt * c
        ub[col_q(1 + j)] = mw
    cost[col_q(n_blocks - 1)] = dt * voll                                # shedding: twice the peak demand
    ub[col_q(n_blocks - 1)] = max(D.max(), 1.0) * 2.0
    alpha = np.array([b["eta_charge"] for b in batteries])
    beta = np.array([b["inv_eta_discharge"] for b in batteries])
    gamma = np.array([b["retention"] for b in batteries])
    for e, b in enumerate(batteries):
        cost[col_p(e)] = dt * b["wear_charge"]
        cost[col_g(e)] = dt * b["wear_discharge"]
        ub[col_p(e)] = b["p_charge_max"]
        ub[col_g(e)] = b["p_discharge_max"]
        lb[col_s(e)], ub[col_s(e)] = -np.inf, np.inf                     # energy: limits are rows, as in the day LP

    # ---- equality rows: H balance rows, then the SOC dynamics of every battery (N x H rows)
    rows, cols, vals = [], [], []
    hours = np.arange(H)
    for j in range(n_blocks):                                            # balance: + every generator block
        rows.append(hours); cols.append(col_q(j)); vals.append(np.ones(H))
    for e in range(N):                                                   # balance: + discharge - charge
        rows += [hours, hours]; cols += [col_g(e), col_p(e)]; vals += [np.ones(H), -np.ones(H)]
    for e in range(N):                                                   # dynamics
        r = H + e * H + hours
        rows += [r, r, r, r[1:]]
        cols += [col_s(e), col_p(e), col_g(e), col_s(e)[:-1]]
        vals += [np.ones(H), np.full(H, -dt * alpha[e]), np.full(H, dt * beta[e]), np.full(H - 1, -gamma[e])]
    A_eq = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(H + N * H, n))
    b_eq = np.concatenate([D, np.zeros(N * H)])                          # start empty: no start term

    # ---- inequality rows: upper then lower energy limit within the hour, every battery and hour
    rows, cols, vals, b_ub = [], [], [], []
    for e, b in enumerate(batteries):
        r = 2 * e * H + hours                                            # upper: gamma s_t-1 + dt alpha p_t <= smax
        rows += [r, r[1:]]; cols += [col_p(e), col_s(e)[:-1]]; vals += [np.full(H, dt * alpha[e]), np.full(H - 1, gamma[e])]
        b_ub.append(np.full(H, b["soc_max"]))
        r = 2 * e * H + H + hours                                        # lower: -gamma s_t-1 + dt beta g_t <= -smin
        rows += [r, r[1:]]; cols += [col_g(e), col_s(e)[:-1]]; vals += [np.full(H, dt * beta[e]), np.full(H - 1, -gamma[e])]
        b_ub.append(np.full(H, -b["soc_min"]))
    A_ub = (sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * N * H, n))
            if N else None)
    return dict(cost=cost, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=np.concatenate(b_ub) if N else None, bounds=np.c_[lb, ub],
                H=H, N=N, n_blocks=n_blocks, col_q=col_q, col_p=col_p, col_g=col_g, col_s=col_s, dt=dt)


def solve(D, R, block_mw, block_cost, batteries, dt=1.0, voll=VOLL, method="highs-ds"):
    """Solve the global optimum. Returns dict(lam (H), pi, p, g, s (batteries x H), shed (H), cost, cost_by_hour,
    cost_no_by_hour (without storage), SW, SWno, V, soc_start, w_start, w_end (days x batteries), seconds, size)."""
    lp = build(D, R, block_mw, block_cost, batteries, dt, voll)
    H, N = lp["H"], lp["N"]
    t0 = time.time()
    res = linprog(lp["cost"], A_ub=lp["A_ub"], b_ub=lp["b_ub"], A_eq=lp["A_eq"], b_eq=lp["b_eq"],   # dual simplex: ~4x faster than interior point here
                  bounds=lp["bounds"], method=method)
    seconds = time.time() - t0
    assert res.status == 0, res.message

    # prices and values of stored energy: duals of the balance rows and of the dynamics rows
    lam = res.eqlin.marginals[:H] / dt
    pi = -res.eqlin.marginals[H:].reshape(N, H)                          # +1 MWh in storage lowers the cost by pi
    get = lambda col: np.array([res.x[col(e)] for e in range(N)])
    p, g, s = get(lp["col_p"]), get(lp["col_g"]), get(lp["col_s"])
    shed = res.x[lp["col_q"](lp["n_blocks"] - 1)]
    cost_by_hour = sum(lp["cost"][lp["col_q"](j)] * res.x[lp["col_q"](j)] for j in range(lp["n_blocks"]))
    cost_by_hour = cost_by_hour + sum(lp["cost"][lp["col_p"](e)] * p[e] + lp["cost"][lp["col_g"](e)] * g[e] for e in range(N))

    # welfare without storage: the same LP with no battery (hours are then independent)
    no = build(D, R, block_mw, block_cost, [], dt, voll)
    res0 = linprog(no["cost"], A_eq=no["A_eq"], b_eq=no["b_eq"], bounds=no["bounds"], method=method)
    assert res0.status == 0, res0.message
    cost_no_by_hour = sum(no["cost"][no["col_q"](j)] * res0.x[no["col_q"](j)] for j in range(no["n_blocks"]))

    # start energy and end value of every single day (AE track)
    n_days = H // 24
    soc_start = np.zeros((n_days, N))
    soc_start[1:] = s[:, 23:H - 1:24].T[:n_days - 1]
    w_end = pi[:, 23::24].T[:n_days]
    w_start = np.zeros((n_days, N))                      # value of the inherited energy: pi at the previous midnight
    w_start[1:] = w_end[:-1]
    return dict(lam=lam, pi=pi, p=p, g=g, s=s, shed=shed, cost=res.fun, cost_by_hour=cost_by_hour, cost_no_by_hour=cost_no_by_hour, SW=-res.fun, SWno=-res0.fun,
                V=res0.fun - res.fun, soc_start=soc_start, w_start=w_start, w_end=w_end, seconds=seconds,
                size=dict(variables=len(lp["cost"]), equalities=lp["A_eq"].shape[0], inequalities=lp["A_ub"].shape[0]))
