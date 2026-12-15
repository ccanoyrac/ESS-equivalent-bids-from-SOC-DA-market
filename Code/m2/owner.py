"""What every battery owner computes, as a price taker, from its own forecast prices f.

1. self_schedule: the battery's optimal plan at prices f,
       min sum_t dT[(eps + f_t) p_t + (zet - f_t) g_t] - w s_T   s.t. SOC dynamics and limits.
2. end_value: w' = value of the energy held at midnight, from a 48-hour plan (today + tomorrow forecasts, energy
   left at hour 48 worth 0): with C(x) the cost of tomorrow's part when today ends with x MWh and s24 the planned
   energy at midnight, w+ = (C(s24) - C(s24+d))/d, w- = (C(s24-d) - C(s24))/d, d = 1 % of smax, w' = (w+ + w-)/2.
3. hourly_bids: the equivalent bids of the plan for today (end value w'). From the plan, Prop. 5 gives the
   polyhedron of multipliers (pi, nu_up, nu_lo) that support it; the 'pre-limit' vertex is chosen and
       u_t = a (pi_t - nu_up_t) - eps   (price to charge),   c_t = zet + b (pi_t + nu_lo_t)   (price to discharge).
   The bid is the planned quantity only: charge p0_t at u_t + DELTA, discharge g0_t at c_t - DELTA.
"""
import numpy as np
from scipy.optimize import linprog

from . import T, DT, VOLL, DELTA


def self_schedule(S, lam, T, dT):
    """Plan at prices lam over T hours. x = [p (T), g (T), s (T)]. Returns (scipy result, cost vector)."""
    n = 3 * T
    ip = lambda t: t
    ig = lambda t: T + t
    iS = lambda t: 2 * T + t

    # cost: buying at lam plus wear, selling at lam minus wear; the energy left at the end is worth w
    c = np.zeros(n)
    for t in range(T):
        c[ip(t)] = dT * (S['wear_charge'] + lam[t])
        c[ig(t)] = dT * (S['wear_discharge'] - lam[t])
    c[iS(T - 1)] = -S['w_account']

    Aeq, beq, Aub, bub = [], [], [], []
    for t in range(T):
        # SOC dynamics: s_t = g s_t-1 + dT a p_t - dT b g_t
        r = np.zeros(n)
        r[iS(t)] = 1
        r[ip(t)] = -dT * S['eta_charge']
        r[ig(t)] = dT * S['inv_eta_discharge']
        if t > 0:
            r[iS(t - 1)] = -S['retention']
            beq.append(0.0)
        else:
            beq.append(S['retention'] * S['soc_start'])
        Aeq.append(r)

        # upper limit within the hour: g s_t-1 + dT a p_t <= smax
        r = np.zeros(n)
        r[ip(t)] = dT * S['eta_charge']
        if t > 0:
            r[iS(t - 1)] = S['retention']
            bub.append(S['soc_max'])
        else:
            bub.append(S['soc_max'] - S['retention'] * S['soc_start'])
        Aub.append(r)

        # lower limit within the hour: g s_t-1 - dT b g_t >= smin
        r = np.zeros(n)
        r[ig(t)] = dT * S['inv_eta_discharge']
        if t > 0:
            r[iS(t - 1)] = -S['retention']
            bub.append(-S['soc_min'])
        else:
            bub.append(-S['soc_min'] + S['retention'] * S['soc_start'])
        Aub.append(r)

    bnd = [(0, S['p_charge_max'])] * T + [(0, S['p_discharge_max'])] * T + [(None, None)] * T
    res = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=bnd, method='highs')
    return res, c


def end_value(S, f1, f2):
    """w' of battery S from its forecasts of today (f1) and tomorrow (f2); the mid rule."""
    wfix = S["w_account"]
    S = dict(S, w_account=0.0)                                      # energy left at hour 48 is worth nothing

    # 48-hour plan; s24 = planned energy at midnight
    res, _ = self_schedule(S, np.concatenate([f1, f2]), 2 * T, DT)
    if res.status != 0:
        return wfix
    s24 = res.x[2 * 2 * T + T - 1]
    dl = 0.01 * S["soc_max"]

    def cost(x0):
        """C(x0): cost of tomorrow's plan when today ends with x0 MWh."""
        r, _ = self_schedule(dict(S, soc_start=float(np.clip(x0, S["soc_min"], S["soc_max"]))), f2, T, DT)
        return r.fun

    # value of one more MWh (w+) and of one MWh less (w-) at midnight; w' is their middle
    c0 = cost(s24)
    add = (c0 - cost(s24 + dl)) / dl * S["retention"] if s24 + dl <= S["soc_max"] else 0.0
    rem = (cost(s24 - dl) - c0) / dl * S["retention"] if s24 - dl >= S["soc_min"] else add
    return float(np.clip(0.5 * (add + rem), 0.0, VOLL))


def _polyhedron(S, lam, p, g, s, T, dT):
    """Prop. 5: multipliers x = [pi (T), nu_up (T), nu_lo (T)] that make the plan (p, g, s) optimal at prices lam."""
    a, b, gam, eps, zet = S['eta_charge'], S['inv_eta_discharge'], S['retention'], S['wear_charge'], S['wear_discharge']
    sp = np.concatenate([[S['soc_start']], s])
    U = [abs(gam * sp[t] + dT * a * p[t] - S['soc_max']) < 1e-6 for t in range(T)]   # upper SOC limit binding
    L = [abs(gam * sp[t] - dT * b * g[t] - S['soc_min']) < 1e-6 for t in range(T)]   # lower SOC limit binding

    nv = 3 * T
    P = lambda t: t
    NU = lambda t: T + t
    NL = lambda t: 2 * T + t
    Aeq, beq, Aub, bub = [], [], [], []

    # pi_T = w, and pi_t = gam (pi_t+1 - nu_up_t+1 + nu_lo_t+1): the value of stored energy carried backwards
    r = np.zeros(nv)
    r[P(T - 1)] = 1
    Aeq.append(r)
    beq.append(S['w_account'])
    for t in range(T - 1):
        r = np.zeros(nv)
        r[P(t)] = 1
        r[P(t + 1)] = -gam
        r[NU(t + 1)] = gam
        r[NL(t + 1)] = -gam
        Aeq.append(r)
        beq.append(0.0)

    # nu_up / nu_lo can only be positive in hours where the upper / lower SOC limit binds
    bnd = [(None, None)] * T + [(0, None if U[t] else 0) for t in range(T)] + [(0, None if L[t] else 0) for t in range(T)]

    # each hour, the plan must be optimal at lam: compare the price to charge u_t and to discharge c_t with lam_t
    for t in range(T):
        u = np.zeros(nv)                                    # u_t = u.x + uc
        u[P(t)] = a
        u[NU(t)] = -a
        uc = -eps
        cc = np.zeros(nv)                                   # c_t = cc.x + ccc
        cc[P(t)] = b
        cc[NL(t)] = b
        ccc = zet

        if p[t] < 1e-6:                                     # no charge:   u <= lam
            Aub.append(u)
            bub.append(lam[t] - uc)
        elif p[t] > S['p_charge_max'] - 1e-6:                       # full charge: u >= lam
            Aub.append(-u)
            bub.append(-(lam[t] - uc))
        else:                                               # partial:     u =  lam
            Aeq.append(u)
            beq.append(lam[t] - uc)

        if g[t] < 1e-6:                                     # no discharge:   c >= lam
            Aub.append(-cc)
            bub.append(-(lam[t] - ccc))
        elif g[t] > S['p_discharge_max'] - 1e-6:                       # full discharge: c <= lam
            Aub.append(cc)
            bub.append(lam[t] - ccc)
        else:                                               # partial:        c =  lam
            Aeq.append(cc)
            beq.append(lam[t] - ccc)

    return dict(Aeq=np.array(Aeq), beq=beq, Aub=np.array(Aub) if Aub else None, bub=bub or None, bnd=bnd, U=U, L=L)


def _pi_range(poly, T, tol=1e-5):
    """Range [lo, hi] of every pi_t over the polyhedron, and the vertices found. If the polyhedron is infeasible only
    because the plan comes from an LP solved to ~1e-7, the equalities are widened by tol."""

    def solve(P):
        # minimise and maximise every pi_t; keep the vertices (pts) as well
        out, pts = [], []
        for t in range(T):
            for sgn in (1, -1):
                e = np.zeros(3 * T)
                e[t] = sgn
                r = linprog(e, A_ub=P['Aub'], b_ub=P['bub'], A_eq=P['Aeq'], b_eq=P['beq'], bounds=P['bnd'], method='highs')
                if r.status != 0:
                    return None, r.message
                pts.append(r.x)
            out.append((pts[-2][t], pts[-1][t]))
        return (out, pts), None

    res, msg = solve(poly)
    if res is None:
        # widen every equality a = b into b - tl <= a <= b + tl, and every inequality by tl
        Aeq, beq = np.asarray(poly['Aeq']), np.asarray(poly['beq'], float)
        tl = tol * max(1.0, float(np.max(np.abs(poly['beq']))))
        Aub = [Aeq, -Aeq]
        bub = [beq + tl, -beq + tl]
        if poly['Aub'] is not None:
            Aub.append(np.asarray(poly['Aub']))
            bub.append(np.asarray(poly['bub'], float) + tl)
        res, msg2 = solve(dict(poly, Aeq=None, beq=None, Aub=np.vstack(Aub), bub=np.concatenate(bub)))
        assert res is not None, f"{msg} (also with tol={tl:.1e}: {msg2})"
    return res


def _prelimit(poly, gamma, T):
    """Pre-limit vertex: pi_1 = its maximum, pi_t = clip(pi_{t-1}/gamma, lo_t, hi_t); nu_up, nu_lo then follow."""
    rng, pts = _pi_range(poly, T)

    pi = np.empty(T)
    pi[0] = rng[0][1]
    for t in range(1, T):
        lo, hi = rng[t]
        pi[t] = min(max(pi[t - 1] / gamma, lo), hi)

    # the jump of pi between two hours is taken by nu_up (upper limit binds) or nu_lo (lower limit binds)
    nu_up, nu_lo = np.zeros(T), np.zeros(T)
    nu_up[0], nu_lo[0] = pts[1][T], pts[1][2 * T]
    for t in range(T - 1):
        diff = pi[t + 1] - pi[t] / gamma
        if poly["U"][t + 1]:
            nu_up[t + 1] = max(0.0, diff)
        elif poly["L"][t + 1]:
            nu_lo[t + 1] = max(0.0, -diff)
    return pi, nu_up, nu_lo


def _bid(S, f):
    """Plan at f, then the prices to charge (u) and to discharge (c) from the pre-limit multipliers."""
    res, _ = self_schedule(S, f, T, DT)
    assert res.status == 0, res.message
    p, g, s = res.x[:T], res.x[T:2 * T], res.x[2 * T:]
    pi, nu_up, nu_lo = _prelimit(_polyhedron(S, f, p, g, s, T, DT), S["retention"], T)
    return dict(u=S["eta_charge"] * (pi - nu_up) - S["wear_charge"], c=S["wear_discharge"] + S["inv_eta_discharge"] * (pi + nu_lo), p0=p, g0=g)


def hourly_bids(S, f, e, d):
    """Bid of battery e (index) on day d at forecast f; if the multipliers cannot be found, retry with a 1e-3 jitter.
    Returns dict(u, c, p0, g0) and the blocks sent to the market."""
    for j in range(5):
        try:
            b = _bid(S, f if j == 0 else f + np.random.default_rng([97, d, e, j]).uniform(-1e-3, 1e-3, T))
            break
        except AssertionError:
            pass
    else:
        raise RuntimeError(f"bids failed 5 times (day {d}, battery {e})")

    # one block per hour and direction: the planned quantity, DELTA more attractive so that it clears at the plan's price
    blocks = dict(charge=[[(b["u"][t] + DELTA, b["p0"][t])] for t in range(T)],
                  discharge=[[(b["c"][t] - DELTA, b["g0"][t])] for t in range(T)])
    return b, blocks
