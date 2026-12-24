"""What every battery owner computes, as a price taker, from its own forecast prices f.

Notation (report, Section 4)  ->  key of the battery dict (system.build_fleet)
    alpha (eta_charge), beta (inv_eta_discharge), gamma (retention), eps (wear_charge), zeta (wear_discharge),
    w (w_account: the end value the plan uses), s_0 (soc_start).

1. self_schedule: the battery's optimal plan at prices f,
       min sum_t dt[(eps + f_t) p_t + (zeta - f_t) g_t] - w s_T   s.t. SOC dynamics and limits.
2. end_value: w' = value of the energy held at midnight, from a 48-hour plan (today + tomorrow forecasts, energy
   left at hour 48 worth 0): with C(x) the cost of tomorrow's part when today ends with x MWh and s24 the planned
   energy at midnight, w+ = (C(s24) - C(s24+d))/d, w- = (C(s24-d) - C(s24))/d, d = 1 % of smax, w' = (w+ + w-)/2.
3. hourly_bids: the equivalent bids of the plan for today (end value w'). From the plan, Prop. 5 gives the
   polyhedron of multipliers (pi, nu_up, nu_lo) that support it; the 'pre-limit' vertex is chosen and
       u_t = alpha (pi_t - nu_up_t) - eps   (price to charge),   c_t = zeta + beta (pi_t + nu_lo_t)   (price to discharge).
   The bid is the planned quantity only: charge p0_t at u_t + DELTA, discharge g0_t at c_t - DELTA.
"""
import numpy as np
from scipy.optimize import linprog

from . import T, DT, VOLL, DELTA

ON_LIMIT = 1e-6      # a quantity this close to a limit counts as at the limit (plans come from an LP solver)


def self_schedule(bat, prices, T, dt):
    """Plan of battery bat at the given prices over T hours. x = [p (T), g (T), s (T)].
    Returns (scipy result, cost vector)."""
    n = 3 * T
    i_p = lambda t: t               # column of the charge p_t
    i_g = lambda t: T + t           # column of the discharge g_t
    i_s = lambda t: 2 * T + t       # column of the energy s_t at the end of hour t
    alpha, beta, gamma = bat["eta_charge"], bat["inv_eta_discharge"], bat["retention"]

    # cost: buying at the price plus wear, selling at the price minus wear; the energy left at the end is worth w
    cost = np.zeros(n)
    for t in range(T):
        cost[i_p(t)] = dt * (bat["wear_charge"] + prices[t])
        cost[i_g(t)] = dt * (bat["wear_discharge"] - prices[t])
    cost[i_s(T - 1)] = -bat["w_account"]

    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    start = gamma * bat["soc_start"]                     # energy carried into the first hour
    for t in range(T):
        # SOC dynamics: s_t = gamma s_t-1 + dt alpha p_t - dt beta g_t
        row = np.zeros(n)
        row[i_s(t)] = 1
        row[i_p(t)] = -dt * alpha
        row[i_g(t)] = dt * beta
        if t > 0:
            row[i_s(t - 1)] = -gamma
        A_eq.append(row)
        b_eq.append(0.0 if t > 0 else start)

        # upper limit within the hour: gamma s_t-1 + dt alpha p_t <= smax
        row = np.zeros(n)
        row[i_p(t)] = dt * alpha
        if t > 0:
            row[i_s(t - 1)] = gamma
        A_ub.append(row)
        b_ub.append(bat["soc_max"] - (0.0 if t > 0 else start))

        # lower limit within the hour: gamma s_t-1 - dt beta g_t >= smin
        row = np.zeros(n)
        row[i_g(t)] = dt * beta
        if t > 0:
            row[i_s(t - 1)] = -gamma
        A_ub.append(row)
        b_ub.append(-bat["soc_min"] + (0.0 if t > 0 else start))

    bounds = [(0, bat["p_charge_max"])] * T + [(0, bat["p_discharge_max"])] * T + [(None, None)] * T
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    return res, cost


def end_value(bat, forecast_today, forecast_tomorrow):
    """w' of battery bat from its forecasts of today and tomorrow (the mid rule, module docstring, step 2).
    If the 48-hour plan cannot be solved, w' = the accounting value."""
    w_fixed = bat["w_account"]
    bat = dict(bat, w_account=0.0)                                  # energy left at hour 48 is worth nothing

    # 48-hour plan; s24 = planned energy at midnight
    res, _ = self_schedule(bat, np.concatenate([forecast_today, forecast_tomorrow]), 2 * T, DT)
    if res.status != 0:
        return w_fixed
    s24 = res.x[2 * (2 * T) + T - 1]                                # x = [p (48), g (48), s (48)]: s at hour 24
    step = 0.01 * bat["soc_max"]

    def cost_tomorrow(x0):
        """C(x0): cost of tomorrow's plan when today ends with x0 MWh."""
        r, _ = self_schedule(dict(bat, soc_start=float(np.clip(x0, bat["soc_min"], bat["soc_max"]))), forecast_tomorrow, T, DT)
        return r.fun

    # value of one more MWh (w+) and of one MWh less (w-) at midnight; w' is their middle
    c_mid = cost_tomorrow(s24)
    w_plus = (c_mid - cost_tomorrow(s24 + step)) / step * bat["retention"] if s24 + step <= bat["soc_max"] else 0.0
    w_minus = (cost_tomorrow(s24 - step) - c_mid) / step * bat["retention"] if s24 - step >= bat["soc_min"] else w_plus
    return float(np.clip(0.5 * (w_plus + w_minus), 0.0, VOLL))


def _polyhedron(bat, prices, p, g, s, T, dt):
    """Prop. 5: the multipliers x = [pi (T), nu_up (T), nu_lo (T)] that make the plan (p, g, s) optimal at the prices.
    Returns the polyhedron as LP data (A_eq, b_eq, A_ub, b_ub, bounds) and the hours where the SOC limits bind."""
    alpha, beta, gamma = bat["eta_charge"], bat["inv_eta_discharge"], bat["retention"]
    eps, zeta = bat["wear_charge"], bat["wear_discharge"]
    s_before = np.concatenate([[bat["soc_start"]], s])            # energy at the start of each hour
    upper_binds = [abs(gamma * s_before[t] + dt * alpha * p[t] - bat["soc_max"]) < ON_LIMIT for t in range(T)]
    lower_binds = [abs(gamma * s_before[t] - dt * beta * g[t] - bat["soc_min"]) < ON_LIMIT for t in range(T)]

    n = 3 * T
    i_pi = lambda t: t
    i_nu_up = lambda t: T + t
    i_nu_lo = lambda t: 2 * T + t
    A_eq, b_eq, A_ub, b_ub = [], [], [], []

    # pi_T = w, and pi_t = gamma (pi_t+1 - nu_up_t+1 + nu_lo_t+1): the value of stored energy carried backwards
    row = np.zeros(n)
    row[i_pi(T - 1)] = 1
    A_eq.append(row)
    b_eq.append(bat["w_account"])
    for t in range(T - 1):
        row = np.zeros(n)
        row[i_pi(t)] = 1
        row[i_pi(t + 1)] = -gamma
        row[i_nu_up(t + 1)] = gamma
        row[i_nu_lo(t + 1)] = -gamma
        A_eq.append(row)
        b_eq.append(0.0)

    # nu_up / nu_lo can only be positive in hours where the upper / lower SOC limit binds
    bounds = ([(None, None)] * T + [(0, None if upper_binds[t] else 0) for t in range(T)]
              + [(0, None if lower_binds[t] else 0) for t in range(T)])

    # each hour, the plan must be optimal at the price: compare the price to charge u_t and to discharge c_t with it
    for t in range(T):
        u_row = np.zeros(n)                                 # u_t = u_row . x - eps
        u_row[i_pi(t)] = alpha
        u_row[i_nu_up(t)] = -alpha
        u_const = -eps
        c_row = np.zeros(n)                                 # c_t = c_row . x + zeta
        c_row[i_pi(t)] = beta
        c_row[i_nu_lo(t)] = beta
        c_const = zeta

        if p[t] < ON_LIMIT:                                         # no charge:   u <= price
            A_ub.append(u_row)
            b_ub.append(prices[t] - u_const)
        elif p[t] > bat["p_charge_max"] - ON_LIMIT:                 # full charge: u >= price
            A_ub.append(-u_row)
            b_ub.append(-(prices[t] - u_const))
        else:                                                       # partial:     u =  price
            A_eq.append(u_row)
            b_eq.append(prices[t] - u_const)

        if g[t] < ON_LIMIT:                                         # no discharge:   c >= price
            A_ub.append(-c_row)
            b_ub.append(-(prices[t] - c_const))
        elif g[t] > bat["p_discharge_max"] - ON_LIMIT:              # full discharge: c <= price
            A_ub.append(c_row)
            b_ub.append(prices[t] - c_const)
        else:                                                       # partial:        c =  price
            A_eq.append(c_row)
            b_eq.append(prices[t] - c_const)

    return dict(A_eq=np.array(A_eq), b_eq=b_eq, A_ub=np.array(A_ub) if A_ub else None, b_ub=b_ub or None,
                bounds=bounds, upper_binds=upper_binds, lower_binds=lower_binds)


def _pi_range(poly, T, tol=1e-5):
    """Range (lo, hi) of every pi_t over the polyhedron, and the vertices found (two per hour: min, max).
    If the polyhedron is infeasible only because the plan comes from an LP solved to ~1e-7, the equalities are
    widened by tol (relative) and the inequalities loosened by the same amount."""

    def min_max(P):
        ranges, vertices = [], []
        for t in range(T):
            for sign in (1, -1):                    # minimise, then maximise pi_t
                objective = np.zeros(3 * T)
                objective[t] = sign
                r = linprog(objective, A_ub=P["A_ub"], b_ub=P["b_ub"], A_eq=P["A_eq"], b_eq=P["b_eq"],
                            bounds=P["bounds"], method="highs")
                if r.status != 0:
                    return None, r.message
                vertices.append(r.x)
            ranges.append((vertices[-2][t], vertices[-1][t]))
        return (ranges, vertices), None

    res, msg = min_max(poly)
    if res is None:
        # widen every equality a = b into b - slack <= a <= b + slack, and every inequality by slack
        A_eq, b_eq = np.asarray(poly["A_eq"]), np.asarray(poly["b_eq"], float)
        slack = tol * max(1.0, float(np.max(np.abs(poly["b_eq"]))))
        A_ub, b_ub = [A_eq, -A_eq], [b_eq + slack, -b_eq + slack]
        if poly["A_ub"] is not None:
            A_ub.append(np.asarray(poly["A_ub"]))
            b_ub.append(np.asarray(poly["b_ub"], float) + slack)
        res, msg2 = min_max(dict(poly, A_eq=None, b_eq=None, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub)))
        assert res is not None, f"{msg} (also with slack={slack:.1e}: {msg2})"
    return res


def _prelimit(poly, gamma, T):
    """Pre-limit vertex: pi_1 = its maximum, pi_t = clip(pi_{t-1}/gamma, lo_t, hi_t); nu_up, nu_lo then follow."""
    ranges, vertices = _pi_range(poly, T)

    pi = np.empty(T)
    pi[0] = ranges[0][1]
    for t in range(1, T):
        lo, hi = ranges[t]
        pi[t] = min(max(pi[t - 1] / gamma, lo), hi)

    # hour 1 takes nu from the vertex where pi_1 is largest; afterwards the jump of pi between two hours is taken
    # by nu_up (upper limit binds) or nu_lo (lower limit binds)
    nu_up, nu_lo = np.zeros(T), np.zeros(T)
    nu_up[0], nu_lo[0] = vertices[1][T], vertices[1][2 * T]
    for t in range(T - 1):
        jump = pi[t + 1] - pi[t] / gamma
        if poly["upper_binds"][t + 1]:
            nu_up[t + 1] = max(0.0, jump)
        elif poly["lower_binds"][t + 1]:
            nu_lo[t + 1] = max(0.0, -jump)
    return pi, nu_up, nu_lo


def _bid(bat, forecast):
    """Plan at the forecast, then the prices to charge (u) and to discharge (c) from the pre-limit multipliers."""
    res, _ = self_schedule(bat, forecast, T, DT)
    assert res.status == 0, res.message
    p, g, s = res.x[:T], res.x[T:2 * T], res.x[2 * T:]
    pi, nu_up, nu_lo = _prelimit(_polyhedron(bat, forecast, p, g, s, T, DT), bat["retention"], T)
    return dict(u=bat["eta_charge"] * (pi - nu_up) - bat["wear_charge"],
                c=bat["wear_discharge"] + bat["inv_eta_discharge"] * (pi + nu_lo), p0=p, g0=g)


def hourly_bids(bat, forecast, e, d):
    """Bid of battery e (index) on day d at its forecast. If the multipliers cannot be found, retry up to 4 times
    with a 1e-3 EUR/MWh jitter on the forecast (seeded by day, battery and attempt).
    Returns dict(u, c, p0, g0) and the blocks sent to the market."""
    for attempt in range(5):
        jitter = np.random.default_rng([97, d, e, attempt]).uniform(-1e-3, 1e-3, T) if attempt else 0.0
        try:
            b = _bid(bat, forecast + jitter)
            break
        except AssertionError:
            pass
    else:
        raise RuntimeError(f"bids failed 5 times (day {d}, battery {e})")

    # one block per hour and direction: the planned quantity, DELTA more attractive so that it clears at the plan's price
    blocks = dict(charge=[[(b["u"][t] + DELTA, b["p0"][t])] for t in range(T)],
                  discharge=[[(b["c"][t] - DELTA, b["g0"][t])] for t in range(T)])
    return b, blocks
