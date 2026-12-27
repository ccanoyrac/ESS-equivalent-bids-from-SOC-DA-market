"""World B: the existing hourly day-ahead market, then real time.

1. clear_day: every hour cleared on its own (merit order): generator blocks at marginal cost, the batteries' charge
   bids and discharge offers, and load shedding at VOLL. The price is the dual of the balance row.
2. real time, each battery: the SOC-feasible schedule closest (L1) to what it sold (repair); each hour, generators
   move from their day-ahead schedule at their cost plus a premium PSI per MWh moved (redispatch), any shortfall is
   shed at VOLL, and a surplus of battery injection is spilled (reported, not priced).
3. welfare: SW = -(generation cost + PSI x redispatched MWh + VOLL x shed MWh + battery wear) + sum_e w_e s_eT,
   at the batteries' true data; profit of each battery at the day-ahead price, with the imbalance premium.

Battery notation as in owner.py: alpha (eta_charge), beta (inv_eta_discharge), gamma (retention).
"""
import numpy as np
from scipy.optimize import linprog

from . import T, DT, VOLL, PSI


def _clear_hour(case, t, blocks, voll):
    """Merit-order clearing of hour t. Variables: generator blocks, then per battery its charge blocks and its
    discharge blocks, then shedding. Returns (price, generator blocks, charge and discharge of each battery, shedding)."""
    demand = float(case["D"][0, t])
    cost, bounds, balance_row = [], [], []

    # generator blocks: supply at their marginal cost
    for gen in case["generators"]:
        for block_cost, block_mw in gen["blocks"]:
            cost.append(block_cost)
            bounds.append((0, block_mw[t]))
            balance_row.append(1.0)
    n_gen = len(cost)

    # batteries: charge bids are demand (negative cost = willingness to pay), discharge offers are supply
    charge_cols, discharge_cols = [], []          # columns of each battery's charge / discharge blocks
    for bat_blocks in blocks:
        first = len(cost)
        for price, qty in bat_blocks["charge"][t]:
            cost.append(-price)
            bounds.append((0, max(qty, 0.0)))
            balance_row.append(-1.0)
        charge_cols.append(slice(first, len(cost)))

        first = len(cost)
        for price, qty in bat_blocks["discharge"][t]:
            cost.append(price)
            bounds.append((0, max(qty, 0.0)))
            balance_row.append(1.0)
        discharge_cols.append(slice(first, len(cost)))

    # load shedding at VOLL keeps every hour feasible
    cost.append(voll)
    bounds.append((0, demand))
    balance_row.append(1.0)

    # one balance row: supply - charge = demand; its dual is the price
    res = linprog(cost, A_eq=[balance_row], b_eq=[demand], bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return (res.eqlin.marginals[0], np.array(res.x[:n_gen]), [float(sum(res.x[cols])) for cols in charge_cols],
            [float(sum(res.x[cols])) for cols in discharge_cols], float(res.x[-1]))


def clear_day(case, blocks, voll=VOLL):
    """Day-ahead result: price lam (T), generator blocks q (blocks x T), charge p and discharge g of every battery,
    shedding."""
    n_gen = sum(len(gen["blocks"]) for gen in case["generators"])
    n_bat = len(blocks)
    out = dict(lam=np.zeros(T), q=np.zeros((n_gen, T)), p=[np.zeros(T) for _ in range(n_bat)],
               g=[np.zeros(T) for _ in range(n_bat)], shed=np.zeros(T))

    for t in range(T):
        lam, q, p, g, shed = _clear_hour(case, t, blocks, voll)
        out["lam"][t] = lam
        out["q"][:, t] = q
        out["shed"][t] = shed
        for e in range(n_bat):
            out["p"][e][t] = p[e]
            out["g"][e][t] = g[e]
    return out


def repair(bat, p_da, g_da):
    """SOC-feasible (p, g, s) closest to the day-ahead schedule in L1 distance; also the MWh not delivered.
    x = [p (T), g (T), s (T), p_up, p_down, g_up, g_down (T each)]: the deviations from what was sold."""
    alpha, beta, gamma = bat["eta_charge"], bat["inv_eta_discharge"], bat["retention"]
    n = 7 * T
    cost = np.zeros(n)
    cost[3 * T:] = 1.0                       # minimise the total deviation

    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for t in range(T):
        # p_t - p_up + p_down = what was sold; the same for g_t
        row = np.zeros(n)
        row[t] = 1.0
        row[3 * T + t] = -1.0
        row[4 * T + t] = 1.0
        A_eq.append(row)
        b_eq.append(p_da[t])

        row = np.zeros(n)
        row[T + t] = 1.0
        row[5 * T + t] = -1.0
        row[6 * T + t] = 1.0
        A_eq.append(row)
        b_eq.append(g_da[t])

        # SOC dynamics and the energy limits, as in the owner's plan (owner.self_schedule)
        row = np.zeros(n)
        row[2 * T + t] = 1.0
        row[t] = -DT * alpha
        row[T + t] = DT * beta
        if t > 0:
            row[2 * T + t - 1] = -gamma
            b_eq.append(0.0)
        else:
            b_eq.append(gamma * bat["soc_start"])
        A_eq.append(row)

        row = np.zeros(n)
        row[t] = DT * alpha
        if t > 0:
            row[2 * T + t - 1] = gamma
            b_ub.append(bat["soc_max"])
        else:
            b_ub.append(bat["soc_max"] - gamma * bat["soc_start"])
        A_ub.append(row)

        row = np.zeros(n)
        row[T + t] = DT * beta
        if t > 0:
            row[2 * T + t - 1] = -gamma
            b_ub.append(-bat["soc_min"])
        else:
            b_ub.append(-bat["soc_min"] + gamma * bat["soc_start"])
        A_ub.append(row)

    bounds = [(0, bat["p_charge_max"])] * T + [(0, bat["p_discharge_max"])] * T + [(None, None)] * T + [(0, None)] * (4 * T)
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return res.x[:T], res.x[T:2 * T], res.x[2 * T:3 * T], DT * float(np.sum(res.x[3 * T:]))


def _redispatch(case, t, q_da, need, psi, voll):
    """Generators move from their day-ahead blocks q_da to supply `need` MW; returns (q_rt, shed, MW moved, spilled MW)."""
    spill = 0.0
    if need < -1e-9:                        # batteries inject more than demand: the surplus is spilled
        spill, need = -need, 0.0
    need = max(need, 0.0)

    # variables: up moves (cost + psi), down moves (psi - cost, the fuel saved is returned), shedding (VOLL)
    block_cost = np.array([c for gen in case["generators"] for c, _ in gen["blocks"]])
    block_cap = np.array([mw[t] for gen in case["generators"] for _, mw in gen["blocks"]])
    q_da = np.asarray(q_da)
    n = len(block_cost)
    cost = np.concatenate([block_cost + psi, psi - block_cost, [voll]])
    bounds = [(0, block_cap[j] - q_da[j]) for j in range(n)] + [(0, q_da[j]) for j in range(n)] + [(0, None)]

    # balance: day-ahead generation + up - down + shed = need
    res = linprog(cost, A_eq=[np.concatenate([np.ones(n), -np.ones(n), [1.0]])], b_eq=[need - float(q_da.sum())],
                  bounds=bounds, method="highs")
    assert res.status == 0, res.message
    up, down = res.x[:n], res.x[n:2 * n]
    return q_da + up - down, float(res.x[2 * n]), float(np.sum(up) + np.sum(down)), spill


def evaluate(case, blocks, psi=PSI, voll=VOLL):
    """Day-ahead clearing, real time and realised welfare of one day (batteries as in case['ess'], true data)."""
    batteries = case["ess"]
    n_bat = len(blocks)

    # day ahead, then each battery repairs its schedule
    da = clear_day(case, blocks, voll)
    repaired = [repair(batteries[e], da["p"][e], da["g"][e]) for e in range(n_bat)]
    p_rt, g_rt, s_rt = [r[0] for r in repaired], [r[1] for r in repaired], [r[2] for r in repaired]

    # each hour, the generators cover what the batteries really do
    q_rt = np.zeros(da["q"].shape)
    shed, moved, spill = np.zeros(T), np.zeros(T), 0.0
    for t in range(T):
        need = case["D"][0, t] - sum(g_rt[e][t] for e in range(n_bat)) + sum(p_rt[e][t] for e in range(n_bat))
        q_rt[:, t], shed[t], moved[t], spilled = _redispatch(case, t, da["q"][:, t], need, psi, voll)
        spill += spilled

    # welfare components (EUR); term = value of the energy left at midnight, at the accounting value
    block_cost = [c for gen in case["generators"] for c, _ in gen["blocks"]]
    welfare = dict(gen=DT * float(sum(block_cost[j] * q_rt[j].sum() for j in range(len(block_cost)))),
                   red=psi * DT * float(moved.sum()), shed=voll * DT * float(shed.sum()),
                   deg=DT * float(sum(bat["wear_charge"] * p_rt[e].sum() + bat["wear_discharge"] * g_rt[e].sum()
                                      for e, bat in enumerate(batteries[:n_bat]))),
                   term=float(sum(bat["w_account"] * s_rt[e][-1] for e, bat in enumerate(batteries[:n_bat]))))
    welfare["SW"] = -(welfare["gen"] + welfare["red"] + welfare["shed"] + welfare["deg"] - welfare["term"])

    return dict(da=da, p_rt=p_rt, g_rt=g_rt, s_rt=s_rt, shed_rt=shed, welfare=welfare, spill=spill,
                undeliverable=sum(r[3] for r in repaired))


def profit(bat, p_da, g_da, p_rt, g_rt, s_T, lam, psi=PSI):
    """Battery profit of the day: day-ahead price x what it did, minus psi x deviation, wear, plus w x energy kept."""
    net_rt, net_da = g_rt - p_rt, g_da - p_da
    pay = DT * float(np.sum(lam * net_rt))
    penalty = psi * (DT * float(np.sum(np.abs(net_rt - net_da))))
    wear = DT * float(bat["wear_charge"] * p_rt.sum() + bat["wear_discharge"] * g_rt.sum())
    return pay - penalty - wear + float(bat["w_account"] * s_T)
