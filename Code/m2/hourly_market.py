"""World B: the existing hourly day-ahead market, then real time.

1. clear_day: every hour cleared on its own (merit order): generator blocks at marginal cost, the batteries' charge
   bids and discharge offers, and load shedding at VOLL. The price is the dual of the balance row.
2. real time, each battery: the SOC-feasible schedule closest (L1) to what it sold (repair); each hour, generators
   move from their day-ahead schedule at their cost plus a premium PSI per MWh moved (redispatch), any shortfall is
   shed at VOLL, and a surplus of battery injection is spilled (reported, not priced).
3. welfare: SW = -(generation cost + PSI x redispatched MWh + VOLL x shed MWh + battery wear) + sum_e w_e s_eT,
   at the batteries' true data; profit of each battery at the day-ahead price, with the imbalance premium.
"""
import numpy as np
from scipy.optimize import linprog

from . import T, DT, VOLL, PSI


def _clear_hour(case, t, blocks, voll):
    """Variables: generator blocks, then per battery its charge blocks and its discharge blocks, then shedding."""
    D = float(case["D"][0, t])
    c, bounds, bal = [], [], []

    # generator blocks: supply at their marginal cost
    for G in case["generators"]:
        for cost, qb in G["blocks"]:
            c.append(cost)
            bounds.append((0, qb[t]))
            bal.append(1.0)
    n_gen = len(c)

    # batteries: charge bids are demand (negative cost = willingness to pay), discharge offers are supply
    sl_p, sl_g = [], []
    for eb in blocks:
        a = len(c)
        for price, qty in eb["charge"][t]:
            c.append(-price)
            bounds.append((0, max(qty, 0.0)))
            bal.append(-1.0)
        sl_p.append(slice(a, len(c)))

        a = len(c)
        for price, qty in eb["discharge"][t]:
            c.append(price)
            bounds.append((0, max(qty, 0.0)))
            bal.append(1.0)
        sl_g.append(slice(a, len(c)))

    # load shedding at VOLL keeps every hour feasible
    c.append(voll)
    bounds.append((0, D))
    bal.append(1.0)

    res = linprog(c, A_eq=[bal], b_eq=[D], bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return (res.eqlin.marginals[0], np.array(res.x[:n_gen]), [float(sum(res.x[s])) for s in sl_p],
            [float(sum(res.x[s])) for s in sl_g], float(res.x[-1]))


def clear_day(case, blocks, voll=VOLL):
    """Day-ahead result: price (T), generator blocks (n x T), charge and discharge of every battery, shedding."""
    n_gen = sum(len(G["blocks"]) for G in case["generators"])
    E = len(blocks)
    out = dict(lam=np.zeros(T), q=np.zeros((n_gen, T)), p=[np.zeros(T) for _ in range(E)], g=[np.zeros(T) for _ in range(E)],
               shed=np.zeros(T))

    for t in range(T):
        lam, q, p, g, shed = _clear_hour(case, t, blocks, voll)
        out["lam"][t] = lam
        out["q"][:, t] = q
        out["shed"][t] = shed
        for e in range(E):
            out["p"][e][t] = p[e]
            out["g"][e][t] = g[e]
    return out


def repair(S, p_da, g_da):
    """SOC-feasible (p, g, s) closest to the day-ahead schedule in L1 distance; also the MWh not delivered."""
    a, b, gam = S["eta_charge"], S["inv_eta_discharge"], S["retention"]
    n = 7 * T                               # p, g, s, then up/down deviations of p and of g
    c = np.zeros(n)
    c[3 * T:] = 1.0                         # minimise the total deviation

    Aeq, beq, Aub, bub = [], [], [], []
    for t in range(T):
        # p_t - dev_up + dev_down = what was sold; the same for g_t
        r = np.zeros(n)
        r[t] = 1.0
        r[3 * T + t] = -1.0
        r[4 * T + t] = 1.0
        Aeq.append(r)
        beq.append(p_da[t])

        r = np.zeros(n)
        r[T + t] = 1.0
        r[5 * T + t] = -1.0
        r[6 * T + t] = 1.0
        Aeq.append(r)
        beq.append(g_da[t])

        # SOC dynamics and the energy limits, as in the owner's plan (owner.self_schedule)
        r = np.zeros(n)
        r[2 * T + t] = 1.0
        r[t] = -DT * a
        r[T + t] = DT * b
        if t > 0:
            r[2 * T + t - 1] = -gam
            beq.append(0.0)
        else:
            beq.append(gam * S["soc_start"])
        Aeq.append(r)

        r = np.zeros(n)
        r[t] = DT * a
        if t > 0:
            r[2 * T + t - 1] = gam
            bub.append(S["soc_max"])
        else:
            bub.append(S["soc_max"] - gam * S["soc_start"])
        Aub.append(r)

        r = np.zeros(n)
        r[T + t] = DT * b
        if t > 0:
            r[2 * T + t - 1] = -gam
            bub.append(-S["soc_min"])
        else:
            bub.append(-S["soc_min"] + gam * S["soc_start"])
        Aub.append(r)

    bnd = [(0, S["p_charge_max"])] * T + [(0, S["p_discharge_max"])] * T + [(None, None)] * T + [(0, None)] * (4 * T)
    res = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=bnd, method="highs")
    assert res.status == 0, res.message
    return res.x[:T], res.x[T:2 * T], res.x[2 * T:3 * T], DT * float(np.sum(res.x[3 * T:]))


def _redispatch(case, t, q0, need, psi, voll):
    """Generators move from q0 to supply `need` MW; returns (q_rt, shed, MW moved, spilled MW)."""
    spill = 0.0
    if need < -1e-9:                        # batteries inject more than demand: the surplus is spilled
        spill, need = -need, 0.0
    need = max(need, 0.0)

    # variables: up moves (cost + psi), down moves (psi - cost, the fuel saved is returned), shedding (VOLL)
    costs = np.array([cost for G in case["generators"] for cost, _ in G["blocks"]])
    caps = np.array([qb[t] for G in case["generators"] for _, qb in G["blocks"]])
    q0 = np.asarray(q0)
    n = len(costs)
    c = np.concatenate([costs + psi, psi - costs, [voll]])
    bounds = [(0, caps[j] - q0[j]) for j in range(n)] + [(0, q0[j]) for j in range(n)] + [(0, None)]

    res = linprog(c, A_eq=[np.concatenate([np.ones(n), -np.ones(n), [1.0]])], b_eq=[need - float(q0.sum())],
                  bounds=bounds, method="highs")
    assert res.status == 0, res.message
    up, dn = res.x[:n], res.x[n:2 * n]
    return q0 + up - dn, float(res.x[2 * n]), float(np.sum(up) + np.sum(dn)), spill


def evaluate(case, blocks, psi=PSI, voll=VOLL):
    """Day-ahead clearing, real time and realised welfare of one day (batteries as in case['ess'], true data)."""
    ess = case["ess"]
    E = len(blocks)

    # day ahead, then each battery repairs its schedule
    da = clear_day(case, blocks, voll)
    rep = [repair(ess[e], da["p"][e], da["g"][e]) for e in range(E)]
    p_rt, g_rt, s_rt = [r[0] for r in rep], [r[1] for r in rep], [r[2] for r in rep]

    # each hour, the generators cover what the batteries really do
    q_rt = np.zeros(da["q"].shape)
    shed, moved, spill = np.zeros(T), np.zeros(T), 0.0
    for t in range(T):
        need = case["D"][0, t] - sum(g_rt[e][t] for e in range(E)) + sum(p_rt[e][t] for e in range(E))
        q_rt[:, t], shed[t], moved[t], sp = _redispatch(case, t, da["q"][:, t], need, psi, voll)
        spill += sp

    # welfare components (EUR); term = value of the energy left at midnight
    costs = [cost for G in case["generators"] for cost, _ in G["blocks"]]
    w = dict(gen=DT * float(sum(costs[j] * q_rt[j].sum() for j in range(len(costs)))),
             red=psi * DT * float(moved.sum()), shed=voll * DT * float(shed.sum()),
             deg=DT * float(sum(S["wear_charge"] * p_rt[e].sum() + S["wear_discharge"] * g_rt[e].sum() for e, S in enumerate(ess[:E]))),
             term=float(sum(S["w_account"] * s_rt[e][-1] for e, S in enumerate(ess[:E]))))
    w["SW"] = -(w["gen"] + w["red"] + w["shed"] + w["deg"] - w["term"])

    return dict(da=da, p_rt=p_rt, g_rt=g_rt, s_rt=s_rt, shed_rt=shed, welfare=w, spill=spill,
                undeliverable=sum(r[3] for r in rep))


def profit(S, p_da, g_da, p_rt, g_rt, s_T, lam, psi=PSI):
    """Battery profit of the day: day-ahead price x what it did, minus psi x deviation, wear, plus w x energy kept."""
    net_rt, net_da = g_rt - p_rt, g_da - p_da
    pay = DT * float(np.sum(lam * net_rt))
    penalty = psi * (DT * float(np.sum(np.abs(net_rt - net_da))))
    return pay - penalty - DT * float(S["wear_charge"] * p_rt.sum() + S["wear_discharge"] * g_rt.sum()) + float(S["w_account"] * s_T)
