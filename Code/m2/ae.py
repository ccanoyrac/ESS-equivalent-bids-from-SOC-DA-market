"""AE track: single days of world B started from the global optimum (no LEAR, days independent).

Day d, battery e: start energy soc_start[d, e] and end value w' = w_end[d, e] = pi at midnight, both from the global
optimum (global_opt.py). The battery forecasts today's prices, plans, and bids its planned quantity (owner.hourly_bids);
the hourly market clears and real time repairs (hourly_market.evaluate).

AE0 is the global optimum cut to the day (not solved again: with w' = pi the end energy is not unique, so a new solve
gives the same value but other quantities). Both are measured with the same welfare of the day,
    SW_d = -(cost of the day) + sum_e w_end[d,e] s_e,end - sum_e w_start[d,e] s_e,start,
so loss_d = SW_AE0,d - SW_B,d >= 0 measures only what is lost within the day, and the days of AE0 add up to the
global welfare.
"""
import copy

import numpy as np

from . import T, DT
from .owner import hourly_bids
from .hourly_market import evaluate


def ae0_day(G, d):
    """Welfare of day d in the global optimum (AE0) and without storage, with the AE welfare of the day."""
    h = slice(T * d, T * d + T)
    s_end = G["s"][:, h][:, -1]
    s_start = G["soc_start"][d]
    SW = -G["cost_by_hour"][h].sum() + float(G["w_end"][d] @ s_end) - float(G["w_start"][d] @ s_start)
    SWno = -G["cost_no_by_hour"][h].sum()
    return dict(SW=SW, SWno=SWno, V=SW - SWno, lam=G["lam"][h], s_end=s_end)


def world_b_day(case, G, d, forecasts):
    """Day d of world B from the global start energy, with w' = pi at midnight. forecasts: one price vector (T) per
    battery. Returns the welfare of the day (AE measure), prices, offered and cleared quantities, shed, undelivered."""
    case = copy.deepcopy(case)
    for bat, s0, w in zip(case["ess"], G["soc_start"][d], G["w_end"][d]):
        bat["soc_start"] = float(s0)
        bat["w_account"] = float(w)          # w' of the bids, and the value of the energy kept in the welfare

    bids = [hourly_bids(bat, forecasts[e], e, d) for e, bat in enumerate(case["ess"])]
    out = evaluate(case, [b[1] for b in bids])
    welfare = out["welfare"]                 # SW = -(cost) + sum_e w_end s_end
    SW = welfare["SW"] - float(G["w_start"][d] @ G["soc_start"][d])
    return dict(SW=SW, lam=np.array(out["da"]["lam"]), components=welfare, shed=DT * out["shed_rt"].sum(),
                undeliverable=out["undeliverable"], spill=DT * out["spill"],
                s_end=np.array([s[-1] for s in out["s_rt"]]),
                offered_charge=np.array([b[0]["p0"] for b in bids], np.float32),
                offered_discharge=np.array([b[0]["g0"] for b in bids], np.float32),
                cleared_charge=np.array(out["da"]["p"], np.float32), cleared_discharge=np.array(out["da"]["g"], np.float32))
