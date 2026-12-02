"""Library of the M2 experiments: SOC design (world A) vs hourly bids (world B) on the scaled DK1 system.

    system.py         data, thermal supply curve, batteries, one case per day
    soc_design.py     world A: the ISO's SOC linear programme (Baldick's design)
    owner.py          what every battery owner computes: 48-hour plan, end value w', hourly bids
    lear.py           LEAR price forecasts (today and, directly, tomorrow)
    hourly_market.py  world B: hourly clearing, real-time repair and redispatch, welfare and profit
"""
T, DT = 24, 1.0          # hours per day, hours per period
VOLL = 1000.0            # value of lost load = price cap (EUR/MWh)
PSI = 10.0               # real-time redispatch premium (EUR/MWh moved)
ERR = 0.02               # individual multiplicative forecast error of every battery (+-2 %, uniform)
DELTA = 0.01             # price spread of the planned block in the hourly bids (EUR/MWh)
