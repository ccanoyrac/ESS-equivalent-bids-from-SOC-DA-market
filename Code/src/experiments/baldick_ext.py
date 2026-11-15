"""Extended Baldick system: Baldick (2026) Sec. 4.7 with many units and finer time.

Purpose
-------
The benchmark system for (i) the computational burden and (ii) the welfare experiments
with many batteries. It keeps the *aggregate* system of Baldick's single-bus example
(same demand, renewable and thermal energy per 4-hour block, same thermal capacity and
average cost, same total storage) and adds:

* many thermal units and many batteries. Demand stays one inelastic block and renewables
  one block at 0 $/MWh, as in Baldick: splitting either would not change the market;
* any time resolution T dividing 288 (6 = Baldick's own 4-hour blocks, 24 = hourly,
  96 = 15 min, 288 = 5 min);
* smooth, seeded deviations around the interpolated profiles.

Construction (all steps are deterministic given `seed`)
-------------------------------------------------------
1. Interpolation. Baldick gives one value per 4-hour block (block averages). The profile
   on the 5-minute grid is the *smoothest* non-negative curve with exactly those block
   averages: it minimises the squared second differences subject to the six block means
   (for demand the curvature is taken around midnight too, so the day closes on itself).
2. Units. Thermal capacity and storage energy are split into shares drawn from a symmetric
   Dirichlet distribution (concentration `kappa`): shares sum to one, so totals are
   unchanged. Thermal costs are spread around 50 $/MWh with capacity-weighted mean 50.
3. Deviations. The demand and renewable 5-minute profiles are multiplied by
   (1 + sigma * z), where z is a unit-variance AR(1) process with correlation time `tau_h`.
   Demand is clipped at zero; renewable availability is clipped to [0, capacity], capacity
   being `renew_cap_margin` above the interpolated peak. Deviations are zero-mean, so block
   energies match Baldick's in expectation, not exactly; `report()` shows the differences.
4. Resolution. Every series is generated once on the 5-minute grid and *averaged* to the
   requested T, so all resolutions describe the same day and only T changes.
5. Random streams. Demand, renewables, thermal fleet and batteries use independent child
   seeds, so changing the number of batteries does not change demand or generation.

With `n_thermal = n_ess = 1`, `sigma_* = 0`, homogeneous batteries and T = 6, the case is
exactly `verify_equivalence.baldick_case(800, 40)` (tests/test_baldick_ext.py).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

# ---- Baldick (2026) Sec. 4.7, single-bus example: one value per 4-hour block
BLOCK_H = 4.0
BALDICK_DEMAND = np.array([100, 200, 300, 300, 200, 100], float)  # MW, inelastic
BALDICK_RENEW = np.array([200, 100, 500, 500, 25, 0], float)  # MW available, 0 $/MWh
BALDICK_THERMAL_CAP = 100.0  # MW, constant
BALDICK_THERMAL_COST = 50.0  # $/MWh
BALDICK_ESS = dict(smax=800.0, pbar=1000.0, a=0.9, b=1.0, g=1.0, eps=1.0, zet=1.0, s0=0.0, smin=0.0, w=40.0)

FINE_T = 288  # 5-minute grid, the finest resolution
FINE_DT = 24.0 / FINE_T


@dataclass(frozen=True)
class ExtSettings:
    """Every modelling choice of the extended system, in one place."""

    T: int = 24  # intervals per day; must divide 288
    seed: int = 1

    # units
    n_thermal: int = 20
    n_ess: int = 10
    kappa: float = 5.0  # how unequal unit sizes are (symmetric Dirichlet; large = equal)

    # thermal fleet: costs spread +-thermal_spread around Baldick's 50 $/MWh, then shifted
    # so that the capacity-weighted mean is exactly 50 $/MWh
    thermal_spread: float = 10.0

    # deviations around the interpolated profiles (fraction of the profile)
    sigma_demand: float = 0.05
    sigma_renew: float = 0.15
    tau_h: float = 1.0  # correlation time of the AR(1) deviations, hours
    renew_cap_margin: float = 0.10  # renewable capacity above the interpolated peak

    # batteries: total energy as Baldick's 800 MWh, split among n_ess
    ess_total_mwh: float = BALDICK_ESS["smax"]
    ess_power_ratio: float = BALDICK_ESS["pbar"] / BALDICK_ESS["smax"]  # MW per MWh (Baldick: 1.25)
    a_range: tuple = (0.86, 0.94)  # charging efficiency factor, around Baldick's 0.9
    b_range: tuple = (1.00, 1.06)  # discharge factor (>= 1), Baldick: 1.0
    w_range: tuple = (35.0, 45.0)  # end-of-day value, $/MWh, around Baldick's 40
    heterogeneous_ess: bool = True

    # optional load shedding block (off = Baldick's own system)
    voll: float | None = None


# --------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------
def histopolate(block_vals: np.ndarray, n_fine: int = FINE_T, periodic: bool = True) -> np.ndarray:
    """Smoothest non-negative profile on an n_fine grid whose 4-hour block averages are
    exactly `block_vals`: minimises the sum of squared second differences (curvature),
    subject to the block means and x >= 0. With `periodic`, the curvature is also taken
    around midnight, so the day ends where it starts (used for demand; renewable
    availability is not forced to close). A small convex QP (solved with cvxpy)."""
    import cvxpy as cp
    nb = len(block_vals); k = n_fine // nb
    x = cp.Variable(n_fine)
    idx = range(n_fine) if periodic else range(1, n_fine - 1)
    d2 = cp.hstack([x[(i + 1) % n_fine] - 2 * x[i] + x[i - 1] for i in idx])
    cons = [x >= 0] + [cp.sum(x[b * k:(b + 1) * k]) / k == block_vals[b] for b in range(nb)]
    cp.Problem(cp.Minimize(cp.sum_squares(d2)), cons).solve(solver=cp.CLARABEL)
    v = np.maximum(np.asarray(x.value).ravel(), 0.0)
    # restore exact block means after the round-off clip
    return v * np.repeat(block_vals / np.maximum(v.reshape(nb, k).mean(1), 1e-12), k) * (np.repeat(block_vals, k) > 0)


def ar1(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    """Stationary AR(1), unit variance."""
    z = np.empty(n)
    z[0] = rng.standard_normal()
    s = np.sqrt(1.0 - rho**2)
    for t in range(1, n):
        z[t] = rho * z[t - 1] + s * rng.standard_normal()
    return z


def deviations(rng, sigma, tau_h):
    """(FINE_T,) multiplicative factors 1 + sigma*z, z a unit-variance AR(1)."""
    if sigma == 0.0:
        return np.ones(FINE_T)
    return 1.0 + sigma * ar1(rng, FINE_T, np.exp(-FINE_DT / tau_h))


def shares(rng, n, kappa):
    return np.ones(1) if n == 1 else rng.dirichlet(np.full(n, kappa))


def to_T(x_fine: np.ndarray, T: int) -> np.ndarray:
    """Average a (..., 288) series to (..., T)."""
    if FINE_T % T:
        raise ValueError(f"T = {T} must divide {FINE_T}")
    k = FINE_T // T
    return x_fine.reshape(*x_fine.shape[:-1], T, k).mean(-1)


# --------------------------------------------------------------------------------------
# the case
# --------------------------------------------------------------------------------------
def extended_case(st: ExtSettings = ExtSettings()) -> dict:
    """A case dict in `verify_equivalence` format (single bus), plus `meta`."""
    T = st.T
    ss = np.random.SeedSequence(st.seed)
    r_dem, r_ren, r_th, r_ess = (np.random.default_rng(s) for s in ss.spawn(4))

    # 1. base profiles on the 5-minute grid
    base_D = histopolate(BALDICK_DEMAND)
    base_R = histopolate(BALDICK_RENEW, periodic=False)

    # 3. deviations: demand clipped at 0, renewables clipped to [0, capacity]
    D_fine = np.maximum(base_D * deviations(r_dem, st.sigma_demand, st.tau_h), 0.0)
    cap_r = base_R.max() * (1.0 + st.renew_cap_margin)
    R_fine = np.clip(base_R * deviations(r_ren, st.sigma_renew, st.tau_h), 0.0, cap_r)

    # 2. thermal fleet: capacities sum to 100 MW, capacity-weighted mean cost = 50 $/MWh
    cap_th = BALDICK_THERMAL_CAP * shares(r_th, st.n_thermal, st.kappa)
    if st.n_thermal == 1:
        cost_th = np.array([BALDICK_THERMAL_COST])
    else:
        cost_th = BALDICK_THERMAL_COST + st.thermal_spread * r_th.uniform(-1.0, 1.0, st.n_thermal)
        cost_th += BALDICK_THERMAL_COST - np.dot(cap_th, cost_th) / cap_th.sum()

    # 2. batteries: energy split by Dirichlet shares, parameters around Baldick's
    E = st.n_ess
    sm = st.ess_total_mwh * shares(r_ess, E, st.kappa)
    if st.heterogeneous_ess and E > 1:
        a = r_ess.uniform(*st.a_range, E)
        b = r_ess.uniform(*st.b_range, E)
        w = r_ess.uniform(*st.w_range, E)
    else:
        a = np.full(E, BALDICK_ESS["a"]); b = np.full(E, BALDICK_ESS["b"]); w = np.full(E, BALDICK_ESS["w"])
    ess = [dict(n=0, a=float(a[e]), b=float(b[e]), g=BALDICK_ESS["g"], eps=BALDICK_ESS["eps"],
                zet=BALDICK_ESS["zet"], smin=0.0, smax=float(sm[e]), s0=BALDICK_ESS["s0"],
                pbar=float(st.ess_power_ratio * sm[e]), gbar=float(st.ess_power_ratio * sm[e]), w=float(w[e]))
           for e in range(E)]

    # 4. average to the requested resolution
    D_T = to_T(D_fine, T)
    R_T = to_T(R_fine, T)

    gens = [dict(n=0, blocks=[(0.0, list(R_T))], Ru=1e6, Rd=1e6, kind="renewable", name="R")]
    gens += [dict(n=0, blocks=[(float(cost_th[k]), [float(cap_th[k])] * T)], Ru=1e6, Rd=1e6, kind="thermal",
                  name=f"G{k+1}") for k in range(st.n_thermal)]
    if st.voll is not None:
        gens.append(dict(n=0, blocks=[(float(st.voll), [float(2 * D_T.max())] * T)], Ru=1e6, Rd=1e6,
                         kind="shedding", name="VOLL"))

    return dict(
        name=f"Extended Baldick: T={T}, {st.n_thermal} thermal units, {E} batteries, seed {st.seed}",
        T=T, dT=24.0 / T, N=1, lines=[], y=[], fbar=[], ref=0,
        gens=gens, loads=[], D=D_T[None, :], ess=ess,
        meta=dict(settings=asdict(st), renewable_cap=cap_r, thermal_cap=cap_th, thermal_cost=cost_th,
                  fine=dict(demand=D_fine, renew=R_fine, base_demand=base_D, base_renew=base_R)),
    )


def report(case: dict) -> dict:
    """Aggregate checks against Baldick's block values."""
    m = case["meta"]
    fd, fr = m["fine"]["demand"], m["fine"]["renew"]
    blk = lambda x: x.reshape(6, -1).mean(1)
    return dict(
        demand_block=blk(fd), demand_block_dev_pct=100 * (blk(fd) / BALDICK_DEMAND - 1),
        renew_block=blk(fr),
        thermal_total=m["thermal_cap"].sum(),
        thermal_wavg_cost=np.dot(m["thermal_cap"], m["thermal_cost"]) / m["thermal_cap"].sum(),
        thermal_cost_range=(m["thermal_cost"].min(), m["thermal_cost"].max()),
        ess_total=sum(S["smax"] for S in case["ess"]),
    )
