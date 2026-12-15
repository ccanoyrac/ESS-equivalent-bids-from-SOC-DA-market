"""Offer prices of one day and the panels drawn with them (Fig. 6 and Figs. 11a-e).

The runs store the offered and cleared quantities but not the offer prices; rebuild() recomputes the prices exactly as
world B built them (same forecasts, start energy, w' and seeds) and checks them against the stored quantities.
They are cached in results/offer_prices.pkl."""
import os, pickle, numpy as np
import matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import RES, DAY, ES, NS, main_run, grid_run, world_b
from m2.system import all_cases, load_daily_profiles, THERMAL_CAPACITY_MW, COST_FIRST_MW, COST_LAST_MW
from m2.experiment import noisy
from m2.owner import hourly_bids

CACHE = os.path.join(RES, "offer_prices.pkl")
HALO = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]
C_FC, C_ASK, C_BID, C_LAM, C_STAR, C_D, C_REN = "#2a6fdb", "#c0392b", "#2e8b57", "#111111", "#7b5ea7", "#111111", "#8fc79a"
NORM = mc.Normalize(30, 70)


def rebuild(mode, run, d0, day, E, N):
    """u, c (N x 24): price to charge / to discharge; p0, g0: offered quantities; F: own forecasts; lam: cleared price."""
    ESS = all_cases(n_batteries=N, total_mwh=E)[0][d0]["ess"]
    rB = world_b(mode, run)
    H, TYPES = rB["H"], rB["TYPES"]

    # the stored state of the day: common forecasts, start energy and w' of every battery
    k = day - d0
    fc = H["fc"][k]
    s0 = np.asarray(H["s0"][k])
    w = np.asarray(H["w48"][k])
    out = dict(u=[], c=[], p0=[], g0=[], F=[], fc=fc, lam=np.asarray(H["lam"][k]), types=TYPES)

    # each battery's bid, exactly as world_b.py built it (same seeds)
    for e in range(N):
        F = noisy(fc[TYPES[e]] if TYPES[e] in fc else fc[0], [11, k, e], jitter=True)
        b, _ = hourly_bids(dict(ESS[e], soc_start=float(s0[e]), w_account=float(w[e])), F, e, k)
        for key, v in [("u", b["u"]), ("c", b["c"]), ("p0", b["p0"]), ("g0", b["g0"]), ("F", F)]:
            out[key].append(np.asarray(v))
    for key in ["u", "c", "p0", "g0", "F"]:
        out[key] = np.array(out[key])

    # the rebuilt quantities must equal the stored ones
    out["check"] = max(np.abs(out["g0"] - np.asarray(H["G0"][k])).max(), np.abs(out["p0"] - np.asarray(H["P0"][k])).max())
    return out


_cache = None


def offers(run):
    """Offer prices of 5 March 2025 for a run (rebuilt once, then cached)."""
    global _cache
    if _cache is None:
        _cache = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    if run not in _cache:
        if "main" in run:
            _cache[run] = rebuild(run.split("_")[-1], run, 0, DAY, 800, 100)
        else:
            E, N = [int(x[1:]) for x in run.split("_")[3:5]]
            _cache[run] = rebuild(run.split("_")[-1], run, 106, DAY, E, N)
        assert _cache[run]["check"] < 1e-3, f"{run}: rebuilt quantities differ by {_cache[run]['check']:.1e} MW"
        pickle.dump(_cache, open(CACHE, "wb"))
    return _cache[run]


def _median_where(X, mask):
    return np.array([np.median(X[mask[:, t], t]) if mask[:, t].any() else np.nan for t in range(X.shape[1])])


def _style(b, ymax):
    b.set_ylim(-0.04 * ymax, 1.12 * ymax)
    b.grid(axis="y", color="#e5e5e5", lw=0.6)
    b.tick_params(axis="y", labelsize=8)


def owners(b, o, ymax, legend=False):
    """Price panel under an owner panel: cleared price (wide light band), forecast (dashed), median offer prices (markers)."""
    h = np.arange(24)
    b.fill_between(h, 0, o["lam"], step="mid", color=C_LAM, alpha=0.10, lw=0, zorder=1)
    b.step(h, o["lam"], where="mid", color=C_LAM, lw=3.2, alpha=0.45, label="price that cleared", zorder=2)
    b.plot(h, o["F"].mean(0), "--", color=C_FC, lw=1.5, label="forecast (mean of the batteries)", zorder=3)

    # median offer prices, over the batteries that offer something in that hour
    ask = _median_where(o["c"], o["g0"] > 1e-3)
    bid = _median_where(o["u"], o["p0"] > 1e-3)
    b.plot(h, ask, "^", color=C_ASK, ms=8, mec="white", mew=0.9, label="offer price to discharge (median)", zorder=10, clip_on=False)
    b.plot(h, bid, "v", color=C_BID, ms=8, mec="white", mew=0.9, label="bid price to charge (median)", zorder=10, clip_on=False)
    _style(b, ymax)
    if legend:
        b.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8.5, loc=legend if isinstance(legend, str) else "lower left")


def iso(b, lam_star, ymax, legend=False):
    """Price panel under the ISO panel: optimal price."""
    b.step(np.arange(24), lam_star, where="mid", color=C_STAR, lw=2.0, label="optimal price λ* (ISO)", path_effects=HALO)
    _style(b, ymax)
    if legend:
        b.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8.5, loc=legend if isinstance(legend, str) else "lower left")


_days = None


def system(b, day, legend="upper left", K=THERMAL_CAPACITY_MW):
    """Demand, renewables and the thermal capacity stacked on top, coloured by marginal cost. Returns (colour map, handles)."""
    global _days
    if _days is None:
        _days = load_daily_profiles()[0]
    D, R = np.asarray(_days[day][1]), np.asarray(_days[day][2])
    h = np.arange(24)
    cmap = plt.cm.YlOrBr
    grad = np.linspace(COST_FIRST_MW, COST_LAST_MW, 100)[:, None]
    top = max(D.max(), (R + K).max())

    # each hour: renewables, the thermal capacity on top (colour = cost), and any shortfall hatched
    for t in h:
        b.bar(t, R[t], 1.0, color=C_REN, lw=0)
        b.imshow(grad, extent=[t - 0.5, t + 0.5, R[t], R[t] + K], origin="lower", cmap=cmap, norm=NORM, aspect="auto", zorder=1)
        if D[t] > R[t] + K:
            b.bar(t, D[t] - R[t] - K, 1.0, bottom=R[t] + K, facecolor="none", edgecolor="#c0392b", hatch="///", lw=0)
    b.step(h, D, where="mid", color=C_D, lw=2, zorder=3)

    b.set_xlim(-0.5, 23.5)
    b.set_ylim(0, top * 1.3)
    b.set_xticks(range(0, 24, 4))
    b.grid(axis="y", color="#e5e5e5", lw=0.6)
    b.tick_params(axis="y", labelsize=8)
    handles = [Line2D([], [], color=C_D, lw=2, label="demand"), Patch(color=C_REN, label="renewables available"),
               Patch(color=cmap(NORM(50)), label=f"thermal capacity ({K:.0f} MW, {COST_FIRST_MW:.0f}–{COST_LAST_MW:.0f} €/MWh)")]
    if legend:
        b.legend(handles=handles, frameon=False, fontsize=8, loc=legend, ncol=3)
    return plt.cm.ScalarMappable(norm=NORM, cmap=cmap), handles


if __name__ == "__main__":                       # rebuild the whole cache (about 5 minutes)
    for run in [main_run("lear1"), main_run("perfect")] + [grid_run(E, N, m) for E in ES for N in NS for m in ("perfect", "lear1")]:
        print(run, "max |offered - stored| = %.1e MW" % offers(run)["check"], flush=True)
