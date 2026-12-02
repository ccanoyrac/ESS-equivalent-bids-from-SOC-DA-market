"""Figures 11a-11e: offers on 5 March 2025 for every battery split of one storage level: ISO / perfect prices / LEAR.
usage: python fig_offers.py [E ...]   (default: all five storage levels) -> battery_offers_E{E}.png"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import offers as PL
from common import save, world_a, world_b, grid_run, exists, DAY, ES, NS

D0 = 106                                    # first day of the grid runs (15 Jan 2025)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def stacked(a, X, N):
    """X: (N, 24) net offers (discharge +, charge -), one colour per battery, stacked from zero."""
    cols = plt.cm.viridis(np.linspace(0, 1, max(N, 2)))[:N]
    up, dn = np.zeros(24), np.zeros(24)
    for e in range(N):
        v = X[e]
        p = np.clip(v, 0, None)
        n = np.clip(v, None, 0)
        a.bar(range(24), p, 0.8, bottom=up, color=cols[e], linewidth=0)
        a.bar(range(24), n, 0.8, bottom=dn, color=cols[e], linewidth=0)
        up += p
        dn += n


def figure(E):
    """One storage level E: a column per number of batteries; rows: system, ISO, perfect-price owners, LEAR owners."""
    P = E / 2                                       # total power (2-hour batteries)

    # layout: system panels on top (sax), then for each of the 3 rows a schedule panel (ax) over a price panel (pax)
    fig = plt.figure(figsize=(21, 19))
    outer = fig.add_gridspec(4, 1, height_ratios=[1.35, 4.25, 4.25, 4.25], hspace=0.3, bottom=0.07, top=0.91)
    ax = np.empty((3, 5), dtype=object)
    pax = np.empty((3, 5), dtype=object)
    gsS = outer[0].subgridspec(1, 5, wspace=0.18)
    sax = [fig.add_subplot(gsS[0, j]) for j in range(5)]
    for i in range(3):
        gs = outer[i + 1].subgridspec(2, 5, height_ratios=[3, 1.25], hspace=0.06, wspace=0.18)
        for j in range(5):
            ax[i, j] = fig.add_subplot(gs[0, j], sharex=ax[0, 0] if (i or j) else None, sharey=ax[0, 0] if (i or j) else None)
            pax[i, j] = fig.add_subplot(gs[1, j], sharex=ax[0, 0], sharey=pax[0, 0] if (i or j) else None)

    # one price axis for every panel: the highest price, forecast or lambda* of the day (at most 150)
    ymax = 0.0
    for N in NS:
        ymax = max(ymax, world_a(grid_run(E, N, "lear1"))["bench"][DAY]["lam"].max())
        for m in ["perfect", "lear1"]:
            o = PL.offers(grid_run(E, N, m))
            ymax = max(ymax, o["lam"].max(), o["F"].mean(0).max())
    ymax = min(1.08 * ymax, 150)

    twins = []
    for j, N in enumerate(NS):
        # ISO row: schedules of world A, lambda* and the system of the day
        b = world_a(grid_run(E, N, "lear1"))["bench"][DAY]
        net = (b["g"] - b["p"])
        a = ax[0, j]
        stacked(a, net, N)
        a.plot(range(24), net.sum(0), "k.-", lw=1.3, ms=4)
        PL.iso(pax[0, j], b["lam"], ymax)
        sm, sys_handles = PL.system(sax[j], DAY, legend=False)
        sax[j].set_title(f"{N} batter{'y' if N == 1 else 'ies'} of {E/N:.3g} MWh", fontsize=10.5)
        if j:
            sax[j].tick_params(labelleft=False)
        else:
            sax[j].set_ylabel("MW\n(system)", fontsize=9)
        a.set_title(f"ISO: dis {b['g'].sum():.0f} / ch {b['p'].sum():.0f} MWh", fontsize=9.5)

        # owner rows: offers, what cleared, and the prices of the day
        for i, mode in enumerate(["perfect", "lear1"]):
            kk = DAY - D0
            if not exists(f"dk1_{mode}{grid_run(E, N, mode)}.pkl"):
                ax[i + 1, j].text(12, 0, "not run yet", ha="center", color="#888")
                continue
            H = world_b(mode, grid_run(E, N, mode))["H"]
            G0, P0, GC, PC = (np.asarray(H[x][kk]) for x in ["G0", "P0", "GC", "PC"])
            a = ax[i + 1, j]
            stacked(a, G0 - P0, N)
            a.plot(range(24), (GC - PC).sum(0), "k.-", lw=1.3, ms=4, label="net cleared")
            PL.owners(pax[i + 1, j], PL.offers(grid_run(E, N, mode)), ymax)
            twins.append(pax[i + 1, j])
            a.set_title(f"offered: dis {G0.sum():.0f} / ch {P0.sum():.0f}\ncleared: dis {GC.sum():.0f} / ch {PC.sum():.0f} · loss {100*H['dSW'][kk]/H['V'][kk]:.0f} % of V", fontsize=9.5)

    # axes: only the outer panels keep their tick labels
    for a in ax.flat:
        a.axhline(0, color="k", lw=0.7)
        a.set_ylim(-1.1 * P, 1.1 * P)
        a.set_xticks(range(0, 24, 4))
        a.tick_params(labelbottom=False)
    for a in pax.flat:
        a.tick_params(labelbottom=False)
        if a not in pax[:, 0]:
            a.tick_params(labelleft=False)
    for a in ax[:, 1:].flat:
        a.tick_params(labelleft=False)
    for a in pax[-1]:
        a.set_xlabel("hour")
        a.tick_params(labelbottom=True)
    for a in pax[:, 0]:
        a.set_ylabel("€/MWh", fontsize=9)
    for i, l in enumerate(["ISO (SOC design)", "owners, perfect prices (λ*)", "owners, LEAR forecast"]):
        ax[i, 0].set_ylabel(f"{l}\nMW, discharge ↑ charge ↓")

    # one legend for the whole figure: schedules, prices and system
    hs, ls = ax[2, 4].get_legend_handles_labels()
    for tw in (twins[-1],):
        h2, l2 = tw.get_legend_handles_labels()
        hs += h2
        ls += l2
    hs.append(Line2D([], [], color=PL.C_STAR, lw=2))
    ls.append("optimal price λ* (ISO row)")
    hs += sys_handles
    ls += [x.get_label() for x in sys_handles]
    fig.colorbar(sm, ax=sax[-1], pad=0.01, fraction=0.04, label="thermal cost (€/MWh)")
    fig.legend(hs, ls, loc="lower center", ncol=6, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(f"2025-03-05: storage {E:.0f} MWh ({100*E/4800:.0f} % of daily generation), power {P:.0f} MW in total. "
                 "Top: demand, renewables and thermal capacity by cost. Bars: offers, one colour per battery, stacked; black dots: net cleared.\n"
                 "Under each row: prices of that day (ISO: optimal price λ*; owners: forecast, median offer prices and the price that cleared)", fontsize=12, y=0.95)
    return fig


if __name__ == "__main__":
    for E in [int(x) for x in sys.argv[1:]] or ES:
        f = figure(E)
        save(f, f"battery_offers_E{E}.png", dpi=140, bbox_inches="tight")
        plt.close(f)
