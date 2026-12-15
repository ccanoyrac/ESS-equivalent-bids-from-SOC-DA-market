"""Figures of the system and the data: data_series (Fig 1), reference_vs_dk1_day (2a), dk1_period_supply (2c),
thermal_supply (Fig 2), lear_split (3f)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import save
from m2.system import load_daily_profiles, build_fleet, THERMAL_CAPACITY_MW, COST_FIRST_MW, COST_LAST_MW

DAYS, _ = load_daily_profiles()
CMAP, NORM = plt.cm.YlOrBr, mc.Normalize(30, 70)          # thermal cost colours, used in every system panel
C_REN = "#8fc79a"


def data_series():
    """Fig 1: hourly demand and renewables, and how the days are split into warm-up and evaluation."""
    dates = pd.to_datetime([d for d, _, _ in DAYS])
    D = np.array([x for _, x, _ in DAYS])
    R = np.array([r for _, _, r in DAYS])
    idx = pd.date_range(dates[0], periods=24 * len(dates), freq="h")
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw=dict(hspace=0.5))

    # (top) hourly series and the thermal capacity
    ax[0].plot(idx, D.ravel(), color="#333", lw=0.5, label="demand (scaled)")
    ax[0].plot(idx, R.ravel(), color="#2a6fdb", lw=0.5, alpha=0.8, label="wind + solar (scaled)")
    ax[0].axhline(THERMAL_CAPACITY_MW, color="#c0392b", ls="--", lw=1.2, label=f"thermal capacity K = {THERMAL_CAPACITY_MW:.0f} MW")
    ax[0].set(ylabel="MW", title="Hourly input data: DK1, 1 Oct 2024 – 30 Apr 2025, scaled to the size of the reference example [1] (mean demand 200 MW)")
    ax[0].legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    for a in ax:
        a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # (bottom) daily means, with bands for the warm-up and evaluation days of the main runs and of the grid
    ax[1].plot(dates, D.mean(1), color="#333", lw=1.5, label="demand, daily mean")
    ax[1].plot(dates, R.mean(1), color="#2a6fdb", lw=1.5, label="wind + solar, daily mean")
    spans = [(dates[0], dates[112], "#f2d7a6", "S1–S3: warm-up\n(112 days)"), (dates[112], dates[-1] + pd.Timedelta(days=1), "#cfe3c4", "S1–S3: evaluation (100 days)")]
    for a0, a1, c, lab in spans:
        ax[1].axvspan(a0, a1, ymin=0.88, ymax=0.98, color=c)
        ax[1].text(a0 + (a1 - a0) / 2, 0.93, lab, transform=ax[1].get_xaxis_transform(), ha="center", va="center", fontsize=8)
    spans2 = [(dates[106], dates[162], "#f2d7a6", "grid: warm-up (56 d)"), (dates[162], dates[-1] + pd.Timedelta(days=1), "#cfe3c4", "grid: eval. (50 d)")]
    for a0, a1, c, lab in spans2:
        ax[1].axvspan(a0, a1, ymin=0.74, ymax=0.84, color=c)
        ax[1].text(a0 + (a1 - a0) / 2, 0.79, lab, transform=ax[1].get_xaxis_transform(), ha="center", va="center", fontsize=8)
    ax[1].set(ylabel="MW", ylim=(0, 420), title="Daily means and how the days are used")
    ax[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    save(fig, "data_series.png", dpi=170, bbox_inches="tight")


def lear_split():
    """Fig 3f: the rolling training window of each LEAR type."""
    fig, ax = plt.subplots(figsize=(12, 2.6))
    for W, y in [(56, 2), (84, 1), (112, 0)]:
        ax.barh(y, W, left=-W, color="#9ab8ee", edgecolor="w")
        ax.text(-W / 2, y, f"training window: last {W} simulated days\n(5-fold cross-validation inside it chooses the LASSO penalty)", ha="center", va="center", fontsize=8)
        ax.barh(y, 1, left=0, color="#d9534f")
    ax.text(1.5, 2.6, "day d: forecast (test) → bids → market → observed prices join the history", fontsize=8, color="#d9534f")

    ax.set(yticks=[0, 1, 2], yticklabels=["type C (112 d)", "type B (84 d)", "type A (56 d)"], xlabel="days relative to the forecast day d", xlim=(-120, 50), ylim=(-0.6, 3.0))
    ax.set_title("Rolling scheme of each LEAR model, refitted every day (no information from day d or later is used)", fontsize=10)
    fig.tight_layout()
    save(fig, "lear_split.png", dpi=170, bbox_inches="tight")


def reference_vs_dk1_day():
    """Fig 2a: Baldick's reference day next to one scaled DK1 day (28 Nov 2024)."""
    day = [d for d in DAYS if str(d[0].date()) == "2024-11-28"][0]
    Dd, Rd = day[1], day[2]
    ref_D = np.repeat([100, 200, 300, 300, 200, 100], 4).astype(float)
    ref_R = np.repeat([200, 100, 500, 500, 25, 0], 4).astype(float)
    t = np.arange(24)
    YMAX = 560
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)

    def panel(a, D, R, caps, costs, title):
        # renewables, then the thermal blocks stacked on top (colour = cost), then any shortfall hatched
        a.bar(t, np.minimum(R, YMAX), width=1, align="edge", color=C_REN, label="renewables")
        for h in range(24):
            base = R[h]
            for c, q in zip(caps, costs):
                if base >= YMAX:
                    break
                a.bar(h, min(c, YMAX - base), bottom=base, width=1, align="edge", color=CMAP(NORM(q)), linewidth=0)
                base += c
            if D[h] > R[h] + sum(caps):
                a.bar(h, D[h] - R[h] - sum(caps), bottom=R[h] + sum(caps), width=1, align="edge", facecolor="none", edgecolor="#c0392b", hatch="///", linewidth=0)
        a.step(np.r_[t, 24], np.r_[D, D[-1]], where="post", color="k", lw=2, label="demand")
        a.set(xlim=(0, 24), ylim=(0, YMAX), xlabel="hour", title=title, xticks=range(0, 25, 4))

    cont_c = np.linspace(35, 65, 101)
    cont_c = (cont_c[:-1] + cont_c[1:]) / 2
    panel(ax[0], ref_D, ref_R, [100.0], [50.0], "Reference example [1] (6 blocks of 4 h)\nthermal 100 MW at 50 €/MWh")
    panel(ax[1], Dd, Rd, [THERMAL_CAPACITY_MW / 100] * 100, cont_c, f"Scaled DK1, 28 Nov 2024\nthermal {THERMAL_CAPACITY_MW:.0f} MW at 35–65 €/MWh")

    ax[0].set_ylabel("MW")
    ax[0].legend(handles=[Line2D([], [], color="k", lw=2, label="demand"), Patch(color=C_REN, label="renewables"), Patch(color=CMAP(NORM(50)), label="thermal capacity"),
                          Patch(facecolor="none", edgecolor="#c0392b", hatch="///", label="shortfall (storage must cover)")],
                 loc="upper center", bbox_to_anchor=(1.05, -0.17), ncol=4, fontsize=9.5, frameon=False)
    fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=ax, pad=0.01, label="marginal cost of thermal (€/MWh)")
    save(fig, "reference_vs_dk1_day.png", dpi=160, bbox_inches="tight")


def dk1_period_supply():
    """Fig 2c: demand, renewables and thermal capacity over the whole period, and a zoom on one week."""
    K = THERMAL_CAPACITY_MW
    D = np.concatenate([d[1] for d in DAYS])
    R = np.concatenate([d[2] for d in DAYS])
    idx = pd.date_range(pd.Timestamp(DAYS[0][0]), periods=len(D), freq="h")
    NS = 30                                           # colour bands of the thermal capacity
    edges = np.linspace(35, 65, NS + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    YMAX = 480
    fig, ax = plt.subplots(2, 1, figsize=(13, 7.4), gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.42))

    def panel(a, sl, step):
        t = idx[sl]
        d = D[sl]
        r = R[sl]
        kw = dict(step="post") if step else {}

        # renewables, the thermal capacity on top in cost bands, the shortfall hatched, and demand
        a.fill_between(t, 0, np.minimum(r, YMAX), color=C_REN, lw=0, **kw)
        for j in range(NS):
            a.fill_between(t, np.minimum(r + K * j / NS, YMAX), np.minimum(r + K * (j + 1) / NS, YMAX), color=CMAP(NORM(mids[j])), lw=0, **kw)
        gap = d > r + K
        if gap.any():
            a.fill_between(t, r + K, d, where=gap, facecolor="none", edgecolor="#c0392b", hatch="////", lw=0, **kw)
        if step:
            a.step(t, d, where="post", color="k", lw=1.4)
        else:
            a.plot(t, d, color="k", lw=0.55)

        a.set_ylim(0, YMAX)
        a.set_ylabel("MW")
        a.margins(x=0)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    # (top) the whole period, with the week of the zoom shaded
    panel(ax[0], slice(None), False)
    ax[0].xaxis.set_major_locator(mdates.MonthLocator())
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax[0].set_title(f"Scaled DK1, 1 Oct 2024 – 30 Apr 2025 (212 days, hourly): thermal {K:.0f} MW at 35–65 €/MWh", loc="left")
    w0 = np.searchsorted(idx, pd.Timestamp("2024-11-25"))
    wk = slice(w0, w0 + 7 * 24)
    ax[0].axvspan(idx[wk.start], idx[wk.stop - 1], color="k", alpha=0.08, lw=0)
    ax[0].text(idx[wk.start + 84], YMAX * 0.95, "zoom", ha="center", fontsize=9, color="#444")

    # (bottom) the zoom
    panel(ax[1], wk, True)
    ax[1].xaxis.set_major_locator(mdates.DayLocator())
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax[1].set_title("Zoom: 25 Nov – 1 Dec 2024 (includes 28 Nov, the day of Figure 2a)", loc="left")
    ax[1].legend(handles=[Line2D([], [], color="k", lw=2, label="demand"), Patch(color=C_REN, label="renewables (wind + solar)"), Patch(color=CMAP(NORM(50)), label="thermal capacity"),
                          Patch(facecolor="none", edgecolor="#c0392b", hatch="///", label=f"shortfall ({int((D > R + K).sum())} h)")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=9.5, frameon=False)

    fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=ax, pad=0.01, fraction=0.025, label="marginal cost of thermal (€/MWh)")
    save(fig, "dk1_period_supply.png", dpi=170, bbox_inches="tight")


def thermal_supply():
    """Fig 2: the thermal supply curve (a) and the net-load duration curve (b)."""
    cap, cost, _ = build_fleet(THERMAL_CAPACITY_MW, n_batteries=1)
    x0 = np.r_[0, np.cumsum(cap)[:-1]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.22))

    # (a) supply curve: the blocks, the linear curve they follow, and the mean cost
    a.bar(x0, cost, width=cap, align="edge", color=CMAP(NORM(cost)), lw=0)
    a.step(np.r_[x0, cap.sum()], np.r_[cost, cost[-1]], where="post", color="k", lw=1.2, label=f"{len(cap)} blocks of {cap[0]:.1f} MW")
    a.plot([0, cap.sum()], [COST_FIRST_MW, COST_LAST_MW], "--", color="#555", lw=1, label=f"linear curve {COST_FIRST_MW:.0f} to {COST_LAST_MW:.0f} EUR/MWh")
    a.axhline(np.dot(cap, cost) / cap.sum(), color="#2a6fdb", lw=1, ls=":", label=f"capacity-weighted mean {np.dot(cap, cost) / cap.sum():.0f} EUR/MWh")
    a.set_xlim(0, 230)
    a.set_ylim(0, 80)
    a.axvline(cap.sum(), color="#c0392b", lw=1)
    a.text(cap.sum() + 2, 8, f"K = {cap.sum():.0f} MW", color="#c0392b", rotation=90, va="bottom", fontsize=9)
    a.set_title("(a) Thermal supply curve", fontsize=10.5)
    a.set_xlabel("cumulative thermal capacity (MW)")
    a.set_ylabel("marginal cost (EUR/MWh)")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
    a.legend(frameon=False, loc="upper left", fontsize=8.5)

    # (b) net load of all hours, sorted: above K storage must cover, below 0 renewables exceed demand
    K = THERMAL_CAPACITY_MW
    net = np.concatenate([d - r for _, d, r in DAYS])
    ns = net[np.argsort(-net)]
    n = len(ns)
    x = np.arange(1, n + 1)
    short = ns > K
    b.fill_between(x, 0, np.clip(ns, 0, K), color=CMAP(NORM(50)), alpha=0.35, lw=0, label="covered by thermal")
    b.fill_between(x, K, ns, where=short, color="#c0392b", alpha=0.8, lw=0, label=f"short of thermal: {int(short.sum())} h, storage must cover")
    b.fill_between(x, np.minimum(ns, 0), 0, color=C_REN, alpha=0.6, lw=0, label=f"renewables above demand: {(ns < 0).sum()} h ({100 * (ns < 0).mean():.0f} %)")
    b.plot(x, ns, color="k", lw=1.2)
    b.axhline(K, color="#c0392b", lw=1)
    b.text(n * 0.3, K + 7, f"K = {K:.0f} MW", color="#c0392b", fontsize=9)
    b.set_xlim(0, n)
    b.set_xlabel("hours, sorted by net load (1 Oct 2024 - 30 Apr 2025)")
    b.set_ylabel("net load = demand - renewables (MW)")
    b.set_title("(b) Net-load duration curve", fontsize=10.5)
    b.spines[["top", "right"]].set_visible(False)
    b.grid(axis="y", color="#e5e5e5", lw=0.6)
    b.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.84), fontsize=8.5)

    # inset: the top hours, where the net load exceeds K
    ins = b.inset_axes([0.12, 0.08, 0.3, 0.42])
    m = 120
    ins.plot(x[:m], ns[:m], "k", lw=1.2)
    ins.axhline(K, color="#c0392b", lw=1)
    ins.fill_between(x[:m], 0, np.clip(ns[:m], 0, K), color=CMAP(NORM(50)), alpha=0.35, lw=0)
    ins.fill_between(x[:m], K, ns[:m], where=short[:m], color="#c0392b", alpha=0.8, lw=0)
    ins.set_xlim(0, m)
    ins.set_ylim(195, ns.max() + 3)
    ins.tick_params(labelsize=7)
    ins.set_title(f"top {m} hours", fontsize=8)

    save(fig, "thermal_supply.png", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    style = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        data_series()
        lear_split()
    with plt.rc_context():
        reference_vs_dk1_day()
        thermal_supply()
    with plt.rc_context({"font.size": 10.5}):
        dk1_period_supply()
    plt.close("all")
