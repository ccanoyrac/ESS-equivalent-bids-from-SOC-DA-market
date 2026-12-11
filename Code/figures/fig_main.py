"""Figures of the main runs: loss over time (Fig 4), energy carried into each day (4b), end values w' (4c)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from common import save, world_a, world_b, main_run, grid_run, exists, ES, NS


def loss_main():
    """Fig 4: welfare loss of the four owner types over the main run (7-day rolling and cumulative)."""
    B = world_a(main_run("lear1"))
    bench = B["bench"]
    dates = pd.to_datetime(B["info"]["dates"])
    RUNS = [("perfect", "Perfect prices (λ*)", "#555555"), ("persistence", "S1 · persistence (yesterday)", "#e8a33d"),
            ("lear1", "S2 · one LEAR (84 d)", "#2a6fdb"), ("lear3", "S3 · three LEAR types", "#2e8b57")]
    EV = 112                                          # first evaluation day

    # world B of every owner type that has run past the warm-up; lambda*, shedding and discharge of world A
    R = {}
    for m, lab, c in RUNS:
        if exists(f"dk1_{m}{main_run(m)}.pkl"):
            x = world_b(m, main_run(m))
            if x["ndone"] > EV + 5:
                R[m] = x
    lamS = np.array([b["lam"] for b in bench])
    shS = np.array([b["shed"].sum() for b in bench])
    gS = np.array([b["g"].sum(0) for b in bench])

    # ---- summary table
    rows = []
    for m, lab, c in RUNS:
        if m not in R:
            continue
        H = R[m]["H"]
        n = R[m]["ndone"]
        ev = slice(EV, n)
        dsw = np.array(H["dSW"])
        V = np.array(H["V"])
        lam = np.array(H["lam"])
        G0 = np.array(H["G0"]).sum(1)
        GC = np.array(H["GC"]).sum(1)
        fcm = []                                      # daily MAE of the forecasts against world B's prices
        for d in range(EV, n):
            fc = H["fc"][d]
            fcm.append(np.mean([np.abs(v - lam[d]).mean() for v in fc.values()]))

        rows.append(dict(m=m, lab=lab, n=n,
                         loss_ev=100 * dsw[ev].sum() / V[ev].sum(), loss_all=100 * dsw.sum() / V[:n].sum(),
                         med_ev=100 * np.median(dsw[ev] / np.maximum(V[ev], 1)),
                         gap=np.abs(lam[ev] - lamS[ev]).mean(), mae=np.mean(fcm),
                         shed=np.mean(np.array(H["shed"])[ev]), shed_opt=shS[ev].mean(), und=np.mean(np.array(H["und"])[ev]),
                         disp_ratio=GC[ev].sum() / gS[ev].sum(), plan_over=np.maximum(G0[ev] - gS[ev], 0).sum() / gS[ev].sum()))
    print(pd.DataFrame(rows).round(2).to_string())

    # ---- F1: cumulative loss and 7-day loss
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.6), gridspec_kw=dict(hspace=0.6))
    for m, lab, c in RUNS:
        if m not in R:
            continue
        H = R[m]["H"]
        n = R[m]["ndone"]
        dsw = np.array(H["dSW"])
        V = np.array(H["V"])
        r7 = pd.Series(dsw, index=dates[:n]).rolling(7).sum() / pd.Series(V, index=dates[:n]).rolling(7).sum() * 100
        ax[0].plot(r7, color=c, lw=1.8, label=lab)
        cum = np.cumsum(dsw[EV:]) / np.maximum(np.cumsum(V[EV:n]), 1e3) * 100
        ax[1].plot(dates[EV:n], cum, color=c, lw=2, label=f"{lab}: {cum[-1]:.1f} %")

    ax[0].axvline(dates[EV], color="k", ls=":", lw=1)
    ax[0].text(dates[EV], 0.02, "  evaluation starts", fontsize=9, transform=ax[0].get_xaxis_transform())
    ax[0].set(title="Welfare loss vs the SOC design, 7-day rolling (% of the value of storage V)", ylabel="% of V", ylim=(0, 300))
    ax[0].legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax[1].set(title="Cumulative loss over the evaluation period (21 Jan – 30 Apr 2025)", ylabel="% of V", ylim=(0, 130))
    ax[1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax[1].xaxis.set_major_locator(mdates.MonthLocator())
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig, "dk1_loss_chain_cont.png", dpi=160, bbox_inches="tight")


def grid_table():
    """Per grid configuration (last 50 days): loss (% of V), loss in EUR/day, profit, start-of-day energy and discharge
    offered / cleared per day, for the lear1 and perfect owners; ISO start-of-day energy and V."""
    rows = []
    for E in ES:
        for N in NS:
            row = dict(E=E, N=N)
            for m in ["lear1", "perfect"]:
                if not (exists(f"dk1_bench{grid_run(E, N, m)}.pkl") and exists(f"dk1_{m}{grid_run(E, N, m)}.pkl")):
                    for c in ["", "_eur", "_prof", "_soc", "_dis_off", "_dis_clr"]:
                        row[m + c] = np.nan
                    continue
                B = world_a(grid_run(E, N, m))["bench"]
                H = world_b(m, grid_run(E, N, m))["H"]

                # last 50 days; world A is indexed from 1 Oct 2024, world B from the grid's first day (106)
                n = len(H["dSW"])
                k = range(n - 50, n)
                Bk = [B[106 + j] for j in k]
                dS = np.array([H["dSW"][j] for j in k])
                V = np.array([b["V"] for b in Bk])
                if m == "lear1":
                    row.update(iso_soc=np.mean([100 * b["s0"].sum() / E for b in Bk]), V=V.mean())
                row.update({m: 100 * dS.sum() / V.sum(), m + "_eur": dS.mean(), m + "_prof": np.mean([H["prof"][j].sum() for j in k]),
                            m + "_soc": np.mean([100 * H["s0"][j].sum() / E for j in k]),
                            m + "_dis_off": np.mean([H["G0"][j].sum() for j in k]), m + "_dis_clr": np.mean([H["GC"][j].sum() for j in k])})
            rows.append(row)
    return pd.DataFrame(rows)


def hoarding():
    """Fig 4b: energy carried into each day (main run and grid) and discharge offered vs cleared."""
    T = grid_table()
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.5, wspace=0.18)

    # (a) time series, main run
    A = world_a(main_run("lear1"))
    B = A["bench"]
    dates = pd.to_datetime(A["info"]["dates"])
    a = fig.add_subplot(gs[0, :])
    a.plot(dates, [100 * B[d]["s0"].sum() / 800 for d in range(212)], color="k", lw=1.6, label="ISO (SOC design)")
    for m, c, l in [("perfect", "#2a6fdb", "owners, perfect prices"), ("lear1", "#dc5450", "owners, LEAR (84 d)")]:
        H = world_b(m, main_run(m))["H"]
        a.plot(dates[:len(H["s0"])], [100 * x.sum() / 800 for x in H["s0"]], color=c, lw=1.4, label=l)
    a.axvline(dates[112], color="#999", ls=":", lw=1)
    a.text(dates[113], 96, "evaluation starts", fontsize=9, color="#666")
    a.set_ylabel("energy stored at the start\nof the day (% of 800 MWh)")
    a.set_ylim(0, 105)
    a.set_title("(a) Main run, days chained: the owners bidding with LEAR keep their batteries full; the ISO starts most days nearly empty", fontsize=10.5)
    a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)

    # (b) start SOC by config, N = 100
    Es = [48, 192, 384, 800, 1600]
    x = np.arange(len(Es))
    S = T[T.N == 100].set_index("E").loc[Es]
    b = fig.add_subplot(gs[1, 0])
    b.bar(x - 0.27, S.iso_soc, 0.27, color="k", label="ISO")
    b.bar(x, S.perfect_soc, 0.27, color="#2a6fdb", label="owners, perfect prices")
    b.bar(x + 0.27, S.lear1_soc, 0.27, color="#dc5450", label="owners, LEAR")
    b.set_xticks(x)
    b.set_xticklabels([f"{100*E/4800:.0f} %\n({E} MWh)" for E in Es])
    b.set_ylabel("mean start-of-day energy\n(% of capacity)")
    b.set_title("(b) Grid, 100 batteries: energy carried into each day", fontsize=10.5)
    b.legend(frameon=False, fontsize=9)

    # (c) discharge offered vs cleared vs ISO
    B2 = {E: world_a(grid_run(E, 100, "lear1"))["bench"] for E in Es}
    iso_dis = [np.mean([B2[E][162 + k]["g"].sum() for k in range(50)]) for E in Es]
    c = fig.add_subplot(gs[1, 1])
    c.bar(x - 0.3, np.array(iso_dis) / np.array(Es) * 100, 0.2, color="k", label="ISO: discharged")
    c.bar(x - 0.1, S.perfect_dis_clr / S.index * 100, 0.2, color="#2a6fdb", label="perfect: cleared")
    c.bar(x + 0.1, S.lear1_dis_off / S.index * 100, 0.2, color="#f2b5b3", label="LEAR: offered")
    c.bar(x + 0.3, S.lear1_dis_clr / S.index * 100, 0.2, color="#dc5450", label="LEAR: cleared")
    c.set_xticks(x)
    c.set_xticklabels([f"{100*E/4800:.0f} %\n({E} MWh)" for E in Es])
    c.set_ylabel("discharge per day\n(% of capacity)")
    c.set_title("(c) Discharge per day: LEAR owners offer a lot, but little clears", fontsize=10.5)
    c.set_ylim(0, 150)
    c.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")

    save(fig, "chain_hoarding.png", dpi=160, bbox_inches="tight")


def end_values():
    """Fig 4c: the end values w' the batteries send (main LEAR run) and the energy they keep."""
    CA, CB = "#2a6fdb", "#dc5450"
    A = [r for r in world_a(main_run("lear1"))["bench"] if r]
    H = world_b("lear1", main_run("lear1"))["H"]

    # w' sent every day (battery x day) and the energy stored at midnight, in both worlds
    wbar = A[-1]["w48"]                               # last day: w' = the accounting values w
    nd = len(H["w48"])
    wA = np.array([r["w48"] for r in A[:nd]])
    wB = np.array(H["w48"])
    sA = np.array([r["s"][:, -1].sum() for r in A])
    sB = np.array([x.sum() for x in H["sT"]])
    smax = 800.0
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1, 1.2]))

    # (left) mean w' per day
    a = ax[0]
    d = np.arange(nd)
    a.plot(d, wA.mean(1), color=CA, lw=1.6, label="world A (SOC design)")
    a.plot(d, wB.mean(1), color=CB, lw=1.6, label="world B (hourly)")
    a.axhline(wbar.mean(), color="k", ls="--", lw=1.2, label="accounting value $\\bar w$ (mean)")
    a.fill_between(d, np.percentile(wA, 10, 1), np.percentile(wA, 90, 1), color=CA, alpha=0.12, lw=0)
    a.set_xlabel("day")
    a.set_ylabel("$w'$ (€/MWh), mean over batteries")
    a.set_title("Daily end value $w'$ (band: 10–90 % of batteries in A)")
    a.legend(frameon=False, fontsize=9)

    # (middle) distribution of w' over the evaluation days
    a = ax[1]
    bins = np.linspace(0, 150, 61)
    a.hist(wA[112:].ravel(), bins, color=CA, alpha=0.55, density=True, label="A")
    a.hist(wB[112:].ravel(), bins, color=CB, alpha=0.55, density=True, label="B")
    a.axvline(wbar.mean(), color="k", ls="--", lw=1.2)
    a.set_xlabel("$w'$ (€/MWh)")
    a.set_yticks([])
    a.set_title("All battery-days (evaluation)")
    a.legend(frameon=False)

    # (right) energy kept at midnight
    a = ax[2]
    a.plot(np.arange(len(sA)), 100 * sA / smax, color=CA, lw=1.6, label="A")
    a.plot(np.arange(len(sB)), 100 * sB / smax, color=CB, lw=1.6, label="B")
    a.set_ylim(0, 118)
    a.set_xlabel("day")
    a.set_ylabel("energy stored at midnight (% of capacity)")
    a.set_title("Stored energy at midnight (all batteries)")
    a.legend(frameon=False, ncol=2, loc="upper left")

    fig.suptitle("Main run with LEAR (W = 84) owners: what the batteries send and how much they keep", y=1.02, fontsize=13)
    fig.tight_layout()
    save(fig, "w48_values.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    style = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        loss_main()
    with plt.rc_context(style):
        hoarding()
    with plt.rc_context({"font.size": 11, "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False}):
        end_values()
    plt.close("all")
