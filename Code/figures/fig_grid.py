"""Figures of the storage x granularity grid: Fig 7 (grid3d_storage_granularity_chain), Figs 8, 8b, 9b (grid_*_chain),
Figs 9, 10 (grid3d_profits_chain, grid_loss_split_chain), Fig 9c (profit_hist_N100_chain)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Patch
from common import save, world_a, world_b, grid_run, exists, OUT, ES, NS
from m2.system import all_cases


def grid3d():
    """Fig 7: loss over storage share x number of batteries (LEAR, grey: lost with perfect prices). Table: grid3d_chain.csv."""
    EV = 56                                           # first evaluation day of the grid runs (counted from day 106)
    DAYE = 4800.0                                     # mean daily demand energy = generation (MWh/day)
    TOTS = ES

    # one row per configuration: loss with LEAR owners (last 50 days) and, if run, with perfect-price owners
    rows = []
    for E in TOTS:
        for N in NS:
            if not exists(f"dk1_lear1{grid_run(E, N, 'lear1')}.pkl"):
                continue
            R = world_b("lear1", grid_run(E, N, "lear1"))
            if R["ndone"] < 106:
                continue
            H = R["H"]
            dsw = np.array(H["dSW"])[EV:]
            V = np.array(H["V"])[EV:]
            lam = np.array(H["lam"])
            fc = np.array([H["fc"][d][56] for d in range(EV, 106)])
            pp = pe = np.nan
            if exists(f"dk1_perfect{grid_run(E, N, 'perfect')}.pkl"):
                Pp = world_b("perfect", grid_run(E, N, "perfect"))
                if len(Pp["H"]["dSW"]) >= 50:
                    dp = np.array(Pp["H"]["dSW"])[-50:]
                    pp = 100 * dp.sum() / np.array(Pp["H"]["V"])[-50:].sum()
                    pe = dp.mean()
            rows.append(dict(E=E, share=100 * E / DAYE, N=N, gain_pct=100 * dsw.sum() / V.sum(), gain_eur_day=dsw.mean(), perf_pct=pp, perf_eur_day=pe,
                             V_eur_day=V.mean(), mae=np.abs(fc - lam[EV:]).mean(), und=np.mean(H["und"][EV:])))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "grid3d_chain.csv"), index=False)
    print(T.round(1).to_string())

    # two 3-D bar charts, relative and absolute loss; the grey part of each bar is lost even with perfect prices
    if len(T):
        fig = plt.figure(figsize=(15, 6.5))
        for k, (col, pcol, zl, tt) in enumerate([("gain_pct", "perf_pct", "welfare loss\n(% of the value of storage)", "(a) Relative"),
                                            ("gain_eur_day", "perf_eur_day", "welfare loss (€/day)", "(b) Absolute")]):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            ax.computed_zorder = False
            AZ = np.radians(-130)
            xs = {E: i for i, E in enumerate(TOTS)}
            ys = {N: j for j, N in enumerate(NS)}
            z = T[col].values
            cm = plt.cm.viridis(z / max(z.max(), 1e-9))
            fl = np.minimum(np.nan_to_num(T[pcol].values), z)          # part lost even with perfect prices
            X0 = [xs[e] - 0.2 for e in T.E]
            Y0 = [ys[n] - 0.2 for n in T.N]
            near = [(X0[i] + 0.2) / (len(TOTS) - 1) * np.cos(AZ) + (Y0[i] + 0.2) / 4 * np.sin(AZ) for i in range(len(T))]
            ZO = {i: 2 + r for r, i in enumerate(np.argsort(near))}   # painter's order: far bars first
            for i in range(len(T)):
                only = z[i] - fl[i] <= 1e-9   # perfect prices lose as much as LEAR: whole bar is grey, edged in its loss colour
                ax.bar3d(X0[i], Y0[i], 0, 0.4, 0.4, fl[i], color="#e6e6e6", shade=False, edgecolor="#555555", linewidth=0.6, zorder=ZO[i])
                if only:   # colour only the top face, in its loss colour
                    ax.bar3d(X0[i], Y0[i], fl[i], 0.4, 0.4, 0.004 * z.max(), color=cm[i], shade=False, edgecolor="#555555", linewidth=0.6, zorder=ZO[i] + 0.5)
                if z[i] - fl[i] > 1e-9:
                    ax.bar3d(X0[i], Y0[i], fl[i], 0.4, 0.4, z[i] - fl[i], color=cm[i], shade=True, edgecolor="k", linewidth=0.4, zorder=ZO[i] + 0.5)
            ax.legend(handles=[Patch(facecolor="#e6e6e6", edgecolor="#555555", label="lost even with perfect prices"), Patch(color=plt.cm.viridis(0.6), label="extra loss from forecast errors (LEAR), colour = total loss")],
                      loc="upper left", fontsize=8, frameon=False)
            ax.set_xticks(range(len(TOTS)))
            ax.set_xticklabels([f"{100*E/DAYE:.0f} %\n({E} MWh)" for E in TOTS], fontsize=8)
            ax.set_yticks(range(len(NS)))
            ax.set_yticklabels([str(n) for n in NS], fontsize=8)
            ax.set_xlabel("storage / daily generation", labelpad=14)
            ax.set_ylabel("number of batteries", labelpad=8)
            ax.set_zlabel(zl, labelpad=8)
            ax.set_title(tt + " welfare loss of owners' hourly bids (LEAR)\nvs the ISO (SOC design)", fontsize=10)
            ax.view_init(elev=42, azim=-130)

        # footnote: the configurations where perfect prices lose about as much as LEAR
        eq = T[T.perf_pct >= T.gain_pct - 0.5]
        lst = ", ".join(f"{int(r.N)} at {r.E:.0f} MWh" for r in eq.itertuples())
        txt = ("Grey part: lost even with perfect prices. " + (f"Almost all grey ({lst}): perfect prices lose about as much as LEAR." if len(eq) else "")) + "  Days chained (each starts with the previous day's energy)."
        fig.text(0.5, 0.01, txt, ha="center", fontsize=9, color="#444444")
        fig.tight_layout()
        save(fig, "grid3d_storage_granularity_chain.png", dpi=160, bbox_inches="tight")


def _iso_parts(E, N, mode="lear1"):
    """Mean over the evaluation days of world A's welfare components and battery profit."""
    cases, _ = all_cases(n_batteries=N, total_mwh=E)
    ess = cases[0]["ess"]
    B = world_a(grid_run(E, N, mode))["bench"]   # each mode has its own world A
    rows = []
    for d in range(162, 212):
        b = B[d]
        p, g, s = b["p"], b["g"], b["s"]

        # wear, change in stored value, shedding; generation cost is what remains of SW
        deg = sum(S["wear_charge"] * p[e].sum() + S["wear_discharge"] * g[e].sum() for e, S in enumerate(ess))
        term = sum(S["w_account"] * (s[e][-1] - b["s0"][e]) for e, S in enumerate(ess))
        shed = 1000.0 * b["shed"].sum()
        gen = term - b["SW"] - shed - deg
        prof = float(np.sum(b["lam"] * (g - p).sum(0))) - deg + term
        rows.append(dict(SW=b["SW"], gen=gen, red=0.0, shed=shed, deg=deg, term=term, prof=prof, V=b["V"],
                         cons=float(np.dot(b["lam"], cases[d]["D"][0]))))
    return pd.DataFrame(rows).mean()


def grid_extra():
    """Figs 9 and 10: battery profits (ISO vs LEAR owners) and where the loss goes. Table: grid_extra_chain.csv."""
    Es, Ns = ES, NS

    # one row per configuration and owner type: world B minus world A, by welfare component (last 50 days)
    rows = []
    for E in Es:
        for N in Ns:
            for mode in ["lear1", "perfect"]:
                if not exists(f"dk1_{mode}{grid_run(E, N, mode)}.pkl"):
                    continue
                iso = _iso_parts(E, N, mode)
                H = world_b(mode, grid_run(E, N, mode))["H"]
                C = pd.DataFrame(H["comp"][-50:])
                o = C.mean()
                o["term"] = (C.term - C.term0).mean()
                o["SW"] = np.mean(H["SW"][-50:])
                o["prof"] = np.mean([x.sum() for x in H["prof"][-50:]])
                rows.append(dict(E=E, N=N, mode=mode, dSW=iso.SW - o.SW, V=iso.V,
                                 d_gen=o.gen - iso.gen, d_red=o.red, d_shed=o.shed - iso.shed, d_deg=o.deg - iso.deg, d_term=iso.term - o.term,
                                 prof_iso=iso.prof, prof=o.prof, d_prof=iso.prof - o.prof, d_cons=o.cons - iso.cons))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "grid_extra_chain.csv"), index=False)
    print(T.round(0).to_string())

    # ---------- 3-D profits
    L = T[T["mode"] == "lear1"].copy()
    fig = plt.figure(figsize=(15, 6.5))
    xs = {E: i for i, E in enumerate(Es)}
    ys = {N: j for j, N in enumerate(Ns)}
    zmax = max(L.prof.max(), L.prof_iso.max()) * 1.05
    for k, (col, tt) in enumerate([("prof_iso", "(a) Battery profit under the ISO (SOC design)"), ("prof", "(b) Battery profit when owners bid hourly (LEAR)")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.computed_zorder = False
        AZ = np.radians(-130)
        z = L[col].values
        cm = plt.cm.viridis(np.clip(z / zmax, 0, 1))
        near = [xs[e] / (len(Es) - 1) * np.cos(AZ) + ys[n] / 4 * np.sin(AZ) for e, n in zip(L.E, L.N)]
        ZO = {i: 2 + r for r, i in enumerate(np.argsort(near))}   # painter's order: far bars first
        for i, (e, n) in enumerate(zip(L.E, L.N)):
            ax.bar3d(xs[e] - 0.2, ys[n] - 0.2, 0, 0.4, 0.4, max(z[i], 0), color=cm[i], shade=True, edgecolor="k", linewidth=0.4, zorder=ZO[i])
        ax.set_zlim(0, zmax)
        ax.set_xticks(range(len(Es)))
        ax.set_xticklabels([f"{100*E/4800:.0f} %\n({E} MWh)" for E in Es], fontsize=8)
        ax.set_yticks(range(5))
        ax.set_yticklabels([str(n) for n in Ns], fontsize=8)
        ax.set_xlabel("storage / daily generation", labelpad=14)
        ax.set_ylabel("number of batteries", labelpad=8)
        ax.set_zlabel("profit of all batteries (€/day)", labelpad=8)
        ax.set_title(tt, fontsize=10)
        ax.view_init(elev=42, azim=-130)
    fig.text(0.5, 0.01, "Mean over the 50 evaluation days. Profit = energy sold − energy bought − wear − imbalance penalty + w·(energy at the end − energy at the start).", ha="center", fontsize=9, color="#444")
    fig.tight_layout()
    save(fig, "grid3d_profits_chain.png", dpi=160, bbox_inches="tight")

    # ---------- where the welfare loss goes (by cause, and by who)
    fig, ax = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw=dict(hspace=0.55))
    lab = [f"{N}\n{E}" for E in Es for N in Ns]
    x = np.arange(len(lab))
    Lk = L.set_index(["E", "N"]).loc[[(E, N) for E in Es for N in Ns]]
    parts = [("d_gen", "higher thermal cost", "#e8a33d"), ("d_red", "redispatch premium (ψ)", "#8e6bbf"), ("d_shed", "load shed (VOLL)", "#c0392b"),
             ("d_deg", "battery wear", "#999999"), ("d_term", "less energy stored at the end (w·Δs over the day)", "#2a6fdb")]

    # (a) stacked by cause: positive parts above zero, negative parts below
    pos = np.zeros(len(x))
    neg = np.zeros(len(x))
    for c, l, colr in parts:
        v = Lk[c].values
        up = np.clip(v, 0, None)
        dn = np.clip(v, None, 0)
        ax[0].bar(x, up, 0.7, bottom=pos, color=colr, label=l)
        ax[0].bar(x, dn, 0.7, bottom=neg, color=colr)
        pos += up
        neg += dn
    ax[0].plot(x, Lk.dSW.values, "k_", ms=18, mew=2, label="total welfare loss")
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].set_ylabel("€/day")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(lab, fontsize=8)
    ax[0].set_title("(a) By cause: what the owners' hourly bids (LEAR) do worse than the ISO, mean €/day over the 50 evaluation days", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")

    # (b) split by who bears it
    bat = Lk.d_prof.values
    rest = Lk.dSW.values - bat
    ax[1].bar(x - 0.18, bat, 0.36, color="#2e8b57", label="batteries: lost profit vs ISO")
    ax[1].bar(x + 0.18, rest, 0.36, color="#555555", label="rest of the system (generators + consumers + operator)")
    ax[1].axhline(0, color="k", lw=0.7)
    ax[1].set_ylabel("€/day")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(lab, fontsize=8)
    ax[1].set_title("(b) By who: welfare loss = batteries' lost profit + loss borne by the rest of the system", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")

    # separators between storage levels
    for a in ax:
        for i in range(1, len(Es)):
            a.axvline(5 * i - 0.5, color="#ccc", lw=0.8)
        a.text(0.01, -0.22, "x-axis: number of batteries / total storage (MWh)", transform=a.transAxes, fontsize=8, color="#555")
    save(fig, "grid_loss_split_chain.png", dpi=160, bbox_inches="tight")


def grid_2d():
    """Figs 8, 8b, 9b: 2-D views of the grid (from the two tables above)."""
    T = pd.read_csv(os.path.join(OUT, "grid3d_chain.csv"))
    X = pd.read_csv(os.path.join(OUT, "grid_extra_chain.csv"))
    Es = sorted(T.E.unique())
    Ns = sorted(T.N.unique())
    xl = [f"{100*E/4800:.0f} %\n({E} MWh)" for E in Es]

    def grid(df, col):
        """Column of a table as a (number of batteries x storage) matrix."""
        return df.pivot(index="N", columns="E", values=col).loc[Ns, Es].values

    def heat(ax, M, txt, title, cmap="viridis", norm=None, cbar=True):
        """Heatmap of M with the text txt in every cell (black or white, whichever reads better)."""
        im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap, norm=norm)
        for j in range(len(Ns)):
            for i in range(len(Es)):
                v = im.norm(M[j, i])
                r, g, b, _ = plt.get_cmap(cmap)(v)
                light = 0.299 * r + 0.587 * g + 0.114 * b > 0.55
                ax.text(i, j, txt[j][i], ha="center", va="center", fontsize=8.5, color="k" if light else "w")
        ax.set_xticks(range(len(Es)))
        ax.set_xticklabels(xl)
        ax.set_yticks(range(len(Ns)))
        ax.set_yticklabels(Ns)
        ax.set_xlabel("storage / daily generation")
        ax.set_ylabel("number of batteries")
        ax.set_title(title, fontsize=10.5)
        if cbar:
            plt.colorbar(im, ax=ax)

    # ---------- loss heatmap
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.6))
    for a, (c, p, f, t) in zip(ax, [("gain_pct", "perf_pct", "{:.0f} % ({:.0f} %)", "Welfare loss vs ISO, % of V: LEAR (perfect prices)"),
                                    ("gain_eur_day", "perf_eur_day", "{:.0f} ({:.0f})", "Welfare loss vs ISO, €/day: LEAR (perfect prices)")]):
        M, P = grid(T, c), grid(T, p)
        heat(a, M, [[f.format(M[j, i], P[j, i]).replace(" (nan %)", "").replace(" (nan)", "") for i in range(len(Es))] for j in range(len(Ns))], t if np.isfinite(P).any() else t.split(":")[0] + ": LEAR")
    fig.tight_layout()
    save(fig, "grid_heatmap_chain.png", dpi=160, bbox_inches="tight")

    # ---------- stacked bars, one panel per storage level
    fig, ax = plt.subplots(1, len(Es), figsize=(4.0 * len(Es), 4.6), sharey=True)
    ymax = max(T.gain_pct.max(), T.perf_pct.max()) * 1.12
    for a, E in zip(ax, Es):
        S = T[T.E == E].set_index("N").loc[Ns]
        x = np.arange(len(Ns))
        tot = S.gain_pct.values
        fl = np.minimum(S.perf_pct.values, tot)
        a.bar(x, fl, 0.65, color="#d9d9d9", edgecolor="#555", label="lost even with perfect prices")
        a.bar(x, tot - fl, 0.65, bottom=fl, color="#dc5450", label="extra loss from LEAR forecast errors")
        for i in range(len(Ns)):
            a.text(x[i], tot[i] + 0.8, f"{tot[i]:.0f}", ha="center", fontsize=9)
            if S.perf_pct.values[i] > tot[i] + 0.5:
                pv = S.perf_pct.values[i]
                a.plot([x[i] - 0.32, x[i] + 0.32], [pv, pv], "--", color="#555", lw=1.2)
                a.text(x[i] - 0.32, pv + 0.8, f"perfect {pv:.0f}", fontsize=7.5, color="#555")
        a.set_xticks(x)
        a.set_xticklabels(Ns)
        a.set_xlabel("number of batteries")
        a.set_ylim(0, ymax)
        a.set_title(f"storage {100*E/4800:.0f} % ({E} MWh)", fontsize=10.5)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("welfare loss vs ISO (% of V)")
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.text(0.5, -0.03, "Dashed line: loss with perfect prices where it is larger than with LEAR. Evaluation 11 Mar – 30 Apr 2025.",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    save(fig, "grid_stacked_bars_chain.png", dpi=160, bbox_inches="tight")

    # ---------- profit heatmaps
    L = X[X["mode"] == "lear1"]
    Pi, Po = grid(L, "prof_iso"), grid(L, "prof")
    vmax = max(Pi.max(), Po.max())
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    fmt = lambda M, s="": [[(f"{M[j, i]:+.0f}" if s else f"{M[j, i]:.0f}") for i in range(len(Es))] for j in range(len(Ns))]
    heat(ax[0], Pi, fmt(Pi), "Battery profit under the ISO (€/day)", norm=mc.Normalize(0, vmax))
    heat(ax[1], Po, fmt(Po), "Battery profit, owners bid hourly with LEAR (€/day)", norm=mc.Normalize(0, vmax))
    Dd = Po - Pi
    m = np.abs(Dd).max()
    heat(ax[2], Dd, fmt(Dd, "+"), "Owners minus ISO (€/day)", cmap="RdBu", norm=mc.Normalize(-m, m))
    fig.tight_layout()
    save(fig, "grid_profit_heatmap_chain.png", dpi=160, bbox_inches="tight")
    print("ok")


def _iso_prof(E, N):
    """Mean daily profit of each battery in world A (lear1 grid run), evaluation days."""
    ess = all_cases(n_batteries=N, total_mwh=E)[0][0]["ess"]
    B = world_a(grid_run(E, N, "lear1"))["bench"]
    P = []
    for d in range(162, 212):
        b = B[d]
        lam, p, g, s = b["lam"], b["p"], b["g"], b["s"]
        P.append([lam @ (g[e] - p[e]) - S["wear_charge"] * p[e].sum() - S["wear_discharge"] * g[e].sum() + S["w_account"] * (s[e][-1] - b["s0"][e]) for e, S in enumerate(ess)])
    return np.mean(P, 0)


def profit_hist(N=100):
    """Fig 9c: distribution of the profit of each battery, ISO vs owners."""
    Es = ES

    # mean daily profit of each battery: ISO, LEAR owners, perfect-price owners (last 50 days)
    res = {}
    for E in Es:
        L = np.array(world_b("lear1", grid_run(E, N, "lear1"))["H"]["prof"])[56:106].mean(0)
        res[E] = dict(iso=_iso_prof(E, N), lear=L)
        if exists(f"dk1_perfect{grid_run(E, N, 'perfect')}.pkl"):
            res[E]["perfect"] = np.array(world_b("perfect", grid_run(E, N, "perfect"))["H"]["prof"])[-50:].mean(0)
        print(E, {k: (round(v.sum()), round(v.min(), 1), round(v.max(), 1)) for k, v in res[E].items()})

    fig, AX = plt.subplots(2, 3, figsize=(16, 9))
    ax = AX.flat
    sty = [("iso", "ISO (SOC design)", "#222222", "stepfilled", 0.18), ("perfect", "owners, perfect prices", "#2a6fdb", "step", 1),
           ("lear", "owners, LEAR", "#dc5450", "step", 1)]

    # one panel per storage level, the same bins for the three histograms
    for a, E in zip(list(ax), Es):
        allv = np.concatenate(list(res[E].values()))
        lo, hi = allv.min(), allv.max()
        pad = 0.05 * (hi - lo + 1e-9)
        bins = np.linspace(lo - pad, hi + pad, 21)
        for k, lab, c, ht, al in sty:
            if k not in res[E]:
                continue
            v = res[E][k]
            a.hist(v, bins=bins, histtype=ht, color=c, alpha=al if ht == "stepfilled" else 1, lw=1.8 if ht == "step" else 0,
                   edgecolor=c if ht == "step" else None, label=lab)
            a.text(0.98, 0.95 - 0.07 * [x[0] for x in sty].index(k), f"mean {v.mean():.1f}", transform=a.transAxes, ha="right", color=c, fontsize=9)
            a.axvline(v.mean(), color=c, ls="--", lw=1)
        a.set_title(f"{E} MWh ({100*E/4800:.0f} % of daily gen.)\n{N} batteries of {E/N:.3g} MWh", fontsize=10)
        a.set_xlabel("mean profit per battery (€/day)")
        a.set_ylabel("number of batteries")
        a.yaxis.get_major_locator().set_params(integer=True)

    # the sixth panel holds the legend
    h, l = AX[0, 0].get_legend_handles_labels()
    AX[1, 2].axis("off")
    AX[1, 2].legend(h, l, frameon=False, fontsize=11, loc="center")
    fig.suptitle(f"Distribution of the profit of each battery ({N} batteries), mean over the 50 evaluation days (11 Mar – 30 Apr 2025). Dashed lines: means", fontsize=11.5)
    fig.tight_layout()
    save(fig, f"profit_hist_N{N}_chain.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    with plt.rc_context({"font.size": 10}):
        grid3d()
    with plt.rc_context({"font.size": 10}):
        grid_extra()
    with plt.rc_context({"font.size": 10}):
        grid_2d()
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        profit_hist()
    plt.close("all")
