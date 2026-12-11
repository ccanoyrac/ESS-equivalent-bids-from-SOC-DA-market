"""Figures 5 and 6: the coordination problem (perfect prices, one day) and, on 5 March 2025, the ISO schedules
against the LEAR owners' offers, with the system and the prices of the day."""
import numpy as np, datetime as dt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import offers as PL
from common import save, world_a, world_b, main_run, DAY
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})

A = world_a(main_run("lear1"))["bench"]                 # world A shared by LEAR and perfect owners
HP = world_b("perfect", main_run("perfect"))["H"]
HL = world_b("lear1", main_run("lear1"))["H"]
date = lambda d: (dt.date(2024, 10, 1) + dt.timedelta(d))
EV = range(112, 212)

# ---------------- share of hours whose optimal price is shared with another hour of the day
tied = np.mean([np.mean([np.sum(np.round(A[d]["lam"], 2) == x) > 1 for x in np.round(A[d]["lam"], 2)]) for d in EV])
ratio = np.median([(HP["G0"][d].sum() + HP["P0"][d].sum()) / (A[d]["g"].sum() + A[d]["p"].sum()) for d in EV
                   if A[d]["g"].sum() + A[d]["p"].sum() > 50])
print("tied share %.2f, median planned/optimal volume %.2f" % (tied, ratio))

# ---------------- Fig 5: the coordination problem on 20 Feb 2025 (day 142), perfect-price owners
d = 142
lam = A[d]["lam"]
l2 = np.round(lam, 2)
h = np.arange(24)
fig = plt.figure(figsize=(15, 9.6))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.42)

# (a) lambda*, with the hours that share the top or the lowest price shaded
a = fig.add_subplot(gs[0, 0])
top, low = l2.max(), l2.min()
for t in h:
    if np.sum(l2 == l2[t]) > 1 and l2[t] == top:
        a.axvspan(t - 0.5, t + 0.5, color="#c0392b", alpha=0.12, lw=0)
    if np.sum(l2 == l2[t]) > 1 and l2[t] == low:
        a.axvspan(t - 0.5, t + 0.5, color="#2e8b57", alpha=0.12, lw=0)
a.step(h, lam, where="mid", color="k", lw=2)
a.set_xticks(range(0, 24, 2))
a.set_xlabel("hour")
a.set_ylabel("€/MWh")
a.set_title(f"(a) Optimal prices λ* on {date(d)}, known by every perfect-price battery\nshaded: equal top (red) or low (green) prices, so a price taker is indifferent among them", fontsize=10.5)

# (b) net battery volume: SOC optimum, planned by the owners, cleared by the hourly market
b = fig.add_subplot(gs[1, 0])
w = 0.28
opt = A[d]["g"].sum(0) - A[d]["p"].sum(0)
plan = HP["G0"][d].sum(0) - HP["P0"][d].sum(0)
clr = HP["GC"][d].sum(0) - HP["PC"][d].sum(0)
b.bar(h - w, opt, w, color="#333", label="SOC optimum")
b.bar(h, plan, w, color="#9bb7ee", label="planned (perfect prices)")
b.bar(h + w, clr, w, color="#2a6fdb", label="cleared")
b.axhline(0, color="k", lw=0.8)
b.set_xticks(range(0, 24, 2))
b.set_xlabel("hour")
b.set_ylabel("MW (discharge +, charge −)")
vo = A[d]["g"].sum() + A[d]["p"].sum()
vp = HP["G0"][d].sum() + HP["P0"][d].sum()
b.set_title(f"(b) Same day: {vp / vo:.1f} times the optimal volume is planned,\nand the market rations each hour separately", fontsize=10.5)
b.legend(frameon=False, fontsize=9.5, loc="upper right")

# (c) what happened to each battery that offered: share of its discharge (fd) and charge (fc) that cleared
c = fig.add_subplot(gs[1, 1])
G0, P0, GC, PC = HP["G0"][d], HP["P0"][d], HP["GC"][d], HP["PC"][d]
act = (G0 + P0).sum(1) > 1e-3
n_iso = int(((A[d]["g"] + A[d]["p"]).sum(1) > 1e-3).sum())
cat = {"as planned": 0, "discharge sold,\ncharge not bought": 0, "charge bought,\ndischarge not sold": 0, "partly or nothing": 0}
for e in np.where(act)[0]:
    fd = GC[e].sum() / G0[e].sum() if G0[e].sum() > 1e-3 else 1.0
    fc = PC[e].sum() / P0[e].sum() if P0[e].sum() > 1e-3 else 1.0
    if fd > 0.95 and fc > 0.95:
        cat["as planned"] += 1
    elif fd > 0.95 and fc < 0.5:
        cat["discharge sold,\ncharge not bought"] += 1
    elif fc > 0.95 and fd < 0.5:
        cat["charge bought,\ndischarge not sold"] += 1
    else:
        cat["partly or nothing"] += 1
cols = ["#2e8b57", "#c0392b", "#e8a33d", "#999"]
ks = list(cat)[::-1]
c.barh(range(4), [cat[k] for k in ks], color=cols[::-1])
c.set_yticks(range(4))
c.set_yticklabels(ks)
for i, k in enumerate(ks):
    c.text(cat[k] + 0.3, i, str(cat[k]), va="center")
c.set_xlabel("batteries")
c.set_title(f"(c) Same day: the {int(act.sum())} batteries that offered to trade (SOC optimum uses {n_iso})", fontsize=10.5)
print("categories", cat, "shed", HP["shed"][d])

# (d) loss against forecast error, for the four owner types (evaluation days)
e_ = fig.add_subplot(gs[0, 1])


def err(mode):
    """Loss (% of V), MAE and RMSE of the type forecasts against world B prices, over the evaluation days."""
    r = world_b(mode, main_run(mode))
    H, T = r["H"], r["TYPES"]
    E = np.array([[(H["fc"][d][t] if t in H["fc"][d] else H["fc"][d][0]) - np.array(H["lam"][d]) for t in T] for d in EV])
    loss = 100 * np.sum([H["dSW"][d] for d in EV]) / np.sum([H["V"][d] for d in EV])
    return np.abs(E).mean(), np.sqrt((E ** 2).mean()), loss


pts = [("perfect prices", "perfect", "#222"), ("S1 persistence", "persistence", "#e8a33d"), ("S2 one LEAR", "lear1", "#2a6fdb"), ("S3 three types", "lear3", "#2e8b57")]
vals = {m: err(m) for _, m, _ in pts}
for m, (mae, rmse, loss) in vals.items():
    print("panel d", m, "MAE %.2f RMSE %.2f loss %.1f" % (mae, rmse, loss))

lp = vals["perfect"][2]                                 # the loss left even with perfect prices (grey band)
e_.axhspan(0, lp, color="#eee", lw=0)
e_.text(74, 4, "left even with perfect prices:\ncoordination, not forecasting", ha="right", fontsize=9.5, color="#555")
for n_, m, col in pts:
    mae, rmse, loss = vals[m]
    e_.plot([mae, rmse], [loss, loss], "-", color=col, lw=1, alpha=0.6)
    e_.plot(mae, loss, "o", ms=10, color=col)
    e_.plot(rmse, loss, "s", ms=9, mfc="white", mec=col, mew=2)
    e_.annotate(f"{n_}: {loss:.1f} %", (mae, loss), (mae + 1.0, loss + (3 if m != "lear3" else -7)), fontsize=10)
e_.plot([], [], "o", color="#777", ms=8, label="MAE")
e_.plot([], [], "s", mfc="white", mec="#777", mew=2, ms=8, label="RMSE")
e_.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 0.88))
e_.set_xlim(0, 75)
e_.set_ylim(0, 100)
e_.set_xlabel("price forecast error (€/MWh)")
e_.set_ylabel("welfare loss (% of V)")
e_.set_title("(d) 100 evaluation days: better forecasts help, but do not fix it\nRMSE is 4–6 times the MAE: the error sits in a few hours", fontsize=10.5)

save(fig, "coordination_problem_w48.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------- Fig 6: ISO schedules vs LEAR offers, 5 March 2025
d = DAY
N = 100
cm = plt.cm.viridis(np.linspace(0, 1, N))               # one colour per battery

# three rows of panels: system (sax), schedules or offers (ax), prices (pax); left ISO, right owners
fig = plt.figure(figsize=(15, 10.2))
gs6 = fig.add_gridspec(3, 2, height_ratios=[1.6, 3, 1.5], hspace=0.08, wspace=0.12)
sax = [fig.add_subplot(gs6[0, 0])]
sax.append(fig.add_subplot(gs6[0, 1], sharey=sax[0]))
ax = [fig.add_subplot(gs6[1, 0], sharex=sax[0])]
ax.append(fig.add_subplot(gs6[1, 1], sharey=ax[0], sharex=sax[1]))
pax = [fig.add_subplot(gs6[2, 0], sharex=ax[0])]
pax.append(fig.add_subplot(gs6[2, 1], sharex=ax[1], sharey=pax[0]))


def stack(a, up, dn):
    """Discharge (up) stacked above zero and charge (dn) below, one colour per battery."""
    pos = np.zeros(24)
    neg = np.zeros(24)
    for e in range(N):
        a.bar(h, up[e], 0.8, bottom=pos, color=cm[e], lw=0)
        pos += up[e]
        a.bar(h, -dn[e], 0.8, bottom=neg, color=cm[e], lw=0)
        neg -= dn[e]


# (a) the ISO's schedules
g, p = A[d]["g"], A[d]["p"]
stack(ax[0], g, p)
ax[0].plot(h, g.sum(0) - p.sum(0), "k.-", lw=1.5)
sax[0].set_title(f"(a) ISO: SOC design, end values sent by the batteries\n{int(((g + p).sum(1) > 1e-3).sum())} batteries active · discharge {g.sum():.0f} MWh · charge {p.sum():.0f} MWh", fontsize=10.5)

# (b) the LEAR owners' offers, and what cleared
G0, P0, GC, PC = HL["G0"][d], HL["P0"][d], HL["GC"][d], HL["PC"][d]
stack(ax[1], G0, P0)
ax[1].plot(h, GC.sum(0) - PC.sum(0), "k.-", lw=1.5, label="net cleared in the market")
sax[1].set_title(f"(b) Owners: hourly bids from a LEAR forecast (S2), bars = offered\noffered: discharge {G0.sum():.0f} MWh · charge {P0.sum():.0f} MWh  |  cleared: discharge {GC.sum():.0f} · charge {PC.sum():.0f} MWh", fontsize=10.5)
ax[1].legend(frameon=False, loc="upper right")

# system panels (top) and price panels (bottom), with a common price axis
oL = PL.offers(main_run("lear1"))
ym = min(1.08 * max(A[d]["lam"].max(), oL["lam"].max(), oL["F"].mean(0).max()), 150)
sm, _ = PL.system(sax[0], d)
PL.system(sax[1], d, legend=False)
fig.colorbar(sm, ax=sax[1], pad=0.01, fraction=0.03, label="thermal cost (€/MWh)")
for a in sax:
    a.tick_params(labelbottom=False)
sax[0].set_ylabel("MW")
sax[1].tick_params(labelleft=False)
PL.iso(pax[0], A[d]["lam"], ym, legend="upper left")
PL.owners(pax[1], oL, ym, legend="upper left")

# axes, labels and title
for a in ax:
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(range(0, 24, 2))
    a.tick_params(labelbottom=False)
for a in pax:
    a.set_xlabel("hour")
pax[0].set_ylabel("€/MWh")
pax[1].tick_params(labelleft=False)
ax[1].tick_params(labelleft=False)
ax[0].set_ylabel("MW  (discharge ↑, charge ↓)")
fig.suptitle(f"{date(d)} (100 batteries, 800 MWh, days chained, own end value w'); top: demand, renewables and thermal capacity by cost;\nmiddle: battery schedules / offers, one colour per battery, stacked; bottom: prices", y=0.97)

save(fig, "battery_profiles_w48.png", dpi=150, bbox_inches="tight")
plt.close()
print("fig6: ISO active", int(((g + p).sum(1) > 1e-3).sum()), "dis %.0f ch %.0f | offered dis %.0f ch %.0f | cleared dis %.0f ch %.0f" % (g.sum(), p.sum(), G0.sum(), P0.sum(), GC.sum(), PC.sum()))
