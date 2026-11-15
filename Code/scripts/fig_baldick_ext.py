"""Figures of the extended Baldick system (for review and for the board)."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments import baldick_ext as bx
from experiments.baldick_ext import ExtSettings as S

OUT = Path("/home/claude/work/board")
GR, CO, TX, MU, TE, AM, PU = "#888780", "#D85A30", "#2C2C2A", "#B4B2A9", "#1D9E75", "#BA7517", "#534AB7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MU,
                     "axes.labelcolor": TX, "xtick.color": TX, "ytick.color": TX})


def style(ax, grid="y"):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(True, axis=grid, color="#ECEAE3", lw=0.8); ax.set_axisbelow(True)


case = bx.extended_case(S(T=288, n_ess=50))
m = case["meta"]; f = m["fine"]
h = (np.arange(bx.FINE_T) + 0.5) * bx.FINE_DT
hb = np.r_[np.arange(6) * 4, 24]

# ---------- figure 1: from Baldick's blocks to the 5-minute day
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
for ax, blocks, base, final, col, title in [
        (axs[0], bx.BALDICK_DEMAND, f["base_demand"], f["demand"], AM, "Demand (one inelastic block)"),
        (axs[1], bx.BALDICK_RENEW, f["base_renew"], f["renew"], TE, "Renewable available (one block, 0 $/MWh)")]:
    ax.step(hb, np.r_[blocks, blocks[-1]], where="post", color=GR, lw=2, label="1. Baldick: 6 blocks of 4 h")
    ax.plot(h, base, color=col, lw=1.6, ls="--", label="2. smoothest curve, same block averages")
    ax.plot(h, final, color=col, lw=2, label="3. with deviations (5 min)")
    ax.set_xticks(range(0, 25, 4)); ax.set_xlim(0, 24); ax.set_xlabel("hour of the day"); ax.set_ylabel("MW")
    ax.set_title(title, loc="left", fontsize=13, color=TX); style(ax)
axs[0].axhline(100, color=GR, ls=":", lw=1.5); axs[0].text(23.7, 106, "thermal 100 MW", ha="right", fontsize=11, color=GR)
axs[0].set_ylim(0, 380); axs[1].set_ylim(0, 820)
axs[0].legend(frameon=False, fontsize=11, loc="lower center", ncol=1)
fig.tight_layout(); fig.savefig(OUT / "ext_profiles.png", dpi=200, facecolor="white"); plt.close(fig)

# ---------- figure 2: the units (thermal fleet and batteries)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
o = np.argsort(m["thermal_cost"]); x = 0
ax = axs[0]
for k in o:
    ax.bar(x, m["thermal_cost"][k], width=m["thermal_cap"][k], align="edge", color=GR, ec="white", lw=1.2); x += m["thermal_cap"][k]
ax.axhline(50, color=CO, ls="--", lw=1.5); ax.text(2, 52, "Baldick: one unit, 100 MW at 50 $/MWh", fontsize=11, color=CO)
ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.set_xlabel("cumulative capacity (MW)"); ax.set_ylabel("offer price ($/MWh)")
ax.set_title(f"{len(o)} thermal units (weighted mean 50 $/MWh)", loc="left", fontsize=13, color=TX); style(ax)
ax = axs[1]
sm = np.array([e["smax"] for e in case["ess"]]); w = np.array([e["w"] for e in case["ess"]]); a = np.array([e["a"] for e in case["ess"]])
sc = ax.scatter(w, sm, s=45, c=a, cmap="Oranges", vmin=0.8, vmax=0.95, ec=TX, lw=0.4)
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label("charging efficiency α", color=TX); cb.outline.set_visible(False)
ax.set_xlabel("end-of-day value w ($/MWh)"); ax.set_ylabel("energy capacity (MWh)")
ax.set_title(f"{len(sm)} batteries, {sm.sum():.0f} MWh in total", loc="left", fontsize=13, color=TX); style(ax, "both")
fig.tight_layout(); fig.savefig(OUT / "ext_participants.png", dpi=200, facecolor="white"); plt.close(fig)

# ---------- figure 3: same day at every resolution
fig, ax = plt.subplots(figsize=(12, 3.8))
for T, col, lw in [(6, GR, 2.4), (24, PU, 2), (96, AM, 1.6), (288, CO, 1.1)]:
    c = bx.extended_case(S(T=T, n_ess=50)); D = c["D"][0]; e = np.arange(T + 1) * 24 / T
    lab = {6: "T = 6 (4 h)", 24: "T = 24 (1 h)", 96: "T = 96 (15 min)", 288: "T = 288 (5 min)"}[T]
    ax.step(e, np.r_[D, D[-1]], where="post", color=col, lw=lw, label=lab)
ax.set_xticks(range(0, 25, 4)); ax.set_xlim(0, 24); ax.set_ylim(0, 380); ax.set_xlabel("hour of the day"); ax.set_ylabel("demand (MW)")
ax.legend(frameon=False, fontsize=11, ncol=4, loc="upper left"); style(ax)
ax.set_title("The same day at every resolution (5-minute series averaged)", loc="left", fontsize=13, color=TX)
fig.tight_layout(); fig.savefig(OUT / "ext_resolutions.png", dpi=200, facecolor="white"); plt.close(fig)
print("ok")
