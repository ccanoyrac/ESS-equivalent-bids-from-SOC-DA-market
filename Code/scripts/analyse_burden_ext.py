"""Summary and charts of scripts/out/burden_ext.jsonl (extended Baldick benchmark)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

F = Path(__file__).with_name("out") / "burden_ext.jsonl"
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("out")
rows = [json.loads(l) for l in open(F)]
Ts = sorted({r["T"] for r in rows}); Es = sorted({r["E"] for r in rows}); seeds = sorted({r["seed"] for r in rows})
get = lambda T, E, k: np.array([r[k] for r in rows if r["T"] == T and r["E"] == E])

summary = dict(n_runs=len(rows), seeds=seeds, max_dlam=max(r["dlam"] for r in rows), cases={})
print(f"{len(rows)} cases, seeds {seeds}, max |dlam| = {summary['max_dlam']:.1e}\n")
print(f"{'T':>4} {'E':>4} | {'SOC s (median, range)':>26} | {'existing s':>10} | {'ratio median (range)':>22} | IPM ratio")
for E in Es:
    for T in Ts:
        s, c = get(T, E, "simplex_soc"), get(T, E, "simplex_cd")
        if not len(s): continue
        q = s / c; qi = get(T, E, "ipm_soc") / get(T, E, "ipm_cd")
        summary["cases"][f"{T}_{E}"] = dict(soc=np.median(s), cd=np.median(c), ratio=np.median(q),
                                            ratio_min=q.min(), ratio_max=q.max(), ipm_ratio=np.median(qi), n=len(s))
        print(f"{T:>4} {E:>4} | {np.median(s):9.3f} ({s.min():7.3f}-{s.max():8.3f}) | {np.median(c):10.3f} | "
              f"{np.median(q):7.1f} ({q.min():6.1f}-{q.max():6.1f}) | {np.median(qi):6.1f}")

# slopes in log-log, per seed, E = 200 (and 50)
print()
for E in [50, 200]:
    for key, name in [("simplex_soc", "SOC"), ("simplex_cd", "existing")]:
        ks, local = [], []
        for sd in seeds:
            x = [(r["T"], r[key]) for r in rows if r["E"] == E and r["seed"] == sd]
            if len(x) < len(Ts): continue
            x.sort(); t = np.log([a for a, _ in x]); y = np.log([b for _, b in x])
            ks.append(np.polyfit(t, y, 1)[0]); local.append(np.diff(y) / np.diff(t))
        if ks:
            ks = np.array(ks); local = np.array(local)
            summary[f"slope_{name}_E{E}"] = dict(mean=ks.mean(), min=ks.min(), max=ks.max(),
                                                 local_median=np.median(local, 0).tolist())
            print(f"E={E:3d} {name:8s}: overall slope {ks.mean():.2f} (seeds {ks.min():.2f}-{ks.max():.2f}); "
                  f"local slopes {np.round(np.median(local, 0), 2)}")
json.dump(summary, open(F.with_name("burden_ext_summary.json"), "w"), indent=1, default=float)

# ---------------- charts (board style)
GR, CO, TX, MU = "#888780", "#D85A30", "#2C2C2A", "#B4B2A9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MU,
                     "axes.labelcolor": TX, "xtick.color": TX, "ytick.color": TX})
lbl = {24: "24\n(1 h)", 48: "48", 96: "96\n(15 min)", 144: "144", 288: "288\n(5 min)"}


def axes_T(ax):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(Ts)); ax.xaxis.set_major_formatter(FixedFormatter([lbl[t] for t in Ts]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color="#ECEAE3", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)


E = 200
best = lambda T, E, f: np.minimum(get(T, E, f"simplex_{f}"), get(T, E, f"ipm_{f}"))
fig, ax = plt.subplots(figsize=(7.2, 4.6))
series = [(lambda T: get(T, E, "simplex_soc"), CO, "o", "-", "SOC design, dual simplex"),
          (lambda T: get(T, E, "ipm_soc"), CO, "D", "--", "SOC design, interior point"),
          (lambda T: best(T, E, "cd"), GR, "s", "-", "Existing format (either solver)")]
for f, col, mk, ls, name in series:
    v = [f(T) for T in Ts]; med = np.array([np.median(x) for x in v])
    ax.fill_between(Ts, [x.min() for x in v], [x.max() for x in v], color=col, alpha=0.15, lw=0)
    ax.plot(Ts, med, ls + mk, color=col, lw=2, ms=7, mec="white", mew=1.5, label=name)
    t, y = np.log(Ts), np.log(med)
    k = np.polyfit(t, y, 1)[0] if "simplex" not in name else None
    txt = (f"{med[-1]:.0f} s" if med[-1] >= 10 else f"{med[-1]:.1f} s" if med[-1] >= 1 else f"{med[-1]:.2f} s")
    if k is not None: txt += f"\nslope {k:.1f}"
    ax.annotate(txt, (Ts[-1], med[-1]), xytext=(9, -8), textcoords="offset points", fontsize=11, color=TX)
ax.annotate("simplex jumps\nafter T = 144", (214, 2.2), fontsize=11, color=CO, ha="left")
ax.set_xlim(20, 560); ax.set_xlabel("number of intervals T (log)"); ax.set_ylabel("solve time, s (log)")
axes_T(ax); ax.legend(loc="upper left", frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "bench_time.png", dpi=200, facecolor="white"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.6))
shades = {10: "#F0997B", 50: "#D85A30", 200: "#712B13"}; marks = {10: "^", 50: "o", 200: "D"}
for E in [10, 50, 200]:
    q = [np.minimum(get(T, E, "simplex_soc"), get(T, E, "ipm_soc")) / np.minimum(get(T, E, "simplex_cd"), get(T, E, "ipm_cd")) for T in Ts]
    med = np.array([np.median(x) for x in q])
    ax.fill_between(Ts, [x.min() for x in q], [x.max() for x in q], color=shades[E], alpha=0.18, lw=0)
    ax.plot(Ts, med, "-" + marks[E], color=shades[E], lw=2, ms=8, mec="white", mew=1.5, label=f"E = {E} batteries")
    ax.annotate(f"×{med[-1]:.0f}", (Ts[-1], med[-1]), xytext=(10, -4), textcoords="offset points", fontsize=12, color=TX)
ax.set_xlim(20, 520); axes_T(ax)
ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300])); ax.yaxis.set_major_formatter(FixedFormatter(["×1", "×3", "×10", "×30", "×100", "×300"]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("number of intervals T (log)"); ax.set_ylabel("SOC time / existing time\n(fastest solver for each)")
ax.legend(loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(FIG / "bench_ratio.png", dpi=200, facecolor="white"); plt.close(fig)
