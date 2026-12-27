"""LEAR figures (3a-3e): refits the model of one day of the main LEAR run (W = 84) from the stored world B price history
and shows inputs, transform, penalty choice, selected coefficients and forecasts; also how often each input is kept
(20 refits, cached in results/lear_selection.pkl)."""
import os, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")
from common import save, world_a, world_b, main_run, DAY, RES
from m2.system import all_cases
from m2.lear import Lear
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# the main LEAR run: world B's prices (the history the owners forecast from) and the forecasts they used
CASES, INFO = all_cases()
dates = pd.to_datetime(INFO["dates"])
LE = Lear(np.array([c["D"][0] for c in CASES]), np.array([c["generators"][0]["blocks"][0][1] for c in CASES]), dates.dayofweek.values)
H = world_b("lear1", main_run("lear1"))["H"]
P = np.array(H["lam"])
FC = [f.get(84) for f in H["fc"]]
B = world_a(main_run("lear1"))["bench"]
W, d0 = 84, DAY                      # 5 Mar 2025

# the 129 inputs of one model, and their groups
NAMES = ([f"p(d-1) h{h}" for h in range(24)] + [f"p(d-2) h{h}" for h in range(24)] + [f"p(d-7) h{h}" for h in range(24)]
         + ["min p(d-1)", "max p(d-1)"] + [f"demand h{h}" for h in range(24)] + [f"RES h{h}" for h in range(24)]
         + ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
GROUPS = [("price d-1", 0, 24), ("price d-2", 24, 48), ("price d-7", 48, 72), ("min/max d-1", 72, 74),
          ("demand d", 74, 98), ("RES d", 98, 122), ("weekday", 122, 129)]


def fit(d, keep=False):
    """The LEAR fit of day d, step by step as in m2/lear.py; also returns the 24 models (keep=True)."""
    lo = max(7, d - W)
    days = list(range(lo, d))
    hist = P[max(0, lo - 7):d]
    med = np.median(hist)
    mad = max(np.median(np.abs(hist - med)), 1.0)
    Pt = np.arcsinh((P - med) / mad)

    X = np.array([LE._inputs_today(Pt, j) for j in days])
    xq = LE._inputs_today(Pt, d)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    xqs = sc.transform(xq[None, :])[0]

    out, models = [], []
    for h in range(24):
        m = LassoCV(cv=5, alphas=20, max_iter=3000, random_state=0).fit(Xs, Pt[days, h])
        out.append(m.predict(xqs[None, :])[0])
        models.append(m if keep else None)
    return np.clip(np.sinh(np.array(out)) * mad + med, 0, 1000), models, (med, mad, days)


# refit 5 March 2025: it must give the forecast stored in the run
f0, models, (med, mad, days) = fit(d0, keep=True)
print("reproduces stored forecast:", np.abs(f0 - FC[d0]).max())
print("n inputs", len(NAMES), "train days", len(days), "med", med, "mad", mad)
C = np.array([m.coef_ for m in models]).T            # inputs x hours
nz = (np.abs(C) > 1e-8).sum(0)
print("nonzero per hour", nz, "mean", nz.mean())

# ---------- Fig A: inputs -> 24 models
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.axis("off")
ax.set_xlim(0, 13)
ax.set_ylim(0, 3.6)
cols = ["#2a6fdb", "#5b8ee6", "#9db8f0", "#7f7f7f", "#e07b39", "#3ca35c", "#b07cc6"]

# the input vector, one coloured segment per group
x = 0.2
w = 12.6 / 129
for (g, a, b), c in zip(GROUPS, cols):
    ax.add_patch(plt.Rectangle((x + a * w, 2.4), (b - a) * w, 0.6, color=c))
    ax.text(x + (a + b) / 2 * w, 3.15, f"{g}\n({b-a})", ha="center", va="bottom", fontsize=9)
ax.text(6.5, 2.05, "input vector $x_d$ for day $d$: 129 values (prices asinh-transformed, all standardised)", ha="center", fontsize=9.5)

# the 24 hourly models it feeds
for h in range(24):
    xx = 0.6 + h * 0.5
    ax.add_patch(plt.Rectangle((xx, 0.5), 0.4, 0.7, facecolor="#f3f3f3", edgecolor="#555"))
    ax.text(xx + 0.2, 0.85, f"{h}", ha="center", va="center", fontsize=8)
    ax.annotate("", (xx + 0.2, 1.22), (6.5, 1.85), arrowprops=dict(arrowstyle="-", color="#bbb", lw=0.6))
ax.text(6.5, 0.15, r"24 separate LASSO regressions, one per delivery hour $h$:  $\hat p_{d,h} = \beta_{h,0} + \sum_i \beta_{h,i}\, x_{d,i}$", ha="center", fontsize=10)
save(fig, "lear_inputs.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# ---------- Fig B: transform + CV path
m = models[19]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
hist = P[days].ravel()
pr = np.linspace(0, 160, 400)

# (a) the transform, over the histogram of the training prices
a = ax[0]
a.plot(pr, np.arcsinh((pr - med) / mad), color="#2a6fdb", lw=2)
a2 = a.twinx()
a2.hist(hist[hist <= 160], bins=np.arange(0, 162, 4), color="#ccc", alpha=0.8)
a2.set_yticks([])
a2.spines[["top", "right"]].set_visible(False)
a.set_zorder(a2.get_zorder() + 1)
a.patch.set_visible(False)
a.set_xlim(0, 160)
top = np.arcsinh((1000 - med) / mad)
a.annotate(f"160 €/MWh → {np.arcsinh((160 - med) / mad):.1f},  1000 €/MWh (VOLL) → {top:.1f}:\nhigh prices and spikes are compressed", (160, np.arcsinh((160 - med) / mad)), (70, 0.0), fontsize=9, arrowprops=dict(arrowstyle="->", color="#555"))
a.set_xlabel("price (€/MWh)")
a.set_ylabel(r"transformed price  asinh$((p-\mathrm{med})/\mathrm{MAD})$")
a.set_title(f"(a) Variance-stabilising transform (med {med:.1f}, MAD {mad:.1f} €/MWh)\ngrey: prices of the {len(days)} training days", fontsize=10)

# (b) cross-validation error of every penalty, for hour 19
a = ax[1]
mse = m.mse_path_.mean(1)
se = m.mse_path_.std(1) / np.sqrt(5)
a.errorbar(m.alphas_, mse, se, fmt="o-", color="#dc5450", ms=4, capsize=2, label="5-fold CV error")
a.axvline(m.alpha_, color="k", ls="--", lw=1)
a.set_xscale("log")
a.set_xlabel(r"LASSO penalty $\lambda_{\mathrm{L}}$ (log)")
a.set_ylabel("mean squared error (transformed)")
a.text(m.alpha_ * 1.15, mse.max() * 0.95, f"chosen: {nz[19]} of 129\ninputs kept", fontsize=9)
a.set_title("(b) Choosing the penalty for hour 19 by cross-validation\n(small penalty: overfits; large: keeps nothing)", fontsize=10)
fig.tight_layout()
save(fig, "lear_transform_cv.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig C: coefficients heatmap
fig, ax = plt.subplots(figsize=(13, 6.2))
m_ = np.abs(C).max()
im = ax.imshow(C, aspect="auto", cmap="RdBu_r", norm=mc.TwoSlopeNorm(0, -m_, m_), interpolation="nearest")

# group separators and labels; above every column, how many inputs the model keeps
for g, a_, b_ in GROUPS:
    ax.axhline(a_ - 0.5, color="k", lw=0.6)
ax.set_yticks([(a_ + b_) / 2 - 0.5 for _, a_, b_ in GROUPS])
ax.set_yticklabels([g for g, _, _ in GROUPS])
ax.set_xticks(range(24))
ax.set_xlabel("delivery hour $h$ of the forecast (one LASSO model per column)")
for h in range(24):
    ax.text(h, -1.5, f"{nz[h]}", ha="center", fontsize=7.5, color="#555")
ax.text(-1.2, -1.5, "kept:", ha="right", fontsize=7.5, color="#555")
plt.colorbar(im, ax=ax, label=r"coefficient $\beta_{h,i}$ (standardised inputs)", pad=0.01)
ax.set_title(f"Coefficients chosen for the forecast of {dates[d0].date()} ({len(days)} training days). White = set exactly to zero by LASSO", fontsize=10.5, pad=18)
save(fig, "lear_coefficients.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig D: forecasts vs cleared prices, two weeks (top) and forecast errors (bottom)
rng = list(range(d0 - 6, d0 + 8))
n = len(rng)
t = np.arange(n * 24)
YM = 75                                               # top of the price axis (higher prices are annotated)

# the two weeks as one hourly series: cleared price, LEAR forecast, persistence forecast (yesterday) and lambda*
cat = lambda X: np.concatenate([np.asarray(X[d]) for d in rng])
Pc, Fc, Nc, Lc = cat(P), cat(FC), np.concatenate([P[d - 1] for d in rng]), np.concatenate([B[d]["lam"] for d in rng])
CF, CL, CN = "#d6453d", "#2a6fdb", "#555555"


def days(ax, labels=True):
    """Day separators, day labels and the highlighted forecast day."""
    for k in range(n + 1):
        ax.axvline(24 * k - 0.5, color="#e6e6e6", lw=0.8, zorder=0)
    ax.set_xticks([24 * k + 11.5 for k in range(n)])
    ax.set_xticklabels([dates[d].strftime("%a\n%d %b") for d in rng] if labels else [], fontsize=8)
    ax.axvspan(24 * rng.index(d0) - 0.5, 24 * rng.index(d0) + 23.5, color="#fff3c4", zorder=-1, lw=0)


fig, (ax, e) = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.22))

# (top) prices
ax.step(t, np.minimum(Pc, YM), where="mid", color="#8c8c8c", lw=2, label="cleared price, world B (batteries bid with LEAR)")
ax.plot(t, Fc, color=CF, lw=1.3, label="LEAR forecast used in the bids (W = 84)")
ax.step(t, Lc, where="mid", color=CL, lw=1, label=r"optimal price $\lambda^\star$ (ISO, world A)")
for i in np.where(Pc > YM)[0]:
    ax.annotate(f"{Pc[i]:.0f}", (i, YM), (i + 4, YM - 8), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_ylim(-3, YM + 3)
ax.set_ylabel("€/MWh")
days(ax, False)
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.16))

# (bottom) forecast errors, and the daily MAE of LEAR and of the persistence forecast
e.bar(t, np.clip(Nc - Pc, -60, 60), 1, color=CN, alpha=0.25, lw=0, label="persistence: yesterday's cleared price (reference, not used)")
e.plot(t, np.clip(Fc - Pc, -60, 60), color=CF, lw=1, label="LEAR")
e.axhline(0, color="k", lw=0.6)
e.set_ylim(-62, 62)
e.set_ylabel("forecast − cleared\n(€/MWh, clipped ±60)", fontsize=9)
days(e)
mae1 = lambda a_, b_: np.abs(np.asarray(a_) - np.asarray(b_)).mean()
for k, d in enumerate(rng):
    e.text(24 * k + 11.5, 67, f"{mae1(FC[d], P[d]):.0f} | {mae1(P[d - 1], P[d]):.0f}", ha="center", va="bottom", fontsize=7.5, color="#333", clip_on=False)
e.set_title("daily MAE (€/MWh): LEAR | persistence", loc="left", fontsize=8, color="#333", pad=16)
e.legend(frameon=False, ncol=2, fontsize=8.5, loc="lower left")

# MAE over the 100 evaluation days
ev = range(112, 212)
mae = lambda F: np.mean([np.abs(F[d] - P[d]).mean() for d in ev])
print("MAE lear", mae(FC), "persistence", np.mean([np.abs(P[d - 1] - P[d]).mean() for d in ev]))
save(fig, "lear_forecast_week.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- selection frequency over evaluation days (cheap: refit every 5th day)
dd = list(range(112, 212, 5))
CACHE = os.path.join(RES, "lear_selection.pkl")
if os.path.exists(CACHE):
    sel = pickle.load(open(CACHE, "rb"))["sel"]
else:
    sel = np.zeros((129, 24))
    for d in dd:
        _, ms, _ = fit(d, keep=True)
        sel += np.array([(np.abs(mm.coef_) > 1e-8) for mm in ms]).T
    sel /= len(dd)
pickle.dump(dict(sel=sel, dd=dd, C=C), open(CACHE, "wb"))
grp = np.array([sel[a_:b_].mean() for _, a_, b_ in GROUPS])
print(dict(zip([g for g, *_ in GROUPS], grp.round(2))))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))

# (a) every input and hour, (b) the mean by group of inputs
im = ax[0].imshow(sel, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
for g, a_, b_ in GROUPS:
    ax[0].axhline(a_ - 0.5, color="#c0392b", lw=0.6)
ax[0].set_yticks([(a_ + b_) / 2 - 0.5 for _, a_, b_ in GROUPS])
ax[0].set_yticklabels([g for g, _, _ in GROUPS])
ax[0].set_xlabel("delivery hour")
plt.colorbar(im, ax=ax[0], label="share of refits where the input is kept", pad=0.01)
ax[0].set_title(f"(a) How often each input is kept ({len(dd)} refits, 21 Jan – 30 Apr)", fontsize=10)

ax[1].barh(range(len(GROUPS))[::-1], 100 * grp, color=cols)
ax[1].set_yticks(range(len(GROUPS))[::-1])
ax[1].set_yticklabels([g for g, *_ in GROUPS])
for i, v in enumerate(grp):
    ax[1].text(100 * v + 1, len(GROUPS) - 1 - i, f"{100*v:.0f} %", va="center", fontsize=9)
ax[1].set_xlabel("% of (input, hour) pairs kept")
ax[1].set_title("(b) By group of inputs", fontsize=10)
ax[1].set_xlim(0, 100)
fig.tight_layout()
save(fig, "lear_selection.png", dpi=160, bbox_inches="tight")
