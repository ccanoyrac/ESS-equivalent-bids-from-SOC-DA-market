"""Paths and loaders shared by the figure scripts. Results: Code/results (M2_RESULTS); figures: Code/figures/out (M2_FIGS)."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
RES = os.environ.get("M2_RESULTS", os.path.join(CODE, "results"))
OUT = os.environ.get("M2_FIGS", os.path.join(HERE, "out"))
os.makedirs(OUT, exist_ok=True)
DAY = 155                                   # 5 March 2025, the day shown in Figures 6 and 11 (index from 1 Oct 2024)
ES, NS = [48, 192, 384, 800, 1600], [1, 10, 30, 100, 200]


def load(name): return pickle.load(open(os.path.join(RES, name), "rb"))
def main_run(mode): return f"_w48_main_{mode}"                       # 800 MWh, 100 batteries, from 1 Oct 2024
def grid_run(E, N, mode): return f"_w48_grid_E{E}_N{N}_{mode}"         # grid: from 15 Jan 2025 (day 106)
def world_a(run): return load(f"dk1_bench{run}.pkl")                   # dict(info, bench=[day dicts])
def world_b(mode, run): return load(f"dk1_{mode}{run}.pkl")            # dict(H=day lists, TYPES, info, ...)
def exists(name): return os.path.exists(os.path.join(RES, name))
def save(fig, name, **kw): fig.savefig(os.path.join(OUT, name), **kw)
