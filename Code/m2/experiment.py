"""Settings shared by world_a.py and world_b.py: the system of one configuration and the owners' forecast types."""
import argparse

import numpy as np
import pandas as pd

from .system import all_cases
from .lear import Lear
from . import T, ERR

MODES = ("perfect", "persistence", "lear1", "lear3")


def arguments(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES, help="owner type")
    ap.add_argument("--run-name", required=True, help="run name, e.g. _w48_main_lear1 (the result files are named with it)")
    ap.add_argument("--first-day", type=int, default=0, help="first day (0 = 1 Oct 2024; the grid starts at 106 = 15 Jan 2025)")
    ap.add_argument("--window", type=int, default=84, help="LEAR window in days (lear1, perfect, and tomorrow's forecast)")
    ap.add_argument("--storage-mwh", type=float, default=None, help="total storage (MWh); default 8 MWh per battery")
    ap.add_argument("--n-batteries", type=int, default=100, help="number of batteries")
    ap.add_argument("--n-days", type=int, default=0, help="simulate only this many days (0 = until 30 Apr 2025)")
    ap.add_argument("--out", default="results", help="folder of the result files")
    return ap.parse_args()


class Experiment:
    """The system of one run (all days, the days simulated from d0), the LEAR model and each battery's owner type."""

    def __init__(self, a):
        self.mode, self.window, self.first_day = a.mode, a.window, a.first_day
        self.cases_all, self.info_all = all_cases(n_batteries=a.n_batteries, total_mwh=a.storage_mwh)
        self.cases = self.cases_all[a.first_day:]
        self.dates = self.info_all["dates"][a.first_day:]
        self.n_days = a.n_days or len(self.cases)
        self.N = len(self.cases[0]["ess"])

        # LEAR inputs known in advance: demand, renewables and weekday of the simulated days
        self.lear = Lear(np.array([c["D"][0] for c in self.cases]), np.array([c["generators"][0]["blocks"][0][1] for c in self.cases]),
                         np.array(list(pd.to_datetime(self.dates).dayofweek)))

        # LEAR window of each battery (0 = no LEAR: persistence or perfect owners)
        if a.mode == "lear1":
            self.types = np.full(self.N, a.window)
        elif a.mode == "lear3":
            self.types = np.array([56, 84, 112])[np.arange(self.N) % 3]
        else:
            self.types = np.zeros(self.N, int)
        self.windows = sorted(set(self.types.tolist()) - {0})


def noisy(base, seed, jitter=False):
    """A battery's own forecast: common forecast x (1 + U(-ERR, ERR)), plus a 1e-4 jitter that breaks exact ties."""
    r = np.random.default_rng(seed)
    f = np.maximum(base * (1 + r.uniform(-ERR, ERR, T)), 0.0)
    return f + r.uniform(-1e-4, 1e-4, T) if jitter else f
