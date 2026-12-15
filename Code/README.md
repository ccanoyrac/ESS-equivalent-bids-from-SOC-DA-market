# M2 experiments: SOC design vs hourly bids on the scaled DK1 system

The code compares two designs for storage in the day-ahead market, on DK1 data (1 Oct 2024 – 30 Apr 2025) scaled to the
size of Baldick's reference example:

- **World A, the SOC design:** the ISO clears each day with the batteries' state of charge inside the problem. Each battery
  sends its technical data and its end value w'.
- **World B, the existing hourly market:** each battery turns its own price forecast into hourly bids. Every hour clears on
  its own, and in real time undeliverable schedules are repaired.

Days are chained: each day starts with the energy left the day before. The loss of world B is SW_A − SW_B, reported as a
share of the value of storage V.

## Install

```
python -m venv .venv
.venv\Scripts\activate            (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

The DK1 data file is `Data/dk1/dk1_settlement_2024Oct_2025Apr.csv` in the repository root. To use another location, set
the `M2_DATA` environment variable.

## Run

```
cd Code
python run_all.py --scope test --workers 2     # 2 jobs of 12 days, checks the installation (about 1 minute)
python run_all.py --scope full --workers 8     # all runs of the report (several hours); finished jobs are skipped
python run_all.py --summary                    # results/summary_w48.csv
python figures/make_all.py                     # all figures of the report -> figures/out/
python tests/test_reproduce.py --stored results --main    # reruns 25 days of 4 runs and compares with results/
```

Each job runs one configuration and one owner type: first `world_a.py`, then `world_b.py` against that world A.
Both scripts can also be run by hand:

```
python world_a.py lear1 --run-name _w48_grid_E800_N100_lear1 --first-day 106 --window 56 --storage-mwh 800 --n-batteries 100
python world_b.py lear1 --run-name _w48_grid_E800_N100_lear1 --first-day 106 --window 56 --storage-mwh 800 --n-batteries 100
```

| run | days | storage | batteries | owner types |
|---|---|---|---|---|
| main (`_w48_main_<type>`) | 1 Oct 2024 – 30 Apr 2025 (212), last 100 evaluated | 800 MWh | 100 | perfect, persistence, lear1 (W = 84), lear3 (56/84/112) |
| grid (`_w48_grid_E<E>_N<N>_<type>`) | from 15 Jan 2025 (106), last 50 evaluated | 48, 192, 384, 800, 1600 MWh | 1, 10, 30, 100, 200 | lear1 (W = 56), perfect |

Perfect-price owners compute w' from LEAR forecasts, exactly like the lear1 owners. They therefore share the lear1 world A,
which `run_all.py` copies instead of rerunning.

## Structure

```
Code/
├── m2/                      library
│   ├── __init__.py          constants: T, DT, VOLL = 1000, PSI = 10, ERR = 0.02, DELTA = 0.01
│   ├── system.py            data, thermal supply curve (210 MW, 35–65 EUR/MWh, 100 blocks), batteries, one case per day
│   ├── soc_design.py        world A: the ISO's SOC linear programme; prices without storage
│   ├── owner.py             each battery: 48-hour plan, end value w' (mid rule), hourly bids (pre-limit vertex)
│   ├── lear.py              LEAR forecasts: today, and directly tomorrow
│   ├── hourly_market.py     world B: hourly clearing, real-time repair and redispatch, welfare, battery profit
│   └── experiment.py        command-line options, the system of one run, owner types, individual forecast error
├── world_a.py               one run of world A (days chained)  -> results/dk1_bench<suf>.pkl
├── world_b.py               one run of world B (days chained)  -> results/dk1_<type><suf>.pkl
├── run_all.py               all runs in parallel, and the summary table
├── figures/                 one script per group of report figures (see below); output in figures/out/
├── timing/                  computation times (Section 7.5)
├── tests/test_reproduce.py  rerun and compare with stored results
├── notebooks/m2_experiments.ipynb   the whole study in one notebook: data, one day in both worlds (checked against the
│                            stored runs), all runs, results, every report figure, computation times
└── requirements.txt
```

### Result files (`results/`, not in git)

- `dk1_bench<suf>.pkl` contains `info` (dates, thermal blocks) and `bench`, a list with one dict per day: `lam` (λ*),
  `SW`, `V`, `SWno`, `p`, `g`, `s` (battery schedules), `shed`, `lam0` (prices without storage), `s0` (start energy), and
  `w48` (the w' sent).
- `dk1_<type><suf>.pkl` contains `H`, a dict of lists with one entry per day: `lam` (cleared price), `SW`, `dSW` (loss),
  `V`, `shed`, `und`, `prof` (profit per battery), `fc` (forecasts by type), `G0`/`P0` (offered discharge and charge) and
  `GC`/`PC` (cleared), `spill`, `s0`, `sT`, `comp` (welfare components) and `w48`. It also stores `TYPES` (LEAR window of
  each battery) and `info`.
- Caches written by the figure scripts: `offer_prices.pkl` and `lear_selection.pkl`.

### Figures

| script | report figures |
|---|---|
| `fig_system.py` | 1 `data_series`, 2 `thermal_supply`, 2a `reference_vs_dk1_day`, 2c `dk1_period_supply`, 3f `lear_split` |
| `fig_lear.py` | 3a–3e `lear_inputs`, `lear_transform_cv`, `lear_coefficients`, `lear_forecast_week`, `lear_selection` |
| `fig_main.py` | 4 `dk1_loss_chain_cont`, 4b `chain_hoarding`, 4c `w48_values` |
| `fig_coordination.py` | 5 `coordination_problem_w48`, 6 `battery_profiles_w48` |
| `fig_grid.py` | 7 `grid3d_storage_granularity_chain`, 8/8b/9b `grid_*_chain`, 9 `grid3d_profits_chain`, 10 `grid_loss_split_chain`, 9c `profit_hist_N100_chain` |
| `fig_offers.py` | 11a–11e `battery_offers_E<E>` |
| `offers.py` | the panels of Figs 6 and 11, and the offer prices (rebuilt exactly from the runs) |

Figure 2b (`model_infographic`) is a TikZ drawing in the report sources.
