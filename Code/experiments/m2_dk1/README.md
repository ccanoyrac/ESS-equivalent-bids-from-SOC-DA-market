# M2 — w' experiments (SOC design vs hourly bids, both with each battery's own end value)

## Quick start: rerun only the perfect-price cases (new rule, no iteration)

`results/` (not in git, comes with the zip) contains world A of the LEAR owners for every configuration (`dk1_bench_w48_*_lear1.pkl`).
Perfect-price owners now compute their end value w' exactly like the LEAR owners, so they share that world A; their
perfect prices only enter world B (a 24-h plan with today's optimal prices and w' fixed). So only world B has to run:

```
.venv\Scripts\activate
cd Code\experiments\m2_dk1
python run_all.py --scope test --workers 2        # 1 minute, checks the installation
python run_all.py --scope perfect --workers 8     # 26 runs: main (800 MWh, 100 batteries) + 25 grid configurations
python run_all.py --summary                       # table in summary_w48.csv
```

Then zip `results` (only the new `dk1_perfect_*.pkl` files are needed) and send it back.


## What it runs

For every configuration (storage size E, number of batteries N) and owner type (perfect, naive, lear1, lear3):

1. **World A (SOC design):** `dk1_bench_w48.py`. Every day each battery computes its end value w' and sends it to the ISO.
   - w' comes from a 48-h price-taker plan with the mid rule and no end value at hour 48 (D1, D6).
   - Today's prices: the owner's forecast. Perfect-price owners compute w' like the LEAR owners (no iteration), so they share the LEAR world A.
   - Tomorrow's prices: a direct LEAR d+1 forecast trained on world A's own price history. Naive owners use yesterday's prices for both days instead.
   - Days are chained, and welfare is counted with the fixed w.
2. **World B (hourly bids):** `dk1_m2.py`. The same owners compute their own w' the same way, from world B's cleared prices and real SOC, and bid hour by hour. Perfect-price owners: w' from LEAR forecasts on world A's prices (fixed), then a 24-h plan with today's optimal prices λ* (±2 %) and that w' gives their bids.
   - The loss is world A's SW minus world B's SW, day by day.

The scope is set with `--scope`:

| scope | jobs | what |
|---|---|---|
| `test` | 2 | 12 days, small system, only to check the installation (≈1 min) |
| `reduced` | 29 | main runs (800 MWh, 100 batteries, 1 Oct 2024 – Apr 2025, all 4 owner types) + 5×5 grid with lear1 |
| `full` | 54 | the same, plus the grid with perfect owners |

The grid uses E ∈ {48, 192, 384, 800, 1600} MWh and N ∈ {1, 10, 30, 100, 200}, from 15 Jan 2025.

## Install (Windows, once)

1. Install Python 3.11 or newer from python.org. Tick "Add python.exe to PATH".
2. Open a terminal (PowerShell) in this folder and run:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

(macOS/Linux: `source .venv/bin/activate` instead of the second line.)

## Run

```
.venv\Scripts\activate
cd Code\experiments\m2_dk1
python run_all.py --scope test --workers 2         # check first (about 1 minute)
python run_all.py --scope reduced --workers 8      # or --scope full
```

- Set `--workers` to the number of physical cores minus 1 or 2. Each job uses one core and about 350 MB of RAM. With 16 GB of RAM, 8 workers are fine.
- Keep the laptop plugged in, in the "Performance" power mode, and stop Windows from sleeping while it runs.
- The script can be stopped at any time (Ctrl+C) and restarted with the same command. Finished jobs are skipped. A job that was interrupted starts again from its beginning.
- Progress per job is written to `logs/A_*.log` (world A) and `logs/B_*.log` (world B).

## Results

- Pickles are saved in `results/`. The table is written to `summary_w48.csv`; `python run_all.py --summary` rebuilds it at any time.
- The summary averages over the last 100 days (main runs) or the last 50 days (grid).
- To send the results back, zip the folder `results` (and `logs` if something failed).

## Folder layout

```
Code/src/      model code (market clearing, SOC benchmark, bids, welfare)
pc/            experiment scripts + launcher
data/dk1/      DK1 settlement data, Oct 2024 – Apr 2025
```
