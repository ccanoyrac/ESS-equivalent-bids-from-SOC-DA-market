# Extended Baldick system

Code: `src/experiments/baldick_ext.py` (`extended_case(ExtSettings(...))`).
Checks: `tests/test_baldick_ext.py`, `scripts/validate_baldick_ext.py`.
Figures: `scripts/fig_baldick_ext.py`.

## What is kept from Baldick (2026), Sec. 4.7

| Quantity | Baldick | Extended system |
|---|---|---|
| Demand per 4-h block (MW) | 100, 200, 300, 300, 200, 100 | one inelastic block; same block averages before deviations, within a few % after |
| Renewable per 4-h block (MW) | 200, 100, 500, 500, 25, 0 | one block at 0 $/MWh; same block averages before deviations |
| Thermal | 1 unit, 100 MW, 50 $/MWh | 20 units, 100 MW in total, capacity-weighted mean cost exactly 50 $/MWh |
| Storage | 1 battery, 800 MWh, 1000 MW | E batteries, 800 MWh in total, 1.25 MW per MWh (Baldick's ratio) |
| Network, ramps | single bus, no ramps | single bus, no ramps |

## Construction

1. **Interpolation.** The 5-minute profile is the smoothest non-negative curve (minimum sum of
   squared second differences) whose 4-hour block averages equal Baldick's exactly. For demand
   the curvature is also taken across midnight, so the day closes on itself.
2. **Units.** Demand is one inelastic block and renewables one block at 0 $/MWh (splitting
   them would not change the market). Thermal capacity and storage energy are split with
   shares from a symmetric Dirichlet distribution (concentration κ = 5), so totals are
   unchanged: 20 thermal units with costs 50 ± 10 $/MWh, shifted so the capacity-weighted
   mean is exactly 50; E batteries.
3. **Deviations.** The demand and renewable profiles are multiplied by 1 + σz, with z a
   unit-variance AR(1) process (correlation time 1 h): σ = 5 % for demand, 15 % for
   renewables, clipped to [0, capacity] with capacity 10 % above the interpolated peak.
4. **Resolution.** Every series is built once at 5 minutes and averaged to T (any divisor of 288),
   so all resolutions are the same day.
5. **Batteries.** Energy split by Dirichlet shares; α ∈ [0.86, 0.94], β ∈ [1.00, 1.06],
   w ∈ [35, 45] $/MWh (uniform, around Baldick's 0.9 / 1.0 / 40); ε = ζ = 1 $/MWh; no
   self-discharge; start empty.
6. **Seeds.** Demand, renewables, thermal fleet and batteries use independent child seeds:
   changing E does not change the rest of the system.

## Validation (seed 1)

* Degenerate settings (one thermal unit, one battery, no deviations, T = 6) reproduce
  Baldick's objective to 1e-11.
* For T ∈ {6, 24, 96, 288} and E ∈ {1, 10, 50}: always feasible without load shedding; the
  existing format with the equivalent bids gives the same prices (max |Δλ| ≤ 3e-14).

## Known features to keep in mind

* V (value of storage) is 0.32–0.40 M$/day and mostly avoided load shedding at VOLL in the
  no-battery case, as in Baldick's own system: losses expressed as % of V are small numbers.
* Prices take few distinct values (3 to 8 per day; mostly 0 or about 50 $/MWh): many batteries face the same
  price differences, so ties between batteries remain possible.
* Interpolated peaks exceed Baldick's block values (demand ≈ 320 MW, renewables ≈ 680 MW),
  necessarily, since block averages are kept.
* Finer T reveals the evening shortage peaks, so V grows with T (≈ 0.32 M$ at T = 6, 0.39 M$ at
  T = 288).
