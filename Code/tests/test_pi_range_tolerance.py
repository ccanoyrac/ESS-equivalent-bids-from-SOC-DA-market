"""Regression: Prop.-5 polyhedron infeasible by ~1e-6 at T=288 (extended system, 2-h ESS).
Before the fix pi_range raised AssertionError for batteries 0,3,4,5."""
import os, sys, numpy as np, pytest
os.environ.update(SYS='ext', T='288', DUR='2')
sys.path.insert(0, '/home/claude/work/learnB/pc')
from common import a10, noess_prices, bids, vpb

@pytest.mark.parametrize('e', [0, 3, 4, 5])
def test_pi_range_t288(e):
    c = a10(); T, dT = c['T'], c['dT']; S = c['ess'][e]
    f = noess_prices(c) + np.random.default_rng([11, 0, e]).uniform(-1e-4, 1e-4, T)
    p, g, s = bids.self_schedule(S, f, T, dT, 0.0)
    rng, _ = vpb.pi_range(vpb.prop5_polyhedron(S, f, p, g, s, T, dT), T)
    assert all(lo <= hi + 1e-6 for lo, hi in rng)

def test_genuine_inconsistency_still_raises():
    c = a10(); T, dT = c['T'], c['dT']; S = c['ess'][0]
    f = noess_prices(c); p, g, s = bids.self_schedule(S, f, T, dT, 0.0)
    P = vpb.prop5_polyhedron(S, f, p, g, s, T, dT); P['beq'] = list(P['beq']); P['beq'][0] += 50.0
    P['beq'][1] -= 50.0  # break the recursion by 50 $/MWh
    with pytest.raises(AssertionError):
        vpb.pi_range(P, T)
