import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import verify_equivalence as ve
from experiments import baldick_ext as bx
from experiments.baldick_ext import ExtSettings as S


def test_degenerate_case_is_baldick():
    c = bx.extended_case(S(T=6, n_thermal=1, n_ess=1, sigma_demand=0, sigma_renew=0,
                           heterogeneous_ess=False))
    _, r1, _ = ve.build(c, "SOC"); _, r2, _ = ve.build(ve.baldick_case(800, 40), "SOC")
    assert abs(r1.fun - r2.fun) < 1e-6


def test_interpolation_keeps_block_averages():
    for b in (bx.BALDICK_DEMAND, bx.BALDICK_RENEW):
        v = bx.histopolate(b)
        assert v.min() >= 0
        assert np.allclose(v.reshape(6, -1).mean(1), b, atol=1e-6)


def test_aggregates_and_same_day_across_resolutions():
    D = {T: bx.extended_case(S(T=T)) for T in (6, 24, 96, 288)}
    c = D[24]
    th = [g for g in c["gens"] if g["kind"] == "thermal"]
    cap = np.array([g["blocks"][0][1][0] for g in th]); cost = np.array([g["blocks"][0][0] for g in th])
    assert np.isclose(cap.sum(), 100.0) and np.isclose(cap @ cost / cap.sum(), 50.0)
    assert np.isclose(sum(e["smax"] for e in c["ess"]), 800.0)
    blocks = [D[T]["D"][0].reshape(6, -1).mean(1) for T in D]
    assert all(np.allclose(b, blocks[0]) for b in blocks)
    assert sum(g["kind"] == "renewable" for g in c["gens"]) == 1 and c["loads"] == []
