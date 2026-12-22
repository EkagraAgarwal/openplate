"""Opt-in reversible Cu kinetics of the 2-D trench engine (Params.back_reaction)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from platesim.feature.engine.fields import Kinetics, scalar_V_cathodic
from platesim.feature.engine.params import Params, derive
from platesim.feature.engine.recipes import dc
from platesim.feature.engine.sim import ViaSim

BASE = dict(geometry="trench_full", suppressor=False, ohmic=True, dx_um=8.0, delta_um=64.0, k_mix=0.0,
            max_overburden_um=140.0, H_um=120.0, flow_shear_s=0.0)


def _trench(j, hours=0.5, **kw):
    sim = ViaSim(80.0, 22.0, Params(**{**BASE, **kw}), 0.2, dc(j, hours))
    raw = sim.run("back")
    s = raw["series"]
    return raw, s["floor_mean_um"][-1] / s["field_mean_um"][-1]


def _V(j_mA, ct, on):
    p = Params(back_reaction=on)
    kin = Kinetics(derive(p, 22.0), p)
    one = np.ones(1)
    return kin, scalar_V_cathodic(kin, one, ct * one, 0 * one, 1.0, 0 * one, j_mA * 1e-3)


@pytest.mark.parametrize("j", [0.5, 2.0, 20.0])
def test_flat_surface_solves_butler_volmer(j):
    kin, V = _V(j, 1.0, True)
    i0, f = kin.ph.i0_u, kin.f
    assert i0 * (math.exp(-0.5 * f * V) - math.exp(1.5 * f * V)) == pytest.approx(j * 1e-3, rel=1e-8)
    assert V < 0.0                                   # plating always needs eta < 0 ...
    tafel = _V(j, 1.0, False)[1]
    if j < i0 * 1e3:
        assert tafel > 0.0                           # ... which Tafel alone violates below i0
    if j == 20.0:
        assert V == pytest.approx(tafel, abs=1e-3)


def test_zero_current_sits_on_the_nernst_shift():
    kin, V = _V(1e-9, 0.3, True)
    assert V == pytest.approx(math.log(0.3) / (2.0 * kin.f), abs=1e-6)


def test_trench_is_less_conformal_with_reversible_kinetics():
    raw0, r0 = _trench(3.0)
    raw1, r1 = _trench(3.0, back_reaction=True)
    print(f"floor/field: Tafel {r0:.4f}, reversible {r1:.4f}; cu {raw0['cu_balance_rel']:+.1e} "
          f"{raw1['cu_balance_rel']:+.1e}; faraday {raw1['faraday_error_rel']:+.1e}")
    assert r1 < r0
    assert raw1["max_bal"] < 5e-3
    assert abs(raw1["cu_balance_rel"]) < max(5e-3, 2 * abs(raw0["cu_balance_rel"]))


def test_default_is_off_and_unsupported_combinations_raise():
    assert Params().back_reaction is False
    for bad in (dict(transport="tertiary"), dict(interface="sharp"), dict(alpha_a=1.0)):
        with pytest.raises(ValueError, match="back_reaction"):
            derive(Params(back_reaction=True, **bad), 22.0)


def test_3d_engine_refuses_the_switch_instead_of_ignoring_it():
    from platesim.tile3d.fields import FieldSolver
    with pytest.raises(ValueError, match="2-D trench engine"):
        FieldSolver(Params(suppressor=False, back_reaction=True))
