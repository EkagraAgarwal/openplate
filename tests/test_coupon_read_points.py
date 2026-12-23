"""Coupon calibration: where the thickness was read, and the flow-direction fit.  Synthetic runs only."""
from __future__ import annotations

import numpy as np
import pytest

from platesim.coupon.calibrate import _theta_value, calibrate_joint, predict_table
from platesim.coupon.pipeline import DEFAULT_THETA, simulate_run

RUN = {"id": "synthetic", "setup": "base", "j_mA_cm2": 10.0, "t_min": 60.0, "stir_pct": 30.0,
       "actual_um": 10.0}


@pytest.fixture(autouse=True)
def _no_private_sem_data(monkeypatch):
    """simulate_run looks up measured SEM points by run id; that file is not in the public repo."""
    monkeypatch.setattr("platesim.coupon.pipeline.load_sem_points", lambda *a, **k: [])


def _sim(points=None):
    return simulate_run({**RUN, **({"read_points": points} if points else {})}, dict(DEFAULT_THETA))


def test_read_points_sample_the_map_and_average():
    plain, centre, corner = _sim(), _sim([[0.0, 0.0]]), _sim([[0.95, 0.95]])
    assert "read_mean_um" not in plain and "read_points" not in plain
    assert centre["mean_thickness_um"] == plain["mean_thickness_um"]
    # current crowds at the rim: a centre reading lies below the coupon mean, a corner above it
    assert centre["read_mean_um"] < plain["mean_thickness_um"] < corner["read_mean_um"]
    both = _sim([[0.0, 0.0], [0.95, 0.95]])
    assert both["read_mean_um"] == pytest.approx(
        np.mean([centre["read_mean_um"], corner["read_mean_um"]]), rel=1e-12)
    with pytest.raises(ValueError, match="outside the coupon"):
        _sim([[5.0, 0.0]])


def test_predict_table_compares_like_with_like():
    a = predict_table(dict(DEFAULT_THETA), runs=[RUN], sem_points=[])[0][0]
    b = predict_table(dict(DEFAULT_THETA), runs=[{**RUN, "read_points": [[0.0, 0.0]]}], sem_points=[])[0][0]
    assert (a["compared_with"], b["compared_with"]) == ("coupon_mean", "read_points")
    assert b["predicted_um"] < a["predicted_um"]


def test_flow_direction_fit_evaluates_real_residuals():
    """The angle is stored as theta['flow_dir']; the fit used to die on a swallowed KeyError."""
    assert _theta_value({"flow_dir": "+x"}, "flow_dir_deg") == 0.0
    assert _theta_value({"flow_dir": 30.0}, "flow_dir_deg") == 30.0
    r = calibrate_joint(runs=[{**RUN, "read_points": [[0.8, 0.0]]}], sem_points=[], fit_flow_dir=True,
                        fit_params=["flow_dir_deg"], max_nfev=2, save=False, uncertainties=False,
                        time_budget_s=60.0)
    assert r["solver_errors"] == [] and r["free_params"] == ["flow_dir_deg"]
    assert r["rms_um"] < 100.0
