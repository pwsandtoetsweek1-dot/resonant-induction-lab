from dataclasses import replace

import numpy as np
import pytest

from physics.circuit import resonance_hz
from simulations.study import convergence, power_peaks, sweep, varied


def test_sweep_invalid_rows_and_cosine(model):
    angle = sweep(model, "angle_deg", [0., 25., 180.])
    assert angle.loc[2, "mutual_h"] == pytest.approx(-angle.loc[0, "cosine_mutual_h"])
    dist = sweep(model, "distance_m", [0., 0.1, 0.4])
    assert np.isnan(dist.loc[0, "output_w"])
    assert "wires" in dist.loc[0, "status"]
    assert dist.loc[1, "centre_b_per_a"] > dist.loc[2, "centre_b_per_a"]
    assert resonance_hz(varied(model, "mismatch_pct", 10).secondary) == pytest.approx(36300)
    assert np.isnan(sweep(model, "source_v_rms", [0.]).iloc[0].efficiency_pct)


def test_frequency_splitting_and_refinement(model):
    from config.model import Pose
    strong = replace(model, pose=Pose(0.06), load_ohm=0.25)
    curve = sweep(strong, "frequency_hz", np.linspace(24000, 44000, 201))
    peaks = power_peaks(curve)
    assert len(peaks) == 2
    assert min(peaks.frequency_hz) < 33000 < max(peaks.frequency_hz)
    table = convergence(model, [32, 64], 5, 24)
    assert table.axis_relative_error.iloc[-1] < table.axis_relative_error.iloc[0]


@pytest.mark.parametrize("axes,x,y", [
    (("distance_m", "frequency_hz"), [0, 0.1], [30000, 33000]),
    (("distance_m", "angle_deg"), [0.1, 0.2], [0, 15]),
    (("frequency_hz", "angle_deg"), [30000, 33000], [0, 15]),
    (("mismatch_pct", "frequency_hz"), [-5, 5], [30000, 33000]),
])
def test_maps_match_individual_points(model, axes, x, y):
    from simulations.study import grid, operating_point
    frame = grid(model, axes, x, y)
    assert len(frame) == len(x)*len(y)
    last = varied(varied(model, axes[0], x[-1]), axes[1], y[-1])
    assert frame.iloc[-1].output_w == pytest.approx(operating_point(last)["output_w"])
    if x[0] == 0:
        assert frame.loc[frame[axes[0]] == 0, "output_w"].isna().all()
