"""Verify the theoretical optima with independent one-dimensional searches."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from config.model import Conversion
from physics.circuit import optimal_resistances, solve
from physics.power import powers
from simulations.study import grid, operating_point, sweep


@pytest.mark.parametrize("frequency,mutual", [(33000, 5e-6), (29000, -9e-6), (41000, 2e-6)])
def test_optima_match_direct_search(model, frequency, mutual):
    secondary = replace(model.secondary, c_f=model.secondary.c_f*0.92,
                        resistance_table=((28000, 0.3), (42000, 0.8)))
    model = replace(model, frequency_hz=frequency, secondary=secondary)
    for metric, expected in zip(("output_w", "efficiency_pct"), optimal_resistances(model, mutual)):
        def negative_objective(log_load):
            trial = replace(model, load_ohm=np.exp(log_load))
            return -powers(trial, solve(trial, mutual))[metric]
        result = minimize_scalar(negative_objective, bounds=(-7, 7), method="bounded",
                                 options={"xatol": 1e-10})
        assert result.success
        assert np.exp(result.x) == pytest.approx(expected, rel=1e-6)


def test_on_resonance_analytic_limit_and_nonunique_optima(model):
    mutual = 4e-6
    r1, r2 = model.primary.r_ac_ohm, model.secondary.r_ac_ohm
    strength = (2*np.pi*model.frequency_hz*mutual)**2 / (r1*r2)
    power_load, efficiency_load = optimal_resistances(model, mutual)
    assert power_load == pytest.approx(r2*(1+strength))
    assert efficiency_load == pytest.approx(r2*np.sqrt(1+strength))
    assert np.isnan(optimal_resistances(model, 0)).all()
    assert np.isnan(optimal_resistances(replace(model, source_v_rms=0), mutual)).all()


def test_distance_angle_map_handles_nulls_and_invalid_geometry(model):
    table = grid(model, ("distance_m", "angle_deg"), [0, 0.15, 0.3], [0, 35, 90])
    assert len(table) == 9
    assert table.iloc[0].status != "ok"
    assert np.isnan(table.iloc[0].load_for_max_power_ohm)
    valid = table[(table.status == "ok") & (table.angle_deg != 90)]
    assert valid.load_for_max_efficiency_ohm.nunique() >= 3
    assert table.iloc[-1].mutual_h == 0
    assert "Zero coupling" in table.iloc[-1].load_optimum_status
    assert np.isnan(table.iloc[-1].load_for_max_efficiency_ohm)
    # A lateral displacement along the normal removes the 90° symmetry.
    offset = replace(model, pose=replace(model.pose, distance_m=0.3, x_m=0.07, tilt_rad=np.pi/2))
    assert operating_point(offset)["load_for_max_power_ohm"] > 0


def test_dc_sweep_converts_each_point_but_optimal_loads_are_voltage_independent(model):
    dc = replace(model, source_v_rms=None, zvs_input_v_dc=2.0, conversion=Conversion(source_rms_per_dc_v=0.4))
    frame = sweep(dc, "zvs_input_v_dc", [0.0, 2.0, 4.0])
    np.testing.assert_allclose(frame.link_v_rms, [0, 0.8, 1.6])
    assert frame.output_w[2] == pytest.approx(4*frame.output_w[1])
    assert frame.load_for_max_power_ohm[2] == frame.load_for_max_power_ohm[1]
    assert frame.load_for_max_efficiency_ohm[2] == frame.load_for_max_efficiency_ohm[1]
    assert "Zero excitation" in frame.load_optimum_status[0]
    assert sweep(dc, "source_v_rms", [1.0]).link_v_rms[0] == 1
