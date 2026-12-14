"""Synthetic arithmetic fixtures only. These numbers are not experimental data."""
from dataclasses import replace
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from analysis.measurements import compare, read_measurements, scores, summarize
from config.model import Conversion


def fixture_csv(**changes):
    cells = dict(boundary="ac_link", distance_m=0.15, angle_deg=0, frequency_hz=33000,
                 vin_v=2, iin_a=0.5, vout_v=0.4, iout_a=0.2, load_ohm=2,
                 input_pf=0.8, u_input_pf=0.01, u_vin_v=0.02, u_iin_a=0.005,
                 u_vout_v=0.004, u_iout_a=0.002)
    cells.update(changes)
    return StringIO(pd.DataFrame([cells]).to_csv(index=False))


def test_ac_observations_and_uncertainty(model):
    frame = read_measurements(fixture_csv())
    result = compare(frame, model, replace(model, primary=replace(model.primary, r_ac_ohm=0.8)))
    first = result.iloc[0]
    assert first.measured_input_w == pytest.approx(0.8)
    assert first.measured_output_w == pytest.approx(0.08)
    assert first.measured_efficiency_pct == pytest.approx(10)
    assert first.u_output_w == pytest.approx(0.08*0.01*np.sqrt(2))
    assert first.theory_efficiency_pct != first.calibrated_efficiency_pct
    pair = pd.concat([result, result])
    grouped = summarize(pair)
    assert len(grouped) == 1
    assert grouped.iloc[0].u_output_w == pytest.approx(first.u_output_w/np.sqrt(2))
    score = scores(grouped, "efficiency_pct")
    assert set(score.prediction) == {"theory", "calibrated"}
    assert score.iloc[0].mae == pytest.approx(abs(first.theory_efficiency_pct - 10))
    assert np.isnan(score.iloc[0].r_squared)


def test_observation_voltage_takes_precedence_over_sidebar_zvs(model):
    zvs = replace(model, zvs_input_v_dc=7, source_v_rms=None, conversion=Conversion(0.9, 0.8, 0.35))
    for boundary in ("ac_link", "dc_to_dc"):
        frame = read_measurements(fixture_csv(boundary=boundary, equivalent_ac_load_ohm=2,
                                              source_ac_v_rms=0.3))
        direct = replace(model, conversion=zvs.conversion)
        assert compare(frame, zvs).iloc[0].theory_output_w == compare(frame, direct).iloc[0].theory_output_w


def test_separate_boundaries_and_characterized_driver(model):
    frame = read_measurements(fixture_csv(boundary="dc_to_dc", input_pf=None, equivalent_ac_load_ohm=2))
    first = compare(frame, model).iloc[0]
    assert first.measured_efficiency_pct == pytest.approx(8)
    assert np.isnan(first.theory_efficiency_pct)
    calibrated = replace(model, conversion=Conversion(0.9, 0.8, 0.35))
    dc = compare(frame, model, calibrated).iloc[0]
    ac_frame = read_measurements(fixture_csv(vin_v=0.7))
    ac = compare(ac_frame, model).iloc[0]
    assert dc.calibrated_input_w == pytest.approx(ac.theory_input_w/0.9)
    assert dc.calibrated_output_w == pytest.approx(ac.theory_output_w*0.8)
    assert dc.calibrated_efficiency_pct == pytest.approx(ac.theory_efficiency_pct*0.72)
    assert len(summarize(pd.concat([compare(frame, model), compare(ac_frame, model)]))) == 2


def test_repeats_and_incomplete_instrument_uncertainty(model):
    frames = [read_measurements(fixture_csv(setpoint="A", vin_v=v, u_iout_a=None, iout_a=i))
              for v, i in [(2, 0.2), (2.01, 0.22)]]
    group = summarize(compare(pd.concat(frames), model)).iloc[0]
    assert group.repeats == 2 and group.error_basis_output_w == "repeat SEM only"
    assert group.u_output_w == pytest.approx(0.004)
    second = summarize(compare(frames[0], model)).iloc[0]
    assert np.isnan(second.u_output_w)


@pytest.mark.parametrize("changes", [dict(input_pf=None), dict(distance_m=-0.1), dict(u_iin_a=-1),
                                     dict(frequency_hz="bad"), dict(boundary="unknown")])
def test_bad_csv(changes):
    with pytest.raises(ValueError):
        read_measurements(fixture_csv(**changes))
