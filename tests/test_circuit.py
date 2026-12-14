from dataclasses import replace

import numpy as np
import pytest

from config.model import Conversion, load_model, read_config

from physics.circuit import impedance, resonance_hz, solve


def test_isolated_resonance(model):
    assert resonance_hz(model.primary) == pytest.approx(33000)
    assert impedance(model.primary, resonance_hz(model.primary)).imag == pytest.approx(0, abs=1e-12)


def test_zvs_and_direct_source_give_the_same_phasors_and_power(model):
    from physics.power import powers

    dc = replace(model, source_v_rms=None, zvs_input_v_dc=2.5, conversion=Conversion(source_rms_per_dc_v=0.4))
    for drive in (model, dc):
        assert drive.link_v_rms == pytest.approx(1.0)
    m = 4e-6
    assert solve(dc, m) == solve(model, m)
    assert powers(dc, solve(dc, m)) == powers(model, solve(model, m))
    doc = read_config()
    del doc["source_v_rms"]
    doc.update(zvs_input_v_dc=2.5, conversion={"source_rms_per_dc_v": 0.4})
    assert load_model(doc).link_v_rms == 1
    with pytest.raises(ValueError, match="exactly one"):
        load_model({**doc, "source_v_rms": 1})
    with pytest.raises(ValueError, match="gain"):
        load_model({**doc, "conversion": {}})
    with pytest.raises(ValueError, match="nonnegative"):
        load_model({**doc, "zvs_input_v_dc": -2})


def test_matrix_equations(model):
    model = replace(model, frequency_hz=28000)
    mutual = -5e-6
    p = solve(model, mutual)
    off = 2j * np.pi * model.frequency_hz * mutual
    assert p.z1 * p.i1 + off * p.i2 == pytest.approx(model.source_v_rms)
    assert abs(off * p.i1 + p.z2 * p.i2) < 1e-12
    assert p.zin == pytest.approx(model.source_v_rms / p.i1)
    assert p.vload == pytest.approx(model.load_ohm * p.i2)


def test_energy_passivity_and_zero_coupling(model):
    from physics.power import phase_deg, powers

    for f in (1000, 33000, 80000):
        for m in (-21e-6, 0, 12e-6):
            operating = replace(model, frequency_hz=f)
            p = solve(operating, m)
            w = powers(operating, p)
            assert w["input_w"] == pytest.approx(w["output_w"] + w["loss1_w"] + w["loss2_w"])
            assert 0 <= w["efficiency_pct"] <= 100
            if m == 0:
                assert w["output_w"] == 0
                assert np.isnan(phase_deg(p.i2))


def test_voltage_scaling_and_undriven_link(model):
    from physics.power import powers

    m = 1e-5
    p = solve(model, m)
    double = replace(model, source_v_rms=2 * model.source_v_rms)
    q = solve(double, m)
    a, b = powers(model, p), powers(double, q)
    assert q.i1 == pytest.approx(2*p.i1)
    assert q.i2 == pytest.approx(2*p.i2)
    assert b["output_w"] == pytest.approx(4*a["output_w"])
    assert b["efficiency_pct"] == pytest.approx(a["efficiency_pct"])
    off = replace(model, source_v_rms=0)
    assert np.isnan(powers(off, solve(off, m))["efficiency_pct"])
