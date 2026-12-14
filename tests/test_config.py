from dataclasses import replace
from math import pi

import pytest

from config.model import Coil, Resonator, load_model, read_config


def test_example_and_copper_estimate(model):
    assert len(model.tx.radii_m) == 6
    assert model.tx.length_m == pytest.approx(sum(model.tx.radii_m) * 2 * pi)
    assert model.tx.dc_resistance(model.resistivity_ohm_m) == pytest.approx(0.157248)


def test_invalid_inputs(model):
    for changes in ({"frequency_hz": 0}, {"source_v_rms": -1}, {"segments": 3},
                    {"load_ohm": float("nan")}):
        with pytest.raises(ValueError):
            replace(model, **changes)
    with pytest.raises(ValueError):
        Coil((0.2, 0.2002), 0.001)
    with pytest.raises(ValueError):
        load_model({**read_config(), "primary": {}})


def test_resistance_table():
    r = Resonator(1e-4, 1e-6, 0.3, ((1000, 0.4), (3000, 0.8)))
    assert r.resistance(2000) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        r.resistance(4000)
