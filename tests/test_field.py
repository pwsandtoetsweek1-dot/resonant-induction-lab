import numpy as np
import pytest
from scipy.constants import mu_0

from config.model import Coil
from physics.field import axial_field, instantaneous


def test_axis_and_time_convention():
    loop = Coil((0.2,), 0.001)
    assert axial_field(loop, 0, 3) == pytest.approx(mu_0 * 3 / 0.4)
    t = np.arange(1000) / 1000 / 33000
    current = instantaneous(1 + 1j, 33000, t)
    assert np.mean(current**2)**0.5 == pytest.approx(np.sqrt(2))
    assert max(current) == pytest.approx(2)


def test_segment_refinement_against_exact_field(model):
    from physics.field import biot_savart

    z = np.array([0, 0.05, 0.2, 0.6])
    points = np.column_stack((0*z, 0*z, z))
    exact = axial_field(model.tx, z, 1)
    errors = []
    for n in (16, 32, 64, 128):
        b = biot_savart(model.tx, points, 1, n)
        assert np.allclose(b[:, :2], 0, atol=1e-18)
        errors.append(max(abs(b[:, 2] / exact - 1)))
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 0.0006
    with pytest.raises(ValueError):
        biot_savart(model.tx, [0.2, 0, 0], 1, 64)
