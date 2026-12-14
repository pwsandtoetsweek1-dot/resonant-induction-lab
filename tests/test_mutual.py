from dataclasses import replace

import numpy as np
import pytest

from config.model import Coil, Pose
from physics.mutual import coupling, flux_per_amp, neumann


def test_reciprocity_and_sign():
    a, b = Coil((0.18, 0.2), 0.001), Coil((0.13,), 0.001)
    # A rigid rotation and translation can put either coil at the origin.
    # For tilted coils rotated about y, use an additional 180° rotation about x
    # to put the former TX at positive z; both reference normals reverse together.
    pose = Pose(0.23, 0.035, 0.02, 0.31)
    from physics.geometry import frame
    centre, axes = frame(pose)
    inverse_centre = -axes.T @ centre
    inverse = Pose(-inverse_centre[2], inverse_centre[0], -inverse_centre[1], pose.tilt_rad)
    assert neumann(a, b, pose, 96) == pytest.approx(neumann(b, a, inverse, 96), rel=1e-12)
    upright = Pose(0.2)
    assert neumann(a, b, replace(upright, tilt_rad=np.pi), 64) == pytest.approx(-neumann(a, b, upright, 64))


def test_flux_integral_agrees_and_neumann_converges(model):
    pose = replace(model.pose, tilt_rad=0.25, x_m=0.025)
    values = [neumann(model.tx, model.rx, pose, n) for n in (24, 48, 96)]
    assert abs(values[2]-values[1]) < 0.35 * abs(values[1]-values[0])
    flux = flux_per_amp(model.tx, model.rx, pose, 96)
    assert len(flux) == len(model.rx.radii_m)
    assert sum(flux) == pytest.approx(values[-1], rel=0.002)
    assert abs(coupling(values[-1], model.primary.l_h, model.secondary.l_h)) < 1


def test_invalid_coupling_is_reported():
    with pytest.raises(ValueError, match="exceeds 1"):
        coupling(2e-6, 1e-6, 1e-6)


def test_one_turn_against_coaxial_elliptic_integral():
    from scipy.constants import mu_0
    from scipy.special import ellipe, ellipk

    a, b, d = 0.19, 0.14, 0.09
    m = 4*a*b / ((a+b)**2 + d**2)
    exact = mu_0*np.sqrt(a*b/m) * ((2-m)*ellipk(m) - 2*ellipe(m))
    tx, rx = Coil((a,), 0.001), Coil((b,), 0.001)
    approximations = [neumann(tx, rx, Pose(d), n) for n in (32, 64, 128, 256)]
    assert np.all(np.diff(np.abs(approximations-exact)) < 0)
    assert approximations[-1] == pytest.approx(exact, rel=0.0001)
