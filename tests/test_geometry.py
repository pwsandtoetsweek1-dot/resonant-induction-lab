from dataclasses import replace

import numpy as np
import pytest

from config.model import Coil, Pose
from physics.geometry import (FluxSurfaceError, GeometryError, circle, frame, segments,
                             validate_flux_disks, validate_pair, wire_distance)


def test_closed_oriented_loops(model):
    pose = Pose(0.3, 0.02, -0.07, 0.6, 1.1)
    centre, axes = frame(pose)
    points = circle(0.2, np.arange(7.), pose)
    assert np.allclose((points - centre) @ axes[:, 2], 0)
    assert np.allclose(np.linalg.norm(points - centre, axis=1), 0.2)
    assert np.allclose(wire_distance(points, model.rx, pose), 0)
    mid, dl = segments(model.rx, pose, 64)
    assert mid.shape == dl.shape == (384, 3)
    assert np.allclose(dl.sum(axis=0), 0)


def test_intersections_and_clear_tilt(model):
    # The tilted outer turn passes through a known point on the outer TX turn.
    for pose in (Pose(), Pose(0.001), Pose(0, 0.2, -0.2, 0.83, 0)):
        with pytest.raises(GeometryError):
            validate_pair(model.tx, model.rx, pose)
    validate_pair(model.tx, model.rx, replace(model.pose, tilt_rad=1.3, x_m=0.6))


def test_disk_crossing_is_separate_from_wire_collision():
    tx, rx = Coil((0.05,), 0.001), Coil((0.2,), 0.001)
    pose = Pose(tilt_rad=np.pi / 2)
    validate_pair(tx, rx, pose)
    with pytest.raises(FluxSurfaceError):
        validate_flux_disks(tx, rx, pose)
