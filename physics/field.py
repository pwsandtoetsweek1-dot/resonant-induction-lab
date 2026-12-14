"""Magnetoquasistatic transmitter fields. Current and field use the same amplitude convention."""
from __future__ import annotations

import numpy as np
from scipy.constants import mu_0

from config.model import Coil, Pose, finite, positive
from physics.geometry import segments, wire_distance

MU_OVER_4PI = mu_0 / (4 * np.pi)


def axial_field(coil: Coil, z_m: np.ndarray | float, current_a: float) -> np.ndarray:
    """Exact axial component of B for concentric filamentary turns of unequal radii."""
    finite(current_a, "current")
    z = np.asarray(z_m, dtype=float)
    if not np.all(np.isfinite(z)):
        raise ValueError("Axis positions must be finite.")
    radii = np.array(coil.radii_m)
    return mu_0 * current_a / 2 * np.sum(radii**2 / (radii**2 + z[..., None]**2)**1.5, axis=-1)


def instantaneous(phasor_rms: complex, frequency_hz: float, time_s: np.ndarray) -> np.ndarray:
    """RMS cosine-reference phasor to an instantaneous sinusoid, including phase."""
    omega = 2 * np.pi * positive(frequency_hz, "frequency")
    return np.sqrt(2) * np.real(phasor_rms * np.exp(1j * omega * np.asarray(time_s)))


def biot_savart(coil: Coil, points_m: np.ndarray, current_a: float, n: int,
                pose: Pose = Pose()) -> np.ndarray:
    """Sum dl × R / |R|³ at one or more points. Reject points inside source copper."""
    points = np.asarray(points_m, dtype=float)
    if points.ndim < 1 or points.shape[-1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("Field points must be finite Cartesian triples.")
    finite(current_a, "current")
    mid, dl = segments(coil, pose, n)
    flat = points.reshape(-1, 3)
    if np.any(wire_distance(flat, coil, pose) <= coil.wire_diameter_m / 2):
        raise ValueError("Filament field is undefined inside the source wire envelope.")
    fields = np.empty_like(flat)
    block = max(1, 65536 // len(dl))
    for start in range(0, len(flat), block):
        displacement = flat[start:start + block, None, :] - mid
        squared = np.einsum("ijk,ijk->ij", displacement, displacement)
        if np.any(squared == 0):
            raise ValueError("Field point coincides with a segment midpoint. Refine the mesh.")
        weighted = displacement * (squared**-1.5)[..., None]
        fields[start:start + block] = np.cross(dl, weighted).sum(axis=1)
    return (MU_OVER_4PI * current_a * fields).reshape(points.shape)
