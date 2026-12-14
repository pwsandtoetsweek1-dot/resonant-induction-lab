"""Mutual inductance from two independent quadratures; coil self fields are excluded."""
from __future__ import annotations

from functools import lru_cache
from math import remainder

import numpy as np
from scipy.spatial.distance import cdist

from config.model import Coil, Pose, count, finite, positive
from physics.field import MU_OVER_4PI, biot_savart
from physics.geometry import frame, segments, validate_flux_disks, validate_pair


@lru_cache(maxsize=1024)
def neumann(tx: Coil, rx: Coil, pose: Pose, n: int) -> float:
    """Double midpoint line integral. Chord orientations determine the sign of M."""
    validate_pair(tx, rx, pose)
    a, da = segments(tx, Pose(), n)
    b, db = segments(rx, pose, n)
    if abs(remainder(pose.tilt_rad, np.pi)) == np.pi / 2:
        # A vertical disk containing the TX axis has zero normal field. A vertical
        # disk centred in the TX plane has equal and opposite flux in its two halves.
        normal_offset = pose.x_m*np.cos(pose.azimuth_rad) + pose.y_m*np.sin(pose.azimuth_rad)
        rounding = 4*np.finfo(float).eps*np.hypot(pose.x_m, pose.y_m)
        if pose.distance_m == 0 or abs(normal_offset) <= rounding:
            return 0.0
    multiplicity = 1
    if pose.tilt_rad == 0 and pose.x_m == 0 and pose.y_m == 0:
        # All n primary segments on a given turn see identical sums by rotational symmetry.
        a, da = a[::n], da[::n]
        multiplicity = n
    total = 0.0
    block = max(1, 131072 // len(b))
    for start in range(0, len(a), block):
        distance = cdist(a[start:start + block], b)
        if np.any(distance == 0):
            raise ValueError("Neumann midpoints coincide. Increase the segment count.")
        dot = np.einsum("ic,jc->ij", da[start:start + block], db)
        total += np.sum(dot / distance)
    return float(MU_OVER_4PI * multiplicity * total)


@lru_cache(maxsize=32)
def flux_per_amp(tx: Coil, rx: Coil, pose: Pose, n: int, radial_order: int = 8,
                 azimuth_points: int = 48) -> tuple[float, ...]:
    """Flux of B for 1 A through each oriented receiver disk, in Wb/A."""
    validate_flux_disks(tx, rx, pose)
    count(radial_order, "radial order", 2)
    count(azimuth_points, "azimuth samples", 8)
    nodes, weights = np.polynomial.legendre.leggauss(radial_order)
    phi = (np.arange(azimuth_points) + 0.5) * 2 * np.pi / azimuth_points
    centre, axes = frame(pose)
    radial_unit = np.cos(phi)[:, None] * axes[:, 0] + np.sin(phi)[:, None] * axes[:, 1]
    # Integrate each annulus once; cumulative sums give every nested disk flux.
    cumulative = {}
    inner, total = 0.0, 0.0
    for outer in sorted(rx.radii_m):
        half = (outer - inner) / 2
        radius = (outer + inner) / 2 + half * nodes
        points = centre + radius[:, None, None] * radial_unit
        normal_field = biot_savart(tx, points, 1.0, n) @ axes[:, 2]
        total += np.sum(weights * half * radius * normal_field.mean(axis=1)) * 2 * np.pi
        cumulative[outer] = float(total)
        inner = outer
    return tuple(cumulative[r] for r in rx.radii_m)


def coupling(mutual_h: float, l1_h: float, l2_h: float) -> float:
    """Signed k. An invalid pair of inductances is a model error."""
    k = finite(mutual_h, "M") / np.sqrt(positive(l1_h, "L1") * positive(l2_h, "L2"))
    if abs(k) > 1:
        raise ValueError(f"|k| = {abs(k):.6g} exceeds 1. Check L1, L2, dimensions and mesh convergence.")
    return float(k)
