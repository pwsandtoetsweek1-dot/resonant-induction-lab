"""Planar circular windings in a common right-handed Cartesian frame."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from config.model import Coil, Pose, count


class GeometryError(ValueError):
    """The finite wire envelopes touch, overlap or cannot be resolved as separate."""


class FluxSurfaceError(ValueError):
    """A flat integration surface meets the source wire."""


def frame(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """Columns are local x, y and normal after Rz(azimuth) Ry(tilt)."""
    ct, st = np.cos(pose.tilt_rad), np.sin(pose.tilt_rad)
    ca, sa = np.cos(pose.azimuth_rad), np.sin(pose.azimuth_rad)
    axes = np.array([[ca * ct, -sa, ca * st], [sa * ct, ca, sa * st], [-st, 0, ct]])
    return np.array([pose.x_m, pose.y_m, pose.distance_m]), axes


def circle(radius: float, angles: np.ndarray, pose: Pose = Pose()) -> np.ndarray:
    """r(t) = centre + radius [u cos(t) + v sin(t)]."""
    centre, axes = frame(pose)
    return centre + radius * (np.cos(angles)[..., None] * axes[:, 0]
                              + np.sin(angles)[..., None] * axes[:, 1])


@lru_cache(maxsize=64)
def segments(coil: Coil, pose: Pose, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Midpoints and oriented chords of inscribed regular polygons, in metres."""
    count(n, "segments per turn", 8)
    angles = 2 * np.pi * np.arange(n) / n
    vertices = np.stack([circle(r, angles, pose) for r in coil.radii_m])
    ends = np.roll(vertices, -1, axis=1)
    mid = ((vertices + ends) / 2).reshape(-1, 3)
    dl = (ends - vertices).reshape(-1, 3)
    mid.setflags(write=False)
    dl.setflags(write=False)
    return mid, dl


def wire_distance(points: np.ndarray, coil: Coil, pose: Pose = Pose()) -> np.ndarray:
    """Shortest distance from each point to any smooth circular centreline."""
    centre, axes = frame(pose)
    local = (points - centre) @ axes
    rho = np.hypot(local[..., 0], local[..., 1])
    radial_gap = np.min(np.abs(rho[..., None] - np.array(coil.radii_m)), axis=-1)
    return np.hypot(radial_gap, local[..., 2])


def _may_touch(radius: float, distance_at, clearance: float) -> bool:
    """Certify clear arcs using the distance function's unit Lipschitz bound."""
    half_angle = np.pi / 16
    angles = np.arange(16) * 2 * half_angle + half_angle
    while angles.size:
        distance = distance_at(angles)
        if np.any(distance <= clearance):
            return True
        # The distance to any fixed set can change by at most the arc travelled.
        possible = angles[distance - radius * half_angle <= clearance]
        if possible.size and radius * half_angle < 1e-9:
            return True  # unresolved contact within a nanometre
        half_angle /= 2
        angles = np.concatenate((possible - half_angle, possible + half_angle))
    return False


@lru_cache(maxsize=512)
def validate_pair(tx: Coil, rx: Coil, pose: Pose) -> None:
    """Exclude actual wire envelopes, while permitting clear wires in crossing planes."""
    clearance = (tx.wire_diameter_m + rx.wire_diameter_m) / 2
    if pose.distance_m - max(rx.radii_m) * abs(np.sin(pose.tilt_rad)) > clearance:
        return
    if abs(np.sin(pose.tilt_rad)) < 1e-14:
        offset = np.hypot(pose.x_m, pose.y_m)
        for a in tx.radii_m:
            for b in rx.radii_m:
                gap = max(offset - a - b, abs(a - b) - offset, 0)
                if np.hypot(gap, pose.distance_m) <= clearance + 1e-12:
                    raise GeometryError("Transmitter and receiver wires touch or overlap.")
        return
    for radius in rx.radii_m:
        def distance_at(angles):
            return wire_distance(circle(radius, angles, pose), tx)
        if _may_touch(radius, distance_at, clearance):
            raise GeometryError("Transmitter and receiver wire clearance is insufficient.")


def validate_flux_disks(tx: Coil, rx: Coil, pose: Pose) -> None:
    """The flat-disk flux quadrature requires an uninterrupted source-free surface."""
    validate_pair(tx, rx, pose)
    largest = max(rx.radii_m)
    if pose.distance_m - largest * abs(np.sin(pose.tilt_rad)) > tx.wire_diameter_m / 2:
        return
    centre, axes = frame(pose)
    for radius in tx.radii_m:
        def distance_at(angles):
            local = (circle(radius, angles) - centre) @ axes
            radial_gap = np.maximum(0, np.hypot(local[:, 0], local[:, 1]) - largest)
            return np.hypot(radial_gap, local[:, 2])
        if _may_touch(radius, distance_at, tx.wire_diameter_m / 2):
            raise FluxSurfaceError("A receiver disk crosses source wire. Use the Neumann integral.")
