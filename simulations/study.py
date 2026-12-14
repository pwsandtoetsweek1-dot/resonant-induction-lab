"""Operating points, single-variable experiments and numerical refinement studies."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from config.model import Coil, Model, finite
from physics.circuit import optimal_resistances, resonance_hz, solve
from physics.field import axial_field, biot_savart
from physics.geometry import FluxSurfaceError, wire_distance
from physics.mutual import coupling, flux_per_amp, neumann
from physics.power import phase_deg, powers

AXES = {
    "distance_m": "Axial centre separation (m)", "frequency_hz": "Operating frequency (Hz)",
    "angle_deg": "Receiver tilt (°)", "source_v_rms": "AC source voltage (V RMS)",
    "zvs_input_v_dc": "ZVS driver supply voltage (V DC)",
    "mismatch_pct": "RX isolated resonance offset from TX (%)",
}
OPTIMAL_LOADS = {
    "load_for_max_efficiency_ohm": "AC load for maximum link efficiency (Ω)",
    "load_for_max_power_ohm": "AC load for maximum received power (Ω)",
}
QUANTITIES = {
    "efficiency_pct": "AC link efficiency (%)", "output_w": "AC load power (W)",
    "mutual_h": "Signed mutual inductance (H)", "coupling": "Signed coupling coefficient (1)",
    "centre_b_rms_t": "TX field magnitude at RX centre (T RMS)",
    "centre_b_per_a": "TX field magnitude at RX centre per ampere (T/A)",
    "outer_flux_wb": "Outer RX turn flux, relative to TX current (Wb RMS, signed)",
    "linkage_wb_turn": "RX flux linkage, relative to TX current (Wb·turn RMS, signed)",
    "i1_a_rms": "TX current (A RMS)", "i2_a_rms": "RX current (A RMS)",
    "vload_v_rms": "Equivalent load voltage (V RMS)", "zin_ohm": "Input |Z| (Ω)",
    "z1_ohm": "Primary branch |Z₁| (Ω)", "z2_ohm": "Loaded secondary |Z₂| (Ω)",
    "zin_real_ohm": "Input resistance (Ω)", "zin_imag_ohm": "Input reactance (Ω)",
    "i1_phase_deg": "TX current relative to source (°)", "i2_phase_deg": "RX current relative to source (°)",
    "i2_i1_phase_deg": "RX current relative to TX current (°)",
    "vload_phase_deg": "Load voltage relative to source (°)", "input_w": "Real AC input power (W)",
    "loss1_w": "Primary branch loss (W)", "loss2_w": "Secondary branch loss (W)",
    "balance_w": "Power balance residual (W)",
    "link_v_rms": "AC link source voltage (V RMS)",
    **OPTIMAL_LOADS,
}


@lru_cache(maxsize=512)
def _centre_field(coil, pose, segments):
    point = np.array([pose.x_m, pose.y_m, pose.distance_m])
    if wire_distance(point, coil) <= coil.wire_diameter_m / 2:
        return np.nan
    return float(np.linalg.norm(biot_savart(coil, point, 1, segments)))


def operating_point(model: Model) -> dict[str, float | str]:
    """Signed linkage and flux are TX contributions, expressed relative to I1."""
    m = neumann(model.tx, model.rx, model.pose, model.segments)
    p = solve(model, m)
    centre = _centre_field(model.tx, model.pose, model.segments)
    outer = Coil((max(model.rx.radii_m),), model.rx.wire_diameter_m)
    m_outer = neumann(model.tx, outer, model.pose, model.segments)
    power_load, efficiency_load = optimal_resistances(model, m)
    optimum_status = "ok"
    if model.link_v_rms == 0:
        optimum_status = "Zero excitation. No unique optimal load."
    elif m == 0:
        optimum_status = "Zero coupling. Every positive load receives zero power."
    return {
        "link_v_rms": model.link_v_rms,
        "zvs_input_v_dc": model.zvs_input_v_dc if model.zvs_input_v_dc is not None else np.nan,
        "load_for_max_power_ohm": power_load, "load_for_max_efficiency_ohm": efficiency_load,
        "load_optimum_status": optimum_status,
        "mutual_h": m, "coupling": coupling(m, model.primary.l_h, model.secondary.l_h),
        "centre_b_rms_t": centre * abs(p.i1), "centre_b_per_a": centre,
        "outer_flux_wb": m_outer * abs(p.i1), "linkage_wb_turn": m * abs(p.i1),
        "i1_a_rms": abs(p.i1), "i2_a_rms": abs(p.i2), "vload_v_rms": abs(p.vload),
        "zin_ohm": abs(p.zin), "z1_ohm": abs(p.z1), "z2_ohm": abs(p.z2),
        "zin_real_ohm": p.zin.real, "zin_imag_ohm": p.zin.imag,
        "i1_phase_deg": phase_deg(p.i1), "i2_phase_deg": phase_deg(p.i2),
        "i2_i1_phase_deg": phase_deg(p.i2 * p.i1.conjugate()), "vload_phase_deg": phase_deg(p.vload),
        **powers(model, p),
    }


def varied(model: Model, axis: str, value: float) -> Model:
    """Map plotting controls to SI inputs. Mismatch changes only C2 at fixed L2."""
    finite(value, axis)
    if axis == "angle_deg":
        return replace(model, pose=replace(model.pose, tilt_rad=np.deg2rad(value)))
    if axis == "distance_m":
        return replace(model, pose=replace(model.pose, distance_m=value))
    if axis == "mismatch_pct":
        if value <= -100:
            raise ValueError("Isolated RX frequency must remain positive.")
        target = resonance_hz(model.primary) * (1 + value / 100)
        c2 = 1 / ((2*np.pi*target)**2 * model.secondary.l_h)
        return replace(model, secondary=replace(model.secondary, c_f=c2))
    if axis == "source_v_rms":
        return replace(model, source_v_rms=value, zvs_input_v_dc=None)
    if axis == "zvs_input_v_dc":
        return replace(model, zvs_input_v_dc=value, source_v_rms=None)
    if axis == "frequency_hz":
        return replace(model, frequency_hz=value)
    raise ValueError(f"Unknown sweep axis {axis}.")


def _row(model: Model, changes: dict[str, float]) -> dict:
    try:
        for axis, value in changes.items():
            model = varied(model, axis, value)
        return {**changes, **operating_point(model), "status": "ok"}
    except ValueError as error:
        return {**changes, **dict.fromkeys(QUANTITIES, np.nan), "status": str(error),
                "load_optimum_status": str(error)}


def sweep(model: Model, axis: str, values: np.ndarray) -> pd.DataFrame:
    if axis not in AXES:
        raise ValueError(f"Unknown sweep axis {axis}.")
    rows = pd.DataFrame([_row(model, {axis: v}) for v in values])
    if axis == "angle_deg":
        reference = _row(model, {"angle_deg": 0.0})
        rows["cosine_mutual_h"] = reference["mutual_h"] * np.cos(np.deg2rad(rows[axis]))
    return rows


def power_peaks(frame: pd.DataFrame) -> pd.DataFrame:
    """Interior sampled power maxima, prominence ≥1% of the largest valid power."""
    valid = frame["status"].eq("ok") & frame["output_w"].notna()
    matches = []
    if valid.any():
        prominence = 0.01 * frame.loc[valid, "output_w"].max()
        for _, run in frame[valid].groupby((~valid).cumsum()[valid]):
            locations, _ = find_peaks(run.output_w, prominence=prominence)
            matches.extend(run.index[locations])
    return frame.loc[matches, ["frequency_hz", "output_w"]]


def convergence(model: Model, counts: list[int], radial_order: int = 8,
                azimuth_points: int = 48) -> pd.DataFrame:
    """Fixed test point on TX axis; compare both M estimates at the actual RX pose."""
    z = model.pose.distance_m
    exact = float(axial_field(model.tx, z, 1))
    rows = []
    for n in counts:
        b = biot_savart(model.tx, [0, 0, z], 1, n)[2]
        m = neumann(model.tx, model.rx, model.pose, n)
        status = "ok"
        try:
            flux_m = sum(flux_per_amp(model.tx, model.rx, model.pose, n, radial_order, azimuth_points))
        except FluxSurfaceError as error:
            status, flux_m = str(error), np.nan
        rows.append({"segments": n, "axis_exact_t_per_a": exact, "axis_numeric_t_per_a": b,
                     "axis_relative_error": abs(b/exact - 1), "neumann_h": m, "flux_h": flux_m,
                     "flux_minus_neumann_h": flux_m - m, "status": status})
    result = pd.DataFrame(rows)
    result["neumann_change_h"] = result.neumann_h.diff()
    return result


MAPS = {
    "Distance × frequency": ("distance_m", "frequency_hz"),
    "Distance × angle": ("distance_m", "angle_deg"),
    "Frequency × angle": ("frequency_hz", "angle_deg"),
    "Resonance mismatch × frequency": ("mismatch_pct", "frequency_hz"),
}


def grid(model: Model, axes: tuple[str, str], x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Long-form grid. Cached geometry is reused across electrical operating points."""
    if axes not in MAPS.values():
        raise ValueError("Choose one of the four defined parameter maps.")
    return pd.DataFrame([_row(model, {axes[0]: xv, axes[1]: yv}) for yv in y for xv in x])
