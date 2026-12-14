"""Import observations, propagate standard uncertainties and compare like power boundaries."""
from __future__ import annotations

from dataclasses import replace
from typing import IO

import numpy as np
import pandas as pd

from config.model import Model
from simulations.study import operating_point, varied

CONTROLS = ["distance_m", "angle_deg", "frequency_hz", "load_ohm"]
READINGS = ["vin_v", "iin_a", "vout_v", "iout_a"]
REQUIRED = ["boundary", *CONTROLS, *READINGS]
OPTIONAL = ["input_pf", "source_ac_v_rms", "equivalent_ac_load_ohm", "x_m", "y_m", "mismatch_pct"]
UNCERTAINTIES = ["u_"+k for k in CONTROLS + READINGS + ["input_pf"]]
METRICS = {"input_w": "Real input power (W)", "output_w": "Useful output power (W)",
           "efficiency_pct": "Efficiency (%)"}


def read_measurements(source: IO | str) -> pd.DataFrame:
    """Reject malformed observations; no empty cells are silently assigned readings."""
    frame = pd.read_csv(source, dtype={"setpoint": "string", "repeat_id": "string"})
    missing = set(REQUIRED) - set(frame)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("The template has no measurement rows.")
    frame["boundary"] = frame["boundary"].astype(str).str.strip().str.lower()
    if not frame.boundary.isin(["ac_link", "dc_to_dc"]).all():
        raise ValueError("boundary must be ac_link or dc_to_dc.")
    for key in CONTROLS + READINGS + OPTIONAL + UNCERTAINTIES:
        if key not in frame:
            frame[key] = np.nan
        original = frame[key]
        numeric = pd.to_numeric(original, errors="coerce")
        if (original.notna() & ~np.isfinite(numeric)).any() or (key in REQUIRED and numeric.isna().any()):
            raise ValueError(f"Column {key} has a missing or invalid numeric value.")
        frame[key] = numeric
    for key in ["distance_m", *READINGS, "source_ac_v_rms", *UNCERTAINTIES]:
        if (frame[key] < 0).any():
            raise ValueError(f"{key} must be nonnegative.")
    for key in ["frequency_hz", "load_ohm", "equivalent_ac_load_ohm"]:
        if (frame[key] <= 0).any():
            raise ValueError(f"{key} must be positive.")
    if (frame.mismatch_pct <= -100).any():
        raise ValueError("mismatch_pct must exceed -100.")
    if ((frame.input_pf < 0) | (frame.input_pf > 1)).any():
        raise ValueError("input_pf must be between 0 and 1.")
    if frame.loc[frame.boundary == "ac_link", "input_pf"].isna().any():
        raise ValueError("AC link rows need input_pf for real input power.")
    return frame


def observed(row: pd.Series) -> dict[str, float]:
    """First-order propagation for independent readings; blanks mean uncertainty unknown."""
    ac = row.boundary == "ac_link"
    pf = row.input_pf if ac else 1.0
    pin, out = row.vin_v * row.iin_a * pf, row.vout_v * row.iout_a
    u_input = np.hypot(row.iin_a * pf * row.u_vin_v, row.vin_v * pf * row.u_iin_a)
    if ac:
        u_input = np.hypot(u_input, row.vin_v * row.iin_a * row.u_input_pf)
    u_output = np.hypot(row.iout_a * row.u_vout_v, row.vout_v * row.u_iout_a)
    eta = 100*out/pin if pin > 0 else np.nan
    u_eta = 100*np.hypot(u_output / pin, out*u_input / pin**2) if pin > 0 else np.nan
    return {"measured_input_w": pin, "measured_output_w": out, "measured_efficiency_pct": eta,
            "u_input_w": u_input, "u_output_w": u_output, "u_efficiency_pct": u_eta}


def predicted(model: Model, row: pd.Series, label: str) -> dict:
    """Predict at each actual run's settings. DC conversion requires independent factors."""
    result = {label+"_"+k: np.nan for k in METRICS}
    try:
        dc = row.boundary == "dc_to_dc"
        v_ac, load = row.vin_v, row.load_ohm
        if dc:
            load = row.equivalent_ac_load_ohm
            if pd.isna(load):
                raise ValueError("DC prediction requires an equivalent AC load.")
            v_ac = row.source_ac_v_rms
            if pd.isna(v_ac):
                v_ac = model.conversion.ac_voltage(row.vin_v)
            if model.conversion.driver_efficiency is None or model.conversion.rectifier_efficiency is None:
                raise ValueError("DC prediction requires driver and rectifier efficiency factors.")
        pose = replace(model.pose, distance_m=row.distance_m, tilt_rad=np.deg2rad(row.angle_deg),
                       x_m=model.pose.x_m if pd.isna(row.x_m) else row.x_m,
                       y_m=model.pose.y_m if pd.isna(row.y_m) else row.y_m)
        actual = replace(model, pose=pose, frequency_hz=row.frequency_hz, source_v_rms=v_ac,
                         zvs_input_v_dc=None, load_ohm=load)
        if pd.notna(row.mismatch_pct):
            actual = varied(actual, "mismatch_pct", row.mismatch_pct)
        point = operating_point(actual)
        pin, out = point["input_w"], point["output_w"]
        if dc:
            pin /= model.conversion.driver_efficiency
            out *= model.conversion.rectifier_efficiency
        result.update({label+"_input_w": pin, label+"_output_w": out,
                       label+"_efficiency_pct": 100*out/pin if pin > 0 else np.nan,
                       label+"_status": "ok"})
    except ValueError as error:
        result[label+"_status"] = str(error)
    return result


def compare(frame: pd.DataFrame, theory: Model, calibrated: Model | None = None) -> pd.DataFrame:
    """Preserve raw rows and distinguish observations from both kinds of predictions."""
    records = []
    for _, row in frame.iterrows():
        record = {**row.to_dict(), **observed(row), **predicted(theory, row, "theory")}
        if calibrated is not None:
            record.update(predicted(calibrated, row, "calibrated"))
        records.append(record)
    return pd.DataFrame(records)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per setpoint. Never pool different boundaries, tunings, poses or loads."""
    keys = ["boundary", *CONTROLS, "x_m", "y_m", "mismatch_pct", "equivalent_ac_load_ohm"]
    data = rows.copy()
    # With a named setpoint, logged voltage scatter can be part of a repeat.
    # Otherwise require identical excitation to combine observations.
    explicit = data.get("setpoint", pd.Series(pd.NA, index=data.index)).notna()
    data["_group"] = data.get("setpoint", pd.Series(pd.NA, index=data.index))
    data["_vin_key"] = data.vin_v.where(~explicit)
    data["_ac_key"] = data.source_ac_v_rms.where(~explicit)
    records = []
    for _, group in data.groupby(keys + ["_group", "_vin_key", "_ac_key"], dropna=False, sort=False):
        first = group.iloc[0]
        record = {key: first[key] for key in keys}
        record.update(setpoint=first["_group"], repeats=len(group), vin_v=group.vin_v.mean())
        for key in CONTROLS:
            uncertainties = group["u_"+key]
            record["u_"+key] = uncertainties.max() if uncertainties.notna().all() else np.nan
        for metric in METRICS:
            y = group["measured_"+metric]
            n = len(group)
            mean = y.mean() if y.notna().all() else np.nan
            repeat_se = y.std(ddof=1)/np.sqrt(n) if n > 1 and y.notna().all() else np.nan
            u = group["u_"+metric]
            instrument_se = np.linalg.norm(u)/n if u.notna().all() else np.nan
            if np.isfinite(instrument_se):
                combined = np.hypot(instrument_se, repeat_se if np.isfinite(repeat_se) else 0)
                basis = "instrument + repeat SEM" if np.isfinite(repeat_se) else "instrument"
            else:
                combined = repeat_se
                basis = "repeat SEM only" if np.isfinite(repeat_se) else "unavailable"
            record.update({"measured_"+metric: mean, "u_"+metric: combined,
                           "repeat_sem_"+metric: repeat_se, "error_basis_"+metric: basis})
            for label in ("theory", "calibrated"):
                column = label+"_"+metric
                if column in group:
                    record[column] = group[column].mean() if group[column].notna().all() else np.nan
        records.append(record)
    return pd.DataFrame(records)


def scores(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Equal weight per setpoint, scored separately by boundary and model."""
    records = []
    for boundary, group in summary.groupby("boundary"):
        for label in ("theory", "calibrated"):
            col = label+"_"+metric
            if col not in group:
                continue
            pairs = group[["measured_"+metric, col]].dropna()
            if pairs.empty:
                continue
            actual, estimate = pairs.iloc[:, 0], pairs.iloc[:, 1]
            error = estimate - actual
            ss = np.sum((actual-actual.mean())**2)
            records.append({"boundary": boundary, "prediction": label, "setpoints": len(pairs),
                            "metric": metric, "mae": np.abs(error).mean(), "rmse": np.sqrt((error**2).mean()),
                            "bias_pred_minus_meas": error.mean(), "r_squared": 1-(error**2).sum()/ss if ss > 0 else np.nan})
    return pd.DataFrame(records)
