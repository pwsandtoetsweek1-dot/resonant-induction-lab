"""Shared controls and downloads for the local Streamlit app."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import streamlit as st

from config.model import load_model, read_config
from simulations.study import AXES, QUANTITIES
from visualization.charts import Chart


def sidebar():
    st.sidebar.header("Model inputs")
    uploaded = st.sidebar.file_uploader("Load model JSON", type="json")
    original = json.loads(uploaded.getvalue()) if uploaded else read_config()
    starting_model = load_model(original)
    doc = deepcopy(original)
    radii_inputs = {}
    token = hashlib.sha256(json.dumps(original).encode()).hexdigest()[:10]
    source_mode = st.sidebar.radio("Voltage input", ["AC link (RMS)", "ZVS driver (DC)"],
                                   index=int(starting_model.zvs_input_v_dc is not None),
                                   key=f"{token}-voltage-mode")

    def entry(label, value, key, fmt="%.6g"):
        return st.number_input(label, value=float(value), format=fmt, key=f"{token}-{key}")

    with st.sidebar.form("model_settings"):
        with st.expander("Position and excitation", expanded=True):
            doc["pose"]["distance_m"] = entry("Axial centre separation (m)", doc["pose"]["distance_m"], "distance")
            for key, label in (("x_m", "Lateral x (m)"), ("y_m", "Lateral y (m)")):
                doc["pose"][key] = entry(label, doc["pose"].get(key, 0), key)
            for key, label in (("tilt_rad", "Receiver tilt (°)"), ("azimuth_rad", "Tilt azimuth (°)")):
                degrees = entry(label, np.rad2deg(doc["pose"].get(key, 0)), key)
                doc["pose"][key] = float(np.deg2rad(degrees))
            doc["frequency_hz"] = entry("Operating frequency (Hz)", doc["frequency_hz"], "frequency")
            if source_mode == "ZVS driver (DC)":
                doc.pop("source_v_rms", None)
                doc["zvs_input_v_dc"] = st.number_input("ZVS driver input (V DC)", min_value=0.0,
                    value=float(starting_model.zvs_input_v_dc) if starting_model.zvs_input_v_dc is not None else None,
                    key=f"{token}-vdc")
                conversion = doc.setdefault("conversion", {})
                conversion["source_rms_per_dc_v"] = st.number_input(
                    "Driver voltage gain (V RMS per V DC)", min_value=0.0, format="%.6g",
                    value=float(conversion["source_rms_per_dc_v"]) if conversion.get("source_rms_per_dc_v") is not None else None,
                    key=f"{token}-zvs-gain",
                    help="Divide the fundamental AC RMS voltage at the link input by the corresponding DC supply voltage. "
                         "The simulation holds this voltage gain constant across the selected range.")
            else:
                doc.pop("zvs_input_v_dc", None)
                doc["source_v_rms"] = entry("AC link source (V RMS)", starting_model.link_v_rms, "voltage")
            doc["load_ohm"] = entry("Equivalent AC load (Ω)", doc["load_ohm"], "load")
        for key, branch, title in (("tx", "primary", "Transmitter"), ("rx", "secondary", "Receiver")):
            with st.expander(title):
                spec = doc[key]
                mode = st.radio("Winding dimensions", ["Diameter and pitch", "Explicit radii"],
                                index=int("radii_m" in spec), key=f"{token}-{key}-mode")
                coil = getattr(starting_model, key)
                wire = entry("Copper wire diameter (mm)", coil.wire_diameter_m*1e3, key+"wire") / 1e3
                if mode == "Explicit radii":
                    radii = st.text_input("Centreline radii (m), comma-separated",
                                          ", ".join(f"{r:.12g}" for r in coil.radii_m), key=f"{token}-{key}-radii")
                    radii_inputs[key] = radii
                    doc[key] = {"wire_diameter_m": wire}
                else:
                    diameter = entry("Outer centreline diameter (m)", 2*max(coil.radii_m), key+"diam")
                    turns = st.number_input("Turns", min_value=1, value=len(coil.radii_m), key=f"{token}-{key}-turns")
                    suggested_pitch = spec.get("spacing_m", (max(coil.radii_m)-min(coil.radii_m)) /
                                               max(1, len(coil.radii_m)-1) or wire)
                    pitch = entry("Centreline pitch (mm)", 1e3*suggested_pitch, key+"pitch") / 1e3
                    doc[key] = dict(diameter_m=diameter, turns=turns, spacing_m=pitch, wire_diameter_m=wire)
                part = doc[branch]
                part["l_h"] = entry("Inductance (µH)", part["l_h"]*1e6, key+"L") / 1e6
                part["c_f"] = entry("Series capacitance (nF)", part["c_f"]*1e9, key+"C") / 1e9
                part["r_ac_ohm"] = entry("Effective AC resistance (Ω)", part["r_ac_ohm"], key+"R")
                if part.get("resistance_table"):
                    st.caption("The uploaded frequency table supplies the effective resistance.")
        with st.expander("Integration and provenance"):
            doc["segments"] = st.number_input("Segments per turn", min_value=8, value=doc["segments"],
                                              key=f"{token}-segments")
            doc["resistivity_ohm_m"] = entry("Copper resistivity (Ω m)", doc["resistivity_ohm_m"], "rho")
            scenario_name = st.text_input("Scenario label for exports", value=str(original["provenance"].get(
                "scenario", "User-supplied configuration")), key=f"{token}-scenario")
            note = st.text_area("Source notes for your changes", key=f"{token}-notes",
                                placeholder="For example, measured primary L at the operating frequency…")
        st.form_submit_button("Apply inputs")
    for key, raw in radii_inputs.items():
        try:
            doc[key]["radii_m"] = [float(x) for x in raw.split(",")]
        except ValueError as error:
            raise ValueError(f"{key.upper()} radii must be comma-separated numbers in metres.") from error
    if source_mode == "ZVS driver (DC)" and (
        doc["zvs_input_v_dc"] is None or doc["conversion"]["source_rms_per_dc_v"] is None
    ):
        st.info("Enter the DC supply voltage and driver voltage gain in the sidebar, then choose Apply inputs.")
        st.stop()
    model = load_model(doc)
    if model.zvs_input_v_dc is not None:
        st.sidebar.write(f"{model.zvs_input_v_dc:g} V DC × {model.conversion.source_rms_per_dc_v:g} "
                         f"= **{model.link_v_rms:.5g} V RMS** at the AC link input.")
    changes = []
    for field in ("source_v_rms", "zvs_input_v_dc"):
        if getattr(starting_model, field) != getattr(model, field):
            changes.append(field)
    if starting_model.conversion.source_rms_per_dc_v != model.conversion.source_rms_per_dc_v:
        changes.append("conversion.source_rms_per_dc_v")
    for group in ("tx", "rx", "pose", "primary", "secondary", "frequency_hz",
                  "load_ohm", "segments", "resistivity_ohm_m"):
        before, after = getattr(starting_model, group), getattr(model, group)
        if hasattr(before, "__dataclass_fields__"):
            for field in vars(before):
                a, b = getattr(before, field), getattr(after, field)
                if np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=1e-14, atol=0):
                    changes.append(f"{group}.{field}")
        elif not np.isclose(before, after, rtol=1e-14, atol=0):
            changes.append(group)
    if changes or note:
        doc["provenance"]["interactive_overrides"] = {"fields": changes,
            "source": note or "User-entered values with unspecified measurement status."}
        if changes and scenario_name == original["provenance"].get("scenario"):
            scenario_name = "User-edited model based on: " + scenario_name
    doc["provenance"]["scenario"] = scenario_name
    st.sidebar.download_button("Download active model JSON", json.dumps(doc, indent=2),
                               "model.json", "application/json")
    return model, doc


def csv_download(frame: pd.DataFrame, name: str, scenario: str) -> None:
    data = frame.assign(model_scenario=scenario)
    st.download_button("Download CSV", data.to_csv(index=False).encode(), name+".csv", "text/csv", key=name+"csv")


def show_chart(chart: Chart, name: str, frame: pd.DataFrame, scenario: str) -> None:
    chart.label_source(scenario)
    st.plotly_chart(chart.interactive, key=name+"plot")
    with st.expander("Figure and data exports"):
        st.caption("PNG and SVG use a fixed Matplotlib view of the plotted data.")
        st.pyplot(chart.static)
        cols = st.columns(3)
        for column, ext, mime in zip(cols, ["png", "svg"], ["image/png", "image/svg+xml"]):
            column.download_button(ext.upper(), chart.export(ext), name+"."+ext, mime, key=name+ext)
        with cols[2]:
            csv_download(frame, name, scenario)


def quantity_picker(default: str, key: str) -> str:
    return st.selectbox("Displayed quantity", list(QUANTITIES), index=list(QUANTITIES).index(default),
                        format_func=QUANTITIES.get, key=key)


def scan_range(axis: str, model, key: str, grid_mode: bool = False) -> np.ndarray:
    defaults = {"distance_m": (0.03, 0.4), "angle_deg": (0.0, 90.0),
                "frequency_hz": (0.65*model.frequency_hz, 1.45*model.frequency_hz),
                "source_v_rms": (0.0, max(2*model.link_v_rms, 1.0)),
                "zvs_input_v_dc": (0.0, max(2*(model.zvs_input_v_dc or 0), 1.0)), "mismatch_pct": (-20., 20.)}
    low, high = defaults[axis]
    cols = st.columns(3)
    start = cols[0].number_input("Start · "+AXES[axis], value=low, key=key+axis+"lo", format="%.5g")
    stop = cols[1].number_input("End · "+AXES[axis], value=high, key=key+axis+"hi", format="%.5g")
    samples = cols[2].number_input("Number of samples", min_value=2, max_value=301,
                                   value=13 if grid_mode else (101 if axis=="frequency_hz" else 31),
                                   key=key+axis+"num")
    if stop <= start:
        raise ValueError("The end of the range must be larger than its start.")
    return np.linspace(start, stop, samples)


def invalid_rows(frame: pd.DataFrame) -> None:
    invalid = frame[frame.status != "ok"]
    if len(invalid):
        st.warning(f"{len(invalid)} operating points were excluded. Their reasons are in the table and CSV.")
        st.dataframe(invalid["status"].value_counts().rename("points"))
