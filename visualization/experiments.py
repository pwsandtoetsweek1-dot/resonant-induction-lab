"""Measurement comparison page. Files stay on the local Streamlit process."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from analysis.measurements import METRICS, compare, read_measurements, scores, summarize
from config.model import Model, load_model
from simulations.study import AXES
from visualization.charts import curves
from visualization.ui import csv_download, show_chart

TEMPLATE = Path(__file__).resolve().parents[1] / "data" / "measurements_template.csv"


def experiments(model: Model, scenario: str) -> None:
    st.subheader("Experimental comparison")
    st.write("Use one row per observation. Choose ac_link for sinusoidal RMS measurements at the link "
             "and dc_to_dc for measurements across the full system. The README defines the columns and uncertainties.")
    st.download_button("Download blank measurement template", TEMPLATE.read_bytes(), TEMPLATE.name, "text/csv")
    upload = st.file_uploader("Measurement CSV", type="csv")
    calibrated_file = st.file_uploader("Optional independently calibrated model JSON", type="json")
    if upload is None:
        st.info("Upload your measurements to calculate residuals and draw comparison graphs.")
        return
    calibrated = None
    if calibrated_file:
        calibration_doc = json.loads(calibrated_file.getvalue())
        calibrated = load_model(calibration_doc)
        with st.expander("Calibration sources"):
            st.json(calibration_doc["provenance"])
    measured = read_measurements(upload)
    rows = compare(measured, model, calibrated)
    boundary = st.selectbox("Measurement boundary", rows.boundary.unique())
    rows = rows[rows.boundary == boundary]
    if boundary == "dc_to_dc":
        st.caption("DC predictions include the separately specified driver and rectifier factors. "
                   "Measurements remain available when these factors are unknown.")
    for label in ("theory", "calibrated"):
        key = label+"_status"
        if key in rows and (rows[key] != "ok").any():
            for reason, n in rows.loc[rows[key] != "ok", key].value_counts().items():
                st.warning(f"{label} · {n} rows · {reason}")
    if (rows.measured_efficiency_pct > 100).any():
        st.warning("Some measured efficiencies exceed 100%. Check the readings, units and power boundaries.")
    grouped = summarize(rows)
    labels = {key: AXES[key] for key in ["distance_m", "angle_deg", "frequency_hz"]}
    labels["vin_v"] = "Measured DC input voltage (V)" if boundary == "dc_to_dc" else "AC input voltage (V RMS)"
    labels["load_ohm"] = "Measured load resistance (Ω)"
    x = st.selectbox("Horizontal axis", list(labels), format_func=labels.get)
    metric = st.selectbox("Comparison quantity", list(METRICS), format_func=METRICS.get, index=2)
    grouped = grouped.sort_values(x)
    observed = "measured_"+metric
    series = {observed: "Measured mean", "theory_"+metric: "Original theory"}
    if calibrated:
        series["calibrated_"+metric] = "Calibrated prediction"
    show_chart(curves(grouped, x, series, labels[x], METRICS[metric], errors={observed: "u_"+metric},
                      points_only=tuple(series), x_error="u_"+x if "u_"+x in grouped else None),
               "comparison_"+boundary, grouped, scenario)
    st.caption("Error bars show one standard uncertainty or the repeat standard error when instrument "
               "uncertainty is unavailable. The error_basis columns identify each case.")
    statistics = scores(grouped, metric)
    if len(statistics):
        st.dataframe(statistics, hide_index=True)
        csv_download(statistics, "comparison_scores", scenario)
    st.subheader("Individual observations and predictions")
    st.dataframe(rows, hide_index=True)
    csv_download(rows, "comparison_runs", scenario)
