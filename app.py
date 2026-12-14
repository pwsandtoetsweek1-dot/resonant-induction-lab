"""Run locally with python -m streamlit run app.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from config.model import Model
from physics.circuit import resonance_hz, solve
from physics.field import instantaneous
from physics.geometry import FluxSurfaceError, validate_pair
from physics.mutual import flux_per_amp
from simulations.study import AXES, MAPS, OPTIMAL_LOADS, QUANTITIES, convergence, grid, operating_point, power_peaks, sweep
from visualization.charts import curves, heatmap
from visualization.experiments import experiments
from visualization.fields import field_slice, geometry_chart, geometry_table
from visualization.ui import csv_download, invalid_rows, quantity_picker, scan_range, show_chart, sidebar


@st.cache_data(show_spinner=False, max_entries=16)
def cached_slice(model: Model, resolution: int):
    return field_slice(model, resolution)


def overview(model: Model, scenario: str) -> None:
    row = operating_point(model)
    cols = st.columns(3)
    for col, label, value, unit in zip(cols, ["AC link efficiency", "AC load power", "Mutual inductance"],
                                      [row["efficiency_pct"], row["output_w"], 1e6*row["mutual_h"]],
                                      ["%", "W", "µH"]):
        col.metric(label, f"{value:.4g} {unit}" if np.isfinite(value) else "Undefined")
    st.subheader("Coil geometry")
    data = geometry_table(model)
    overlay = st.checkbox("Overlay transmitter field lines and direction arrows")
    show_chart(geometry_chart(data, cached_slice(model, 39) if overlay else None), "coils", data, scenario)
    st.caption("Blue is the transmitter. Orange is the receiver. Arrows show direction for positive TX current.")
    table = pd.DataFrame([{"quantity": label, "value": row[key]} for key, label in QUANTITIES.items()])
    st.subheader("Electrical and magnetic quantities")
    st.dataframe(table, hide_index=True)
    csv_download(pd.DataFrame([row]), "operating_point", scenario)
    for name, coil, branch in (("TX", model.tx, model.primary), ("RX", model.rx, model.secondary)):
        st.write(f"{name} · isolated resonance {resonance_hz(branch):.6g} Hz · "
                 f"estimated copper DC resistance {coil.dc_resistance(model.resistivity_ohm_m):.5g} Ω · "
                 f"effective AC resistance {branch.resistance(model.frequency_hz):.5g} Ω")
    if st.checkbox("Show instantaneous currents"):
        t = np.linspace(0, 2/model.frequency_hz, 301)
        phasors = solve(model, row["mutual_h"])
        waves = pd.DataFrame({"time_s": t, "i1_a": instantaneous(phasors.i1, model.frequency_hz, t),
                              "i2_a": instantaneous(phasors.i2, model.frequency_hz, t)})
        show_chart(curves(waves, "time_s", {"i1_a": "TX", "i2_a": "RX"}, "Time (s)", "Instantaneous current (A)"),
                   "currents", waves, scenario)


def fields(model: Model, scenario: str) -> None:
    validate_pair(model.tx, model.rx, model.pose)
    st.subheader("Transmitter magnetic field")
    st.caption("At 1 A in the transmitter. The x–z slice has y = 0. White gaps omit the unresolved region around copper.")
    resolution = st.select_slider("Field grid points per side", [25, 39, 61], value=39)
    section = cached_slice(model, resolution)
    table = section.table()
    show_chart(heatmap(table, "x_m", "z_m", "b_t_per_a", "x (m)", "z (m)", "TX field magnitude (T/A)"),
               "field_strength", table, scenario)
    coords = geometry_table(model)
    show_chart(geometry_chart(coords, section), "field_lines", coords, scenario)
    st.caption("Field lines follow the interpolated numerical field. Arrow lengths are normalized. "
               "The field-strength CSV includes both in-plane vector components.")


def studies(model: Model, scenario: str) -> None:
    inactive_voltage = "zvs_input_v_dc" if model.zvs_input_v_dc is None else "source_v_rms"
    axis = st.selectbox("Variable to change", [a for a in AXES if a != inactive_voltage], format_func=AXES.get)
    values = scan_range(axis, model, "sweep")
    default = {"frequency_hz": "output_w", "angle_deg": "mutual_h", "source_v_rms": "output_w",
               "zvs_input_v_dc": "output_w"}.get(axis, "efficiency_pct")
    metric = quantity_picker(default, "qty"+axis)
    data = sweep(model, axis, values)
    invalid_rows(data)
    series = {metric: "Coupled-link model"}
    markers = {}
    if axis == "angle_deg":
        st.caption("Select signed mutual inductance to compare against M(0) cos θ at the same centre position.")
        if metric == "mutual_h":
            series["cosine_mutual_h"] = "Uniform-field cosine approximation"
    if axis == "frequency_hz":
        for label, branch in (("TX f₀", model.primary), ("RX f₀", model.secondary)):
            f0 = resonance_hz(branch)
            if values[0] <= f0 <= values[-1]:
                if any(np.isclose(f0, f) for f in markers.values()):
                    markers = {"TX & RX f₀": f0}
                else:
                    markers[label] = f0
        peaks = power_peaks(data)
        st.write(f"{len(peaks)} resolved interior load-power peaks in this frequency range.")
        if len(peaks):
            st.dataframe(peaks, hide_index=True)
        st.caption("Dashed markers show isolated LC resonances. Peak detection uses sampled load power "
                   "with 1% prominence. Narrow peaks need finer sampling.")
    if axis in ("source_v_rms", "zvs_input_v_dc"):
        st.caption("With fixed linear components, doubling voltage doubles both currents and quadruples power. "
                   "Efficiency stays constant for positive input power.")
    show_chart(curves(data, axis, series, AXES[axis], QUANTITIES[metric], markers=markers),
               "sweep_"+axis, data, scenario)


def maps(model: Model, scenario: str) -> None:
    label = st.selectbox("Parameter pair", list(MAPS))
    x, y = MAPS[label]
    horizontal = scan_range(x, model, "gridx", True)
    vertical = scan_range(y, model, "gridy", True)
    metric = quantity_picker("efficiency_pct", "gridqty")
    data = grid(model, (x, y), horizontal, vertical)
    invalid_rows(data)
    show_chart(heatmap(data, x, y, metric, AXES[x], AXES[y], QUANTITIES[metric]),
               "map_"+x+"_"+y, data, scenario)


def optimal_load_map(model: Model, scenario: str) -> None:
    st.subheader("Optimal receiver load by distance and angle")
    st.write(f"At {model.frequency_hz:g} Hz, compare the effective AC resistance that delivers the most "
             "watts to the load with the resistance that delivers the largest share of input power.")
    quantity = st.radio("Optimize for", list(OPTIMAL_LOADS), horizontal=True,
                        format_func=lambda key: "Maximum AC link efficiency" if key == "load_for_max_efficiency_ohm"
                        else "Maximum received power")
    x, y = "distance_m", "angle_deg"
    distances = scan_range(x, model, "loadmap", True)
    angles = scan_range(y, model, "loadmap", True)
    data = grid(model, (x, y), distances, angles)
    table = data[[x, y, *OPTIMAL_LOADS, "mutual_h", "link_v_rms", "load_optimum_status"]].copy()
    table.insert(2, "frequency_hz", model.frequency_hz)
    show_chart(heatmap(table, x, y, quantity, AXES[x], AXES[y], QUANTITIES[quantity]),
               "optimal_load_"+quantity, table, scenario)
    st.caption("Both optimal resistances are included in the CSV. Blank cells have a reason in the table. "
               "A resistance measured after a rectifier needs a separate conversion to an equivalent AC load.")
    st.dataframe(table, hide_index=True)


def checks(model: Model, scenario: str) -> None:
    st.subheader("Numerical convergence")
    st.write("The axial check uses 1 A at the receiver centre's z coordinate on the TX axis. "
             "The two mutual-inductance calculations use the actual receiver position.")
    cols = st.columns(2)
    order = cols[0].number_input("Gauss nodes per radial annulus", 2, 64, 8)
    angles = cols[1].number_input("Azimuth samples per disk", 8, 512, 48)
    numbers = sorted(set([max(8, model.segments//2), model.segments, 2*model.segments]))
    data = convergence(model, numbers, order, angles)
    st.dataframe(data, hide_index=True)
    csv_download(data, "refinement", scenario)
    show_chart(curves(data, "segments", {"neumann_h": "Neumann", "flux_h": "Flux linkage / 1 A"},
                      "Segments per turn (1)", "Signed mutual inductance (H)"), "methods", data, scenario)
    try:
        per_amp = np.array(flux_per_amp(model.tx, model.rx, model.pose, model.segments, order, angles))
    except FluxSurfaceError as error:
        st.info(str(error))
        return
    row = operating_point(model)
    turns = pd.DataFrame({"rx_radius_m": model.rx.radii_m, "flux_wb_per_a": per_amp,
                          "flux_wb_rms_relative_to_i1": per_amp * row["i1_a_rms"]})
    st.write(f"Flux-integral linkage at the operating current: {turns.flux_wb_rms_relative_to_i1.sum():.6g} Wb·turn RMS.")
    st.dataframe(turns, hide_index=True)
    csv_download(turns, "turn_flux", scenario)


def main() -> None:
    st.set_page_config(page_title="Resonant induction lab", layout="wide")
    st.title("Resonant induction lab")
    try:
        model, document = sidebar()
        scenario = document["provenance"].get("scenario", "User-supplied configuration")
        st.caption(scenario)
        with st.expander("Input sources and model assumptions"):
            st.json(document["provenance"])
            st.write("Sinusoidal AC terminal voltage drives a linear series–series equivalent circuit. "
                     "The effective resistive AC load represents the receiver load at the fundamental.")
        pages = {"Operating point": overview, "Magnetic field": fields, "Parameter sweeps": studies,
                 "Two-variable maps": maps, "Optimal load": optimal_load_map,
                 "Numerical checks": checks, "Measurements": experiments}
        selection = st.radio("Investigation", list(pages), horizontal=True)
        pages[selection](model, scenario)
    except (ValueError, ArithmeticError, KeyError) as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
