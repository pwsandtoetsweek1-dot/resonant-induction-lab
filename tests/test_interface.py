from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from simulations.study import sweep
from visualization.charts import curves
from visualization.fields import field_slice, geometry_chart, geometry_table


def test_field_views_and_exports(model):
    section = field_slice(model, 17)
    assert len(section.lines) > 0
    assert section.table()["b_t_per_a"].max() > 0
    geometry = geometry_chart(geometry_table(model), section)
    assert any(trace.type == "cone" for trace in geometry.interactive.data)
    assert geometry.export("png").startswith(b"\x89PNG")
    frame = sweep(model, "distance_m", np.array([0.1, 0.2]))
    fig = curves(frame, "distance_m", {"output_w": "Load"}, "Distance (m)", "Power (W)")
    assert b"<svg" in fig.export("svg")


def test_streamlit_default_and_study_pages():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45).run()
    assert not app.exception and not app.error
    assert len(app.metric) == 3
    for page in ("Magnetic field", "Parameter sweeps", "Two-variable maps", "Optimal load", "Numerical checks", "Measurements"):
        next(r for r in app.radio if r.label == "Investigation").set_value(page)
        app.run()
        assert not app.exception and not app.error, page


def test_zvs_input_and_optimal_load_interaction():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45).run()
    next(w for w in app.radio if w.label == "Voltage input").set_value("ZVS driver (DC)").run()
    assert app.info
    next(w for w in app.number_input if w.label == "ZVS driver input (V DC)").set_value(2.5)
    next(w for w in app.number_input if w.label.startswith("Driver voltage gain")).set_value(0.4)
    next(w for w in app.button if w.label == "Apply inputs").click().run()
    assert not app.exception and not app.error
    assert any("1 V RMS" in w.value for w in app.sidebar.markdown)
    assert next(m.value for m in app.metric if m.label == "AC load power").startswith("0.52")
    next(w for w in app.radio if w.label == "Investigation").set_value("Parameter sweeps").run()
    next(w for w in app.selectbox if w.label == "Variable to change").set_value("zvs_input_v_dc").run()
    assert not app.exception and not app.error
    next(w for w in app.radio if w.label == "Investigation").set_value("Optimal load").run()
    next(w for w in app.radio if w.label == "Optimize for").set_value("load_for_max_power_ohm").run()
    assert not app.exception and not app.error
    table = app.dataframe[-1].value
    assert len(table) == 13*13
    assert {"load_for_max_power_ohm", "load_for_max_efficiency_ohm"} <= set(table)
