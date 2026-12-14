"""TX-only field illustrations. The meridional plane contains true field lines by symmetry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure

from config.model import Model, Pose, count
from physics.field import biot_savart
from physics.geometry import circle, wire_distance
from visualization.charts import COLORS, Chart


@dataclass
class FieldSlice:
    coordinates: np.ndarray
    bx: np.ndarray
    bz: np.ndarray
    lines: list[np.ndarray]

    def table(self) -> pd.DataFrame:
        x, z = np.meshgrid(self.coordinates, self.coordinates)
        return pd.DataFrame({"x_m": x.ravel(), "y_m": 0.0, "z_m": z.ravel(),
                             "bx_t_per_a": self.bx.ravel(), "bz_t_per_a": self.bz.ravel(),
                             "b_t_per_a": np.hypot(self.bx, self.bz).ravel()})


def field_slice(model: Model, resolution: int = 39) -> FieldSlice:
    count(resolution, "field grid size", 9)
    span = 1.8 * max(model.tx.radii_m)
    coord = np.linspace(-span, span, resolution)
    x, z = np.meshgrid(coord, coord)
    points = np.stack((x, np.zeros_like(x), z), axis=-1)
    # Omit one grid step around copper: the coarse map cannot resolve near-wire fields.
    mask = wire_distance(points, model.tx) > max(model.tx.wire_diameter_m / 2, coord[1] - coord[0])
    field = np.full_like(points, np.nan)
    field[mask] = biot_savart(model.tx, points[mask], 1, model.segments)
    bx, bz = field[..., 0], field[..., 2]
    scratch = Figure().subplots()
    streams = scratch.streamplot(coord, coord, bx, bz, density=0.65, arrowsize=0.6)
    return FieldSlice(coord, bx, bz, list(streams.lines.get_segments()))


def geometry_table(model: Model) -> pd.DataFrame:
    rows = []
    angles = np.linspace(0, 2*np.pi, max(121, model.segments + 1))
    for label, coil, pose in (("TX", model.tx, Pose()), ("RX", model.rx, model.pose)):
        for turn, radius in enumerate(coil.radii_m, 1):
            xyz = circle(radius, angles, pose)
            rows.append(pd.DataFrame({"coil": label, "turn": turn, "angle_rad": angles,
                                      "x_m": xyz[:, 0], "y_m": xyz[:, 1], "z_m": xyz[:, 2]}))
    return pd.concat(rows, ignore_index=True)


def geometry_chart(data: pd.DataFrame, section: FieldSlice | None = None) -> Chart:
    fig = go.Figure()
    static = Figure(figsize=(7, 5.2), layout="constrained")
    ax = static.add_subplot(projection="3d")
    for (coil, turn), path in data.groupby(["coil", "turn"], sort=False):
        color = COLORS[0] if coil == "TX" else COLORS[1]
        fig.add_scatter3d(x=path.x_m, y=path.y_m, z=path.z_m, mode="lines", name=coil,
                          legendgroup=coil, showlegend=bool(turn == 1), line=dict(color=color, width=4))
        ax.plot(path.x_m, path.y_m, path.z_m, color=color, linewidth=1, label=coil if turn == 1 else None)
    if section is not None:
        chunks = [np.vstack((line, [np.nan, np.nan])) for line in section.lines if len(line) > 1]
        if chunks:
            path = np.concatenate(chunks)
            fig.add_scatter3d(x=path[:, 0], y=0*path[:, 0], z=path[:, 1], mode="lines",
                              line=dict(width=2, color="#589180"), name="TX field lines")
            ax.plot(path[:, 0], 0*path[:, 0], path[:, 1], color="#589180", lw=0.65)
        table = section.table().iloc[::3].dropna().iloc[::9]
        table = table[table.b_t_per_a > 0]
        u, w = table.bx_t_per_a / table.b_t_per_a, table.bz_t_per_a / table.b_t_per_a
        length = np.ptp(section.coordinates) / 30
        fig.add_trace(go.Cone(x=table.x_m, y=table.y_m, z=table.z_m, u=u, v=0*u, w=w,
                              sizemode="absolute", sizeref=length, showscale=False,
                              colorscale=[[0, "#467c68"], [1, "#467c68"]], name="TX field direction",
                              hoverinfo="skip"))
        ax.quiver(table.x_m, table.y_m, table.z_m, u, 0*u, w, length=length, color="#467c68")
    fig.update_layout(scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)",
                                 zaxis_title="z (m)"), height=515, margin=dict(t=12, b=0))
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    # A common scale per metre preserves coil shape in the static drawing.
    bounds = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    ax.set_box_aspect(np.maximum(np.ptp(bounds, axis=1), 1e-8))
    ax.legend()
    return Chart(fig, static)
