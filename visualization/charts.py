"""Interactive figures and matching static figures for offline PNG and SVG export."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from textwrap import fill

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure


@dataclass
class Chart:
    interactive: go.Figure
    static: Figure

    def label_source(self, scenario: str) -> None:
        """Keep model provenance visible when a static figure leaves the app."""
        self.static.suptitle(fill(str(scenario), width=90), fontsize=9, color="#41505b")

    def export(self, extension: str) -> bytes:
        stream = BytesIO()
        self.static.savefig(stream, format=extension, dpi=160, bbox_inches="tight")
        return stream.getvalue()


COLORS = ("#175a92", "#b94c19", "#097459", "#784790", "#856117")


def curves(data: pd.DataFrame, x: str, series: dict[str, str], xlabel: str, ylabel: str,
           errors: dict[str, str] | None = None, points_only: tuple[str, ...] = (),
           markers: dict[str, float] | None = None, x_error: str | None = None) -> Chart:
    """The same series, units, uncertainty bars and resonance markers in both renderers."""
    fig = go.Figure()
    static = Figure(figsize=(8, 4.7), layout="constrained")
    ax = static.subplots()
    for i, (column, label) in enumerate(series.items()):
        color = COLORS[i % len(COLORS)]
        samples = column in points_only
        uncertainty = data[errors[column]] if errors and column in errors else None
        dx = data[x_error] if errors and column in errors and x_error else None
        fig.add_scatter(x=data[x], y=data[column], name=label, mode="markers" if samples else "lines",
                        line=dict(color=color), marker=dict(color=color, symbol=("circle", "x", "diamond-open")[i % 3]),
                        error_y=dict(type="data", array=uncertainty) if uncertainty is not None else None,
                        error_x=dict(type="data", array=dx) if dx is not None else None)
        ax.errorbar(data[x], data[column], yerr=uncertainty, xerr=dx,
                    fmt=("o", "x", "D")[i % 3] if samples else "-", color=color, capsize=3, label=label)
    for label, xvalue in (markers or {}).items():
        fig.add_vline(x=xvalue, line_dash="dot", annotation_text=label)
        ax.axvline(xvalue, linestyle=":", linewidth=1.2, label=label, color="#666666")
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel, margin=dict(t=35),
                      legend=dict(orientation="h", y=-0.2))
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize="small")
    ax.grid(alpha=0.2)
    return Chart(fig, static)


def heatmap(data: pd.DataFrame, x: str, y: str, z: str,
            xlabel: str, ylabel: str, zlabel: str) -> Chart:
    pivot = data.pivot(index=y, columns=x, values=z).sort_index().sort_index(axis=1)
    fig = go.Figure(go.Heatmap(x=pivot.columns, y=pivot.index, z=pivot.to_numpy(),
                               colorscale="Viridis", colorbar=dict(title=""),
                               hovertemplate=f"{xlabel}: %{{x}}<br>{ylabel}: %{{y}}<br>{zlabel}: %{{z:.5g}}<extra></extra>"))
    fig.update_layout(title=zlabel, xaxis_title=xlabel, yaxis_title=ylabel, margin=dict(t=55))
    static = Figure(figsize=(8, 4.8), layout="constrained")
    ax = static.subplots()
    im = ax.pcolormesh(pivot.columns, pivot.index, pivot.to_numpy(), shading="nearest", cmap="viridis")
    static.colorbar(im, ax=ax, label=zlabel)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return Chart(fig, static)
