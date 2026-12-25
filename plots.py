"""Plotly figures. Groups are told apart by colour and marker shape together."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

HUES = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
SURFACE = {"light": "#ffffff", "dark": "#0e1117"}
GREY = {"light": "#a3a3a3", "dark": "#6f6f6f"}
# One hue. The end near the background is the low end.
RAMP = {
    "light": ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    "dark": ["#1757ac", "#338ced", "#84b9f3", "#cce3fd"],
}
# These shapes exist in both 2D and 3D. 8 hues x 5 shapes gives 40 distinct pairs.
SHAPES = ["circle", "diamond", "square", "cross", "x"]
MAX_GROUPS = 20
OTHER = "Other groups"


def group_order(values: pd.Series) -> list[str]:
    """Fixed order for the legend, so that a group keeps its colour in every plot."""
    unique = values.unique().tolist()
    if len(unique) > MAX_GROUPS:
        unique = values.value_counts().index[:MAX_GROUPS].tolist()
    try:
        return sorted(unique, key=float)
    except ValueError:
        return sorted(unique)


def scatter(points, axes, title, color=None, categorical=True, hover=None, theme="light",
            show_axes=False, size=7, opacity=0.75, height=480) -> go.Figure:
    """2D or 3D scatter plot, depending on the number of columns in `points`."""
    points = np.asarray(points)
    is_3d = points.shape[1] == 3
    # WebGL keeps large 2D plots responsive.
    kind = go.Scatter3d if is_3d else (go.Scattergl if len(points) > 3000 else go.Scatter)
    if is_3d:
        size = max(2, size * 0.6)
    shrink = {"diamond": 0.7} if is_3d else {}  # 3D diamonds are drawn larger than the rest
    fig = go.Figure()

    def add(mask, name, marker, legend=True):
        xyz = dict(zip("xyz", points[mask].T))
        text = None if hover is None else np.asarray(hover, dtype=object)[mask]
        fig.add_trace(
            kind(
                **xyz,
                mode="markers",
                name=name,
                showlegend=legend,
                text=text,
                hovertemplate="%{text}<extra></extra>" if text is not None else None,
                marker=dict(
                    size=size * shrink.get(marker.get("symbol"), 1),
                    opacity=opacity,
                    line=dict(width=0.5 if is_3d else 1, color=SURFACE[theme]),
                    **marker,
                ),
            )
        )

    everything = np.ones(len(points), dtype=bool)
    if color is None:
        add(everything, "Rows", dict(color=HUES[theme][0]), legend=False)
    elif categorical:
        values = color.astype(str).reset_index(drop=True)
        order = group_order(values)
        rest = ~values.isin(order).to_numpy()
        if rest.any():
            add(rest, OTHER, dict(color=GREY[theme], symbol="circle"))
        for i, group in enumerate(order):
            marker = dict(color=HUES[theme][i % 8], symbol=SHAPES[i % 5])
            add((values == group).to_numpy(), group, marker)
    else:
        values = pd.to_numeric(color).reset_index(drop=True)
        gone = values.isna().to_numpy()
        if gone.any():
            add(gone, "(missing)", dict(color=GREY[theme]), legend=True)
        marker = dict(
            color=values[~gone],
            colorscale=RAMP[theme],
            showscale=True,
            colorbar=dict(title=dict(text=str(color.name)), thickness=12),
        )
        add(~gone, str(color.name), marker, legend=False)

    fig.update_layout(
        title=dict(text=title),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(itemsizing="constant", title=dict(text="" if color is None else str(color.name))),
        uirevision=title,  # keep zoom and rotation when only the colours change
    )
    # As in the notebook, projections carry no ticks: their units mean nothing.
    if is_3d:
        ticks = {} if show_axes else dict(showticklabels=False)
        scene = {f"{a}axis": dict(title=dict(text=t), **ticks) for a, t in zip("xyz", axes)}
        fig.update_layout(scene=dict(camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)), **scene))
    else:
        for update, label in zip((fig.update_xaxes, fig.update_yaxes), axes):
            update(title=dict(text=label), zeroline=False, showticklabels=show_axes, showgrid=show_axes)
    return fig
