"""Plotly figures with notebook and HTML configuration scoped to each figure."""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from ._render_scene import _color, css


PANEL_COLOR = "#ebedf0"


class Figure(go.Figure):
    """A regular Plotly figure with the Plotly logo hidden by default."""

    def show(self, *args, config=None, **kwargs):
        return super().show(
            *args, config={"displaylogo": False, **(config or {})}, **kwargs
        )

    def _ipython_display_(self):
        if pio.renderers.render_on_display and pio.renderers.default:
            self.show()
        else:
            print(repr(self))

    def _repr_mimebundle_(self, include=None, exclude=None, *, config=None, **kwargs):
        return super()._repr_mimebundle_(
            include, exclude, config={"displaylogo": False, **(config or {})}, **kwargs
        )

    def to_html(self, config=None, *args, **kwargs):
        return super().to_html(
            {"displaylogo": False, **(config or {})}, *args, **kwargs
        )

    def write_html(self, file, config=None, *args, **kwargs):
        return super().write_html(
            file, {"displaylogo": False, **(config or {})}, *args, **kwargs
        )


def _columns(signals, names):
    if names is None:
        return signals
    names = [names] if isinstance(names, str) else list(names)
    aliases = signals.attrs.get("model_to_label", {})
    return signals.loc[:, [aliases.get(name, name) for name in names]]


def plot(
    signals,
    *,
    names=None,
    background_color=PANEL_COLOR,
    colors=None,
    legend_labels=None,
):
    """Draw the requested table columns with per-series colors and labels."""
    view = _columns(signals, names)
    aliases = signals.attrs.get("model_to_label", {})
    labels = {
        aliases.get(name, name): value for name, value in (legend_labels or {}).items()
    }
    palette = {aliases.get(name, name): value for name, value in (colors or {}).items()}
    background = css(_color(background_color))
    units = view.attrs.get("units")
    if isinstance(units, dict):
        selected = {units.get(name) for name in view.columns}
        units = selected.pop() if len(selected) == 1 else None

    figure = Figure()
    for name in view.columns:
        line = {"width": 2.1}
        if name in palette:
            line["color"] = css(_color(palette[name]))
        figure.add_scatter(
            x=view.index,
            y=view[name],
            name=str(labels.get(name, name)).upper(),
            mode="lines",
            line=line,
            connectgaps=False,
        )
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor=background,
        font={"family": "Arial, sans-serif", "color": "#233142"},
        margin={"l": 64, "r": 28, "t": 28, "b": 64},
        showlegend=True,
        legend={"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom"},
        hovermode="x unified",
        xaxis_title="TIME (S)",
        yaxis_title=str(units or "VALUE").upper(),
    )
    figure.update_xaxes(gridcolor="#ffffff", zeroline=False)
    figure.update_yaxes(gridcolor="#ffffff", zeroline=True, zerolinecolor="#000000")
    return figure


def muscle_heatmap(activations, *, names=None, colorscale="Viridis", height=None):
    """Show one activation row per muscle on a shared zero-to-one scale."""
    view = _columns(activations, names)
    if not len(view.columns):
        raise ValueError("Select at least one muscle.")
    count = len(view.columns)
    if height is None:
        height = min(880, max(340, 120 + 23 * count))
    labels = [str(name).upper() for name in view.columns]
    tick_step = max(1, int(np.ceil(count / max(1, (height - 105) // 22))))
    figure = Figure()
    figure.add_heatmap(
        x=view.index,
        y=labels,
        z=view.to_numpy(dtype=np.float32).T,
        zmin=0.0,
        zmax=1.0,
        colorscale=colorscale,
        colorbar={"title": {"text": "ACTIVATION"}, "tickvals": [0, 0.25, 0.5, 0.75, 1]},
        hovertemplate="%{y}<br>TIME %{x:.3f} s<br>ACTIVATION %{z:.3f}<extra></extra>",
        hoverongaps=False,
        connectgaps=False,
        zsmooth=False,
    )
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor=css(_color(PANEL_COLOR)),
        font={"family": "Arial, sans-serif", "color": "#233142"},
        margin={"l": 68, "r": 24, "t": 20, "b": 56},
        height=height,
        xaxis_title="TIME (S)",
        yaxis_title="MUSCLE",
        autosize=True,
    )
    figure.update_xaxes(showgrid=False, zeroline=False)
    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=labels,
        autorange="reversed",
        tickmode="array",
        tickvals=labels[::tick_step],
        automargin=True,
        showgrid=False,
        zeroline=False,
    )
    return figure
