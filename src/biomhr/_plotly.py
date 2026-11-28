"""Plotly figures with notebook and HTML configuration scoped to each figure."""

import plotly.graph_objects as go
import plotly.io as pio

from ._render_scene import _color, css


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


def plot(
    signals, *, names=None, background_color="#f2f4f7", colors=None, legend_labels=None
):
    """Draw the requested table columns with per-series colors and labels."""
    view = signals if names is None else signals.loc[:, list(names)]
    labels = legend_labels or {}
    palette = colors or {}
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
            name=labels.get(name, str(name)),
            mode="lines",
            line=line,
            connectgaps=False,
        )
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor=background,
        plot_bgcolor=background,
        font={"family": "Arial, sans-serif", "color": "#233142"},
        margin={"l": 64, "r": 28, "t": 28, "b": 64},
        showlegend=True,
        legend={"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom"},
        hovermode="x unified",
        xaxis_title="Time (s)",
        yaxis_title=units or "Value",
    )
    figure.update_xaxes(gridcolor="#dce2e9", zeroline=False)
    figure.update_yaxes(gridcolor="#dce2e9", zerolinecolor="#a6b3c2")
    return figure
