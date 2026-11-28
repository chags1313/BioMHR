"""Interactive views and notebook-ready image and video displays."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ._msk_paths import (
    SkinClipper,
    contained_segments,
    muscle_segments,
    muscle_tendons,
    tendon_sites,
)
from ._msk_render import _remove_torso_emblem, render
from ._render_scene import (
    camera_angles,
    css,
    floor_bounds,
    floor_grid,
    force_color,
    force_label,
    ground_vectors,
    muscle_colors,
    plotly_camera,
    render_colors,
    render_labels,
    with_force_bounds,
)
from .msk import MSKAnalysis, _mujoco


_LAYERS = ("skin", "skeleton", "muscles")


def _layers(layers):
    if isinstance(layers, str):
        layers = (layers,)
    selected = {"skeleton" if name == "bones" else name for name in layers}
    if not selected or selected - set(_LAYERS):
        raise ValueError("Choose from skin, bones, and muscles.")
    return selected


def _activation(trial, mj, model):
    if trial.dynamics is not None:
        return trial.dynamics
    names, _ = muscle_tendons(mj, model)
    return SimpleNamespace(
        valid=trial.skeleton.valid,
        muscle_names=names,
        activation=np.full((len(trial.time_s), len(names)), np.nan),
    )


def _frame(trial, frame):
    if (
        not isinstance(frame, (int, np.integer))
        or not 0 <= frame < len(trial.time_s)
        or not trial.skeleton.valid[frame]
    ):
        raise ValueError("Choose a valid frame index.")
    return frame


def _force_traces(fig, forces, frame, palette, labels, scale):
    keys, bases, tips, valid = forces
    for k in np.flatnonzero(valid[frame]):
        base, tip = bases[frame, k], tips[frame, k]
        delta = tip - base
        length = np.linalg.norm(delta)
        cone = delta * min(0.28, 0.06 / length)
        trace_color = css(force_color(keys[k], palette))
        name = force_label(keys[k], labels)
        group = f"grf_{keys[k]}"
        x, y, z = np.stack((base, tip - 0.6 * cone)).T
        fig.add_scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line={"color": trace_color, "width": 6},
            name=name,
            legendgroup=group,
            hovertemplate=f"{length / scale:.1f} N<extra>{name}</extra>",
        )
        fig.add_cone(
            x=[tip[0]],
            y=[tip[1]],
            z=[tip[2]],
            u=[cone[0]],
            v=[cone[1]],
            w=[cone[2]],
            anchor="tip",
            sizemode="raw",
            sizeref=1,
            colorscale=[[0, trace_color], [1, trace_color]],
            showscale=False,
            showlegend=False,
            legendgroup=group,
            hoverinfo="skip",
        )


def render_3d(
    trial,
    *,
    frame=0,
    layers=_LAYERS,
    skin_opacity=0.25,
    min_activation=0.0,
    view="camera",
    azimuth=None,
    elevation=None,
    background_color=None,
    colors=None,
    legend_labels=None,
    show_grf=True,
    grf_scale=0.001,
    show_floor=None,
    floor_height_m=None,
    floor_size_m=None,
    floor_grid_m=0.25,
):
    """Return an interactive Plotly view of the fitted trial at one frame."""
    from ._plotly import Figure

    requested = _layers(layers)
    if not (0 <= skin_opacity <= 1 and 0 <= min_activation <= 1):
        raise ValueError(
            "Skin opacity and minimum activation must be between zero and one."
        )
    frame = _frame(trial, frame)
    palette = render_colors(background_color, colors)
    labels = render_labels(legend_labels)
    mj = _mujoco()
    model = trial._live_model()
    if "skeleton" in requested:
        spec = trial.calibration.spec.copy()
        _remove_torso_emblem(spec)
        model = spec.compile()
    data = mj.MjData(model)
    data.qpos[:] = trial.skeleton.qpos[frame]
    mj.mj_fwdPosition(model, data)
    transform = np.asarray(trial.skeleton.quality["input_to_z_up"])
    skin = trial.skin.skin_m[frame] @ transform.T
    if "skin" in requested and not len(skin):
        raise ValueError("This trial needs a fitted skin surface to render that layer.")
    fig = Figure()
    positions = (
        np.stack([v[frame] for v in trial.skeleton.body_origins_m.values()])
        @ transform.T
    )
    low, high = positions.min(axis=0), positions.max(axis=0)

    def mesh(points, faces, layer, opacity=1.0):
        nonlocal low, high
        low, high = (
            np.minimum(low, points.min(axis=0)),
            np.maximum(high, points.max(axis=0)),
        )
        x, y, z = points.T
        i, j, k = faces.T
        fig.add_mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            name=labels[layer],
            color=css(palette[layer]),
            hoverinfo="skip",
            opacity=opacity,
            legendgroup=layer,
            showlegend=True,
        )

    if "skin" in requested:
        mesh(skin, trial.skin.skin_faces, "skin", skin_opacity)
    if "skeleton" in requested:
        vertices, faces, offset = [], [], 0
        for geom in np.flatnonzero(
            (model.geom_group == 0) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
        ):
            mid = model.geom_dataid[geom]
            i, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            j, m = model.mesh_faceadr[mid], model.mesh_facenum[mid]
            v = (
                model.mesh_vert[i : i + n] @ data.geom_xmat[geom].reshape(3, 3).T
                + data.geom_xpos[geom]
            )
            vertices.append(v)
            faces.append(model.mesh_face[j : j + m] + offset)
            offset += len(v)
        if vertices:
            mesh(np.concatenate(vertices), np.concatenate(faces), "bones")
    if "muscles" in requested:
        dyn = _activation(trial, mj, model)
        acts = np.array(
            [model.actuator(str(name)).id for name in dyn.muscle_names], int
        )
        tendons = model.actuator_trnid[acts, 0]
        lines, index = muscle_segments(
            model, data, tendons, tendon_sites(mj, model, tendons)
        )
        if len(skin):
            clipper = SkinClipper(trial.skin.skin_faces, len(skin))
            chosen, spans = clipper.clip(skin, lines)
            lines, index = contained_segments(lines, chosen, spans), index[chosen]
        active = dyn.activation[frame, index]
        visible = (active >= min_activation) | (
            ~np.isfinite(active) & (min_activation == 0)
        )
        levels = np.rint(np.nan_to_num(active, nan=-1.0) * 8).astype(int)
        shown = False
        for step in np.unique(levels[visible]):
            selected = lines[(levels == step) & visible]
            color = muscle_colors(np.nan if step < 0 else step / 8, palette)
            xyz = np.concatenate(
                (selected, np.full((len(selected), 1, 3), np.nan)), axis=1
            ).reshape(-1, 3)
            fig.add_scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="lines",
                line={"color": css(color), "width": 3},
                name=labels["muscles"],
                legendgroup="muscles",
                showlegend=not shown,
                hoverinfo="skip",
            )
            shown = True

    floor_height, forces = ground_vectors(
        trial.dynamics, transform, show_grf, show_floor, floor_height_m, grf_scale
    )
    if forces is not None:
        low, high = with_force_bounds(low, high, forces, [frame])
        _force_traces(fig, forces, frame, palette, labels, grf_scale)
    center = (low + high) / 2
    distance = 2.45
    if floor_height is not None:
        floor = floor_bounds(low, high, floor_height, floor_size_m)
        subject_span = (high - low).max()
        mesh(floor, np.array([[0, 1, 2], [0, 2, 3]]), "floor", 0.90)
        distance *= max(0.55, subject_span / (high - low).max())
        lines = floor_grid(floor, floor_grid_m)
        if len(lines):
            x, y, z = (
                np.concatenate((lines, np.full((len(lines), 1, 3), np.nan)), axis=1)
                .reshape(-1, 3)
                .T
            )
            fig.add_scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line={"color": css(palette["floor_grid"]), "width": 1.2},
                legendgroup="floor",
                showlegend=False,
                hoverinfo="skip",
            )

    _, bearing, pitch = camera_angles(
        trial.skeleton, view, center, frame, azimuth, elevation
    )
    background = css(palette["background"])
    foreground = "#233142" if np.mean(palette["background"]) > 0.6 else "#e7edf5"
    fig.update_layout(
        template="plotly_dark",
        margin={"l": 0, "r": 0, "t": 4, "b": 62},
        paper_bgcolor=background,
        font={"color": foreground},
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.04,
            "yanchor": "top",
            "groupclick": "togglegroup",
            "bgcolor": background,
        },
        scene={
            "aspectmode": "data",
            "bgcolor": background,
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "camera": plotly_camera(bearing, pitch, distance),
        },
    )
    return fig


def _display(
    trial, extension, *, save, filename, frame=None, layers=_LAYERS, **options
):
    from IPython.display import Image, Video

    chosen = _layers(layers)
    if filename is not None and not save:
        raise ValueError("Set save=True to save a filename.")
    dest = Path(
        filename or ("biomhr_frame.png" if extension == ".png" else "biomhr_trial.mp4")
    )
    if save and dest.suffix.lower() != extension:
        raise ValueError(f"The filename needs the {extension} extension.")
    dyn = _activation(trial, _mujoco(), trial._live_model())
    analysis = MSKAnalysis(trial.skeleton, trial.angles, dyn)
    if extension == ".mp4" and "fps" not in options and len(trial.time_s) > 1:
        options["fps"] = float(1 / np.median(np.diff(trial.time_s)))
    with TemporaryDirectory() as tmp:
        path = dest if save else Path(tmp) / ("render" + extension)
        render(
            analysis,
            path,
            frame=frame,
            **{layer: layer in chosen for layer in _LAYERS},
            **options,
        )
        content = path.read_bytes()
    return (
        Image(data=content, format="png")
        if extension == ".png"
        else Video(data=content, embed=True, mimetype="video/mp4")
    )


def render_image(trial, *, frame=0, save=False, filename=None, **options):
    return _display(
        trial,
        ".png",
        frame=_frame(trial, frame),
        save=save,
        filename=filename,
        **options,
    )


def render_video(trial, *, save=False, filename=None, **options):
    return _display(trial, ".mp4", save=save, filename=filename, **options)
