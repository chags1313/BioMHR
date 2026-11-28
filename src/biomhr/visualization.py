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
from .msk import MSKAnalysis, _mujoco


_LAYERS = ("skin", "skeleton", "muscles")


def _layers(layers):
    selected = set(layers)
    if not selected or selected - set(_LAYERS):
        raise ValueError("Choose from skin, skeleton, and muscles.")
    return selected


def _activation(trial, mj, model):
    if (
        trial.dynamics is not None
        and trial.dynamics.quality["recruitment"] != "disabled"
    ):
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


def render_3d(trial, *, frame=0, layers=_LAYERS, skin_opacity=0.25):
    """Return an interactive Plotly scene for one frame."""
    import plotly.graph_objects as go

    requested = _layers(layers)
    if not 0 <= skin_opacity <= 1:
        raise ValueError("skin_opacity must be between zero and one.")
    frame = _frame(trial, frame)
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
    fig = go.Figure()

    def mesh(points, faces, name, color, opacity=1.0):
        x, y, z = points.T
        i, j, k = faces.T
        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                name=name,
                color=color,
                hoverinfo="skip",
                opacity=opacity,
                showlegend=True,
            )
        )

    if "skin" in requested:
        mesh(skin, trial.skin.skin_faces, "Skin", "#a6c9db", skin_opacity)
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
            mesh(np.concatenate(vertices), np.concatenate(faces), "Skeleton", "#f0e7d2")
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
        levels = np.rint(np.nan_to_num(active, nan=-1.0) * 8).astype(int)
        for step in (-8, *range(9)):
            selected = lines[levels == step]
            if len(selected) == 0:
                continue
            a = (max(step, 0) / 8) ** 0.55
            color = (
                [0.51, 0.55, 0.60]
                if step < 0
                else [0.16 + 0.84 * a, 0.32 + 0.37 * a, 0.72 - 0.54 * a]
            )
            rgb = np.rint(255 * np.array(color)).astype(int)
            xyz = np.concatenate(
                (selected, np.full((len(selected), 1, 3), np.nan)), axis=1
            ).reshape(-1, 3)
            fig.add_trace(
                go.Scatter3d(
                    x=xyz[:, 0],
                    y=xyz[:, 1],
                    z=xyz[:, 2],
                    mode="lines",
                    line={"color": f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", "width": 3},
                    name="Muscles",
                    legendgroup="muscles",
                    showlegend=not any(t.name == "Muscles" for t in fig.data),
                    hoverinfo="skip",
                )
            )
    fig.update_layout(
        template="plotly_dark",
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="#141921",
        legend={"groupclick": "togglegroup"},
        scene={
            "aspectmode": "data",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "camera": {"eye": {"x": 0.26, "y": -2.8, "z": 0.28}},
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
