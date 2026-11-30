"""Text-free rendering of a fitted skin, bones and muscle paths."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._msk_paths import (
    PathAudit,
    SkinClipper,
    contained_segments,
    muscle_segments,
    tendon_sites,
)
from .msk import MSKAnalysis, _mujoco
from ._offscreen import offscreen_viewer
from ._render_scene import (
    camera_angles,
    floor_bounds,
    floor_grid,
    ground_vectors,
    muscle_colors,
    render_colors,
    with_force_bounds,
)


@lru_cache(maxsize=1)
def _plain_thorax(asset):
    # MyoFullBody 0.2.5 includes a separate emblem within the binary STL.
    # Restrict the component selection to the reviewed source geometry.
    if (
        hashlib.sha256(asset).hexdigest()
        != "8af304432bf2ca7d9c07de763badbb1df4fab7df7629d499329d5411fa46c212"
    ):
        return None
    stl = np.dtype(
        [("normal", "<f4", (3,)), ("points", "<f4", (3, 3)), ("attr", "<u2")]
    )
    points = np.frombuffer(asset, offset=84, dtype=stl)["points"].reshape(-1, 3)
    vertices, index = np.unique(points, axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    links = coo_matrix(
        (np.ones(faces.size), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
        shape=(len(vertices), len(vertices)),
    )
    _, component = connected_components(links, directed=False)
    membership = component[faces[:, 0]]
    counts = np.bincount(membership)[membership]
    keep = faces[(counts >= 96) & (counts != 15482)]
    used, clean = np.unique(keep, return_inverse=True)
    return vertices[used].ravel().tolist(), clean.ravel().tolist()


def _remove_torso_emblem(spec):
    geom = spec.geom("torso_geom_13")
    if geom is None:
        return
    source = spec.mesh(geom.meshname)
    if source is None or Path(source.file).name != "thorax.stl":
        return
    path = Path(spec.compiler.meshdir) / source.file
    if not path.is_file():
        return
    plain = _plain_thorax(path.read_bytes())
    if plain is None:
        return
    vertices, faces = plain
    mesh = spec.add_mesh(
        name="biomhr_plain_thorax",
        uservert=vertices,
        userface=faces,
        scale=source.scale,
        refpos=source.refpos,
        refquat=source.refquat,
    )
    geom.meshname = mesh.name


def _add_surface(spec, name, vertices, faces, color):
    """Register a fixed-topology render asset. Replay supplies each frame's vertices."""
    faces = np.asarray(faces, dtype=int)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not faces.size
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError(f"{name} needs valid triangular faces.")
    if not np.isfinite(vertices).all():
        raise ValueError(f"{name} contains nonfinite vertices.")
    spec.add_skin(
        name=name,
        rgba=color,
        group=1,
        vert=vertices.ravel().tolist(),
        face=faces.ravel().tolist(),
        bodyname=["world"],
        bindpos=[0.0, 0.0, 0.0],
        bindquat=[1.0, 0.0, 0.0, 0.0],
        vertid=[list(range(len(vertices)))],
        vertweight=[[1.0] * len(vertices)],
    )
    return faces


def _update_surface(scene, index, vertices, faces):
    """Copy the actual vertices and update area-weighted lighting normals."""
    start = scene.skinvertadr[index]
    count = scene.skinvertnum[index]
    view = slice(3 * start, 3 * (start + count))
    scene.skinvert[view] = vertices.ravel()
    tris = vertices[faces]
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    cols = faces.ravel()
    normals = np.column_stack(
        [
            np.bincount(cols, weights=np.repeat(axis, 3), minlength=count)
            for axis in face_normals.T
        ]
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    scene.skinnormal[view] = normals.ravel()


def _draw_muscles(mj, scene, segments, owners, activation, minimum, palette):
    zero, identity = np.zeros(3), np.eye(3).ravel()
    shown = (activation >= minimum) | (~np.isfinite(activation) & (minimum == 0))
    a = np.clip(np.nan_to_num(activation), 0.0, 1.0) ** 0.55
    alpha = np.where(np.isfinite(activation), 0.50 + 0.48 * a, 0.36)
    colors = np.column_stack((muscle_colors(activation, palette), alpha)).astype(
        np.float32
    )
    line = mj.mjtGeom.mjGEOM_LINE
    for (p, q), index in zip(segments[shown[owners]], owners[shown[owners]]):
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Muscle paths exceed MuJoCo render capacity.")
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(geom, line, zero, zero, identity, colors[index])
        mj.mjv_connector(geom, line, 1.25 + 1.65 * a[index], p, q)


def _draw_grf(mj, scene, forces, frame, palette):
    _, bases, tips, valid = forces
    arrow = mj.mjtGeom.mjGEOM_ARROW
    color = np.r_[palette["grf"], 1.0].astype(np.float32)
    for k in np.flatnonzero(valid[frame]):
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Ground reaction vectors exceed MuJoCo render capacity.")
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(geom, arrow, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
        width = min(0.012, np.linalg.norm(tips[frame, k] - bases[frame, k]) * 0.12)
        mj.mjv_connector(geom, arrow, width, bases[frame, k], tips[frame, k])


def _add_floor(mj, spec, corners, spacing, palette):
    box = mj.mjtGeom.mjGEOM_BOX
    for name in ("floor", "floor_grid"):
        spec.add_material(
            name=f"biomhr_{name}",
            rgba=np.r_[palette[name], 1],
            specular=0,
            shininess=0,
        )
    spec.worldbody.add_geom(
        name="biomhr_floor",
        type=box,
        group=5,
        pos=corners.mean(axis=0) - [0, 0, 0.002],
        material="biomhr_floor",
        size=np.r_[np.ptp(corners[:, :2], axis=0) / 2, 0.002],
        contype=0,
        conaffinity=0,
    )
    for segment in floor_grid(corners, spacing):
        span = np.ptp(segment[:, :2], axis=0)
        spec.worldbody.add_geom(
            type=box,
            group=5,
            pos=segment.mean(axis=0) + [0, 0, 0.0005],
            size=np.r_[np.maximum(span / 2, 0.0015), 0.0005],
            material="biomhr_floor_grid",
            contype=0,
            conaffinity=0,
        )


def _set_background(mj, spec, rgb):
    skybox = mj.mjtTexture.mjTEXTURE_SKYBOX
    for texture in list(spec.textures):
        if texture.type == skybox:
            spec.delete(texture)
    spec.add_texture(
        name="biomhr_background",
        type=skybox,
        builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=rgb,
        rgb2=rgb,
        width=16,
        height=16,
    )


def _video(path, width, height, fps):
    executable = shutil.which("ffmpeg")
    if executable is None:
        import imageio_ffmpeg

        executable = imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.Popen(
        [
            executable,
            "-loglevel",
            "error",
            "-y",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def render(
    result,
    path,
    *,
    frame=None,
    size=(720, 720),
    fps=30,
    skin=True,
    skeleton=True,
    muscles=True,
    skin_opacity=0.24,
    min_activation=0.0,
    view="camera",
    azimuth=None,
    elevation=None,
    background_color=None,
    colors=None,
    show_grf=True,
    grf_scale=0.001,
    show_floor=None,
    floor_height_m=None,
    floor_size_m=None,
    floor_grid_m=0.25,
    audit_path=None,
):
    """Write .png or .mp4 with no on-frame text or colorbar."""
    from PIL import Image

    if not isinstance(result, MSKAnalysis):
        raise TypeError("Pass the result of analyze_msk.")
    if not (skin or skeleton or muscles):
        raise ValueError("Enable at least one visual layer.")
    if not (
        0 <= skin_opacity <= 1
        and 0 <= min_activation <= 1
        and np.isfinite(fps)
        and fps > 0
    ):
        raise ValueError("Opacity and activation must be in [0, 1], with positive fps.")
    if isinstance(size, int):
        size = (size, size)
    if len(size) != 2 or any(not isinstance(n, int) or n <= 0 or n % 2 for n in size):
        raise ValueError("Use even positive width and height.")
    width, height = size
    path = Path(path)
    movie = path.suffix.lower() == ".mp4"
    if path.suffix.lower() not in (".mp4", ".png") or (movie and frame is not None):
        raise ValueError("Use .png for one frame or .mp4 for the trial.")
    mj = _mujoco()
    fit, dynamics = result.fit, result.dynamics
    palette = render_colors(background_color, colors)
    if fit._calibration is None:
        raise ValueError(
            "Render from a live analyze_msk result with its calibrated model."
        )
    marker = fit._skin
    if skin and (marker is None or not marker.skin_m.size):
        raise ValueError(
            "Supply the fitted SkinFit with skin geometry, or set skin=False."
        )
    clipper = None
    if muscles and marker is not None and marker.skin_m.size:
        clipper = SkinClipper(marker.skin_faces, marker.skin_m.shape[1])
    if audit_path is not None and clipper is None:
        raise ValueError(
            "A render audit needs a direct MHR fit with skin and muscles enabled."
        )
    if audit_path is not None and Path(audit_path).resolve() == path.resolve():
        raise ValueError("Use distinct paths for the render and the muscle audit.")
    valid = fit.valid.copy()
    if skin or clipper is not None:
        valid &= marker.valid
    good = np.flatnonzero(valid)
    if not len(good) or (
        frame is not None
        and (not isinstance(frame, (int, np.integer)) or frame not in good)
    ):
        raise ValueError("Select a frame with valid fitted data.")
    schedule = [int(good[len(good) // 2]) if frame is None else int(frame)]
    if movie and len(fit.time_s) > 1:
        time = fit.time_s
        sample = np.arange(time[0], time[-1] + 0.5 / fps, 1 / fps)
        i = np.searchsorted(time, sample).clip(1, len(time) - 1)
        schedule = np.where(sample - time[i - 1] <= time[i] - sample, i - 1, i)
    spec = fit._calibration.spec.copy()
    if skeleton:
        _remove_torso_emblem(spec)
    _set_background(mj, spec, palette["background"])
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.quality.offsamples = 2
    transform = np.asarray(fit.quality["input_to_z_up"])
    floor_height, forces = ground_vectors(
        dynamics, transform, show_grf, show_floor, floor_height_m, grf_scale
    )
    indices = np.unique(schedule)
    indices_to_frame = indices[valid[indices]]
    if not len(indices_to_frame):
        indices_to_frame = good
    points = (
        np.stack(list(fit.body_origins_m.values()), axis=1)[indices_to_frame]
        @ transform.T
    )
    low, high = np.nanmin(points, axis=(0, 1)), np.nanmax(points, axis=(0, 1))
    surfaces = []
    if skin:
        surfaces.append(
            (
                "biomhr_skin",
                marker.skin_m,
                marker.skin_faces,
                np.r_[palette["skin"], skin_opacity],
            )
        )
    registered = []
    for name, series, faces, color in surfaces:
        initial = series[indices_to_frame[0]] @ transform.T
        indices = _add_surface(spec, name, initial, faces, color)
        registered.append((name, series, indices))
        # Compute bounds a frame at a time to avoid copying long mesh sequences.
        for frame_index in indices_to_frame:
            mesh = series[frame_index] @ transform.T
            if not np.isfinite(mesh).all():
                raise ValueError(
                    f"{name} contains nonfinite vertices at frame {frame_index}."
                )
            low, high = (
                np.minimum(low, mesh.min(axis=0)),
                np.maximum(high, mesh.max(axis=0)),
            )
    if not surfaces:
        low[2] -= 0.12
        high[2] += 0.30
    low, high = with_force_bounds(low, high, forces, indices_to_frame)
    if floor_height is not None:
        _add_floor(
            mj,
            spec,
            floor_bounds(low, high, floor_height, floor_size_m),
            floor_grid_m,
            palette,
        )
        low[2], high[2] = min(low[2], floor_height), max(high[2], floor_height)
    model = spec.compile()
    if skeleton:
        bones = (model.geom_group == 0) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
        model.geom_rgba[bones] = np.r_[palette["bones"], 1.0]
        model.geom_matid[bones] = -1
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[0] = skeleton
    options.geomgroup[5] = floor_height is not None
    options.sitegroup[:] = 0
    options.skingroup[:] = 0
    options.skingroup[1] = bool(registered)
    options.flags[mj.mjtVisFlag.mjVIS_SKIN] = bool(registered)
    registered = [
        (model.skin(name).id, series, faces) for name, series, faces in registered
    ]
    options.flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (low + high) / 2
    reference = int(indices_to_frame[0])
    view, bearing, camera.elevation = camera_angles(
        fit, view, camera.lookat, reference, azimuth, elevation
    )
    camera.azimuth = bearing
    camera.distance = max(1.0, (high - low).max() * 1.55) / min(1.0, width / height)
    actuator_ids = (
        np.array([model.actuator(str(n)).id for n in dynamics.muscle_names], int)
        if muscles
        else np.empty(0, int)
    )
    tendons = model.actuator_trnid[actuator_ids, 0]
    sites = tendon_sites(mj, model, tendons)
    audit = (
        PathAudit(mj, model, dynamics.muscle_names, sites, clipper.method)
        if audit_path is not None
        else None
    )
    drawn_frames = np.zeros(len(tendons), int) if audit is not None else None
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        temporary = Path(temp.name)
    encoder = None
    try:
        with offscreen_viewer(mj, model, height=height, width=width, max_geom=9000) as viewer:
            if movie:
                encoder = _video(temporary, width, height, fps)
                background = (
                    np.rint(255 * palette["background"]).astype(np.uint8).tobytes()
                )
                blank = background * (width * height)
            for index, i in enumerate(schedule):
                if not valid[i]:
                    encoder.stdin.write(blank)
                    continue
                data.qpos[:] = fit.qpos[i]
                mj.mj_fwdPosition(model, data)
                if view == "rotate":
                    camera.azimuth = bearing + 360 * index / max(1, len(schedule) - 1)
                viewer.update_scene(data, camera=camera, scene_option=options)
                viewer.scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = True
                viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                skin_frame = (
                    marker.skin_m[i] @ transform.T if clipper is not None else None
                )
                for index, series, faces in registered:
                    vertices = (
                        skin_frame
                        if clipper is not None and series is marker.skin_m
                        else series[i] @ transform.T
                    )
                    _update_surface(viewer.scene, index, vertices, faces)
                if muscles:
                    segments, owners = muscle_segments(model, data, tendons, sites)
                    if clipper is not None:
                        selected, spans = clipper.clip(skin_frame, segments)
                        if audit is not None:
                            audit.record(segments, owners, selected, spans)
                        segments = contained_segments(segments, selected, spans)
                        owners = owners[selected]
                    if drawn_frames is not None:
                        present = np.bincount(owners, minlength=len(tendons)) > 0
                        drawn_frames += present & (
                            dynamics.activation[i] >= min_activation
                        )
                    _draw_muscles(
                        mj,
                        viewer.scene,
                        segments,
                        owners,
                        dynamics.activation[i],
                        min_activation,
                        palette,
                    )
                if forces is not None:
                    _draw_grf(mj, viewer.scene, forces, i, palette)
                image = viewer.render()
                if encoder is None:
                    Image.fromarray(image).save(temporary)
                else:
                    encoder.stdin.write(image.tobytes())
            if encoder is not None:
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg failed to encode the video.")
        temporary.replace(path)
        if audit is not None:
            audit_path = Path(audit_path)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            report = audit.report()
            for name, count in zip(dynamics.muscle_names, drawn_frames):
                report["by_muscle"][name]["frames_drawn"] = int(count)
            audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.terminate()
            encoder.wait()
        temporary.unlink(missing_ok=True)
    return path
