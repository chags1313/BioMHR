"""Fit MHR skin and rig states from DataFrames or native model predictions."""

from dataclasses import asdict, replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import SkinOptions, settings
from .inputs import Camera, POSE_TARGETS, _input_table
from .kinematics import _time
from .results import SkinFit, SkinShape


_NATIVE = {
    "sam3d": ("shape_params", "mhr_model_params"),
    "instanthmr": ("shape_params", "mhr_params"),
    "mhr": ("identity_coeffs", "model_parameters"),
}
_POSE = ("mediapipe", "rtmw", "rtmw3d", "pose")
_PELVIS = ("LASI", "RASI", "LPSI", "RPSI")
_HIPS = ("left_hip", "right_hip")
_MHR_TO_CAMERA = np.diag([1.0, -1.0, -1.0])


def _runtime():
    try:
        import torch
        from ._mhr import load_mhr_runtime
    except ImportError as exc:
        raise ImportError("Install BioMHR with its fit extra to fit a skin.") from exc
    path = settings.model_path or settings.cache_dir / "mhr-v1.0.1.pt"
    ctx = SimpleNamespace(
        mhr_model_path=path,
        marker_map_path=settings.asset_dir / "markers30.json",
        device=settings.device,
    )
    torch.set_num_threads(settings.threads)
    runtime = load_mhr_runtime(ctx)
    for param in runtime.model.parameters():
        param.requires_grad_(False)
    return runtime


def _projector(runtime, mapping):
    import torch
    from ._mhr import MarkerProjector

    stock = runtime.marker_projector.ensure_autograd_safe()
    if mapping is None:
        runtime = replace(runtime)
        runtime.marker_projector, runtime.anchor_names = stock, _PELVIS
        return runtime
    labels = list(stock.labels)
    fields = {
        name: getattr(stock, name).clone()
        for name in ("tri_ids", "bary", "normal_sign", "normal_offset_cm")
    }
    for label, item in mapping.attachments.items():
        if item.face >= len(runtime.faces):
            raise ValueError(
                f"Face {item.face} for {label!r} is outside the MHR reference mesh."
            )
        values = {
            "tri_ids": runtime.faces[item.face],
            "bary": item.barycentric,
            "normal_sign": 1.0,
            "normal_offset_cm": item.offset_m * 100,
        }
        i = labels.index(label) if label in labels else len(labels)
        for key, value in values.items():
            array = fields[key]
            row = torch.as_tensor(value, device=runtime.device, dtype=array.dtype)
            if i == len(labels):
                fields[key] = torch.cat((array, row[None]))
            else:
                array[i] = row
        if i == len(labels):
            labels.append(label)
    if not set(mapping.anchors) <= set(labels):
        raise ValueError(
            "Every configured pelvis anchor needs a marker or a surface attachment."
        )
    runtime = replace(runtime)
    runtime.marker_projector = MarkerProjector(labels=labels, **fields)
    runtime.anchor_names = tuple(mapping.anchors)
    return runtime


def _options(options, align):
    from ._ik import IKConfig

    opt = options or SkinOptions()
    if not isinstance(opt, SkinOptions):
        raise TypeError("options must be a SkinOptions instance.")
    counts = (
        opt.calibration_steps,
        opt.calibration_frames,
        opt.coarse_steps,
        opt.refine_steps,
        opt.batch_frames,
        opt.coarse_stride,
        opt.minimum_points,
    )
    if any(not isinstance(n, int) or n <= 0 for n in counts):
        raise ValueError(
            "Fitting steps, batch size, and observation counts must be positive integers."
        )
    if (
        min(opt.learning_rate, opt.robust_beta_mm, opt.maximum_gap_s) <= 0
        or min(opt.smoothing_seconds, opt.velocity_weight, opt.pose_prior_weight) < 0
    ):
        raise ValueError("Check fitting tolerances and regularization.")
    return IKConfig(
        fixed_girdle=opt.fixed_girdle,
        body_calibration_steps=opt.calibration_steps,
        body_calibration_frames=opt.calibration_frames,
        coarse_steps=opt.coarse_steps,
        refine_steps=opt.refine_steps,
        batch_frames=opt.batch_frames,
        overlap_frames=min(32, opt.batch_frames // 4),
        coarse_stride=opt.coarse_stride,
        learning_rate=opt.learning_rate,
        robust_beta_cm=opt.robust_beta_mm / 10,
        velocity_weight=opt.velocity_weight,
        pose_prior_weight=opt.pose_prior_weight,
        minimum_points=opt.minimum_points,
        maximum_gap_s=opt.maximum_gap_s,
        smooth_seconds=opt.smoothing_seconds,
        smoothing=opt.smoothing_seconds > 0,
        alignment_names=tuple(align),
        progress=opt.progress,
    )


def _observations(df, source, mapping, units, coordinate_frame, runtime):
    obs = _input_table(
        df, source, mapping, units=units, coordinate_frame=coordinate_frame
    )
    if source == "markers":
        runtime = _projector(runtime, obs.map)
        names = runtime.marker_projector.labels
        anchors = runtime.anchor_names
        joints = None
        align = tuple(
            dict.fromkeys((*anchors, "LSHO", "RSHO", "CLAV", "STRN", *obs.names))
        )
    else:
        runtime = _projector(runtime, None)
        joints = {
            **POSE_TARGETS,
            **{n: n for n in obs.names if n in runtime.joint_names},
        }
        names, anchors = list(joints), _HIPS
        align = (*anchors, "left_shoulder", "right_shoulder")
    if unknown := set(obs.names) - set(names):
        raise ValueError(f"Unmapped {source} landmarks: {', '.join(sorted(unknown))}.")
    if missing := set(anchors) - set(obs.names):
        raise ValueError(
            f"Missing pose origin or pelvis anchors: {', '.join(sorted(missing))}."
        )
    points = np.full((len(obs.time_s), len(names), obs.points.shape[-1]), np.nan)
    weights = np.zeros(points.shape[:2])
    ids = [names.index(n) for n in obs.names]
    points[:, ids], weights[:, ids] = obs.points, obs.confidence
    pelvis = [names.index(n) for n in anchors]
    valid = (weights[:, pelvis] > 0).all(axis=1)
    weights[~valid] = 0.0
    return runtime, obs, names, joints, align, pelvis, points, weights


def _matrix_column(df, name, width, *, required=True):
    if name not in df and not required:
        return np.zeros((len(df), width), dtype=np.float32)
    if name not in df:
        raise ValueError(
            f"DataFrame needs a {name!r} column containing native parameter vectors."
        )
    try:
        arr = np.stack(df[name].to_list()).astype(np.float32)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Each {name} value must be a vector of length {width}."
        ) from exc
    if arr.shape != (len(df), width):
        raise ValueError(f"Each {name} value must be a vector of length {width}.")
    return arr


def _finish_shape(runtime, body, source, quality):
    import torch

    neutral = np.asarray(body["base"], np.float32).copy()
    neutral[runtime.pose_idx.cpu().numpy()] = 0.0
    with torch.no_grad():
        mesh, rig = runtime.forward_parameters(neutral, identity=body["identity"])
    return SkinShape(
        mesh[0].cpu().numpy() * (body["scale"] / 100),
        runtime.faces.copy(),
        rig[0].cpu().numpy(),
        np.asarray(runtime.joint_names),
        body,
        {"source": source, **quality},
    )


def _shape_from_native(df, source, runtime):
    identity_name, model_name = _NATIVE[source]
    identity = _matrix_column(df, identity_name, runtime.num_identity)
    params = _matrix_column(df, model_name, runtime.num_model_params, required=False)
    static = runtime.static_shape_idx.cpu().numpy()
    good = np.isfinite(identity).all(axis=1) & np.isfinite(params[:, static]).all(
        axis=1
    )
    if "confidence" in df:
        good &= np.asarray(df.confidence, float) > 0.0
    if not good.any():
        raise ValueError("No finite native shape predictions.")
    body = {
        "base": np.zeros(runtime.num_model_params, np.float32),
        "identity": np.median(identity[good], axis=0),
        "scale": 1.0,
    }
    body["base"][static] = np.median(params[good][:, static], axis=0)
    quality = {
        "metric_scale": "model_estimate",
        "calibration_rows": np.flatnonzero(good).tolist(),
    }
    return _finish_shape(runtime, body, source, quality)


def _fit_shape(runtime, points, weights, pelvis, joints, align, source, options):
    from ._shape_fit import calibrate_body

    if points.shape[-1] != 3:
        raise ValueError(
            "For a pixel-based pose fit, provide a shape from native MHR output or a 3D calibration."
        )
    centered = (points - points[:, pelvis].mean(axis=1, keepdims=True)) * 100
    if source.units == "relative":
        centered *= _relative_scale(points, weights, runtime, align, names=list(joints))
    body, quality = calibrate_body(
        runtime,
        centered,
        weights,
        "markers" if joints is None else "pose",
        _options(options, align),
        joints,
    )
    return _finish_shape(
        runtime,
        body,
        "markers" if joints is None else "pose",
        {
            "metric_scale": "marker_calibrated" if joints is None else "model_estimate",
            **quality,
        },
    )


def skin_fit_shape(
    df,
    *,
    source="markers",
    mapping=None,
    units=None,
    coordinate_frame=None,
    height_m=None,
    volume_constraint=None,
    options=None,
):
    """Create a participant shape from marker, pose, or native MHR DataFrames."""
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        raise TypeError("Pass a nonempty pandas DataFrame for calibration.")
    runtime = _runtime()
    if source in _NATIVE:
        shape = _shape_from_native(df, source, runtime)
    else:
        if source != "markers" and source not in _POSE:
            raise ValueError(f"Unknown shape source {source!r}.")
        runtime, obs, _, joints, align, pelvis, points, weights = _observations(
            df, source, mapping, units, coordinate_frame, runtime
        )
        if points.shape[-1] == 2 and height_m is not None:
            body = {
                "base": np.zeros(runtime.num_model_params, np.float32),
                "identity": np.zeros(runtime.num_identity, np.float32),
                "scale": 1.0,
            }
            shape = _finish_shape(runtime, body, source, {"shape_initialization": "reference_mhr"})
        else:
            shape = _fit_shape(
                runtime, points, weights, pelvis, joints, align, obs, options
            )
    shape = _set_height(shape, height_m)
    return shape if volume_constraint is None else _constrain_volume(runtime, shape, volume_constraint)


def _set_height(shape, height_m, *, measured=True):
    if height_m is None:
        return shape
    if not np.isfinite(height_m) or height_m <= 0:
        raise ValueError("height_m must be positive and finite.")
    factor = height_m / np.ptp(shape.vertices_m[:, 1])
    quality = dict(shape.quality)
    if measured:
        quality.update(metric_scale="height_calibrated", height_m=float(height_m))
    body = {**shape.body, "scale": shape.body["scale"] * factor}
    return replace(shape, vertices_m=shape.vertices_m * factor, body=body, quality=quality)


def _constrain_volume(runtime, shape, constraint):
    from .volume import _mesh_volume, _refine_identity

    _check_shape(shape, runtime)
    initial = _mesh_volume(shape.vertices_m, shape.faces)
    body, height = _refine_identity(runtime, shape, constraint)
    result = _set_height(
        _finish_shape(runtime, body, shape.quality.get("source", "mhr"), shape.quality),
        height, measured=False,
    )
    achieved = _mesh_volume(result.vertices_m, result.faces)
    result.quality["volume_constraint"] = {
        **asdict(constraint), "initial_volume_m3": initial, "fitted_volume_m3": achieved,
        "relative_error": achieved / constraint.volume_m3 - 1,
        "preserved_height_m": height,
    }
    return result


def constrain_body_volume(shape, constraint, *, height_m=None):
    """Refine an existing neutral SkinShape with a VolumeConstraint."""
    if not isinstance(shape, SkinShape):
        raise TypeError("Pass a BioMHR SkinShape.")
    return _constrain_volume(_runtime(), _set_height(shape, height_m), constraint)


def _relative_scale(points, weights, runtime, align, names, shape=None):
    if shape is None:
        import torch

        with torch.no_grad():
            _, raw = runtime.forward_parameters(
                runtime.zeros_params(1), apply_pose_correctives=False
            )
        neutral = raw[0].cpu().numpy()[:, :3] / 100
    else:
        neutral = shape.state_cm[:, :3] * (shape.body["scale"] / 100)
    ratios = []
    for link in (
        ("left_hip", "right_hip"),
        ("left_shoulder", "right_shoulder"),
        ("left_knee", "left_ankle"),
        ("right_knee", "right_ankle"),
    ):
        a, b = (names.index(name) for name in link)
        p, q = (runtime.joint_names.index(POSE_TARGETS[name]) for name in link)
        measured = np.linalg.norm(points[:, a] - points[:, b], axis=1)
        usable = (weights[:, a] > 0) & (weights[:, b] > 0) & (measured > 1e-9)
        ratios.extend(
            (np.linalg.norm(neutral[p] - neutral[q]) / measured[usable]).tolist()
        )
    if not ratios:
        raise ValueError(
            "Relative 3D poses need observed hip, shoulder or shank spans for model scale."
        )
    return float(np.median(ratios))


def _check_shape(shape, runtime):
    if not isinstance(shape, SkinShape) or not np.array_equal(
        shape.rig_names, runtime.joint_names
    ):
        raise ValueError("The supplied shape must use this MHR model's joint layout.")
    if not np.array_equal(shape.faces, runtime.faces):
        raise ValueError("The supplied shape uses a different MHR mesh topology.")


def _render_skin(
    runtime, shape, time, params, rotation, translation, valid, quality, alignment=None
):
    import torch

    _check_shape(shape, runtime)
    params = np.asarray(params, np.float32)
    safe = np.where(valid[:, None], params, shape.body["base"])
    scale = shape.body["scale"] / 100
    vertices = np.empty((len(time), len(shape.vertices_m), 3), np.float32)
    states = np.empty((len(time), *shape.state_cm.shape), np.float32)
    markers = np.empty((len(time), len(runtime.marker_projector.labels), 3))
    if alignment is not None:
        translation = translation.copy()
    with torch.no_grad():
        for start in range(0, len(time), 64):
            stop = min(start + 64, len(time))
            verts, state = runtime.forward_parameters(
                safe[start:stop], identity=shape.body["identity"]
            )
            pts = (
                runtime.marker_projector.markers_from_vertices(verts).cpu().numpy()
                * scale
            )
            R, tr = rotation[start:stop], translation[start:stop]
            if alignment is not None:
                marker_ids, joint_ids = alignment
                anchors = (
                    pts[:, marker_ids]
                    if joint_ids is None
                    else state[:, joint_ids, :3].cpu().numpy() * scale
                )
                tr -= np.einsum("fij,fj->fi", R, anchors.mean(axis=1))
            vertices[start:stop] = (
                verts.cpu().numpy() * scale @ R.transpose(0, 2, 1) + tr[:, None]
            )
            states[start:stop] = state.cpu().numpy()
            markers[start:stop] = pts @ R.transpose(0, 2, 1) + tr[:, None]
    vertices[~valid], states[~valid], markers[~valid] = np.nan, np.nan, np.nan
    quality = {
        "metric_scale": shape.quality.get("metric_scale"),
        "neutral_state_cm": shape.state_cm,
        "valid_frames": int(valid.sum()),
        **quality,
    }
    return SkinFit(
        time,
        vertices,
        runtime.faces,
        states,
        params[:, runtime.pose_idx.cpu().numpy()],
        params,
        shape.rig_names,
        markers,
        np.asarray(runtime.marker_projector.labels),
        valid,
        shape.body,
        rotation,
        translation,
        quality,
        shape,
    )


def _native_pose(
    df, source, shape, up_axis, coordinate_frame, world_translation_m, camera=None
):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Use a DataFrame of native MHR outputs.")
    if "time_s" not in df:
        raise ValueError("Native motion needs a time_s column.")
    time = _time(df.time_s.to_numpy(), 1)
    runtime = _projector(_runtime(), None)
    shape = shape if shape is not None else _shape_from_native(df, source, runtime)
    _check_shape(shape, runtime)
    params = _matrix_column(df, _NATIVE[source][1], runtime.num_model_params)
    static = runtime.static_shape_idx.cpu().numpy()
    params[:, static] = shape.body["base"][static]
    valid = np.isfinite(params).all(axis=1)
    if up_axis not in ("Y", "Z"):
        raise ValueError("Use Y- or Z-up coordinates.")
    from scipy.spatial.transform import Rotation

    R = (
        Rotation.from_euler("x", 90, degrees=True).as_matrix()
        if up_axis == "Z"
        else np.eye(3)
    )
    if camera is not None and not isinstance(camera, Camera):
        raise TypeError("Pass a BioMHR Camera.")
    calibrated = camera is not None and camera.world_rotation is not None
    if source == "instanthmr" and coordinate_frame == "camera":
        if world_translation_m is not None:
            raise ValueError(
                "Use the camera_translation_m column with camera-relative InstantHMR poses."
            )
        camera_translation = _matrix_column(df, "camera_translation_m", 3)
        valid &= np.isfinite(camera_translation).all(axis=1)
        if calibrated:
            camera_to_output = camera.world_rotation
            camera_origin = camera.world_translation_m
        else:
            camera_to_output = R @ _MHR_TO_CAMERA
            camera_origin = np.zeros(3)
        R = camera_to_output @ _MHR_TO_CAMERA
        origin = camera_translation @ camera_to_output.T + camera_origin
        world = calibrated
        camera_view = {"position_world_m": camera_origin.tolist()}
    else:
        origin = _translation(world_translation_m, len(time))
        world = coordinate_frame == "world" and world_translation_m is not None
        camera_view = {"towards_camera_world": R[:, 2].tolist()}
        if calibrated:
            if coordinate_frame != "world":
                raise ValueError(
                    "Place native poses in world coordinates before supplying camera extrinsics."
                )
            camera_view = {"position_world_m": camera.world_translation_m.tolist()}
    if not valid.any():
        raise ValueError("No valid native MHR frames.")
    return _render_skin(
        runtime,
        shape,
        time,
        params,
        np.broadcast_to(R, (len(time), 3, 3)),
        origin,
        valid,
        {
            "source": source,
            "world_calibrated": world,
            "render_camera": camera_view,
            "options": {"world_up_axis": up_axis},
        },
    )


def _translation(value, length):
    if value is None:
        return np.zeros((length, 3))
    out = np.asarray(value, float)
    if out.shape not in ((3,), (length, 3)) or not np.isfinite(out).all():
        raise ValueError(
            "world_translation_m needs a finite XYZ vector or time × XYZ array."
        )
    return np.broadcast_to(out, (length, 3))


def _fit_skin(
    df,
    source,
    mapping,
    shape,
    units,
    up_axis,
    coordinate_frame,
    camera,
    world_translation_m,
    options,
):
    if source in _NATIVE:
        return _native_pose(
            df, source, shape, up_axis, coordinate_frame, world_translation_m, camera
        )
    if source != "markers" and source not in _POSE:
        raise ValueError(f"Unknown input source {source!r}.")
    if up_axis not in ("Y", "Z"):
        raise ValueError("Use Y- or Z-up coordinates.")
    import torch
    from ._ik import SparseMarkerDecoder, fit_stream, motion_limits, rotation6d

    started = perf_counter()
    runtime, obs, names, joints, align, pelvis, points, weights = _observations(
        df, source, mapping, units, coordinate_frame, _runtime()
    )
    if shape is None:
        shape = _fit_shape(
            runtime, points, weights, pelvis, joints, align, obs, options
        )
    _check_shape(shape, runtime)
    cfg = _options(options, align)
    native_ids = (
        [runtime.joint_names.index(name) for name in joints.values()]
        if joints
        else None
    )
    known_world = obs.coordinate_frame == "world" and obs.units not in (
        "px",
        "relative",
    )
    world_t = _translation(world_translation_m, len(obs.time_s))
    angle_quality = {}
    alignment = None
    if obs.units == "px":
        if not isinstance(camera, Camera):
            raise ValueError("Pixel coordinates need a calibrated Camera.")
        from ._projection import fit_pixels

        params, R, T, valid, residual = fit_pixels(
            runtime, shape, obs.time_s, points, weights, native_ids, cfg, camera, pelvis
        )
        known_world = camera.world_rotation is not None
        if not known_world and up_axis == "Z":
            from scipy.spatial.transform import Rotation

            to_z = Rotation.from_euler("x", 90, degrees=True).as_matrix()
            R, T = to_z @ R, T @ to_z.T
        angle_quality["pixel_residual"] = residual
        if known_world:
            angle_quality["render_camera"] = {
                "position_world_m": camera.world_translation_m.tolist()
            }
        else:
            direction = [0.0, 0.0, 1.0] if up_axis == "Y" else [0.0, -1.0, 0.0]
            angle_quality["render_camera"] = {"towards_camera_world": direction}
    else:
        if obs.units == "relative":
            points *= _relative_scale(points, weights, runtime, align, names, shape)
        centers = points[:, pelvis].mean(axis=1)
        centered = (points - centers[:, None]) * 100
        lo, hi = motion_limits(runtime, cfg)
        neutral = torch.zeros_like(lo).clamp(lo, hi)
        if joints is None:
            decoder = SparseMarkerDecoder(runtime, shape.body).eval()
            scale = shape.body["scale"]
            project = lambda values: decoder(values) * scale
        else:
            from ._projection import JointDecoder

            project = JointDecoder(runtime, shape, native_ids, pelvis)
        key = "marker" if joints is None else "pose"
        subject = SimpleNamespace(
            cfg=cfg,
            device=runtime.device,
            lo=lo,
            hi=hi,
            neutral=neutral,
            body_hash="",
            marker_names=names,
            pose_point_names=names,
        )
        setattr(subject, key + "_decoder", project)
        setattr(
            subject, "neutral_" + key, project(neutral[None]).detach().cpu().numpy()[0]
        )
        solved = fit_stream(
            subject,
            obs.time_s,
            centered,
            weights,
            "markers" if joints is None else "pose",
        )
        valid = solved["valid"]
        R = (
            rotation6d(torch.as_tensor(np.nan_to_num(solved["root_rotation6d"])))
            .cpu()
            .numpy()
        )
        R[~valid] = np.eye(3)
        params = np.tile(shape.body["base"], (len(obs.time_s), 1))
        params[:, runtime.pose_idx.cpu().numpy()] = solved["q_filtered_rad"]
        alignment = (pelvis, None if joints is None else np.asarray(native_ids)[pelvis])
        T = centers.copy()
        T[~valid] = 0.0
        if camera is not None:
            if not isinstance(camera, Camera) or obs.coordinate_frame != "camera":
                raise ValueError(
                    "Camera placement applies to camera-frame observations."
                )
            if camera.world_rotation is not None:
                R = camera.world_rotation @ R
                T = T @ camera.world_rotation.T + camera.world_translation_m
                known_world = obs.units != "relative"
                angle_quality["render_camera"] = {
                    "position_world_m": camera.world_translation_m.tolist()
                }
        if obs.coordinate_frame == "camera" and "render_camera" not in angle_quality:
            direction = np.array([0.0, 0.0, -1.0])
            if obs.map.axes is not None:
                direction = np.asarray(obs.map.axes) @ direction
            angle_quality["render_camera"] = {
                "towards_camera_world": direction.tolist()
            }
        if world_translation_m is not None and obs.coordinate_frame == "root":
            known_world = obs.units != "relative"
        angle_quality["landmark_rmse_mm"] = solved["fit_residual_mm"]
    quality = {
        "source": source,
        "world_calibrated": bool(known_world),
        "options": {"world_up_axis": up_axis},
        "elapsed_seconds": perf_counter() - started,
        "observed_landmarks": list(obs.names),
        **angle_quality,
    }
    if source == "markers" and obs.map.attachments:
        quality["marker_projection"] = {
            name: getattr(runtime.marker_projector, name).cpu().numpy()
            for name in ("tri_ids", "bary", "normal_sign", "normal_offset_cm")
        }
    return _render_skin(
        runtime, shape, obs.time_s, params, R, T + world_t, valid, quality, alignment
    )


def skin_fit_markers(
    df,
    *,
    mapping=None,
    shape=None,
    units=None,
    up_axis="Y",
    coordinate_frame=None,
    options=None,
):
    """Fit a metric marker DataFrame using the built-in marker set or a MarkerMap."""
    return _fit_skin(
        df,
        "markers",
        mapping,
        shape,
        units,
        up_axis,
        coordinate_frame,
        None,
        None,
        options,
    )


def skin_fit_pose(
    df,
    *,
    source="mediapipe",
    mapping=None,
    shape=None,
    units=None,
    up_axis="Y",
    coordinate_frame=None,
    camera=None,
    world_translation_m=None,
    options=None,
):
    """Fit pose observations or decode native MHR frames."""
    return _fit_skin(
        df,
        source,
        mapping,
        shape,
        units,
        up_axis,
        coordinate_frame,
        camera,
        world_translation_m,
        options,
    )


def skin_from_smpl(
    df,
    *,
    converter,
    variant="smpl",
    up_axis="Y",
    world_translation_m=None,
    coordinate_frame=None,
):
    """Convert SMPL/SMPL-X vertices in metres using Meta's SMPL–MHR converter."""
    if variant not in ("smpl", "smplx"):
        raise ValueError("Use variant='smpl' or 'smplx'.")
    if not isinstance(df, pd.DataFrame) or not {"vertices_m", "time_s"} <= set(
        df.columns
    ):
        raise TypeError("Pass a DataFrame with time_s and vertices_m columns.")
    vertices = np.stack(df.vertices_m.to_list())
    if vertices.ndim != 3 or vertices.shape[-1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Each SMPL frame needs finite vertex coordinates in metres.")
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install the fit extra for SMPL conversion.") from exc
    expected_vertices = {"smpl": 6890, "smplx": 10475}
    if vertices.shape[1] != expected_vertices[variant]:
        raise ValueError(
            f"Expected {expected_vertices[variant]} vertices for {variant}."
        )
    result = converter.convert_smpl2mhr(smpl_vertices=vertices, single_identity=True)
    data = result.result_parameters

    def array(key):
        val = data[key]
        return (
            val.detach().cpu().numpy()
            if isinstance(val, torch.Tensor)
            else np.asarray(val)
        )

    identity = array("identity_coeffs")
    if len(identity) == 1 or identity.ndim == 1:
        identity = np.broadcast_to(identity, (len(df), identity.shape[-1]))
    native = pd.DataFrame(
        {
            "time_s": df.time_s,
            "model_parameters": list(array("lbs_model_params")),
            "identity_coeffs": list(identity),
        }
    )
    return _native_pose(
        native, "mhr", None, up_axis, coordinate_frame, world_translation_m
    )
