"""Synchronize mapped MHR motion to the active limits of the fitted Myo model."""

from dataclasses import replace
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from ._msk_direct import MHRTargets
from ._msk_hands import _mhr_basis, _model_basis


def _body_chain_joints(model, parent, child):
    joints = []
    while child > 0 and child != parent:
        start = model.body_jntadr[child]
        joints.extend(range(start, start + model.body_jntnum[child]))
        child = model.body_parentid[child]
    return joints if child == parent else []


def _registrations(mj, skin, fit, transform, active):
    calibration = fit.calibration
    model = calibration.model
    mhr = MHRTargets(skin)
    data = mj.MjData(model)
    pose = model.qpos0.copy()
    calibration.coordinates.apply(pose)
    data.qpos[:] = pose
    mj.mj_kinematics(model, data)
    targets = mhr.observations(calibration, data)
    ids = {name: model.body(body).id for name, body in calibration.body_map.items()}
    expected = {
        ids[name]: transform @ frame @ calibration.frame_offsets[name].T
        for name, frame in targets.body_frames.items()
    }

    regions = [
        ("pelvis", "torso", "c_spine3"),
        ("torso", "neck", "c_neck"),
        ("neck", "head", "c_head"),
    ]
    for side in "rl":
        for first, last, node in (
            ("torso", "humerus", "uparm"),
            ("humerus", "ulna", "lowarm"),
            ("ulna", "radius", "wrist_twist"),
            ("radius", "hand", "wrist"),
            ("pelvis", "femur", "upleg"),
            ("femur", "tibia", "lowleg"),
            ("tibia", "talus", "talocrural"),
            ("talus", "calcn", "subtalar"),
            ("calcn", "toes", "ball"),
        ):
            a = first if first in ("pelvis", "torso") else f"{first}_{side}"
            regions.append((a, f"{last}_{side}", f"{side}_{node}"))

    groups = []
    for a, b, node in regions:
        if a not in ids or b not in ids or node not in mhr.index:
            continue
        joints = _body_chain_joints(model, ids[a], ids[b])
        selected = [j for j in joints if active[:, j].any()]
        if selected:
            groups.append((ids[a], ids[b], node, selected))

    for digit in calibration.digits:
        side = digit.side
        hand = ids[f"hand_{side}"]
        change = _model_basis(model, data, side) @ _mhr_basis(mhr, side).T
        hand_basis = expected[hand] @ data.xmat[hand].reshape(3, 3).T
        wrist_motion = np.swapaxes(mhr.motion(f"{side}_wrist"), 1, 2)
        parent = hand
        for node, body_name in zip(digit.nodes, digit.bodies):
            child = model.body(body_name).id
            desired = wrist_motion @ mhr.motion(node)
            expected[child] = (
                hand_basis
                @ change
                @ desired
                @ change.T
                @ data.xmat[child].reshape(3, 3)
            )
            joints = _body_chain_joints(model, parent, child)
            selected = [j for j in joints if active[:, j].any()]
            if selected:
                groups.append((parent, child, node, selected))
            parent = child
    return groups, expected, data


def _corrections(mj, skin, fit):
    model = fit.calibration.model
    joints = np.flatnonzero(
        model.jnt_limited & (model.jnt_type == mj.mjtJoint.mjJNT_HINGE)
    )
    # Coupled coordinates follow their source polynomial on both rigs' fitted chain.
    dependent = {j for j, *_ in fit.calibration.coordinates.couplers}
    joints = [j for j in joints if j not in dependent]
    angles = fit.qpos[:, model.jnt_qposadr[joints]]
    active = np.zeros((len(fit.time_s), model.njnt), np.int8)
    limits = model.jnt_range[joints]
    active[:, joints] = np.isclose(angles, limits[:, 0], atol=2e-5).astype(
        np.int8
    ) - np.isclose(angles, limits[:, 1], atol=2e-5).astype(np.int8)
    if not active.any():
        return {}

    transform = np.asarray(fit.quality["input_to_z_up"])
    groups, desired, data = _registrations(mj, skin, fit, transform, active)
    axes_to_mhr = np.swapaxes(transform @ skin.world_rotation, -1, -2)
    axes_to_mhr = np.broadcast_to(axes_to_mhr, (len(fit.time_s), 3, 3))
    corrections = {}
    for frame in np.flatnonzero(fit.valid & np.any(active, axis=1)):
        data.qpos[:] = fit.qpos[frame]
        mj.mj_kinematics(model, data)
        actual = data.xmat.reshape(-1, 3, 3)
        for parent, child, node, group in groups:
            hits = active[frame, group]
            if (
                not hits.any()
                or not np.isfinite(
                    [desired[parent][frame], desired[child][frame]]
                ).all()
            ):
                continue
            parent_delta = actual[parent] @ desired[parent][frame].T
            child_delta = actual[child] @ desired[child][frame].T
            delta = Rotation.from_matrix(parent_delta.T @ child_delta).as_rotvec()
            axes = data.xaxis[group] @ parent_delta
            angles = np.linalg.lstsq(axes.T, delta, rcond=1e-3)[0]
            outward = angles * hits > np.radians(0.75)
            if not outward.any():
                continue
            change = axes_to_mhr[frame] @ (angles[outward] @ axes[outward])
            corrections.setdefault(node, []).append((frame, change))
    return corrections


def _projector_for_skin(runtime, skin):
    record = skin.quality.get("marker_projection")
    if record is None:
        if np.array_equal(skin.marker_names, runtime.marker_projector.labels):
            return runtime
        return None
    import torch

    from ._mhr import MarkerProjector

    runtime = replace(runtime)
    runtime.marker_projector = MarkerProjector(
        labels=list(skin.marker_names),
        **{
            key: torch.as_tensor(
                value,
                device=runtime.device,
                dtype=torch.long if key == "tri_ids" else torch.float32,
            )
            for key, value in record.items()
        },
    )
    return runtime


def synchronize_skin(skin, fit):
    """Update the MHR controls and re-decode the affected skin frames."""
    from .config import settings
    from .msk import _mujoco
    from .skin import _render_skin, _runtime

    if skin.shape is None or skin.native_parameters.shape[1] == 0:
        return skin, {"projected_frames": 0, "status": "no native MHR shape"}
    path = settings.model_path or settings.cache_dir / "mhr-v1.0.1.pt"
    if not path.is_file():
        return skin, {"projected_frames": 0, "status": "MHR checkpoint unavailable"}
    corrections = _corrections(_mujoco(), skin, fit)
    if not corrections:
        return skin, {"projected_frames": 0, "status": "within mapped limits"}

    try:
        runtime = _projector_for_skin(_runtime(), skin)
    except ImportError:
        return skin, {
            "projected_frames": 0,
            "status": "MHR fitting dependencies unavailable",
        }
    if runtime is None:
        return skin, {
            "projected_frames": 0,
            "status": "original marker projection unavailable",
        }
    character = runtime.model.character_torch
    parents = character.skeleton.joint_parents.cpu().numpy()
    pre = character.skeleton.joint_prerotations.cpu().numpy()
    count = runtime.num_model_params
    matrix = (
        character.parameter_transform.parameter_transform.cpu()
        .numpy()
        .reshape(-1, 7, count + runtime.num_identity)
    )
    static = runtime.static_shape_idx.cpu().numpy()
    available = np.ones(count, bool)
    available[static] = False
    params = skin.native_parameters.copy()
    changed = np.zeros(len(params), dtype=bool)
    controls = set()
    for node, updates in corrections.items():
        index = runtime.joint_names.index(node)
        basis = matrix[index, 3:6, :count]
        columns = available & np.any(np.abs(basis) > 1e-6, axis=0)
        if node == "c_spine3":
            columns &= np.char.startswith(
                np.asarray(runtime.param_names[:count]), "spine3_"
            )
        if not columns.any():
            continue
        indices = np.array([frame for frame, _ in updates], dtype=int)
        change = Rotation.from_rotvec(np.stack([delta for _, delta in updates]))
        state = skin.state_cm[indices]
        parent = Rotation.from_quat(state[:, parents[index], 3:7])
        current = Rotation.from_quat(state[:, index, 3:7])
        local = Rotation.from_quat(pre[index]).inv() * parent.inv() * change * current
        old = skin.native_parameters[indices] @ basis.T
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            new = local.as_euler("xyz")
        # Preserve the nearby Euler branch and any shape terms in the parameter transform.
        alternate = new + np.pi
        alternate[:, 1] = np.pi - new[:, 1]
        difference = (np.stack((new, alternate), axis=1) - old[:, None] + np.pi) % (
            2 * np.pi
        ) - np.pi
        nearest = np.argmin(np.linalg.norm(difference, axis=2), axis=1)
        step = (
            difference[np.arange(len(indices)), nearest]
            @ np.linalg.pinv(basis[:, columns]).T
        )
        take = np.linalg.norm(step, axis=1) > 1e-4
        params[np.ix_(indices[take], columns)] += step[take]
        changed[indices[take]] = True
        if take.any():
            controls.add(node)

    if not changed.any():
        return skin, {
            "projected_frames": 0,
            "status": "no representable correction",
            "remaining_limit_frames": sorted(
                {int(frame) for updates in corrections.values() for frame, _ in updates}
            ),
        }

    frame = np.flatnonzero(changed)
    rotation = np.broadcast_to(skin.world_rotation, (len(params), 3, 3))
    translation = np.broadcast_to(skin.world_translation_m, (len(params), 3))
    corrected = _render_skin(
        runtime,
        skin.shape,
        skin.time_s[frame],
        params[frame],
        rotation[frame],
        translation[frame],
        skin.valid[frame],
        {},
    )
    arrays = {}
    for key in ("state_cm", "skin_m", "markers_m", "q_rad"):
        array = getattr(skin, key).copy()
        array[frame] = getattr(corrected, key)
        arrays[key] = array
    report = {
        "projected_frames": len(frame),
        "frame_indices": frame.tolist(),
        "controls": sorted(controls),
        "status": "projected",
    }
    return replace(skin, native_parameters=params, **arrays), report


def remaining_limit_frames(skin, fit):
    from .msk import _mujoco

    return sorted(
        {
            int(frame)
            for group in _corrections(_mujoco(), skin, fit).values()
            for frame, _ in group
        }
    )
