"""Register the original Myo hand bones to individual MHR finger chains."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ._msk_direct import _plane
from ._geometry import _align


@dataclass
class Digit:
    side: str
    nodes: tuple
    bodies: tuple
    tip: np.ndarray


def _mhr_basis(rig, side):
    length = rig.direction(f"{side}_wrist", f"{side}_middle1")
    width = rig.direction(f"{side}_pinky1", f"{side}_index1")
    return _plane(length, width)


def _model_basis(model, data, side):
    wrist, middle, index, pinky = (
        model.body(f"{part}_{side}").id
        for part in ("lunate", "3proxph", "2proxph", "5proxph")
    )
    return _plane(
        data.xpos[middle] - data.xpos[wrist], data.xpos[index] - data.xpos[pinky]
    )


def bind_digits(spec, model, data, rig, bone_vertices, resize):
    """Fit native finger pivots, bones, inertia and sites to the MHR neutral hand."""
    chains = [("thumb", None, ("firstmc", "proximal_thumb", "distal_thumb"))]
    chains += [
        (
            digit,
            f"{ordinal}mc",
            (f"{number}proxph", f"midph{number}", f"distph{number}"),
        )
        for digit, ordinal, number in [
            ("index", "second", 2),
            ("middle", "third", 3),
            ("ring", "fourth", 4),
            ("pinky", "fifth", 5),
        ]
    ]
    rotations = data.xmat.reshape(-1, 3, 3)
    digits = []
    for side in "rl":
        wrist = data.xpos[model.body(f"lunate_{side}").id]
        transfer = _model_basis(model, data, side) @ _mhr_basis(rig, side).T
        for name, metacarpal, parts in chains:
            nodes = tuple(f"{side}_{name}{part}" for part in ("1", "2", "3", "_null"))
            if not all(node in rig.index for node in nodes):
                continue
            target = [
                wrist + transfer @ rig.direction(f"{side}_wrist", node)
                for node in nodes
            ]
            bodies = tuple(f"{part}_{side}" for part in parts)
            ids = [model.body(body).id for body in bodies]
            original = list(data.xpos[ids])
            segment = original[-1] - original[-2]
            vertices = bone_vertices(model, data, ids[-1])
            projection = (vertices - original[-1]) @ (segment / np.linalg.norm(segment))
            original.append(
                vertices[projection >= np.quantile(projection, 0.95)].mean(axis=0)
            )
            if metacarpal:
                body = model.body(f"{metacarpal}_{side}").id
                ids.insert(0, body)
                original.insert(0, data.xpos[body])
                target.insert(0, data.xpos[body])
            ratios = np.linalg.norm(np.diff(target, axis=0), axis=1) / np.linalg.norm(
                np.diff(original, axis=0), axis=1
            )
            if not np.all((ratios >= 0.35) & (ratios <= 2.5)):
                continue
            parent = model.body_parentid[ids[0]]
            p, R = data.xpos[parent], rotations[parent]
            for i, (body, ratio) in enumerate(zip(ids, ratios)):
                source_axis = original[i + 1] - original[i]
                goal_axis = target[i + 1] - target[i]
                rotation = _align(source_axis, goal_axis) @ rotations[body]
                bone = spec.body(model.body(body).name)
                bone.pos[:] = R.T @ (target[i] - p)
                bone.quat[:] = Rotation.from_matrix(R.T @ rotation).as_quat()[
                    [3, 0, 1, 2]
                ]
                resize(bone, float(ratio))
                p, R = target[i], rotation
            digits.append(Digit(side, nodes, bodies, R.T @ (target[-1] - p)))
    return tuple(digits)


def _rig_points(rig, model, data, digit):
    """Finger positions in the calibrated wrist frame, independent of wrist fit error."""
    side = digit.side
    name = f"{side}_wrist"
    wrist = model.body(f"lunate_{side}").id
    change = _model_basis(model, data, side) @ _mhr_basis(rig, side).T
    coords = (
        np.stack([rig.point(node) for node in digit.nodes], axis=1)
        - rig.point(name)[:, None]
    )
    return coords @ rig.motion(name) @ change.T + data.xpos[wrist]


def _digit_pose(mj, model, data, pose, fingers, frame, iterations):
    jacobian = np.empty((3, model.nv))
    for _ in range(iterations):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        largest = 0.0
        for bodies, tip, dofs, indices, limits, series in fingers:
            target = series[frame]
            valid = np.isfinite(target).all(axis=1)
            if not valid.any():
                continue
            points = np.vstack(
                [
                    data.xpos[bodies],
                    data.xpos[bodies[-1]] + data.xmat[bodies[-1]].reshape(3, 3) @ tip,
                ]
            )
            jac = []
            for body, point in zip([*bodies, bodies[-1]], points):
                mj.mj_jac(model, data, jacobian, None, point, int(body))
                jac.append(jacobian[:, dofs])
            J = np.stack(jac)[valid].reshape(-1, len(dofs))
            error = (target - points)[valid].ravel()
            step = np.linalg.solve(J.T @ J + np.eye(len(dofs)) * 2e-6, J.T @ error)
            old = pose[indices]
            new = np.clip(old + np.clip(step, -0.23, 0.23), limits[:, 0], limits[:, 1])
            largest = max(largest, np.max(np.abs(new - old)))
            pose[indices] = new
        if largest < 1e-5:
            break


def fit_digits(mj, model, data, rig, digits, valid):
    """Fit bounded native finger hinges when the supplied rig has relative motion."""
    base = model.qpos0.copy()
    result = np.broadcast_to(base, (len(valid), len(base))).copy()
    if not digits:
        return result, np.empty(0, int), {"registered_digits": 0, "moving_digits": []}
    data.qpos[:] = base
    mj.mj_kinematics(model, data)
    still, moving = [], []
    indices = []
    for digit in digits:
        if not all(node in rig.index for node in digit.nodes):
            continue
        bodies = [model.body(body).id for body in digit.bodies]
        joints = np.flatnonzero(np.isin(model.jnt_bodyid, bodies))
        q_indices = model.jnt_qposadr[joints]
        targets = _rig_points(rig, model, data, digit)
        usable = valid & np.isfinite(targets).all(axis=(1, 2))
        if not usable.any():
            continue
        center = np.median(targets[usable], axis=0)
        indices.extend(q_indices)
        static = np.max(np.linalg.norm(targets[usable] - center, axis=2)) < 0.0002
        task = (
            bodies,
            digit.tip,
            model.jnt_dofadr[joints],
            q_indices,
            model.jnt_range[joints],
            center[None] if static else targets,
        )
        (still if static else moving).append((digit.nodes[0], task))
    if still:
        _digit_pose(mj, model, data, base, [task for _, task in still], 0, 12)
    result[:] = base
    if moving:
        pose = base.copy()
        for frame in np.flatnonzero(valid):
            if not frame or not valid[frame - 1]:
                pose[:] = base
            _digit_pose(mj, model, data, pose, [task for _, task in moving], frame, 5)
            result[frame] = pose
    return (
        result,
        np.asarray(indices, int),
        {
            "registered_digits": len(still) + len(moving),
            "moving_digits": [name for name, _ in moving],
        },
    )


def digit_rig_error(model, data, rig, digits, qpos, valid, transform, kinematics):
    """Distances of the fitted digit pivots and tips to the original world-space rig."""
    errors = {}
    for digit in digits:
        if not all(node in rig.index for node in digit.nodes):
            continue
        bodies = [model.body(body).id for body in digit.bodies]
        targets = (
            np.stack([rig.point(node) for node in digit.nodes], axis=1) @ transform.T
        )
        errors[digit.nodes[0]] = (
            bodies,
            digit.tip,
            targets,
            np.full((len(valid), 4), np.nan),
        )
    if not errors:
        return {}
    for frame in np.flatnonzero(valid):
        data.qpos[:] = qpos[frame]
        kinematics(model, data)
        for bodies, tip, targets, values in errors.values():
            p = data.xpos[bodies]
            fitted_tip = p[-1] + data.xmat[bodies[-1]].reshape(3, 3) @ tip
            values[frame] = np.linalg.norm(
                np.vstack([p, fitted_tip]) - targets[frame], axis=1
            )
    return {name: values for name, (_, _, _, values) in errors.items()}
