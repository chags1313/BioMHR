"""Model-defined anatomical coordinates for a fitted skeleton."""

from functools import lru_cache
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation


VERSION = "biomhr-clinical-1"


SINGULARITY_DEG = 1.0


def coordinate_definitions():
    result = []
    # A fixed anatomical reference, shared by every method, not a trial zero.
    definitions = [
        (
            "shoulder",
            "flexion",
            "acromial",
            "arm_flex",
            1,
            0,
            "sagittal",
            "Flexion (+) / extension (-)",
        ),
        (
            "shoulder",
            "abduction",
            "acromial",
            "arm_add",
            -1,
            0,
            "frontal",
            "Abduction (+) / adduction (-)",
        ),
        (
            "shoulder",
            "internal_rotation",
            "acromial",
            "arm_rot",
            1,
            0,
            "transverse",
            "Internal (+) / external (-) rotation",
        ),
        (
            "elbow",
            "flexion",
            "elbow",
            "elbow_flex",
            1,
            0,
            "sagittal",
            "Flexion (+) / extension (-)",
        ),
        (
            "elbow",
            "supination",
            "radioulnar",
            "pro_sup",
            1,
            -90,
            "transverse",
            "Supination (+) / pronation (-); native pro_sup minus 90 deg",
        ),
        (
            "wrist",
            "flexion",
            "radius_hand",
            "wrist_flex",
            1,
            0,
            "sagittal",
            "Native wrist flexion (+) / extension (-)",
        ),
        (
            "wrist",
            "radial_deviation",
            "radius_hand",
            "wrist_dev",
            -1,
            0,
            "frontal",
            "Radial (+) / ulnar (-) deviation",
        ),
        (
            "hip",
            "flexion",
            "hip",
            "hip_flexion",
            1,
            0,
            "sagittal",
            "Flexion (+) / extension (-)",
        ),
        (
            "hip",
            "abduction",
            "hip",
            "hip_adduction",
            -1,
            0,
            "frontal",
            "Abduction (+) / adduction (-)",
        ),
        (
            "hip",
            "internal_rotation",
            "hip",
            "hip_rotation",
            1,
            0,
            "transverse",
            "Internal (+) / external (-) rotation",
        ),
        (
            "knee",
            "flexion",
            "walker_knee",
            "knee_angle",
            1,
            0,
            "sagittal",
            "Flexion (+) / extension (-); native coupled knee",
        ),
        (
            "ankle",
            "dorsiflexion",
            "ankle",
            "ankle_angle",
            1,
            0,
            "sagittal",
            "Dorsiflexion (+) / plantarflexion (-); tibia to talus",
        ),
        (
            "ankle",
            "inversion",
            "subtalar",
            "subtalar_angle",
            1,
            0,
            "frontal",
            "Inversion (+) / eversion (-); talus to calcaneus",
        ),
    ]
    for side in ["l", "r"]:
        for major, component, joint, native, sign, offset, family, label in definitions:
            result.append(
                dict(
                    name=side + "_" + major + "_" + component,
                    joint=side + "_" + major,
                    component=component,
                    native_joint=joint + "_" + side,
                    native_coordinate=native + "_" + side,
                    sign=sign,
                    offset_deg=offset,
                    family=family,
                    label=label,
                    shoulder_definition="humerothoracic, torso-to-humerus"
                    if major == "shoulder"
                    else "",
                    convention="BioMHR anatomical joint coordinate convention",
                )
            )
    return result


DEFINITIONS = coordinate_definitions()


@lru_cache(maxsize=1)
def joint_metadata():
    return json.loads(
        (Path(__file__).with_name("assets") / "clinical_model.json").read_text(
            encoding="utf-8"
        )
    )


def _offset(spec, which):
    return Rotation.from_euler("XYZ", spec[which + "Frame"]["orientation"]).as_matrix()


def joint_rotations(frames, metadata):
    wanted = {d["native_joint"] for d in DEFINITIONS}
    result = {}
    for j in metadata["joints"]:
        if j["name"] in wanted:
            result[j["name"]] = (
                _offset(j, "parent").T
                @ np.swapaxes(frames[j["parentBody"]], -1, -2)
                @ frames[j["childBody"]]
                @ _offset(j, "child")
            )
    return result


def _runs(valid, t):
    valid = np.asarray(valid, bool)
    t = np.asarray(t, float)
    delta = np.diff(t)
    positive = delta[delta > 0]
    gap = 3 * np.median(positive) if len(positive) else np.inf
    ids = np.flatnonzero(valid)
    return (
        np.split(ids, np.flatnonzero((np.diff(ids) > 1) | (np.diff(t[ids]) > gap)) + 1)
        if len(ids)
        else []
    )


def _continuous(values, valid, t):
    result = (np.asarray(values, float) + np.pi) % (2 * np.pi) - np.pi
    for ids in _runs(valid, t):
        result[ids] = np.unwrap(result[ids], axis=0)
    return result


def _fixed_coordinate_branch(values, spec):
    """One fixed model branch, without accumulating impossible full turns.

    Choosing an equivalent 2*pi branch is not clipping to a physiological ROM.
    Values beyond the native ranges remain present and flagged.
    """
    center = np.array([np.mean(c["range"]) for c in spec["coordinates"]])
    return (np.asarray(values) - center + np.pi) % (2 * np.pi) - np.pi + center


def _euler_continuous(R, sequence, signs, defaults, valid, t):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        base = Rotation.from_matrix(R).as_euler(sequence)
    alternative = base.copy()
    alternative[:, 0] += np.pi
    alternative[:, 2] += np.pi
    alternative[:, 1] = np.pi - base[:, 1]
    candidates = np.stack([base, alternative], 1) / np.asarray(signs)[None, None, :]
    result = candidates[:, 0].copy()
    for ids in _runs(valid, t):
        previous = np.asarray(defaults, float)
        for i in ids:
            c = candidates[i] + 2 * np.pi * np.round(
                (previous[None] - candidates[i]) / (2 * np.pi)
            )
            pick = int(np.argmin(np.sum((c - previous) ** 2, axis=1)))
            result[i] = c[pick]
            previous = result[i]
    conditioning = abs(np.cos(base[:, 1]))
    return result, conditioning


def _spline(spec, index, q):
    f = spec["spatialTransform"][index]["function"]
    x = np.asarray(f["x"])
    y = np.asarray(f["y"])
    d = np.asarray(f["slope"])
    inside = np.clip(q, x[0], x[-1])
    value = CubicHermiteSpline(x, y, d)(inside)
    return np.where(
        q < x[0],
        y[0] + (q - x[0]) * d[0],
        np.where(q > x[-1], y[-1] + (q - x[-1]) * d[-1], value),
    )


def forward_native(spec, q):
    """Native rotational manifold; does not change the fitted MHR motion."""
    q = np.asarray(q, float)
    if q.ndim == 1:
        q = q[:, None]
    n = len(q)
    if spec["type"] == "PinJoint":
        return Rotation.from_rotvec(np.c_[np.zeros((n, 2)), q[:, 0]]).as_matrix()
    if spec["type"] == "UniversalJoint":
        return Rotation.from_euler("XY", q).as_matrix()
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    names = [c["name"] for c in spec["coordinates"]]
    for i, a in enumerate(spec["spatialTransform"][:3]):
        f = a["function"]
        v = q[:, names.index(a["coordinate"])] if a["coordinate"] else np.zeros(n)
        if f["type"] == "linear":
            angle = v * f["coefficients"][0] + f["coefficients"][1]
        elif f["type"] == "constant":
            angle = np.full(n, f["value"])
        elif f["type"] == "spline":
            angle = _spline(spec, i, v)
        else:
            raise ValueError("Unsupported native rotation function " + f["type"])
        axis = np.asarray(a["axis"], float)
        axis /= np.linalg.norm(axis)
        R = R @ Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
    return R


def inverse_native(spec, R, valid, t):
    """Clinical coordinates and off-manifold residual, without ROM clipping."""
    name = spec["name"]
    condition = np.ones(len(R))
    ambiguous = np.zeros(len(R), bool)
    if name.startswith(("hip_", "acromial_")):
        signs = []
        for a in spec["spatialTransform"][:3]:
            axis = np.asarray(a["axis"])
            signs.append(
                float(axis[np.argmax(abs(axis))] * a["function"]["coefficients"][0])
            )
        q, condition = _euler_continuous(
            R, "ZXY", signs, [c["defaultValue"] for c in spec["coordinates"]], valid, t
        )
    elif name.startswith("walker_knee_"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            initial = Rotation.from_matrix(R).as_euler("XZY")[:, 0]
        direction = float(spec["spatialTransform"][0]["axis"][0])
        q = (initial / direction)[:, None]
        # Least-geodesic native coupled one-DOF knee projection, initialized
        # with its independent flexion coordinate. No bounds or reference fit.
        for _ in range(8):
            M = forward_native(spec, q)
            rv = Rotation.from_matrix(np.swapaxes(M, -1, -2) @ R).as_rotvec()
            plus = forward_native(spec, q + 1e-5)
            minus = forward_native(spec, q - 1e-5)
            derivative = (
                Rotation.from_matrix(np.swapaxes(minus, -1, -2) @ plus).as_rotvec()
                / 2e-5
            )
            step = np.sum(derivative * rv, axis=1) / np.maximum(
                np.sum(derivative**2, axis=1), 1e-10
            )
            q[:, 0] += np.clip(step, -0.3, 0.3)
    elif spec["type"] == "UniversalJoint":
        # Nearest XY universal rotation is the best rank-one quaternion
        # factorization. This is a batched 2x2 SVD, not a motion optimizer.
        xyzw = Rotation.from_matrix(R).as_quat()
        Q = np.stack([xyzw[:, 3], xyzw[:, 1], xyzw[:, 0], xyzw[:, 2]], 1).reshape(
            -1, 2, 2
        )
        u, sv, vh = np.linalg.svd(Q)
        q = np.c_[
            2 * np.arctan2(u[:, 1, 0], u[:, 0, 0]),
            2 * np.arctan2(vh[:, 0, 1], vh[:, 0, 0]),
        ]
        q = _fixed_coordinate_branch(q, spec)
        ambiguous = (sv[:, 0] - sv[:, 1]) < 1e-6
    else:
        axis = (
            np.array([0.0, 0.0, 1.0])
            if spec["type"] == "PinJoint"
            else np.asarray(spec["spatialTransform"][0]["axis"], float)
        )
        axis /= np.linalg.norm(axis)
        xyzw = Rotation.from_matrix(R).as_quat()
        projection = xyzw[:, :3] @ axis
        norm = np.hypot(projection, xyzw[:, 3])
        ambiguous = norm < 1e-6
        q = _fixed_coordinate_branch(
            2 * np.arctan2(projection, xyzw[:, 3])[:, None], spec
        )
    if name.startswith(("hip_", "acromial_")):
        # Keep the continuous middle-axis/overhead branch. First and third
        # axes are displayed on a fixed anatomical interval, never 360+ deg.
        q[:, [0, 2]] = _fixed_coordinate_branch(q, spec)[:, [0, 2]]
    fitted = forward_native(spec, q)
    residual = np.degrees(
        Rotation.from_matrix(np.swapaxes(fitted, -1, -2) @ R).magnitude()
    )
    outvalid = (
        np.broadcast_to(np.asarray(valid, bool)[:, None], q.shape).copy()
        & ~ambiguous[:, None]
    )
    if name.startswith(("hip_", "acromial_")):
        singular = condition < np.sin(np.radians(SINGULARITY_DEG))
        outvalid[:, 0] &= ~singular
        outvalid[:, 2] &= ~singular
    return q, outvalid, residual, condition, ambiguous


def decode_frames(frames, metadata, t, valid):
    J = joint_rotations(frames, metadata)
    native = {}
    quality = {}
    specs = {j["name"]: j for j in metadata["joints"]}
    for name, R in J.items():
        usable = np.asarray(valid, bool) & np.isfinite(R).all(axis=(1, 2))
        q, ok, residual, condition, ambiguous = inverse_native(
            specs[name], np.where(usable[:, None, None], R, np.eye(3)), usable, t
        )
        q[~usable] = np.nan
        residual[~usable] = np.nan
        condition[~usable] = np.nan
        for i, c in enumerate(specs[name]["coordinates"]):
            native[c["name"]] = (q[:, i], ok[:, i])
        quality[name] = (residual, condition, ambiguous)
    angle = []
    mask = []
    residual = []
    conditioning = []
    range_flags = []
    for d in DEFINITIONS:
        v, ok = native[d["native_coordinate"]]
        angle.append(np.degrees(v) * d["sign"] + d["offset_deg"])
        mask.append(ok)
        residual.append(quality[d["native_joint"]][0])
        conditioning.append(quality[d["native_joint"]][1])
        c = next(
            c
            for c in specs[d["native_joint"]]["coordinates"]
            if c["name"] == d["native_coordinate"]
        )
        range_flags.append((v < c["range"][0] - 1e-6) | (v > c["range"][1] + 1e-6))
    return dict(
        clinical_angles_deg=np.stack(angle, 1).astype(np.float32),
        clinical_angle_valid=np.stack(mask, 1),
        native_manifold_residual_deg=np.stack(residual, 1).astype(np.float32),
        decomposition_conditioning=np.stack(conditioning, 1).astype(np.float32),
        native_range_flag=np.stack(range_flags, 1),
        coordinate_names=np.array([d["name"] for d in DEFINITIONS]),
        joint_names=np.array([d["joint"] for d in DEFINITIONS]),
        coordinate_family=np.array([d["family"] for d in DEFINITIONS]),
        coordinate_components=np.array([d["component"] for d in DEFINITIONS]),
    )
