"""Fit MHR observations to a reusable MuJoCo musculoskeletal model."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from ._msk_direct import MHRTargets, _MHR_TO_MYO
from ._msk_hands import Digit, bind_digits, digit_rig_error, fit_digits
from .config import settings
from .kinematics import _time, joint_angles
from .results import SkinFit, Result, SkeletonFit
from ._geometry import _align
from ._clinical import joint_metadata

_ATLAS_TO_MYO = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_DIGITS = ("cmc_", "mcp", "mp_", "ip_", "pm", "md")
_LINKS = {
    "upper_arm": ("humerus", "ulna"),
    "forearm": ("ulna", "hand"),
    "thigh": ("femur", "tibia"),
    "shank": ("tibia", "talus"),
}
_LONG_AXIS = {
    "humerus": "upper_arm",
    "ulna": "forearm",
    "radius": "forearm",
    "hand": "forearm",
    "femur": "thigh",
    "tibia": "shank",
}
_BODY_MAP = {"pelvis": "pelvis", "torso": "torso"}
for _side in "rl":
    for _part in (
        "humerus",
        "ulna",
        "radius",
        "hand",
        "femur",
        "tibia",
        "talus",
        "calcn",
    ):
        _name = f"{_part}_{_side}"
        _BODY_MAP[_name] = f"capitate_{_side}" if _part == "hand" else _name
_DIRECT_BODIES = {
    **_BODY_MAP,
    "neck": "neck",
    "head": "head",
    **{f"toes_{side}": f"toes_{side}" for side in "rl"},
}


def _mujoco():
    try:
        import mujoco
    except ImportError as exc:
        raise ImportError("Install BioMHR with the [msk] extra.") from exc
    return mujoco


def _fk(mj, model, data, pose):
    data.qpos[:] = pose
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)


class _Coordinates:
    """Remove scalar polynomial couplers, including from the Jacobian."""

    def __init__(self, mj, model, exclude_digits):
        self.model = model
        scalar = {int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)}
        free = int(mj.mjtJoint.mjJNT_FREE)
        roots = np.flatnonzero(model.jnt_type == free)
        if (
            len(roots) != 1
            or model.jnt_dofadr[roots[0]] != 0
            or set(model.jnt_type) - scalar - {free}
        ):
            raise ValueError(
                "Use one leading floating root and scalar hinge/slide joints."
            )
        self.root = model.jnt_bodyid[roots[0]]
        deps = {}
        for e in np.flatnonzero(model.eq_active0):
            if model.eq_type[e] != int(mj.mjtEq.mjEQ_JOINT):
                raise ValueError(
                    "Only scalar polynomial joint equalities are supported."
                )
            j, k = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
            if (
                j in deps
                or model.jnt_type[j] not in scalar
                or (k >= 0 and model.jnt_type[k] not in scalar)
            ):
                raise ValueError("Invalid scalar joint coupler.")
            deps[j] = (k, model.eq_data[e, :5].copy())
        self.couplers = []
        while deps:
            ready = [j for j, (k, _) in deps.items() if k not in deps]
            if not ready:
                raise ValueError("Cyclic joint couplers.")
            for j in ready:
                k, c = deps.pop(j)
                self.couplers.append((j, k, c, c[1:] * np.arange(1, 5)))
        names = [model.joint(j).name for j in range(model.njnt)]
        locked = {
            j for j, n in enumerate(names) if exclude_digits and n.startswith(_DIGITS)
        }
        omitted = locked | {j for j, *_ in self.couplers} | set(roots)
        kept = np.array([j for j in range(model.njnt) if j not in omitted], int)
        self.dofs = model.jnt_dofadr[kept]
        self.q_indices = model.jnt_qposadr[kept]
        self.locked = model.jnt_dofadr[np.array(sorted(locked), int)]
        self.fit_dofs = np.r_[np.arange(6), self.dofs]
        self.labels = np.asarray([names[j] for j in kept], str)
        self.units = np.where(
            model.jnt_type[kept] == int(mj.mjtJoint.mjJNT_HINGE), "N m", "N"
        )
        self.bounds = model.jnt_range[kept].copy()
        self.bounds[~model.jnt_limited[kept].astype(bool)] = [-np.inf, np.inf]
        self._basis = np.eye(model.nv)[:, self.fit_dofs]

    def apply(self, pose):
        q = self.model.jnt_qposadr
        nominal = self.model.qpos0
        values = pose[self.q_indices]
        pose[self.q_indices] = np.clip(values, self.bounds[:, 0], self.bounds[:, 1])
        for j, k, c, _ in self.couplers:
            x = pose[q[k]] - nominal[q[k]] if k >= 0 else 0.0
            pose[q[j]] = nominal[q[j]] + np.polynomial.polynomial.polyval(x, c)

    def project(self, pose):
        q, dof = self.model.jnt_qposadr, self.model.jnt_dofadr
        P = self._basis.copy()
        for j, k, _, slope in self.couplers:
            if k >= 0:
                x = pose[q[k]] - self.model.qpos0[q[k]]
                P[dof[j]] = np.polynomial.polynomial.polyval(x, slope) * P[dof[k]]
        return P


@dataclass
class MSKModel:
    spec: object
    model: object
    coordinates: _Coordinates
    body_map: dict
    frame_offsets: dict
    scales: dict
    mass_kg: float
    source: str
    direct_mhr: bool = False
    digits: tuple[Digit, ...] = ()
    wrist_reference_ranges: dict = field(default_factory=dict)
    mass_supplied: bool = False
    muscle_site_calibration: dict = field(default_factory=dict)
    head_registration: dict = field(default_factory=dict)


@dataclass
class MSKFit(Result):
    time_s: np.ndarray
    qpos: np.ndarray
    valid: np.ndarray
    body_frames: dict
    body_origins_m: dict
    position_error_m: dict
    orientation_error_deg: dict
    quality: dict
    conventions: dict
    _calibration: MSKModel | None = field(default=None, repr=False)
    _skin: SkinFit | None = field(default=None, repr=False)

    @property
    def calibration(self):
        """Return the live participant model for subsequent motion trials."""
        return self._calibration

    def as_skeleton(self):
        """Expose fitted anatomical frames through the existing SkeletonFit interface."""
        return SkeletonFit(
            self.time_s,
            np.empty((len(self.time_s), 0, 3)),
            np.empty((0, 3), int),
            self.body_frames,
            self.body_origins_m,
            self.valid,
            self.quality,
            self.conventions,
        )

    def angles(self, **kwargs):
        """Read existing BioMHR clinical coordinates from the fitted segment frames."""
        angles = joint_angles(self.as_skeleton(), **kwargs)
        outside = self.quality.get("wrist_outside_template_frame_indices", {})
        for name, frames in outside.items():
            on_side = np.flatnonzero(
                np.char.startswith(angles.names, f"{name[-1]}_wrist_")
            )
            angles.valid[np.ix_(np.asarray(frames, int), on_side)] = False
        return angles

    def model_coordinates(self):
        """Return named angles (degrees) and translations (m) from the fitted MJCF."""
        descriptions = self.quality.get("coordinate_columns")
        if descriptions is not None:
            return {
                name: (
                    np.degrees(self.qpos[:, index])
                    if unit == "deg"
                    else self.qpos[:, index].copy()
                )
                for name, (index, unit) in descriptions.items()
            }
        if self._calibration is None:
            raise ValueError("Read coordinates from a live fit with its MJCF model.")
        mj = _mujoco()
        model = self._calibration.model
        hinge = int(mj.mjtJoint.mjJNT_HINGE)
        slide = int(mj.mjtJoint.mjJNT_SLIDE)
        result = {}
        for joint in np.flatnonzero(np.isin(model.jnt_type, (hinge, slide))):
            values = self.qpos[:, model.jnt_qposadr[joint]]
            result[model.joint(int(joint)).name] = (
                np.degrees(values) if model.jnt_type[joint] == hinge else values
            )
        return result


@dataclass
class MSKDynamics(Result):
    time_s: np.ndarray
    valid: np.ndarray
    joint_names: np.ndarray
    joint_units: np.ndarray
    joint_loads: np.ndarray
    passive_joint_loads: np.ndarray
    reserve_loads: np.ndarray
    joint_power_w: np.ndarray
    muscle_names: np.ndarray
    activation: np.ndarray
    tendon_force_n: np.ndarray
    musculotendon_length_m: np.ndarray
    moment_arms: np.ndarray
    ground_labels: np.ndarray
    ground_force_n: np.ndarray
    ground_cop_m: np.ndarray
    payload_force_n: np.ndarray
    payload_com_m: np.ndarray
    root_residual: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    quality: dict


@dataclass
class MSKAnalysis:
    fit: MSKFit
    angles: object
    dynamics: MSKDynamics

    def save(self, folder):
        """Write three portable NPZ files with names, units and quality metadata."""
        folder = Path(folder)
        return {
            name: getattr(self, name).save(folder / f"{name}.npz")
            for name in ("fit", "angles", "dynamics")
        }


@dataclass(frozen=True)
class AttachedMass:
    """Payload point mass. Give the COM in local anatomical coordinates (m)."""

    body: str
    mass_kg: float
    center_m: tuple = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class AppliedWrench:
    """A measured load in input world axes. Each quantity is XYZ or frame × XYZ."""

    body: str
    force_n: object
    point_m: object
    torque_nm: object = (0.0, 0.0, 0.0)
    ground_label: str | None = None


def _rig_and_skin(rig, marker_fit):
    if isinstance(rig, SkinFit):
        if marker_fit is not None and marker_fit is not rig:
            raise ValueError("Use a single SkinFit for the skin and rig source.")
        return MHRTargets(rig), rig
    if not isinstance(rig, SkeletonFit):
        raise TypeError("Pass a BioMHR SkeletonFit or SkinFit.")
    return rig, marker_fit


def _bone_vertices(model, data, body):
    """Rest vertices of the published render geometry for a model body."""
    vertices = []
    for g in np.flatnonzero(
        (model.geom_group == 0) & (model.geom_bodyid == body) & (model.geom_dataid >= 0)
    ):
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices.append(
            model.mesh_vert[start : start + count] @ data.geom_xmat[g].reshape(3, 3).T
            + data.geom_xpos[g]
        )
    return np.concatenate(vertices)


def _scale_geometry(mj, spec, body, factor, meshes):
    body.ipos[:] *= factor
    body.mass *= factor**3
    body.inertia[:] *= factor**5
    body.fullinertia[:] *= factor**5
    for joint in body.joints:
        joint.pos[:] *= factor
        if joint.type == mj.mjtJoint.mjJNT_SLIDE:
            joint.ref *= factor
            joint.range[:] *= factor
    for site in body.sites:
        site.pos[:] *= factor
        site.size[:] *= factor
    for geom in body.geoms:
        geom.pos[:] *= factor
        geom.size[:] *= factor
        if np.isfinite(geom.fromto).all():
            geom.fromto[:] *= factor
        if geom.type != mj.mjtGeom.mjGEOM_MESH:
            continue
        key = (geom.meshname, factor)
        if key not in meshes:
            original = spec.mesh(geom.meshname)
            name = f"{geom.meshname}__scaled_{len(meshes)}"
            spec.add_mesh(
                name=name,
                file=original.file,
                scale=np.asarray(original.scale) * factor,
                refpos=original.refpos,
                refquat=original.refquat,
            )
            meshes[key] = name
        geom.meshname = meshes[key]


def _regional_scales(template, data, rig):
    """Measure the segment scale ratios used by the participant model."""
    scale = {}
    for side in "rl":
        for region, pair in _LINKS.items():
            names = [f"{part}_{side}" for part in pair]
            if not all(name in rig.body_origins_m for name in names):
                continue
            a, b = (
                rig.body_origins_m[name][np.asarray(rig.valid, bool)] for name in names
            )
            distances = np.linalg.norm(a - b, axis=1)
            valid = distances[np.isfinite(distances) & (distances > 0)]
            if len(valid):
                bodies = [_BODY_MAP[name] for name in names]
                if region == "forearm" and isinstance(rig, MHRTargets):
                    bodies[-1] = f"lunate_{side}"
                ids = [template.body(body).id for body in bodies]
                scale[f"{region}_{side}"] = float(
                    np.median(valid) / np.linalg.norm(np.diff(data.xpos[ids], axis=0))
                )
    if not scale or not all(0.5 <= x <= 1.6 for x in scale.values()):
        raise ValueError("Use a metric whole-body rig with valid segment lengths.")
    scale["torso"] = float(np.median(list(scale.values())))
    if isinstance(rig, MHRTargets):

        def pair(part):
            names = [f"{part}_{side}" for side in "rl"]
            observed = np.stack([rig.body_origins_m[n][rig.valid] for n in names])
            reference = data.xpos[[template.body(n).id for n in names]]
            return observed, reference

        shoulders, source_shoulders = pair("humerus")
        hips, source_hips = pair("femur")
        trunk = np.linalg.norm(shoulders.mean(axis=0) - hips.mean(axis=0), axis=1)
        scale["torso"] = float(
            np.nanmedian(trunk)
            / np.linalg.norm(source_shoulders.mean(axis=0) - source_hips.mean(axis=0))
        )
        scale["pelvis"] = float(
            np.nanmedian(np.linalg.norm(hips[0] - hips[1], axis=1))
            / np.linalg.norm(source_hips[0] - source_hips[1])
        )
        scale["shoulder_girdle"] = float(
            np.nanmedian(np.linalg.norm(shoulders[0] - shoulders[1], axis=1))
            / np.linalg.norm(source_shoulders[0] - source_shoulders[1])
        )
        head = template.body("head").id
        head_height = np.ptp(_bone_vertices(template, data, head)[:, 2])
        scale["head"] = float(
            np.clip(
                0.92
                * np.linalg.norm(rig.direction("c_head", "c_head_null"))
                / head_height,
                0.5,
                1.6,
            )
        )
        neck = template.body("neck").id
        neck_height = (
            data.xpos[head, 2] - _bone_vertices(template, data, neck)[:, 2].min()
        )
        scale["neck"] = float(
            np.clip(
                np.linalg.norm(rig.direction("c_neck", "c_head")) / neck_height,
                0.5,
                1.6,
            )
        )
        for side in "rl":
            heel, toes = [
                template.body(f"{part}_{side}").id for part in ("calcn", "toes")
            ]
            forward = data.xpos[toes] - data.xpos[heel]
            forward[2] = 0.0
            forward /= np.linalg.norm(forward)
            rear = np.min(
                (_bone_vertices(template, data, heel) - data.xpos[toes]) @ forward
            )
            tip = np.max(
                (_bone_vertices(template, data, toes) - data.xpos[toes]) @ forward
            )
            length, forefoot = rig.foot_lengths(side)
            toe_ratio = float(np.clip(forefoot / tip, 0.5, 1.6))
            hindfoot_ratio = float(
                np.clip((length - toe_ratio * tip) / -rear, 0.5, 1.6)
            )
            scale.update({f"foot_{side}": hindfoot_ratio, f"toes_{side}": toe_ratio})
            wrist, mcp, distal = [
                template.body(f"{p}_{side}").id
                for p in ("lunate", "3proxph", "distph3")
            ]
            forward = data.xpos[mcp] - data.xpos[wrist]
            forward /= np.linalg.norm(forward)
            length = np.max(
                (_bone_vertices(template, data, distal) - data.xpos[wrist]) @ forward
            )
            observed = np.linalg.norm(
                rig.direction(f"{side}_wrist", f"{side}_middle_null")
            )
            scale[f"hand_{side}"] = float(np.clip(observed / length, 0.5, 1.6))
    return scale


def _scale_template(mj, spec, template, data, rig, scale_factors=None):
    """Apply the saved regional scale factors or calibrate them from motion."""
    scale = (
        _regional_scales(template, data, rig)
        if scale_factors is None
        else dict(scale_factors)
    )
    regional = {
        f"{pair[0]}_{s}": f"{region}_{s}"
        for s in "rl"
        for region, pair in _LINKS.items()
    }
    if isinstance(rig, MHRTargets):
        regional.update(
            pelvis="pelvis", Arm_attachment="shoulder_girdle", head="head", neck="neck"
        )
        for side in "rl":
            regional.update(
                {
                    f"talus_{side}": f"foot_{side}",
                    f"toes_{side}": f"toes_{side}",
                    f"lunate_{side}": f"hand_{side}",
                }
            )
    sizes = {"world": 1.0}
    meshes = {}
    for body in spec.bodies:
        if body.name == "world":
            continue
        inherited = sizes[body.parent.name]
        factor = scale.get(
            regional.get(body.name),
            scale["torso"] if body.parent.name == "world" else inherited,
        )
        sizes[body.name] = factor
        body.pos[:] *= inherited
        _scale_geometry(mj, spec, body, factor, meshes)
    for item in spec.equalities:
        if item.type != mj.mjtEq.mjEQ_JOINT:
            continue
        j = spec.joint(item.name1)
        k = spec.joint(item.name2) if item.name2 else None
        dep = sizes[j.parent.name] if j.type == mj.mjtJoint.mjJNT_SLIDE else 1.0
        ref = (
            sizes[k.parent.name]
            if k is not None and k.type == mj.mjtJoint.mjJNT_SLIDE
            else 1.0
        )
        item.data[:5] *= dep / ref ** np.arange(5)
    return scale


def _register_head(mj, spec, template, model, rig, scales, *, version):
    """Register the neck and skull joints in the same articulated model."""
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    torso, neck = (model.body(name).id for name in ("torso", "neck"))
    R = data.xmat[torso].reshape(3, 3)
    shoulders = data.xpos[[model.body(f"humerus_{side}").id for side in "rl"]].mean(
        axis=0
    )
    mhr_shoulders = np.mean(
        rig.rest[[rig.index[f"{side}_uparm"] for side in "rl"]], axis=0
    )
    mhr_neck = rig.rest[rig.index["c_neck"]].copy()
    mhr_head = rig.rest[rig.index["c_head"]].copy()
    neck_rotation = data.xmat[neck].reshape(3, 3)
    registration = {}
    if version != 1 and rig.fit.shape is not None:
        from ._msk_head import register_surfaces

        registration = register_surfaces(
            mj,
            spec,
            model,
            data,
            rig,
            scales,
            reference=None if version == 2 else template,
            shift=shoulders - _MHR_TO_MYO @ mhr_shoulders,
        )
        mhr_neck += registration.get("neck_pivot_offset_m", 0.0)
        mhr_head += registration.get("head_pivot_offset_m", 0.0)
    spec.body("head_attach").pos[:] = R.T @ (
        shoulders - data.xpos[torso] + _MHR_TO_MYO @ (mhr_neck - mhr_shoulders)
    )
    if not registration:
        z = _bone_vertices(model, data, neck)[:, 2].min() - data.xpos[neck, 2]
        neck_offset = neck_rotation.T @ np.array([0.0, 0.0, z])
        for geom in spec.body("neck").geoms:
            geom.pos[:] -= neck_offset
    spec.body("head").pos[:] = neck_rotation.T @ _MHR_TO_MYO @ (mhr_head - mhr_neck)
    for name in ("neck", "head"):
        body = spec.body(name)
        for axis, label in zip(np.eye(3), ("bend", "turn", "flex")):
            body.add_joint(
                name=f"{name}_{label}",
                axis=axis,
                type=mj.mjtJoint.mjJNT_HINGE,
                limited=True,
                range=np.radians([-40.0, 40.0]),
            )
    return registration


def _atlas_offsets(model, data, mapping):
    atlas = {
        name: np.asarray(matrix)
        for name, matrix in joint_metadata()["rest_bodies"].items()
    }
    offsets = {}
    for name, body in mapping.items():
        if name not in atlas:
            offsets[name] = np.eye(3)
            continue
        matrix = _ATLAS_TO_MYO @ atlas[name][:3, :3]
        part, _, side = name.rpartition("_")
        if part in _LONG_AXIS:
            a, b = (f"{p}_{side}" for p in _LINKS[_LONG_AXIS[part]])
            atlas_axis = _ATLAS_TO_MYO @ (atlas[b][:3, 3] - atlas[a][:3, 3])
            ids = [model.body(_BODY_MAP[k]).id for k in (a, b)]
            actual_axis = data.xpos[ids[1]] - data.xpos[ids[0]]
            matrix = _align(atlas_axis, actual_axis) @ matrix
        offsets[name] = data.xmat[model.body(body).id].reshape(3, 3).T @ matrix
    return offsets


def calibrate_msk(
    rig,
    *,
    mass_kg,
    model=None,
    body_map=None,
    frame_offsets=None,
    wrist_ranges_deg=None,
    _head_registration_version=None,
    _scale_factors=None,
):
    """Scale MyoFullBody once, or load a pre-scaled MJCF and its anatomical registration."""
    mj = _mujoco()
    rig = MHRTargets(rig) if isinstance(rig, SkinFit) else rig
    return _calibrate(
        mj,
        rig,
        mass_kg,
        model,
        body_map,
        frame_offsets,
        wrist_ranges_deg,
        head_registration_version=_head_registration_version,
        scale_factors=_scale_factors,
    )


def _calibrate(
    mj,
    rig,
    mass_kg,
    model=None,
    body_map=None,
    frame_offsets=None,
    wrist_ranges_deg=None,
    *,
    head_registration_version=None,
    scale_factors=None,
):
    if not isinstance(rig, (MHRTargets, SkeletonFit)):
        raise TypeError("Pass a BioMHR SkinFit or SkeletonFit.")
    if mass_kg is not None and (not np.isfinite(mass_kg) or mass_kg <= 0):
        raise ValueError("Participant mass must be positive in kg.")
    custom = model is not None
    direct = isinstance(rig, MHRTargets)
    if custom and direct:
        raise ValueError(
            "Custom MJCF calibration needs an explicitly mapped SkeletonFit."
        )
    if wrist_ranges_deg is not None and not direct:
        raise ValueError("Wrist tracking ranges apply to a direct MHR calibration.")
    if custom:
        spec = (
            model.copy()
            if isinstance(model, mj.MjSpec)
            else mj.MjSpec.from_file(str(model))
        )
        if frame_offsets is None or body_map is None:
            raise ValueError("Provide body_map and frame_offsets for your custom MJCF.")
    else:
        from myo_sim.build.compose import build_spec

        spec = build_spec("myofullbody")
    available = rig.body_origins_m if direct else rig.body_frames
    mapping = {
        n: b
        for n, b in (body_map or (_DIRECT_BODIES if direct else _BODY_MAP)).items()
        if n in available
    }
    if not {"pelvis", "torso"} <= set(mapping) or not set(mapping) <= set(
        rig.body_origins_m
    ):
        raise ValueError(
            "Provide anatomical frames and positions for pelvis, torso and every mapped body."
        )
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Anatomical frames must map to distinct model bodies.")
    spec.option.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    spec.option.gravity[:] = [0.0, 0.0, -9.80665]
    template = spec.compile()
    data = mj.MjData(template)
    _fk(mj, template, data, template.qpos0)
    scales = (
        {} if custom else _scale_template(mj, spec, template, data, rig, scale_factors)
    )
    calibrated = spec.compile() if scales else template
    digits = ()
    wrist_reference = {}
    head_registration = {}
    if direct:
        head_registration = _register_head(
            mj,
            spec,
            template,
            calibrated,
            rig,
            scales,
            version=head_registration_version,
        )
        hand_rest = mj.MjData(calibrated)
        _fk(mj, calibrated, hand_rest, calibrated.qpos0)
        meshes = {}
        digits = bind_digits(
            spec,
            calibrated,
            hand_rest,
            rig,
            _bone_vertices,
            lambda body, scale: _scale_geometry(mj, spec, body, scale, meshes),
        )
        wrist_names = {
            f"{coordinate}_{side}"
            for coordinate in ("flexion", "deviation")
            for side in "rl"
        }
        for name, bounds in (wrist_ranges_deg or {}).items():
            if name not in wrist_names:
                raise ValueError(f"Unknown wrist coordinate {name}.")
            bounds = np.asarray(bounds, float)
            if (
                bounds.shape != (2,)
                or not np.isfinite(bounds).all()
                or bounds[0] >= bounds[1]
            ):
                raise ValueError(
                    "Supply ordered finite wrist range endpoints in degrees."
                )
            joint = spec.joint(name)
            wrist_reference[name] = joint.range.copy()
            joint.range[:] = np.radians(bounds)
        calibrated = spec.compile()
        # Preserve each published muscle's normalized operating length at
        # the reference pose after changing the physical tendon route.
        for actuator in np.flatnonzero(
            template.actuator_gaintype == int(mj.mjtGain.mjGAIN_MUSCLE)
        ):
            reference = template.actuator_length0[actuator]
            if reference <= 1e-6:
                continue
            scaled = template.actuator_lengthrange[actuator] * (
                calibrated.actuator_length0[actuator] / reference
            )
            calibrated.actuator_lengthrange[actuator] = scaled
            spec.actuator(template.actuator(int(actuator)).name).lengthrange[:] = scaled
    mass_supplied = mass_kg is not None
    if mass_kg is None:
        mass_kg = mj.mj_getTotalmass(calibrated)
    else:
        mj.mj_setTotalmass(calibrated, mass_kg)
    coords = _Coordinates(mj, calibrated, exclude_digits=not custom)
    data = mj.MjData(calibrated)
    rest = calibrated.qpos0.copy()
    coords.apply(rest)
    _fk(mj, calibrated, data, rest)
    offsets = (
        _atlas_offsets(calibrated, data, mapping)
        if frame_offsets is None
        else {key: np.asarray(frame_offsets[key], float) for key in mapping}
    )
    if any(
        v.shape != (3, 3)
        or not np.allclose(v.T @ v, np.eye(3), atol=1e-5)
        or np.linalg.det(v) < 0.99999
        for v in offsets.values()
    ):
        raise ValueError(
            "frame_offsets must contain proper 3×3 body-to-anatomical rotations."
        )
    if any(
        mj.mj_name2id(calibrated, mj.mjtObj.mjOBJ_BODY, b) < 1 for b in mapping.values()
    ):
        raise ValueError("Every body_map entry must name an MJCF body.")
    source = (
        "custom MJCF"
        if custom
        else "MyoFullBody, calibrated directly to MHR"
        if direct
        else "MyoFullBody, scaled to anatomical targets"
    )
    return MSKModel(
        spec,
        calibrated,
        coords,
        mapping,
        offsets,
        scales,
        float(mass_kg),
        source,
        direct,
        digits,
        wrist_reference,
        mass_supplied=mass_supplied,
        head_registration=head_registration,
    )


def _skin_targets(calibration, rig, skin, transform, weight):
    if skin is None or not weight or not skin.markers_m.size:
        return ()
    path = settings.asset_dir / "markers30.json"
    attachments = {
        name: spec["segment"]
        for name, spec in json.loads(path.read_text(encoding="utf-8"))[
            "markers"
        ].items()
    }
    targets = []
    for i, marker in enumerate(skin.marker_names):
        name = attachments.get(str(marker))
        if name not in calibration.body_map:
            continue
        points = np.asarray(skin.markers_m[:, i], float)
        origins = rig.body_origins_m[name]
        frames = rig.body_frames[name]
        usable = (
            np.asarray(skin.valid, bool)
            & np.asarray(rig.valid, bool)
            & np.isfinite(points).all(axis=1)
            & np.isfinite(origins).all(axis=1)
            & np.isfinite(frames).all(axis=(1, 2))
        )
        if not usable.any():
            continue
        local = np.median(
            np.einsum("fi,fij->fj", points[usable] - origins[usable], frames[usable]),
            axis=0,
        )
        if np.linalg.norm(local) > 0.65:
            continue
        native = calibration.frame_offsets[name] @ local
        data = np.full_like(points, np.nan)
        data[usable] = points[usable] @ transform.T
        targets.append(
            (calibration.model.body(calibration.body_map[name]).id, native, data)
        )
    return targets


def _elbow_seeds(model, data, ids, names, targets, valid):
    """Choose the reachable hinge branch from the upper-arm and forearm targets."""
    rotations = data.xmat.reshape(-1, 3, 3)
    body_index = {name: i for i, name in enumerate(names)}
    seeds = []
    for side in "rl":
        upper = body_index.get(f"humerus_{side}")
        forearm = body_index.get(f"ulna_{side}")
        if upper is None or forearm is None:
            continue
        have = valid & np.isfinite(targets[:, [upper, forearm]]).all(axis=(1, 2, 3))
        if not have.any():
            continue
        joint = model.joint(f"elbow_flexion_{side}")
        address = joint.qposadr[0]
        parent, child = rotations[ids[upper]], rotations[ids[forearm]]
        axis = parent.T @ data.xaxis[joint.id]
        rest = parent.T @ child
        relative = targets[have, upper].transpose(0, 2, 1) @ targets[have, forearm]
        q = Rotation.from_matrix(relative @ rest.T).as_quat()
        angle = data.qpos[address] + 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
        center = joint.range.mean()
        angle = center + (angle - center + np.pi) % (2 * np.pi) - np.pi
        values = np.full(len(targets), np.nan)
        values[have] = np.clip(angle, *joint.range)
        seeds.append((address, values))
    return seeds


def _pose_frame(
    mj,
    calibration,
    data,
    pose,
    ids,
    pos,
    rot,
    position_weight,
    orientation_weight,
    markers,
    iterations,
):
    model, coords = calibration.model, calibration.coordinates
    jac_pos, jac_rot = np.zeros((2, 3, model.nv))
    regularizer = np.eye(len(coords.fit_dofs)) * 0.004
    regularizer[:3, :3] *= 0.1
    delta = np.zeros(model.nv)
    have_pos = np.isfinite(pos).all(axis=1)
    have_rot = np.isfinite(rot).all(axis=(1, 2))
    for _ in range(iterations):
        coords.apply(pose)
        _fk(mj, model, data, pose)
        projection = coords.project(pose)
        matrices, values = [], []
        for j, body in enumerate(ids):
            if not (have_pos[j] or have_rot[j]):
                continue
            mj.mj_jacBody(model, data, jac_pos, jac_rot, int(body))
            if have_pos[j]:
                error = pos[j] - data.xpos[body]
                w = position_weight[j]
                if j != 0:
                    w *= min(1.0, 0.05 / max(np.linalg.norm(error), 1e-9))
                matrices.append(w * (jac_pos @ projection))
                values.append(w * error)
            if have_rot[j]:
                error = Rotation.from_matrix(
                    rot[j] @ data.xmat[body].reshape(3, 3).T
                ).as_rotvec()
                w = orientation_weight[j]
                matrices.append(w * (jac_rot @ projection))
                values.append(w * error)
        for body, local, goal, weight in markers:
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
            mj.mj_jac(model, data, jac_pos, None, point, body)
            error = goal - point
            w = weight * min(1.0, 0.04 / max(np.linalg.norm(error), 1e-9))
            matrices.append(w * (jac_pos @ projection))
            values.append(w * error)
        A = np.vstack(matrices)
        update = np.linalg.solve(A.T @ A + regularizer, A.T @ np.concatenate(values))
        if np.linalg.norm(update) < 1e-5:
            break
        delta[coords.fit_dofs] = np.clip(update, -0.20, 0.20)
        mj.mj_integratePos(model, pose, delta, 1.0)
    coords.apply(pose)
    _fk(mj, model, data, pose)


def fit_msk(
    rig,
    *,
    calibration=None,
    mass_kg=None,
    marker_fit=None,
    up_axis=None,
    iterations=8,
    skin_marker_weight=0.25,
    adjust_muscle_sites=True,
    wrist_ranges_deg=None,
):
    """Fit a SkinFit directly to MyoFullBody."""
    started = perf_counter()
    mj = _mujoco()
    rig, skin = _rig_and_skin(rig, marker_fit)
    new_calibration = calibration is None
    if calibration is None:
        calibration = _calibrate(mj, rig, mass_kg, wrist_ranges_deg=wrist_ranges_deg)
    elif mass_kg is not None:
        raise ValueError("The calibrated model already includes participant mass.")
    elif wrist_ranges_deg is not None:
        raise ValueError("Set wrist_ranges_deg when creating the calibration.")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if not np.isfinite(skin_marker_weight) or skin_marker_weight < 0:
        raise ValueError("skin_marker_weight must be finite and nonnegative.")
    direct = isinstance(rig, MHRTargets)
    if direct != calibration.direct_mhr:
        raise ValueError(
            "Reuse calibration with the same target type (SkinFit or SkeletonFit)."
        )
    model, coords = calibration.model, calibration.coordinates
    data = mj.MjData(model)
    rest = model.qpos0.copy()
    coords.apply(rest)
    _fk(mj, model, data, rest)
    palm = []
    mhr = rig if direct else None
    if direct:
        for side in "rl":
            for node, bone in [
                ("index1", "2proxph"),
                ("pinky1", "5proxph"),
                ("middle1", "3proxph"),
            ]:
                body = model.body(f"{bone}_{side}").id
                palm.append((body, np.zeros(3), rig.point(f"{side}_{node}"), 0.38))
        rig = rig.observations(calibration, data)
    t = _time(rig.time_s, 1)
    if skin is not None and (
        not isinstance(skin, SkinFit) or not np.array_equal(t, skin.time_s)
    ):
        raise ValueError("Skin and rig must share timestamps.")
    axis = str(up_axis or rig.conventions.get("world_up_axis", "")).upper()
    if axis not in ("Y", "Z"):
        raise ValueError('Specify up_axis="Y" or "Z" for the rig world.')
    transform = (
        np.eye(3)
        if axis == "Z"
        else Rotation.from_euler("x", 90, degrees=True).as_matrix()
    )
    names = ["pelvis", *(key for key in calibration.body_map if key != "pelvis")]
    missing = set(names) - (set(rig.body_frames) & set(rig.body_origins_m))
    if missing:
        raise ValueError(
            f"Rig is missing calibrated anatomical targets: {sorted(missing)}"
        )
    ids = [model.body(calibration.body_map[name]).id for name in names]
    offsets = np.stack([calibration.frame_offsets[name] for name in names])
    pos = np.stack([rig.body_origins_m[name] for name in names], axis=1) @ transform.T
    anatomical = transform @ np.stack([rig.body_frames[name] for name in names], axis=1)
    rot = anatomical @ offsets.transpose(0, 2, 1)
    markers = _skin_targets(calibration, rig, skin, transform, skin_marker_weight)
    goals = [(body, local, goal, skin_marker_weight) for body, local, goal in markers]
    goals.extend(
        (body, local, target @ transform.T, w) for body, local, target, w in palm
    )
    position_weight = np.ones(len(names))
    position_weight[0] = 2.0
    orientation_weight = np.full(len(names), 0.055)
    orientation_weight[0] = 0.25
    if direct:
        for i, name in enumerate(names):
            if name.startswith("hand_"):
                side = name[-1]
                custom_range = any(
                    w.endswith(f"_{side}") for w in calibration.wrist_reference_ranges
                )
                orientation_weight[i] = 0.20 if custom_range else 0.10
                position_weight[i] = 2.5 if custom_range else 1.5
            elif name.startswith(("ulna_", "radius_")):
                orientation_weight[i] = 0.041
            elif name in ("neck", "head") and calibration.head_registration:
                position_weight[i] = 2.0
                orientation_weight[i] = 0.22 if name == "neck" else 0.19
    valid = (
        np.asarray(rig.valid, bool)
        & np.isfinite(pos[:, 0]).all(axis=1)
        & np.isfinite(rot[:, 0]).all(axis=(1, 2))
    )
    if not valid.any():
        raise ValueError(
            "No valid frames with a tracked pelvis position and orientation."
        )
    digit_poses, digit_indices, digit_quality = None, [], {}
    elbow_seeds = []
    if direct:
        elbow_seeds = _elbow_seeds(model, data, ids, names, rot, valid)
        digit_poses, digit_indices, digit_quality = fit_digits(
            mj, model, mj.MjData(model), mhr, calibration.digits, valid
        )
    poses = np.full((len(t), model.nq), np.nan)
    points = np.full_like(pos, np.nan)
    frames = np.full_like(rot, np.nan)
    angle_err = np.full(pos.shape[:2], np.nan)
    root_to_pelvis = data.xmat[coords.root].reshape(3, 3).T @ data.xmat[ids[0]].reshape(
        3, 3
    )
    for i in np.flatnonzero(valid):
        warm = i > 0 and valid[i - 1]
        pose = poses[i - 1].copy() if warm else rest.copy()
        if len(digit_indices):
            pose[digit_indices] = digit_poses[i, digit_indices]
        for address, values in elbow_seeds:
            if abs(values[i] - pose[address]) > np.pi / 4:
                pose[address] = values[i]
        if not warm:
            pose[3:7] = Rotation.from_matrix(rot[i, 0] @ root_to_pelvis.T).as_quat()[
                [3, 0, 1, 2]
            ]
        _fk(mj, model, data, pose)
        pose[:3] += pos[i, 0] - data.xpos[ids[0]]
        observed = [(b, p, g[i], w) for b, p, g, w in goals if np.isfinite(g[i]).all()]
        _pose_frame(
            mj,
            calibration,
            data,
            pose,
            ids,
            pos[i],
            rot[i],
            position_weight,
            orientation_weight,
            observed,
            iterations if warm else iterations * 3,
        )
        poses[i] = pose
        points[i] = data.xpos[ids]
        frames[i] = data.xmat[ids].reshape(-1, 3, 3) @ offsets
        available = np.isfinite(anatomical[i]).all(axis=(1, 2))
        change = anatomical[i, available] @ frames[i, available].transpose(0, 2, 1)
        angle_err[i, available] = np.degrees(Rotation.from_matrix(change).magnitude())
    position_error = dict(zip(names, np.linalg.norm(points - pos, axis=2).T))
    if direct:
        digit_errors = digit_rig_error(
            model,
            data,
            mhr,
            calibration.digits,
            poses,
            valid,
            transform,
            mj.mj_kinematics,
        )
        for digit in calibration.digits:
            if digit.nodes[0] in digit_errors:
                position_error.update(zip(digit.nodes, digit_errors[digit.nodes[0]].T))
    if direct and new_calibration and adjust_muscle_sites and skin.skin_m.size:
        from ._msk_paths import adjust_sites

        calibration.muscle_site_calibration = adjust_sites(
            mj, calibration, skin, poses, valid, transform
        )
    at_limit = (
        np.isclose(poses[valid][:, coords.q_indices], coords.bounds[:, 0], atol=1e-5)
        | np.isclose(poses[valid][:, coords.q_indices], coords.bounds[:, 1], atol=1e-5)
    ).sum(axis=0)
    wrist_outside = {}
    wrist_outside_frames = {}
    for name, (low, high) in calibration.wrist_reference_ranges.items():
        values = poses[:, model.joint(name).qposadr.item()]
        outside = valid & ((values < low - 1e-5) | (values > high + 1e-5))
        wrist_outside_frames[name] = np.flatnonzero(outside).tolist()
        wrist_outside[name] = len(wrist_outside_frames[name])
    hinge = int(mj.mjtJoint.mjJNT_HINGE)
    scalar = np.isin(model.jnt_type, (hinge, int(mj.mjtJoint.mjJNT_SLIDE)))
    columns = {
        model.joint(int(j)).name: [
            int(model.jnt_qposadr[j]),
            "deg" if model.jnt_type[j] == hinge else "m",
        ]
        for j in np.flatnonzero(scalar)
    }
    report = {
        "elapsed_seconds": perf_counter() - started,
        "model": calibration.source,
        "scale_factors": calibration.scales,
        "input_to_z_up": transform.tolist(),
        "fit_targets": "MHR rig joints and skin landmarks"
        if direct
        else "anatomical frames and origins",
        "direct_mhr": direct,
        "head_registration": calibration.head_registration,
        "digit_tracking": digit_quality,
        "muscle_site_calibration": calibration.muscle_site_calibration,
        "calibration_mass_kg": calibration.mass_kg,
        "mass_supplied": calibration.mass_supplied,
        "wrist_ranges_deg": {
            name: np.degrees(model.joint(name).range).tolist()
            for name in calibration.wrist_reference_ranges
        },
        "coordinate_limit_frames": {
            label: int(count) for label, count in zip(coords.labels, at_limit) if count
        },
        "wrist_frames_outside_template_range": wrist_outside,
        "wrist_outside_template_frame_indices": wrist_outside_frames,
        "coordinate_columns": columns,
        "skin_markers_used": len(markers),
        "skin_marker_weight": skin_marker_weight,
    }
    return MSKFit(
        t,
        poses,
        valid,
        dict(zip(names, (transform.T @ frames).transpose(1, 0, 2, 3))),
        dict(zip(names, (points @ transform).transpose(1, 0, 2))),
        position_error,
        dict(zip(names, angle_err.T)),
        report,
        {"world_up_axis": axis, "qpos_frame": "MuJoCo Z-up"},
        calibration,
        skin,
    )


def solve_msk(fit, **options):
    """Compute prescribed-motion dynamics and static muscle recruitment."""
    from ._msk_dynamics import solve

    return solve(fit, **options)


def analyze_msk(
    rig,
    *,
    mass_kg=None,
    calibration=None,
    marker_fit=None,
    up_axis=None,
    iterations=8,
    skin_marker_weight=0.25,
    adjust_muscle_sites=True,
    wrist_ranges_deg=None,
    **dynamics,
):
    """Return the fitted motion, clinical angles and dynamics in one call."""
    fit = fit_msk(
        rig,
        calibration=calibration,
        mass_kg=mass_kg,
        marker_fit=marker_fit,
        up_axis=up_axis,
        iterations=iterations,
        skin_marker_weight=skin_marker_weight,
        adjust_muscle_sites=adjust_muscle_sites,
        wrist_ranges_deg=wrist_ranges_deg,
    )
    return MSKAnalysis(fit, fit.angles(), solve_msk(fit, **dynamics))


def render_msk(result, path, **options):
    """Render a text-free PNG or MP4 with selectable skin, bone and muscle layers."""
    from ._msk_render import render

    return render(result, path, **options)


def check_muscle_paths(fit, *, frames=None):
    """Measure the raw tendon route length outside the fitted skin."""
    from ._msk_paths import check_paths

    if not isinstance(fit, MSKFit):
        raise TypeError("Pass the result of fit_msk or analyze_msk(...).fit.")
    return check_paths(_mujoco(), fit, frames)
