"""Build MyoFullBody observations from the fitted MHR rig and skin."""

import numpy as np
from scipy.spatial.transform import Rotation

from .results import SkeletonFit
from ._geometry import _align, _neutral_state_from_fit

_MHR_TO_MYO = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_LIMBS = {
    "humerus": ("uparm", "lowarm", "humerus", "ulna"),
    "ulna": ("lowarm", "wrist", "ulna", "lunate"),
    "radius": ("lowarm", "wrist", "ulna", "lunate"),
    "hand": ("wrist", "middle1", "lunate", "3proxph"),
    "femur": ("upleg", "lowleg", "femur", "tibia"),
    "tibia": ("lowleg", "talocrural", "tibia", "talus"),
}
_CARRIERS = {part: values[0] for part, values in _LIMBS.items()}
_CARRIERS.update(
    radius="wrist_twist", talus="talocrural", calcn="subtalar", toes="ball"
)


def _plane(length, width):
    long = length / np.linalg.norm(length)
    normal = np.cross(long, width)
    normal /= np.linalg.norm(normal)
    return np.column_stack((long, np.cross(normal, long), normal))


class MHRTargets:
    """Metric MHR landmarks and rigid driver orientations for one motion."""

    def __init__(self, fit):
        self.fit = fit
        self.time_s = fit.time_s
        self.valid = np.asarray(fit.valid, bool)
        self.conventions = {
            "world_up_axis": fit.quality.get("options", {}).get("world_up_axis", "Y")
        }
        state = np.asarray(fit.state_cm)
        neutral = np.asarray(_neutral_state_from_fit(fit), dtype=float)
        self.index = {str(name): i for i, name in enumerate(fit.rig_names)}
        if (
            state.ndim != 3
            or state.shape[:2] != (len(fit.time_s), len(self.index))
            or state.shape[2] not in (7, 8)
            or neutral.shape != state.shape[1:]
        ):
            raise ValueError(
                "MHR states and neutral calibration must use the same rig nodes."
            )
        metres = float(fit.body["scale"]) / 100
        if not np.isfinite(metres) or metres <= 0:
            raise ValueError("The MHR fit needs a positive metric body scale.")
        self.rest = neutral[:, :3] * metres
        self.placement = np.broadcast_to(fit.world_rotation, (len(state), 3, 3))
        translation = np.broadcast_to(fit.world_translation_m, (len(state), 3))
        position = state[:, :, :3] * metres
        self.position = (
            position @ self.placement.transpose(0, 2, 1) + translation[:, None, :]
        )
        self.position[~self.valid] = np.nan
        self.quat = state[:, :, 3:7]
        self.rest_quat = neutral[:, 3:7]
        self.markers = {
            str(n): fit.markers_m[:, j] for j, n in enumerate(fit.marker_names)
        }
        self.body_origins_m = {
            "pelvis": self.midpoint("upleg"),
            "torso": self.midpoint("uparm"),
        }
        for side in "rl":
            for part, carrier in _CARRIERS.items():
                position_node = "lowarm" if part == "radius" else carrier
                self.body_origins_m[f"{part}_{side}"] = self.point(
                    f"{side}_{position_node}"
                )
        for name, node in [("head", "c_head"), ("neck", "c_neck")]:
            self.body_origins_m[name] = self.point(node)

    def point(self, name):
        return self.position[:, self.index[name]]

    def midpoint(self, node):
        return (self.point(f"r_{node}") + self.point(f"l_{node}")) * 0.5

    def direction(self, start, end):
        return self.rest[self.index[end]] - self.rest[self.index[start]]

    def motion(self, name):
        index = self.index[name]
        q = self.quat[:, index]
        usable = (
            self.valid & np.isfinite(q).all(axis=1) & (np.linalg.norm(q, axis=1) > 0.5)
        )
        result = np.full((len(q), 3, 3), np.nan)
        relative = (
            Rotation.from_quat(q[usable]).as_matrix()
            @ Rotation.from_quat(self.rest_quat[index]).as_matrix().T
        )
        result[usable] = self.placement[usable] @ relative
        return result

    def foot_lengths(self, side):
        """Foot and distal toe lengths measured in a skin-aligned frame."""
        fallback = np.linalg.norm(self.direction(f"{side}_subtalar", f"{side}_ball"))
        heel = self.markers.get(f"{side.upper()}HEE")
        toe = self.markers.get(f"{side.upper()}TOE")
        if heel is None or toe is None:
            return fallback / 0.76, fallback * 0.24 / 0.76
        axis = 2 if self.conventions["world_up_axis"] == "Z" else 1
        distances = []
        for frame in np.flatnonzero(self.valid)[:: max(1, int(self.valid.sum()) // 32)]:
            forward = toe[frame] - heel[frame]
            if not np.isfinite(forward).all() or np.linalg.norm(forward) < 0.06:
                continue
            forward /= np.linalg.norm(forward)
            ball = self.point(f"{side}_ball")[frame]
            if self.fit.skin_m.size:
                center = 0.5 * (toe[frame] + heel[frame])
                vertices = self.fit.skin_m[frame] - center
                along = vertices @ forward
                transverse = vertices - along[:, None] * forward
                patch = (np.linalg.norm(transverse, axis=1) < 0.069) & (
                    np.abs(along) < 0.23
                )
                patch &= vertices[:, axis] < 0.035
                if patch.sum() >= 20:
                    rear, front = np.quantile(along[patch], [0.005, 0.995])
                    distances.append((front - rear, front - (ball - center) @ forward))
                    continue
            heel_to_ball = (ball - heel[frame]) @ forward
            # Virtual toe landmarks lie on the forefoot, proximal to the digit tips.
            length = np.linalg.norm(toe[frame] - heel[frame]) * 1.18
            distances.append((length, length - heel_to_ball))
        return (
            np.median(distances, axis=0)
            if distances
            else (fallback / 0.76, fallback * 0.24 / 0.76)
        )

    def observations(self, calibration, rest):
        """Bind raw rig drivers to the calibrated MyoFullBody neutral pose."""
        model = calibration.model
        ids = {name: model.body(body).id for name, body in calibration.body_map.items()}
        xyz = {model.body(i).name: rest.xpos[i] for i in range(model.nbody)}
        native = rest.xmat.reshape(-1, 3, 3)
        frames, origins = {}, {}

        def set_target(name, node, correction, motion=None):
            i = ids[name]
            if motion is None:
                motion = self.motion(node)
            R = motion @ correction @ _MHR_TO_MYO.T @ native[i]
            frames[name] = R @ calibration.frame_offsets[name]
            origins[name] = self.body_origins_m[name].copy()
            return R

        for name, node, source, joints in (
            ("pelvis", "root", "upleg", "femur"),
            ("torso", "c_spine3", "uparm", "humerus"),
        ):
            R = set_target(name, node, np.eye(3))
            body = ids[name]
            center = (xyz[f"{joints}_r"] + xyz[f"{joints}_l"]) * 0.5
            shift = native[body].T @ (rest.xpos[body] - center)
            origins[name] = self.midpoint(source) + R @ shift

        for side in "rl":
            prefix = f"{side}_"
            ankle = self.point(prefix + "talocrural")
            ball = self.point(prefix + "ball")
            foot_axis = self.direction(prefix + "subtalar", prefix + "ball")
            foot_axis[1] = 0.0
            template_axis = xyz[f"toes_{side}"] - xyz[f"calcn_{side}"]
            template_axis[2] = 0.0
            foot_correction = _align(_MHR_TO_MYO.T @ template_axis, foot_axis)
            for part, carrier in _CARRIERS.items():
                name = f"{part}_{side}"
                if name not in ids:
                    continue
                if part in _LIMBS:
                    start, end, a, b = _LIMBS[part]
                    target = self.direction(prefix + start, prefix + end)
                    source = _MHR_TO_MYO.T @ (xyz[f"{b}_{side}"] - xyz[f"{a}_{side}"])
                    correction = _align(source, target)
                    if part == "hand":
                        model_width = _MHR_TO_MYO.T @ (
                            xyz[f"2proxph_{side}"] - xyz[f"5proxph_{side}"]
                        )
                        hand_width = self.direction(
                            prefix + "pinky1", prefix + "index1"
                        )
                        correction = (
                            _plane(target, hand_width) @ _plane(source, model_width).T
                        )
                else:
                    correction = foot_correction
                R = set_target(name, prefix + carrier, correction)
                if part == "radius":
                    body = ids[f"ulna_{side}"]
                    shift = native[body].T @ (rest.xpos[ids[name]] - rest.xpos[body])
                    origins[name] += (
                        frames[f"ulna_{side}"]
                        @ calibration.frame_offsets[f"ulna_{side}"].T
                        @ shift
                    )
                elif part == "hand":
                    shift = native[ids[name]].T @ (
                        xyz[f"capitate_{side}"] - xyz[f"lunate_{side}"]
                    )
                    origins[name] += R @ shift
                elif part == "calcn":
                    # Myo's calcaneus origin is near the posterior heel. Its native
                    # offset from the talus differs from the MHR subtalar pivot.
                    shift = native[ids[name]].T @ (xyz[name] - xyz[f"talus_{side}"])
                    origins[name] = ankle + R @ shift
                elif part == "toes":
                    origins[name] = ball.copy()
        head_registration = calibration.head_registration
        neck_point, head_point = self.point("c_neck"), self.point("c_head")
        neck_axis = self.direction("c_neck", "c_head")
        if head_registration.get("version", 0) >= 3:
            base_offset = np.asarray(head_registration["neck_pivot_offset_m"])
            head_offset = np.asarray(head_registration["head_pivot_offset_m"])
            neck_point = neck_point + self.motion("c_spine3") @ base_offset
            head_point = head_point + self.motion("c_head") @ head_offset
            neck_axis += head_offset - base_offset
        for name, node, position in (
            ("head", "c_head", head_point),
            ("neck", "c_neck", neck_point),
        ):
            if name in ids:
                motion = self.motion(node)
                if name == "neck" and head_registration:
                    actual = head_point - neck_point
                    usable = np.isfinite(motion).all(axis=(1, 2)) & np.isfinite(
                        actual
                    ).all(axis=1)
                    usable &= np.linalg.norm(actual, axis=1) > 1e-6
                    measured = motion[usable] @ neck_axis
                    motion[usable] = _align(measured, actual[usable]) @ motion[usable]
                set_target(name, node, np.eye(3), motion)
                origins[name] = position
        return SkeletonFit(
            self.time_s,
            np.empty((len(self.time_s), 0, 3)),
            np.empty((0, 3), int),
            frames,
            origins,
            self.valid,
            conventions=self.conventions,
        )
