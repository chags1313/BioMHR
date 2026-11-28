"""DataFrame landmark layouts, MHR targets, and camera coordinates."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .kinematics import _time


POSE_TARGETS = {
    f"{word}_{name}": f"{side}_{node}"
    for word, side in (("left", "l"), ("right", "r"))
    for name, node in (
        ("shoulder", "uparm"),
        ("elbow", "lowarm"),
        ("wrist", "wrist"),
        ("hip", "upleg"),
        ("knee", "lowleg"),
        ("ankle", "talocrural"),
        ("foot_index", "ball"),
        ("index_mcp", "index1"),
        ("middle_mcp", "middle1"),
        ("ring_mcp", "ring1"),
        ("pinky_mcp", "pinky1"),
    )
}
_MEDIAPIPE = dict(
    enumerate(
        (
            "nose",
            "left_eye_inner",
            "left_eye",
            "left_eye_outer",
            "right_eye_inner",
            "right_eye",
            "right_eye_outer",
            "left_ear",
            "right_ear",
            "mouth_left",
            "mouth_right",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_pinky",
            "right_pinky",
            "left_index",
            "right_index",
            "left_thumb",
            "right_thumb",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
            "left_heel",
            "right_heel",
            "left_foot_index",
            "right_foot_index",
        )
    )
)
_RTMW = dict(
    enumerate(
        (
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
            "left_foot_index",
            "left_small_toe",
            "left_heel",
            "right_foot_index",
            "right_small_toe",
            "right_heel",
        )
    )
)
for _side, _first in (("left", 91), ("right", 112)):
    for _finger, _index in (("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)):
        _RTMW[_first + _index] = f"{_side}_{_finger}_mcp"


def _rotation(value):
    matrix = np.asarray(value, float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)
    ):
        raise ValueError("Use a proper 3×3 rotation for axes or camera placement.")
    return matrix


@dataclass(frozen=True)
class Camera:
    """Pinhole intrinsics and optional camera-to-world placement in metres."""

    intrinsics: object
    world_rotation: object | None = None
    world_translation_m: object | None = None

    def __post_init__(self):
        K = np.asarray(self.intrinsics, float)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0.0, 0.0, 1.0])
        ):
            raise ValueError(
                "Expected a finite pinhole intrinsic matrix with positive focal lengths."
            )
        object.__setattr__(self, "intrinsics", K)
        if (self.world_rotation is None) != (self.world_translation_m is None):
            raise ValueError("Provide both camera-to-world rotation and translation.")
        if self.world_rotation is not None:
            translation = np.asarray(self.world_translation_m, float)
            if translation.shape != (3,) or not np.isfinite(translation).all():
                raise ValueError(
                    "Camera translation must be a finite XYZ vector in metres."
                )
            object.__setattr__(self, "world_rotation", _rotation(self.world_rotation))
            object.__setattr__(self, "world_translation_m", translation)


@dataclass(frozen=True)
class SurfaceAttachment:
    """A position on a reference MHR mesh triangle with an optional normal offset."""

    face: int
    barycentric: tuple[float, float, float]
    offset_m: float = 0.0

    def __post_init__(self):
        weights = np.asarray(self.barycentric, float)
        if (
            not isinstance(self.face, int)
            or self.face < 0
            or weights.shape != (3,)
            or not np.isfinite(weights).all()
            or np.any(weights < 0.0)
            or not np.isclose(weights.sum(), 1.0)
            or not np.isfinite(self.offset_m)
        ):
            raise ValueError(
                "A surface attachment needs a face index and three nonnegative weights summing to one."
            )


@dataclass(frozen=True)
class LandmarkMap:
    """Map DataFrame column prefixes to model landmark names."""

    names: dict = field(default_factory=dict)
    time_column: str = "time_s"
    units: str | None = None
    axes: object | None = None
    coordinate_frame: str | None = None

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.pop("version", 1) != 1:
            raise ValueError("Unsupported landmark map version.")
        return cls(**data)


@dataclass(frozen=True)
class MarkerMap(LandmarkMap):
    """Map observed labels to the BioMHR marker set or custom mesh points."""

    attachments: dict = field(default_factory=dict)
    anchors: tuple = ("LASI", "RASI", "LPSI", "RPSI")

    def __post_init__(self):
        if len(set(self.anchors)) != len(self.anchors) or len(self.anchors) < 2:
            raise ValueError("Supply at least two distinct pelvis anchors.")
        records = {
            name: value
            if isinstance(value, SurfaceAttachment)
            else SurfaceAttachment(**value)
            for name, value in self.attachments.items()
        }
        object.__setattr__(self, "attachments", records)


@dataclass(frozen=True)
class PoseMap(LandmarkMap):
    """Map observed keypoint labels to canonical names or MHR rig nodes."""


@dataclass
class Observations:
    time_s: np.ndarray
    points: np.ndarray
    confidence: np.ndarray
    names: tuple
    coordinate_frame: str
    units: str
    map: LandmarkMap


def _series(df, column):
    return pd.to_numeric(df[column], errors="raise").to_numpy(
        dtype=float, na_value=np.nan
    )


def _input_table(df, source, mapping=None, *, units=None, coordinate_frame=None):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Pass a pandas DataFrame with one row per frame.")
    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    kind = MarkerMap if source == "markers" else PoseMap
    mapping = (
        kind()
        if mapping is None
        else kind.from_json(mapping)
        if isinstance(mapping, (str, Path))
        else mapping
    )
    if not isinstance(mapping, kind):
        raise TypeError(f"Use {kind.__name__} for {source} inputs.")
    if mapping.time_column not in df:
        raise ValueError(
            f"DataFrame needs a {mapping.time_column!r} column in seconds."
        )
    time = _time(_series(df, mapping.time_column), 1)
    units = (
        units
        or mapping.units
        or ("px" if source == "rtmw" else "m" if source != "rtmw3d" else None)
    )
    if units not in ("px", "m", "cm", "mm", "relative"):
        raise ValueError("Specify input units as m, cm, mm, px, or relative.")
    if source == "markers" and units not in ("m", "cm", "mm"):
        raise ValueError("Marker coordinates need metric units.")
    dims = "xy" if units == "px" else "xyz"
    frame = (
        coordinate_frame
        or mapping.coordinate_frame
        or (
            "world"
            if source == "markers"
            else "camera"
            if units == "px" or source == "rtmw3d"
            else "root"
        )
    )
    if frame not in ("world", "root", "camera"):
        raise ValueError('coordinate_frame must be "world", "root", or "camera".')
    labels = [str(c).removesuffix("_x") for c in df if str(c).endswith("_x")]
    labels += [str(c).removesuffix("_x_m") for c in df if str(c).endswith("_x_m")]
    preset = (
        _MEDIAPIPE
        if source == "mediapipe"
        else _RTMW
        if source in ("rtmw", "rtmw3d")
        else {}
    )
    names, samples, score = [], [], []
    for label in labels:
        native = preset.get(int(label), label) if label.isdecimal() else label
        if (
            label not in mapping.names
            and source not in ("markers", "pose")
            and native not in POSE_TARGETS
        ):
            continue
        if mapping.names and label not in mapping.names and source == "pose":
            continue
        columns = [f"{label}_{axis}" for axis in dims]
        if not all(name in df for name in columns):
            columns = [f"{label}_{axis}_m" for axis in dims]
            if not all(name in df for name in columns):
                raise ValueError(f"Missing coordinate columns for {label!r}.")
            if units != "m":
                raise ValueError("Use units='m' with columns that end in _m.")
        prob = [
            f"{label}_{key}"
            for key in ("confidence", "score", "visibility", "presence")
        ]
        weights = [_series(df, col) for col in prob if col in df]
        weights = np.min(weights, axis=0) if weights else np.ones(len(time))
        samples.append(np.column_stack([_series(df, col) for col in columns]))
        score.append(weights)
        names.append(str(mapping.names.get(label, native)))
    if not names or len(names) != len(set(names)):
        raise ValueError(
            "Map distinct landmarks to distinct targets and supply coordinate columns."
        )
    points = np.stack(samples, axis=1)
    confidence = np.stack(score, axis=1)
    if np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("Landmark confidence must be between zero and one.")
    confidence = np.where(
        np.isfinite(points).all(axis=2) & np.isfinite(confidence), confidence, 0.0
    )
    if len(dims) == 3:
        points *= {"m": 1.0, "cm": 0.01, "mm": 0.001, "relative": 1.0}[units]
        if mapping.axes is not None:
            points = points @ _rotation(mapping.axes).T
    elif mapping.axes is not None:
        raise ValueError(
            "Use Camera for the projection and placement of pixel observations."
        )
    return Observations(time, points, confidence, tuple(names), frame, units, mapping)
