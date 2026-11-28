from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


class Result:
    def save(self, path):
        """Portable NPZ, JSON metadata, no pickle or executable object payload."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        meta = {"type": type(self).__name__, "schema": "biomhr.result.v1"}
        for key, value in vars(self).items():
            if key.startswith("_"):
                continue
            if isinstance(value, np.ndarray):
                arrays[key] = value
            elif (
                isinstance(value, dict)
                and value
                and all(isinstance(v, np.ndarray) for v in value.values())
            ):
                meta[key] = {"array_dict": list(value)}
                arrays.update({key + "__" + k: v for k, v in value.items()})
            else:
                meta[key] = value
        arrays["metadata_json"] = np.asarray(json.dumps(meta, default=_plain))
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        return path


@dataclass
class SkinShape(Result):
    """Participant identity, neutral mesh, and rig calibration."""

    vertices_m: np.ndarray
    faces: np.ndarray
    state_cm: np.ndarray
    rig_names: np.ndarray
    body: dict
    quality: dict = field(default_factory=dict)

    def get_body_measurements(self, **options):
        from .measurements import measure_body

        return measure_body(self, **options)


@dataclass
class SkinFit(Result):
    time_s: np.ndarray
    skin_m: np.ndarray
    skin_faces: np.ndarray
    state_cm: np.ndarray
    q_rad: np.ndarray
    native_parameters: np.ndarray
    rig_names: np.ndarray
    markers_m: np.ndarray
    marker_names: np.ndarray
    valid: np.ndarray
    body: dict
    world_rotation: np.ndarray
    world_translation_m: np.ndarray
    quality: dict = field(default_factory=dict)
    _shape: SkinShape | None = field(default=None, repr=False)

    @property
    def shape(self):
        return self._shape

    def get_body_measurements(self, **options):
        from .measurements import measure_body

        return measure_body(self, **options)


@dataclass
class SkeletonFit(Result):
    time_s: np.ndarray
    bones_m: np.ndarray
    bone_faces: np.ndarray
    body_frames: dict
    body_origins_m: dict
    valid: np.ndarray
    quality: dict = field(default_factory=dict)
    conventions: dict = field(default_factory=dict)
    calibration_dir: str | None = None


@dataclass
class AngleResult(Result):
    time_s: np.ndarray
    values: np.ndarray
    names: np.ndarray
    valid: np.ndarray
    units: str
    quality: dict = field(default_factory=dict)
    conventions: list = field(default_factory=list)

    def to_dataframe(self):
        import pandas as pd

        values = pd.DataFrame(
            np.where(self.valid, self.values, np.nan),
            columns=self.names,
            index=pd.Index(self.time_s, name="time_s"),
        )
        values.attrs["units"] = self.units
        return values


@dataclass
class MomentResult(Result):
    time_s: np.ndarray
    joint_moments_world_nm: dict
    joint_forces_world_n: dict
    joint_moments_local_nm: dict
    quality: dict = field(default_factory=dict)
