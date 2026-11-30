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

    def get_body_volume(self, **options):
        from .measurements import measure_body_volume

        return measure_body_volume(self, **options)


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

    def get_body_volume(self, **options):
        from .measurements import measure_body_volume

        return measure_body_volume(self, **options)


@dataclass
class SceneFit(Result):
    """Fused video scene in a Y-up world, with fitted plane equations."""

    points_m: np.ndarray
    colors_rgb: np.ndarray
    plane_id: np.ndarray
    planes_world: np.ndarray
    floor_plane_id: int | None
    source_time_s: np.ndarray
    sole_contacts_m: np.ndarray
    intrinsics_px: np.ndarray
    world_rotation: np.ndarray
    camera_origin_m: np.ndarray
    quality: dict = field(default_factory=dict)

    def export_ply(self, path):
        """Write cloud coordinates, RGB and zero-based plane IDs to a PLY file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="ascii") as stream:
            stream.write(
                "ply\nformat ascii 1.0\ncomment BioMHR Y-up world in metres\n"
                f"element vertex {len(self.points_m)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "property short plane_id\nend_header\n"
            )
            np.savetxt(
                stream, np.column_stack([self.points_m, self.colors_rgb, self.plane_id]),
                fmt="%.6f %.6f %.6f %d %d %d %d",
            )
        return path

    def plot(self):
        """Show the point cloud, fitted surfaces and sole contact samples."""
        import plotly.graph_objects as go
        from plotly.colors import qualitative

        figure = go.Figure()

        def add(xyz, name, color, size, visible=True):
            x, y, z = xyz.T
            figure.add_scatter3d(
                x=x, y=-z, z=y, name=name, mode="markers", visible=visible,
                marker={"color": color, "size": size},
            )

        rgb = [f"rgb({r},{g},{b})" for r, g, b in self.colors_rgb]
        add(self.points_m, "Scene", rgb, 2)
        for index, _ in enumerate(self.planes_world):
            floor = index == self.floor_plane_id
            add(
                self.points_m[self.plane_id == index], "Floor" if floor else f"Plane {index + 1}",
                "#03a88c" if floor else qualitative.Plotly[index % len(qualitative.Plotly)],
                3, True if floor else "legendonly",
            )
        if len(self.sole_contacts_m):
            add(self.sole_contacts_m, "Sole contacts", "#f79d24", 5)
        figure.update_layout(
            template="plotly_white", margin={"l": 0, "r": 0, "b": 70, "t": 15},
            scene={"xaxis_title": "Lateral (m)", "yaxis_title": "Forward (m)",
                   "zaxis_title": "Height (m)", "aspectmode": "data"},
            legend={"orientation": "h", "y": -0.08},
        )
        from ._plotly import Figure

        return Figure(figure)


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
