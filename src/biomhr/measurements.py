"""Anthropometry from the surface and the MHR joint centres."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .results import SkinFit, SkinShape


@dataclass(frozen=True)
class MeasurementPlane:
    """A cross-section through point_m, with the given outward normal."""

    point_m: object
    normal: object

    def __post_init__(self):
        point, normal = (np.asarray(v, float) for v in (self.point_m, self.normal))
        if any(x.shape != (3,) or not np.isfinite(x).all() for x in (point, normal)):
            raise ValueError("Plane coordinates must be finite XYZ vectors.")
        length = np.linalg.norm(normal)
        if length < 1e-12:
            raise ValueError("The plane normal must be nonzero.")
        object.__setattr__(self, "point_m", point)
        object.__setattr__(self, "normal", normal / length)


def _section_loops(vertices, faces, plane):
    """Return closed polygon contours made of exact triangle intersections."""
    # Bias the plane by less than a micron to disambiguate vertices on it.
    signed = (vertices - plane.point_m) @ plane.normal + 1e-9
    values = signed[faces]
    faces = faces[(values.min(axis=1) < 0) & (values.max(axis=1) > 0)]
    if len(faces) == 0:
        return []
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]]
    crossing = (signed[edges[..., 0]] < 0) != (signed[edges[..., 1]] < 0)
    pairs = edges[crossing]
    points = vertices[pairs]
    heights = signed[pairs]
    endpoints = (
        points[:, 0]
        + (points[:, 1] - points[:, 0])
        * (heights[:, 0] / (heights[:, 0] - heights[:, 1]))[:, None]
    )
    # Adjacent triangles use the same edge, so deduplicate by vertex IDs.
    _, first, indices = np.unique(
        np.sort(pairs, axis=1), axis=0, return_index=True, return_inverse=True
    )
    endpoints = endpoints[first]
    graph = [set() for _ in endpoints]
    for a, b in indices.reshape(-1, 2):
        graph[a].add(int(b))
        graph[b].add(int(a))
    used = set()
    loops = []
    for seed, neighbours in enumerate(graph):
        if seed in used or len(neighbours) != 2:
            continue
        path = [seed]
        previous, vertex = seed, min(neighbours)
        used.add(seed)
        while vertex not in used and len(graph[vertex]) == 2:
            used.add(vertex)
            path.append(vertex)
            previous, vertex = vertex, next(iter(graph[vertex] - {previous}))
        if vertex == seed and len(path) >= 3:
            loops.append(endpoints[path])
    return loops


def _perimeter(vertices, faces, plane):
    e = np.eye(3)[int(np.argmin(np.abs(plane.normal)))]
    x = np.cross(plane.normal, e)
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(plane.normal, x)))
    candidates = []
    for loop in _section_loops(vertices, faces, plane):
        xy = (loop - plane.point_m) @ basis
        xx, yy = xy.T
        nx, ny = np.roll(xy, -1, axis=0).T
        on_line = (yy > 0) != (ny > 0)
        intersections = xx[on_line] - yy[on_line] * (nx[on_line] - xx[on_line]) / (
            ny[on_line] - yy[on_line]
        )
        if np.count_nonzero(intersections > 0.0) % 2:
            area = abs((xx * ny - yy * nx).sum()) / 2
            length = np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1).sum()
            candidates.append((area, float(length)))
    return max(candidates)[1] if candidates else np.nan


def _measurement_mesh(skin, frame):
    if isinstance(skin, SkinFit) and frame is None:
        if skin.shape is None:
            raise ValueError("A neutral shape is unavailable. Select a valid frame.")
        skin = skin.shape
    if isinstance(skin, SkinShape):
        if frame is not None:
            raise ValueError("A SkinShape has one neutral mesh. Omit frame.")
        vertices, faces = skin.vertices_m, skin.faces
    elif isinstance(skin, SkinFit):
        if (
            not isinstance(frame, (int, np.integer))
            or not 0 <= frame < len(skin.valid)
            or not skin.valid[frame]
        ):
            raise ValueError("Select a valid skin frame.")
        vertices, faces = skin.skin_m[frame], skin.skin_faces
    else:
        raise TypeError("Use a SkinShape or SkinFit.")
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, int)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not faces.size
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Measurements need a finite triangular skin mesh.")
    return skin, vertices, faces


def measure_body_volume(skin, *, frame=None, units="L"):
    """Measure the enclosed triangular skin volume. Open meshes return NaN."""
    from .volume import _mesh_volume

    if units not in ("L", "m3"):
        raise ValueError("Use body volume units L or m3.")
    _, vertices, faces = _measurement_mesh(skin, frame)
    return _mesh_volume(vertices, faces) * (1000 if units == "L" else 1)


def measure_body(skin, *, frame=None, units="cm", planes=None, waist_landmarks_m=None):
    """Estimate circumference, length and volume from the selected skin mesh."""
    from .volume import _mesh_volume

    if units not in ("m", "cm", "mm"):
        raise ValueError("Use measurement units m, cm, or mm.")
    skin, vertices, faces = _measurement_mesh(skin, frame)
    if isinstance(skin, SkinShape):
        roots = np.asarray(skin.state_cm[:, :3]) * (skin.body["scale"] / 100)
        up = np.array([0.0, 1.0, 0.0])
    else:
        roots = (
            skin.state_cm[frame, :, :3]
            * (skin.body["scale"] / 100)
            @ skin.world_rotation[frame].T
            + skin.world_translation_m[frame]
        )
        up = np.eye(3)[2 if skin.quality["options"]["world_up_axis"] == "Z" else 1]
    joints = dict(zip(skin.rig_names, roots))
    rows = {}
    unit_scale = {"m": 1.0, "cm": 100.0, "mm": 1000.0}[units]

    def record(name, value, protocol, unit=units):
        rows[name] = (
            value * unit_scale if unit == units else value,
            unit,
            np.isfinite(value),
            protocol,
        )

    def circumference(center, normal):
        return _perimeter(vertices, faces, MeasurementPlane(center, normal))

    def between(start, end, fractions, normal, reducer=None):
        values = [circumference(start + f * (end - start), normal) for f in fractions]
        usable = np.asarray(values)[np.isfinite(values)]
        return (reducer(usable) if reducer else usable[0]) if len(usable) else np.nan

    record(
        "height",
        np.ptp(vertices @ up),
        "skin extent along the up axis in the selected pose",
    )
    record(
        "body_volume",
        _mesh_volume(vertices, faces) * 1000,
        "enclosed volume of the closed triangular skin surface",
        "L",
    )
    hips = (joints["l_upleg"] + joints["r_upleg"]) / 2
    thorax = joints["c_spine3"]
    record(
        "waist_circumference",
        between(hips, thorax, np.linspace(0.27, 0.61, 12), up, np.min),
        "narrowest horizontal torso section in a hip-to-thorax band",
    )
    record(
        "hip_circumference",
        between(hips, thorax, np.linspace(-0.08, 0.23, 12), up, np.max),
        "widest horizontal section around the hips",
    )
    record(
        "chest_circumference",
        between(hips, thorax, [0.78], up),
        "horizontal lower-chest section at 78% of the hip-to-thorax span",
    )
    for region, a, b in (
        ("upper_arm", "uparm", "lowarm"),
        ("forearm", "lowarm", "wrist"),
        ("thigh", "upleg", "lowleg"),
        ("shank", "lowleg", "talocrural"),
    ):
        for side, label in (("l", "left"), ("r", "right")):
            start, end = joints[f"{side}_{a}"], joints[f"{side}_{b}"]
            axis = end - start
            record(
                f"{label}_{region}_length",
                np.linalg.norm(axis),
                "distance between MHR joint centres",
            )
            if np.linalg.norm(axis) > 1e-8:
                positions = np.linspace(0.25, 0.7, 12) if region == "shank" else [0.5]
                name = "calf" if region == "shank" else region
                record(
                    f"{label}_{name}_circumference",
                    between(start, end, positions, axis, np.max),
                    "largest calf section in the mid-shank"
                    if region == "shank"
                    else "mid-segment section",
                )
    if waist_landmarks_m is not None:
        anchors = np.asarray(waist_landmarks_m, float)
        if anchors.shape != (2, 3) or not np.isfinite(anchors).all():
            raise ValueError(
                "Provide the lower-rib and iliac-crest landmarks as two XYZ points in metres."
            )
        level = anchors.mean(axis=0) @ up
        center = hips + (level - hips @ up) * up
        record(
            "waist_circumference",
            circumference(center, up),
            "horizontal midpoint of the supplied lower-rib and iliac-crest landmarks",
        )
    for name, plane in (planes or {}).items():
        if not isinstance(plane, MeasurementPlane):
            raise TypeError("Custom sections need a MeasurementPlane.")
        record(name, _perimeter(vertices, faces, plane), "user-defined section")
    waist, hip = rows["waist_circumference"][0], rows["hip_circumference"][0]
    record(
        "waist_to_hip_ratio",
        waist / hip if hip > 0 else np.nan,
        "waist divided by hip circumference",
        "ratio",
    )
    out = pd.DataFrame.from_dict(
        rows, orient="index", columns=["value", "units", "valid", "method"]
    )
    out.index.name = "measurement"
    out.attrs.update(
        source="fitted_skin",
        frame=frame,
        calibration=skin.quality.get("metric_scale", "unknown"),
    )
    return out
