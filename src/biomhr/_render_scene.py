"""Shared camera, colors, ground plane and force vectors for all renderers."""

import numpy as np

_COLORS = {
    "background": "#141921",
    "skin": "#a6c9db",
    "bones": "#f0e7d2",
    "muscles": "#2952b8",
    "muscles_active": "#ffb022",
    "muscles_unavailable": "#828c99",
    "floor": "#374653",
    "grf": "#36bca3",
    "grf_right": "#f5a34b",
    "grf_left": "#55cde6",
}
_LABELS = {"skin": "Skin", "bones": "Bones", "muscles": "Muscles", "floor": "Floor"}
_VIEWS = {
    "camera",
    "frontal",
    "left",
    "right",
    "back",
    "top",
    "left_oblique",
    "right_oblique",
    "rotate",
    "custom",
}
_ALIASES = {"front": "frontal", "left_side": "left", "right_side": "right"}


def _color(value):
    from PIL import ImageColor

    if isinstance(value, str):
        return np.asarray(ImageColor.getcolor(value, "RGB"), float) / 255.0
    rgb = np.asarray(value, float)
    if rgb.shape != (3,) or not np.isfinite(rgb).all() or min(rgb) < 0 or max(rgb) > 1:
        raise ValueError("Use a CSS color or three RGB values in [0, 1].")
    return rgb


def css(rgb):
    r, g, b = np.rint(255 * np.asarray(rgb)).astype(int)
    return f"rgb({r},{g},{b})"


def render_colors(background_color, colors):
    supplied = {
        ("bones" if name == "skeleton" else name): value
        for name, value in (colors or {}).items()
    }
    if background_color is not None:
        supplied["background"] = background_color
    if "grf" in supplied:
        supplied.setdefault("grf_right", supplied["grf"])
        supplied.setdefault("grf_left", supplied["grf"])
    palette = {name: _color(value) for name, value in {**_COLORS, **supplied}.items()}
    if "floor_grid" not in palette:
        floor = palette["floor"]
        palette["floor_grid"] = 0.84 * floor + 0.16 * (floor.mean() < 0.5)
    return palette


def render_labels(legend_labels):
    supplied = {
        ("bones" if name == "skeleton" else name): str(value)
        for name, value in (legend_labels or {}).items()
    }
    return {**_LABELS, **supplied}


def muscle_colors(activation, palette):
    fraction = np.clip(np.nan_to_num(activation), 0.0, 1.0) ** 0.55
    rgb = palette["muscles"] + fraction[..., None] * (
        palette["muscles_active"] - palette["muscles"]
    )
    return np.where(
        np.isfinite(activation)[..., None], rgb, palette["muscles_unavailable"]
    )


def force_color(label, palette):
    return palette.get(f"grf_{label}", palette["grf"])


def force_label(label, labels):
    return labels.get(f"grf_{label}", f"{labels.get('grf', 'GRF')} · {label}")


def ground_vectors(dynamics, transform, show_grf, show_floor, floor_height_m, scale):
    """Return the plane height and vectors in MuJoCo Z-up coordinates."""
    if floor_height_m is None and dynamics is not None:
        floor_height_m = getattr(dynamics, "quality", {}).get("floor_height_m")
    if floor_height_m is not None and not np.isfinite(floor_height_m):
        raise ValueError("floor_height_m must be finite.")
    if show_floor and floor_height_m is None:
        raise ValueError("Supply floor_height_m or solve a trial with a known floor.")
    height = floor_height_m if show_floor is not False else None
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("grf_scale must be positive in metres per newton.")
    if (
        not show_grf
        or dynamics is None
        or not len(getattr(dynamics, "ground_labels", ()))
    ):
        return height, None

    force = np.asarray(dynamics.ground_force_n) @ transform.T
    cop = np.asarray(dynamics.ground_cop_m) @ transform.T
    valid = np.asarray(dynamics.valid)[:, None] & np.isfinite(force).all(axis=2)
    valid &= np.isfinite(cop).all(axis=2) & (np.linalg.norm(force, axis=2) > 1e-6)
    return height, (dynamics.ground_labels, cop, cop + scale * force, valid)


def with_force_bounds(low, high, forces, frames):
    if forces is None:
        return low, high
    _, base, tip, valid = forces
    keep = valid[frames]
    if keep.any():
        points = np.concatenate((base[frames][keep], tip[frames][keep]))
        return np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
    return low, high


def floor_bounds(low, high, height, size_m=None):
    """Cover the movement area with a platform centered under the trial."""
    if size_m is None:
        size_m = np.maximum((high - low)[:2] + 1.4, 2.5)
    size = np.asarray(size_m, dtype=float)
    if size.shape not in ((), (2,)) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("floor_size_m must be a positive size or an (X, Y) pair.")
    center = (low[:2] + high[:2]) / 2
    x0, y0 = center - size / 2
    x1, y1 = center + size / 2
    return np.array(
        [[x0, y0, height], [x1, y0, height], [x1, y1, height], [x0, y1, height]]
    )


def floor_grid(corners, spacing_m):
    if spacing_m is None:
        return np.empty((0, 2, 3))
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("floor_grid_m must be positive or None.")
    (x0, y0, z), (x1, y1, _) = corners[[0, 2]]
    # Keep a reasonable line count when a large area is rendered.
    step = spacing_m * max(1, np.ceil(max(x1 - x0, y1 - y0) / (48 * spacing_m)))
    xs = np.arange(np.ceil(x0 / step), np.floor(x1 / step) + 1) * step
    ys = np.arange(np.ceil(y0 / step), np.floor(y1 / step) + 1) * step
    lines = [[(x, y0, z), (x, y1, z)] for x in xs]
    lines.extend([(x0, y, z), (x1, y, z)] for y in ys)
    return np.asarray(lines).reshape(-1, 2, 3)


def _subject_left(fit, transform, frame):
    origins = fit.body_origins_m
    for name in ("femur", "humerus"):
        if f"{name}_l" not in origins or f"{name}_r" not in origins:
            continue
        left = transform @ (origins[f"{name}_l"][frame] - origins[f"{name}_r"][frame])
        left[2] = 0
        norm = np.linalg.norm(left)
        if np.isfinite(norm) and norm > 1e-6:
            return left / norm
    return np.array([1.0, 0.0, 0.0])


def camera_angles(fit, view, center, frame, azimuth=None, elevation=None):
    """Resolve an orbit in the azimuth/elevation convention of mjvCamera."""
    view = str(view).lower().strip().replace("-", "_").replace(" ", "_")
    view = _ALIASES.get(view, view)
    if view not in _VIEWS:
        raise ValueError(
            "Use camera, frontal, left, right, back, top, left_oblique, right_oblique, rotate, or custom."
        )
    if view == "custom" and (azimuth is None or elevation is None):
        raise ValueError("Supply azimuth and elevation for a custom view.")

    transform = np.asarray(fit.quality["input_to_z_up"])
    left = _subject_left(fit, transform, frame)
    front = np.cross(left, [0.0, 0.0, 1.0])
    direction = {
        "left": left,
        "right": -left,
        "back": -front,
        "left_oblique": front + left,
        "right_oblique": front - left,
    }.get(view, front)
    pitch = -3.0
    if view == "camera":
        camera = getattr(fit._skin, "quality", {}).get("render_camera", {})
        if "position_world_m" in camera:
            direction = transform @ np.asarray(camera["position_world_m"]) - center
        elif "towards_camera_world" in camera:
            direction = transform @ np.asarray(camera["towards_camera_world"])
        elif getattr(fit._skin, "quality", {}).get("source") in (
            "instanthmr",
            "sam3d",
            "mhr",
            "rtmw",
        ):
            axis = (
                [0.0, 0.0, 1.0]
                if fit.conventions["world_up_axis"] == "Y"
                else [0.0, -1.0, 0.0]
            )
            direction = transform @ axis
        if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
            direction = front
        pitch = -np.degrees(np.arctan2(direction[2], np.linalg.norm(direction[:2])))
    if view == "top":
        pitch = -90.0
    bearing = np.degrees(np.arctan2(-direction[1], -direction[0]))
    bearing = bearing if azimuth is None else float(azimuth)
    pitch = pitch if elevation is None else float(elevation)
    if not np.isfinite([bearing, pitch]).all() or not -90.0 <= pitch <= 90.0:
        raise ValueError("Use finite azimuth and elevation from -90 to 90 degrees.")
    return view, bearing, pitch


def plotly_camera(azimuth, elevation, distance):
    a, e = np.radians([azimuth, elevation])
    forward = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    up = np.array([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    return {"eye": dict(zip("xyz", -distance * forward)), "up": dict(zip("xyz", up))}
