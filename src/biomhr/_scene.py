"""Fixed-camera scene fusion and sole-supported floor selection."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .inputs import Camera


LEVEL_CAMERA = np.diag([1.0, -1.0, -1.0])


class SceneError(ValueError):
    pass


@dataclass
class SceneCloud:
    points: np.ndarray
    rgb: np.ndarray
    pixels: np.ndarray
    grid: np.ndarray
    frame_indices: np.ndarray
    image_shape: tuple


@dataclass
class ScenePlane:
    normal: np.ndarray
    offset_m: float
    members: np.ndarray
    residual_m: float


@dataclass
class SoleSamples:
    points: np.ndarray
    pixels: np.ndarray
    speed_m_s: np.ndarray
    time_s: np.ndarray


@dataclass
class ContactBand:
    height_m: float
    points: np.ndarray
    frames: np.ndarray
    fraction: float


@dataclass
class FloorPlacement:
    rotation: np.ndarray
    height_m: float | None
    scale: float
    floor_index: int | None
    planes: list
    contacts: ContactBand | None
    candidates: list
    source: str


def estimate_scene_depth(images, model_directory, device):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model_directory, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_directory, local_files_only=True, use_safetensors=True,
    ).to(device).eval()
    if model.config.depth_estimation_type != "metric":
        raise SceneError("Scene reconstruction needs the metric depth checkpoint.")
    depths = []
    with torch.inference_mode():
        for rgb in images:
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            depth = processor.post_process_depth_estimation(
                model(**inputs), target_sizes=[rgb.shape[:2]],
            )[0]["predicted_depth"]
            depths.append(depth.float().cpu().numpy())
    return np.stack(depths)


def fuse_scene_depth(images, depths, boxes, intrinsics, frame_indices):
    height, width = depths.shape[1:]
    stride = max(1, int(np.ceil(np.sqrt(height * width / 18_000))))
    v, u = np.mgrid[0:height:stride, 0:width:stride]
    grid_shape = u.shape
    u, v = u.ravel(), v.ravel()
    z = depths[:, v, u].copy()
    visible = np.isfinite(z) & (z > 0.15) & (z < 19.9)
    margin = 0.03 * min(height, width)
    for row, frame_boxes in enumerate(boxes):
        for left, top, right, bottom in frame_boxes[np.isfinite(frame_boxes).all(axis=1)]:
            visible[row] &= ((u < left - margin) | (u > right + margin)
                             | (v < top - margin) | (v > bottom + margin))

    # Adjust small frame-to-frame depth scale changes using the shared background.
    anchor = int(visible.sum(axis=1).argmax())
    factors = np.ones(len(z))
    usable = np.zeros(len(z), dtype=bool)
    usable[anchor] = True
    for row in range(len(z)):
        shared = visible[row] & visible[anchor]
        if shared.sum() >= 100:
            log_ratio = np.log(z[anchor, shared] / z[row, shared])
            center = np.median(log_ratio)
            usable[row] = abs(center) < 0.45 and np.median(abs(log_ratio - center)) < 0.12
            factors[row] = np.exp(center)
    if len(z) > 1 and usable.sum() < 2:
        raise SceneError("Too little shared background in the sampled frames.")
    z = z[usable] * (factors[usable] / np.median(factors[usable]))[:, None]
    visible = visible[usable]
    source_rows = np.flatnonzero(usable)
    minimum = 2 if len(z) > 1 else 1
    columns = np.flatnonzero(visible.sum(axis=0) >= minimum)
    values = np.where(visible[:, columns], z[:, columns], np.nan)
    median = np.nanmedian(values, axis=0)
    residual = abs(values - median)
    agrees = residual <= np.maximum(0.07, 0.10 * median)
    stable = ((agrees.sum(axis=0) >= minimum)
              & (agrees.sum(axis=0) >= 0.6 * visible[:, columns].sum(axis=0)))
    columns, median = columns[stable], median[stable]
    if len(columns) < 180:
        raise SceneError("Too few consistent scene points remain after person masking.")
    representative = np.argmin(np.where(agrees[:, stable], residual[:, stable], np.inf), axis=0)
    u, v = u[columns], v[columns]
    rays = np.column_stack([u, v, np.ones_like(u)]) @ np.linalg.inv(intrinsics).T
    cloud = (rays * median[:, None]).astype(np.float32)
    grid = np.full(np.prod(grid_shape), -1, dtype=int)
    grid[columns] = np.arange(len(cloud))
    return SceneCloud(
        cloud, images[source_rows[representative], v, u], np.column_stack([u, v]),
        grid.reshape(grid_shape), frame_indices[usable], (height, width),
    )


def sample_sole_contacts(poses, shape, intrinsics, image_shape):
    from ._msk_ground import sole_contacts
    from .skin import skin_fit_pose

    track = np.flatnonzero(poses.confidence.to_numpy() > 0)
    if len(track) < 3:
        return None
    clock = poses.time_s.to_numpy()
    center = track[np.linspace(0, len(track) - 1, min(len(track), 40), dtype=int)]
    side_time = clock[center, None] + [-0.10, 0.10]
    prev = np.searchsorted(clock[track], side_time[:, 0], side="right") - 1
    after = np.searchsorted(clock[track], side_time[:, 1])
    sides = track[np.column_stack([prev, after]).clip(0, len(track) - 1)]
    rows = np.unique(np.r_[center, sides.ravel()])
    camera = Camera(intrinsics, world_rotation=LEVEL_CAMERA, world_translation_m=np.zeros(3))
    skin = skin_fit_pose(
        poses.iloc[rows], source="instanthmr", shape=shape, coordinate_frame="camera",
        camera=camera, up_axis="Y",
    )
    # Reuse the same heel and forefoot patches that BioMHR uses for contact.
    y_to_z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    patches = sole_contacts(skin, np.flatnonzero(skin.valid), y_to_z)
    if patches is None:
        return None
    patches = patches @ y_to_z @ LEVEL_CAMERA
    points = patches[np.searchsorted(rows, center)]
    nearby = patches[np.searchsorted(rows, sides)]
    dt = abs(clock[sides] - clock[center, None])
    distance = np.linalg.norm(nearby - points[:, None], axis=-1)
    speed = np.divide(
        distance, dt[:, :, None, None],
        out=np.full_like(distance, np.nan),
        where=((dt > 0.035) & (dt < 0.27))[:, :, None, None],
    )
    speed = np.fmax(speed[:, 0], speed[:, 1])
    projected = points @ intrinsics.T
    with np.errstate(invalid="ignore", divide="ignore"):
        pixels = projected[..., :2] / projected[..., 2:]
    height, width = image_shape
    border = max(6, round(0.025 * min(height, width)))
    visible = ((points[..., 2] > 0.15) & (pixels >= border).all(axis=-1)
               & (pixels < [width - border, height - border]).all(axis=-1))
    return SoleSamples(
        np.where(visible[..., None], points, np.nan), pixels,
        np.where(visible, speed, np.nan), clock[center],
    )


def contact_band(soles, normal):
    if soles is None:
        return None
    height = -soles.points @ normal
    low = np.where(np.isfinite(height), height, -np.inf)
    weight = np.where(
        (soles.speed_m_s <= 0.40) & (low >= low.max(axis=2, keepdims=True) - 0.035),
        1 / (1 + (soles.speed_m_s / 0.16) ** 2), 0,
    )
    patch = weight.argmax(axis=2)
    frame, side = np.where(weight.max(axis=2) > 0)
    if len(np.unique(frame)) < 3:
        return None
    ids = (frame, side, patch[frame, side])
    levels = height[ids]
    groups = (levels[None] >= levels[:, None]) & (levels[None] <= levels[:, None] + 0.075)
    needed = max(3, int(np.ceil(0.18 * len(np.unique(frame)))))
    sustained = np.array([len(np.unique(frame[group])) >= needed for group in groups])
    scores = np.where(sustained, groups @ weight[ids], 0)
    best = int(scores.argmax())
    if scores[best] <= 0:
        return None
    # A recurring lower surface can define the floor even when both feet are raised.
    lower = np.flatnonzero((levels > levels[best] + 0.075) & (scores >= 0.52 * scores[best]))
    if len(lower):
        best = int(lower[scores[lower].argmax()])
    use = groups[best]
    frame_fraction = len(np.unique(frame[use])) / len(np.unique(frame))
    return ContactBand(
        float(np.median(levels[use])), soles.points[ids][use], frame[use],
        float((frame_fraction + use.mean()) / 2),
    )


def scene_plane(points, pool, triangles, tolerance, rng, *, floor_only=False):
    minimum = max(50, int(0.012 * len(pool)))
    if len(pool) < minimum:
        return None
    active = np.zeros(len(points), dtype=bool)
    active[pool] = True
    local = triangles[active[triangles].all(axis=1)]
    seeds = rng.choice(pool, size=(448, 3))
    if len(local):
        seeds = np.vstack([seeds, local[rng.choice(len(local), min(len(local), 512), replace=False)]])
    a, b, c = points[seeds].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms, 1e-8)[:, None]
    offsets = -np.einsum("ij,ij->i", normals, a)
    normals[offsets < 0] *= -1
    offsets = abs(offsets)
    keep = (norms > 1e-5) & (offsets > 0.08)
    if floor_only:
        keep &= normals[:, 1] < -0.55
    normals, offsets = normals[keep], offsets[keep]

    xyz, limits = points[pool], tolerance[pool]
    best = 0.0
    for start in range(0, len(normals), 48):
        normal, offset = normals[start:start + 48], offsets[start:start + 48]
        residual = abs(np.einsum("ij,kj->ik", normal, xyz) + offset[:, None])
        scores = np.maximum(1 - (residual / limits) ** 2, 0).sum(axis=1)
        position = int(scores.argmax())
        if scores[position] > best:
            best, error = scores[position], residual[position]
    if best <= 0:
        return None

    for _ in range(3):
        inlier = error < limits
        if inlier.sum() < minimum:
            return None
        selected = xyz[inlier]
        weight = (1 - (error[inlier] / limits[inlier]) ** 2) ** 2 / limits[inlier] ** 2
        center = np.average(selected, axis=0, weights=weight)
        _, lengths, basis = np.linalg.svd(
            (selected - center) * np.sqrt(weight[:, None]), full_matrices=False,
        )
        if lengths[1] < 0.04 * lengths[0]:
            return None
        normal = basis[-1].astype(float)
        normal /= np.linalg.norm(normal)
        offset = float(-normal @ center)
        if offset < 0:
            normal, offset = -normal, -offset
        error = abs(xyz @ normal + offset)
    members = pool[error < limits]
    if len(members) < minimum or (floor_only and normal[1] >= -0.55):
        return None
    return ScenePlane(normal, offset, members, float(np.median(error[error < limits])))


def extract_scene_planes(cloud, soles):
    points, grid = cloud.points, cloud.grid
    # Neighborhood triplets improve coverage of small floor patches and wall sections.
    triangles = np.concatenate([
        np.stack([grid[:-step, :-step], grid[:-step, step:], grid[step:, :-step]], axis=-1)
        .reshape(-1, 3)
        for step in (2, 5, 9)
    ])
    triangles = triangles[(triangles >= 0).all(axis=1)]
    tolerance = np.maximum(0.027, 0.015 * points[:, 2])
    rng = np.random.default_rng(413)
    all_points = np.arange(len(points))
    pool, planes = all_points, []
    for _ in range(7):
        plane = scene_plane(points, pool, triangles, tolerance, rng)
        if plane is None or len(plane.members) < max(75, 0.012 * len(points)):
            break
        planes.append(plane)
        pool = np.setdiff1d(pool, plane.members, assume_unique=True)

    if soles is None:
        return planes
    feet = soles.pixels[np.isfinite(soles.speed_m_s) & (soles.speed_m_s <= 0.40)]
    if not len(feet):
        return planes
    distance, _ = cKDTree(feet).query(cloud.pixels)
    near_feet = all_points[distance <= 0.20 * min(cloud.image_shape)]
    for _ in range(3):
        plane = scene_plane(points, near_feet, triangles, tolerance, rng, floor_only=True)
        if plane is None:
            break
        near_feet = np.setdiff1d(near_feet, plane.members, assume_unique=True)
        if any(plane.normal @ p.normal > 0.992 and abs(plane.offset_m - p.offset_m) < 0.12
               for p in planes):
            continue
        residual = abs(points @ plane.normal + plane.offset_m)
        plane.members = np.flatnonzero(residual <= tolerance)
        plane.residual_m = float(np.median(residual[plane.members]))
        planes.append(plane)
    return planes


def camera_to_floor_rotation(up):
    right = np.array([1.0, 0.0, 0.0]) - up[0] * up
    right /= np.linalg.norm(right)
    return np.stack([right, up, np.cross(right, up)])


def place_floor(cloud, soles):
    planes = extract_scene_planes(cloud, soles) if cloud is not None else []
    candidates, accepted = [], []
    for index, plane in enumerate(planes):
        if plane.normal[1] >= -0.55 or not 0.15 <= plane.offset_m <= 6:
            continue
        info = {
            "plane": index + 1, "scene points": len(plane.members),
            "depth height (m)": plane.offset_m,
            "tilt (deg)": np.degrees(np.arccos(np.clip(-plane.normal[1], 0, 1))),
            "plane residual (m)": plane.residual_m,
            "sole height (m)": np.nan, "depth scale": np.nan,
            "nearby sole contacts": np.nan, "status": "No sustained visible soles",
        }
        candidates.append(info)
        band = contact_band(soles, plane.normal)
        if band is None:
            continue
        scale = band.height_m / plane.offset_m
        info.update({"sole height (m)": band.height_m, "depth scale": scale})
        if not (0.65 <= scale <= 1.55 and 0.15 <= band.height_m <= 6):
            info["status"] = "Depth and sole heights disagree"
            continue
        rotation = camera_to_floor_rotation(plane.normal)
        horizontal = rotation[[0, 2]].T
        floor_points = (cloud.points[plane.members] @ horizontal) * scale
        contact_points = band.points @ horizontal
        gap, _ = cKDTree(floor_points).query(contact_points)
        radius = np.clip(0.13 * band.points[:, 2], 0.20, 0.55)
        nearby = gap < radius
        fraction = float(nearby.mean())
        info["nearby sole contacts"] = fraction
        if fraction < 0.50 or len(np.unique(band.frames[nearby])) < 3:
            info["status"] = "Little floor support near soles"
            continue
        score = (2.4 * fraction + 0.8 * band.fraction - 1.7 * abs(np.log(scale))
                 - 0.60 * np.median(np.minimum(gap / radius, 2))
                 + 0.15 * min(len(plane.members) / (0.15 * len(cloud.points)), 1))
        info["status"] = "Supported"
        accepted.append((float(score), index, rotation, band, float(scale), info))
    if accepted:
        accepted.sort(key=lambda item: item[0], reverse=True)
        score, index, rotation, band, scale, info = accepted[0]
        chosen = planes[index]
        ambiguous = [
            details for other_score, other_index, _, _, _, details in accepted[1:]
            if score - other_score < 0.14 and (
                chosen.normal @ planes[other_index].normal < 0.985
                or abs(chosen.offset_m - planes[other_index].offset_m) > 0.14
            )
        ]
        if not ambiguous:
            info["status"] = "Selected floor"
            return FloorPlacement(
                rotation, band.height_m, scale, index, planes, band, candidates,
                "Depth plane supported by soles",
            )
        info["status"] = "Ambiguous support"
        for details in ambiguous:
            details["status"] = "Ambiguous support"
    band = contact_band(soles, LEVEL_CAMERA[1])
    if band is not None and 0.15 <= band.height_m <= 6:
        return FloorPlacement(
            LEVEL_CAMERA, band.height_m, 1.0, None, planes, band, candidates,
            "Level camera with visible sole contacts",
        )
    return FloorPlacement(
        LEVEL_CAMERA, None, 1.0, None, planes, None, candidates,
        "Level camera with BioMHR's standing-floor estimate",
    )


def scene_points_world(cloud, placement, camera):
    return placement.scale * (cloud.points @ camera.world_rotation.T) + camera.world_translation_m


def scene_planes_world(placement, camera):
    normals = np.asarray([p.normal for p in placement.planes]).reshape(-1, 3)
    normals = normals @ camera.world_rotation.T
    offsets = placement.scale * np.array([p.offset_m for p in placement.planes])
    return np.column_stack([normals, offsets - normals @ camera.world_translation_m])
