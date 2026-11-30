"""Video-to-musculoskeletal fitting with local InstantHMR and metric depth."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ._instant import InstantPose, PersonDetector, PoseSmoother
from ._scene import (
    SceneError, estimate_scene_depth, fuse_scene_depth, place_floor, sample_sole_contacts,
    scene_planes_world, scene_points_world,
)
from ._video_assets import download_video_models
from .api import fit_msk
from .config import download_mhr, settings
from .inputs import Camera
from .results import SceneFit
from .skin import _set_height, constrain_body_volume, skin_fit_shape
from .volume import VolumeConstraint


@dataclass(frozen=True)
class VideoOptions:
    """Sampling, tracking and scene settings for a fixed camera."""

    fps: float = 15.0
    start_s: float = 0.0
    duration_s: float | None = None
    max_edge: int = 960
    focal_length_px: float | None = None
    scene_frames: int = 7
    seed: int = 42
    subject_x: float = 0.5
    confidence: float = 0.35
    smooth_pose: bool = True
    device: str = "auto"

    def __post_init__(self):
        if not np.isfinite([self.fps, self.start_s]).all() or self.fps <= 0 or self.start_s < 0:
            raise ValueError("Set a positive sample rate and a nonnegative start time.")
        if any(x is not None and (not np.isfinite(x) or x <= 0)
               for x in (self.duration_s, self.focal_length_px)):
            raise ValueError("Duration and camera focal length must be positive and finite.")
        if not isinstance(self.max_edge, int) or self.max_edge < 2:
            raise ValueError("max_edge must be an integer of at least two pixels.")
        if not isinstance(self.scene_frames, int) or self.scene_frames < 0:
            raise ValueError("scene_frames must be a nonnegative integer.")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if not 0 <= self.subject_x <= 1 or not 0 < self.confidence < 1:
            raise ValueError("Use subject_x in [0, 1] and confidence in (0, 1).")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Use device='auto', 'cpu' or 'cuda'.")


def _boxes(detector, rgb):
    boxes, score = detector(rgb)
    score = np.asarray(score, float)
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if score.shape != (len(boxes),):
        raise ValueError("The person detector must return aligned XYXY boxes and confidence scores.")
    h, w = rgb.shape[:2]
    boxes = np.clip(boxes, 0, [w - 1, h - 1, w - 1, h - 1])
    keep = np.isfinite(boxes).all(axis=1) & np.isfinite(score)
    keep &= ((boxes[:, 2:] - boxes[:, :2]) >= 4).all(axis=1) & (score > 0)
    return boxes[keep], np.clip(score[keep], 0, 1)


def _match(boxes, scores, previous, width, subject_x):
    if not len(boxes):
        return None
    if previous is None:
        centers = (boxes[:, 0] + boxes[:, 2]) / (2 * width)
        return int(np.argmin(abs(centers - subject_x) + 0.1 * (1 - scores)))
    spans = np.minimum(boxes[:, 2:], previous[2:]) - np.maximum(boxes[:, :2], previous[:2])
    overlap = np.maximum(spans, 0).prod(axis=1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + np.prod(previous[2:] - previous[:2]) - overlap
    iou = overlap / np.maximum(union, 1)
    index = int(iou.argmax())
    return index if iou[index] >= 0.1 or len(boxes) == 1 else None


def _track_video(path, network, detector, options):
    import cv2

    rng = np.random.default_rng(options.seed)
    capture = cv2.VideoCapture(str(path))
    rows, samples, seen = [], {}, np.zeros(options.scene_frames, dtype=int)
    previous, intrinsics, height, width = None, None, 0, 0
    smoother = PoseSmoother()
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Could not read a video with a known frame rate.")
        first = int(np.ceil(options.start_s * source_fps - 1e-9))
        last = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        last = int(last) if np.isfinite(last) and last > 0 else None
        if options.duration_s is not None:
            end = int(np.ceil((options.start_s + options.duration_s) * source_fps - 1e-9))
            last = end if last is None else min(last, end)
        sample_step = max(1, source_fps / options.fps)
        if first and not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Could not seek to the requested start time.")
        index = first
        while last is None or index < last:
            ok, bgr = capture.read()
            if not ok:
                break
            if index == first + round(len(rows) * sample_step):
                source_h, source_w = bgr.shape[:2]
                scale = min(1, options.max_edge / max(source_h, source_w))
                width, height = max(1, round(scale * source_w)), max(1, round(scale * source_h))
                if scale < 1:
                    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if intrinsics is None:
                    focal = (options.focal_length_px * scale if options.focal_length_px is not None
                             else network.focal_px(height, width))
                    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
                boxes, confidence = _boxes(detector, rgb)
                time_s = index / source_fps
                pose, identity, translation, score = np.full(204, np.nan), np.full(45, np.nan), np.full(3, np.nan), 0.0
                match = _match(boxes, confidence, previous, width, options.subject_x)
                if match is not None:
                    output = network.predict(rgb, boxes[match], intrinsics[0, 0])
                    if all(np.isfinite(item).all() for item in output) and output[2][2] > 0:
                        pose, identity, translation = output
                        if options.smooth_pose:
                            pose = smoother(pose, time_s)
                        score, previous = confidence[match], boxes[match]
                if options.scene_frames:
                    if last is not None:
                        bucket = min(len(seen) - 1, (index - first) * len(seen) // (last - first))
                        seen[bucket] += 1
                        replace_sample = rng.integers(seen[bucket]) == 0
                    else:
                        bucket = rng.integers(len(rows) + 1)
                        replace_sample = bucket < len(seen)
                    if replace_sample:
                        samples[bucket] = (len(rows), rgb, boxes)
                rows.append((time_s, score, pose, identity, translation))
            index += 1
    finally:
        capture.release()
    poses = pd.DataFrame(rows, columns=[
        "time_s", "confidence", "mhr_params", "shape_params", "camera_translation_m",
    ])
    if not (poses.confidence > 0).any():
        raise ValueError("No participant was tracked. Check the clip and the person detector.")
    return poses, intrinsics, (height, width), source_fps, sorted(samples.values(), key=lambda row: row[0])


def _scene_result(cloud, placement, camera, poses, info):
    floor = placement.floor_index
    contacts = placement.contacts
    if cloud is not None:
        points = scene_points_world(cloud, placement, camera)
        plane_id = np.full(len(points), -1, dtype=np.int32)
        for index, plane in enumerate(placement.planes):
            plane_id[plane.members] = index
        if floor is not None:
            plane_id[placement.planes[floor].members] = floor
        colors = cloud.rgb
        times = poses.time_s.to_numpy()[cloud.frame_indices]
    else:
        points = np.empty((0, 3))
        colors = np.empty((0, 3), dtype=np.uint8)
        plane_id = np.empty(0, dtype=np.int32)
        times = np.empty(0)
    contact_points = (
        contacts.points @ camera.world_rotation.T + camera.world_translation_m
        if contacts is not None else np.empty((0, 3))
    )
    return SceneFit(
        points, colors, plane_id, scene_planes_world(placement, camera), floor, times,
        contact_points, camera.intrinsics, camera.world_rotation, camera.world_translation_m,
        {
            **info, "floor_source": placement.source, "depth_scale": placement.scale,
            "floor_candidates": placement.candidates,
        },
    )


def video2msk(
    path, *, mass_kg=None, height_m=None, shape=None, volume_constraint=None,
    constrain_shape=True, ground=None, loads=(), compute="auto", options=None,
    models_dir=None, detector=None, skeleton_options=None, dynamics_options=None,
):
    """Track a fixed-camera video, reconstruct the scene and fit an MSKTrial."""
    started = perf_counter()
    path = Path(path).expanduser().resolve(strict=True)
    options = VideoOptions() if options is None else options
    if not isinstance(options, VideoOptions):
        raise TypeError("options must be a BioMHR VideoOptions instance.")
    if compute == "auto" and ground is None and mass_kg is not None:
        ground = "standing"
    if compute in ("dynamics", "muscles") and ground is None:
        ground = "standing"
    if mass_kg is not None and (not np.isfinite(mass_kg) or mass_kg <= 0):
        raise ValueError("mass_kg must be positive and finite.")
    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401
        import torch
    except ImportError as exc:
        raise ImportError("Install BioMHR with the video and msk extras.") from exc
    directory = Path(models_dir).expanduser().resolve() if models_dir is not None else download_video_models()
    network = InstantPose(directory / "instanthmr-medium-commercial.onnx", options.device)
    provider = network.model.get_providers()[0]
    if detector is None:
        detector = PersonDetector(directory / "yolox_nano.onnx", options.device, options.confidence)
    poses, intrinsics, image_shape, source_fps, samples = _track_video(path, network, detector, options)
    del network, detector
    info = {
        "source_video": path.name, "source_fps": source_fps, "pose_provider": provider,
        "tracking_confidence": poses.confidence.to_numpy(), "sampled_depth_frames": len(samples),
    }
    cloud = None
    if samples:
        indices, rgb, boxes = zip(*samples)
        device = "cuda" if options.device != "cpu" and torch.cuda.is_available() else "cpu"
        try:
            depth = estimate_scene_depth(rgb, directory / "depth", device)
            cloud = fuse_scene_depth(np.stack(rgb), depth, boxes, intrinsics, np.asarray(indices))
        except SceneError as exc:
            info["scene_rejection"] = str(exc)
    if settings.model_path is None and not (settings.cache_dir / "mhr-v1.0.1.pt").is_file():
        download_mhr()
    if shape is None:
        target = volume_constraint
        if target is None and constrain_shape and mass_kg is not None:
            target = VolumeConstraint.from_mass(mass_kg)
        shape = skin_fit_shape(poses, source="instanthmr", height_m=height_m, volume_constraint=target)
    elif volume_constraint is not None:
        shape = constrain_body_volume(shape, volume_constraint, height_m=height_m)
    else:
        shape = _set_height(shape, height_m)
    sole_samples = sample_sole_contacts(poses, shape, intrinsics, image_shape)
    placement = place_floor(cloud, sole_samples)
    camera = Camera(
        intrinsics, world_rotation=placement.rotation,
        world_translation_m=[0, placement.height_m or 0, 0],
    )
    dynamics = dict(dynamics_options or {})
    if placement.height_m is not None:
        dynamics.setdefault("floor_height_m", 0.0)
    trial = fit_msk(
        poses, source="instanthmr", shape=shape, coordinate_frame="camera",
        camera=camera, up_axis="Y", mass_kg=mass_kg, ground=ground, loads=loads,
        compute=compute, skeleton_options=skeleton_options, dynamics_options=dynamics,
    )
    info["analysis_seconds"] = perf_counter() - started
    info["floor_height_m"] = trial.dynamics.quality["floor_height_m"] if trial.dynamics is not None else (
        0.0 if placement.height_m is not None else None
    )
    trial.scene = _scene_result(cloud, placement, camera, poses, info)
    return trial
