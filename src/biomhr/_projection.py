"""MHR joint-space observations and calibrated pinhole fitting."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ._ik import matrix6d, motion_limits, rotation6d, smooth_coordinates


class JointDecoder(nn.Module):
    """Decode selected native joint centres in centimetres."""

    def __init__(self, runtime, shape, indices, pelvis):
        super().__init__()
        self.character = runtime.model.character_torch
        self.identity_size = runtime.num_identity
        self.pose_indices = runtime.pose_idx
        self.base = torch.as_tensor(shape.body["base"], device=runtime.device)
        self.scale = shape.body["scale"]
        self.point_ids = torch.as_tensor(indices, device=runtime.device)
        self.anchor_ids = torch.as_tensor(pelvis, device=runtime.device)

    def native(self, pose):
        params = self.base.expand(len(pose), -1).index_copy(1, self.pose_indices, pose)
        joint_params = self.character.model_parameters_to_joint_parameters(
            torch.cat((params, pose.new_zeros((len(pose), self.identity_size))), dim=1)
        )
        state = self.character.joint_parameters_to_skeleton_state(joint_params)
        return state[:, self.point_ids, :3] * self.scale

    def forward(self, pose):
        points = self.native(pose)
        return points - points[:, self.anchor_ids].mean(dim=1, keepdim=True)


def fit_pixels(runtime, shape, time, points, weights, ids, options, camera, pelvis):
    """Fit the joints of a calibrated body to undistorted image points."""
    device = runtime.device
    model = JointDecoder(runtime, shape, ids, pelvis)
    lo, hi = motion_limits(runtime, options)
    neutral = torch.zeros_like(lo).clamp(lo, hi)
    default = matrix6d(np.diag([1.0, -1.0, -1.0]))
    intrinsics = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)
    valid = (weights > 0).sum(axis=1) >= options.minimum_points
    if not valid.any():
        raise ValueError("No frames have enough observed landmarks for camera fitting.")
    qpos = np.full((len(time), len(lo)), np.nan, np.float32)
    orientations = np.repeat(np.eye(3)[None], len(time), axis=0)
    roots = np.zeros((len(time), 3))
    errors = np.full(len(time), np.nan)
    usable = np.flatnonzero(valid)
    reference = model(neutral[None]).detach().cpu().numpy()[0] / 100
    for start in range(0, len(usable), options.batch_frames):
        batch = usable[start : start + options.batch_frames]
        targets, confidence = points[batch], weights[batch]
        mask = confidence > 0
        displacement = targets - targets[:, pelvis].mean(axis=1, keepdims=True)
        observed_extent = np.nanmax(
            np.where(mask, np.linalg.norm(displacement, axis=2), np.nan), axis=1
        )
        model_extent = np.max(
            np.where(mask, np.linalg.norm(reference, axis=1), 0), axis=1
        )
        depth = np.clip(
            camera.intrinsics[0, 0] * model_extent / np.maximum(observed_extent, 1.0),
            0.5,
            50.0,
        )
        bearing = (
            np.column_stack((targets[:, pelvis].mean(axis=1), np.ones(len(batch))))
            @ np.linalg.inv(camera.intrinsics).T
        )
        initial = bearing * depth[:, None]
        q = nn.Parameter(neutral.repeat(len(batch), 1))
        r = nn.Parameter(torch.as_tensor(default, device=device).repeat(len(batch), 1))
        t = nn.Parameter(torch.as_tensor(initial, dtype=torch.float32, device=device))
        y = torch.as_tensor(np.nan_to_num(targets), dtype=torch.float32, device=device)
        w = torch.as_tensor(confidence, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam([q, r, t], lr=options.learning_rate)
        best = torch.full((len(batch),), torch.inf, device=device)
        saved = [x.detach().clone() for x in (q, r, t)]
        for _ in range(options.coarse_steps + options.refine_steps):
            optimizer.zero_grad(set_to_none=True)
            pose = q
            if options.fixed_girdle:
                from ._mhr import BODY_POSE_NAMES

                fixed = [
                    BODY_POSE_NAMES.index(f"{s}_clavicle_{a}")
                    for s in "lr"
                    for a in ("ry", "rz")
                ]
                pose = q.clone()
                pose[:, fixed] = 0.0
            spatial = model(pose) / 100 @ rotation6d(r).transpose(1, 2) + t[:, None]
            image = spatial @ intrinsics.T
            xy = image[..., :2] / image[..., 2:].clamp_min(0.05)
            residual = F.smooth_l1_loss(xy, y, beta=5.0, reduction="none").sum(dim=2)
            losses = (
                (residual * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                + options.pose_prior_weight
                * 100
                * (pose - neutral).square().mean(dim=1)
                + 50 * torch.relu(0.1 - spatial[..., 2]).square().mean(dim=1)
            )
            with torch.no_grad():
                better = losses < best
                best = torch.minimum(best, losses)
                for store, value in zip(saved, (pose, r, t)):
                    store.copy_(torch.where(better[:, None], value, store))
            losses.sum().backward()
            optimizer.step()
            with torch.no_grad():
                q.clamp_(lo, hi)
                t[:, 2].clamp_(min=0.25)
        pose, rotation, root = saved
        qpos[batch], orientations[batch], roots[batch] = (
            pose.detach().cpu().numpy(),
            rotation6d(rotation).cpu().numpy(),
            root.cpu().numpy(),
        )
    qpos, _, _ = smooth_coordinates(qpos, time, valid, options)
    qpos = np.clip(qpos, lo.cpu().numpy(), hi.cpu().numpy())
    params = np.tile(shape.body["base"], (len(time), 1))
    params[:, model.pose_indices.cpu().numpy()] = qpos
    with torch.no_grad():
        for start in range(0, len(usable), options.batch_frames):
            batch = usable[start : start + options.batch_frames]
            q = torch.as_tensor(qpos[batch], dtype=torch.float32, device=device)
            xyz = model.native(q).cpu().numpy() / 100
            anchor = xyz[:, pelvis].mean(axis=1)
            rotation = orientations[batch]
            predicted = (xyz - anchor[:, None]) @ rotation.transpose(0, 2, 1) + roots[
                batch, None
            ]
            image = predicted @ camera.intrinsics.T
            xy = image[..., :2] / image[..., 2:].clip(0.05)
            squared = np.sum(np.square(xy - np.nan_to_num(points[batch])), axis=2)
            errors[batch] = np.sqrt(
                np.sum(squared * weights[batch], axis=1) / weights[batch].sum(axis=1)
            )
            roots[batch] -= np.einsum("fij,fj->fi", rotation, anchor)
    if camera.world_rotation is not None:
        orientations = camera.world_rotation @ orientations
        roots = roots @ camera.world_rotation.T + camera.world_translation_m
    else:
        # Camera x-right/y-down/z-forward to the package Y-up convention.
        camera_to_y_up = np.diag([1.0, -1.0, -1.0])
        orientations = camera_to_y_up @ orientations
        roots = roots @ camera_to_y_up.T
    return params, orientations, roots, valid, errors
