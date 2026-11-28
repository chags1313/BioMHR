"""Rigid geometric utilities."""

import numpy as np
from scipy.spatial.transform import Rotation


def _unit(x):
    x = np.asarray(x, float)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-10):
        raise ValueError("Degenerate rig/atlas axis")
    return x / norm


def _align(a, b):
    """Proper shortest rotations, including parallel/antiparallel axes."""
    a, b = np.broadcast_arrays(_unit(a), _unit(b))
    cross = np.cross(a, b)
    dot = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    sine = np.linalg.norm(cross, axis=-1)
    axis = cross / np.maximum(sine[..., None], 1e-15)
    opposite = dot < -1 + 1e-10
    helper = np.eye(3)[np.argmin(abs(a), axis=-1)]
    axis = np.where(opposite[..., None], _unit(np.cross(a, helper)), axis)
    return Rotation.from_rotvec(axis * np.arctan2(sine, dot)[..., None]).as_matrix()


def _neutral_state_from_fit(fit):
    neutral = fit.quality.get("neutral_state_cm")
    if neutral is not None:
        return neutral
    from .skin import _runtime
    import torch

    runtime = _runtime()
    parameters = np.asarray(fit.body["base"]).copy()[None]
    parameters[:, runtime.pose_idx.cpu().numpy()] = 0.0
    with torch.inference_mode():
        _, state = runtime.forward_parameters(parameters, identity=fit.body["identity"])
    names = list(map(str, runtime.joint_names))
    return state[0].cpu().numpy()[[names.index(str(name)) for name in fit.rig_names]]
