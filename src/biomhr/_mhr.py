"""Versioned access to the official MHR TorchScript model."""

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


SCALE_NAMES = [
    "scale_spine_length",
    "scale_neck_length",
    "scale_shoulder_width",
    "scale_uparms",
    "scale_lowarms",
    "scale_hip_width",
    "scale_uplegs",
    "scale_lowlegs",
    "scale_foot_length",
]


STATIC_SHAPE_FLEX_NAMES = [
    "spine_length_flexible",
    "neck_length_flexible",
    "shoulder_width_flexible",
    "arm_length_flexible",
    "hip_width_flexible",
    "leg_length_flexible",
]


BODY_POSE_NAMES = [
    "spine_twist0",
    "spine_lean0",
    "spine_bend0",
    "spine_twist1",
    "spine_lean1",
    "spine_bend1",
    "neck_twist",
    "neck_lean",
    "neck_bend",
    "head_twist",
    "head_lean",
    "head_bend",
    "r_clavicle_ry",
    "r_clavicle_rz",
    "r_uparm_twist",
    "r_uparm_ry",
    "r_uparm_rz",
    "r_elbow_bend",
    "r_lowarm_twist",
    "r_wrist_ry",
    "r_wrist_rz",
    "l_clavicle_ry",
    "l_clavicle_rz",
    "l_uparm_twist",
    "l_uparm_ry",
    "l_uparm_rz",
    "l_elbow_bend",
    "l_lowarm_twist",
    "l_wrist_ry",
    "l_wrist_rz",
    "r_upleg_twist",
    "r_upleg_ry",
    "r_upleg_rz",
    "r_knee_bend",
    "r_lowleg_twist",
    "r_foot_bend",
    "r_foot_lean0",
    "r_ball_bend",
    "l_upleg_twist",
    "l_upleg_ry",
    "l_upleg_rz",
    "l_knee_bend",
    "l_lowleg_twist",
    "l_foot_bend",
    "l_foot_lean0",
    "l_ball_bend",
]


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class MarkerProjector:
    labels: list[str]
    tri_ids: torch.Tensor
    bary: torch.Tensor
    normal_sign: torch.Tensor
    normal_offset_cm: torch.Tensor

    def ensure_autograd_safe(self) -> "MarkerProjector":
        """Replace inference-mode constants before differentiable projection.

        ``marker_projector`` is a lazy cached property and may first be touched
        while rendering a synthetic dataset inside ``torch.inference_mode``.
        Constants created there become inference tensors and cannot participate
        in the later marker reconstruction loss.  Cloning with inference mode
        explicitly disabled preserves the cache while making it safe for
        autograd.
        """

        is_inference = getattr(torch, "is_inference", lambda _tensor: False)
        names = ("tri_ids", "bary", "normal_sign", "normal_offset_cm")
        if any(is_inference(getattr(self, name)) for name in names):
            with torch.inference_mode(False):
                for name in names:
                    setattr(self, name, getattr(self, name).clone())
        return self

    def markers_from_vertices(
        self,
        vertices_cm: torch.Tensor,
        local_offsets_cm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and vertices_cm.requires_grad:
            self.ensure_autograd_safe()
        tri = vertices_cm[:, self.tri_ids, :]
        surface = (tri * self.bary[None, :, :, None]).sum(dim=2)
        e1 = tri[:, :, 1] - tri[:, :, 0]
        e2 = tri[:, :, 2] - tri[:, :, 0]
        t1 = F.normalize(e1, dim=-1, eps=1e-8)
        n = F.normalize(torch.cross(e1, e2, dim=-1), dim=-1, eps=1e-8)
        n = n * self.normal_sign[None, :, None]
        t2 = F.normalize(torch.cross(n, t1, dim=-1), dim=-1, eps=1e-8)
        marker = surface + self.normal_offset_cm[None, :, None] * n
        if local_offsets_cm is not None:
            off = local_offsets_cm
            if off.ndim == 2:
                off = off[None].expand(vertices_cm.shape[0], -1, -1)
            marker = (
                marker
                + off[..., 0, None] * t1
                + off[..., 1, None] * t2
                + off[..., 2, None] * n
            )
        return marker


@dataclass
class MHRRuntime:
    ctx: SimpleNamespace
    device: torch.device
    model: Any
    param_names: list[str]
    joint_names: list[str]
    param_limits: torch.Tensor
    rest_vertices_cm: np.ndarray
    faces: np.ndarray
    num_identity: int
    num_face: int
    num_model_params: int

    @property
    def scale_idx(self) -> torch.Tensor:
        return torch.as_tensor(
            [self.param_names.index(n) for n in SCALE_NAMES],
            dtype=torch.long,
            device=self.device,
        )

    @property
    def all_scale_idx(self) -> torch.Tensor:
        """Indices of every MHR rig-scale parameter, including hands/head."""

        return torch.as_tensor(
            [
                index
                for index, name in enumerate(self.param_names[: self.num_model_params])
                if name.startswith("scale_")
            ],
            dtype=torch.long,
            device=self.device,
        )

    @property
    def all_scale_names(self) -> list[str]:
        return [self.param_names[int(index)] for index in self.all_scale_idx.cpu()]

    @property
    def static_shape_idx(self) -> torch.Tensor:
        """All rig parameters that define a converted body's neutral shape."""

        names = set(STATIC_SHAPE_FLEX_NAMES)
        return torch.as_tensor(
            [
                index
                for index, name in enumerate(self.param_names[: self.num_model_params])
                if name.startswith("scale_") or name in names
            ],
            dtype=torch.long,
            device=self.device,
        )

    @property
    def static_shape_names(self) -> list[str]:
        return [self.param_names[int(index)] for index in self.static_shape_idx.cpu()]

    @property
    def pose_idx(self) -> torch.Tensor:
        return torch.as_tensor(
            [self.param_names.index(n) for n in BODY_POSE_NAMES],
            dtype=torch.long,
            device=self.device,
        )

    @property
    def faces_t(self) -> torch.Tensor:
        return torch.as_tensor(self.faces, dtype=torch.long, device=self.device)

    def zeros_face(self, batch: int) -> torch.Tensor:
        return torch.zeros(
            (batch, self.num_face), dtype=torch.float32, device=self.device
        )

    def zeros_identity(self, batch: int) -> torch.Tensor:
        return torch.zeros(
            (batch, self.num_identity), dtype=torch.float32, device=self.device
        )

    def zeros_params(self, batch: int) -> torch.Tensor:
        return torch.zeros(
            (batch, self.num_model_params), dtype=torch.float32, device=self.device
        )

    def bounded(self, raw: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        limits = self.param_limits.to(raw.device)
        lo = limits[idx, 0]
        hi = limits[idx, 1]
        return (lo + hi) / 2 + torch.tanh(raw) * ((hi - lo) / 2)

    def raw_for_value(self, value: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        limits = self.param_limits.to(value.device)
        lo = limits[idx, 0]
        hi = limits[idx, 1]
        mid = (lo + hi) / 2
        half = (hi - lo) / 2
        x = ((value - mid) / half.clamp_min(1e-8)).clamp(-0.999, 0.999)
        return torch.atanh(x)

    def compose_params(
        self,
        pose_values: torch.Tensor | None = None,
        scale_values: torch.Tensor | None = None,
        batch: int | None = None,
    ) -> torch.Tensor:
        if batch is None:
            for values in [pose_values, scale_values]:
                if values is not None:
                    batch = int(values.shape[0] if values.ndim > 1 else 1)
                    break
        batch = int(batch or 1)
        params = self.zeros_params(batch)
        if pose_values is not None:
            pose = pose_values if pose_values.ndim > 1 else pose_values[None]
            params[:, self.pose_idx] = pose.to(self.device)
        if scale_values is not None:
            scale = scale_values if scale_values.ndim > 1 else scale_values[None]
            scale = scale.to(self.device)
            if scale.shape[-1] == len(SCALE_NAMES):
                destination = self.scale_idx
            elif scale.shape[-1] == len(self.all_scale_idx):
                destination = self.all_scale_idx
            else:
                raise ValueError(
                    "scale_values must contain either the 9 BIOHMR body-scale "
                    f"parameters or all {len(self.all_scale_idx)} native MHR scale "
                    f"parameters; got {scale.shape[-1]}."
                )
            params[:, destination] = scale
        return params

    def forward_parameters(
        self,
        model_parameters: torch.Tensor | np.ndarray,
        identity: torch.Tensor | np.ndarray | None = None,
        face_expression: torch.Tensor | np.ndarray | None = None,
        *,
        apply_pose_correctives: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the complete MHR pose, scale, identity, and face controls."""

        params = torch.as_tensor(
            model_parameters,
            dtype=torch.float32,
            device=self.device,
        )
        if params.ndim == 1:
            params = params[None]
        if params.ndim != 2 or params.shape[1] != self.num_model_params:
            raise ValueError(
                "model_parameters must have shape [batch, "
                f"{self.num_model_params}], got {tuple(params.shape)}."
            )
        batch = int(params.shape[0])

        if identity is None:
            identity_t = self.zeros_identity(batch)
        else:
            identity_t = torch.as_tensor(
                identity, dtype=torch.float32, device=self.device
            )
            if identity_t.ndim == 1:
                identity_t = identity_t[None]
            if identity_t.shape[0] == 1 and batch > 1:
                identity_t = identity_t.expand(batch, -1)
        if identity_t.shape != (batch, self.num_identity):
            raise ValueError(
                f"identity must have shape [batch, {self.num_identity}], got "
                f"{tuple(identity_t.shape)}."
            )

        if face_expression is None:
            face_t = self.zeros_face(batch)
        else:
            face_t = torch.as_tensor(
                face_expression, dtype=torch.float32, device=self.device
            )
            if face_t.ndim == 1:
                face_t = face_t[None]
            if face_t.shape[0] == 1 and batch > 1:
                face_t = face_t.expand(batch, -1)
        if face_t.shape != (batch, self.num_face):
            raise ValueError(
                f"face_expression must have shape [batch, {self.num_face}], got "
                f"{tuple(face_t.shape)}."
            )
        return self.model(identity_t, params, face_t, apply_pose_correctives)

    def forward_neutral(
        self,
        scale_values: torch.Tensor | np.ndarray | None = None,
        identity: torch.Tensor | np.ndarray | None = None,
        *,
        apply_pose_correctives: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def batch_len(values: torch.Tensor | np.ndarray | None) -> int | None:
            if values is None:
                return None
            if isinstance(values, torch.Tensor):
                return int(values.shape[0] if values.ndim > 1 else 1)
            arr = np.asarray(values)
            return int(arr.shape[0] if arr.ndim > 1 else 1)

        if scale_values is None and identity is None:
            batch = 1
        else:
            batch = batch_len(scale_values) or batch_len(identity) or 1

        if scale_values is None:
            scale_t = torch.zeros(
                (batch, len(SCALE_NAMES)), dtype=torch.float32, device=self.device
            )
        else:
            scale_t = torch.as_tensor(
                scale_values, dtype=torch.float32, device=self.device
            )
            if scale_t.ndim == 1:
                scale_t = scale_t[None]

        if identity is None:
            identity_t = self.zeros_identity(batch)
        else:
            identity_t = torch.as_tensor(
                identity, dtype=torch.float32, device=self.device
            )
            if identity_t.ndim == 1:
                identity_t = identity_t[None]

        return self.model(
            identity_t,
            self.compose_params(scale_values=scale_t, batch=batch),
            self.zeros_face(batch),
            apply_pose_correctives,
        )

    def forward_pose(
        self,
        pose_values: torch.Tensor | np.ndarray,
        scale_values: torch.Tensor | np.ndarray | None = None,
        identity: torch.Tensor | np.ndarray | None = None,
        *,
        base_model_parameters: torch.Tensor | np.ndarray | None = None,
        apply_pose_correctives: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(pose_values, torch.Tensor):
            batch = int(pose_values.shape[0] if pose_values.ndim > 1 else 1)
            pose_t = pose_values.to(self.device, dtype=torch.float32)
        else:
            pose_t = torch.as_tensor(
                pose_values, dtype=torch.float32, device=self.device
            )
            batch = int(pose_t.shape[0] if pose_t.ndim > 1 else 1)
        if pose_t.ndim == 1:
            pose_t = pose_t[None]

        if base_model_parameters is not None and scale_values is not None:
            raise ValueError("Pass scale_values or base_model_parameters, not both.")
        if base_model_parameters is None:
            if scale_values is None:
                scale_t = torch.zeros(
                    (batch, len(SCALE_NAMES)), dtype=torch.float32, device=self.device
                )
            else:
                scale_t = torch.as_tensor(
                    scale_values, dtype=torch.float32, device=self.device
                )
                if scale_t.ndim == 1:
                    scale_t = scale_t[None].expand(batch, -1)
            params = self.compose_params(
                pose_values=pose_t, scale_values=scale_t, batch=batch
            )
        else:
            params = torch.as_tensor(
                base_model_parameters,
                dtype=torch.float32,
                device=self.device,
            )
            if params.ndim == 1:
                params = params[None]
            if params.shape[0] == 1 and batch > 1:
                params = params.expand(batch, -1)
            if params.shape != (batch, self.num_model_params):
                raise ValueError(
                    "base_model_parameters must have shape [batch, "
                    f"{self.num_model_params}], got {tuple(params.shape)}."
                )
            params = params.clone()
            params[:, self.pose_idx] = pose_t

        if identity is None:
            identity_t = self.zeros_identity(batch)
        else:
            identity_t = torch.as_tensor(
                identity, dtype=torch.float32, device=self.device
            )
            if identity_t.ndim == 1:
                identity_t = identity_t[None].expand(batch, -1)

        return self.model(
            identity_t, params, self.zeros_face(batch), apply_pose_correctives
        )

    @cached_property
    def marker_projector(self) -> MarkerProjector:
        if self.ctx.marker_map_path is None or not self.ctx.marker_map_path.exists():
            raise ValueError("No marker map path available.")
        return build_marker_projector(self.ctx.marker_map_path, self)


_RUNTIME_CACHE: dict[tuple[str, str], MHRRuntime] = {}


def load_mhr_runtime(
    ctx: SimpleNamespace, *, device: str | None = None, use_cache: bool = True
) -> MHRRuntime:
    if ctx.mhr_model_path is None or not ctx.mhr_model_path.exists():
        raise ValueError(
            "MHR checkpoint is missing. Run biomhr.download_mhr() or pass model_path to configure()."
        )

    resolved = resolve_device(device or ctx.device)
    key = (
        str(ctx.mhr_model_path.resolve()),
        str(ctx.marker_map_path.resolve()) if ctx.marker_map_path else "",
        str(resolved),
    )
    if use_cache and key in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[key]

    model = torch.jit.load(str(ctx.mhr_model_path), map_location=resolved).eval()
    param_names = list(model.get_parameter_names())
    joint_names = list(model.get_joint_names())
    missing_scales = [name for name in SCALE_NAMES if name not in param_names]
    missing_pose = [name for name in BODY_POSE_NAMES if name not in param_names]
    if missing_scales:
        raise ValueError(
            f"MHR model missing expected scale parameters: {missing_scales}"
        )
    if missing_pose:
        raise ValueError(
            f"MHR model missing expected body-pose parameters: {missing_pose}"
        )

    state = model.state_dict()
    runtime = MHRRuntime(
        ctx=ctx,
        device=resolved,
        model=model,
        param_names=param_names,
        joint_names=joint_names,
        param_limits=model.get_parameter_limits().detach().to(resolved),
        rest_vertices_cm=state["character_torch.mesh.rest_vertices"]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        faces=state["character_torch.mesh.faces"]
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64),
        num_identity=int(model.get_num_identity_blendshapes()),
        num_face=int(model.get_num_face_expression_blendshapes()),
        num_model_params=len(param_names) - int(model.get_num_identity_blendshapes()),
    )
    _RUNTIME_CACHE[key] = runtime
    return runtime


def build_marker_projector(
    marker_map_path: Path, runtime: MHRRuntime
) -> MarkerProjector:
    markers = json.loads(marker_map_path.read_text(encoding="utf-8"))["markers"]
    faces = np.asarray([marker["face"] for marker in markers.values()], dtype=np.int64)
    if np.any(faces < 0) or np.any(faces >= len(runtime.faces)):
        raise ValueError("The marker map requires the public MHR v1.0.1 mesh topology.")
    weights = [marker["barycentric"] for marker in markers.values()]
    with torch.inference_mode(False):
        return MarkerProjector(
            labels=list(markers),
            tri_ids=torch.as_tensor(
                runtime.faces[faces], dtype=torch.long, device=runtime.device
            ),
            bary=torch.as_tensor(weights, dtype=torch.float32, device=runtime.device),
            normal_sign=torch.ones(len(markers), device=runtime.device),
            normal_offset_cm=torch.zeros(len(markers), device=runtime.device),
        )
