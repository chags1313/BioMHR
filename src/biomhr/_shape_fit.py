"""Fit one MHR identity and set of segment lengths from observations."""

import numpy as np
import torch
from torch import nn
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
    "scale_l_hands",
    "scale_r_hands",
]


class VariableBodyDecoder(nn.Module):
    """Exact sparse native skin; differentiable static identity and rig scale."""

    def __init__(self, runtime, kind="markers", joint_targets=None):
        super().__init__()
        from ._ik import quaternion_matrix

        self.quaternion_matrix = quaternion_matrix
        self.runtime = runtime
        self.kind = kind
        model = runtime.model
        self.character = model.character_torch
        projector = runtime.marker_projector.ensure_autograd_safe()
        vertex_ids, inverse = torch.unique(
            projector.tri_ids.reshape(-1), sorted=True, return_inverse=True
        )
        self.register_buffer("vertex_ids", vertex_ids)
        self.register_buffer("tri_local", inverse.reshape(projector.tri_ids.shape))
        for name in ["bary", "normal_sign", "normal_offset_cm"]:
            self.register_buffer(name, getattr(projector, name).detach().clone())
        blend = self.character.blend_shape
        self.register_buffer(
            "base_points", blend.base_shape[vertex_ids].detach().clone()
        )
        self.register_buffer(
            "shape_vectors", blend.shape_vectors[:, vertex_ids].detach().clone()
        )
        correctives = model.pose_correctives_model
        self.correctives = correctives
        self.hidden = getattr(correctives.pose_dirs_predictor, "0")
        last = getattr(correctives.pose_dirs_predictor, "2")
        rows = (
            vertex_ids[:, None] * 3 + torch.arange(3, device=runtime.device)[None]
        ).reshape(-1)
        self.register_buffer("corrective_weight", last.weight[rows].detach().clone())
        self.register_buffer(
            "corrective_bias",
            last.bias[rows].detach().clone() if last.bias is not None else None,
        )
        lbs = self.character.linear_blend_skinning
        remap = torch.full(
            (int(lbs.num_vertices),), -1, device=runtime.device, dtype=torch.long
        )
        remap[vertex_ids] = torch.arange(len(vertex_ids), device=runtime.device)
        keep = remap[lbs.vert_indices_flattened] >= 0
        self.register_buffer(
            "skin_joints", lbs.skin_indices_flattened[keep].detach().clone()
        )
        self.register_buffer(
            "skin_vertices", remap[lbs.vert_indices_flattened[keep]].detach().clone()
        )
        self.register_buffer(
            "skin_weights", lbs.skin_weights_flattened[keep].detach().clone()
        )
        self.register_buffer("inverse_bind", lbs.inverse_bind_pose.detach().clone())
        self.register_buffer("pose_idx", runtime.pose_idx)
        labels = list(projector.labels)
        self.names = labels
        self.register_buffer(
            "pelvis_ids",
            torch.tensor(
                [labels.index(n) for n in runtime.anchor_names], device=runtime.device
            ),
        )
        if kind == "pose":
            self.names = list(joint_targets)
            lookup = {n: i for i, n in enumerate(runtime.joint_names)}
            self.register_buffer(
                "point_ids",
                torch.tensor(
                    [lookup[node] for node in joint_targets.values()],
                    device=runtime.device,
                ),
            )
            self.register_buffer(
                "hips",
                torch.tensor(
                    [self.names.index("left_hip"), self.names.index("right_hip")],
                    device=runtime.device,
                ),
            )

    def forward(self, q, base, identity, scale):
        count = len(q)
        full = base[None].expand(count, -1).index_copy(1, self.pose_idx, q)
        jp = self.character.model_parameters_to_joint_parameters(
            torch.cat([full, q.new_zeros((count, self.runtime.num_identity))], 1)
        )
        state = self.character.joint_parameters_to_skeleton_state(jp)
        if self.kind == "pose":
            # Calibration uses rig joints/MCPs. Surface foot anchors receive
            # zero calibration weight and are rebuilt after static fitting.
            p = state[:, self.point_ids, :3]
            return (p - p[:, self.hips].mean(1, keepdim=True)) * scale
        feature = self.correctives._pose_features_from_joint_params(jp)
        template = (
            self.base_points[None]
            + torch.einsum("kvc,k->vc", self.shape_vectors, identity)[None]
        )
        template = template + F.linear(
            F.relu(self.hidden(feature)), self.corrective_weight, self.corrective_bias
        ).reshape(count, -1, 3)
        bind = self.inverse_bind[self.skin_joints]
        current = state[:, self.skin_joints]
        qr = self.quaternion_matrix
        local = (
            torch.einsum(
                "mij,nmj->nmi",
                qr(bind[:, 3:7]),
                template[:, self.skin_vertices] * bind[None, :, 7:8],
            )
            + bind[None, :, :3]
        )
        moved = (
            torch.einsum(
                "nmij,nmj->nmi", qr(current[..., 3:7]), local * current[..., 7:8]
            )
            + current[..., :3]
        )
        vertices = torch.zeros_like(template).index_add(
            1, self.skin_vertices, moved * self.skin_weights[None, :, None]
        )
        tri = vertices[:, self.tri_local]
        normal = F.normalize(
            torch.cross(
                tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1
            ),
            dim=-1,
            eps=1e-8,
        )
        p = (tri * self.bary[None, :, :, None]).sum(2) + normal * self.normal_sign[
            None, :, None
        ] * self.normal_offset_cm[None, :, None]
        return (p - p[:, self.pelvis_ids].mean(1, keepdim=True)) * scale


def geometry_bend_initialization(target, confidence, names, neutral):
    """Use the observed elbow/knee bend to avoid neutral-pose local minima."""
    from ._ik import BODY_POSE_NAMES

    q = np.repeat(np.asarray(neutral)[None], len(target), 0)
    lookup = {n: i for i, n in enumerate(names)}
    for side, word in [("l", "left"), ("r", "right")]:
        if "LASI" in lookup:
            wrist = (
                target[:, lookup[side.upper() + "WRA"]]
                + target[:, lookup[side.upper() + "WRB"]]
            ) / 2
            shoulder = target[:, lookup[side.upper() + "SHO"]]
            elbow = target[:, lookup[side.upper() + "ELB"]]
            ok = (
                (confidence[:, lookup[side.upper() + "SHO"]] > 0)
                & (confidence[:, lookup[side.upper() + "ELB"]] > 0)
                & (confidence[:, lookup[side.upper() + "WRA"]] > 0)
                & (confidence[:, lookup[side.upper() + "WRB"]] > 0)
            )
        else:
            shoulder = target[:, lookup[word + "_shoulder"]]
            elbow = target[:, lookup[word + "_elbow"]]
            wrist = target[:, lookup[word + "_wrist"]]
            ok = np.all(
                np.stack(
                    [
                        confidence[:, lookup[word + "_" + n]] > 0
                        for n in ["shoulder", "elbow", "wrist"]
                    ]
                ),
                axis=0,
            )
        u = shoulder - elbow
        v = wrist - elbow
        angle = np.pi - np.arccos(
            np.clip(
                np.sum(u * v, -1)
                / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)).clip(1e-8),
                -1,
                1,
            )
        )
        q[ok, BODY_POSE_NAMES.index(side + "_elbow_bend")] = angle[ok]
    return q.astype("float32")


def calibrate_body(runtime, target_cm, confidence, kind, cfg, joint_targets=None):
    """One static body and independent calibration poses, fitted to own data."""
    from ._ik import proper_alignment, matrix6d, rotation6d, motion_limits

    decoder = VariableBodyDecoder(runtime, kind, joint_targets).eval()
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)
    device = runtime.device
    target = np.asarray(target_cm, np.float32)
    conf = np.asarray(confidence, np.float32)
    good = np.isfinite(target).all(-1) & np.isfinite(conf) & (conf > 0)
    conf = np.where(good, conf, 0.0)
    frames = np.flatnonzero((conf > 0).sum(1) >= cfg.minimum_points)
    if len(frames) < 4:
        raise ValueError(
            "Static calibration needs at least four adequately observed frames"
        )
    count = min(int(cfg.body_calibration_frames), len(frames))
    ids = frames[np.unique(np.linspace(0, len(frames) - 1, count).round().astype(int))]
    y = torch.as_tensor(np.nan_to_num(target[ids]), device=device)
    w = torch.as_tensor(conf[ids], device=device)
    base = torch.zeros(runtime.num_model_params, device=device)
    identity = torch.zeros(runtime.num_identity, device=device)
    lo, hi = motion_limits(runtime, cfg)
    neutral = torch.zeros(len(lo), device=device).clamp(lo, hi)
    with torch.no_grad():
        neutral_points = (
            decoder(neutral[None], base, identity, base.new_tensor(1.0))[0]
            .cpu()
            .numpy()
        )
    scale_initial = 1.0
    if kind == "markers":
        names = {n: i for i, n in enumerate(decoder.names)}
        ratios = []
        for a, b in [
            ("LSHO", "LELB"),
            ("RSHO", "RELB"),
            ("LELB", "LWRA"),
            ("RELB", "RWRA"),
            ("LKNE", "LANK"),
            ("RKNE", "RANK"),
            ("LASI", "RASI"),
        ]:
            i, j = names[a], names[b]
            ok = (conf[ids, i] > 0) & (conf[ids, j] > 0)
            dist = np.linalg.norm(target[ids, i] - target[ids, j], axis=-1)
            length = np.linalg.norm(neutral_points[i] - neutral_points[j])
            ratios.extend((dist[ok] / max(length, 1e-6)).tolist())
        scale_initial = float(np.clip(np.median(ratios), 0.55, 1.65)) if ratios else 1.0
    torso = cfg.alignment_names
    ix = [decoder.names.index(n) for n in torso]
    root = proper_alignment(
        neutral_points[ix] * scale_initial, target[ids][:, ix], conf[ids][:, ix]
    )
    initial = geometry_bend_initialization(
        target[ids], conf[ids], decoder.names, neutral.cpu().numpy()
    )
    q = nn.Parameter(torch.as_tensor(initial, device=device).clamp(lo, hi))
    r = nn.Parameter(torch.as_tensor(matrix6d(root), device=device))
    si = torch.tensor(
        [runtime.param_names.index(n) for n in SCALE_NAMES], device=device
    )
    shape = nn.Parameter(torch.zeros(len(si), device=device))
    # Identity changes the skin, not the landmark-free pose body. Its values
    # therefore remain neutral for pose-only calibration.
    identity_variable = nn.Parameter(
        identity.clone(), requires_grad=(kind == "markers")
    )
    log_scale = nn.Parameter(
        base.new_tensor(np.log(scale_initial)), requires_grad=(kind == "markers")
    )
    optimizer = torch.optim.Adam(
        [
            {"params": [q, r], "lr": 0.035},
            {"params": [shape, identity_variable, log_scale], "lr": 0.012},
        ]
    )
    scale_bounds = runtime.param_limits[si]
    best = float("inf")
    saved = None
    history = []
    steps = cfg.body_calibration_steps
    for iteration in range(steps):
        optimizer.zero_grad(set_to_none=True)
        fitted_q = q
        if cfg.fixed_girdle:
            from ._ik import BODY_POSE_NAMES

            fixed = [
                BODY_POSE_NAMES.index(s + "_clavicle_" + a)
                for s in ["l", "r"]
                for a in ["ry", "rz"]
            ]
            fitted_q = q.clone()
            fitted_q[:, fixed] = 0.0
        b = base.index_copy(0, si, shape)
        scale = log_scale.exp() if kind == "markers" else base.new_tensor(1.0)
        p = decoder(fitted_q, b, identity_variable, scale)
        p = torch.einsum("nmi,nji->nmj", p, rotation6d(r))
        distance = torch.linalg.vector_norm(p - y, dim=-1)
        data = (
            F.smooth_l1_loss(
                distance,
                torch.zeros_like(distance),
                beta=cfg.robust_beta_cm,
                reduction="none",
            )
            * w
        ).sum() / w.sum().clamp_min(1.0)
        loss = (
            data
            + 0.01 * shape.square().mean()
            + 0.004 * identity_variable.square().mean()
            + 0.0005 * ((q - neutral) / ((hi - lo) / 2).clamp_min(0.1)).square().mean()
        )
        value = float(loss.detach())
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite own-stream static body objective")
        if value < best:
            best = value
            saved = (
                b.detach().clone(),
                identity_variable.detach().clone(),
                float(scale.detach()),
                fitted_q.detach().clone(),
                r.detach().clone(),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [q, r, shape, identity_variable, log_scale], 20.0
        )
        optimizer.step()
        with torch.no_grad():
            q.clamp_(lo, hi)
            shape.clamp_(scale_bounds[:, 0], scale_bounds[:, 1])
            identity_variable.clamp_(-2.5, 2.5)
            log_scale.clamp_(np.log(0.5), np.log(1.8))
        if iteration == 0 or (iteration + 1) % 50 == 0 or iteration + 1 == steps:
            history.append(
                {
                    "step": iteration + 1,
                    "objective": value,
                    "mean_marker_mm_or_pose_gauge_mm": float(
                        (distance * w).sum().detach() / w.sum() * 10
                    ),
                }
            )
    b, i, scale, q, r = saved
    with torch.no_grad():
        pred = torch.einsum(
            "nmi,nji->nmj", decoder(q, b, i, b.new_tensor(scale)), rotation6d(r)
        )
        residual = torch.linalg.vector_norm(pred - y, dim=-1)
        rmse = 10 * torch.sqrt((residual.square() * w).sum(1) / w.sum(1).clamp_min(1))
    body = {
        "base": b.cpu().numpy(),
        "identity": i.cpu().numpy(),
        "scale": scale,
        "offsets": np.zeros((len(runtime.marker_projector.labels), 3), np.float32),
        "source": kind,
        "metric_scale": kind == "markers",
    }
    report = {
        "kind": kind,
        "calibration_frames": ids.tolist(),
        "steps": steps,
        "global_scale": scale,
        "median_residual_mm_or_pose_gauge_mm": float(rmse.median()),
        "history": history,
        "height_weight_prior_used": False,
        "reference_observations_used": False,
        "absolute_scale_identified": kind == "markers",
        "pose_scale_note": None
        if kind == "markers"
        else "Pose-only calibration fits segment proportions using the supplied coordinate scale.",
    }
    return body, report
