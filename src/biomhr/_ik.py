"""Bounded, batched inverse kinematics for the MHR rig."""

from dataclasses import dataclass
import json
import time

import numpy as np
from scipy import signal
import torch
from torch import nn
import torch.nn.functional as F

from ._mhr import BODY_POSE_NAMES


@dataclass
class IKConfig:
    fixed_girdle: bool = False
    body_calibration_frames: int = 48
    body_calibration_steps: int = 300
    elbow_upper_rad: float = 2.85
    batch_frames: int = 512
    overlap_frames: int = 32
    coarse_stride: int = 3
    coarse_steps: int = 200
    refine_steps: int = 80
    learning_rate: float = 0.035
    robust_beta_cm: float = 1.5
    velocity_weight: float = 0.001
    pose_prior_weight: float = 0.0005
    maximum_gap_s: float = 0.12
    minimum_points: int = 8
    smooth_seconds: float = 1 / 3
    smooth_degree: int = 3
    smoothing: bool = True
    alignment_names: tuple = (
        "left_hip",
        "right_hip",
        "left_shoulder",
        "right_shoulder",
    )
    log_every: int = 50
    progress: bool = True


def quaternion_matrix(q):
    q = F.normalize(q, dim=-1)
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def rotation6d(v):
    a, b = v[..., :3], v[..., 3:]
    x = F.normalize(a, dim=-1, eps=1e-8)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1, eps=1e-8)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def matrix6d(r):
    return np.concatenate([r[..., :, 0], r[..., :, 1]], -1).astype("float32")


def proper_alignment(source, target, weight):
    """Weighted rigid orientation initialization."""
    out = np.repeat(np.eye(3)[None], len(target), 0)
    for i, (y, w) in enumerate(zip(target, weight)):
        ok = (w > 0) & np.isfinite(y).all(-1) & np.isfinite(source).all(-1)
        if ok.sum() < 3:
            continue
        x = source[ok]
        v = y[ok]
        ww = w[ok]
        ww = ww / ww.sum()
        xc = x - (x * ww[:, None]).sum(0)
        yc = v - (v * ww[:, None]).sum(0)
        u, _, vt = np.linalg.svd((xc * ww[:, None]).T @ yc)
        d = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
        out[i] = vt.T @ d @ u.T
    return out.astype("float32")


class SparseMarkerDecoder(nn.Module):
    """Exact MHR skinning/correctives at only the marker triangle vertices.

    The original correctives output layer has 55,317 rows. Only the rows for
    the verified 30 marker triangles can affect this task's loss. Selecting
    those rows and their LBS influences avoids constructing the entire skin;
    it retains identity, correctives, scale, skinning and normal offsets.
    This path is checked against the unmodified runtime and its q gradients.
    """

    def __init__(self, runtime, body):
        super().__init__()
        model = runtime.model
        p = runtime.marker_projector.ensure_autograd_safe()
        self.character = model.character_torch
        self.correctives = model.pose_correctives_model
        self.sparse_hidden = getattr(self.correctives.pose_dirs_predictor, "0")
        self.register_buffer(
            "base", torch.as_tensor(body["base"], device=runtime.device)
        )
        self.register_buffer("indices", runtime.pose_idx)
        self.identity_count = runtime.num_identity
        vertex_ids, inverse = torch.unique(
            p.tri_ids.reshape(-1), sorted=True, return_inverse=True
        )
        self.register_buffer("tri_local", inverse.reshape(p.tri_ids.shape))
        for name in ["bary", "normal_sign", "normal_offset_cm"]:
            self.register_buffer(name, getattr(p, name).detach().clone())
        output_rows = (
            vertex_ids[:, None] * 3 + torch.arange(3, device=runtime.device)[None]
        ).reshape(-1)
        last = getattr(self.correctives.pose_dirs_predictor, "2")
        self.register_buffer(
            "corrective_weight",
            last.weight.index_select(0, output_rows).detach().clone(),
        )
        self.register_buffer(
            "corrective_bias",
            last.bias.index_select(0, output_rows).detach().clone()
            if last.bias is not None
            else None,
        )
        with torch.no_grad():
            identity = torch.as_tensor(body["identity"], device=runtime.device)[None]
            template = self.character.blend_shape(
                identity
            ) + model.face_expressions_model(identity.new_zeros((1, runtime.num_face)))
        self.register_buffer("rest_points", template[0, vertex_ids].detach().clone())
        lbs = self.character.linear_blend_skinning
        all_vertices = lbs.vert_indices_flattened
        remap = torch.full(
            (int(lbs.num_vertices),), -1, device=runtime.device, dtype=torch.long
        )
        remap[vertex_ids] = torch.arange(len(vertex_ids), device=runtime.device)
        keep = remap[all_vertices] >= 0
        self.register_buffer(
            "skin_joints", lbs.skin_indices_flattened[keep].detach().clone()
        )
        self.register_buffer(
            "skin_vertices", remap[all_vertices[keep]].detach().clone()
        )
        self.register_buffer(
            "skin_weights", lbs.skin_weights_flattened[keep].detach().clone()
        )
        self.register_buffer("inverse_bind", lbs.inverse_bind_pose.detach().clone())
        self.register_buffer(
            "pelvis_ids",
            torch.tensor(
                [p.labels.index(n) for n in runtime.anchor_names], device=runtime.device
            ),
        )

    def forward(self, q):
        n = q.shape[0]
        full = self.base[None].expand(n, -1).index_copy(1, self.indices, q)
        joint = self.character.model_parameters_to_joint_parameters(
            torch.cat([full, q.new_zeros((n, self.identity_count))], 1)
        )
        state = self.character.joint_parameters_to_skeleton_state(joint)
        features = self.correctives._pose_features_from_joint_params(joint)
        hidden = F.relu(self.sparse_hidden(features))
        template = self.rest_points[None] + F.linear(
            hidden, self.corrective_weight, self.corrective_bias
        ).reshape(n, -1, 3)
        # Compose global and inverse-bind transforms, applying the original
        # similarity transforms before the original weighted index-add LBS.
        bind = self.inverse_bind[self.skin_joints]
        current = state[:, self.skin_joints]
        local = (
            torch.einsum(
                "mij,nmj->nmi",
                quaternion_matrix(bind[:, 3:7]),
                template[:, self.skin_vertices] * bind[None, :, 7:8],
            )
            + bind[None, :, :3]
        )
        transformed = (
            torch.einsum(
                "nmij,nmj->nmi",
                quaternion_matrix(current[..., 3:7]),
                local * current[..., 7:8],
            )
            + current[..., :3]
        )
        vertices = torch.zeros_like(template).index_add(
            1, self.skin_vertices, transformed * self.skin_weights[None, :, None]
        )
        tri = vertices[:, self.tri_local]
        surface = (tri * self.bary[None, :, :, None]).sum(2)
        normal = F.normalize(
            torch.cross(
                tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1
            ),
            dim=-1,
            eps=1e-8,
        )
        marker = (
            surface
            + normal
            * self.normal_sign[None, :, None]
            * self.normal_offset_cm[None, :, None]
        )
        return marker - marker[:, self.pelvis_ids].mean(1, keepdim=True)


def motion_limits(runtime, cfg):
    """Native control ranges, with an explicit elbow-flexion fit range.

    The packaged elbow upper limit is 2 rad (114.6 degrees), too narrow for
    deep curls/back-scratch. Keep an audited 2.85-rad upper bound, identical
    across streams. These are rig-control ranges, not clinical ROM claims.
    """
    limits = runtime.param_limits[runtime.pose_idx].detach().clone()
    for side in ["l", "r"]:
        index = BODY_POSE_NAMES.index(side + "_elbow_bend")
        limits[index, 1] = max(float(limits[index, 1]), float(cfg.elbow_upper_rad))
    return limits[:, 0], limits[:, 1]


def gap_runs(t, valid, max_gap_s):
    ids = np.flatnonzero(valid)
    if not len(ids):
        return []
    cuts = np.flatnonzero((np.diff(ids) > 1) | (np.diff(t[ids]) > max_gap_s)) + 1
    return [x for x in np.split(ids, cuts) if len(x)]


def smooth_coordinates(q, t, valid, cfg):
    out = q.copy()
    edges = np.zeros(len(q), bool)
    short = np.zeros(len(q), bool)
    if not cfg.smoothing:
        return out, edges, short
    for ids in gap_runs(t, valid, cfg.maximum_gap_s):
        if len(ids) < cfg.smooth_degree + 2:
            short[ids] = True
            continue
        dt = np.median(np.diff(t[ids]))
        window = int(round(cfg.smooth_seconds / dt))
        window = max(cfg.smooth_degree + 2, window)
        if window % 2 == 0:
            window += 1
        window = min(window, len(ids) if len(ids) % 2 else len(ids) - 1)
        if window <= cfg.smooth_degree:
            short[ids] = True
            continue
        qq = np.unwrap(q[ids], axis=0)
        if np.max(np.abs(np.diff(t[ids]) - dt)) < 0.01 * dt:
            out[ids] = signal.savgol_filter(
                qq, window, cfg.smooth_degree, axis=0, mode="interp"
            )
        else:
            half = window // 2
            for k, index in enumerate(ids):
                lo = max(0, min(k - half, len(ids) - window))
                local = ids[lo : lo + window]
                z = t[local] - t[index]
                v = np.vander(z, cfg.smooth_degree + 1, increasing=True)
                out[index] = np.linalg.lstsq(
                    v, np.unwrap(q[local], axis=0), rcond=None
                )[0][0]
        edges[ids[: window // 2]] = True
        edges[ids[-window // 2 :]] = True
    return out, edges, short


def pack_tasks(tasks, capacity):
    """Pack independent optimization blocks; never pad or bridge gaps."""
    packs = []
    current = []
    size = 0
    for task in tasks:
        count = len(task["ids"])
        if current and size + count > capacity:
            packs.append(current)
            current = []
            size = 0
        current.append(task)
        size += count
    if current:
        packs.append(current)
    return packs


def fitting_plan(t, valid, cfg):
    runs = [ids for ids in gap_runs(t, valid, cfg.maximum_gap_s) if len(ids) >= 2]
    coarse = []
    refine = []
    run_coarse = []
    for ids in runs:
        selected = np.unique(
            np.r_[np.arange(0, len(ids), cfg.coarse_stride), len(ids) - 1]
        )
        chosen = ids[selected]
        run_coarse.append(chosen)
        for start in range(0, len(chosen), cfg.batch_frames):
            coarse.append(dict(ids=chosen[start : start + cfg.batch_frames]))
        for start in range(0, len(ids), cfg.batch_frames):
            end = min(start + cfg.batch_frames, len(ids))
            lo = max(0, start - cfg.overlap_frames)
            hi = min(len(ids), end + cfg.overlap_frames)
            refine.append(
                dict(
                    ids=ids[lo:hi],
                    dest=ids[start:end],
                    keep=slice(start - lo, end - lo),
                )
            )
    cp = pack_tasks(coarse, cfg.batch_frames)
    rp = pack_tasks(refine, cfg.batch_frames)
    performance = dict(
        continuous_runs=len(runs),
        valid_frames=sum(len(ids) for ids in runs),
        coarse_independent_blocks=len(coarse),
        refine_independent_blocks=len(refine),
        serial_optimizer_calls=len(coarse) + len(refine),
        packed_optimizer_calls=len(cp) + len(rp),
        serial_optimizer_steps=len(coarse) * cfg.coarse_steps
        + len(refine) * cfg.refine_steps,
        packed_optimizer_steps=len(cp) * cfg.coarse_steps + len(rp) * cfg.refine_steps,
        coarse_batch_frames=[sum(len(v["ids"]) for v in pack) for pack in cp],
        refine_batch_frames=[sum(len(v["ids"]) for v in pack) for pack in rp],
    )
    return runs, run_coarse, cp, rp, performance


def solve_block(
    subject, decoder, target, weight, t, initial_q, initial_r, steps, groups=None
):
    """Optimize independent blocks in one GPU batch with separate objectives.

    Each group retains its own loss normalization, temporal edges, gradient
    clipping and best iterate. Packing changes execution scheduling, not the
    observations, regularization, per-block steps or missing-frame support.
    """
    cfg = subject.cfg
    device = subject.device
    y = torch.as_tensor(np.nan_to_num(target), device=device, dtype=torch.float32)
    w = torch.as_tensor(weight, device=device, dtype=torch.float32)
    groups = np.zeros(len(t), int) if groups is None else np.asarray(groups, int)
    _, groups = np.unique(groups, return_inverse=True)
    ng = int(groups.max()) + 1
    group = torch.as_tensor(groups, device=device, dtype=torch.long)
    edge = torch.as_tensor(np.diff(groups) == 0, device=device, dtype=torch.float32)
    dt = torch.as_tensor(np.diff(t), device=device, dtype=torch.float32)
    dt = torch.where(edge.bool(), dt.clamp_min(1e-4), torch.ones_like(dt))

    def reduce(value):
        return value.new_zeros(ng).index_add(0, group, value)

    point_weight = reduce(w.sum(-1)).clamp_min(1.0)
    frame_count = torch.as_tensor(
        np.bincount(groups, minlength=ng), device=device, dtype=torch.float32
    )
    edge_count = edge.new_zeros(ng).index_add(0, group[1:], edge).clamp_min(1.0)
    half = (subject.hi - subject.lo) / 2
    init = torch.as_tensor(initial_q, device=device, dtype=torch.float32)
    # Projected coordinates preserve a usable gradient at a range endpoint.
    raw = nn.Parameter(init.detach().clone())
    r = nn.Parameter(
        torch.as_tensor(initial_r, device=device, dtype=torch.float32).clone()
    )
    optimizer = torch.optim.Adam([raw, r], lr=cfg.learning_rate)
    best = torch.full((ng,), float("inf"), device=device)
    best_q = init.detach().clone()
    best_r = r.detach().clone()
    history = []
    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        q = raw
        if cfg.fixed_girdle:
            fixed = [
                BODY_POSE_NAMES.index(s + "_clavicle_" + a)
                for s in ["l", "r"]
                for a in ["ry", "rz"]
            ]
            q = raw.clone()
            q[:, fixed] = 0.0
        p = decoder(q)
        p = torch.einsum("nmi,nji->nmj", p, rotation6d(r))
        distance = torch.linalg.vector_norm(p - y, dim=-1)
        point_loss = (
            F.smooth_l1_loss(
                distance,
                torch.zeros_like(distance),
                beta=cfg.robust_beta_cm,
                reduction="none",
            )
            * w
        ).sum(-1)
        losses = reduce(point_loss) / point_weight
        if len(q) > 1:
            velocity = (q[1:] - q[:-1]) / dt[:, None]
            velocity_loss = (
                edge.new_zeros(ng).index_add(
                    0, group[1:], velocity.square().mean(-1) * edge
                )
                / edge_count
            )
            losses = losses + cfg.velocity_weight * velocity_loss
        losses = (
            losses
            + cfg.pose_prior_weight
            * reduce(((q - subject.neutral) / half.clamp_min(0.1)).square().mean(-1))
            / frame_count
        )
        # Host checks occur at diagnostics intervals. Keep best-iterate
        # decisions on device instead of synchronizing twice every step.
        if step == 0 or (step + 1) % cfg.log_every == 0 or step + 1 == steps:
            values = losses.detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite native MHR IK objective")
            history.append(
                dict(
                    step=step + 1,
                    objective=float(values.mean()),
                    group_objectives=values.tolist(),
                    independent_blocks=ng,
                )
            )
        with torch.no_grad():
            improved = losses.detach() < best
            best.copy_(torch.minimum(best, losses.detach()))
            mask = improved[group, None]
            best_q.copy_(torch.where(mask, q.detach(), best_q))
            best_r.copy_(torch.where(mask, r.detach(), best_r))
        losses.sum().backward()
        # Limit gradient norm independently for each motion block.
        with torch.no_grad():
            norms = reduce(raw.grad.square().sum(-1) + r.grad.square().sum(-1)).sqrt()
            factor = (10.0 / (norms + 1e-6)).clamp_max(1.0)[group, None]
            raw.grad.mul_(factor)
            r.grad.mul_(factor)
        optimizer.step()
        with torch.no_grad():
            raw.clamp_(subject.lo, subject.hi)
    if int(steps) < 1:
        raise ValueError("IK steps must be positive")
    q, r = best_q, best_r
    with torch.no_grad():
        p = torch.einsum("nmi,nji->nmj", decoder(q), rotation6d(r))
        error = torch.linalg.vector_norm(p - y, dim=-1)
        rmse = 10 * torch.sqrt((error.square() * w).sum(1) / w.sum(1).clamp_min(1))
    return q.cpu().numpy(), r.cpu().numpy(), rmse.cpu().numpy(), history


def fit_stream(subject, t, target_cm, confidence, kind):
    """Offline coarse initialization followed by native-frame refinement.

    Coarse q interpolation only initializes optimization. Every reported frame
    is fitted at its original timestamp; no lag or DTW is optimized.
    """
    cfg = subject.cfg
    t = np.asarray(t, float)
    y = np.asarray(target_cm, np.float32)
    c = np.asarray(confidence, np.float32)
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Strictly increasing native timestamps required")
    if y.shape[:2] != c.shape or len(y) != len(t):
        raise ValueError("Observation shape mismatch")
    valid_points = np.isfinite(y).all(-1) & np.isfinite(c) & (c > 0)
    c = np.where(valid_points, c, 0.0)
    valid = valid_points.sum(1) >= cfg.minimum_points
    if not valid.any():
        raise ValueError("No adequately observed IK frames")
    decoder = subject.marker_decoder if kind == "markers" else subject.pose_decoder
    neutral = subject.neutral_marker if kind == "markers" else subject.neutral_pose
    names = subject.marker_names if kind == "markers" else subject.pose_point_names
    torso = cfg.alignment_names
    ti = [names.index(n) for n in torso]
    qout = np.full((len(t), len(BODY_POSE_NAMES)), np.nan, np.float32)
    rout = np.full((len(t), 6), np.nan, np.float32)
    residual = np.full(len(t), np.nan, np.float32)
    logs = []
    started = time.perf_counter()
    runs, run_coarse, coarse_packs, refine_packs, performance = fitting_plan(
        t, valid, cfg
    )
    if not runs:
        raise ValueError(
            "No continuous run has at least two adequately observed frames"
        )
    if cfg.progress:
        print(
            f"    {kind}: {performance['valid_frames']} observed frames in {performance['continuous_runs']} segments; "
            f"{performance['packed_optimizer_calls']} optimizer batches",
            flush=True,
        )
    from ._shape_fit import geometry_bend_initialization

    init_q = geometry_bend_initialization(y, c, names, subject.neutral.cpu().numpy())
    init_q = np.clip(init_q, subject.lo.cpu().numpy(), subject.hi.cpu().numpy())
    init_r = np.full((len(t), 6), np.nan, np.float32)
    for ids in runs:
        init_r[ids] = matrix6d(
            proper_alignment(neutral[ti], y[ids][:, ti], c[ids][:, ti])
        )

    def execute(packs, steps, phase):
        for number, pack in enumerate(packs, 1):
            tick = time.perf_counter()
            ix = np.concatenate([task["ids"] for task in pack])
            labels = np.concatenate(
                [np.full(len(task["ids"]), k, int) for k, task in enumerate(pack)]
            )
            qq, rr, ee, history = solve_block(
                subject,
                decoder,
                y[ix],
                c[ix],
                t[ix],
                init_q[ix],
                init_r[ix],
                steps,
                labels,
            )
            offset = 0
            for task in pack:
                count = len(task["ids"])
                part = slice(offset, offset + count)
                if phase == "coarse":
                    init_q[task["ids"]] = qq[part]
                    init_r[task["ids"]] = rr[part]
                else:
                    keep = task["keep"]
                    dest = task["dest"]
                    qout[dest] = qq[part][keep]
                    rout[dest] = rr[part][keep]
                    residual[dest] = ee[part][keep]
                offset += count
            for event in history:
                logs.append(
                    dict(**event, phase=phase, packed_batch=number, frames=len(ix))
                )
            if cfg.progress:
                print(
                    f"      {phase} {number}/{len(packs)}: {len(ix)} frames / {len(pack)} independent blocks / {steps} steps / {time.perf_counter() - tick:.1f}s",
                    flush=True,
                )

    execute(coarse_packs, cfg.coarse_steps, "coarse")
    for ids, chosen in zip(runs, run_coarse):
        for j in range(init_q.shape[1]):
            init_q[ids, j] = np.interp(t[ids], t[chosen], init_q[chosen, j])
        for j in range(6):
            init_r[ids, j] = np.interp(t[ids], t[chosen], init_r[chosen, j])
    execute(refine_packs, cfg.refine_steps, "refine")
    valid &= np.isfinite(qout).all(-1)
    filtered, edges, short = smooth_coordinates(qout, t, valid, cfg)
    # SG may slightly exceed native dynamic limits; keep raw and filtered
    # angles and record this. Geometry uses an explicitly bounded version.
    lo = subject.lo.cpu().numpy()
    hi = subject.hi.cpu().numpy()
    exceeds = np.any((filtered < lo - 1e-6) | (filtered > hi + 1e-6), axis=1) & valid
    filtered = np.clip(filtered, lo, hi)
    result = dict(
        time_s=t,
        q_raw_rad=qout,
        q_filtered_rad=filtered,
        root_rotation6d=rout,
        fit_residual_mm=residual,
        valid=valid,
        filter_edge=edges,
        filter_short_run=short,
        filter_clipped=exceeds,
        seconds=np.array(time.perf_counter() - started),
        body_hash=np.array(subject.body_hash),
        kind=np.array(kind),
        history_json=np.array(json.dumps(logs)),
        performance_json=np.array(json.dumps(performance)),
    )
    return result
