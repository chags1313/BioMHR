"""Inverse dynamics with explicit external loads and static muscle recruitment."""

from time import perf_counter

import numpy as np
from scipy import signal, sparse
from scipy.interpolate import CubicSpline

from .msk import AppliedWrench, AttachedMass, MSKDynamics, MSKFit, _fk, _mujoco


def _solution(solver, name):
    result = solver.solve(raise_error=False)
    if result.info.status_val not in (1, 2) or not np.isfinite(result.x).all():
        raise RuntimeError(f"{name} optimization: {result.info.status}")
    return result.x


class _Ground:
    def __init__(self, osqp, n, friction):
        self.n = n
        size = n * 3
        row, col = np.triu_indices(size)
        order = np.argsort(col * size + row)
        self.row, self.col = row[order], col[order]
        self.prior = 1 / 110**2
        self.regularizer = np.eye(size) * self.prior
        f = friction / np.sqrt(2.0)
        cone = np.array([[1, 0, -f], [-1, 0, -f], [0, 1, -f], [0, -1, -f], [0, 0, 1.0]])
        limits = sparse.kron(sparse.eye(n), cone, format="csc")
        hessian = sparse.csc_matrix(
            (self.regularizer[self.row, self.col], (self.row, self.col)),
            shape=(size, size),
        )
        lower = np.tile([-np.inf, -np.inf, -np.inf, -np.inf, 0.0], n)
        self.upper = np.tile([0.0, 0.0, 0.0, 0.0, np.inf], n)
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=hessian,
            q=np.zeros(size),
            A=limits,
            l=lower,
            u=self.upper,
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-5,
            max_iter=5000,
        )

    def solve(self, jacobian, demand, active):
        if not active.any():
            return np.zeros((self.n, 3))
        scale = np.array([5, 5, 5, 2, 2, 2])
        A, b = jacobian / scale[:, None], demand / scale
        prior = np.zeros(3 * self.n)
        prior[2::3] = active * max(demand[2], 0.0) / active.sum()
        P = A.T @ A + self.regularizer
        self.upper[4::5] = np.where(active, np.inf, 0.0)
        self.solver.update(
            Px=P[self.row, self.col], q=-(A.T @ b + self.prior * prior), u=self.upper
        )
        f = _solution(self.solver, "ground reaction").reshape(-1, 3)
        f[~active] = 0.0
        return f


class _Recruitment:
    def __init__(self, osqp, joints, allowed):
        count = len(allowed)
        size = joints + count
        self.lower = np.r_[np.zeros(count), np.full(joints, -np.inf)]
        self.upper = np.r_[allowed.astype(float), np.full(joints, np.inf)]
        self.count = count
        equality = sparse.hstack(
            (np.ones((joints, count)), sparse.eye(joints)), format="csc"
        )
        A = sparse.vstack((equality, sparse.eye(size)), format="csc")
        cols = np.repeat(np.arange(size), np.diff(A.indptr))
        self.selected = (A.indices < joints) & (cols < count)
        self.rows, self.cols = A.indices[self.selected], cols[self.selected]
        self.values = A.data.copy()
        A.data[self.selected] = 0.0
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.eye(size, format="csc"),
            q=np.zeros(size),
            A=A,
            l=np.r_[np.zeros(joints), self.lower],
            u=np.r_[np.zeros(joints), self.upper],
            verbose=False,
            eps_abs=5e-5,
            eps_rel=5e-5,
            max_iter=6000,
        )

    def solve(self, operator, demand):
        self.values[self.selected] = operator[self.rows, self.cols]
        self.solver.update(
            Ax=self.values, l=np.r_[demand, self.lower], u=np.r_[demand, self.upper]
        )
        return np.clip(
            _solution(self.solver, "muscle recruitment")[: self.count],
            0,
            self.upper[: self.count],
        )


def _motion(mj, fit, cutoff, max_gap_s):
    model = fit._calibration.model
    coordinates = fit._calibration.coordinates
    time = fit.time_s
    qpos = fit.qpos
    velocity = np.full((len(time), model.nv), np.nan)
    acceleration = np.full_like(velocity, np.nan)
    if max_gap_s is None:
        max_gap_s = 3 * np.median(np.diff(time)) if len(time) > 1 else np.inf
    rows = np.flatnonzero(fit.valid)
    cuts = np.flatnonzero((np.diff(rows) > 1) | (np.diff(time[rows]) > max_gap_s)) + 1
    for run in np.split(rows, cuts):
        if len(run) < 3:
            continue
        i, j = run[0], run[-1] + 1
        for k in range(i, j):
            a, b = max(k - 1, i), min(k + 1, j - 1)
            mj.mj_differentiatePos(
                model, velocity[k], time[b] - time[a], qpos[a], qpos[b]
            )
        local = time[i:j]
        rate = 1 / np.median(np.diff(local))
        if cutoff is not None and j - i >= 10:
            if cutoff >= rate / 2:
                raise ValueError("Use a cutoff_hz below Nyquist, or None.")
            sos = signal.butter(2, cutoff, fs=rate, output="sos")
            uniform = np.linspace(local[0], local[-1], len(local))
            v = CubicSpline(local, velocity[i:j], axis=0)(uniform)
            velocity[i:j] = CubicSpline(
                uniform, signal.sosfiltfilt(sos, v, axis=0), axis=0
            )(local)
        for frame in range(i, j):
            prescribed = velocity[frame, coordinates.locked].copy()
            velocity[frame] = (
                coordinates.project(qpos[frame]) @ velocity[frame, coordinates.fit_dofs]
            )
            velocity[frame, coordinates.locked] = prescribed
        acceleration[i:j] = np.gradient(velocity[i:j], local, axis=0, edge_order=2)
    return velocity, acceleration


def _body(mj, calibration, name):
    native = calibration.body_map.get(name, name)
    idx = mj.mj_name2id(calibration.model, mj.mjtObj.mjOBJ_BODY, native)
    if idx < 1:
        raise ValueError(f"Unknown model body: {name}")
    return idx


def _vectors(value, frames, transform):
    x = np.asarray(value, float)
    if x.shape not in ((3,), (frames, 3)) or not np.isfinite(x).all():
        raise ValueError("External loads need a finite XYZ or frame × XYZ array.")
    return np.broadcast_to(x, (frames, 3)) @ transform.T


def _foot_points(mj, calibration, data):
    model = calibration.model
    q = model.qpos0.copy()
    calibration.coordinates.apply(q)
    _fk(mj, model, data, q)
    ids, points = [], []
    for side in "rl":
        heel, toe = [_body(mj, calibration, f"{p}_{side}") for p in ("calcn", "toes")]
        p, q = data.xpos[[heel, toe]].copy()
        direction = (q - p) * [1, 1, 0]
        direction /= np.linalg.norm(direction)
        width = 0.032 * np.cross([0, 0, 1], direction)
        for body, point in (
            (heel, p - 0.025 * direction),
            (toe, q + 0.035 * direction),
        ):
            point[2] = min(p[2], q[2]) - 0.063
            for sign in (-1, 1):
                ids.append(body)
                points.append(
                    data.xmat[body].reshape(3, 3).T
                    @ (point + sign * width - data.xpos[body])
                )
    return np.asarray(ids), np.asarray(points)


def _plantar_floor(fit, frames, support, transform):
    """Estimate a level floor from the fitted skin of the supported feet."""
    skin = fit._skin
    if skin is None or skin.shape is None or not skin.skin_m.size:
        return None
    shape = skin.shape
    names = list(shape.rig_names)
    ankle_names = ("r_talocrural", "l_talocrural")
    if not set(ankle_names) <= set(names):
        return None
    frames = frames[skin.valid[frames] & support[frames].any(axis=1)]
    if not len(frames):
        return None
    frames = frames[np.linspace(0, len(frames) - 1, min(256, len(frames)), dtype=int)]

    neutral = shape.vertices_m
    ankle = shape.state_cm[[names.index(name) for name in ankle_names], :3]
    ankle = ankle * (float(shape.body["scale"]) / 100.0)
    across = (ankle[1] - ankle[0]) * [1, 0, 1]
    side = (neutral - ankle.mean(axis=0)) @ across >= 0
    bottom = np.min(neutral[:, 1])
    heights = np.full((len(frames), 2), np.inf)
    for foot in range(2):
        limit = bottom + 0.72 * (ankle[foot, 1] - bottom)
        vertices = np.flatnonzero((side == foot) & (neutral[:, 1] < limit))
        rows = np.flatnonzero(support[frames, foot])
        if len(vertices) < 3 or not len(rows):
            continue
        z = skin.skin_m[frames[rows, None], vertices] @ transform[2]
        # Use the third-lowest point so isolated mesh noise has little influence.
        z = np.where(np.isfinite(z), z, np.inf)
        heights[rows, foot] = np.partition(z, 2, axis=1)[:, 2]
    lower_sole = heights.min(axis=1)
    finite = lower_sole[np.isfinite(lower_sole)]
    return float(np.median(finite)) if len(finite) else None


def _moment(model, data):
    raw = np.asarray(data.actuator_moment)
    if raw.shape == (model.nu, model.nv):
        return raw
    count = data.moment_rownnz
    rows = np.repeat(np.arange(model.nu), count)
    addr = (
        data.moment_rowadr[rows]
        + np.arange(len(rows))
        - np.repeat(np.cumsum(count) - count, count)
    )
    dense = np.zeros((model.nu, model.nv))
    dense[rows, data.moment_colind[addr]] = raw[addr]
    return dense


def solve(
    fit,
    *,
    payloads=(),
    wrenches=(),
    ground=None,
    contact_mask=None,
    floor_height_m=None,
    cutoff_hz=6.0,
    friction=0.55,
    reserve_scale=2.0,
    return_moment_arms=False,
    mass_kg=None,
    recruitment=True,
    max_gap_s=None,
):
    """Estimate dynamics from measured wrenches or explicit planar foot support."""
    import osqp

    start = perf_counter()
    if not isinstance(fit, MSKFit):
        raise TypeError("Use fit_msk first.")
    if fit._calibration is None:
        raise ValueError(
            "Call fit_msk with the original rig to recover the live dynamics model."
        )
    if ground not in (None, "standing") or (
        ground is None and contact_mask is not None
    ):
        raise ValueError('Use ground="standing" to estimate planar ground reactions.')
    choices = [
        friction,
        reserve_scale,
        *[x for x in (cutoff_hz, max_gap_s) if x is not None],
    ]
    if not all(np.isfinite(x) and x > 0 for x in choices) or (
        floor_height_m is not None and not np.isfinite(floor_height_m)
    ):
        raise ValueError(
            "Friction, reserve scale and cutoff must be positive and floor height must be finite."
        )
    mj = _mujoco()
    calibration = fit._calibration
    model, coordinates = calibration.model, calibration.coordinates
    if mass_kg is not None:
        if not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("mass_kg must be positive and finite.")
        from copy import copy

        model = copy(model)
        mj.mj_setTotalmass(model, mass_kg)
    data = mj.MjData(model)
    n = len(fit.time_s)
    velocity, acceleration = _motion(mj, fit, cutoff_hz, max_gap_s)
    valid = np.isfinite(velocity).all(axis=1)
    frames = np.flatnonzero(valid)
    if not len(frames):
        raise ValueError(
            "At least three consecutive valid frames are needed for dynamics."
        )
    transform = np.array(fit.quality["input_to_z_up"])
    masses = []
    for payload in payloads:
        if not isinstance(payload, AttachedMass):
            raise TypeError("Use AttachedMass for payloads.")
        local = np.asarray(payload.center_m, float)
        if (
            local.shape != (3,)
            or not np.isfinite(local).all()
            or not np.isfinite(payload.mass_kg)
            or payload.mass_kg <= 0
        ):
            raise ValueError(
                "Specify a positive payload mass and finite local XYZ COM."
            )
        local = calibration.frame_offsets.get(payload.body, np.eye(3)) @ local
        masses.append((_body(mj, calibration, payload.body), local, payload.mass_kg))
    external = []
    for load in wrenches:
        if not isinstance(load, AppliedWrench):
            raise TypeError("Use AppliedWrench for external loads.")
        if load.ground_label is not None and not (
            isinstance(load.ground_label, str) and load.ground_label
        ):
            raise ValueError("Ground labels must be nonempty strings.")
        vectors = [
            _vectors(v, n, transform)
            for v in (load.force_n, load.point_m, load.torque_nm)
        ]
        external.append(
            (_body(mj, calibration, load.body), *vectors, load.ground_label)
        )
    labels = list(dict.fromkeys(lab for *_, lab in external if lab is not None))
    if ground and labels:
        raise ValueError("Use either measured or estimated ground reactions.")
    floor_source = "provided" if floor_height_m is not None else None
    if ground:
        labels = ["right", "left"]
        foot_ids, foot_local = _foot_points(mj, calibration, data)
        contact = _Ground(osqp, len(foot_ids), friction)
        support = (
            np.ones((n, 2), bool)
            if contact_mask is None
            else np.asarray(contact_mask, bool)
        )
        if support.shape != (n, 2):
            raise ValueError("contact_mask is frame × [right, left].")
        if floor_height_m is None:
            floor_height_m = _plantar_floor(fit, frames, support, transform)
            if floor_height_m is not None:
                floor_source = "skin_soles"
        if floor_height_m is None:
            _fk(mj, model, data, fit.qpos[frames[0]])
            targets = data.xpos[foot_ids, 2] + np.einsum(
                "ij,ij->i", data.xmat[foot_ids, 6:9], foot_local
            )
            floor_height_m = float(targets.min())
            floor_source = "model_contact_points"
        support = np.repeat(support, 4, axis=1)
    muscle = np.flatnonzero(
        (model.actuator_gaintype == int(mj.mjtGain.mjGAIN_MUSCLE))
        & (model.actuator_biastype == int(mj.mjtBias.mjBIAS_MUSCLE))
        & (model.actuator_trntype == int(mj.mjtTrn.mjTRN_TENDON))
    )
    names = np.array([model.actuator(int(j)).name for j in muscle], str)
    allowed = np.ones(len(muscle), bool)
    if not recruitment:
        allowed[:] = False
    elif len(coordinates.locked) and len(muscle):
        for i in frames[:: max(1, len(frames) // 20)]:
            data.qpos[:] = fit.qpos[i]
            mj.mj_fwdPosition(model, data)
            allowed &= ~np.any(
                np.abs(_moment(model, data)[muscle][:, coordinates.locked]) > 1e-7,
                axis=1,
            )
    if recruitment and len(muscle) and len(coordinates.dofs):
        recruit = _Recruitment(osqp, len(coordinates.dofs), allowed)
    loads = np.full((n, len(coordinates.dofs)), np.nan)
    reserve = np.full_like(loads, np.nan)
    passive = np.full_like(loads, np.nan)
    activation = np.full((n, len(muscle)), np.nan)
    tension, length = np.full_like(activation, np.nan), np.full_like(activation, np.nan)
    moment_arms = np.full(
        (n, len(muscle), len(coordinates.dofs)) if return_moment_arms else (0, 0, 0),
        np.nan,
        dtype=np.float32,
    )
    grf = np.full((n, len(labels), 3), np.nan)
    cop = np.full_like(grf, np.nan)
    payload_force = np.full((n, len(masses), 3), np.nan)
    payload_com = np.full_like(payload_force, np.nan)
    root = np.full((n, 6), np.nan)
    tau = np.empty(model.nv)
    jac, jac_dot = np.zeros((2, 3, model.nv))
    for i in frames:
        data.qpos[:] = fit.qpos[i]
        data.qvel[:] = velocity[i]
        data.qacc[:] = acceleration[i]
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        mj.mj_rne(model, data, 1, tau)
        demand = tau.copy()
        for k, (body, point, mass) in enumerate(masses):
            com = data.xpos[body] + data.xmat[body].reshape(3, 3) @ point
            mj.mj_jac(model, data, jac, None, com, body)
            mj.mj_jacDot(model, data, jac_dot, None, com, body)
            force = mass * (
                model.opt.gravity - jac @ acceleration[i] - jac_dot @ velocity[i]
            )
            demand -= jac.T @ force
            payload_force[i, k], payload_com[i, k] = force, com
        grf[i] = 0.0
        weighted_cop = np.zeros((len(labels), 3))
        for body, force, point, torque, label in external:
            applied = np.zeros(model.nv)
            mj.mj_applyFT(model, data, force[i], torque[i], point[i], body, applied)
            demand -= applied
            if label is not None:
                k = labels.index(label)
                grf[i, k] += force[i]
                weighted_cop[k] += force[i, 2] * point[i]
        if ground:
            location = data.xpos[foot_ids] + np.einsum(
                "bij,bj->bi", data.xmat[foot_ids].reshape(-1, 3, 3), foot_local
            )
            location[:, 2] = floor_height_m
            A = np.empty((model.nv, 3 * len(foot_ids)))
            for k, (body, point) in enumerate(zip(foot_ids, location)):
                mj.mj_jac(model, data, jac, None, point, int(body))
                A[:, k * 3 : k * 3 + 3] = jac.T
            force = contact.solve(A[:6], demand[:6], support[i])
            demand -= A @ force.ravel()
            groups = force.reshape(2, 4, 3)
            grf[i] = groups.sum(axis=1)
            weighted_cop = np.einsum(
                "bi,bij->bj", groups[:, :, 2], location.reshape(2, 4, 3)
            )
        supported = grf[i, :, 2] > 1e-4
        cop[i, supported] = weighted_cop[supported] / grf[i, supported, 2, None]
        root[i] = demand[:6]
        projection = coordinates.project(fit.qpos[i])[:, 6:]
        loads[i] = projection.T @ demand
        passive[i] = projection.T @ data.qfrc_passive
        active_demand = loads[i] - passive[i]
        reserve[i] = active_demand
        if recruitment and len(muscle) and len(coordinates.dofs):
            arm = _moment(model, data)[muscle] @ projection
            if return_moment_arms:
                moment_arms[i, allowed] = -arm[allowed]
            gain = np.array(
                [
                    mj.mju_muscleGain(
                        data.actuator_length[k],
                        data.actuator_velocity[k],
                        model.actuator_lengthrange[k],
                        model.actuator_acc0[k],
                        model.actuator_gainprm[k, :9],
                    )
                    for k in muscle
                ]
            )
            bias = np.array(
                [
                    mj.mju_muscleBias(
                        data.actuator_length[k],
                        model.actuator_lengthrange[k],
                        model.actuator_acc0[k],
                        model.actuator_biasprm[k, :9],
                    )
                    for k in muscle
                ]
            )
            gain[~allowed], bias[~allowed] = 0.0, 0.0
            operator = arm.T * gain
            required = active_demand - arm.T @ bias
            a = recruit.solve(operator / reserve_scale, required / reserve_scale)
            activation[i, allowed] = a[allowed]
            tension[i, allowed] = np.maximum(0.0, -(bias + gain * a)[allowed])
            length[i, allowed] = data.actuator_length[muscle[allowed]]
            reserve[i] = required - operator @ a
    quality = {
        "elapsed_seconds": perf_counter() - start,
        "participant_mass_kg": mj.mj_getTotalmass(model),
        "model": calibration.source,
        "ground": "estimated planar support"
        if ground
        else ("measured" if labels else "none"),
        "floor_height_m": floor_height_m,
        "floor_height_source": floor_source,
        "velocity_cutoff_hz": cutoff_hz,
        "wrist_frames_outside_template_range": fit.quality.get(
            "wrist_frames_outside_template_range", {}
        ),
        "unestimated_actuators": names[~allowed].tolist(),
        "recruitment": "static optimization with generic strength and rigid tendons"
        if recruitment
        else "disabled",
        "payloads": [
            {"body": model.body(k).name, "mass_kg": mass} for k, _, mass in masses
        ],
        "root_residual_frame": "MuJoCo Z-up force and root-local generalized moment",
        "world_output_frame": "input rig world axes",
    }
    return MSKDynamics(
        fit.time_s,
        valid,
        coordinates.labels,
        coordinates.units,
        loads,
        passive,
        reserve,
        loads * velocity[:, coordinates.dofs],
        names,
        activation,
        tension,
        length,
        moment_arms,
        np.asarray(labels, str),
        grf @ transform,
        cop @ transform,
        payload_force @ transform,
        payload_com @ transform,
        root,
        velocity,
        acceleration,
        quality,
    )
