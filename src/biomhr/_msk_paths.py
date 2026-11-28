"""Containment checks for the actual spatial tendon paths."""

from time import perf_counter

import numpy as np

from ._native.geometry import ExactSkinBVH, THREADS, library


def _certified_intervals(tree, segments):
    """Conservatively keep intervals whose midpoint clearance covers the whole chord."""
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    index = np.flatnonzero(lengths >= 1e-8)
    start, end = np.zeros(len(index)), np.ones(len(index))
    kept = []
    while len(index):
        mid = (start + end) / 2
        radius = (end - start) * lengths[index] / 2
        point = segments[index, 0] + mid[:, None] * delta[index]
        _, clearance, _, inside = tree.query(point)
        safe = clearance > radius + 1e-7
        take = safe & inside
        kept.append(np.column_stack([index[take], start[take], end[take]]))
        subdivide = ~safe & (radius > 0.0001)
        index = np.tile(index[subdivide], 2)
        start, end = (
            np.r_[start[subdivide], mid[subdivide]],
            np.r_[mid[subdivide], end[subdivide]],
        )
    if not kept:
        return np.empty(0, int), np.empty((0, 2))
    intervals = np.concatenate(kept)
    intervals = intervals[np.lexsort((intervals[:, 1], intervals[:, 0]))]
    if not len(intervals):
        return np.empty(0, int), np.empty((0, 2))
    separate = (intervals[1:, 0] != intervals[:-1, 0]) | (
        intervals[1:, 1] != intervals[:-1, 2]
    )
    starts = np.r_[True, separate]
    ends = np.r_[separate, True]
    return intervals[starts, 0].astype(int), np.column_stack(
        [intervals[starts, 1], intervals[ends, 2]]
    )


class SkinClipper:
    """Reuse the verified surface topology while replaying deformed vertices."""

    def __init__(self, faces, vertices_count):
        self.faces = np.ascontiguousarray(faces, dtype=np.int64)
        if (
            self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or not self.faces.size
            or self.faces.min() < 0
            or self.faces.max() >= vertices_count
        ):
            raise ValueError("Muscle containment needs valid triangular skin faces.")
        directed = np.concatenate(
            [self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]
        )
        edges, counts = np.unique(directed, axis=0, return_counts=True)
        if (
            np.any(counts != 1)
            or np.any(edges[:, 0] == edges[:, 1])
            or not np.array_equal(edges, np.unique(edges[:, ::-1], axis=0))
        ):
            raise ValueError(
                "Muscle containment needs a closed, consistently wound skin mesh."
            )
        self.vertices_count = vertices_count
        self.lib = library()
        self.method = (
            "finite triangle intersections"
            if self.lib
            else "conservative distance bounds"
        )

    def clip(self, vertices, segments):
        vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        segments = np.ascontiguousarray(segments, dtype=np.float64)
        if (
            vertices.shape != (self.vertices_count, 3)
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("Nonfinite or incompatible skin vertices.")
        if (
            segments.ndim != 3
            or segments.shape[1:] != (2, 3)
            or not np.isfinite(segments).all()
        ):
            raise ValueError("Muscle paths need finite segment endpoints.")
        if not len(segments):
            return np.empty(0, int), np.empty((0, 2))
        if self.lib is None:
            return _certified_intervals(ExactSkinBVH(vertices, self.faces), segments)
        handle = self.lib.mhr_build(
            vertices.ctypes.data, len(vertices), self.faces.ctypes.data, len(self.faces)
        )
        if not handle:
            raise MemoryError("Could not allocate skin containment index.")
        try:
            counts = np.empty(len(segments), np.int32)
            capacity = 4
            while True:
                spans = np.empty((len(segments), capacity, 2))
                self.lib.msk_skin_clip(
                    handle,
                    segments.ctypes.data,
                    len(segments),
                    capacity,
                    spans.ctypes.data,
                    counts.ctypes.data,
                    THREADS,
                )
                if counts.max() <= capacity:
                    break
                capacity = int(counts.max())
            return np.repeat(np.arange(len(segments)), counts), spans[
                np.arange(capacity) < counts[:, None]
            ]
        finally:
            self.lib.mhr_free(handle)


def muscle_tendons(mj, model):
    """Use the same muscle actuators as the numerical recruitment solver."""
    actuators = np.flatnonzero(
        (model.actuator_gaintype == int(mj.mjtGain.mjGAIN_MUSCLE))
        & (model.actuator_biastype == int(mj.mjtBias.mjBIAS_MUSCLE))
        & (model.actuator_trntype == int(mj.mjtTrn.mjTRN_TENDON))
    )
    return np.asarray(
        [model.actuator(int(i)).name for i in actuators], str
    ), model.actuator_trnid[actuators, 0]


def tendon_sites(mj, model, tendons):
    sites = []
    for tendon in tendons:
        first, count = model.tendon_adr[tendon], model.tendon_num[tendon]
        span = slice(first, first + count)
        mask = model.wrap_type[span] == int(mj.mjtWrap.mjWRAP_SITE)
        sites.append(model.wrap_objid[span][mask])
    return sites


def muscle_segments(model, data, tendons, sites):
    """Flatten MuJoCo's variable-length wrapped paths to XYZ segment pairs."""
    points = data.wrap_xpos.reshape(-1, 3)
    refs = data.wrap_obj.ravel()
    starts = data.ten_wrapadr[tendons]
    counts = data.ten_wrapnum[tendons]
    edges = np.maximum(counts - 1, 0)
    owners = np.repeat(np.arange(len(tendons)), edges)
    edge = (
        starts[owners]
        + np.arange(len(owners))
        - np.repeat(np.cumsum(edges) - edges, edges)
    )
    segments = points[edge[:, None] + [0, 1]]
    usable = (refs[edge] >= -1) & (refs[edge + 1] >= -1)
    usable &= np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) >= 1e-8
    return segments[usable], owners[usable]


def contained_segments(segments, indices, spans):
    return segments[indices, :1] + spans[:, :, None] * (
        segments[indices, 1:] - segments[indices, :1]
    )


class PathAudit:
    def __init__(self, mj, model, names, sites, method):
        self.names, self.method = names, method
        feet = [
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"talus_{side}") for side in "rl"
        ]
        contact_bodies = np.isin(np.arange(model.nbody), feet)
        for i in range(1, model.nbody):
            contact_bodies[i] |= contact_bodies[model.body_parentid[i]]
        self.foot = np.array(
            [np.any(contact_bodies[model.site_bodyid[path]]) for path in sites], bool
        )
        self.native = np.zeros(len(names))
        self.outside = np.zeros(len(names))
        self.outside_frames = np.zeros(len(names), int)
        self.max_outside = np.zeros(len(names))
        self.frames = 0

    def record(self, segments, owners, indices, spans):
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        n = len(self.names)
        native = np.bincount(owners, weights=lengths, minlength=n)
        kept = np.bincount(
            owners[indices],
            weights=lengths[indices] * np.diff(spans, axis=1).ravel(),
            minlength=n,
        )
        outside = np.clip(native - kept, 0.0, native)
        self.native += native
        self.outside += outside
        self.outside_frames += outside > 0.0005
        self.max_outside = np.maximum(self.max_outside, outside)
        self.frames += 1

    def report(self):
        def outside_fraction(selection):
            native = self.native[selection].sum()
            return float(self.outside[selection].sum() / native) if native > 0 else 0.0

        return {
            "frames_checked": self.frames,
            "method": self.method,
            "outside_length_fraction": outside_fraction(slice(None)),
            "foot_attached_outside_length_fraction": outside_fraction(self.foot),
            "by_muscle": {
                name: {
                    "raw_length_sum_m": float(total),
                    "outside_length_sum_m": float(outside),
                    "max_outside_length_m": float(maximum),
                    "outside_frames": int(frames),
                    "foot_attachment": bool(foot),
                }
                for name, total, outside, maximum, frames, foot in zip(
                    self.names,
                    self.native,
                    self.outside,
                    self.max_outside,
                    self.outside_frames,
                    self.foot,
                )
            },
        }


def check_paths(mj, fit, frames=None):
    if fit._calibration is None or fit._skin is None or not fit._skin.skin_m.size:
        raise ValueError("Check paths on a live MSK fit with the fitted skin mesh.")
    started = perf_counter()
    skin = fit._skin
    model = fit._calibration.model
    data = mj.MjData(model)
    valid = fit.valid & skin.valid
    selected = np.flatnonzero(valid) if frames is None else np.atleast_1d(frames)
    if (
        not len(selected)
        or selected.ndim != 1
        or selected.dtype.kind not in "iu"
        or np.any(selected < 0)
        or np.any(selected >= len(valid))
        or not valid[selected].all()
    ):
        raise ValueError("Select valid frame indices for the muscle-path audit.")
    transform = np.asarray(fit.quality["input_to_z_up"])
    clipper = SkinClipper(skin.skin_faces, skin.skin_m.shape[1])
    names, tendons = muscle_tendons(mj, model)
    sites = tendon_sites(mj, model, tendons)
    audit = PathAudit(mj, model, names, sites, clipper.method)
    for i in selected:
        data.qpos[:] = fit.qpos[i]
        mj.mj_fwdPosition(model, data)
        segments, owners = muscle_segments(model, data, tendons, sites)
        indices, spans = clipper.clip(skin.skin_m[i] @ transform.T, segments)
        audit.record(segments, owners, indices, spans)
    return {**audit.report(), "elapsed_seconds": perf_counter() - started}


def adjust_sites(mj, calibration, fit, qpos, valid, transform):
    """Make one bounded body-local clearance correction for each tendon site."""
    model = calibration.model
    data = mj.MjData(model)
    _, tendons = muscle_tendons(mj, model)
    paths = [path for path in tendon_sites(mj, model, tendons) if len(path)]
    if not paths:
        return {}
    sites = np.unique(np.concatenate(paths))
    attachments = np.unique(np.concatenate([path[[0, -1]] for path in paths]))
    segments = []
    for tendon in tendons:
        start, count = model.tendon_adr[tendon], model.tendon_num[tendon]
        span = slice(start, start + count)
        is_site = model.wrap_type[span] == int(mj.mjtWrap.mjWRAP_SITE)
        start = np.flatnonzero(is_site[:-1] & is_site[1:])
        segments.extend(model.wrap_objid[span][start[:, None] + [0, 1]])
    chords = np.searchsorted(sites, np.unique(segments, axis=0)).reshape(-1, 2)
    chords = np.concatenate([chords, chords])
    a, b = chords.T
    fraction = np.repeat([1 / 3, 2 / 3], len(a) // 2)
    w0, w1 = (1 - fraction)[:, None], fraction[:, None]
    body = model.site_bodyid[sites]
    SkinClipper(fit.skin_faces, fit.skin_m.shape[1])
    available = np.flatnonzero(valid & fit.valid)
    if not len(available):
        return {}
    samples = available[
        np.linspace(0, len(available) - 1, min(len(available), 24), dtype=int)
    ]
    normal, normal_a, normal_b, signed_clearance = [], [], [], []
    for frame in samples:
        data.qpos[:] = qpos[frame]
        mj.mj_kinematics(model, data)
        points = data.site_xpos[sites]
        sample = np.concatenate([points, points[a] * w0 + points[b] * w1])
        tree = ExactSkinBVH(fit.skin_m[frame] @ transform.T, fit.skin_faces)
        closest, clearance, _, inside = tree.query(sample)
        sign = np.where(inside, 1.0, -1.0)
        world = (sample - closest) * (sign / np.maximum(clearance, 1e-8))[:, None]
        rotations = data.xmat[body].reshape(-1, 3, 3)
        normal.append(np.einsum("si,sij->sj", world[: len(sites)], rotations))
        normal_a.append(np.einsum("si,sij->sj", world[len(sites) :], rotations[a]) * w0)
        normal_b.append(np.einsum("si,sij->sj", world[len(sites) :], rotations[b]) * w1)
        signed_clearance.append(clearance * sign)
    normal = np.stack(normal)
    normal_a, normal_b = np.stack(normal_a), np.stack(normal_b)
    gaps = 0.0025 - np.stack(signed_clearance)
    gap, chord_gap = gaps[:, : len(sites)], gaps[:, len(sites) :]
    original = model.site_pos[sites].copy()
    # Larger shifts are allowed for via points. End attachments retain a
    # tighter anatomical prior, and all motion along a body axis is penalized.
    cap = np.where(np.isin(sites, attachments), 0.012, 0.024)
    delta = np.zeros_like(original)
    degree = 1.0 + np.bincount(a, weights=w0[:, 0], minlength=len(sites))
    degree += np.bincount(b, weights=w1[:, 0], minlength=len(sites))
    for _ in range(45):
        penetration = np.maximum(gap - np.einsum("fsj,sj->fs", normal, delta), 0.0)
        chord_violation = np.maximum(
            chord_gap
            - np.einsum("fsj,sj->fs", normal_a, delta[a])
            - np.einsum("fsj,sj->fs", normal_b, delta[b]),
            0.0,
        )
        gradient = np.einsum("fs,fsj->sj", penetration, normal)
        np.add.at(gradient, a, np.einsum("fs,fsj->sj", chord_violation, normal_a))
        np.add.at(gradient, b, np.einsum("fs,fsj->sj", chord_violation, normal_b))
        delta += 0.85 * (gradient / len(samples) - 0.035 * delta) / degree[:, None]
        np.clip(delta[:, 1], -0.006, 0.006, out=delta[:, 1])
        delta *= np.minimum(1.0, cap / np.maximum(np.linalg.norm(delta, axis=1), 1e-8))[
            :, None
        ]
    changed = np.linalg.norm(delta, axis=1) >= 0.00025
    if not changed.any():
        return {"reference_frames": len(samples), "sites_adjusted": 0}
    positions = {
        model.site(int(site)).name: pos.tolist()
        for site, pos in zip(sites[changed], original[changed] + delta[changed])
    }
    apply_site_positions(mj, calibration, positions)
    return {
        "reference_frames": len(samples),
        "sites_adjusted": int(changed.sum()),
        "max_site_shift_mm": float(np.linalg.norm(delta[changed], axis=1).max() * 1000),
        "site_positions_m": positions,
    }


def apply_site_positions(mj, calibration, positions):
    model, spec = calibration.model, calibration.spec
    length0 = model.actuator_length0.copy()
    for name, position in positions.items():
        model.site(name).pos[:] = position
        spec.site(name).pos[:] = position
    mj.mj_setConst(model, mj.MjData(model))
    muscle = model.actuator_gaintype == int(mj.mjtGain.mjGAIN_MUSCLE)
    for i in np.flatnonzero(muscle & (length0 > 1e-6)):
        model.actuator_lengthrange[i] *= model.actuator_length0[i] / length0[i]
        spec.actuator(model.actuator(int(i)).name).lengthrange[:] = (
            model.actuator_lengthrange[i]
        )
