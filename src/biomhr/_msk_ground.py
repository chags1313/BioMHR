"""Contact geometry and floor estimation from the posed MHR soles."""

import numpy as np


def _sole_regions(shape):
    """Find two heel and two forefoot patches per foot on the neutral mesh."""
    names = list(shape.rig_names)
    nodes = [f"{side}_{part}" for side in "rl" for part in ("talocrural", "ball")]
    if not set(nodes) <= set(names):
        return ()
    landmarks = shape.state_cm[[names.index(name) for name in nodes], :3]
    landmarks = landmarks * (float(shape.body["scale"]) / 100.0)
    ankles, balls = landmarks[::2], landmarks[1::2]
    neutral = shape.vertices_m
    horizontal = np.array([1.0, 0.0, 1.0])
    across = (ankles[1] - ankles[0]) * horizontal
    side = (neutral - ankles.mean(axis=0)) @ across >= 0
    height = neutral[:, 1]
    bottom = height.min()
    regions = []
    for foot, (ankle, ball) in enumerate(zip(ankles, balls)):
        forward = (ball - ankle) * horizontal
        span_sq = np.dot(forward, forward)
        if span_sq < 1e-6:
            return ()
        limit = bottom + 0.72 * (ankle[1] - bottom)
        ids = np.flatnonzero((side == foot) & (height < limit))
        delta = neutral[ids] - ankle
        forefoot = delta @ forward >= 0.65 * span_sq
        lateral = delta @ np.cross([0, 1, 0], forward)
        for front in (False, True):
            rows = np.flatnonzero(forefoot == front)
            if len(rows) < 6:
                return ()
            regions.extend(np.array_split(ids[rows[np.argsort(lateral[rows])]], 2))
    return regions


def sole_contacts(skin, frames, transform):
    """Track the lowest surface patch in each anatomical region, in Z-up axes."""
    if skin is None or skin.shape is None or not skin.skin_m.size:
        return None
    regions = _sole_regions(skin.shape)
    if not regions:
        return None
    frames = frames[skin.valid[frames]]
    contacts = np.full((len(skin.time_s), len(regions), 3), np.nan)
    for block in range(0, len(frames), 128):
        rows = frames[block : block + 128]
        for patch, ids in enumerate(regions):
            points = skin.skin_m[rows[:, None], ids] @ transform.T
            valid = np.isfinite(points).all(axis=2)
            z = np.where(valid, points[..., 2], np.inf)
            # The third-lowest vertex rejects isolated low points. Average the
            # nearby vertices to follow the supported patch as the foot rolls.
            level = np.partition(z, 2, axis=1)[:, 2]
            safe_level = np.where(np.isfinite(level), level, 0.0)
            weight = np.maximum(1 - np.abs(z - safe_level[:, None]) / 0.008, 0)
            total = weight.sum(axis=1)
            keep = np.isfinite(level) & (total > 0)
            xy = np.where(valid[..., None], points[..., :2], 0.0)
            contacts[rows[keep], patch, :2] = (
                np.einsum("ij,ijk->ik", weight[keep], xy[keep]) / total[keep, None]
            )
            contacts[rows[keep], patch, 2] = level[keep]
    return contacts.reshape(len(skin.time_s), 2, 4, 3)


def _sole_heights(contacts):
    z = contacts[..., 2]
    return np.where(np.isfinite(z), z, np.inf)


def estimate_floor(contacts, frames, time_s, support):
    """Find a sustained low, slow contact level across the standing trial."""
    points = contacts[frames]
    height = _sole_heights(points)
    patch = height.argmin(axis=2, keepdims=True)
    low = np.take_along_axis(height, patch, axis=2)[..., 0]
    low = np.where(support[frames], low, np.inf)
    use = np.isfinite(low) & (low <= low.min(axis=1, keepdims=True) + 0.025)
    if not use.any():
        return None

    # Use speed at the low patch itself, so a rolling foot can retain support
    # at the stationary heel or forefoot during the transfer.
    speed = np.zeros_like(height)
    dt = np.diff(time_s[frames])[:, None, None]
    step = np.linalg.norm(np.diff(points, axis=0), axis=3) / dt
    step = np.where(np.isfinite(step), step, 0.0)
    speed[:-1] = step
    np.maximum(speed[1:], step, out=speed[1:])
    speed = np.take_along_axis(speed, patch, axis=2)[..., 0]
    z = low[use]
    weight = 1 / (1 + (speed[use] / 0.12) ** 2)

    # Estimate the height inside a well-supported band. A separate lower band
    # can define the floor if it recurs while the feet are intermittently raised.
    order = np.argsort(z)
    z, weight = z[order], weight[order]
    stop = np.searchsorted(z, z + 0.012, side="right")
    cumulative = np.r_[0.0, np.cumsum(weight)]
    mass = cumulative[stop] - cumulative[:-1]
    start = int(mass.argmax())
    lower = np.flatnonzero(
        (stop <= start) & (stop - np.arange(len(z)) >= 3) & (mass >= 0.35 * mass[start])
    )
    if len(lower):
        start = lower[mass[lower].argmax()]
    middle = cumulative[start] + 0.5 * mass[start]
    return float(z[np.searchsorted(cumulative, middle, side="left") - 1])


def active_contacts(contacts, support, floor_height, tolerance, *, infer_support):
    """Limit force application to the low patches of the selected feet."""
    height = _sole_heights(contacts)
    eligible = support[..., None] & np.isfinite(height)
    if infer_support:
        eligible &= np.abs(height - floor_height) <= tolerance
    low = np.where(eligible, height, np.inf).min(axis=2, keepdims=True)
    return eligible & (height <= low + tolerance)
