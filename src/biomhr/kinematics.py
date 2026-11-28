"""Metric signal tools and model-defined clinical coordinate extraction."""

import numpy as np
from scipy import signal
from .results import AngleResult


def _time(time_s, minimum=2):
    t = np.asarray(time_s, float)
    if (
        t.ndim != 1
        or len(t) < minimum
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("time_s must be finite and strictly increasing")
    return t


def derivatives(values, time_s, *, order=1):
    """Derivatives at original, possibly irregular timestamps; no gap filling."""
    t = _time(time_s, 3)
    x = np.asarray(values, float)
    if len(x) != len(t):
        raise ValueError("values and timestamps differ")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    for _ in range(order):
        x = np.gradient(x, t, axis=0, edge_order=2)
    return x


def filter_signals(values, time_s, *, cutoff_hz=6.0, order=4):
    """Zero-phase Butterworth for finite, regularly sampled signals."""
    t = _time(time_s, 3)
    x = np.asarray(values, float)
    dt = np.diff(t)
    if len(x) != len(t) or not np.isfinite(x).all():
        raise ValueError("Provide finite matching samples; split gaps before filtering")
    if not np.allclose(dt, np.median(dt), rtol=1e-3, atol=1e-9):
        raise ValueError("Resample irregular timestamps before filtering")
    if not 0 < cutoff_hz < 0.5 / np.median(dt) or order < 1:
        raise ValueError("Invalid cutoff/order")
    sos = signal.butter(order, cutoff_hz, fs=1 / np.median(dt), output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def range_of_motion(angles, *, percentiles=(0.0, 100.0)):
    """Per-coordinate span from valid samples, in the input angle units."""
    x = (
        np.where(angles.valid, angles.values, np.nan)
        if isinstance(angles, AngleResult)
        else np.asarray(angles, float)
    )
    low, high = np.nanpercentile(x, percentiles, axis=0)
    return dict(minimum=low, maximum=high, span=high - low)


def center_of_mass(positions_m, masses_kg, *, segment_axis=-2):
    """Mass-weighted COM of whole segments, not bone-only mesh centroids."""
    p = np.asarray(positions_m, float)
    m = np.asarray(masses_kg, float)
    if (
        p.shape[-1] != 3
        or m.ndim != 1
        or p.shape[segment_axis] != len(m)
        or np.any(m <= 0)
        or not np.isfinite(m).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Finite COM positions and positive matching segment masses required"
        )
    return np.tensordot(np.moveaxis(p, segment_axis, -2), m / m.sum(), axes=([-2], [0]))


def joint_angles(skeleton, *, units="deg", maximum_manifold_residual_deg=None):
    """Decode native atlas clinical coordinates from actual fitted bone frames.

    Includes model axes, signs, bind offsets, singularity flags and off-manifold
    residuals. Uses humerothoracic shoulder angles; not full ISB compliance.
    """
    from . import _clinical as clinical

    out = clinical.decode_frames(
        skeleton.body_frames, clinical.joint_metadata(), skeleton.time_s, skeleton.valid
    )
    valid = out["clinical_angle_valid"].copy()
    if maximum_manifold_residual_deg is not None:
        valid &= out["native_manifold_residual_deg"] <= maximum_manifold_residual_deg
    if units not in ("deg", "rad"):
        raise ValueError("units must be deg or rad")
    values = (
        out["clinical_angles_deg"]
        if units == "deg"
        else np.radians(out["clinical_angles_deg"])
    )
    return AngleResult(
        skeleton.time_s,
        values,
        out["coordinate_names"],
        valid,
        units,
        quality={
            k: v
            for k, v in out.items()
            if k
            in [
                "native_manifold_residual_deg",
                "decomposition_conditioning",
                "native_range_flag",
            ]
        },
        conventions=clinical.coordinate_definitions(),
    )
