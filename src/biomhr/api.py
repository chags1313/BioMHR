"""The DataFrame-first musculoskeletal analysis interface."""

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from ._labels import labeled
from ._msk_dynamics import solve
from .msk import AppliedWrench, AttachedMass, MSKFit, _mujoco
from .msk import fit_msk as _fit_skeleton
from .results import AngleResult, SceneFit, SkinFit
from .skin import _set_height, constrain_body_volume, skin_fit_markers, skin_fit_pose, skin_fit_shape


def skel_from_skin(
    skin,
    *,
    calibration=None,
    mass_kg=None,
    synchronize_limits=True,
    adjust_muscle_sites=True,
    **options,
):
    """Fit MyoFullBody directly to a posed MHR skin and rig."""
    if not isinstance(skin, SkinFit):
        raise TypeError("Pass a SkinFit from a BioMHR skin fitting function.")
    started = perf_counter()
    fit = _fit_skeleton(
        skin,
        calibration=calibration,
        mass_kg=mass_kg,
        adjust_muscle_sites=False,
        **options,
    )
    if synchronize_limits:
        from ._msk_limits import remaining_limit_frames, synchronize_skin

        changed = set()
        controls = set()
        for _ in range(2):
            bounded, report = synchronize_skin(fit._skin, fit)
            if bounded is fit._skin:
                break
            changed.update(report["frame_indices"])
            controls.update(report["controls"])
            options.pop("wrist_ranges_deg", None)
            options.pop("marker_fit", None)
            fit = _fit_skeleton(
                bounded,
                calibration=fit.calibration,
                adjust_muscle_sites=False,
                **options,
            )
        if changed:
            report = {
                "status": "projected",
                "projected_frames": len(changed),
                "frame_indices": sorted(changed),
                "controls": sorted(controls),
                "remaining_limit_frames": remaining_limit_frames(fit._skin, fit),
            }
        fit.quality["joint_limit_sync"] = report
    if calibration is None and adjust_muscle_sites and fit._skin.skin_m.size:
        from ._msk_paths import adjust_sites

        report = adjust_sites(
            _mujoco(),
            fit.calibration,
            fit._skin,
            fit.qpos,
            fit.valid,
            np.asarray(fit.quality["input_to_z_up"]),
        )
        fit.calibration.muscle_site_calibration = report
        fit.quality["muscle_site_calibration"] = report
    fit.quality["elapsed_seconds"] = perf_counter() - started
    return fit


def muscles_from_skel(
    skeleton, *, mass_kg=None, ground=None, loads=(), recruitment=True, **options
):
    """Run prescribed-motion dynamics on the fitted MyoFullBody model."""
    if not isinstance(skeleton, MSKFit) or skeleton._skin is None:
        raise TypeError("Pass the live skeleton returned by skel_from_skin().")
    if not skeleton._skin.quality.get("world_calibrated"):
        raise ValueError(
            "Dynamics need metric motion in a gravity-aligned world frame."
        )
    if mass_kg is None and not skeleton.quality.get("mass_supplied"):
        raise ValueError("Dynamics need the participant's mass_kg.")
    if ground is None:
        raise ValueError(
            "Specify ground='standing', measured AppliedWrench objects, or ground='none'."
        )
    if isinstance(ground, str):
        if ground not in ("standing", "none"):
            raise ValueError(
                "Use 'standing' or 'none', or pass measured ground wrenches."
            )
        support = ()
    else:
        support = tuple(ground)
        if not support or any(
            not isinstance(w, AppliedWrench) or not w.ground_label for w in support
        ):
            raise ValueError(
                "Measured ground wrenches need an application body and ground_label."
            )
    loads = tuple(loads)
    if any(not isinstance(w, (AttachedMass, AppliedWrench)) for w in loads):
        raise TypeError("loads must contain AttachedMass or AppliedWrench objects.")
    if any(isinstance(w, AppliedWrench) and w.ground_label for w in loads):
        raise ValueError("Pass labeled ground wrenches through ground=.")
    return solve(
        skeleton,
        mass_kg=mass_kg,
        recruitment=recruitment,
        ground="standing" if isinstance(ground, str) and ground == "standing" else None,
        payloads=[w for w in loads if isinstance(w, AttachedMass)],
        wrenches=[*support, *(w for w in loads if isinstance(w, AppliedWrench))],
        **options,
    )


def fit_msk(
    df,
    *,
    source="markers",
    mapping=None,
    shape=None,
    height_m=None,
    volume_constraint=None,
    calibration=None,
    mass_kg=None,
    ground=None,
    loads=(),
    units=None,
    up_axis="Y",
    coordinate_frame=None,
    camera=None,
    world_translation_m=None,
    compute="auto",
    skin_options=None,
    skeleton_options=None,
    dynamics_options=None,
):
    """Fit an MSK trial from a DataFrame or an existing SkinFit."""
    if compute not in ("auto", "kinematics", "dynamics", "muscles"):
        raise ValueError("compute must be auto, kinematics, dynamics, or muscles.")
    loads = tuple(loads)
    if compute == "auto":
        compute = "muscles" if ground is not None or loads else "kinematics"
    if compute != "kinematics" and (
        ground is None
        or (mass_kg is None and not getattr(calibration, "mass_supplied", False))
    ):
        raise ValueError("Supply participant mass_kg and ground for dynamics.")
    if compute == "kinematics" and (ground is not None or loads):
        raise ValueError(
            "Use compute='dynamics' or 'muscles' for ground and applied loads."
        )
    if height_m is not None or volume_constraint is not None:
        if isinstance(df, SkinFit) or calibration is not None:
            raise ValueError("Set stature and volume before fitting the skin or calibrating the skeleton.")
        if shape is None:
            shape = skin_fit_shape(
                df, source=source, mapping=mapping, units=units,
                coordinate_frame=coordinate_frame, height_m=height_m,
                volume_constraint=volume_constraint, options=skin_options,
            )
        elif volume_constraint is not None:
            shape = constrain_body_volume(shape, volume_constraint, height_m=height_m)
        else:
            shape = _set_height(shape, height_m)
    shared = dict(
        mapping=mapping,
        shape=shape,
        units=units,
        up_axis=up_axis,
        coordinate_frame=coordinate_frame,
        options=skin_options,
    )
    if isinstance(df, SkinFit):
        if any(
            v is not None
            for v in (
                mapping,
                shape,
                units,
                coordinate_frame,
                skin_options,
                camera,
                world_translation_m,
            )
        ):
            raise ValueError(
                "Apply skin fitting and placement options when creating the SkinFit."
            )
        skin = df
    elif source == "markers":
        if camera is not None or world_translation_m is not None:
            raise ValueError(
                "Place marker coordinates in the desired frame before fitting."
            )
        skin = skin_fit_markers(df, **shared)
    else:
        skin = skin_fit_pose(
            df,
            source=source,
            camera=camera,
            world_translation_m=world_translation_m,
            **shared,
        )
    skeleton = skel_from_skin(
        skin,
        calibration=calibration,
        mass_kg=mass_kg if calibration is None else None,
        **(skeleton_options or {}),
    )
    angles = skeleton.angles()
    dynamics = None
    if compute != "kinematics":
        dynamics = muscles_from_skel(
            skeleton,
            mass_kg=mass_kg if calibration is not None else None,
            ground=ground,
            loads=loads,
            recruitment=compute == "muscles",
            **(dynamics_options or {}),
        )
    return MSKTrial(skeleton._skin, skeleton, angles, dynamics)


def _table(time, values, names, units, valid=None, **attrs):
    x = np.asarray(values, float)
    if valid is not None:
        mask = np.asarray(valid, bool)
        if mask.ndim < x.ndim:
            mask = mask[:, None]
        x = np.where(mask, x, np.nan)
    table = pd.DataFrame(x, columns=names, index=pd.Index(time, name="time_s"))
    table.attrs.update(units=units, **attrs)
    return table


def _runs(time, keep, max_gap_s=None):
    gap = (
        max_gap_s
        if max_gap_s is not None
        else 3 * np.median(np.diff(time))
        if len(time) > 1
        else np.inf
    )
    if not gap > 0:
        raise ValueError("max_gap_s must be positive.")
    valid = np.flatnonzero(keep)
    cuts = np.flatnonzero((np.diff(valid) > 1) | (np.diff(time[valid]) > gap)) + 1
    return np.split(valid, cuts)


@dataclass
class MSKTrial:
    """Synchronized skin, skeleton, clinical angles, and optional dynamics."""

    skin: SkinFit
    skeleton: MSKFit
    angles: AngleResult
    dynamics: object | None = None
    scene: SceneFit | None = None

    @property
    def time_s(self):
        return self.skeleton.time_s

    @property
    def calibration(self):
        return self.skeleton.calibration

    def get_body_measurements(self, **options):
        """Estimate anthropometry from the skin and neutral body shape."""
        return self.skin.get_body_measurements(**options)

    def get_body_volume(self, **options):
        """Return closed skin volume in litres or cubic metres."""
        return self.skin.get_body_volume(**options)

    def get_joint_angles(self, *, units="deg", labels="model"):
        """Return BioMHR's anatomical joint coordinates."""
        if units not in ("rad", "deg"):
            raise ValueError("Use units='deg' or units='rad'.")
        x = self.angles.values
        if self.angles.units != units:
            x = np.radians(x) if units == "rad" else np.degrees(x)
        table = _table(self.time_s, x, self.angles.names, units, self.angles.valid)
        return labeled(table, labels)

    def _angle_rate(self, order, units, max_gap_s):
        x = self.get_joint_angles(units=units)
        data = x.to_numpy()
        result = np.full_like(data, np.nan)
        period = 2 * np.pi if units == "rad" else 360.0
        for column in range(data.shape[1]):
            for rows in _runs(self.time_s, np.isfinite(data[:, column]), max_gap_s):
                if len(rows) >= 3:
                    y = np.unwrap(data[rows, column], period=period)
                    for _ in range(order):
                        y = np.gradient(y, self.time_s[rows], edge_order=2)
                    result[rows, column] = y
        return _table(
            self.time_s, result, x.columns, units + ("/s" if order == 1 else "/s²")
        )

    def get_joint_angular_velocities(self, *, units="deg", max_gap_s=None, labels="model"):
        """Return the signed rate of each clinical angle."""
        return labeled(self._angle_rate(1, units, max_gap_s), labels)

    def get_joint_accelerations(self, *, units="deg", max_gap_s=None, labels="model"):
        """Return the signed acceleration of each clinical angle."""
        return labeled(self._angle_rate(2, units, max_gap_s), labels)

    def get_joint_speeds(self, **options):
        """Return the unsigned rate of each clinical angle."""
        return self.get_joint_angular_velocities(**options).abs()

    def get_range_of_motion(self, *, percentiles=(0.0, 100.0), units="deg", labels="model"):
        a, b = percentiles
        if not 0 <= a <= b <= 100:
            raise ValueError("Percentiles must be ordered and within [0, 100].")
        x = self.get_joint_angles(units=units)
        lo, hi = x.quantile(a / 100), x.quantile(b / 100)
        table = pd.DataFrame(
            {"minimum": lo, "maximum": hi, "range": hi - lo, "units": units}
        )
        return labeled(table, labels, axis="index")

    def get_model_coordinates(self, *, labels="model"):
        values = self.skeleton.model_coordinates()
        table = _table(
            self.time_s,
            np.column_stack(list(values.values())),
            list(values),
            {
                name: pair[1]
                for name, pair in self.skeleton.quality.get("coordinate_columns", {}).items()
            },
            self.skeleton.valid,
        )
        return labeled(table, labels)

    def _dynamics(self):
        if self.dynamics is None:
            raise ValueError(
                "This trial needs a dynamics solve with mass and ground inputs."
            )
        return self.dynamics

    def get_joint_moments(self, *, labels="model"):
        """Net generalized moments for rotational MuJoCo coordinates."""
        d = self._dynamics()
        rotational = d.joint_units == "N m"
        table = _table(
            self.time_s,
            d.joint_loads[:, rotational],
            d.joint_names[rotational],
            "N m",
            d.valid,
        )
        return labeled(table, labels)

    def get_joint_loads(self, *, labels="model"):
        """Return generalized moments and forces with units by coordinate."""
        d = self._dynamics()
        table = _table(
            self.time_s,
            d.joint_loads,
            d.joint_names,
            dict(zip(d.joint_names, d.joint_units)),
            d.valid,
        )
        return labeled(table, labels)

    def get_reserve_loads(self, *, labels="model"):
        """Report demand left to reserve actuators during muscle recruitment."""
        d = self._dynamics()
        if d.quality["recruitment"] == "disabled":
            raise ValueError("Select compute='muscles' to estimate reserve loads.")
        table = _table(
            self.time_s,
            d.reserve_loads,
            d.joint_names,
            dict(zip(d.joint_names, d.joint_units)),
            d.valid,
        )
        return labeled(table, labels)

    def get_joint_power(self, *, labels="model"):
        d = self._dynamics()
        table = _table(self.time_s, d.joint_power_w, d.joint_names, "W", d.valid)
        return labeled(table, labels)

    def get_joint_work(self, *, max_gap_s=None, labels="model"):
        """Return cumulative positive and signed negative work in each valid run."""
        power = self.get_joint_power()
        parts = {}
        for name in power:
            q = power[name].to_numpy()
            for sign, fn in (("positive", np.maximum), ("negative", np.minimum)):
                w = np.full(len(q), np.nan)
                for rows in _runs(self.time_s, np.isfinite(q), max_gap_s):
                    if len(rows) >= 2:
                        w[rows] = cumulative_trapezoid(
                            fn(q[rows], 0.0), self.time_s[rows], initial=0.0
                        )
                parts[f"{name}.{sign}"] = w
        table = _table(
            self.time_s, np.column_stack(list(parts.values())), list(parts), "J"
        )
        return labeled(table, labels)

    def _ground_series(self, key, units):
        d = self._dynamics()
        names = [f"{label}.{axis}" for label in d.ground_labels for axis in "xyz"]
        return _table(
            self.time_s,
            getattr(d, key).reshape(len(self.time_s), len(names)),
            names,
            units,
            d.valid,
            source=d.quality["ground"],
            up_axis=self.skeleton.conventions["world_up_axis"],
        )

    def get_grf(self, *, labels="model"):
        return labeled(self._ground_series("ground_force_n", "N"), labels)

    def get_center_of_pressure(self, *, labels="model"):
        return labeled(self._ground_series("ground_cop_m", "m"), labels)

    def get_foot_clearance(self, *, floor_height_m=None, labels="model"):
        """Return the height of each fitted sole above a fixed floor, in metres."""
        from ._msk_ground import sole_contacts

        height = floor_height_m
        if height is None and self.dynamics is not None:
            height = self.dynamics.quality.get("floor_height_m")
        if height is None and self.scene is not None:
            height = self.scene.quality.get("floor_height_m")
        if height is None or not np.isfinite(height):
            raise ValueError("Supply a finite floor_height_m or fit standing dynamics.")
        transform = np.asarray(self.skeleton.quality["input_to_z_up"])
        frames = np.flatnonzero(self.skin.valid)
        patches = sole_contacts(self.skin, frames, transform)
        if patches is None:
            raise ValueError("Foot clearance needs a fitted MHR sole mesh.")
        up = patches[..., 2]
        low = np.where(np.isfinite(up), up, np.inf).min(axis=2)
        clearance = np.where(np.isfinite(low), low - height, np.nan)
        table = _table(
            self.time_s,
            clearance,
            ("right_sole", "left_sole"),
            "m",
            floor_height_m=float(height),
        )
        return labeled(table, labels)

    def get_center_of_mass(self, *, labels="model"):
        """Return the participant model's body COM in input world axes."""
        model = self._live_model()
        mj = _mujoco()
        data = mj.MjData(model)
        position = np.full((len(self.time_s), 3), np.nan)
        for i in np.flatnonzero(self.skeleton.valid):
            data.qpos[:] = self.skeleton.qpos[i]
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            position[i] = data.subtree_com[0]
        table = _table(
            self.time_s,
            position @ self.skeleton.quality["input_to_z_up"],
            ("x", "y", "z"),
            "m",
        )
        return labeled(table, labels)

    def get_segment_positions(self, *, labels="model"):
        """Return anatomical segment origins in input world axes."""
        origins = self.skeleton.body_origins_m
        names = [f"{name}.{axis}" for name in origins for axis in "xyz"]
        table = _table(
            self.time_s,
            np.column_stack(list(origins.values())),
            names,
            "m",
            self.skeleton.valid,
        )
        return labeled(table, labels)

    def _live_model(self):
        if self.calibration is None:
            raise ValueError(
                "Reload the trial with restore_model=True to use model geometry."
            )
        return self.calibration.model

    def _muscles(self, field, units):
        d = self._dynamics()
        if d.quality["recruitment"] == "disabled":
            raise ValueError("Select compute='muscles' to estimate muscle recruitment.")
        return _table(self.time_s, getattr(d, field), d.muscle_names, units, d.valid)

    def get_muscle_activations(self, *, labels="full"):
        """Return activations by anatomical name or by model ID."""
        return labeled(self._muscles("activation", "fraction"), labels, muscle=True)

    def get_tendon_forces(self, *, labels="model"):
        return labeled(self._muscles("tendon_force_n", "N"), labels, muscle=True)

    def get_musculotendon_lengths(self, *, labels="model"):
        return labeled(self._muscles("musculotendon_length_m", "m"), labels, muscle=True)

    def get_moment_arms(self):
        d = self._dynamics()
        if not d.moment_arms.size:
            raise ValueError("Request return_moment_arms in dynamics_options.")
        return d.moment_arms

    def get_quality(self):
        """Return source, fit residuals, validity, and dynamics diagnostics."""
        d = self.dynamics
        out = {
            "skin": self.skin.quality,
            "skeleton": self.skeleton.quality,
            "clinical": self.angles.quality,
            "position_error_m": self.skeleton.position_error_m,
            "orientation_error_deg": self.skeleton.orientation_error_deg,
        }
        if self.scene is not None:
            out["scene"] = self.scene.quality
        if d is not None:
            out.update(
                dynamics=d.quality,
                root_residual=d.root_residual,
                reserve_loads=d.reserve_loads,
            )
        return out

    def render_3d(self, *, frame=0, **options):
        from .visualization import render_3d

        return render_3d(self, frame=frame, **self._scene_render_options(options))

    def render_image(self, *, frame=0, save=False, filename=None, **options):
        from .visualization import render_image

        return render_image(
            self, frame=frame, save=save, filename=filename,
            **self._scene_render_options(options),
        )

    def render_video(self, *, save=False, filename=None, **options):
        from .visualization import render_video

        return render_video(
            self, save=save, filename=filename, **self._scene_render_options(options),
        )

    def _scene_render_options(self, options):
        if self.scene is not None and self.dynamics is None:
            options.setdefault("floor_height_m", self.scene.quality.get("floor_height_m"))
        return options

    def plot(
        self,
        signals,
        *,
        names=None,
        background_color="#ebedf0",
        colors=None,
        legend_labels=None,
    ):
        """Plot a time-indexed results table with optional per-channel styling."""
        from ._plotly import plot

        return plot(
            signals,
            names=names,
            background_color=background_color,
            colors=colors,
            legend_labels=legend_labels,
        )

    def plot_muscle_activations(
        self, *, names=None, labels="full", colorscale="Viridis", height=None
    ):
        """Plot muscle activation over time, selecting by display name or model ID."""
        from ._plotly import muscle_heatmap

        return muscle_heatmap(
            self.get_muscle_activations(labels=labels),
            names=names,
            colorscale=colorscale,
            height=height,
        )

    def save(self, folder):
        """Save trial arrays and model-independent metadata."""
        folder = Path(folder)
        results = {
            "skin": self.skin,
            "skeleton": self.skeleton,
            "angles": self.angles,
            "dynamics": self.dynamics,
            "shape": self.skin.shape,
            "scene": self.scene,
        }
        paths = {
            name: result.save(folder / f"{name}.npz")
            for name, result in results.items()
            if result is not None
        }
        (folder / "trial.json").write_text(
            json.dumps({"schema": "biomhr.trial.v1", "results": list(paths)}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return paths

    def export(self, folder, *, labels="full"):
        """Save available outputs as named CSVs, portable arrays and a data dictionary."""
        from ._export import export_trial

        return export_trial(self, folder, labels=labels)
