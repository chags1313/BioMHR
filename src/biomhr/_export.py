"""Complete tabular exports with a machine-readable data dictionary."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ._labels import label_map, labeled
from .api import _table


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def export_trial(trial, folder, *, labels):
    if labels not in ("full", "model"):
        raise ValueError("Use labels='full' or labels='model'.")
    folder = Path(folder)
    paths = trial.save(folder)
    manifest = {
        "schema": "biomhr.outputs.v1", "timestamp_units": "s",
        "world_up_axis": trial.skeleton.conventions.get("world_up_axis"),
        "clinical_coordinates": trial.angles.conventions,
        "outputs": {}, "unavailable": {}, "array_files": {},
    }

    def write(key, table, definition, *, muscle=False, row_labels=False):
        ids = table.index if row_labels else table.columns
        names = label_map(ids, muscle=muscle)
        table = labeled(table, labels, muscle=muscle, axis="index" if row_labels else "columns")
        output = folder / f"{key}.csv"
        table.to_csv(output)
        paths[key] = output
        units = table.attrs.get("units")
        series = []
        for identifier, name in names.items():
            header = name if labels == "full" else identifier
            series.append({
                "id": identifier, "name": name, "header": header,
                "units": units.get(header) if isinstance(units, dict) else units,
            })
        manifest["outputs"][key] = {
            "file": output.name, "definition": definition, "series": series,
            "series_axis": "rows" if row_labels else "columns",
        }

    def times(values, names, unit, valid=None):
        return _table(trial.time_s, values, names, unit, valid)

    write("clinical_joint_angles", trial.get_joint_angles(), "Anatomically defined joint angles.")
    write("joint_angular_velocities", trial.get_joint_angular_velocities(),
          "Signed time derivative of the clinical angles.")
    write("joint_angular_accelerations", trial.get_joint_accelerations(),
          "Second time derivative of the clinical angles.")
    write("joint_angular_speeds", trial.get_joint_speeds(), "Absolute angular velocity.")
    rom = trial.get_range_of_motion()
    rom.attrs["units"] = "deg"
    write("joint_range_of_motion", rom, "Minimum, maximum and span over valid samples.",
          row_labels=True)
    write("model_coordinates", trial.get_model_coordinates(),
          "Scalar MuJoCo hinge and slide coordinates in model axes.")
    write("segment_positions", trial.get_segment_positions(),
          "Anatomical segment origins in input world axes.")
    measurement_frame = None if trial.skin.shape is not None else int(np.flatnonzero(trial.skin.valid)[0])
    measure = trial.get_body_measurements(frame=measurement_frame)
    measure.attrs["units"] = measure["units"].to_dict()
    write("body_measurements", measure, "Skin anthropometry with row-specific procedures.", row_labels=True)
    if len(trial.skin.marker_names):
        names = [f"{name}.{axis}" for name in trial.skin.marker_names for axis in "xyz"]
        write("fitted_markers", times(trial.skin.markers_m.reshape(len(trial.time_s), -1),
                                     names, "m", trial.skin.valid),
              "Fitted virtual skin marker coordinates in input world axes.")
    for key, values, units in (
        ("segment_position_error", trial.skeleton.position_error_m, "m"),
        ("segment_orientation_error", trial.skeleton.orientation_error_deg, "deg"),
    ):
        if values:
            write(key, times(np.column_stack(list(values.values())), list(values), units),
                  "Residual between the target skin rig and fitted model segments.")
    if trial.calibration is not None:
        write("center_of_mass", trial.get_center_of_mass(), "Participant body centre of mass.")
    else:
        manifest["unavailable"]["center_of_mass"] = "Restore the live MyoFullBody model."
    names = ("skin_valid", "skeleton_valid", "dynamics_valid")
    d = trial.dynamics
    status = np.column_stack([
        trial.skin.valid, trial.skeleton.valid,
        d.valid if d is not None else np.zeros(len(trial.time_s), bool),
    ])
    tracking = pd.DataFrame(status, index=pd.Index(trial.time_s, name="time_s"), columns=names)
    tracking.attrs["units"] = {name: "boolean" for name in names}
    if trial.scene is not None and "tracking_confidence" in trial.scene.quality:
        tracking["detection_confidence"] = trial.scene.quality["tracking_confidence"]
        tracking.attrs["units"]["detection_confidence"] = "fraction"
    write("tracking", tracking, "Per-frame availability of skin, skeleton and dynamics estimates.")
    if d is not None:
        write("joint_moments", trial.get_joint_moments(), "Net generalized rotational moments.")
        write("joint_loads", trial.get_joint_loads(), "Net generalized forces and moments.")
        joint_units = dict(zip(d.joint_names, d.joint_units))
        write("passive_joint_loads", times(d.passive_joint_loads, d.joint_names, joint_units, d.valid),
              "Generalized force from the model passive elements.")
        write("joint_power", trial.get_joint_power(), "Net generalized load times coordinate velocity.")
        write("joint_work", trial.get_joint_work(),
              "Cumulative positive and signed negative joint work within valid intervals.")
        if len(d.ground_labels):
            write("ground_reaction_forces", trial.get_grf(), "Estimated or supplied world ground forces.")
            write("center_of_pressure", trial.get_center_of_pressure(), "Ground wrench points in world axes.")
        if d.quality.get("floor_height_m") is not None and trial.skin.shape is not None:
            write("foot_clearance", trial.get_foot_clearance(), "Lowest sole patches relative to the floor.")
        residual = [f"root_{kind}.{axis}" for kind in ("force", "moment") for axis in "xyz"]
        write("root_residual", times(d.root_residual, residual,
                                    dict(zip(residual, ["N"] * 3 + ["N m"] * 3)), d.valid),
              d.quality.get("root_residual_frame", "Residual root wrench."))
        if d.payload_force_n.shape[1]:
            names = [f"payload_{i + 1}.{axis}" for i in range(d.payload_force_n.shape[1]) for axis in "xyz"]
            write("payload_forces", times(d.payload_force_n.reshape(len(status), -1), names, "N", d.valid),
                  "World force at each added mass.")
            write("payload_positions", times(d.payload_com_m.reshape(len(status), -1), names, "m", d.valid),
                  "World centre of each added mass in the input load order.")
        if d.quality["recruitment"] != "disabled":
            write("muscle_activations", trial.get_muscle_activations(labels="model"),
                  "Estimated static recruitment on a zero-to-one scale.", muscle=True)
            write("tendon_forces", trial.get_tendon_forces(labels="model"),
                  "Musculotendon tension with a rigid tendon.", muscle=True)
            write("musculotendon_lengths", trial.get_musculotendon_lengths(labels="model"),
                  "Length of each model tendon path.", muscle=True)
            write("reserve_loads", trial.get_reserve_loads(),
                  "Generalized demand left to reserve actuators after recruitment.")
        else:
            manifest["unavailable"]["recruitment"] = "Run with compute='muscles'."
        if d.moment_arms.size:
            manifest["array_files"]["moment_arms"] = {
                "file": "dynamics.npz", "key": "moment_arms",
                "axes": ["time_s", "muscle", "model_coordinate"],
                "muscle_ids_and_names": label_map(d.muscle_names, muscle=True),
                "coordinate_ids_and_names": label_map(d.joint_names),
                "units": "m/rad for hinges and m/m for slides",
            }
        else:
            manifest["unavailable"]["moment_arms"] = "Use return_moment_arms in dynamics_options."
    else:
        manifest["unavailable"]["dynamics"] = "Fit with participant mass and ground input."
        if trial.scene is not None and trial.scene.quality.get("floor_height_m") is not None:
            write("foot_clearance", trial.get_foot_clearance(), "Lowest sole patches relative to the floor.")
    if getattr(trial, "scene", None) is not None and len(trial.scene.points_m):
        paths["scene_cloud"] = trial.scene.export_ply(folder / "biomhr_scene.ply")
    manifest["quality"] = {
        key: details for key, details in trial.get_quality().items()
        if key in ("skin", "skeleton", "clinical", "dynamics", "scene")
    }
    paths["output_definitions"] = folder / "outputs.json"
    paths["output_definitions"].write_text(
        json.dumps(_json_value(manifest), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return paths
