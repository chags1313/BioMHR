"""Read BioMHR results from numeric arrays and JSON metadata."""

from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np

from .api import MSKTrial
from .msk import MSKDynamics, MSKFit
from .results import AngleResult, SceneFit, SkinFit, SkinShape


_RESULTS = {
    cls.__name__: cls for cls in (AngleResult, MSKDynamics, MSKFit, SceneFit, SkinFit, SkinShape)
}


def load_fit(path):
    """Load an individual saved BioMHR result."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata_json"].item())
        if (
            metadata.pop("schema", None) != "biomhr.result.v1"
            or metadata.get("type") not in _RESULTS
        ):
            raise ValueError("This file does not contain a supported BioMHR result.")
        cls = _RESULTS[metadata.pop("type")]
        values = {}
        for field in fields(cls):
            name = field.name
            if name.startswith("_"):
                continue
            if name in data:
                values[name] = data[name]
            elif name in metadata:
                member = metadata[name]
                if isinstance(member, dict) and set(member) == {"array_dict"}:
                    member = {
                        key: data[f"{name}__{key}"] for key in member["array_dict"]
                    }
                values[name] = member
    return cls(**values)


def load_trial(folder, *, restore_model=False):
    """Load saved trial tables and optionally restore the live MyoFullBody model."""
    folder = Path(folder)
    manifest = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "biomhr.trial.v1":
        raise ValueError("This folder does not contain a supported BioMHR trial.")
    expected = {
        "skin": SkinFit,
        "skeleton": MSKFit,
        "angles": AngleResult,
        "shape": SkinShape,
        "dynamics": MSKDynamics,
        "scene": SceneFit,
    }
    names = set(manifest["results"])
    if not {"skin", "skeleton", "angles"} <= names <= set(expected):
        raise ValueError("The trial manifest needs skin, skeleton, and angles.")
    results = {name: load_fit(folder / f"{name}.npz") for name in names}
    if any(not isinstance(result, expected[name]) for name, result in results.items()):
        raise ValueError("A trial file contains the wrong result type.")
    skin, fit, angles = (results[name] for name in ("skin", "skeleton", "angles"))
    dynamics = results.get("dynamics")
    if any(
        not np.array_equal(skin.time_s, table.time_s)
        for table in (fit, angles, dynamics)
        if table is not None
    ):
        raise ValueError("The saved trial result times do not match.")
    skin = replace(skin, _shape=results.get("shape"))
    calibration = None
    if restore_model:
        from ._msk_paths import apply_site_positions
        from .msk import _mujoco, calibrate_msk

        mass = (
            fit.quality["calibration_mass_kg"]
            if fit.quality.get("mass_supplied")
            else None
        )
        calibration = calibrate_msk(
            skin,
            mass_kg=mass,
            wrist_ranges_deg=fit.quality.get("wrist_ranges_deg"),
            _head_registration_version=fit.quality.get("head_registration", {}).get(
                "version", 1
            ),
            _scale_factors=fit.quality.get("scale_factors"),
        )
        if fit.qpos.shape[1] != calibration.model.nq:
            raise ValueError(
                "The restored model is incompatible with the saved coordinates."
            )
        site_calibration = fit.quality.get("muscle_site_calibration", {})
        if positions := site_calibration.get("site_positions_m"):
            apply_site_positions(_mujoco(), calibration, positions)
        calibration.muscle_site_calibration = site_calibration
    return MSKTrial(
        skin, replace(fit, _skin=skin, _calibration=calibration), angles, dynamics,
        results.get("scene"),
    )
