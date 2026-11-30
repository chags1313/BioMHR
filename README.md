# BioMHR

BioMHR is a Python package for musculoskeletal modeling from fixed-camera video, mapped 2D or 3D keypoints, 3D markers, and parametric body models. It uses the Momentum Human Rig (MHR) to represent the body surface and fits a MuJoCo MyoFullBody model directly to the posed skin and rig. It accepts COCO-style keypoints, lab-specific marker sets, compatible native MHR parameters, and SMPL or SMPL-X vertices through a converter. Built-in adapters cover exports from SAM 3D Body, InstantHMR, MediaPipe, RTMW, and Vicon Full-Body Gait.

BioMHR estimates clinical joint angles, angular velocities and accelerations, net joint moments, ground reaction forces, muscle activations, and tendon forces. It also derives anthropometric measurements from the fitted skin, including waist and hip circumferences, segment lengths, and whole-body volume.

![One squat frame shown as MHR rig joints, a skin mesh, MyoFullBody bones, and muscle paths coloured by estimated activation](docs/figures/fit-stages.webp)

The four views show the same frame from a video-derived squat fitted to the
public MHR reference body. See the examples for
[floor placement](docs/video.md#scene-and-floor-estimation),
[motion and muscle outputs](docs/results.md#squat-example), and
[body measurements](docs/results.md#anthropometry).

## Install

Requires Python 3.11 or later. Install from GitHub with the fitting, dynamics, and
notebook visualization dependencies.

```bash
python -m pip install "biomhr[fit,msk,viz] @ git+https://github.com/chags1313/BioMHR.git"
```

```python
import biomhr as bio

bio.download_mhr()
# Or point to a local copy of the MHR v1.0.1 checkpoint.
# bio.configure(model_path="assets/mhr_model.pt")
```

PNG and MP4 rendering use EGL automatically on Linux without a display,
including Colab. For backend selection and EGL dependencies, see
[headless rendering](docs/results.md#headless-rendering).

See the [component benchmarks](docs/benchmarks.md) for timings on x86-64
and ARM64 and instructions to reproduce them.

## Fit a trial

Use one row per frame for a single participant, with increasing `time_s`
timestamps in seconds. This example reads a wide marker CSV with columns
such as `LASI_x`, `LASI_y`, and `LASI_z`. Set the units and up axis from
your capture.

```python
import pandas as pd

marker_df = pd.read_csv("markers_wide.csv")

trial = bio.fit_msk(
    marker_df,
    units="mm",
    up_axis="Z",
    mass_kg=72.0,
    ground="standing",
    loads=[bio.AttachedMass("hand_r", mass_kg=3.0, center_m=(0.0, 0.0, 0.0))],
)

angles = trial.get_joint_angles()
moments = trial.get_joint_moments()
grf = trial.get_grf()
activations = trial.get_muscle_activations()
tendon_forces = trial.get_tendon_forces()
waist_cm = trial.get_body_measurements().loc["waist_circumference", "value"]
```

## Input formats and notebooks

Every DataFrame below begins with `time_s`. Open the notebook to see
sample rows, build the table, and run the fit.

Use `PoseMap` for other keypoint layouts and `MarkerMap` for other marker
sets. Predictors with the MHR v1.0.1 identity and rig parameter layout can
use `source="mhr"`. [COCO-style mapping](docs/inputs.md#coco-style-keypoints)
and [native MHR format](docs/inputs.md#native-mesh-parameters).

| Input | Additional DataFrame columns | Jupyter notebook |
| --- | --- | --- |
| Mapped 3D markers | `LASI_x`, `LASI_y`, `LASI_z`, and the other markers | [Vicon markers](examples/fit_vicon_markers.ipynb) |
| 3D pose landmarks | `left_hip_x`, `left_hip_y`, `left_hip_z`, optional `left_hip_visibility`, and the other joints | [MediaPipe Pose](examples/fit_mediapipe.ipynb) |
| 2D or 3D body keypoints | `11_x`, `11_y`, optional `11_score`, and the other joints. Add `11_z` and other Z columns for 3D. | [RTMW and RTMW3D](examples/fit_rtmw.ipynb) |
| Native MHR parameters (InstantHMR export) | `shape_params`, `mhr_params`, and `camera_translation_m` for camera placement | [InstantHMR and video](examples/fit_instanthmr.ipynb) |
| Native MHR parameters (SAM 3D Body export) | `shape_params` and `mhr_model_params` | [SAM 3D Body](examples/fit_sam3d_body.ipynb) |
| SMPL or SMPL-X | `vertices_m` | [SMPL and SMPL-X](examples/fit_smpl.ipynb) |
| Native MHR parameters (canonical columns) | `identity_coeffs` and `model_parameters` | [Raw MHR quickstart](examples/quickstart.ipynb) |

Markers and keypoints use numeric coordinate columns. Native shape and
pose vectors and SMPL vertices stay together in array-valued cells. See
the [input guide](docs/inputs.md) for the full schemas, sample rows, units,
camera placement, and mappings for lab-specific markers or pose models.
The [notebook guide](docs/examples.md) lists setup and model requirements.

For step-by-step fitting, use `skin_fit_markers()`, `skin_fit_pose()`, or
`skin_from_smpl()` to create the posed skin. Pass it to `skel_from_skin()`
to fit the bones, then use `muscles_from_skel()` for dynamics and muscle
estimates. `fit_msk()` also accepts a posed skin directly.

Pass a measured height and `bio.VolumeConstraint.from_mass(72.0)` to
`skin_fit_shape` or `fit_msk` to constrain body volume while preserving
stature. [Mass and volume calibration](docs/inputs.md#use-participant-mass-to-constrain-volume).

## Fit directly from video

Install the `video` and `msk` extras for the fixed-camera pipeline.

```python
trial = bio.video2msk("trial.mp4", mass_kg=72.0, height_m=1.72)
trial.scene.plot().show()
print(trial.get_body_volume())  # litres
```

InstantHMR and the metric depth model load from a checksum-pinned BioMHR
GitHub release or a local model directory. The fitted soles guide the
floor estimate. [Video fitting and offline assets](docs/video.md).

## Read or render results

```python
trial.plot(angles, names=["r_shoulder_abduction", "r_elbow_flexion"]).show()
trial.plot_muscle_activations().show()
trial.render_3d(frame=0).show()
```

```python
# Display these objects directly in a Jupyter cell.
trial.render_image(frame=0)
```

```python
trial.render_video(view="left_oblique", save=True, filename="trial.mp4")
```

The renders default to the capture-camera view and show the skin, bones, and
muscle paths. Ground reaction force arrows appear when the trial includes
ground wrenches. Standing dynamics estimates floor height and force
locations from the fitted sole skin. Renders show a floor grid when a height
is available. Use
`layers=("bones", "muscles")` to select body layers. Muscle colour tracks
activation across the clip. Grey paths have unavailable activations.

See [visualization options](docs/results.md#visualization) for view presets,
custom angles, colours, and legend names.

```python
trial.save("results/subject_trial")
saved = bio.load_trial("results/subject_trial", restore_model=True)
```

Use `trial.export("results/subject_trial")` for the portable arrays plus
named CSVs, a data dictionary, and a reconstructed scene when available.
[Exported outputs](docs/outputs.md) and [results and conventions](docs/results.md).

## References

- [Momentum Human Rig (MHR)](https://github.com/facebookresearch/MHR)
- [MyoSim and MyoFullBody](https://github.com/MyoHub/myo_sim)
- [Rajagopal et al., full-body musculoskeletal model](https://doi.org/10.1109/TBME.2016.2586891)
- [Holzbaur et al., upper-extremity musculoskeletal model](https://doi.org/10.1007/s10439-005-3320-7)
- [MyoSuite musculoskeletal simulation](https://arxiv.org/abs/2205.13600)

BioMHR source code is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE)
for model and coordinate provenance.
