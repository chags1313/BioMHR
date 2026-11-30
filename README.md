# BioMHR

BioMHR is a skin to musculoskeletal modeling framework designed to be a computationally efficient method to extract biomechanical and anthropromorphic outcomes across a range of different input methods. BioMHR is built from the Momentum Human Rig (HMR), which provides the human parametric mesh representation, and MuJoCo MyoFullBody, which provides the articulated muscoloskeletal model representation. BioMHR currently accepts different human mesh recovery inputs, such as SAM 3d Body, InstantHMR, and SMPL varients. It accepts human pose estimation inputs such as Mediapipe and RTMW. Furthermore, it accpets marker-based motion capture inputs such as the Vicon Full-Body Gait markerset. Outputs include joint angles, joint angle velocities, joint accelerations, joint velocities, joint moments, muscle activations and more.  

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

## Fit a trial

Use one row per frame with a strictly increasing `time_s` column. The built-in
marker layout uses columns such as `LASI_x`, `LASI_y`, and `LASI_z`. Coordinates
default to metres in a Y-up world frame. A `MarkerMap` or `PoseMap` can rename
columns and specify axes, units, and the time column.

```python
trial = bio.fit_msk(
    marker_df,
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


| Input | Entry point |
| --- | --- |
| 3D markers | `bio.skin_fit_markers(df, mapping=...)` |
| MediaPipe and RTMW3D joints | `bio.skin_fit_pose(df, source="mediapipe")` or `source="rtmw3d"` |
| RTMW pixels | `bio.skin_fit_pose(df, source="rtmw", shape=..., camera=...)` |
| SAM 3D Body, InstantHMR, or raw MHR | `bio.skin_fit_shape(df, source="sam3d")`, `"instanthmr"`, or `"mhr"`. Use `skin_fit_pose` to decode native motion. |
| SMPL or SMPL-X vertices | `bio.skin_from_smpl(df, converter=...)` |
| Posed MHR skin | `bio.skel_from_skin(skin)` or `bio.fit_msk(skin)` |
| Fitted MyoFullBody skeleton | `bio.muscles_from_skel(skeleton, mass_kg=..., ground=...)` |

See [inputs and mappings](docs/inputs.md) for full DataFrame schemas, participant
calibration, and camera placement. The [quickstart notebook](examples/quickstart.ipynb)
uses a synthetic trial and the public reference model.

Runnable scripts fit [MediaPipe](examples/fit_mediapipe.py),
[RTMW and RTMW3D](examples/fit_rtmw.py),
[InstantHMR video](examples/fit_instanthmr.py),
[SAM 3D Body](examples/fit_sam3d_body.py), and
[Vicon markers](examples/fit_vicon_markers.py). Their input formats are
documented in the [examples guide](docs/examples.md).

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
