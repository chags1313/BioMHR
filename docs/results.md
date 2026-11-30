# Results and conventions

Trials return synchronized time-indexed pandas tables. Time is in seconds.
Units are stored in `DataFrame.attrs["units"]`. Samples with unavailable data
are represented by `NaN`. Keep quality fields alongside exported results.
Use `trial.export(folder)` to write the full available outputs, including
a data dictionary of names, IDs and units. [Exported outputs](outputs.md).

| Output | Trial method |
| --- | --- |
| Clinical angles, rates, and range of motion | `get_joint_angles`, `get_joint_angular_velocities`, `get_joint_accelerations`, `get_joint_speeds`, `get_range_of_motion` |
| Scalar MuJoCo joint coordinates | `get_model_coordinates` |
| Anatomical segment origins and participant COM | `get_segment_positions`, `get_center_of_mass` |
| Net generalized joint moments, loads, power and work | `get_joint_moments`, `get_joint_loads`, `get_joint_power`, `get_joint_work` |
| Ground forces and centres of pressure | `get_grf`, `get_center_of_pressure` |
| Sole heights relative to the floor | `get_foot_clearance` |
| Muscle activations, tendon forces and lengths | `get_muscle_activations`, `plot_muscle_activations`, `get_tendon_forces`, `get_musculotendon_lengths` |
| Moment arms and reserve loads | `get_moment_arms`, `get_reserve_loads` |
| Skin measurements and enclosed whole-body volume | `get_body_measurements`, `get_body_volume` |
| Tracking and dynamics diagnostics | `get_quality` |

## Kinematics

BioMHR evaluates model-defined anatomical coordinates from the fitted segment
frames, including offsets and sign conventions. Shoulders are measured
humerothoracically, from torso to humerus. Knee flexion follows the coupled
anatomical knee convention, and ankle dorsiflexion is tibia-to-talus. Positive
shoulder abduction raises the arm away from the body. See
`trial.angles.conventions` for all 26 coordinate descriptions. Clinical refers
to the angle definitions. These are research estimates.

The angular joint definitions and reference frames come from the public
[Rajagopal2016 model](https://github.com/opensim-org/opensim-models/blob/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/Rajagopal2016.osim).
The knee spline uses the published SIMM interpolation conventions.

For model coordinates, a MuJoCo `qpos` value at a named hinge's `qposadr` uses
the joint's model-specific axis and zero in radians. `get_model_coordinates()`
returns scalar hinge angles in degrees and slides in metres. Use this output
when working directly with the model's coordinates or joint moments.

The direct fit registers the skull to the neutral head surface and uses
the MyoFullBody joint surfaces at T1 and the skull base to place the cervical
segment. It shares the adjustment between the skull position and the upper
thoracic vertebrae to preserve cervical proportions. The fitted junctions
follow the MHR neck and head motion. See
`trial.get_quality()["skeleton"]["head_registration"]` for the registration
offsets, scale factors, and neutral containment counts.

BioMHR fits the skeleton within the calibrated Myo model's joint bounds.
When a mapped native MHR driver pushes past one of those bounds, the fit
updates the affected MHR frames and re-decodes their meshes. The resulting
skin is available as `trial.skin`. The `joint_limit_sync` entry under
`trial.get_quality()["skeleton"]` records corrected frames and any remaining
discrepancies. Set `skeleton_options={"synchronize_limits": False}` to keep the
input skin motion when fitting a trial.

## Dynamics and recruitment

BioMHR runs inverse dynamics on prescribed MuJoCo kinematics. It incorporates
ground wrenches and external loads, then solves constrained static recruitment
with the MyoFullBody muscle force–length and force–velocity relationships,
passive tension, and reserve loads. Tendons are rigid and strength is
population-generic. The model exposes 416 muscle actuators. Actuators spanning
prescribed digit joints can have unavailable activations and tendon forces
because the motion cannot identify grip loading.

Activation tables and heatmaps use anatomical names with side and bundle
labels. For example, `DELT2` is right deltoid (middle) and `vasmed_l` is left
vastus medialis. Set `labels="model"` on `get_muscle_activations()` to use
actuator IDs when joining to tendon-force or tendon-length tables that use
IDs. Use `labels="full"` on force, length, angle and load tables for readable
names. Readable tables expose the ID-to-name map in `attrs["model_to_label"]`.
The catalog follows the reference arm, hand, lumbar spine, and leg models.
[Arm](https://doi.org/10.1007/s10439-005-3320-7)
[Hand](https://pmc.ncbi.nlm.nih.gov/articles/PMC9020702/)
[Lumbar spine](https://doi.org/10.1007/s10237-011-0290-6)
[Leg](https://doi.org/10.1109/TBME.2016.2586891)

Reported joint moments are net generalized torques in MuJoCo coordinates.
They include inertial demand and use the external loads specified for the
trial. Pay attention to the residual root wrench and reserve loads when
interpreting estimated muscle efforts. The recruitment is frame-based and
does not include tendon compliance, fatigue state, or EMG constraints.

For a repeated shoulder-abduction task, inspect the elevation angle, elbow
angle, shoulder moments, and muscle activation or force per repetition. The
torso and pelvis origins can help identify changes in whole-body motion.
Changes in estimated recruitment can reflect changes in motion and load.
These changes alone cannot identify physiological fatigue or co-contraction.

### Squat example

![Bilateral knee flexion, combined vertical ground reaction force, and a heatmap of six right-leg muscle activations across a squat](figures/squat-outputs.webp)

These estimates come from a squat video fitted to the public MHR reference
shape at 1.72 m with a 72 kg example mass. The force trace sums both feet's
vertical forces and divides by the example body weight. Heatmap colours span
the activation range from 0 to 1.

## Anthropometry

`shape.get_body_measurements()`, `skin.get_body_measurements()`, and
`trial.get_body_measurements()` use a neutral mesh by default. Set `frame` on
a posed skin or trial for a frame-specific measurement. The table includes
height, waist, hip, and chest circumference, waist-to-hip ratio, and bilateral
upper-arm, forearm, thigh, and shank lengths and girths.

![Neutral reference body with chest, waist, and hip sections, their perimeters, and the enclosed body volume](figures/body-measurements.webp)

Each coloured outline traces a closed mesh section. The circumferences use
those three perimeters, and the body volume uses the entire closed surface.

`body_volume` in the table is the enclosed triangular skin mesh volume in
litres. `get_body_volume(units="m3")` returns cubic metres. The neutral mesh
is the default, and `frame=` measures a selected valid posed mesh. The volume
row is unavailable for open or inconsistently wound surfaces. The result
depends on the estimated skin and its scale. [Mass-based fitting](inputs.md#use-participant-mass-to-constrain-volume).

Circumferences follow closed mesh cross-sections. The default waist is the
narrowest torso section in an anatomical band. With supplied lower-rib and
iliac-crest landmark positions, the waist plane is the horizontal midpoint
between the two. Supply landmarks in metres and in the same frame as the
mesh. The protocol is described in [WHO STEPS](https://www.who.int/teams/noncommunicable-diseases/surveillance/systems-tools/steps/manuals).

```python
measurements = shape.get_body_measurements(units="cm")
waist = measurements.loc["waist_circumference", "value"]
selected = shape.get_body_measurements(
    waist_landmarks_m=[lower_rib_m, iliac_crest_m],
    planes={"custom_circumference": bio.MeasurementPlane(point_m=centre_m, normal=(0, 1, 0))},
)
```

Mesh-derived measurements depend on shape fit, pose, scale, and choice of
section. Agreement with clinical tape measurements has yet to be established.

## Visualization

`trial.render_3d()` returns an interactive Plotly figure. `trial.render_image()`
and `trial.render_video()` display inline in Jupyter or Colab. Set `save=True`
and pass a PNG or MP4 filename to save them.

### Headless rendering

BioMHR selects EGL for PNG and MP4 rendering on Linux without X11 or Wayland.
The context is created at render time, including when fitting has already
imported MuJoCo. An explicit `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` selects
the corresponding headless backend on Linux.

If EGL initialization reports missing libraries on Debian or Ubuntu,
install the EGL loader and Mesa drivers. [MuJoCo rendering setup](https://mujoco.readthedocs.io/en/latest/programming/rendering.html#using-opengl).

```bash
apt-get install libegl1 libegl-mesa0 libgl1-mesa-dri
```

In a notebook that already loaded an older BioMHR version or an incompatible
OpenGL backend, save the fitted trial with `trial.save("fitted_trial")`.
Then use `bio.load_trial("fitted_trial", restore_model=True)` in a fresh Python
process with the updated package. This restores the fit for rendering.

### Camera and style

| View | Camera position |
| --- | --- |
| `camera` (default) | Capture camera. Uses camera placement when supplied and the native viewing direction for camera-relative MHR. |
| `frontal`, `back` | In front of or behind the participant |
| `left`, `right` | The participant's left or right side |
| `left_oblique`, `right_oblique` | 45 degrees to the left or right of the frontal view |
| `top` | Above the participant |
| `rotate` | One full orbit during a video, beginning from the frontal view |
| `custom` | Set `azimuth` and `elevation` in degrees using MuJoCo's free-camera convention. Negative elevation places the camera above the target. |

For the anatomical views, the reference is the selected image or 3D frame
and the first valid frame of a video. Choose any view as a starting point
and pass `azimuth` or `elevation` to override either angle.

```python
trial.render_3d(
    frame=0,
    view="left_oblique",
    background_color="#edf1f5",
    colors={"bones": "ivory", "grf": "teal"},
    legend_labels={"bones": "MyoFullBody", "grf_right": "Right foot force"},
).show()
```

All three renderers accept `show_grf` and `show_floor`. GRF arrows begin at
the centre of pressure. Their length in metres equals the force in newtons
multiplied by `grf_scale` (default `0.001`). Pass `floor_height_m` to place
a floor at a known world-up height, including for a kinematics-only trial.
Standing dynamics estimates the height from recurring low, slow sole patches.
You can also record a measured height with
`dynamics_options={"floor_height_m": height}`.

The floor spans at least 2.5 m along both horizontal axes by default and
has a 25 cm grid. Set `floor_size_m` to a number for a square or an `(X, Y)`
pair in the render world. Set `floor_grid_m` to change the spacing, or
`floor_grid_m=None` to hide the lines.

Use `background_color` and `colors` to set CSS colours or RGB triples in
`[0, 1]`. Layer keys are `skin`, `bones`, `muscles`, `muscles_active`,
`muscles_unavailable`, `floor`, and `floor_grid`. The `grf` color applies to
every force arrow. Set `legend_labels` on
`render_3d()` to rename entries. PNG and MP4 have no legend or text overlay.

`trial.plot(table)` uses a light grey plotting panel, white grid lines, a
black zero line, and uppercase labels. `background_color` controls the panel.
Select series with `names` and style them with `colors` and `legend_labels`
keyed by column name.

```python
trial.plot(
    trial.get_joint_angles(),
    names=["r_shoulder_abduction"],
    colors={"r_shoulder_abduction": "teal"},
    legend_labels={"r_shoulder_abduction": "Right shoulder abduction"},
).show()
```

`trial.plot_muscle_activations()` returns an interactive heatmap with one row
per muscle and time on the horizontal axis. Colour shows activation on a
fixed zero-to-one scale. Missing estimates appear as gaps. Use `names` to
focus on a set of muscles. Both anatomical column names and actuator IDs
select the same rows. Use `colorscale` to change the palette.

```python
trial.plot_muscle_activations(names=["Right vastus medialis", "Left vastus medialis"]).show()
```

`get_foot_clearance()` subtracts the fitted floor height from each sole
height in metres. For a kinematics-only trial, supply a measured
`floor_height_m`. Plot the series to check if both feet rise during motion.
A near-constant clearance on a planted sole indicates a height offset.
Changing clearance during planted contact points to the pose or its world
placement.

```python
trial.plot(trial.get_foot_clearance()).show()
```
