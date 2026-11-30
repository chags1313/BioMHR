# Inputs

## Motion DataFrames

Pass a pandas DataFrame with one row per frame, a strictly increasing seconds
column, and one set of coordinate columns per observed point. The default
timestamp is `time_s`. Use `<label>_x`, `<label>_y`, and `<label>_z` for
3D observations, or the first two for pixels. For metres, `_x_m`, `_y_m`, and
`_z_m` are also accepted. Supply any combination of `<label>_confidence`,
`<label>_score`, `<label>_visibility`, and `<label>_presence` on a 0–1 scale.
Rows with missing coordinates have zero weight for that point.

| Source | Labels and coordinates |
| --- | --- |
| `markers` | The 30-marker layout below, metric XYZ. |
| `mediapipe` | MediaPipe Pose canonical names or integer indices as column prefixes. Use the metric 3D world-landmark predictions. By default these are treated as pelvis-relative. |
| `rtmw` | RTMW COCO-WholeBody names or zero-based indices, undistorted XY pixels by default. |
| `rtmw3d` | COCO-WholeBody names or zero-based indices, XYZ. Declare `units="m"`, `"cm"`, `"mm"`, or `"relative"` based on the estimator output. |
| `pose` | Identified 2D or 3D pose observations with a `PoseMap` to known joints. |

The built-in marker set includes C7, CLAV, STRN, T10, and the left and right
versions of ANK, ASI, BHD, ELB, FHD, FIN, HEE, KNE, PSI, SHO, TOE, WRA, and WRB
(for example, LANK and RANK). The default pelvis anchors are LASI, RASI, LPSI,
and RPSI. Joint inputs use the left and right hips as anchors and fit
observed body joints and supported hand bases.

The built-in marker locations are virtual anatomical landmarks on the public
MHR reference skin. Use surface attachments to match a lab-specific protocol.

Use `up_axis="Y"` or `"Z"` to specify the gravity-aligned world up axis. A
`coordinate_frame="world"` declares calibrated world placement.
`coordinate_frame="root"` keeps root-relative movement. To recover metric
translation, provide `world_translation_m` as a 3-vector or one XYZ vector per
frame. For metric camera-frame coordinates, pass a `Camera` with known
camera-to-world extrinsics. Relative 3D inputs can support kinematic analysis.

## Participant shape

Calibrate once, then reuse the shape across trials for that participant.

```python
shape = bio.skin_fit_shape(calibration_markers_df)
trial = bio.fit_msk(marker_df, shape=shape)
another = bio.fit_msk(other_marker_df, shape=shape, calibration=trial.calibration)
```

Native MHR predictors also support shape calibration. Use one row per selected
calibration image in a DataFrame. `height_m` optionally scales the neutral
mesh to a measured standing height.

### Use participant mass to constrain volume

```python
volume = bio.VolumeConstraint.from_mass(
    participant_mass_kg, body_fat_fraction=measured_fat_fraction,
)
shape = bio.skin_fit_shape(
    calibration_df, source="mediapipe", height_m=standing_height_m,
    volume_constraint=volume,
)
trial = bio.fit_msk(pose_df, source="mediapipe", shape=shape)
```

The same `height_m` and `volume_constraint` keywords work in `fit_msk`.
Use `bio.constrain_body_volume(shape, volume)` to refine a saved neutral
shape. The objective brings the closed MHR mesh volume toward the target
using bounded identity changes and a prior on the original identity.
It holds the calibrated standing height, or the initial fitted height when
measured stature is unavailable. The static rig scale parameters retain
their fitted values. `shape.quality["volume_constraint"]` records the
method, target, initial and fitted volumes, and residual.

For RTMW pixels, supply a calibrated camera and a fitted shape or measured
height. With measured height and no fitted shape, BioMHR initializes the
reference MHR mesh and applies the optional volume prior before fitting pose.

The default mass conversion follows Siri's two-compartment model. For
body mass `m` in kg and fat mass fraction `f`, the target in m³ is
`m * (f / 900 + (1 - f) / 1100)`. The densities are in kg/m³. Supply a
measured fat fraction or a measured `density_kg_m3` when available.
With mass alone, BioMHR uses an explicit 25% reference fraction. You can
instead supply measured `height_m`, `age_years`, and `sex` to select
Deurenberg's adult equation, with fat percentage
`1.20 * BMI + 0.23 * age_years - 10.8 * male - 5.4`. The adult equation's
`male` term is 1 for `sex="male"` and 0 for `sex="female"`. Use
`bio.VolumeConstraint(volume_m3=...)` for a supplied target volume.
The default 6% relative scale is the strength of the soft constraint.
These options estimate a geometric shape prior for the fit.

Use the participant's mass in `fit_msk(mass_kg=...)` for inertial scaling
in a separate step. Pass dumbbells and other payloads through `loads`.
[Siri, 1961](https://pubmed.ncbi.nlm.nih.gov/8286893/)
and [Deurenberg et al., 1991](https://doi.org/10.1079/BJN19910073).

### Native mesh parameters

| Source | Identity vector, 45 entries | Native rig vector, 204 entries |
| --- | --- | --- |
| `sam3d` | `shape_params` | `mhr_model_params` |
| `instanthmr` | `shape_params` | `mhr_params` |
| `mhr` | `identity_coeffs` | `model_parameters` |

`skin_fit_shape` takes a median identity and static rig configuration from
finite rows. Include the rig vector when the predictor provides segment scales.
`skin_fit_pose` needs the full rig vector and a `time_s` column. Native poses
retain the MHR root and hand coordinates in those vectors. To use native
predictions for dynamics, place the roots in a metric gravity-aligned world
frame and set `coordinate_frame="world"` with the external placement in
`world_translation_m`.

### InstantHMR camera placement

Store each raw `person.cam_trans` vector in the `camera_translation_m`
column. It uses metres and camera axes with X right, Y down, and Z forward.
Use `coordinate_frame="camera"` to apply the camera transform to both
the pose and its translation. [InstantHMR coordinate conventions](https://github.com/Naturalpad-studio/InstantHMR)

```python
camera = bio.Camera(
    intrinsics=K,
    world_rotation=R_camera_to_world,
    world_translation_m=camera_origin_world_m,
)
trial = bio.fit_msk(
    poses,
    source="instanthmr",
    coordinate_frame="camera",
    camera=camera,
    up_axis="Y",
    mass_kg=participant_mass_kg,
    ground="standing",
)
```

`R_camera_to_world` maps the camera axes into the world frame selected by
`up_axis`. If your calibration supplies a world-to-camera transform
`x_camera = R @ x_world + t`, use `R.T` and `-R.T @ t` for the camera's
world rotation and origin. Camera-relative kinematics can omit the
extrinsics.

For a fixed, level camera, the Y-up axes can be aligned by multiplying the
raw translation by `[1, -1, -1]`. Pass that converted translation through
`world_translation_m` with `coordinate_frame="world"` and `up_axis="Y"`.
For a pitched or rolled camera, use the calibrated transform above.

For SMPL or SMPL-X, supply `time_s` and `vertices_m` and pass Meta's initialized
LOD 1 [MHR conversion tool](https://github.com/facebookresearch/MHR/tree/main/tools/mhr_smpl_conversion).
Use the converter instance for your SMPL variant and supply its model assets.

```python
skin = bio.skin_from_smpl(smpl_df, converter=converter, variant="smpl")
trial = bio.fit_msk(skin)
```

## Marker and pose mappings

A map translates DataFrame column prefixes to MHR labels. To place an arbitrary
marker on the MHR mesh, register its face, barycentric coordinates, and
optional normal offset in metres. The three barycentric weights correspond
to the vertices of the reference face in order.

```python
mapping = bio.MarkerMap(
    names={"PelvisLeft": "LASI", "PelvisRight": "RASI", "LabMarker": "scapula_left"},
    attachments={"scapula_left": bio.SurfaceAttachment(face=123, barycentric=(0.2, 0.3, 0.5))},
    time_column="seconds",
    units="mm",
)
skin = bio.skin_fit_markers(marker_df, mapping=mapping)
```

Use `PoseMap(names={...})` for custom pose labels, with standard targets such
as `right_hip`, `right_elbow`, or an exact node name on the MHR rig. A proper
3×3 rotation in `axes` maps input XYZ into the fitting axes. You can also pass
a JSON file with the same fields and optional `"version": 1`.

## Calibrated 2D fitting

```python
camera = bio.Camera(intrinsics=K, world_rotation=camera_to_world_R,
                    world_translation_m=camera_to_world_t)
trial = bio.fit_msk(rtmw_df, source="rtmw", shape=shape, camera=camera)
```

`K` is the pinhole calibration in pixels for the undistorted coordinates. The
rotation and translation map camera XYZ into world axes. Omit both for
camera-relative kinematics. Monocular reconstruction estimates depth from
the calibrated shape and pose, so depth and dynamics depend on image quality,
coverage, and body-scale calibration.

## Ground and external loads

Use `ground="standing"` for an estimate with foot contact on a level floor.
BioMHR fits one height to a sustained band of low, slow sole skin patches.
In each frame, the solver distributes force over the heel and forefoot
patches near that plane. Their vertical force-weighted average defines each
foot's centre of pressure. Joint kinematics alone can yield multiple valid
left–right force distributions.

Set `dynamics_options={"floor_height_m": height}` for a measured floor height,
and `contact_tolerance_m` to set the distance used to infer contact (default
0.02 m). A boolean frame × [right, left] `contact_mask` supplies known foot
support in place of that distance check. The mask also selects which feet
contribute to the floor estimate. The dynamics quality report includes
`floor_height_source`, `ground_contact_source`, and the number of frames
without estimated contact.

For measured data, pass each plate or contact through `ground` as an
`AppliedWrench` with a `ground_label`. Use forces in newtons, points in metres,
and any free moment in N·m, in the input world axes. Specify the moment about
the provided point of application.

```python
support = bio.AppliedWrench("calcn_r", right_force_n, right_cop_m,
                            torque_nm=right_free_moment_nm, ground_label="right")
trial = bio.fit_msk(marker_df, mass_kg=72.0, ground=[support],
                    compute="dynamics")
```

With measured wrenches, `dynamics_options={"floor_height_m": height}`
records the floor for rendering.

Use `ground="none"` for an unsupported trial. For a held object, supply
`AttachedMass` in `loads` to include weight and translational inertia.
`center_m` is the object's centre in the named body frame. With an anatomical
body alias such as `hand_r`, the coordinates use that segment's anatomical
frame. An `AppliedWrench` in `loads` can represent other measured load forces
and couples.
