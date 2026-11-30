# Input DataFrames

Pick the row in this table that matches the data you already have. The
[example notebooks](examples.md) build these tables and display their columns
before fitting.

Compatibility follows the representation and coordinate conventions of the
data. `PoseMap` and `MarkerMap` connect external point labels to the model.
The native MHR adapter consumes identity and rig vectors in the MHR v1.0.1
layout. The named sources below provide shortcuts for common exports.

| Data you have | BioMHR entry point | Columns |
| --- | --- | --- |
| Vicon or other 3D markers | `fit_msk(df, source="markers")` | `time_s`, `LASI_x`, `LASI_y`, `LASI_z`, and one XYZ triplet per marker |
| MediaPipe Pose world landmarks | `fit_msk(df, source="mediapipe")` | `time_s`, `left_hip_x`, `left_hip_y`, `left_hip_z`, and one XYZ triplet per joint |
| RTMW 2D keypoints | `fit_msk(df, source="rtmw", camera=..., shape=...)` | `time_s`, `11_x`, `11_y`, and one XY pixel pair per joint |
| RTMW3D keypoints | `fit_msk(df, source="rtmw3d", units=...)` | `time_s`, `11_x`, `11_y`, `11_z`, and one XYZ triplet per joint |
| COCO-style or custom 2D or 3D keypoints | `fit_msk(df, source="pose", mapping=...)` | `time_s` and one XY or XYZ group per mapped joint |
| SAM 3D Body | `fit_msk(df, source="sam3d")` | `time_s`, `shape_params`, `mhr_model_params` |
| InstantHMR predictions | `fit_msk(df, source="instanthmr")` | `time_s`, `shape_params`, `mhr_params`. Add `camera_translation_m` for camera placement. |
| Raw MHR | `fit_msk(df, source="mhr")` | `time_s`, `identity_coeffs`, `model_parameters` |
| SMPL or SMPL-X vertices | `skin_from_smpl(df, converter=..., variant=...)` | `time_s`, `vertices_m` |
| Fixed-camera video | `video2msk("trial.mp4")` | Pass the video path directly. [Video fitting](video.md) |

## Motion DataFrames

Use one row per frame for the same tracked person, in chronological order.
`time_s` contains finite, strictly increasing timestamps in **seconds**.
An existing seconds column can be renamed. `MarkerMap` and `PoseMap` can
also specify its name. Convert frame numbers using the capture rate when
the sampling is regular. Use actual timestamps for variable-rate video.

```python
import pandas as pd

df = pd.read_csv("markers_wide.csv")
sample_rate_hz = 120.0  # Replace with the rate recorded for this trial.
df["time_s"] = (df["Frame"] - df["Frame"].iloc[0]) / sample_rate_hz
```

For landmarks, put each coordinate in its own numeric column. Use
`<label>_x`, `<label>_y`, and `<label>_z` for XYZ, or just X and Y for pixels.
`<label>_x_m`, `<label>_y_m`, and `<label>_z_m` are also accepted with metre units.
Optional per-landmark `_confidence`, `_score`, `_visibility`, and `_presence`
columns use values from 0 to 1. BioMHR takes the lowest supplied value for
each landmark. A landmark without a score has weight 1 when its coordinates
are finite. A missing coordinate gives it zero weight. Keep the frame's
timestamp and use `NaN` for an unavailable coordinate.

Pose frames need both hips. Marker frames need the configured pelvis
anchors. The default fit requires at least eight observations with
positive weight per marker or pose frame. Include observations across the
torso and the limbs you want to fit.

## Vicon and other marker sets

This is the beginning of a wide Z-up marker table in millimetres. The
remaining markers continue across the same rows.

| `time_s` | `LASI_x` | `LASI_y` | `LASI_z` | `RASI_x` | `RASI_y` | `RASI_z` |
| --- | --- | --- | --- | --- | --- | --- |
| 0.000000 | 94.2 | -28.7 | 1012.5 | -91.7 | -29.4 | 1011.8 |
| 0.008333 | 94.4 | -28.9 | 1012.3 | -91.6 | -29.6 | 1011.6 |

```python
import biomhr as bio

trial = bio.fit_msk(marker_df, source="markers", units="mm", up_axis="Z")
```

The built-in 30-marker set has `C7`, `CLAV`, `STRN`, and `T10`, plus
left and right versions of `ANK`, `ASI`, `BHD`, `ELB`, `FHD`, `FIN`,
`HEE`, `KNE`, `PSI`, `SHO`, `TOE`, `WRA`, and `WRB`. The default
pelvis anchors are `LASI`, `RASI`, `LPSI`, and `RPSI`. Use `MarkerMap`
for subject prefixes, lab-specific labels, or surface attachments.
For CSVs with separate marker-label and XYZ header rows, join those
headers into names such as `LASI_x` before calling BioMHR. Use the units
and vertical axis of your export. The API defaults are metres and Y up.
[Vicon notebook](../examples/fit_vicon_markers.ipynb).

## MediaPipe Pose

Use `pose_world_landmarks` from the Python Pose Landmarker. These XYZ
coordinates are in metres with the origin between the hips. Keep the
samples for one person and flatten each frame into one row. [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python).

| `time_s` | `left_hip_x` | `left_hip_y` | `left_hip_z` | `left_hip_visibility` |
| --- | --- | --- | --- | --- |
| 0.000000 | 0.096 | 0.002 | 0.005 | 0.99 |
| 0.033333 | 0.095 | 0.001 | 0.007 | 0.98 |

Include the same coordinate columns for `right_hip`, both shoulders,
elbows, wrists, knees, ankles, and any available toe landmarks.
MediaPipe's zero-based indices also work. For example, `23_x` is an alias
for `left_hip_x` and `24_x` is an alias for `right_hip_x`.

For observations with X right, Y down, and Z forward, rotate the axes to
Y up as shown here. Choose the rotation that matches your export.

```python
mapping = bio.PoseMap(axes=[[1, 0, 0], [0, -1, 0], [0, 0, -1]])
trial = bio.fit_msk(mediapipe_df, source="mediapipe", coordinate_frame="root", mapping=mapping)
```

The notebook shows how to flatten landmark objects and how to associate a
world trajectory with the pelvis-relative frames for dynamics.
[MediaPipe notebook](../examples/fit_mediapipe.ipynb).

## RTMW and RTMW3D

For RTMW, use undistorted XY pixel coordinates in the same image
coordinate system as `Camera.intrinsics`. The example uses COCO-WholeBody
indices `11` for the left hip and `12` for the right hip. The named
prefixes `left_hip` and `right_hip` also work.

| `time_s` | `11_x` | `11_y` | `11_score` | `12_x` | `12_y` | `12_score` |
| --- | --- | --- | --- | --- | --- | --- |
| 0.000000 | 342.1 | 261.4 | 0.99 | 297.9 | 260.7 | 0.98 |
| 0.033333 | 342.6 | 261.6 | 0.98 | 298.3 | 260.8 | 0.98 |

For RTMW3D, add the Z component for every supplied joint. Declare the
units from the estimator output with `units="m"`, `"cm"`, `"mm"`, or
`"relative"`. The default coordinate frame is `"camera"`. Use
`coordinate_frame="root"` for pelvis-relative observations.

| `time_s` | `11_x` | `11_y` | `11_z` | `12_x` | `12_y` | `12_z` |
| --- | --- | --- | --- | --- | --- | --- |
| 0.000000 | 96.0 | 52.0 | 3105.0 | -94.0 | 50.0 | 3101.0 |
| 0.033333 | 98.0 | 53.0 | 3106.0 | -92.0 | 53.0 | 3103.0 |

The 3D example is in millimetres. For both formats, include joints
beyond the hips. MMPose instance predictions provide coordinate
arrays and per-keypoint scores, which the notebook flattens into
these columns. [RTMW notebook](../examples/fit_rtmw.ipynb).
[MMPose inference outputs](https://mmpose.readthedocs.io/en/latest/user_guides/inference.html).

## Native mesh parameters

Native predictions use array-valued cells. Each value is a one-dimensional
numeric array or list for one frame. Keep the full vector in a single cell.

Use `source="mhr"` for any predictor that exports the same identity and
ordered rig parameters as the MHR v1.0.1 checkpoint. Rename the columns to
`identity_coeffs` and `model_parameters` as needed. The rig vector includes
the model's pose and scale controls. For ground-referenced dynamics, apply
the appropriate world placement and units for the original predictor.

| Source | Identity vector, shape `(45,)` | Native rig vector, shape `(204,)` | Placement |
| --- | --- | --- | --- |
| `sam3d` | `shape_params` | `mhr_model_params` | Pass calibrated translation separately as `world_translation_m`. |
| `instanthmr` | `shape_params` | `mhr_params` | `camera_translation_m` with shape `(3,)` when using `coordinate_frame="camera"`. |
| `mhr` | `identity_coeffs` | `model_parameters` | Pass calibrated translation separately as `world_translation_m`. |

For example, a SAM 3D Body export packed into an NPZ can be loaded as follows.
Each NPZ array has one row per frame.

```python
import numpy as np

with np.load("sam3d_track.npz", allow_pickle=False) as data:
    df = pd.DataFrame({
        "time_s": data["time_s"],                          # (frames,)
        "shape_params": list(data["shape_params"]),       # (frames, 45)
        "mhr_model_params": list(data["mhr_model_params"]),  # (frames, 204)
    })

print(df.columns.tolist())
print(df.loc[df.index[0], "shape_params"].shape)  # (45,)
trial = bio.fit_msk(df, source="sam3d", coordinate_frame="root")
```

For an export in CSV, deserialize any JSON-encoded vectors before fitting.
`skin_fit_shape` takes a median identity and static rig configuration from
finite rows. Include the rig vector during shape calibration when the predictor
provides segment scales. An optional `confidence` column excludes rows
with a nonpositive or missing score from native shape calibration.
Motion fitting requires the full rig vector and `time_s`. For untracked
frames, keep the vector width and fill its entries with `NaN`.

The notebooks show the actual vector cells, their shapes, and how to
fit the respective sources. [SAM 3D Body](../examples/fit_sam3d_body.ipynb).
[InstantHMR](../examples/fit_instanthmr.ipynb).
[Raw MHR quickstart](../examples/quickstart.ipynb).

### InstantHMR camera placement

Store each raw `person.cam_trans` vector in the `camera_translation_m`
column. It uses metres with camera X right, Y down, and Z forward.
`coordinate_frame="camera"` applies the camera transform to both the MHR
pose and the root translation. [InstantHMR Python outputs](https://github.com/Naturalpad-studio/InstantHMR).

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

Camera-relative kinematics can omit the extrinsics. Use calibrated
camera-to-world placement for dynamics. The argument `world_translation_m`
is reserved for a root trajectory already expressed in the chosen world
axes. Pass it with `coordinate_frame="world"` instead of the camera path.
`video2msk` can estimate placement for a fixed-camera clip. [Video fitting](video.md).

## SMPL and SMPL-X meshes

The DataFrame has two columns. Each `vertices_m` cell holds a finite
`(vertices, 3)` array of XYZ coordinates in metres, in the original
model's vertex order. Use 6,890 vertices for SMPL and 10,475 for SMPL-X.

| `time_s` | `vertices_m` cell shape for SMPL | `vertices_m` cell shape for SMPL-X |
| --- | --- | --- |
| 0.000000 | `(6890, 3)` | `(10475, 3)` |
| 0.033333 | `(6890, 3)` | `(10475, 3)` |

```python
mesh_df = pd.DataFrame({"time_s": time_s, "vertices_m": list(vertices_m)})
skin = bio.skin_from_smpl(mesh_df, converter=converter, variant="smplx")
trial = bio.fit_msk(skin)
```

Initialize Meta's LOD 1 MHR converter with the matching SMPL or SMPL-X model
and its assets. For dynamics, pass a separately calibrated root trajectory
and world axes to `skin_from_smpl`. [SMPL notebook](../examples/fit_smpl.ipynb).
[Meta's conversion tool](https://github.com/facebookresearch/MHR/tree/main/tools/mhr_smpl_conversion).

## Marker and pose mappings

A map translates each input column prefix to a built-in label or MHR joint.
For example, the following table uses lab labels and a timestamp column
named `seconds`.

| `seconds` | `PelvisLeft_x` | `PelvisLeft_y` | `PelvisLeft_z` |
| --- | --- | --- | --- |
| 0.000000 | 94.2 | -28.7 | 1012.5 |
| 0.008333 | 94.4 | -28.9 | 1012.3 |

```python
mapping = bio.MarkerMap(
    names={"PelvisLeft": "LASI", "PelvisRight": "RASI"},
    time_column="seconds",
    units="mm",
)
skin = bio.skin_fit_markers(marker_df, mapping=mapping, up_axis="Z")
```

When your lab uses a different marker location, register a
`SurfaceAttachment` on the neutral MHR mesh. Its weights correspond to
the face's three vertices in their original order. Choose the face and
weights for your lab's marker location.

```python
attachment = bio.SurfaceAttachment(face=123, barycentric=(0.2, 0.3, 0.5))
mapping = bio.MarkerMap(
    names={"LabMarker": "scapula_left"},
    attachments={"scapula_left": attachment},
    units="mm",
)
```

For a custom pose export, name your observed hips and joints explicitly.
For example, `HipL_x`, `HipL_y`, and `HipL_z` share the prefix `HipL`.
The following call also expects `HipR` and additional observed joints from
the mapping for a valid frame.

```python
pose_mapping = bio.PoseMap(
    names={
        "HipL": "left_hip", "HipR": "right_hip",
        "ShoulderL": "left_shoulder", "ShoulderR": "right_shoulder",
        "ElbowL": "left_elbow", "ElbowR": "right_elbow",
        "KneeL": "left_knee", "KneeR": "right_knee",
    },
    time_column="seconds",
    units="m",
)
trial = bio.fit_msk(pose_df, source="pose", mapping=pose_mapping)
```

Pose targets can also name exact MHR rig nodes. A proper 3×3 rotation in
`axes` maps input XYZ into the fitting axes. A mapping can be stored as
JSON with the same fields and optional `"version": 1`.

### COCO-style keypoints

For a COCO 17-keypoint export, map joints 5 through 16 to the shoulders,
elbows, wrists, hips, knees, and ankles. This omits facial landmarks from
the body fit. With undistorted pixels, use columns such as `5_x`, `5_y`,
and optional `5_score`, alongside `time_s`. Pass the calibrated camera
and a fitted shape or a standing height.

```python
labels = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
mapping = bio.PoseMap(
    names={str(index): label for index, label in enumerate(labels, start=5)},
    units="px",
    coordinate_frame="camera",
)
trial = bio.fit_msk(coco_df, source="pose", mapping=mapping, camera=camera, shape=shape)
```

For XYZ exports, add each joint's Z column and set `units` and
`coordinate_frame` to describe the supplied 3D positions. Apply the
indices defined in your estimator's schema when it uses another order.

## Coordinate frames

Use `up_axis="Y"` or `"Z"` to identify the gravity-aligned vertical axis.
For landmark inputs, choose the frame that describes their placement.

| `coordinate_frame` | When to use it | Placement |
| --- | --- | --- |
| `"world"` | Calibrated XYZ marker or joint positions | Keep the positions in your metric world coordinates. |
| `"root"` | Pelvis-relative joints or native poses | For a moving root, supply time-aligned `world_translation_m` in metric world axes. Align the joint axes first. |
| `"camera"` | XYZ joints or InstantHMR translation in camera axes, or 2D pixels | Supply a `Camera` with extrinsics for calibrated world placement. Pixels always need intrinsics. |

A world translation can be a constant XYZ vector or an array with
shape `(frames, 3)`. For SAM 3D Body, raw MHR, and SMPL/SMPL-X, use
`coordinate_frame="world"` with `world_translation_m` for calibrated
placement. Relative units and unplaced inputs support kinematics.
Dynamics require metric gravity-aligned motion, participant mass, and a
ground model.

### Calibrated 2D fitting

```python
camera = bio.Camera(
    intrinsics=K,
    world_rotation=R_camera_to_world,
    world_translation_m=camera_origin_world_m,
)
trial = bio.fit_msk(rtmw_df, source="rtmw", shape=shape, camera=camera)
```

`K` is the 3×3 pinhole intrinsic matrix in pixels. Use a fitted `shape` or
pass measured `height_m` to initialize the reference body. For camera-relative
kinematics, supply only `intrinsics`. When calibration uses
`x_camera = R @ x_world + t`, pass `R.T` and `-R.T @ t` as the camera's
world rotation and origin. Monocular depth depends on image coverage,
keypoint quality, and calibrated body scale.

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
