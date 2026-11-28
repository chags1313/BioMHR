# Results and conventions

Trials return synchronized time-indexed pandas tables. Time is in seconds.
Units are stored in `DataFrame.attrs["units"]`. Samples with unavailable data
are represented by `NaN`. Keep quality fields alongside exported results.

| Output | Trial method |
| --- | --- |
| Clinical angles, rates, and range of motion | `get_joint_angles`, `get_joint_angular_velocities`, `get_joint_accelerations`, `get_joint_speeds`, `get_range_of_motion` |
| Scalar MuJoCo joint coordinates | `get_model_coordinates` |
| Anatomical segment origins and participant COM | `get_segment_positions`, `get_center_of_mass` |
| Net generalized joint moments, loads, power and work | `get_joint_moments`, `get_joint_loads`, `get_joint_power`, `get_joint_work` |
| Ground forces and centres of pressure | `get_grf`, `get_center_of_pressure` |
| Muscle activations, tendon forces and lengths | `get_muscle_activations`, `get_tendon_forces`, `get_musculotendon_lengths` |
| Moment arms and reserve loads | `get_moment_arms`, `get_reserve_loads` |
| Skin measurements | `get_body_measurements` |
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

## Dynamics and recruitment

BioMHR runs inverse dynamics on prescribed MuJoCo kinematics. It incorporates
ground wrenches and external loads, then solves constrained static recruitment
with the MyoFullBody muscle force–length and force–velocity relationships,
passive tension, and reserve loads. Tendons are rigid and strength is
population-generic. The model exposes 416 muscle actuators. Actuators spanning
prescribed digit joints can have unavailable activations and tendon forces
because the motion cannot identify grip loading.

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

## Anthropometry

`shape.get_body_measurements()`, `skin.get_body_measurements()`, and
`trial.get_body_measurements()` use a neutral mesh by default. Set `frame` on
a posed skin or trial for a frame-specific measurement. The table includes
height, waist, hip, and chest circumference, waist-to-hip ratio, and bilateral
upper-arm, forearm, thigh, and shank lengths and girths.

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
