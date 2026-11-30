# Exported outputs and data dictionary

```python
files = trial.export("results/participant_trial")
angles = trial.get_joint_angles(labels="full")
forces = trial.get_tendon_forces(labels="full")
volume_l = trial.get_body_volume()
```

The CSVs use readable names by default. Use `labels="model"` to write the
original IDs. `outputs.json` records the actual CSV header, readable name,
original ID, units, and definition of each table. Rows with unavailable
time-series values are kept, with blank CSV cells and `NaN` in the numeric
arrays. `time_s` follows the source timeline. `tracking.csv` reports fit
availability and includes detection confidence on video trials.

The underlying arrays are saved alongside the tables. `bio.load_trial()` can
read the export directory directly. Use `restore_model=True` for outputs
that recompute from the live MuJoCo model, including the participant COM.
For the smaller set of portable result arrays, use `trial.save()`.

## Clinical joint coordinates

The rows below apply on both sides. Prefix the ID with `l_` or `r_`, for
example `r_shoulder_abduction`. `trial.angles.conventions` and
`outputs.json` include the corresponding reference coordinate, its sign,
offset and anatomical plane.

| ID without side | Definition and positive direction |
| --- | --- |
| `shoulder_flexion` | Humerothoracic flexion |
| `shoulder_abduction` | Humerothoracic abduction |
| `shoulder_internal_rotation` | Humerothoracic internal rotation |
| `elbow_flexion` | Elbow flexion |
| `elbow_supination` | Radioulnar supination, referenced to the native pronation/supination coordinate minus 90° |
| `wrist_flexion` | Flexion of the hand relative to the radius |
| `wrist_radial_deviation` | Deviation toward the radius |
| `hip_flexion` | Femur flexion relative to the pelvis |
| `hip_abduction` | Femur abduction |
| `hip_internal_rotation` | Femoral internal rotation |
| `knee_flexion` | Flexion using the coupled anatomical knee coordinate |
| `ankle_dorsiflexion` | Talus dorsiflexion relative to the tibia |
| `ankle_inversion` | Calcaneal inversion relative to the talus |

## Files

| Output file | Quantity | Units |
| --- | --- | --- |
| `clinical_joint_angles.csv` | The 26 bilateral anatomical angles above | deg |
| `joint_angular_velocities.csv` | Signed derivative of clinical angles | deg/s |
| `joint_angular_accelerations.csv` | Second derivative of clinical angles | deg/s² |
| `joint_angular_speeds.csv` | Magnitude of each clinical angular velocity | deg/s |
| `joint_range_of_motion.csv` | Minimum, maximum and range over valid samples, one row per clinical angle | deg |
| `model_coordinates.csv` | Scalar MyoFullBody joint coordinates, with model-specific directions and reference positions | deg for hinges, m for slides |
| `segment_positions.csv` | XYZ position of each anatomical model body origin | m |
| `segment_position_error.csv` | Separation between the fitted body origin and the target skin rig origin | m |
| `segment_orientation_error.csv` | Angular distance between fitted and target segment frames | deg |
| `fitted_markers.csv` | XYZ coordinates of virtual skin markers | m |
| `center_of_mass.csv` | XYZ centre of mass of the participant model | m |
| `body_measurements.csv` | Body volume, stature, bilateral segment lengths and girths, waist, hip and chest circumference, and waist-to-hip ratio | L, cm, ratio |
| `tracking.csv` | Availability by stage and person detector confidence when available | boolean, fraction |
| `joint_loads.csv` | Net generalized force or torque in each reported MyoFullBody coordinate | N or N·m |
| `joint_moments.csv` | Rotational columns of the net generalized loads | N·m |
| `passive_joint_loads.csv` | Generalized load from model passive elements | N or N·m |
| `joint_power.csv` | Generalized load times coordinate velocity | W |
| `joint_work.csv` | Positive and signed negative power integrals, reset at each valid run | J |
| `ground_reaction_forces.csv` | XYZ contact force for each foot or supplied plate | N |
| `center_of_pressure.csv` | XYZ point of application of each reported ground wrench | m |
| `foot_clearance.csv` | Right and left sole heights above the estimated or supplied floor | m |
| `root_residual.csv` | Remaining root wrench. Force uses MuJoCo Z-up axes and generalized moment uses root-local axes | N or N·m |
| `payload_forces.csv` | XYZ forces at attached masses, in input load order | N |
| `payload_positions.csv` | World XYZ centre of each attached mass, in input load order | m |
| `muscle_activations.csv` | Estimated activation of every recruited muscle, indexed by actuator | fraction |
| `tendon_forces.csv` | Model musculotendon tension by actuator | N |
| `musculotendon_lengths.csv` | Length of the tendon path from origin to insertion | m |
| `reserve_loads.csv` | Generalized demand left to reserves after recruitment | N or N·m |
| `scene.npz`, `biomhr_scene.ply` | Video point cloud, candidate plane equations, camera placement and the selected floor | m, RGB, zero-based IDs |

Dynamics tables require a dynamics fit. The recruitment tables require
`compute="muscles"`. Set `dynamics_options={"return_moment_arms": True}`
to save the moment-arm array in `dynamics.npz`, ordered by time, muscle,
then MyoFullBody coordinate. Moment arms give the signed generalized load per
unit of tensile force. Optional data and their availability are described in
`outputs.json`. All model mesh, rig and solver arrays remain in the portable
`skin.npz`, `skeleton.npz`, `shape.npz`, `angles.npz` and `dynamics.npz` files.

The [full muscle catalog](../src/biomhr/assets/myofullbody_muscle_names.json)
maps all 416 MyoFullBody actuator IDs to anatomical names, sides and bundles.
The same labels are available from activation, force and length getters.
Coordinate loads use the MyoFullBody reference axes. The clinical angle
catalog above applies to the separate clinical kinematic tables.
