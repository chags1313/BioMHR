- Convert InstantHMR camera-relative poses and translations together using
  a supplied camera-to-world calibration.
- Report the clearance of each fitted sole above the floor with
  `trial.get_foot_clearance()`.
- Display full anatomical names for all 416 MyoFullBody muscle actuators
  in activation tables and heatmaps, including side and bundle. Actuator
  IDs remain available through `labels="model"` and as heatmap selectors.

See [InstantHMR placement](docs/inputs.md#instanthmr-camera-placement) for
camera conventions and notebook examples.
