# Example scripts

Run these scripts from a BioMHR checkout with the `fit,msk,viz` extras.
Install the additional `video` extra for the InstantHMR video example.
Each script accepts a destination folder and exports the results with a
data dictionary. Use `--help` for all arguments.

| Script | Input |
| --- | --- |
| [fit_mediapipe.py](../examples/fit_mediapipe.py) | One row per frame in a CSV with `time_s` and metric MediaPipe Pose world landmarks. Use `left_hip_x` or `23_x` style column prefixes, with Y and Z components. Pelvis-relative motion can use a separate XYZ world placement CSV. |
| [fit_rtmw.py](../examples/fit_rtmw.py) | Undistorted RTMW COCO-WholeBody pixels with `time_s`, X/Y columns, and a camera JSON file. Provide a BioMHR `shape.npz` or measured height to initialize shape. Use `--source rtmw3d` for an XYZ CSV and declare its units. |
| [fit_instanthmr.py](../examples/fit_instanthmr.py) | Fixed-camera video. The script estimates InstantHMR pose, scene points and ground placement with `video2msk`. |
| [fit_sam3d_body.py](../examples/fit_sam3d_body.py) | NPZ with `time_s`, `shape_params` (frames × 45), and `mhr_model_params` (frames × 204). Supply metric `world_translation_m` for world placement. |
| [fit_vicon_markers.py](../examples/fit_vicon_markers.py) | DataFrame-style CSV with `time_s` and XYZ marker columns. The defaults are millimetres and Z-up. Use `--mapping` for lab-specific aliases such as subject-specific prefixes. |

```bash
python examples/fit_mediapipe.py pose.csv results/mediapipe --mass-kg 72 --height-m 1.72
python examples/fit_rtmw.py pose2d.csv results/rtmw --shape results/mediapipe/shape.npz --camera camera.json
python examples/fit_instanthmr.py trial.mp4 results/video --mass-kg 72 --height-m 1.72
python examples/fit_sam3d_body.py sam3d.npz results/sam3d --height-m 1.72
python examples/fit_vicon_markers.py vicon.csv results/vicon --mass-kg 72 --standing
```

Mass supplied to an example also sets a body volume prior. Add
`--body-fat-fraction` to use a measured value in that prior. For
nonvideo examples, `--standing` enables dynamics once the motion is
in metric world coordinates. InstantHMR estimates this placement and
uses standing dynamics when mass is supplied. [DataFrame schemas and camera calibration](inputs.md).
