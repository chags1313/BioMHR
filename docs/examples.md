# Example notebooks

Open a notebook in Jupyter or Colab. Each notebook shows the input
DataFrame, explains the required columns and units, and shows how to
pass the table to BioMHR.

| Notebook | Starts from | DataFrame preview |
| --- | --- | --- |
| [Vicon markers](../examples/fit_vicon_markers.ipynb) | 3D marker tracks in lab units | `time_s`, `LASI_x`, `LASI_y`, `LASI_z` and other marker triplets. Includes a lab-specific `MarkerMap`. |
| [MediaPipe Pose](../examples/fit_mediapipe.ipynb) | Pose Landmarker world landmarks | `left_hip_x`, `left_hip_y`, `left_hip_z`, and visibility or presence. Includes the conversion from landmark objects. |
| [RTMW and RTMW3D](../examples/fit_rtmw.ipynb) | COCO-WholeBody keypoints and scores | `11_x`, `11_y`, `11_score` for pixels, plus `11_z` for 3D. Includes camera and scale settings. |
| [InstantHMR and video](../examples/fit_instanthmr.ipynb) | Native InstantHMR predictions or a video path | `shape_params`, `mhr_params`, `camera_translation_m`, and an optional `video2msk` run. |
| [SAM 3D Body](../examples/fit_sam3d_body.ipynb) | Selected predictions or packed NPZ arrays | `shape_params` and `mhr_model_params` with one vector per cell. |
| [SMPL and SMPL-X](../examples/fit_smpl.ipynb) | XYZ vertices in metres | One `vertices_m` array per frame. Bring the model assets and initialized Meta converter for the fit. |
| [Raw MHR quickstart](../examples/quickstart.ipynb) | A synthetic native MHR trial with a held load | `identity_coeffs` and `model_parameters`, followed by kinematics, dynamics, and renders. |

The fitting demos use synthetic trajectories and the public MHR reference
model. To use your own data, replace the example arrays or set the input
path where the notebook shows the file loader. The optional video run
uses your own clip. The SMPL and SMPL-X fit uses vertices from your model.

Install BioMHR in the notebook's Python environment with the `fit`, `msk`,
and `viz` extras. Add `video` for the optional InstantHMR video run.

```python
%pip install "biomhr[fit,msk,viz] @ git+https://github.com/chags1313/BioMHR.git"
```

The first fit downloads the public MHR checkpoint. Set
`BIOMHR_MODEL_PATH` to use a local copy. For units, placement, and
additional mapping options, see the [input guide](inputs.md). Use
`trial.export("results/trial")` to save the [named outputs](outputs.md).
