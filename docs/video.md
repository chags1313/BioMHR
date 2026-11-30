# Video fitting

Install the video, dynamics and plotting extras.

```bash
python -m pip install "biomhr[video,msk,viz] @ git+https://github.com/chags1313/BioMHR.git"
```

```python
import biomhr as bio

trial = bio.video2msk(
    "trial.mp4",
    mass_kg=72,
    height_m=1.72,
    options=bio.VideoOptions(fps=15, scene_frames=7, subject_x=0.5),
    loads=[bio.AttachedMass("hand_r", mass_kg=3)],
)
trial.scene.plot().show()
trial.export("results/trial")
```

The [InstantHMR notebook](../examples/fit_instanthmr.ipynb) shows both the
video workflow and the DataFrame layout for existing InstantHMR predictions.

`video2msk` tracks a participant with YOLOX-Nano and InstantHMR and decodes
the resulting pose and identity through BioMHR’s MHR fit. The default uses a
participant mass for standing dynamics and muscle recruitment when supplied.
Choose `compute="kinematics"` for motion only. Use `ground=` to provide
measured wrenches or `dynamics_options` to supply known contacts or a floor height.
An attached load is passed separately from participant mass.

## Scene and floor estimation

The default samples seven frames across the clip with a reproducible seed. An
indoor metric Depth Anything V2 Small model predicts depth. The reconstruction
masks detected people, combines consistent background depths, and fits major
plane candidates. Visible, slow heel and forefoot contacts help select a floor.
With weak scene support, placement uses the level-camera and sole-based fallback.
The chosen scene floor is at Y = 0. Use a fixed camera and include several
seconds with visible planted feet. Set `scene_frames=0` for sole-based placement
alone and provide `focal_length_px` for a calibrated focal length at source
resolution. The reconstruction describes the surfaces visible to the camera.

![Side view of depth plane points above the fitted sole contacts and a render of the squat with two ground force arrows](figures/floor-placement.webp)

In this squat, the depth planes disagreed with the sole heights, so BioMHR
placed the model using a level camera and the recurring sole contacts. The
teal arrows show estimated ground reaction forces at the centres of pressure.

Inspect `trial.scene.quality` for floor source, candidate scores and depth
scale. `trial.scene.plot()` shows the colored cloud and contact observations.
`trial.scene.planes_world` stores rows `[nx, ny, nz, d]` for
`n @ position + d = 0`. `floor_plane_id` indexes that array. Unassigned
points have `plane_id=-1`. `trial.scene.export_ply("scene.ply")` writes
the point cloud in the same Y-up world as the fitted trial.

## Video model assets and offline use

`bio.download_video_models()` obtains the pinned
[BioMHR model bundle](https://github.com/chags1313/BioMHR/releases/tag/video-models-v1)
from GitHub Releases, verifies SHA-256 for every model and retains the
upstream license files. Its path is
`~/.cache/biomhr/video-models-v1` with the default configuration. The first
download is about 232 MB. InstantHMR medium-commercial is distributed
under the SAM License as supplied by its authors. Metric Depth Anything V2
Small and YOLOX-Nano are distributed under Apache 2.0. The release archive
includes the terms and notices.

After provisioning the models, pass their local directory with `models_dir`.
Use `bio.configure(model_path=...)` for a local Meta MHR checkpoint. The
runtime loads ONNX files and the local depth checkpoint without making
Hugging Face requests. `download_mhr()` fetches the MHR reference asset from
Meta’s GitHub release if needed.

```python
model_dir = bio.download_video_models()
bio.download_mhr()
trial = bio.video2msk("trial.mp4", models_dir=model_dir, mass_kg=72)
```

On CPU the inference uses ONNX Runtime. For CUDA, install a compatible
`onnxruntime-gpu` build in place of the CPU ONNX Runtime wheel and use PyTorch
with CUDA. `VideoOptions(device="auto")` uses available CUDA providers.
The `device` argument in `bio.configure()` controls MHR skin decoding separately.
