# BioMHR 0.5.0

- Fit fixed-camera video with InstantHMR, metric depth, and sole-guided floor selection.
- Load a pinned [video-model bundle](https://github.com/chags1313/BioMHR/releases/tag/video-models-v1)
  from this repository or use the files offline.
- Constrain the fitted MHR shape using body mass and measure closed skin volume.
- Export readable biomechanical tables, native arrays, and a data dictionary with units.
- Use the example scripts for MediaPipe, RTMW, InstantHMR, SAM 3D Body, and Vicon markers.

```bash
python -m pip install "biomhr[video,msk,viz] @ https://github.com/chags1313/BioMHR/releases/download/v0.5.0/biomhr-0.5.0-py3-none-any.whl"
```
