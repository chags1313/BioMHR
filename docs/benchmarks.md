# BioMHR fit benchmarks

All six fits use the same synthetic 30-frame motion at 30 Hz with a shared reference shape. The three inputs are metric 3D pose keypoints (12 COCO-style body landmarks), metric 3D markers (the stock 30-marker set), and native MHR parameters. The Python script creates the inputs from the reference rig.

**Skin only** produces the posed MHR surface and rig. **Full MSK** uses `fit_msk(compute="muscles")` to produce that skin fit, calibrate and fit MyoFullBody, and run clinical kinematics, inverse dynamics, standing ground-force estimation, and muscle recruitment. Each full fit calibrates its skeleton. The reference shape is supplied to every fit. Use `--estimate-shape` to include source-specific shape calibration in all six runs.

## Measured CPU results

These timings were measured on native x86-64 (Intel Xeon 6975P-C) and ARM64 (Arm Neoverse-N2) Ubuntu 24.04 GitHub-hosted runners. Both used two PyTorch and OpenMP threads, with OpenBLAS limited to one. The entries show median seconds followed by the minimum and maximum of five runs after one warm-up. Input generation, checkpoint downloads, and output export are outside the timed region.

| Fit | x86-64 (s) | ARM64 (s) |
|:---|---:|---:|
| Skin from 3D pose keypoints | 1.720 [1.695, 1.730] | 2.656 [2.614, 2.677] |
| Skin from 3D markers | 3.586 [3.571, 3.612] | 5.048 [5.023, 5.083] |
| Skin from native MHR parameters | 0.203 [0.201, 0.207] | 0.256 [0.256, 0.256] |
| Full MSK from 3D pose keypoints | 4.858 [4.758, 4.902] | 6.262 [6.141, 6.296] |
| Full MSK from 3D markers | 6.599 [6.524, 6.680] | 8.718 [8.674, 8.855] |
| Full MSK from native MHR parameters | 3.230 [3.136, 3.251] | 3.513 [3.389, 3.538] |

The [recorded workflow run](https://github.com/chags1313/BioMHR/actions/runs/46475120708) includes JSON and CSV artifacts. The [archived raw timings](benchmark_results.json) record the exact measurements and software environment. The timings describe the tested hosts and reference motion.

## Run the same script in Google Colab

Open the [benchmark notebook](https://colab.research.google.com/github/chags1313/BioMHR/blob/main/examples/benchmark_colab.ipynb). From **Runtime → Change runtime type**, choose CPU or an available GPU. Run all cells, then download the output archive. The notebook runs CPU and CUDA separately when CUDA is available. Keep frame count, repeat count, thread count, and the shape setting fixed across runtimes.

The CUDA mode accelerates PyTorch MHR model operations. MuJoCo inverse dynamics and OSQP optimization run on the host CPU in both modes. A CUDA synchronization brackets each timed call.

To run from a shell after installing `biomhr[fit,msk]`, use the same script.

```bash
python scripts/benchmark_components.py --device cpu --frames 30 --repeats 5 --threads 2 --output cpu.json
python scripts/benchmark_components.py --device cuda --frames 30 --repeats 5 --threads 2 --output cuda.json
```

Each run saves a CSV summary and a JSON report with hardware details, software versions, and individual timings. Set `--mhr-model` to reuse a local MHR v1.0.1 checkpoint. [Input formats](inputs.md).
