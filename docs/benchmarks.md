# Full BioMHR processing throughput

These benchmarks time `fit_msk(compute="muscles")` from three prepared inputs. Each run fits the skin and rig, calibrates and retargets MyoFullBody, computes clinical angles, and solves inverse dynamics, standing ground reactions, and muscle recruitment. All three inputs come from the same synthetic 30-frame motion at 30 Hz. The pose input uses 12 mapped 3D body keypoints. The marker input uses the stock 30-marker set.

Every fit uses the same reference identity. Use `--estimate-shape` to time input-specific shape calibration as part of each fit. Input generation, model downloads, and output export are outside the timed region.

## Measured CPU throughput

For each of five runs after one warm-up, divide 30 processed frames by the measured wall time in seconds. Each entry is the median FPS followed by the minimum and maximum. Both Ubuntu 24.04 runners used two PyTorch and OpenMP threads with OpenBLAS limited to one.

| Full processing input | Intel Xeon 6975P-C x86-64 (fps) | Arm Neoverse-N2 ARM64 (fps) |
|:---|---:|---:|
| 3D pose keypoints | 6.25 [6.22, 6.39] | 4.76 [4.69, 4.83] |
| 3D markers | 4.57 [4.52, 4.63] | 3.37 [3.34, 3.43] |
| Native MHR parameters | 9.40 [9.32, 9.69] | 8.48 [8.45, 8.72] |

The [archived results](benchmark_results.json) contain the hardware, package versions, and individual elapsed times. The [workflow run](https://github.com/chags1313/BioMHR/actions/runs/46499063325) includes the original CSV and JSON artifacts.

## Compare CPU and CUDA in Google Colab

Open the [Colab benchmark notebook](https://colab.research.google.com/github/chags1313/BioMHR/blob/main/examples/benchmark_colab.ipynb). Choose **Runtime → Change runtime type** and select an available NVIDIA GPU. Run all cells to measure CPU and CUDA on the same VM and export the comparison. Both modes use the same inputs and settings. CUDA accelerates the PyTorch MHR stages. MuJoCo and OSQP run on the CPU.

On your own system, install `biomhr[fit,msk]` and run the same command on each device.

```bash
python scripts/benchmark_components.py --device cpu --frames 30 --repeats 5 --threads 2 --output cpu.json
python scripts/benchmark_components.py --device cuda --frames 30 --repeats 5 --threads 2 --output cuda.json
```

Each run writes a three-row CSV summary in FPS and a JSON report with the individual timings. Pass `--mhr-model` to use a local MHR v1.0.1 checkpoint.
