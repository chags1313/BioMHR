# Component benchmarks

BioMHR 0.5.1 was timed on native x86-64 and ARM64 GitHub-hosted Ubuntu 24.04 runners. Both reported four visible CPUs. The benchmark used two BioMHR, OpenMP, and Mesa threads, with OpenBLAS limited to one thread. Python was 3.12.16 on both runners.

| Runner | Architecture | Reported CPU |
|:---|:---|:---|
| `ubuntu-24.04` | x86-64 | Intel Xeon Platinum 8573C |
| `ubuntu-24.04-arm` | ARM64 | Arm Neoverse-N2 |

The workload uses a synthetic 30-frame native MHR sequence at 30 Hz. Clean 3D marker and COCO-style body-keypoint observations are sampled from that same sequence. For video inference, the benchmark uses a generated 480 × 480 image of the public reference body and repeats it seven times for the depth batch. Inference stages use CPU providers. The rendering stage uses headless EGL with Mesa.

Each table entry is the wall-time median in seconds, followed by the minimum and maximum of five runs after one warm-up. Rows are measured independently on prepared inputs. Dynamics with recruitment includes inverse dynamics and estimated ground forces. The first MHR identity call after process startup took 2.120 s on x86-64 and 2.022 s on ARM64. File and model downloads are outside the timed regions. Depth timings include construction and loading the metric-depth model from disk.

| Component | Timed input | x86-64 (s) | ARM64 (s) |
|:---|:---|---:|---:|
| Neutral MHR identity | 1 identity | 0.0321 [0.0320, 0.0325] | 0.0253 [0.0249, 0.0263] |
| Native MHR motion decode | 30 frames | 0.2388 [0.2366, 0.2528] | 0.2551 [0.2520, 0.2579] |
| 3D marker shape calibration | 1 identity | 6.4997 [6.3843, 6.5231] | 7.3080 [7.2797, 7.4035] |
| 3D marker motion fit | 30 frames | 4.9277 [4.8365, 4.9503] | 5.5622 [5.5403, 5.6056] |
| Mapped COCO-style 3D keypoint fit | 30 frames | 2.2204 [2.2077, 2.2611] | 2.8208 [2.8161, 2.9222] |
| MyoFullBody calibration and fit | 1 calibration + 30 frames | 3.2925 [3.1518, 3.3403] | 2.7306 [2.6463, 2.7431] |
| MyoFullBody fit with reused calibration | 30 frames | 0.7384 [0.7368, 0.7435] | 0.8758 [0.8677, 0.8773] |
| Clinical joint angles | 30 frames | 0.0265 [0.0260, 0.0268] | 0.0292 [0.0289, 0.0297] |
| Inverse dynamics and estimated ground forces | 30 frames | 0.0405 [0.0400, 0.0435] | 0.0407 [0.0406, 0.0414] |
| Inverse dynamics, ground forces, and muscle recruitment | 30 frames | 0.5490 [0.5429, 0.5499] | 0.5255 [0.5245, 0.5265] |
| 480 × 480 skin, bone, and muscle render | 1 frame | 1.2734 [1.2497, 1.3214] | 1.0991 [1.0376, 1.1647] |
| Person detection | 1 image | 0.0101 [0.0097, 0.0102] | 0.0251 [0.0251, 0.0259] |
| InstantHMR inference with a fixed person crop | 1 image | 0.0507 [0.0497, 0.0550] | 0.1491 [0.1463, 0.1495] |
| Metric-depth inference including model setup | 7 images | 4.2277 [4.1866, 4.3933] | 11.4334 [11.3585, 11.5168] |

These measurements describe the tested virtual machines and reference workload. Clip resolution, pose-fitting difficulty, contact and recruitment settings, sequence length, and runtime versions can change the observed cost.

## Reproduce

Run the [BioMHR component timings workflow](../.github/workflows/benchmarks.yml) with **Run workflow**. It writes a JSON artifact for each runner. The [recorded comparison](https://github.com/chags1313/BioMHR/actions/runs/46467051377) contains the per-repeat results and environment for this table.

For a local Linux CPU run, install the rendering libraries and CPU PyTorch, then run the same workload from the repository root.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0
python -m pip install '.[video,msk,viz]' 'numpy==2.3.5' 'scipy==1.18.1' 'mujoco==3.17.0' 'osqp==1.1.3' 'onnxruntime==1.32.0' 'transformers==5.24.1'
MUJOCO_GL=egl LP_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  python scripts/benchmark_components.py --video --frames 30 --repeats 5 --threads 2 --output benchmark.json
```

Pass `--mhr-model` and `--models-dir` to use local copies of the pinned assets. The default run downloads these assets before timing. Omit `--video` to time only the musculoskeletal, fitting, and rendering components.
