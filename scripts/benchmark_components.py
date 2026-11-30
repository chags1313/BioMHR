"""Benchmark three BioMHR skin fits and their full musculoskeletal workflows."""

from argparse import ArgumentParser
import csv
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter


# The twelve body landmarks from standard COCO-17 numbering.
COCO_NODES = (
    ("left_shoulder", "l_uparm"), ("right_shoulder", "r_uparm"),
    ("left_elbow", "l_lowarm"), ("right_elbow", "r_lowarm"),
    ("left_wrist", "l_wrist"), ("right_wrist", "r_wrist"),
    ("left_hip", "l_upleg"), ("right_hip", "r_upleg"),
    ("left_knee", "l_lowleg"), ("right_knee", "r_lowleg"),
    ("left_ankle", "l_talocrural"), ("right_ankle", "r_talocrural"),
)
RATE_HZ = 30
MASS_KG = 72.0


def cpu_model():
    info = Path("/proc/cpuinfo")
    for line in info.read_text().splitlines() if info.is_file() else []:
        key, _, value = line.partition(":")
        if key.strip() in ("model name", "Hardware") and value.strip():
            return value.strip()
    try:
        fields = json.loads(subprocess.check_output(["lscpu", "--json"], text=True))["lscpu"]
        return next(item["data"] for item in fields if item["field"] == "Model name:")
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError, StopIteration):
        return platform.processor() or platform.machine()


def reference_inputs(frames):
    import biomhr as bio
    import numpy as np
    import pandas as pd

    time_s = np.arange(frames) / RATE_HZ
    controls = np.zeros((frames, 204))
    # MHR v1.0.1 control 35 is r_uparm_rz, as in the native MHR quickstart.
    controls[:, 35] = -.65 * np.sin(np.pi * time_s / time_s[-1]) ** 2
    native = pd.DataFrame({
        "time_s": time_s,
        "identity_coeffs": [np.zeros(45)] * frames,
        "model_parameters": list(controls),
    })
    shape = bio.skin_fit_shape(native, source="mhr")
    lift = -float(shape.vertices_m[:, 1].min())
    placement = {"coordinate_frame": "world", "world_translation_m": (0.0, lift, 0.0)}
    skin = bio.skin_fit_pose(native, source="mhr", shape=shape, **placement)

    markers = {"time_s": time_s}
    for i, name in enumerate(skin.marker_names):
        for axis, coordinate in zip("xyz", skin.markers_m[:, i].T, strict=True):
            markers[f"{name}_{axis}"] = coordinate
    joints = skin.state_cm[:, :, :3] * skin.body["scale"] / 100
    joints = joints @ skin.world_rotation.transpose(0, 2, 1) + skin.world_translation_m[:, None]
    rig_indices = {name: i for i, name in enumerate(skin.rig_names)}
    pose = {"time_s": time_s}
    for index, (_, rig) in enumerate(COCO_NODES, start=5):
        for axis, coordinate in zip("xyz", joints[:, rig_indices[rig]].T, strict=True):
            pose[f"{index}_{axis}"] = coordinate
    mapping = bio.PoseMap(
        names={str(i): name for i, (name, _) in enumerate(COCO_NODES, start=5)},
        units="m", coordinate_frame="world",
    )
    return shape, (
        ("pose", pd.DataFrame(pose), {"mapping": mapping}),
        ("markers", pd.DataFrame(markers), {"units": "m", "coordinate_frame": "world"}),
        ("mhr", native, placement),
    )


def check_fit(result, frames, full_msk):
    import numpy as np

    validity = (result.skin.valid, result.skeleton.valid, result.dynamics.valid) if full_msk else (result.valid,)
    if any(v.shape != (frames,) or not v.all() for v in validity):
        raise RuntimeError("The pipeline returned invalid samples for the reference motion.")
    if full_msk and not np.isfinite(result.dynamics.activation).any():
        raise RuntimeError("Full musculoskeletal fitting must run muscle recruitment.")


def benchmark(name, function, frames, repeats, synchronize, full_msk):
    print(f"Timing {name} ({frames} frames)", flush=True)
    result = function()
    synchronize()
    check_fit(result, frames, full_msk)
    del result

    samples = []
    for _ in range(repeats):
        synchronize()
        started = perf_counter()
        result = function()
        synchronize()
        elapsed = perf_counter() - started
        check_fit(result, frames, full_msk)
        del result
        samples.append(elapsed)
    middle = median(samples)
    print(f"  {middle:.4f} s median, {1000 * middle / frames:.2f} ms/frame", flush=True)
    return {
        "samples_s": samples, "median_s": middle,
        "min_s": min(samples), "max_s": max(samples),
        "median_ms_per_frame": 1000 * middle / frames,
    }


def write_results(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    csv_path = path.with_suffix(".csv")
    fields = (
        "fit", "device", "hardware", "architecture", "frames", "threads",
        "shape_estimated", "repeats", "median_s", "min_s", "max_s", "median_ms_per_frame",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, values in summary["timings"].items():
            writer.writerow({
                "fit": name,
                "hardware": summary["gpu"]["name"] if summary["gpu"] else summary["cpu"],
                **summary, **values,
            })
    print(f"Saved {path} and {csv_path}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2, help="PyTorch and OpenMP CPU threads")
    parser.add_argument("--estimate-shape", action="store_true", help="Fit the body shape inside each timed call")
    parser.add_argument("--mhr-model", type=Path, help="Local MHR v1.0.1 checkpoint")
    parser.add_argument("--output", type=Path, default=Path("biomhr_benchmark.json"))
    args = parser.parse_args()
    if args.frames < 12 or args.repeats < 1 or args.threads < 1:
        parser.error("Choose at least 12 frames and positive repeats and threads.")
    if args.output.suffix != ".json":
        parser.error("--output must be a .json path. A CSV is written beside it.")

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = str(args.threads)

    import biomhr as bio
    import torch

    cuda_available = torch.cuda.is_available()
    device = ("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable. Select a GPU runtime or run with --device cpu.")
    gpu = None
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "memory_bytes": props.total_memory,
            "torch_cuda_version": torch.version.cuda,
        }

    def synchronize():
        if gpu is not None:
            torch.cuda.synchronize()

    if args.mhr_model is None:
        bio.download_mhr()
    else:
        bio.configure(model_path=args.mhr_model)
    bio.configure(device="cpu", threads=args.threads)
    shape, inputs = reference_inputs(args.frames)
    if args.estimate_shape:
        shape = None
    bio.configure(device=device)

    timings = {}
    for source, table, options in inputs:
        if source == "markers":
            skin_fit = partial(bio.skin_fit_markers, table, shape=shape, **options)
        else:
            skin_fit = partial(bio.skin_fit_pose, table, source=source, shape=shape, **options)
        name = f"skin_{source}"
        timings[name] = benchmark(name, skin_fit, args.frames, args.repeats, synchronize, False)
    for source, table, options in inputs:
        full_fit = partial(
            bio.fit_msk, table, source=source, shape=shape, mass_kg=MASS_KG,
            ground="standing", compute="muscles", dynamics_options={"floor_height_m": 0.0},
            **options,
        )
        name = f"full_msk_{source}"
        timings[name] = benchmark(name, full_fit, args.frames, args.repeats, synchronize, True)

    versions = ("biomhr", "torch", "numpy", "scipy", "pandas", "mujoco", "myo-sim", "osqp")
    summary = {
        "device": device, "gpu": gpu, "cpu": cpu_model(), "architecture": platform.machine(),
        "system": platform.platform(), "visible_cpus": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        ),
        "python": platform.python_version(), "threads": args.threads,
        "frames": args.frames, "sample_rate_hz": RATE_HZ, "warmups": 1, "repeats": args.repeats,
        "shape_estimated": args.estimate_shape, "shape_source": "MHR v1.0.1 reference",
        "versions": {package: version(package) for package in versions}, "timings": timings,
    }
    write_results(args.output, summary)
    print("BIOMHR_BENCHMARK " + json.dumps(summary, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
