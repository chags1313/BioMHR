"""Time BioMHR components with a fixed public reference-model sequence."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter

import biomhr as bio
import numpy as np
import pandas as pd


COCO_NODES = {
    5: ("left_shoulder", "l_uparm"), 6: ("right_shoulder", "r_uparm"),
    7: ("left_elbow", "l_lowarm"), 8: ("right_elbow", "r_lowarm"),
    9: ("left_wrist", "l_wrist"), 10: ("right_wrist", "r_wrist"),
    11: ("left_hip", "l_upleg"), 12: ("right_hip", "r_upleg"),
    13: ("left_knee", "l_lowleg"), 14: ("right_knee", "r_lowleg"),
    15: ("left_ankle", "l_talocrural"), 16: ("right_ankle", "r_talocrural"),
}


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


def observations(skin):
    markers = {}
    for i, name in enumerate(skin.marker_names):
        for axis, coordinate in zip("xyz", skin.markers_m[:, i].T, strict=True):
            markers[f"{name}_{axis}"] = coordinate
    joints_m = skin.state_cm[:, :, :3] * skin.body["scale"] / 100
    joints_m = joints_m @ skin.world_rotation.transpose(0, 2, 1) + skin.world_translation_m[:, None]
    rig_indices = {name: i for i, name in enumerate(skin.rig_names)}
    pose = {}
    for index, (_, rig) in COCO_NODES.items():
        for axis, coordinate in zip("xyz", joints_m[:, rig_indices[rig]].T, strict=True):
            pose[f"{index}_{axis}"] = coordinate
    return (
        pd.DataFrame({"time_s":skin.time_s, **markers}),
        pd.DataFrame({"time_s":skin.time_s, **pose}),
    )


def measure(function, rows, name, items, repeats):
    result = function()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        samples.append(perf_counter() - start)
    rows[name] = {"items": items, "median_s": median(samples), "samples_s": samples}
    print(f"{name}: {median(samples):.4f} s (median, {items} inputs)", flush=True)
    return result


def main():
    from importlib.metadata import version

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mhr-model", type=Path)
    parser.add_argument("--models-dir", type=Path, help="Local video model bundle for --video")
    parser.add_argument("--output", type=Path, default=Path("benchmark.json"))
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--video", action="store_true", help="Time video inference components")
    args = parser.parse_args()
    if args.frames < 12 or args.repeats < 1 or args.threads < 1:
        parser.error("Choose at least 12 frames and positive repeats and threads.")

    bio.configure(threads=args.threads, device="cpu")
    if args.mhr_model is None:
        bio.download_mhr()
    else:
        bio.configure(model_path=args.mhr_model)
    models = (args.models_dir or bio.download_video_models()) if args.video else None
    rows = {}

    def time(function, name, items):
        return measure(function, rows, name, items, args.repeats)

    time_s = np.arange(args.frames) / 30
    controls = np.zeros((len(time_s), 204))
    controls[:, 35] = -.65 * np.sin(np.pi * time_s / time_s[-1]) ** 2
    native = pd.DataFrame({
        "time_s": time_s, "identity_coeffs": [np.zeros(45)] * len(time_s),
        "model_parameters": list(controls),
    })
    started = perf_counter()
    shape = bio.skin_fit_shape(native, source="mhr")
    first_shape_s = perf_counter() - started
    shape = time(lambda: bio.skin_fit_shape(native, source="mhr"), "mhr_shape", 1)
    lift = -float(shape.vertices_m[:, 1].min())
    skin = time(lambda: bio.skin_fit_pose(
        native, source="mhr", shape=shape, coordinate_frame="world", world_translation_m=(0., lift, 0.),
    ), "mhr_motion_decode", len(native))
    marker_df, pose_df = observations(skin)
    pose_map = bio.PoseMap(
        names={str(index): name for index, (name, _) in COCO_NODES.items()},
        units="m", coordinate_frame="world",
    )
    marker_shape = time(lambda: bio.skin_fit_shape(marker_df), "marker_shape_calibration", 1)
    marker_fit = time(lambda: bio.skin_fit_markers(marker_df, shape=marker_shape),
                      "marker_motion_fit", len(native))
    pose_fit = time(lambda: bio.skin_fit_pose(pose_df, source="pose", mapping=pose_map, shape=shape),
                    "coco_pose_motion_fit", len(native))
    assert marker_fit.valid.all() and pose_fit.valid.all()
    skeleton = time(lambda: bio.skel_from_skin(skin, mass_kg=72.), "myofullbody_calibrate_and_fit", len(native))
    skeleton_reused = time(lambda: bio.skel_from_skin(skin, calibration=skeleton.calibration),
                           "myofullbody_fit_reused_calibration", len(native))
    angles = time(skeleton_reused.angles, "clinical_angles", len(native))
    dynamics = time(lambda: bio.muscles_from_skel(skeleton_reused, ground="standing", recruitment=False),
                    "dynamics_and_ground_forces", len(native))
    recruited = time(lambda: bio.muscles_from_skel(skeleton_reused, ground="standing", recruitment=True),
                     "dynamics_ground_and_recruitment", len(native))
    assert dynamics.valid.all() and recruited.valid.all()
    trial = bio.MSKTrial(skeleton_reused._skin, skeleton_reused, angles, recruited)
    png = time(lambda: trial.render_image(
        frame=len(native)//2, size=480, layers=("skin", "bones", "muscles"),
    ), "render_480_pixel_frame", 1)
    assert png.data.startswith(b"\x89PNG\r\n\x1a\n")

    if args.video:
        from io import BytesIO
        import onnxruntime
        from PIL import Image
        from biomhr._instant import InstantPose, PersonDetector
        from biomhr._scene import estimate_scene_depth

        onnxruntime.disable_telemetry_events()
        reference_png = trial.render_image(frame=0, size=480, layers=("skin",),
                                           show_grf=False, show_floor=False,
                                           background_color="#EDF1F4", skin_opacity=1.)
        rgb = np.array(Image.open(BytesIO(reference_png.data)).convert("RGB"))
        detector = PersonDetector(models/"yolox_nano.onnx", "cpu", .25)
        network = InstantPose(models/"instanthmr-medium-commercial.onnx","cpu")
        # The synthetic render supplies a fixed person crop for pose inference.
        box = np.array([90.,40.,390.,444.])
        focal = network.focal_px(*rgb.shape[:2])
        time(lambda: detector(rgb), "video_person_detection_one_image", 1)
        prediction = time(lambda: network.predict(rgb, box, focal), "video_instanthmr_one_image", 1)
        assert all(np.isfinite(value).all() for value in prediction)
        depth = time(lambda: estimate_scene_depth([rgb] * 7, models/"depth", "cpu"),
                     "video_metric_depth_seven_images", 7)
        assert depth.shape == (7,*rgb.shape[:2]) and np.isfinite(depth).all()

    package_names = ["biomhr","torch","numpy","scipy","mujoco","myo-sim","osqp"]
    if args.video:
        package_names += ["onnxruntime","transformers","torchvision","opencv-python-headless"]
    result = {
        "system": platform.platform(), "architecture": platform.machine(), "cpu": cpu_model(),
        "visible_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "python": platform.python_version(), "threads": args.threads, "frames": args.frames,
        "clock_hz": 30, "warmup": 1, "repeats": args.repeats, "first_mhr_shape_call_s": first_shape_s,
        "versions": {package:version(package) for package in package_names}, "timings": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("BIOMHR_BENCHMARK " + json.dumps(result,separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
