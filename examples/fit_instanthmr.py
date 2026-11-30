"""Fit InstantHMR, the scene and BioMHR directly from a fixed-camera video."""

from pathlib import Path

import biomhr as bio

from _common import parser_for, prepare, report


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--models-dir", type=Path, help="Extracted BioMHR video model bundle")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--scene-frames", type=int, default=7)
    parser.add_argument("--focal-length-px", type=float, help="Calibrated focal length at original video size")
    parser.add_argument("--subject-x", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--kinematics-only", action="store_true")
    args = parser.parse_args()
    options = bio.VideoOptions(
        fps=args.fps, start_s=args.start_s, duration_s=args.duration_s, scene_frames=args.scene_frames,
        focal_length_px=args.focal_length_px, device=args.device, subject_x=args.subject_x,
    )
    trial = bio.video2msk(
        args.input, models_dir=args.models_dir, options=options,
        mass_kg=args.mass_kg, height_m=args.height_m, volume_constraint=prepare(args),
        compute="kinematics" if args.kinematics_only else "auto",
    )
    print(trial.scene.quality["floor_source"])
    report(trial, args.output)


if __name__ == "__main__":
    main()
