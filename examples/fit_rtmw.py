"""Fit RTMW pixels or RTMW3D keypoints saved in a wide CSV."""

import json
from pathlib import Path

import biomhr as bio
import pandas as pd

from _common import parser_for, prepare, report


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--source", choices=("rtmw", "rtmw3d"), default="rtmw")
    parser.add_argument("--units", choices=("m", "cm", "mm", "relative"), help="Required for RTMW3D")
    parser.add_argument("--shape", type=Path, help="Neutral BioMHR shape.npz")
    parser.add_argument("--camera", type=Path, help="Camera JSON with intrinsics and optional world placement")
    parser.add_argument("--mapping", type=Path, help="Optional BioMHR PoseMap JSON")
    parser.add_argument("--coordinate-frame", choices=("root", "world", "camera"))
    parser.add_argument("--up-axis", choices=("Y", "Z"), default="Y")
    parser.add_argument("--standing", action="store_true")
    args = parser.parse_args()
    if args.source == "rtmw" and (not args.camera or (not args.shape and args.height_m is None)):
        parser.error("RTMW pixels require --camera plus --shape or a measured --height-m")
    if args.source == "rtmw3d" and not args.units:
        parser.error("RTMW3D requires --units")
    camera = bio.Camera(**json.loads(args.camera.read_text())) if args.camera else None
    shape = bio.load_fit(args.shape) if args.shape else None
    if args.standing and args.mass_kg is None:
        parser.error("--standing requires --mass-kg and metric world placement")
    trial = bio.fit_msk(
        pd.read_csv(args.input), source=args.source, mapping=args.mapping,
        units=args.units, shape=shape, camera=camera, up_axis=args.up_axis,
        coordinate_frame=args.coordinate_frame, height_m=args.height_m,
        volume_constraint=prepare(args), mass_kg=args.mass_kg,
        ground="standing" if args.standing else None,
    )
    report(trial, args.output)


if __name__ == "__main__":
    main()
