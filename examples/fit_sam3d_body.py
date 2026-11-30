"""Fit SAM 3D Body from time_s, shape_params and mhr_model_params arrays in NPZ."""

import biomhr as bio
import numpy as np
import pandas as pd

from _common import parser_for, prepare, report


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--standing", action="store_true", help="Needs world_translation_m in the NPZ")
    parser.add_argument("--up-axis", choices=("Y", "Z"), default="Y")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        poses = pd.DataFrame({
            "time_s": data["time_s"], "shape_params": list(data["shape_params"]),
            "mhr_model_params": list(data["mhr_model_params"]),
        })
        translations = data.get("world_translation_m")
    if args.standing and (translations is None or args.mass_kg is None):
        parser.error("--standing requires calibrated world_translation_m and --mass-kg")
    trial = bio.fit_msk(
        poses, source="sam3d", height_m=args.height_m, volume_constraint=prepare(args),
        coordinate_frame="world" if translations is not None else "root",
        world_translation_m=translations, up_axis=args.up_axis,
        mass_kg=args.mass_kg, ground="standing" if args.standing else None,
    )
    report(trial, args.output)


if __name__ == "__main__":
    main()
