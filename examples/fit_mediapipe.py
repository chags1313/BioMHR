"""Fit MediaPipe Pose world landmarks saved in a wide CSV."""

from pathlib import Path

import biomhr as bio
import numpy as np
import pandas as pd

from _common import parser_for, prepare, report


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--mapping", type=Path, help="Optional BioMHR PoseMap JSON")
    parser.add_argument("--placement-csv", type=Path, help="time_s,x_m,y_m,z_m pelvis placement in Y-up world")
    parser.add_argument("--standing", action="store_true", help="Estimate dynamics with planted ground contact")
    args = parser.parse_args()
    if args.standing and (args.placement_csv is None or args.mass_kg is None):
        parser.error("--standing requires --placement-csv and --mass-kg")
    observations = pd.read_csv(args.input)
    translations = None
    if args.placement_csv:
        placement = pd.read_csv(args.placement_csv)
        time_name = bio.PoseMap.from_json(args.mapping).time_column if args.mapping else "time_s"
        if (len(placement) != len(observations)
                or not np.allclose(placement.time_s, observations[time_name], rtol=0, atol=1e-6)):
            raise ValueError("Placement and landmark timestamps must match.")
        translations = placement[["x_m", "y_m", "z_m"]].to_numpy()
    trial = bio.fit_msk(
        observations, source="mediapipe", mapping=args.mapping,
        coordinate_frame="root", world_translation_m=translations,
        height_m=args.height_m, volume_constraint=prepare(args),
        mass_kg=args.mass_kg, ground="standing" if args.standing else None,
    )
    report(trial, args.output)


if __name__ == "__main__":
    main()
