"""Fit Vicon markers from a wide DataFrame-style CSV in lab coordinates."""

from pathlib import Path

import biomhr as bio
import pandas as pd

from _common import parser_for, prepare, report


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--mapping", type=Path, help="BioMHR MarkerMap JSON for Vicon marker aliases")
    parser.add_argument("--units", choices=("m", "cm", "mm"), default="mm")
    parser.add_argument("--up-axis", choices=("Y", "Z"), default="Z")
    parser.add_argument("--standing", action="store_true")
    args = parser.parse_args()
    if args.standing and args.mass_kg is None:
        parser.error("--standing requires participant --mass-kg")
    trial = bio.fit_msk(
        pd.read_csv(args.input), source="markers", mapping=args.mapping,
        units=args.units, up_axis=args.up_axis, coordinate_frame="world",
        height_m=args.height_m, volume_constraint=prepare(args), mass_kg=args.mass_kg,
        ground="standing" if args.standing else None,
    )
    report(trial, args.output)


if __name__ == "__main__":
    main()
