from argparse import ArgumentParser
from pathlib import Path

import biomhr as bio


def parser_for(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="Results directory")
    parser.add_argument("--mass-kg", type=float, help="Participant mass, separate from attached loads")
    parser.add_argument("--height-m", type=float, help="Measured standing height")
    parser.add_argument("--body-fat-fraction", type=float, help="Measured fat mass divided by body mass")
    parser.add_argument("--mhr-model", type=Path, help="Local public MHR checkpoint")
    return parser


def prepare(args):
    if args.mhr_model:
        bio.configure(model_path=args.mhr_model)
    else:
        bio.download_mhr()
    if args.mass_kg is not None:
        return bio.VolumeConstraint.from_mass(
            args.mass_kg, body_fat_fraction=args.body_fat_fraction,
        )
    if args.body_fat_fraction is not None:
        raise ValueError("Supply participant mass with body-fat fraction.")
    return None


def report(trial, output):
    paths = trial.export(output)
    print(f"Body volume {trial.get_body_volume():.2f} L")
    print(f"Saved {len(paths)} files to {output.resolve()}")
