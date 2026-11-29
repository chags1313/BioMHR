"""Build the redistribution archive from the pinned upstream video assets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
NOTICE = """BioMHR video-model bundle

InstantHMR medium-commercial by Mohamed Adjel, Kahina Chalabi and Vincent Bonnet.
https://github.com/Naturalpad-studio/InstantHMR
InstantHMR weights include Meta SAM 3D Body material and are distributed under
the SAM License copied in licenses/instanthmr-SAM.txt.
Copyright (c) Meta Platforms, Inc. and affiliates for the SAM 3D Body material.

Depth Anything V2 metric indoor small by Lihe Yang et al.
https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth
Apache License 2.0. The Transformers-format checkpoint is the upstream export.

YOLOX-Nano by Megvii and the YOLOX contributors.
https://github.com/Megvii-BaseDetection/YOLOX
Apache License 2.0.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-dir", type=Path, help="Use predownloaded upstream files.")
    args = parser.parse_args()
    manifest_file = ROOT / "src" / "biomhr" / "assets" / "video_models.json"
    files = json.loads(manifest_file.read_text(encoding="utf-8"))["files"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)

        def stage(item):
            name, entry = item
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            origin = (args.source_dir / name).open("rb") if args.source_dir else urlopen(entry["url"], timeout=120)
            with origin as response, path.open("wb") as output:
                shutil.copyfileobj(response, output)
            with path.open("rb") as input_file:
                sha = hashlib.file_digest(input_file, "sha256").hexdigest()
            if path.stat().st_size != entry["bytes"] or sha != entry["sha256"]:
                raise ValueError(f"Upstream asset failed verification: {name}")
            return name, path

        with ThreadPoolExecutor(max_workers=4) as pool:
            staged = list(pool.map(stage, files.items()))
        with ZipFile(args.output, "w") as archive:
            for name, path in staged:
                archive.write(path, name)
            archive.writestr("NOTICE.txt", NOTICE)


if __name__ == "__main__":
    main()
