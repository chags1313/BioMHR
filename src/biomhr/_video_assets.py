"""Install the checksum-pinned video models from the BioMHR GitHub release."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from .config import settings


_RELEASE = "https://github.com/chags1313/BioMHR/releases/download"


def _manifest():
    return json.loads(
        (settings.asset_dir / "video_models.json").read_text(encoding="utf-8")
    )


def _matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def download_video_models(directory=None):
    """Fetch or locate the BioMHR video-model bundle and retain its licenses."""
    manifest = _manifest()
    files = manifest["files"]
    root = Path(directory or settings.cache_dir / manifest["tag"]).expanduser().resolve()
    if all(_matches(root / name, entry) for name, entry in files.items()):
        return root
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".video-models-", dir=root) as temporary:
        staging = Path(temporary)
        bundle = staging / manifest["asset"]
        url = f"{_RELEASE}/{manifest['tag']}/{manifest['asset']}"
        try:
            with urlopen(url, timeout=120) as response, bundle.open("wb") as output:
                shutil.copyfileobj(response, output)
        except OSError as exc:
            raise OSError(
                f"Could not fetch the BioMHR model bundle from {url}. "
                "Supply the extracted model directory with models_dir for offline use."
            ) from exc
        with ZipFile(bundle) as archive:
            for name, entry in files.items():
                if archive.getinfo(name).file_size != entry["bytes"]:
                    raise ValueError(f"Unexpected size for video model asset {name}.")
                staged = staging / name
                staged.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, staged.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if not _matches(staged, entry):
                    raise ValueError(f"Checksum verification failed for video model asset {name}.")
            if archive.getinfo("NOTICE.txt").file_size > 65536:
                raise ValueError("Unexpected size for the video model notice.")
            notice = archive.read("NOTICE.txt").decode("utf-8")
        (staging / "NOTICE.txt").write_text(notice, encoding="utf-8")
        for name in (*files, "NOTICE.txt"):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)
    return root
