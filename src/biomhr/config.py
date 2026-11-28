"""Runtime settings and the reference MHR checkpoint."""

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


_MHR_URL = "https://github.com/facebookresearch/MHR/releases/download/v1.0.1/assets.zip"
_MHR_SHA256 = "352e271a6c42729c68554ceaea0c955e966970160c31e35506d782dc0f7377bc"


@dataclass
class Settings:
    model_path: Path | None = None
    asset_dir: Path = Path(__file__).with_name("assets")
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "biomhr")
    device: str = "cpu"
    threads: int = 2


settings = Settings(
    model_path=Path(os.environ["BIOMHR_MODEL_PATH"])
    if "BIOMHR_MODEL_PATH" in os.environ
    else None
)


def configure(*, model_path=None, cache_dir=None, device=None, threads=None):
    """Configure the checkpoint, model cache, and PyTorch device."""
    if threads is not None and (not isinstance(threads, int) or threads < 1):
        raise ValueError("threads must be a positive integer")
    for key, value in {
        "model_path": model_path,
        "cache_dir": cache_dir,
        "device": device,
        "threads": threads,
    }.items():
        if value is not None:
            setattr(
                settings,
                key,
                Path(value).expanduser().resolve()
                if key.endswith(("path", "dir"))
                else value,
            )
    return settings


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_mhr(cache_dir=None):
    """Fetch and verify the official checkpoint, then configure its local path."""
    root = Path(cache_dir or settings.cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / "mhr-v1.0.1.pt"
    if not target.is_file() or _digest(target) != _MHR_SHA256:
        with TemporaryDirectory(dir=root) as temporary:
            archive = Path(temporary) / "assets.zip"
            with urlopen(_MHR_URL, timeout=60) as source, archive.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            unpacked = Path(temporary) / target.name
            with (
                ZipFile(archive) as package,
                package.open("assets/mhr_model.pt") as source,
                unpacked.open("wb") as dest,
            ):
                shutil.copyfileobj(source, dest)
            if _digest(unpacked) != _MHR_SHA256:
                raise ValueError(
                    "The MHR checkpoint did not pass SHA-256 verification."
                )
            unpacked.replace(target)
    configure(model_path=target)
    return target


@dataclass(frozen=True)
class SkinOptions:
    """Weighted MHR fitting and time-series regularization."""

    fixed_girdle: bool = True
    calibration_steps: int = 300
    calibration_frames: int = 48
    coarse_steps: int = 200
    refine_steps: int = 80
    batch_frames: int = 128
    coarse_stride: int = 3
    learning_rate: float = 0.035
    robust_beta_mm: float = 15.0
    velocity_weight: float = 0.001
    pose_prior_weight: float = 0.0005
    minimum_points: int = 8
    maximum_gap_s: float = 0.12
    smoothing_seconds: float = 1 / 3
    progress: bool = False
