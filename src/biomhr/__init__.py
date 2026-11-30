"""Fit and analyze a musculoskeletal model from motion DataFrames."""

from .api import MSKTrial, fit_msk, muscles_from_skel, skel_from_skin
from .config import SkinOptions, configure, download_mhr
from .inputs import Camera, MarkerMap, PoseMap, SurfaceAttachment
from .io import load_fit, load_trial
from .measurements import MeasurementPlane, measure_body, measure_body_volume
from .msk import AppliedWrench, AttachedMass
from .results import SceneFit, SkinFit, SkinShape
from .skin import constrain_body_volume, skin_fit_markers, skin_fit_pose, skin_fit_shape, skin_from_smpl
from .volume import VolumeConstraint
from .video import VideoOptions, download_video_models, video2msk

__version__ = "0.5.0"

__all__ = [
    "AppliedWrench",
    "AttachedMass",
    "Camera",
    "MSKTrial",
    "MarkerMap",
    "MeasurementPlane",
    "PoseMap",
    "SceneFit",
    "SkinFit",
    "SkinOptions",
    "SkinShape",
    "SurfaceAttachment",
    "VolumeConstraint",
    "VideoOptions",
    "configure",
    "constrain_body_volume",
    "download_mhr",
    "download_video_models",
    "fit_msk",
    "load_fit",
    "load_trial",
    "measure_body",
    "measure_body_volume",
    "muscles_from_skel",
    "skel_from_skin",
    "skin_fit_markers",
    "skin_fit_pose",
    "skin_fit_shape",
    "skin_from_smpl",
    "video2msk",
]
