"""Fit and analyze a musculoskeletal model from motion DataFrames."""

from .api import MSKTrial, fit_msk, muscles_from_skel, skel_from_skin
from .config import SkinOptions, configure, download_mhr
from .inputs import Camera, MarkerMap, PoseMap, SurfaceAttachment
from .io import load_fit, load_trial
from .measurements import MeasurementPlane, measure_body
from .msk import AppliedWrench, AttachedMass
from .results import SkinFit, SkinShape
from .skin import skin_fit_markers, skin_fit_pose, skin_fit_shape, skin_from_smpl

__version__ = "0.2.1"

__all__ = [
    "AppliedWrench",
    "AttachedMass",
    "Camera",
    "MSKTrial",
    "MarkerMap",
    "MeasurementPlane",
    "PoseMap",
    "SkinFit",
    "SkinOptions",
    "SkinShape",
    "SurfaceAttachment",
    "configure",
    "download_mhr",
    "fit_msk",
    "load_fit",
    "load_trial",
    "measure_body",
    "muscles_from_skel",
    "skel_from_skin",
    "skin_fit_markers",
    "skin_fit_pose",
    "skin_fit_shape",
    "skin_from_smpl",
]
