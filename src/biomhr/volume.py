"""Whole-body volume and an optional body-composition constraint for MHR."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VolumeConstraint:
    """Soft whole-body volume target in cubic metres."""

    volume_m3: float
    relative_sd: float = 0.06
    method: str = "supplied_volume"
    mass_kg: float | None = None
    body_fat_fraction: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.volume_m3) or self.volume_m3 <= 0:
            raise ValueError("volume_m3 must be positive and finite.")
        if not np.isfinite(self.relative_sd) or self.relative_sd <= 0:
            raise ValueError("relative_sd must be positive and finite.")

    @classmethod
    def from_mass(
        cls, mass_kg, *, body_fat_fraction=None, density_kg_m3=None,
        height_m=None, age_years=None, sex=None, relative_sd=0.06,
    ):
        """Convert mass to a volume target. Use measured composition when available."""
        if not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("mass_kg must be positive and finite.")
        demographic = age_years is not None or sex is not None
        if sum((body_fat_fraction is not None, density_kg_m3 is not None, demographic)) > 1:
            raise ValueError("Use one of body-fat fraction, density, or the adult BMI equation.")
        if density_kg_m3 is not None:
            if not np.isfinite(density_kg_m3) or density_kg_m3 <= 0:
                raise ValueError("density_kg_m3 must be positive and finite.")
            return cls(mass_kg / density_kg_m3, relative_sd, "supplied_density", mass_kg)
        method = "siri_measured_fat_fraction"
        if demographic:
            if (
                age_years is None or not np.isfinite(age_years) or not 18 <= age_years <= 83
                or sex not in ("female", "male")
                or height_m is None or not np.isfinite(height_m) or height_m <= 0
            ):
                raise ValueError("The adult BMI equation needs measured height, age 18–83, and sex.")
            bmi = mass_kg / height_m**2
            body_fat_fraction = (
                1.20 * bmi + 0.23 * age_years - 10.8 * (sex == "male") - 5.4
            ) / 100
            method = "siri_deurenberg_adult_bmi"
        elif body_fat_fraction is None:
            body_fat_fraction = 0.25
            method = "siri_reference_fat_fraction"
        if not np.isfinite(body_fat_fraction) or not 0 <= body_fat_fraction <= 1:
            raise ValueError("Body-fat fraction must be in [0, 1].")
        # Siri's two-compartment densities, in kg/m³.
        volume = mass_kg * (body_fat_fraction / 900 + (1 - body_fat_fraction) / 1100)
        return cls(volume, relative_sd, method, mass_kg, body_fat_fraction)


def _closed_surface(faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    directed, counts = np.unique(edges, axis=0, return_counts=True)
    return (
        np.all(counts == 1) and np.all(directed[:, 0] != directed[:, 1])
        and np.array_equal(directed, np.unique(directed[:, ::-1], axis=0))
    )


def _mesh_volume(vertices_m, faces):
    if not _closed_surface(faces):
        return np.nan
    centered = vertices_m - vertices_m.mean(axis=0)
    a, b, c = centered[faces].transpose(1, 0, 2)
    return float(abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6)


def _refine_identity(runtime, shape, constraint):
    """Adjust neutral identity within the shape prior while holding stature."""
    import torch

    if not isinstance(constraint, VolumeConstraint):
        raise TypeError("volume_constraint must be a BioMHR VolumeConstraint.")
    if not _closed_surface(shape.faces):
        raise ValueError("A volume constraint requires a closed, consistently wound MHR mesh.")
    base = np.asarray(shape.body["base"], dtype=np.float32).copy()
    base[runtime.pose_idx.cpu().numpy()] = 0
    identity_np = np.asarray(shape.body["identity"], np.float32)
    identity = torch.as_tensor(identity_np, device=runtime.device)
    faces = torch.as_tensor(shape.faces, dtype=torch.long, device=runtime.device)
    height = float(np.ptp(shape.vertices_m[:, 1]))
    delta = torch.nn.Parameter(torch.zeros_like(identity))
    optimizer = torch.optim.LBFGS(
        [delta], max_iter=26, history_size=8, line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        change = 2.5 * delta.tanh()
        vertices, _ = runtime.forward_parameters(base, identity=identity + change)
        v = vertices[0]
        factor = height / (v[:, 1].max() - v[:, 1].min())
        centered = (v - v.mean(dim=0)) * factor
        a, b, c = centered[faces].unbind(dim=1)
        volume = (a * torch.cross(b, c, dim=1)).sum().abs() / 6
        relative_error = (volume / constraint.volume_m3).clamp_min(1e-8).log()
        loss = (relative_error / constraint.relative_sd).square() + 0.10 * change.square().sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    change = (2.5 * delta.detach().tanh()).cpu().numpy()
    if not np.isfinite(change).all():
        raise RuntimeError("Body volume optimization produced nonfinite identity coefficients.")
    return {**shape.body, "identity": identity_np + change}, height
