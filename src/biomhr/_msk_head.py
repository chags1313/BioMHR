"""Register the Myo skull and cervical meshes to the participant's neutral skin."""

import numpy as np

from ._geometry import _align, _unit
from ._msk_direct import _MHR_TO_MYO


def _meshes(mj, model, data, body):
    ids = np.flatnonzero(
        (model.geom_bodyid == body)
        & (model.geom_group == 0)
        & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
    )
    meshes = []
    for i in ids:
        mesh = model.geom_dataid[i]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        first, triangles = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        vertices = (
            model.mesh_vert[start : start + count] @ data.geom_xmat[i].reshape(3, 3).T
            + data.geom_xpos[i]
        )
        meshes.append((i, vertices, model.mesh_face[first : first + triangles]))
    return meshes


def _install(mj, spec, model, data, body, meshes, pivot, matrix, offset):
    """Apply one rigid-body calibration to its bone and collision geometry."""
    R = data.xmat[body].reshape(3, 3)
    for i, vertices, faces in meshes:
        geom = spec.geom(model.geom(int(i)).name)
        local = (vertices @ matrix.T + offset - pivot) @ R
        geom.meshname = spec.add_mesh(
            name=f"biomhr_{geom.name}_registered",
            uservert=local.ravel().tolist(),
            userface=faces.ravel().tolist(),
        ).name
        geom.pos[:] = 0.0
        geom.quat[:] = [1.0, 0.0, 0.0, 0.0]
    for i in np.flatnonzero(model.geom_bodyid == body):
        geom_type = model.geom_type[i]
        if geom_type not in (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_ELLIPSOID):
            continue
        geom = spec.geom(model.geom(int(i)).name)
        geom.pos[:] = R.T @ (matrix @ data.geom_xpos[i] + offset - pivot)
        stretch = np.linalg.norm(matrix @ data.geom_xmat[i].reshape(3, 3), axis=0)
        if geom_type == mj.mjtGeom.mjGEOM_CAPSULE:
            geom.size[:2] *= [np.mean(stretch[:2]), stretch[2]]
        else:
            geom.size[:] *= stretch


def register_surfaces(mj, spec, model, data, rig, scales):
    """Fit the skull to its skin envelope and the neck to its two rig pivots."""
    from ._native.geometry import ExactSkinBVH

    shape = rig.fit.shape
    skin = np.asarray(shape.vertices_m) @ _MHR_TO_MYO.T
    neck_pivot = _MHR_TO_MYO @ rig.rest[rig.index["c_neck"]]
    skull_pivot = _MHR_TO_MYO @ rig.rest[rig.index["c_head"]]
    crown = _MHR_TO_MYO @ rig.rest[rig.index["c_head_null"]]
    length = np.linalg.norm(skull_pivot - neck_pivot)
    skull_height = np.linalg.norm(crown - skull_pivot)
    jaw = rig.index.get("c_jaw_null")
    jaw_height = rig.rest[jaw, 1] if jaw is not None else skull_pivot[2]
    head_skin = skin[
        skin[:, 2] >= min(jaw_height, skull_pivot[2]) - 0.06 * skull_height
    ]
    if len(head_skin) < 20 or length < 0.015 or skull_height < 0.03:
        return {}

    tree = ExactSkinBVH(skin, shape.faces)
    head = model.body("head").id
    head_meshes = _meshes(mj, model, data, head)
    neck = model.body("neck").id
    neck_meshes = _meshes(mj, model, data, neck)
    if not head_meshes or not neck_meshes:
        return {}

    skull = np.concatenate([vertices for _, vertices, _ in head_meshes])
    outer_low, outer_high = np.quantile(head_skin, [0.005, 0.995], axis=0)
    center = (outer_low + outer_high) / 2
    origin = (skull.max(axis=0) + skull.min(axis=0)) / 2
    stretch = (outer_high - outer_low) * [0.92, 0.88, 0.94] / np.ptp(skull, axis=0)
    stretch = np.clip(stretch, 0.55, 1.65)
    # Make room for small pose-dependent skin changes, including at the jaw.
    for _ in range(8):
        proposed = (skull - origin) * stretch + center
        nearest, distance, _, inside = tree.query(proposed)
        outside = ~inside
        if not outside.any() and distance.min() >= 0.002:
            break
        if outside.any():
            center += np.clip(
                np.mean(nearest[outside] - proposed[outside], axis=0), -0.003, 0.003
            )
        stretch *= 0.975
    _install(
        mj,
        spec,
        model,
        data,
        head,
        head_meshes,
        skull_pivot,
        np.diag(stretch),
        center - origin * stretch,
    )

    cervical = np.concatenate([vertices for _, vertices, _ in neck_meshes])
    lower, upper = np.quantile(cervical[:, 2], [0.12, 0.88])
    start = cervical[cervical[:, 2] <= lower].mean(axis=0)
    end = cervical[cervical[:, 2] >= upper].mean(axis=0)
    source_axis = _unit(end - start)
    target_axis = _unit(skull_pivot - neck_pivot)
    orient = _align(source_axis, target_axis)
    longitudinal = np.outer(source_axis, source_axis)
    # The published spine scale controls the width. The neck pivots control length.
    transverse_scale = scales["torso"] / scales["neck"]
    projected = (cervical - start) @ source_axis
    axial_scale = length / np.ptp(projected)
    first = start + projected.min() * source_axis
    goal = neck_pivot - 0.002 * target_axis
    for step in range(6):
        width = transverse_scale * 0.94**step
        matrix = orient @ (
            axial_scale * longitudinal + width * (np.eye(3) - longitudinal)
        )
        offset = goal - matrix @ first
        _, _, _, inside = tree.query(cervical @ matrix.T + offset)
        if inside.all():
            break
    _install(mj, spec, model, data, neck, neck_meshes, neck_pivot, matrix, offset)

    _, _, _, head_inside = tree.query((skull - origin) * stretch + center)
    return {
        "version": 2,
        "skull_scale_xyz": stretch.tolist(),
        "cervical_length_m": float(length),
        "cervical_transverse_scale": float(width),
        "neutral_skull_vertices_outside": int(np.count_nonzero(~head_inside)),
        "neutral_cervical_vertices_outside": int(np.count_nonzero(~inside)),
    }
