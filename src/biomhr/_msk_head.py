"""Register the Myo skull and cervical meshes to the participant's neutral skin."""

import numpy as np
from scipy.spatial import cKDTree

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


def _install(mj, spec, model, data, body, meshes, pivot, matrix, offset, *, jaw=None):
    """Apply one rigid-body calibration to its bone and collision geometry."""
    R = data.xmat[body].reshape(3, 3)

    def placement(geom):
        if jaw is not None and geom.name.startswith("hat_jaw"):
            scale, hinge = jaw
            return scale[:, None] * matrix, scale * offset + (1 - scale) * hinge
        return matrix, offset

    fitted = []
    for i, vertices, faces in meshes:
        geom = spec.geom(model.geom(int(i)).name)
        linear, translation = placement(geom)
        points = vertices @ linear.T + translation
        fitted.append(points)
        local = (points - pivot) @ R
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
        linear, translation = placement(geom)
        geom.pos[:] = R.T @ (linear @ data.geom_xpos[i] + translation - pivot)
        stretch = np.linalg.norm(linear @ data.geom_xmat[i].reshape(3, 3), axis=0)
        if geom_type == mj.mjtGeom.mjGEOM_CAPSULE:
            geom.size[:2] *= [np.mean(stretch[:2]), stretch[2]]
        else:
            geom.size[:] *= stretch
    return fitted


def _surface_junction(surface, cervical, end):
    """Locate one joint from the neighboring bone surfaces of the reference model."""
    z = cervical[:, 2]
    patch = cervical[z >= np.quantile(z, 0.80) if end else z <= np.quantile(z, 0.20)]
    distance, index = cKDTree(surface).query(patch)
    nearest = np.argsort(distance)[:40]
    return surface[index[nearest]].mean(axis=0), patch[nearest].mean(axis=0)


def _jaw_inset(tree, vertices, hinge, clearance):
    """Fit lower-face clearance around the jaw hinge while preserving width."""
    best = np.ones(3)
    margin = 0.0
    for factor in np.linspace(1.0, 0.84, 9):
        scale = np.array([1.0, factor, factor])
        proposed = hinge + (vertices - hinge) * scale
        _, distances, _, inside = tree.query(proposed)
        if inside.all() and distances.min() > margin:
            best, margin = scale, distances.min()
        if margin >= clearance:
            break
    return best, hinge


def _connected_endpoints(
    mj, spec, data, reference, scales, shift, tree, skull, center, origin, stretch
):
    """Seat the cervical ends at T1 and the occiput with the template joint spaces."""
    rest = mj.MjData(reference)
    mj.mj_kinematics(reference, rest)

    def vertices(body, geom):
        return next(
            v
            for i, v, _ in _meshes(mj, reference, rest, reference.body(body).id)
            if reference.geom(int(i)).name == geom
        )

    cervical = vertices("neck", "hat_cervical")
    t1, lower = _surface_junction(vertices("torso", "torso_geom_12"), cervical, False)
    occiput, upper = _surface_junction(vertices("head", "hat_skull"), cervical, True)

    def scaled(point, body, factor):
        return (point - rest.body(body).xpos) * factor + data.body(body).xpos

    spine_scale = scales["torso"]
    gaps = np.linalg.norm([t1 - lower, occiput - upper], axis=1) * spine_scale
    nominal_span = np.linalg.norm(occiput - t1) * spine_scale
    lower, upper = scaled(np.stack((lower, upper)), "neck", scales["neck"])
    base = scaled(t1, "torso", spine_scale) - shift
    skull_base = (scaled(occiput, "head", scales["head"]) - origin) * stretch + center

    # Keep the proportions of the individual bones. Share the adjustment
    # between the skull's available space and the upper thoracic spine.
    axis = _unit(skull_base - base)
    excess = np.linalg.norm(skull_base - base) - 1.15 * nominal_span
    skull_shift = np.zeros(3)
    if excess > 0:
        seated = (skull - origin) * stretch + center
        thoracic_budget = 0.22 * nominal_span
        share = min(0.55 * excess, thoracic_budget)
        travel = min(excess - share, 0.15 * np.ptp(seated[:, 2]))
        for fraction in (1.0, 0.85, 0.70, 0.55, 0.40, 0.25):
            delta = -axis * (fraction * travel)
            _, dist, _, inside = tree.query(seated + delta)
            if inside.all() and dist.min() >= 0.0015:
                skull_shift = delta
                break
        skull_base += skull_shift
        thoracic_shift = axis * np.clip(
            excess - np.linalg.norm(skull_shift), 0.0, thoracic_budget
        )
        base += thoracic_shift
        local_shift = data.body("torso").xmat.reshape(3, 3).T @ thoracic_shift
        for level in range(1, 7):
            geom = spec.geom(f"torso_geom_{13 - level}")
            geom.pos[:] += (7 - level) / 6 * local_shift

    axis = _unit(skull_base - base)
    pivots = (base + 0.5 * gaps[0] * axis, skull_base - 0.5 * gaps[1] * axis)
    near = (base + gaps[0] * axis, skull_base - gaps[1] * axis)
    return (lower, upper), pivots, near, skull_shift


def register_surfaces(
    mj, spec, model, data, rig, scales, *, reference=None, shift=None
):
    """Fit the bone shapes inside the skin and register the neck to its neighbors."""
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
    cervical = np.concatenate([vertices for _, vertices, _ in neck_meshes])
    registration = {"version": 2}
    jaw_inset = None
    if reference is None:
        lower, upper = np.quantile(cervical[:, 2], [0.12, 0.88])
        start = cervical[cervical[:, 2] <= lower].mean(axis=0)
        end = cervical[cervical[:, 2] >= upper].mean(axis=0)
        axis = _unit(end - start)
        projected = (cervical - start) @ axis
        start, end = (
            start + np.array([projected.min(), projected.max()])[:, None] * axis
        )
        direction = _unit(skull_pivot - neck_pivot)
        first = neck_pivot - 0.002 * direction
        last = first + length * direction
    else:
        (start, end), pivots, (first, last), skull_shift = _connected_endpoints(
            mj,
            spec,
            data,
            reference,
            scales,
            shift,
            tree,
            skull,
            center,
            origin,
            stretch,
        )
        registration = {
            "version": 3,
            "neck_pivot_offset_m": (_MHR_TO_MYO.T @ (pivots[0] - neck_pivot)).tolist(),
            "head_pivot_offset_m": (_MHR_TO_MYO.T @ (pivots[1] - skull_pivot)).tolist(),
        }
        neck_pivot, skull_pivot = pivots
        center += skull_shift
        if "c_jaw" in rig.index:
            jaw_vertices = next(
                vertices
                for i, vertices, _ in head_meshes
                if model.geom(int(i)).name == "hat_jaw"
            )
            hinge = _MHR_TO_MYO @ rig.rest[rig.index["c_jaw"]]
            jaw_inset = _jaw_inset(
                tree,
                (jaw_vertices - origin) * stretch + center,
                hinge,
                0.065 * skull_height,
            )
            registration["jaw_sagittal_scale"] = float(jaw_inset[0][1])
    upper_bones = _install(
        mj,
        spec,
        model,
        data,
        head,
        head_meshes,
        skull_pivot,
        np.diag(stretch),
        center - origin * stretch,
        jaw=jaw_inset,
    )
    source_axis = _unit(end - start)
    target_axis = _unit(last - first)
    orient = _align(source_axis, target_axis)
    longitudinal = np.outer(source_axis, source_axis)
    # The published spine scale controls the width. The neck pivots control length.
    transverse_scale = scales["torso"] / scales["neck"]
    length = np.linalg.norm(last - first)
    axial_scale = length / np.linalg.norm(end - start)
    transverse = np.eye(3) - longitudinal
    lateral = np.zeros_like(transverse)
    if reference is not None:
        side = _unit(np.array([1.0, 0.0, 0.0]) - source_axis[0] * source_axis)
        lateral = np.outer(side, side)
    sagittal = transverse - lateral
    for step in range(6 if reference is None else 9):
        depth = transverse_scale * 0.94**step
        width = transverse_scale * 0.94 ** max(0, step - 5)
        matrix = orient @ (
            axial_scale * longitudinal + width * lateral + depth * sagittal
        )
        offset = first - matrix @ start
        _, _, _, inside = tree.query(cervical @ matrix.T + offset)
        if inside.all():
            break
    _install(mj, spec, model, data, neck, neck_meshes, neck_pivot, matrix, offset)

    _, _, _, head_inside = tree.query(np.concatenate(upper_bones))
    return {
        **registration,
        "skull_scale_xyz": stretch.tolist(),
        "cervical_length_m": float(length),
        "cervical_axial_scale": float(axial_scale * scales["neck"] / scales["torso"]),
        "cervical_transverse_scale": float(min(width, depth)),
        "neutral_skull_vertices_outside": int(np.count_nonzero(~head_inside)),
        "neutral_cervical_vertices_outside": int(np.count_nonzero(~inside)),
    }
