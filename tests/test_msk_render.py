import numpy as np
import pytest

from biomhr import _msk_render as render
from biomhr.results import SkeletonFit

mj = pytest.importorskip("mujoco")


def _rig():
    time = np.array([0.0, 1.0])
    verts = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.2], [1.0, 0.0, 0.2], [0.0, 1.0, 0.2]],
        ]
    )
    conventions = {"world_up_axis": "Z"}
    return SkeletonFit(
        time,
        verts,
        np.array([[0, 1, 2]]),
        {},
        {},
        np.array([True, True]),
        conventions=conventions,
    )


def test_replay_uses_the_actual_surface_vertices_at_each_pose():
    rig = _rig()
    spec = mj.MjSpec()
    render._add_surface(
        spec, "surface", rig.bones_m[0], rig.bone_faces, [1.0, 1.0, 1.0, 1.0]
    )
    model = spec.compile()
    data = mj.MjData(model)
    scene = mj.MjvScene(model, maxgeom=16)
    options = mj.MjvOption()
    camera = mj.MjvCamera()
    mj.mjv_updateScene(
        model, data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, scene
    )
    render._update_surface(scene, 0, rig.bones_m[1], rig.bone_faces)
    np.testing.assert_allclose(scene.skinvert.reshape(-1, 3), rig.bones_m[1])
    np.testing.assert_allclose(scene.skinnormal.reshape(-1, 3), [[0.0, 0.0, 1.0]] * 3)


def test_renderer_keeps_ribs_without_the_embedded_emblem():
    pytest.importorskip("myo_sim")
    from myo_sim.build.compose import build_spec

    spec = build_spec("myofullbody")
    initial = spec.geom("torso_geom_13").meshname
    render._remove_torso_emblem(spec)
    g = spec.geom("torso_geom_13")
    assert g.meshname != initial
    replacement = spec.mesh(g.meshname)
    assert len(replacement.userface) == 5442 * 3
    np.testing.assert_allclose(replacement.scale, spec.mesh(initial).scale)
    spec.compile()
