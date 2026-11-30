import numpy as np

import biomhr as bio
from biomhr._scene import (
    SceneCloud, SoleSamples, camera_to_floor_rotation, place_floor, scene_planes_world,
)
from biomhr.volume import _mesh_volume


def test_closed_volume_is_invariant_to_translation():
    mesh = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    np.testing.assert_allclose(_mesh_volume(mesh + [15, -9, 21], faces), 1 / 6)
    assert np.isnan(_mesh_volume(mesh, faces[:-1]))


def test_depth_floor_uses_the_surface_supported_by_soles():
    up = np.array([0.08, -0.95, -0.21])
    up /= np.linalg.norm(up)
    rotation = camera_to_floor_rotation(up)
    origin = np.array([0, 1.5, 0])
    rng = np.random.default_rng(38)
    floor = np.column_stack([rng.uniform(-2.0, 2.0, 900), rng.normal(0, 0.005, 900),
                             rng.uniform(-3.8, -1.2, 900)])
    table = np.column_stack([rng.uniform(-1.3, 0.9, 1500), rng.normal(0.8, 0.006, 1500),
                             rng.uniform(-3.3, -1.4, 1500)])
    wall = np.column_stack([rng.uniform(-2, 2, 700), rng.uniform(0.1, 3.0, 700),
                            rng.normal(-4.0, 0.007, 700)])
    K = np.array([[400., 0, 320], [0, 400., 240], [0, 0, 1]])

    def cloud(world):
        xyz = ((world - origin) @ rotation * 0.93).astype(np.float32)
        pixel = xyz @ K.T
        return SceneCloud(
            xyz, np.zeros_like(xyz, dtype=np.uint8), pixel[:, :2] / pixel[:, 2:],
            np.full((12, 12), -1), np.arange(7), (480, 640),
        )

    feet = np.repeat([[0.10, 0, -2.6], [-0.12, 0, -2.55]], 4, axis=0).reshape(2, 4, 3)
    feet = np.repeat(feet[None], 12, axis=0)
    feet[..., 0] += rng.normal(0, 0.015, feet.shape[:-1])
    feet = (feet - origin) @ rotation
    pixel = feet @ K.T
    soles = SoleSamples(feet, pixel[..., :2] / pixel[..., 2:], np.full(feet.shape[:-1], 0.02),
                        np.arange(len(feet)) / 10)
    reconstructed = cloud(np.concatenate([wall, table, floor]))
    choice = place_floor(reconstructed, soles)
    assert choice.floor_index is not None
    assert choice.rotation[1] @ up > 0.999
    assert abs(choice.height_m - origin[1]) < 0.01
    camera = bio.Camera(K, world_rotation=choice.rotation, world_translation_m=origin)
    eq = scene_planes_world(choice, camera)[choice.floor_index]
    np.testing.assert_allclose(eq, [0, 1, 0, 0], atol=.002)
    assert place_floor(cloud(np.concatenate([wall, table])), soles).floor_index is None
    assert place_floor(reconstructed, None).floor_index is None


def test_scene_arrays_and_ply_roundtrip(tmp_path):
    scene = bio.SceneFit(
        np.array([[1., 0, -2]]), np.array([[213, 221, 119]], np.uint8), np.array([0]),
        np.array([[0., 1., 0., 0.]]), 0, np.array([2.1]),
        np.empty((0, 3)), np.eye(3), np.eye(3), np.zeros(3),
        {"floor_source": "test", "floor_height_m": 0.0},
    )
    loaded = bio.load_fit(scene.save(tmp_path / "scene.npz"))
    np.testing.assert_array_equal(loaded.plane_id, scene.plane_id)
    assert loaded.floor_plane_id == 0
    assert loaded.export_ply(tmp_path / "scene.ply").read_text().endswith(
        "1.000000 0.000000 -2.000000 213 221 119 0\n"
    )
