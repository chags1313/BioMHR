import numpy as np
import pytest

from biomhr._msk_paths import SkinClipper, contained_segments


_VERTICES = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
)
_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ]
)


@pytest.mark.parametrize("fallback", [False, True])
def test_clip_finds_an_outside_gap_between_two_inside_endpoints(fallback):
    vertices = np.concatenate([_VERTICES, _VERTICES + [2.0, 0.0, 0.0]])
    faces = np.concatenate([_FACES, _FACES + len(_VERTICES)])
    clipper = SkinClipper(faces, len(vertices))
    if fallback:
        clipper.lib = None
    path = np.array(
        [
            [[0.25, 0.5, 0.5], [2.75, 0.5, 0.5]],
            [[0.1, 0.4, 0.3], [0.9, 0.4, 0.3]],
            [[1.2, 0.5, 0.5], [1.8, 0.5, 0.5]],
        ]
    )
    ids, bounds = clipper.clip(vertices, path)
    np.testing.assert_array_equal(ids, [0, 0, 1])
    clipped = contained_segments(path, ids, bounds)
    np.testing.assert_allclose(
        clipped[:, :, 0], [[0.25, 1.0], [2.0, 2.75], [0.1, 0.9]], atol=0.001
    )
    assert clipped[0, 1, 0] <= 1.0 + 1e-8 and clipped[1, 0, 0] >= 2.0 - 1e-8


def test_clip_rejects_an_open_skin_surface():
    with pytest.raises(ValueError, match="closed"):
        SkinClipper(_FACES[:-1], len(_VERTICES))
