import numpy as np
from biomhr import _clinical as c


def test_native_joint_forward_inverse_roundtrip():
    native = c.joint_metadata()
    wanted = {d["native_joint"] for d in c.coordinate_definitions()}
    for spec in native["joints"]:
        if spec["name"] not in wanted:
            continue
        q = np.array(
            [
                [v["defaultValue"] + 0.05 * i for v in spec["coordinates"]]
                for i in [1.0, 2.0, 3.0, 4.0]
            ]
        )
        r = c.forward_native(spec, q)
        restored, valid, residual, _, _ = c.inverse_native(
            spec, r, np.ones(len(q), bool), np.arange(len(q)) / 100
        )
        np.testing.assert_allclose(
            c.forward_native(spec, restored), r, atol=1e-7, err_msg=spec["name"]
        )
        assert np.max(residual) < 1e-5


def test_simm_spline_reproduces_own_knots():
    for spec in c.joint_metadata()["joints"]:
        for i, entry in enumerate(spec.get("spatialTransform", [])[:3]):
            f = entry["function"]
            if f["type"] == "spline":
                np.testing.assert_allclose(
                    c._spline(spec, i, np.array(f["x"])), f["y"], atol=1e-12
                )
