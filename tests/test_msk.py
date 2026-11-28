from dataclasses import replace

import numpy as np
import pytest

from biomhr.msk import AppliedWrench, AttachedMass, calibrate_msk, fit_msk, solve_msk
from biomhr.results import SkinFit, SkeletonFit

mj = pytest.importorskip("mujoco")
pytest.importorskip("osqp")


def _rig_and_model():
    spec = mj.MjSpec.from_string("""<mujoco>
      <worldbody>
        <body name="pelvis" pos="0 0 1">
          <freejoint/>
          <geom type="sphere" size=".1" mass="50"/>
          <body name="torso">
            <joint name="lean" axis="0 1 0"/>
            <geom pos="0.4 0 0" type="sphere" size=".08" mass="20"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    time = np.arange(9) / 30
    rotations = {
        name: np.tile(np.eye(3), (len(time), 1, 1)) for name in ("pelvis", "torso")
    }
    origins = {name: np.tile([0.0, 0.0, 1.0], (len(time), 1)) for name in rotations}
    rig = SkeletonFit(
        time,
        np.empty((len(time), 0, 3)),
        np.empty((0, 3), int),
        rotations,
        origins,
        np.ones(len(time), bool),
        conventions={"world_up_axis": "Z"},
    )
    calibration = calibrate_msk(
        rig,
        mass_kg=70.0,
        model=spec,
        body_map={name: name for name in rotations},
        frame_offsets={name: np.eye(3) for name in rotations},
    )
    return rig, calibration


def test_fit_and_point_mass_load_analytic():
    rig, calibration = _rig_and_model()
    fit = fit_msk(rig, calibration=calibration)
    unloaded = solve_msk(fit)
    loaded = solve_msk(fit, payloads=[AttachedMass("torso", 3.0, (0.5, 0.0, 0.0))])
    assert loaded.joint_names.tolist() == ["lean"]
    np.testing.assert_allclose(
        fit.body_origins_m["torso"], rig.body_origins_m["torso"], atol=1e-9
    )
    np.testing.assert_allclose(loaded.payload_force_n[:, 0, 2], -3 * 9.80665)
    np.testing.assert_allclose(
        loaded.root_residual[:, 2] - unloaded.root_residual[:, 2], 3 * 9.80665
    )
    np.testing.assert_allclose(
        loaded.joint_loads[:, 0] - unloaded.joint_loads[:, 0], -3 * 9.80665 * 0.5
    )
    np.testing.assert_allclose(loaded.joint_power_w, 0.0, atol=1e-10)


def test_measured_contact_and_gap():
    rig, calibration = _rig_and_model()
    rig.valid[4] = False
    fit = fit_msk(rig, calibration=calibration)
    measured = AppliedWrench(
        "pelvis", [0, 0, 70 * 9.80665], [0.0, 0.0, 0.0], ground_label="plate"
    )
    solved = solve_msk(fit, wrenches=[measured])
    assert solved.ground_labels.tolist() == ["plate"]
    assert not solved.valid[4] and np.isnan(solved.joint_loads[4]).all()
    np.testing.assert_allclose(solved.ground_force_n[solved.valid, 0, 2], 70 * 9.80665)
    np.testing.assert_allclose(solved.root_residual[solved.valid, :3], 0.0, atol=1e-8)
    with pytest.raises(ValueError, match="measured or estimated"):
        solve_msk(fit, wrenches=[measured], ground="standing")


def test_skin_fit_uses_one_articulated_myo_model():
    pytest.importorskip("myo_sim")
    from biomhr._msk_direct import MHRTargets
    from biomhr._msk_hands import _mhr_basis, _model_basis

    names = ["root", "c_spine3", "c_neck", "c_head", "c_head_null"]
    positions = [[0, 92, 0], [0, 124, 0], [0, 134, 4], [0, 144, 6], [0, 162, 6]]
    side_names = [
        "uparm",
        "lowarm",
        "wrist",
        "wrist_twist",
        "middle1",
        "pinky1",
        "index1",
        "middle2",
        "middle3",
        "middle_null",
        "upleg",
        "lowleg",
        "talocrural",
        "subtalar",
        "ball",
    ]
    side_positions = np.array(
        [
            [17, 128, 0],
            [19, 101, 0],
            [20, 76, 0],
            [20, 76, 0],
            [20, 70, 0],
            [18, 70, 0],
            [22, 70, 0],
            [20, 66, 0],
            [20, 63, 0],
            [20, 61, 0],
            [7, 89, 2],
            [8, 48, 3],
            [8, 8, 2],
            [8, 4, -2],
            [8, 4, 13],
        ]
    )
    for side, sign in [("r", -1), ("l", 1)]:
        names.extend([f"{side}_{name}" for name in side_names])
        positions.extend(side_positions * [sign, 1, 1])
    neutral = np.column_stack(
        (positions, np.tile([0.0, 0.0, 0.0, 1.0], (len(names), 1)))
    )
    time = np.arange(10) / 30
    states = np.broadcast_to(neutral, (len(time), *neutral.shape)).copy()
    skin = SkinFit(
        time,
        np.empty((len(time), 0, 3)),
        np.empty((0, 3), int),
        states,
        np.empty((len(time), 0)),
        np.empty((len(time), 0)),
        np.asarray(names),
        np.empty((len(time), 0, 3)),
        np.empty(0, str),
        np.ones(len(time), bool),
        {"scale": 1.0},
        np.eye(3),
        np.zeros(3),
        {"neutral_state_cm": neutral},
    )
    cal = calibrate_msk(skin, mass_kg=70.0)
    assert len(cal.digits) == 2
    digit = next(d for d in cal.digits if d.side == "r")
    rest = mj.MjData(cal.model)
    mj.mj_kinematics(cal.model, rest)
    to_mhr = _mhr_basis(MHRTargets(skin), "r") @ _model_basis(cal.model, rest, "r").T
    wrist = rest.body("lunate_r").xpos.copy()
    q = cal.model.joint("pm3_flexion_r").qposadr.item()
    expected = np.linspace(0.0, 0.43, len(time))
    for i, angle in enumerate(expected):
        rest.qpos[q] = angle
        mj.mj_kinematics(cal.model, rest)
        end = rest.body(digit.bodies[-1])
        native = np.vstack(
            [rest.body(name).xpos for name in digit.bodies]
            + [end.xpos + end.xmat.reshape(3, 3) @ digit.tip]
        )
        states[i, [names.index(n) for n in digit.nodes], :3] = (
            neutral[names.index("r_wrist"), :3] + (native - wrist) @ to_mhr.T * 100
        )
    fit = fit_msk(skin, calibration=cal, iterations=2)
    assert fit.quality["direct_mhr"]
    assert fit._skin is skin and fit.valid.all()
    assert {"toes_r", "toes_l", "head"} <= set(fit.body_origins_m)
    assert {"mtp_angle_r", "ankle_angle_r", "elbow_flexion_r"} <= set(
        fit.model_coordinates()
    )
    assert fit.calibration.scales["foot_r"] != fit.calibration.scales["shank_r"]
    assert fit.angles().values.shape[0] == len(time)
    assert fit.quality["digit_tracking"]["moving_digits"] == ["r_middle1"]
    np.testing.assert_allclose(fit.qpos[:, q], expected, atol=0.04)
    coord = fit.model_coordinates()["pm3_flexion_r"]
    np.testing.assert_allclose(coord, np.degrees(fit.qpos[:, q]))
    assert "r_middle_null" in fit.position_error_m
    locked = cal.model.jnt_dofadr[cal.model.joint("pm3_flexion_r").id]
    assert locked in cal.coordinates.locked
    flagged = replace(
        fit,
        quality={
            **fit.quality,
            "wrist_outside_template_frame_indices": {"deviation_r": [0, 3]},
        },
    )
    angles = flagged.angles()
    right_wrist = list(angles.names).index("r_wrist_flexion")
    left_wrist = list(angles.names).index("l_wrist_flexion")
    assert not angles.valid[[0, 3], right_wrist].any()
    assert angles.valid[[0, 3], left_wrist].all()
