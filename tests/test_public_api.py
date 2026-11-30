import json
import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import biomhr as bio
from biomhr.inputs import POSE_TARGETS, _input_table
from biomhr.measurements import _perimeter


def test_custom_coordinate_map_and_missing_data():
    frame = pd.DataFrame(
        {
            "second": [0.0, 0.1],
            "marker_x": [10.0, np.nan],
            "marker_y": [20.0, 20.0],
            "marker_z": [30.0, 30.0],
            "marker_confidence": [0.8, 1.0],
        }
    )
    mapping = bio.MarkerMap(
        names={"marker": "LASI"},
        time_column="second",
        units="cm",
        axes=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )
    out = _input_table(frame, "markers", mapping)
    assert out.names == ("LASI",)
    np.testing.assert_allclose(out.points[0, 0], [-0.2, 0.1, 0.3])
    np.testing.assert_allclose(out.confidence[:, 0], [0.8, 0.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        _input_table(frame.assign(second=0.1), "markers", mapping)


def test_mesh_circumference_with_unrelated_surface():
    mesh = pytest.importorskip("trimesh")
    torso = mesh.creation.cylinder(radius=0.15, height=0.5, sections=96)
    limb = mesh.creation.cylinder(radius=0.05, height=0.5, sections=48)
    limb.apply_translation([0.3, 0.0, 0.0])
    body = mesh.util.concatenate(torso, limb)
    plane = bio.MeasurementPlane(point_m=(0.0, 0.0, 0.03), normal=(0.0, 0.0, 1.0))
    circumference = _perimeter(body.vertices, body.faces, plane)
    assert circumference == pytest.approx(2 * np.pi * 0.15, rel=0.001)


@pytest.fixture(scope="module")
def native():
    pytest.importorskip("torch")
    checkpoint = os.environ.get("BIOMHR_MODEL_PATH")
    if not checkpoint or not Path(checkpoint).is_file():
        pytest.skip("Set BIOMHR_MODEL_PATH to run the reference model tests.")
    bio.configure(model_path=checkpoint)
    return pd.DataFrame(
        {
            "time_s": np.arange(8) / 30,
            "identity_coeffs": [np.zeros(45)] * 8,
            "model_parameters": [np.zeros(204)] * 8,
        }
    )


def test_native_shape_sources_and_height(native):
    sam = native.rename(
        columns={
            "identity_coeffs": "shape_params",
            "model_parameters": "mhr_model_params",
        }
    )
    instant = sam.rename(columns={"mhr_model_params": "mhr_params"})
    shape = bio.skin_fit_shape(sam, source="sam3d", height_m=1.7)
    other = bio.skin_fit_shape(instant, source="instanthmr", height_m=1.7)
    np.testing.assert_array_equal(shape.vertices_m, other.vertices_m)
    values = shape.get_body_measurements()["value"]
    assert values["height"] == pytest.approx(170.0, rel=1e-6)
    assert 50.0 < values["waist_circumference"] < 150.0
    assert values["waist_to_hip_ratio"] == pytest.approx(
        values["waist_circumference"] / values["hip_circumference"]
    )


def test_volume_constraint_preserves_stature_and_updates_pose_shape(native):
    prior = bio.VolumeConstraint.from_mass(72, body_fat_fraction=0.21)
    assert prior.volume_m3 == pytest.approx(72 * (0.21 / 900 + 0.79 / 1100))
    assert bio.VolumeConstraint.from_mass(72, density_kg_m3=1000).volume_m3 == 0.072
    alternate = bio.VolumeConstraint.from_mass(72, height_m=1.73, age_years=39, sex="female")
    expected_fat = (1.20 * 72 / 1.73**2 + 0.23 * 39 - 5.4) / 100
    assert alternate.body_fat_fraction == pytest.approx(expected_fat)

    shape = bio.skin_fit_shape(native, source="mhr", height_m=1.73, volume_constraint=prior)
    assert np.ptp(shape.vertices_m[:, 1]) == pytest.approx(1.73, rel=1e-6)
    assert shape.get_body_volume(units="m3") == pytest.approx(prior.volume_m3, rel=0.02)
    assert shape.get_body_measurements().loc["body_volume", "units"] == "L"
    skin = bio.skin_fit_pose(native, source="mhr", shape=shape)
    assert skin.get_body_volume() == pytest.approx(shape.get_body_volume())
    assert skin.get_body_volume(frame=0) == pytest.approx(shape.get_body_volume(), rel=1e-5)
    assert shape.quality["volume_constraint"]["initial_volume_m3"] != pytest.approx(prior.volume_m3)
    pixels = pd.DataFrame({"time_s": [0.0], "left_hip_x": [250], "left_hip_y": [320],
                           "right_hip_x": [290], "right_hip_y": [320]})
    initialized = bio.skin_fit_shape(pixels, source="rtmw", height_m=1.73, volume_constraint=prior)
    assert initialized.quality["shape_initialization"] == "reference_mhr"
    assert initialized.get_body_volume(units="m3") == pytest.approx(prior.volume_m3, rel=0.02)


def test_instanthmr_camera_to_world_placement(native):
    from scipy.spatial.transform import Rotation

    frame = native.rename(
        columns={"identity_coeffs": "shape_params", "model_parameters": "mhr_params"}
    )
    neutral = bio.skin_fit_pose(frame, source="instanthmr")
    camera_t = np.broadcast_to([0.15, -0.3, 3.0], (len(frame), 3)).copy()
    camera_t[-1] = np.nan
    frame = frame.assign(camera_translation_m=list(camera_t))
    mhr_to_camera = np.diag([1.0, -1.0, -1.0])
    mhr_to_world = Rotation.from_euler("zx", [20, 78], degrees=True).as_matrix()
    rotation = mhr_to_world @ mhr_to_camera
    origin = np.array([0.1, 0.2, 1.5])
    K = np.diag([900.0, 900.0, 1.0])
    camera = bio.Camera(K, world_rotation=rotation, world_translation_m=origin)
    placed = bio.skin_fit_pose(
        frame,
        source="instanthmr",
        coordinate_frame="camera",
        camera=camera,
        up_axis="Z",
    )
    expected_translation = camera_t[:-1] @ rotation.T + origin
    np.testing.assert_allclose(placed.world_translation_m[:-1], expected_translation)
    np.testing.assert_allclose(
        placed.skin_m[:-1],
        neutral.skin_m[:-1] @ mhr_to_world.T + expected_translation[:, None, :],
        atol=3e-7,
    )
    assert placed.quality["world_calibrated"]
    assert placed.valid[:-1].all() and not placed.valid[-1]
    assert placed.quality["render_camera"]["position_world_m"] == origin.tolist()


def test_instanthmr_camera_vertical_sign_during_squat(native):
    from biomhr.skin import _runtime

    frame = native.rename(
        columns={"identity_coeffs": "shape_params", "model_parameters": "mhr_params"}
    )
    params = np.stack(frame.mhr_params)
    runtime = _runtime()
    for side in ("r", "l"):
        params[:, runtime.param_names.index(f"{side}_knee_bend")] = np.linspace(
            0, 0.95, len(frame)
        )
    frame = frame.assign(mhr_params=list(params))
    relative = bio.skin_fit_pose(frame, source="instanthmr")
    sole_height = relative.skin_m[..., 1].min(axis=1)
    # The subject moves down in camera coordinates as the knees bend.
    raw_t = np.column_stack(
        (np.zeros(len(frame)), sole_height, np.full(len(frame), 3.0))
    )
    frame = frame.assign(camera_translation_m=list(raw_t))
    preview = bio.skin_fit_pose(frame, source="instanthmr", coordinate_frame="camera")
    np.testing.assert_allclose(preview.skin_m[..., 1].min(axis=1), 0, atol=1e-6)
    assert not preview.quality["world_calibrated"]

    raw_world = bio.skin_fit_pose(
        frame, source="instanthmr", coordinate_frame="world", world_translation_m=raw_t
    )
    assert np.ptp(raw_world.skin_m[..., 1].min(axis=1)) > 0.1


def test_marker_and_pose_adapters(native):
    baseline = bio.skin_fit_pose(native, source="mhr")
    options = bio.SkinOptions(
        calibration_steps=15, coarse_steps=20, refine_steps=16, smoothing_seconds=0
    )
    markers = {"time_s": baseline.time_s}
    for name, p in zip(baseline.marker_names, baseline.markers_m.transpose(1, 0, 2)):
        markers.update({f"{name}_{axis}": p[:, i] for i, axis in enumerate("xyz")})
    skin = bio.skin_fit_markers(pd.DataFrame(markers), options=options)
    assert skin.valid.all() and skin.quality["world_calibrated"]
    assert np.median(skin.quality["landmark_rmse_mm"]) < 35.0
    pose = {"time_s": baseline.time_s}
    for name, joint in POSE_TARGETS.items():
        p = baseline.state_cm[:, list(baseline.rig_names).index(joint), :3] / 100
        pose.update({f"{name}_{axis}": p[:, i] for i, axis in enumerate("xyz")})
    skin = bio.skin_fit_pose(
        pd.DataFrame(pose), source="mediapipe", shape=baseline.shape, options=options
    )
    assert skin.valid.all() and not skin.quality["world_calibrated"]
    assert np.median(skin.quality["landmark_rmse_mm"]) < 35.0
    camera_xyz = (baseline.state_cm[:, :, :3] / 100) * [1.0, -1.0, -1.0] + [
        0.0,
        1.0,
        4.0,
    ]
    K = np.array([[950.0, 0.0, 320.0], [0.0, 950.0, 240.0], [0.0, 0.0, 1.0]])
    for name, joint in POSE_TARGETS.items():
        p = camera_xyz[:, list(baseline.rig_names).index(joint)] @ K.T
        for i, axis in enumerate("xy"):
            pose[f"{name}_{axis}"] = p[:, i] / p[:, 2]
    skin = bio.skin_fit_pose(
        pd.DataFrame(pose),
        source="rtmw",
        shape=baseline.shape,
        options=options,
        camera=bio.Camera(K),
        up_axis="Z",
    )
    assert skin.valid.all() and not skin.quality["world_calibrated"]
    assert np.median(skin.quality["pixel_residual"]) < 20.0


def test_smpl_converter_contract(native):
    class Converter:
        def convert_smpl2mhr(self, *, smpl_vertices, single_identity):
            assert smpl_vertices.shape == (len(native), 6890, 3)
            assert single_identity
            params = {
                "lbs_model_params": np.stack(native.model_parameters),
                "identity_coeffs": np.zeros((1, 45)),
            }
            return SimpleNamespace(result_parameters=params)

    frame = pd.DataFrame(
        {"time_s": native.time_s, "vertices_m": [np.zeros((6890, 3))] * len(native)}
    )
    skin = bio.skin_from_smpl(frame, converter=Converter())
    assert skin.valid.all() and skin.skin_m.shape[0] == len(native)


@pytest.fixture(scope="module")
def trial(native):
    pytest.importorskip("myo_sim")
    return bio.fit_msk(
        native,
        source="mhr",
        coordinate_frame="world",
        world_translation_m=(0.0, 0.0, 0.0),
        mass_kg=65.0,
        ground="standing",
        loads=[bio.AttachedMass("hand_r", 2.0)],
    )


def test_loaded_dynamics_and_roundtrip(trial, tmp_path):
    assert trial.skeleton.quality["direct_mhr"]
    assert "r_shoulder_abduction" in trial.get_joint_angles()
    assert "hip_flexion_r" in trial.get_model_coordinates()
    assert trial.get_joint_angular_velocities().attrs["units"] == "deg/s"
    assert trial.get_muscle_activations().shape == (len(trial.time_s), 416)
    active = trial.get_muscle_activations().to_numpy()
    assert np.nanmin(active) >= 0.0 and np.nanmax(active) <= 1.0
    assert np.nanmax(trial.get_tendon_forces().to_numpy()) > 0.0
    y = trial.get_grf()[["right.y", "left.y"]].sum(axis=1)
    np.testing.assert_allclose(y, 67.0 * 9.80665, rtol=0.01)
    quality = trial.dynamics.quality
    assert quality["floor_height_source"] == "skin_soles"
    assert quality["ground_contact_source"] == "skin_soles"
    floor = quality["floor_height_m"]
    assert floor == pytest.approx(trial.skin.skin_m[:, :, 1].min(), abs=1e-3)
    clearance = trial.get_foot_clearance()
    assert list(clearance.columns) == ["right_sole", "left_sole"]
    assert clearance.attrs["units"] == "m"
    assert clearance.attrs["floor_height_m"] == floor
    np.testing.assert_allclose(clearance, 0.0, atol=1e-3)
    np.testing.assert_allclose(
        trial.get_foot_clearance(floor_height_m=floor - 0.03), clearance + 0.03
    )
    transform = np.asarray(trial.skeleton.quality["input_to_z_up"])
    np.testing.assert_allclose(trial.dynamics.ground_cop_m @ transform[2], floor)
    paths = trial.save(tmp_path)
    assert all(path.is_file() for path in paths.values())
    loaded = bio.load_trial(tmp_path, restore_model=True)
    pd.testing.assert_frame_equal(loaded.get_joint_angles(), trial.get_joint_angles())
    pd.testing.assert_frame_equal(loaded.get_tendon_forces(), trial.get_tendon_forces())
    pd.testing.assert_frame_equal(
        loaded.get_body_measurements(), trial.get_body_measurements()
    )
    np.testing.assert_allclose(
        loaded.calibration.model.site_pos, trial.calibration.model.site_pos, atol=1e-7
    )


def test_full_named_exports(trial, tmp_path):
    paths = trial.export(tmp_path)
    assert all(p.is_file() for p in paths.values())
    metadata = json.loads(paths["output_definitions"].read_text())
    assert len(metadata["clinical_coordinates"]) == 26
    assert "Right shoulder abduction" in pd.read_csv(paths["clinical_joint_angles"]).columns
    assert "Body volume" in pd.read_csv(paths["body_measurements"]).measurement.values
    for key in ("muscle_activations", "tendon_forces", "musculotendon_lengths"):
        table = pd.read_csv(paths[key])
        assert table.shape == (len(trial.time_s), 417)
        assert "Right deltoid (middle)" in table
        row = next(s for s in metadata["outputs"][key]["series"] if s["id"] == "DELT2")
        assert row["header"] == row["name"] == "Right deltoid (middle)"
    assert "foot_clearance" in paths and "root_residual" in paths and "payload_forces" in paths


def test_floor_uses_supported_soles(trial):
    from biomhr._msk_ground import estimate_floor, sole_contacts

    skin = trial.skin
    points = skin.skin_m.copy()
    left = skin.shape.vertices_m[:, 0] > 0
    points[:, left, 1] += 0.07
    points[0, :, 1] -= 0.25
    points[3:5, :, 1] += 0.12
    frames = np.arange(len(trial.time_s))
    support = np.broadcast_to([False, True], (len(frames), 2))
    transform = np.asarray(trial.skeleton.quality["input_to_z_up"])
    contacts = sole_contacts(replace(skin, skin_m=points), frames, transform)
    height = estimate_floor(contacts, frames, skin.time_s, support)
    assert height == pytest.approx(points[-1, left, 1].min(), abs=1e-3)


def test_estimated_forces_follow_the_current_footprint(trial):
    from scipy.spatial import ConvexHull

    from biomhr._msk_ground import sole_contacts

    skin = trial.skin
    neutral = skin.shape.vertices_m
    right = (neutral[:, 0] < 0) & (neutral[:, 1] < 0.065)
    left = (neutral[:, 0] > 0) & (neutral[:, 1] < 0.065)
    points = skin.skin_m.copy()
    points[:, left, 0] += 0.10
    points[4:, right, 1] += 0.08
    points[6:, right, 1] -= 0.16
    skin = replace(skin, skin_m=points)
    skeleton = replace(trial.skeleton, _skin=skin)
    result = bio.muscles_from_skel(skeleton, ground="standing", recruitment=False)

    np.testing.assert_array_equal(result.ground_force_n[4:, 0], 0.0)
    assert np.isnan(result.ground_cop_m[4:, 0]).all()
    transform = np.asarray(skeleton.quality["input_to_z_up"])
    frames = np.arange(len(trial.time_s))
    contact_xy = sole_contacts(skin, frames, transform)[-1, 1, :, :2]
    hull = ConvexHull(contact_xy)
    cop = result.ground_cop_m[4:, 1] @ transform.T
    assert np.isfinite(cop).all()
    assert (cop[:, :2] @ hull.equations[:, :2].T + hull.equations[:, 2] < 1e-8).all()
    np.testing.assert_allclose(cop[:, 2], result.quality["floor_height_m"])


def test_notebook_displays(trial, tmp_path):
    pytest.importorskip("plotly")
    fig = trial.render_3d()
    assert {obj.name for obj in fig.data if obj.showlegend is not False} == {
        "Skin",
        "Bones",
        "Muscles",
        "Floor",
        "GRF · right",
        "GRF · left",
    }
    assert fig.layout.legend.y < 0
    assert fig.layout.scene.camera.eye.y < 0
    assert '"displaylogo": false' in fig.to_html(include_plotlyjs=False)
    floor = next(trace for trace in fig.data if trace.name == "Floor")
    assert min(np.ptp(floor.x), np.ptp(floor.y)) >= 2.5
    assert any(
        trace.type == "scatter3d" and trace.legendgroup == "floor" for trace in fig.data
    )

    larger = trial.render_3d(
        view="top",
        floor_size_m=(3.5, 4.0),
        floor_grid_m=None,
        layers="bones",
        show_grf=False,
    )
    floor = next(trace for trace in larger.data if trace.name == "Floor")
    np.testing.assert_allclose([np.ptp(floor.x), np.ptp(floor.y)], [3.5, 4.0])
    assert len(larger.data) == 2

    custom = trial.render_3d(
        view="left side",
        layers=("bones",),
        show_grf=False,
        show_floor=False,
        background_color="#e6eef6",
        colors={"bones": "navy"},
        legend_labels={"bones": "MyoFullBody"},
    )
    assert custom.layout.scene.camera.eye.x > 2.0
    assert len(custom.data) == 1
    assert custom.data[0].name == "MyoFullBody"
    assert custom.data[0].color == "rgb(0,0,128)"
    assert custom.layout.paper_bgcolor == "rgb(230,238,246)"

    transform = np.asarray(trial.skeleton.quality["input_to_z_up"])
    expected_tips = (
        trial.dynamics.ground_cop_m[0] + 0.001 * trial.dynamics.ground_force_n[0]
    ) @ transform.T
    tips = [[obj.x[0], obj.y[0], obj.z[0]] for obj in fig.data if obj.type == "cone"]
    np.testing.assert_allclose(tips, expected_tips)
    arrows = [obj for obj in fig.data if obj.name and obj.name.startswith("GRF")]
    assert len({obj.line.color for obj in arrows}) == 1
    tails = [[obj.x[0], obj.y[0], obj.z[0]] for obj in arrows]
    np.testing.assert_allclose(tails, trial.dynamics.ground_cop_m[0] @ transform.T)
    if not os.environ.get("MUJOCO_GL"):
        pytest.skip("Set MUJOCO_GL to enable offscreen image and video tests.")
    pytest.importorskip("IPython")
    video_path = tmp_path / "trial.mp4"
    image = trial.render_image(size=256, view="frontal", background_color="#dce8f4")
    video = trial.render_video(size=256, view="rotate", save=True, filename=video_path)
    assert image.data.startswith(b"\x89PNG") and image._repr_png_()
    assert "<video" in video._repr_html_()
    assert video_path.read_bytes()[4:8] == b"ftyp"
    from PIL import Image

    rendered = Image.open(BytesIO(image.data))
    np.testing.assert_allclose(rendered.getpixel((0, 0)), [220, 232, 244], atol=2)
    no_grf = trial.render_image(
        size=256, view="frontal", background_color="#dce8f4", show_grf=False
    )
    without_grf = Image.open(BytesIO(no_grf.data))
    changed = np.any(np.asarray(rendered) != np.asarray(without_grf), axis=2)
    assert np.count_nonzero(changed) > 20


def test_signal_plot_styling(trial, monkeypatch):
    pytest.importorskip("plotly")
    import plotly.io as pio

    name = "r_shoulder_abduction"
    default = trial.plot(trial.get_joint_angles(), names=[name])
    assert default.layout.plot_bgcolor == "rgb(235,237,240)"
    assert default.layout.paper_bgcolor == "#ffffff"
    assert default.layout.xaxis.gridcolor == "#ffffff"
    assert default.layout.yaxis.gridcolor == "#ffffff"
    assert default.layout.yaxis.zerolinecolor == "#000000"
    assert default.layout.xaxis.title.text == "TIME (S)"
    assert default.layout.yaxis.title.text == "DEG"
    fig = trial.plot(
        trial.get_joint_angles(),
        names=[name],
        background_color="#e8ebf0",
        colors={name: "teal"},
        legend_labels={name: "Right abduction"},
    )
    assert fig.layout.plot_bgcolor == "rgb(232,235,240)"
    assert fig.layout.showlegend
    assert fig.data[0].line.color == "rgb(0,128,128)"
    assert fig.data[0].name == "RIGHT ABDUCTION"
    monkeypatch.setattr(pio, "show", lambda fig, **kwargs: kwargs.get("config"))
    assert fig.show()["displaylogo"] is False


def test_muscle_activation_heatmap(trial):
    pytest.importorskip("plotly")
    activations = trial.get_muscle_activations()
    names = list(activations.columns[5:8])
    valid = trial.dynamics.valid.copy()
    valid[3] = False
    masked = replace(trial, dynamics=replace(trial.dynamics, valid=valid))
    plot = masked.plot_muscle_activations(names=names, height=480)
    heatmap = plot.data[0]
    assert heatmap.type == "heatmap" and heatmap.zmin == 0 and heatmap.zmax == 1
    assert list(heatmap.y) == [name.upper() for name in names]
    np.testing.assert_array_equal(heatmap.x, trial.time_s)
    np.testing.assert_allclose(
        heatmap.z, masked.get_muscle_activations()[names].to_numpy().T, atol=1e-7
    )
    assert np.isnan(heatmap.z[:, 3]).all() and not heatmap.hoverongaps
    assert plot.layout.yaxis.autorange == "reversed" and plot.layout.height == 480
    assert '"displaylogo": false' in plot.to_html(include_plotlyjs=False)
    assert trial.plot_muscle_activations().data[0].z.shape == activations.T.shape

    identifiers = trial.get_muscle_activations(labels="model")
    mapping = activations.attrs["model_to_label"]
    assert len(set(mapping.values())) == 416
    assert set(mapping) == set(identifiers.columns)
    assert all(key != label for key, label in mapping.items())
    assert mapping["DELT2"] == "Right deltoid (middle)"
    assert mapping["vasmed_l"] == "Left vastus medialis"
    assert mapping["IL_R5_r"] == "Right iliocostalis lumborum (thoracic part, rib 5)"
    np.testing.assert_array_equal(activations, identifiers)

    anatomical = trial.plot_muscle_activations(names=["DELT2", "Left vastus medialis"])
    assert list(anatomical.data[0].y) == [
        "RIGHT DELTOID (MIDDLE)",
        "LEFT VASTUS MEDIALIS",
    ]
    original = trial.plot_muscle_activations(names="DELT2", labels="model")
    assert list(original.data[0].y) == ["DELT2"]
    line = trial.plot(activations, names="DELT2", colors={"DELT2": "teal"})
    assert line.data[0].name == "RIGHT DELTOID (MIDDLE)"
    assert line.data[0].line.color == "rgb(0,128,128)"


def test_camera_presets_follow_the_capture_frame(trial):
    from biomhr._render_scene import camera_angles, plotly_camera

    fit = trial.skeleton
    view = lambda name: np.array(
        list(
            plotly_camera(*camera_angles(fit, name, np.zeros(3), 0)[1:], 1.0)[
                "eye"
            ].values()
        )
    )
    np.testing.assert_allclose(view("camera"), [0, -1, 0], atol=1e-8)
    assert view("frontal")[1] < -0.95
    assert view("back")[1] > 0.95
    assert view("left_oblique")[0] > 0.5 and view("left_oblique")[1] < -0.5
    assert view("right_oblique")[0] < -0.5 and view("right_oblique")[1] < -0.5
    assert view("right")[0] < -0.95
    np.testing.assert_allclose(view("top"), [0, 0, 1], atol=1e-8)


def test_head_skin_fit_and_shared_elbow_limit(native):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("myo_sim")
    from scipy.spatial import cKDTree

    from biomhr._msk_direct import MHRTargets
    from biomhr._msk_head import _meshes
    from biomhr._native.geometry import ExactSkinBVH
    from biomhr.skin import _runtime

    r = _runtime()
    p = np.stack(native.model_parameters)
    elbow = r.param_names.index("r_elbow_bend")
    p[-3:, elbow] = [-0.75, 2.65, 2.95]
    p[:5, r.param_names.index("neck_bend")] = np.linspace(0, 0.45, 5)
    p[:5, r.param_names.index("neck_lean")] = np.linspace(0, 0.22, 5)
    p[:5, r.param_names.index("head_twist")] = np.linspace(0, 0.35, 5)
    p[:5, r.param_names.index("head_bend")] = np.linspace(0, 0.16, 5)
    raw = bio.skin_fit_pose(native.assign(model_parameters=list(p)), source="mhr")
    fitted = bio.fit_msk(raw, skeleton_options={"adjust_muscle_sites": False})

    cal = fitted.calibration
    assert cal.head_registration["neutral_skull_vertices_outside"] == 0
    assert cal.head_registration["neutral_cervical_vertices_outside"] == 0
    assert cal.head_registration["cervical_transverse_scale"] < 1
    assert 0.95 < cal.head_registration["cervical_axial_scale"] < 1.23
    transform = np.asarray(fitted.skeleton.quality["input_to_z_up"])
    mhr = MHRTargets(fitted.skin)
    data = mj.MjData(cal.model)
    base = (
        mhr.point("c_neck")
        + mhr.motion("c_spine3") @ cal.head_registration["neck_pivot_offset_m"]
    )
    apex = (
        mhr.point("c_head")
        + mhr.motion("c_head") @ cal.head_registration["head_pivot_offset_m"]
    )
    for frame in (0, 4):
        data.qpos[:] = fitted.skeleton.qpos[frame]
        mj.mj_kinematics(cal.model, data)
        axis = data.body("head").xpos - data.body("neck").xpos
        target = transform @ (apex[frame] - base[frame])
        assert (
            np.dot(axis, target) / (np.linalg.norm(axis) * np.linalg.norm(target))
            > 0.995
        )
        skin = ExactSkinBVH(
            fitted.skin.skin_m[frame] @ transform.T, fitted.skin.skin_faces
        )
        meshes = {
            cal.model.geom(int(i)).name: vertices
            for body in ("torso", "neck", "head")
            for i, vertices, _ in _meshes(mj, cal.model, data, cal.model.body(body).id)
        }
        for part in ("hat_skull", "hat_jaw", "hat_cervical"):
            _, distance, _, inside = skin.query(meshes[part])
            assert distance[~inside].max(initial=0) < 0.002
        cervical = meshes["hat_cervical"]
        for neighbor in ("torso_geom_12", "hat_skull"):
            distance, _ = cKDTree(meshes[neighbor]).query(cervical)
            assert np.partition(distance, 23)[23] < 0.009

    report = fitted.get_quality()["skeleton"]["joint_limit_sync"]
    assert report["frame_indices"] == [5, 6, 7]
    assert report["remaining_limit_frames"] == []
    assert fitted.skin.native_parameters[5, elbow] > -0.75
    assert (fitted.skin.native_parameters[-2:, elbow] < 2).all()
    np.testing.assert_array_equal(fitted.skin.skin_m[:5], raw.skin_m[:5])
    assert fitted.skeleton._skin is fitted.skin
    degrees = fitted.get_model_coordinates().elbow_flexion_r
    low, high = np.degrees(cal.model.joint("elbow_flexion_r").range)
    assert degrees.between(low, high).all()
