"""Boundary checks for the sole input: one h2r task directory."""

import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tests.fixtures.h2r import h2r_task as h2r_task
from tests.fixtures.h2r import write_task

from leanretarget.artifacts import HumanDemoArtifactWriter, load_human_demo_artifact
from leanretarget.h2r.input import (
    h2r_binding,
    import_human_demo,
    import_object_resources,
    load_bound_task,
    load_task,
)
from leanretarget.scene.mujoco_scene import (
    _add_environment_geometry,
    _add_scene_object,
    nominal_scene_parameters,
)

OBJECT_MASK = {"contype": 8, "conaffinity": 3}


def _view(demo, assets):
    return SimpleNamespace(
        loaded_artifact=SimpleNamespace(
            source=SimpleNamespace(postprocessed=SimpleNamespace(demo=demo))
        ),
        objects={name: SimpleNamespace(asset=asset) for name, asset in assets.items()},
    )


def _parameters(task, demo, assets, **overrides):
    return nominal_scene_parameters(
        _view(demo, assets), task.demo.scene, {"simulator": "mujoco", **overrides},
        simulator="mujoco", timestep_s=1 / 120,
    )


def test_import_preserves_reference_frames_and_scene(h2r_task, tmp_path):
    task = load_task(h2r_task)
    arrays = task.demo.arrays
    demo, assets = import_human_demo(task)
    hand = demo.hands["right"]
    np.testing.assert_array_equal(hand.keypoints[:, 1], arrays["right_joints_m"][:, 13])
    np.testing.assert_array_equal(hand.wrist_pose[:, :3], arrays["right_joints_m"][:, 0])
    # h2r-mano-v1: the first MANO rotation is the world wrist rotation, used as it is.
    np.testing.assert_array_equal(hand.wrist_pose[:, 3:], arrays["right_mano_quat"][:, 0])
    assert demo.hand_surfaces["right"].faces.shape == (1552, 3)
    np.testing.assert_array_equal(demo.hand_surfaces["right"].vertices, arrays["right_vertices_m"])
    np.testing.assert_allclose(demo.timestamps, [0, 1 / 30, 2 / 30])
    binding = h2r_binding(demo)
    assert binding["task_id"] == task.task_id and binding["demo_id"] == task.demo.demo_id
    assert binding["robot_id"] == task.robot.robot_id and binding["hand_sides"] == ["left", "right"]
    assert demo.source.sequence_id == "s01-box_use_01" and demo.source.subject_id is None
    assert demo.support_geometries[0].size_m == (0.4, 0.6, 0.04)
    assert demo.support_geometries[0].pose[2] == pytest.approx(0.96)
    # The object starts at the reference's first frame, which is where the evaluation starts it.
    initial = task.initial_object_state
    np.testing.assert_array_equal(demo.objects["box"].root_pose[0], initial["object_roots"]["box"])
    assert demo.objects["box"].q[0, 0] == initial["object_joints"]["top_hinge"]
    bindings = import_object_resources(task.demo, assets)
    path = HumanDemoArtifactWriter(tmp_path / "cache").write(demo, assets, bindings)
    loaded = load_human_demo_artifact(path)
    np.testing.assert_array_equal(loaded.demo.timestamps, demo.timestamps)
    assert len(loaded.object_collision_resources["box"].pieces) == 2
    assert loaded.collision_bindings["box"].resource_ref in json.loads(
        (path / "manifest.json").read_text()
    )["parents"]
    assert loaded.demo.objects["box"].physical_properties["bottom"].mass_kg == 0.2
    assert loaded.object_assets["box"].joints[0].friction == 0.456
    values = _parameters(task, loaded.demo, assets)
    assert values["joints"]["top_hinge"]["armature"] == 0.002
    assert values["friction"] == [1.3, 0.007, 0.0002]
    assert values["contact_margin"] == 0.001
    assert values["solver_iterations"] == 23
    # The method's own step, not the task's nominal 1/300 s.
    assert values["timestep_s"] == 1 / 120
    with pytest.raises(ValueError, match="owned by the h2r"):
        _parameters(task, loaded.demo, assets, object={"mass_scale": 2})


def test_import_reads_back_when_the_parts_are_not_sorted(h2r_task, tmp_path):
    task = load_task(h2r_task)
    box = task.demo.scene["interaction_objects"]["box"]
    box["parts"] = dict(sorted(box["parts"].items(), reverse=True))
    assert list(task.demo.objects["box"].parts) == ["top", "bottom"]
    demo, assets = import_human_demo(task)
    path = HumanDemoArtifactWriter(tmp_path / "cache").write(
        demo, assets, import_object_resources(task.demo, assets)
    )
    assert set(load_human_demo_artifact(path).collision_bindings) == {"box"}


def test_changed_and_unbound_inputs_are_rejected(h2r_task, tmp_path):
    demo, _ = import_human_demo(load_task(h2r_task))
    assert load_bound_task(demo).task_id == h2r_binding(demo)["task_id"]
    # A task rebuilt at the same path is another task.
    binding = {**h2r_binding(demo), "task_id": "0" * 64}
    rebuilt = SimpleNamespace(provenance=SimpleNamespace(configuration={"h2r": binding}))
    with pytest.raises(ValueError, match="changed since it was imported"):
        load_bound_task(rebuilt)
    mesh = h2r_task / "demo/meshes/bottom.obj"
    mesh.write_text(mesh.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="Missing or changed file"):
        load_task(h2r_task)
    with pytest.raises(ValueError, match="not an h2r task directory"):
        load_task(tmp_path)
    unbound = SimpleNamespace(provenance=SimpleNamespace(configuration={}))
    with pytest.raises(ValueError, match="not imported from an h2r task"):
        h2r_binding(unbound)


def test_non_scoring_part_is_still_imported(tmp_path):
    """The method tracks every interaction part; scoring is the benchmark's selection."""
    task = load_task(write_task(tmp_path / "task", scoring_parts=("bottom",)))
    demo, assets = import_human_demo(task)
    assert set(assets["box"].parts) == {"bottom", "top"}
    assert h2r_binding(demo)["scoring_parts"] == ["bottom"]


def test_fixed_root_is_held_in_the_method_scene(tmp_path):
    import mujoco

    task = load_task(write_task(tmp_path / "task", root_motion="fixed"))
    assert task.demo.objects["box"].root_joint == ""
    demo, assets = import_human_demo(task)
    resources = import_object_resources(task.demo, assets)
    params = _parameters(task, demo, assets)
    assert params["root_fixed"] is True
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.008333", gravity="0 0 -9.81")
    scene_xml = tmp_path / "scene.xml"
    track = demo.objects["box"]
    record = _add_scene_object(
        root, ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody"), scene_xml, "box",
        assets["box"], resources["box"].resource, track.root_pose[0], track.q[0], params,
        OBJECT_MASK,
    )
    ET.ElementTree(root).write(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = record["initial_qpos"]
    for _ in range(240):  # two seconds under gravity, nothing else supports the object
        mujoco.mj_step(model, data)
    body = model.body(record["bindings"]["root_body"]).id
    assert np.linalg.norm(data.xpos[body] - track.root_pose[0, :3]) < 1e-3
    assert model.neq == 1 and model.nq == 8  # the state layout of a free root is kept


def test_coupled_object_joints_turn_together(h2r_task, tmp_path):
    """A second lid follows the first, as the cubies of a Rubik's cube follow their layer."""
    import mujoco

    task = load_task(h2r_task)
    demo, assets = import_human_demo(task)
    resource = import_object_resources(task.demo, assets)["box"].resource
    box, scene = assets["box"], task.demo.scene
    lid = replace(box.joints[0], name="lid_hinge", child="lid")
    box = replace(box, parts={**box.parts, "lid": box.parts["top"]}, joints=(*box.joints, lid))
    copies = [replace(p, object_part="lid") for p in resource.pieces if p.object_part == "top"]
    pieces = sorted([*resource.pieces, *copies], key=lambda p: (p.object_part, p.name))
    resource = SimpleNamespace(pieces=pieces)
    scene["parts"]["lid"] = scene["parts"]["top"]
    scene["compiled"]["joints"]["lid_hinge"] = scene["compiled"]["joints"]["top_hinge"]

    def parameters(couplings):
        return _parameters(task, demo, {"box": box}, object_joint_couplings=couplings)

    with pytest.raises(ValueError, match="no object has both"):
        parameters({"lid_hinge": "missing"})
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep="0.003333", gravity="0 0 0")
    scene_xml = tmp_path / "scene.xml"
    record = _add_scene_object(
        root, ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody"), scene_xml, "box",
        box, resource, demo.objects["box"].root_pose[0], [0.5, 0.5],
        parameters({"lid_hinge": "top_hinge"}), OBJECT_MASK,
    )
    ET.ElementTree(root).write(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    data.qpos[:] = record["initial_qpos"]
    joints = record["bindings"]["joints"]
    pushed, follower = model.joint(joints["top_hinge"]), model.joint(joints["lid_hinge"])
    start = data.qpos[pushed.qposadr[0]]
    data.qfrc_applied[pushed.dofadr[0]] = 1.5
    for _ in range(60):
        mujoco.mj_step(model, data)
        assert abs(data.qpos[pushed.qposadr[0]] - data.qpos[follower.qposadr[0]]) < np.deg2rad(1)
    assert abs(data.qpos[pushed.qposadr[0]] - start) > np.deg2rad(5)


@pytest.mark.parametrize("spring", [None, (2.5, -0.12)])
def test_environment_mesh_and_offset_hinge_round_trip(h2r_task, tmp_path, spring):
    """Static meshes never become targets; the hinge rotates about its actual pivot."""
    import mujoco

    from leanretarget.contracts import CanonicalSupportGeometry, object_asset_fingerprint
    from leanretarget.object_kinematics import joint_body_parameters, object_part_world_poses

    task = load_task(h2r_task)
    scene, arrays = task.demo.scene, task.demo.arrays
    if spring is not None:
        scene["compiled"]["joints"]["top_hinge"].update(
            stiffness=spring[0], springref_rad=spring[1]
        )
    scene["environment"]["plate"] = {
        "shape": "mesh", "pos_m": [2, 0, 0], "quat_wxyz": [1, 0, 0, 0],
        "resources": scene["resources"]["bottom"], "contact": scene["settings"]["contact"],
        "contact_role": "environment",
    }
    pivot = np.array([0.07, -0.03, 0.01])
    joint = scene["interaction_objects"]["box"]["joints"]["top_hinge"]
    joint["origin_m"] = pivot.tolist()
    root_rotation = Rotation.from_quat(arrays["part_quat_wxyz"][:, 0], scalar_first=True)
    motion = Rotation.from_rotvec(arrays["joint_top_hinge_rad"][:, None] * np.array(joint["axis"]))
    arrays["part_pos_m"][:, 1] += root_rotation.apply(pivot - motion.apply(pivot))
    demo, assets = import_human_demo(task)
    assert set(demo.objects) == {"box"} and len(demo.support_geometries) == 2
    path = HumanDemoArtifactWriter(tmp_path / "canonical").write(demo, assets)
    loaded = load_human_demo_artifact(path)
    asset = loaded.object_assets["box"]
    assert object_asset_fingerprint(asset) == object_asset_fingerprint(assets["box"])
    support = loaded.demo.support_geometries[1]
    assert isinstance(support, CanonicalSupportGeometry)
    assert support == demo.support_geometries[1]
    np.testing.assert_array_equal(
        support.visual_mesh.vertices, demo.support_geometries[1].visual_mesh.vertices
    )
    fk = object_part_world_poses(asset, demo.objects["box"])
    np.testing.assert_allclose(fk["top"][:, :3], arrays["part_pos_m"][:, 1], atol=1e-12)
    rest, actual_pivot, axis = joint_body_parameters(asset.joints[0])
    np.testing.assert_allclose(rest, [0, 0, 0, 1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(actual_pivot, pivot)
    resources = import_object_resources(task.demo, assets)
    params = _parameters(task, loaded.demo, {"box": asset})
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    asset_node, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
    scene_xml = tmp_path / "scene.xml"
    record = _add_scene_object(
        root, asset_node, world, scene_xml, "box", asset, resources["box"].resource,
        demo.objects["box"].root_pose[0], demo.objects["box"].q[0], params,
        OBJECT_MASK,
    )
    _add_environment_geometry(root, scene_xml, params, {"contype": 4, "conaffinity": 11})
    ET.ElementTree(root).write(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    binding = record["bindings"]
    assert model.nq == 8 and model.nv == 7 and model.neq == 0
    hinge = model.joint(binding["joints"]["top_hinge"])
    qpos_address, dof_address = int(hinge.qposadr[0]), int(hinge.dofadr[0])
    stiffness, springref = spring if spring is not None else (0.0, 0.0)
    assert model.jnt_stiffness[hinge.id] == pytest.approx(stiffness)
    assert model.qpos_spring[qpos_address] == pytest.approx(springref)
    assert model.qpos0[qpos_address] == 0.0  # Spring rest does not redefine q=0.
    for index in range(len(demo.timestamps)):
        data.qpos[:7] = demo.objects["box"].root_pose[index]
        data.qpos[qpos_address] = demo.objects["box"].q[index, 0]
        mujoco.mj_forward(model, data)
        assert data.qfrc_spring[dof_address] == pytest.approx(
            -stiffness * (data.qpos[qpos_address] - springref)
        )
        np.testing.assert_allclose(
            data.xpos[model.body(binding["part_bodies"]["top"]).id], fk["top"][index, :3], atol=1e-9
        )
    # An additional static entity changes geometry only, never dynamics/targets.
    far_pose = (5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    extra = replace(support, geometry_id="h2r_far_support", pose=far_pose)
    params["environment"]["far_support"] = {
        **extra.to_mapping(),
        "contact": scene["settings"]["contact"],
        "contact_role": "environment",
    }
    extra_root = ET.Element("mujoco")
    ET.SubElement(extra_root, "asset")
    ET.SubElement(extra_root, "worldbody")
    _add_environment_geometry(extra_root, scene_xml, params, {"contype": 4, "conaffinity": 11})
    assert not extra_root.findall(".//joint") and not extra_root.findall(".//freejoint")
    assert len(demo.objects) == 1 and demo.objects["box"].q.shape == (3, 1)


def test_pipeline_takes_the_tasks_of_a_suite_in_distribution_order(tmp_path):
    from pathlib import Path

    import h2r_io
    from h2r_io import suite as suite_format

    from leanretarget.runtime.pipeline import PipelineRequest, _normalize_request

    suite = tmp_path / "suite"
    for profile in ("b-seq", "a+seq"):
        write_task(suite / "tasks" / profile, profile=profile)
    suite_format.seal_suite(suite, "test", ["tasks/b-seq", "tasks/a+seq"])
    cases = h2r_io.load_suite(suite).cases
    request = _normalize_request(PipelineRequest(
        repository_root=Path(__file__).resolve().parents[2], run_dir=tmp_path / "run",
        tasks=tuple(case.task for case in cases),
    ))
    # One path-safe stage directory per task, in the suite's order.
    assert request.sequences == ("arctic-b-seq", "arctic-a_seq")
    assert request.task_ids == tuple(case.task_id for case in cases)
