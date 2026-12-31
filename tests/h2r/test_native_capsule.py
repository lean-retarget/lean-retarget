"""Native capsule geometry survives import, persistence and physics."""

import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tests.fixtures.h2r import h2r_task as h2r_task

from leanretarget.artifacts import (
    ObjectCollisionResourceArtifactWriter,
    load_object_collision_resource_artifact,
)
from leanretarget.contracts import CapsuleCollisionPiece
from leanretarget.h2r.input import (
    import_human_demo,
    import_object_resources,
    load_task,
)


@pytest.fixture
def capsule_input(h2r_task):
    task = load_task(h2r_task)
    source = task.demo.scene["resources"]["bottom"]
    source["collision"] = []
    source["collision_primitive"] = {
        "type": "capsule",
        "radius_m": 0.0033,
        "half_length_m": 0.0926,
        "pos_m": [0.001, -0.002, -0.05],
        "quat_wxyz": Rotation.from_rotvec([0.4, -0.3, 0.2]).as_quat()[[3, 0, 1, 2]].tolist(),
        "basis": "Authored test collider",
    }
    demo, assets = import_human_demo(task)
    resources = import_object_resources(task.demo, assets)
    return demo, assets, resources["box"].resource, task.demo.scene


def test_capsule_round_trip_mujoco_support_and_viewer(capsule_input, tmp_path):
    import mujoco

    from leanretarget.physics_retarget.tracking.scene import _minimum_collision_world_z
    from leanretarget.scene.mujoco_scene import _add_scene_object, nominal_scene_parameters
    from leanretarget.visualization.demo import object_tracks

    demo, assets, original, scene = capsule_input
    output = ObjectCollisionResourceArtifactWriter(tmp_path / "store").write(
        original, demo.dataset_id
    )
    resource = load_object_collision_resource_artifact(output).resource
    assert resource.to_mapping() == original.to_mapping()
    capsule = next(p for p in resource.pieces if isinstance(p, CapsuleCollisionPiece))
    assert not (output / "meshes" / "bottom").exists()
    assert len(list((output / "meshes").rglob("*.obj"))) == 1  # Other part stays a mesh.

    view = SimpleNamespace(
        objects={"box": SimpleNamespace(asset=assets["box"])},
        loaded_artifact=SimpleNamespace(
            source=SimpleNamespace(postprocessed=SimpleNamespace(demo=demo))
        ),
    )
    params = nominal_scene_parameters(
        view, scene, {"simulator": "mujoco"}, simulator="mujoco", timestep_s=1 / 120
    )
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    scene_xml = tmp_path / "scene.xml"
    track = demo.objects["box"]
    record = _add_scene_object(
        root, ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody"),
        scene_xml, "box", assets["box"], resource, track.root_pose[0], track.q[0], params,
        {"contype": 8, "conaffinity": 11},
    )
    ET.ElementTree(root).write(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    geom = model.geom(next(n for n in record["collision_geom_names"] if n.endswith(capsule.name)))
    assert geom.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
    np.testing.assert_allclose(geom.size[:2], [capsule.radius_m, capsule.half_length_m])
    np.testing.assert_allclose(geom.pos, capsule.pos_m)
    np.testing.assert_allclose(geom.quat, capsule.quat_wxyz)
    body = model.body(record["bindings"]["part_bodies"]["bottom"])
    np.testing.assert_allclose(body.mass, params["parts"]["bottom"]["mass_kg"])
    np.testing.assert_allclose(body.ipos, params["parts"]["bottom"]["com_m"])
    np.testing.assert_allclose(body.inertia, [0.001] * 3)
    assert not (tmp_path / "assets/object/box/collision/bottom").exists()

    data = mujoco.MjData(model)
    data.qpos[:] = record["initial_qpos"]
    mujoco.mj_forward(model, data)
    expected_z = (data.geom_xpos[geom.id, 2] - capsule.radius_m
                  - abs(data.geom_xmat[geom.id, 8]) * capsule.half_length_m)
    actual_z = _minimum_collision_world_z(
        assets["box"], SimpleNamespace(pieces=(capsule,)), track.root_pose[0], track.q[0]
    )
    assert actual_z == pytest.approx(expected_z, abs=1e-12)
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()

    tracks = object_tracks(
        demo.objects, {asset.asset_id: asset for asset in assets.values()}, {"box": resource}
    )
    display = next(t for t in tracks if t.name.endswith(capsule.name))
    rotation = Rotation.from_quat(np.array(capsule.quat_wxyz)[[1, 2, 3, 0]])
    local = rotation.inv().apply(display.vertices - capsule.pos_m)
    np.testing.assert_allclose(
        [local[:, 2].min(), local[:, 2].max()],
        [-capsule.half_length_m - capsule.radius_m, capsule.half_length_m + capsule.radius_m],
        atol=2e-5,
    )

    manifest_path = output / "resource.json"
    manifest = json.loads(manifest_path.read_text())
    next(p for p in manifest["pieces"] if p.get("type") == "capsule")["radius_m"] *= 2
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="resource_fingerprint does not match pieces"):
        load_object_collision_resource_artifact(output)
