"""Tabletop inheritance and geometry checks using real MuJoCo objects."""

import json
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from leanretarget.contracts.postprocessed_demo import CanonicalSupportGeometry
from leanretarget.scene.mujoco_scene import _add_table_geometry
from leanretarget.tabletop import resolve_table, table_from_mapping, table_height


def test_table_overrides_inherit_without_mutating_input():
    source = CanonicalSupportGeometry(
        "table",
        "box",
        (1.2, 0.8, 0.04),
        (0.1, -0.2, 0.88, 1.0, 0.0, 0.0, 0.0),
    )
    ik = resolve_table(source, 0.95)
    saved = json.loads(json.dumps(ik.to_mapping()))
    physics = resolve_table(table_from_mapping(saved))
    assert physics == ik
    assert table_height(source) == pytest.approx(0.90)
    evaluation = resolve_table(resolve_table(physics, 0.92))
    assert table_height(evaluation) == pytest.approx(0.92)
    assert evaluation.size_m == source.size_m
    assert evaluation.pose[:2] == source.pose[:2]
    assert evaluation.pose[3:] == source.pose[3:]
    with pytest.raises(ValueError, match="lacks a tabletop"):
        resolve_table(None, 0.9)
    with pytest.raises(ValueError, match="finite box"):
        resolve_table(replace(source, shape="plane"))


def test_mujoco_scene_uses_the_task_table_box(tmp_path):
    mujoco = pytest.importorskip("mujoco")

    quat = Rotation.from_euler("z", 30, degrees=True).as_quat()
    table = CanonicalSupportGeometry(
        "table",
        "box",
        (1.2, 0.8, 0.04),
        (0.1, -0.2, 0.88, *quat[[3, 0, 1, 2]]),
    )
    root = ET.Element("mujoco")
    ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    _add_table_geometry(
        world,
        table,
        {"contype": 4, "conaffinity": 8},
        {
            "friction": [0.8, 0.01, 0.001],
            "contact_solref": [0.02, 1],
            "contact_solimp": [0.9, 0.95, 0.001],
        },
    )
    # A free object makes the relative height and actual support contact observable.
    obj = ET.SubElement(world, "body", name="object", pos="0.1 -0.2 0.95")
    ET.SubElement(obj, "freejoint")
    ET.SubElement(obj, "geom", type="sphere", size="0.05", mass="1", contype="8", conaffinity="3")
    scene_xml = tmp_path / "scene.xml"
    ET.ElementTree(root).write(scene_xml, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_surface")
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
    np.testing.assert_allclose(model.geom_size[geom] * 2, table.size_m)
    np.testing.assert_allclose(data.geom_xpos[geom], table.pose[:3])
    np.testing.assert_allclose(
        data.geom_xmat[geom].reshape(3, 3), Rotation.from_quat(quat).as_matrix(), atol=1e-12
    )
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert data.qpos[2] - 0.05 == pytest.approx(table_height(table), abs=0.002)
