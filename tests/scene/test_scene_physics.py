"""Robot profiles preserve h2r nominal scene physics."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tests.fixtures.h2r import suite_task
from tests.reference.nominal_setup import validate_nominal_setup

from leanretarget.scene.mujoco_scene import (
    TableSceneOptions,
    _apply_hand_collision_mesh_limits,
    _apply_hand_joint_overrides,
    _apply_position_actuator_overrides,
    _collision_bits,
    _copy_robot_file_closure,
    validate_scene_physics,
    write_scene_xml,
)
from leanretarget.scene.mujoco_xml import (
    preserve_unisim_mesh_hull_limits,
    restore_mesh_hull_limits,
)

CONF = Path(__file__).resolve().parents[2] / "conf"


def profile():
    return OmegaConf.to_container(OmegaConf.load(CONF / "base.yaml").scene_physics)


def test_hydra_overrides_reach_the_validated_profile():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF)):
        config = compose(config_name="base", overrides=[
            "+stage=action",
            "scene_physics.position_actuator_overrides=[{joints:[wrist],kp:300,dampratio:1}]",
            "scene_physics.position_actuator_overrides.0.kp=1000",
            "+scene_physics.robot.hand_joints.kp=0.5",
            "+scene_physics.robot.hand_joints.kv=0.1",
            "+scene_physics.robot.hand_joints.actgravcomp=true",
            "+scene_physics.robot.hand_collision_mesh_simplification.enabled=false",
            "+scene_physics.robot.hand_collision_mesh_simplification.maxhullvert=128",
        ])
    value = validate_scene_physics(
        OmegaConf.to_container(config.scene_physics), simulator="mjwarp"
    )
    assert value["position_actuator_overrides"] == [
        {"joints": ["wrist"], "kp": 1000, "dampratio": 1}
    ]
    assert value["robot"] == {
        "hand_joints": {"kp": 0.5, "kv": 0.1, "actgravcomp": True},
        "hand_collision_mesh_simplification": {"enabled": False, "maxhullvert": 128},
    }
    with pytest.raises(ValueError, match="does not match"):
        # Older runs saved the simulator, as ``value`` does.
        validate_scene_physics(value, simulator="mujoco")
    OmegaConf.update(config, "scene_physics.robot.hand_joints.dampratio", 0.9, force_add=True)
    with pytest.raises(ValueError, match="kv and dampratio are mutually exclusive"):
        validate_scene_physics(OmegaConf.to_container(config.scene_physics), simulator="mujoco")


def test_scene_profile_cannot_override_h2r():
    settings = {**profile(), "contact": {}}
    with pytest.raises(ValueError, match="owned by the h2r"):
        validate_scene_physics(settings, simulator="mujoco")


def test_object_joint_couplings_need_independent_leaders():
    def validated(couplings):
        settings = {**profile(), "object_joint_couplings": couplings}
        return validate_scene_physics(settings, simulator="mjwarp")

    couplings = {"follower": "leader", "other": "leader"}
    assert validated(couplings)["object_joint_couplings"] == couplings
    for wrong in ({"a": 1}, {"a": "a"}, {"a": "b", "b": "c"}):
        with pytest.raises(ValueError, match="independent joints"):
            validated(wrong)


SERVO_XML = '''<mujoco><compiler angle="radian"/><worldbody>
  <body name="robot"><joint name="translation" type="slide" range="-2 2"/>
    <geom size=".1" mass="1"/>
    <body name="wrist"><joint name="rotation" range="-1 1"/><geom size=".1" mass=".5"/>
      <body name="finger"><joint name="finger"/><geom size=".02" mass=".1"/></body>
    </body>
  </body>
</worldbody><actuator>
  <position joint="translation" kp="1000" dampratio="1" inheritrange="1"
            forcelimited="false"/>
  <position joint="rotation" kp="300" dampratio="1" ctrlrange="-.5 .5" forcerange="-20 20"/>
  <position joint="finger" kp="2" kv=".1"/>
</actuator></mujoco>'''


def test_position_overrides_compile_and_reload(tmp_path):
    import mujoco

    translation, rotation = 300, 100  # SERVO_XML has 1000 and 300.
    source = tmp_path / "robot.xml"
    source.write_text(SERVO_XML)
    spec = mujoco.MjSpec.from_file(str(source))
    original = spec.compile()
    _apply_position_actuator_overrides(spec, [], ("translation", "rotation", "finger"))
    validate_nominal_setup(original, spec.compile())
    overrides = [
        {"joints": ["translation"], "kp": translation, "dampratio": 1},
        {"joints": ["rotation"], "kp": rotation, "dampratio": 1},
    ]
    settings = profile()
    settings["position_actuator_overrides"] = overrides
    resolved = validate_scene_physics(settings, simulator="mujoco")
    _apply_position_actuator_overrides(
        spec, resolved["position_actuator_overrides"], ("translation", "rotation", "finger")
    )
    expected_xml = SERVO_XML.replace('kp="1000"', f'kp="{translation}"').replace(
        'joint="rotation" kp="300"', f'joint="rotation" kp="{rotation}"'
    )
    expected = mujoco.MjModel.from_xml_string(expected_xml)
    saved = tmp_path / "scene.xml"
    saved.write_text(spec.to_xml())
    for model in (spec.compile(), mujoco.MjModel.from_xml_path(str(saved))):
        # MuJoCo 4 exports the resolved kv to six significant digits instead of dampratio.
        np.testing.assert_allclose(model.actuator_biasprm, expected.actuator_biasprm, rtol=1e-5)
        model.actuator_biasprm[:] = expected.actuator_biasprm
        validate_nominal_setup(expected, model)
        for field in ("actuator_ctrlrange", "actuator_ctrllimited", "actuator_forcerange",
                      "actuator_forcelimited", "dof_damping", "dof_armature"):
            np.testing.assert_array_equal(getattr(model, field), getattr(original, field))
        np.testing.assert_array_equal(model.actuator_gainprm[2], original.actuator_gainprm[2])
        np.testing.assert_array_equal(model.actuator_biasprm[2], original.actuator_biasprm[2])
    assert source.read_text() == SERVO_XML
    assert settings["position_actuator_overrides"] == overrides
    with pytest.raises(ValueError, match="actuator_gainprm"):  # The comparison sees a change.
        validate_nominal_setup(original, expected)


def test_position_override_with_explicit_kv_preserves_actuator_limits():
    import mujoco

    spec = mujoco.MjSpec.from_string(SERVO_XML)
    original = spec.compile()
    settings = profile()
    settings["position_actuator_overrides"] = [{"joints": ["rotation"], "kp": 5, "kv": .1}]
    resolved = validate_scene_physics(settings, simulator="mujoco")
    _apply_position_actuator_overrides(spec, resolved["position_actuator_overrides"], ["rotation"])
    model = spec.compile()
    np.testing.assert_allclose(model.actuator_biasprm[1, :3], [0, -5, -.1])
    np.testing.assert_array_equal(model.actuator_forcerange, original.actuator_forcerange)
    np.testing.assert_array_equal(model.actuator_ctrlrange, original.actuator_ctrlrange)


@pytest.mark.parametrize("overrides", [
    [{"joints": ["j"], "kp": 1, "kv": .1, "dampratio": 1}],
    [{"joints": ["j"], "kp": 0, "dampratio": 1}],
    [{"joints": ["j"], "kp": 300, "dampratio": float("nan")}],
    [{"joints": [], "kp": 300, "dampratio": 1}],
    [{"joints": ["j"], "kp": 300, "dampratio": 1}] * 2,
])
def test_invalid_position_overrides(overrides):
    settings = profile()
    settings["position_actuator_overrides"] = overrides
    with pytest.raises(ValueError, match="position_actuator_overrides"):
        validate_scene_physics(settings, simulator="mujoco")


@pytest.mark.parametrize("joint, actuator", [
    ("unknown", '<position joint="translation" kp="10"/>'),
    ("rotation", '<position joint="translation" kp="10"/>'),
    ("translation", '<motor joint="translation"/>'),
    ("translation", '<velocity joint="translation" kv="10"/>'),
    ("translation", '<position joint="translation" kp="10" gear="2"/>'),
])
def test_position_override_rejects_wrong_target(joint, actuator):
    import mujoco

    xml = SERVO_XML[:SERVO_XML.index("<actuator>")] + f"<actuator>{actuator}</actuator></mujoco>"
    spec = mujoco.MjSpec.from_string(xml)
    with pytest.raises(ValueError, match="position actuator override"):
        _apply_position_actuator_overrides(
            spec, [{"joints": [joint], "kp": 300, "dampratio": 1}], ("translation", "rotation")
        )


def test_overrides_without_a_value_are_the_same_as_none():
    settings = {
        "position_actuator_overrides": [],
        "robot": {"hand_joints": {"kp": None, "damping": None}},
    }
    assert validate_scene_physics(settings, simulator="mujoco") == {"simulator": "mujoco"}


def test_hull_limit_only_targets_hand_collision_meshes_and_preserves_defaults(tmp_path):
    import mujoco
    from unisim.backend.mujoco.xml import bind_tracking_sensors

    mesh_path = tmp_path / "sphere.obj"
    trimesh.creation.icosphere(subdivisions=2).export(mesh_path)
    spec = mujoco.MjSpec.from_string(f'''<mujoco>
<default><mesh maxhullvert="128"/></default>
<asset><mesh name="arm" file="{mesh_path}"/><mesh name="hand" file="{mesh_path}"/>
<mesh name="visual" file="{mesh_path}"/></asset>
<worldbody><body name="arm"><geom type="mesh" mesh="arm"/>
<body name="palm"><geom type="mesh" mesh="hand"/>
<geom type="mesh" mesh="visual" contype="0" conaffinity="0"/>
</body></body></worldbody></mujoco>''')
    baseline = spec.compile()
    _apply_hand_collision_mesh_limits(spec, {"enabled": True, "maxhullvert": 32}, ["palm"])
    root = ET.fromstring(spec.to_xml())
    restore_mesh_hull_limits(root, spec)
    scene = tmp_path / "scene.xml"
    ET.ElementTree(root).write(scene)
    preserve_unisim_mesh_hull_limits()
    injected, _, _ = bind_tracking_sensors(str(scene))
    try:
        loaded_spec = mujoco.MjSpec.from_file(injected)
        model = mujoco.MjModel.from_xml_path(injected)
    finally:
        Path(injected).unlink()
    for name, count in (("hand", 32), ("arm", 128), ("visual", 128)):
        assert loaded_spec.mesh(name).maxhullvert == count
        mesh_id = model.mesh(name).id
        if name == "visual":
            assert model.mesh_graphadr[mesh_id] == baseline.mesh_graphadr[mesh_id] == -1
            continue
        vertices = model.mesh_graph[model.mesh_graphadr[mesh_id]]
        assert vertices <= count
        if name != "hand":
            assert vertices == baseline.mesh_graph[baseline.mesh_graphadr[mesh_id]]


@pytest.mark.parametrize("section, values", [
    ("hand_joints", {"kp": 0}), ("hand_joints", {"kv": -0.1}),
    ("hand_joints", {"friction": float("nan")}), ("hand_joints", {"actgravcomp": 1}),
    ("hand_collision_mesh_simplification", {"enabled": 1, "maxhullvert": 64}),
    ("hand_collision_mesh_simplification", {"enabled": True, "maxhullvert": 3}),
])
def test_invalid_robot_settings(section, values):
    settings = {**profile(), "robot": {section: values}}
    with pytest.raises(ValueError, match=f"scene_physics.robot.{section}"):
        validate_scene_physics(settings, simulator="mujoco")


@pytest.mark.parametrize("dampratio", [None, 0, 0.9])
@pytest.mark.parametrize("kp", [None, 0.5])
def test_hand_servo_damping_and_zero_passive_overrides(kp, dampratio):
    import mujoco

    xml = SERVO_XML.replace('kp="2" kv=".1"', 'kp="2" dampratio=".7"').replace(
        '<joint name="finger"/>',
        '<joint name="finger" frictionloss=".02" damping=".001" armature=".0003"/>',
    )
    spec = mujoco.MjSpec.from_string(xml)
    original = spec.compile()
    overrides = {"friction": 0, "damping": 0, "armature": 0}
    if kp is not None:
        overrides["kp"] = kp
    if dampratio is not None:
        overrides["dampratio"] = dampratio
    _apply_hand_joint_overrides(spec, overrides, ["finger"])
    model = mujoco.MjModel.from_xml_string(spec.to_xml())
    # Compare with MuJoCo's own servo semantics: MuJoCo 4 resolves every dampratio with
    # the coupled inertia, so zero finger armature also moves the arm kv, and the XML
    # export rounds resolved kv to six significant digits.
    expected_kp = 2 if kp is None else kp
    finger_damping = (
        f'kv="{float(-original.actuator_biasprm[2, 2])!r}"' if dampratio is None
        else f'dampratio="{dampratio!r}"'
    )
    expected = mujoco.MjModel.from_xml_string(
        SERVO_XML.replace('kp="2" kv=".1"', f'kp="{expected_kp!r}" {finger_damping}')
    )
    assert model.actuator_gainprm[2, 0] == expected_kp
    for field in ("dof_damping", "dof_frictionloss", "dof_armature"):
        assert getattr(model, field)[2] == 0
    for field in ("actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_allclose(getattr(model, field), getattr(expected, field), rtol=1e-5)


def test_hand_override_rejects_overlapping_named_override(tmp_path):
    robot_xml = tmp_path / "robot.xml"
    robot_xml.write_text(SERVO_XML)
    overrides = [{"joints": ["finger"], "kp": 1, "dampratio": 0.9}]
    with pytest.raises(ValueError, match="overlaps position_actuator_overrides"):
        write_scene_xml(
            scene_xml=tmp_path / "scene.xml", robot_xml=robot_xml, robot_q={},
            physical_parameters={"scene_physics": {
                "robot": {"hand_joints": {"friction": 0}}, "position_actuator_overrides": overrides,
            }},
            table_options=TableSceneOptions(), table_geometry=None,
            expected_robot_joint_order=("translation", "rotation", "finger"),
            hand_joint_names=("finger",),
        )


def test_mesh_copy_rejects_dependencies_outside_robot_asset(tmp_path):
    asset = tmp_path / "robot"
    asset.mkdir()
    outside = tmp_path / "outside.stl"
    outside.write_text("not a robot asset")
    root = ET.fromstring('<mujoco><asset><mesh file="../outside.stl"/></asset></mujoco>')
    with pytest.raises(FileNotFoundError, match="dependency is unavailable"):
        _copy_robot_file_closure(
            root, asset / "robot.xml", "", tmp_path / "scene", asset_root=asset,
        )
    assert not (tmp_path / "scene").exists()


def _touch(first, second):
    return bool(first[0] & second[1] or second[0] & first[1])


@pytest.mark.parametrize("masks", [
    {"palm": (1, 1), "finger": (1, 1)},
    # Self-collision filters on the bits after 1 and 2, as on the Wuji hand.
    {"finger": (2, 0x7FFFFFFB), "left_palm": (4, 0x7FFFFFF9), "right_palm": (8, 0x7FFFFFF5)},
])
def test_robot_geoms_touch_table_and_object_whatever_bits_they_use(masks):
    import mujoco

    geoms = "".join(
        f'<geom name="{name}" size=".1" contype="{contype}" conaffinity="{affinity}"/>'
        for name, (contype, affinity) in masks.items()
    )
    spec = mujoco.MjSpec.from_string(f"<mujoco><worldbody>{geoms}</worldbody></mujoco>")
    robot, table, thing = _collision_bits(spec.geoms)
    assert len({table, thing}) == 2 and not robot & (table | thing)
    for mask in masks.values():
        assert _touch(mask, (thing, robot))
        assert _touch(mask, (table, robot | thing))
    assert _touch((table, robot | thing), (thing, robot))
    assert not _touch((thing, robot), (thing, robot))  # A single object ignores its own parts.


def test_a_robot_that_uses_all_collision_bits_is_rejected():
    import mujoco

    spec = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><geom size=".1" contype="2147483647"/></worldbody></mujoco>'
    )
    with pytest.raises(ValueError, match="no collision bits"):
        _collision_bits(spec.geoms)


@pytest.mark.parametrize("robot", ["vw_free_sharpa_wave", "vw_free_wuji_hand2_2"])
def test_real_robot_geoms_touch_what_they_touch_in_h2r(robot):
    import h2r_io
    import mujoco

    task = h2r_io.load_task(suite_task(robot))
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    robot_bodies = {model.body(name).id for name in task.robot.semantics["body_names"]}
    used = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    mask = {g: (int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in used}
    hand = [g for g in used if model.geom_bodyid[g] in robot_bodies]
    others = [g for g in used if model.geom_bodyid[g] not in robot_bodies]
    static = {g for g in others if model.body_weldid[model.geom_bodyid[g]] == 0}
    assert hand and static and static != set(others)
    bits, table, thing = _collision_bits(SimpleNamespace(contype=mask[g][0]) for g in hand)
    for g in hand:
        for other in others:
            ours = (table, bits | thing) if other in static else (thing, bits)
            assert _touch(mask[g], ours) == _touch(mask[g], mask[other])
