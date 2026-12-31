"""Local MuJoCo/MJWarp robot, articulated object and table assembly."""

from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from leanretarget.contracts.object_collision import CapsuleCollisionPiece
from leanretarget.contracts.object_physics import PartPhysics
from leanretarget.contracts.postprocessed_demo import CanonicalSupportGeometry
from leanretarget.fields import mapping
from leanretarget.scene.mujoco_xml import restore_mesh_hull_limits
from leanretarget.tabletop import validate_table_height

INITIAL_KEYFRAME_NAME = "reference_initial"


def position_targets_limited(model) -> bool:
    """Read the effective servo policy, independently of optional config overrides."""
    import numpy as np

    limits = model.actuator_ctrllimited
    if not len(limits) or np.any(limits != limits[0]):
        raise ValueError("Position control requires a uniform actuator target-limit policy")
    return bool(limits[0])


def nominal_scene_parameters(bundle, scene, scene_physics, *, simulator, timestep_s):
    """Use h2r's nominal scene, with explicit method-local robot overrides only.

    `scene` is the scene of the task the bundle's demonstration came from (`demo.scene`).
    `timestep_s` is the method's own planning/training step. The task's nominal step belongs
    to the evaluation and is not inherited.
    """
    profile = validate_scene_physics(scene_physics, simulator=simulator)
    settings, compiled = scene["settings"], scene["compiled"]
    contact = settings["contact"]
    parameters = {
        "scene_physics": profile,
        "gravity_m_s2": settings["gravity_m_s2"],
        "integrator": settings["integrator"], "solver": settings["solver"],
        "solver_iterations": settings["iterations"],
        "line_search_iterations": settings["ls_iterations"],
        "solver_tolerance": settings["tolerance"], "timestep_s": float(timestep_s),
        "contact_cone": settings["cone"], "contact_impratio": settings["impratio"],
        "condim": contact["condim"], "friction": contact["friction"],
        "contact_solref": contact["solref"], "contact_solimp": contact["solimp"],
        "contact_margin": contact["margin_m"], "contact_gap": contact["gap_m"],
        "root_joint": {"type": "free", "damping": 0.0, "frictionloss": 0.0, "armature": 0.0},
    }
    demo = bundle.loaded_artifact.source.postprocessed.demo
    parameters["environment"] = {
        name: {**geometry.to_mapping(), "contact": scene["environment"][name]["contact"],
               "contact_role": scene["environment"][name]["contact_role"]}
        for geometry in demo.support_geometries
        for name in (geometry.geometry_id.removeprefix("h2r_"),)
        if name != "table"
    }
    object_parameters = {}
    for instance_id, entry in bundle.objects.items():
        joints = {}
        for name in entry.asset.joint_names:
            joint = compiled["joints"][name]
            joints[name] = {
                "limits": joint["limits_rad"], "axis": joint["axis"],
                "damping": joint["damping"], "frictionloss": joint["friction"],
                "armature": joint["armature"],
                **{key: joint[key] for key in (
                    "stiffness", "springref_rad",
                    "solimpfriction", "solreffriction", "solimplimit", "solreflimit"
                ) if key in joint},
            }
        object_parameters[instance_id] = {
            "parts": {
                name: {key: scene["parts"][name][key]
                       for key in ("mass_kg", "com_m", "inertia_kg_m2")}
                for name in entry.asset.parts
            },
            "joints": joints,
            # A fixed interaction root (h2r root.motion == "fixed") is held at its reference pose.
            "root_fixed": scene["interaction_objects"][instance_id]["root"]["motion"] == "fixed",
        }
    couplings = profile.get("object_joint_couplings", {})
    for follower, leader in couplings.items():
        owners = [
            entry["joints"] for entry in object_parameters.values()
            if {follower, leader} <= set(entry["joints"])
        ]
        if len(owners) != 1:
            raise ValueError(
                "scene_physics.object_joint_couplings: "
                f"no object has both {follower!r} and {leader!r}"
            )
        owners[0][follower]["follows"] = leader
    parameters["objects"] = object_parameters
    if len(object_parameters) == 1:
        parameters.update(next(iter(object_parameters.values())))
    return parameters


def validate_scene_physics(value, *, simulator):
    """Validate the selected engine's MJCF profile at the scene boundary."""
    profile = mapping(value, "scene_physics")
    # Runs before December 26, 2026 saved the simulator here too.
    if simulator not in {"mujoco", "mjwarp"} or profile.get("simulator", simulator) != simulator:
        raise ValueError(
            f"scene_physics.simulator={profile.get('simulator')!r} does not match "
            f"supported execution simulator {simulator!r}"
        )
    if set(profile) - {
        "simulator", "robot", "position_actuator_overrides", "object_joint_couplings"
    }:
        raise ValueError("Nominal object/contact physics is owned by the h2r task")
    result = {"simulator": simulator}
    robot = mapping(profile.get("robot", {}), "scene_physics.robot")
    if set(robot) - {"hand_joints", "hand_collision_mesh_simplification", "actuator_ctrl_limited"}:
        raise ValueError(
            "scene_physics.robot accepts hand_joints, hand_collision_mesh_simplification "
            "and actuator_ctrl_limited"
        )
    if "hand_collision_mesh_simplification" in robot:
        label = "scene_physics.robot.hand_collision_mesh_simplification"
        mesh = mapping(robot["hand_collision_mesh_simplification"], label)
        if set(mesh) != {"enabled", "maxhullvert"}:
            raise ValueError(f"{label} requires enabled and maxhullvert")
        if type(mesh["enabled"]) is not bool:
            raise ValueError(f"{label}.enabled must be boolean")
        if type(mesh["maxhullvert"]) is not int or mesh["maxhullvert"] < 4:
            raise ValueError(f"{label}.maxhullvert must be an integer >= 4")
        result["robot"] = {"hand_collision_mesh_simplification": dict(mesh)}
    if "actuator_ctrl_limited" in robot:
        if type(robot["actuator_ctrl_limited"]) is not bool:
            raise ValueError("scene_physics.robot.actuator_ctrl_limited must be boolean")
        result.setdefault("robot", {})["actuator_ctrl_limited"] = robot["actuator_ctrl_limited"]
    label = "scene_physics.robot.hand_joints"
    hand = mapping(robot.get("hand_joints", {}), label)
    if set(hand) - {
        "kp", "kv", "dampratio", "friction", "damping", "armature", "max_torque_nm",
        "actgravcomp",
    }:
        raise ValueError(
            f"{label} accepts kp, kv, dampratio, friction, damping, armature, "
            "max_torque_nm, actgravcomp"
        )
    if hand.get("kv") is not None and hand.get("dampratio") is not None:
        raise ValueError(f"{label}.kv and dampratio are mutually exclusive")
    for name, number in hand.items():
        if number is None:
            continue
        if name == "actgravcomp":
            if type(number) is not bool:
                raise ValueError(f"{label}.actgravcomp must be boolean or null")
            continue
        positive = name in {"kp", "max_torque_nm"}
        if (
            isinstance(number, bool) or not isinstance(number, (int, float))
            or not math.isfinite(number) or number < 0 or (positive and number == 0)
        ):
            bound = "positive" if positive else "nonnegative"
            raise ValueError(f"{label}.{name} must be finite and {bound} or null")
    hand = {name: number for name, number in hand.items() if number is not None}
    if hand:
        result.setdefault("robot", {})["hand_joints"] = hand
    overrides = profile.get("position_actuator_overrides", [])
    if not isinstance(overrides, list):
        raise ValueError("scene_physics.position_actuator_overrides must be a list")
    seen = set()
    for entry in overrides:
        label = "scene_physics.position_actuator_overrides"
        if not isinstance(entry, Mapping) or set(entry) not in (
            {"joints", "kp", "dampratio"}, {"joints", "kp", "kv"},
        ):
            raise ValueError(f"{label} entries require joints, kp and either dampratio or kv")
        joints = entry["joints"]
        if not isinstance(joints, list) or not joints:
            raise ValueError(f"{label}.joints must be a nonempty list")
        for joint in joints:
            if not isinstance(joint, str) or not joint.strip():
                raise ValueError(f"{label}.joints must contain nonempty joint names")
            if joint in seen:
                raise ValueError(f"{label}: duplicate joint {joint!r}")
            seen.add(joint)
        for name in ("kp", "kv" if "kv" in entry else "dampratio"):
            number = entry[name]
            if (
                isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or number < 0 or (name == "kp" and number == 0)
            ):
                bound = "positive" if name == "kp" else "nonnegative"
                raise ValueError(f"{label}.{name} must be finite and {bound}")
    label = "scene_physics.object_joint_couplings"
    couplings = mapping(profile.get("object_joint_couplings", {}), label)
    if any(not isinstance(leader, str) or leader in couplings for leader in couplings.values()):
        raise ValueError(f"{label} maps object joints to the independent joints that they follow")
    # Preserve the existing nominal profile when no override was requested.
    if couplings:
        result["object_joint_couplings"] = dict(couplings)
    if overrides:
        result["position_actuator_overrides"] = deepcopy(overrides)
    return result


def _position_actuator(spec, name):
    """Resolve a direct position servo supported by the scene overrides."""
    import mujoco
    import numpy as np

    matches = [
        a for a in spec.actuators
        if a.trntype == mujoco.mjtTrn.mjTRN_JOINT and a.target == name
    ]
    if len(matches) != 1:
        raise ValueError(f"position actuator override requires one robot actuator: {name!r}")
    actuator = matches[0]
    if (
        spec.joint(name).type not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
        or actuator.gaintype != mujoco.mjtGain.mjGAIN_FIXED
        or actuator.biastype != mujoco.mjtBias.mjBIAS_AFFINE
        or actuator.dyntype != mujoco.mjtDyn.mjDYN_NONE
        or actuator.gainprm[0] <= 0
        or actuator.biasprm[0] != 0
        or actuator.biasprm[1] != -actuator.gainprm[0]
        or not np.array_equal(actuator.gear, [1, 0, 0, 0, 0, 0])
    ):
        raise ValueError(
            f"position actuator override requires a unit-gear position servo: {name!r}"
        )
    return actuator


def _apply_position_actuator_overrides(spec, overrides, robot_joint_names):
    """Change position servos before serialization, retaining ranges and transmissions."""
    for entry in overrides:
        for name in entry["joints"]:
            if name not in robot_joint_names:
                raise ValueError(
                    f"position actuator override requires one robot actuator: {name!r}"
                )
            actuator = _position_actuator(spec, name)
            # set_to_position resets inheritrange; keep the asset's range semantics.
            inheritrange = actuator.inheritrange
            if "kv" in entry:
                actuator.set_to_position(kp=entry["kp"], kv=entry["kv"])
            else:
                actuator.set_to_position(kp=entry["kp"], dampratio=entry["dampratio"])
            actuator.inheritrange = inheritrange


def _apply_hand_joint_overrides(spec, overrides, hand_joint_names):
    """Apply uniform finger physics, preserving kv unless kv or a ratio is given."""
    import mujoco

    if not overrides:
        return
    if not hand_joint_names:
        raise ValueError("scene_physics.robot.hand_joints requires semantic hand joint names")
    # Source assets mix explicit kv with compiler-derived dampratio. Resolve kv
    # before changing kp or inertia so unspecified damping remains unchanged.
    original_kv = {}
    if "dampratio" not in overrides and "kv" not in overrides:
        original = spec.compile()
        original_kv = {
            a.target: float(-original.actuator_biasprm[i, 2])
            for i, a in enumerate(spec.actuators)
        }
    for name in hand_joint_names:
        joint = spec.joint(name)
        if joint is None or joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"hand joint override requires a hinge joint: {name!r}")
        actuator = _position_actuator(spec, name)
        for field, attribute in (
            ("friction", "frictionloss"), ("armature", "armature"),
            ("actgravcomp", "actgravcomp"),
        ):
            if field in overrides:
                setattr(joint, attribute, overrides[field])
        if "damping" in overrides:
            joint.damping = [overrides["damping"], 0, 0]
        if "dampratio" in overrides:
            damping = {"dampratio": overrides["dampratio"]}
        elif "kv" in overrides:
            damping = {"kv": overrides["kv"]}
        else:
            damping = {"kv": original_kv[name]}
        inheritrange = actuator.inheritrange
        actuator.set_to_position(kp=overrides.get("kp", actuator.gainprm[0]), **damping)
        actuator.inheritrange = inheritrange
        if "max_torque_nm" in overrides:
            limit = overrides["max_torque_nm"]
            actuator.forcerange = [-limit, limit]
            actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            joint.actfrcrange = [-limit, limit]
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE


def object_bindings(asset, instance_id=None):
    prefix = "object_" if instance_id is None else f"object_{instance_id}_"
    return {
        "root_part": asset.root_part,
        "root_body": f"{prefix}{asset.root_part}",
        "root_joint": f"{prefix}root",
        "part_names": list(asset.parts),
        "part_bodies": {name: f"{prefix}{name}" for name in asset.parts},
        "joint_names": list(asset.joint_names),
        "joints": {name: f"{prefix}joint_{name}" for name in asset.joint_names},
    }


def check_object_physics(model, bindings, parts, *, backend=None):
    """Compare compiled principal-axis inertias in canonical part-local axes."""
    import mujoco
    import numpy as np

    # UniSim may adjust model fields while materializing. Inspect its loaded
    # nominal tables when checking a training scene, before any reset sampling.
    fields = ("mass", "ipos", "inertia", "iquat")
    tables = {}
    for name in fields:
        canonical = np.asarray(getattr(model, f"body_{name}"))
        if backend is None:
            tables[name] = canonical
            continue
        # A materialized MuJoCo pool reports live per-environment defaults with a
        # leading environment axis; before any randomization each row is the model table.
        value = np.asarray(backend.get_reset_term_default(f"body_{name}"))
        tables[name] = value[0] if value.ndim == canonical.ndim + 1 else value
    for part, body_name in bindings["part_bodies"].items():
        body_id = (
            int(backend.get_body_ids((body_name,))[0]) if backend else model.body(body_name).id
        )
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, tables["iquat"][body_id])
        rotation = rotation.reshape(3, 3)
        expected = parts[part]
        for actual, target in (
            (tables["mass"][body_id], expected["mass_kg"]),
            (tables["ipos"][body_id], expected["com_m"]),
            (
                rotation @ np.diag(tables["inertia"][body_id]) @ rotation.T,
                expected["inertia_kg_m2"],
            ),
        ):
            # MuJoCo's fullinertia eigensolver has finite absolute accuracy;
            # compare tensors as a whole, including near-zero off-diagonals.
            # Thin parts can incur more than 1 ppm of reconstruction roundoff.
            if np.linalg.norm(np.asarray(actual) - target) > 2e-6 * np.linalg.norm(target) + 1e-12:
                raise ValueError(f"compiled object physics differs for part {part!r}")


@dataclass(frozen=True, slots=True)
class TableSceneOptions:
    """Optional tabletop height override and physics collision choices."""

    enabled: bool = True
    table_height_m: float | None = None
    object_collision: bool = True
    robot_collision: bool = True

    def __post_init__(self) -> None:
        """Reject ambiguous support geometry or height choices."""
        for label, value in (
            ("enabled", self.enabled),
            ("object_collision", self.object_collision),
            ("robot_collision", self.robot_collision),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"scene.table.{label} must be boolean")
        validate_table_height(self.table_height_m)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> TableSceneOptions:
        """Build validated table choices from the Explore Hydra mapping."""
        fields = {
            "enabled",
            "table_height_m",
            "object_collision",
            "robot_collision",
        }
        unknown = set(value) - fields
        missing = fields - set(value)
        if unknown or missing:
            raise ValueError(
                "scene.table options must be explicit; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        return cls(
            enabled=value["enabled"],  # type: ignore[arg-type]
            table_height_m=value["table_height_m"],
            object_collision=value["object_collision"],  # type: ignore[arg-type]
            robot_collision=value["robot_collision"],  # type: ignore[arg-type]
        )


def _apply_scene_visuals(root: ET.Element, settings: Mapping[str, object]) -> None:
    """Author appearance in the MJCF that offline video reloads."""
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    visual_map = visual.find("map")
    if visual_map is None:
        visual_map = ET.SubElement(visual, "map")
    # Directional lights above a hand-sized scene need a wider shadow frustum
    # than MuJoCo's default; otherwise the tabletop shows clipped shadow bands.
    visual_map.set("shadowclip", str(settings["shadow_clip"]))
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    for name, value in settings["headlight"].items():
        headlight.set(name, _format_values(value))
    for name in ("key_light", "fill_light"):
        light = settings[name]
        ET.SubElement(
            root.find("worldbody"),
            "light",
            {
                "name": f"leanretarget_{name}",
                "directional": "true",
                "pos": "0 0 3",
                "dir": _format_values(light["direction"]),
                "diffuse": _format_values(light["diffuse"]),
                "specular": "0 0 0",
                "castshadow": str(light["castshadow"]).lower(),
            },
        )
    table = root.find(".//geom[@name='table_surface']")
    if table is not None:
        material = ET.SubElement(root.find("asset"), "material", {"name": "leanretarget_table"})
        for name, value in settings["table"].items():
            material.set(name, _format_values(value) if name == "rgba" else str(value))
        table.attrib.pop("rgba", None)
        table.set("material", "leanretarget_table")


def _collision_bits(robot_geoms):
    """The collision bits of the robot, the table and the object.

    A robot asset may use several bits of its own to filter self-collisions. The table and the
    object take bits that no robot geom uses, so that they collide with all of them. Bits 1 and 2
    always count as the robot's.
    """
    robot = 1 | 2
    for geom in robot_geoms:
        robot |= geom.contype
    free = [1 << bit for bit in range(31) if not robot & 1 << bit]
    if len(free) < 2:
        raise ValueError("the robot leaves no collision bits for the table and the object")
    return robot, free[0], free[1]


def _add_table_geometry(worldbody, table_geometry, table_mask, physical_parameters):
    """Author the same finite box used by kinematic retargeting."""
    import numpy as np

    table_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "table",
            "pos": _format_values(table_geometry.pose[:3]),
            "quat": _format_values(table_geometry.pose[3:]),
        },
    )
    ET.SubElement(
        table_body,
        "geom",
        {
            "name": "table_surface",
            "type": "box",
            "size": _format_values(np.asarray(table_geometry.size_m) / 2),
            "rgba": "0.72 0.68 0.58 1",
            **{name: str(value) for name, value in table_mask.items()},
            "friction": _format_values(physical_parameters["friction"]),
            **({"condim": str(physical_parameters["condim"])}
               if "condim" in physical_parameters else {}),
            "solref": _format_values(physical_parameters["contact_solref"]),
            "solimp": _format_values(physical_parameters["contact_solimp"]),
            "margin": str(physical_parameters.get("contact_margin", 0.0)),
            "gap": str(physical_parameters.get("contact_gap", 0.0)),
        },
    )


def _add_environment_geometry(root, scene_xml, physical_parameters, mask):
    """Materialize independent static entities; mesh supports are not table sensors."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    world = root.find("worldbody")
    assets = root.find("asset")
    for name, value in physical_parameters.get("environment", {}).items():
        geometry = CanonicalSupportGeometry.from_mapping(
            {k: v for k, v in value.items() if k not in {"contact", "contact_role"}}
        )
        contact = value["contact"]
        attributes = {
            "density": "0",
            **{name: str(value) for name, value in mask.items()},
            "condim": str(contact["condim"]),
            "friction": _format_values(contact["friction"]),
            "solref": _format_values(contact["solref"]),
            "solimp": _format_values(contact["solimp"]),
            "margin": str(contact["margin_m"]),
            "gap": str(contact["gap_m"]),
        }
        # Authored tabletop extensions keep the existing fingertip/table force scope.
        if value["contact_role"] == "table" and geometry.shape == "box":
            body = world.find("body[@name='table']")
            if body is not None:
                rot = Rotation.from_quat(
                    np.fromstring(body.get("quat"), sep=" "), scalar_first=True
                )
                pos = rot.inv().apply(
                    np.asarray(geometry.pose[:3]) - np.fromstring(body.get("pos"), sep=" ")
                )
                quat = (
                    rot.inv() * Rotation.from_quat(geometry.pose[3:], scalar_first=True)
                ).as_quat(scalar_first=True)
                ET.SubElement(body, "geom", {**attributes, "name": name, "type": "box",
                    "size": _format_values(np.asarray(geometry.size_m) / 2),
                    "pos": _format_values(pos), "quat": _format_values(quat)})
                continue
        body = ET.SubElement(world, "body", {"name": f"environment_{name}",
            "pos": _format_values(geometry.pose[:3]), "quat": _format_values(geometry.pose[3:])})
        if geometry.shape != "mesh":
            size = np.asarray(geometry.size_m, dtype=np.float64) / 2
            if geometry.shape == "plane" and size[2] <= 0:
                # An h2r floor is an infinite plane without a size; MuJoCo needs a positive
                # grid spacing (third value), which affects only rendering.
                size[2] = 1.0
            ET.SubElement(body, "geom", {**attributes, "name": f"environment_{name}",
                "type": geometry.shape, "size": _format_values(size)})
            continue
        directory = scene_xml.parent / "environment_meshes"
        directory.mkdir(exist_ok=True)
        for kind, meshes in (
            ("visual", (geometry.visual_mesh,)),
            ("collision", geometry.collision_meshes),
        ):
            for index, mesh in enumerate(meshes):
                mesh_name = f"environment_{name}_{kind}_{index}"
                path = directory / f"{mesh_name}.obj"
                _write_obj(path, mesh)
                ET.SubElement(
                    assets,
                    "mesh",
                    {"name": mesh_name, "file": path.relative_to(scene_xml.parent).as_posix()},
                )
                attrs = (
                    attributes
                    if kind == "collision"
                    else {"contype": "0", "conaffinity": "0", "density": "0"}
                )
                ET.SubElement(
                    body,
                    "geom",
                    {
                        **attrs,
                        "name": mesh_name,
                        "type": "mesh",
                        "mesh": mesh_name,
                        "group": "3" if kind == "collision" else "2",
                        "rgba": "0.65 0.65 0.65 1",
                    },
                )


def _apply_hand_collision_mesh_limits(spec, settings, hand_roots):
    """Limit collision meshes below the semantic wrists, leaving arm meshes alone."""
    if not settings.get("enabled", False):
        return
    for name in hand_roots:
        body = spec.body(name)
        if body is None:
            raise ValueError(f"hand collision mesh root body not found: {name!r}")
        for geom in body.find_all("geom"):
            if geom.meshname and (geom.contype or geom.conaffinity):
                spec.mesh(geom.meshname).maxhullvert = settings["maxhullvert"]


def write_scene_xml(
    *,
    scene_xml: Path,
    robot_xml: Path,
    robot_q: Mapping[str, float],
    object_asset: object = None,
    collision_resource: object = None,
    root_pose: object = None,
    object_q: object = None,
    objects: Mapping[str, object] | None = None,
    physical_parameters: Mapping[str, object],
    table_options: TableSceneOptions,
    table_geometry: CanonicalSupportGeometry,
    expected_robot_joint_order: tuple[str, ...],
    hand_joint_names: Sequence[str] = (),
    scene_visuals: Mapping[str, object] | None = None,
    arm_contract: Mapping[str, object] | None = None,
    robot_asset_root: Path | None = None,
    scene_modifier=None,
    parked_q: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Copy robot/object closure and author one self-contained MJCF document.

    ``parked_q`` holds the joints of a hand the task does not use at constant positions (a
    number, or a pose joint's seven values). They stay in the scene and keep their actuators,
    which follow the MJCF joint order of the whole robot; the returned ``robot_joint_order``
    lists only the other joints.
    """
    import mujoco
    import numpy as np

    parked_q = dict(parked_q or {})
    if set(parked_q) & set(expected_robot_joint_order):
        raise ValueError("a parked joint cannot also be a reference robot joint")
    source_robot = Path(robot_xml).resolve()
    source_spec = mujoco.MjSpec.from_file(str(source_robot))
    profile = physical_parameters.get("scene_physics", {})
    hand_overrides = profile.get("robot", {}).get("hand_joints", {})
    if hand_overrides:
        if not set(hand_joint_names) <= set(expected_robot_joint_order):
            raise ValueError("hand joint overrides must target reference robot joints")
        named_overrides = {
            name for entry in profile.get("position_actuator_overrides", [])
            for name in entry["joints"]
        }
        overlap = set(hand_joint_names) & named_overrides
        if overlap:
            raise ValueError(
                "scene_physics.robot.hand_joints overlaps position_actuator_overrides: "
                f"{sorted(overlap)}"
            )
    _apply_position_actuator_overrides(
        source_spec,
        profile.get("position_actuator_overrides", []),
        (*expected_robot_joint_order, *parked_q),
    )
    _apply_hand_joint_overrides(source_spec, hand_overrides, hand_joint_names)
    # Pose joints are free joints driven by a servo of the evaluation, not by an actuator.
    # Actuators follow the MJCF joint order, parked joints included.
    whole_robot = set(expected_robot_joint_order) | set(parked_q)
    actuated_joint_order = tuple(
        joint.name for joint in source_spec.joints
        if joint.name in whole_robot and joint.type != mujoco.mjtJoint.mjJNT_FREE
    )
    target_limited = profile.get("robot", {}).get("actuator_ctrl_limited")
    if target_limited is not None:
        # Absence inherits the model. Explicit true/false changes only target clipping.
        for name in actuated_joint_order:
            _position_actuator(source_spec, name).ctrllimited = (
                mujoco.mjtLimited.mjLIMITED_TRUE if target_limited
                else mujoco.mjtLimited.mjLIMITED_FALSE
            )
    hand_roots = (
        [component["wrist_frame"]["tracking_body"] for component in arm_contract["components"]]
        if arm_contract
        else ["right_base", "left_base"]
    )
    _apply_hand_collision_mesh_limits(
        source_spec,
        profile.get("robot", {}).get("hand_collision_mesh_simplification", {}),
        hand_roots,
    )
    # UniLab scene entities select geoms by name, and robot assets may leave collision
    # geoms unnamed. Name those after their body before the scene is serialized.
    for body in source_spec.bodies:
        ordinal = 0
        for geom in body.geoms:
            if geom.name or not (geom.contype or geom.conaffinity):
                continue
            geom.name = f"{body.name}_collision_geom_{ordinal}"
            ordinal += 1
    # MjSpec resolves inherited geom defaults, including collision masks.
    # h2r scene contact values apply to every colliding robot, object and table geom,
    # except robot friction: the h2r robot package authors it on its own geoms.
    for geom in source_spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.condim = physical_parameters["condim"]
            geom.solref = physical_parameters["contact_solref"]
            geom.solimp = physical_parameters["contact_solimp"]
            geom.margin = physical_parameters.get("contact_margin", 0.0)
            geom.gap = physical_parameters.get("contact_gap", 0.0)
    tree = ET.ElementTree(ET.fromstring(source_spec.to_xml()))
    root = tree.getroot()
    restore_mesh_hull_limits(root, source_spec)
    if root.tag != "mujoco":
        raise ValueError("the robot model must be a MuJoCo XML document")
    actuator = root.find("actuator")
    if actuator is None:
        raise ValueError("robot MJCF must define joint actuators")
    actuators_by_joint = {}
    for node in actuator:
        joint_name = node.get("joint")
        if not joint_name or joint_name in actuators_by_joint:
            raise ValueError("robot actuators must target distinct named joints")
        actuators_by_joint[joint_name] = node
    if set(actuators_by_joint) != set(actuated_joint_order):
        raise ValueError("robot actuator joints must match the reference scalar joints exactly")
    # Align ctrl with the reference joint order without changing actuator parameters.
    actuator[:] = [actuators_by_joint[name] for name in actuated_joint_order]
    root.set("model", "leanretarget_robot_object_scene")
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    source_meshdir = compiler.get("meshdir", "")
    compiler.set("angle", "radian")
    compiler.set("inertiafromgeom", "auto")
    compiler.set("balanceinertia", "false")
    compiler.set("meshdir", ".")
    compiler.set("strippath", "false")
    _copy_robot_file_closure(
        root, source_robot, source_meshdir, scene_xml.parent, asset_root=robot_asset_root,
    )

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("gravity", _format_values(physical_parameters["gravity_m_s2"]))
    option.set("integrator", str(physical_parameters["integrator"]))
    option.set("solver", str(physical_parameters["solver"]))
    option.set("iterations", str(physical_parameters["solver_iterations"]))
    option.set("ls_iterations", str(physical_parameters["line_search_iterations"]))
    if "contact_cone" in physical_parameters:
        option.set("cone", physical_parameters["contact_cone"])
    if "contact_impratio" in physical_parameters:
        option.set("impratio", str(physical_parameters["contact_impratio"]))
    if "solver_tolerance" in physical_parameters:
        option.set("tolerance", str(physical_parameters["solver_tolerance"]))
    if "timestep_s" in physical_parameters:
        option.set("timestep", str(physical_parameters["timestep_s"]))
    if objects is None:
        records = [(None, object_asset, collision_resource, root_pose, object_q)]
    else:
        records = [
            (instance_id if len(objects) > 1 else None, entry.asset,
             entry.collision_resource, entry.target.root_pose[0], entry.target.q[0])
            for instance_id, entry in objects.items()
        ]
    object_centers = [np.asarray(record[3])[:3] for record in records]
    arm_components = list(arm_contract["components"]) if arm_contract else []
    sides = (
        tuple(str(component["hand_side"]) for component in arm_components)
        if arm_contract
        else ("right", "left")
    )
    fixed_root = {}
    if arm_contract:
        root_names = []
        fixed_poses = []
        wrist_positions = []
        for component in arm_components:
            poses, root_name, fixed_pose = model_wrist_poses(
                source_robot,
                tuple(robot_q),
                np.concatenate([np.atleast_1d(value) for value in robot_q.values()])[None],
                component["wrist_frame"],
            )
            root_names.append(root_name)
            fixed_poses.append(fixed_pose)
            wrist_positions.append(poses[0, :3])
        # The first arm's fixed installation root is persisted as lineage evidence. Pose arms
        # hang from free joints and have none.
        if all(pose is not None for pose in fixed_poses):
            fixed_root = {
                "robot_root_body": root_names[0],
                "fixed_root_pose": np.concatenate(fixed_poses).tolist(),
            }
        initial_centers = np.stack((*wrist_positions, *object_centers))
    else:
        right_position = np.asarray(
            [robot_q[f"right_trans_{axis}"] for axis in "xyz"], dtype=np.float64
        )
        left_position = np.asarray(
            [
                robot_q["left_trans_x"],
                -robot_q["left_trans_y"],
                robot_q["left_trans_z"],
            ],
            dtype=np.float64,
        )
        initial_centers = np.stack((right_position, left_position, *object_centers))
    view_center = (initial_centers.min(axis=0) + initial_centers.max(axis=0)) / 2.0
    view_extent = max(1.2, 0.75 * float(np.max(np.ptp(initial_centers, axis=0))))
    statistic = root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(root, "statistic")
    statistic.set("center", _format_values(view_center))
    statistic.set("extent", f"{view_extent:.17g}")

    asset_node = root.find("asset")
    worldbody = root.find("worldbody")
    if asset_node is None or worldbody is None:
        raise ValueError("the robot MJCF must define asset and worldbody")
    object_inventory = {}
    object_collision_geom_names = []
    exclusions = []
    object_initial_qpos = []
    object_joint_names = set()
    robot_bits, table_bit, object_bit = _collision_bits(source_spec.geoms)
    object_mask = {
        "contype": object_bit,
        "conaffinity": robot_bits | (object_bit if len(records) > 1 else 0),
    }
    for index, (instance_id, asset, collision, pose, q) in enumerate(records):
        key = list(objects)[index] if objects is not None else None
        parameters = physical_parameters
        if objects is not None:
            parameters = {**physical_parameters, **physical_parameters["objects"][key]}
        record = _add_scene_object(
            root, asset_node, worldbody, scene_xml, instance_id, asset, collision, pose, q,
            parameters, object_mask,
        )
        object_inventory[key] = record["bindings"]
        object_collision_geom_names.extend(record["collision_geom_names"])
        exclusions.extend(record["exclusions"])
        object_initial_qpos.extend(record["initial_qpos"])
        object_joint_names.update(record["bindings"]["joints"].values())
    frame_body_names = ["right_base", "right_palm_link", "left_base", "left_palm_link"]
    if arm_contract:
        frame_body_names = list(
            dict.fromkeys(
                [
                    *(str(c["wrist_frame"]["tracking_body"]) for c in arm_components),
                    *arm_contract["fingertip_bodies"],
                ]
            )
        )
    for bindings in object_inventory.values():
        frame_body_names.extend(bindings["part_bodies"].values())
    table_mask: dict[str, int] | None = None
    if table_options.enabled:
        table_affinity = 0
        if table_options.object_collision:
            table_affinity |= object_bit
        if table_options.robot_collision:
            table_affinity |= robot_bits
        table_mask = {"contype": table_bit, "conaffinity": table_affinity}
        _add_table_geometry(worldbody, table_geometry, table_mask, physical_parameters)
        frame_body_names.append("table")

    _add_environment_geometry(
        root, scene_xml, physical_parameters,
        {"contype": table_bit, "conaffinity": object_bit | robot_bits},
    )

    if scene_modifier is not None:
        scene_modifier(root, sides, arm_components, table_options)

    robot_joint_order = tuple(str(node.get("name")) for node in worldbody.findall(".//joint"))
    robot_joint_order = tuple(
        name for name in robot_joint_order if name not in object_joint_names
    )
    held = {**robot_q, **parked_q}
    if set(robot_joint_order) != set(held) or set(robot_q) != set(expected_robot_joint_order):
        raise ValueError("the MJCF joint order differs from the reference mapping")
    initial_qpos = [value for name in robot_joint_order for value in np.atleast_1d(held[name])]
    parked_joint_order = tuple(name for name in robot_joint_order if name in parked_q)
    robot_joint_order = tuple(name for name in robot_joint_order if name not in parked_q)
    if robot_joint_order != expected_robot_joint_order:
        raise ValueError("the MJCF joint order differs from the reference mapping")
    initial_qpos.extend(object_initial_qpos)
    keyframe = root.find("keyframe")
    if keyframe is None:
        keyframe = ET.SubElement(root, "keyframe")
    if keyframe.findall("key"):
        raise ValueError("the robot MJCF unexpectedly defines keyframes")
    ET.SubElement(
        keyframe,
        "key",
        {
            "name": INITIAL_KEYFRAME_NAME,
            "qpos": _format_values(initial_qpos),
            "ctrl": _format_values(held[name] for name in actuated_joint_order),
        },
    )
    if scene_visuals is not None:
        _apply_scene_visuals(root, scene_visuals)
    ET.indent(tree, space="  ")
    tree.write(scene_xml, encoding="utf-8", xml_declaration=True)
    return {
        "objects": object_inventory,
        **({"object_bindings": next(iter(object_inventory.values()))}
           if len(object_inventory) == 1 else {}),
        "robot_joint_order": robot_joint_order,
        **({"parked_joint_order": parked_joint_order} if parked_q else {}),
        "frame_body_names": tuple(frame_body_names),
        **fixed_root,
        "wrist_tracking_bodies": {
            str(component["hand_side"]): str(component["wrist_frame"]["tracking_body"])
            for component in arm_components
        }
        if arm_contract
        else {"right": "right_base", "left": "left_base"},
        "object_collision_geom_names": object_collision_geom_names,
        "collision": {
            "bits": {
                "robot": robot_bits,
                "table": table_bit,
                "object": object_bit,
            },
            "object": object_mask,
            "table": table_mask,
            "adjacent_body_exclusions": exclusions,
            "robot_table_enabled": (table_options.enabled and table_options.robot_collision),
            "object_table_enabled": (table_options.enabled and table_options.object_collision),
            "hand_object_enabled": True,
        },
        "materializer": {
            "api": "mujoco.MjSpec.from_file",
            "mujoco_version": mujoco.__version__,
        },
        "view": {
            "statistic_center_xyz": view_center.tolist(),
            "statistic_extent": view_extent,
            "camera_tracking_default": False,
            "table_visual": "collision_box",
        },
    }


def _add_scene_object(
    root, asset_node, worldbody, scene_xml, instance_id, object_asset,
    collision_resource, root_pose, object_q, physical_parameters, mask,
):
    """Author one independent root and its local geometry and articulation."""
    import numpy as np

    asset_root = scene_xml.parent / "assets/object"
    directory = Path("assets/object") / (instance_id or "")
    prefix = f"{instance_id}_" if instance_id else ""
    root_pose_values = np.asarray(root_pose, dtype=np.float64)
    visual_mesh_names: dict[str, str] = {}
    for part_name, mesh in object_asset.parts.items():
        relative = (directory / "visual") / f"{part_name}.obj"
        _write_obj(scene_xml.parent / relative, mesh)
        mesh_name = f"leanretarget_object_visual_{prefix}{part_name}"
        ET.SubElement(
            asset_node,
            "mesh",
            {"name": mesh_name, "file": relative.as_posix()},
        )
        visual_mesh_names[part_name] = mesh_name
    collision_mesh_names: dict[tuple[str, str], str] = {}
    for piece in collision_resource.pieces:
        if isinstance(piece, CapsuleCollisionPiece):
            continue
        relative = (directory / "collision") / piece.object_part / f"{piece.name}.obj"
        _write_obj(scene_xml.parent / relative, piece.mesh)
        mesh_name = f"leanretarget_object_collision_{prefix}{piece.object_part}_{piece.name}"
        ET.SubElement(
            asset_node,
            "mesh",
            {"name": mesh_name, "file": relative.as_posix()},
        )
        collision_mesh_names[piece.object_part, piece.name] = mesh_name
    if not asset_root.is_dir():
        raise RuntimeError("object mesh materialization did not create its asset directory")

    parts = physical_parameters["parts"]
    if set(parts) != set(object_asset.parts):
        raise ValueError("nominal physics must cover every object part")
    bindings = object_bindings(object_asset, instance_id)
    joint_values = dict(zip(object_asset.joint_names, np.asarray(object_q), strict=True))
    bodies = {}
    root_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": bindings["root_body"],
            "pos": _format_values(root_pose_values[:3]),
            "quat": _format_values(root_pose_values[3:]),
        },
    )
    ET.SubElement(root_body, "freejoint", name=bindings["root_joint"])
    if physical_parameters.get("root_fixed", False):
        # A fixed root keeps the free-joint state layout used by every method component; in
        # this private planning/training model a weld to the world holds its reference pose.
        equality = root.find("equality")
        if equality is None:
            equality = ET.SubElement(root, "equality")
        # Anchor the weld at the root itself: its rotation residual then has no lever arm.
        ET.SubElement(
            equality, "weld", name=f"{bindings['root_body']}_fixed", body1=bindings["root_body"],
            anchor=_format_values(root_pose_values[:3]),
        )
    bodies[object_asset.root_part] = root_body
    pending = list(object_asset.joints)
    compiled_joint_order = []
    while pending:
        for joint in list(pending):
            if joint.parent not in bodies:
                continue
            from leanretarget.object_kinematics import joint_body_parameters

            rest, pivot, axis = joint_body_parameters(joint)
            body = ET.SubElement(
                bodies[joint.parent],
                "body",
                {
                    "name": bindings["part_bodies"][joint.child],
                    "pos": _format_values(rest[:3]),
                    "quat": _format_values(rest[3:]),
                },
            )
            parameters = physical_parameters["joints"][joint.name]
            attributes = {
                "name": bindings["joints"][joint.name],
                "type": "hinge" if joint.joint_type == "revolute" else "slide",
                "axis": _format_values(axis),
                "pos": _format_values(pivot),
                "damping": str(parameters["damping"]),
                "frictionloss": str(parameters["frictionloss"]),
                "armature": str(parameters["armature"]),
                "limited": "false",
            }
            for key, attribute in (("stiffness", "stiffness"), ("springref_rad", "springref")):
                if key in parameters:
                    attributes[attribute] = str(parameters[key])
            limits = parameters["limits"]
            if limits is not None:
                attributes.update(limited="true", range=_format_values(limits))
            if parameters.get("solimpfriction") is not None:
                attributes["solimpfriction"] = _format_values(parameters["solimpfriction"])
            for key in ("solreffriction", "solimplimit", "solreflimit"):
                if key in parameters:
                    attributes[key] = _format_values(parameters[key])
            ET.SubElement(body, "joint", attributes)
            bodies[joint.child] = body
            pending.remove(joint)
    for name, parameters in physical_parameters["joints"].items():
        if "follows" not in parameters:
            continue
        equality = root.find("equality")
        if equality is None:
            equality = ET.SubElement(root, "equality")
        # As stiff as the timestep allows: with the default solref and solimp, the fast turns of a
        # Rubik's cube pulled the cubies of one layer up to 20 degrees apart.
        ET.SubElement(
            equality, "joint", name=f"{bindings['joints'][name]}_follows",
            joint1=bindings["joints"][name], joint2=bindings["joints"][parameters["follows"]],
            polycoef="0 1 0 0 0", solref="0.005 1", solimp="0.99 0.999 0.001 0.5 2",
        )
    object_collision_geom_names = []
    for part_name, body in bodies.items():
        PartPhysics(**parts[part_name]).require_complete()
        _add_inertial(body, parts[part_name])
        object_collision_geom_names.extend(
            _add_object_geometries(
                body,
                part_name=part_name,
                name_prefix=prefix,
                mask=mask,
                visual_mesh_name=visual_mesh_names[part_name],
                collision_resource=collision_resource,
                collision_mesh_names=collision_mesh_names,
                physical_parameters=physical_parameters,
            )
        )
    # XML depth-first order can differ from the canonical joint declaration order.
    inverse_joints = {value: key for key, value in bindings["joints"].items()}
    compiled_joint_order = [inverse_joints[node.get("name")] for node in root_body.iter("joint")]
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    exclusions = []
    for joint in object_asset.joints:
        pair = [bindings["part_bodies"][joint.parent], bindings["part_bodies"][joint.child]]
        ET.SubElement(contact, "exclude", body1=pair[0], body2=pair[1])
        exclusions.append(pair)
    return {
        "bindings": bindings,
        "initial_qpos": [*root_pose_values, *(joint_values[n] for n in compiled_joint_order)],
        "collision_geom_names": object_collision_geom_names,
        "exclusions": exclusions,
    }


def model_wrist_poses(model_path, joint_names, q, frame):
    """Evaluate reference FK once during materialization, including a fixed mount pose.

    ``q`` has the qpos layout of ``joint_names``. A pose arm hangs from a named free joint and
    has no fixed mount: its root pose is ``None``.
    """
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    widths = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
    indices = []
    for name in joint_names:
        joint = model.joint(name)
        start = int(joint.qposadr[0])
        indices.extend(range(start, start + widths.get(int(joint.type[0]), 1)))
    body_id = model.body(frame["tracking_body"]).id
    root_id = body_id
    while model.body_parentid[root_id] != 0:
        root_id = int(model.body_parentid[root_id])
    root_joint = int(model.body_jntadr[root_id])
    free_root = (
        model.body_jntnum[root_id] == 1
        and model.jnt_type[root_joint] == mujoco.mjtJoint.mjJNT_FREE
        and model.joint(root_joint).name in joint_names
    )
    if model.body_jntnum[root_id] and not free_root:
        raise ValueError("arm-hand model requires a fixed installation root or a pose joint")
    local = frame["tracking_pose"]
    local_pose = np.array([*local["xyz"], *local["wxyz"]])
    poses = []
    for positions in q:
        data.qpos[indices] = positions
        mujoco.mj_forward(model, data)
        rotation = Rotation.from_quat(data.xquat[body_id][[1, 2, 3, 0]])
        local_rotation = Rotation.from_quat(local_pose[[4, 5, 6, 3]])
        poses.append(
            np.r_[
                data.xpos[body_id] + rotation.apply(local_pose[:3]),
                (rotation * local_rotation).as_quat()[[3, 0, 1, 2]],
            ]
        )
    root_pose = None if free_root else np.r_[data.xpos[root_id], data.xquat[root_id]]
    return np.asarray(poses), model.body(root_id).name, root_pose


def _copy_robot_file_closure(
    root: ET.Element,
    robot_xml: Path,
    source_meshdir: str,
    scene_dir: Path,
    *,
    asset_root: Path | None = None,
) -> None:
    """Copy every robot mesh referenced by the source MJCF into the scene."""
    mesh_root = (robot_xml.parent / source_meshdir).resolve()
    allowed_root = mesh_root if asset_root is None else asset_root.resolve()
    copied: set[Path] = set()
    for node in root.findall(".//*[@file]"):
        if node.tag != "mesh":
            raise ValueError(f"unsupported non-mesh robot file dependency: {node.tag}")
        relative = Path(str(node.get("file")))
        if relative.is_absolute():
            raise ValueError("robot mesh paths must be relative")
        source = (mesh_root / relative).resolve()
        if not source.is_relative_to(allowed_root) or not source.is_file():
            raise FileNotFoundError(f"robot mesh dependency is unavailable: {source}")
        destination_relative = Path("assets/robot") / source.relative_to(allowed_root)
        destination = scene_dir / destination_relative
        if destination not in copied:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.add(destination)
        node.set("file", destination_relative.as_posix())
    if not copied:
        raise ValueError("robot MJCF did not declare any mesh dependencies")


def _add_inertial(body: ET.Element, parameters: Mapping[str, object]) -> None:
    """Add one exact mass, center of mass, and full inertia tensor."""
    inertia = parameters["inertia_kg_m2"]
    if not isinstance(inertia, Sequence) or len(inertia) != 3:
        raise ValueError("part inertia must be a three-by-three tensor")
    rows = [list(row) for row in inertia]
    if any(len(row) != 3 for row in rows):
        raise ValueError("part inertia must be a three-by-three tensor")
    full_inertia = (
        rows[0][0],
        rows[1][1],
        rows[2][2],
        rows[0][1],
        rows[0][2],
        rows[1][2],
    )
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": _format_values(parameters["com_m"]),
            "mass": str(parameters["mass_kg"]),
            "fullinertia": _format_values(full_inertia),
        },
    )


def _add_object_geometries(
    body: ET.Element,
    *,
    part_name: str,
    name_prefix: str = "",
    mask: Mapping[str, int],
    visual_mesh_name: str,
    collision_resource: object,
    collision_mesh_names: Mapping[tuple[str, str], str],
    physical_parameters: Mapping[str, object],
) -> tuple[str, ...]:
    """Add visual geometry and collision pieces, preserving native capsules."""
    color = "0.12 0.38 0.82 1"
    ET.SubElement(
        body,
        "geom",
        {
            "name": f"leanretarget_object_visual_geom_{name_prefix}{part_name}",
            "type": "mesh",
            "mesh": visual_mesh_name,
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "rgba": color,
        },
    )
    names: list[str] = []
    for piece in collision_resource.pieces:
        if piece.object_part != part_name:
            continue
        geom_name = f"leanretarget_object_collision_geom_{name_prefix}{piece.object_part}_{piece.name}"
        if isinstance(piece, CapsuleCollisionPiece):
            geometry = {
                "type": "capsule",
                "size": _format_values([piece.radius_m, piece.half_length_m]),
                "pos": _format_values(piece.pos_m),
                "quat": _format_values(piece.quat_wxyz),
            }
        else:
            geometry = {"type": "mesh", "mesh": collision_mesh_names[piece.object_part, piece.name]}
        ET.SubElement(
            body,
            "geom",
            {
                "name": geom_name,
                **geometry,
                "group": "3",
                **{name: str(value) for name, value in mask.items()},
                "density": "0",
                "rgba": "0.95 0.55 0.1 0.14",
                "friction": _format_values(physical_parameters["friction"]),
                **({"condim": str(physical_parameters["condim"])}
                   if "condim" in physical_parameters else {}),
                "solref": _format_values(physical_parameters["contact_solref"]),
                "solimp": _format_values(physical_parameters["contact_solimp"]),
                "margin": str(physical_parameters.get("contact_margin", 0.0)),
                "gap": str(physical_parameters.get("contact_gap", 0.0)),
            },
        )
        names.append(geom_name)
    if not names:
        raise ValueError(f"collision resource does not cover object part {part_name!r}")
    return tuple(names)


def _write_obj(path: Path, mesh: object) -> None:
    """Write one deterministic Wavefront OBJ mesh."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in mesh.vertices]
    lines.extend(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n" for a, b, c in mesh.faces)
    path.write_text("".join(lines), encoding="utf-8")


def _format_values(values: object) -> str:
    """Format numeric values for stable MJCF attributes."""
    result = tuple(float(value) for value in values)  # type: ignore[union-attr]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("MJCF numeric attributes require finite non-empty values")
    return " ".join(f"{value:.17g}" for value in result)
