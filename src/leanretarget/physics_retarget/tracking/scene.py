"""Materialize the training scene of one reference: MJCF, manifest, task arrays and task spec."""

from __future__ import annotations

import math
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from leanretarget.contracts.object_collision import CapsuleCollisionPiece
from leanretarget.contracts.reference import POSE_UNIT, joint_columns
from leanretarget.fields import (
    file_sha256,
    read_json,
    write_json,
)
from leanretarget.kinematic_retarget.robot_assets import robot_asset_root
from leanretarget.physics_retarget.tracking.reference import (
    ReferenceOptions,
    SourceWindow,
    TrackingReferenceBundle,
    load_reference_bundle,
)
from leanretarget.physics_retarget.tracking.scene_options import EnvironmentOptions
from leanretarget.physics_retarget.tracking.task_spec import TASK_SPEC_SCHEMA
from leanretarget.physics_retarget.tracking.terms.contacts import (
    append_contact_sensors,
    append_object_support_sensors,
)
from leanretarget.physics_retarget.tracking.terms.control import (
    ActionScaleOptions,
    build_action_scale_contract,
)
from leanretarget.physics_retarget.tracking.terms.randomization import (
    object_support_sensors_required,
)
from leanretarget.physics_retarget.tracking.terms.reward import (
    REWARD_EXTENSION_FIELDS,
    reward_extensions_from_mapping,
)
from leanretarget.scene.mujoco_scene import (
    TableSceneOptions,
    model_wrist_poses,
    nominal_scene_parameters,
    write_scene_xml,
)
from leanretarget.tabletop import resolve_table, table_from_mapping, table_height

INITIAL_KEYFRAME_NAME = "reference_initial"


@dataclass(frozen=True, slots=True)
class TrackingSceneJob:
    """Paths owned by one ignored temporary TRACKING scene job."""

    path: Path

    @property
    def scene_dir(self) -> Path:
        """Return the self-contained scene directory.

        Args:
            None.

        Returns:
            Scene directory below the temporary job.
        """
        return self.path / "scene"

    @property
    def scene_xml(self) -> Path:
        """Return the materialized MJCF path.

        Args:
            None.

        Returns:
            Absolute ``scene.xml`` path.
        """
        return self.scene_dir / "scene.xml"

    @property
    def manifest_path(self) -> Path:
        """Return the Explore scene manifest path.

        Args:
            None.

        Returns:
            Absolute scene manifest path.
        """
        return self.scene_dir / "scene_manifest.json"

    @property
    def task_spec_path(self) -> Path:
        """Return the job-local task program descriptor.

        Args:
            None.

        Returns:
            Absolute JSON descriptor path outside the scene hash closure.
        """
        return self.path / "task_spec.json"

    @property
    def task_arrays_path(self) -> Path:
        """Return the job-local finite reference array archive.

        Args:
            None.

        Returns:
            Absolute compressed NumPy archive path.
        """
        return self.path / "task_arrays.npz"

    @property
    def request_path(self) -> Path:
        """Return the optional persisted scene-check request path.

        Args:
            None.

        Returns:
            Absolute request JSON path.
        """
        return self.path / "worker_request.json"

    def cleanup(self) -> None:
        """Remove this exact temporary job if it still exists.

        Args:
            None.

        Returns:
            None.
        """
        if self.path.is_dir():
            shutil.rmtree(self.path)


def validate_tracking_object_structure(bundle: TrackingReferenceBundle) -> None:
    """Reject target objects whose structure the TRACKING scene recipe cannot author.

    Rigid objects and revolute assemblies use the canonical part/joint order.

    Args:
        bundle: Generic single-target reference bundle selected by the loader.

    Returns:
        None.
    """
    from leanretarget.contracts import object_asset_fingerprint

    target = bundle.target_object
    asset = bundle.object_asset
    collision = bundle.collision_resource
    profile = bundle.object_point_profile
    if target.asset_id != asset.asset_id:
        raise ValueError("TRACKING recipe target trajectory and canonical asset identities differ")
    if any(joint.joint_type != "revolute" for joint in asset.joints):
        raise ValueError("TRACKING object angle tracking requires revolute joints")
    if target.joint_names != asset.joint_names:
        raise ValueError("TRACKING trajectory joint order differs from its asset")
    if target.q.ndim != 2 or target.q.shape[1] != len(asset.joints):
        raise ValueError("TRACKING target joint coordinates must match the canonical joints")
    if set(target.tracking_parts) != set(asset.parts):
        raise ValueError("TRACKING recipe requires all canonical tracking parts")
    for part_name in asset.parts:
        tracking = target.tracking_parts[part_name]
        if tracking.object_part != part_name or not tracking.point_names:
            raise ValueError(f"TRACKING recipe requires named tracking points for {part_name!r}")
    if getattr(profile, "object_instance_id", None) != target.object_instance_id:
        raise ValueError("TRACKING point profile does not bind the target object")
    if set(getattr(profile, "tracking_parts", ())) != set(asset.parts):
        raise ValueError("TRACKING point profile requires complete part coverage")
    if collision.object_asset_fingerprint != object_asset_fingerprint(asset):
        raise ValueError("TRACKING collision resource does not bind the canonical asset")
    if collision.frame != "object_part_local" or collision.unit != "m":
        raise ValueError("TRACKING collision resource must use object-part-local meters")
    collision_parts = {piece.object_part for piece in collision.pieces}
    if collision_parts != set(asset.parts):
        raise ValueError("TRACKING collision resource must cover all parts")


def materialize_scene_job(
    *,
    reference_path: str | Path,
    scene_physics=None,
    simulator=None,
    contact_robot_configuration: Mapping[str, object] | None = None,
    source_window: SourceWindow | None = None,
    reference_options: ReferenceOptions | None = None,
    table_options: TableSceneOptions | None = None,
    environment_options: EnvironmentOptions | None = None,
    contact_sensor_extra_forward: bool = False,
    action_scale_options: ActionScaleOptions | None = None,
    observation_contract: Mapping[str, object] | None = None,
    scene_visuals: Mapping[str, object] | None = None,
    fingertip_contact_bodies: Mapping[str, str] | None = None,
    job_parent: str | Path | None = None,
    action_reference=None,
) -> TrackingSceneJob:
    """Build a self-contained MJCF scene from one verified artifact lineage.

    Args:
        reference_path: Robot kinematic-reference artifact directory or manifest.
        source_window: Timestamp bounds whose first state initializes the scene.
        reference_options: Task-clock choices shared with the future task.
        table_options: Inherited box height override and collision choices.
        environment_options: Simulator timing and randomization choices.
        contact_sensor_extra_forward: Refresh all contact sensors after integration when enabled.
        contact_robot_configuration: This run's Hydra robot name and contact mapping.
        scene_visuals: Validated rendering settings authored in the scene XML.
        fingertip_contact_bodies: Optional method-local tracking-marker to contact-body mapping.
        job_parent: Optional parent for the temporary job, defaulting to ``/tmp``.

    Returns:
        Temporary job containing ``scene.xml``, copied assets, and a manifest.
    """
    import numpy as np

    from leanretarget.contracts import object_asset_fingerprint
    from leanretarget.h2r.input import load_bound_task
    from leanretarget.physics_retarget.tracking.physical_profile import (
        TRACKING_PHYSICAL_PROFILE,
        tracking_physical_profile_fingerprint,
    )

    if table_options is not None and table_options.table_height_m is not None:
        raise ValueError("Table height is owned by the h2r task")
    window = source_window or SourceWindow()
    reference_clock = reference_options or ReferenceOptions()
    table = table_options or TableSceneOptions()
    environment = environment_options or EnvironmentOptions()
    if action_scale_options is None:
        raise ValueError("TRACKING native scene requires explicit action scale options")
    action_scales = action_scale_options
    if observation_contract is None:
        raise ValueError("TRACKING native scene requires an explicit observation contract")
    if observation_contract["action_base"] != "action_reference_controls":
        # Kinematic-base ablation: train on the action input's kinematic parent.
        action_reference = None
    elif action_reference is None:
        raise ValueError(
            "observation.action_base=action_reference requires an action_retarget input; "
            "use one or override "
            "rl_train.task.observation.action_base=kinematic_reference"
        )
    saved_reference = action_reference.product if action_reference is not None else None
    whole_robot = load_reference_bundle(
        reference_path=reference_path,
        source_window=window,
        options=reference_clock,
        robot_id=str(observation_contract["robot_profile"]),
        saved_reference=saved_reference,
    )
    # The task trains the hands it uses; a parked hand stays in the scene at constant targets.
    bundle = whole_robot.active_view()
    parked_q = whole_robot.parked_q()
    if tuple(observation_contract["robot_joint_order"]) != bundle.mjcf_joint_order:
        raise ValueError(
            "the observation contract must cover exactly the robot joints of the task hands"
        )
    # Joint-position control executes N-1 intervals between N reference states.
    reference_steps = bundle.frame_count - 1
    if reference_steps < 1:
        raise ValueError("joint-position reference requires at least two state frames")
    if environment.episode_seconds is None:
        max_episode_steps = reference_steps
        environment = replace(environment, episode_seconds=reference_steps / bundle.task_fps)
    else:
        step_count = environment.episode_seconds * bundle.task_fps
        max_episode_steps = max(1, round(step_count))
        if reference_steps > max_episode_steps:
            raise ValueError("reference must not exceed the configured episode")
    from types import SimpleNamespace

    for entry in bundle.objects.values():
        validate_tracking_object_structure(SimpleNamespace(
            target_object=entry.target, object_asset=entry.asset,
            collision_resource=entry.collision_resource, object_point_profile=entry.point_profile,
        ))
    multiple = len(bundle.objects) > 1
    loaded = bundle.loaded_artifact
    reference = loaded.reference
    extensions = reward_extensions_from_mapping(
        {
            name: value for name, value in observation_contract["reward"].items()
            if name in REWARD_EXTENSION_FIELDS
        }
    )
    sampled_contacts = None
    if multiple and extensions.contact_distance_weight > 0:
        raise ValueError("the multi-object contact distance reward is not implemented")
    if extensions.contact_active:
        from leanretarget.scene.contacts.reference import (
            prepare_training_contacts,
            stack_object_contacts,
        )

        grouped_contacts = prepare_training_contacts(bundle, contact_robot_configuration)
        sampled_contacts = stack_object_contacts(grouped_contacts, tuple(bundle.objects))
    flashchord_contacts = None
    if extensions.contact_flashchord_active:
        from leanretarget.scene.contacts.flashchord_reference import (
            prepare_training_flashchord_contacts,
        )

        flashchord_contacts = prepare_training_flashchord_contacts(
            bundle,
            tuple(str(item["hand_side"]) for item in observation_contract["components"]),
            extensions.contact_flashchord,
        )
    resolved_window = bundle.source_window
    task = load_bound_task(bundle.loaded_artifact.source.postprocessed.demo)
    physical_parameters = nominal_scene_parameters(
        bundle, task.demo.scene, scene_physics, simulator=simulator,
        timestep_s=environment.sim_dt_s,
    )

    robot_asset = bundle.robot_asset
    action_scale_vector, action_contract = _action_scale_contract(
        bundle.mjcf_joint_order, observation_contract, action_scales
    )
    representation = bundle.scene_representation
    robot_q: dict[str, float | list[float]] = {}
    wrist_checks: dict[str, dict[str, object]] = {}
    for component_name, component_reference in bundle.robot_components.items():
        first = np.asarray(component_reference.q[0], dtype=np.float64)
        q_columns, _ = joint_columns(component_reference.joint_units)
        for name, unit, column in zip(
            component_reference.joint_names, component_reference.joint_units, q_columns,
            strict=True,
        ):
            robot_q[name] = first[column].tolist() if unit == POSE_UNIT else float(
                first[column.start]
            )
        frame = _arm_hand_wrist_frames(observation_contract)[component_name]
        poses, _, _ = model_wrist_poses(
            representation.model_path,
            component_reference.joint_names,
            component_reference.q[:1],
            frame,
        )
        wrist_checks[component_name] = {
            **frame,
            "target_pose_xyz_wxyz": poses[0].tolist(),
            "expected_position_residual_m": 0.0,
            "expected_orientation_residual_rad": 0.0,
        }
    from leanretarget.physics_retarget.tracking.terms.observation import layout_from_contract

    observation_contract = dict(observation_contract)
    observation_contract["object_joint_count"] = sum(
        len(entry.target.joint_names) for entry in bundle.objects.values()
    )
    observation_contract["object_count"] = len(bundle.objects)
    observation_contract["layout"] = layout_from_contract(
        observation_contract,
        recovery_observation=observation_contract["lifecycle"]["recovery_observation"],
    )
    initial_objects = {
        instance_id: {
            "root_pose": entry.target.root_pose[0].tolist(),
            "joint_names": list(entry.target.joint_names), "q": entry.target.q[0].tolist(),
        }
        for instance_id, entry in bundle.objects.items()
    }
    minimum_z = min(
        _minimum_collision_world_z(
            entry.asset, entry.collision_resource, entry.target.root_pose[0], entry.target.q[0],
        ) for entry in bundle.objects.values()
    )
    table_geometry = resolve_table(
        table_from_mapping(reference.provenance.configuration.get("table")),
        table.table_height_m,
    )
    table_surface_z = table_height(table_geometry)

    parent = None if job_parent is None else Path(job_parent).expanduser().resolve()
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    job = TrackingSceneJob(
        Path(tempfile.mkdtemp(prefix="leanretarget-tracking-rl-native-job-", dir=parent))
    )
    try:
        job.scene_dir.mkdir()
        scene_inventory = _write_scene_xml(
            scene_xml=job.scene_xml,
            robot_xml=representation.model_path,
            robot_q=robot_q,
            objects=bundle.objects,
            physical_parameters=physical_parameters,
            table_options=table,
            table_geometry=table_geometry,
            expected_robot_joint_order=bundle.mjcf_joint_order,
            hand_joint_names=observation_contract["joint_groups"]["hand"],
            scene_visuals=scene_visuals,
            arm_contract=observation_contract,
            fingertip_contact_bodies=(
                representation.semantics.get("fingertip_contact_bodies", {})
                if fingertip_contact_bodies is None else fingertip_contact_bodies
            ),
            robot_asset_root=robot_asset_root(robot_asset, representation),
            parked_q=parked_q,
        )
        for instance_id, bindings in scene_inventory["objects"].items():
            bindings["instance_id"] = instance_id
        scene_inventory["wrist_tracking_local_pose"] = {
            component["hand_side"]: dict(component["wrist_frame"]["tracking_pose"])
            for component in observation_contract["components"]
        }
        scene_inventory["contact_sensor_bindings"] = []
        if sampled_contacts is not None:
            tree = ET.parse(job.scene_xml)
            bindings = append_contact_sensors(
                tree.getroot(),
                mapping=grouped_contacts.mapping_snapshot,
                part_bodies={
                    (f"{instance_id}/{part}" if multiple else part): body
                    for instance_id, entry in scene_inventory["objects"].items()
                    for part, body in entry["part_bodies"].items()
                },
                part_names=sampled_contacts.part_names,
                hand_sides=sampled_contacts.hand_sides,
                group_names=sampled_contacts.group_names,
            )
            tree.write(job.scene_xml)
            scene_inventory["contact_sensor_bindings"] = [
                {
                    "name": item.name,
                    "hand": item.hand,
                    "part": item.part,
                    "group": item.group,
                }
                for item in bindings
            ]
        if flashchord_contacts is not None:
            from leanretarget.physics_retarget.tracking.terms.flashchord_contact import (
                append_flashchord_contact_sensors,
            )

            part_bodies = {
                (f"{instance_id}/{part}" if multiple else part): body
                for instance_id, entry in scene_inventory["objects"].items()
                for part, body in entry["part_bodies"].items()
            }
            tree = ET.parse(job.scene_xml)
            scene_inventory["flashchord_contact_sensor_bindings"] = (
                append_flashchord_contact_sensors(
                    tree.getroot(),
                    hand_sides=flashchord_contacts.hand_sides,
                    part_names=flashchord_contacts.part_names,
                    part_bodies=part_bodies,
                )
            )
            scene_inventory["flashchord_part_bodies"] = part_bodies
            tree.write(job.scene_xml)
        scene_inventory["object_support_sensor_names"] = None
        if object_support_sensors_required(observation_contract):
            tree = ET.parse(job.scene_xml)
            scene_inventory["object_support_sensor_names"] = append_object_support_sensors(
                tree.getroot(),
                [bindings["root_body"] for bindings in scene_inventory["objects"].values()],
            )
            tree.write(job.scene_xml)
        reference_manifest = read_json(loaded.path / "manifest.json")
        postprocessed_manifest = read_json(loaded.source_path / "manifest.json")
        human_manifest = read_json(loaded.source.source_path / "manifest.json")
        scene_files = {
            path.relative_to(job.scene_dir).as_posix(): {"sha256": file_sha256(path)}
            for path in sorted(job.scene_dir.rglob("*"))
            if path.is_file() and path != job.manifest_path
        }
        manifest: dict[str, object] = {
            "schema_version": "leanretarget.rl_tracking_scene.v1",
            "mode": "Explore",
            "scene_identity": "rl_tracking_lineage_scene_v1",
            "materializer": scene_inventory["materializer"],
            "objects": scene_inventory["objects"],
            **({"object_bindings": scene_inventory["object_bindings"]} if not multiple else {}),
            "inputs": {
                "robot_kinematic_reference": {
                    "path": str(loaded.path),
                    "artifact_fingerprint": reference_manifest["artifact_fingerprint"],
                },
                "postprocessed_human_demo": {
                    "path": str(loaded.source_path),
                    "artifact_fingerprint": postprocessed_manifest["artifact_fingerprint"],
                },
                "canonical_human_demo": {
                    "path": str(loaded.source.source_path),
                    "artifact_fingerprint": human_manifest["artifact_fingerprint"],
                },
                "objects": {
                    instance_id: {
                        "content_fingerprint": object_asset_fingerprint(entry.asset),
                        "collision_resource_fingerprint": (
                            entry.collision_resource.resource_fingerprint
                        ),
                        "piece_count": len(entry.collision_resource.pieces),
                    }
                    for instance_id, entry in bundle.objects.items()
                },
                "robot_asset": {
                    "robot_id": reference.robot_id,
                    "aggregate_fingerprint": robot_asset.asset_fingerprint,
                    "reference_aggregate_fingerprint": (reference.robot_asset_fingerprint),
                    "reference_representation_id": reference.robot_representation_id,
                    "reference_representation_fingerprint": (
                        reference.robot_representation_fingerprint
                    ),
                    "scene_representation_id": representation.representation_id,
                    "scene_representation_fingerprint": (representation.representation_fingerprint),
                    "scene_dependency_closure_fingerprint": (
                        representation.dependency_closure_fingerprint
                    ),
                },
            },
            "representation_transition": {
                "source_representation_id": bundle.source_representation_id,
                "scene_representation_id": representation.representation_id,
                "basis": "named_reference_joint_and_historical_frame_bridge",
                "source_semantics": ("reference.provenance.configuration.robot_configuration"),
                "joint_bridge": "reference_joint_names_to_current_scene_coordinates",
                "frame_bridge": "historical_source_overrides_to_current_scene_bodies",
                "compiled_check": "selected_frame_wrist_fk",
                "selected_frame_checks": wrist_checks,
                "status": "pending_unilab_smoke",
                "non_claims": [
                    "dynamic_equivalence",
                    "collision_mesh_equivalence",
                    "actuator_equivalence",
                ],
            },
            "reference_bundle": bundle.to_summary(),
            "source_window": resolved_window.to_mapping(),
            "initial_state": {
                "reference_frame_index": resolved_window.start_index,
                "timestamp_s": float(bundle.task_timestamps[0]),
                "robot_joint_q": robot_q,
                "objects": initial_objects,
                "initial_velocity": "reference" if bundle.demo_initial_velocity else "zero",
                "mjcf_keyframe": INITIAL_KEYFRAME_NAME,
                "unilab_reset_contract": ("explicit_set_state_from_reference_initial_keyframe"),
            },
            "physical_profile": {
                "profile_id": TRACKING_PHYSICAL_PROFILE,
                "fingerprint": tracking_physical_profile_fingerprint(physical_parameters),
                "parameters": physical_parameters,
            },
            "table": {
                **table_geometry.to_mapping(),
                "enabled": table.enabled,
                "height_source": (
                    "kinematic_reference"
                    if table.table_height_m is None
                    else "explicit_configuration"
                ),
                "measured_collision_minimum_world_z_m": minimum_z,
                "object_collision": table.object_collision,
                "robot_collision": table.robot_collision,
            },
            "environment": {
                "sim_dt_s": environment.sim_dt_s,
                "control_decimation": environment.control_decimation,
                "episode_seconds": environment.episode_seconds,
            },
            "contact_sensor": {"extra_forward": contact_sensor_extra_forward},
            "control": {
                **action_contract,
                "joint_scale_vector": action_scale_vector.tolist(),
            },
            "collision": scene_inventory["collision"],
            "scene": {
                "model_file": "scene.xml",
                "named_bodies": list(scene_inventory["frame_body_names"]),
                "robot_joint_order": list(scene_inventory["robot_joint_order"]),
                "object_collision_geoms": list(scene_inventory["object_collision_geom_names"]),
                "self_contained": True,
                "view": scene_inventory["view"],
            },
            "files": scene_files,
            "runtime": None,
            "smoke": None,
        }
        write_json(job.manifest_path, manifest)
        _write_task_program(
            job=job,
            bundle=bundle,
            scene_inventory=scene_inventory,
            environment_options=environment,
            max_episode_steps=max_episode_steps,
            contact_sensor_extra_forward=contact_sensor_extra_forward,
            action_scale_options=action_scales,
            observation_contract=observation_contract,
            sampled_contacts=sampled_contacts,
            action_reference=action_reference,
            flashchord_contacts=flashchord_contacts,
            whole_robot=whole_robot,
        )
        write_json(
            job.request_path,
            {
                "schema_version": "leanretarget.rl_tracking_scene_worker_request.v1",
                "scene_xml": str(job.scene_xml),
                "manifest": str(job.manifest_path),
                "initial_keyframe": INITIAL_KEYFRAME_NAME,
                # Every actuator, parked hands included, in MJCF order.
                "expected_actuator_joint_names": _actuated_joints(whole_robot),
                "objects": scene_inventory["objects"],
                "expected_frame_body_names": list(scene_inventory["frame_body_names"]),
                "expected_robot_joint_q": {**robot_q, **parked_q},
                "initial_objects": initial_objects,
                "expected_wrist_checks": wrist_checks,
                "expected_physical_parameters": physical_parameters,
                "expected_table_surface_z_m": table_surface_z,
                "expected_object_collision_geoms": list(
                    scene_inventory["object_collision_geom_names"]
                ),
                "expected_collision_masks": scene_inventory["collision"],
            },
        )
        return job
    except BaseException:
        job.cleanup()
        raise


def _write_task_program(
    *,
    job: TrackingSceneJob,
    bundle: TrackingReferenceBundle,
    scene_inventory: Mapping[str, object],
    environment_options: EnvironmentOptions,
    max_episode_steps: int,
    contact_sensor_extra_forward: bool = False,
    action_scale_options: ActionScaleOptions,
    observation_contract: Mapping[str, object],
    sampled_contacts=None,
    action_reference=None,
    flashchord_contacts=None,
    whole_robot=None,
) -> None:
    """Write finite reference arrays and their narrow job-local descriptor.

    Args:
        job: Materialized scene job that owns the task program files.
        bundle: Verified reference data sampled on the shared task clock.
        scene_inventory: Recipe-owned scene names used by the task bindings.
        environment_options: Simulator timing and episode choices.
        max_episode_steps: Resolved control-step limit for the complete reference.

    Returns:
        None.
    """
    import numpy as np

    sides = tuple(
        str(component["hand_side"]) for component in observation_contract["components"]
    )
    multiple = len(bundle.objects) > 1
    component_columns = {}
    for component in bundle.robot_components.values():
        q_columns, v_columns = joint_columns(component.joint_units)
        for joint_name, q_column, v_column in zip(
            component.joint_names, q_columns, v_columns, strict=True
        ):
            component_columns[joint_name] = (component, q_column, v_column)
    missing_joints = set(bundle.mjcf_joint_order) - set(component_columns)
    if missing_joints:
        raise ValueError(
            "TRACKING task program cannot resolve reference columns for MJCF joints: "
            f"{sorted(missing_joints)}"
        )
    # q layout and tangent layout of the MJCF joints (seven / six columns per pose joint).
    robot_q = np.concatenate([
        component_columns[name][0].q[:, component_columns[name][1]]
        for name in bundle.mjcf_joint_order
    ], axis=1)
    robot_dq = np.concatenate([
        component_columns[name][0].dq[:, component_columns[name][2]]
        for name in bundle.mjcf_joint_order
    ], axis=1)
    arrays: dict[str, np.ndarray] = {
        "timestamps": np.asarray(bundle.task_timestamps, dtype=np.float64),
        "robot_q": np.asarray(robot_q, dtype=np.float64),
        "robot_dq": np.asarray(robot_dq, dtype=np.float64),
        **{
            f"object_{field}": (
                np.stack(
                    [getattr(entry.target, field) for entry in bundle.objects.values()], axis=1
                )
                if multiple
                else np.asarray(getattr(next(iter(bundle.objects.values())).target, field))
            )
            for field in ("root_pose", "root_twist")
        },
        **{
            f"object_{field}": np.concatenate(
                [getattr(entry.target, field) for entry in bundle.objects.values()],
                axis=1,
            )
            for field in ("q", "dq")
        },
    }
    if action_reference is not None:
        arrays["source_timestamps"] = np.asarray(bundle.query_times, dtype=np.float64)
    contact_reference: dict[str, object] | None = None
    if sampled_contacts is not None:
        arrays["contact"] = sampled_contacts.is_contact
        arrays["contact_valid"] = sampled_contacts.valid
        arrays["contact_point_local"] = sampled_contacts.point_local
        contact_reference = {
            "contact_key": "contact",
            "valid_key": "contact_valid",
            "point_local_key": "contact_point_local",
            "hand_sides": list(sampled_contacts.hand_sides),
            "part_names": list(sampled_contacts.part_names),
            "group_names": list(sampled_contacts.group_names),
        }
    flashchord_record = None
    if flashchord_contacts is not None:
        from leanretarget.physics_retarget.tracking.terms.flashchord_contact import (
            store_flashchord_reference,
        )

        flashchord_record = store_flashchord_reference(
            flashchord_contacts, scene_inventory["flashchord_part_bodies"], arrays
        )
    component_by_side = {
        bundle.source_components[name].hand_side: name for name in bundle.source_components
    }
    wrist_target_columns: list[np.ndarray] = []
    wrist_body_names: list[str] = []
    for side in sides:
        component_name = component_by_side[side]
        wrist_target_columns.append(
            model_wrist_poses(
                bundle.scene_representation.model_path,
                bundle.mjcf_joint_order,
                robot_q,
                _arm_hand_wrist_frames(observation_contract)[component_name],
            )[0]
        )
        wrist_body_names.append(str(scene_inventory["wrist_tracking_bodies"][side]))
    arrays["wrist_target_pose"] = np.concatenate(wrist_target_columns, axis=1)
    if action_reference is not None:
        from leanretarget.physics_retarget.tracking.action_reference import action_base_arrays

        arrays.update(
            action_base_arrays(
                action_reference,
                bundle,
                job.scene_xml,
                environment_options,
                _arm_hand_wrist_frames(observation_contract),
                tuple(component_by_side[side] for side in sides),
                whole_robot=whole_robot,
            )
        )
    wrist_local_pose = scene_inventory["wrist_tracking_local_pose"]
    tracking_parts: dict[str, dict[str, object]] = {}
    for instance_id, entry in bundle.objects.items():
        for part_name, tracking in entry.target.tracking_parts.items():
            key = f"{instance_id}/{part_name}" if multiple else part_name
            local_key = f"tracking_{key}_local_positions"
            world_key = f"tracking_{key}_world_positions"
            quaternion_key = f"tracking_{key}_world_quaternions"
            arrays[local_key] = np.asarray(tracking.local_positions, dtype=np.float64)
            arrays[world_key] = np.asarray(tracking.world_positions, dtype=np.float64)
            arrays[quaternion_key] = np.asarray(tracking.world_quaternions, dtype=np.float64)
            tracking_parts[key] = {
                "object_instance_id": instance_id,
                "body_name": scene_inventory["objects"][instance_id]["part_bodies"][part_name],
                "point_names": list(tracking.point_names),
                "local_positions_key": local_key,
                "world_positions_key": world_key,
                "world_quaternions_key": quaternion_key,
            }
    if tuple(scene_inventory["robot_joint_order"]) != bundle.mjcf_joint_order:
        raise ValueError("scene and reference robot joint orders differ")
    np.savez_compressed(job.task_arrays_path, **arrays)
    expected_decimation = 1.0 / (bundle.task_fps * environment_options.sim_dt_s)
    if not math.isclose(
        expected_decimation,
        environment_options.control_decimation,
        rel_tol=0.0,
        abs_tol=1.0e-9,
    ):
        raise ValueError(
            "environment timing must produce the configured integral control decimation"
        )
    action_scale_vector, action_contract = _action_scale_contract(
        bundle.mjcf_joint_order, observation_contract, action_scale_options
    )
    task_spec = {
        "schema_version": TASK_SPEC_SCHEMA,
        "scene": {
            "scene_xml": "scene/scene.xml",
            "scene_manifest": "scene/scene_manifest.json",
            "initial_keyframe": INITIAL_KEYFRAME_NAME,
        },
        "clock": {
            "sim_dt": environment_options.sim_dt_s,
            "task_fps": float(bundle.task_fps),
            "frame_count": bundle.frame_count,
            "max_episode_steps": max_episode_steps,
            "timestamps_key": "timestamps",
            **({"start_moving": True} if bundle.demo_initial_velocity else {}),
            **(
                {"source_timestamps_key": "source_timestamps"}
                if "source_timestamps" in arrays
                else {}
            ),
        },
        "environment": {
            "control_decimation": environment_options.control_decimation,
            "episode_seconds": environment_options.episode_seconds,
        },
        "contact_sensor": {"extra_forward": contact_sensor_extra_forward},
        # Reward and termination are method-private recipe fields carried
        # alongside the observation contract during materialization.  Keep
        # the persisted task observation schema stage-three-only; the task
        # spec owns those two sections explicitly below.
        "observation": {
            key: value
            for key, value in observation_contract.items()
            if key
            not in {
                "reward",
                "termination",
                "lifecycle",
                "domain_randomization",
            }
        },
        "lifecycle": dict(observation_contract["lifecycle"]),
        "domain_randomization": dict(observation_contract["domain_randomization"]),
        "control": {
            **action_contract,
            "joint_scale_vector": action_scale_vector.tolist(),
        },
        "termination": dict(observation_contract["termination"]),
        "reward": dict(observation_contract["reward"]),
        "robot": {
            **(
                {"root_body": scene_inventory["robot_root_body"],
                 "fixed_root_pose": scene_inventory["fixed_root_pose"]}
                if "fixed_root_pose" in scene_inventory else {}
            ),
            "joint_names": list(bundle.mjcf_joint_order),
            "q_key": "robot_q",
            "dq_key": "robot_dq",
            "wrist_body_names": wrist_body_names,
            "table_sensor_names": [list(names) for names in scene_inventory["table_sensor_names"]],
            "contact_sensor_bindings": list(scene_inventory.get("contact_sensor_bindings", [])),
            **(
                {"flashchord_contact_sensor_bindings": list(
                    scene_inventory["flashchord_contact_sensor_bindings"]
                )}
                if flashchord_record is not None else {}
            ),
            "wrist_local_pose": wrist_local_pose,
            **(
                {"pose_servos": dict(bundle.scene_representation.semantics["pose_servos"])}
                if bundle.scene_representation.semantics.get("pose_servos") else {}
            ),
            **({"parked": _parked_record(whole_robot)}
               if whole_robot is not None and whole_robot.parked_components else {}),
        },
        "target_object": {
            "roots": [
                {"instance_id": instance_id, "root_body": bindings["root_body"],
                 "root_joint": bindings["root_joint"]}
                for instance_id, bindings in scene_inventory["objects"].items()
            ],
            "joint_names": [
                name for bindings in scene_inventory["objects"].values()
                for name in bindings["joints"].values()
            ],
            "root_pose_key": "object_root_pose",
            "root_twist_key": "object_root_twist",
            "q_key": "object_q",
            "dq_key": "object_dq",
            "wrist_target_pose_key": "wrist_target_pose",
            "tracking_parts": tracking_parts,
            **(
                {"symmetry_axis": list(bundle.ignored_rotation_axis)}
                if bundle.ignored_rotation_axis else {}
            ),
            **({"contact_reference": contact_reference} if contact_reference else {}),
            **({"flashchord_contact": flashchord_record} if flashchord_record else {}),
            **(
                {"support_sensor_names": scene_inventory["object_support_sensor_names"]}
                if scene_inventory.get("object_support_sensor_names") is not None else {}
            ),
        },
        "arrays_file": "task_arrays.npz",
    }
    if action_reference is not None:
        task_spec["action_reference"] = {
            "controls_key": "action_base_q",
            "wrist_pose_key": "action_base_wrist_pose",
        }
    write_json(job.task_spec_path, task_spec)


def _actuated_joints(bundle):
    """The robot joints with a position actuator (not a pose joint), in MJCF order."""
    units = {
        joint: unit for component in bundle.robot_components.values()
        for joint, unit in zip(component.joint_names, component.joint_units, strict=True)
    }
    return [name for name in bundle.mjcf_joint_order if units[name] != POSE_UNIT]


def _parked_record(whole_robot):
    """The joints of the hands the task does not use and their constant q-layout positions."""
    import numpy as np

    parked_q = whole_robot.parked_q()
    names = whole_robot.parked_joint_names()
    units = {
        joint: unit for name in whole_robot.parked_components
        for joint, unit in zip(
            whole_robot.robot_components[name].joint_names,
            whole_robot.robot_components[name].joint_units, strict=True,
        )
    }
    return {
        "joint_names": list(names),
        "joint_units": [units[name] for name in names],
        "q": np.concatenate([np.atleast_1d(parked_q[name]) for name in names]).tolist(),
    }


def _action_scale_contract(joint_order, observation_contract, options):
    """Residual scales of the robot joints, with their units and arm group."""
    units = dict(zip(
        observation_contract["robot_joint_order"], observation_contract["robot_joint_units"],
        strict=True,
    ))
    return build_action_scale_contract(
        joint_order, [units[name] for name in joint_order],
        observation_contract["joint_groups"]["wrist"], options,
    )


def _add_fingertip_table_sensors(
    root, sides, arm_components, table_options, *, contact_bodies=None,
):
    """Author one netforce sensor per fingertip and table geom; return per-fingertip groups.

    Body-to-body pairs are avoided because UniSim MJWarp only accepts them in its
    own ``found force pos`` layout; geom-level netforce keeps MuJoCo semantics.
    """
    contact_bodies = contact_bodies or {}
    worldbody = root.find("worldbody")
    arm_contract = bool(arm_components)
    groups = []
    if table_options.enabled and table_options.robot_collision:
        table_body = worldbody.find("./body[@name='table']")
        table_geoms = (
            ["table_surface"] if table_body is None else [
                geom.get("name") for geom in table_body.findall("geom")
                if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0"
            ]
        )
        if not table_geoms or not all(table_geoms):
            raise ValueError("table collision geoms must be named for fingertip sensors")
        sensor = root.find("sensor")
        if sensor is None:
            sensor = ET.SubElement(root, "sensor")
        tip_groups = (
            [
                (str(component["hand_side"]), list(component["fingertip_bodies"]))
                for component in arm_components
            ]
            if arm_contract
            else [
                (side, [f"{side}_finger{finger}_link4" for finger in range(1, 6)]) for side in sides
            ]
        )
        for side, tips in tip_groups:
            for finger, tracking_body in enumerate(tips, 1):
                body_name = contact_bodies.get(tracking_body, tracking_body)
                body = worldbody.find(f".//body[@name='{body_name}']")
                if body is None:
                    raise ValueError(f"missing fingertip body for table sensor: {body_name}")
                if tracking_body in contact_bodies:
                    # Sharpa uses MuJoCo's default mask of 1, omitted by MjSpec.to_xml().
                    collision_geoms = [
                        geom for geom in body.findall("geom")
                        if int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1"))
                    ]
                else:
                    collision_geoms = [
                        geom for geom in body.findall("geom")
                        if (
                            geom.get("contype") != "0"
                            if geom.get("contype") is not None
                            else geom.get("class") == "collision"
                        )
                    ]
                if not collision_geoms:
                    raise ValueError(f"missing fingertip collision geom: {body_name}")
                if tracking_body in contact_bodies:
                    # Sum contacts over the distal mesh and pad, keeping one force per finger.
                    selection = {"body1": body_name}
                else:
                    # Preserve the original Wuji single-geom sensor selection.
                    geom_name = collision_geoms[0].get("name")
                    if not geom_name:
                        geom_name = f"{body_name}_table_contact_geom"
                        collision_geoms[0].set("name", geom_name)
                    selection = {"geom1": geom_name}
                names = []
                for table_geom in table_geoms:
                    name = f"fingertip_{side}_{finger}_table" + (
                        "" if table_geom == "table_surface" else f"_{table_geom}"
                    )
                    ET.SubElement(
                        sensor,
                        "contact",
                        {
                            "name": name,
                            **selection,
                            "geom2": table_geom,
                            "data": "force",
                            "reduce": "netforce",
                        },
                    )
                    names.append(name)
                groups.append(names)
    return groups


def _write_scene_xml(*, fingertip_contact_bodies=None, **kwargs):
    """Add TRACKING fingertip and effort sensors around shared assembly."""
    from leanretarget.physics_retarget.tracking.terms.control_diagnostics import (
        append_effort_sensors,
    )

    table_sensor_names = []

    def add_sensors(root, sides, components, table):
        table_sensor_names.extend(_add_fingertip_table_sensors(
            root, sides, components, table, contact_bodies=fingertip_contact_bodies,
        ))
        append_effort_sensors(root)

    inventory = write_scene_xml(
        **kwargs,
        scene_modifier=add_sensors,
    )
    inventory["table_sensor_names"] = table_sensor_names
    return inventory


def _arm_hand_wrist_frames(observation_contract: Mapping[str, object]) -> dict[str, object]:
    """Index per-component RL wrist frames by robot component name."""
    return {
        str(component["component_name"]): component["wrist_frame"]
        for component in observation_contract["components"]
    }


def _minimum_collision_world_z(
    object_asset: object,
    collision_resource: object,
    root_pose: object,
    object_q: object,
) -> float:
    """Compute the selected frame's lowest collision surface point.

    Args:
        object_asset: Canonical articulated object asset.
        collision_resource: Bound part-local collision meshes or capsules.
        root_pose: Selected root xyz-wxyz pose.
        object_q: Selected articulated joint coordinate.

    Returns:
        Minimum world-frame Z coordinate across every collision piece.
    """
    import numpy as np

    root = np.asarray(root_pose, dtype=np.float64)
    q = np.asarray(object_q, dtype=np.float64)
    poses: dict[str, np.ndarray] = {object_asset.root_part: root}
    for index, joint in enumerate(object_asset.joints):
        if joint.parent not in poses:
            raise ValueError("object joints must be ordered parent before child")
        half_angle = float(q[index]) / 2.0
        motion = np.concatenate(
            (
                np.zeros(3, dtype=np.float64),
                np.asarray(
                    [math.cos(half_angle), *(math.sin(half_angle) * np.asarray(joint.axis))],
                    dtype=np.float64,
                ),
            )
        )
        local = compose_pose(
            compose_pose(np.asarray(joint.origin_pose), motion), np.asarray(joint.child_pose)
        )
        poses[joint.child] = compose_pose(poses[joint.parent], local)
    minima: list[float] = []
    for piece in collision_resource.pieces:
        pose = poses[piece.object_part]
        if isinstance(piece, CapsuleCollisionPiece):
            capsule_pose = compose_pose(pose, (*piece.pos_m, *piece.quat_wxyz))
            axis = _rotate_vectors(capsule_pose[3:], np.array([[0., 0., 1.]]))[0]
            minima.append(
                float(capsule_pose[2] - abs(axis[2]) * piece.half_length_m - piece.radius_m)
            )
        else:
            vertices = np.asarray(piece.mesh.vertices, dtype=np.float64)
            world = pose[:3] + _rotate_vectors(pose[3:], vertices)
            minima.append(float(np.min(world[:, 2])))
    if not minima or not all(math.isfinite(value) for value in minima):
        raise ValueError("collision resource did not produce a finite support height")
    return min(minima)


def compose_pose(parent: object, child: object) -> object:
    """Compose two xyz-wxyz poses.

    Args:
        parent: Parent xyz-wxyz pose.
        child: Child-local xyz-wxyz pose.

    Returns:
        Child pose expressed in the parent's frame.
    """
    import numpy as np

    first = np.asarray(parent, dtype=np.float64)
    second = np.asarray(child, dtype=np.float64)
    translation = first[:3] + _rotate_vectors(first[3:], second[None, :3])[0]
    quaternion = _quaternion_multiply(first[3:], second[3:])
    return np.concatenate((translation, quaternion))


def _rotate_vectors(quaternion: object, vectors: object) -> object:
    """Rotate row vectors by one wxyz unit quaternion.

    Args:
        quaternion: Wxyz quaternion.
        vectors: Array with trailing XYZ dimension.

    Returns:
        Rotated vectors with the same shape.
    """
    import numpy as np

    quat = np.asarray(quaternion, dtype=np.float64)
    values = np.asarray(vectors, dtype=np.float64)
    scalar = quat[0]
    axis = quat[1:]
    return (
        values * (scalar * scalar - np.dot(axis, axis))
        + 2.0 * np.sum(values * axis, axis=-1, keepdims=True) * axis
        + 2.0 * scalar * np.cross(axis, values)
    )


def _quaternion_multiply(first: object, second: object) -> object:
    """Multiply two wxyz quaternions.

    Args:
        first: Parent wxyz quaternion.
        second: Child-local wxyz quaternion.

    Returns:
        Composed wxyz quaternion.
    """
    import numpy as np

    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    return np.asarray(
        [
            left[0] * right[0] - np.dot(left[1:], right[1:]),
            left[0] * right[1] + right[0] * left[1] + left[2] * right[3] - left[3] * right[2],
            left[0] * right[2] + right[0] * left[2] + left[3] * right[1] - left[1] * right[3],
            left[0] * right[3] + right[0] * left[3] + left[1] * right[2] - left[2] * right[1],
        ],
        dtype=np.float64,
    )
