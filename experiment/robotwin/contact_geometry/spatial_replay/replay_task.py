"""Replay a saved RoboTwin lift_pot demo and record contacts and finger geometry."""
import argparse
import hashlib
import importlib
import shutil
import json
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

def pose_matrix(body):
    return body.get_pose().to_transformation_matrix().tolist()


def finger_collider(link, hand):
    shapes = link.collision_shapes
    if len(shapes) != 1 or type(shapes[0]).__name__ != "PhysxCollisionShapeConvexMesh":
        raise ValueError(f"Expected one convex collision mesh on {link.get_name()}")
    shape = shapes[0]
    return {
        "hand": hand,
        "shape_to_finger": shape.local_pose.to_transformation_matrix().tolist(),
        "scale": shape.scale.tolist(),
        "vertices_shape": shape.vertices.tolist(),
        "triangles": shape.triangles.tolist(),
    }


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def replay(robotwin, input_dir, output, episode, renderer_device, physics_only, task_name, task_config, embodiment, target_paths):
    if not physics_only:
        raise ValueError("This exporter uses the original RGB and requires headless replay")
    # RoboTwin resolves its assets relative to the working directory at import time.
    os.chdir(robotwin)
    sys.path.insert(0, str(robotwin))
    if physics_only:
        from cpu_archived_replay import disable_gpu_before_task_import, install
        disable_gpu_before_task_import()
    task_class = getattr(importlib.import_module(f"envs.{task_name}"), task_name)
    if physics_only:
        install()
    import sapien.core as sapien
    SapienRenderer = sapien.SapienRenderer

    raw_path = input_dir / "data" / f"episode{episode}.hdf5"
    raw_digest = hashlib.sha256()
    with raw_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            raw_digest.update(chunk)
    with h5py.File(raw_path) as original:
        raw_qpos = original["joint_action/vector"][:]
        raw_ee = np.stack([original[f"endpose/{hand}_endpose"][:] for hand in ("left", "right")], axis=1)

        top = original["observation/head_camera"]
        reference_cameras = {key: top[key][:] for key in ("intrinsic_cv", "extrinsic_cv")}

    original_info = json.loads((input_dir / "scene_info.json").read_text())[f"episode_{episode}"]
    config = read_yaml(robotwin / "task_config" / f"{task_config}.yml")
    robot_dir = robotwin / "assets" / "embodiments" / embodiment
    robot_cfg = read_yaml(robot_dir / "config.yml")
    seeds = [int(line) for line in (input_dir / "seed.txt").read_text().split()]
    with (input_dir / "_traj_data" / f"episode{episode}.pkl").open("rb") as stream:
        trajectory = pickle.load(stream)
    if renderer_device is not None:
        # Apply to this process only. An explicit PCI selector binds Vulkan.
        def renderer(*args, **kwargs):
            kwargs.setdefault("device", sapien.Device(renderer_device))
            return SapienRenderer(*args, **kwargs)
        sapien.SapienRenderer = renderer

    # OIDN fails to initialize on this Vulkan device; configure the renderer before scene setup.
    set_denoiser = sapien.render.set_ray_tracing_denoiser
    set_samples = sapien.render.set_ray_tracing_samples_per_pixel
    sapien.render.set_ray_tracing_denoiser = lambda name: set_denoiser("none")
    sapien.render.set_ray_tracing_samples_per_pixel = lambda count: set_samples(64)

    config.update(
        task_name=task_name, task_config=task_config, embodiment_name=embodiment,
        dual_arm_embodied=True, left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
        left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
        save_path=str(output), render_freq=0, need_plan=False, save_data=True,
    )

    if embodiment == "piper":
        # Piper archives have separate robot bases. Original first-frame wrist
        # transforms agree across samples and give a 0.60 m base separation.
        arm_distance = raw_ee[0, 1, 0] - raw_ee[0, 0, 0]
        if not np.isclose(arm_distance, 0.6, rtol=0, atol=1e-5):
            raise ValueError(f"Unexpected archived Piper base separation {arm_distance}")
        config.update(dual_arm_embodied=False, embodiment_dis=0.6)

    class RecordedTask(task_class):

        def replay_object_variant(self, variants, name, slot):
            # Preserve the original random draw and use the actual recorded asset
            # ID, since glob() does not promise the original filesystem order.
            np.random.choice(variants)
            declaration = original_info["info"][slot]
            expected_name, expected_id = declaration.rsplit("/base", 1)
            if expected_name != name or int(expected_id) not in variants:
                raise ValueError(f"Recorded {slot} asset {declaration} incompatible with {name} variants")
            return int(expected_id)

        def _take_picture(self):
            saved = self.FRAME_IDX
            if physics_only:
                if not self.save_data:
                    return
                self.qpos.append(self.robot.get_left_arm_jointState() + self.robot.get_right_arm_jointState())
                self.FRAME_IDX += 1
                self.ee.append([self.get_arm_pose(hand) for hand in ("left", "right")])
                if saved >= len(raw_qpos):
                    raise ValueError("Replay generated extra observation frames")
                cameras = {key: values[saved] for key, values in reference_cameras.items()}
            else:
                super()._take_picture()
                if self.FRAME_IDX == saved:
                    return
                cameras = self.cameras.get_config()["head_camera"]
            if self.FRAME_IDX > saved:
                self.frames.append({
                    "raw_frame_index": saved,
                    "physics_step": self.physics_step,
                    "links_to_world": {name: pose_matrix(link) for name, link in self.target_links.items()},
                    "finger_to_world": {
                        name: link.get_entity_pose().to_transformation_matrix().tolist()
                        for name, link in self.finger_links.items()
                    },
                    "intrinsic_cv": cameras["intrinsic_cv"].tolist(),
                    "extrinsic_cv": cameras["extrinsic_cv"].tolist(),
                })


        def record_physics_step(self):
            self.physics_step += 1
            if len(self.first_contact_recorded) == 2:
                return
            best = {}
            for contact in self.scene.get_contacts():
                ids = [body.entity.per_scene_id for body in contact.bodies]
                for finger_id, target_id in (ids, ids[::-1]):
                    if finger_id not in self.finger_by_id or target_id not in self.target_by_id:
                        continue
                    finger = self.finger_by_id[finger_id]
                    hand = self.finger_side[finger]
                    if hand in self.first_contact_recorded:
                        continue
                    target = self.target_by_id[target_id]
                    strongest = best.get(hand, {}).get("impulse_norm", 0)
                    for point in contact.points:
                        separation = float(point.separation)
                        if not separation <= 0.001:
                            continue
                        impulse = float(np.linalg.norm(point.impulse))
                        if not impulse >= 1e-4 or impulse <= strongest:
                            continue
                        best[hand] = {
                            "physics_step": self.physics_step,
                            "hand": hand, "finger": finger, "target_link": target,
                            "position_world": np.asarray(point.position).tolist(),
                            "impulse_norm": impulse, "separation": separation,
                            "link_to_world": pose_matrix(self.target_links[target]),
                        }
                        strongest = impulse
            # The labeler uses the earliest three-step streak per hand and the
            # strongest point at its onset, with a first-in-order tie break.
            for hand, streak in self.contact_streak.items():
                if hand in self.first_contact_recorded:
                    continue
                row = best.get(hand)
                if row is None:
                    streak.clear()
                    continue
                streak.append(row)
                if len(streak) == 3:
                    self.contacts.extend(streak)
                    self.first_contact_recorded.add(hand)

    output.mkdir(parents=True, exist_ok=False)
    env = RecordedTask()
    env.archived_scene_info = original_info
    env.ee = []
    env.contact_streak = {hand: [] for hand in ('left', 'right')}
    env.first_contact_recorded = set()
    env.physics_step, env.contacts, env.frames, env.qpos = 0, [], [], []
    env.setup_demo(now_ep_num=episode, seed=seeds[episode], **config)
    env.finger_side = {}
    env.finger_links = {}
    for side, joints in (("left", env.robot.left_gripper), ("right", env.robot.right_gripper)):
        for joint in joints:
            link = joint[0].child_link
            name = link.get_name()
            if embodiment == "piper":
                name = f"{side}/{name}"
            env.finger_side[name] = side
            env.finger_links[name] = link
    for side in ("left", "right"):
        if list(env.finger_side.values()).count(side) != 2:
            raise ValueError(f"Expected two finger links for the {side} gripper")
    colliders = {name: finger_collider(link, env.finger_side[name]) for name, link in env.finger_links.items()}
    env.finger_by_id = {link.entity.per_scene_id: name for name, link in env.finger_links.items()}
    env.target_links, env.target_by_id = {}, {}
    target_objects = []
    for attribute in target_paths:
        obj = env
        for part in attribute.split("."):
            obj = obj[int(part)] if part.isdecimal() else getattr(obj, part)
        if isinstance(obj, (tuple, list)):
            target_objects.extend((f"{attribute}/{i}", item) for i, item in enumerate(obj))
        else:
            target_objects.append((attribute, obj))
    for attribute, obj in target_objects:
        actor = obj.actor
        parts = actor.get_links() if hasattr(actor, "get_links") else [actor]
        for index, link in enumerate(parts):
            entity = link.entity if hasattr(link, "entity") else link
            key = f"{attribute}/{index}/{entity.name}"
            if entity.per_scene_id in env.target_by_id:
                raise ValueError(f"Duplicate target entity {key}")
            env.target_by_id[entity.per_scene_id] = key
            env.target_links[key] = link
    if not env.target_links:
        raise ValueError("No task target collision entities identified")
    env._replay_after_step = env.record_physics_step
    env.set_path_lst({**trajectory, "need_plan": False})
    env.play_once()
    success = bool(env.check_success())
    if physics_only:
        replay_qpos = np.asarray(env.qpos)
        replay_ee = np.asarray(env.ee)
        if replay_ee.shape != raw_ee.shape:
            raise ValueError("End-effector trajectory does not have the original frame count")
        ee_xyz_error = float(np.max(np.abs(replay_ee[..., :3] - raw_ee[..., :3])))
        ee_rot_error = float(np.max(np.minimum(
            np.max(np.abs(replay_ee[..., 3:] - raw_ee[..., 3:]), axis=-1),
            np.max(np.abs(replay_ee[..., 3:] + raw_ee[..., 3:]), axis=-1),
        )))
        scene_matches = all(env.info.get(key) == original_info.get(key)
                            for key in ("cluttered_table_info", "texture_info", "info"))
    else:
        env.merge_pkl_to_hdf5_video()
        with h5py.File(output / "data" / raw_path.name) as recorded:
            replay_qpos = recorded["joint_action/vector"][:]
    frame_steps = np.asarray([frame["physics_step"] for frame in env.frames])
    invalid_ties = np.count_nonzero(
        (np.diff(frame_steps) == 0) & (np.max(np.abs(np.diff(replay_qpos, axis=0)), axis=1) > 1e-6)
    )
    compare = None
    if raw_qpos.shape == replay_qpos.shape:
        delta = np.abs(raw_qpos - replay_qpos)
        compare = {"max": float(delta.max()), "mean": float(delta.mean())}
    for name, rows in (("contacts.jsonl", env.contacts), ("frames.jsonl", env.frames)):
        with (output / name).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    (output / "finger_colliders.json").write_text(
        json.dumps(colliders, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary = {
        "episode": episode, "seed": seeds[episode], "task_success": success,
        "task": task_name, "task_config": task_config, "embodiment": embodiment,
        "scene_matches": scene_matches, "ee_xyz_error": ee_xyz_error, "ee_rot_error": ee_rot_error,
        "target_attributes": target_paths,
        "scene_differences": {key: {"expected": original_info.get(key), "replay": env.info.get(key)}
                              for key in ("cluttered_table_info", "texture_info", "info")
                              if env.info.get(key) != original_info.get(key)},
        "physics_clock": "play_once_all_control_steps_v1",
        "contact_trace": "first_three_qualified_steps_max_impulse_v1",
        "raw_hdf5_sha256": raw_digest.hexdigest(),
        "equal_step_qpos_changes": int(invalid_ties),
        "image_source": "official_rgb" if physics_only else "replay_render",
        "physics_steps": env.physics_step, "physics_dt_seconds": float(config.get("timestep", 1 / 250)),
        "original_frames": len(raw_qpos), "replay_frames": len(replay_qpos),
        "absolute_qpos_delta": compare,
        "contact_points_by_hand": {side: sum(row["hand"] == side for row in env.contacts)
                                   for side in ("left", "right")},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    env.close_env(clear_cache=False)
    if (not success or invalid_ties or compare is None or not compare["max"] <= 1e-4
            or not scene_matches or not ee_xyz_error <= 0.001 or not ee_rot_error <= 0.002):
        raise SystemExit("Replay did not pass the success, qpos alignment and timestamp checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-config", choices=("demo_clean", "demo_randomized"), required=True)
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--renderer-device")
    parser.add_argument("--physics-only", action="store_true", help="record contact physics and use original RGB")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.physics_only and args.renderer_device:
        parser.error("--physics-only does not take a renderer device")
    if args.episode < 0:
        parser.error("--episode must be nonnegative")
    replay(args.robotwin_root.resolve(), args.input.resolve(), output,
           args.episode, args.renderer_device, args.physics_only, args.task, args.task_config,
           args.embodiment, args.targets)


if __name__ == "__main__":
    main()
