"""Replay a saved RoboTwin lift_pot demo and record contacts and finger geometry."""
import argparse
import hashlib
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


def replay(robotwin, input_dir, output, episode, renderer_device, physics_only=False):
    # RoboTwin resolves its assets relative to the working directory at import time.
    os.chdir(robotwin)
    sys.path.insert(0, str(robotwin))
    if physics_only:
        from cpu_archived_replay import disable_gpu_before_task_import, install
        disable_gpu_before_task_import()
    from envs.lift_pot import lift_pot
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
        top = original["observation/head_camera"]
        reference_cameras = {key: top[key][:] for key in ("intrinsic_cv", "extrinsic_cv")}

    config = read_yaml(robotwin / "task_config" / "demo_clean.yml")
    robot_dir = robotwin / "assets" / "embodiments" / "aloha-agilex"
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
        task_name="lift_pot", task_config="demo_clean", embodiment_name="aloha-agilex",
        dual_arm_embodied=True, left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
        left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
        save_path=str(output), render_freq=0, need_plan=False, save_data=True,
    )

    class RecordedLiftPot(lift_pot):
        def _take_picture(self):
            saved = self.FRAME_IDX
            if physics_only:
                if not self.save_data:
                    return
                self.qpos.append(self.robot.get_left_arm_jointState() + self.robot.get_right_arm_jointState())
                self.FRAME_IDX += 1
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
                    "pot_to_world": pose_matrix(self.pot),
                    "links_to_world": {name: pose_matrix(link) for name, link in self.pot_links.items()},
                    "finger_to_world": {
                        name: link.get_entity_pose().to_transformation_matrix().tolist()
                        for name, link in self.finger_links.items()
                    },
                    "intrinsic_cv": cameras["intrinsic_cv"].tolist(),
                    "extrinsic_cv": cameras["extrinsic_cv"].tolist(),
                })

        def record_physics_step(self):
            self.physics_step += 1
            for contact in self.scene.get_contacts():
                names = [body.entity.name for body in contact.bodies]
                for finger, target in (names, names[::-1]):
                    if finger not in self.finger_side or target not in self.pot_links:
                        continue
                    for point in contact.points:
                        self.contacts.append({
                            "physics_step": self.physics_step,
                            "hand": self.finger_side[finger],
                            "finger": finger,
                            "target_link": target,
                            "position_world": np.asarray(point.position).tolist(),
                            "impulse_norm": float(np.linalg.norm(point.impulse)),
                            "separation": float(point.separation),
                            "link_to_world": pose_matrix(self.pot_links[target]),
                        })

    output.mkdir(parents=True, exist_ok=False)
    env = RecordedLiftPot()
    env.physics_step, env.contacts, env.frames, env.qpos = 0, [], [], []
    env.setup_demo(now_ep_num=episode, seed=seeds[episode], **config)
    env.finger_side = {}
    env.finger_links = {}
    for side, joints in (("left", env.robot.left_gripper), ("right", env.robot.right_gripper)):
        for joint in joints:
            link = joint[0].child_link
            name = link.get_name()
            env.finger_side[name] = side
            env.finger_links[name] = link
    for side in ("left", "right"):
        if list(env.finger_side.values()).count(side) != 2:
            raise ValueError(f"Expected two finger links for the {side} gripper")
    colliders = {name: finger_collider(link, env.finger_side[name]) for name, link in env.finger_links.items()}
    env.pot_links = {link.entity.name: link for link in env.pot.actor.get_links()}
    env._replay_after_step = env.record_physics_step
    env.set_path_lst({**trajectory, "need_plan": False})
    env.play_once()
    success = bool(env.check_success())
    if physics_only:
        replay_qpos = np.asarray(env.qpos)
        np.save(output / "replay_qpos.npy", replay_qpos, allow_pickle=False)
        (output / "video").mkdir()
        video = f"episode{episode}.mp4"
        shutil.copyfile(input_dir / "video" / video, output / "video" / video)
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
        "physics_clock": "play_once_all_control_steps_v1",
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
    if not success or invalid_ties or compare is None or not compare["max"] <= 1e-4:
        raise SystemExit("Replay did not pass the success, qpos alignment and timestamp checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--renderer-device")
    parser.add_argument("--physics-only", action="store_true", help="record contact physics and use original RGB")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.physics_only and args.renderer_device:
        parser.error("--physics-only does not take a renderer device")
    if args.episode < 0:
        parser.error("--episode must be nonnegative")
    replay(args.robotwin_root.resolve(), args.input.resolve(), output,
           args.episode, args.renderer_device, args.physics_only)


if __name__ == "__main__":
    main()
