import sys
import os
import subprocess
import json
import time
import random

sys.path.append("./")
# [SIDA++] FIXED SEED WHITELIST (50 historically-stable seeds).
# Excluded 100026/100029/100031/100032 (expert-demo IK planning failures).
SIDA_FIXED_SEEDS = [100000,100001,100002,100003,100004,100005,100006,100007,100008,100009,100010,100011,100012,100013,100014,100015,100016,100017,100018,100019,100020,100021,100022,100023,100024,100025,100027,100028,100030,100033,100034,100035,100036,100037,100038,100039,100040,100041,100042,100043,100044,100045,100046,100047,100048,100049,100050,100052,100053,100054]
# [SIDA--]
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import numpy as np
from pathlib import Path
from collections import deque
import traceback

import yaml
from datetime import datetime
import importlib
import argparse
import pdb

from generate_episode_instructions import *

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(parent_directory, "../task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def _to_jsonable(value):
    """Convert numpy/scaler values into JSON-serializable Python objects."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return _to_jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


def _latency_ms(latency):
    """Extract a scalar latency from the websocket server timing payload."""
    if isinstance(latency, dict):
        if "infer_ms" in latency:
            return float(latency["infer_ms"])
        if "prev_total_ms" in latency:
            return float(latency["prev_total_ms"])
        for value in latency.values():
            if isinstance(value, (int, float, np.integer, np.floating)):
                return float(value)
        return 0.0
    try:
        return float(latency)
    except Exception:
        return 0.0


def _as_vector(value):
    """Best-effort conversion of a state/action to a float32 numpy vector."""
    try:
        arr = np.asarray(value, dtype=np.float32)
    except Exception:
        return np.asarray([], dtype=np.float32)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.reshape(-1)


def _stack_vectors(vectors):
    """Pad variable-length vectors into one float32 array, with NaN padding."""
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    max_len = max(v.shape[0] for v in vectors)
    out = np.full((len(vectors), max_len), np.nan, dtype=np.float32)
    for i, v in enumerate(vectors):
        out[i, : v.shape[0]] = v
    return out


def _extract_task_progress(task_env):
    """Collect best-effort progress signals from the environment.

    RoboTwin tasks do not expose a unified progress API. We therefore record
    generic scalar fields and object poses when available. Missing fields are
    simply omitted; this is diagnostic metadata, not part of success checking.
    """
    progress = {}
    for key in (
        "eval_success",
        "plan_success",
        "take_action_cnt",
        "step_lim",
        "episode_score",
        "suc",
        "test_num",
    ):
        if hasattr(task_env, key):
            try:
                progress[key] = _to_jsonable(getattr(task_env, key))
            except Exception:
                pass

    info = getattr(task_env, "info", None)
    if isinstance(info, dict):
        progress["task_info"] = _to_jsonable(info)

    poses = {}
    try:
        attributes = vars(task_env)
    except Exception:
        attributes = {}
    for name, obj in attributes.items():
        if name.startswith("_"):
            continue
        if not hasattr(obj, "get_pose"):
            continue
        try:
            poses[name] = _to_jsonable(np.asarray(obj.get_pose()))
        except Exception:
            continue
    if poses:
        progress["object_poses"] = poses
    return progress


def _write_trajectory(save_dir, ep_idx, now_seed, instruction, success,
                      episode_start_time, states, endposes, executed_actions,
                      action_chunks, latencies, timestamps, env_snapshots,
                      episode_info, task_env):
    traj_dir = save_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    stem = f"episode{ep_idx:03d}_seed{now_seed}"

    state_arr = _stack_vectors(states)
    action_arr = _stack_vectors(executed_actions)
    chunk_arr = _stack_vectors(action_chunks)
    np.savez_compressed(
        traj_dir / f"{stem}.npz",
        state=state_arr,
        action=action_arr,
        action_chunk=chunk_arr,
        latency=np.asarray(latencies, dtype=np.float32),
        timestamp=np.asarray(timestamps, dtype=np.float64),
    )

    try:
        final_progress = _extract_task_progress(task_env)
    except Exception:
        final_progress = {}

    video_path = None
    try:
        if getattr(task_env, "eval_video_path", None):
            result_tag = "success" if success else "failure"
            candidate = Path(task_env.eval_video_path) / f"episode{ep_idx:03d}_{result_tag}.mp4"
            legacy_candidate = Path(task_env.eval_video_path) / f"episode{ep_idx}_{result_tag}.mp4"
            video_path = str(candidate if candidate.exists() else legacy_candidate)
    except Exception:
        pass

    meta = {
        "episode_id": int(ep_idx),
        "seed": int(now_seed),
        "instruction": instruction,
        "success": bool(success),
        "video": video_path,
        "wall_time_sec": float(time.time() - episode_start_time),
        "num_state_records": int(len(states)),
        "endposes": _to_jsonable(endposes),
        "num_executed_actions": int(len(executed_actions)),
        "num_infer_calls": int(len(latencies)),
        "latency_mean": float(np.mean(latencies)) if latencies else None,
        "latency_max": float(np.max(latencies)) if latencies else None,
        "episode_info": _to_jsonable(episode_info),
        "initial_progress": _to_jsonable(env_snapshots[0]) if env_snapshots else {},
        "final_progress": _to_jsonable(final_progress),
        "progress_per_infer": _to_jsonable(env_snapshots),
        "files": {
            "npz": str(traj_dir / f"{stem}.npz"),
        },
    }
    with open(traj_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    summary = {
        "episode_id": meta["episode_id"],
        "seed": meta["seed"],
        "success": meta["success"],
        "num_executed_actions": meta["num_executed_actions"],
        "num_infer_calls": meta["num_infer_calls"],
        "latency_mean": meta["latency_mean"],
        "latency_max": meta["latency_max"],
        "instruction": meta["instruction"],
        "json": str(traj_dir / f"{stem}.json"),
        "npz": str(traj_dir / f"{stem}.npz"),
    }
    with open(traj_dir / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    # checkpoint_num = usr_args['checkpoint_num']
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    save_dir = None
    video_save_dir = None
    video_size = None
    video_fps = str(usr_args.get("video_fps", 10))
    # Sim steps are recorded at video_fps (10 Hz by default). Upsample the
    # encoded video to a smooth 30 fps for playback while preserving duration.
    video_output_fps = str(usr_args.get("video_output_fps", 30))
    save_trajectory = bool(usr_args.get("save_trajectory", False))
    episode_aligned = bool(usr_args.get("episode_aligned", False))
    print(f"Save trajectory: {save_trajectory}")
    print(f"Episode aligned: {episode_aligned}")

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    if usr_args.get("output_dir"):
        save_dir = Path(usr_args["output_dir"]) / task_name
    else:
        save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{current_time}")
    save_dir.mkdir(parents=True, exist_ok=True)

    # 命令行 --eval_video_log 优先于 YAML 配置
    if "eval_video_log" in usr_args:
        args["eval_video_log"] = usr_args["eval_video_log"]

    if args["eval_video_log"]:
        video_save_dir = save_dir
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        video_save_dir.mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = video_save_dir

    # output camera config
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    # [SIDA++] LOCKED-SEED MODE: disable the physics stability gate so every
    # fixed seed is always accepted. Without this, check_stable() runs 2500
    # SAPIEN physics steps whose GPU floating-point result is not bit-deterministic,
    # causing the same seed to be accepted in one run and retried in another.
    # Skipping the gate makes seed -> scene a pure function of the fixed seed.
    if episode_aligned:
        TASK_ENV.check_stable = lambda: (True, [])
        print("[SIDA] LOCKED-SEED: stability gate disabled; seeds are fixed 100000+i.")
    # [SIDA--]
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]

    st_seed = 100000 * (1 + seed)
    suc_nums = []
    test_num = int(usr_args.get("num_episodes", 50))
    topk = 1

    # model = get_model(usr_args)
    # from IPython import embed;embed()
    from script.deploy.websocket_client_policy import WebsocketClientPolicy
    model = WebsocketClientPolicy(port=usr_args['port'])

    st_seed, suc_num = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=test_num,
                                   video_size=video_size,
                                   video_fps=video_fps,
                                   video_output_fps=video_output_fps,
                                   instruction_type=instruction_type,
                                   usr_args=usr_args,
                                   save_trajectory=save_trajectory,
                                   eval_save_dir=save_dir,
                                   episode_aligned=episode_aligned)
    suc_nums.append(suc_num)

    topk_success_rate = sorted(suc_nums, reverse=True)[:topk]

    file_path = os.path.join(save_dir, f"_result.txt")
    with open(file_path, "w") as file:
        file.write(f"Timestamp: {current_time}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        # file.write(str(task_reward) + '\n')
        file.write("\n".join(map(str, np.array(suc_nums) / test_num)))

    print(f"Data has been saved to {file_path}")
    # return task_reward


def eval_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=50,
                video_size=None,
                video_fps="10",
                video_output_fps="30",
                instruction_type=None,
                usr_args = None,
                save_trajectory=False,
                eval_save_dir=None,
                episode_aligned=False):
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    expert_check = True
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    suc_test_seed_list = []

    policy_name = args["policy_name"]
    # eval_func = eval_function_decorator(policy_name, "eval")
    # reset_func = eval_function_decorator(policy_name, "reset_model")

    now_seed = st_seed
    task_total_reward = 0
    clear_cache_freq = args["clear_cache_freq"]

    args["eval_mode"] = True

    # [SIDA] Deterministic eval: seed comes from the fixed whitelist; the last
    # good episode_info is reused if an expert demo crashes (so no seed drift).
    _last_valid_episode_info = None
    # [SIDA--]

    # [SIDA++] hard ceiling: never run more than 50 episodes even if args ask for more
    test_num = min(int(test_num), 50)
    # [SIDA--]
    while succ_seed < test_num:
        # [SIDA] fixed seed per episode index; no drift from retries.
        if episode_aligned:
            now_seed = SIDA_FIXED_SEEDS[succ_seed] if succ_seed < len(SIDA_FIXED_SEEDS) else st_seed + succ_seed
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        episode_info = _last_valid_episode_info if _last_valid_episode_info is not None else {"info": {}}  # [SIDA++] reuse last good info
        if expert_check:
            if episode_aligned:
                np.random.seed(now_seed)
                random.seed(now_seed)
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.play_once()
                _last_valid_episode_info = episode_info  # [SIDA++] cache good info
                TASK_ENV.close_env()
            except UnStableError as e:
                TASK_ENV.close_env()
                if not episode_aligned:
                    now_seed += 1
                    args["render_freq"] = render_freq
                    continue
                print(f"[SIDA] unstable demo at seed {now_seed}; reusing last scene.")
            except Exception as e:
                TASK_ENV.close_env()
                if not episode_aligned:
                    now_seed += 1
                    args["render_freq"] = render_freq
                    print(f"error occurs ! {e}")
                    continue
                print(f"[SIDA] demo exception at seed {now_seed}: {e}; reusing last scene.")

        # [SIDA] aligned mode: accept the fixed seed unconditionally (no retry).
        accept = True if episode_aligned else ((not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()))
        if not accept:
            now_seed += 1
            args["render_freq"] = render_freq
            continue
        succ_seed += 1
        suc_test_seed_list.append(now_seed)

        args["render_freq"] = render_freq

        if episode_aligned:
            np.random.seed(now_seed)
            random.seed(now_seed)
        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(
            args["task_name"],
            episode_info_list,
            test_num,
            seed=now_seed if episode_aligned else None,
        )
        # [SIDA] Fall back to a known-good episode_info if descriptions are empty.
        if (not results) or (not results[0]) or (not results[0].get(instruction_type)):
            if _last_valid_episode_info is not None:
                results = generate_episode_descriptions(args["task_name"], [_last_valid_episode_info["info"]], test_num, seed=now_seed if episode_aligned else None)
        if (not results) or (not results[0]) or (not results[0].get(instruction_type)):
            # last resort: fixed generic instruction, never skip an episode (keeps seed/episode aligned)
            instruction = f"Open the laptop."
            print(f"[SIDA] no description at seed {now_seed}; using fallback instruction.")
        else:
            instruction = (np.random.RandomState(now_seed) if episode_aligned else np.random).choice(results[0][instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)  # set language instruction

        episode_start_time = time.time()
        traj_states = []
        traj_endposes = []
        traj_executed_actions = []
        traj_action_chunks = []
        traj_latencies = []
        traj_timestamps = []
        traj_env_snapshots = []
        if save_trajectory:
            traj_env_snapshots.append(_extract_task_progress(TASK_ENV))

        if TASK_ENV.eval_video_path is not None:
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    video_size,
                    "-framerate",
                    video_fps,
                    "-i",
                    "-",
                    # Upsample the 10 Hz sim frames to a smooth 30 fps video
                    # while keeping the original wall-clock duration.
                    "-vf",
                    f"fps={video_output_fps}",
                    "-pix_fmt",
                    "yuv420p",
                    "-vcodec",
                    "libx264",
                    "-crf",
                    "23",
                    f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4",
                ],
                stdin=subprocess.PIPE,
            )
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

        succ = False
        path_to_pi_model = None
        if usr_args is not None and "new_ckpt_path" in usr_args:
            path_to_pi_model = usr_args['new_ckpt_path']
        ret = model.infer(dict(reset = True, robo_name=usr_args['robo_name'], path_to_pi_model=path_to_pi_model))
        
        while TASK_ENV.take_action_cnt<TASK_ENV.step_lim and not succ:
            observation = TASK_ENV.get_obs()
            # from IPython import embed;embed()
            
            formatted_observation = {
                "observation.images.cam_high": observation["observation"]["head_camera"]["rgb"], # H,W,3
                "observation.images.cam_left_wrist": observation["observation"]["left_camera"]["rgb"],
                "observation.images.cam_right_wrist": observation["observation"]["right_camera"]["rgb"],
                
                "observation.state": observation["joint_action"]["vector"],
                "task": TASK_ENV.get_instruction(),
            }

            if save_trajectory:
                traj_states.append(_as_vector(observation["joint_action"]["vector"]))
                traj_endposes.append(_to_jsonable(observation.get("endpose")))
                traj_timestamps.append(time.time() - episode_start_time)

            # print(formatted_observation["observation.images.cam_high"].shape)
            # ========= debug image =========
            # import torch, torchvision
            # from PIL import Image
            # imgs_np = []
            # for k in ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']:
            #     arr = formatted_observation['image'][k].squeeze(0)  # (H,W,3), uint8
            #     print(arr.max(), arr.min())
            #     imgs_np.append(arr)

            # concat = np.concatenate(imgs_np, axis=1)
            # if TASK_ENV.take_action_cnt % 25 ==0:
            #     Image.fromarray(concat).save(f'combined_{TASK_ENV.take_action_cnt}.png')
            # ========= debug image =========

            # from IPython import embed;embed()
            ret = model.infer(formatted_observation) #(TASK_ENV, model, observation)
            action, latency = ret['action'], ret['server_timing']
            if len(action.shape) == 2:
                initial_obs = False
                for act in action:
                    if initial_obs: # ensure the video is correct, but slow down simulation
                        # observation = TASK_ENV.get_obs()
                        pass
                    else:
                        initial_obs = True
                    if save_trajectory:
                        traj_executed_actions.append(_as_vector(act))
                    TASK_ENV.take_action(act)
                    if TASK_ENV.eval_success:
                        succ = True
                        break
            else:
                if save_trajectory:
                    traj_executed_actions.append(_as_vector(action))
                TASK_ENV.take_action(action)
                if TASK_ENV.eval_success:
                    succ = True
            
            print(f"infer time {latency}")

            if save_trajectory:
                traj_latencies.append(_latency_ms(latency))
                traj_action_chunks.append(_as_vector(action))
                traj_env_snapshots.append(_extract_task_progress(TASK_ENV))


        # task_total_reward += TASK_ENV.episode_score
        if TASK_ENV.eval_video_path is not None:
            TASK_ENV._del_eval_video_ffmpeg()

        result_tag = "success" if succ else "failure"
        
        old_name = f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4"
        new_name = f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}_{result_tag}.mp4"

        if os.path.exists(old_name):
            os.rename(old_name, new_name)
            print(f"Video saved: {new_name}")

        if save_trajectory:
            if eval_save_dir is None:
                print("[trajectory] eval_save_dir is None; skip trajectory dump")
            else:
                _write_trajectory(
                    Path(eval_save_dir),
                    int(TASK_ENV.test_num),
                    int(now_seed),
                    instruction,
                    succ,
                    episode_start_time,
                    traj_states,
                    traj_endposes,
                    traj_executed_actions,
                    traj_action_chunks,
                    traj_latencies,
                    traj_timestamps,
                    traj_env_snapshots,
                    episode_info,
                    TASK_ENV,
                )


        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1

        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
        )
        # TASK_ENV._take_picture()
        if not episode_aligned:  # [SIDA++] aligned seeds are derived, not accumulated
            now_seed += 1

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    return config


if __name__ == "__main__":
    # from test_render import Sapien_TEST
    # Sapien_TEST()

    usr_args = parse_args_and_config()

    main(usr_args)
