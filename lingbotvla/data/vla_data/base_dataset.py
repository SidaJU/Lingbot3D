# Copyright 2026 Robbyant Team and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import inspect
from pathlib import Path

# [SIDA++] add by SidaZhu for stacking camera metadata
import numpy as np
# [SIDA--]
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms.v2 import Resize

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as BaseLeRobotDataset
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.utils import hf_transform_to_torch
    LEROBOT_DATASET_API = "v3"
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset as BaseLeRobotDataset
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.common.datasets.utils import hf_transform_to_torch
    LEROBOT_DATASET_API = "v2"

from datasets import load_dataset as _hf_load_dataset

from ...utils import logging
from .utils import FeatureTransform
from .video_utils import decode_video_frames


logger = logging.get_logger(__name__)


def _to_relative_indices(dataset, query_indices):
    index_map = getattr(dataset, "_absolute_to_relative_idx", None)
    if index_map is None:
        return query_indices
    return [index_map[idx] for idx in query_indices]


def _get_task_name(tasks, task_idx):
    if hasattr(tasks, "iloc"):
        return tasks.iloc[task_idx].name
    return tasks[task_idx]


def _resolve_lerobot_location(repo_id):
    repo_path = Path(repo_id).expanduser()
    if repo_path.exists():
        return repo_path.name, repo_path
    return repo_id, None


def _filter_supported_kwargs(callable_obj, kwargs):
    parameters = inspect.signature(callable_obj).parameters
    return {key: value for key, value in kwargs.items() if key in parameters}



class LeRobotDataset(BaseLeRobotDataset):    
    def __init__(
        self,
        repo_id: str,
        load_image: bool = True,
        **kwargs,
    ):
        super().__init__(repo_id, **kwargs)
        self.load_image = load_image

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        """
        Query dataset for indices across keys, skipping video keys.

        Tries column-first [key][indices] for speed, falls back to row-first.

        Args:
            query_indices: Dict mapping keys to index lists to retrieve

        Returns:
            Dict with stacked tensors of queried data (video keys excluded)
        """
        result: dict = {}
        for key, q_idx in query_indices.items():
            if key in self.meta.video_keys:
                continue
            # Map absolute indices to relative indices if needed
            relative_indices = _to_relative_indices(self, q_idx)
            result[key] = torch.stack(self.hf_dataset[relative_indices][key])
        return result

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            if LEROBOT_DATASET_API == "v3":
                # LeRobot v3 stores episodes sequentially in a shared mp4, so
                # query timestamps are relative to the episode start.
                ep = self.meta.episodes[ep_idx]
                from_timestamp = ep[f"videos/{vid_key}/from_timestamp"]
                query_ts = [from_timestamp + ts for ts in query_ts]

            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            frames = decode_video_frames(video_path, query_ts, self.tolerance_s, self.video_backend)
            item[vid_key] = frames.squeeze(0)

        return item

    def __getitem__(self, idx) -> dict:
        # Ensure dataset is loaded when we actually need to read from it
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()
        
        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val
            
        if len(self.meta.video_keys) > 0 and self.load_image:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}

        if self.image_transforms is not None and self.load_image:
            image_keys = self.meta.camera_keys
            for cam in image_keys:
                item[cam] = self.image_transforms(item[cam])
        # Add task as a string
        task_idx = item["task_index"].item()
        item["task"] = _get_task_name(self.meta.tasks, task_idx)

        return item

class VLADataset(Dataset):
    def __init__(
        self,
        repo_id,
        data_name,
        dataset_config,
        robot_config_root,
        config=None,
        processor=None,
        video_backend = 'pyav',
        chunk_size = 50,
        image_size = (224, 224),
        do_nomalize = True,
        return_item = False,
        disabled_image_features = False,
        feature_transform = None,
        transform=None,
        image_augment = False,
        use_depth_align = False,
        use_future_image = False,
    ):
        if do_nomalize and config is None:
            raise ValueError("VLADataset requires a model config; pass model.config via build_vla_dataset.")

        self.processor = processor
        self.config = config
        self.chunk_size = chunk_size
        self.data_name = data_name
        self.disabled_image_features = disabled_image_features
        self.use_depth_align = use_depth_align
        self.use_future_image = use_future_image

        load_image = True if do_nomalize else False

        if feature_transform is None:
            robot_config = os.path.join(robot_config_root, f'{data_name}.yaml')
            self.feature_transform = FeatureTransform(robot_config, dataset_config, self.config, \
                        processor, disabled_image_features, do_nomalize, \
                        chunk_size=chunk_size, return_item_befor_padding=return_item,\
                        image_augment=image_augment, use_depth_align=use_depth_align,
                        use_future_image=use_future_image)
        else:
            self.feature_transform = feature_transform

        self.action_features = self.feature_transform.actions
        self.state_features = self.feature_transform.states
        self.image_features = self.feature_transform.images
        
        lerobot_repo_id, lerobot_root = _resolve_lerobot_location(repo_id)
        metadata_kwargs = _filter_supported_kwargs(
            LeRobotDatasetMetadata.__init__,
            {"repo_id": lerobot_repo_id, "root": lerobot_root},
        )
        self.dataset_meta = LeRobotDatasetMetadata(**metadata_kwargs)
        merged_delta = {**self.get_delta_timestamps(), **self.get_video_delta_timestamps()}

        self.dataset = LeRobotDataset(
            repo_id=lerobot_repo_id,
            root=lerobot_root,
            image_transforms=Resize(image_size),
            delta_timestamps=merged_delta,
            video_backend=video_backend,
        )

        expected_episode_lengths = [
            int(episode["length"]) for episode in self.dataset_meta.episodes
        ]

        # [SIDA++] add by SidaZhu for preserving per-frame RoboTwin K/T metadata
        metadata_root = getattr(dataset_config, "camera_metadata_root", None)
        self.camera_metadata_index = None
        if metadata_root:
            from ...models.vla.geometry.camera_metadata import CameraMetadataIndex, resolve_camera_metadata_root

            metadata_root = resolve_camera_metadata_root(metadata_root, repo_id)
            self.camera_metadata_index = CameraMetadataIndex(metadata_root)
            camera_lengths = self.camera_metadata_index.frame_counts
            if len(camera_lengths) != len(expected_episode_lengths) or any(
                count is None or int(count) != length
                for count, length in zip(camera_lengths, expected_episode_lengths)
            ):
                raise ValueError(
                    "camera sidecar episode lengths do not match LeRobot episode lengths; "
                    "regenerate the camera sidecars with a LeRobot-derived episode map"
                )
            self._camera_image_hw = tuple(image_size)
            self._camera_names = [key.rsplit('.', 1)[-1] for key in self.feature_transform.feature_config.images]
            self.feature_transform.feature_to_keep.update(
                {"camera_intrinsics", "camera_extrinsics", "camera_cam2world", "camera_valid_mask"}
            )
        # [SIDA--]

        # [SIDA++] offline pseudo 3D scene-flow targets for Gaussian world model
        flow_root = getattr(dataset_config, "flow_metadata_root", None)
        self.flow_metadata_index = None
        if flow_root:
            from ...models.vla.geometry.flow_metadata import FlowSidecarIndex, resolve_flow_metadata_root

            flow_root = resolve_flow_metadata_root(flow_root, repo_id)
            self.flow_metadata_index = FlowSidecarIndex(flow_root)
            self._flow_image_hw = tuple(image_size)
            flow_lengths = self.flow_metadata_index.frame_counts
            if len(flow_lengths) != len(expected_episode_lengths) or any(
                int(count) != length
                for count, length in zip(flow_lengths, expected_episode_lengths)
            ):
                raise ValueError(
                    "flow sidecar episode lengths do not match LeRobot episode lengths; "
                    "regenerate the flow sidecars"
                )
            self.feature_transform.feature_to_keep.update(
                {"future_flow_3d", "future_flow_valid_mask"}
            )
        # [SIDA--]

        # [SIDA++] offline Depth Anything V2 targets for Gaussian depth loss
        depth_root = getattr(dataset_config, "depth_metadata_root", None)
        self.depth_metadata_index = None
        if depth_root:
            from ...models.vla.geometry.depth_metadata import DepthSidecarIndex, resolve_depth_metadata_root

            depth_root = resolve_depth_metadata_root(depth_root, repo_id)
            self.depth_metadata_index = DepthSidecarIndex(depth_root)
            depth_lengths = self.depth_metadata_index.frame_counts
            if len(depth_lengths) != len(expected_episode_lengths) or any(
                int(count) != length
                for count, length in zip(depth_lengths, expected_episode_lengths)
            ):
                raise ValueError(
                    "depth sidecar episode lengths do not match LeRobot episode lengths; "
                    "regenerate the depth sidecars"
                )
            self._depth_camera_names = [
                key.rsplit('.', 1)[-1] for key in self.feature_transform.feature_config.images
            ]
            self._depth_image_hw = tuple(image_size)
            self.feature_transform.feature_to_keep.update({
                "gaussian_depth_targets",
                "future_gaussian_depth_targets",
                "gaussian_past_depth_targets",
                "gaussian_past_depth_valid",
            })
        # [SIDA--]

        self.return_item = return_item
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def get_features(self):
        features = set()
        for feature_category, _features in self.feature_transform.org_features.items():
            if len(self.feature_transform.actions_convert_from_state)>0 and feature_category == 'actions':
                continue
            features.update(_features)
        features.update(self.feature_transform.feature_to_keep)
        features = [x for x in list(features) if x not in ['action_is_pad', 'task', 'subtask']]
        return features

    def get_delta_timestamps(self, return_indices = False):
        delta_timestamps = {}
        fps = None if return_indices else self.dataset_meta.fps
        if not len(self.feature_transform.actions_convert_from_state)>0:
            for action_feature in self.feature_transform.org_features['actions']:
                delta_timestamps[action_feature] = [t / fps if fps else t for t in range(self.chunk_size)]
        else:
            for state_feature in self.feature_transform.org_features['states']:
                delta_timestamps[state_feature] = [t / fps if fps else t for t in range(self.chunk_size+1)]
        return delta_timestamps

    def get_video_delta_timestamps(self):
        """Multi-frame time offsets for video keys; returns an empty dict when disabled."""

        fps = self.dataset_meta.fps
        if self.use_future_image:
            configured = getattr(self.config, "gaussian_future_prediction_offsets", None)
            if configured is None:
                horizon = int(getattr(self.config, "gaussian_future_prediction_horizon", 5))
                configured = tuple(range(1, max(1, horizon) + 1))
            context = getattr(self.config, "gaussian_temporal_context_offsets", (0,))
            past_offsets = sorted(int(offset) for offset in context if int(offset) < 0)
            step = (self.chunk_size - 1) / fps
            offsets = (
                [past / fps for past in past_offsets]
                + [0.0]
                + [step * int(offset) for offset in configured if int(offset) > 0]
            )
            return {cam: offsets for cam in self.feature_transform.org_features['images']}
        else:
            return {}

    def check_lerobot_item(self, item):
        # if state or action is a 0-d tensor, convert it to 1-d tensor
        if not len(self.feature_transform.actions_convert_from_state)>0:
            for action_feature in self.feature_transform.org_features['actions']:
                if len(item[action_feature].shape) == 1:
                    item[action_feature] = item[action_feature].unsqueeze(-1)
            
            for state_feature in self.feature_transform.org_features['states']:
                if len(item[state_feature].shape) == 0:
                    item[state_feature] = item[state_feature].unsqueeze(-1)
        else:
            for state_feature in self.feature_transform.org_features['states']:
                if len(item[state_feature].shape) == 1:
                    item[state_feature] = item[state_feature].unsqueeze(-1)
        return item

    def getitem(self, idx):
        raw_item = self.check_lerobot_item(self.dataset[idx])
        # [SIDA++] add by SidaZhu for optional per-frame camera metadata
        if self.camera_metadata_index is not None:
            episode_index = int(torch.as_tensor(raw_item["episode_index"]).reshape(-1)[0].item())
            frame_index = int(torch.as_tensor(raw_item["frame_index"]).reshape(-1)[0].item())
            matrices = [
                self.camera_metadata_index.for_resized_frame(
                    episode_index, frame_index, camera_name, self._camera_image_hw
                )
                for camera_name in self._camera_names
            ]
            raw_item["camera_intrinsics"] = torch.from_numpy(
                np.stack([matrix["intrinsic_cv"] for matrix in matrices])
            )
            raw_item["camera_extrinsics"] = torch.from_numpy(
                np.stack([matrix["world_to_cam"] for matrix in matrices])
            )
            raw_item["camera_cam2world"] = torch.from_numpy(
                np.stack([matrix["cam2world_gl"] for matrix in matrices])
            )
            raw_item["camera_valid_mask"] = torch.ones(len(matrices), dtype=torch.bool)
        # [SIDA--]
        # [SIDA++] load offline DA2 depth and align it with the RGB camera order
        if self.depth_metadata_index is not None:
            episode_index = int(torch.as_tensor(raw_item["episode_index"]).reshape(-1)[0].item())
            frame_index = int(torch.as_tensor(raw_item["frame_index"]).reshape(-1)[0].item())
            depths = torch.from_numpy(
                np.stack([
                    self.depth_metadata_index.for_frame(
                        episode_index, frame_index, camera_name
                    )
                    for camera_name in self._depth_camera_names
                ])
            ).float()
            if depths.shape[-2:] != self._depth_image_hw:
                depths = F.interpolate(
                    depths.unsqueeze(1),
                    size=self._depth_image_hw,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
            raw_item["gaussian_depth_targets"] = depths.unsqueeze(1)
            configured_offsets = getattr(self.config, "gaussian_future_prediction_offsets", None)
            if configured_offsets is None:
                horizon = int(getattr(self.config, "gaussian_future_prediction_horizon", 5))
                configured_offsets = tuple(range(1, max(1, horizon) + 1))
            offsets = [int(offset) for offset in configured_offsets if int(offset) > 0]
            if not offsets:
                offsets = [1]
            step = max(1, self.chunk_size - 1)
            future_depths = []
            for offset in offsets:
                future_frame = frame_index + step * offset
                if future_frame >= self.depth_metadata_index.frame_counts[episode_index]:
                    future_depths.append(torch.zeros_like(depths))
                    continue
                future_depths.append(torch.from_numpy(np.stack([
                    self.depth_metadata_index.for_frame(episode_index, future_frame, camera_name)
                    for camera_name in self._depth_camera_names
                ])).float())
            if future_depths:
                future_depths = torch.stack(future_depths, dim=0)
                if future_depths.shape[-2:] != self._depth_image_hw:
                    future_depths = F.interpolate(
                        future_depths.reshape(-1, 1, *future_depths.shape[-2:]),
                        size=self._depth_image_hw,
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(future_depths.shape[0], future_depths.shape[1], *self._depth_image_hw)
                raw_item["future_gaussian_depth_targets"] = future_depths.unsqueeze(2)

            context_offsets = getattr(self.config, "gaussian_temporal_context_offsets", (0,))
            past_offsets = sorted(int(offset) for offset in context_offsets if int(offset) < 0)
            if past_offsets:
                past_depths = []
                past_depth_valid = []
                for offset in past_offsets:
                    past_frame = frame_index + offset
                    if past_frame < 0:
                        past_depths.append(torch.zeros_like(depths))
                        past_depth_valid.append(torch.zeros(len(self._depth_camera_names), dtype=torch.bool))
                        continue
                    past_depths.append(torch.from_numpy(np.stack([
                        self.depth_metadata_index.for_frame(episode_index, past_frame, camera_name)
                        for camera_name in self._depth_camera_names
                    ])).float())
                    past_depth_valid.append(torch.ones(len(self._depth_camera_names), dtype=torch.bool))
                past_depths = torch.stack(past_depths, dim=0)
                if past_depths.shape[-2:] != self._depth_image_hw:
                    past_depths = F.interpolate(
                        past_depths.reshape(-1, 1, *past_depths.shape[-2:]),
                        size=self._depth_image_hw,
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(past_depths.shape[0], past_depths.shape[1], *self._depth_image_hw)
                raw_item["gaussian_past_depth_targets"] = past_depths.unsqueeze(2)
                raw_item["gaussian_past_depth_valid"] = torch.stack(past_depth_valid, dim=0)
        # [SIDA--]
        # [SIDA++] offline pseudo 3D scene-flow targets (t -> t+future_stride)
        if self.flow_metadata_index is not None:
            episode_index = int(torch.as_tensor(raw_item["episode_index"]).reshape(-1)[0].item())
            frame_index = int(torch.as_tensor(raw_item["frame_index"]).reshape(-1)[0].item())
            flow3d, flow_valid = self.flow_metadata_index.for_frame(episode_index, frame_index)
            flow_hw = self._flow_image_hw
            if flow3d.shape[-3:-1] != flow_hw:
                flow_tensor = torch.from_numpy(flow3d).float()
                valid_tensor = torch.from_numpy(flow_valid).float()
                flow3d = F.interpolate(
                    flow_tensor.permute(0, 3, 1, 2),
                    size=flow_hw,
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1).numpy()
                flow_valid = F.interpolate(
                    valid_tensor.unsqueeze(1),
                    size=flow_hw,
                    mode="nearest",
                ).squeeze(1).numpy().astype(bool)
            raw_item["future_flow_3d"] = torch.from_numpy(np.ascontiguousarray(flow3d)).float()
            raw_item["future_flow_valid_mask"] = torch.from_numpy(np.ascontiguousarray(flow_valid)).bool()
        # [SIDA--]
        if (
            self.use_future_image
            and "future_video_effective_fps" not in raw_item
            and hasattr(self, "dataset_meta")
        ):
            raw_item["future_video_effective_fps"] = torch.tensor(
                float(self.dataset_meta.fps) / float(max(1, self.chunk_size - 1)),
                dtype=torch.float32,
            )
        item = self.feature_transform.apply(raw_item)
        if self.transform is not None:
            item = self.transform(item, raw_item, self.feature_transform.feature_config.images, self.feature_transform.key_mapping)
        return item

    def __getitem__(self, idx):
        item = self.getitem(idx)
        return item
