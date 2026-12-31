from collections.abc import Callable
from pathlib import Path
import datasets
import numpy as np
import packaging.version
import pandas as pd
import PIL.Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.utils
import logging
import torchvision.transforms.functional as F
import os
import json
from torchvision import transforms as transforms
from PIL import Image
from scipy.spatial.transform import Rotation as R

from data_utils.lerobot_utils import (
    DEFAULT_EPISODES_PATH,
    DEFAULT_FEATURES,
    DEFAULT_IMAGE_PATH,
    INFO_PATH,
    _validate_feature_names,
    check_delta_timestamps,
    check_version_compatibility,
    create_empty_dataset_info,
    create_lerobot_dataset_card,
    embed_images,
    flatten_dict,
    get_delta_indices,
    get_file_size_in_mb,
    get_hf_features_from_features,
    get_safe_version,
    hf_transform_to_torch,
    is_valid_version,
    load_episodes,
    load_info,
    load_nested_dataset,
    load_stats,
    load_tasks,
    update_chunk_file_indices,
    validate_episode_buffer,
    validate_frame,
    write_info,
    write_json,
    write_stats,
    write_tasks,
)

from data_utils.lerobot_video_utils import (
    VideoFrame,
    concatenate_video_files,
    decode_video_frames,
    encode_video_frames,
    get_safe_default_codec,
    get_video_duration_in_s,
    get_video_info,
)

Dataset_list = ["RoboCOIN", "RealSourceData", "midea", "xdof", "agibot", "robotwin", "hex_towel"]
RoboCOIN_robot_list = ["Split_aloha", "Galbot_g1", "R1_Lite", "Cobot_Magic", "RMC-AIDA-L", "Tianqin_A2"]

def Normalize_func(input, stat, mode="meanstd"):
    
    if mode == "meanstd":
        
        mean = torch.tensor(stat['mean'])
        std = torch.tensor(stat['std'])
        
        output = (input - mean) / ( std + 1e-6 )
    
    elif mode == "minmax":
        
        min = torch.tensor(stat['min'])
        max = torch.tensor(stat['max'])
        
        output = 2.0 * (input - min) / (max - min + 1e-6) - 1.0
    
    elif mode == "q01q99":
        
        min = torch.tensor(stat['q01'])
        max = torch.tensor(stat['q99'])
        
        output = 2 * (input - min) / (max - min + 1e-6) - 1.0

    return output


def quat_to_rotate6D(q: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to 6D rotation representation.
    
    Args:
        q: torch.Tensor of shape (..., 4), quaternions in (x, y, z, w) format
    
    Returns:
        torch.Tensor of shape (..., 6), 6D rotation representation
    """
    # Convert to numpy for scipy (or implement pure torch version)
    q_np = q.cpu().numpy()
    result = R.from_quat(q_np).as_matrix()[..., :, :2].reshape(q_np.shape[:-1] + (6,))
    return torch.from_numpy(result).to(q.device)


def rotate6D_to_quat(v6: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to quaternion.
    
    Args:
        v6: torch.Tensor of shape (..., 6), 6D rotation representation
    
    Returns:
        torch.Tensor of shape (..., 4), quaternions in (x, y, z, w) format
    """
    if v6.shape[-1] != 6:
        raise ValueError(f"Last dimension must be 6 (got {v6.shape[-1]})")
    
    # Extract a1 and a2 (first and second columns of rotation matrix)
    a1 = v6[..., 0:5:2]  # indices 0, 2, 4
    a2 = v6[..., 1:6:2]  # indices 1, 3, 5
    
    # Normalize a1 to get b1
    b1 = a1 / torch.norm(a1, dim=-1, keepdim=True)
    
    # Orthogonalize a2 against b1 to get b2
    proj = torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
    b2 = a2 - proj
    b2 = b2 / torch.norm(b2, dim=-1, keepdim=True)
    
    # Compute b3 = b1 × b2 (cross product)
    b3 = torch.cross(b1, b2, dim=-1)
    
    # Stack to form rotation matrices (..., 3, 3)
    rot_mats = torch.stack((b1, b2, b3), dim=-1)  # shape (..., 3, 3)
    
    # Convert rotation matrices to quaternions (using scipy for simplicity)
    rot_mats_np = rot_mats.cpu().numpy()
    quat_np = R.from_matrix(rot_mats_np).as_quat()
    
    return torch.from_numpy(quat_np).to(v6.device)


class LeRobotDatasetMetadata:
    def __init__(
        self,
        root: str | Path | None = None,
        metadata_buffer_size: int = 10,
    ):
        self.root = Path(root) 
        self.writer = None
        self.latest_episode = None
        self.metadata_buffer: list[dict] = []
        self.metadata_buffer_size = metadata_buffer_size

        self.load_metadata()

    def _flush_metadata_buffer(self) -> None:
        """Write all buffered episode metadata to parquet file."""
        if not hasattr(self, "metadata_buffer") or len(self.metadata_buffer) == 0:
            return

        combined_dict = {}
        for episode_dict in self.metadata_buffer:
            for key, value in episode_dict.items():
                if key not in combined_dict:
                    combined_dict[key] = []
                # Extract value and serialize numpy arrays
                # because PyArrow's from_pydict function doesn't support numpy arrays
                val = value[0] if isinstance(value, list) else value
                combined_dict[key].append(val.tolist() if isinstance(val, np.ndarray) else val)

        first_ep = self.metadata_buffer[0]
        chunk_idx = first_ep["meta/episodes/chunk_index"][0]
        file_idx = first_ep["meta/episodes/file_index"][0]

        table = pa.Table.from_pydict(combined_dict)

        if not self.writer:
            path = Path(self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx))
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )

        self.writer.write_table(table)

        self.latest_episode = self.metadata_buffer[-1]
        self.metadata_buffer.clear()

    def _close_writer(self) -> None:
        """Close and cleanup the parquet writer if it exists."""
        self._flush_metadata_buffer()

        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            self.writer = None

    def __del__(self):
        """
        Trust the user to call .finalize() but as an added safety check call the parquet writer to stop when calling the destructor
        """
        self._close_writer()

    def load_metadata(self):
        self.info = load_info(self.root)
        self.tasks = load_tasks(self.root)
        self.episodes = load_episodes(self.root)
        self.stats = load_stats(self.root)

    @property
    def _version(self) -> packaging.version.Version:
        """Codebase version used to create this dataset."""
        return packaging.version.parse(self.info["codebase_version"])

    def get_data_file_path(self, ep_index: int) -> Path:
        if self.episodes is None:
            self.episodes = load_episodes(self.root)
        if ep_index >= len(self.episodes):
            raise IndexError(
                f"Episode index {ep_index} out of range. Episodes: {len(self.episodes) if self.episodes else 0}"
            )
        ep = self.episodes[ep_index]
        chunk_idx = ep["data/chunk_index"]
        file_idx = ep["data/file_index"]
        fpath = self.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        return Path(fpath)

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        if self.episodes is None:
            self.episodes = load_episodes(self.root)
        if ep_index >= len(self.episodes):
            raise IndexError(
                f"Episode index {ep_index} out of range. Episodes: {len(self.episodes) if self.episodes else 0}"
            )
        ep = self.episodes[ep_index]
        chunk_idx = ep[f"videos/{vid_key}/chunk_index"]
        file_idx = ep[f"videos/{vid_key}/file_index"]
        fpath = self.video_path.format(video_key=vid_key, chunk_index=chunk_idx, file_index=file_idx)
        return Path(fpath)

    @property
    def data_path(self) -> str:
        """Formattable string for the parquet files."""
        return self.info["data_path"]

    @property
    def video_path(self) -> str | None:
        """Formattable string for the video files."""
        return self.info["video_path"]

    @property
    def robot_type(self) -> str | None:
        """Robot type used in recording this dataset."""
        return self.info["robot_type"]

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.info["fps"]

    @property
    def features(self) -> dict[str, dict]:
        """All features contained in the dataset."""
        return self.info["features"]

    @property
    def image_keys(self) -> list[str]:
        """Keys to access visual modalities stored as images."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "image"]

    @property
    def video_keys(self) -> list[str]:
        """Keys to access visual modalities stored as videos."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def camera_keys(self) -> list[str]:
        """Keys to access visual modalities (regardless of their storage method)."""
        return [key for key, ft in self.features.items() if ft["dtype"] in ["video", "image"]]

    @property
    def names(self) -> dict[str, list | dict]:
        """Names of the various dimensions of vector modalities."""
        return {key: ft["names"] for key, ft in self.features.items()}

    @property
    def shapes(self) -> dict:
        """Shapes for the different features."""
        return {key: tuple(ft["shape"]) for key, ft in self.features.items()}

    @property
    def total_episodes(self) -> int:
        """Total number of episodes available."""
        return self.info["total_episodes"]

    @property
    def total_frames(self) -> int:
        """Total number of frames saved in this dataset."""
        return self.info["total_frames"]

    @property
    def total_tasks(self) -> int:
        """Total number of different tasks performed in this dataset."""
        return self.info["total_tasks"]

    @property
    def chunks_size(self) -> int:
        """Max number of files per chunk."""
        return self.info["chunks_size"]

    @property
    def data_files_size_in_mb(self) -> int:
        """Max size of data file in mega bytes."""
        return self.info["data_files_size_in_mb"]

    @property
    def video_files_size_in_mb(self) -> int:
        """Max size of video file in mega bytes."""
        return self.info["video_files_size_in_mb"]

    def get_task_index(self, task: str) -> int | None:
        """
        Given a task in natural language, returns its task_index if the task already exists in the dataset,
        otherwise return None.
        """
        if task in self.tasks.index:
            return int(self.tasks.loc[task].task_index)
        else:
            return None

    def save_episode_tasks(self, tasks: list[str]):
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"Tasks are not unique: {tasks}")

        if self.tasks is None:
            new_tasks = tasks
            task_indices = range(len(tasks))
            self.tasks = pd.DataFrame({"task_index": task_indices}, index=tasks)
        else:
            new_tasks = [task for task in tasks if task not in self.tasks.index]
            new_task_indices = range(len(self.tasks), len(self.tasks) + len(new_tasks))
            for task_idx, task in zip(new_task_indices, new_tasks, strict=False):
                self.tasks.loc[task] = task_idx

        if len(new_tasks) > 0:
            # Update on disk
            write_tasks(self.tasks, self.root)

    def _save_episode_metadata(self, episode_dict: dict) -> None:
        """Buffer episode metadata and write to parquet in batches for efficiency.

        This function accumulates episode metadata in a buffer and flushes it when the buffer
        reaches the configured size. This reduces I/O overhead by writing multiple episodes
        at once instead of one row at a time.

        Notes: We both need to update parquet files and HF dataset:
        - `pandas` loads parquet file in RAM
        - `datasets` relies on a memory mapping from pyarrow (no RAM). It either converts parquet files to a pyarrow cache on disk,
          or loads directly from pyarrow cache.
        """
        # Convert to list format for each value
        episode_dict = {key: [value] for key, value in episode_dict.items()}
        num_frames = episode_dict["length"][0]

        if self.latest_episode is None:
            # Initialize indices and frame count for a new dataset made of the first episode data
            chunk_idx, file_idx = 0, 0
            if self.episodes is not None and len(self.episodes) > 0:
                # It means we are resuming recording, so we need to load the latest episode
                # Update the indices to avoid overwriting the latest episode
                chunk_idx = self.episodes[-1]["meta/episodes/chunk_index"]
                file_idx = self.episodes[-1]["meta/episodes/file_index"]
                latest_num_frames = self.episodes[-1]["dataset_to_index"]
                episode_dict["dataset_from_index"] = [latest_num_frames]
                episode_dict["dataset_to_index"] = [latest_num_frames + num_frames]

                # When resuming, move to the next file
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
            else:
                episode_dict["dataset_from_index"] = [0]
                episode_dict["dataset_to_index"] = [num_frames]

            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
        else:
            chunk_idx = self.latest_episode["meta/episodes/chunk_index"][0]
            file_idx = self.latest_episode["meta/episodes/file_index"][0]

            latest_path = (
                self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
                if self.writer is None
                else self.writer.where
            )

            if Path(latest_path).exists():
                latest_size_in_mb = get_file_size_in_mb(Path(latest_path))
                latest_num_frames = self.latest_episode["episode_index"][0]

                av_size_per_frame = latest_size_in_mb / latest_num_frames if latest_num_frames > 0 else 0.0

                if latest_size_in_mb + av_size_per_frame * num_frames >= self.data_files_size_in_mb:
                    # Size limit is reached, flush buffer and prepare new parquet file
                    self._flush_metadata_buffer()
                    chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
                    self._close_writer()

            # Update the existing pandas dataframe with new row
            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
            episode_dict["dataset_from_index"] = [self.latest_episode["dataset_to_index"][0]]
            episode_dict["dataset_to_index"] = [self.latest_episode["dataset_to_index"][0] + num_frames]

        # Add to buffer
        self.metadata_buffer.append(episode_dict)
        self.latest_episode = episode_dict

        if len(self.metadata_buffer) >= self.metadata_buffer_size:
            self._flush_metadata_buffer()

    def save_episode(
        self,
        episode_index: int,
        episode_length: int,
        episode_tasks: list[str],
        episode_stats: dict[str, dict],
        episode_metadata: dict,
    ) -> None:
        episode_dict = {
            "episode_index": episode_index,
            "tasks": episode_tasks,
            "length": episode_length,
        }
        episode_dict.update(episode_metadata)
        episode_dict.update(flatten_dict({"stats": episode_stats}))
        self._save_episode_metadata(episode_dict)

        # Update info
        self.info["total_episodes"] += 1
        self.info["total_frames"] += episode_length
        self.info["total_tasks"] = len(self.tasks)
        self.info["splits"] = {"train": f"0:{self.info['total_episodes']}"}

        write_info(self.info, self.root)

        self.stats = aggregate_stats([self.stats, episode_stats]) if self.stats is not None else episode_stats
        write_stats(self.stats, self.root)

    def update_video_info(self, video_key: str | None = None) -> None:
        """
        Warning: this function writes info from first episode videos, implicitly assuming that all videos have
        been encoded the same way. Also, this means it assumes the first episode exists.
        """
        if video_key is not None and video_key not in self.video_keys:
            raise ValueError(f"Video key {video_key} not found in dataset")

        video_keys = [video_key] if video_key is not None else self.video_keys
        for key in video_keys:
            if not self.features[key].get("info", None):
                video_path = self.root / self.video_path.format(video_key=key, chunk_index=0, file_index=0)
                self.info["features"][key]["info"] = get_video_info(video_path)

    def update_chunk_settings(
        self,
        chunks_size: int | None = None,
        data_files_size_in_mb: int | None = None,
        video_files_size_in_mb: int | None = None,
    ) -> None:
        """Update chunk and file size settings after dataset creation.

        This allows users to customize storage organization without modifying the constructor.
        These settings control how episodes are chunked and how large files can grow before
        creating new ones.

        Args:
            chunks_size: Maximum number of files per chunk directory. If None, keeps current value.
            data_files_size_in_mb: Maximum size for data parquet files in MB. If None, keeps current value.
            video_files_size_in_mb: Maximum size for video files in MB. If None, keeps current value.
        """
        if chunks_size is not None:
            if chunks_size <= 0:
                raise ValueError(f"chunks_size must be positive, got {chunks_size}")
            self.info["chunks_size"] = chunks_size

        if data_files_size_in_mb is not None:
            if data_files_size_in_mb <= 0:
                raise ValueError(f"data_files_size_in_mb must be positive, got {data_files_size_in_mb}")
            self.info["data_files_size_in_mb"] = data_files_size_in_mb

        if video_files_size_in_mb is not None:
            if video_files_size_in_mb <= 0:
                raise ValueError(f"video_files_size_in_mb must be positive, got {video_files_size_in_mb}")
            self.info["video_files_size_in_mb"] = video_files_size_in_mb

        # Update the info file on disk
        write_info(self.info, self.root)

    def get_chunk_settings(self) -> dict[str, int]:
        """Get current chunk and file size settings.

        Returns:
            Dict containing chunks_size, data_files_size_in_mb, and video_files_size_in_mb.
        """
        return {
            "chunks_size": self.chunks_size,
            "data_files_size_in_mb": self.data_files_size_in_mb,
            "video_files_size_in_mb": self.video_files_size_in_mb,
        }

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Root ID: '{self.root}',\n"
            f"    Total episodes: '{self.total_episodes}',\n"
            f"    Total frames: '{self.total_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

class LeRobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-3,
        revision: str | None = None,
        video_backend: str = "torchcodec",
        batch_encoding_size: int = 1,
        with_video_key: bool = True,
        training_stage: str = "stage2",
        global_stats_json: str | None = None,
        normalize_mode: str = "q01q99"
    ):
        super().__init__()
        self.root = Path(root)
        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps
        self.episodes = episodes
        self.tolerance_s = tolerance_s
        self.revision = revision
        self.video_backend = video_backend #if video_backend else get_safe_default_codec()
        self.delta_indices = None
        self.batch_encoding_size = batch_encoding_size
        self.episodes_since_last_encoding = 0
        
        self.with_video_key = with_video_key

        # Unused attributes
        self.image_writer = None
        self.episode_buffer = None
        self.writer = None
        self.latest_episode = None
        self._current_file_start_frame = None  # Track the starting frame index of the current parquet file

        self.root.mkdir(exist_ok=True, parents=True)

        self.training_stage = training_stage
        self.global_stats_json = global_stats_json
        self.normalize_mode = normalize_mode

        # Load metadata
        self.meta = LeRobotDatasetMetadata(
           self.root
        )

        # Track dataset state for efficient incremental writing
        self._lazy_loading = False
        self._recorded_frames = self.meta.total_frames
        self._writer_closed_for_reading = False

        # Load actual data
        self.hf_dataset = self.load_hf_dataset()

        # Create mapping from absolute indices to relative indices when only a subset of the episodes are loaded
        # Build a mapping: absolute_index -> relative_index_in_filtered_dataset
        self._absolute_to_relative_idx = None
        if self.episodes is not None:
            self._absolute_to_relative_idx = {
                abs_idx.item() if isinstance(abs_idx, torch.Tensor) else abs_idx: rel_idx
                for rel_idx, abs_idx in enumerate(self.hf_dataset["index"])
            }

        # Setup delta_indices
        if self.delta_timestamps is not None:
            check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

    def _close_writer(self) -> None:
        """Close and cleanup the parquet writer if it exists."""
        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            self.writer = None

    def __del__(self):
        """
        Trust the user to call .finalize() but as an added safety check call the parquet writer to stop when calling the destructor
        """
        self._close_writer()

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        features = get_hf_features_from_features(self.features)
        hf_dataset = load_nested_dataset(self.root / "data", features=features, episodes=self.episodes)
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def create_hf_dataset(self) -> datasets.Dataset:
        features = get_hf_features_from_features(self.features)
        ft_dict = {col: [] for col in features}
        hf_dataset = datasets.Dataset.from_dict(ft_dict, features=features, split="train")
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes.

        Note: When episodes a subset of the full dataset is requested, we must return the
        actual loaded data length (len(self.hf_dataset)) rather than metadata total_frames.
        self.meta.total_frames is the total number of frames in the full dataset.
        """
        if self.episodes is not None and self.hf_dataset is not None:
            return len(self.hf_dataset)
        return self.meta.total_frames

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return len(self.episodes) if self.episodes is not None else self.meta.total_episodes

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    @property
    def hf_features(self) -> datasets.Features:
        """Features of the hf_dataset."""
        if self.hf_dataset is not None:
            return self.hf_dataset.features
        else:
            return get_hf_features_from_features(self.features)

    def _get_query_indices(self, idx: int, ep_idx: int) -> tuple[dict[str, list[int | bool]]]:
        ep = self.meta.episodes[ep_idx]
        ep_start = ep["dataset_from_index"]
        ep_end = ep["dataset_to_index"]
        query_indices = {
            key: [max(ep_start, min(ep_end - 1, idx + delta)) for delta in delta_idx]
            for key, delta_idx in self.delta_indices.items()
        }
        padding = {  # Pad values outside of current episode range
            f"{key}_is_pad": torch.BoolTensor(
                [(idx + delta < ep_start) | (idx + delta >= ep_end) for delta in delta_idx]
            )
            for key, delta_idx in self.delta_indices.items()
        }
        return query_indices, padding

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        query_timestamps = {}
        for key in self.meta.video_keys:
            if query_indices is not None and key in query_indices:
                if self._absolute_to_relative_idx is not None:
                    relative_indices = [self._absolute_to_relative_idx[idx] for idx in query_indices[key]]
                    timestamps = self.hf_dataset[relative_indices]["timestamp"]
                else:
                    timestamps = self.hf_dataset[query_indices[key]]["timestamp"]
                query_timestamps[key] = torch.stack(timestamps).tolist()
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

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
            relative_indices = (
                q_idx
                if self._absolute_to_relative_idx is None
                else [self._absolute_to_relative_idx[idx] for idx in q_idx]
            )
            try:
                result[key] = torch.stack(self.hf_dataset[key][relative_indices])
            except (KeyError, TypeError, IndexError):
                result[key] = torch.stack(self.hf_dataset[relative_indices][key])
        return result

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        ep = self.meta.episodes[ep_idx]
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            # Episodes are stored sequentially on a single mp4 to reduce the number of files.
            # Thus we load the start timestamp of the episode on this mp4 and,
            # shift the query timestamp accordingly.
            from_timestamp = ep[f"videos/{vid_key}/from_timestamp"]
            shifted_query_ts = [from_timestamp + ts for ts in query_ts]

            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            frames = decode_video_frames(video_path, shifted_query_ts, self.tolerance_s, self.video_backend)
            item[vid_key] = frames.squeeze(0)

        return item

    def _ensure_hf_dataset_loaded(self):
        """Lazy load the HF dataset only when needed for reading."""
        if self._lazy_loading or self.hf_dataset is None:
            # Close the writer before loading to ensure parquet file is properly finalized
            if self.writer is not None:
                self._close_writer()
                self._writer_closed_for_reading = True
            self.hf_dataset = self.load_hf_dataset()
            self._lazy_loading = False

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx) -> dict:
        
        # Ensure dataset is loaded when we actually need to read from it
        self._ensure_hf_dataset_loaded()
        item = self.hf_dataset[idx] #['observation.state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
        ep_idx = item["episode_index"].item()
        
        ## =================================== get dataset name ==============================================================
        dataset_name = ""
        for dataset_index in range(len(Dataset_list)):   
            if Dataset_list[dataset_index] in str(self.root):            
                dataset_name= Dataset_list[dataset_index]
        
        use_obs_as_action = False

        if dataset_name in []:
            use_obs_as_action = True    

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            if use_obs_as_action:
                replace_query_indices = {}    
                replace_query_indices['observation.state'] = query_indices['action']
                query_indices = replace_query_indices
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                if use_obs_as_action and key=='observation.state':
                    item['action'] = val
                else:
                    item[key] = val
                    
        if self.with_video_key:
            if len(self.meta.video_keys) > 0:
                current_ts = item["timestamp"].item()
                query_timestamps = self._get_query_timestamps(current_ts, query_indices)
                video_frames = self._query_videos(query_timestamps, ep_idx)
                item = {**video_frames, **item}

        if self.image_transforms is not None:
            image_keys = self.meta.camera_keys
            for cam in image_keys:
                item[cam] = self.image_transforms(item[cam])

        # Add task as a string
        task_idx = item["task_index"].item()
        item["task"] = self.meta.tasks.iloc[task_idx].name
        
        ## =================================== process data according to stages and datasets ================================== 
        ## midea
        if dataset_name == "midea":
            
            if self.global_stats_json is not None:
                
                with open(self.global_stats_json) as f: 
                    norm_stats = json.load(f)
                
            else:
                norm_stats=self.meta.stats
                print("use stats in dataset")
                          
            ## normalize image, action and state
            item['action'] = Normalize_func(item['action'], norm_stats["action"], self.normalize_mode)
            item['observation.state'] = Normalize_func(item['observation.state'], norm_stats["observation.state"], self.normalize_mode)

            ## resize images
            item['observation.images.cam_high'] = F.resize(
                item['observation.images.cam_high'],
                size=(224,224),
                antialias=True 
            )
            
            item['observation.images.cam_right_wrist'] = F.resize(
                item['observation.images.cam_right_wrist'],
                size=(224,224),
                antialias=True 
            )
            
            item['observation.images.cam_left_wrist'] = F.resize(
                item['observation.images.cam_left_wrist'],
                size=(224,224),
                antialias=True 
            )
            
            ## remap the sample
            new_item = {}

            new_item['observation.images.cam_high'] = item['observation.images.cam_high']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']
            new_item['observation.state'] = item['observation.state']
            new_item['action'] = item['action']
            new_item['action_is_pad'] = item['action_is_pad']
            new_item['task'] = item['task']
            ## todo: use reasoning
            new_item['reasoning'] = item['task']
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False
        
        elif dataset_name == "robotwin":
            
            if self.global_stats_json is not None:
                
                with open(self.global_stats_json) as f: 
                    norm_stats = json.load(f)
                
            else:
                norm_stats=self.meta.stats
                print("use stats in dataset")
            
            # eef  
            if use_obs_as_action:
                item['action'] = Normalize_func(item['endpose_action_6d'], norm_stats["observation.endpose_6d"], self.normalize_mode)
            else:
                item['action'] = Normalize_func(item['endpose_action_6d'], norm_stats["endpose_action_6d"], self.normalize_mode)
            item['observation.state'] = Normalize_func(item['observation.endpose_6d'], norm_stats["observation.endpose_6d"], self.normalize_mode)
            
            ## resize images
            ratio = 0.95
            original_size = item['observation.images.cam_high'].shape[-2:]
            transformations = [
                transforms.RandomCrop(size=[int(original_size[0] * ratio), int(original_size[1] * ratio)]),
                transforms.RandomRotation(degrees=[-5.0, 5.0], expand=False),
                transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)
            ]
            # if np.random.random() < 0.5 and ('clean' in str(self.root)):
            #     image_cam_high = item['observation.images.cam_high']
            #     for transform in transformations:
            #         image_cam_high = transform(image_cam_high)
            #     item['observation.images.cam_high'] = image_cam_high

            #     image_cam_right_wrist = item['observation.images.cam_right_wrist']
            #     image_cam_right_wrist = transformations[-1](image_cam_right_wrist)
            #     # for transform in transformations[1:]:
            #     #     image_cam_right_wrist = transform(image_cam_right_wrist)
            #     item['observation.images.cam_right_wrist'] = image_cam_right_wrist

            #     image_cam_left_wrist = item['observation.images.cam_left_wrist']
            #     image_cam_left_wrist = transformations[-1](image_cam_left_wrist)
            #     # for transform in transformations[1:]:
            #     #     image_cam_left_wrist = transform(image_cam_left_wrist)
            #     item['observation.images.cam_left_wrist'] = image_cam_left_wrist
                
            item['observation.images.cam_high'] = F.resize(
                item['observation.images.cam_high'],
                size=(224,224),
                antialias=True 
            )
            
            item['observation.images.cam_right_wrist'] = F.resize(
                item['observation.images.cam_right_wrist'],
                size=(224,224),
                antialias=True 
            )
            
            item['observation.images.cam_left_wrist'] = F.resize(
                item['observation.images.cam_left_wrist'],
                size=(224,224),
                antialias=True 
            )
            
            ## remap the sample
            new_item = {}

            new_item['observation.images.cam_high'] = item['observation.images.cam_high']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']
            new_item['observation.state'] = item['observation.state']
            new_item['action'] = item['action']
            new_item['action_is_pad'] = item['action_is_pad']
            new_item['task'] = item['task']
            ## todo: use reasoning
            new_item['reasoning'] = item['task']
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False

        elif dataset_name == "hex_towel":
            if self.global_stats_json is not None:
                with open(self.global_stats_json) as f:
                    norm_stats = json.load(f)
            else:
                norm_stats = self.meta.stats
                print("use stats in dataset")

            item['action'] = Normalize_func(item['action'], norm_stats["action"], self.normalize_mode)
            item['observation.state'] = Normalize_func(
                item['observation.state'], norm_stats["observation.state"], self.normalize_mode
            )

            item['observation.images.cam_high'] = F.resize(
                item['observation.images.cam_high'],
                size=(224, 224),
                antialias=True,
            )
            item['observation.images.cam_right_wrist'] = F.resize(
                item['observation.images.cam_right_wrist'],
                size=(224, 224),
                antialias=True,
            )
            item['observation.images.cam_left_wrist'] = F.resize(
                item['observation.images.cam_left_wrist'],
                size=(224, 224),
                antialias=True,
            )

            new_item = {
                'observation.images.cam_high': item['observation.images.cam_high'],
                'observation.images.cam_right_wrist': item['observation.images.cam_right_wrist'],
                'observation.images.cam_left_wrist': item['observation.images.cam_left_wrist'],
                'observation.state': item['observation.state'],
                'action': item['action'],
                'action_is_pad': item['action_is_pad'],
                'task': item['task'],
                'reasoning': item['task'],
                'is_s1': torch.tensor([False]),
                'is_vl_data': False,
            }

        action = torch.zeros(50,32)
        action[:,:new_item['action'].shape[-1]] = new_item['action']
        new_item['action'] = action
        
        obs = torch.zeros(32)
        obs[:new_item['observation.state'].shape[-1]] = new_item['observation.state']
        new_item['observation.state'] = obs
                
        return new_item
 

class MultiLeRobotDataset(torch.utils.data.Dataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`s.

    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        root: list | None = None,
        episodes: dict | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerances_s: dict | None = None,
        download_videos: bool = True,
        video_backend: str | None = None,
        training_stage: str = "stage2",
        add_VL_data: bool = True,
        global_stats_json: str | None = None,
        normalize_mode: str="q01q99"
    ):
        super().__init__()
        self.root = root
        ##self.tolerances_s = tolerances_s if tolerances_s else dict.fromkeys(repo_ids, 0.0001)
        # Construct the underlying datasets passing everything but `transform` and `delta_timestamps` which
        # are handled by this class.
        self._datasets = [
            LeRobotDataset(
                root=Path(single_root),
                episodes=None,
                image_transforms=image_transforms,
                delta_timestamps=delta_timestamps[single_root],
                video_backend=video_backend,
                training_stage=training_stage,
                global_stats_json=global_stats_json,
                normalize_mode=normalize_mode
            )
            for single_root in self.root
        ]
        self.cumulative_sizes = np.cumsum([0] + [ds.num_frames for ds in self._datasets])
        self.total_length = self.cumulative_sizes[-1].item()

            
        print("====================================================================")
        print("all data len:", self.num_frames)

        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps


    @property
    def repo_id_to_index(self):
        """Return a mapping from dataset repo_id to a dataset index automatically created by this class.

        This index is incorporated as a data key in the dictionary returned by `__getitem__`.
        """
        return {repo_id: i for i, repo_id in enumerate(self.repo_ids)}

    @property
    def fps(self) -> int:
        """Frames per second used during data collection.

        NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
        """
        return self._datasets[0].meta.info["fps"]

    @property
    def video(self) -> bool:
        """Returns True if this dataset loads video frames from mp4 files.

        Returns False if it only loads images from png files.

        NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
        """
        return self._datasets[0].meta.info.get("video", False)

    @property
    def features(self) -> datasets.Features:
        features = {}
        for dataset in self._datasets:
            features.update({k: v for k, v in dataset.hf_features.items() if k not in self.disabled_features})
        return features

    @property
    def camera_keys(self) -> list[str]:
        """Keys to access image and video stream from cameras."""
        keys = []
        for key, feats in self.features.items():
            if isinstance(feats, (datasets.Image | VideoFrame)):
                keys.append(key)
        return keys

    @property
    def video_frame_keys(self) -> list[str]:
        """Keys to access video frames that requires to be decoded into images.

        Note: It is empty if the dataset contains images only,
        or equal to `self.cameras` if the dataset contains videos only,
        or can even be a subset of `self.cameras` in a case of a mixed image/video dataset.
        """
        video_frame_keys = []
        for key, feats in self.features.items():
            if isinstance(feats, VideoFrame):
                video_frame_keys.append(key)
        return video_frame_keys

    @property
    def num_frames(self) -> int:
        """Number of samples/frames."""
        return sum(d.num_frames for d in self._datasets)

    @property
    def num_episodes(self) -> int:
        """Number of episodes."""
        return sum(d.num_episodes for d in self._datasets)

    @property
    def tolerance_s(self) -> float:
        """Tolerance in seconds used to discard loaded frames when their timestamps
        are not close enough from the requested frames. It is only used when `delta_timestamps`
        is provided or when loading video frames from mp4 files.
        """
        # 1e-4 to account for possible numerical error
        return 1 / self.fps - 1e-4

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        
        global_index = 0  
        try:

            if idx >= len(self):
                raise IndexError(f"Index {idx} out of bounds.")
            
            dataset_idx = int(np.searchsorted(self.cumulative_sizes, idx, side="right") - 1)
            local_idx = int(idx - self.cumulative_sizes[dataset_idx])
            
            global_index = dataset_idx
            
            item = self._datasets[dataset_idx][local_idx]
            item["dataset_index"] = torch.tensor(dataset_idx)
            
            return item
        
        except Exception as e:
            print(f"Failed to load sample at index {idx}: {type(e).__name__} - {str(e)}")
            print(self.root[global_index])
            while True:
                try:
                    random_valid_idx = torch.randint(0, len(self), size=(1,)).item()
                    
                    rand_start_idx = 0
                    rand_dataset_idx = 0
                    for dataset in self._datasets:
                        if random_valid_idx >= rand_start_idx + dataset.num_frames:
                            rand_start_idx += dataset.num_frames
                            rand_dataset_idx += 1
                            continue
                        break
                    
                    rand_item = self._datasets[rand_dataset_idx][random_valid_idx - rand_start_idx]
                    rand_item["dataset_index"] = torch.tensor(rand_dataset_idx)

                    if isinstance(rand_item, dict) and "dataset_index" in rand_item:
                        return rand_item
                    
                except:
                    continue
