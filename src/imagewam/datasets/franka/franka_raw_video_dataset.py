from __future__ import annotations

import hashlib
import json
import os
import pickle
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.transform import Rotation as R

from imagewam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
from imagewam.datasets.lerobot.processors.base_processor import BaseProcessor
from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from imagewam.datasets.lerobot.utils.normalizer import (
    load_dataset_stats_from_json,
    save_dataset_stats_to_json,
)
from imagewam.utils import misc
from imagewam.utils.logging_config import get_logger
from imagewam.utils.mem_tools import PeriodicTrim

logger = get_logger(__name__)


class RecordData:
    """Compatibility shim for pickles written when RecordData lived in __main__."""

    def __init__(self, actions, robot_states=None):
        self.actions = actions
        self.robot_states = robot_states


class _RecordDataUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if name == "RecordData":
            return RecordData
        return super().find_class(module, name)


@dataclass
class _EpisodeRecord:
    episode_dir: str
    dataset_name: str
    instruction: str
    num_steps: int
    kept_indices: np.ndarray
    video_lengths: dict[str, int]
    video_fps: dict[str, float]


@dataclass
class _EpisodeCache:
    states16: np.ndarray
    valid_mask: np.ndarray
    gripper: np.ndarray


def _sliding_window_with_replication(x: torch.Tensor, window_size: int) -> torch.Tensor:
    if x.dim() != 2:
        raise ValueError(f"Expected 2D tensor [N,D], got {tuple(x.shape)}")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    n = x.shape[0]
    i_idx = torch.arange(n).unsqueeze(1)
    j_idx = torch.arange(window_size).unsqueeze(0)
    indices = torch.clamp(i_idx + j_idx, 0, n - 1)
    return x[indices]


def _true_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


class FrankaRawRobotVideoDataset(torch.utils.data.Dataset):
    """Read Franka raw pkl/avi episodes directly into ImageWAM training samples.

    The output action/proprio space follows InternData-A1 EE16:
    left_pose[7], left_gripper[1], right_pose[7], right_gripper[1].
    Franka fills the left arm and masks the right-arm dimensions.
    """

    DEFAULT_CAMERA_FILES = {
        "cam_left_wrist": "327122073870_color.avi",
        "cam_high": "313522071111_color.avi",
        "cam_floor": "327122073122_color.avi",
    }

    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames: int = 33,
        video_size=(192, 512),
        camera_key=None,
        processor=None,
        text_embedding_cache_dir: Optional[str] = None,
        context_len: int = 128,
        pretrained_norm_stats: Optional[str] = None,
        val_set_proportion: float = 0.01,
        is_training_set: bool = False,
        val_split_level: str = "episode",
        seed: int = 42,
        global_sample_stride: int = 2,
        sample_index_stride: int = 2,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal",
        override_instruction: Optional[str] = None,
        require_text_cache: bool = False,
        qwen_text_cache_dir: Optional[str] = None,
        qwen_context_len: int = 128,
        qwen_text_cache_format: str = "qwen3_flux2",
        endpoint_frames_only: bool = True,
        camera_files: Optional[dict[str, str]] = None,
        filter_idle: bool = True,
        trans_eps: float = 5e-4,
        rot_eps: float = 1e-3,
        gripper_eps: float = 1e-6,
        min_idle_len: int = 10,
        min_nonidle_len: int = 1,
        keep_terminal_idle: bool = True,
        cache_pkl_in_memory: bool = True,
        meta_cache_path: Optional[str] = None,
        rebuild_meta_cache: bool = False,
        video_resize_longest_side: int = 256,
        video_augmentation: Optional[dict[str, Any]] = None,
        allow_random_getitem_fallback: bool = True,
        slow_getitem_log_sec: float = 0.0,
    ):
        if isinstance(dataset_dirs, str):
            dataset_dirs = [dataset_dirs]
        self.dataset_dirs = [str(Path(p).expanduser()) for p in dataset_dirs]
        self.shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        self.image_meta = self.shape_meta["images"]
        self.action_meta = self.shape_meta["action"]
        self.state_meta = self.shape_meta["state"]
        self.num_frames = int(num_frames)
        self.video_size = list(video_size)
        self.camera_key = camera_key
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = int(context_len)
        self.val_set_proportion = float(val_set_proportion)
        self.is_training_set = bool(is_training_set)
        self.val_split_level = str(val_split_level)
        self.seed = int(seed)
        self.global_sample_stride = max(1, int(global_sample_stride))
        self.sample_index_stride = max(1, int(sample_index_stride))
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        self.skip_padding_as_possible = bool(skip_padding_as_possible)
        self.max_padding_retry = int(max_padding_retry)
        self.concat_multi_camera = str(concat_multi_camera)
        self.override_instruction = override_instruction
        self.require_text_cache = bool(require_text_cache)
        self.qwen_text_cache_dir = qwen_text_cache_dir
        self.qwen_context_len = int(qwen_context_len)
        self.qwen_text_cache_format = str(qwen_text_cache_format)
        self.endpoint_frames_only = bool(endpoint_frames_only)
        self.camera_files = dict(self.DEFAULT_CAMERA_FILES)
        if camera_files:
            self.camera_files.update({str(k): str(v) for k, v in camera_files.items()})
        self.filter_idle = bool(filter_idle)
        self.trans_eps = float(trans_eps)
        self.rot_eps = float(rot_eps)
        self.gripper_eps = float(gripper_eps)
        self.min_idle_len = int(min_idle_len)
        self.min_nonidle_len = int(min_nonidle_len)
        self.keep_terminal_idle = bool(keep_terminal_idle)
        self.cache_pkl_in_memory = bool(cache_pkl_in_memory)
        self.meta_cache_path = None if meta_cache_path is None else str(Path(meta_cache_path))
        self.rebuild_meta_cache = bool(rebuild_meta_cache)
        self.video_resize_longest_side = int(video_resize_longest_side)
        if self.video_resize_longest_side <= 0:
            raise ValueError(
                f"video_resize_longest_side must be positive, got {video_resize_longest_side}"
            )
        if video_augmentation is not None and self.is_training_set:
            self.video_augmentation = (
                video_augmentation
                if isinstance(video_augmentation, torch.nn.Module)
                else instantiate(video_augmentation)
            )
        else:
            self.video_augmentation = None
        self.allow_random_getitem_fallback = bool(allow_random_getitem_fallback)
        self.slow_getitem_log_sec = float(
            os.environ.get("IMAGEWAM_SLOW_GETITEM_LOG_SEC", slow_getitem_log_sec)
        )

        if (self.num_frames - 1) % self.action_video_freq_ratio != 0:
            raise ValueError(
                "num_frames-1 must be divisible by action_video_freq_ratio, "
                f"got {self.num_frames - 1} and {self.action_video_freq_ratio}"
            )
        self.video_sample_indices = list(range(0, self.num_frames, self.action_video_freq_ratio))
        self.active_camera_keys = [str(m["key"]) for m in self.image_meta]
        missing_cameras = [k for k in self.active_camera_keys if k not in self.camera_files]
        if missing_cameras:
            raise ValueError(f"Missing camera_files entries for {missing_cameras}")

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(args={"img_w": self.video_size[1], "img_h": self.video_size[0]})
        self.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})
        self._mem_trim = PeriodicTrim(
            every=int(os.environ.get("IMAGEWAM_MEM_TRIM_EVERY", "0")),
            do_gc=os.environ.get("IMAGEWAM_MEM_TRIM_GC", "1") != "0",
        )
        self._video_caps: dict[str, cv2.VideoCapture] = {}

        records, episode_cache, summary = self._load_or_build_records()
        self.summary = summary
        self._all_episode_cache = episode_cache
        self.episode_records = self._select_split(records)
        self._episode_cache = [self._all_episode_cache[r.episode_dir] for r in self.episode_records]
        if not self.episode_records:
            raise ValueError(f"No valid Franka raw episodes found in {self.dataset_dirs}")
        self._build_frame_index()

        self.processor = None
        if processor is not None:
            self._initialize_processor(processor, pretrained_norm_stats)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_video_caps"] = {}
        return state

    def __del__(self):
        for cap in getattr(self, "_video_caps", {}).values():
            try:
                cap.release()
            except Exception:
                pass

    def __len__(self) -> int:
        return self._total_windows

    def _load_pickle(self, path: Path) -> RecordData:
        with path.open("rb") as f:
            return _RecordDataUnpickler(f).load()

    @staticmethod
    def _matrix_from_state(state: dict[str, Any]) -> np.ndarray:
        return np.asarray(state["O_T_EE"], dtype=np.float64).reshape(4, 4).T

    @classmethod
    def _pose7_from_state(cls, state: dict[str, Any]) -> np.ndarray:
        mat = cls._matrix_from_state(state)
        quat = R.from_matrix(mat[:3, :3]).as_quat()  # x, y, z, w
        return np.concatenate([mat[:3, 3], quat], axis=0).astype(np.float32)

    @staticmethod
    def _has_gripper_command(action: Any) -> bool:
        try:
            return action is not None and len(action) > 2 and action[2] is not None
        except Exception:
            return False

    def _build_gripper_states(self, actions: Any, max_len: int) -> np.ndarray:
        gripper = np.ones(max_len, dtype=np.float32)
        current = 1.0
        for t in range(max_len):
            gripper[t] = current
            cur_action = actions[t] if t < len(actions) else None
            next_action = actions[t + 1] if t + 1 < len(actions) else None
            if (not self._has_gripper_command(cur_action)) and self._has_gripper_command(next_action):
                current = -current
        return gripper

    @staticmethod
    def _canonical16_from_pose7(pose7: np.ndarray, gripper: float) -> np.ndarray:
        out = np.zeros(16, dtype=np.float32)
        out[:7] = pose7.astype(np.float32)
        out[7] = float(gripper)
        return out

    def _parse_episode_arrays(self, pkl_path: Path, max_len: int) -> _EpisodeCache:
        data = self._load_pickle(pkl_path)
        states = getattr(data, "robot_states", None)
        actions = getattr(data, "actions", None)
        if actions is None or states is None:
            raise ValueError("Missing actions or robot_states")
        gripper = self._build_gripper_states(actions, max_len)
        states16 = np.zeros((max_len, 16), dtype=np.float32)
        valid_mask = np.zeros(max_len, dtype=bool)
        for t in range(max_len):
            state = states[t]
            if state is None:
                continue
            pose7 = self._pose7_from_state(state)
            states16[t] = self._canonical16_from_pose7(pose7, gripper[t])
            valid_mask[t] = True
        if valid_mask.sum() < 2:
            raise ValueError(f"Not enough valid robot states: {int(valid_mask.sum())}")
        return _EpisodeCache(states16=states16, valid_mask=valid_mask, gripper=gripper)

    def _camera_paths(self, episode_dir: Path) -> dict[str, Path]:
        return {key: episode_dir / self.camera_files[key] for key in self.active_camera_keys}

    @staticmethod
    def _video_info(path: Path) -> tuple[int, float]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if frames <= 0:
            raise ValueError(f"Video has no frames: {path}")
        return frames, fps

    def _scan_episode_dirs(self) -> list[tuple[Path, str]]:
        out: list[tuple[Path, str]] = []
        for root_text in self.dataset_dirs:
            root = Path(root_text)
            if not root.exists():
                logger.warning("Franka raw dataset dir does not exist: %s", root)
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames.sort()
                if "record_data_motion.pkl" not in filenames:
                    continue
                episode_dir = Path(dirpath)
                rel = episode_dir.relative_to(root)
                dataset_name = root.name if len(rel.parts) <= 1 else rel.parts[0]
                out.append((episode_dir, dataset_name))
        return sorted(out, key=lambda x: str(x[0]))

    def _filter_kept_indices(self, cache: _EpisodeCache, max_len: int) -> np.ndarray:
        indices = np.where(cache.valid_mask[:max_len])[0].astype(np.int64)
        if not self.filter_idle or indices.size < 3:
            return indices
        states = cache.states16[indices]
        trans_delta = np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1)
        quat = states[:, 3:7]
        dot = np.abs(np.sum(quat[1:] * quat[:-1], axis=1))
        dot = np.clip(dot, 0.0, 1.0)
        rot_delta = 2.0 * np.arccos(dot)
        gripper_delta = np.abs(np.diff(states[:, 7], axis=0))
        moving_step = (
            (trans_delta > self.trans_eps)
            | (rot_delta > self.rot_eps)
            | (gripper_delta > self.gripper_eps)
        )
        idle = np.ones(indices.size, dtype=bool)
        idle[1:] = ~moving_step
        remove = np.zeros(indices.size, dtype=bool)
        for start, end in _true_spans(idle):
            if self.keep_terminal_idle and end == indices.size:
                continue
            if end - start >= self.min_idle_len:
                remove[start:end] = True
        kept = indices[~remove]
        if kept.size < self.min_nonidle_len or kept.size < 2:
            return np.array([], dtype=np.int64)
        return kept.astype(np.int64)

    def _build_records(self) -> tuple[list[_EpisodeRecord], dict[str, _EpisodeCache], dict[str, Any]]:
        records: list[_EpisodeRecord] = []
        caches: dict[str, _EpisodeCache] = {}
        summary: dict[str, Any] = {
            "total_episode_dirs": 0,
            "valid_episodes": 0,
            "skipped": {},
            "total_raw_steps": 0,
            "total_kept_steps": 0,
        }
        for episode_dir, dataset_name in self._scan_episode_dirs():
            summary["total_episode_dirs"] += 1
            pkl_path = episode_dir / "record_data_motion.pkl"
            try:
                camera_paths = self._camera_paths(episode_dir)
                for camera_path in camera_paths.values():
                    if not camera_path.exists():
                        raise FileNotFoundError(camera_path)
                video_lengths: dict[str, int] = {}
                video_fps: dict[str, float] = {}
                for key, path in camera_paths.items():
                    frames, fps = self._video_info(path)
                    video_lengths[key] = frames
                    video_fps[key] = fps
                data = self._load_pickle(pkl_path)
                actions = getattr(data, "actions", None)
                states = getattr(data, "robot_states", None)
                if actions is None or states is None:
                    raise ValueError("Missing actions or robot_states")
                max_len = int(min(len(actions), len(states), *video_lengths.values()))
                if max_len < 2:
                    raise ValueError(f"Episode too short: max_len={max_len}")
                cache = self._parse_episode_arrays(pkl_path, max_len)
                kept_indices = self._filter_kept_indices(cache, max_len)
                if kept_indices.size < 2:
                    raise ValueError("No usable frames left after idle filtering")
                instruction = self.override_instruction or dataset_name
                record = _EpisodeRecord(
                    episode_dir=str(episode_dir),
                    dataset_name=str(dataset_name),
                    instruction=str(instruction),
                    num_steps=int(kept_indices.size),
                    kept_indices=kept_indices,
                    video_lengths=video_lengths,
                    video_fps=video_fps,
                )
                records.append(record)
                caches[str(episode_dir)] = cache
                summary["valid_episodes"] += 1
                summary["total_raw_steps"] += max_len
                summary["total_kept_steps"] += int(kept_indices.size)
            except Exception as exc:
                key = type(exc).__name__
                summary["skipped"][key] = int(summary["skipped"].get(key, 0)) + 1
                logger.warning("Skipping Franka raw episode %s: %s", episode_dir, exc)
        return records, caches, summary

    def _serialize_records(self, records: list[_EpisodeRecord], summary: dict[str, Any]) -> dict[str, Any]:
        return {
            "version": 1,
            "dataset_dirs": self.dataset_dirs,
            "camera_files": {k: self.camera_files[k] for k in self.active_camera_keys},
            "filter_idle": self.filter_idle,
            "thresholds": {
                "trans_eps": self.trans_eps,
                "rot_eps": self.rot_eps,
                "gripper_eps": self.gripper_eps,
                "min_idle_len": self.min_idle_len,
                "min_nonidle_len": self.min_nonidle_len,
                "keep_terminal_idle": self.keep_terminal_idle,
            },
            "summary": summary,
            "records": [
                {
                    "episode_dir": r.episode_dir,
                    "dataset_name": r.dataset_name,
                    "instruction": r.instruction,
                    "num_steps": r.num_steps,
                    "kept_indices": r.kept_indices.tolist(),
                    "video_lengths": r.video_lengths,
                    "video_fps": r.video_fps,
                }
                for r in records
            ],
        }

    @staticmethod
    def _deserialize_records(payload: dict[str, Any]) -> tuple[list[_EpisodeRecord], dict[str, Any]]:
        records = [
            _EpisodeRecord(
                episode_dir=str(item["episode_dir"]),
                dataset_name=str(item["dataset_name"]),
                instruction=str(item["instruction"]),
                num_steps=int(item["num_steps"]),
                kept_indices=np.asarray(item["kept_indices"], dtype=np.int64),
                video_lengths={str(k): int(v) for k, v in item.get("video_lengths", {}).items()},
                video_fps={str(k): float(v) for k, v in item.get("video_fps", {}).items()},
            )
            for item in payload.get("records", [])
        ]
        return records, dict(payload.get("summary", {}))

    def _load_or_build_records(self) -> tuple[list[_EpisodeRecord], dict[str, _EpisodeCache], dict[str, Any]]:
        records: list[_EpisodeRecord] | None = None
        summary: dict[str, Any] = {}
        if self.meta_cache_path and os.path.exists(self.meta_cache_path) and not self.rebuild_meta_cache:
            with open(self.meta_cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            records, summary = self._deserialize_records(payload)
            logger.info("Loaded Franka raw metadata cache: %s", self.meta_cache_path)
        if records is None:
            records, _, summary = self._build_records()
            if self.meta_cache_path:
                os.makedirs(os.path.dirname(self.meta_cache_path) or ".", exist_ok=True)
                with open(self.meta_cache_path, "w", encoding="utf-8") as f:
                    json.dump(self._serialize_records(records, summary), f, indent=2, ensure_ascii=False)
        caches: dict[str, _EpisodeCache] = {}
        for record in records:
            pkl_path = Path(record.episode_dir) / "record_data_motion.pkl"
            max_len = max(int(record.kept_indices.max()) + 1, 2)
            caches[record.episode_dir] = self._parse_episode_arrays(pkl_path, max_len)
        return records, caches, summary

    def _select_split(self, records: list[_EpisodeRecord]) -> list[_EpisodeRecord]:
        if not records:
            return []
        indices = np.arange(len(records))
        rng = np.random.default_rng(self.seed)
        rng.shuffle(indices)
        split_idx = min(max(int(len(indices) * (1.0 - self.val_set_proportion)), 0), len(indices))
        selected = indices[:split_idx] if self.is_training_set else indices[split_idx:]
        if selected.size == 0:
            selected = indices[:1]
        return [records[int(i)] for i in selected]

    def _build_frame_index(self) -> None:
        n_steps = np.asarray([r.num_steps for r in self.episode_records], dtype=np.int64)
        max_start = n_steps - 1 - (self.num_frames - 1) * self.global_sample_stride
        raw_windows = np.where(max_start >= 0, max_start + 1, 1)
        n_windows = np.ceil(raw_windows / self.sample_index_stride).astype(np.int64)
        n_windows = np.maximum(n_windows, 1)
        self._cum_windows = np.empty(len(n_windows) + 1, dtype=np.int64)
        self._cum_windows[0] = 0
        np.cumsum(n_windows, out=self._cum_windows[1:])
        self._total_windows = int(self._cum_windows[-1])

    def _idx_to_episode_start(self, idx: int) -> tuple[int, int]:
        ep_idx = int(np.searchsorted(self._cum_windows, int(idx), side="right")) - 1
        ep_idx = min(max(ep_idx, 0), len(self.episode_records) - 1)
        local_offset = int(idx) - int(self._cum_windows[ep_idx])
        start = local_offset * self.sample_index_stride
        return ep_idx, start

    @staticmethod
    def _split_fields(raw_data: np.ndarray, meta: list[dict[str, Any]], name: str) -> dict[str, torch.Tensor]:
        total_dim = sum(int(m.get("raw_shape", m.get("shape"))) for m in meta)
        if raw_data.shape[1] < total_dim:
            raise ValueError(f"{name} dim mismatch: expected at least {total_dim}, got {raw_data.shape[1]}")
        out = {}
        offset = 0
        for item in meta:
            dim = int(item.get("raw_shape", item.get("shape")))
            out[item["key"]] = torch.from_numpy(raw_data[:, offset: offset + dim]).float()
            offset += dim
        return out

    @staticmethod
    def _canonical_dim_mask() -> torch.Tensor:
        return torch.tensor([False] * 8 + [True] * 8, dtype=torch.bool)

    def _get_cap(self, path: Path) -> cv2.VideoCapture:
        key = str(path)
        cap = self._video_caps.get(key)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(key)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {path}")
            self._video_caps[key] = cap
        return cap

    def _read_camera_frames(self, episode_dir: str, camera_key: str, raw_indices: np.ndarray) -> torch.Tensor:
        path = Path(episode_dir) / self.camera_files[camera_key]
        cap = self._get_cap(path)
        frames = []
        for raw_idx in raw_indices.tolist():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(raw_idx))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Failed to read frame {raw_idx} from {path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))))
        return torch.stack(frames, dim=0).to(torch.uint8)

    def _build_raw_sample(self, episode_idx: int, start: int) -> dict[str, Any]:
        record = self.episode_records[episode_idx]
        cache = self._episode_cache[episode_idx]
        kept = record.kept_indices
        n = int(kept.shape[0])

        obs_logical = start + np.arange(self.num_frames, dtype=np.int64) * self.global_sample_stride
        obs_clipped = np.clip(obs_logical, 0, n - 1)
        obs_raw = kept[obs_clipped]
        state_is_pad = torch.from_numpy(obs_logical >= n)

        target_logical = start + (np.arange(self.num_frames - 1, dtype=np.int64) + 1) * self.global_sample_stride
        target_clipped = np.clip(target_logical, 0, n - 1)
        target_raw = kept[target_clipped]
        action_is_pad = torch.from_numpy(target_logical >= n)

        image_logical = obs_logical[[0, -1]] if self.endpoint_frames_only else obs_logical
        image_clipped = np.clip(image_logical, 0, n - 1)
        image_raw = kept[image_clipped]
        image_is_pad = torch.from_numpy(image_logical >= n)

        states = cache.states16[obs_raw]
        actions = cache.states16[target_raw]
        images = {
            key: self._read_camera_frames(record.episode_dir, key, image_raw)
            for key in self.active_camera_keys
        }
        task = self.override_instruction or record.instruction
        return {
            "idx": int(episode_idx),
            "dataset_name": record.dataset_name,
            "task": task,
            "instruction": task,
            "action": self._split_fields(actions, self.action_meta, "action"),
            "state": self._split_fields(states, self.state_meta, "state"),
            "images": images,
            "action_is_pad": action_is_pad,
            "state_is_pad": state_is_pad,
            "image_is_pad": image_is_pad,
            "action_dim_is_pad": self._canonical_dim_mask(),
            "state_dim_is_pad": self._canonical_dim_mask(),
            "embodiment": "franka",
        }

    @staticmethod
    def _resize_longest_side(video: torch.Tensor, longest_side: int) -> torch.Tensor:
        height, width = int(video.shape[-2]), int(video.shape[-1])
        scale = float(longest_side) / float(max(height, width))
        size = [max(1, int(round(height * scale))), max(1, int(round(width * scale)))]
        return transforms_F.resize(
            video,
            size=size,
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )

    @staticmethod
    def _pad_height(video: torch.Tensor, target_h: int) -> torch.Tensor:
        pad_h = int(target_h) - int(video.shape[-2])
        if pad_h <= 0:
            return video
        top = pad_h // 2
        bottom = pad_h - top
        return torch.nn.functional.pad(video, (0, 0, top, bottom), value=0.0)

    def _postprocess_video(self, pixel_values: torch.Tensor, image_is_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        video = pixel_values
        if video.ndim == 5:
            if not self.endpoint_frames_only:
                video = video[:, self.video_sample_indices]
            num_cameras, t_video, channels, height, width = video.shape
            del channels, height, width
        else:
            if video.ndim != 4:
                raise ValueError(f"Expected video [T,C,H,W] or [N,T,C,H,W], got {tuple(video.shape)}")
            if not self.endpoint_frames_only:
                video = video[self.video_sample_indices]
            video = video.unsqueeze(0)
            num_cameras, t_video = 1, video.shape[1]
        if not self.endpoint_frames_only:
            image_is_pad = image_is_pad[self.video_sample_indices]

        if self.video_augmentation is not None:
            video = self.video_augmentation(video)

        if num_cameras > 1:
            resized = [
                self._resize_longest_side(video[i], self.video_resize_longest_side)
                for i in range(num_cameras)
            ]
            if self.concat_multi_camera == "horizontal":
                max_h = max(int(v.shape[-2]) for v in resized)
                video = torch.cat([self._pad_height(v, max_h) for v in resized], dim=-1)
            elif self.concat_multi_camera == "vertical":
                max_w = max(int(v.shape[-1]) for v in resized)
                padded = [
                    torch.nn.functional.pad(v, (0, max_w - int(v.shape[-1]), 0, 0), value=0.0)
                    for v in resized
                ]
                video = torch.cat(padded, dim=-2)
            else:
                raise ValueError("Franka raw dataset supports concat_multi_camera='horizontal' or 'vertical'.")
        else:
            video = self._resize_longest_side(video.squeeze(0), self.video_resize_longest_side)

        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        video = video.permute(1, 0, 2, 3)  # [C,T,H,W]
        if video.shape[1] != t_video:
            raise RuntimeError("Video temporal dimension changed during spatial transforms.")
        return video, image_is_pad

    def _to_training_sample(self, raw_sample: dict[str, Any]) -> dict[str, Any]:
        if self.processor is None:
            raise ValueError("FrankaRawRobotVideoDataset requires a processor for training output.")
        sample = self.processor.preprocess(raw_sample)
        video, image_is_pad = self._postprocess_video(sample["pixel_values"], sample["image_is_pad"])
        action = sample["action"]
        proprio = sample["proprio"][:-1, :]
        expected_video_transitions = (self.num_frames - 1) // self.action_video_freq_ratio
        if self.endpoint_frames_only:
            expected_video_transitions = max(expected_video_transitions, 1)
        else:
            expected_video_transitions = video.shape[1] - 1
        if action.shape[0] % expected_video_transitions != 0:
            raise ValueError(
                f"`action` horizon must be divisible by video transitions, "
                f"got {action.shape[0]} and {expected_video_transitions}"
            )
        task = self.override_instruction or sample["instruction"]
        instruction = DEFAULT_PROMPT.format(task=task)
        data = {
            "idx": sample["idx"],
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "instruction": instruction,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
            "action_dim_is_pad": sample["action_dim_is_pad"],
            "proprio_dim_is_pad": sample["proprio_dim_is_pad"],
            "embodiment": sample.get("embodiment", "franka"),
        }
        if self.require_text_cache:
            context, context_mask = self._get_cached_text_context(instruction)
            context[~context_mask] = 0.0
            data["context"] = context
            data["context_mask"] = torch.ones_like(context_mask)
        if self.qwen_text_cache_dir is not None:
            text_hidden_states, text_attention_mask = self._get_cached_qwen_context(instruction)
            data["text_hidden_states"] = text_hidden_states
            data["text_attention_mask"] = text_attention_mask
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(
            self.text_embedding_cache_dir,
            f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt",
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Missing text embedding cache: {cache_path}")
        payload = torch.load(cache_path, map_location="cpu")
        return payload["context"], payload["mask"].bool()

    def _get_cached_qwen_context(self, prompt: str):
        if self.qwen_text_cache_dir is None:
            raise ValueError("qwen_text_cache_dir is not set.")
        suffix_by_format = {
            "qwen2_5_vl": "qwen2_5_vl",
            "qwen3_flux2": "qwen3_flux2",
            "sana_gemma": "sana_gemma",
        }
        if self.qwen_text_cache_format not in suffix_by_format:
            raise ValueError(
                f"Unsupported qwen_text_cache_format={self.qwen_text_cache_format!r}; "
                f"expected one of {sorted(suffix_by_format)}."
            )
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(
            self.qwen_text_cache_dir,
            f"{hashed}.{suffix_by_format[self.qwen_text_cache_format]}_len{self.qwen_context_len}.pt",
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Missing Qwen text embedding cache: {cache_path}")
        payload = torch.load(cache_path, map_location="cpu")
        return payload["text_hidden_states"], payload["text_attention_mask"].bool()

    def _get_episode_data(self, episode_idx: int, action_size: int) -> dict[str, Any]:
        record = self.episode_records[episode_idx]
        cache = self._episode_cache[episode_idx]
        kept = record.kept_indices
        states = torch.from_numpy(cache.states16[kept]).float()
        n = states.shape[0]
        base = torch.arange(n).unsqueeze(1)
        offsets = (torch.arange(action_size).unsqueeze(0) + 1) * self.global_sample_stride
        target_idx = torch.clamp(base + offsets, 0, n - 1)
        action_chunks = states[target_idx]
        return {
            "state": {"default": states.unsqueeze(1)},
            "action": {"default": action_chunks},
            "state_dim_is_pad": self._canonical_dim_mask(),
            "action_dim_is_pad": self._canonical_dim_mask(),
            "embodiment": "franka",
        }

    @staticmethod
    def _masked_episode_stats(x: torch.Tensor, dim_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        _, steps, dim = x.shape
        valid = ~dim_mask.to(device=x.device)
        step_template = torch.zeros((steps, dim), dtype=x.dtype, device=x.device)
        global_template = torch.zeros((dim,), dtype=x.dtype, device=x.device)
        out = {
            "stepwise_min": step_template.clone(),
            "stepwise_max": step_template.clone(),
            "stepwise_mean": step_template.clone(),
            "stepwise_var": step_template.clone(),
            "stepwise_q01": step_template.clone(),
            "stepwise_q99": step_template.clone(),
            "global_min": global_template.clone(),
            "global_max": global_template.clone(),
            "global_mean": global_template.clone(),
            "global_var": global_template.clone(),
            "global_q01": global_template.clone(),
            "global_q99": global_template.clone(),
        }
        if not bool(valid.any().item()):
            return out
        xv = x[..., valid]
        out["stepwise_min"][:, valid] = xv.amin(0)
        out["stepwise_max"][:, valid] = xv.amax(0)
        out["stepwise_mean"][:, valid] = xv.mean(0)
        out["stepwise_var"][:, valid] = xv.var(0)
        out["stepwise_q01"][:, valid] = torch.quantile(xv, 0.01, dim=0, keepdim=False)
        out["stepwise_q99"][:, valid] = torch.quantile(xv, 0.99, dim=0, keepdim=False)
        flat = xv.reshape(-1, xv.shape[-1])
        out["global_min"][valid] = xv.amin((0, 1))
        out["global_max"][valid] = xv.amax((0, 1))
        out["global_mean"][valid] = xv.mean((0, 1))
        out["global_var"][valid] = xv.var((0, 1))
        out["global_q01"][valid] = torch.quantile(flat, 0.01, dim=0, keepdim=False)
        out["global_q99"][valid] = torch.quantile(flat, 0.99, dim=0, keepdim=False)
        return out

    @staticmethod
    def _merge_episode_stats(stat_lists: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
        means = torch.stack(stat_lists["global_mean"])
        vars_ = torch.stack(stat_lists["global_var"])
        global_mean = means.mean(0)
        global_std = (vars_ + (means - global_mean) ** 2).mean(0).sqrt()
        step_means = torch.stack(stat_lists["stepwise_mean"])
        step_vars = torch.stack(stat_lists["stepwise_var"])
        stepwise_mean = step_means.mean(0)
        stepwise_std = (step_vars + (step_means - stepwise_mean) ** 2).mean(0).sqrt()
        return {
            "stepwise_min": torch.stack(stat_lists["stepwise_min"]).amin(0),
            "stepwise_max": torch.stack(stat_lists["stepwise_max"]).amax(0),
            "stepwise_mean": stepwise_mean,
            "stepwise_std": stepwise_std,
            "stepwise_q01": torch.stack(stat_lists["stepwise_q01"]).amin(0),
            "stepwise_q99": torch.stack(stat_lists["stepwise_q99"]).amax(0),
            "global_min": torch.stack(stat_lists["global_min"]).amin(0),
            "global_max": torch.stack(stat_lists["global_max"]).amax(0),
            "global_mean": global_mean,
            "global_std": global_std,
            "global_q01": torch.stack(stat_lists["global_q01"]).amin(0),
            "global_q99": torch.stack(stat_lists["global_q99"]).amax(0),
        }

    def get_dataset_stats(self, preprocessor: BaseProcessor) -> dict[str, Any]:
        store = {"state": {"default": {}}, "action": {"default": {}}}
        state_lists: dict[str, list[torch.Tensor]] = {}
        action_lists: dict[str, list[torch.Tensor]] = {}
        total_steps = 0
        for episode_idx in range(len(self.episode_records)):
            batch = self._get_episode_data(episode_idx, self.num_frames - 1)
            batch = preprocessor.action_state_transform(batch)
            state_stats = self._masked_episode_stats(
                batch["state"]["default"],
                torch.as_tensor(batch["state_dim_is_pad"], dtype=torch.bool),
            )
            action_stats = self._masked_episode_stats(
                batch["action"]["default"],
                torch.as_tensor(batch["action_dim_is_pad"], dtype=torch.bool),
            )
            for name, value in state_stats.items():
                state_lists.setdefault(name, []).append(value)
            for name, value in action_stats.items():
                action_lists.setdefault(name, []).append(value)
            total_steps += int(self.episode_records[episode_idx].num_steps)
        store["state"]["default"] = self._merge_episode_stats(state_lists)
        store["action"]["default"] = self._merge_episode_stats(action_lists)
        store["num_episodes"] = len(self.episode_records)
        store["num_transition"] = total_steps
        return store

    def _initialize_processor(self, processor, pretrained_norm_stats: Optional[str]) -> None:
        if isinstance(processor, DictConfig):
            processor = instantiate(processor)
        if not pretrained_norm_stats:
            if not self.is_training_set:
                raise ValueError("pretrained_norm_stats must be provided for validation/test sets.")
            if PartialState().is_main_process:
                logger.info("Calculating Franka raw dataset stats for normalization...")
                dataset_stats = self.get_dataset_stats(processor)
                save_dataset_stats_to_json(dataset_stats, os.path.join(misc.get_work_dir(), "dataset_stats.json"))
            else:
                dataset_stats = None
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                obj_list = [dataset_stats]
                torch.distributed.broadcast_object_list(obj_list, src=0)
                dataset_stats = obj_list[0]
        else:
            dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
            logger.info("Using dataset stats: %s", pretrained_norm_stats)
        processor.set_normalizer_from_stats(dataset_stats)
        processor.train() if self.is_training_set else processor.eval()
        self.processor = processor

    def _get(self, idx: int) -> dict[str, Any]:
        cur_idx = int(idx)
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            episode_idx, start = self._idx_to_episode_start(cur_idx)
            raw_sample = self._build_raw_sample(episode_idx, start)
            sample = self._to_training_sample(raw_sample)
            if not self.skip_padding_as_possible:
                break
            has_pad = (
                bool(sample["action_is_pad"].any().item())
                or bool(sample["image_is_pad"].any().item())
                or bool(sample["proprio_is_pad"].any().item())
            )
            if not has_pad or attempt >= self.max_padding_retry:
                break
            cur_idx = int(np.random.randint(len(self)))
        self._mem_trim.tick()
        return sample

    def __getitem__(self, idx: int) -> dict[str, Any]:
        try:
            return self._get(idx)
        except Exception as exc:
            if not self.allow_random_getitem_fallback:
                raise
            logger.warning("Error processing Franka raw sample idx=%s: %s", idx, exc)
            print(traceback.format_exc())
            return self._get(int(np.random.randint(len(self))))
