#!/usr/bin/env python3
"""Deploy a FLUX.2 ImageWAM policy on a real Franka Emika Panda setup.

This script does not depend on LeRobot. It bridges the local
``RobotEnvironment`` API to the ImageWAM model/processor stack used during
Franka raw EE16 fine-tuning.
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.transform import Rotation as R


LOGGER = logging.getLogger("deploy_imagewam")
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
DEFAULT_TASK = "franka_raw_ee16_flux2_klein_4b_base_imagewam"
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _add_project_to_path() -> None:
    for path in (THIS_DIR, PROJECT_ROOT, SRC_ROOT):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {"", "none", "null"}


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {"1", "true", "yes", "y"}:
            return True
        if key in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value!r}")


def _parse_camera_ids(raw: str) -> list[str]:
    camera_ids = [item.strip() for item in raw.split(",") if item.strip()]
    if not camera_ids:
        raise ValueError(
            "No RealSense camera serials provided. Pass --camera-ids or set FRANKA_CAMERA_IDS."
        )
    return camera_ids


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision={mixed_precision!r}; expected no, fp16, or bf16."
        )
    return key


def _mixed_precision_to_dtype(mixed_precision: str) -> torch.dtype:
    key = _normalize_mixed_precision(mixed_precision)
    if key == "no":
        return torch.float32
    if key == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_target(target: str):
    module_name, _, attr_name = target.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid Hydra target: {target}")
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)


def _filter_model_cfg_for_target(model_cfg: DictConfig) -> DictConfig:
    model_dict = OmegaConf.to_container(model_cfg, resolve=True)
    if not isinstance(model_dict, dict):
        raise ValueError(f"Model config must resolve to a dict, got {type(model_dict)}")
    target = model_dict.get("_target_")
    if _is_none_like(target):
        return OmegaConf.create(model_dict)
    target_fn = _resolve_target(str(target))
    signature = inspect.signature(target_fn)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return OmegaConf.create(model_dict)
    allowed = {"_target_"}
    allowed.update(
        name
        for name, param in signature.parameters.items()
        if param.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
    )
    return OmegaConf.create({key: value for key, value in model_dict.items() if key in allowed})


def _compose_cfg(task: str) -> DictConfig:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        return compose(config_name="train", overrides=[f"task={task}"])


def _apply_model_paths(cfg: DictConfig, args: argparse.Namespace) -> None:
    if not args.flux2_model_path:
        raise ValueError("Missing FLUX.2 model path. Pass --flux2-model-path or set FLUX2_MODEL_PATH.")
    if not args.flux2_ae_model_path:
        raise ValueError("Missing FLUX.2 AE path. Pass --flux2-ae-model-path or set FLUX2_AE_MODEL_PATH.")
    flux2_src = Path(args.flux2_src).expanduser().resolve()
    cfg.model.flux2_src_path = str(flux2_src)
    cfg.model.flux2_model_path = str(Path(args.flux2_model_path).expanduser().resolve())
    cfg.model.ae_model_path = str(Path(args.flux2_ae_model_path).expanduser().resolve())
    cfg.model.qwen3_model_spec = args.qwen3_model_spec
    cfg.model.qwen_context_len = int(args.qwen_context_len)
    cfg.model.load_text_encoder = True
    cfg.model.action_dit_pretrained_path = None


def _resize_longest_side_rgb(image: np.ndarray, longest_side: int) -> np.ndarray:
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB image, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    scale = float(longest_side) / float(max(height, width))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _pad_height_rgb(image: np.ndarray, target_h: int) -> np.ndarray:
    pad_h = int(target_h) - int(image.shape[0])
    if pad_h <= 0:
        return image
    top = pad_h // 2
    bottom = pad_h - top
    return np.pad(image, ((top, bottom), (0, 0), (0, 0)), mode="constant")


def _horizontal_imagewam_image(
    color_images: list[np.ndarray],
    *,
    wrist_idx: int,
    high_idx: int,
    longest_side: int,
) -> np.ndarray:
    wrist = _resize_longest_side_rgb(color_images[wrist_idx], longest_side)
    high = _resize_longest_side_rgb(color_images[high_idx], longest_side)
    max_h = max(wrist.shape[0], high.shape[0])
    return np.concatenate([_pad_height_rgb(wrist, max_h), _pad_height_rgb(high, max_h)], axis=1)


def _state16_from_robot_env(robot_env: Any) -> np.ndarray:
    state = robot_env.get_robot_state()
    pose = np.asarray(state["pose"], dtype=np.float64)
    quat = R.from_matrix(pose[:3, :3]).as_quat()  # x, y, z, w
    gripper = np.asarray(state["gripper_open_state"], dtype=np.float32).reshape(-1)[0]
    out = np.zeros(16, dtype=np.float32)
    out[:3] = pose[:3, 3].astype(np.float32)
    out[3:7] = quat.astype(np.float32)
    out[7] = float(gripper)
    return out


def _pose6d_from_action16(action16: np.ndarray) -> tuple[np.ndarray, float]:
    left = np.asarray(action16[:8], dtype=np.float32)
    quat = left[3:7]
    pose6d = np.zeros(6, dtype=np.float32)
    pose6d[:3] = left[:3]
    pose6d[3:6] = R.from_quat(quat).as_euler("xyz", degrees=False).astype(np.float32)
    return pose6d, float(left[7])


class ImageWAMFrankaPolicy:
    def __init__(self, args: argparse.Namespace):
        _add_project_to_path()
        from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

        cfg = _compose_cfg(args.task)
        _apply_model_paths(cfg, args)
        model_cfg = _filter_model_cfg_for_target(cfg.model)
        dtype = _mixed_precision_to_dtype(args.mixed_precision)
        device = args.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            LOGGER.warning("CUDA is unavailable; falling back to CPU.")
            device = "cpu"

        self.model = instantiate(model_cfg, model_dtype=dtype, device=device)
        self.model.load_checkpoint(str(Path(args.checkpoint).expanduser().resolve()))
        self.model = self.model.to(device).eval()

        self.processor = instantiate(cfg.data.train.processor).eval()
        stats = load_dataset_stats_from_json(str(Path(args.dataset_stats).expanduser().resolve()))
        self.processor.set_normalizer_from_stats(stats)

        self.device = torch.device(device)
        self.dtype = dtype
        self.instruction = args.instruction
        self.action_horizon = int(args.action_horizon)
        self.replan_steps = int(args.replan_steps)
        self.action_execution_stride = int(args.action_execution_stride)
        self.num_inference_steps = int(args.num_inference_steps)
        self.sigma_shift = args.sigma_shift
        self.seed = args.seed
        self.text_cfg_scale = float(args.text_cfg_scale)
        self.negative_prompt = str(args.negative_prompt)
        self.rand_device = str(args.rand_device)
        self.tiled = bool(args.tiled)
        self.image_longest_side = int(args.image_longest_side)
        self.wrist_camera_idx = int(args.wrist_camera_idx)
        self.high_camera_idx = int(args.high_camera_idx)
        self.dry_run = bool(args.dry_run)
        self.pending_actions: deque[np.ndarray] = deque()
        self.dim_mask = torch.tensor([False] * 8 + [True] * 8, dtype=torch.bool)

    def reset(self) -> None:
        self.pending_actions.clear()

    def _normalize_proprio(self, state16: np.ndarray) -> torch.Tensor:
        key = self.processor.shape_meta["state"][0]["key"]
        batch = {
            "state": {key: torch.as_tensor(state16, dtype=torch.float32).unsqueeze(0)},
            "state_dim_is_pad": self.dim_mask,
            "embodiment": "franka",
        }
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][key].to(device=self.device, dtype=self.dtype)

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        key = self.processor.shape_meta["action"][0]["key"]
        if action.ndim == 2:
            action = action.unsqueeze(0)
        batch = {
            "action": {key: action.to(dtype=torch.float32, device="cpu")},
            "action_dim_is_pad": self.dim_mask,
            "embodiment": "franka",
        }
        batch = self.processor.normalizer.backward(batch)
        return batch["action"][key][0].numpy().astype(np.float32)

    def _build_input_image(self, color_images: list[np.ndarray]) -> torch.Tensor:
        image = _horizontal_imagewam_image(
            color_images,
            wrist_idx=self.wrist_camera_idx,
            high_idx=self.high_camera_idx,
            longest_side=self.image_longest_side,
        )
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(device=self.device, dtype=self.dtype)
        return tensor * (2.0 / 255.0) - 1.0

    def infer_action_chunk(self, robot_env: Any) -> np.ndarray:
        input_image = self._build_input_image(robot_env.get_color_images())
        proprio = self._normalize_proprio(_state16_from_robot_env(robot_env))
        prompt = DEFAULT_PROMPT.format(task=self.instruction)
        infer_kwargs = {
            "prompt": prompt,
            "input_image": input_image,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        if self.seed is not None:
            infer_kwargs["seed"] = self.seed
        infer_params = inspect.signature(self.model.infer_action).parameters
        if "num_video_frames" in infer_params:
            infer_kwargs["num_video_frames"] = 2
        with torch.no_grad():
            pred = self.model.infer_action(**infer_kwargs)
        return self._denormalize_action(pred["action"])

    def _fill_queue(self, robot_env: Any) -> None:
        action_chunk = self.infer_action_chunk(robot_env)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        indices = list(range(self.action_execution_stride - 1, n_exec, self.action_execution_stride))
        if n_exec > 0 and (not indices or indices[-1] != n_exec - 1):
            indices.append(n_exec - 1)
        self.pending_actions.extend(action_chunk[i] for i in indices)

    def step(self, robot_env: Any, speed_factor: float) -> None:
        if not self.pending_actions:
            self._fill_queue(robot_env)
        action = self.pending_actions.popleft()
        pose6d, gripper = _pose6d_from_action16(action)
        LOGGER.info("target pose=%s gripper=%.3f", np.round(pose6d, 4), gripper)
        if not self.dry_run:
            robot_env.step(pose6d, gripper, speed_factor=speed_factor)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="ImageWAM weights checkpoint.")
    parser.add_argument("--dataset-stats", required=True, help="dataset_stats.json from the fine-tuning run.")
    parser.add_argument(
        "--instruction",
        default=os.environ.get(
            "FRANKA_OVERRIDE_INSTRUCTION",
            "Pick up the object and place it in the target area.",
        ),
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mixed-precision", default="bf16")
    parser.add_argument(
        "--flux2-src",
        default=os.environ.get("FLUX2_SRC", str(PROJECT_ROOT / "third_party" / "flux2")),
    )
    parser.add_argument("--flux2-model-path", default=os.environ.get("FLUX2_MODEL_PATH", ""))
    parser.add_argument("--flux2-ae-model-path", default=os.environ.get("FLUX2_AE_MODEL_PATH", ""))
    parser.add_argument("--qwen3-model-spec", default=os.environ.get("FLUX2_QWEN3_MODEL_SPEC", "Qwen/Qwen3-4B"))
    parser.add_argument("--qwen-context-len", type=int, default=128)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=6)
    parser.add_argument("--action-execution-stride", type=int, default=1)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--sigma-shift", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--text-cfg-scale", type=float, default=1.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--rand-device", default="cpu")
    parser.add_argument("--tiled", type=_parse_bool, default=False)
    parser.add_argument("--image-longest-side", type=int, default=320)
    parser.add_argument(
        "--camera-ids",
        default=os.environ.get("FRANKA_CAMERA_IDS", ""),
        help="Comma-separated RealSense camera serials (or set FRANKA_CAMERA_IDS).",
    )
    parser.add_argument(
        "--wrist-camera-idx",
        type=int,
        default=0,
        help="Index of the wrist camera in --camera-ids.",
    )
    parser.add_argument(
        "--high-camera-idx",
        type=int,
        default=1,
        help="Index of the third-person/high camera in --camera-ids.",
    )
    parser.add_argument(
        "--wrist-exposure",
        type=float,
        default=130.0,
        help="Fixed exposure value applied to the wrist camera (set negative to keep auto-exposure).",
    )
    parser.add_argument("--robot-host", default=os.environ.get("FRANKA_HOST", "172.16.0.2"))
    parser.add_argument("--robot-user", default=os.environ.get("FRANKA_USER", ""))
    parser.add_argument("--robot-password", default=os.environ.get("FRANKA_PASSWORD", ""))
    parser.add_argument("--frequency", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--speed-factor", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    camera_ids = _parse_camera_ids(args.camera_ids)
    max_cam_idx = max(args.wrist_camera_idx, args.high_camera_idx)
    if min(args.wrist_camera_idx, args.high_camera_idx) < 0 or max_cam_idx >= len(camera_ids):
        raise ValueError(
            f"Camera indices (wrist={args.wrist_camera_idx}, high={args.high_camera_idx}) "
            f"out of range for {len(camera_ids)} camera_ids."
        )

    _add_project_to_path()
    from robot_env import RobotEnvironment

    policy = ImageWAMFrankaPolicy(args)
    wrist_exposure = None if args.wrist_exposure < 0 else args.wrist_exposure
    robot_env = RobotEnvironment(
        camera_ids=camera_ids,
        frequency=args.frequency,
        hostname=args.robot_host,
        username=args.robot_user,
        password=args.robot_password,
        wrist_camera_id=camera_ids[args.wrist_camera_idx],
        wrist_exposure=wrist_exposure,
    )
    robot_env.start_control_context(frequency=args.frequency, max_runtime=10000)
    policy.reset()
    try:
        for step_idx in range(args.max_steps):
            t0 = time.perf_counter()
            policy.step(robot_env, speed_factor=args.speed_factor)
            LOGGER.info(
                "step=%d elapsed=%.3fs queue=%d",
                step_idx,
                time.perf_counter() - t0,
                len(policy.pending_actions),
            )
    finally:
        robot_env.stop_control_context()
        robot_env.homing_init()


if __name__ == "__main__":
    main()
