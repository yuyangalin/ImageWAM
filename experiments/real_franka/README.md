# Real-World Franka Training & Deployment (FLUX.2 ImageWAM)

This folder provides sample code for fine-tuning and deploying a **FLUX.2 ImageWAM (16D EE layout)** policy on a real Franka Emika Panda robot with Intel RealSense cameras, without depending on LeRobot.

## 1. Raw Dataset Format

`FrankaRawRobotVideoDataset` (`src/imagewam/datasets/franka/franka_raw_video_dataset.py`) reads raw episodes directly from `${FRANKA_RAW_DATASET_DIR}`. Each episode directory is expected to contain:

```text
<FRANKA_RAW_DATASET_DIR>/
└── <episode_dir>/
    ├── record_data_motion.pkl          # Pickle with `robot_states` (4x4 `O_T_EE`) and `actions`
    ├── <wrist_serial>_color.avi        # Wrist camera RGB stream
    └── <high_serial>_color.avi         # Third-person / high camera RGB stream
```

Single-arm Franka poses (`[x, y, z, qx, qy, qz, qw, gripper]`) are placed in the first 8 dimensions of the 16D InternData-A1 EE layout, with the remaining 8 right-arm dimensions masked out.

Set your camera filenames in `configs/data/franka_raw_ee16_flux2.yaml` or via environment variables:

```bash
export FRANKA_WRIST_CAMERA_FILE="<wrist_serial>_color.avi"
export FRANKA_HIGH_CAMERA_FILE="<high_serial>_color.avi"
```

## 2. Fine-Tuning

We recommend fine-tuning from the released InternData-A1 16D pretrained checkpoint (`yuyangalin/ImageWAM-FLUX.2-4B-InternData-A1-EE`):

```bash
export FRANKA_RAW_DATASET_DIR=/path/to/franka_raw_episodes
export FRANKA_OVERRIDE_INSTRUCTION="Pick up the object and place it in the target area."
export PRETRAIN_CHECKPOINT=/path/to/imagewam-interndata-a1-ee/checkpoint.pt

# Also ensure FLUX2_SRC, FLUX2_MODEL_PATH, and FLUX2_AE_MODEL_PATH are exported (or in .env.local).
GPU_PER_NODE=8 \
PRECOMPUTE_QWEN3_CACHE=true \
bash scripts/flux2/run_train_flux2_franka_raw_ee16.sh
```

Leave `PRETRAIN_CHECKPOINT` unset if you want to train without loading the pretrained EE16 checkpoint.

## 3. Real-Robot Deployment

### Hardware Dependencies

In addition to the standard ImageWAM FLUX.2 environment (`uv sync --python 3.11 --extra shared` + `transformers==4.56.1`), real-robot execution requires hardware packages installed on the control workstation:

- `panda-py` (with `libfranka` / FCI enabled on your Franka controller)
- `pyrealsense2`
- `opencv-python` and `scipy`

### Running the Policy

Configure your Franka Desk credentials and RealSense camera serials via environment variables (or CLI flags):

```bash
export FRANKA_HOST="172.16.0.2"
export FRANKA_USER="<your_franka_desk_username>"
export FRANKA_PASSWORD="<your_franka_desk_password>"
export FRANKA_CAMERA_IDS="<wrist_serial>,<high_serial>"

export FLUX2_SRC="$(pwd)/third_party/flux2"
export FLUX2_MODEL_PATH="/path/to/flux-2-klein-base-4b.safetensors"
export FLUX2_AE_MODEL_PATH="/path/to/ae.safetensors"

python experiments/real_franka/deploy_imagewam.py \
  --checkpoint /path/to/checkpoints/weights/step_xxxxxx.pt \
  --dataset-stats /path/to/run/dataset_stats.json \
  --instruction "Pick up the object and place it in the target area." \
  --wrist-camera-idx 0 \
  --high-camera-idx 1 \
  --num-inference-steps 10 \
  --replan-steps 6 \
  --frequency 15
```

Pass `--dry-run` first to verify camera streaming, proprioception normalization, and model inference without sending motion commands to `RobotEnvironment.step`.
