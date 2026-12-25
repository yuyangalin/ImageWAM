# Author: Alice Lin <alice@alicelab.uk>
# experiments/real_franka/robot_env.py
import logging
import os
import time
from typing import Optional, Sequence

import cv2
import numpy as np
import panda_py
import pyrealsense2 as rs
from panda_py import controllers, libfranka
from scipy.spatial.transform import Rotation as R

logging.basicConfig(level=logging.INFO)

DEFAULT_FRANKA_HOST = "172.16.0.2"


def _6d_to_pose(pose6d, degrees: bool = False):
    pose = np.eye(4)
    pose[:3, 3] = pose6d[:3]
    pose[:3, :3] = R.from_euler("xyz", pose6d[3:6], degrees=degrees).as_matrix()
    return pose


def pose_to_6d(pose, degrees: bool = False):
    pose6d = np.zeros(6)
    pose6d[:3] = pose[:3, 3]
    pose6d[3:6] = R.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=degrees)
    return pose6d


def compute_pose_from_delta(cur_pose, rel_action):
    last2world = _6d_to_pose(cur_pose)
    cur2last = _6d_to_pose(rel_action)
    cur2world = last2world @ cur2last
    target_pose = pose_to_6d(cur2world)
    return target_pose


def rot_mat_to_euler_angle(mat):
    """Convert rotation matrix to euler angles (xyz order, radians)."""
    return R.from_matrix(mat).as_euler("xyz", degrees=False)


class RobotEnvironment:
    """Wrapper for real-world Franka control and RealSense observation reading."""

    def __init__(
        self,
        camera_ids: Sequence[str],
        frequency: int = 15,
        hostname: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        wrist_camera_id: Optional[str] = None,
        wrist_exposure: Optional[float] = 130.0,
    ):
        """Initialize the Franka robot and RealSense cameras.

        Args:
            camera_ids: Ordered list of RealSense camera serial numbers.
            frequency: Control frequency in Hz.
            hostname: Franka Desk / FCI IP address (defaults to ``FRANKA_HOST`` or ``172.16.0.2``).
            username: Franka Desk username (defaults to ``FRANKA_USER``).
            password: Franka Desk password (defaults to ``FRANKA_PASSWORD``).
            wrist_camera_id: Optional RealSense serial to set fixed exposure on.
            wrist_exposure: Fixed exposure value for ``wrist_camera_id`` (``None`` keeps auto-exposure).
        """
        self.camera_ids = [str(cid) for cid in camera_ids]
        if not self.camera_ids:
            raise ValueError("`camera_ids` must contain at least one RealSense camera serial.")
        self.frequency = int(frequency)
        self.wrist_camera_id = str(wrist_camera_id) if wrist_camera_id is not None else None
        self.wrist_exposure = wrist_exposure
        self.pipelines = []
        self.aligns = []

        resolved_host = hostname or os.environ.get("FRANKA_HOST") or DEFAULT_FRANKA_HOST
        resolved_user = username or os.environ.get("FRANKA_USER")
        resolved_password = password or os.environ.get("FRANKA_PASSWORD")
        if not resolved_user or not resolved_password:
            raise ValueError(
                "Franka Desk credentials are required. Pass --robot-user/--robot-password "
                "or set FRANKA_USER and FRANKA_PASSWORD in your environment."
            )

        # Initialize Franka robot
        self.desk = panda_py.Desk(
            hostname=resolved_host,
            username=resolved_user,
            password=resolved_password,
        )
        self.desk.take_control(force=True)
        self.desk.activate_fci()
        self.panda = panda_py.Panda(hostname=resolved_host)
        self.gripper = libfranka.Gripper(franka_address=resolved_host)

        # Move to initial pose
        self.homing_custom()

        # Initialize cameras
        self._init_cameras()
        self.desk.unlock()

        # Initialize controller
        self.ctrl = controllers.CartesianImpedance()

        # Start controller
        self.panda.start_controller(self.ctrl)
        self.control_context = None

        # Track gripper state: 1.0 = open, -1.0 = closed
        self.current_gripper_state = np.array([1.0])

    def _init_cameras(self):
        """Initialize RealSense camera pipelines."""
        ctx = rs.context()
        devices = ctx.query_devices()
        for dev in devices:
            dev.hardware_reset()

        time.sleep(2)

        try:
            for cam_id in self.camera_ids:
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(cam_id)
                config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                profile = pipeline.start(config)

                if self.wrist_camera_id is not None and cam_id == self.wrist_camera_id and self.wrist_exposure is not None:
                    device = profile.get_device()
                    color_sensor = device.first_color_sensor()
                    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
                    color_sensor.set_option(rs.option.exposure, float(self.wrist_exposure))

                self.pipelines.append(pipeline)
                self.aligns.append(rs.align(rs.stream.color))
        except Exception as e:
            logging.error("Camera initialization failed: %s", e)
            raise

    def get_robot_state(self):
        """Read current end-effector pose and gripper state."""
        robot_state = self.panda.get_state()

        O_T_EE = np.array(robot_state.O_T_EE).reshape(4, 4).T
        ee_pos = O_T_EE[:3, 3]
        ee_rot_mat = O_T_EE[:3, :3]
        ee_euler = rot_mat_to_euler_angle(ee_rot_mat)

        pose6d = np.concatenate([ee_pos, ee_euler])

        gripper_state = self.gripper.read_once()
        gripper_width = gripper_state.width
        gripper_open_state = np.array([1.0]) if gripper_width > 0.07 else np.array([-1.0])
        gripper_position = np.array([gripper_width])
        self.current_gripper_state = gripper_open_state

        return {
            "pose": O_T_EE,
            "pose6d": pose6d,
            "gripper_open_state": gripper_open_state,
            "gripper_position": gripper_position,
            "full_state": robot_state,
        }

    def get_color_images(self):
        """Read RGB color frames from all configured RealSense pipelines."""
        color_images = []
        for i, pipeline in enumerate(self.pipelines):
            frames = pipeline.wait_for_frames()
            aligned_frames = self.aligns[i].process(frames)
            color_frame = aligned_frames.get_color_frame()

            if not color_frame:
                raise ValueError("Failed to get color frame")

            color_image = np.asanyarray(color_frame.get_data()).copy()
            color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            color_images.append(color_image)

        return color_images

    def step(self, target_pose_6d, target_gripper, speed_factor: float = 1.0):
        """Execute a Cartesian target pose and binary gripper command."""
        del speed_factor
        target_pose = _6d_to_pose(target_pose_6d)
        target_pos = target_pose[:3, 3]
        target_ori = R.from_matrix(target_pose[:3, :3]).as_quat()
        target_ori = np.array([target_ori[0], target_ori[1], target_ori[2], target_ori[3]])

        while not self.control_context.ok():
            pass
        try:
            logging.debug("target_pos: %s", target_pos.round(4))
            target_pos[2] = 0.03 if target_pos[2] < 0.03 else target_pos[2]
            self.ctrl.set_control(target_pos, target_ori)

            target_gripper_state = 1.0 if target_gripper > 0 else -1.0
            current_gripper_state_value = self.current_gripper_state[0]

            if abs(target_gripper_state - current_gripper_state_value) > 0.5:
                if target_gripper_state > 0:
                    logging.info(
                        "Gripper state change: %s -> %s (Opening gripper)",
                        current_gripper_state_value,
                        target_gripper_state,
                    )
                    self.gripper.move(width=0.08, speed=0.035)
                    self.current_gripper_state = np.array([1.0])
                else:
                    logging.info(
                        "Gripper state change: %s -> %s (Closing gripper)",
                        current_gripper_state_value,
                        target_gripper_state,
                    )
                    self.gripper.grasp(
                        width=0.04,
                        speed=0.03,
                        force=30,
                        epsilon_inner=0.04,
                        epsilon_outer=0.04,
                    )
                    self.current_gripper_state = np.array([-1.0])
        except Exception as e:
            logging.error("Step execution failed: %s", e)
            raise RuntimeError("Step execution failed") from e

    def homing_custom(self):
        """Move to custom initial pose and open gripper."""
        self.panda.move_to_joint_position(
            [-np.pi / 6, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, np.pi / 4]
        )
        self.gripper.move(width=0.08, speed=0.035)

    def homing_init(self):
        """Move to default home pose and open gripper."""
        self.panda.move_to_joint_position(
            [0.0, -0.78539816, 0.0, -2.35619449, 0.0, 1.57079633, 0.78539816]
        )
        self.gripper.move(width=0.08, speed=0.035)

    def start_control_context(self, frequency: int = 15, max_runtime: int = 10000):
        """Start the real-time control context."""
        if self.control_context is None:
            self.control_context = self.panda.create_context(
                frequency=frequency,
                max_runtime=max_runtime,
            )
            self.control_context.__enter__()

    def stop_control_context(self):
        """Stop the real-time control context."""
        if self.control_context is not None:
            self.control_context.__exit__(None, None, None)
            self.control_context = None

    def cleanup(self):
        """Stop cameras and return robot to home pose."""
        try:
            self.stop_control_context()

            for pipeline in self.pipelines:
                try:
                    pipeline.stop()
                except Exception as e:
                    logging.warning("Failed to stop pipeline: %s", e)
            self.pipelines.clear()

            try:
                self.homing_init()
                logging.info("Robot returned to home position")
            except Exception as e:
                logging.error("Failed to return to home position: %s", e)
        except Exception as e:
            logging.error("Cleanup failed: %s", e)

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    raw_ids = os.environ.get("FRANKA_CAMERA_IDS", "")
    camera_ids = [item.strip() for item in raw_ids.split(",") if item.strip()]
    if not camera_ids:
        raise SystemExit("Set FRANKA_CAMERA_IDS (comma-separated RealSense serials) to run this smoke test.")
    robot_env = RobotEnvironment(camera_ids=camera_ids, frequency=15)
    robot_env.homing_init()
