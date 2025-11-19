import os
import threading
import time
import webbrowser

import meshcat.transformations as tf
import numpy as np
import placo
from placo_utils.visualization import (
    frame_viz,
    robot_frame_viz,
    robot_viz,
)

from xrobotoolkit_teleop.common.xr_client import XrClient
from xrobotoolkit_teleop.hardware.interface.universal_robots import (
    CONTROLLER_DEADZONE,
    GRIPPER_FORCE,
    GRIPPER_SPEED,
    LEFT_INITIAL_JOINT_DEG,
    LEFT_ROBOT_IP,
    LOOKAHEAD_TIME,
    MAX_ACCELERATION,
    MAX_VELOCITY,
    SERVO_GAIN,
    SERVO_TIME,
    URController,
)
from xrobotoolkit_teleop.utils.geometry import (
    R_HEADSET_TO_WORLD,
    apply_delta_pose,
    quat_diff_as_angle_axis,
)
from xrobotoolkit_teleop.utils.parallel_gripper_utils import (
    calc_parallel_gripper_position,
)
from xrobotoolkit_teleop.utils.path_utils import ASSET_PATH

DEFAULT_SINGLE_ARM_URDF_PATH = os.path.join(
    ASSET_PATH, "universal_robots_ur5e/ur5e.urdf"
)
DEFAULT_SCALE_FACTOR = 0.8

DEFAULT_MANIPULATOR_CONFIG = {
    "left_arm": {
        "link_name": "tool0",
        "pose_source": "left_controller",
        "control_trigger": "left_grip",
        "gripper_trigger": "left_trigger",
    }
}


class SingleArmURController:
    def __init__(
        self,
        xr_client: XrClient,
        robot_urdf_path: str = DEFAULT_SINGLE_ARM_URDF_PATH,
        manipulator_config: dict = DEFAULT_MANIPULATOR_CONFIG,
        left_robot_ip: str = LEFT_ROBOT_IP,
        left_initial_joint_deg: np.ndarray = LEFT_INITIAL_JOINT_DEG,
        max_velocity: float = MAX_VELOCITY,
        max_acceleration: float = MAX_ACCELERATION,
        servo_time: float = SERVO_TIME,
        lookahead_time: float = LOOKAHEAD_TIME,
        servo_gain: float = SERVO_GAIN,
        gripper_force: float = GRIPPER_FORCE,
        gripper_speed: float = GRIPPER_SPEED,
        R_headset_world: np.ndarray = R_HEADSET_TO_WORLD,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        visualize_placo: bool = True,
    ):
        self.xr_client = xr_client
        self.robot_urdf_path = robot_urdf_path
        self.R_headset_world = R_headset_world
        self.scale_factor = scale_factor
        self.visualize_placo = visualize_placo

        # Only LEFT arm controller
        self.left_controller = URController(
            robot_ip=left_robot_ip,
            initial_joint_positions=np.deg2rad(left_initial_joint_deg),
            max_velocity=max_velocity,
            max_acceleration=max_acceleration,
            servo_time=servo_time,
            lookahead_time=lookahead_time,
            servo_gain=servo_gain,
            gripper_force=gripper_force,
            gripper_speed=gripper_speed,
        )

        # Placo IK setup
        self.placo_robot = placo.RobotWrapper(self.robot_urdf_path)
        self.solver = placo.KinematicsSolver(self.placo_robot)
        self.solver.dt = servo_time
        self.solver.mask_fbase(True)
        self.solver.add_kinetic_energy_regularization_task(1e-6)

        self.manipulator_config = manipulator_config

        # IK task setup
        self.effector_task = {}
        self.init_ee_xyz = {}
        self.init_ee_quat = {}
        self.init_controller_xyz = {}
        self.init_controller_quat = {}

        for name, config in self.manipulator_config.items():
            initial_pose = np.eye(4)
            self.effector_task[name] = self.solver.add_frame_task(
                config["link_name"], initial_pose
            )
            self.effector_task[name].configure(f"{name}_frame", "soft", 1.0)

            manipulability = self.solver.add_manipulability_task(
                config["link_name"], "both", 1.0
            )
            manipulability.configure(f"{name}_manipulability", "soft", 5e-2)

            self.init_ee_xyz[name] = np.array([0, 0, 0])
            self.init_ee_quat[name] = np.array([1, 0, 0, 0])
            print(f"在这里初始化过了: {name}")
            self.init_controller_xyz[name] = None
            self.init_controller_quat[name] = None

        # Initialize left arm q in placo
        left_q_init = self.left_controller.get_current_joint_positions()
        self.left_gripper_pos = self.left_controller.gripper.get_open_position()
        # base (7) + left (6)
        self.placo_robot.state.q[7:13] = left_q_init
        self.target_left_q = left_q_init.copy()

        # Placo visualization
        if self.visualize_placo:
            self.placo_robot.update_kinematics()
            self.placo_vis = robot_viz(self.placo_robot)

            time.sleep(0.5)
            meshcat_url = self.placo_vis.viewer.url()
            print(f"Opening meshcat at: {meshcat_url}")
            webbrowser.open(meshcat_url)

            self.placo_vis.display(self.placo_robot.state.q)
            for name, config in self.manipulator_config.items():
                robot_frame_viz(self.placo_robot, config["link_name"])
                frame_viz(
                    f"vis_target_{name}",
                    self.effector_task[name].T_world_frame,
                )

    # XR pose processing
    def _process_xr_pose(self, xr_pose, arm_name):
        controller_xyz = np.array([xr_pose[0], xr_pose[1], xr_pose[2]])
        controller_quat = np.array([xr_pose[6], xr_pose[3], xr_pose[4], xr_pose[5]])

        controller_xyz = self.R_headset_world @ controller_xyz
        R_transform = np.eye(4)
        R_transform[:3, :3] = self.R_headset_world
        R_quat = tf.quaternion_from_matrix(R_transform)
        controller_quat = tf.quaternion_multiply(
            tf.quaternion_multiply(R_quat, controller_quat),
            tf.quaternion_conjugate(R_quat),
        )

        if self.init_controller_xyz[arm_name] is None:
            self.init_controller_xyz[arm_name] = controller_xyz.copy()
            self.init_controller_quat[arm_name] = controller_quat.copy()
            return np.zeros(3), np.zeros(3)

        delta_xyz = (controller_xyz - self.init_controller_xyz[arm_name]) * self.scale_factor
        delta_rot = quat_diff_as_angle_axis(
            self.init_controller_quat[arm_name], controller_quat
        )
        return delta_xyz, delta_rot

    # IK calculation
    def calc_target_joint_position(self):
        current_q_left = self.left_controller.get_current_joint_positions()
        print(f"Current left joint positions: {np.rad2deg(current_q_left)}")
        self.placo_robot.state.q[7:13] = current_q_left
        self.placo_robot.update_kinematics()

        for arm_name, config in self.manipulator_config.items():
            xr_grip_val = self.xr_client.get_key_value_by_name(config["control_trigger"])
            print(f"{arm_name} control trigger value: {xr_grip_val}")
            active = xr_grip_val > (1.0 - CONTROLLER_DEADZONE)
            trigger_val = self.xr_client.get_key_value_by_name(config["gripper_trigger"])
            print(f"{arm_name} gripper trigger value: {trigger_val}")

            self.left_gripper_pos = int(
                calc_parallel_gripper_position(
                    self.left_controller.gripper.get_open_position(),
                    self.left_controller.gripper.get_closed_position(),
                    trigger_val,
                )
            )

            if active:
                print(f"trigger is active")
                print(f"self init ee: {self.init_ee_xyz[arm_name]}")
                if self.init_ee_xyz[arm_name] is None:
                    print("self init ee is none")
                    T_current = self.placo_robot.get_T_world_frame(config["link_name"])
                    print(f"Current end-effector pose:\n{T_current}")
                    self.init_ee_xyz[arm_name] = T_current[:3, 3].copy()
                    self.init_ee_quat[arm_name] = tf.quaternion_from_matrix(T_current)
                    print(f"{arm_name} activated")

                xr_pose = self.xr_client.get_pose_by_name(config["pose_source"])
                delta_xyz, delta_rot = self._process_xr_pose(xr_pose, arm_name)
                target_xyz, target_quat = apply_delta_pose(
                    self.init_ee_xyz[arm_name],
                    self.init_ee_quat[arm_name],
                    delta_xyz,
                    delta_rot,
                )

                target_T = tf.quaternion_matrix(target_quat)
                target_T[:3, 3] = target_xyz
                self.effector_task[arm_name].T_world_frame = target_T

            else:
                self.init_ee_xyz[arm_name] = None
                self.init_ee_quat[arm_name] = None
                self.init_controller_xyz[arm_name] = None
                self.init_controller_quat[arm_name] = None

                T_current = self.placo_robot.get_T_world_frame(config["link_name"])
                self.effector_task[arm_name].T_world_frame = T_current

        try:
            self.solver.solve(True)
            self.target_left_q = self.placo_robot.state.q[7:13].copy()

            if self.visualize_placo:
                self.placo_vis.display(self.placo_robot.state.q)
                for name, config in self.manipulator_config.items():
                    robot_frame_viz(self.placo_robot, config["link_name"])
                    frame_viz(
                        f"vis_target_{name}",
                        self.effector_task[name].T_world_frame,
                    )

        except Exception as e:
            print(f"IK error: {e}")

    # Servo + gripper thread
    def run_left_controller_thread(self, stop_event):
        print("Starting left arm control thread...")
        while not stop_event.is_set():
            self.left_controller.servo_joints(self.target_left_q)
            self.left_controller.gripper.move(
                self.left_gripper_pos,
                self.left_controller.gripper_speed,
                self.left_controller.gripper_force,
            )
        self.left_controller.close()

    # IK thread
    def run_ik_thread(self, stop_event):
        print("Starting IK thread...")
        while not stop_event.is_set():
            try:
                start = time.time()
                self.calc_target_joint_position()
                time.sleep(max(0, 0.01 - (time.time() - start)))
            except Exception as e:
                print(f"IK thread error: {e}")

    # Reset
    def reset(self):
        self.left_controller.reset()

    # Close
    def close(self):
        self.left_controller.close()

    def __del__(self):
        self.close()