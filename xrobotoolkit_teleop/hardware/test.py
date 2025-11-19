import threading
import time
import tyro

from xrobotoolkit_teleop.common.xr_client import XrClient
from xrobotoolkit_teleop.hardware.single_arm_ur_controller import SingleArmURController
from xrobotoolkit_teleop.hardware.dynamixel_head_controller import (
    DynamixelHeadController,
)


def main(
):
    """
    Run head + single arm teleoperation control (left arm only).
    
    Args:
        reset: whether to run reset procedure for the arm
        visualize_placo: enable Placo visualization in meshcat
    """
    
    # XR Input
    xr_client = XrClient()
    while True:
    
        msg = xr_client.get_pose_by_name("left_controller")

        print("Left hand tracking data received.",msg)
        print("-----",xr_client.get_key_value_by_name("left_grip"))
        time.sleep(1)


if __name__ == "__main__":
    tyro.cli(main)