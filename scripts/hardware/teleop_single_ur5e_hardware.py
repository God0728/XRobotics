import threading
import time
import tyro

from xrobotoolkit_teleop.common.xr_client import XrClient
from xrobotoolkit_teleop.hardware.single_arm_ur_controller import SingleArmURController
from xrobotoolkit_teleop.hardware.dynamixel_head_controller import (
    DynamixelHeadController,
)


def main(
    reset: bool = False,
    visualize_placo: bool = False,
):
    """
    Run head + single arm teleoperation control (left arm only).
    
    Args:
        reset: whether to run reset procedure for the arm
        visualize_placo: enable Placo visualization in meshcat
    """
    
    # XR Input
    xr_client = XrClient()
    msg = xr_client.get_pose_by_name("left_controller")
    print("-----",xr_client.get_button_state_by_name("A"))
    print("Left hand tracking data received.",msg)
    # Head controller (dynamixel)
    #head_controller = DynamixelHeadController(xr_client)

    # Single UR5e arm controller (left arm)
    arm_controller = SingleArmURController(
        xr_client,
        visualize_placo=visualize_placo
    )

    if reset:
        print("Reset flag detected. Running arm reset...")
        try:
            arm_controller.reset()
            print("Reset completed.")
        except Exception as e:
            print(f"Error in reset: {e}")
        return

    print("Starting normal teleoperation...")
    arm_controller.calc_target_joint_position()

    # Shared exit signal
    stop_signal = threading.Event()

    # Threads
    # head_thread = threading.Thread(
    #     target=head_controller.run_thread,
    #     args=(stop_signal,),
    # )
    left_arm_thread = threading.Thread(
        target=arm_controller.run_left_controller_thread,
        args=(stop_signal,),
    )
    ik_thread = threading.Thread(
        target=arm_controller.run_ik_thread,
        args=(stop_signal,),
    )

    # Start threads
    #head_thread.start()
    left_arm_thread.start()
    ik_thread.start()

    # Main loop (wait for Ctrl+C)
    try:
        while not stop_signal.is_set():
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("KeyboardInterrupt received, stopping...")
        stop_signal.set()

    # Join threads
    #head_thread.join()
    left_arm_thread.join()
    ik_thread.join()

    # Cleanup
    #head_controller.close()
    arm_controller.close()
    print("Teleoperation stopped and all controllers disconnected.")


if __name__ == "__main__":
    tyro.cli(main)