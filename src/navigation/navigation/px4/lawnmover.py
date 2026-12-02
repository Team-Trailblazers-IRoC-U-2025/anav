from typing import Any, TYPE_CHECKING

import os
import numpy as np

from nvblox_msgs.srv import FilePath
from isaac_ros_visual_slam_interfaces.srv import Reset

if TYPE_CHECKING:
    from navigation.px4.offboard_node import OffboardControlNode


class TraverseStage:
    START = 0
    FINDING_ORIGIN = 1
    ORIGIN_ACHIEVED = 2
    FINISHED = 3


class Lawnmover:
    _DEFAULT_CACHE = {
        "iteration": 1,
        "completed": False,
        "reached_right": False,
        "commanded_for_top_1": False,
        "top_1_coord": None,
        "reached_left": False,
        "commanded_for_top_2": False,
        "top_2_coord": None,
    }

    def __init__(
        self,
        # controller: OffboardControlNode,
        controller: "OffboardControlNode",
        cam_h_deg: float = 65.0,
    ) -> None:
        self.controller = controller

        self._cam_h_deg = cam_h_deg

        self._default_vel = [0.6, 0.6, -0.05]  # [vx, vy, vz]
        self._border_threshold = 100  # pixels
        # self._border_threshold = 0.5 # metres
        self._overlap_ratio = 0.5  # 50% overlapping
        self._pos_tolerance = 0.3  # metres
        self._hgt_tolerance = 0.2  # metres

        self._hgt = 3.5  # metres

        self._last_top_traversal_active = False

        self._cache: list[dict[str, Any]] = [self._DEFAULT_CACHE]
        self._STAGE = TraverseStage.START

        self._load_map_srv = self.controller.create_client(FilePath, "/nvblox_node/load_map")
        self._reset_vslam_srv = self.controller.create_client(Reset, "/visual_slam/reset")

        self._load_map_srv.wait_for_service()
        self._reset_vslam_srv.wait_for_service()

        self._load_map_future = None
        self._reset_vslam_future = None
        self._waiting_for_reset = False

    def traverse(self, timestamp: int) -> None:
        """This function runs in a timed loop"""

        match self._STAGE:
            case TraverseStage.START:
                self.takeoff(timestamp)
            case TraverseStage.FINDING_ORIGIN:
                self.go_to_origin(timestamp)
            case TraverseStage.ORIGIN_ACHIEVED:
                self.run_lawnmover(timestamp)
            case TraverseStage.FINISHED:
                pass

    # def takeoff(self, timestamp: int) -> None:
    #     reached_alt = np.abs(self.controller.current_position[2] - (-self._hgt)) < self._hgt_tolerance
    #     # self.controller.get_logger().info(f"HGT: {np.abs(self.controller.current_position[2] - (-self._hgt))}")

    #     if not reached_alt:
    #         self.controller.set_position(timestamp, [0.0, 0.0, -self._hgt])
    #         # self.controller.set_body_relative_position_offset(timestamp, [0.0, 0.0, -self._hgt])
    #     else:
    #         self._STAGE = TraverseStage.FINDING_ORIGIN

    def takeoff(self, timestamp: int) -> None:
        reached_alt = np.abs(self.controller.current_position[2] - (-self._hgt)) < self._hgt_tolerance
        reached_pos = (
            np.abs(self.controller.current_position[0]) < self._pos_tolerance
            and np.abs(self.controller.current_position[1]) < self._pos_tolerance
        )

        if not (reached_alt and reached_pos):
            self.controller.set_position(timestamp, [0.0, 0.0, -self._hgt])
            return

        if not self._waiting_for_reset:
            self.controller.get_logger().info("Reached target altitude. Resetting NVBlox map and VSLAM...")

            map_req = FilePath.Request()
            map_req.file_path = f"{os.environ['ISAAC_ROS_WS']}/maps/empty_map.nvblx"

            vslam_req = Reset.Request()

            self._load_map_future = self._load_map_srv.call_async(map_req)
            self._reset_vslam_future = self._reset_vslam_srv.call_async(vslam_req)
            self._load_map_future.add_done_callback(self._loadmap_callback)
            self._waiting_for_reset = True
            return

        #if self._load_map_future and self._reset_vslam_future:
        #    if self._load_map_future.done() and self._reset_vslam_future.done():
        #        load_map_result = self._load_map_future.result()
        #        reset_vslam_result = self._reset_vslam_future.result()

        #        if load_map_result and load_map_result.success and reset_vslam_result and reset_vslam_result.success:
        #            self.controller.get_logger().info("Successfully reset NVBlox and VSLAM.")
        #            self._STAGE = TraverseStage.FINDING_ORIGIN
        #        else:
        #            self.controller.get_logger().error(
        #                "Reset failed. NVBlox success: "
        #                f"{load_map_result.success if load_map_result else 'None'}, "
        #                f"VSLAM success: {reset_vslam_result.success if reset_vslam_result else 'None'}"
        #            )
        #        self._waiting_for_reset = False  # Reset regardless

    def _loadmap_callback(self, future):
        response = future.result()
        if response.success:
            self._STAGE = TraverseStage.FINDING_ORIGIN
            self.controller.get_logger().info("Successfully reset NVBlox and VSLAM")

    # def __go_to_origin(self, timestamp: int) -> None:
    #     """First move to extreme left, then extreme bottom"""
    #     # TODO: Instantly stops, implement soft stop

    #     vel = [0.0, 0.0, 0.0]

    #     reached_left = self.controller.border_distance["l"] <= self._border_threshold
    #     reached_bottom = self.controller.border_distance["b"] <= self._border_threshold

    #     if not reached_left:
    #         vel[0] = self._default_vel[0]

    #     if not reached_bottom:
    #         vel[1] = -self._default_vel[1]

    #     self.controller.set_velocity(timestamp, vel)
    #     # self.controller.set_body_relative_velocity(timestamp, vel)

    #     if reached_left and reached_bottom:  # reached origin
    #         self._STAGE = TraverseStage.ORIGIN_ACHIEVED

    def go_to_origin(self, timestamp):
        self._STAGE = TraverseStage.ORIGIN_ACHIEVED  # skip this for now and bypass to next step

    def run_lawnmover(self, timestamp: int):
        """Move the drone in lawnmover till it reaches the end"""

        if self._STAGE == TraverseStage.FINISHED:
            return

        cache = self._cache[-1].copy()
        if cache["completed"] == True:  # start next iteration
            cache = self._DEFAULT_CACHE.copy()
            cache["iteration"] = len(self._cache) + 1
            self._cache.append(cache)
        # If not fulfilled, means we are currently running an existing loop

        pos = [0.0, 0.0, 0.0]
        vel = [0.0, 0.0, self._default_vel[2]]

        # race condition (drone reaches top before completing the loop)
        # should do a final/last left/right traversal
        # ----------------------------------------------------------------------
        # if self.controller.border_distance["t"] <= self._border_threshold and not cache["completed"]:
        #    self._last_top_traversal_active = True

        # if self._last_top_traversal_active:
        #    if cache["reached_right"] and not cache["reached_left"]:
        #        if self.controller.border_distance["r"] <= self._border_threshold:
        #            cache["reached_left"] = True
        #            cache["completed"] = True
        #            self._STAGE = TraverseStage.FINISHED
        #        else:
        #            vel[0] = self._default_vel[0]  # Move left
        #            self.controller.set_velocity(timestamp, vel)

        #    elif cache["reached_right"] and cache["reached_left"]:
        #        if self.controller.border_distance["l"] <= self._border_threshold:
        #            cache["completed"] = True
        #            self._STAGE = TraverseStage.FINISHED
        #        else:
        #            vel[0] = -self._default_vel[0]  # move right
        #            self.controller.set_velocity(timestamp, vel)

        #    self._cache[-1] = cache
        #    return
        # ----------------------------------------------------------------------

        if self.controller.border_distance["t"] <= self._border_threshold and not cache["completed"]:
            cache["completed"] = True
            self._STAGE = TraverseStage.FINISHED
            return

        if not cache["reached_right"]:  # not reached right yet
            if self.controller.border_distance["r"] <= self._border_threshold:
                cache["reached_right"] = True
            else:
                vel[0] = -self._default_vel[0]

            self.controller.set_velocity(timestamp, vel)
            # self.controller.set_body_relative_velocity(timestamp, vel)

        elif not cache["commanded_for_top_1"]:  # reached right but not top
            pos = self.controller.current_position.copy()

            if cache["top_1_coord"] is None:
                if pos[1] is not None:
                    pos[1] += self.dist_to_top
                    cache["top_1_coord"] = pos
            else:
                if np.linalg.norm(cache["top_1_coord"] - pos) <= self._pos_tolerance:
                    cache["commanded_for_top_1"] = True

            self.controller.set_position(timestamp, cache["top_1_coord"])
            # self.controller.set_body_relative_position_offset(timestamp, cache["top_1_coord"])

            # pos = self.controller.current_position.copy()
            # if pos[0] is not None:
            #     pos[0] += self.dist_to_top
            #     cache["commanded_for_top_1"] = True

            # self.controller.set_position(timestamp, pos)

        elif not cache["reached_left"]:  # completed right and top, but not back to left
            if self.controller.border_distance["l"] <= self._border_threshold:
                cache["reached_left"] = True
            else:
                vel[0] = self._default_vel[0]

            self.controller.set_velocity(timestamp, vel)
            # self.controller.set_body_relative_velocity(timestamp, vel)

        elif not cache["commanded_for_top_2"]:  # completed till left, but not again on top
            pos = self.controller.current_position.copy()

            if cache["top_2_coord"] is None:
                if pos[1] is not None:
                    pos[1] += self.dist_to_top
                    cache["top_2_coord"] = pos
            else:
                if np.linalg.norm(cache["top_2_coord"] - pos) <= self._pos_tolerance:
                    cache["commanded_for_top_2"] = True

            self.controller.set_position(timestamp, cache["top_2_coord"])
            # self.controller.set_body_relative_position_offset(timestamp, cache["top_2_coord"])

            # pos = self.controller.current_position.copy()
            # if pos[0] is not None:
            #     pos[0] += self.dist_to_top
            #     cache["commanded_for_top_2"] = True

            # self.controller.set_position(timestamp, pos)

        else:  # completed the loop
            cache["completed"] = True

        self._cache[-1] = cache  # Finally update the cache

    @property
    def dist_to_top(self) -> float:
        altitude = self.controller.current_position[2]  # z
        field_h = np.abs(2 * altitude * np.tan(np.deg2rad(self._cam_h_deg / 2)))
        dist = field_h * (1 - self._overlap_ratio)

        return dist * 3 / 4
