from typing import TYPE_CHECKING
import numpy.typing as npt

import numpy as np

if TYPE_CHECKING:
    from navigation.px4.offboard_node import OffboardControlNode


class SafeSpotMissionStage:
    HOLD = 0
    TRAVERSE = 1
    COMPLETED = 2


class SafeSpotTraversalStage:
    TAKING_OFF = 0
    MOVING = 1
    LANDING = 2


class SafeSpot:
    def __init__(self, position: npt.ArrayLike) -> None:
        self._position = position
        self._STAGE = SafeSpotTraversalStage.TAKING_OFF

    @property
    def position(self) -> npt.ArrayLike:
        return self._position


class SafeSpotLander:
    def __init__(self, controller: "OffboardControlNode"):
        self.controller = controller

        self._STAGE = SafeSpotMissionStage.HOLD

        self._hold_pos: npt.NDArray = None

        self._safe_spots: list[SafeSpot] = []
        self._cur_safe_spot: int = 1

        self._pos_tolerance = 0.05
        self._hgt_tolerance = 0.2
        self._hgt = 3.5  # metres

    def hold(self, timestamp: int) -> None:
        if self._hold_pos is None:
            self._hold_pos = self.controller.current_position

        self.controller.set_position(timestamp, self._hold_pos)
        # self.controller.set_body_relative_position_offset(timestamp, self._hold_pos)

    def register_safe_spots(self, data: list[list[float]]) -> None:
        self._safe_spots = [SafeSpot(pos) for pos in data]
        self._STAGE = SafeSpotMissionStage.TRAVERSE
        self.controller.get_logger().info("Registered safe spots successfully!")

    def traverse(self, timestamp: int) -> None:
        if self._STAGE == SafeSpotMissionStage.HOLD:
            self.hold(timestamp)
            return

        if len(self._safe_spots) == 0:
            self.controller.get_logger().warning(
                "No safe spots registered before starting traversal. Please take over with the manual control"
            )
            return

        if self._cur_safe_spot > len(self._safe_spots):
            self._STAGE = SafeSpotMissionStage.COMPLETED
            return

        safe_spot = self._safe_spots[self._cur_safe_spot - 1]
        if self._cur_safe_spot == 1 and safe_spot._STAGE == SafeSpotTraversalStage.TAKING_OFF:
            safe_spot._STAGE = SafeSpotTraversalStage.MOVING

        pos = self.controller.current_position

        if safe_spot._STAGE == SafeSpotTraversalStage.TAKING_OFF:
            self.controller.get_logger().info(f"Taking off (safe_spot:{self._cur_safe_spot - 1})")
            dest = pos.copy()
            dest[2] = -self._hgt

            if np.linalg.norm(pos - dest) < self._hgt_tolerance:
                safe_spot._STAGE = SafeSpotTraversalStage.MOVING
            else:
                self.controller.set_position(timestamp, dest)
                # self.controller.set_body_relative_position_offset(timestamp, dest)

        elif safe_spot._STAGE == SafeSpotTraversalStage.MOVING:
            self.controller.get_logger().info(f"Moving (safe_spot:{self._cur_safe_spot - 1})")
            dest = np.append(safe_spot.position, -self._hgt)

            if np.linalg.norm(pos - dest) < self._pos_tolerance:
                safe_spot._STAGE = SafeSpotTraversalStage.LANDING
            else:
                self.controller.set_position(timestamp, dest)
                # self.controller.set_body_relative_position_offset(timestamp, dest)

        elif safe_spot._STAGE == SafeSpotTraversalStage.LANDING:
            self.controller.get_logger().info(f"Initiating landing (safe_spot:{self._cur_safe_spot - 1})")
            dest = np.append(safe_spot.position, 0.0)

            if abs(pos[2]) <= self._hgt_tolerance:  # TODO
                self._cur_safe_spot += 1
            else:
                self.controller.set_position(timestamp, dest)
                # self.controller.set_body_relative_position_offset(timestamp, dest)
