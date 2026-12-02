import numpy as np
import numpy.typing as npt

import rclpy
import rclpy.task
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from navigation.px4.lawnmover import Lawnmover, TraverseStage
from navigation.px4.safe_spot_lander import SafeSpotLander, SafeSpotMissionStage

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleAttitude, VehicleCommand, VehicleOdometry

from anav_msgs.msg import BorderDistance
from anav_msgs.action import ProcessMap

NAN = float("nan")


class OffboardControlNode(Node):
    def __init__(self):
        super().__init__("offboard_control_node")

        px4_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        ros_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.SYSTEM_DEFAULT,
        )

        self.command_pub = self.create_publisher(VehicleCommand, "fmu/in/vehicle_command", px4_qos)
        self.setpoint_pub = self.create_publisher(TrajectorySetpoint, "fmu/in/trajectory_setpoint", px4_qos)
        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode, "fmu/in/offboard_control_mode", px4_qos
        )

        self.create_subscription(VehicleOdometry, "fmu/out/vehicle_odometry", self.fetch_position, px4_qos)
        self.create_subscription(VehicleAttitude, "fmu/out/vehicle_attitude", self.fetch_attitude, px4_qos)
        self.create_subscription(BorderDistance, "border_detector/distance", self.fetch_border_distance, ros_qos)

        self.process_map_act = ActionClient(self, ProcessMap, "process_map")
        self.process_map_act.wait_for_server()

        _cam_h_deg: float = 65.0

        self.lawnmover = Lawnmover(self, _cam_h_deg)
        self.safe_spot_lander = SafeSpotLander(self)

        self.current_position: npt.NDArray = np.zeros(3)
        self.border_distance = {"t": None, "r": None, "b": None, "l": None}

        self.safe_spot_coords = []
        self._process_map_status = "NOT STARTED"

        self._initial_yaw = None
        self._yaw_speed = 0.0
        self._offboard_switched = False
        self._cleanup_start_time = None

        self._counter = 0
        self._heartbeat_mode = 0  # 0=position, 1=velocity, 2=acceleration
        # self.create_timer(0.1, self.send_heartbeat)  # Heartbeat Timer (10Hz)
        self.create_timer(0.1, self.mission)  # Mission Control Timer
        # self._last_command_time = self.get_clock().now()

    def request_safespot_coords(self) -> None:
        goal_msg = ProcessMap.Goal()
        goal_msg.start = True

        self.get_logger().info("Requesting safespot coords")
        future = self.process_map_act.send_goal_async(goal_msg, feedback_callback=self._get_safespot_coords_feedback)
        future.add_done_callback(self._safespot_coords_response_callback)
        self.get_logger().info("Received future")
        self._process_map_status = "SENT"

    def _safespot_coords_response_callback(self, future: rclpy.task.Future) -> None:
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warning("Process Map goal rejected")
            return

        future = goal_handle.get_result_async()
        future.add_done_callback(self._get_safespot_coords)

    def _get_safespot_coords(self, future: rclpy.task.Future):
        result = future.result().result
        self.safe_spot_coords = [[point.x, point.y] for point in result.coords]
        self.get_logger().info(f"Received safe spot coordinates: {self.safe_spot_coords}")

    def _get_safespot_coords_feedback(self, msg):
        self._process_map_status = msg.feedback.status

    def mission(self) -> None:
        if self._initial_yaw is None:
            self.get_logger().warning("Waiting for initial yaw...")
            return

        timestamp = int(self.get_clock().now().nanoseconds / 1000)

        if self._counter > 13 and self._offboard_switched is False:
            self.arm(timestamp)
            self.enable_offboard_mode(timestamp)
            self._offboard_switched = True

        if self._counter > 13 and self._offboard_switched is True:
            self.get_logger().info(self._process_map_status)
            if self.lawnmover._STAGE == TraverseStage.FINISHED:
                # traversal completed. now proceed with landing on safe spots
                if self.safe_spot_lander._STAGE == SafeSpotMissionStage.COMPLETED:
                    # mission completed
                    self.cleanup()
                    rclpy.shutdown()
                    return

                if self.safe_spot_lander._STAGE == SafeSpotMissionStage.HOLD:
                    if self._process_map_status == "NOT STARTED":
                        self.get_logger().info("Req init")
                        self.request_safespot_coords()
                        self.get_logger().info("Req fin")

                    if self._process_map_status == "FINISHED" and len(self.safe_spot_coords) != 0:
                        self.safe_spot_lander.register_safe_spots(self.safe_spot_coords)
                        #pass

                self.safe_spot_lander.traverse(timestamp)
            else:
                # traversal in progress
                self.lawnmover.traverse(timestamp)

        self.send_heartbeat(timestamp)

    def cleanup(self) -> None:
        self.get_logger().info("Mission Completed!")

    def fetch_position(self, msg: VehicleOdometry) -> None:
        self.current_position = msg.position

        self.get_logger().debug(
            f"Recv [VehicleLocalPosition]: Position [x:{self.current_position[0]} y:{self.current_position[1]} z:{self.current_position[2]}]"
        )

    def fetch_attitude(self, msg: VehicleAttitude) -> None:
        if self._initial_yaw is None:
            q = msg.q
            yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]))
            self._initial_yaw = float(yaw)
            self.get_logger().info(f"Recv [VehicleAttitude]: Attitude [yaw:{self._initial_yaw}]")

    def fetch_border_distance(self, msg: BorderDistance) -> None:
        self.border_distance["t"] = msg.t
        self.border_distance["r"] = msg.r
        self.border_distance["b"] = msg.b
        self.border_distance["l"] = msg.l
        self.get_logger().debug(f"Recv [BorderDistance]: Border Distance [t:{msg.t} r:{msg.r} b:{msg.b} l:{msg.l}]")

    def send_heartbeat(self, timestamp: int) -> None:
        self.offboard_control_mode_pub.publish(
            OffboardControlMode(
                timestamp=timestamp,
                position=self._heartbeat_mode == 0,
                velocity=self._heartbeat_mode == 1,
                acceleration=self._heartbeat_mode == 2,
                attitude=False,
                body_rate=False,
                thrust_and_torque=False,
                direct_actuator=False,
            )
        )

        # Ensures enough heartbeats have been sent before starting the offboard mode
        if self._counter < 14:
            self._counter += 1

        self.get_logger().debug("Sent [OffboardControlMode]: Heartbeat")

    def publish_command(self, timestamp: int, command, param1: float = 0.0, param2: float = 0.0) -> None:
        self.command_pub.publish(
            VehicleCommand(
                timestamp=timestamp,
                command=command,
                param1=param1,
                param2=param2,
                target_system=1,
                target_component=1,
                source_system=1,
                source_component=1,
                confirmation=0,
                from_external=True,
            )
        )
        self.get_logger().debug(f"Sent [VehicleCommand]: {command} [p1:{param1} p2:{param2}]")

    def arm(self, timestamp: int) -> None:
        self.publish_command(timestamp, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
        self.get_logger().info("Sent [VehicleCommand]: ARM")

    def disarm(self, timestamp: int) -> None:
        self.publish_command(timestamp, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)
        self.get_logger().info("Sent [VehicleCommand]: DISARM")

    def enable_offboard_mode(self, timestamp: int):
        self.publish_command(timestamp, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
        self.get_logger().info("Sent [VehicleCommand]: OFFBOARD")

    def set_position(self, timestamp: int, pos: npt.ArrayLike) -> None:
        self._heartbeat_mode = 0
        self.setpoint_pub.publish(
            TrajectorySetpoint(
                timestamp=timestamp,
                position=list(pos),
                velocity=[NAN, NAN, NAN],
                acceleration=[NAN, NAN, NAN],
                jerk=[NAN, NAN, NAN],
                yaw=self._initial_yaw,
                yawspeed=self._yaw_speed,
            )
        )
        self.get_logger().info(f"Sent [TrajectorySetpoint]: Position [x:{pos[0]} y:{pos[1]} z:{pos[2]}]")

    def set_velocity(self, timestamp: int, vel: npt.ArrayLike) -> None:
        self._heartbeat_mode = 1
        self.setpoint_pub.publish(
            TrajectorySetpoint(
                timestamp=timestamp,
                position=[NAN, NAN, NAN],
                velocity=list(vel),
                acceleration=[NAN, NAN, NAN],
                jerk=[NAN, NAN, NAN],
                yaw=self._initial_yaw,
                yawspeed=self._yaw_speed,
            )
        )
        self.get_logger().info(f"Sent [TrajectorySetpoint]: Velocity [x:{vel[0]} y:{vel[1]} z:{vel[2]}]")

    def set_acceleration(self, timestamp: int, acc: npt.ArrayLike) -> None:
        self._heartbeat_mode = 2
        self.setpoint_pub.publish(
            TrajectorySetpoint(
                timestamp=timestamp,
                position=[NAN, NAN, NAN],
                velocity=[NAN, NAN, NAN],
                acceleration=list(acc),
                jerk=[NAN, NAN, NAN],
                yaw=self._initial_yaw,
                yawspeed=self._yaw_speed,
            )
        )
        self.get_logger().debug(f"Sent [TrajectorySetpoint]: Acceleration [x:{acc[0]} y:{acc[1]} z:{acc[2]}]")

    def _rotate_body_to_world(self, vec_body: npt.ArrayLike) -> npt.NDArray:
        """Rotates a 2D body-frame vector (x: forward, y: right) to world-frame (x: North, y: East) using yaw."""
        if self._initial_yaw is None:
            return np.zeros(3)  # or raise exception

        yaw = self._initial_yaw
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)

        R = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])

        world_xy = R @ np.array(vec_body[:2])
        z = vec_body[2] if len(vec_body) > 2 else 0.0

        return np.array([world_xy[0], world_xy[1], z])

    def set_body_relative_position_offset(self, timestamp: int, offset_body: npt.ArrayLike) -> None:
        """Set a position target offset from current position, defined in body frame (forward, right, down)."""
        offset_world = self._rotate_body_to_world(offset_body)
        target_pos = self.current_position + offset_world
        self.set_position(timestamp, target_pos)

    def set_body_relative_velocity(self, timestamp: int, velocity_body: npt.ArrayLike) -> None:
        """Set velocity in the drone's body frame (vx: forward, vy: right, vz: down)."""
        velocity_world = self._rotate_body_to_world(velocity_body)
        self.set_velocity(timestamp, velocity_world)


def main(args=None):
    rclpy.init(args=args)
    node = OffboardControlNode()
    node.get_logger().info("Starting Offboard Control Node")
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
