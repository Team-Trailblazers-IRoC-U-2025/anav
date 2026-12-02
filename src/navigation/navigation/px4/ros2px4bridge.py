#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry as NavOdometry
from px4_msgs.msg import VehicleOdometry as Px4Odometry
from scipy.spatial.transform import Rotation as R
import numpy as np


class OdometryBridge(Node):
    def __init__(self):
        super().__init__("odometry_bridge")

        self.subscription = self.create_subscription(
            NavOdometry,
            "/visual_slam/tracking/odometry",  # Replace with your actual nav_msgs/Odometry topic
            self.odom_callback,
            10,
        )

        self.publisher = self.create_publisher(
            Px4Odometry,
            "/fmu/in/vehicle_visual_odometry",  # Replace with target PX4 topic
            10,
        )

        self.get_logger().info("Odometry bridge initialized: ENU -> PX4 NED")

    def odom_callback(self, msg: NavOdometry):
        px4_msg = Px4Odometry()

        # === Timestamp fields ===
        now = self.get_clock().now()
        px4_msg.timestamp = int(now.nanoseconds / 1000)

        # Use the source measurement time as sample timestamp
        px4_msg.timestamp_sample = int(
            msg.header.stamp.sec * 1e6 + msg.header.stamp.nanosec / 1e3
        )

        # === Convert position ENU → NED ===
        px4_msg.position[0] = msg.pose.pose.position.y  # N ← ENU.y
        px4_msg.position[1] = msg.pose.pose.position.x  # E ← ENU.x
        px4_msg.position[2] = -msg.pose.pose.position.z  # D ← -ENU.z

        # === Convert orientation ENU → NED ===
        q_enu = [
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        ]
        q_rot = R.from_quat(q_enu)
        q_conv = R.from_quat([1.0, 0.0, 0.0, 0.0]) * q_rot
        q_ned = q_conv.as_quat()

        # PX4 expects q = [w, x, y, z]
        px4_msg.q[0] = q_ned[3]
        px4_msg.q[1] = q_ned[0]
        px4_msg.q[2] = q_ned[1]
        px4_msg.q[3] = q_ned[2]

        # === Convert linear velocity ENU → NED ===
        v = msg.twist.twist.linear
        px4_msg.velocity[0] = v.y  # N ← ENU.y
        px4_msg.velocity[1] = v.x  # E ← ENU.x
        px4_msg.velocity[2] = -v.z  # D ← -ENU.z

        # === Angular velocity (assumed FRD already if coming from VIO/IMU) ===
        av = msg.twist.twist.angular
        px4_msg.angular_velocity[0] = av.x
        px4_msg.angular_velocity[1] = av.y
        px4_msg.angular_velocity[2] = av.z

        # === Frame IDs ===
        px4_msg.pose_frame = Px4Odometry.POSE_FRAME_NED
        px4_msg.velocity_frame = Px4Odometry.VELOCITY_FRAME_NED

        # === Variance (optional, zero for now) ===
        px4_msg.position_variance = [0.0, 0.0, 0.0]
        px4_msg.orientation_variance = [0.0, 0.0, 0.0]
        px4_msg.velocity_variance = [0.0, 0.0, 0.0]

        # === Misc fields ===
        px4_msg.reset_counter = 0
        px4_msg.quality = 0  # Set based on source (e.g., VIO tracking quality)

        self.publisher.publish(px4_msg)
        self.get_logger().debug("Published PX4 odometry message")


def main(args=None):
    rclpy.init(args=args)
    node = OdometryBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
