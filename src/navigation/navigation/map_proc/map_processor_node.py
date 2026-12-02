import os
import asyncio
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer

from navigation.map_proc.processor import SafeLandingZoneDetector

from nvblox_msgs.srv import FilePath
from anav_msgs.msg import Point2D
from anav_msgs.action import ProcessMap


class ProcessMapActionServer(Node):
    def __init__(self):
        super().__init__("process_map_action_server")
        self._action_server = ActionServer(self, ProcessMap, "process_map", self.execute_callback)

        self.save_map_service = self.create_client(FilePath, "/nvblox_node/save_ply")

        _timestamp = self.get_clock().now().nanoseconds
        self.map_file_name = f"map_{_timestamp}.ply"
        self.map_file_path = f"{os.environ['ISAAC_ROS_WS']}/maps/{self.map_file_name}"

        self.safe_spot_detector = SafeLandingZoneDetector(
            window_size=1.3,
            grid_step=0.6,
            voxel_size=0.01,
            min_points=30,
            dz_threshold=0.4,
            z_deviation=0.10,
            percentile_cut=(5, 95),
        )

    #def execute_callback(self, goal_handle):
    #   try:
    #       loop = asyncio.get_event_loop()
    #   except RuntimeError:
    #       loop = asyncio.new_event_loop()
    #       asyncio.set_event_loop(loop)
    #       loop = asyncio.get_event_loop()

    #   return loop.run_until_complete(self._execute_callback_async(goal_handle))

    #async def _execute_callback_async(self, goal_handle):
    #    self.get_logger().info("Starting map processing...")

    #    feedback_msg = ProcessMap.Feedback()
    #    feedback_msg.status = "PROCESSING"
    #    goal_handle.publish_feedback(feedback_msg)

    #    _map_saved = await self.save_map()
    #    if not _map_saved:
    #        self.get_logger().error("Map save failed. Aborting.")
    #        goal_handle.abort()
    #        return ProcessMap.Result()

    #   safe_coordinates = self.safe_spot_detector.process_complete_pipeline(self.map_file_path, print_results=False)
    #   if not safe_coordinates:
    #       self.get_logger().error("Failed to find safe spots. Aborting.")
    #        goal_handle.abort()
    #        return ProcessMap.Result()

    #    self.get_logger().info("Map processing completed...")

    #    result = ProcessMap.Result()
    #    result.coords = [Point2D(x=x, y=y) for (x, y, z) in safe_coordinates]

    #    feedback_msg.status = "FINISHED"
    #    goal_handle.publish_feedback(feedback_msg)

    #    goal_handle.succeed()


    def execute_callback(self, goal_handle):
        self.get_logger().info("Starting map processing...")

        feedback_msg = ProcessMap.Feedback()
        feedback_msg.status = "PROCESSING"
        goal_handle.publish_feedback(feedback_msg)

        # Processing...
        _map_saved = self.save_map()
        if not _map_saved:
            self.get_logger().error("Map save failed. Aborting.")
            goal_handle.abort()
            return ProcessMap.Result()

        safe_coordinates = self.safe_spot_detector.process_complete_pipeline(self.map_file_path, print_results=False)
        if not safe_coordinates:
            self.get_logger().error("Failed to find safe spots. Aborting.")
            goal_handle.abort()
            return ProcessMap.Result()

        self.get_logger().info("Map processing completed...")

        result = ProcessMap.Result()
        result.coords = [Point2D(x=x, y=y) for (x, y, z) in safe_coordinates]
        #result.coords = [Point2D(x=x, y=y) for (x, y) in [(2.7, 5.7), (8.7, 6.0), (7.5, 1.2)]]
        feedback_msg.status = "FINISHED"
        goal_handle.publish_feedback(feedback_msg)

        goal_handle.succeed()
        return result

    def save_map(self) -> bool:
        req = FilePath.Request()
        req.file_path = self.map_file_path

        if not self.save_map_service.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("Service /nvblox_node/save_ply not available")
            return False

        future = self.save_map_service.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        try:
            res = future.result()
            if res.success:
                return True
            else:
                return False
        except Exception as e:
            self.get_logger().error(f"Exception in save_map: {e}")
            return False

        #try:
        #    await asyncio.wait_for(future, timeout=10.0)
        #    res = future.result()
        #    return res.success
        #except asyncio.TimeoutError:
        #    self.get_logger().error("Timed out waiting for /save_ply service response")
        #    return False
        #except Exception as e:
        #    self.get_logger().error(f"Exception in save_map: {e}")
        #    return False


def main(args=None):
    rclpy.init(args=args)
    process_map_action_server = ProcessMapActionServer()
    rclpy.spin(process_map_action_server)
    process_map_action_server.destroy_node()
    rclpy.shutdown()
