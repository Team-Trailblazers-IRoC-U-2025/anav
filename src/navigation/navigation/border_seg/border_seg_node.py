from cv_bridge import CvBridge

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from navigation.border_seg.segmentor import BorderSegmentor
from navigation.border_seg.detection import BorderDetector

from std_msgs.msg import Header
from sensor_msgs.msg import Image

from anav_msgs.msg import BorderDistance


class BorderSegmentorNode(Node):
    def __init__(self):
        super().__init__("border_segmentor_node")

        rs_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        ros_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.SYSTEM_DEFAULT,
        )

        self.image_sub = self.create_subscription(Image, "/camera0/color/image_raw", self.image_recv_callback, rs_qos)

        # self.border_seg_image_pub = self.create_publisher(Image, "/border_segmentor/image", ros_qos)
        self.border_detection_distance_pub = self.create_publisher(BorderDistance, "/border_detector/distance", ros_qos)
        self.border_detection_image_pub = self.create_publisher(Image, "/border_detector/image", ros_qos)

        self.cv_bridge = CvBridge()
        self.segmentor = BorderSegmentor(model_path="models/model.onnx")
        self.detector = BorderDetector(threshold=30, box_width_percent=0.12, box_distance_percent=0.30)

    def image_recv_callback(self, msg: Image):
        cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        _, mask_resized = self.segmentor.process_frame(cv_image)

        # _header = Header(stamp=self.get_clock().now().to_msg())
        # ros_processed_img = self.cv_bridge.cv2_to_imgmsg(mask_resized, encoding="bgr8", header=_header)
        # self.border_seg_image_pub.publish(ros_processed_img)

        occupancy, border_data = self.detector.process_mask(mask_resized)
        vis_img = self.detector._draw_visualization(mask_resized, occupancy, border_data)

        # Publish yellow border data
        self.border_detection_distance_pub.publish(
            BorderDistance(
                t=float(border_data["top"]),
                r=float(border_data["right"]),
                b=float(border_data["bottom"]),
                l=float(border_data["left"]),
            )
        )

        header = Header(stamp=self.get_clock().now().to_msg())
        ros_processed_img = self.cv_bridge.cv2_to_imgmsg(vis_img, encoding="bgr8", header=header)
        self.border_detection_image_pub.publish(ros_processed_img)


def main(args=None):
    rclpy.init(args=args)
    node = BorderSegmentorNode()
    node.get_logger().info("Starting Border Segmentor Node")
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
