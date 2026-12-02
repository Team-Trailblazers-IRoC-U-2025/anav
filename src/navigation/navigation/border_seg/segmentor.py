import cv2
import numpy as np
from typing import Tuple
import onnxruntime as ort
from PIL import Image


class BorderSegmentor:
    def __init__(
        self,
        model_path: str = "models/model.onnx",
        input_size: Tuple[int, int] = (640, 480),
    ):
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        self.min_area = 50

        self.model_path = model_path
        self.model_image_size = (256, 256)
        self.input_size = input_size

        try:
            # self.onnx_provider = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            # self.session = ort.InferenceSession(model_path, providers=self.onnx_provider)
            self.session = ort.InferenceSession(model_path)
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            print("Execution providers:", self.session.get_providers())
            print("Current provider:", self.session.get_provider_options())

        except Exception as e:
            print(f"Error loading ONNX model: {e}")
            self.session = None

    def preprocess_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pil_image = Image.fromarray(frame_rgb)
        pil_image = pil_image.resize(self.model_image_size, Image.LANCZOS)

        image_array = np.array(pil_image, dtype=np.float32) / 255.0
        image_array = np.transpose(image_array, (2, 0, 1))
        image_array = np.expand_dims(image_array, axis=0)

        return image_array

    def postprocess_output(self, output, threshold=0.5):
        binary_mask = (output > threshold).astype(np.float32)

        if len(binary_mask.shape) == 4:
            binary_mask = binary_mask[0, 0]
        elif len(binary_mask.shape) == 3:
            binary_mask = binary_mask[0]

        return binary_mask

    def process_frame(self, frame: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        if self.session is None:
            empty_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)
            return frame, empty_mask

        input_array = self.preprocess_frame(frame.copy())
        outputs = self.session.run([self.output_name], {self.input_name: input_array})
        mask = self.postprocess_output(outputs[0], threshold)
        mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

        return frame, mask_resized

    def large_img_process(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        H = image.shape[0]
        W = image.shape[1]

        rows = 4
        cols = 4
        h_sub = H // rows
        w_sub = W // cols

        full_mask = np.zeros((H, W), dtype=np.float32)

        for row in range(rows):
            for col in range(cols):
                y_start = row * h_sub
                y_end = (row + 1) * h_sub if row < rows - 1 else H  # Handle potential remainder pixels
                x_start = col * w_sub
                x_end = (col + 1) * w_sub if col < cols - 1 else W  # Handle potential remainder pixels

                sub_img = image[y_start:y_end, x_start:x_end]
                _, sub_mask = self.process_frame(sub_img)
                full_mask[y_start:y_end, x_start:x_end] = sub_mask

        return image, full_mask


# # ========================
# # VIDEO PROCESSING LOOP
# # ========================
# def test_video():
#     video_path = "video/2025-07-04_15.49.09.videoContentmkv"
#     cap = cv2.VideoCapture(video_path)

#     if not cap.isOpened():
#         print(f"Error opening video: {video_path}")
#         print("Please check if the video file exists and is accessible.")
#         return

#     # Initialize analyzer with custom parameters
#     analyzer = BorderSegmentor(
#         box_width_percent=0.12, box_distance_percent=0.3, threshold=30  # 8% width for boxes  # 25% distance from center
#     )

#     print("Starting video processing. Press 'q' to quit.")
#     print("Controls:")
#     print("  '1'/'2': Decrease/Increase box width")
#     print("  '3'/'4': Decrease/Increase box distance")
#     print("  '5'/'6': Decrease/Increase threshold")

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             print("End of video or failed to read frame.")
#             break

#         # Process frame
#         original, mask = analyzer.process_frame(frame)
#         occupancy, border_direction = analyzer._process_mask(mask)
#         vis_img = analyzer._draw_visualization(mask, occupancy, border_direction)

#         # Print border direction values
#         print(
#             f"t: {border_direction['top']}\tb: {border_direction['bottom']}\tl: {border_direction['left']}\tr: {border_direction['right']}"
#         )

#         # Create display layout
#         # Convert mask to 3-channel for display
#         mask_display = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

#         # Compose 2x2 display
#         top_row = np.hstack((frame, mask_display))
#         bottom_row = np.hstack((original, vis_img))
#         display = np.vstack((top_row, bottom_row))

#         # Calculate and display FPS
#         frame_time_start = cv2.getTickCount()
#         fps = int(cap.get(cv2.CAP_PROP_FPS))
#         current_fps = fps  # Will be updated with actual processing FPS

#         # Calculate elapsed time and FPS
#         if "prev_frame_time" in locals():
#             time_elapsed = (cv2.getTickCount() - prev_frame_time) / cv2.getTickFrequency()
#             if time_elapsed > 0:
#                 current_fps = int(1.0 / time_elapsed)
#         prev_frame_time = cv2.getTickCount()

#         # Display FPS on the output frame
#         fps_text = f"Input FPS: {fps}, Processing FPS: {current_fps}"
#         cv2.putText(display, fps_text, (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
#         # Add labels
#         cv2.putText(display, "Original", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
#         cv2.putText(display, "Lane Mask", (frame.shape[1] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
#         cv2.putText(display, "Processed", (10, frame.shape[0] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
#         cv2.putText(
#             display,
#             "Segment Analysis",
#             (frame.shape[1] + 10, frame.shape[0] + 25),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             (0, 255, 0),
#             2,
#         )

#         cv2.imshow("Lane Detection & Segment Analysis", display)

#         # Handle key presses for parameter adjustment
#         key = cv2.waitKey(30) & 0xFF
#         if key == ord("q"):
#             break
#         elif key == ord("1"):  # Decrease box width
#             analyzer.update_box_parameters(box_width_percent=analyzer.box_width_percent - 0.01)
#         elif key == ord("2"):  # Increase box width
#             analyzer.update_box_parameters(box_width_percent=analyzer.box_width_percent + 0.01)
#         elif key == ord("3"):  # Decrease box distance
#             analyzer.update_box_parameters(box_distance_percent=analyzer.box_distance_percent - 0.02)
#         elif key == ord("4"):  # Increase box distance
#             analyzer.update_box_parameters(box_distance_percent=analyzer.box_distance_percent + 0.02)
#         elif key == ord("5"):  # Decrease threshold
#             analyzer.threshold = max(5, analyzer.threshold - 5)
#             print(f"Threshold: {analyzer.threshold}")
#         elif key == ord("6"):  # Increase threshold
#             analyzer.threshold = min(95, analyzer.threshold + 5)
#             print(f"Threshold: {analyzer.threshold}")

#     cap.release()
#     cv2.destroyAllWindows()
#     print("Video processing completed.")


# def test_img(img_path: str) -> None:
#     # Initialize analyzer with custom parameters for testing
#     analyzer = BorderSegmentor(
#         box_width_percent=0.12,  # 12% width for boxes
#         box_distance_percent=0.3,  # 30% distance from center
#         threshold=25,
#     )

#     img = cv2.imread(img_path)

#     # original, mask = analyzer.process_frame(img)
#     original, mask = analyzer.large_img_prcess(img)

#     # Process mask to get occupancy and border direction
#     occupancy, border_direction = analyzer._process_mask(mask)

#     # Create visualization with parameters
#     vis_img = analyzer._draw_visualization(mask, occupancy, border_direction)

#     # Print analysis results
#     print("Segmentation Analysis Results:")
#     print(f"Parameters: {analyzer.get_parameter_info()}")
#     for segment, occ in occupancy.items():
#         border_val = "INF" if border_direction[segment] == np.inf else border_direction[segment]
#         print(f"{segment.upper()}: {occ:.1f}% occupancy, border_dir: {border_val}")

#     mask_display = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

#     # Compose display with original, mask, and visualization
#     top_row = np.hstack((img, mask_display))
#     bottom_row = np.hstack((vis_img, vis_img))  # Show visualization twice for symmetry
#     display = np.vstack((top_row, bottom_row))

#     cv2.imshow("Lane Detection & Segment Analysis", display)
#     # cv2.imwrite("imgs/detected_rectangles_sam.png", display)
#     cv2.imwrite("imgs/mask_border.png", mask_display)
#     cv2.imwrite("imgs/visualization_with_params.png", vis_img)

#     cv2.waitKey(0)
#     cv2.destroyAllWindows()


# if __name__ == "__main__":
#     # main()
#     test_video()
#     # test_img("imgs\detected_rectangles.png")
