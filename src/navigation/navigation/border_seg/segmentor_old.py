from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import onnxruntime as ort


class BorderSegmentor:
    def __init__(
        self,
        model_path: str = "models/model.onnx",
        input_size: Tuple[int, int] = (640, 480),
    ):
        # self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        self.min_area = 50

        self.model_path = model_path
        self.model_image_size = (256, 256)
        self.input_size = input_size

        try:
            self.session = ort.InferenceSession(model_path)
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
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


# def test_img(img_path: str) -> None:

#     analyzer = BorderSegmentor()

#     img = cv2.imread(img_path)

#     # original, mask = analyzer.process_frame(img)
#     original, mask = analyzer.large_img_process(img)

#     mask_display = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

#     cv2.imwrite("border_mask.png", mask_display)

#     # Handle key presses
#     # key = cv2.waitKey(30) & 0xFF


# if __name__ == "__main__":
#     # main()
#     test_img("projected_map.png")
