import cv2
import numpy as np

def get_yellow_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 2] = cv2.equalizeHist(hsv[..., 2])
    blurred = cv2.GaussianBlur(hsv, (5, 5), 0)

    # Tuned HSV range
    lower_yellow = np.array([18, 80, 80])
    upper_yellow = np.array([38, 255, 255])
    mask = cv2.inRange(blurred, lower_yellow, upper_yellow)

    # Morphological filtering
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask

def check_virtual_line(mask, direction, length=100, thickness=3, step=2):
    h, w = mask.shape
    cx, cy = w // 2, h // 2

    line_points = []

    if direction == "TOP":
        line_points = [(cx, cy - i) for i in range(0, length, step)]
    elif direction == "BOTTOM":
        line_points = [(cx, cy + i) for i in range(0, length, step)]
    elif direction == "LEFT":
        line_points = [(cx - i, cy) for i in range(0, length, step)]
    elif direction == "RIGHT":
        line_points = [(cx + i, cy) for i in range(0, length, step)]

    for x, y in line_points:
        if x < 0 or y < 0 or x >= w or y >= h:
            return False  # out of bounds
        if mask[y, x] == 0:
            return False  # not yellow

    return True  # all points hit yellow

def main():
    cap = cv2.VideoCapture("video.mp4")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        yellow_mask = get_yellow_mask(frame)
        directions = []

        for dir in ["TOP", "BOTTOM", "LEFT", "RIGHT"]:
            if check_virtual_line(yellow_mask, dir, length=80):
                directions.append(dir)

        label = "-".join(sorted(directions)) if directions else "CLEAR"

        # Debug visuals
        cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
        colors = {"TOP": (255, 0, 0), "BOTTOM": (0, 255, 0), "LEFT": (0, 255, 255), "RIGHT": (0, 0, 255)}
        for dir in directions:
            if dir == "TOP":
                cv2.line(frame, (cx, cy), (cx, cy - 80), colors[dir], 2)
            elif dir == "BOTTOM":
                cv2.line(frame, (cx, cy), (cx, cy + 80), colors[dir], 2)
            elif dir == "LEFT":
                cv2.line(frame, (cx, cy), (cx - 80, cy), colors[dir], 2)
            elif dir == "RIGHT":
                cv2.line(frame, (cx, cy), (cx + 80, cy), colors[dir], 2)

        cv2.putText(frame, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        cv2.imshow("Frame", frame)
        cv2.imshow("Yellow Mask", yellow_mask)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
