from ultralytics import YOLO
import cv2
import numpy as np
import math

# =========================
# LOAD MODEL
# =========================
model = YOLO("models/yolov8m.pt")

# =========================
# LOAD IMAGE
# =========================
image_path = "test/test6.jpg"
frame = cv2.imread(image_path)

if frame is None:
    print("Image not found.")
    exit()

# =========================
# HIGH-QUALITY DETECTION
# =========================
results = model(
    frame,
    conf=0.30,      # better dense recall
    classes=[0],
    imgsz=1920    # high resolution inference
)

annotated = frame.copy()

center_points = []
box_heights = []

# =========================
# DRAW CLEAN DETECTIONS
# =========================
for box in results[0].boxes:
    x1, y1, x2, y2 = box.xyxy[0]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    # Thicker bounding box
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 3)

    # Foot point (bottom center)
    cx = int((x1 + x2) / 2)
    cy = int(y2)

    center_points.append((cx, cy))
    box_heights.append(y2 - y1)

    # Larger visible foot point
    cv2.circle(annotated, (cx, cy), 6, (0, 0, 255), -1)

# =========================
# DRAW SCALE-INVARIANT DISTANCE LINES
# =========================
threshold = 0.30  # adjust if needed

for i in range(len(center_points)):
    for j in range(i + 1, len(center_points)):

        d = np.linalg.norm(
            np.array(center_points[i]) - np.array(center_points[j])
        )

        h1 = box_heights[i]
        h2 = box_heights[j]

        if h1 == 0 or h2 == 0:
            continue

        d_norm = d / math.sqrt(h1 * h2)

        if d_norm < threshold:
            cv2.line(
                annotated,
                center_points[i],
                center_points[j],
                (0, 0, 255),
                2   # thicker line
            )

# =========================
# ADD CLEAN HEADER TEXT
# =========================
person_count = len(center_points)

cv2.putText(
    annotated,
    f"People: {person_count}",
    (40, 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.4,
    (0, 255, 0),
    3
)

cv2.putText(
    annotated,
    "Scale-Invariant Distance Visualization",
    (40, 110),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0,
    (0, 255, 0),
    2
)

# =========================
# PPT FORMAT (1280x720)
# =========================
target_width = 1280
target_height = 720

h, w = annotated.shape[:2]
scale = min(target_width / w, target_height / h)

new_w = int(w * scale)
new_h = int(h * scale)

resized = cv2.resize(annotated, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)

x_offset = (target_width - new_w) // 2
y_offset = (target_height - new_h) // 2

canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

# =========================
# SAVE HIGH QUALITY IMAGE
# =========================
cv2.imwrite(
    "output_scale_invariant_ppt.jpg",
    canvas,
    [int(cv2.IMWRITE_JPEG_QUALITY), 100]
)

# =========================
# DISPLAY
# =========================
cv2.namedWindow("Scale Invariant Output", cv2.WINDOW_NORMAL)
cv2.imshow("Scale Invariant Output", canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
