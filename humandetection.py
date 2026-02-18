from ultralytics import YOLO
import cv2
import numpy as np

# =========================
# LOAD MODEL
# =========================
model = YOLO("models/yolov8m.pt")

# =========================
# LOAD IMAGE
# =========================
image_path = "test/test6.jpg"   # Change if needed
frame = cv2.imread(image_path)

if frame is None:
    print("Error: Image not found!")
    exit()

# =========================
# HIGH-RESOLUTION DETECTION
# =========================
results = model(
    frame,
    conf=0.30,        # lower for better dense recall
    classes=[0],      # person class only
    imgsz=1920        # higher resolution inference
)

# High-quality annotation
annotated = results[0].plot(
    line_width=3,     # thicker boxes
    font_size=1.2     # better font for PPT
)

person_count = len(results[0].boxes)

cv2.putText(
    annotated,
    f"People Count: {person_count}",
    (40, 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.5,
    (0, 255, 0),
    3
)

# =========================
# PRESERVE ASPECT RATIO FOR PPT (1280x720)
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
# SAVE HIGH QUALITY OUTPUT
# =========================
cv2.imwrite(
    "output_detection_high_quality.jpg",
    canvas,
    [int(cv2.IMWRITE_JPEG_QUALITY), 100]  # maximum quality
)

# =========================
# DISPLAY
# =========================
cv2.namedWindow("Detection Output", cv2.WINDOW_NORMAL)
cv2.imshow("Detection Output", canvas)

cv2.waitKey(0)
cv2.destroyAllWindows()
