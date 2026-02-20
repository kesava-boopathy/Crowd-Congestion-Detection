from ultralytics import YOLO
import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from screeninfo import get_monitors
import torch

# ==========================================================
# =================== USER CONFIGURATION ===================
# ==========================================================

VIDEO_PATH = "videos/1.mp4"
MODEL_PATH = "models/yolov8m.pt"

CONFIDENCE = 0.4
IMG_SIZE = 1280

EPS = 0.7                # DBSCAN radius
MIN_SAMPLES = 3          # Core point threshold
CONGESTION_SIZE = 4      # Minimum people per cluster
PERSISTENCE_FRAMES = 5   # Temporal smoothing
USE_GPU = True           # Enable CUDA

# ==========================================================
# ====================== INITIALIZATION =====================
# ==========================================================

device = "cuda" if torch.cuda.is_available() and USE_GPU else "cpu"

model = YOLO(MODEL_PATH)
model.to(device)

monitor = get_monitors()[0]
SCREEN_WIDTH = monitor.width - 100
SCREEN_HEIGHT = monitor.height - 100

def resize_to_screen(frame):
    h, w = frame.shape[:2]
    scale = min(SCREEN_WIDTH / w, SCREEN_HEIGHT / h)

    if scale >= 1:
        return frame

    return cv2.resize(
        frame,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )

# ==========================================================
# ======================== VIDEO ============================
# ==========================================================

cap = cv2.VideoCapture(VIDEO_PATH)
cv2.namedWindow("Congestion Detection", cv2.WINDOW_NORMAL)

congestion_counter = 0

# ==========================================================
# ====================== MAIN LOOP ==========================
# ==========================================================

while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    # =========================
    # YOLO DETECTION
    # =========================
    results = model(
        frame,
        conf=CONFIDENCE,
        classes=[0],
        imgsz=IMG_SIZE,
        device=device,
        verbose=False
    )

    annotated = results[0].plot()
    boxes = results[0].boxes

    points = []
    heights = []

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        cx = int((x1 + x2) / 2)
        cy = int(y2)

        h = y2 - y1

        if h > 0:
            points.append([cx, cy])
            heights.append(h)

            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

    congestion_detected = False

    # ======================================================
    # FAST SCALE-INVARIANT DBSCAN (NO DIST MATRIX)
    # ======================================================
    if len(points) > 1:

        points = np.array(points, dtype=np.float32)
        heights = np.array(heights, dtype=np.float32)

        # Normalize coordinate space
        norm_points = points / np.sqrt(heights[:, None])

        clustering = DBSCAN(
            eps=EPS,
            min_samples=MIN_SAMPLES
        ).fit(norm_points)

        labels = clustering.labels_

        for label in set(labels):
            if label == -1:
                continue

            cluster_indices = np.where(labels == label)[0]

            if len(cluster_indices) >= CONGESTION_SIZE:
                congestion_detected = True

                if congestion_counter >= PERSISTENCE_FRAMES:

                    cluster_pts = points[cluster_indices]

                    cx = int(np.mean(cluster_pts[:, 0]))
                    cy = int(np.mean(cluster_pts[:, 1]))

                    radius = int(np.max(
                        np.linalg.norm(cluster_pts - [cx, cy], axis=1)
                    ))

                    cv2.circle(
                        annotated,
                        (cx, cy),
                        radius + 30,
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        annotated,
                        "CONGESTION",
                        (cx - 70, cy - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2
                    )

    # ======================================================
    # TEMPORAL STABILITY
    # ======================================================
    if congestion_detected:
        congestion_counter += 1
    else:
        congestion_counter = 0

    # ======================================================
    # DISPLAY INFO
    # ======================================================
    cv2.putText(
        annotated,
        f"People: {len(points)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    display_frame = resize_to_screen(annotated)
    cv2.imshow("Congestion Detection", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
