# congestion detection with YOLOv8 and DBSCAN-like clustering

from ultralytics import YOLO
import cv2
import math

# =========================
# CONFIGURATION
# =========================
VIDEO_PATH = "test/day/daylight2.mp4"
MODEL_PATH = "models/yolov8s.pt"

CONF_THRESHOLD = 0.4
MIN_NEIGHBORS = 3       # minimum people to form congestion
DISTANCE_RATIO = 0.05     # % of frame width (resolution-aware)

# =========================
# LOAD MODEL & VIDEO
# =========================
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

# =========================
# MAIN LOOP
# =========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    D = int(DISTANCE_RATIO * w)   # resolution-aware distance

    # -------------------------
    # PERSON DETECTION
    # -------------------------
    results = model(frame, conf=CONF_THRESHOLD, classes=[0])
    boxes = results[0].boxes

    annotated = results[0].plot()
    center_points = []

    # -------------------------
    # CENTER POINT EXTRACTION
    # -------------------------
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        center_points.append((cx, cy))
        cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

    # -------------------------
    # DISTANCE VISUALIZATION
    # -------------------------
    for i in range(len(center_points)):
        for j in range(i + 1, len(center_points)):
            x1, y1 = center_points[i]
            x2, y2 = center_points[j]

            dist = math.hypot(x2 - x1, y2 - y1)
            if dist < D:
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 0, 255), 1)

    # -------------------------
    # CLUSTERING (DBSCAN-like)
    # -------------------------
    clusters = []
    visited = set()

    for i, p1 in enumerate(center_points):
        if i in visited:
            continue

        neighbors = [i]

        for j, p2 in enumerate(center_points):
            if i == j:
                continue
            dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if dist < D:
                neighbors.append(j)

        if len(neighbors) >= MIN_NEIGHBORS:
            cluster = []
            for idx in neighbors:
                visited.add(idx)
                cluster.append(center_points[idx])
            clusters.append(cluster)

    # -------------------------
    # CONGESTION VISUALIZATION
    # -------------------------
    for cluster in clusters:
        xs = [p[0] for p in cluster]
        ys = [p[1] for p in cluster]

        cx = int(sum(xs) / len(xs))
        cy = int(sum(ys) / len(ys))

        radius = int(max(
            math.hypot(px - cx, py - cy) for px, py in cluster
        ))

        cv2.circle(annotated, (cx, cy), radius + 10, (0, 0, 255), 2)
        cv2.putText(
            annotated,
            "CONGESTION",
            (cx - 60, cy - radius - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # -------------------------
    # INFO DISPLAY
    # -------------------------
    cv2.putText(
        annotated,
        f"People: {len(center_points)} | Clusters: {len(clusters)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Crowd Congestion Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()
