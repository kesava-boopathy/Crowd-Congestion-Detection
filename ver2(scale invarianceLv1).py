from ultralytics import YOLO
import cv2
import math
from collections import deque

# =========================
# CONFIGURATION
# =========================
VIDEO_PATH = "test/day/daylight1.mp4"
MODEL_PATH = "models/yolov8m.pt"

CONF_THRESHOLD = 0.4
MIN_NEIGHBORS = 3
ALPHA = 0.7
TARGET_FPS = 5

TEMPORAL_WINDOW = 5     # frames required to confirm congestion
LOW_THRESHOLD = 1
MEDIUM_THRESHOLD = 2
HIGH_THRESHOLD = 3

# =========================
# LOAD MODEL & VIDEO
# =========================
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30

FRAME_SKIP = max(1, int(fps / TARGET_FPS))
frame_count = 0

print("Original FPS:", fps)
print("Processing every", FRAME_SKIP, "frames")

# Store previous results for smooth display
last_clusters = []
temporal_buffer = deque(maxlen=TEMPORAL_WINDOW)

# =========================
# MAIN LOOP
# =========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    process_this_frame = (frame_count % FRAME_SKIP == 0)

    annotated = frame.copy()

    if process_this_frame:
        results = model(frame, conf=CONF_THRESHOLD, classes=[0])
        boxes = results[0].boxes

        center_points = []
        box_heights = []

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            height = y2 - y1

            center_points.append((cx, cy))
            box_heights.append(height)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.circle(annotated, (cx, cy), 3, (0,0,255), -1)

        # -------- Scale-Invariant Clustering --------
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
                avg_height = (box_heights[i] + box_heights[j]) / 2
                adaptive_threshold = ALPHA * avg_height

                if dist < adaptive_threshold:
                    neighbors.append(j)

            if len(neighbors) >= MIN_NEIGHBORS:
                cluster = []
                for idx in neighbors:
                    visited.add(idx)
                    cluster.append(center_points[idx])
                clusters.append(cluster)

        last_clusters = clusters
        temporal_buffer.append(len(clusters))

    # -------- Temporal Stability --------
    stable_clusters = 0
    if len(temporal_buffer) == TEMPORAL_WINDOW:
        if all(c > 0 for c in temporal_buffer):
            stable_clusters = temporal_buffer[-1]

    # -------- Severity Level --------
    severity = "NONE"
    color = (0,255,0)

    if stable_clusters >= HIGH_THRESHOLD:
        severity = "HIGH"
        color = (0,0,255)
    elif stable_clusters >= MEDIUM_THRESHOLD:
        severity = "MEDIUM"
        color = (0,165,255)
    elif stable_clusters >= LOW_THRESHOLD:
        severity = "LOW"
        color = (0,255,255)

    # -------- Draw Clusters --------
    if stable_clusters > 0:
        for cluster in last_clusters:
            xs = [p[0] for p in cluster]
            ys = [p[1] for p in cluster]

            cx = int(sum(xs)/len(xs))
            cy = int(sum(ys)/len(ys))

            radius = int(max(
                math.hypot(px-cx, py-cy) for px,py in cluster
            ))

            cv2.circle(annotated, (cx, cy), radius+10, color, 2)

    # -------- Display Info --------
    cv2.putText(
        annotated,
        f"Severity: {severity}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Final Crowd Congestion System", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
